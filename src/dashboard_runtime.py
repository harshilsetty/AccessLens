from collections import deque
from datetime import datetime
import logging
from pathlib import Path
import sys
import threading
import time

import cv2

from audio_guidance import AudioConfig, AudioGuidance
from mjpeg_server import MJPEGStreamServer
from spatial import SpatialIntelligence
from utils import iou
from viz import draw_overlay


logger = logging.getLogger(__name__)


class DashboardRuntime:
    """Owns one inference pipeline and publishes thread-safe dashboard snapshots."""

    def __init__(
        self,
        source,
        yolo_weights='yolov8n.pt',
        imgsz=320,
        skip_depth=3,
        process_every=1,
        audio_enabled=True,
        audio_volume=100,
        audio_rate=0,
        source_is_temporary=False,
        detector_factory=None,
        tracker_factory=None,
        depth_factory=None,
        spatial_factory=SpatialIntelligence,
        speaker_factory=None,
        capture_factory=cv2.VideoCapture,
    ):
        if skip_depth < 1 or process_every < 1:
            raise ValueError('skip_depth and process_every must be positive')
        self.source = source
        self.yolo_weights = yolo_weights
        self.imgsz = imgsz
        self.skip_depth = skip_depth
        self.process_every = process_every
        self.audio_enabled = audio_enabled
        self.audio_volume = audio_volume
        self.audio_rate = audio_rate
        self.source_is_temporary = source_is_temporary
        self._detector_factory = detector_factory
        self._tracker_factory = tracker_factory
        self._depth_factory = depth_factory
        self._spatial_factory = spatial_factory
        self._speaker_factory = speaker_factory
        self._capture_factory = capture_factory
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread = None
        self._capture = None
        self._speaker = None
        self._audio_guidance = None
        self._mjpeg_server = None
        self._state = 'idle'
        self._paused = False
        self._error = None
        self._frame = None
        self._scene = None
        self._audio_status = {
            'enabled': audio_enabled,
            'state': 'STARTING',
            'last_alert': None,
            'last_spoken': None,
            'priority': None,
            'queued': 0,
            'error': None,
        }
        self._events = deque(maxlen=50)
        self._last_event_signature = None
        self._last_event_at = 0.0
        self._last_event_priority = 0
        self._frame_count = 0
        self._fps = 0.0
        self._device_status = {'yolo': 'pending', 'depth': 'pending'}

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._pause_event.clear()
            self._state = 'loading'
            self._paused = False
            self._error = None
            self._frame = None
            self._scene = None
            self._audio_guidance = None
            self._speaker = None
            self._capture = None
            self._audio_status = {
                'enabled': self.audio_enabled,
                'state': 'STARTING',
                'last_alert': None,
                'last_spoken': None,
                'priority': None,
                'queued': 0,
                'error': None,
            }
            self._events.clear()
            self._last_event_signature = None
            self._last_event_at = 0.0
            self._last_event_priority = 0
            self._frame_count = 0
            self._fps = 0.0
            self._device_status = {'yolo': 'pending', 'depth': 'pending'}
            self._thread = threading.Thread(
                target=self._run,
                name='AccessLens-Dashboard-Inference',
                daemon=True,
            )
            self._thread.start()
            return True

    def _open_capture(self):
        if isinstance(self.source, int) or str(self.source).isdigit():
            index = int(self.source)
            if self._capture_factory is cv2.VideoCapture and sys.platform == 'win32':
                cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
                if cap.isOpened():
                    return cap
                cap.release()
            return self._capture_factory(index)
        return self._capture_factory(str(self.source))

    def _run(self):
        speaker = None
        capture = None
        audio_guidance = None
        mjpeg_server = None
        grabber_stop = threading.Event()
        grabber_thread = None
        depth_executor_busy = False
        depth_lock = threading.Lock()
        latest_async_depth = [None]
        try:
            if self._detector_factory is None:
                from detection import YoloDetector

                detector_factory = YoloDetector
            else:
                detector_factory = self._detector_factory
            if self._tracker_factory is None:
                from tracker import TrackerManager

                tracker_factory = TrackerManager
            else:
                tracker_factory = self._tracker_factory
            if self._depth_factory is None:
                from depth import DepthEstimator

                depth_factory = DepthEstimator
            else:
                depth_factory = self._depth_factory
            if self._speaker_factory is None:
                from tts import TTSWorker

                speaker_factory = TTSWorker
            else:
                speaker_factory = self._speaker_factory
            with self._lock:
                self._state = 'loading'
            detector = detector_factory(
                weights=self.yolo_weights,
                imgsz=self.imgsz,
                conf=0.20,
            )
            tracker = tracker_factory(
                iou_threshold=0.25,
                max_age=20,
            )
            depth_estimator = depth_factory()
            spatial_engine = self._spatial_factory()
            speaker = speaker_factory()
            self._speaker = speaker
            audio_guidance = AudioGuidance(
                speaker,
                AudioConfig(
                    enabled=self.audio_enabled,
                    volume=self.audio_volume,
                    rate=self.audio_rate,
                ),
            )
            self._audio_guidance = audio_guidance
            audio_status = audio_guidance.status()
            with self._lock:
                self._audio_status = audio_status
            capture = self._open_capture()
            with self._lock:
                self._capture = capture
            if not capture.isOpened():
                raise RuntimeError(f'Cannot open selected source: {self.source}')
            if (isinstance(self.source, int) or str(self.source).isdigit()) and hasattr(capture, 'set'):
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                capture.set(cv2.CAP_PROP_FPS, 30)

            frame_index = 0
            last_depth = None
            last_scene = None
            last_objects = []
            smoothed_fps = 0.0
            cuda_available = self._cuda_available()
            is_webcam = isinstance(self.source, int) or str(self.source).isdigit()
            use_grabber = is_webcam and self._capture_factory is cv2.VideoCapture
            latest_grab = {'ok': False, 'frame': None, 'seq': 0}
            grab_cond = threading.Condition()

            if use_grabber:
                def _grab_loop():
                    while not grabber_stop.is_set() and not self._stop_event.is_set():
                        ok_g, frm_g = capture.read()
                        with grab_cond:
                            latest_grab['ok'] = ok_g
                            latest_grab['frame'] = frm_g
                            latest_grab['seq'] += 1
                            grab_cond.notify_all()
                        if not ok_g:
                            break

                grabber_thread = threading.Thread(
                    target=_grab_loop,
                    name='AccessLens-Webcam-Grabber',
                    daemon=True,
                )
                grabber_thread.start()

            def _run_async_depth(frame_copy):
                nonlocal depth_executor_busy
                try:
                    result = depth_estimator.estimate(frame_copy, [])
                    with depth_lock:
                        latest_async_depth[0] = result
                except Exception:
                    logger.exception('Async depth estimation failed')
                finally:
                    with depth_lock:
                        depth_executor_busy = False

            mjpeg_server = MJPEGStreamServer()
            with self._lock:
                self._mjpeg_server = mjpeg_server
                self._device_status = {
                    'yolo': getattr(detector, 'device', 'unknown'),
                    'depth': str(getattr(depth_estimator, 'device', 'unknown')),
                    'cuda_available': cuda_available,
                }
                self._state = 'running'

            last_grab_seq = 0
            while not self._stop_event.is_set():
                while self._pause_event.is_set() and not self._stop_event.is_set():
                    time.sleep(0.05)
                if self._stop_event.is_set():
                    break
                loop_started = time.perf_counter()
                if use_grabber:
                    with grab_cond:
                        while (
                            latest_grab['seq'] == last_grab_seq
                            and not self._stop_event.is_set()
                            and not grabber_stop.is_set()
                        ):
                            grab_cond.wait(timeout=0.5)
                        ok = latest_grab['ok']
                        frame = latest_grab['frame']
                        last_grab_seq = latest_grab['seq']
                else:
                    ok, frame = capture.read()
                if not ok or frame is None:
                    if self._stop_event.is_set():
                        break
                    if is_webcam:
                        raise RuntimeError('Camera stopped returning frames')
                    break
                if frame.shape[1] > 640:
                    scale = 640.0 / frame.shape[1]
                    frame = cv2.resize(
                        frame,
                        (640, max(1, int(round(frame.shape[0] * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                frame_index += 1
                scene_updated = (
                    frame_index % self.process_every == 0 or last_scene is None
                )
                alert = None
                if scene_updated:
                    detections = detector.detect(frame)
                    if last_depth is None:
                        last_depth = depth_estimator.estimate(frame, [])
                    else:
                        with depth_lock:
                            if latest_async_depth[0] is not None:
                                last_depth = latest_async_depth[0]
                                latest_async_depth[0] = None
                            if frame_index % self.skip_depth == 0 and not depth_executor_busy:
                                depth_executor_busy = True
                                threading.Thread(
                                    target=_run_async_depth,
                                    args=(frame.copy(),),
                                    name='AccessLens-Async-Depth',
                                    daemon=True,
                                ).start()
                    tracks = tracker.update(detections, frame_index)
                    last_scene = spatial_engine.analyze(
                        frame.shape,
                        detections,
                        last_depth,
                        class_names=detector.model.names,
                    )
                    last_objects = self._match_tracks(last_scene, tracks)
                    alert = audio_guidance.submit(last_scene)
                    self._record_event(last_scene, alert, audio_guidance.status())

                audio_status = audio_guidance.status()
                annotated = draw_overlay(
                    frame,
                    last_objects,
                    spatial=last_scene,
                    audio_status=audio_status,
                )
                if mjpeg_server is not None:
                    ok_enc, enc_buf = cv2.imencode(
                        '.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80]
                    )
                    if ok_enc:
                        mjpeg_server.publish(enc_buf.tobytes())
                loop_elapsed = max(1e-6, time.perf_counter() - loop_started)
                inst_fps = 1.0 / loop_elapsed
                smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.8 * smoothed_fps + 0.2 * inst_fps)
                with self._lock:
                    self._frame = annotated
                    self._scene = last_scene
                    self._audio_status = audio_status
                    self._frame_count = frame_index
                    self._fps = smoothed_fps
                    self._device_status = {
                        'yolo': getattr(detector, 'device', 'unknown'),
                        'depth': str(getattr(depth_estimator, 'device', 'unknown')),
                        'cuda_available': cuda_available,
                    }
        except Exception as exc:
            logger.exception('Dashboard inference worker failed')
            with self._lock:
                self._error = f'{type(exc).__name__}: {exc}'
                self._state = 'error'
        finally:
            grabber_stop.set()
            if mjpeg_server is not None:
                try:
                    mjpeg_server.stop()
                except Exception:
                    logger.exception('Unable to stop MJPEG stream server')
            if capture is not None:
                capture.release()
            if grabber_thread is not None and grabber_thread.is_alive():
                grabber_thread.join(timeout=1.0)
            if speaker is not None:
                try:
                    speaker.stop()
                except Exception:
                    logger.exception('Unable to stop dashboard speech worker')
            if audio_guidance is not None:
                try:
                    audio_status = audio_guidance.status()
                    with self._lock:
                        self._audio_status = audio_status
                except Exception:
                    logger.exception('Unable to read final audio worker status')
            with self._lock:
                self._capture = None
                self._mjpeg_server = None
                self._paused = False
                if self._state != 'error':
                    self._state = 'stopped'
            if self.source_is_temporary:
                try:
                    Path(self.source).unlink(missing_ok=True)
                except OSError:
                    logger.exception('Unable to remove temporary uploaded video')

    @staticmethod
    def _match_tracks(scene, tracks):
        used_track_ids = set()
        objects = []
        for spatial_obj in scene['objects']:
            best_track = None
            best_overlap = 0.0
            for track in tracks:
                if track['id'] in used_track_ids:
                    continue
                overlap = iou(track['bbox'], spatial_obj['bbox'])
                if overlap > best_overlap:
                    best_track = track
                    best_overlap = overlap
            track_id = (
                int(best_track['id'])
                if best_track is not None and best_overlap >= 0.1
                else None
            )
            if track_id is not None:
                used_track_ids.add(track_id)
            spatial_obj['track_id'] = track_id
            spatial_obj['id'] = (
                track_id
                if track_id is not None
                else spatial_obj['detection_index']
            )
            spatial_obj['risk'] = spatial_obj['risk_score']
            spatial_obj['class'] = spatial_obj['class_id']
            spatial_obj['polygon'] = None
            spatial_obj['ttc'] = None
            objects.append(spatial_obj)
        return objects

    @staticmethod
    def _cuda_available():
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            logger.exception('Unable to determine CUDA availability')
            return False

    def _record_event(self, scene, alert, audio_status):
        objects = scene.get('objects', [])
        top_object = max(
            objects,
            key=lambda obj: obj.get('risk_score', 0),
            default=None,
        )
        signature = (
            scene.get('preferred_direction'),
            (
                top_object.get('class_name'),
                top_object.get('zone'),
                top_object.get('risk_level'),
            ) if top_object else None,
            alert.get('message') if alert else None,
        )
        if signature == self._last_event_signature:
            return
        if top_object is None and alert is None:
            return
        priority = (
            alert.get('priority', 0) if alert else
            {
                'LOW': 20,
                'MEDIUM': 50,
                'HIGH': 90,
            }.get(top_object.get('risk_level'), 0) if top_object else 0
        )
        now = time.monotonic()
        if (
            now - self._last_event_at < 1.0
            and priority <= self._last_event_priority
        ):
            return
        self._last_event_signature = signature
        self._last_event_at = now
        self._last_event_priority = priority
        event = {
            'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
            'object': top_object.get('class_name') if top_object else None,
            'zone': top_object.get('zone') if top_object else None,
            'risk': top_object.get('risk_level') if top_object else None,
            'direction': scene.get('preferred_direction'),
            'alert': alert.get('message') if alert else None,
            'spoken_alert': (
                audio_status.get('last_spoken')
                if alert
                and audio_status.get('last_spoken') == alert.get('message')
                else None
            ),
            'priority': alert.get('category') if alert else None,
        }
        with self._lock:
            self._events.appendleft(event)

    def set_audio_controls(self, enabled=None, volume=None, rate=None):
        with self._lock:
            if enabled is not None:
                self.audio_enabled = bool(enabled)
            if volume is not None:
                self.audio_volume = int(volume)
            if rate is not None:
                self.audio_rate = int(rate)
            guidance = self._audio_guidance
            audio_enabled = self.audio_enabled
            audio_volume = self.audio_volume
            audio_rate = self.audio_rate
        if guidance is not None:
            status = guidance.update_controls(
                enabled=audio_enabled,
                volume=audio_volume,
                rate=audio_rate,
            )
        else:
            status = {
                **self._audio_status,
                'enabled': audio_enabled,
                'state': 'MUTED' if not audio_enabled or audio_volume == 0 else 'STARTING',
            }
        with self._lock:
            self._audio_status = status
        return status

    def set_paused(self, paused):
        paused = bool(paused)
        with self._lock:
            self._paused = paused
            if paused:
                self._pause_event.set()
                if self._state == 'running':
                    self._state = 'paused'
            else:
                self._pause_event.clear()
                if self._state == 'paused':
                    self._state = 'running'
            return self._state

    def snapshot(self, include_frame=True):
        with self._lock:
            return {
                'state': self._state,
                'paused': self._paused,
                'error': self._error,
                'frame': self._frame.copy() if (include_frame and self._frame is not None) else None,
                'scene': self._scene,
                'audio_status': dict(self._audio_status),
                'events': list(self._events),
                'frame_count': self._frame_count,
                'fps': round(self._fps, 1),
                'mjpeg_port': self._mjpeg_server.port if self._mjpeg_server is not None else None,
                'device_status': dict(self._device_status),
            }

    def stop(self, timeout=5.0):
        self._stop_event.set()
        with self._lock:
            capture = self._capture
            thread = self._thread
        if capture is not None:
            capture.release()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is not None and thread.is_alive():
            with self._lock:
                self._state = 'stopping'
            return False
        return True
