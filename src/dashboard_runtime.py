from collections import deque
from datetime import datetime
import inspect
import logging
from pathlib import Path
import sys
import threading
import time

import cv2

try:
    from .audio_guidance import AudioConfig, AudioGuidance, COOLDOWN_KEYS
    from .config import VALID_OVERLAY_MODES
    from .mjpeg_server import MJPEGStreamServer
    from .mobile_server import MobileServer
    from .model_cache import default_model_cache
    from .recorder import SessionRecorder, save_snapshot_bytes, save_snapshot_file
    from .scene_reader import SignTextReader, describe_scene, find_object_in_scene
    from .segmentation import WalkableSurfaceSegmenter
    from .spatial import SpatialConfig, SpatialIntelligence
    from .spatial_audio import BinauralCueEngine
    from .telemetry import RuntimeTelemetry
    from .utils import iou
    from .video_sources import classify_source, create_capture
    from .viz import draw_overlay
except ImportError:
    from audio_guidance import AudioConfig, AudioGuidance, COOLDOWN_KEYS
    from config import VALID_OVERLAY_MODES
    from mjpeg_server import MJPEGStreamServer
    from mobile_server import MobileServer
    from model_cache import default_model_cache
    from recorder import SessionRecorder, save_snapshot_bytes, save_snapshot_file
    from scene_reader import SignTextReader, describe_scene, find_object_in_scene
    from segmentation import WalkableSurfaceSegmenter
    from spatial import SpatialConfig, SpatialIntelligence
    from spatial_audio import BinauralCueEngine
    from telemetry import RuntimeTelemetry
    try:
        from src.utils import iou
    except ImportError:
        from utils import iou
    from video_sources import classify_source, create_capture
    from viz import draw_overlay


logger = logging.getLogger(__name__)
_UNSET = object()


def _call_factory(factory, **kwargs):
    """Call a constructor/factory passing only supported keyword parameters."""
    try:
        sig = inspect.signature(factory)
        params = sig.parameters.values()
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
            return factory(**kwargs)
        accepted = {
            p.name for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        filtered = {k: v for k, v in kwargs.items() if k in accepted}
        return factory(**filtered)
    except (TypeError, ValueError):
        return factory(**kwargs)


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
        audio_style='classic',
        audio_cooldowns=None,
        source_is_temporary=False,
        detector_factory=None,
        tracker_factory=None,
        depth_factory=None,
        spatial_factory=SpatialIntelligence,
        speaker_factory=None,
        capture_factory=cv2.VideoCapture,
        conf=0.20,
        device='auto',
        precision='fp16',
        depth_backend='midas_small',
        allowed_classes=None,
        overlay_mode='spatial',
        spatial_config=None,
        use_model_cache=True,
        mjpeg_host='127.0.0.1',
        mjpeg_port=0,
        api_token=None,
        mobile_enabled=False,
        mobile_host='0.0.0.0',
        mobile_port=8765,
        reconnect_attempts=5,
        reconnect_delay_s=0.5,
        recording_dir='outputs/sessions',
        auto_record=False,
        max_frame_width=640,
        jpeg_quality=80,
        enable_floor_seg=False,
        enable_binaural_cues=False,
    ):
        if skip_depth < 1 or process_every < 1:
            raise ValueError('skip_depth and process_every must be positive')
        mode = str(overlay_mode or 'spatial').lower()
        if mode not in VALID_OVERLAY_MODES:
            raise ValueError(f'overlay_mode must be one of {VALID_OVERLAY_MODES}')
        if not 0.0 <= float(conf) <= 1.0:
            raise ValueError('conf must be in [0, 1]')

        self.source = source
        self.yolo_weights = yolo_weights
        self.imgsz = int(imgsz)
        self.skip_depth = int(skip_depth)
        self.process_every = int(process_every)
        self.audio_enabled = bool(audio_enabled)
        self.audio_volume = int(audio_volume)
        self.audio_rate = int(audio_rate)
        self.audio_style = str(audio_style or 'classic').lower()
        self.audio_cooldowns = dict(audio_cooldowns) if audio_cooldowns else None
        self.source_is_temporary = bool(source_is_temporary)
        self._detector_factory = detector_factory
        self._tracker_factory = tracker_factory
        self._depth_factory = depth_factory
        self._spatial_factory = spatial_factory
        self._speaker_factory = speaker_factory
        self._capture_factory = capture_factory

        self.conf = float(conf)
        self.device = str(device or 'auto')
        self.precision = str(precision or 'fp16').lower()
        self.depth_backend = str(depth_backend or 'midas_small').lower()
        self.allowed_classes = allowed_classes
        self.overlay_mode = mode
        self.spatial_config = spatial_config or SpatialConfig()
        self.use_model_cache = bool(use_model_cache)
        self.mjpeg_host = str(mjpeg_host)
        self.mjpeg_port = int(mjpeg_port)
        self.api_token = api_token
        self.mobile_enabled = bool(mobile_enabled)
        self.mobile_host = str(mobile_host)
        self.mobile_port = int(mobile_port)
        self.reconnect_attempts = max(0, int(reconnect_attempts))
        self.reconnect_delay_s = max(0.0, float(reconnect_delay_s))
        self.recording_dir = str(recording_dir)
        self.auto_record = bool(auto_record)
        self.max_frame_width = max(64, int(max_frame_width))
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self.enable_floor_seg = bool(enable_floor_seg)
        self.enable_binaural_cues = bool(enable_binaural_cues)
        self._segmenter = WalkableSurfaceSegmenter()
        self._binaural = BinauralCueEngine(enabled=self.enable_binaural_cues)
        self._sign_reader = SignTextReader()

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread = None
        self._capture = None
        self._detector = None
        self._spatial_engine = None
        self._speaker = None
        self._audio_guidance = None
        self._mjpeg_server = None
        self._mobile_server = None
        self._recorder = SessionRecorder(base_dir=self.recording_dir)
        self._telemetry = RuntimeTelemetry()
        self._latest_jpeg = None

        self._state = 'idle'
        self._paused = False
        self._error = None
        self._raw_frame = None
        self._frame = None
        self._scene = None
        self._audio_status = {
            'enabled': self.audio_enabled,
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
            self._raw_frame = None
            self._frame = None
            self._latest_jpeg = None
            self._scene = None
            self._detector = None
            self._spatial_engine = None
            self._audio_guidance = None
            self._speaker = None
            self._capture = None
            self._mjpeg_server = None
            self._mobile_server = None
            self._recorder = SessionRecorder(base_dir=self.recording_dir)
            self._telemetry = RuntimeTelemetry()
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

    def _is_webcam_source(self):
        return classify_source(self.source) == 'webcam'

    def _is_live_stream_source(self):
        return classify_source(self.source) in ('webcam', 'stream', 'mobile')

    def _open_capture(self, mobile_server=None):
        return create_capture(
            self.source,
            capture_factory=self._capture_factory,
            mobile_server=mobile_server,
        )

    @staticmethod
    def _configure_webcam(capture):
        if capture is not None and hasattr(capture, 'set'):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 30)

    def _health_payload(self):
        snap = self.snapshot(include_frame=False)
        state = snap['state']
        return {
            'status': 'error' if state == 'error' else 'ok',
            'state': state,
            'paused': snap['paused'],
            'fps': snap['fps'],
            'frame_count': snap['frame_count'],
            'device_status': snap['device_status'],
            'recording': snap['recording'],
            'error': snap['error'],
        }

    def _metrics_payload(self, fmt='prometheus'):
        if fmt == 'json':
            return self._telemetry.to_dict(include_system=True)
        return self._telemetry.to_prometheus()

    def _handle_mobile_control(self, data):
        action = str(data.get('action', '')).strip().lower()
        if action in (
            'pause',
            'resume',
            'mute',
            'unmute',
            'describe_scene',
            'repeat_last',
            'find_object',
            'read_text',
        ):
            payload = {'action': action}
            if 'query' in data and data['query'] is not None:
                payload['query'] = data['query']
            try:
                self.handle_api_control(payload)
            except ValueError as exc:
                logger.warning('Ignoring invalid mobile control payload %r: %s', payload, exc)

    def _run(self):
        speaker = None
        capture = None
        audio_guidance = None
        mjpeg_server = None
        mobile_server = None
        grabber_stop = threading.Event()
        grabber_thread = None

        depth_lock = threading.Lock()
        depth_cond = threading.Condition(depth_lock)
        depth_state = {
            'pending_frame': None,
            'latest_depth': None,
            'version': 0,
            'busy': False,
            'stop': False,
        }
        depth_thread = None

        try:
            with self._lock:
                self._state = 'loading'
                conf = self.conf
                allowed_classes = self.allowed_classes
                spatial_config = self.spatial_config
                auto_record = self.auto_record

            if self._detector_factory is None:
                if self.use_model_cache:
                    detector = default_model_cache.get_detector(
                        weights=self.yolo_weights,
                        imgsz=self.imgsz,
                        conf=conf,
                        device=self.device,
                        precision=self.precision,
                        allowed_classes=allowed_classes,
                        warmup=True,
                    )
                else:
                    from detection import YoloDetector

                    detector = YoloDetector(
                        weights=self.yolo_weights,
                        imgsz=self.imgsz,
                        conf=conf,
                        device=self.device,
                        precision=self.precision,
                        allowed_classes=allowed_classes,
                        warmup=True,
                    )
            else:
                detector = _call_factory(
                    self._detector_factory,
                    weights=self.yolo_weights,
                    imgsz=self.imgsz,
                    conf=conf,
                    device=self.device,
                    precision=self.precision,
                    allowed_classes=allowed_classes,
                )

            if self._tracker_factory is None:
                from tracker import TrackerManager

                tracker_factory = TrackerManager
            else:
                tracker_factory = self._tracker_factory
            tracker = _call_factory(tracker_factory, iou_threshold=0.25, max_age=20)

            if self._depth_factory is None:
                if self.use_model_cache:
                    depth_estimator = default_model_cache.get_depth_estimator(
                        device=None if self.device == 'auto' else self.device,
                        backend=self.depth_backend,
                    )
                else:
                    from depth import DepthEstimator

                    depth_estimator = DepthEstimator(
                        device=None if self.device == 'auto' else self.device,
                        backend=self.depth_backend,
                    )
            else:
                depth_estimator = _call_factory(self._depth_factory)

            spatial_engine = _call_factory(self._spatial_factory, config=spatial_config)
            if self._speaker_factory is None:
                from tts import TTSWorker

                speaker = TTSWorker()
            else:
                speaker = self._speaker_factory()

            with self._lock:
                self._detector = detector
                self._spatial_engine = spatial_engine
                self._speaker = speaker

            audio_cfg_kwargs = {
                'enabled': self.audio_enabled,
                'volume': self.audio_volume,
                'rate': self.audio_rate,
                'style': self.audio_style,
            }
            if self.audio_cooldowns:
                for key, value in self.audio_cooldowns.items():
                    if key in COOLDOWN_KEYS and value is not None:
                        audio_cfg_kwargs[key] = float(value)
            audio_guidance = AudioGuidance(
                speaker,
                AudioConfig(**audio_cfg_kwargs),
            )
            self._audio_guidance = audio_guidance
            audio_status = audio_guidance.status()
            with self._lock:
                self._audio_status = audio_status

            source_kind = classify_source(self.source)
            if source_kind == 'mobile':
                self.mobile_enabled = True
            use_mobile_server = self.mobile_enabled or (source_kind == 'mobile')

            if use_mobile_server:
                try:
                    mobile_server = MobileServer(
                        host=self.mobile_host,
                        port=self.mobile_port,
                        control_callback=self._handle_mobile_control,
                    )
                    mobile_ws_port = mobile_server.start(wait_timeout=2.0)
                except Exception:
                    logger.exception('Unable to start MobileServer; continuing without mobile companion')
                    mobile_server = None
                    mobile_ws_port = None
            else:
                mobile_ws_port = None

            with self._lock:
                self._mobile_server = mobile_server

            capture = self._open_capture(mobile_server=mobile_server)
            with self._lock:
                self._capture = capture
            if not capture.isOpened():
                raise RuntimeError(f'Cannot open selected source: {self.source}')

            if auto_record:
                self._recorder.start()

            frame_index = 0
            last_depth = None
            depth_version = 0
            last_scene = None
            last_objects = []
            last_walkable_mask = None
            smoothed_fps = 0.0
            cuda_available = self._cuda_available(detector, depth_estimator)
            is_webcam = self._is_webcam_source()
            is_live_stream = self._is_live_stream_source()
            use_grabber = is_webcam and self._capture_factory is cv2.VideoCapture
            latest_grab = {'ok': False, 'frame': None, 'seq': 0}
            grab_cond = threading.Condition()

            def _start_grabber(cap_obj):
                grabber_stop.clear()

                def _grab_loop():
                    while not grabber_stop.is_set() and not self._stop_event.is_set():
                        ok_g, frm_g = cap_obj.read()
                        with grab_cond:
                            latest_grab['ok'] = ok_g
                            latest_grab['frame'] = frm_g
                            latest_grab['seq'] += 1
                            grab_cond.notify_all()
                        if not ok_g:
                            break

                th = threading.Thread(
                    target=_grab_loop,
                    name='AccessLens-Webcam-Grabber',
                    daemon=True,
                )
                th.start()
                return th

            if use_grabber:
                grabber_thread = _start_grabber(capture)

            def _depth_worker_loop():
                while True:
                    with depth_cond:
                        while not depth_state['stop'] and depth_state['pending_frame'] is None:
                            depth_cond.wait(timeout=0.5)
                        if depth_state['stop']:
                            return
                        work_frame = depth_state['pending_frame']
                        depth_state['pending_frame'] = None
                        depth_state['busy'] = True
                    t_depth = time.perf_counter()
                    try:
                        result = depth_estimator.estimate(work_frame, [])
                        elapsed_ms = (time.perf_counter() - t_depth) * 1000.0
                        self._telemetry.record_stage('depth', elapsed_ms)
                        with depth_cond:
                            depth_state['latest_depth'] = result
                            depth_state['version'] += 1
                    except Exception:
                        logger.exception('Async depth estimation failed')
                    finally:
                        with depth_cond:
                            depth_state['busy'] = False
                            depth_cond.notify_all()

            depth_thread = threading.Thread(
                target=_depth_worker_loop,
                name='AccessLens-Async-Depth',
                daemon=True,
            )
            depth_thread.start()

            mobile_html_path = Path(__file__).resolve().parents[1] / 'mobile.html'
            mjpeg_host = '0.0.0.0' if use_mobile_server else self.mjpeg_host
            mjpeg_server = MJPEGStreamServer(
                host=mjpeg_host,
                port=self.mjpeg_port,
                state_provider=lambda: self.snapshot(include_frame=False),
                health_provider=self._health_payload,
                metrics_provider=self._metrics_payload,
                control_handler=self.handle_api_control,
                mobile_html_path=mobile_html_path,
                mobile_ws_port=mobile_ws_port,
                api_token=self.api_token,
            )
            with self._lock:
                self._mjpeg_server = mjpeg_server
                self._device_status = {
                    'yolo': getattr(detector, 'device', 'unknown'),
                    'depth': str(getattr(depth_estimator, 'device', 'unknown')),
                    'cuda_available': cuda_available,
                }
                self._state = 'running'

            try:
                analyze_sig = inspect.signature(spatial_engine.analyze)
                spatial_supports_tracks = (
                    'tracks' in analyze_sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in analyze_sig.parameters.values())
                )
                spatial_supports_depth_ver = (
                    'depth_version' in analyze_sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in analyze_sig.parameters.values())
                )
                spatial_supports_metric = (
                    'depth_is_metric' in analyze_sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in analyze_sig.parameters.values())
                )
                spatial_supports_walkable = (
                    'walkable_info' in analyze_sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in analyze_sig.parameters.values())
                )
                spatial_supports_timestamp = (
                    'timestamp' in analyze_sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in analyze_sig.parameters.values())
                )
            except (TypeError, ValueError):
                spatial_supports_tracks = False
                spatial_supports_depth_ver = False
                spatial_supports_metric = False
                spatial_supports_walkable = False
                spatial_supports_timestamp = False

            last_grab_seq = 0
            consecutive_drops = 0
            while not self._stop_event.is_set():
                while self._pause_event.is_set() and not self._stop_event.is_set():
                    self._stop_event.wait(timeout=0.05)
                if self._stop_event.is_set():
                    break

                loop_started = time.perf_counter()
                t_cap = loop_started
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
                self._telemetry.record_stage('capture', (time.perf_counter() - t_cap) * 1000.0)

                if not ok or frame is None:
                    if self._stop_event.is_set():
                        break
                    if source_kind == 'mobile':
                        if not capture.isOpened():
                            break
                        continue
                    if not is_live_stream:
                        break

                    consecutive_drops += 1
                    self._telemetry.record_drop()
                    if consecutive_drops > self.reconnect_attempts:
                        raise RuntimeError('Camera/stream stopped returning frames')

                    logger.warning(
                        'Live source dropped; reconnect attempt %s/%s for %s',
                        consecutive_drops,
                        self.reconnect_attempts,
                        self.source,
                    )
                    if self._stop_event.wait(timeout=self.reconnect_delay_s):
                        break
                    grabber_stop.set()
                    if grabber_thread is not None and grabber_thread.is_alive():
                        grabber_thread.join(timeout=1.0)
                    try:
                        capture.release()
                    except Exception:
                        pass
                    capture = self._open_capture(mobile_server=mobile_server)
                    with self._lock:
                        self._capture = capture
                    if capture.isOpened():
                        self._telemetry.record_reconnect()
                        if use_grabber:
                            grabber_thread = _start_grabber(capture)
                    continue

                consecutive_drops = 0

                if frame.shape[1] > self.max_frame_width:
                    scale = float(self.max_frame_width) / frame.shape[1]
                    frame = cv2.resize(
                        frame,
                        (self.max_frame_width, max(1, int(round(frame.shape[0] * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )

                frame_index += 1
                scene_updated = (
                    frame_index % self.process_every == 0 or last_scene is None
                )
                alert = None
                if scene_updated:
                    t_det = time.perf_counter()
                    detections = detector.detect(frame)
                    self._telemetry.record_stage('detection', (time.perf_counter() - t_det) * 1000.0)

                    if last_depth is None:
                        t_d0 = time.perf_counter()
                        last_depth = depth_estimator.estimate(frame, [])
                        self._telemetry.record_stage('depth', (time.perf_counter() - t_d0) * 1000.0)
                        depth_version = 1
                    else:
                        with depth_lock:
                            if depth_state['version'] > depth_version and depth_state['latest_depth'] is not None:
                                last_depth = depth_state['latest_depth']
                                depth_version = depth_state['version']
                            if frame_index % self.skip_depth == 0 and not depth_state['busy']:
                                depth_state['pending_frame'] = frame.copy()
                                depth_cond.notify()

                    t_trk = time.perf_counter()
                    tracks = tracker.update(detections, frame_index)
                    self._telemetry.record_stage('tracking', (time.perf_counter() - t_trk) * 1000.0)

                    t_sp = time.perf_counter()
                    is_metric_depth = bool(getattr(depth_estimator, 'is_metric', False))
                    walkable_info = None
                    if self.enable_floor_seg:
                        try:
                            walkable_info = self._segmenter.segment(
                                frame,
                                last_depth,
                                detections=detections,
                                depth_is_metric=is_metric_depth,
                            )
                        except Exception:
                            logger.exception('Walkable surface segmentation failed')
                    spatial_kwargs = {'class_names': detector.model.names}
                    if spatial_supports_tracks:
                        spatial_kwargs['tracks'] = tracks
                    if spatial_supports_depth_ver:
                        spatial_kwargs['depth_version'] = depth_version
                    if spatial_supports_metric:
                        spatial_kwargs['depth_is_metric'] = is_metric_depth
                    if spatial_supports_walkable and walkable_info is not None:
                        spatial_kwargs['walkable_info'] = walkable_info
                    if spatial_supports_timestamp:
                        spatial_kwargs['timestamp'] = time.monotonic()
                    last_scene = spatial_engine.analyze(
                        frame.shape,
                        detections,
                        last_depth,
                        **spatial_kwargs,
                    )
                    last_objects = self._match_tracks(last_scene, tracks)
                    self._telemetry.record_stage('spatial', (time.perf_counter() - t_sp) * 1000.0)

                    alert = audio_guidance.submit(last_scene)
                    if alert is not None and self.audio_enabled and self.enable_binaural_cues:
                        alert_zone = (
                            alert.get('zone')
                            or (last_objects[0].get('zone') if last_objects else None)
                            or last_scene.get('preferred_direction', 'CENTRE')
                        )
                        self._binaural.play_cue(
                            zone=alert_zone,
                            priority=alert.get('category', 'MEDIUM'),
                            volume=self.audio_volume,
                        )
                    if mobile_server is not None and mobile_server.is_connected():
                        if alert is not None:
                            mobile_server.send_audio_command(
                                alert['message'],
                                urgency=alert['urgency'],
                                side=last_scene.get('preferred_direction'),
                                priority=alert['category'],
                            )
                        if frame_index % 3 == 0:
                            objs = last_scene.get('objects') or []
                            high_c = sum(o.get('risk_level') == 'HIGH' for o in objs)
                            med_c = sum(o.get('risk_level') == 'MEDIUM' for o in objs)
                            pref = last_scene.get('preferred_direction', 'UNKNOWN')
                            scene_risk = (
                                'NO CLEAR PATH' if pref == 'NO_CLEAR_PATH' else
                                'HIGH' if high_c else
                                'MEDIUM' if med_c else
                                'LOW' if objs else 'CLEAR'
                            )
                            mobile_server.broadcast_scene({
                                'preferred_direction': pref,
                                'scene_risk': scene_risk,
                                'object_count': len(objs),
                                'fps': round(smoothed_fps, 1),
                                'corridor_scores': last_scene.get('corridor_scores', {}),
                            })

                    self._record_event(last_scene, alert, audio_guidance.status())

                audio_status = audio_guidance.status()
                with self._lock:
                    overlay_mode = self.overlay_mode
                    self._raw_frame = frame.copy()

                t_ov = time.perf_counter()
                if scene_updated:
                    last_walkable_mask = walkable_info['walkable_mask'] if walkable_info is not None else None
                annotated = draw_overlay(
                    frame,
                    last_objects,
                    spatial=last_scene,
                    audio_status=audio_status,
                    overlay_mode=overlay_mode,
                    depth_map=last_depth,
                    fps=smoothed_fps if smoothed_fps > 0 else None,
                    walkable_mask=last_walkable_mask if self.enable_floor_seg else None,
                )
                self._telemetry.record_stage('overlay', (time.perf_counter() - t_ov) * 1000.0)

                self._recorder.write_frame(annotated)

                t_enc = time.perf_counter()
                jpeg_bytes = None
                if mjpeg_server is not None:
                    ok_enc, enc_buf = cv2.imencode(
                        '.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
                    )
                    if ok_enc:
                        jpeg_bytes = enc_buf.tobytes()
                        mjpeg_server.publish(jpeg_bytes)
                self._telemetry.record_stage('encode', (time.perf_counter() - t_enc) * 1000.0)

                loop_elapsed = max(1e-6, time.perf_counter() - loop_started)
                inst_fps = 1.0 / loop_elapsed
                smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.8 * smoothed_fps + 0.2 * inst_fps)
                obj_list = (last_scene or {}).get('objects') or []
                has_high_risk = any(o.get('risk_level') == 'HIGH' for o in obj_list) or (
                    (last_scene or {}).get('preferred_direction') == 'NO_CLEAR_PATH'
                )
                self._telemetry.record_frame(
                    loop_elapsed * 1000.0,
                    smoothed_fps,
                    object_count=len(obj_list),
                    high_risk=has_high_risk,
                )

                with self._lock:
                    self._frame = annotated
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes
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
            with depth_cond:
                depth_state['stop'] = True
                depth_cond.notify_all()
            if depth_thread is not None and depth_thread.is_alive():
                depth_thread.join(timeout=2.0)

            try:
                self._recorder.stop()
            except Exception:
                logger.exception('Unable to stop session recorder cleanly')

            if mobile_server is not None:
                try:
                    mobile_server.stop(timeout=2.0)
                except Exception:
                    logger.exception('Unable to stop mobile WebSocket server cleanly')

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
                self._detector = None
                self._spatial_engine = None
                self._mjpeg_server = None
                self._mobile_server = None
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
            spatial_obj['ttc'] = spatial_obj.get('ttc_s')
            objects.append(spatial_obj)
        return objects

    @staticmethod
    def _cuda_available(detector=None, depth_estimator=None):
        torch_mod = sys.modules.get('torch')
        if torch_mod is not None:
            try:
                return bool(torch_mod.cuda.is_available())
            except Exception:
                logger.exception('Unable to query torch.cuda.is_available')
                return False
        for component in (detector, depth_estimator):
            dev = str(getattr(component, 'device', '')).lower()
            if dev.startswith('cuda'):
                return True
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
        self._recorder.write_event(event)

    def set_audio_controls(self, enabled=None, volume=None, rate=None, style=None, cooldowns=None):
        with self._lock:
            if enabled is not None:
                self.audio_enabled = bool(enabled)
            if volume is not None:
                self.audio_volume = int(volume)
            if rate is not None:
                self.audio_rate = int(rate)
            if style is not None:
                self.audio_style = str(style).lower()
            if cooldowns is not None:
                self.audio_cooldowns = dict(cooldowns)
            guidance = self._audio_guidance
            audio_enabled = self.audio_enabled
            audio_volume = self.audio_volume
            audio_rate = self.audio_rate
            audio_style = self.audio_style
        if guidance is not None:
            status = guidance.update_controls(
                enabled=audio_enabled,
                volume=audio_volume,
                rate=audio_rate,
                style=audio_style,
                cooldowns=cooldowns,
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

    def set_overlay_mode(self, mode):
        normalized = str(mode or 'spatial').lower()
        if normalized not in VALID_OVERLAY_MODES:
            raise ValueError(f'overlay_mode must be one of {VALID_OVERLAY_MODES}')
        with self._lock:
            self.overlay_mode = normalized
            return self.overlay_mode

    def set_detection_controls(self, conf=None, allowed_classes=_UNSET):
        with self._lock:
            detector = self._detector
            if conf is not None:
                c = float(conf)
                if not 0.0 <= c <= 1.0:
                    raise ValueError('conf must be in [0, 1]')
                self.conf = c
                if detector is not None and hasattr(detector, 'set_conf'):
                    detector.set_conf(c)
                elif detector is not None:
                    detector.conf = c
            if allowed_classes is not _UNSET:
                self.allowed_classes = allowed_classes
                if detector is not None and hasattr(detector, 'set_allowed_classes'):
                    detector.set_allowed_classes(allowed_classes)
            return {'conf': self.conf, 'allowed_classes': self.allowed_classes}

    def set_spatial_config(self, config: SpatialConfig):
        if not isinstance(config, SpatialConfig):
            raise TypeError('config must be a SpatialConfig instance')
        with self._lock:
            self.spatial_config = config
            if self._spatial_engine is not None and hasattr(self._spatial_engine, 'update_config'):
                self._spatial_engine.update_config(config)
            return self.spatial_config

    def set_recording(self, enabled: bool) -> dict:
        enabled = bool(enabled)
        with self._lock:
            self.auto_record = enabled
            if enabled:
                if not self._recorder.status()['active']:
                    self._recorder.start()
            else:
                if self._recorder.status()['active']:
                    self._recorder.stop()
            return self._recorder.status()

    def capture_snapshot(self, save_to_disk=False, output_dir='outputs/snapshots'):
        with self._lock:
            frame = self._frame.copy() if self._frame is not None else None
            jpeg = self._latest_jpeg
        if frame is not None:
            saved_path = save_snapshot_file(frame, output_dir=output_dir) if save_to_disk else None
            if jpeg is None:
                jpeg = save_snapshot_bytes(frame, quality=90)
            return jpeg, saved_path
        if jpeg is not None and save_to_disk:
            target = Path(output_dir)
            target.mkdir(parents=True, exist_ok=True)
            out_path = target / f'snapshot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jpg'
            out_path.write_bytes(jpeg)
            return jpeg, out_path
        return jpeg, None

    def trigger_test_alert(self):
        with self._lock:
            guidance = self._audio_guidance
            speaker = self._speaker
            mobile_server = self._mobile_server
            volume = self.audio_volume
            rate = self.audio_rate
            enabled = self.audio_enabled
        msg = 'AccessLens audio check confirmed.'
        ok = False
        if enabled and speaker is not None:
            try:
                ok = bool(speaker.speak(msg, urgency=0.5, priority=50, volume=volume, rate=rate))
            except Exception:
                ok = False
        if mobile_server is not None and mobile_server.is_connected():
            mobile_server.send_audio_command(msg, urgency=0.5, priority='MEDIUM')
        if guidance is not None:
            with self._lock:
                self._audio_status = guidance.status()
        return ok

    def _speak_on_demand(self, message: str, urgency: float = 0.6, priority: int = 80, category: str = 'MEDIUM', side=None):
        with self._lock:
            guidance = self._audio_guidance
            speaker = self._speaker
            mobile_server = self._mobile_server
            volume = self.audio_volume
            rate = self.audio_rate
            enabled = self.audio_enabled
        if enabled and speaker is not None and message:
            try:
                speaker.speak(
                    message,
                    urgency=urgency,
                    priority=priority,
                    volume=volume,
                    rate=rate,
                )
            except Exception:
                logger.exception('On-demand speech failed')
        if mobile_server is not None and mobile_server.is_connected() and message:
            try:
                mobile_server.send_audio_command(
                    message,
                    urgency=urgency,
                    side=side,
                    priority=category,
                )
            except Exception:
                logger.exception('On-demand mobile audio broadcast failed')
        if guidance is not None:
            try:
                status = guidance.status()
                with self._lock:
                    self._audio_status = status
            except Exception:
                pass

    def describe_current_scene(self) -> str:
        with self._lock:
            scene = self._scene
        msg = describe_scene(scene)
        side = scene.get('preferred_direction') if isinstance(scene, dict) else None
        self._speak_on_demand(msg, urgency=0.6, priority=80, category='MEDIUM', side=side)
        return msg

    def repeat_last_alert(self) -> str:
        with self._lock:
            audio_status = dict(self._audio_status)
            guidance = self._audio_guidance
        if guidance is not None:
            try:
                audio_status = guidance.status()
            except Exception:
                pass
        msg = (
            audio_status.get('last_spoken')
            or audio_status.get('last_alert')
            or 'No recent alert to repeat.'
        )
        self._speak_on_demand(msg, urgency=0.6, priority=80, category='MEDIUM')
        return msg

    def find_object(self, query: str) -> str:
        with self._lock:
            scene = self._scene
        msg = find_object_in_scene(scene, query)
        self._speak_on_demand(msg, urgency=0.6, priority=80, category='MEDIUM')
        return msg

    def read_visible_text(self) -> dict:
        with self._lock:
            raw = self._raw_frame.copy() if self._raw_frame is not None else None
        if raw is None:
            result = {
                'ok': False,
                'texts': [],
                'summary': 'No camera frame available yet.',
            }
        else:
            result = self._sign_reader.read_text(raw)
        self._speak_on_demand(result['summary'], urgency=0.6, priority=80, category='MEDIUM')
        return result

    def handle_api_control(self, payload: dict) -> dict:
        if not isinstance(payload, dict) or 'action' not in payload:
            raise ValueError('Control payload must specify an action')
        action = str(payload['action']).strip().lower()
        if action == 'pause':
            return {'ok': True, 'state': self.set_paused(True)}
        if action == 'resume':
            return {'ok': True, 'state': self.set_paused(False)}
        if action == 'mute':
            return {'ok': True, 'audio_status': self.set_audio_controls(enabled=False)}
        if action == 'unmute':
            return {'ok': True, 'audio_status': self.set_audio_controls(enabled=True)}
        if action == 'describe_scene':
            return {'ok': True, 'message': self.describe_current_scene()}
        if action == 'repeat_last':
            return {'ok': True, 'message': self.repeat_last_alert()}
        if action == 'find_object':
            query = str(payload.get('query') or '').strip()
            if not query:
                raise ValueError('find_object requires non-empty query')
            return {'ok': True, 'message': self.find_object(query)}
        if action == 'read_text':
            return {'ok': True, **self.read_visible_text()}
        if action == 'set_overlay':
            if 'mode' not in payload:
                raise ValueError('set_overlay requires mode')
            return {'ok': True, 'overlay_mode': self.set_overlay_mode(payload['mode'])}
        if action == 'set_conf':
            if 'conf' not in payload:
                raise ValueError('set_conf requires conf')
            return {'ok': True, **self.set_detection_controls(conf=float(payload['conf']))}
        if action == 'record_start':
            return {'ok': True, 'recording': self.set_recording(True)}
        if action == 'record_stop':
            return {'ok': True, 'recording': self.set_recording(False)}
        raise ValueError(f'Unsupported control action: {action}')

    def snapshot(self, include_frame=True):
        with self._lock:
            mjpeg_port = self._mjpeg_server.port if self._mjpeg_server is not None else None
            mobile_status = (
                self._mobile_server.status() if self._mobile_server is not None else {
                    'running': False,
                    'host': self.mobile_host,
                    'port': self.mobile_port,
                    'connected_clients': 0,
                    'gyro': {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0},
                }
            )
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
                'mjpeg_port': mjpeg_port,
                'device_status': dict(self._device_status),
                'telemetry': self._telemetry.to_dict(include_system=True),
                'overlay_mode': self.overlay_mode,
                'recording': self._recorder.status(),
                'mobile_status': mobile_status,
                'api_url': f'http://127.0.0.1:{mjpeg_port}' if mjpeg_port else None,
                'conf': self.conf,
            }

    def stop(self, timeout=5.0):
        self._stop_event.set()
        self._pause_event.clear()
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
