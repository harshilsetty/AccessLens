"""
AccessLens CLI Entrypoint
Usage:
    python src/main.py --video data/demo.mp4 --yolo yolov8n.pt --output outputs/out.mp4
    python src/main.py --camera 0 --yolo yolov8n.pt --output outputs/out.mp4
    python src/main.py --camera rtsp://user:pass@ip:554/stream --mobile
"""
import argparse
import dataclasses
import inspect
import json
import logging
import math
import os
from pathlib import Path
import socket
import sys
import time

import cv2

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    from .audio_guidance import AudioConfig, AudioGuidance, MobileSpeechSink
    from .config import load_config
    from .depth import DepthEstimator
    from .detection import YoloDetector
    from .logging_config import configure_logging
    from .mobile_server import MobileServer
    from .spatial import SpatialConfig, SpatialIntelligence
    from .tracker import TrackerManager
    from .tts import TTSWorker
    from .utils import iou
    from .viz import draw_overlay
except ImportError:
    from audio_guidance import AudioConfig, AudioGuidance, MobileSpeechSink
    from config import load_config
    from depth import DepthEstimator
    from detection import YoloDetector
    from logging_config import configure_logging
    from mobile_server import MobileServer
    from spatial import SpatialConfig, SpatialIntelligence
    from tracker import TrackerManager
    from tts import TTSWorker
    try:
        from src.utils import iou
    except ImportError:
        from utils import iou
    from viz import draw_overlay


logger = logging.getLogger(__name__)


def _call_factory(factory, **kwargs):
    try:
        sig = inspect.signature(factory)
        params = sig.parameters.values()
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
            return factory(**kwargs)
        accepted = {
            p.name for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        return factory(**{k: v for k, v in kwargs.items() if k in accepted})
    except (TypeError, ValueError):
        return factory(**kwargs)


def calculate_gap_width(obj1, obj2, frame_width, camera_fov=60):
    """Estimate gap geometry from calibrated metric depth and camera field of view."""
    obj1_center_x = (obj1['bbox'][0] + obj1['bbox'][2]) / 2
    obj2_center_x = (obj2['bbox'][0] + obj2['bbox'][2]) / 2
    obj1_depth = obj1['depth_m']
    obj2_depth = obj2['depth_m']

    degrees_per_pixel = camera_fov / frame_width
    pixel_separation = abs(obj2_center_x - obj1_center_x)
    angle_separation = pixel_separation * degrees_per_pixel
    angle_rad = math.radians(angle_separation)

    depth_diff = abs(obj1_depth - obj2_depth)
    avg_depth = (obj1_depth + obj2_depth) / 2
    is_perpendicular = depth_diff < (avg_depth * 0.2)

    if is_perpendicular:
        gap_width = 2 * avg_depth * math.tan(angle_rad / 2)
    else:
        gap_width_squared = obj1_depth**2 + obj2_depth**2 - 2 * obj1_depth * obj2_depth * math.cos(angle_rad)
        gap_width = math.sqrt(max(0, gap_width_squared))
        projection_factor = min(obj1_depth, obj2_depth) / max(obj1_depth, obj2_depth)
        gap_width *= projection_factor

    return gap_width, angle_separation, is_perpendicular


def find_passable_gaps(objs, frame_width, min_gap_width=0.6):
    """Estimate gaps only for objects with calibrated ``depth_m`` measurements."""
    if len(objs) < 2:
        return []

    sorted_objs = sorted(objs, key=lambda o: (o['bbox'][0] + o['bbox'][2]) / 2)
    passable_gaps = []

    for i in range(len(sorted_objs) - 1):
        left_obj = sorted_objs[i]
        right_obj = sorted_objs[i + 1]
        if 'depth_m' not in left_obj or 'depth_m' not in right_obj:
            continue

        gap_width, gap_angle, is_perpendicular = calculate_gap_width(
            left_obj, right_obj, frame_width
        )
        if gap_width >= min_gap_width:
            left_center_x = (left_obj['bbox'][0] + left_obj['bbox'][2]) / 2
            right_center_x = (right_obj['bbox'][0] + right_obj['bbox'][2]) / 2
            gap_center_x = (left_center_x + right_center_x) / 2
            position_ratio = gap_center_x / frame_width

            if position_ratio < 0.08:
                clock_pos = "9 o'clock"
            elif position_ratio < 0.25:
                clock_pos = "10 o'clock"
            elif position_ratio < 0.42:
                clock_pos = "11 o'clock"
            elif position_ratio < 0.58:
                clock_pos = "12 o'clock"
            elif position_ratio < 0.75:
                clock_pos = "1 o'clock"
            elif position_ratio < 0.92:
                clock_pos = "2 o'clock"
            else:
                clock_pos = "3 o'clock"

            confidence = min(1.0, (gap_width - min_gap_width) / min_gap_width)
            passable_gaps.append({
                'left_obj': left_obj,
                'right_obj': right_obj,
                'width': gap_width,
                'angle': gap_angle,
                'is_perpendicular': is_perpendicular,
                'direction': clock_pos,
                'confidence': confidence,
                'avg_depth': (left_obj['depth_m'] + right_obj['depth_m']) / 2,
            })

    passable_gaps.sort(key=lambda g: (g['confidence'], -g['avg_depth']), reverse=True)
    return passable_gaps


def get_relative_direction(current_heading, target_direction):
    """Calculate relative direction from current heading to target."""
    clock_to_deg = {
        12: 0, 1: 30, 2: 60, 3: 90, 4: 120, 5: 150,
        6: 180, 7: 210, 8: 240, 9: 270, 10: 300, 11: 330,
    }
    current_deg = clock_to_deg.get(current_heading, 0)
    target_deg = clock_to_deg.get(target_direction, 0)
    diff = (target_deg - current_deg) % 360
    if diff > 180:
        diff -= 360

    if abs(diff) < 15:
        return 'straight'
    elif -45 < diff < -15:
        return 'slight left'
    elif -90 < diff <= -45:
        return 'left'
    elif diff <= -90:
        return 'hard left'
    elif 15 < diff < 45:
        return 'slight right'
    elif 45 <= diff < 90:
        return 'right'
    else:
        return 'hard right'


def process(
    video_source,
    yolo_weights,
    output_path,
    imgsz=320,
    skip_depth=10,
    no_show=False,
    use_mobile=False,
    process_every=1,
    speech_enabled=True,
    speech_volume=100,
    speech_rate=0,
    audio_worker=None,
    conf=0.20,
    device='auto',
    precision='fp16',
    overlay_mode='spatial',
    spatial_config=None,
):
    if skip_depth < 1 or process_every < 1:
        raise ValueError('skip_depth and process_every must be positive')

    mobile_server = None
    cap = None
    writer = None
    logf = None
    speaker = audio_worker
    try:
        det = _call_factory(
            YoloDetector,
            weights=yolo_weights,
            imgsz=imgsz,
            conf=conf,
            device=device,
            precision=precision,
        )
        tracker = _call_factory(TrackerManager, iou_threshold=0.25, max_age=20)
        depth = _call_factory(DepthEstimator, device=None if device == 'auto' else device)
        spatial_engine = _call_factory(SpatialIntelligence, config=spatial_config or SpatialConfig())

        if use_mobile:
            mobile_server = MobileServer(host='0.0.0.0', port=8765)
            mobile_server.start()
            local_ip = socket.gethostbyname(socket.gethostname())
            logger.info('Mobile WebSocket Server listening at ws://%s:%s', local_ip, mobile_server.actual_port)

        if isinstance(video_source, int) or str(video_source).isdigit():
            cap = cv2.VideoCapture(int(video_source))
        else:
            cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open video source: {video_source}')

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        output_dir = os.path.dirname(output_path) or '.'
        os.makedirs(output_dir, exist_ok=True)
        out_width = width * 2 if overlay_mode == 'split' else width
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (out_width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f'Cannot open video output: {output_path}')
        logf = open(os.path.join(output_dir, 'output_log.jsonl'), 'w', encoding='utf-8')

        if speaker is None:
            speaker = (
                MobileSpeechSink(mobile_server)
                if use_mobile
                else TTSWorker()
            )
        audio_guidance = AudioGuidance(
            speaker,
            AudioConfig(
                enabled=speech_enabled,
                volume=speech_volume,
                rate=speech_rate,
            ),
        )

        frame_idx = 0
        last_objs = []
        last_depth_map = None
        last_spatial = None
        try:
            sig = inspect.signature(spatial_engine.analyze)
            supports_tracks = 'tracks' in sig.parameters
        except (TypeError, ValueError):
            supports_tracks = False

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            started_at = time.time()

            if frame_idx % process_every == 0 or last_spatial is None:
                detections = det.detect(frame)
                if frame_idx % skip_depth == 0 or last_depth_map is None:
                    last_depth_map = depth.estimate(frame, [])
                tracks = tracker.update(detections, frame_idx)
                sp_kwargs = {'class_names': det.model.names}
                if supports_tracks:
                    sp_kwargs['tracks'] = tracks
                last_spatial = spatial_engine.analyze(
                    frame.shape,
                    detections,
                    last_depth_map,
                    **sp_kwargs,
                )
                used_track_ids = set()
                last_objs = []
                for spatial_obj in last_spatial['objects']:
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
                        track_id if track_id is not None
                        else spatial_obj['detection_index']
                    )
                    spatial_obj['risk'] = spatial_obj['risk_score']
                    spatial_obj['class'] = spatial_obj['class_id']
                    spatial_obj['polygon'] = None
                    spatial_obj['ttc'] = None
                    last_objs.append(spatial_obj)

            alert = audio_guidance.submit(last_spatial)
            audio_status = audio_guidance.status()
            visualization = draw_overlay(
                frame,
                last_objs,
                spatial=last_spatial,
                audio_status=audio_status,
                overlay_mode=overlay_mode,
                depth_map=last_depth_map,
            )
            writer.write(visualization)
            if not no_show:
                cv2.imshow('AccessLens - Spatial Perception', visualization)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('m'):
                    audio_guidance.set_enabled(
                        not audio_guidance.status()['enabled']
                    )
                    audio_status = audio_guidance.status()
                    logger.info('Audio state changed to %s', audio_status['state'].lower())

            log_entry = {
                'frame': frame_idx,
                'objects': last_objs,
                'spatial': last_spatial,
                'audio_alert': alert,
                'audio_status': audio_status,
            }
            if use_mobile and mobile_server and mobile_server.is_connected():
                log_entry['gyro'] = mobile_server.get_gyro_average()
            logf.write(json.dumps(log_entry) + '\n')

            if frame_idx % 30 == 0:
                logger.info(
                    'Frame %d processed in %.3fs (objects=%d, audio=%s)',
                    frame_idx,
                    time.time() - started_at,
                    len(last_objs),
                    audio_status['state'],
                )
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if logf is not None:
            logf.close()
        if speaker is not None and hasattr(speaker, 'stop'):
            speaker.stop()
        if mobile_server is not None:
            mobile_server.stop()
        cv2.destroyAllWindows()
        if output_path:
            logger.info('Finished. Output written to %s', output_path)


def cli(argv=None):
    parser = argparse.ArgumentParser(description='AccessLens Spatial Perception CLI')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--video', help='Path to video file')
    group.add_argument('--camera', help='Camera index (0) or IP/RTSP URL')
    parser.add_argument('--config', default=None, help='Optional YAML config file override')
    parser.add_argument('--yolo', default=None, help='YOLOv8 weights path')
    parser.add_argument('--output', default='outputs/out.mp4', help='Output video path')
    parser.add_argument('--imgsz', type=int, default=None, help='YOLO inference size')
    parser.add_argument('--conf', type=float, default=None, help='Detection confidence threshold')
    parser.add_argument('--device', default=None, help='Compute device (auto, cuda:0, cpu)')
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default=None)
    parser.add_argument('--overlay-mode', choices=('spatial', 'depth', 'split', 'minimal'), default=None)
    parser.add_argument('--skip_depth', type=int, default=None)
    parser.add_argument('--process_every', type=int, default=None)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--mobile', action='store_true', help='Enable mobile companion WebSocket server')
    parser.add_argument('--no-speech', action='store_true', help='Start muted; press M to toggle')
    parser.add_argument('--speech-volume', type=int, default=None)
    parser.add_argument('--speech-rate', type=int, default=None)
    parser.add_argument('--json-logs', action='store_true', help='Emit structured JSON logs')
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    log_cfg = (
        dataclasses.replace(cfg.logging, json_format=True)
        if args.json_logs else cfg.logging
    )
    configure_logging(log_cfg, force=True)

    video_source = args.video if args.video else args.camera
    process(
        video_source,
        args.yolo or cfg.pipeline.yolo_weights,
        args.output,
        imgsz=args.imgsz if args.imgsz is not None else cfg.pipeline.imgsz,
        skip_depth=args.skip_depth if args.skip_depth is not None else cfg.pipeline.skip_depth,
        no_show=args.no_show,
        use_mobile=args.mobile,
        process_every=args.process_every if args.process_every is not None else cfg.pipeline.process_every,
        speech_enabled=False if args.no_speech else cfg.audio.enabled,
        speech_volume=args.speech_volume if args.speech_volume is not None else cfg.audio.volume,
        speech_rate=args.speech_rate if args.speech_rate is not None else cfg.audio.rate,
        conf=args.conf if args.conf is not None else cfg.pipeline.conf,
        device=args.device or cfg.pipeline.device,
        precision=args.precision or cfg.pipeline.precision,
        overlay_mode=args.overlay_mode or cfg.pipeline.overlay_mode,
        spatial_config=cfg.spatial,
    )


if __name__ == '__main__':
    cli()
