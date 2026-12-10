"""
Usage:
    python main.py --video ../data/demo.mp4 --yolo yolov8n.pt --output output/out.mp4
    python main.py --camera 0 --yolo yolov8n.pt --output output/out.mp4
    python main.py --camera http://192.168.1.100:8080/video --yolo yolov8n.pt --mobile
demo video at ../data/demo.mp4 (or pass --video).
Use --camera for webcam (0) or IP camera URL.
Use --mobile flag to enable mobile companion app for audio/gyro.
"""
import os, sys, argparse, time, json
sys.path.append(os.path.dirname(__file__))
from detection import YoloDetector
from tracker import TrackerManager
from depth import DepthEstimator
from spatial import SpatialIntelligence
from audio_guidance import AudioConfig, AudioGuidance, MobileSpeechSink
from utils import iou
from viz import draw_overlay
from tts import TTSWorker
from mobile_server import MobileServer
import cv2
import math

def calculate_gap_width(obj1, obj2, frame_width, camera_fov=60):
    """
    Estimate gap geometry from calibrated metric depth and camera field of view.
    
    Args:
        obj1, obj2: Objects with 'bbox' and calibrated 'depth_m' values
        frame_width: Width of the frame in pixels
        camera_fov: Calibrated horizontal camera field of view in degrees
    
    Returns:
        gap_width: Geometric estimate in meters; not a safety guarantee
        gap_angle: Angle between objects in degrees
        is_perpendicular: True if objects are roughly perpendicular to user

    MiDaS relative inverse depth is not a valid input. The application does not
    currently have calibrated metric depth or camera intrinsics, so it does not
    use this experimental estimate for guidance.
    """
    # Get object centers and depths
    obj1_center_x = (obj1['bbox'][0] + obj1['bbox'][2]) / 2
    obj2_center_x = (obj2['bbox'][0] + obj2['bbox'][2]) / 2
    obj1_depth = obj1['depth_m']
    obj2_depth = obj2['depth_m']
    
    # Calculate horizontal angle between objects
    # Each pixel represents (FOV / frame_width) degrees
    degrees_per_pixel = camera_fov / frame_width
    pixel_separation = abs(obj2_center_x - obj1_center_x)
    angle_separation = pixel_separation * degrees_per_pixel
    
    # Convert to radians for calculation
    angle_rad = math.radians(angle_separation)
    
    # Case 1: Objects at similar depth (perpendicular - easy case)
    depth_diff = abs(obj1_depth - obj2_depth)
    avg_depth = (obj1_depth + obj2_depth) / 2
    
    is_perpendicular = depth_diff < (avg_depth * 0.2)  # Within 20% depth difference
    
    if is_perpendicular:
        # Simple calculation: gap = depth * tan(angle)
        # Using average depth since they're roughly at same distance
        gap_width = 2 * avg_depth * math.tan(angle_rad / 2)
    else:
        # Case 2: Objects at different depths (angled gap)
        # Use law of cosines to find actual gap distance
        # Gap forms a triangle with user: d1, d2, gap
        # gap² = d1² + d2² - 2*d1*d2*cos(angle)
        gap_width_squared = obj1_depth**2 + obj2_depth**2 - 2*obj1_depth*obj2_depth*math.cos(angle_rad)
        gap_width = math.sqrt(max(0, gap_width_squared))
        
        # Adjust for projection angle - gap might be angled toward/away from user
        # If one object is much closer, the passable width is reduced
        projection_factor = min(obj1_depth, obj2_depth) / max(obj1_depth, obj2_depth)
        gap_width *= projection_factor
    
    return gap_width, angle_separation, is_perpendicular

def find_passable_gaps(objs, frame_width, min_gap_width=0.6):
    """
    Estimate gaps only for objects with calibrated ``depth_m`` measurements.
    
    Args:
        objs: List of detected objects with bbox, depth, and position
        frame_width: Width of the frame in pixels
        min_gap_width: Candidate minimum width in meters
    
    Returns:
        List of passable gaps with properties: {left_obj, right_obj, width, angle, direction}
    """
    if len(objs) < 2:
        return []
    
    # Sort objects by horizontal position (left to right)
    sorted_objs = sorted(objs, key=lambda o: (o['bbox'][0] + o['bbox'][2]) / 2)
    
    passable_gaps = []
    
    # Check consecutive objects for gaps
    for i in range(len(sorted_objs) - 1):
        left_obj = sorted_objs[i]
        right_obj = sorted_objs[i + 1]
        
        # Relative MiDaS inverse depth cannot establish metric range or width.
        if 'depth_m' not in left_obj or 'depth_m' not in right_obj:
            continue
        
        # Calculate gap width
        gap_width, gap_angle, is_perpendicular = calculate_gap_width(
            left_obj, right_obj, frame_width
        )
        
        # Check if gap is passable
        if gap_width >= min_gap_width:
            # Calculate gap center position (clock position)
            left_center_x = (left_obj['bbox'][0] + left_obj['bbox'][2]) / 2
            right_center_x = (right_obj['bbox'][0] + right_obj['bbox'][2]) / 2
            gap_center_x = (left_center_x + right_center_x) / 2
            position_ratio = gap_center_x / frame_width
            
            # Convert to clock position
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
            
            # Calculate confidence based on gap width margin
            confidence = min(1.0, (gap_width - min_gap_width) / min_gap_width)
            
            passable_gaps.append({
                'left_obj': left_obj,
                'right_obj': right_obj,
                'width': gap_width,
                'angle': gap_angle,
                'is_perpendicular': is_perpendicular,
                'direction': clock_pos,
                'confidence': confidence,
                'avg_depth': (left_obj['depth_m'] + right_obj['depth_m']) / 2
            })
    
    # Sort by confidence (wider gaps first) and closeness
    passable_gaps.sort(key=lambda g: (g['confidence'], -g['avg_depth']), reverse=True)
    
    return passable_gaps

def get_relative_direction(current_heading, target_direction):
    """Calculate relative direction from current heading to target.
    Returns 'straight', 'slight left', 'left', 'hard left', 'slight right', 'right', 'hard right'"""
    # Convert clock positions to degrees (12=0, 3=90, 6=180, 9=270)
    clock_to_deg = {12: 0, 1: 30, 2: 60, 3: 90, 4: 120, 5: 150, 
                    6: 180, 7: 210, 8: 240, 9: 270, 10: 300, 11: 330}
    
    current_deg = clock_to_deg.get(current_heading, 0)
    target_deg = clock_to_deg.get(target_direction, 0)
    
    # Calculate shortest angular difference
    diff = (target_deg - current_deg) % 360
    if diff > 180:
        diff -= 360
    
    # Categorize the turn
    if abs(diff) < 15:
        return "straight"
    elif -45 < diff < -15:
        return "slight left"
    elif -90 < diff <= -45:
        return "left"
    elif diff <= -90:
        return "hard left"
    elif 15 < diff < 45:
        return "slight right"
    elif 45 <= diff < 90:
        return "right"
    else:
        return "hard right"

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
):
    if skip_depth < 1 or process_every < 1:
        raise ValueError('skip_depth and process_every must be positive')

    mobile_server = None
    cap = None
    writer = None
    logf = None
    speaker = audio_worker
    try:
        det = YoloDetector(weights=yolo_weights, imgsz=imgsz, conf=0.20)
        tracker = TrackerManager(iou_threshold=0.25, max_age=20)
        depth = DepthEstimator()
        spatial_engine = SpatialIntelligence()

        if use_mobile:
            mobile_server = MobileServer(host='0.0.0.0', port=8765)
            mobile_server.start()
            import socket

            local_ip = socket.gethostbyname(socket.gethostname())
            print(f"\n*** Mobile Server Started ***")
            print(f"Connect your phone to: http://{local_ip}:8000/mobile.html")
            print(f"WebSocket: ws://{local_ip}:8765")
            print(f"Waiting for mobile connection...\n")
            time.sleep(2)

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
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height),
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
                last_spatial = spatial_engine.analyze(
                    frame.shape,
                    detections,
                    last_depth_map,
                    class_names=det.model.names,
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
            )
            writer.write(visualization)
            if not no_show:
                cv2.imshow('AccessLens ? Experimental Perception', visualization)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('m'):
                    audio_guidance.set_enabled(
                        not audio_guidance.status()['enabled']
                    )
                    audio_status = audio_guidance.status()
                    print(f"[AUDIO] Speech {audio_status['state'].lower()}")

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
                print(
                    f'Frame {frame_idx} processed in '
                    f'{time.time() - started_at:.3f}s, '
                    f'objects={len(last_objs)}, audio={audio_status["state"]}'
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
            print('Finished. Output at', output_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--video', help='Path to video file')
    group.add_argument('--camera', help='Camera index (0) or IP camera URL (http://...)')
    parser.add_argument('--yolo', default='yolov8n.pt')
    parser.add_argument('--output', default='output/out.mp4')
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--skip_depth', type=int, default=3)
    parser.add_argument('--process_every', type=int, default=1, help='Process every Nth frame (1=all, 2=every 2nd, 3=every 3rd, etc.)')
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--mobile', action='store_true', help='Enable mobile companion app for audio/gyro')
    parser.add_argument(
        '--no-speech',
        action='store_true',
        help='Start muted; press M in the preview window to unmute',
    )
    parser.add_argument(
        '--speech-volume',
        type=int,
        default=100,
        help='Speech volume from 0 to 100 (default: 100)',
    )
    parser.add_argument(
        '--speech-rate',
        type=int,
        default=0,
        help='Speech rate adjustment from -10 (slower) to 10 (faster)',
    )
    args = parser.parse_args()
    
    video_source = args.video if args.video else args.camera
    process(
        video_source,
        args.yolo,
        args.output,
        imgsz=args.imgsz,
        skip_depth=args.skip_depth,
        no_show=args.no_show,
        use_mobile=args.mobile,
        process_every=args.process_every,
        speech_enabled=not args.no_speech,
        speech_volume=args.speech_volume,
        speech_rate=args.speech_rate,
    )
