"""
AccessLens Field-Safety Robustness Stress Test
Evaluates detector stability and latency under challenging real-world visual conditions:
- Clean baseline
- Low-light (darkened indoor corridor)
- Motion blur (walking head movement)
- Bright glare / overexposure

Example:
    python scripts/stress_test_robustness.py --weights models/accesslens_homeobjects_best.pt --video .cache/phase1_webcam_smoke.mp4
"""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from detection import YoloDetector  # noqa: E402


def apply_low_light(frame):
    return np.clip(frame.astype(np.float32) * 0.32, 0, 255).astype(np.uint8)


def apply_motion_blur(frame, ksize=11):
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / ksize
    return cv2.filter2D(frame, -1, kernel)


def apply_glare(frame):
    return np.clip(frame.astype(np.float32) * 1.45 + 45.0, 0, 255).astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Stress test AccessLens detector under adverse conditions')
    parser.add_argument('--weights', default='models/accesslens_homeobjects_best.pt')
    parser.add_argument('--video', default='.cache/phase1_webcam_smoke.mp4')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--frames', type=int, default=20)
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    frames = []
    while len(frames) < args.frames:
        ok, frm = cap.read()
        if not ok:
            break
        frames.append(frm)
    cap.release()
    if not frames:
        raise RuntimeError(f'No frames read from {args.video}')

    det = YoloDetector(weights=args.weights, imgsz=args.imgsz, conf=0.25, warmup=True)
    conditions = {
        'clean': lambda f: f,
        'low_light': apply_low_light,
        'motion_blur': apply_motion_blur,
        'glare': apply_glare,
    }
    report = {'weights': args.weights, 'device': det.device, 'frames': len(frames), 'conditions': {}}
    for name, fn in conditions.items():
        total_dets = 0
        t0 = time.perf_counter()
        for f in frames:
            res = det.detect(fn(f))
            total_dets += len(res)
        ms = ((time.perf_counter() - t0) / len(frames)) * 1000.0
        report['conditions'][name] = {
            'total_detections': total_dets,
            'avg_detections_per_frame': round(total_dets / len(frames), 2),
            'mean_ms': round(ms, 2),
            'fps': round(1000.0 / max(1e-6, ms), 1),
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
