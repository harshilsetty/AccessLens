"""
AccessLens Detector Evaluation & Speed Benchmark Script
Measures Precision, Recall, F1, mAP@50, mAP@50-95, per-class AP, and RTX 3050 FP16 latency/FPS.

Example:
    python scripts/evaluate_detector.py --weights models/accesslens_homeobjects_best.pt --data HomeObjects-3K.yaml --imgsz 640
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from ultralytics import YOLO


def evaluate(weights: str, data: str, imgsz: int = 640, batch: int = 8, device: str | None = None) -> dict:
    dev = device or ('0' if torch.cuda.is_available() else 'cpu')
    model = YOLO(weights)
    val_res = model.val(
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=dev,
        split='val',
        verbose=False,
    )
    box = val_res.box
    precision = float(box.mp)
    recall = float(box.mr)
    map50 = float(box.map50)
    map50_95 = float(box.map)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Benchmark steady-state inference speed on 50 synthetic 640x480 frames
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    infer_dev = 'cuda:0' if torch.cuda.is_available() and dev != 'cpu' else 'cpu'
    infer_kwargs = {'imgsz': imgsz, 'device': infer_dev, 'verbose': False, 'conf': 0.20, 'iou': 0.5}
    if infer_dev.startswith('cuda'):
        infer_kwargs['quantize'] = 'fp16'
    for _ in range(5):
        model(dummy, **infer_kwargs)
    if infer_dev.startswith('cuda'):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        model(dummy, **infer_kwargs)
    if infer_dev.startswith('cuda'):
        torch.cuda.synchronize()
    mean_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    per_class = {}
    names = getattr(val_res, 'names', {}) or {}
    for idx, (a50, a95) in enumerate(zip(box.ap50, box.ap)):
        label = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
        per_class[str(label)] = {
            'mAP50': round(float(a50), 4),
            'mAP50_95': round(float(a95), 4),
        }

    return {
        'weights': str(weights),
        'data': str(data),
        'imgsz': imgsz,
        'device': infer_dev,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'mAP50': round(map50, 4),
        'mAP50_95': round(map50_95, 4),
        'mean_inference_ms': round(mean_ms, 2),
        'throughput_fps': round(1000.0 / max(1e-6, mean_ms), 1),
        'per_class': per_class,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate AccessLens YOLO detector accuracy & speed')
    parser.add_argument('--weights', required=True, help='Path to .pt weights')
    parser.add_argument('--data', default='HomeObjects-3K.yaml', help='Dataset YAML')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default=None)
    parser.add_argument('--output-json', default=None, help='Optional JSON output path')
    args = parser.parse_args(argv)

    result = evaluate(args.weights, args.data, imgsz=args.imgsz, batch=args.batch, device=args.device)
    print(json.dumps(result, indent=2))
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
