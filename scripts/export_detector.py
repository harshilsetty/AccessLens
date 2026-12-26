"""
AccessLens Detector Export Script (ONNX FP16 / TensorRT Engine)
Exports a trained YOLO .pt checkpoint to ONNX (or TensorRT .engine if TensorRT is installed)
for faster production edge deployment.

Example:
    python scripts/export_detector.py --weights models/accesslens_homeobjects_best.pt --format onnx --imgsz 640 --half
"""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export AccessLens YOLO detector to ONNX or TensorRT')
    parser.add_argument('--weights', default='models/accesslens_homeobjects_best.pt', help='Source .pt weights')
    parser.add_argument('--format', choices=('onnx', 'engine'), default='onnx', help='Export format')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--half', action='store_true', help='Export FP16 weights (requires CUDA)')
    parser.add_argument('--simplify', action='store_true', help='Simplify ONNX graph if onnxslim is installed')
    parser.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f'Weights not found: {weights_path}')

    use_half = bool(args.half and torch.cuda.is_available() and args.device != 'cpu')
    model = YOLO(str(weights_path))
    exported = model.export(
        format=args.format,
        imgsz=args.imgsz,
        half=use_half,
        simplify=args.simplify,
        device=args.device,
    )
    out_path = Path(str(exported))
    summary = {
        'source_weights': str(weights_path),
        'exported_path': str(out_path),
        'format': args.format,
        'imgsz': args.imgsz,
        'fp16': use_half,
        'size_mb': round(out_path.stat().st_size / (1024 * 1024), 2) if out_path.is_file() else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
