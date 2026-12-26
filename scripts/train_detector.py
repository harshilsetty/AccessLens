"""
AccessLens GPU Model Fine-Tuning Pipeline
Trains / fine-tunes a YOLOv8 or YOLO11 detector on an obstacle dataset using CUDA AMP (FP16),
cosine learning-rate decay, and strong augmentations, then exports the best weights and
structured evaluation metrics.

Example:
    python scripts/train_detector.py --model yolo11s.pt --data HomeObjects-3K.yaml --epochs 25 --imgsz 640 --batch 8
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def extract_metrics(val_results) -> dict:
    box = getattr(val_results, 'box', None)
    precision = float(getattr(box, 'mp', 0.0)) if box is not None else 0.0
    recall = float(getattr(box, 'mr', 0.0)) if box is not None else 0.0
    map50 = float(getattr(box, 'map50', 0.0)) if box is not None else 0.0
    map50_95 = float(getattr(box, 'map', 0.0)) if box is not None else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class = {}
    names = getattr(val_results, 'names', {}) or {}
    ap50_arr = getattr(box, 'ap50', None) if box is not None else None
    ap_arr = getattr(box, 'ap', None) if box is not None else None
    if ap50_arr is not None and ap_arr is not None:
        for idx, (a50, a95) in enumerate(zip(ap50_arr, ap_arr)):
            label = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
            per_class[str(label)] = {
                'mAP50': round(float(a50), 4),
                'mAP50_95': round(float(a95), 4),
            }

    return {
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'mAP50': round(map50, 4),
        'mAP50_95': round(map50_95, 4),
        'per_class': per_class,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fine-tune AccessLens YOLO detector on GPU')
    parser.add_argument('--model', default='yolo11s.pt', help='Base pretrained weights (e.g. yolo11s.pt, yolov8s.pt)')
    parser.add_argument('--data', default='HomeObjects-3K.yaml', help='Ultralytics dataset YAML or local dataset.yaml')
    parser.add_argument('--epochs', type=int, default=25, help='Number of training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Training & validation image size')
    parser.add_argument('--batch', type=int, default=8, help='Batch size (8 is safe for 6GB VRAM @ 640px)')
    parser.add_argument('--workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--lr0', type=float, default=0.002, help='Initial learning rate')
    parser.add_argument('--hsv-v', type=float, default=0.4, help='HSV value (brightness/low-light) augmentation')
    parser.add_argument('--copy-paste', type=float, default=0.0, help='Copy-paste augmentation probability')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--name', default='accesslens_homeobjects', help='Run name under runs/train')
    parser.add_argument('--resume', action='store_true', help='Resume training from --model checkpoint (e.g. last.pt)')
    parser.add_argument(
        '--export-path',
        default=str(PROJECT_ROOT / 'models' / 'accesslens_homeobjects_best.pt'),
        help='Destination path for best trained checkpoint',
    )
    args = parser.parse_args(argv)

    print(f'[AccessLens Train] PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'[AccessLens Train] GPU: {torch.cuda.get_device_name(0)}')

    model = YOLO(args.model)
    if args.resume:
        train_results = model.train(resume=True)
    else:
        train_results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            optimizer='AdamW',
            lr0=args.lr0,
            lrf=0.01,
            cos_lr=True,
            warmup_epochs=3.0,
            weight_decay=0.0005,
            amp=True,
            patience=args.patience,
            mosaic=1.0,
            mixup=0.1,
            copy_paste=args.copy_paste,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=args.hsv_v,
            fliplr=0.5,
            close_mosaic=max(1, min(10, args.epochs // 3)),
            project=str(PROJECT_ROOT / 'runs' / 'train'),
            name=args.name,
            exist_ok=True,
            plots=True,
            verbose=True,
        )

    save_dir = Path(getattr(train_results, 'save_dir', PROJECT_ROOT / 'runs' / 'train' / args.name))
    best_weights = save_dir / 'weights' / 'best.pt'
    if not best_weights.is_file():
        raise FileNotFoundError(f'Expected best weights not found at {best_weights}')

    export_dest = Path(args.export_path)
    export_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, export_dest)

    best_model = YOLO(str(export_dest))
    val_results = best_model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split='val',
        verbose=False,
    )
    metrics = extract_metrics(val_results)
    report = {
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'base_model': args.model,
        'dataset': args.data,
        'epochs': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'device': args.device,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'run_dir': str(save_dir),
        'exported_weights': str(export_dest),
        'metrics': metrics,
    }
    report_path = export_dest.with_suffix('.metrics.json')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\n=== TRAINING COMPLETE ===')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
