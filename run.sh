#!/usr/bin/env bash
set -euo pipefail

VIDEO=${1:-data/demo.mp4}
YOLO=${2:-yolov8n.pt}
OUT=${3:-outputs/out.mp4}

python3 src/main.py --config config/default.yaml --video "$VIDEO" --yolo "$YOLO" --output "$OUT" --no-show
