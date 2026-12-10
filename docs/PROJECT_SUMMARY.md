# AccessLens Project Summary

## Problem

AccessLens explores how a camera-based prototype can summarize nearby detected
objects and relative scene structure, then present concise visual and spoken
context. It is experimental assistive perception, not certified safe
navigation and not a replacement for a cane, guide dog, or other mobility aid.

## Foundation and architecture

AccessLens preserves the open-source
[AssistedVision repository](https://github.com/LNSHRIVAS/AssistedVision), its
Git history, and its MIT attribution (Copyright (c) 2025 Lakshminarayan
Shrivas). The validated architecture uses:

1. OpenCV webcam or local video capture.
2. Ultralytics YOLOv8n object detection.
3. Intel ISL MiDaS Small v2.1 relative inverse-depth estimation.
4. Existing Kalman tracking.
5. Three-zone spatial analysis, heuristic object risk, and obstacle-clear
   image-space corridor scores.
6. Context-aware alert prioritization and a bounded asynchronous TTS worker.
7. A Streamlit local dashboard showing the actual annotated frame, spatial
   scene, audio state, runtime status, and recent events.

MiDaS results are relative inverse depth, not metres. Corridors are comparative
image regions based on detected boxes, not semantic floor understanding or
verified walkable paths.

## Engineering contributions

- Stabilized YOLO output conversion and pinned-source/checkpoint MiDaS loading.
- Removed synthetic-depth fallbacks and misleading metric-distance decisions.
- Added modular zone/risk/corridor analysis and visual annotations.
- Added prioritized asynchronous audio policy, controls, deduplication, and
  bounded graceful shutdown.
- Added a background-owned dashboard runtime with webcam/video input, stop,
  restart, cleanup, status, and event history.
- Added dependency locking, test coverage, phase reports, and explicit
  third-party licensing caveats.

## Validation snapshot

- Windows 11, Python 3.11.9, Intel Core i5-12450HX, 15.7 GB RAM.
- CPU-only PyTorch; the host has an RTX 3050 6 GB, but CUDA was not tested.
- Real dashboard video smoke run: 79 frames, two detected objects in the
  displayed scene, MEDIUM heuristic risk, LEFT image-space candidate.
- Real webcam dashboard smoke run: 82 frames, CPU model status, detected-person
  scene update, a SAPI alert completed without backend error, clean Stop while
  speaking, and camera reopen after release.
- Windows SAPI dashboard alert completed without a backend error after a
  shutdown race was fixed; physical sound was not independently listened to.
- 54 automated tests passed; compilation and dependency consistency checks
  passed.
- A single warm-cache CPU run measured 14.043 frames/s through decode,
  detection, depth refresh, tracking, spatial analysis, and overlay. It is a
  one-clip smoke measurement, not a general performance claim.

Detailed evidence and methodology are in
[`PHASE_5_FINAL_VALIDATION_REPORT.md`](./PHASE_5_FINAL_VALIDATION_REPORT.md).

## Limitations and future work

The system has no calibrated metric depth, collision prediction, verified
walkable space, representative accuracy dataset, user study, or safety
certification. Audio needs a listener verification on the intended output
device. CUDA, mobile integration, long-duration operation, and accessibility
usability remain unvalidated. Ultralytics AGPL/Enterprise terms and model
checkpoint/data licenses need review before redistribution or deployment; see
[`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).

## Run

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
.\.venv\Scripts\python.exe -m pytest -q
```
