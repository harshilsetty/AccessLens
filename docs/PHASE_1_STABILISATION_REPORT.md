# AccessLens — Phase 1 Baseline Stabilisation

**Date:** 2026-12-08  
**Repository:** `C:\Users\HARSHIL SOMISETTY\HS\AccessLens`  
**Baseline commit:** `e53022774d5287b7b35441365fc51a786543d0c2` (`main`)

## Summary

The original pipeline now loads and runs YOLOv8n and MiDaS Small on actual webcam frames in the existing Windows `.venv`. Detection scalar conversion, MiDaS loading, and MiDaS input batching were fixed. MiDaS depth is explicitly treated as **relative inverse depth**, not metres. Distance/TTC and gap-width guidance based on the old fabricated metric conversion have been disabled.

The complete pipeline processed three actual webcam frames and wrote a three-frame output plus three JSONL log entries. This was an integration smoke test, not a navigation safety or accuracy evaluation.

## Changed files

- `.gitignore` — exclude project-local model source/checkpoint cache at `.cache/`.
- `requirements.txt` — pin the additional MiDaS dependency `timm==0.9.12`.
- `src/detection.py` — use scalar tensor `.item()`, select CUDA when available, and log/fallback to CPU after CUDA runtime errors.
- `src/depth.py` — load MiDaS reproducibly from pinned local source and checkpoint; validate SHA-256, output shape, and finite values; remove dummy depth fallback; use CPU fallback if CUDA initialization or inference fails.
- `src/main.py` — use relative inverse-depth only for a heuristic risk component, remove synthetic metre/step conversions, require explicitly calibrated `depth_m` for the standalone gap estimator, and disable gap advice in the live application until calibrated depth/FOV are available.
- `src/path_finder.py` — return no distance estimate from relative MiDaS output and remove metre-based wall proximity/step decisions.
- `src/risk.py` — treat input as normalized relative inverse depth and disable TTC without calibrated metric depth.
- `tests/test_detection.py`, `tests/test_depth.py`, `tests/test_tracking.py`, `tests/test_risk.py`, `tests/test_path_finder.py`, `tests/test_main.py` — add tests for scalar extraction, device fallback, depth output validation, tracking, relative-risk behavior, disabled metric TTC, and the absence of gap decisions from relative depth.
- `docs/THIRD_PARTY_NOTICES.md` — record the newly used MiDaS checkpoint/source and its EfficientNet/timm dependencies while retaining unresolved model licensing notes.

No original module or architecture was replaced. No commit or push was made.

## Exact dependency versions

Python is `3.11.9`. Relevant installed versions in `.venv`:

| Package | Version |
|---|---|
| torch | `2.15.0+cpu` |
| torchvision | `0.29.2+cpu` |
| ultralytics | `8.4.230` |
| opencv-python | `5.1.0.95` |
| NumPy | `2.4.6` |
| SciPy | `1.17.1` |
| timm | `0.9.12` |
| websockets | `17.4` |
| pyttsx3 | `2.99` |
| pytest | `9.2.0` |

`timm==0.9.12` is the only dependency added to `requirements.txt`; the upstream MiDaS environment's `timm==0.6.12` failed on Python 3.11 with a `dataclasses` mutable-default error. No broad dependency upgrade or CUDA package installation was performed.

## Ultralytics fix

- Installed version: `ultralytics==8.4.230`.
- The prior wrapper converted `box.conf.cpu().numpy()` and `box.cls.cpu().numpy()` directly with `float()`/`int()`. Ultralytics returns one-element tensors/arrays for individual boxes, which failed with `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
- The wrapper now uses `.item()` on each scalar tensor. Its original inference settings are preserved: `imgsz`, internal confidence `0.15`, IoU `0.5`, and the wrapper confidence filter.
- Device selection now uses `cuda:0` when `torch.cuda.is_available()` and otherwise CPU. A CUDA runtime failure is logged and retried on CPU; a CPU inference failure is still raised.
- On the available CPU-only PyTorch wheel, a live webcam frame produced one detection with class ID `0`; the fixed wrapper completed without the scalar conversion exception.

## MiDaS loading and output

### Why the original load failed

The original `torch.hub.load('intel-isl/MiDaS', ...)` prompted to trust the GitHub repository. In a non-interactive process, this was caught by `DepthEstimator` and silently caused fake depth values to be returned. Supplying Torch Hub's `trust_repo=True` was not sufficient here: its GitHub API validation returned HTTP 403 (rate limit), followed by a Torch Hub `KeyError: 'Authorization'`.

The local pinned-source method avoids the interactive/API path:

1. Clone MiDaS source at `454597711a62eabcbf7d1e89f3fb9f569051ac9b`.
2. Clone its nested EfficientNet implementation at `771ce082b2ce6d033f55b3d47c1f77389ad3c180`.
3. Load `midas_v21_small_256.pt` from the official MiDaS `v2_1` GitHub release. The loader verifies SHA-256 `70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca`.
4. Construct MiDaS Small from its pinned source with the downloaded full checkpoint and local EfficientNet source. All sources and weights are cached under the ignored project `.cache/` directory.
5. Any clone, checkpoint, load, or inference failure now raises an explicit error. There is no bounding-box-size or constant-array fallback.

The additional `timm` dependency is pinned because the MiDaS source imports it. `timm==0.9.12` was verified with the existing environment. The full MiDaS checkpoint loads its encoder weights, avoiding a separate ImageNet encoder-weight download.

### Actual inference evidence

YOLO and MiDaS were run on the **same live webcam frame**:

- Input frame: `(720, 1280, 3)`, BGR.
- YOLO device: CPU; one object detection returned.
- MiDaS device: CPU.
- Depth output: `(720, 1280)`, `float32`, all finite.
- Observed output range for that frame: approximately `83.90`–`688.54`.
- Median relative inverse-depth for the returned detection box: approximately `614.95`.

MiDaS Small's output is relative inverse depth/disparity: **larger values mean relatively closer surfaces**. This follows the pinned MiDaS source's non-negative depth head and the upstream [MiDaS ROS documentation](https://github.com/isl-org/MiDaS/blob/master/ros/README.md), which describes its output as inverse relative depth; the upstream [MiDaS README](https://github.com/isl-org/MiDaS/blob/master/README.md) distinguishes relative depth from metric estimation. It is not a calibrated distance, has no metre unit, and its values are not directly comparable between arbitrary frames or cameras. The observed value range above is a single-frame smoke-test observation, not a performance or accuracy measurement.

The original code also added an extra batch dimension even though MiDaS `small_transform` already returns a batched tensor. That produced a 5D tensor and failed at convolution. The wrapper now checks the transform's `[1, C, H, W]` shape and passes it directly to the model.

## Relative-depth decision changes

- Removed conversion of frame-normalized MiDaS output into a fabricated `0.5`–`5.0` metre range.
- The main pipeline stores `relative_depth` and uses a per-frame normalized relative score as one heuristic risk input, with bounding-box size and vertical position. If the frame depth range is constant, risk is based on the remaining terms.
- Removed “within 1m/3m,” estimated step-count, and metre-based critical-obstacle decisions.
- `PathFinder.detect_wall_ahead` now returns only its relative-structure obstruction result and `None` for distance. Its path message no longer reports metres or step counts.
- `compute_ttc` returns `None` until calibrated metric depth and motion units are available.
- The runtime does not call gap-width estimation. The experimental helper requires objects with calibrated `depth_m` and calibrated camera FOV; MiDaS relative depth alone returns no candidate gaps. No physical gap or passability claim is made.

The retained risk score, floor segmentation, relative-depth wall heuristics, and directional messages are uncalibrated research heuristics. They are not validated navigation or collision-safety decisions.

## Hardware and execution results

- GPU detected by the host: NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB VRAM; NVIDIA driver `581.86`, NVIDIA-SMI reports CUDA compatibility `13.0`.
- Installed PyTorch is CPU-only (`2.15.0+cpu`), so `torch.cuda.is_available()` is `False`. Both models were actually exercised on CPU. CUDA inference/fallback on this GPU remains **unverified**; code selects CUDA when a CUDA-enabled PyTorch build is installed and logs/retries CPU on a CUDA runtime error.
- Webcam `0` opened via OpenCV/MSMF and returned 720×1280 frames.
- End-to-end `main.process()` smoke test used three actual webcam frames with finite capture termination: three frames processed, three output MP4 frames written, and three JSONL entries produced. Tracked-object counts in those entries were `[0, 1, 1]`. TTS was stubbed for this finite integration check; Windows PowerShell SAPI's initialization test had passed in Phase 0.
- The test makes no claim about real-time speed, detection accuracy, safe path selection, or user outcomes.
- Mobile WebSocket, gyroscope, phone speech, long-duration webcam operation, and arbitrary user video were not end-to-end tested.

## Automated tests

Run from the project root:

```powershell
Set-Location 'C:\Users\HARSHIL SOMISETTY\HS\AccessLens'
.\.venv\Scripts\python.exe -m pytest -q
```

Result: **11 passed** (including added unit tests for the updated detection, depth post-processing, tracker, risk, and depth-to-gap/wall boundaries).

Python compile check also passed:

```powershell
.\.venv\Scripts\python.exe -m compileall -q src tests
```

## Launch command

From `C:\Users\HARSHIL SOMISETTY\HS\AccessLens`:

```powershell
.\.venv\Scripts\python.exe src\main.py --camera 0 --yolo yolov8n.pt --output output\webcam_output.mp4 --imgsz 320 --skip_depth 3 --process_every 1
```

For a video file:

```powershell
.\.venv\Scripts\python.exe src\main.py --video data\myvideo.mp4 --yolo yolov8n.pt --output output\result.mp4 --imgsz 320 --skip_depth 3 --process_every 1 --no-show
```

The first MiDaS startup requires Git and network access to clone the two pinned source revisions and download the checkpoint. YOLO weights must also be present locally or downloaded by Ultralytics. On subsequent runs, the project `.cache/` is reused.

## Remaining limitations and failures

1. GPU execution was not tested because the existing environment contains CPU-only PyTorch despite the NVIDIA GPU.
2. Metric distance, time-to-collision, physically accurate gap width, and passability remain unavailable. Gap recommendations are disabled.
3. Detection classes are still not retained by the tracker/main object construction; this phase did not redesign tracking.
4. Path/floor/wall heuristics have no validation dataset and can produce false positives/negatives.
5. The mobile WebSocket server may need compatibility verification with installed `websockets==17.4`; no phone client was available.
6. Torch/JIT deprecation warnings appear while loading the pinned upstream MiDaS implementation.
7. Ultralytics AGPL/Enterprise obligations, YOLO checkpoint terms, and MiDaS checkpoint/training-data terms remain separate legal review items. See `docs/THIRD_PARTY_NOTICES.md`.
8. No real-world navigation safety claim, benchmark, FPS, accuracy, or human-subject result was established.

## Next phase gate

Do not expand features until a CUDA-enabled environment is optionally validated, representative recorded test clips are available, and calibrated camera/depth ground truth is collected. Any future navigation behavior requires explicit evaluation and must remain clearly marked experimental until independently validated.
