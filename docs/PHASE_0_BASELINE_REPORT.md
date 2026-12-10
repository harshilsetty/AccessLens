# AccessLens — Phase 0 Technical Baseline Report

**Report date:** 2026-12-07  
**Original project:** [AssistedVision](https://github.com/LNSHRIVAS/AssistedVision)  
**Local destination:** `C:\Users\HARSHIL SOMISETTY\HS\AccessLens`

## 1. Repository acquisition

- Git was available: `git version 2.47.0.windows.2`.
- The destination directory already existed, so it was **not deleted, recreated, or overwritten**.
- The existing checkout was already a clone of the requested repository and is clean (`git status` has no changes).
- Original fetch/push remote remains configured as `https://github.com/LNSHRIVAS/AssistedVision.git`.
- No commits or pushes were made. The original remote was not changed and was not used to publish anything.
- Clone status: **existing clone preserved** rather than re-cloned.

## 2. Original source identity

- Commit: `e53022774d5287b7b35441365fc51a786543d0c2`
- Branch: `main`
- Commit subject: `Update README.md`
- Commit author: Laksh Shrivas
- Commit date: 2026-07-04T03:02-04:00

## 3. License and attribution

The repository's `LICENSE` is MIT with copyright:

> Copyright (c) 2025 Lakshminarayan Shrivas

The full MIT permission and disclaimer must remain in source distributions and derivative work distributions. The repository MIT license does not automatically license dependencies or model weights. Its Ultralytics dependency and pretrained YOLO ecosystem require separate AGPL-3.0 or commercial-license review.

## 4. Architecture overview

The actual pipeline is implemented in `src/main.py` and follows:

1. Video file, local webcam, or IP-camera stream input via OpenCV.
2. YOLOv8 detection through `YoloDetector`.
3. Kalman-box tracking through `TrackerManager`.
4. MiDaS `MiDaS_small` relative depth map, with dummy depth fallback.
5. Per-object depth, size, and vertical-position risk calculation in `main.py`.
6. Floor segmentation and wall/boundary heuristics in `PathFinder`.
7. Clock-position guidance and passable-gap calculations.
8. Desktop PowerShell SAPI or mobile WebSocket guidance.
9. MP4 visualization output and JSONL frame logging.

The desktop application is monolithic: `src/main.py` owns most orchestration, risk, gap, turn, and audio logic. `src/risk.py`, `src/prob_risk.py`, and `src/instaYOLO_seg.py` contain alternative/experimental helpers but are not central to the current main pipeline.

## 5. Directory and module inventory

| Path | Purpose |
|---|---|
| `src/main.py` | Entry point and end-to-end pipeline orchestration |
| `src/detection.py` | Ultralytics YOLO wrapper |
| `src/depth.py` | Torch Hub MiDaS loading and depth estimation/fallback |
| `src/tracker.py` | Kalman tracker and IoU association |
| `src/risk.py` | Alternative rule-based risk calculation |
| `src/prob_risk.py` | Experimental probabilistic trajectory collision calculation |
| `src/path_finder.py` | HSV floor segmentation, wall, boundary, and zone heuristics |
| `src/instaYOLO_seg.py` | Experimental bbox-to-edge-polygon helper |
| `src/viz.py` | Bounding-box, risk, and polar visualization |
| `src/tts.py` | Windows PowerShell SAPI and cross-platform pyttsx3 worker |
| `src/mobile_server.py` | WebSocket audio/gyro server |
| `src/utils.py` | IoU and bbox conversion helpers |
| `mobile.html` | Browser mobile companion UI and speech synthesis |
| `tests/*.py` | Three test modules, but all are empty (0 bytes) |
| `data/{raw,samples,processed}` | Empty placeholder directories; no demo media is committed |
| `README.md` | User-level overview and run commands |
| `COMPREHENSIVE_PROJECT_SUMMARY.md` | Project summary containing largely unsupported benchmark claims |
| `research_paper.md` | Academic-style report, not independent benchmark evidence |
| `MOBILE_SETUP.md` | Mobile/IP-camera setup notes |

## 6. Dependency and model inventory

### Python environment

- Repository environment file: Conda, Python 3.10.
- Actual project environment: Python 3.11.9 in `.venv`.
- Installed package versions:
  - torch `2.15.0+cpu`; torchvision `0.29.2+cpu`
  - ultralytics `8.4.230`
  - opencv-python `5.1.0.95`
  - NumPy `2.4.6`
  - SciPy `1.17.1`
  - matplotlib `3.11.2`
  - pyttsx3 `2.99`
  - websockets `17.4`
  - pytest `9.2.0`
- The repository manifest is unpinned: `ultralytics>=8.0.0`, `opencv-python`, `torch`, `torchvision`, `matplotlib`, `pyttsx3`, `scipy`, `numpy`, `websockets`.
- This introduces future/package-compatibility drift. NumPy 2.x compatibility and Ultralytics API changes have not been pinned or validated.

### Models

- YOLO: `yolov8n.pt`, auto-downloaded at baseline start, approximately 6.2 MB.
- MiDaS: code requests `torch.hub.load('intel-isl/MiDaS', 'MiDaS_small')` and the corresponding small transform.
- MiDaS weights were **not downloaded** in baseline execution because Torch Hub rejected the repository as untrusted.
- No other repository `.pt`, `.pth`, or `.h5` weights were present before the run.
- YOLO weight is ignored by repository `.gitignore` as `*.pt`.

## 7. Hardware compatibility

- NVIDIA GPU: **GeForce RTX 3050 6GB Laptop GPU**.
- NVIDIA display-driver version: `581.86`.
- CUDA reported by NVIDIA-SMI: `13.0`.
- Baseline PyTorch build: CPU-only (`torch==2.15.0+cpu`).
- `torch.cuda.is_available()` returned `False` under the baseline environment.
- 6 GB VRAM is suitable for YOLOv8n and MiDaS Small under a carefully sized batch-1 implementation.
- The repository currently forces detection to `device='cpu'` in `detection.py`; depth also defaults to CPU in `main.py`.
- A CUDA build could be compatible, but it was intentionally not installed in Phase 0 to avoid heavyweight CUDA packages.

## 8. Camera and OS requirements

- Primary environment is Windows 10/11 for PowerShell SAPI and Win32 pyttsx3 support.
- OpenCV/MSMF detected and opened a local webcam (`camera 0`) successfully; it returned a 720×1280 frame.
- The app supports local files, camera indices, and IP-camera URLs via `cv2.VideoCapture`.
- Mobile mode requires LAN ports 8765 (WebSocket) and 8000 (HTTP), firewall approval, and a phone-compatible camera URL.
- Mobile gyroscope support requires browser permissions and, on iOS, a suitable secure context.
- Actual external network access is required for first-time YOLO and MiDaS model downloads and Torch Hub repository access.

## 9. Execution commands

```powershell
.\.venv\Scripts\python.exe src\main.py --help
.\.venv\Scripts\python.exe src\main.py --camera 0 --yolo yolov8n.pt --output output\webcam_output.mp4 --no-show
.\.venv\Scripts\python.exe src\main.py --video data\demo.mp4 --yolo yolov8n.pt --output result.mp4 --no-show
.\.venv\Scripts\python.exe src\main.py --video data\demo.mp4 --yolo yolov8n.pt --output result.mp4 --mobile
```

Baseline synthetic-video command:

```powershell
.\.venv\Scripts\python.exe src\main.py --video <synthetic-video> --yolo yolov8n.pt --output <output> --imgsz 320 --skip_depth 3 --process_every 1 --no-show
```

## 10. Baseline execution results

### Successfully verified

- Git checkout identity and clean state.
- Existing project `.venv` discovery and Python 3.11.9 availability.
- CPU PyTorch, torchvision, Ultralytics, OpenCV, NumPy, SciPy, matplotlib, pyttsx3, and WebSockets imports.
- Application argument parser loads and `--help` works.
- Windows PowerShell SAPI worker initialization and spoken test prompt.
- YOLOv8n weight download and Ultralytics package load.
- OpenCV local webcam opens and reads a frame.
- Synthetic 30-frame MP4 processing completes to an output MP4.
- Tracker, path-finding, logging, and MP4 writer code can execute in a no-detection synthetic frame sequence.

### Failed or not verified

- **MiDaS:** failed to load. Torch Hub printed:

  `The repository intel-isl_MiDaS does not belong to the list of trusted repositories and as such cannot be downloaded. Do you trust this repository and wish to add it to the trusted list of repositories (y/N)?`

  `DepthEstimator` catches this exception and silently substitutes dummy depth. Therefore, MiDaS depth estimation was not executed successfully.

- **YOLO detection compatibility:** webcam baseline crashes only when a box is returned, with:

  `TypeError: only 0-dimensional arrays to convert to Python scalars`

  Location: `src/detection.py`, conversion of `box.conf` and potentially `box.cls` arrays to scalar floats/integers. The crash occurs under Ultralytics `8.4.230`; synthetic frames happened to produce no detections and did not hit the conversion branch.

- **Tests:** `pytest` reported `no tests ran` / exit code 5. All three test modules are empty, so depth, detection, and tracking behavior has no automated coverage.
- **Video processing:** synthetic execution succeeded, but no repository demo video existed for real visual validation.
- **Mobile integration:** server code loads, but no phone or live LAN client was available, so WebSocket/gyro/audio transmission was not executed end-to-end.
- **Risk/TTC/turn confirmation/path guidance:** implemented but not independently validated in real media.
- **Benchmark claims in the repository:** 28 FPS, 90% turn accuracy, ±11.2 cm, 92% wall recall, 94% avoidance success, and 77% gap accuracy have not been reproduced from committed tests or datasets and must be treated as unsupported claims.

## 11. Technical weaknesses and implementation risks

1. **Silent depth fallback** hides failed model loading and makes dummy values look like depth.
2. **Risk and distance calibration** converts frame-relative MiDaS disparity to invented meters; MiDaS relative disparity must not be presented as calibrated distance without a depth calibration dataset.
3. **Object class is always `-1`** in `main.py`; YOLO class names are not preserved, despite `detection.py` returning class IDs.
4. **YOLO is forced to CPU** even on a compatible NVIDIA GPU.
5. **Latest Ultralytics API incompatibility** needs scalar conversion fixes and version pinning.
6. **Tracker can only report classes indirectly**, and tracking is dependent on detection quality and confirmed hits.
7. **MiDaS and floor heuristics are mixed** with hard-coded HSV, depth-percentile, wall, and frame-size thresholds.
8. **Time-dependent audio guidance** uses a sleep-heavy loop and 8-second cooldown, which can delay or suppress useful warnings.
9. **Mobile WebSocket API compatibility** is uncertain with `websockets==17.4`, because older handlers use the two-argument `_handle_client(websocket, path)` signature.
10. **Security/safety boundary:** no user testing, ground-truth dataset, environmental validation, latency benchmark, or navigation safety certification exists in the repository.
11. **Mobile app permission guidance** is incomplete for iOS secure-context requirements and HTTP camera/audio policies.
12. `test_webcam.ps1` contains a machine-specific hard-coded path to a different user's environment and should not be used as-is.

## 12. Recommended smallest safe fixes before redesign

1. Pin a known compatible dependency set and Python 3.10/3.11 test matrix.
2. Fix YOLO scalar extraction using `.item()` for confidence and class values.
3. Add explicit Ultralytics package/model licensing checks and deployment decision.
4. Resolve Torch Hub trust securely and log MiDaS load status; remove silent dummy-depth behavior or clearly mark fallback.
5. Add actual unit tests for tracker, depth fallback/loading, detector output shapes, and path heuristics.
6. Preserve YOLO class names and test detection on a real fixture video.
7. Add GPU toggling only after CPU baseline stability, with a 6 GB VRAM smoke test.
8. Recalibrate and label depth as relative disparity until real metric calibration exists.

## 13. Recommended AccessLens development architecture

Preserve existing modules initially, and add a thin production layer around them:

- `camera_source` adapter for file/webcam/IP/mobile inputs.
- `detector` interface preserving YOLO and allowing later replacement.
- `depth_estimator` interface with explicit availability/fallback state.
- `tracker` interface retaining the existing Kalman implementation.
- `perception_pipeline` with timing and structured frame telemetry.
- `risk_policy` separating heuristic rules from calibrated values.
- `navigation_advisor` providing conservative guidance, but not independently safety-certified commands.
- `audio_output` interface for desktop/mobile TTS.
- Logging and test fixtures for reproducible baseline data.

Do not redesign, replace, or remove existing components in the next phase until these baseline blockers are reproduced and fixed safely.

## 14. Third-party licensing considerations

- **Original repository:** MIT, attribution and notice required.
- **Ultralytics/YOLO:** package and ecosystem are materially governed by AGPL-3.0 unless an Enterprise License applies. Keep this separate from the repository MIT license.
- **YOLO pretrained weights:** licensing and usage terms should be verified independently before distribution or commercial use.
- **MiDaS:** MIT source license was verified from the upstream repository. Training datasets and checkpoint terms should be documented separately; checkpoint redistribution/license terms are not assumed by the repository license.
- **PyTorch/torchvision:** BSD-style licensing, with NVIDIA and ecosystem components subject to additional terms.
- **OpenCV:** Apache 2.0 for modern packages, but binaries/components may carry platform-specific notices.
- **NumPy/SciPy/matplotlib/pyttsx3/websockets:** third-party notices and package licenses should be frozen and recorded from installed distributions before release.

See `docs/THIRD_PARTY_NOTICES.md` for the initial notice inventory.
