# AccessLens — AssistedVision foundation
![Python Version](https://img.shields.io/badge/Python-3.11.9-blue.svg)
![Platform](https://img.shields.io/badge/Platform-Windows%2011-lightgrey)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Object%20Detection-green)
![MiDaS](https://img.shields.io/badge/MiDaS-Monocular%20Depth-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Project Summary
**AccessLens** is an experimental computer-vision prototype that processes camera or video input, detects objects, estimates relative inverse depth, computes image-space risk/corridor heuristics, and can issue context-aware audio alerts.

It reuses the open-source [AssistedVision](https://github.com/LNSHRIVAS/AssistedVision) repository and its MIT attribution, and integrates YOLOv8 detection, MiDaS Small relative-depth estimation, Kalman tracking, spatial analysis, asynchronous text-to-speech, and optional mobile audio streaming. It does not provide calibrated distances or verified safe paths.

> **Experimental only:** AccessLens is not certified safe navigation and is not a replacement for a cane, guide dog, or other mobility aid. Its relative-depth ranks, heuristic risks, and image-space candidate corridors may be wrong.

### Phase 5 validation snapshot

- Windows 11, Python 3.11.9, CPU-only PyTorch; the host also has an RTX 3050 6 GB GPU, but CUDA inference was not tested.
- The Streamlit dashboard processed local video with the actual YOLOv8n and MiDaS Small models and was exercised with an OpenCV webcam input. The webcam path is server-side OpenCV capture; the browser does not open a `getUserMedia` camera stream.
- PowerShell SAPI completed a dashboard alert without a reported backend error after TTS shutdown was made graceful. A human listening check of audible output was not available, so audible playback quality is not certified.
- The exact one-clip timing, CPU, and memory observations are recorded in [the Phase 5 validation report](./docs/PHASE_5_FINAL_VALIDATION_REPORT.md); they are smoke-test measurements, not general performance guarantees.

---

# Features

## Object Detection (YOLOv8) -- `src/detection.py`
- Runs via Ultralytics YOLOv8
- Analyzes each frame by default; dashboard cadence is configurable
- Filters predictions by confidence threshold  
- Produces bounding boxes + class labels  

---

## Depth Estimation (MiDaS) -- `src/depth.py`
- Uses MiDaS Small v2.1
- Produces full-frame depth map  
- Uses within-frame relative inverse-depth ranks; larger values indicate relatively closer surfaces
- Does not provide physical distance estimates

---

## Multi-Object Tracking -- `tracker.py`
- Kalman filter based tracker  
- IoU association + ID persistence  
- Smooth motion trajectories  
- Handles temporary occlusions  


---

## Risk Evaluation -- `src/spatial.py`
The experimental heuristic risk is computed from:

- within-frame relative inverse depth (MiDaS output; not metres)
- bbox area (proximity indication)  
- object vertical position relative to horizon  
- class-based rules (e.g., people, vehicles)  

The engine generates:

- **high-risk audio warnings**  
- **relative-proximity awareness messages**
- **object-position descriptions (“ahead”, “left”, “right”)**

---

## Navigation & Path Guidance  

### Obstacle-Clear Corridor Candidates
- The spatial engine scores LEFT, CENTRE, and RIGHT image regions based on detected-box occupancy.
- The preferred direction is only a comparative image-space candidate; it is not verified walkable space or a safe direction.
- No calibrated physical gap width or distance is available.

### Clock-Position Mapping  
Objects are mapped to **relative angular zones**:  
- “12 o’clock”  
- “2 o’clock”  
- “9 o’clock”  
for intuitive spoken feedback.

---

## Context-Aware Audio Output -- `audio_guidance.py`, `tts.py`, and `mobile_server.py`

Two modes:

### **1) Desktop Mode (default)**
- Converts the latest spatial-engine scene into a concise, risk-prioritized alert.
- Uses a bounded background speech worker so synthesis does not block video inference.
- On Windows, uses PowerShell SAPI; the non-Windows fallback uses `pyttsx3`.
- Suppresses repeated alerts and gates comparative direction wording on corridor-score margin.
- Press **M** in the preview to mute/unmute. `--no-speech` starts muted;
  `--speech-volume 0..100` and `--speech-rate -10..10` adjust desktop speech.

### **2) Mobile Mode (optional for Android)**  
- Browser-based audio via WebSocket  
- Phone receives policy-selected alerts while connected; playback is not acknowledged by the server.
- Phone can send gyro data back for future use

Audio alerts and image-derived direction candidates are fallible experimental
perception outputs. They do not establish safe or passable routes and must not
replace a cane, guide dog, or other mobility aid.

---

## Mobile Companion (legacy; not verified for this release candidate)

The optional mobile integration is retained but has not been tested end-to-end
with a physical phone or current mobile browser in Phase 5:

```bash
python src/main.py --camera 0 --mobile
```
Open mobile.html on your phone (must be on the same WiFi).

## System Architecture

               ┌──────────────────────────────┐
               │        Camera / Video        │
               └───────────────┬──────────────┘
                               ▼
               ┌──────────────────────────────┐
               │       YOLOv8 Detection       │
               └───────────────┬──────────────┘
                               ▼
               ┌──────────────────────────────┐
               │       Kalman Tracking        │
               └───────────────┬──────────────┘
                               ▼
               ┌──────────────────────────────┐
               │       MiDaS Depth Model      │
               └───────────────┬──────────────┘
                               ▼
      ┌─────────────────────────────────────────────────────┐
      │    Spatial risk + image-space corridor scoring      │
      └───────────────┬─────────────────────────────────────┘
                      ▼
               ┌──────────────────────────────┐
               │        Audio Output (TTS)    │
               └──────────────────────────────┘
                               ▲
               ┌──────────────────────────────┐
               │  Streamlit live dashboard   │
               └──────────────────────────────┘

# Installation

To set up the environment and run the project, follow these steps:

## Recreate the validated Windows CPU environment

The lock file records the installed Windows/Python 3.11.9 package versions.
From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

For an existing environment, the checked-in [`requirements.txt`](./requirements.txt)
pins the direct dependencies. The lock is for the verified CPU configuration;
do not install a CUDA wheel on top of it without separately validating the
PyTorch/torchvision pair. First-time model setup also requires Git and network
access to obtain the pinned MiDaS source/checkpoint and YOLO weights (or have
those files already cached locally).

## AccessLens Live Dashboard

The Streamlit dashboard presents the existing local YOLOv8, MiDaS, spatial
analysis, and asynchronous audio outputs in one interface. It does not create a
second inference pipeline while a session is running.

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The dashboard opens locally in a browser. Use the sidebar to select a webcam
index or upload a local video (`mp4`, `avi`, `mov`, `mkv`, or `webm`), choose
YOLO weights and inference cadence, and start or stop the session. Uploaded
videos are copied to a temporary local file and removed when processing exits.
Live output includes the annotated frame, object zones and heuristic risk
labels, the scene's obstacle-clear image scores, device/model status, audio
controls, and a short in-memory scene-event history. The audio toggle, volume,
and speech-rate controls update the existing background TTS worker; no
additional speech or inference model is loaded.

### Dashboard requirements and limitations

- Validated stack: Python 3.11.9, Streamlit 1.68.0, Ultralytics 8.4.230,
  OpenCV 5.1.0.95, CPU PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, and
  `timm` 0.9.12. See `requirements-lock.txt` for the full recorded environment.
- The camera, YOLO weights, and
  pinned MiDaS checkpoint/source must also be available locally or downloaded
  during first model setup.
- CPU inference is supported. CUDA is used only when the installed PyTorch build
  and device report it as available. Model/device initialization failures are
  shown in the dashboard.
- The dashboard reads webcam frames on the local server with OpenCV; select a
  camera index that OpenCV can open. It does not ask the browser for camera
  permission or use browser `getUserMedia`. Webcam 0 was manually exercised on
  the validation machine; other devices, remote browsers, and drivers are not
  guaranteed. Video support depends on the OpenCV build and codec.
- A selected video is uploaded to the local Streamlit process. Keep the
  dashboard bound to localhost unless network access is intentionally needed.
- Relative MiDaS output is not metric distance. Risk levels and corridor scores
  are uncalibrated image heuristics and do not establish floor semantics,
  traversability, or safe autonomous navigation.
- AccessLens is experimental assistive perception. It is not certified safe
  navigation and is not a replacement for a cane, guide dog, or other mobility
  aid.
- Speech controls use the local Windows PowerShell SAPI backend. A dashboard
  alert completed without a backend error during Phase 5, but speech to a
  listener's satisfaction was not independently verified. If synthesis fails,
  the dashboard exposes the error and video processing continues.

### Reproducible checks and secondary CLI

Run the automated suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The original command-line video pipeline remains available:

```powershell
.\.venv\Scripts\python.exe src\main.py --video data\myvideo.mp4 --yolo yolov8n.pt --output output\result.mp4 --imgsz 320 --skip_depth 3 --process_every 1 --no-show
```

The dashboard's **Webcam** mode is the recommended live-input path. The
dashboard and CLI both use the same YOLO, MiDaS, spatial, and audio modules.

Third-party packages and model terms are separate from the original MIT
license. Review [`docs/THIRD_PARTY_NOTICES.md`](./docs/THIRD_PARTY_NOTICES.md)
before redistributing or deploying; the Ultralytics AGPL/Enterprise choice and
several pretrained-checkpoint terms still require legal review.

## Project Structure
```text
AccessLens/
├── data/
│   └── ...                      # Optional user-provided media
├── dashboard.py                 # Streamlit UI
│
├── src/
│   ├── main.py                  # Original CLI pipeline
│   ├── detection.py             # YOLOv8 detection wrapper
│   ├── depth.py                 # MiDaS depth estimation
│   ├── tracker.py               # Kalman filter + object tracking
│   ├── spatial.py               # Zones, relative risk, candidate corridors
│   ├── audio_guidance.py        # Alert policy and cooldowns
│   ├── dashboard_runtime.py     # Background dashboard pipeline owner
│   ├── risk.py                  # Legacy rule-based risk helper
│   ├── prob_risk.py             # Probabilistic risk scoring (experimental)
│   ├── path_finder.py           # Gap detection + navigation decision module
│   ├── instaYOLO_seg.py         # YOLO segmentation (optional module)
│   ├── tts.py                   # Text-to-speech (Windows SAPI)
│   ├── viz.py                   # Visualization utilities and drawing
│   ├── utils.py                 # Helper functions
│   ├── mobile_server.py         # WebSocket server for phone audio + gyro
│   └── __init__.py              # Package initializer
│
├── mobile.html                  # Mobile companion interface (audio + gyroscope)
│
├── requirements.txt             # Pinned direct dependencies
├── requirements-lock.txt        # Exact validated Windows environment
├── environment.yml              # Conda environment file (optional)
│
├── run.sh                       # Linux run script (optional)
├── start_mobile.bat             # Windows helper script (mobile mode)
├── test_webcam.ps1              # Webcam test script for Windows
│
├── docs/                        # Phase reports and third-party notices
├── tests/                       # Automated unit/integration tests
├── README.md                    # Project documentation
├── LICENSE                      # MIT license
└── COMPREHENSIVE_PROJECT_SUMMARY.md  # Full technical write-up
```

# Legacy CLI and mobile instructions

In addition to the recommended Streamlit dashboard, the original CLI can run:

1. **Real-time mode using your webcam**
2. **Offline mode using a video file**
3. **Optional legacy mobile mode** (not verified in Phase 5)

---

## Option 1 — Run in Real-Time with Your Webcam

### Steps:
1. Connect your webcam.
2. Open a terminal inside the project folder.
3. Run the command below:

```powershell
.\.venv\Scripts\python.exe src\main.py --camera 0 --yolo yolov8n.pt --output output\webcam_output.mp4 --imgsz 320 --skip_depth 3 --process_every 1
```

## Option 2 — Run the System on a Video File

Step 1 — Put your video inside the data/ folder:
```powershell
data/myvideo.mp4
```

Step 2 — Run this command:
```powershell
.\.venv\Scripts\python.exe src\main.py --video data\myvideo.mp4 --yolo yolov8n.pt --output output\result.mp4 --imgsz 320 --skip_depth 3 --process_every 1 --no-show
```

## Option 3 — Android Mobile Mode (Phone Camera + Phone Audio + Gyroscope)

> **Validation status:** Mobile phone camera, audio, and gyroscope integration
> were not tested in Phase 5; do not treat the instructions below as verified
> support.

In this mode, your **Android phone acts as the camera and audio device**, while your laptop runs all computer vision and navigation logic.

---

### 1. Set up the Android phone camera (IP Webcam)

1. On your Android phone, install **“IP Webcam”** from the Google Play Store.
2. Open the app and scroll down to **“Start server”**.
3. Tap **Start server**.
4. At the bottom of the screen, you will see a URL like:

```text
http://192.168.0.15:8080/video
```
This is your phone camera stream URL.
You will use this in the --camera argument.

Make sure the phone and laptop are on the same WiFi network.

### 2. Start AssistedVision on the laptop (using phone camera)
In a terminal on your laptop, inside the project folder, run:
```bash
python src/main.py \
  --camera http://PHONE_IP:8080/video \
  --yolo yolov8n.pt \
  --mobile
```
Example:
```bash
python src/main.py --camera http://192.168.0.15:8080/video --yolo yolov8n.pt --mobile
```
This will:

Use the Android phone camera as the video source

Run YOLOv8, depth estimation, tracking, risk analysis, and navigation on the laptop

Start the mobile communication server for audio + gyroscope

### 3. Serve the mobile companion page from the laptop

From the project root on the laptop, start a simple HTTP server:
```bash
python -m http.server 8000
```
This makes mobile.html available over the network.

### 4. Connect the Android phone to the mobile companion

1. On the same Android phone, open Chrome.
2. In the address bar, go to:
```text
http://YOUR_PC_IP:8000/mobile.html
```
For example:
```text
http://192.168.0.20:8000/mobile.html
```
3. When the page loads, allow:
   3.1 Motion / gyroscope access
   3.2 Audio permissions if prompted

4. The status on the page should indicate that the phone is connected to the PC.

### Optional performance settings (recommended for mobile mode)

If the stream is slow, you can add:
```bash
--imgsz 320 --skip-depth 5 --process-every 2
```
Example:
```bash
python src/main.py \
  --camera http://192.168.0.15:8080/video \
  --yolo yolov8n.pt \
  --mobile \
  --imgsz 320 \
  --skip-depth 5 \
  --process-every 2
```
