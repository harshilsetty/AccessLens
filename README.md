<div align="center">

# ◉ AccessLens

**Real-Time GPU-Accelerated Spatial Perception & Audio Navigation Studio**

[![CI](https://github.com/harshilsetty/AccessLens/actions/workflows/ci.yml/badge.svg)](https://github.com/harshilsetty/AccessLens/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA 12.6](https://img.shields.io/badge/PyTorch-CUDA%2012.6%20%7C%20FP16-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8n](https://img.shields.io/badge/Detection-YOLOv8n%20FP16-0D9488.svg)](https://github.com/ultralytics/ultralytics)
[![MiDaS v2.1](https://img.shields.io/badge/Depth-MiDaS%20Small%20Async-EA580C.svg)](https://github.com/isl-org/MiDaS)
[![Docker](https://img.shields.io/badge/Docker-CPU%20%26%20GPU-2496ED.svg?logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)

*Low-latency spatial scene understanding fusing half-precision YOLOv8n detection, asynchronous MiDaS monocular depth, Kalman-IoU tracking, three-zone corridor risk scoring, prioritized speech guidance, Prometheus telemetry, and mobile PWA streaming.*

[Architecture](docs/ARCHITECTURE.md) · [HTTP & WebSocket API](docs/API.md) · [Deployment Guide](docs/DEPLOYMENT.md) · [Mobile Companion](MOBILE_SETUP.md) · [Changelog](CHANGELOG.md)

<br/>

![AccessLens Live Interactive Demo](docs/media/demo-preview.gif)

**[Watch Full Walkthrough Video (MP4)](docs/media/demo-walkthrough.mp4)**

</div>

---

> [!IMPORTANT]
> **Experimental Research Aid:** AccessLens computes within-frame **relative inverse-depth ranks** and image-space obstacle-clear corridor scores, not calibrated physical distances in metres. It must not replace a white cane, guide dog, or certified mobility aid.

---

## Key Capabilities

- **Asynchronous FP16 GPU Pipeline (`58.1 FPS`)** — Decouples MiDaS Small v2.1 inference onto a persistent background thread while running YOLOv8n FP16 detection, 6-state Kalman-IoU tracking, spatial risk fusion, and JPEG encoding on a fast critical path (`~21 ms`).
- **Warm GPU Model Cache & Live Controls** — `ModelCache` reuses loaded CUDA models across session restarts; adjust confidence, target class presets, risk profiles, and overlay modes (`Spatial`, `Depth`, `Split`, `Minimal`) live without stopping the stream.
- **Velocity-Aware & Semantic Risk Scoring** — Tracks object trajectories, vertical motion, and bounding-box area expansion (`Approaching` badge) alongside semantic hazard weights for high-priority obstacles.
- **Low-Latency MJPEG, REST Control & Prometheus Metrics** — Dedicated `TCP_NODELAY` HTTP server exposes `/stream.mjpg`, `/snapshot.jpg`, `/health`, `/metrics`, `/api/state`, `POST /api/control` (optional Bearer token auth), and `/mobile`.
- **Priority-Queued Audio & Mobile Companion PWA** — Non-blocking priority speech queue with per-class cooldowns, mute controls, bidirectional WebSocket phone alerts, QR pairing, haptic pulses, and gyroscope telemetry.
- **Session Recording & Audit Exports** — Toggle live `annotated.mp4` + `events.jsonl` + `summary.json` recording, capture one-click JPEG snapshots, and export event logs as JSON or CSV.
- **Resilient Live Input & Production Ops** — DirectShow/MJPG webcam capture, RTSP/HTTP auto-reconnect with bounded backoff, YAML + `ACCESSLENS_*` env config, rotating JSON/text logs, and CPU/GPU Docker images.

---

## System Architecture

![AccessLens System Architecture](docs/media/00_AccessLens_System_Architecture.png)

<details>
<summary>Interactive Mermaid Pipeline Graph</summary>

```mermaid
flowchart LR
    CAP["Capture (Webcam DShow / Video / RTSP)"] --> DET["YOLOv8n Detection (FP16 CUDA)"]
    CAP --> DEPTH["MiDaS Small v2.1 (Persistent Async Worker)"]
    DET --> TRK["6-State Kalman + Hungarian IoU Tracker"]
    TRK --> SP["SpatialIntelligence (3-Zone Risk + Safe Path)"]
    DEPTH -. "Atomic Latest Depth Map" .-> SP
    SP --> VIZ["Overlay Renderer (Spatial / Depth / Split / Minimal)"]
    SP --> AUD["AudioGuidance (Priority Queue + Cooldowns)"]
    AUD --> TTS["TTSWorker (Windows SAPI / pyttsx3)"]
    AUD --> WS["MobileServer (WebSocket PWA + Gyro)"]
    VIZ --> HTTP["HTTP Server (MJPEG / REST / Health / Prometheus)"]
    VIZ --> REC["SessionRecorder (MP4 + JSONL + Summary)"]
    HTTP --> UI["Streamlit Dark-Studio Dashboard"]
```

</details>

For thread internals, risk equations, and state lifecycles, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Interface & Visual Gallery

| Mode / Surface | Preview | Highlights |
|---|---|---|
| **Studio Dark UI (Spatial)** | ![AccessLens Studio Spatial Live](docs/media/01_AccessLens_Studio_Spatial_Live.png) | Live 3-zone corridor clearance meters, active object track table, risk tiers, and priority audio alert status. |
| **Split Depth & Telemetry** | ![AccessLens Split Depth and Telemetry](docs/media/02_AccessLens_Split_Depth_and_Telemetry.png) | Side-by-side spatial bounding-box risk overlay + MiDaS Inferno relative depth map with live FPS & stage latency charts. |
| **High-Contrast & Mobile QR** | ![AccessLens High-Contrast Audio Accessibility](docs/media/03_AccessLens_HighContrast_Audio_Accessibility.png) | High-contrast accessibility theme, speech volume/rate controls, scannable LAN QR pairing, and timestamped event logs. |
| **Mobile Companion PWA** | ![AccessLens Mobile Companion PWA](docs/media/04_AccessLens_Mobile_Companion_PWA.png) | Smartphone WebSocket HUD showing clearer candidate corridor, clearance bars, spoken guidance banner, and live video preview. |
| **HTTP Health Endpoint** | ![AccessLens API Health Endpoint](docs/media/05_AccessLens_API_Health_Endpoint.png) | `GET /health` JSON payload reporting liveness, FPS, frame counter, active CUDA/CPU devices, and recording status. |

---

## Hardware-Verified Benchmarks

Measured on **Windows 11 · Python 3.11.9 · NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.6)** at `640×480` input resolution:

| Execution Configuration | YOLO (ms) | MiDaS (ms) | Post + Encode | Total Critical Path | Throughput (FPS) |
|---|---:|---:|---:|---:|---:|
| CPU Baseline (`FP32`, sync depth) | 37.7 | 105.3 (sync) | 13.3 ms | 156.3 ms | 5.6 FPS |
| RTX 3050 (`FP16`, sync depth) | 19.2 | 34.6 (sync) | 29.6 ms | 83.4 ms | 12.0 FPS |
| RTX 3050 (`FP16`, async depth loop) | 15.7 | 34.6 (async) | 5.1 ms | **20.8 ms** | **48.0 FPS** |
| **AccessLens v2.0 `DashboardRuntime` (Cold Cache, 120f)** | 14.69 | Async | 8.37 ms | — | **56.6 FPS** |
| **AccessLens v2.0 `DashboardRuntime` (Warm Cache, 120f)** | 17.57 | Async | **3.69 ms** | — | **58.1 FPS** |

*Warm `ModelCache` 120-frame stage means: YOLOv8n `17.57 ms`, Kalman tracking `0.17 ms`, spatial analysis `1.28 ms`, overlay rendering `1.51 ms`, JPEG encoding `0.73 ms` (`wall_s: 14.07s`, `error: null`).*

---

## Quick Start

### 1. Local Installation

```powershell
git clone https://github.com/harshilsetty/AccessLens.git
cd AccessLens
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Optional for NVIDIA CUDA 12.6 acceleration:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

> For Conda environments on Linux/Windows, see [environment.yml](environment.yml).

### 2. Launch the Studio Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open `http://localhost:8501`, select **Webcam**, **Video file**, or **IP / RTSP Stream** in the sidebar, and press **Start**.

### 3. CLI & Convenience Launchers

```powershell
# Direct CLI execution
.\.venv\Scripts\python.exe src\main.py --config config\default.yaml --video data\samples\clip.mp4 --output outputs\out.mp4 --no-show

# Quick webcam test (Windows PowerShell)
.\test_webcam.ps1

# Static mobile companion + CLI launcher (Windows)
.\start_mobile.bat

# Linux / macOS batch CLI wrapper
bash run.sh data/samples/clip.mp4 yolov8n.pt outputs/out.mp4
```

### 4. Run via Docker

```bash
# CPU deployment
docker compose up --build accesslens

# NVIDIA GPU deployment (requires NVIDIA Container Toolkit)
docker compose --profile gpu up --build accesslens-gpu
```

---

## HTTP & WebSocket Endpoints

Every running session starts an embedded HTTP server on `http://127.0.0.1:<port>` (or LAN IP when Mobile Companion is enabled):

| Endpoint | Method | Purpose |
|---|---|---|
| `/stream.mjpg` | `GET` | Live `TCP_NODELAY` `multipart/x-mixed-replace` JPEG stream |
| `/snapshot.jpg` | `GET` | Latest annotated frame (`image/jpeg`) or `503` if uninitialized |
| `/health` | `GET` | Liveness, active device status, FPS, and recording state JSON |
| `/metrics` | `GET` | Prometheus metrics (`?format=json` for structured JSON telemetry) |
| `/api/state` | `GET` | Current tracked objects, corridor scores, events, and audio status |
| `/api/control` | `POST` | Remote control (`pause`, `resume`, `mute`, `unmute`, `set_overlay`, `set_conf`, `record_start`, `record_stop`) |
| `/mobile` | `GET` | Auto-configured AccessLens Mobile Companion PWA |

Full schemas and `curl` examples are documented in [docs/API.md](docs/API.md).

---

## Repository Structure

```text
AccessLens/
├── .github/
│   ├── ISSUE_TEMPLATE/         # Bug report & feature request templates
│   ├── workflows/ci.yml        # GitHub Actions syntax & pytest CI workflow
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── dependabot.yml
├── config/
│   └── default.yaml            # Centralized pipeline, spatial, audio, server & log settings
├── data/
│   ├── processed/.gitkeep      # Processed outputs placeholder
│   ├── raw/.gitkeep            # Raw media placeholder
│   └── samples/.gitkeep        # Sample clips placeholder
├── docs/
│   ├── media/                  # Architecture diagram, screenshots & demo GIF/MP4
│   ├── ARCHITECTURE.md         # Concurrency, Kalman tracking, spatial risk & cache internals
│   ├── API.md                  # HTTP MJPEG, REST control, Prometheus & WebSocket reference
│   └── DEPLOYMENT.md           # Local CUDA/CPU, Docker Compose, Prometheus & security guide
├── src/
│   ├── __init__.py
│   ├── audio_guidance.py       # Priority alert selector, cooldowns & MobileSpeechSink
│   ├── config.py               # Typed AppConfig loader + ACCESSLENS_* env overrides & presets
│   ├── dashboard_runtime.py    # Thread-safe inference orchestrator & reconnect manager
│   ├── depth.py                # MiDaS Small v2.1 inverse depth + Inferno colorizer
│   ├── detection.py            # YOLOv8n FP16 detector with vectorized box filtering
│   ├── instaYOLO_seg.py        # Polygon contour resampling helper
│   ├── logging_config.py       # Rotating file & optional JSON structured logging
│   ├── main.py                 # CLI entrypoint
│   ├── mjpeg_server.py         # HTTP MJPEG streamer, REST control, health, metrics & mobile PWA
│   ├── mobile_server.py        # Bidirectional WebSocket server (fan-out alerts & gyro input)
│   ├── model_cache.py          # Thread-safe GPU/CPU model cache + warmup
│   ├── path_finder.py          # Experimental grid-based path helper
│   ├── prob_risk.py            # Probabilistic risk modeling utilities
│   ├── recorder.py             # Session MP4 + JSONL event + summary.json recorder
│   ├── risk.py                 # Legacy heuristic risk helper
│   ├── spatial.py              # 3-zone corridor risk, velocity boost & semantic weights
│   ├── telemetry.py            # Stage latency, FPS history, psutil/CUDA & Prometheus metrics
│   ├── tracker.py              # 6-state Kalman filter + Hungarian IoU + area-growth rate
│   ├── tts.py                  # Bounded non-blocking Windows SAPI / pyttsx3 speech worker
│   ├── utils.py                # Shared geometry & IoU utilities
│   └── viz.py                  # Spatial, Depth, Split & Minimal overlay renderers
├── tests/                      # Automated unit & integration test suite
├── .dockerignore
├── .env.example                # Optional ACCESSLENS_* environment variable template
├── .gitignore
├── CHANGELOG.md                # Release history
├── CODE_OF_CONDUCT.md          # Community standards
├── CONTRIBUTING.md             # Developer setup & PR guidelines
├── Dockerfile                  # Multi-purpose CPU/GPU container image
├── LICENSE                     # MIT License
├── MOBILE_SETUP.md             # Phone pairing & LAN troubleshooting guide
├── SECURITY.md                 # Security policy & privacy guarantees
├── dashboard.py                # Minimal dark-studio Streamlit UI
├── docker-compose.yml          # CPU & NVIDIA GPU Compose services
├── environment.yml             # Conda environment specification
├── mobile.html                 # Mobile Companion PWA (HUD, audio, haptics, gyro, video)
├── pyproject.toml              # Package metadata, pytest & ruff config
├── requirements.txt            # Python runtime dependencies
├── run.sh                      # Linux/macOS CLI wrapper
├── start_mobile.bat            # Windows Mobile Companion + CLI launcher
└── test_webcam.ps1             # Windows PowerShell quick webcam test script
```

---

## Development & Testing

```powershell
.\.venv\Scripts\python.exe -m compileall -q src dashboard.py tests
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Documentation Index

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Pipeline threading, Kalman tracking, spatial risk model, and GPU memory lifecycle
- **[docs/API.md](docs/API.md)** — REST, MJPEG, Prometheus, and WebSocket protocol specifications
- **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** — Production installation, configuration matrix, Docker, and observability
- **[MOBILE_SETUP.md](MOBILE_SETUP.md)** — Phone pairing via QR code, iOS/Android permissions, and LAN troubleshooting
- **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** · **[CHANGELOG.md](CHANGELOG.md)**

---

## Authors & License

- **Harshil Somisetty** — Core GPU/Async Runtime, MJPEG/REST API, Telemetry, Studio UI & Packaging
- **Smriti Kumari Tarway** — Kalman Tracking, Three-Zone Spatial Risk, Audio Guidance & Verification

Licensed under the [MIT License](LICENSE).
