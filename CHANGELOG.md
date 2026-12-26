# Changelog

All notable changes to **AccessLens** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.3.0] — 2026-12-26

### Added
- **Real Metric Approach Speed & Time-to-Collision (`src/spatial.py`, `src/viz.py`, `src/dashboard_runtime.py`)**: Per-`track_id` metric distance history with async `depth_version` deduplication, OLS approach speed (`approach_speed_mps`), real `ttc_s`/`ttc` (`<= 10.0s`), TTC-scaled velocity boost, and `TTC` HUD badges.
- **On-Demand Scene Describer & OCR Sign Reader (`src/scene_reader.py`)**: Instant `<1ms` natural room/path summarizer (`describe_scene`), target finder (`find_object_in_scene`), and lazy-loaded `SignTextReader` (`rapidocr_onnxruntime`) reading pre-overlay `_raw_frame` pixels.
- **Low-Latency Persistent Windows SAPI TTS (`src/tts.py`)**: Persistent PowerShell JSON-lines SAPI worker (`<30ms` per subsequent utterance) with automatic fallback compatibility, clean shutdown, and `interrupt=True` priority preemption.
- **Natural Guide TTC Polish & Live Cooldowns (`src/audio_guidance.py`)**: Urgency TTC phrasing (`<= 3.0s`), dedicated `3.5s` clear-path cue cooldown, alert `zone` routing to binaural stereo cues, and hot-updatable `cooldowns`.
- **One-Click Environment Profiles (`src/config.py`, `config/default.yaml`, `dashboard.py`)**: `Indoor Room`, `Outdoor Street`, and `Crowded Hallway` presets configuring detector weights, depth engine, risk sensitivity, class filters, and audio cooldowns.
- **Hands-Free Accessibility (`mobile.html`, `dashboard.py`, `src/mjpeg_server.py`)**: Web Speech Recognition voice commands (`describe`, `read sign`, `repeat`, `find <object>`, `pause`, `resume`, `mute`, `unmute`) with TTS echo-loop guard, ARIA live regions, HTTP REST fallback, and zero-rerun dashboard keyboard shortcuts (`Space`, `M`, `D`, `R`, `T`).

---

## [2.1.0] — 2026-12-26

### Added
- **Metric Depth Backend (`Depth Anything V2 Metric-Indoor Small`)**: Added `backend='depth_anything_v2_metric'` in `src/depth.py` (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, CUDA FP16) producing calibrated indoor distances in metres (`68.32 ms` on RTX 3050 6GB async worker).
- **Metric Distance in Spatial Risk, Overlays & Speech**: `SpatialIntelligence.analyze(..., depth_is_metric=True)` computes `distance_m` per obstacle, `viz.py` displays `1.4m` labels and inverted Inferno metric heatmaps, `AudioGuidance` announces approximate metres, and `dashboard.py` adds a **Depth engine** selector.
- **GPU Training, Evaluation & ONNX Export Pipelines**: Added `scripts/train_detector.py` (FP16 AMP, AdamW + cosine LR, `--resume`), `scripts/evaluate_detector.py` (Precision, Recall, F1, mAP@50, mAP@50-95, FP16 speed), and `scripts/export_detector.py` (ONNX / TensorRT FP16 export).
- **Fine-Tuned Indoor Obstacle Model Integration**: Fine-tuned `YOLO11s` on `HomeObjects-3K` (`74.0%` Precision, `66.8%` Recall, `72.8%` mAP@50, `51.8%` mAP@50-95, `57.8 FPS` at `640px` on RTX 3050), exported to ONNX FP16 (`18.11 MB`), and added one-click model profile selection in `dashboard.py`.
- **ByteTrack Two-Stage MOT (`src/tracker.py`)**: Added high-confidence + low-confidence two-stage Hungarian IoU association to recover occluded tracks without spawning false tracks from low-confidence noise.
- **Walkable-Floor & Drop-Off Segmentation (`src/segmentation.py`, `src/spatial.py`, `src/viz.py`)**: Real-time ground-plane depth-gradient + appearance floor segmentation fused into corridor scores, emerald floor HUD tinting, and sudden step/drop-off caution banners.
- **3D Binaural Stereo Audio (`src/spatial_audio.py`, `mobile.html`)**: Directional LEFT/CENTRE/RIGHT stereo chime synthesis (`winsound`) and Web Audio API `StereoPannerNode` panning for headphone guidance.
- **Field-Safety Robustness Harness (`scripts/stress_test_robustness.py`)**: Automated low-light, motion-blur, and glare stress testing.

---

## [2.0.0] — 2026-12-16

### Added
- **Centralized Configuration (`config/default.yaml`, `src/config.py`)**: Typed frozen `AppConfig` loader supporting YAML overrides, `ACCESSLENS_*` environment variables, `RISK_PRESETS`, and `CLASS_PRESETS`.
- **Structured Logging (`src/logging_config.py`)**: Rotating file + console logging with optional single-line JSON formatting.
- **Runtime Telemetry & Prometheus (`src/telemetry.py`)**: Rolling stage latency stats (mean & p95 ms), FPS history, frame drop/reconnect counters, CPU/RAM/CUDA/NVML GPU metrics, and Prometheus exposition output.
- **Persistent Model Cache & Warmup (`src/model_cache.py`, `src/detection.py`, `src/depth.py`)**: Thread-safe `ModelCache` eliminating model reload stalls across sessions (`14.07s` vs `27.67s` 120-frame run) plus CUDA warmup passes and live confidence/class filtering.
- **Velocity & Semantic Spatial Risk (`src/tracker.py`, `src/spatial.py`)**: Isolated per-instance track IDs, bounding-box area-growth estimator, optional `enable_velocity_boost` approach flags, semantic priority weights, and `depth_version` caching.
- **Multi-Mode Visualizer (`src/viz.py`, `src/depth.py`)**: Live switchable `spatial`, `depth` (Inferno colormap), `split`, and `minimal` overlays.
- **HTTP REST, Health, Metrics & Snapshot Server (`src/mjpeg_server.py`)**: Fast DNS-free socket bind, `/snapshot.jpg`, `/health`, `/metrics` (`prometheus` / `?format=json`), `/api/state`, `POST /api/control` with optional Bearer token auth, and `/mobile` auto-injection.
- **Session Recording (`src/recorder.py`)**: Live `annotated.mp4` + `events.jsonl` + `summary.json` recording and instant JPEG snapshots.
- **Upgraded Minimal Studio Dashboard (`dashboard.py`)**: IP/RTSP stream source, live detection/overlay controls, High-Contrast accessibility mode, QR-paired Mobile Companion panel, JSON/CSV event exports, and real-time Telemetry tab.
- **Packaging, Docker & CI**: `pyproject.toml`, `.env.example`, `Dockerfile`, `docker-compose.yml` (CPU & NVIDIA GPU), `.dockerignore`, GitHub Actions CI, issue/PR templates, and engineering docs (`docs/ARCHITECTURE.md`, `docs/API.md`, `docs/DEPLOYMENT.md`).

### Fixed
- Eliminated cold `import torch` stall in `DashboardRuntime._cuda_available` and ~1s Windows `socket.getfqdn()` delay in `_MJPEGServer.server_bind`.
- Fixed `websockets 17.4` handler compatibility and multi-client fan-out queues in `src/mobile_server.py`.
- Replaced per-frame depth thread spawning with a single persistent `AccessLens-Async-Depth` worker thread and fixed `atexit` runtime retention leaks in `dashboard.py`.
- Added bounded consecutive-drop tracking (`consecutive_drops <= reconnect_attempts`) so offline RTSP/HTTP streams terminate cleanly without infinite reconnect loops.
- Fixed `.cache/MiDaS/utils.py` shadowing `src/utils.py` during Streamlit reruns by appending `midas_source` to `sys.path` and adding `src.utils` fallback imports.
- Fixed Streamlit `header[data-testid="stHeader"]` clipping the `.al-topbar` status header.

---

## [1.0.0] — 2026-12-15

### Added
- Initial **AccessLens** release featuring GPU FP16 YOLOv8n detection, asynchronous MiDaS Small monocular depth estimation, 6-state Kalman-IoU tracking, three-zone spatial risk scoring, priority TTS guidance, `TCP_NODELAY` MJPEG streaming, and minimal dark-studio Streamlit UI with Pause/Resume support.
