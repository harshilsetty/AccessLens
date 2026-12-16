# AccessLens System Architecture

AccessLens separates high-rate object detection and visual streaming from heavy monocular depth estimation and blocking speech synthesis so live camera streams remain smooth under real-time latency constraints.

---

## 1. Concurrency & Threading Model

A running `DashboardRuntime` session (`src/dashboard_runtime.py`) coordinates up to six lightweight worker threads:

| Thread Name | Owner | Responsibility | Synchronization |
|---|---|---|---|
| `AccessLens-Dashboard-Inference` | `DashboardRuntime` | Critical-path frame loop: resize → YOLOv8n → Kalman → Spatial → Overlay → MJPEG | `threading.RLock`, `stop_event`, `pause_event` |
| `AccessLens-Webcam-Grabber` | `DashboardRuntime` | Drains OpenCV DirectShow MJPG webcam buffer so inference always reads freshest frame | `threading.Condition` (`grab_cond`) |
| `AccessLens-Async-Depth` | `DashboardRuntime` | Persistent worker running MiDaS Small v2.1 asynchronously every `skip_depth` frames | `threading.Condition` (`depth_cond`), monotonic `depth_version` |
| `AccessLens-HTTP` | `MJPEGStreamServer` | Serves `/stream.mjpg`, `/snapshot.jpg`, `/health`, `/metrics`, `/api/state`, `/api/control`, `/mobile` | `threading.Condition` + `TCP_NODELAY` |
| `AccessLens-Mobile-WS` | `MobileServer` | `asyncio` WebSocket event loop pushing alerts/HUD to bounded per-client queues | `asyncio.Queue(maxsize=16)` per client |
| `AccessLens-TTS` | `TTSWorker` | Priority-ordered speech synthesis (`Windows SAPI` / `pyttsx3`) | `queue.PriorityQueue(maxsize=8)` |

### Why Persistent Async Depth Matters
Running MiDaS Small synchronously on every `640×480` frame consumes `~34.6 ms` on RTX 3050 (`105.3 ms` on CPU), capping throughput at `12.0 FPS`. By running Frame 1 synchronously to prime `last_depth` and dispatching subsequent depth updates (`frame_index % skip_depth == 0`) to the single persistent `AccessLens-Async-Depth` thread, the main critical path executes in `~17–21 ms`, sustaining **`56–58 FPS`** on RTX 3050.

---

## 2. Perception, Cache & Warmup (`src/detection.py`, `src/depth.py`, `src/model_cache.py`)

1. **`ModelCache`**: Thread-safe singleton (`default_model_cache`) keyed by `(weights, imgsz, device, precision)` for YOLOv8 and `(device,)` for MiDaS. On cache hit, live settings (`conf`, `allowed_classes`) are updated without reloading weights from disk or reallocating CUDA contexts, cutting session restart overhead roughly in half.
2. **CUDA Warmup**: Both `YoloDetector.warmup()` and `DepthEstimator.warmup()` execute one dummy pass at model initialization so cuDNN/JIT kernels compile before live camera frames arrive.
3. **Half-Precision Execution**:
   - `YoloDetector` passes `quantize='fp16'` when `device` is CUDA and `precision == 'fp16'`, falling back gracefully to CPU if CUDA raises a `RuntimeError`.
   - `DepthEstimator` executes MiDaS Small v2.1 (SHA-256 pinned weights) under `torch.amp.autocast('cuda')` and performs GPU bicubic upsampling before copying the single 2D array to host memory.

---

## 3. Six-State Kalman & Hungarian IoU Tracking (`src/tracker.py`)

Each tracked object maintains a six-dimensional constant-velocity state vector:

$$\mathbf{x} = [c_x,\ c_y,\ v_x,\ v_y,\ w,\ h]^T$$

- **Association**: Predicted boxes are matched to new detections via `scipy.optimize.linear_sum_assignment` over an Intersection-over-Union (IoU) cost matrix (`1.0 - IoU`, default threshold `0.25`, `max_age = 20`).
- **Confirmation**: A track is surfaced after `hits >= 2` to suppress single-frame detector flicker.
- **Approach Proxy**: A rolling window (`area_trace`, maxlen `10`) computes fractional bounding-box area growth per frame (`estimate_area_growth()`).

---

## 4. Three-Zone Spatial Risk Engine (`src/spatial.py`)

`SpatialIntelligence.analyze()` divides the horizontal frame into `LEFT [0, 1/3)`, `CENTRE [1/3, 2/3)`, and `RIGHT [2/3, 1]` corridors and evaluates obstacle occupancy inside the configurable corridor ROI (`corridor_top=0.38`, `corridor_bottom=0.97`).

For each detected object:
- **Within-Frame Proximity (`proximity`)**: Median finite positive MiDaS inverse depth inside the box converted into a within-frame percentile rank `[0, 1]` using cached sorted depth arrays (keyed by monotonic `depth_version`).
- **Base Heuristic Score**: Weighted combination of `vertical_position` (`0.18`), `normalized_area` (`0.14`), `corridor_overlap` (`0.20`), `central_presence` (`0.10`), `confidence` (`0.06`), and `proximity` (`0.32`, when depth is valid).
- **Optional Production Boosters** (enabled via `config/default.yaml`):
  - `enable_velocity_boost`: Detects approaching targets (`area_growth > 0.02` or downward motion `vy > 2.0` in lower frame) and adds up to `approach_boost_max` (`0.15`), setting `approaching=True`.
  - `enable_semantic_weights`: Adds `semantic_boost_max` (`0.08`) for high-priority vulnerable/dynamic classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `dog`, `fire hydrant`, `stop sign`).
- **Risk Tiers**: Clamped `[0.0, 1.0]` scores map to `LOW`, `MEDIUM`, or `HIGH` (`low_risk_max=0.35`, `medium_risk_max=0.65` in Balanced mode). If the best corridor free ratio falls below `min_corridor_free_ratio` (`0.35`), `preferred_direction` becomes `NO_CLEAR_PATH`.

---

## 5. Audio Alerting & Speech Isolation (`src/audio_guidance.py`, `src/tts.py`)

- **Priority Ranking**: `NO_CLEAR_PATH` (`100`) > `HIGH` (`90`) > `MEDIUM` (`50`) > `LOW` (`20`).
- **Cooldown & Deduplication**: Suppresses repeated identical messages within category-specific cooldowns (`high=1.5s`, `no_path=2.0s`, `medium=5.0s`, `low=12.0s`), while allowing immediate preemption (`clear_queue=True`) when risk escalates.
- **Speech Synthesis**: `TTSWorker` processes the highest-priority pending utterance in a background daemon thread so audio I/O never stalls the inference loop.

---

## 6. Resilience & Live Stream Reconnect

For live sources (`Webcam` indices and `rtsp://` / `http://` / `https://` streams), transient capture failures increment `consecutive_drops` and attempt reopening up to `reconnect_attempts` (`5` by default) with `reconnect_delay_s` (`0.5s`) wait intervals. `consecutive_drops` resets only after a valid frame is successfully decoded, guaranteeing bounded retry termination if a stream dies permanently. Local video files exit cleanly on EOF.
