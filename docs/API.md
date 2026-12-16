# AccessLens HTTP & WebSocket API Reference

When a pipeline session starts in `DashboardRuntime`, an embedded HTTP server (`src/mjpeg_server.py`) binds to `mjpeg_host:mjpeg_port` (`127.0.0.1:<ephemeral>` by default, or `0.0.0.0:<port>` when Mobile Companion is enabled).

---

## Authentication & Security

- **Default Binding**: Binds `127.0.0.1` so camera video streams are never exposed to the LAN unless explicitly configured (`mjpeg_host: 0.0.0.0` or Mobile Companion enabled).
- **Control Bearer Token**: When `ACCESSLENS_API_TOKEN` (or `server.api_token`) is set, `POST /api/control` enforces constant-time Bearer token validation (`Authorization: Bearer <token>`), returning `401 Unauthorized` otherwise.
- **Payload Caps**: `POST /api/control` rejects bodies larger than `65536` bytes (`413`) or non-JSON payloads (`400`).

---

## HTTP Endpoints

### 1. `GET /stream.mjpg`
Streams live annotated frames as `multipart/x-mixed-replace; boundary=frame` with `TCP_NODELAY` and `Cache-Control: no-store`.

### 2. `GET /snapshot.jpg`
Returns the latest encoded JPEG frame (`200 OK`, `Content-Type: image/jpeg`) or `503 Service Unavailable` if no frame has been published yet.

```bash
curl -o snapshot.jpg http://127.0.0.1:<port>/snapshot.jpg
```

### 3. `GET /health`
Returns runtime health status (`200 OK` normally, `503 Service Unavailable` if runtime state is `error`).

```json
{
  "status": "ok",
  "state": "running",
  "paused": false,
  "fps": 58.1,
  "frame_count": 420,
  "device_status": {
    "yolo": "cuda:0",
    "depth": "cuda:0",
    "cuda_available": true
  },
  "recording": {
    "active": false,
    "session_dir": null,
    "frames_recorded": 0,
    "events_recorded": 0,
    "error": null
  },
  "error": null
}
```

### 4. `GET /metrics`
- **Default (`GET /metrics`)**: Returns Prometheus text exposition (`text/plain; version=0.0.4`) including `accesslens_frames_processed_total`, `accesslens_frames_dropped_total`, `accesslens_reconnects_total`, `accesslens_objects_detected_total`, `accesslens_high_risk_alerts_total`, `accesslens_fps`, `accesslens_uptime_seconds`, `accesslens_stage_latency_ms{stage=...,stat="mean|p95"}`, `accesslens_process_rss_mb`, and `accesslens_gpu_vram_allocated_mb`.
- **JSON (`GET /metrics?format=json`)**: Returns structured rolling telemetry + system CPU/RAM/GPU metrics.

### 5. `GET /api/state`
Returns the full non-binary session snapshot (`state`, `paused`, `fps`, `frame_count`, `scene`, `audio_status`, `events`, `device_status`, `telemetry`, `overlay_mode`, `recording`, `mobile_status`, `conf`). Binary `frame` arrays are stripped before serialization.

### 6. `POST /api/control`
Updates pipeline state dynamically without restarting inference.

**Supported Actions:**

| Action | Payload | Description |
|---|---|---|
| `pause` | `{"action": "pause"}` | Pauses frame processing without unloading models |
| `resume` | `{"action": "resume"}` | Resumes frame processing |
| `mute` | `{"action": "mute"}` | Mutes speech alerts immediately |
| `unmute` | `{"action": "unmute"}` | Re-enables speech alerts |
| `set_overlay` | `{"action": "set_overlay", "mode": "split"}` | Switches renderer (`spatial`, `depth`, `split`, `minimal`) |
| `set_conf` | `{"action": "set_conf", "conf": 0.45}` | Adjusts YOLO confidence threshold `[0.0, 1.0]` |
| `record_start` | `{"action": "record_start"}` | Starts MP4 + JSONL `SessionRecorder` |
| `record_stop` | `{"action": "record_stop"}` | Stops recording and writes `summary.json` |

```bash
curl -X POST http://127.0.0.1:<port>/api/control \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"action": "set_overlay", "mode": "split"}'
```

### 7. `GET /mobile` (and `GET /`)
Serves `mobile.html` with `window.ACCESSLENS_CONFIG` automatically injected (`wsPort`, `streamUrl`, `snapshotUrl`, `stateUrl`).

---

## Mobile Companion WebSocket Protocol (`ws://<host>:<mobile_port>`)

Handled by `MobileServer` (`src/mobile_server.py`) using bounded per-client queues:

- **Server → Client (`audio`)**:
  ```json
  {
    "type": "audio",
    "text": "Obstacle ahead. It appears relatively nearer. Please stop and assess.",
    "urgency": 0.86,
    "side": "LEFT",
    "priority": "HIGH"
  }
  ```
- **Server → Client (`scene`)**:
  ```json
  {
    "type": "scene",
    "preferred_direction": "LEFT",
    "scene_risk": "HIGH",
    "object_count": 2,
    "fps": 56.4,
    "corridor_scores": { "LEFT": 0.92, "CENTRE": 0.28, "RIGHT": 0.74 }
  }
  ```
- **Client → Server (`gyro`)**:
  ```json
  { "type": "gyro", "roll": 3.5, "pitch": -1.2, "yaw": 142.0 }
  ```
- **Client → Server (`control`)**:
  ```json
  { "type": "control", "action": "pause" }
  ```
