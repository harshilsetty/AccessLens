# AccessLens Production Deployment Guide

---

## 1. System Prerequisites

- **OS**: Windows 11 (supports PowerShell SAPI TTS + DirectShow MJPG cameras) or Linux (uses `pyttsx3` TTS + V4L2/RTSP cameras).
- **Python**: `3.11+` (`3.11.9` verified).
- **GPU (Recommended)**: NVIDIA GPU with CUDA 12.x drivers for FP16 YOLOv8n + async MiDaS Small inference (`>= 30 FPS`). CPU fallback works automatically when CUDA is unavailable.

---

## 2. Environment Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch CUDA 12.6 build first for GPU acceleration:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

### Linux / Conda

```bash
conda env create -f environment.yml
conda activate accesslens
```

Run the dashboard:

```bash
streamlit run dashboard.py --server.port=8501
```

---

## 3. Configuration Reference (`config/default.yaml` & Env Vars)

Configuration is loaded in priority order: **Built-in dataclass defaults → `config/default.yaml` → custom `--config <path>` → `ACCESSLENS_*` environment variables**.

| Environment Variable | YAML Path | Default | Description |
|---|---|---|---|
| `ACCESSLENS_YOLO_WEIGHTS` | `pipeline.yolo_weights` | `yolov8n.pt` | Path or weights name |
| `ACCESSLENS_IMGSZ` | `pipeline.imgsz` | `320` | YOLO inference resolution (`>= 64`) |
| `ACCESSLENS_CONF` | `pipeline.conf` | `0.20` | Minimum confidence `[0.0, 1.0]` |
| `ACCESSLENS_DEVICE` | `pipeline.device` | `auto` | `auto`, `cuda:0`, or `cpu` |
| `ACCESSLENS_PRECISION` | `pipeline.precision` | `fp16` | `fp16` or `fp32` |
| `ACCESSLENS_OVERLAY_MODE` | `pipeline.overlay_mode` | `spatial` | `spatial`, `depth`, `split`, or `minimal` |
| `ACCESSLENS_MJPEG_HOST` | `server.mjpeg_host` | `127.0.0.1` | HTTP/MJPEG bind host |
| `ACCESSLENS_MJPEG_PORT` | `server.mjpeg_port` | `0` | `0` selects an ephemeral open port |
| `ACCESSLENS_API_TOKEN` | `server.api_token` | `null` | Optional Bearer token for `POST /api/control` |
| `ACCESSLENS_LOG_LEVEL` | `logging.level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `ACCESSLENS_JSON_LOGS` | `logging.json_format` | `false` | Emit single-line JSON structured logs |
| `ACCESSLENS_OUTPUT_DIR` | `recording.output_dir` | `outputs/sessions` | Base directory for MP4/JSONL recordings |

See [.env.example](../.env.example) for a copyable template.

---

## 4. Docker Deployment

```bash
# CPU service (exposes UI on :8501, Mobile WebSocket on :8765)
docker compose up --build accesslens

# GPU service (requires NVIDIA Container Toolkit)
docker compose --profile gpu up --build accesslens-gpu
```

Persistent volumes mounted by `docker-compose.yml`:
- `./outputs:/app/outputs` (recorded sessions and snapshots)
- `./logs:/app/logs` (rotating logs)
- `./config:/app/config:ro` (configuration overrides)

---

## 5. Prometheus Observability

To scrape live pipeline metrics, point Prometheus at the active `mjpeg_port` shown in `/api/state` or configure a fixed port (`ACCESSLENS_MJPEG_PORT=8090`):

```yaml
scrape_configs:
  - job_name: accesslens
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:8090"]
```

---

## 6. Production Security Checklist

1. Set `ACCESSLENS_API_TOKEN` before binding `mjpeg_host` to `0.0.0.0`.
2. Keep Mobile Companion disabled unless pairing a phone on a trusted local Wi-Fi subnet.
3. Review `logs/accesslens.log` and `outputs/sessions/` storage retention policies when `auto_record` is enabled.
