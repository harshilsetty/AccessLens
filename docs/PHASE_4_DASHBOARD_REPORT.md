# AccessLens Phase 4 — Live Dashboard Report

## Summary

Added a local Streamlit dashboard around the existing YOLO, MiDaS, tracking,
spatial-analysis, and audio-guidance components. The dashboard owns one
background inference pipeline per active session; it does not duplicate model
instances or move inference or speech synthesis onto the UI thread.

The interface presents an annotated frame, detections and zones, heuristic
risk and corridor information, audio controls and status, runtime/device
status, and a bounded in-memory recent-event list. It supports a webcam device
index or a locally uploaded video. Uploaded video copies are removed when
processing ends.

AccessLens remains an experimental perception prototype. Candidate directions,
relative depth, and image-space corridor scores do not establish that a path is
traversable or safe, and the system is not a replacement for a cane, guide dog,
or other mobility aid.

## Implemented behavior

- Dark charcoal dashboard with restrained teal accents and the AccessLens
  product identity.
- Webcam index selection and local video upload (`mp4`, `avi`, `mov`, `mkv`,
  and `webm`).
- Start/stop controls, model-weight selection, inference image size, scene
  analysis cadence, and relative-depth refresh cadence.
- Live display of the existing annotated camera frame and the corresponding
  spatial-engine scene.
- Scene risk summary, object count and per-risk counts, primary-zone
  distribution, detections with confidence and relative-proximity indicators,
  candidate direction, and obstacle-clear image-space scores.
- Speech enable/mute, volume, and rate controls connected to the existing
  audio guidance and TTS worker.
- Audio state, priority, last-spoken text, queue count, and backend errors.
- Inference/device status, CUDA availability, capture/model errors, and a
  bounded recent-event history with timestamps.
- Background-owned capture, inference, and speech workers; stop and process
  shutdown cleanup; release of video capture and deletion of temporary uploads.
- README installation, launch, input, and limitation instructions.

Corridor scores are displayed as image-space comparisons based on detected
obstacle occupancy. They are not probabilities, walkability confidence, or
semantic floor understanding.

## Changed files

- `dashboard.py` — Streamlit layout, source/runtime/audio controls, and scene,
  status, and event panels.
- `src/dashboard_runtime.py` — background pipeline lifecycle and thread-safe
  dashboard snapshots.
- `src/audio_guidance.py` — live audio-control updates and duplicate-alert
  suppression across changing candidate directions.
- `src/tts.py` — mute/shutdown handling for queued and active speech.
- `src/viz.py` — audio status, priority, and alert context on the annotated
  frame.
- `requirements.txt` — added `streamlit>=1.50,<2`.
- `README.md` — setup and dashboard documentation.
- `tests/test_dashboard_runtime.py` — runtime lifecycle, capture, data,
  controls, and webcam source tests.
- `tests/test_audio_guidance.py` and `tests/test_audio_integration.py` —
  audio suppression, queue, and integration coverage.
- `docs/PHASE_4_DASHBOARD_REPORT.md` — this report.

## Verification

### Automated

- `.\.venv\Scripts\python.exe -m pytest -q` — **50 passed**.
- `.\.venv\Scripts\python.exe -m compileall -q src tests dashboard.py` —
  passed.
- Dashboard-runtime tests exercise publishing an annotated frame and scene,
  CPU/device status, event data, audio controls, capture errors, stopping, and
  passing an integer webcam index to OpenCV.

### Dashboard and real video

- Installed Streamlit version: **1.68.0** (within the declared
  `>=1.50,<2` constraint).
- Started the dashboard at `http://127.0.0.1:8501/`; the local Streamlit
  health endpoint returned HTTP 200.
- In the browser, uploaded and processed
  `C:\Users\HARSHIL SOMISETTY\Videos\2026-04-28 18-58-11.mp4` with the actual
  YOLOv8 and MiDaS pipeline. The UI displayed the annotated frame and scene,
  and reported **79 processed frames**, **2 detected objects**, a **MEDIUM**
  scene risk, and **LEFT** as the preferred image-space candidate. The
  displayed LEFT score was **0.59**; it is an observed heuristic score, not a
  performance or safety measurement.
- YOLO and MiDaS both reported **CPU**. CUDA availability was **No** in this
  environment; CUDA inference was not verified.
- The run completed and the dashboard returned to STOPPED with a speech queue
  of **0**. Runtime tests verify explicit stop and resource release. The
  browser video finished naturally; a manual dashboard Stop click during an
  active browser run and a dashboard webcam session were not performed.
- The Windows speech backend displayed
  `PowerShell speech failed with exit code 1:` with no captured stderr. The UI
  remained usable and exposed the error. The dashboard showed stored
  last-spoken text, but audible playback is **not verified**.
- The uploaded video was staged in a temporary local file and removed by
  runtime cleanup. The Streamlit server was stopped after validation.

## Known limitations

- Webcam selection/runtime plumbing and stop behavior have automated coverage,
  but the dashboard webcam workflow was not manually exercised in this phase.
- Windows PowerShell SAPI reported a failure during the browser run. Speech
  delivery to actual speakers must be verified separately; the dashboard
  reports backend errors rather than treating them as successful playback.
- The current verified environment uses CPU-only PyTorch. GPU compatibility
  and CUDA inference remain unverified.
- Scene risk and candidate corridors are heuristic image-space outputs. There
  is no calibrated distance, semantic floor detection, verified walkability,
  or autonomous-navigation safety guarantee.
- Recent events are session-local and in memory; they are not persisted.
- Source availability, model downloads, camera drivers, and first-run model
  loading can delay startup or fail. Such runtime errors are surfaced in the
  interface.

## Launch instructions

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Select **Webcam** and a device index, or **Video file** and upload a supported
local video. Configure inference and audio controls in the sidebar, then press
**Start**. Press **Stop** to end an active session.

The Streamlit server binds locally by default. Do not expose it to an
untrusted network without deliberately configuring and securing that access.
