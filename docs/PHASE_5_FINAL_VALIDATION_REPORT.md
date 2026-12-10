# AccessLens — Phase 5 Final Validation Report

**Validation date:** 2026-12-08
**Repository:** `C:\Users\HARSHIL SOMISETTY\HS\AccessLens`
**Original foundation:** AssistedVision, commit
`e53022774d5287b7b35441365fc51a786543d0c2` on `main`

## Result

The local dashboard and video pipeline are demonstrable on the validated
Windows CPU environment. YOLOv8n, MiDaS Small, tracking, spatial analysis,
audio policy, TTS worker, dashboard display, webcam capture, and resource
cleanup were exercised through their respective automated and hardware smoke
tests.

The Phase 4 audio error was traced to shutdown timing and corrected: normal
video end-of-file had called `TTSWorker.stop()`, which immediately terminated
the PowerShell SAPI process while it was speaking. Windows returned exit code
1 with no stderr, which the UI reported as a speech failure. Shutdown now
allows the current utterance up to three seconds to finish before cancelling a
stuck process, drains pending alerts, and does not report an intentional
shutdown/mute cancellation as a backend failure. PowerShell exceptions and
standard output are now retained as diagnostics, including a clear message
when the process fails without output.

After this fix, a real dashboard run completed the alert utterance through
`System.Speech.Synthesis.SpeechSynthesizer.Speak` and returned to STOPPED with
no audio error and an empty queue. The TTS worker also completed a standalone
Windows speech request without error. **A person did not independently listen
to or confirm sound from the physical speakers; audible playback quality and
intelligibility are therefore not claimed as verified.**

AccessLens is an experimental assistive-perception prototype, not certified
safe navigation, and not a replacement for a cane, guide dog, or other mobility
aid.

## Phase reports and implementation review

Read the Phase 0–4 reports, current README and third-party notices, and
inspected the current detector, depth, spatial, runtime, dashboard, audio, and
test implementations before validation. Existing YOLOv8n and pinned MiDaS
Small were preserved; no new model, cloud service, or major architectural
change was introduced.

### Phase 5 changes

- `src/tts.py` — graceful bounded completion during shutdown, cancellation
  handling, captured stdout/stderr diagnostics, explicit `powershell.exe`, and
  PowerShell exception reporting.
- `src/dashboard_runtime.py` — reset per-run frame, scene, audio, device, and
  event state on a supported restart.
- `tests/test_audio_guidance.py` — regression tests for completed and stuck
  Windows speech processes during shutdown.
- `tests/test_dashboard_runtime.py` — restart and actual invalid OpenCV video
  source checks.
- `requirements.txt` — exact direct dependency versions for the verified
  Python/CPU configuration.
- `requirements-lock.txt` — exact recorded runtime and development dependency
  versions from the validated Windows environment.
- `README.md` — validated install/launch/test steps, camera architecture,
  safety boundary, current hardware/software profile, and unverified mobile
  status.
- `docs/THIRD_PARTY_NOTICES.md` — preserved original attribution and updated
  installed package/license findings and unresolved licensing items.
- `docs/PROJECT_SUMMARY.md` — concise project and validation overview.
- `docs/PHASE_5_FINAL_VALIDATION_REPORT.md` — this report.

No commit or push was made. Existing modified files from Phases 1–4 remain
uncommitted and were preserved.

## Hardware and software

| Item | Observed validation environment |
|---|---|
| Operating system | Windows 11 Home Single Language, build 10.0.26300 |
| Python | 3.11.9 |
| CPU | 12th Gen Intel Core i5-12450HX |
| System memory | 15.7 GB visible |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB; Intel UHD Graphics also present |
| PyTorch | `2.15.0+cpu`; `torch.cuda.is_available()` is `False` |
| YOLO | Ultralytics `8.4.230`, `yolov8n.pt` |
| MiDaS | MiDaS Small v2.1, pinned source/checkpoint from Phase 1 |
| OpenCV | `opencv-python==5.1.0.95` |
| Streamlit | `1.68.0` |
| Other key versions | `torchvision==0.29.2+cpu`, `timm==0.9.12`, NumPy `2.4.6`, pytest `9.2.0` |

CPU inference was tested. The NVIDIA GPU was detected by Windows but not used:
the installed PyTorch wheel is CPU-only. GPU/CUDA is not a release blocker for
this validated CPU profile and remains unverified.

Windows reported the Integrated Camera as present. OpenCV `VideoCapture`
indices 0 and 1 both opened and returned frames during device probing:
index 0 returned `(720, 1280, 3)`, index 1 `(480, 640, 3)`. Indices 2 and 3
did not open. The dashboard's Webcam mode is server-side OpenCV capture; it
does not request the browser's `getUserMedia` camera permission. The dashboard
workflow was exercised using index 0. Index 1 was only probed for frame
acquisition, not run through the full dashboard pipeline.

Windows enumerated three SAPI voices (Microsoft David Desktop, Hazel Desktop,
and Zira Desktop) and active audio endpoints including Realtek speakers and
headphones. This confirms installed voices/endpoints, not listener-perceived
audibility.

## End-to-end and hardware validation

### Dashboard with a local video

The browser dashboard at `http://127.0.0.1:8501/` uploaded and processed the
local recording
`C:\Users\HARSHIL SOMISETTY\Videos\2026-04-28 18-58-11.mp4` with the actual
YOLO and MiDaS models:

- Processed to end-of-file: **79 frames**.
- Latest dashboard scene: **2 objects**, **MEDIUM** risk, preferred candidate
  **LEFT**, with displayed image-space score `0.59`.
- YOLO and MiDaS device status: **CPU**.
- Audio policy produced an alert; the UI showed
  `Obstacle ahead. Move cautiously.` as last spoken after the TTS fix.
- Final state: **STOPPED**, **0 queued** alerts, and no PowerShell speech
  error.
- Annotated frame, object table, zone counts, risk summary, candidate score,
  and recent-event display were present. The uploaded temporary video was
  removed when processing exited.

The recording is a private local sample and was not copied into the
repository. Reproduce the flow using a local video with the dashboard steps in
the README.

### Dashboard with a physical webcam

- OpenCV acquired a camera frame at 1280×720 from index 0.
- In the final fresh-server dashboard run, the selected camera processed
  **82 frames** before Stop completed. YOLO and MiDaS both reported CPU; a
  detected person appeared in the scene and the heuristic risk state changed
  during the live run.
- The audio panel showed `Obstacle on your left. Move cautiously.` as last
  spoken and the worker had no backend error. Stop was pressed while the
  worker showed SPEAKING; shutdown waited for speech/worker completion and
  returned the dashboard and audio worker to **STOPPED** with **0** queued
  messages.
- After dashboard shutdown, OpenCV reopened camera index 0 and read a new
  frame, confirming the capture had been released.

This is a live smoke test, not long-duration webcam, detection-accuracy, or
accessibility validation. The physical speaker output was not independently
listened to. Camera 1 was not selected in the dashboard.

### Audio backend diagnosis and result

- The original dashboard error reproduced on the alert-bearing video run:
  `PowerShell speech failed with exit code 1:` with no captured diagnostic.
- The standalone worker was then tested while allowed to finish; its SAPI
  process returned successfully and worker status recorded the test utterance.
- Inspection found shutdown immediately terminated the active child process.
  The Phase 5 bounded graceful stop was implemented and covered by tests for
  both completion and forced cancellation.
- Re-running the alert-bearing dashboard video after the change produced a
  last-spoken message and no backend error at end-of-file.
- `Speak()` completion and an active output endpoint were observed. Actual
  sound from the physical speaker was **not independently heard/confirmed**;
  no claim of audibly verified playback is made.

## Measured local-video resource and latency sample

A separate, unthrottled measurement run used the same 79-frame recording,
actual detector, depth model, tracker, spatial engine, and visualization
overlay on CPU. Relative depth was refreshed on frame 1 and every third frame
thereafter. Audio policy used a mock speaker for this timing measurement; the
separate dashboard run above exercised actual Windows SAPI.

| Measure | Observed result |
|---|---:|
| Cached model construction | 3.412 s total: YOLO 0.035 s, MiDaS 3.377 s |
| Frames decoded | 79 |
| Detection boxes returned across frames | 158 |
| MiDaS refreshes | 27 |
| Full measured pipeline wall time | 5.625 s |
| Throughput including decode, detection, depth refreshes, tracking, spatial analysis, and overlay | 14.043 frames/s |
| Per-frame latency | p50 44.33 ms; p95 116.55 ms |
| YOLO inference latency | p50 17.97 ms; p95 23.56 ms |
| MiDaS inference latency | p50 63.70 ms; p95 76.75 ms |
| Average process CPU time / wall time | 817.4% (multicore process accounting) |
| Python process RSS | 219.8 MB at start; 638.1 MB maximum sampled |

These are measurements from **one local clip and one warm-cache run**, not a
controlled benchmark, expected general throughput, accuracy, responsiveness
guarantee, or navigation-safety result. RSS maximum was sampled during
processing and is not a guaranteed process peak. First model acquisition and
uncached startup require separate network/model setup and were not included in
the 3.412-second cached construction measurement.

## Automated validation

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src tests dashboard.py
.\.venv\Scripts\python.exe -m pip check
```

Results:

- **54 tests passed.**
- Python compilation passed.
- `pip check` reported no broken requirements.
- The recorded lock matches all installed runtime/development packages;
  `pip` and `setuptools` are environment bootstrap tools and are intentionally
  not included in the lock.
- Automated coverage includes LOW/MEDIUM/HIGH risk with confidence effects,
  normal empty scene, obstacle overlap and `NO_CLEAR_PATH`, missing/invalid
  depth, alert selection/direction gating, speech-disabled mode, TTS failure,
  queue/shutdown behavior, webcam index forwarding, OpenCV invalid video
  source, camera cleanup, restart, and mocked full application integration.

The automated tests use deterministic fakes for those policy/error cases; they
do not establish model accuracy or performance across real environments.

## Licensing and release caveats

- Preserve the original AssistedVision MIT license and attribution:
  Copyright (c) 2025 Lakshminarayan Shrivas.
- The installed Ultralytics package is AGPL-3.0; deployment and distribution
  obligations or an Enterprise License require a legal decision.
- YOLOv8n and the MiDaS checkpoint/training data terms are not assumed to be
  covered by the repository MIT license and remain to be verified.
- The installed pyttsx3 wheel includes an MPL-2.0 license; the installed
  websockets wheel includes BSD 3-Clause. Streamlit and some optional Windows
  speech/transitive package notices remain unverified. Consult the updated
  `docs/THIRD_PARTY_NOTICES.md`.
- The lock targets the observed Windows/Python 3.11.9 CPU setup. CUDA,
  mobile-phone integration, non-Windows speech, long-duration camera runs,
  and human-subject/accessibility trials were not validated.

## Reproducible launch and demo

Install the exact validated CPU environment as described in README. From the
repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

For a video demonstration, select **Video file**, upload a local MP4/AVI/MOV/
MKV/WEBM, and press **Start**. For a live-camera demonstration, select
**Webcam**, choose camera index `0`, and press **Start**. Press **Stop** to
release a live camera. The video sample used in this report is external to the
repository and is not bundled.

Run the automated suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Remaining release blockers / limitations

- Physical audible output needs a listener check on the target speaker/headset;
  a successful SAPI process is not proof of intelligibility or accessibility.
- Legal review of Ultralytics AGPL/Enterprise terms and model/checkpoint
  redistribution remains necessary before public or commercial distribution.
- Risk, relative depth, and corridor scores remain uncalibrated perception
  heuristics. They do not predict collision, metric range, or path safety.
- No benchmark dataset, ground-truth accuracy evaluation, mobility-aid user
  study, or safety certification exists.
- Mobile operation and CUDA/GPU inference remain unverified.
