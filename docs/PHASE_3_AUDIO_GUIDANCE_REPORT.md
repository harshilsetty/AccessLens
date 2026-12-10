# AccessLens — Phase 3 Context-Aware Audio Guidance

## Summary

The live application now converts the spatial engine's structured output into
one concise, prioritized alert at a time. Speech is queued on a dedicated
background worker so synthesis does not block camera inference. Audio failures
are surfaced in the overlay/log status rather than stopping video processing.

AccessLens remains an experimental assistive-perception prototype. Alerts are
fallible and do not certify safe navigation or replace a cane, guide dog, or
other mobility aid.

## Alert policy

The policy considers the highest-scoring valid object, its LOW/MEDIUM/HIGH risk
level, image zone, relative-proximity label, preferred corridor direction, and
the current alert history. It does not announce every object. Empty or malformed
scene data does not generate an object alert.

| Category | Priority | Example wording | Default repeat cooldown |
|---|---:|---|---:|
| LOW | 20 | “Object detected on your right.” | 12 seconds |
| MEDIUM | 50 | “Obstacle ahead. Move cautiously.” | 5 seconds |
| HIGH | 90 | “Obstacle ahead. Please stop and assess.” | 1.5 seconds |
| NO_CLEAR_PATH | 100 | “No clear path identified. Please stop and assess.” | 2 seconds |

When a MEDIUM alert has a preferred zone score of at least `0.65` and at least
`0.12` greater than either alternative, the message may add that the side
“appears comparatively clearer,” followed by a request to reassess before
moving. This is a relative image-score comparison, not a directional command or
a claim of passability. HIGH and NO_CLEAR_PATH alerts do not recommend movement.
Relative proximity is described only as “relatively nearer”; no metric distance
is used.

Identical alerts are suppressed until their category cooldown expires.
Significant scene changes can refresh a MEDIUM-or-higher alert after a
one-second minimum interval; priority escalation and urgent HIGH/NO_CLEAR_PATH
changes can bypass the regular cooldown. Queued work is ordered by priority.
HIGH and NO_CLEAR_PATH alerts clear older queued items; an utterance already
being synthesized is not interrupted.

## Speech worker and reliability

`src/tts.py` now owns a bounded queue and dedicated daemon thread. Queue overflow
retains the highest-priority pending messages and drops lower-priority items
with a warning. A high-priority submission can clear stale queued messages.
Backend failures are logged and exposed in status; the worker continues after a
per-message failure when the backend permits it. Shutdown allows queued work a
bounded opportunity to finish, then terminates a stuck Windows speech process
or stops the `pyttsx3` engine and drops remaining queued work.

On Windows, the worker continues to use PowerShell's
`System.Speech.Synthesis.SpeechSynthesizer`. Speech text is passed as JSON on
standard input, not interpolated into the PowerShell source. The non-Windows
`pyttsx3` path remains available. Backend initialization and synthesis happen
off the inference loop.

Audio status includes enabled/muted/ready/speaking/unavailable/error state, the
most recent alert/spoken message, priority, queue size, and any backend error.
The annotated preview displays the audio state, last alert, and priority; the
same status and selected alert are included in JSONL frame logs. Press **M** in
the preview to mute/unmute.

## Controls

- Speech is enabled by default.
- `--no-speech` starts muted. With a visible preview, press **M** to unmute.
- `--speech-volume` accepts `0`–`100`; zero acts as mute.
- `--speech-rate` accepts `-10` (slower) through `10` (faster), with `0` as the
  default.
- `--mobile` routes policy-selected messages to the existing mobile companion
  queue. The desktop volume/rate settings do not control the phone's speech
  player. Mobile connection state is reported; the server does not acknowledge
  that a phone actually spoke a queued message.

## Application integration

`src/main.py` now submits the latest scene to `AudioGuidance` after spatial
analysis and on intervening frames using the cached scene. The former
frame-loop turn-instruction and legacy alert block was removed. It passes
speech controls to the policy, writes `audio_alert` and `audio_status` to each
JSONL record, displays audio status in the preview, and closes the worker and
mobile server in `finally` cleanup.

## Changed files

- `src/audio_guidance.py` — alert selection, priority, direction confidence
  gate, cooldowns, duplicate suppression, scene refresh, audio status, and
  mobile output adapter.
- `src/tts.py` — bounded priority queue, asynchronous Windows/`pyttsx3` speech,
  controls, status, failure handling, and bounded shutdown.
- `src/main.py` — replaces embedded per-frame speech logic with the audio
  policy; adds speech CLI controls and the preview mute toggle.
- `src/viz.py` — displays audio state, last alert, and priority in the spatial
  overlay.
- `tests/test_audio_guidance.py` — policy, cooldown, confidence gate, worker
  queue, failure, mute, and audio overlay tests.
- `tests/test_audio_integration.py` — mocked full-application integration test.
- `README.md` — updates the audio feature/control descriptions and safety
  limitation.
- `docs/PHASE_3_AUDIO_GUIDANCE_REPORT.md` — this report.

No dependency was added or upgraded.

## Verification

From `C:\Users\HARSHIL SOMISETTY\HS\AccessLens`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check -- src/audio_guidance.py src/tts.py src/main.py src/viz.py tests/test_audio_guidance.py tests/test_audio_integration.py
```

Result: **43 tests passed**. Compilation and the Phase 3 whitespace check passed.
Tests use mocked synthesis; the automated suite does not require speakers.

An additional end-to-end video-file run used the actual installed YOLOv8n and
MiDaS Small models with the new spatial and alert policies on CPU. The
application processed 79 decoded frames, recorded two context-aware alert
events, and delivered both to a mocked synthesizer on the asynchronous
`TTSWorker`; the first recorded alert was MEDIUM (“Obstacle ahead. Move
cautiously.”). It wrote a nonempty annotated output and structured JSONL logs.
Temporary output files were removed. The run did not test audible output,
speech intelligibility, navigation safety, accuracy, or performance.

The Phase 3 run did not use a physical speaker. PowerShell SAPI execution,
`pyttsx3`, webcam audio operation, and mobile-phone speech were not revalidated
in this phase. The worker's threading, policy, queue, and failure behavior were
verified with mocks.

## Known limitations

- Risk levels and corridor scores remain uncalibrated image heuristics. The
  directional comparison gate reduces unsupported direction messages but does
  not establish that a corridor is passable.
- Speech may be delayed behind the currently speaking utterance. Priority
  ordering applies to queued alerts; active synthesis is not preempted.
- Queue overflow and shutdown can discard stale or lower-priority alerts.
- Mobile status confirms only connection/queue submission, not successful
  playback; the existing mobile-side queue is FIFO.
- A speech backend may be absent or fail. In that case the visual/log output
  remains available and reports the error.
- Volume and rate behavior can vary by voice, OS, and TTS implementation.
- No real-world navigation, collision-avoidance, accessibility usability, or
  safety claim has been tested or established.

## Launch instructions

Desktop webcam with speech enabled:

```powershell
.\.venv\Scripts\python.exe src\main.py --camera 0 --yolo yolov8n.pt --output output\webcam_output.mp4 --imgsz 320 --skip_depth 3 --process_every 1 --speech-volume 80 --speech-rate 0
```

Start muted (press **M** in the preview to unmute):

```powershell
.\.venv\Scripts\python.exe src\main.py --camera 0 --yolo yolov8n.pt --output output\webcam_output.mp4 --no-speech
```

Video-file processing without a preview:

```powershell
.\.venv\Scripts\python.exe src\main.py --video data\myvideo.mp4 --yolo yolov8n.pt --output output\result.mp4 --imgsz 320 --skip_depth 3 --process_every 1 --speech-volume 80 --speech-rate 0 --no-show
```

Mute/unmute is keyboard-controlled only when the preview window is enabled.
