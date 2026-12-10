# AccessLens — Phase 2 Spatial Intelligence

## Status

The spatial analysis layer is integrated with the existing YOLO, MiDaS, tracker,
video-output, logging, and audio pipeline. Unit tests, sampled recorded-video
inference, and a complete video-file application run passed on CPU. This is an
experimental perception prototype, **not certified safe navigation** and not a
replacement for a cane, guide dog, or other mobility aid.

## Implemented behaviour

### Object zones and relative depth

- Each valid detection is clipped to the frame and retains its class, confidence,
  bounding box, and centre.
- The image is divided into equal LEFT, CENTRE, and RIGHT thirds. Objects include
  their centre zone, a primary zone based on horizontal overlap, all zones with
  meaningful overlap, and per-zone shares. A centre-overlap tie is resolved in
  favour of CENTRE.
- MiDaS is used only when its output has the expected frame dimensions and
  contains positive finite values. For each object, the engine records the
  median depth-map value and its mid-rank percentile in that frame. Equal-valued
  maps produce a neutral percentile rather than making every object appear
  nearest.
- Proximity labels (`FARTHER_IN_FRAME`, `MID_RANGE_IN_FRAME`, and
  `NEARER_IN_FRAME`) describe relative ordering within one frame. They are not
  metres, calibrated range, time-to-collision, or comparable measurements
  between frames or cameras. Missing or invalid depth stays explicitly
  unavailable; the engine does not synthesize a replacement.

### Heuristic risk

Every object receives a normalized score and a `LOW`, `MEDIUM`, or `HIGH` level.
The score combines:

| Input | Weight when depth is valid |
|---|---:|
| Within-frame relative-depth percentile | 0.32 |
| Bounding-box centre vertical position | 0.18 |
| Normalized bounding-box area | 0.14 |
| Overlap with the lower/middle corridor ROI | 0.20 |
| Share of the box in CENTRE | 0.10 |
| Detection confidence | 0.06 |

If depth is unavailable, the remaining weights are renormalized. Defaults classify
scores below `0.35` as LOW, below `0.65` as MEDIUM, and the rest as HIGH. The
thresholds and corridor bounds are configurable through `SpatialConfig`.
These are transparent image-space heuristics, not calibrated risk or collision
predictions.

### Obstacle-clear corridor candidates

- Candidate regions cover LEFT, CENTRE, and RIGHT over the central 70% of image
  width and rows 38%–97% of image height.
- Each detected box is expanded by proportional horizontal and vertical margins.
  The region's obstacle occupancy is weighted by detection confidence; relative
  depth does not establish passability.
- The direction with the greatest remaining image area is selected. Ties prefer
  CENTRE, then LEFT, then RIGHT. If the best score is below the configurable
  `0.35` minimum, the result is `NO_CLEAR_PATH`.
- The structured explanation explicitly says scores reflect detected
  obstacles, not floor semantics. When no objects are detected, CENTRE is only
  the tie-preferred candidate; the explanation says this does not verify
  traversability.

This method does not identify floor surfaces or guarantee that an apparently
unobstructed region is open, level, or safe.

### Application output

`src/main.py` runs the analysis alongside detections, preserves class/confidence
and spatial attributes, associates available track IDs by IoU, and stores the
scene structure in each JSONL frame entry. The first frame is processed even
when `--process_every` is greater than one; skipped frames reuse the latest
analysis.

The video overlay shows zone boundaries, detections with confidence/risk/zone
labels, relative-proximity labels where depth is valid, corridor scores, the
preferred obstacle-clear candidate, and an explicit no-clear-path warning. It
also marks the display as experimental and depth as relative. Audio now calls a
direction an **image-scoring candidate**, says it is not verified passable, and
asks the listener to reassess. Critical or unavailable-direction cases say to
stop and reassess instead of inventing an escape direction.

## Changed files

- `src/spatial.py` — new configurable zone, depth-rank, risk, and corridor
  analysis engine.
- `src/main.py` — integrates structured scenes with detections, tracks, visual
  output, logging, and cautious candidate wording.
- `src/viz.py` — adds the spatial overlay while retaining the existing
  `draw_overlay` behaviour when no spatial scene is supplied.
- `tests/test_spatial.py` — adds spatial, edge-case, and overlay tests.
- `docs/PHASE_2_SPATIAL_INTELLIGENCE_REPORT.md` — this report.

No dependency was added or upgraded. Phase 0/1 reports and third-party notices
remain intact.

## Verification

Environment and model details are recorded in
[`PHASE_1_STABILISATION_REPORT.md`](./PHASE_1_STABILISATION_REPORT.md). Relevant
versions remain Python 3.11.9, CPU-only `torch==2.15.0+cpu`,
`ultralytics==8.4.230`, `opencv-python==5.1.0.95`, `numpy==2.4.6`, and
`timm==0.9.12`. The MiDaS Small checkpoint and pinned source are reused from the
project cache; YOLOv8n weights are already present in the project. No model was
replaced. CUDA was not exercised because the installed PyTorch build is
CPU-only, despite the available RTX 3050 Laptop GPU.

### Automated checks

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check -- src/main.py src/viz.py
```

Result: **26 tests passed** (including 15 collected spatial tests and the
existing Phase 1 tests). Python compilation and the targeted whitespace check
passed.

An unscoped `git diff --check` also reports trailing whitespace on added lines
in the existing Phase 1 worktree changes to `src/path_finder.py`; that file was
not changed in Phase 2. The targeted Phase 2 integration-file check above is
clean.

Tests cover exact zone boundaries, multi-zone boxes, within-frame inverse-depth
ranking and uniform-depth ties, risk bands, corridor overlap, direction
selection, `NO_CLEAR_PATH`, empty detections, invalid/missing depth, numeric
depth normalization, configuration validation, and overlay rendering.

### Recorded-video checks

Using two local 1280×720 MP4 recordings outside the repository, three sequentially
decoded frames per recording (start, midpoint, and near end) were passed through
YOLOv8n, MiDaS Small, and the spatial engine. All six depth maps had the expected
720×1280 shape and finite values. The first recording produced two detections in
each sampled frame and returned LEFT as the top image-score candidate. The second
produced no detections in the sampled frames and returned CENTRE with the
no-detections limitation in its explanation. No frames or recordings were copied
into the repository.

The integrated `main.process()` run used a separate local recording. It decoded
79 frames (the container reported 80), produced a nonempty annotated video and
79 JSONL entries, and included structured scene data on every logged frame.
Detection ran on the first frame and every 20th frame; depth was refreshed
according to `--skip_depth` when a detection frame was processed and reused
between refreshes. Temporary output files were removed after validation. A
random seek to the metadata-reported last frame did not decode; sequential
decoding worked, and this did not prevent the application run.

The saved output was checked structurally and for nonempty video output, not
visually scored for accuracy or safety. No FPS, accuracy, collision, usability,
or real-world navigation claim is made. Webcam operation was not repeated in
Phase 2; Phase 1's webcam result is documented separately.

## Limitations and risks

- MiDaS depth and every risk/direction output remain relative, frame-dependent,
  and uncalibrated. No metric distance, physical gap width, collision
  probability, or time-to-collision is available.
- The corridor algorithm only discounts detected boxes. Missed detections,
  objects outside the chosen image ROI, shadows, stairs, drops, transparent
  obstacles, moving hazards, and scene semantics are not understood.
- A high obstacle-clear score is not evidence that the region is traversable.
  Model confidence and bounding boxes can be wrong.
- LOW/MEDIUM/HIGH are heuristic labels; thresholds have not been calibrated on a
  representative dataset or with users.
- Only a small set of sampled frames from two private local recordings was
  exercised. This is a pipeline smoke test, not validation across environments.
- CPU inference was verified. CUDA selection/fallback remains unverified on this
  CPU-only PyTorch environment.
- Pinned upstream MiDaS loading emits upstream TorchScript deprecation
  `FutureWarning`s; inference completed despite them.
- Existing third-party licensing conditions remain separate from the original
  MIT license. Consult [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md);
  this phase does not make a new licensing determination.

## Launch instructions

From `C:\Users\HARSHIL SOMISETTY\HS\AccessLens`:

Video input:

```powershell
.\.venv\Scripts\python.exe src\main.py --video data\myvideo.mp4 --yolo yolov8n.pt --output output\result.mp4 --imgsz 320 --skip_depth 3 --process_every 1 --no-show
```

Webcam input:

```powershell
.\.venv\Scripts\python.exe src\main.py --camera 0 --yolo yolov8n.pt --output output\webcam_output.mp4 --imgsz 320 --skip_depth 3 --process_every 1
```

Outputs are an annotated MP4 and `output_log.jsonl` in the output directory.
The first model setup may require network access if the locally cached YOLO or
MiDaS files are absent.

## Safety boundary

AccessLens is an experimental assistive-perception prototype. Its object labels,
relative-depth ranks, risk categories, candidate directions, and audio messages
are fallible and are **not certified safe navigation**. Do not use this system
as a substitute for a cane, guide dog, trained orientation-and-mobility support,
or other established mobility aid.
