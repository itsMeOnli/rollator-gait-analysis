# Rollator gait analysis

Markerless gait analysis from two cameras mounted on a rollator: RTMPose finds the 2D keypoints of
the lower body in each camera, stereo triangulation turns them into 3D, and joint angles are
computed from the 3D skeleton. The knee is the first joint that is fully evaluated; hip, ankle and
wider gait measures build on the same 3D output. ArUco markers filmed from the side by two phones
are the reference ("gold") used to **judge** the angles. They are never an input to the pipeline.

```
 CAPTURE                                            REFERENCE (judging only)
 Rollator: 2 cameras side by side (37 cm),          2 phones from the sides, ~60 fps,
 facing the person, ONE side-by-side video, 30 fps  ArUco markers on hip / thigh / shin / ankle
        │                                                         │
 1 calibrate_stereo.py  (checkerboard video)                6 marker_gait.py calibrate (once per phone)
        → calibration/stereo_calib_*.npz                     7 marker_gait.py analyze
 2 split_video.py       → data/split/<name>/*_left|right.mov        → output/markers/<phone>_markers/angles.csv
 3 video_pose_legs.py   → output/pose/<name>_<side>_legs/             │
 4 lower_body.py        → output/pipeline/<name>/*_lower_body.csv    │
        │                                                             │
 5 notebooks/gait_3d_pipeline_v1_eval.ipynb                           │
     clean 2D → triangulate → bone gate → smooth → knee angles        │
     → 3D CSV, 3D viewer (HTML)                                       │
     step 12: train/test accuracy against the markers  ◄──────────────┘  (fixed time lag per phone)
 8 side_by_side_knee.py / compare_joints_3d.py   (optional comparison video / plots)
```

Run every command from the repo root. The notebook switches there itself when Jupyter starts it
in `notebooks/`.

---

## 0. Setup (once)

```bash
python3 -m venv .venv
.venv/bin/pip install rtmlib onnxruntime opencv-contrib-python numpy pandas scipy \
                      matplotlib plotly nbformat ipykernel
```

- `opencv-contrib-python` (or `opencv-python` ≥ 4.7) is needed for the ArUco markers.
- `plotly` and `nbformat` are needed for the 3D viewer.
- The first RTMPose run downloads the models into `~/.cache/rtmlib/hub/checkpoints/`.

Print these once:

| File | What | Measured after printing |
|---|---|---|
| `calibration/checkerboard_9x6_24mm_A4.pdf` | calibration board, 10×7 squares = 9×6 inner corners | printed at 95.5%: one square = **22.92 mm** |
| `aruco_gait_markers_A4.pdf` | leg markers, right leg IDs 1–6, left leg IDs 11–16 | 50 mm check bar printed at **47.5 mm** |

Print at 100% / "Actual size". If you reprint, measure again and change `--square`
(calibration) and `--bar-mm` (markers).

---

## Recording checklist

Do this in **one session, without moving the cameras** between steps:

1. **Calibration video first** (`calib<date>.mov`): move the checkerboard slowly in front of
   both rollator cameras, near and far, tilted about 30° in different directions, holding it
   still at each position. 30–60 s, same resolution as the takes. The board must reach the
   corners of the image.
2. **Framing:** keep the **hips well inside the image**, about 10–15% of the frame above them,
   also during knee raises. Hips at the top edge are the largest known error source (see
   "Known limits").
3. **Standing still, legs straight, 3–4 s**, hands off the rollator, in view of all cameras.
   This is the knee zero (`STAND`).
4. **A sync event every camera sees** (fast knee lift, flash pointed at all cameras) at the
   start and the end. The rollator video has **no audio**; the phones can be synced to each
   other by a clap.
5. **Tight clothing.** Loose trousers hide the knee from RTMPose and let skin markers slide.
6. **Phones:** tripod, knee height, side view (90° to the leg), whole leg in frame, 60 fps,
   focus and exposure locked, good light.
7. Note the times: standing window, sync events, each activity (start/end).

---

## 1. Stereo calibration (rollator cameras)

```bash
.venv/bin/python scripts/calibrate_stereo.py data/videos/calibDec15.mov --cols 9 --rows 6 --square 2.292
```

- Finds the board in both halves of the side-by-side video, calibrates each lens, then the
  position of cam R relative to cam L.
- Writes `calibration/stereo_calib.npz` (K_L, D_L, K_R, D_R, R, T, errors) and example
  detections in `output/calib_debug/`. Rename it per session, e.g.
  `stereo_calib_Dec15_k1.npz` (the current one: lens model with k1 only; the full model gave an
  unstable k3 on cam R).
- `--square` is in **cm**, so the 3D output is in cm.

| Check | Good | Current (Dec15, k1) |
|---|---|---|
| stereo error | < 1 px (< 2 px acceptable) | 8.2 px (too high) |
| distance between cameras | matches a ruler to ~1 cm | 37.2 cm |
| debug images | coloured corners on the board, same order in both halves | – |

The calibration is only valid for that camera position. Recalibrate every time the cameras are
mounted or bumped.

## 2. Split the rollator video

```bash
.venv/bin/python scripts/split_video.py data/videos/walk1Dec15.mov
```

Writes `data/split/walk1Dec15/walk1Dec15_left.mov` and `..._right.mov` (4320×3840 → two
2160×3840 videos). Both halves come from one file, so they are frame-synced.

## 3. RTMPose on each half

```bash
.venv/bin/python scripts/video_pose_legs.py data/split/walk1Dec15/walk1Dec15_left.mov  --out output/pose/walk1Dec15_left_legs
.venv/bin/python scripts/video_pose_legs.py data/split/walk1Dec15/walk1Dec15_right.mov --out output/pose/walk1Dec15_right_legs
```

- Detects the person, crops to the legs, runs RTMPose (`body_with_feet` = Halpe-26,
  `balanced`). About 7 frames/s on a Mac CPU.
- Each folder gets `keypoints.jsonl`, `meta.json` and `pose.mp4` (skeleton drawn; use it to
  check frames). `--no-video` skips `pose.mp4`; `--mode performance` uses the larger model.

## 4. Lower-body CSVs

```bash
mkdir -p output/pipeline/walk1Dec15
.venv/bin/python scripts/lower_body.py output/pose/walk1Dec15_left_legs  --out output/pipeline/walk1Dec15/walk1Dec15_left_lower_body.csv
.venv/bin/python scripts/lower_body.py output/pose/walk1Dec15_right_legs --out output/pipeline/walk1Dec15/walk1Dec15_right_lower_body.csv
```

The names must end in `_left_lower_body.csv` / `_right_lower_body.csv`. Columns:
`time, video_frame, <joint>_x, <joint>_y, <joint>_conf` for 13 joints (hips, hip centre,
knees, ankles, big/small toes, heels).

## 5. The notebook: clean → 3D → knee angles → accuracy

Open **`notebooks/gait_3d_pipeline_v1_eval.ipynb`**, edit the config cell, then
**Restart & Run All**.

### Config (values for walk1Dec15)

| Setting | Meaning | walk1Dec15 |
|---|---|---|
| `DATA_DIR`, `NAME` | where the two lower-body CSVs are | `output/pipeline/walk1Dec15`, `walk1Dec15` |
| `CALIB` | stereo calibration (step 1) | `calibration/stereo_calib_Dec15_k1.npz` |
| `START`, `END` | seconds kept, rollator time | `28.0`, `488.0` |
| `THR` | RTMPose confidence below which a point is removed | `0.3` |
| `PAD` | extra frames removed around a left/right swap | `2` |
| `HIP_COLLAPSE` | remove both hips in a camera when their 2D distance is < this × its median (`None` = off) | `0.6` |
| `CUTOFF` | Butterworth low-pass cutoff, Hz | `6` |
| `BONE_GATE` | per bone: remove the lower joint when the length is off by more than this fraction | `0.30`, heel `0.60` |
| `STAND` | seconds of standing still, legs straight (knee zero) | `(75.0, 79.0)` |
| `SCALE` | old fixed knee scale, only for the step 11 plot and a reference row | `0.59` |
| `MARKER_R`, `MARKER_L` | marker `angles.csv` per knee (step 7 below) | `output/markers/{right,left}Walk1Dec15_markers/angles.csv` |
| `LAGS` | per phone: rollator time = phone time + lag (fixed, see "Sync") | `{'left': 14.700, 'right': 21.383}` |
| `MARKER_RANGE`, `MARKER_MAX_SPEED`, `GLITCH_PAD`, `MAX_MISSING` | marker cleaning for step 12; keep fixed when comparing settings | `(-30, 170)`, `1500`, `0.5`, `0.5` |

### What the steps do

| Step | |
|---|---|
| 1–2 | config; load both CSVs and cut to `START`–`END` |
| 3 | helpers: gap filling (straight lines), zero-lag 4th-order Butterworth |
| 4 | **2D cleaning per camera:** confidence < `THR` removed; **left/right swaps** (hips on the wrong side of the image) remove all left/right joints ± `PAD` frames; **collapsed hips** (both hips almost on top of each other, which happens when the legs overlap) remove both hips in that camera |
| 5–6 | `get()` returns the cleaned 2D points; check plot of what was removed |
| 7 | **triangulation** (undistort, DLT) → `X` in cm, cam L coordinates (x right, y down, z depth); only points kept in **both** cameras |
| 7b | **bone gate:** per bone (hip–knee, knee–ankle, ankle–heel, ankle–toe) the median length over the clip is the true length; a frame off by more than `BONE_GATE` removes the lower joint. Then gap fill + Butterworth on each 3D axis → `X_s` |
| 8 | checks: reprojection error (walk1Dec15 median ~24 px) and bone lengths over time |
| 9 | saves the 3D scrubber `<NAME>_v1eval_3d_viewer.html` (open in a browser: slider, Play, rotate, zoom) |
| 10 | saves `<NAME>_v1eval_3d.csv`: x/y/z per joint, `dropped_L/R` (swap frames), `gated_<joint>` (bone gate) |
| 11 | knee flexion = 180° − 3D angle(knee→hip, knee→ankle); plot zeroed on `STAND` |
| 12 | **train/test accuracy** against the markers (next section) |

Order matters: clean 2D → triangulate → gate → smooth in 3D. Do not smooth the 2D points first.

### Step 12: train/test accuracy (walk1Dec15 only)

walk1Dec15 is the only recording with good markers on both knees. Its activities are split
into **train** (~250 s) and **test** (~125 s) windows in rollator time
(`scripts/train_test_eval.py`). Test checks generalisation on purpose: train has curls and
squats *with* the rollator, test has them *without* it.

| Type | Train segments | Test segments |
|---|---|---|
| Standing | 2, 5, 8, 17, 20, 23 | 12, 27 |
| Static hold | 6 (curl hold), 26 (knee-up hold) | 24 (squat hold) |
| Fast | 7 (swings), 18 (hip swings) | 13 (mixed kicks) |
| Repeated curls / raises | 10, 15 (curls, rollator) | 11 (knee raises), 25 (curls, hands off) |
| Squats | 16 (with rollator) | 22 (no rollator) |
| Other | 3 (small bends), 9 (hip extension), 14, 19 | – |

Per knee:
1. **Marker cleaning:** marker glitches (angle outside −30…170°, or faster than 1500°/s) are cut
   out ±0.5 s; a window whose marker angle is missing for more than half its time is dropped.
2. **Fit** `markers ≈ scale × ours + offset` by least squares on the usable **train** samples.
3. **Score** on the usable **test** samples: RMSE, MAE, bias, r; `both` pools the knees.

**`TEST_RMSE`** (both knees, test) is the number to compare pipeline settings with. The windows,
the marker cleaning and the fit rule stay fixed, so a lower value means a better pipeline. The
tables list every window with its frame numbers in all three videos (rollator 30 fps, phones
~60 fps), so you can seek straight to it.

For another recording: put its windows in `TRAIN` / `TEST` / `LABELS` in
`scripts/train_test_eval.py`, or skip step 12.

## 6. Phone lens calibration (once per phone, resolution and orientation)

Film the checkerboard with the phone in the same orientation as the takes, covering the whole
frame including the corners, then:

```bash
mkdir -p data/calib_phone_left && ffmpeg -i data/videos/leftCalibDec15.MOV -vf fps=2 data/calib_phone_left/%03d.png
.venv/bin/python scripts/marker_gait.py calibrate --images "data/calib_phone_left/*.png" --square 22.92 --out calibration/calib_phone_left_Dec15.json
```

Side-view angles barely depend on the lens values, so `calibration/calib_iphone_approx.json`
(guessed iPhone values) works until a real calibration exists.

## 7. Marker angles (phone videos)

```bash
.venv/bin/python scripts/marker_gait.py analyze data/videos/leftWalk1Dec15.MOV  --calib calibration/calib_phone_left_Dec15.json  --static 60.33 64.33
.venv/bin/python scripts/marker_gait.py analyze data/videos/rightWalk1Dec15.MOV --calib calibration/calib_phone_right_Dec15.json --static 53.63 57.63
```

- `--static START END`: seconds **in the phone video** of standing still with straight legs,
  i.e. `STAND − lag`. Always use it, otherwise the marker zero depends on how the markers sit.
- Writes `output/markers/<video>_markers/`: `angles.csv` (`knee_angle_r/l` zeroed and 6 Hz
  filtered, `raw_*` unfiltered), `markers.csv` (every detection), `angles.png`,
  `camera_a_overlay.mp4`.
- Knee only from two markers (thigh 3 + shin 4, or 13 + 14 with `--leg l`):
  `scripts/marker_gait_knee.py <video> --calib ... --static START END`.
- `--remap WORN=AS` uses a marker worn in another place (e.g. `--remap 13=3`).
- Markers under ~20 px wide or blurred are not decoded; the script reports the detection rate.

### Sync (the `LAGS` in the notebook)

The rollator video has no sound and the phones cannot see its flash, so each phone gets a fixed
lag: **rollator time = phone time + lag**. Find it once per phone:

1. Rough value from a sync event visible in both videos.
2. Refine with `compare_joints_3d.py`, which searches ±0.5 s around `--lag` on the knee and
   prints the best value (needs the notebook's 3D CSV):
   ```bash
   .venv/bin/python scripts/compare_joints_3d.py --name walk1Dec15 --markers output/markers/rightWalk1Dec15_markers \
       --stand 75 79 --lag 21.4 --leg r
   ```
3. Check: `lag_left − lag_right` must match the phones' audio sync (clap). Gait repeats every
   step, so a wrong lag is off by about one stride (~1 s).

walk1Dec15: left 14.700 s, right 21.383 s; difference −6.68 s = audio sync.

## 8. Comparison video and plots (optional)

| Script | Does |
|---|---|
| `scripts/side_by_side_knee.py` | 2×2 video (both pose overlays, 3D skeleton, phone marker overlay) + scrolling hip/knee graph |
| `scripts/compare_joints_3d.py` | 3D hip (approx.) and knee vs the full marker set: r, RMSE, bias, fitted scale, plot |

```bash
.venv/bin/python scripts/side_by_side_knee.py --name walk1Dec15 \
    --markers output/markers/rightWalk1Dec15_markers --marker-name rightWalk1Dec15 \
    --offset -21.383 --no-clips --joints hip knee --stand 75 79 \
    --csv3d output/pipeline/walk1Dec15/walk1Dec15_v1eval_3d.csv
```

---

## Full run for a new take (copy and edit the names)

```bash
N=walk1Dec15                                   # rollator video: data/videos/$N.mov
.venv/bin/python scripts/calibrate_stereo.py data/videos/calibDec15.mov --cols 9 --rows 6 --square 2.292
.venv/bin/python scripts/split_video.py data/videos/$N.mov
for S in left right; do
  .venv/bin/python scripts/video_pose_legs.py data/split/$N/${N}_$S.mov --out output/pose/${N}_${S}_legs
done
mkdir -p output/pipeline/$N
for S in left right; do
  .venv/bin/python scripts/lower_body.py output/pose/${N}_${S}_legs --out output/pipeline/$N/${N}_${S}_lower_body.csv
done
# markers (phone time for --static = STAND - lag)
.venv/bin/python scripts/marker_gait.py analyze data/videos/left$N.MOV  --calib calibration/calib_phone_left_Dec15.json  --static A B
.venv/bin/python scripts/marker_gait.py analyze data/videos/right$N.MOV --calib calibration/calib_phone_right_Dec15.json --static C D
# notebook: set DATA_DIR, NAME, CALIB, START, END, STAND, MARKER_R/L, LAGS → Restart & Run All
```

---

## Concepts

**Knee flexion.** 0° = straight leg, larger = more bent; 180° minus the inside angle between
thigh and shank.

**Zeroing.** RTMPose points and skin markers are not at the true joint centres, so a straight
leg does not read exactly 0°. Step 11 subtracts the mean over `STAND`; step 12 fits the offset
on the train windows instead. Either way it removes a constant offset only. For patients who
stand with bent knees, measure the standing angle once with a goniometer and use
`raw − raw_standing + goniometer_value`.

**r vs RMSE.** r measures shape and timing only (a curve twice too big still has r = 1).
RMSE is the error in degrees. Report both, plus bias, and only trust scores where the
scale/offset was fitted on different data (train vs test).

---

## Current results (walk1Dec15, 16 Dec 2026)

All numbers come from **one recording, one person, one session**.

| Version | Test RMSE, left | Test RMSE, right | **Test RMSE, both** |
|---|---|---|---|
| No fit: standing zero × 0.59 (old method) | 14.7° | 16.6° | – |
| Fitted, no bone gate | 9.4° | 10.2° | 9.9° |
| + bone gate 0.30 (heel 0.60) | 9.0° | 7.1° | 8.1° |
| **+ hip collapse 0.6 (current)** | **7.5°** | **7.1°** | **7.3°** |

- Fitted scale **0.97** on both knees (train). The upstream fixes moved it from 0.59 towards 1.
- Train RMSE 7.2°; test r 0.96–0.97.
- Tried and not kept: Butterworth cutoff 3–10 Hz (all within 0.13°, kept 6 Hz); bone gate 0.35
  (same as 0.30); left/right swap correction per joint using both cameras (made it worse: with
  side-by-side cameras a crossed pairing is absorbed as a wrong depth).
- Error by activity (before hip collapse): fast 9.2°, other 8.9°, curls/raises 7.9°, static
  holds 7.6°, standing 6.4°, squats 4.0°.

**Consistency.** Good for trends and rep-to-rep comparison within one exercise: peak errors
over repeated movements have a stable mean with an SD of about 1–5°. Not good for absolute
angles better than about ±5–10°, nor for comparing across exercises: the gain between ours and
the markers ranges from about 0.45 to 1.15 depending on the activity, and the standing zero
drifts by about ±5° over the session.

## Known limits and next steps

- **Hips at the top edge of the frame.** The hips are < 500 px from the top in ~91% of frames.
  During knee raises the hip leaves the image and RTMPose guesses a position inside it with high
  confidence; both cameras make the same guess, so no check catches it (knee +16°, hip +36° at
  frame 5124). Fix: reframe the cameras; for existing videos, detect top-edge truncation and hold
  the hip steady while it is flagged.
- **Overlapping legs.** RTMPose guesses hidden joints (ankles, the far hip). Collapsed hips are
  handled (`HIP_COLLAPSE`); other guessed joints are not. Fix: a camera to the side (60–90°),
  or drop the bad view and use bone lengths.
- Stereo calibration error 8.2 px (target < 1–2 px).
- Front-facing cameras see knee bending mostly as depth, the least accurate direction.
- Values typed per recording: `START`, `END`, `STAND`, `LAGS`, calibration file. A new video
  without markers needs a frozen scale and zero rule.

## Troubleshooting

| Problem | Fix |
|---|---|
| Notebook: `name 't' is not defined` or odd results after edits | old kernel state; **Restart & Run All** |
| Reprojection error > 100 px | calibration does not match the video (cameras moved), or the halves are swapped |
| Bone lengths jump or are far from 38–45 cm (thigh) | check calibration, `THR`, the swap plot (step 6) and the bone-gate plot (7b) |
| Knee angle spikes | something in front of a camera, legs crossing, hips out of frame; check `pose.mp4` at that frame |
| `Only N frames where BOTH cameras see the board` | hold the board where both cameras see all of it |
| Marker detection rate low | markers too small or blurred: film closer, more light, 60 fps |
| A test window shows `DROPPED (missing)` | the phone lost the markers there; nothing to fix in the pipeline |

## Files

```
scripts/                  pipeline scripts (below)
notebooks/                gait_3d_pipeline_v1_eval.ipynb (main)
calibration/              stereo calibrations (.npz), phone lens JSONs, printable checkerboard
docs/                     notes (segment timestamps)
data/videos/              raw videos: rollator side-by-side, phone marker videos, calibration
data/split/<name>/        <name>_left.mov, <name>_right.mov
output/pose/              RTMPose runs: <name>_<side>_legs/
output/markers/           marker runs: <video>_markers/
output/pipeline/<name>/   lower-body CSVs, 3D CSV, 3D viewer, train/test plot
output/calib_debug/       detected checkerboard corners
```

| File | Role |
|---|---|
| `scripts/calibrate_stereo.py` | stereo calibration from a side-by-side checkerboard video |
| `scripts/split_video.py` | side-by-side video → left / right videos |
| `scripts/video_pose_legs.py` | RTMPose on the legs (person detect → leg crop → pose) |
| `scripts/video_pose.py` | RTMPose on the whole frame (`video_pose_legs.py` imports its helpers) |
| `scripts/lower_body.py` | keypoints.jsonl → lower-body CSV |
| `notebooks/gait_3d_pipeline_v1_eval.ipynb` | **main notebook**: cleaning, 3D, bone gate, viewer, knee angles, train/test accuracy |
| `scripts/train_test_eval.py` | train/test windows, marker cleaning, fit and scores (used by step 12) |
| `scripts/marker_gait.py` | phone calibration, recording, full-marker angles |
| `scripts/marker_gait_knee.py` | knee angle from thigh + shin markers only |
| `scripts/compare_joints_3d.py` | 3D hip/knee vs markers; lag refinement |
| `scripts/side_by_side_knee.py` | 2×2 comparison video with scrolling graph |
| `notebooks/gait_3d_pipeline_interactive.ipynb` | the original notebook the main one was copied from |
| `calibration/stereo_calib_Dec15_k1.npz` | current stereo calibration |
| `calibration/calib_phone_{left,right}_Dec15.json` | phone lens calibrations, 15 Dec |
| `calibration/checkerboard_9x6_24mm_A4.pdf` | printable calibration board |

`data/` and `output/` are not in git: videos are large and show people, and the outputs are
regenerated by the steps above.
