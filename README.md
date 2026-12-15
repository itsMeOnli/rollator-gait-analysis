# rtmpose_starter: rollator gait analysis

Knee (and other lower-body) angles from two cameras mounted on a rollator,
using RTMPose for 2D keypoints and stereo triangulation for 3D. ArUco markers
filmed from the side by a phone serve as the reference ("gold") to check the
angles.

```
 rollator video (side-by-side, 2 cameras)          side-view phone video (markers)
            │                                                   │
 1 calibrate_stereo.py → calibration/stereo_calib.npz     6 marker_gait.py / marker_gait_knee.py
 2 split_video.py      → data/split/<name>/*_left|right.mov    │ → output/markers/<phone>_knee/angles.csv
 3 video_pose_legs.py  → output/pose/<name>_<side>_legs/       │
 4 lower_body.py       → output/pipeline/<name>/*_lower_body.csv
 5 notebooks/gait_3d_pipeline_interactive.ipynb ──── steps 12–13 compare ──┘
       → <name>_3d.csv, 3D viewer, knee angles, knee_vs_markers.png
 5b skeleton_fit.py    → output/skeleton_fit/<name>/ (experimental v2: rigid leg model fitted to both views)
 7 side_by_side_knee.py → 2x2 comparison video (optional)
```

---

## 0. Setup (once)

```bash
python3 -m venv .venv
.venv/bin/pip install rtmlib onnxruntime opencv-contrib-python numpy pandas scipy \
                      matplotlib plotly nbformat ipykernel
```

- `opencv-contrib-python` (or `opencv-python` ≥ 4.7) is needed for the ArUco markers.
- `plotly` and `nbformat` are needed for the interactive 3D plots in the notebook.
- The first RTMPose run downloads the models into `~/.cache/rtmlib/hub/checkpoints/`.

Print these once:

| File | What | Measured after printing |
|---|---|---|
| `calibration/checkerboard_9x6_24mm_A4.pdf` | stereo / phone calibration board, 10×7 squares = 9×6 inner corners | printed at 95.5%: one square = **22.92 mm** |
| `aruco_gait_markers_A4.pdf` | leg markers, right leg IDs 1–6, left leg IDs 11–16 | 50 mm check bar printed at **47.5 mm** |

Print at 100% / "Actual size". If you reprint, measure again and change
`--square` (calibration) and `--bar-mm` (markers).

---

## Recording checklist

Do this in **one session, without moving the cameras** between steps:

1. **Calibration video first** (`calib<date>.mov`): move the checkerboard slowly in front of
   both rollator cameras, near and far, tilted about 30° in different directions, holding it
   still for a moment at each position. 30–60 s. Same resolution as the walking videos.
2. **Standing still, legs straight, 2–3 s** at the start of every take, in view of all cameras.
   This is the zero for the knee angle (see "Zeroing" below).
3. **A sync event every camera can see**: the rollator video has **no audio**, so use a
   sharp visual event (fast knee lift, phone flash pointed at all cameras) at the start and
   the end. The phones can also be synced to each other by audio (clap).
4. **Tight clothing** (shorts / leggings). Loose trousers hide the knee from RTMPose and make
   skin markers move on their own.
5. Phones: tripod, knee height, **side view (90° to the leg)**, whole leg in frame, 60 fps if
   possible, focus and exposure locked, good light.
6. Keep a note of the times (standing, sync events, segments where markers are in view).

---

## 1. Stereo calibration (rollator cameras)

```bash
.venv/bin/python scripts/calibrate_stereo.py data/videos/calibdec8.mov --cols 9 --rows 6 --square 2.292
```

- Reads the side-by-side calibration video, finds the board in both halves, calibrates each
  lens, then the position of cam R relative to cam L.
- Writes **`calibration/stereo_calib.npz`** (K_L, D_L, K_R, D_R, R, T, errors) and example detections in
  `output/calib_debug/`.
- `--square` is in **cm**, so the 3D output is in cm.

Check the printed values:

| Value | Good | Current (calibdec8) |
|---|---|---|
| stereo error | below ~1 px (below 2 px acceptable) | 7.05 px (too high: redo with slower, flatter, more tilted board) |
| distance between cameras | matches a ruler to ~1 cm | 37.1 cm |
| debug images | coloured corners on the board, same order in both halves | – |

The calibration is only valid for that camera position. Recalibrate every time the cameras
are mounted or bumped.

## 2. Split the rollator video into the two cameras

```bash
.venv/bin/python scripts/split_video.py data/videos/walk1dec8.mov
```

Writes `data/split/walk1dec8/walk1dec8_left.mov` and `data/split/walk1dec8/walk1dec8_right.mov` (4320×3840 → two
2160×3840 videos). The two halves come from one file, so they are always in sync.

## 3. RTMPose on each half

```bash
.venv/bin/python scripts/video_pose_legs.py data/split/walk1dec8/walk1dec8_left.mov  --out output/pose/walk1dec8_left_legs
.venv/bin/python scripts/video_pose_legs.py data/split/walk1dec8/walk1dec8_right.mov --out output/pose/walk1dec8_right_legs
```

- Detects the person, crops to the legs, runs RTMPose (default `body_with_feet` = Halpe-26,
  `balanced`). About 7 frames/s on a Mac CPU.
- Each folder gets `keypoints.jsonl`, `meta.json` and `pose.mp4` (skeleton drawn; use it to
  check frames). Add `--no-video` to skip `pose.mp4` and run faster.
- `--mode performance` uses the larger RTMPose-x model: slower, usually more exact.

## 4. Lower-body CSVs

```bash
mkdir -p output/pipeline/walk1dec8
.venv/bin/python scripts/lower_body.py output/pose/walk1dec8_left_legs  --out output/pipeline/walk1dec8/walk1dec8_left_lower_body.csv
.venv/bin/python scripts/lower_body.py output/pose/walk1dec8_right_legs --out output/pipeline/walk1dec8/walk1dec8_right_lower_body.csv
```

The names must end in `_left_lower_body.csv` / `_right_lower_body.csv`; the notebook looks
for them. Columns: `time, video_frame, <joint>_x, <joint>_y, <joint>_conf` for hips,
hip centre, knees, ankles, toes and heels.

## 5. The notebook: clean → 3D → knee angles

Open **`notebooks/gait_3d_pipeline_interactive.ipynb`**, edit the config cell, then **Restart & Run All**.

| Config | Meaning | walk1dec8 |
|---|---|---|
| `DATA_DIR`, `NAME` | where the two lower-body CSVs are | `'output/pipeline/walk1dec8'`, `'walk1dec8'` |
| `CALIB` | stereo calibration from step 1 | `'calibration/stereo_calib.npz'` |
| `START`, `END` | seconds kept (cuts camera handling at the start) | `5.0`, `None` |
| `THR` | RTMPose confidence below which a point is removed | `0.3` |
| `PAD` | extra frames removed around a left/right swap | `2` |
| `CUTOFF` | Butterworth low-pass cutoff (Hz) | `6` |
| `SCALE` | knee scale correction (see "Current results") | `0.59` (vid2); walk1dec8 alone gives 0.68 |
| `STAND` | seconds of standing still with straight legs (zero) | `(23.0, 24.0)` |
| `MARKER_R`, `MARKER_L` | marker `angles.csv` per knee (`'none'` = skip) | `'output/markers/test2_knee/angles.csv'`, `'none'` |
| `LAG_SEARCH` | range (s) searched for rollator time = marker time + lag | `(-31.5, -30.5)` |

What the steps do:

| Step | |
|---|---|
| 1–2 | config, load both CSVs, cut to `START`–`END` |
| 3 | helpers: gap filling, zero-lag Butterworth, optional spike filters |
| 4 | **left/right swap removal**: the hips must stay on the same side of the image; frames where they cross are deleted (± `PAD`) |
| 5 | `get()`: cleaned 2D points per joint (low confidence and swaps set to NaN) |
| 6 | check plot of what was deleted |
| 7 | **triangulation** with `calibration/stereo_calib.npz` → `X` (raw) and `X_s` (gap-filled, 6 Hz filtered), in cm, cam L coordinates |
| 8 | checks: reprojection error (aim 10–30 px; walk1dec8: ~45 px) and bone lengths (should be flat lines) |
| 9 | interactive 3D (Plotly): one frame, and a frame-by-frame scrubber with Play; saved as `<NAME>_3d_viewer.html` |
| 10 | saves `<NAME>_3d.csv` (x/y/z per joint, `dropped_L/R` = interpolated frames) |
| 11 | knee flexion = 180° − 3D angle(knee→hip, knee→ankle); corrected = `SCALE × (raw − mean over STAND)` |
| 12 | compares with the marker angles over all overlapping frames: finds the time lag, r, RMSE, and refits the scale on this walk |
| 13 | scores only the listed `SEGMENTS` (markers in view), trims `TRIM` s at the edges, per-segment table, saves `<NAME>_knee_vs_markers.png` |

Order matters in step 7: clean the 2D points → triangulate → smooth in 3D. Do not smooth the
2D points first.

## 5b. Skeleton fit (v2, experimental)

`scripts/skeleton_fit.py` is a second way to get from the two lower-body CSVs to 3D knee angles.
It fits a stick model of each leg to both camera views at once: thigh, shank and foot have fixed
lengths, and per frame the hip position and the three bone directions are moved until the model
projects onto the RTMPose points in both cameras (confidence-weighted). Bone lengths therefore stay
constant, and a point seen by only one camera still counts. Method, defaults and results:
[`docs/skeleton_fit.md`](docs/skeleton_fit.md).

**Status:** on walk2dec8 and walk1dec8 it is **not yet better** than the notebook
(walk2dec8 RMSE 9.8° vs 7.8°). It does need a scale closer to 1.0 (0.66 vs 0.59). Run it next to the
notebook, not instead of it.

**Order.** It needs only steps 1–4 (calibration + the two `_lower_body.csv` files). It does not need
the notebook and does not read any marker files. Use the same times you put in the notebook
config: `--start`/`--end` = `START`/`END`, `--stand` = `STAND` (all in rollator video seconds).

```bash
# 1-4 as usual, then:
.venv/bin/python scripts/skeleton_fit.py --name walk2dec8 --calib calibration/stereo_calib.npz \
    --start 1.0 --stand 29.5 32.5

# walk1Dec15 (times from the notebook config; check them against the video)
.venv/bin/python scripts/skeleton_fit.py --name walk1Dec15 --calib calibration/stereo_calib_Dec15_k1.npz \
    --start 28.0 --end 488.0 --stand 75.0 79.0
```

walk2dec8 (2 min of video, both legs) takes about 15 s. It reads
`output/pipeline/<name>/<name>_{left,right}_lower_body.csv` (`--data-dir` to change) and writes to
`output/skeleton_fit/<name>/` (`--out` to change):

| File | Contents |
|---|---|
| `<name>_3d_fit.csv` | hip, knee, ankle, big toe per leg (cm, cam L coordinates), `<side>_resid_px`, `<side>_n_obs`, `<side>_flag` (`ok`, `high_resid`, `unseen`) |
| `<name>_angles_fit.csv` | `knee_<side>_fit_raw / _zeroed / _corrected` **and** the same for DLT + Butterworth (`knee_<side>_dlt_bw_*`, = the notebook's method), `knee_<side>_valid` |
| `<name>_skeleton_fit.png` | knee angle (fit vs DLT + Butterworth), thigh and shank length (DLT per frame vs model), residual |

What to look at first in the PNG and the printout:
- **Bone lengths:** the printout gives the standing and the whole-clip median. The grey DLT dots
  should scatter around the black model line. If the standing and whole-clip medians differ by
  more than about 3 cm, a keypoint (usually the hip) drifts when the knee bends.
- **Residual:** the median should be of the same order as the notebook's reprojection error
  (step 8). Red bands (`high_resid`) are frames to distrust.
- **Knee angle:** sudden jumps of 30–40° that the grey curve does not have are the model flipping
  the knee towards / away from the camera (a known weakness, see the doc).

| Option | Default | Meaning |
|---|---|---|
| `--bones clip` / `stand` | `clip` | bone length = median DLT length over the whole clip, or over `--stand` only |
| `--smooth` | `5` | px per cm of joint motion between frames; larger = smoother, more lag |
| `--loss` | `linear` | `soft_l1` = robust fit that downweights outlier points (try `--f-scale 30`) |
| `--init` | `prev` | `both` also restarts from DLT every frame (more flips; not recommended) |
| `--thr`, `--pad`, `--scale` | `0.3`, `2`, `0.59` | as `THR`, `PAD`, `SCALE` in the notebook |
| `--sides` | both | e.g. `--sides right` to fit one leg only (faster) |

**Notebook.** `notebooks/gait_3d_pipeline_v2.ipynb` runs the same fit step by step (config cell =
the same values as the v1 notebook, plus the fit settings), shows bone lengths, residuals and knee
angles, writes the same two CSVs, and compares v1 and v2 with the markers (step 8).

**v1 vs v2 vs markers in one figure** (run the v1 notebook and the fit first; lags = rollator time −
marker time, as the notebook's step 12 finds them):

```bash
.venv/bin/python scripts/compare_v1_v2_markers.py --name walk1Dec15 --stand 75 79 \
    --markers-l output/markers/leftWalk1Dec15_markers  --lag-l 14.67 \
    --markers-r output/markers/rightWalk1Dec15_markers --lag-r 21.37 --joints knee hip
```

Writes `output/pipeline/<name>/<name>_v1_v2_markers.png` (whole walk, a `--zoom` window, scatter
against the markers) and prints r, RMSE (unscaled and at `--scale`) and the least-squares scale per
leg and version.

## 6. Marker reference (phone videos)

**Phone lens calibration** (once per phone, resolution and orientation). Film the checkerboard
with the phone in the same orientation as the takes, then:

```bash
mkdir -p data/calib_phone && ffmpeg -i data/videos/phone_board.MOV -vf fps=2 data/calib_phone/%03d.png
.venv/bin/python scripts/marker_gait.py calibrate --images "data/calib_phone/*.png" --square 22.92 --out calibration/calib_phone.json
```

Until then `calibration/calib_iphone_approx.json` (guessed iPhone values) works for side-view angles,
which barely depend on the lens values.

**Full marker set** (waist, hip, thigh, shin, ankle, toe): hip, knee and ankle angles.

```bash
.venv/bin/python scripts/marker_gait.py analyze data/videos/RGold.MOV --calib calibration/calib_phone.json --static START END
```

**Two markers only** (thigh ID 3 + shin ID 4, or 13 + 14 with `--leg l`): knee angle only.

```bash
.venv/bin/python scripts/marker_gait_knee.py data/videos/test2.MOV --calib calibration/calib_phone.json --static START END
```

- `--remap WORN=AS` (`marker_gait.py`) / `--thigh-id`, `--shin-id` (`marker_gait_knee.py`): use a
  marker worn in another place, e.g. `--remap 13=3` when the left thigh marker was on the right thigh
  (marker_walk2dec8).
- Phone calibration: the board must cover the whole frame, corners included. If it only covers a
  patch, fitted distortion blows up at the edges (marker_walk2dec8: the ankle marker moved 140 px,
  knee read −150°); `calibration/calib_phone_dec8.json` therefore has distortion fixed at 0.
- `--static START END`: seconds (in the phone video) of standing still with straight legs.
  **Use it**, otherwise the marker zero depends on how the markers sit on the skin (test2 was
  not zeroed and reads −5° to −7° in places).
- Outputs in `output/markers/<video>_markers/` or `output/markers/<video>_knee/`: `angles.csv`
  (`knee_angle_r/l` zeroed and filtered, `raw_*`), `markers.csv`, `angles.png`,
  `camera_a_overlay.mp4`.
- Markers under ~20 px wide or blurred are not decoded; the script reports the detection rate.

## 7. Comparisons and videos

| Script | Does | Needs |
|---|---|---|
| notebook steps 12–13 | pipeline knee vs marker knee: lag, r, RMSE, scale refit, per-segment table and plot | step 5 + step 6 |
| `knee_segments.py` | shared list of the 13 segments and the 31 s offset (walk1dec8 ↔ test2) | – |
| `compare_knee_segments.py` | marker knee from the rollator view (`output/markers/walk1dec8_right_knee/angles.csv`) vs test2, 13 panels → `output/markers/test2_knee/compare_walk1dec8.png` | marker_gait_knee on both videos |
| `compare_joints_3d.py` | 3D hip (approx.: thigh vs camera vertical, no trunk in 3D) and knee vs the full marker set, zeroed on standing: r, RMSE, bias, scale fit → `output/pipeline/<name>/<name>_joints_vs_markers.png` | step 5 + `marker_gait.py analyze` |
| `side_by_side_knee.py` | 2×2 video (both pose overlays, 3D skeleton, test2 marker overlay) + scrolling knee-angle graph → `output/markers/test2_knee/comparison_2x2.mp4` | steps 3, 5, 6 (marker run without `--no-video`) |

For a new recording, update the times in `scripts/knee_segments.py` (and `SEGMENTS`, `MARKER_OFFSET`
in notebook step 13) from your notes.

---

## Full run for a new take (copy and edit the names)

```bash
N=walk1dec8                                   # rollator video name (data/videos/$N.mov)
.venv/bin/python scripts/calibrate_stereo.py data/videos/calibdec8.mov --square 2.292
.venv/bin/python scripts/split_video.py data/videos/$N.mov
for S in left right; do
  .venv/bin/python scripts/video_pose_legs.py data/split/$N/${N}_$S.mov --out output/pose/${N}_${S}_legs
done
mkdir -p output/pipeline/$N
for S in left right; do
  .venv/bin/python scripts/lower_body.py output/pose/${N}_${S}_legs --out output/pipeline/$N/${N}_${S}_lower_body.csv
done
.venv/bin/python scripts/marker_gait_knee.py data/videos/test2.MOV --calib calibration/calib_iphone_approx.json --static START END
# then: notebook config (DATA_DIR, NAME, START, STAND, MARKER_R, LAG_SEARCH) → Restart & Run All
# optional, experimental v2 (same START / END / STAND as the notebook):
.venv/bin/python scripts/skeleton_fit.py --name $N --calib calibration/stereo_calib.npz --start 5.0 --stand 23.0 24.0
```

---

## Concepts

**Knee flexion.** 0° = straight leg, larger = more bent. It equals 180° minus the inside
angle between thigh and shank.

**Zeroing.** RTMPose points and skin markers are not at the true joint centres, so a straight
leg does not read exactly 0°. The mean over a standing window is subtracted so standing reads
0°. This removes a constant offset only, not scale errors. The standing window must really be
straight and still: a window with a bent knee shifts every value (14–16 s in walk1dec8 gave
−9° everywhere). For patients who stand with bent knees, zeroing on standing hides that bend;
measure the standing angle once with a goniometer and use
`corrected = raw − raw_standing + goniometer_value` instead.

**r vs RMSE.** r measures only shape and timing (a curve twice too big still has r = 1).
RMSE is the error in degrees. Report both, plus mean difference (bias), error at the largest
bend, and range of motion. Only count scores where the scale was fitted on a *different*
recording.

**Sync.** The notebook finds the lag between rollator and marker video by sliding the marker
knee curve along ours (max correlation). Gait repeats every step, so a wrong match is off by
about one stride; check it against a sync event.

---

## Current results (8 Dec 2026)

| Test | Data | Result |
|---|---|---|
| vid2 vs IMG_4067 (markers, plot digitised) | right knee, whole overlap | r 0.89; needed scale **0.59** (95% range 0.47–0.74) |
| walk1dec8 vs test2 (two-marker knee) | right knee, 13 segments, 937 frames (31 s of 113 s) | r **0.96**; with SCALE 0.59 + STAND 23–24 s: RMSE **6.0°**, MAE 4.7°, bias −3.1°; refitted scale **0.68** → RMSE 5.0° |

- Timing and shape are reliable; the size of large bends is still too low with 0.59
  (segment 11: markers 71.5°, ours 53.6°).
- The scale has been measured on two recordings only (0.59, 0.68). Use ~0.63 until a third
  test confirms it.
- 72% of walk1dec8 is unchecked (markers out of view).

## Known limits and next steps

- Stereo calibration error is 7 px (target < 1–2 px).
- Reprojection error ~45 px (target 10–30 px).
- Hips are near the top edge of the rollator images; a wrong hip point gives a wrong knee angle.
- Front-facing cameras see knee bending mostly as depth, the least accurate direction.
- Planned: in-place test (standing, holds at goniometer angles 0–90°, slow/fast bends,
  3 repeats, 2–3 people), then a gait-lab session with their marker system.

## Troubleshooting

| Problem | Fix |
|---|---|
| Notebook: `get() got an unexpected keyword` / `name 't' is not defined` | an old cell or an old kernel state; **Restart & Run All** |
| Reprojection error > 100 px | calibration does not match the video (cameras moved), or left/right halves swapped |
| Bone lengths jump or are far from 40–45 cm (thigh) | check calibration, `THR`, and the swap plot (step 6) |
| Knee angle spikes | hand or object in front of a camera, legs crossing; check `pose.mp4` at that time |
| `Only N frames where BOTH cameras see the board` | hold the board where both cameras see all of it |
| Marker detection rate low | markers too small or blurred: film closer, more light, 60 fps |
| Plotly plots blank in VS Code | `.venv/bin/pip install plotly nbformat`, restart the kernel |

## Files

Run every script and the notebook from the repo root (the notebook switches there itself
when Jupyter starts it in `notebooks/`).

```
scripts/                  pipeline scripts (below)
notebooks/                gait_3d_pipeline_interactive.ipynb (v1), gait_3d_pipeline_v2.ipynb
calibration/              stereo_calib.npz, phone lens JSONs, printable checkerboard
docs/                     knee_marker_timestamps.md, skeleton_fit.md
data/videos/              raw videos: rollator side-by-side, phone marker videos, calibration
data/split/<name>/        <name>_left.mov, <name>_right.mov (split_video.py)
output/pose/              RTMPose runs: <name>_<side>_legs/ (video_pose_legs.py)
output/markers/           marker runs: <video>_knee/, <video>_markers/ (marker_gait*.py)
output/pipeline/<name>/   lower-body CSVs, 3D CSV and viewer, knee plots (lower_body.py, notebook)
output/skeleton_fit/<name>/  skeleton-fit 3D, knee angles, check plot (skeleton_fit.py)
output/calib_debug/       detected checkerboard corners (calibrate_stereo.py)
```

| File | Role |
|---|---|
| `scripts/calibrate_stereo.py` | stereo calibration from a side-by-side checkerboard video |
| `scripts/split_video.py` | side-by-side video → left / right videos |
| `scripts/video_pose_legs.py` | RTMPose on the legs (person detect → leg crop → pose) |
| `scripts/video_pose.py` | RTMPose on the whole frame (older; `video_pose_legs.py` imports its helpers) |
| `scripts/lower_body.py` | keypoints.jsonl → lower-body CSV |
| `notebooks/gait_3d_pipeline_interactive.ipynb` | **main notebook**: cleaning, 3D, viewer, knee angles, marker comparison |
| `scripts/skeleton_fit.py`, `docs/skeleton_fit.md` | experimental v2: rigid leg model fitted to both views (section 5b) |
| `notebooks/gait_3d_pipeline_v2.ipynb` | v2 step by step: fit, checks, knee angles, v1 vs v2 vs markers |
| `scripts/compare_v1_v2_markers.py` | v1 vs v2 vs markers, both legs, one figure + score table |
| `scripts/marker_gait.py` | phone calibration, recording, full-marker angles |
| `scripts/marker_gait_knee.py` | knee angle from thigh + shin markers only |
| `scripts/knee_segments.py`, `docs/knee_marker_timestamps.md` | segments where the knee markers are visible (walk1dec8 / test2) |
| `scripts/compare_knee_segments.py` | 13-panel marker vs marker comparison |
| `scripts/side_by_side_knee.py` | 2×2 comparison video with scrolling graph (`--joints hip knee`, `--stand` for the full marker set) |
| `scripts/compare_joints_3d.py` | 3D hip/knee vs full marker set: stats and plot |
| `calibration/stereo_calib.npz` | current stereo calibration (calibdec8) |
| `calibration/calib_iphone_approx.json` | guessed iPhone lens values (replace with a real calibration) |
| `calibration/calib_phone_dec8.json` | phone lens calibration from 8 Dec (focal length/centre only, distortion 0) |
| `calibration/checkerboard_9x6_24mm_A4.pdf` | printable calibration board |

`data/` and `output/` are not in git: videos are large and show people, and the outputs are
regenerated by the steps above. Older scripts, notebooks and scratch files are kept on the
`test` branch.
