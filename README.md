<a id="readme-top"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="Rollator Gait Analysis: markerless 3D gait analysis from two webcams on a walker" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#how-it-works"><strong>How it works</strong></a> &middot;
  <a href="#quickstart"><strong>Quickstart</strong></a> &middot;
  <a href="#results"><strong>Results</strong></a> &middot;
  <a href="#known-limits-and-next-steps"><strong>Limits</strong></a> &middot;
  <a href="https://itsmeonli.github.io/rollator-gait-analysis/"><strong>Web manual</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/pose-RTMPose%20(rtmlib)-6f42c1?style=flat-square" alt="RTMPose via rtmlib">
  <img src="https://img.shields.io/badge/OpenCV-contrib-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV contrib">
  <img src="https://img.shields.io/badge/test%20RMSE-7.3%C2%B0%20(knee)-2f9e44?style=flat-square" alt="Knee test RMSE 7.3 degrees">
  <img src="https://img.shields.io/badge/status-research%20prototype-f08c00?style=flat-square" alt="Status: research prototype">
</p>

**Two webcams on a rollator film the user's legs. RTMPose finds the 2D joints in each view, stereo
triangulation lifts them to 3D, and joint angles come from the 3D skeleton. No markers on the
person are needed.**

The knee is the first joint that is fully evaluated. Hip, ankle and wider gait measures build on the
same 3D output. ArUco markers filmed from the side by two phones are the **reference** used to judge
the angles. They are never an input to the pipeline.

| | |
|---|---|
| **Input** | one side-by-side video from 2 rollator webcams, 37 cm apart, 4320×3840 at 30 fps |
| **Output** | 3D lower-body joints (cm) as CSV, an interactive 3D viewer (HTML), knee flexion curves |
| **Reference** | 2 phones at the sides (~60 fps) and ArUco markers on hip, thigh, shin and ankle |
| **Accuracy** | knee **7.3° RMSE** on held-out test windows, r 0.96–0.97 (one recording, one person) |

---

## How it works

<table>
<tr>
<td width="34%" align="center"><img src="assets/rollator-rig.jpg" alt="The rollator: red frame, a webcam on each handle, a laptop recording on the seat" width="100%"><br><sub>The rig: one webcam per handle, laptop records both</sub></td>
<td width="66%" align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/setup-dark.svg"><img src="assets/diagrams/setup-light.svg" alt="Top view: two rollator cameras 37 cm apart face the person; two phones film from the sides as reference" width="100%"></picture></td>
</tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/pipeline-dark.svg">
    <img src="assets/diagrams/pipeline-light.svg" alt="Pipeline: stereo calibration, split video, RTMPose per camera, lower-body CSV, notebook producing 3D and knee angles; phone markers give reference angles; both meet in a train/test score" width="100%">
  </picture>
</p>

Steps 1–5 are the pipeline. Steps 6–7 produce the reference angles, which only meet the pipeline in
the final train/test score. Inside the notebook the order is fixed:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/notebook-dark.svg">
    <img src="assets/diagrams/notebook-light.svg" alt="Notebook: clean 2D, triangulate, bone gate, fill gaps and smooth, knee flexion, fit on train windows, score on test windows, TEST_RMSE" width="100%">
  </picture>
</p>

> [!TIP]
> The diagrams are Excalidraw files. Open `assets/diagrams/*.excalidraw` on
> [excalidraw.com](https://excalidraw.com) to edit them, then re-export light and dark SVGs.

---

## Quickstart

Run everything from the repo root. The notebook moves there by itself when Jupyter starts it in `notebooks/`.

```bash
python3 -m venv .venv
.venv/bin/pip install rtmlib onnxruntime opencv-contrib-python numpy pandas scipy \
                      matplotlib plotly nbformat ipykernel
```

> [!NOTE]
> `opencv-contrib-python` (or `opencv-python` ≥ 4.7) provides ArUco; `plotly` + `nbformat` build the
> 3D viewer. The first RTMPose run downloads its models to `~/.cache/rtmlib/hub/checkpoints/`.

**Print once**, at 100 % / "Actual size", then measure. If you reprint, measure again and change
`--square` (calibration) and `--bar-mm` (markers).

| File | What | Measured after printing |
|---|---|---|
| `calibration/checkerboard_9x6_24mm_A4.pdf` | 10×7 squares = 9×6 inner corners | one square = **22.92 mm** (printed at 95.5 %) |
| `aruco_gait_markers_A4.pdf` <!-- TODO: not in the repo; add it or say where it comes from --> | leg markers: right IDs 1–6, left IDs 11–16 | 50 mm check bar = **47.5 mm** |

**Full run for one take** (edit the names; `N` is the rollator video `data/videos/$N.mov`):

```bash
N=walk1Dec15
PY=.venv/bin/python
$PY scripts/calibrate_stereo.py data/videos/calibDec15.mov --cols 9 --rows 6 --square 2.292 \
    --lens k1 --out calibration/stereo_calib_Dec15_k1.npz                                   # 1  stereo calibration
$PY scripts/split_video.py data/videos/$N.mov                                                # 2  side-by-side -> L / R
mkdir -p output/pipeline/$N
for S in left right; do
  $PY scripts/video_pose_legs.py data/split/$N/${N}_$S.mov --out output/pose/${N}_${S}_legs  # 3  RTMPose
  $PY scripts/lower_body.py output/pose/${N}_${S}_legs \
      --out output/pipeline/$N/${N}_${S}_lower_body.csv                                       # 4  lower-body CSV
done
# 5  notebooks/gait_3d_pipeline_v1_eval.ipynb: set DATA_DIR, NAME, CALIB, START, END, STAND, MARKER_R/L, LAGS
#    then Restart & Run All

# reference only (6 once per phone, 7 per take); --static is in PHONE time = STAND - lag
$PY scripts/marker_gait.py analyze data/videos/left$N.MOV  --calib calibration/calib_phone_left_Dec15.json  --static A B
$PY scripts/marker_gait.py analyze data/videos/right$N.MOV --calib calibration/calib_phone_right_Dec15.json --static C D
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Recording checklist

One session, **cameras never moved** between steps:

1. **Calibration video first.** Move the checkerboard slowly in front of both rollator cameras: near, far, tilted ~30° in different directions, held still at each pose, reaching the image corners. 30–60 s, same resolution as the takes.
2. **Framing.** Hips **well inside the image**, ~10–15 % of the frame above them, also during knee raises. Hips at the top edge are the largest known error.
3. **Stand still, legs straight, 3–4 s**, hands off the rollator, seen by all cameras. This is the knee zero (`STAND`).
4. **A sync event every camera sees** (fast knee lift, flash at all cameras) at start and end. The rollator video has **no audio**; the phones can be synced to each other by a clap.
5. **Tight clothing.** Loose trousers hide the knee from RTMPose and let skin markers slide.
6. **Phones:** tripod, knee height, 90° side view, whole leg in frame, 60 fps, focus and exposure locked, good light.
7. **Write down the times:** standing window, sync events, each activity's start and end.

---

## Pipeline, step by step

| # | Script | Does | Writes |
|---|---|---|---|
| 1 | `calibrate_stereo.py` | finds the board in both halves, calibrates each lens, then cam R relative to cam L. `--square` is in **cm**, so the 3D is in cm | `calibration/stereo_calib.npz` (K, D, R, T, errors), `output/calib_debug/` |
| 2 | `split_video.py` | 4320×3840 → two 2160×3840 videos, frame-synced (same file) | `data/split/<name>/<name>_{left,right}.mov` |
| 3 | `video_pose_legs.py` | person detect → leg crop → RTMPose `body_with_feet` (Halpe-26), `balanced`. ~7 fps on a Mac CPU | `output/pose/<name>_<side>_legs/` `keypoints.jsonl`, `meta.json`, `pose.mp4` |
| 4 | `lower_body.py` | keeps 13 joints (hips, hip centre, knees, ankles, toes, heels) | `<name>_{left,right}_lower_body.csv`: `time, video_frame, <joint>_x/_y/_conf` |
| 5 | `gait_3d_pipeline_v1_eval.ipynb` | clean → 3D → bone gate → smooth → knee angle → train/test score | `<name>_v1eval_3d.csv`, `<name>_v1eval_3d_viewer.html` |
| 6 | `marker_gait.py calibrate` | phone lens calibration, once per phone, resolution and orientation | `calibration/calib_phone_*.json` |
| 7 | `marker_gait.py analyze` | ArUco detection → hip / knee / ankle angles, zeroed and 6 Hz filtered | `output/markers/<video>_markers/` `angles.csv`, `markers.csv`, `angles.png`, overlay video |
| 8 | `side_by_side_knee.py`, `compare_joints_3d.py` | optional: 2×2 comparison video with scrolling graph; 3D hip/knee vs markers, lag search | video, plots |

<details>
<summary><b>1 · Stereo calibration: what "good" looks like</b></summary>

| Check | Good | Current (Dec15, k1) |
|---|---|---|
| stereo error | < 1 px (< 2 px acceptable) | 8.2 px (too high) |
| distance between cameras | matches a ruler to ~1 cm | 37.2 cm |
| debug images | coloured corners on the board, same order in both halves | – |

Name the output per session with `--out`, e.g. `stereo_calib_Dec15_k1.npz`. The current one uses `--lens k1`:
the full model gave an unstable k3 on cam R (use `k1` or `k1k2` when the board did not reach the image edges). It is only valid for that camera position: recalibrate whenever
the cameras are mounted or bumped.

</details>

<details>
<summary><b>3 · RTMPose options</b></summary>

`--no-video` skips `pose.mp4`; `--mode performance` uses the larger model. `scripts/draw_pose_video.py`
draws saved keypoints onto the video later, without running RTMPose again. File names in step 4 must
end in `_left_lower_body.csv` / `_right_lower_body.csv`.

</details>

<details>
<summary><b>6–7 · Phone calibration and marker options</b></summary>

```bash
mkdir -p data/calib_phone_left && ffmpeg -i data/videos/leftCalibDec15.MOV -vf fps=2 data/calib_phone_left/%03d.png
.venv/bin/python scripts/marker_gait.py calibrate --images "data/calib_phone_left/*.png" --square 22.92 \
    --out calibration/calib_phone_left_Dec15.json
```

- Film the board in the same phone orientation as the takes, covering the corners. Side-view angles barely depend on the lens, so `calibration/calib_iphone_approx.json` works until a real calibration exists.
- `--static START END` (seconds **in the phone video**, = `STAND − lag`): always use it, otherwise the marker zero depends on how the markers sit.
- `--remap WORN=AS` uses a marker worn elsewhere (e.g. `--remap 13=3`).
- Knee from two markers only (thigh 3 + shin 4, or 13 + 14 with `--leg l`): `scripts/marker_gait_knee.py <video> --calib ... --static START END`.
- Markers under ~20 px wide or blurred are not decoded; the script reports the detection rate.

</details>

<details>
<summary><b>Sync: the <code>LAGS</code> in the notebook</b></summary>

The rollator video has no sound and the phones cannot see its flash, so each phone gets a fixed lag:
**rollator time = phone time + lag**.

1. Rough value from a sync event visible in both videos.
2. Refine with `compare_joints_3d.py`, which searches ±0.5 s around `--lag` on the knee (needs the notebook's 3D CSV):
   ```bash
   .venv/bin/python scripts/compare_joints_3d.py --name walk1Dec15 --markers output/markers/rightWalk1Dec15_markers \
       --stand 75 79 --lag 21.4 --leg r
   ```
3. Check that `lag_left − lag_right` matches the phones' clap sync. A wrong lag is usually off by one stride (~1 s).

walk1Dec15: left 14.700 s, right 21.383 s, difference −6.68 s = audio sync.

</details>

<details>
<summary><b>8 · Comparison video</b></summary>

```bash
.venv/bin/python scripts/side_by_side_knee.py --name walk1Dec15 \
    --markers output/markers/rightWalk1Dec15_markers --marker-name rightWalk1Dec15 \
    --offset -21.383 --no-clips --joints hip knee --stand 75 79 \
    --csv3d output/pipeline/walk1Dec15/walk1Dec15_v1eval_3d.csv
```

2×2 video (both pose overlays, 3D skeleton, phone marker overlay) plus a scrolling hip/knee graph.

</details>

---

## The notebook

Open **`notebooks/gait_3d_pipeline_v1_eval.ipynb`**, edit the config cell, then **Restart & Run All**.
Change one setting, rerun, and compare **`TEST_RMSE`**: the windows, marker cleaning and fit rule stay
fixed, so lower means a better pipeline.

| Step | |
|---|---|
| 1–3 | config; load both CSVs, cut to `START`–`END`; helpers (linear gap fill, zero-lag 4th-order Butterworth) |
| 4–6 | **2D cleaning per camera:** confidence < `THR`; **left/right swaps** (hips on the wrong side) drop all L/R joints ± `PAD` frames; **collapsed hips** (legs overlap) drop both hips in that camera; check plot |
| 7 | **triangulation** (undistort, DLT) → cm, cam L frame (x right, y down, z depth); only points kept in both cameras |
| 7b | **bone gate:** each bone's median length over the clip is its true length; a frame off by more than `BONE_GATE` drops the lower joint. Then gap fill + Butterworth per 3D axis |
| 8 | checks: reprojection error (walk1Dec15 median ~24 px), bone lengths over time |
| 9–10 | 3D viewer HTML (slider, play, rotate, zoom); 3D CSV with `dropped_L/R` and `gated_<joint>` flags |
| 11 | knee flexion = 180° − 3D angle(knee→hip, knee→ankle), zeroed on `STAND` |
| 12 | **train/test accuracy** against the markers ([Evaluation](#evaluation)) |

<details>
<summary><b>Config values for walk1Dec15</b></summary>

| Setting | Meaning | walk1Dec15 |
|---|---|---|
| `DATA_DIR`, `NAME` | where the two lower-body CSVs are | `output/pipeline/walk1Dec15`, `walk1Dec15` |
| `CALIB` | stereo calibration | `calibration/stereo_calib_Dec15_k1.npz` |
| `START`, `END` | seconds kept, rollator time | `28.0`, `488.0` |
| `THR` | RTMPose confidence below which a point is removed | `0.3` |
| `PAD` | extra frames removed around a left/right swap | `2` |
| `HIP_COLLAPSE` | drop both hips when their 2D distance < this × its median (`None` = off) | `0.6` |
| `CUTOFF` | Butterworth cutoff, Hz | `6` |
| `BONE_GATE` | allowed bone-length error before the lower joint is dropped | `0.30`, heel `0.60` |
| `STAND` | standing still, legs straight (knee zero), s | `(75.0, 79.0)` |
| `SCALE` | old fixed knee scale (step 11 plot, reference row only) | `0.59` |
| `MARKER_R`, `MARKER_L` | marker `angles.csv` per knee | `output/markers/{right,left}Walk1Dec15_markers/angles.csv` |
| `LAGS` | rollator time = phone time + lag | `{'left': 14.700, 'right': 21.383}` |
| `MARKER_RANGE`, `MARKER_MAX_SPEED`, `GLITCH_PAD`, `MAX_MISSING` | marker cleaning; keep fixed when comparing | `(-30, 170)`, `1500`, `0.5`, `0.5` |

</details>

---

## Evaluation

walk1Dec15 is the only recording with good markers on both knees. Its activities are split into
**train** (~250 s) and **test** (~125 s) windows in `scripts/train_test_eval.py`. The split tests
generalisation on purpose: train has curls and squats *with* the rollator, test has them *without* it.

1. **Clean the markers:** angles outside −30…170° or faster than 1500°/s are cut ±0.5 s; a window missing more than half its marker data is dropped.
2. **Fit** `markers ≈ scale × ours + offset` by least squares on the **train** samples.
3. **Score** the **test** samples: RMSE, MAE, bias, r per knee; `both` pools the knees.

<details>
<summary><b>Train / test windows by activity</b></summary>

| Type | Train segments | Test segments |
|---|---|---|
| Standing | 2, 5, 8, 17, 20, 23 | 12, 27 |
| Static hold | 6 (curl hold), 26 (knee-up hold) | 24 (squat hold) |
| Fast | 7 (swings), 18 (hip swings) | 13 (mixed kicks) |
| Repeated curls / raises | 10, 15 (curls, rollator) | 11 (knee raises), 25 (curls, hands off) |
| Squats | 16 (with rollator) | 22 (no rollator) |
| Other | 3 (small bends), 9 (hip extension), 14, 19 | – |

The notebook lists every window with its frame numbers in all three videos, so you can seek straight
to it. For another recording, put its windows in `TRAIN` / `TEST` / `LABELS` or skip step 12.

</details>

**Definitions.** *Knee flexion*: 0° = straight, larger = more bent. *Zeroing*: RTMPose points and skin
markers are not at the joint centres, so a straight leg does not read 0°; step 11 subtracts the
`STAND` mean, step 12 fits the offset on train instead (for patients who stand with bent knees: `raw −
raw_standing + goniometer value`). *r vs RMSE*: r measures shape and timing only (a curve twice too
big still has r = 1); RMSE is the error in degrees. Trust scores only when scale and offset were fitted
on different data.

---

## Results

walk1Dec15, 16 Dec 2026. **One recording, one person, one session.**

| Version | Test RMSE, left | Test RMSE, right | **Test RMSE, both** |
|---|---|---|---|
| No fit: standing zero × 0.59 (old method) | 14.7° | 16.6° | – |
| Fitted, no bone gate | 9.4° | 10.2° | 9.9° |
| + bone gate 0.30 (heel 0.60) | 9.0° | 7.1° | 8.1° |
| **+ hip collapse 0.6 (current)** | **7.5°** | **7.1°** | **7.3°** |

- Fitted scale **0.97** on both knees: the upstream fixes moved it from 0.59 towards 1. Train RMSE 7.2°, test r 0.96–0.97.
- Error by activity (before hip collapse): squats 4.0°, standing 6.4°, static holds 7.6°, curls/raises 7.9°, other 8.9°, fast 9.2°.
- Tried and not kept: Butterworth 3–10 Hz (all within 0.13°); bone gate 0.35 (same as 0.30); per-joint swap correction using both cameras (worse: with side-by-side cameras a crossed pairing is absorbed as wrong depth); skeleton-constrained fit, v2 (worse than DLT so far, see [`docs/skeleton_fit.md`](docs/skeleton_fit.md)).

> [!IMPORTANT]
> **Good for trends and rep-to-rep comparison within one exercise** (peak errors over repeats have a
> stable mean, SD ~1–5°). **Not yet good for absolute angles** better than ~±5–10° or for comparing
> across exercises: the gain against the markers ranges ~0.45–1.15 by activity, and the standing zero
> drifts ~±5° over a session.

---

## Known limits and next steps

- **Hips at the top edge of the frame.** The hips are < 500 px from the top in ~91 % of frames. During knee raises the hip leaves the image, RTMPose guesses a confident position inside it, and both cameras guess the same, so no check catches it (knee +16°, hip +36° at frame 5124). *Fix:* reframe the cameras; for existing videos, detect top-edge truncation and hold the hip while flagged.
- **Overlapping legs.** RTMPose guesses hidden joints (ankles, the far hip). Collapsed hips are handled (`HIP_COLLAPSE`), other guessed joints are not. *Fix:* a side camera (60–90°), or drop the bad view and use bone lengths.
- **Stereo calibration error 8.2 px** (target < 1–2 px).
- **Geometry.** Front-facing cameras see knee bending mostly as depth, the least accurate direction.
- **Per-recording values** are typed by hand (`START`, `END`, `STAND`, `LAGS`, calibration file). A video without markers needs a frozen scale and zero rule.

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Fix |
|---|---|
| Notebook: `name 't' is not defined` or odd results after edits | stale kernel: **Restart & Run All** |
| Reprojection error > 100 px | calibration does not match the video (cameras moved), or halves swapped |
| Thigh length jumps or is far from 38–45 cm | check calibration, `THR`, the swap plot (step 6), the bone-gate plot (7b) |
| Knee angle spikes | something in front of a camera, legs crossing, hips out of frame; check `pose.mp4` at that frame |
| `Only N frames where BOTH cameras see the board` | hold the board where both cameras see all of it |
| Low marker detection rate | markers too small or blurred: film closer, more light, 60 fps |
| A test window shows `DROPPED (missing)` | the phone lost the markers there; nothing to fix in the pipeline |

</details>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Repository map

```
scripts/         pipeline + reference + comparison scripts
notebooks/       gait_3d_pipeline_v1_eval.ipynb (main), _interactive (original v1), _v2 (skeleton fit)
calibration/     stereo calibrations (.npz), phone lens JSONs, printable checkerboard
docs/            skeleton-fit (v2) write-up, older marker timestamps
assets/          banner, rig photo, Excalidraw diagrams (.excalidraw + light/dark SVG)
data/  output/   not in git: videos are large and show people; outputs are regenerated
```

| Main path | Side scripts |
|---|---|
| `calibrate_stereo.py`, `split_video.py`, `video_pose_legs.py` (uses helpers from `video_pose.py`), `lower_body.py`, `train_test_eval.py` | `skeleton_fit.py` + `compare_v1_v2_markers.py`: v2 rigid-leg fit, not better than DLT yet |
| `marker_gait.py` (calibrate / record / analyze), `marker_gait_knee.py` | `draw_pose_video.py`: redraw `pose.mp4` from saved keypoints |
| `compare_joints_3d.py`, `side_by_side_knee.py` | `knee_segments.py`, `compare_knee_segments.py`: earlier walk1dec8 / test2 recordings |

Current calibrations: `calibration/stereo_calib_Dec15_k1.npz` (rollator) and
`calibration/calib_phone_{left,right}_Dec15.json` (phones).

---

<p align="center">
  <sub>Rollator gait analysis · RTMPose + stereo triangulation, checked against ArUco markers.</sub>
  <!-- TODO: add a LICENSE file and name it here -->
</p>
