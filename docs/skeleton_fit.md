# Skeleton-constrained triangulation (`scripts/skeleton_fit.py`)

Fits a rigid leg model (fixed thigh, shank and foot lengths; 9 parameters per leg per frame: hip
position, thigh / shank / foot direction) to **both camera views at once** by minimising the
confidence-weighted reprojection error, instead of triangulating each joint on its own (DLT).
RTMPose 2D keypoints and the notebook's cleaning (`THR`, left/right swap removal) are unchanged.

```bash
.venv/bin/python scripts/skeleton_fit.py --name walk2dec8 --calib calibration/stereo_calib.npz \
    --start 1.0 --stand 29.5 32.5          # START / END / STAND in video seconds, as in the notebook
```

Output in `output/skeleton_fit/<name>/`: `_3d_fit.csv` (joints, residual, flag), `_angles_fit.csv`
(knee raw / zeroed / corrected for the fit **and** for DLT + Butterworth), `_skeleton_fit.png`.

## Defaults

| Setting | Default | Why |
|---|---|---|
| Bone lengths | median DLT length over the **whole clip** (`--bones clip`) | see below |
| Knee zero | mean over `--stand` | as in the notebook |
| Weight | confidence (`--conf-power 1`) | design |
| Smoothness | 5 px per cm of joint motion between frames | middle of 1 / 5 / 15; never the worst on either recording |
| Start of each frame | previous frame's fit; first frame from DLT (`--init prev`) | design; `both` (also restart from DLT) only adds pose flips |
| Loss | linear (Levenberg–Marquardt) | design; `--loss soft_l1` is an option (mixed result) |
| Knee limit | penalty above 150° | design; flexion ≥ 0 by construction |
| Flag | `high_resid` if residual > 3 × the recording median; `unseen` if hip, knee or ankle is missing in both cameras | – |

## Bone lengths: standing segment vs whole clip

Knee (right, unless noted), RMSE in degrees against the markers at `SCALE = 0.59` with the
standing zero. Each cell spans the 6 runs of the grid (init prev / both × smoothness 1 / 5 / 15; linear loss).

| Recording | Standing median | Whole-clip median | Better |
|---|---|---|---|
| **walk2dec8** (main recording, 6,632 marker frames) | 10.9–11.2 (r 0.88–0.89) | **9.5–9.8** (r 0.92–0.93) | clip, in every setting |
| walk1dec8 (13 segments, 935 frames; weak reference) | **8.1–10.8** | 8.5–11.0 | stand in 5 of 6 settings, by up to 1.0 |
| walk1Dec14 left (sync from cross-correlation only, r 0.75) | **9.14–9.15** | 9.34–9.37 | tie |

Following the handoff rule (walk2dec8 decides; walk1dec8 never chooses a variant), the default is
the **whole-clip median**. The bone-length plot shows why: the DLT thigh is 34–35 cm while standing
but 28–30 cm during bends. RTMPose's hip point is not consistent between the two views (the hip
reprojects about 67 px off in DLT, against 25–30 px for knee and ankle), so the measured thigh
shrinks when the knee bends. A length taken only from standing cannot fit the bent frames, while the
whole-clip median sits between the two. A standing window is also short (31–91 frames here),
against about 3,400 frames for the whole clip.

## Against v1 (DLT + Butterworth): not better yet

| Recording | Variant | r | RMSE @0.59 | RMSE @1.0 | Scale (LS) | Jitter (°/frame²) |
|---|---|---|---|---|---|---|
| walk2dec8 | DLT + Butterworth (v1) | **0.949** | **7.8** | 22.1 | 0.59 | 1.6 |
| | skeleton fit (clip, init prev, smoothness 5) | 0.923 | 9.8 | 17.3 | 0.66 | 4.7 |
| | skeleton fit + soft_l1 | 0.935 | 9.4 | **16.1** | 0.68 | 3.0 |
| walk1dec8 | DLT + Butterworth (v1) | **0.965** | **6.0** | 13.2 | 0.68 | 0.9 |
| | skeleton fit (clip, init prev, smoothness 5) | 0.873 | 9.7 | 20.2 | 0.58 | 4.4 |

v1 reproduces the handoff baseline (walk2dec8 r 0.949 / 7.8°; walk1dec8 0.965 / 6.0°).

- On r and RMSE at the fixed scale, the fit is **worse** than v1 on both good recordings.
- On walk2dec8, the scale the fit needs moves towards 1.0 (0.66–0.68 vs 0.59, and RMSE without
  any scale is 16–17° vs 22°). That is the gain error the handoff wants removed upstream, but the
  shape gets worse.
- Main failure: during bends the model can flip between two poses that match the 2D points about
  equally well (knee towards vs away from the camera; angle jumps of about 40°). Restarting from
  DLT every frame (`--init both`) makes this worse. Smoothness 1–15 px/cm does not remove it.
- Cause, as far as we can tell: the inconsistent hip point above, on top of a calibration with about
  7 px stereo error. The design note's limits ("a keypoint wrong in both views", "a biased bone
  length", "calibration errors") apply here.

Possible next steps: drop or downweight the hip in the fit and model the pelvis from both hips
together; a whole-sequence fit with symmetric (zero-lag) smoothness instead of frame by frame;
a better calibration (< 2 px).

The comparison was run with throw-away scripts (not in the repo). The walk1dec8 calibration is
`calibration/stereo_calib_walk1dec8.npz` on the `pipeline-v2` branch.
