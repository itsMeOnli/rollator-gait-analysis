"""
Skeleton-constrained triangulation (v2): fit a rigid leg model to both camera views at once.

Standard DLT places hip, knee and ankle independently, so a 2D error in one camera stretches the
bones and distorts the knee angle. Here each leg is a stick model with FIXED bone lengths
(thigh, shank, foot = ankle -> big toe), and per frame we fit 9 parameters

    hip position (3), thigh direction (2), shank direction (2), foot direction (2)

by minimising the confidence-weighted reprojection error in both cameras
(scipy least_squares, Levenberg-Marquardt; `--loss soft_l1` for a robust trust-region fit), plus
  - temporal smoothness: SMOOTH * (joint_t - joint_{t-1})   [px per cm, on the 3D joints]
Each frame starts from the previous fit (the first from DLT). `--init both` also tries the DLT
pose every frame; it does not help and lets the fit hop between the two depth-mirrored leg poses.
  - knee limit: KNEE_LIM_W * max(0, flexion - 150 deg)       (flexion >= 0 holds by construction)

Bone lengths are calibrated ONCE per recording as the median DLT length over the whole clip
(after START/END). The median over the standing segment STAND (`--bones stand`) was compared
against the knee markers and lost on walk2dec8, the main recording (RMSE 1.2-1.6 deg worse,
r 0.89 vs 0.92-0.93 in every setting), won only on walk1dec8 (13 short segments, weak reference),
and tied on walk1Dec14; see docs/skeleton_fit.md. STAND is still required: it gives the knee zero.

Cleaning is the notebook's: confidence < THR -> missing, left/right swap frames (+-PAD) -> missing.
A missing point simply contributes nothing; a joint seen in only ONE camera still constrains the fit.

Output (output/skeleton_fit/<name>/):
  <name>_3d_fit.csv      hip/knee/ankle/big_toe per leg (cm, cam L coords) + per-leg residual, n_obs, flag
  <name>_angles_fit.csv  knee flexion raw / zeroed / corrected (fit) and DLT + Butterworth for comparison
  <name>_skeleton_fit.png  knee angles, bone lengths, residual

Example (walk2dec8):
    .venv/bin/python scripts/skeleton_fit.py --name walk2dec8 --calib calibration/stereo_calib.npz \
        --start 1.0 --stand 29.5 32.5
"""
import argparse
import os
import time as _time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

FS = 30
CUTOFF = 6           # Hz, Butterworth for the DLT comparison curve (as in the notebook)
SIDES = ('left', 'right')
CHAIN = ('hip', 'knee', 'ankle', 'big_toe')     # model joints, proximal -> distal
BONES = ('thigh', 'shank', 'foot')
KNEE_MAX = 150.0     # deg, upper knee limit
KNEE_LIM_W = 10.0    # px per deg beyond the limit


# ---------------------------------------------------------------- loading + cleaning (notebook)

def load(data_dir, name, start, end):
    cams = {c: pd.read_csv(f'{data_dir}/{name}_{c}_lower_body.csv') for c in ('left', 'right')}
    assert len(cams['left']) == len(cams['right']), 'the two cameras must have the same number of frames'
    t_all = cams['left']['time'].to_numpy()
    keep = (t_all >= start) & (t_all <= (end if end is not None else np.inf))
    return {c: d[keep].reset_index(drop=True) for c, d in cams.items()}


def swap_mask(df, pad):
    """True on frames where the hips are on the wrong side of the image."""
    side = (df['left_hip_x'] > df['right_hip_x']).to_numpy()
    wrong = side != (side.mean() > 0.5)
    if pad:
        wrong = np.convolve(wrong, np.ones(2 * pad + 1), mode='same') > 0
    return wrong


def points_2d(df, joints, thr, pad):
    """Cleaned pixels (frames, joints, 2) with NaN where removed, and confidence (frames, joints)."""
    drop = swap_mask(df, pad)
    P = np.full((len(df), len(joints), 2), np.nan)
    C = np.zeros((len(df), len(joints)))
    for k, j in enumerate(joints):
        x, y, c = (df[f'{j}_{s}'].to_numpy(float) for s in ('x', 'y', 'conf'))
        bad = ~(c >= thr)
        if j.startswith(('left_', 'right_')):
            bad |= drop
        P[~bad, k] = np.c_[x, y][~bad]
        C[~bad, k] = c[~bad]
    return P, C, drop


# ---------------------------------------------------------------- geometry

class Rig:
    """Stereo rig. 2D points are undistorted once, so projection inside the fit is pinhole only."""

    def __init__(self, path):
        cal = np.load(path)
        self.K_L, self.D_L, self.K_R, self.D_R, self.R, self.T = (
            cal[k].astype(float) for k in ('K_L', 'D_L', 'K_R', 'D_R', 'R', 'T'))
        self.T = self.T.reshape(3)
        self.baseline = np.linalg.norm(self.T)
        self.err_stereo = float(cal['err_stereo']) if 'err_stereo' in cal else np.nan

    def undistort(self, P, cam):
        """Pixels -> undistorted pixels (same K). NaN stays NaN."""
        K, D = (self.K_L, self.D_L) if cam == 'left' else (self.K_R, self.D_R)
        out = np.full_like(P, np.nan)
        ok = ~np.isnan(P).any(-1)
        if ok.any():
            out[ok] = cv2.undistortPoints(P[ok].reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        return out

    def project(self, X):
        """(n, 3) cam-L points -> undistorted pixels in cam L and cam R, each (n, 2)."""
        def pin(Xc, K):
            return (Xc[:, :2] / Xc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
        return pin(X, self.K_L), pin(X @ self.R.T + self.T, self.K_R)

    def triangulate(self, uL, uR):
        """DLT on undistorted pixels (as the notebook). (n, 2) each -> (n, 3), NaN where not in both."""
        X = np.full((len(uL), 3), np.nan)
        ok = ~np.isnan(uL).any(-1) & ~np.isnan(uR).any(-1)
        if ok.any():
            nL = cv2.undistortPoints(uL[ok].reshape(-1, 1, 2), self.K_L, None).reshape(-1, 2)
            nR = cv2.undistortPoints(uR[ok].reshape(-1, 1, 2), self.K_R, None).reshape(-1, 2)
            P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = np.hstack([self.R, self.T.reshape(3, 1)])
            Xh = cv2.triangulatePoints(P1, P2, nL.T, nR.T)
            X[ok] = (Xh[:3] / Xh[3]).T
        return X


def direction(a, b):
    """Unit vector from two angles. Pole along x (sideways), where leg bones almost never point."""
    ca = np.cos(a)
    return np.array([np.sin(a), ca * np.cos(b), ca * np.sin(b)])


def angles_of(v):
    v = v / np.linalg.norm(v)
    return np.arcsin(np.clip(v[0], -1, 1)), np.arctan2(v[2], v[1])


def forward(theta, L):
    """theta (9,) -> joints (4, 3): hip, knee, ankle, big toe."""
    hip = theta[:3]
    knee = hip + L[0] * direction(theta[3], theta[4])
    ankle = knee + L[1] * direction(theta[5], theta[6])
    toe = ankle + L[2] * direction(theta[7], theta[8])
    return np.stack([hip, knee, ankle, toe])


def flexion_deg(J):
    """180 - angle(knee->hip, knee->ankle), rows of J = hip, knee, ankle, ... (works on (n, 4, 3) too)."""
    u, v = J[..., 0, :] - J[..., 1, :], J[..., 2, :] - J[..., 1, :]
    c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def theta_from_joints(J, L, prev=None):
    """Initial parameters from 3D joints (DLT). Missing toe -> keep previous foot direction."""
    theta = np.zeros(9)
    theta[:3] = J[0]
    for i in range(3):
        v = J[i + 1] - J[i]
        if np.isnan(v).any():
            theta[3 + 2 * i:5 + 2 * i] = prev[3 + 2 * i:5 + 2 * i] if prev is not None else (0.0, -np.pi / 2)
        else:
            theta[3 + 2 * i:5 + 2 * i] = angles_of(v)
    return theta


# ---------------------------------------------------------------- the fit

def fit_leg(rig, uL, uR, wL, wR, L, X_init, smooth, init='prev', loss='linear', f_scale=30.0):
    """
    Fit one leg over all frames.
    uL, uR: (n, 4, 2) undistorted pixels (NaN = missing); wL, wR: (n, 4) weights (confidence, 0 = missing)
    L: (3,) bone lengths; X_init: (n, 4, 3) DLT joints for initialisation.
    Returns joints (n, 4, 3), rms reprojection residual (n,), n_obs (n,), init used (n,) 'prev'/'dlt'.
    """
    n = len(uL)
    sL, sR = np.sqrt(wL)[..., None], np.sqrt(wR)[..., None]
    oL, oR = np.nan_to_num(uL), np.nan_to_num(uR)
    n_obs = (wL > 0).sum(1) + (wR > 0).sum(1)

    def residuals(theta, f, J_prev):
        J = forward(theta, L)
        pL, pR = rig.project(J)
        r = [(sL[f] * (pL - oL[f])).ravel(), (sR[f] * (pR - oR[f])).ravel()]
        r.append(smooth * (J - J_prev).ravel() if J_prev is not None else np.zeros(12))
        r.append([KNEE_LIM_W * max(0.0, flexion_deg(J) - KNEE_MAX)])
        return np.concatenate(r)

    dlt_ok = ~np.isnan(X_init[:, :3]).any((1, 2))          # hip, knee, ankle triangulated
    if not dlt_ok.any():
        raise RuntimeError('no frame where hip, knee and ankle are triangulated: cannot initialise')
    f0 = int(np.argmax(dlt_ok))

    J_out = np.full((n, 4, 3), np.nan)
    rms = np.full(n, np.nan)
    used = np.full(n, '', dtype=object)
    thetas = np.full((n, 9), np.nan)

    def solve(f, J_prev, theta_prev):
        cands = []
        if theta_prev is not None:
            cands.append(('prev', theta_prev))
        if dlt_ok[f] and (init == 'both' or theta_prev is None):
            cands.append(('dlt', theta_from_joints(X_init[f], L, theta_prev)))
        best = None
        for tag, th0 in cands:
            if loss == 'linear':
                res = least_squares(residuals, th0, args=(f, J_prev), method='lm', x_scale='jac')
            else:
                res = least_squares(residuals, th0, args=(f, J_prev), method='trf', x_scale='jac',
                                    loss=loss, f_scale=f_scale)
            if best is None or res.cost < best[1].cost:
                best = (tag, res)
        tag, res = best
        J = forward(res.x, L)
        pL, pR = rig.project(J)
        e2 = np.r_[wL[f] * ((pL - oL[f]) ** 2).sum(1), wR[f] * ((pR - oR[f]) ** 2).sum(1)]
        wsum = wL[f].sum() + wR[f].sum()
        rms[f] = np.sqrt(e2.sum() / wsum) if wsum > 0 else np.nan
        J_out[f], thetas[f], used[f] = J, res.x, tag

    # first frame with a full DLT leg, then forward to the end and backward to the start
    solve(f0, None, None)
    for f in range(f0 + 1, n):
        solve(f, J_out[f - 1], thetas[f - 1])
    for f in range(f0 - 1, -1, -1):
        solve(f, J_out[f + 1], thetas[f + 1])
    return J_out, rms, n_obs, used


# ---------------------------------------------------------------- helpers

def fill_gaps(v):
    v = v.copy()
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return v
    idx = np.arange(len(v))
    v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
    return v


def butter_lp(v, cutoff=CUTOFF, order=4):
    b, a = butter(order, cutoff / (FS / 2), btype='low')
    return filtfilt(b, a, fill_gaps(v))


def bone_lengths(X, mask):
    """Median DLT bone lengths over frames in mask. X: (n, 4, 3) chain joints. Returns (3,), counts (3,)."""
    L, cnt = np.full(3, np.nan), np.zeros(3, int)
    for i in range(3):
        d = np.linalg.norm(X[mask, i + 1] - X[mask, i], axis=1)
        d = d[~np.isnan(d)]
        cnt[i] = len(d)
        if len(d):
            L[i] = np.median(d)
    return L, cnt


# ---------------------------------------------------------------- main

def run(a):
    data_dir = a.data_dir or f'output/pipeline/{a.name}'
    out_dir = a.out or f'output/skeleton_fit/{a.name}'
    os.makedirs(out_dir, exist_ok=True)

    cams = load(data_dir, a.name, a.start, a.end)
    t = cams['left']['time'].to_numpy()
    joints = [c[:-2] for c in cams['left'].columns if c.endswith('_x')]
    J = {j: k for k, j in enumerate(joints)}
    rig = Rig(a.calib)
    print(f'{a.name}: {t[0]:.2f}-{t[-1]:.2f} s, {len(t)} frames; calibration {a.calib} '
          f'({rig.baseline:.1f} cm baseline, stereo error {rig.err_stereo:.2f} px)')

    raw = {c: points_2d(cams[c], joints, a.thr, a.pad) for c in ('left', 'right')}
    U = {c: rig.undistort(raw[c][0], c) for c in raw}
    W = {c: raw[c][1] for c in raw}
    for c in raw:
        print(f'  cam {c[0].upper()}: {raw[c][2].sum()} swap frames removed ({raw[c][2].mean() * 100:.0f}%)')

    stand = (t >= a.stand[0]) & (t <= a.stand[1])
    if stand.sum() < 10:
        raise SystemExit(f'STAND {a.stand} has only {stand.sum()} frames after the START/END cut')

    X3d, ANG, info, rows3d = {}, {}, {}, {'time': t, 'video_frame': cams['left']['video_frame']}
    for side in a.sides:
        idx = [J[f'{side}_{j}'] for j in CHAIN]
        uL, uR = U['left'][:, idx], U['right'][:, idx]
        wL, wR = W['left'][:, idx] ** a.conf_power, W['right'][:, idx] ** a.conf_power
        X_dlt = rig.triangulate(uL.reshape(-1, 2), uR.reshape(-1, 2)).reshape(-1, 4, 3)

        L_stand, n_stand = bone_lengths(X_dlt, stand)
        L_clip, n_clip = bone_lengths(X_dlt, np.ones(len(t), bool))
        L = L_stand if a.bones == 'stand' else L_clip
        if np.isnan(L).any():
            raise SystemExit(f'{side}: bone length missing ({dict(zip(BONES, L))}); '
                             f'check STAND or use --bones clip')
        print(f'  {side} bones (cm), standing median [n]: '
              + ', '.join(f'{b} {l:.1f} [{k}]' for b, l, k in zip(BONES, L_stand, n_stand))
              + '\n  ' + ' ' * len(side) + '            whole-clip median  : '
              + ', '.join(f'{b} {l:.1f} [{k}]' for b, l, k in zip(BONES, L_clip, n_clip))
              + f'\n  {side} using: {a.bones}')

        t0 = _time.time()
        X_fit, rms, n_obs, used = fit_leg(rig, uL, uR, wL, wR, L, X_dlt, a.smooth, a.init, a.loss, a.f_scale)
        med = np.nanmedian(rms)
        flag = np.where(n_obs[:, None] == 0, 'none', 'ok')[:, 0].astype(object)
        seen = ((wL[:, :3] > 0) | (wR[:, :3] > 0)).all(1)     # hip, knee, ankle each seen in >= 1 camera
        flag[~seen] = 'unseen'
        flag[seen & (rms > a.resid_k * med)] = 'high_resid'
        print(f'  {side} fit: {_time.time() - t0:.1f} s; residual median {med:.1f} px; '
              f'flags ' + ', '.join(f'{k} {np.mean(flag == k) * 100:.0f}%' for k in ('ok', 'high_resid', 'unseen'))
              + f'; DLT start chosen in {np.mean(used == "dlt") * 100:.0f}% of frames')

        # DLT + Butterworth (the notebook / v1 path) for comparison
        X_bw = np.stack([np.stack([butter_lp(X_dlt[:, k, ax]) for ax in range(3)], -1) for k in range(4)], 1)
        X3d[side] = X_fit
        ANG[side] = {'fit': flexion_deg(X_fit), 'dlt_bw': flexion_deg(X_bw)}
        info[side] = dict(L=L, L_stand=L_stand, L_clip=L_clip, X_dlt=X_dlt, X_bw=X_bw, rms=rms, flag=flag)
        for k, j in enumerate(CHAIN):
            for ax, nm in enumerate('xyz'):
                rows3d[f'{side}_{j}_{nm}'] = X_fit[:, k, ax]
        rows3d[f'{side}_resid_px'] = rms
        rows3d[f'{side}_n_obs'] = n_obs
        rows3d[f'{side}_flag'] = flag

    pd.DataFrame(rows3d).to_csv(f'{out_dir}/{a.name}_3d_fit.csv', index=False)

    ang = {'time': t}
    for side in a.sides:
        for kind in ('fit', 'dlt_bw'):
            r = ANG[side][kind]
            zero = np.nanmean(r[stand])
            ang[f'knee_{side}_{kind}_raw'] = r
            ang[f'knee_{side}_{kind}_zeroed'] = r - zero
            ang[f'knee_{side}_{kind}_corrected'] = a.scale * (r - zero)
            if kind == 'fit':
                print(f'  {side} knee (fit): standing mean {zero:.1f} deg, corrected range '
                      f'{np.nanmin(a.scale * (r - zero)):.1f} to {np.nanmax(a.scale * (r - zero)):.1f} deg')
        ang[f'knee_{side}_valid'] = info[side]['flag'] == 'ok'
    pd.DataFrame(ang).to_csv(f'{out_dir}/{a.name}_angles_fit.csv', index=False)

    if not a.no_plot:
        plot(t, a, ANG, info, stand, f'{out_dir}/{a.name}_skeleton_fit.png')
    print('saved', out_dir)


def plot(t, a, ANG, info, stand, path):
    fig, axes = plt.subplots(4, len(a.sides), figsize=(8 * len(a.sides), 13), sharex=True, squeeze=False)
    for c, side in enumerate(a.sides):
        inf = info[side]
        ax = axes[0, c]
        ax.plot(t, ANG[side]['dlt_bw'], color='lightgray', lw=1.2, label='DLT + Butterworth (v1)')
        ax.plot(t, ANG[side]['fit'], color='tab:red' if side == 'right' else 'tab:blue', lw=1, label='skeleton fit')
        ax.axvspan(*a.stand, color='tab:green', alpha=0.15, label='STAND')
        ax.set_title(f'{side} knee flexion, raw (deg)'); ax.legend(fontsize=8, loc='upper right')
        # bone lengths: DLT per frame vs fixed model length
        for i, b in enumerate(BONES[:2]):
            ax = axes[1 + i, c]
            d = np.linalg.norm(inf['X_dlt'][:, i + 1] - inf['X_dlt'][:, i], axis=1)
            ax.plot(t, d, '.', ms=1.5, color='lightgray', label='DLT per frame')
            ax.axhline(inf['L'][i], color='k', lw=1.2, label=f'model {inf["L"][i]:.1f} cm ({a.bones})')
            other = inf['L_clip'][i] if a.bones == 'stand' else inf['L_stand'][i]
            ax.axhline(other, color='tab:orange', lw=1, ls='--',
                       label=f'{"whole clip" if a.bones == "stand" else "standing"} median {other:.1f} cm')
            ax.axvspan(*a.stand, color='tab:green', alpha=0.15)
            ax.set_ylim(0.5 * inf['L'][i], 1.6 * inf['L'][i])
            ax.set_title(f'{side} {b} length (cm)'); ax.legend(fontsize=8, loc='upper right')
        ax = axes[3, c]
        ax.plot(t, inf['rms'], lw=0.8, color='k')
        bad = inf['flag'] != 'ok'
        ax.fill_between(t, 0, 1, where=bad, color='red', alpha=0.15, transform=ax.get_xaxis_transform(),
                        label='flag != ok')
        ax.set_yscale('log'); ax.set_title(f'{side} weighted reprojection residual (px)')
        ax.set_xlabel('time (s)'); ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True, help='recording name, e.g. walk2dec8')
    p.add_argument('--calib', required=True, help='stereo calibration .npz')
    p.add_argument('--data-dir', help='folder with <name>_{left,right}_lower_body.csv (default output/pipeline/<name>)')
    p.add_argument('--out', help='output folder (default output/skeleton_fit/<name>)')
    p.add_argument('--start', type=float, default=1.0, help='s: cut off everything before (notebook START)')
    p.add_argument('--end', type=float, default=None, help='s: cut off everything after (notebook END)')
    p.add_argument('--stand', type=float, nargs=2, required=True, metavar=('S', 'E'),
                   help='s: standing still with straight legs (notebook STAND): knee zero (+ bones with --bones stand)')
    p.add_argument('--bones', choices=('clip', 'stand'), default='clip',
                   help='bone lengths = median DLT length over the whole clip (default) or over STAND')
    p.add_argument('--thr', type=float, default=0.3, help='RTMPose confidence threshold')
    p.add_argument('--pad', type=int, default=2, help='extra frames removed around each left/right swap')
    p.add_argument('--conf-power', type=float, default=1.0, help='weight = confidence ** this')
    p.add_argument('--smooth', type=float, default=5.0,
                   help='temporal smoothness weight, px per cm of joint motion between frames')
    p.add_argument('--init', choices=('prev', 'both'), default='prev',
                   help='start each frame from the previous fit (prev), or also from DLT and keep the lower cost')
    p.add_argument('--loss', choices=('linear', 'soft_l1', 'huber', 'cauchy'), default='linear',
                   help='linear = Levenberg-Marquardt; otherwise robust loss (trust-region)')
    p.add_argument('--f-scale', type=float, default=30.0, help='px: residual where the robust loss bends')
    p.add_argument('--resid-k', type=float, default=3.0, help='flag frames with residual > k x median')
    p.add_argument('--scale', type=float, default=0.59, help='knee correction scale (notebook SCALE)')
    p.add_argument('--sides', nargs='+', choices=SIDES, default=list(SIDES), help='legs to fit')
    p.add_argument('--no-plot', action='store_true')
    return p.parse_args(argv)


if __name__ == '__main__':
    plt.switch_backend('Agg')     # only when run as a script: importing it in a notebook keeps inline plots
    run(parse_args())
