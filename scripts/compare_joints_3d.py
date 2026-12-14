"""Rollator 3D (notebook output) vs the full marker set (marker_gait.py
analyze): hip and knee of one leg over the whole video.

    python scripts/compare_joints_3d.py --name walk2dec8 \
        --markers output/markers/marker_walk2dec8_markers --stand 29.5 32.5 --lag 0.45

Angles from the 3D (camera frame: x right, y down, z forward):
  knee  flexion = angle between thigh (hip->knee) and shank (knee->ankle).
  hip   APPROXIMATION: the 3D has no trunk points, so this is the thigh angle
        in the camera's y-z (side) plane against the camera vertical, + =
        knee forward. The markers measure trunk vs thigh, so trunk lean is
        not in the 3D value.
Both are zeroed on the standing window (--stand, rollator time), like the
markers (--static in marker_gait.py). No scale correction is applied; the
least-squares scale that would fit the markers is reported instead.

--lag is rollator time = marker time + lag (the notebook's find_lag value).
The script also searches +-0.5 s around it on the knee and prints the best.

Writes output/pipeline/<name>/<name>_joints_vs_markers.png and prints r,
RMSE, bias and fitted scale per joint.
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

JOINTS = ('hip', 'knee')


def angles_3d(src, side='right'):
    """Raw 3D hip (approximation, see above) and knee angles in degrees.
    src is one row or a whole DataFrame of <name>_3d.csv."""
    p = {j: np.stack([np.asarray(src[f'{side}_{j}_{c}'], float)
                      for c in 'xyz'], -1) for j in ('hip', 'knee', 'ankle')}
    thigh, shin = p['knee'] - p['hip'], p['ankle'] - p['knee']
    cos = (thigh * shin).sum(-1) / np.linalg.norm(thigh, axis=-1) \
        / np.linalg.norm(shin, axis=-1)
    knee = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    # thigh in the side (y-z) plane; the person faces the rollator cameras,
    # so a forward knee moves towards the camera (-z)
    hip = np.degrees(np.arctan2(-thigh[..., 2], thigh[..., 1]))
    return {'hip': hip, 'knee': knee}


def zeroed_3d(df3d, stand, side='right'):
    """3D angles with the standing mean subtracted, plus their time axis."""
    t = df3d['time'].to_numpy(float)
    raw = angles_3d(df3d, side)
    m = (t >= stand[0]) & (t <= stand[1])
    return t, {j: v - np.nanmean(v[m]) for j, v in raw.items()}


def best_lag(t, ours, tm, gold, around, half=0.5, step=1 / 60):
    best = (np.nan, -np.inf)
    for lag in np.arange(around - half, around + half + 1e-9, step):
        g = np.interp(t, tm + lag, gold, left=np.nan, right=np.nan)
        ok = np.isfinite(g) & np.isfinite(ours)
        if ok.sum() > 150:
            r = np.corrcoef(g[ok], ours[ok])[0, 1]
            if r > best[1]:
                best = (lag, r)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', default='walk2dec8')
    p.add_argument('--markers', default='output/markers/marker_walk2dec8_markers')
    p.add_argument('--stand', type=float, nargs=2, default=(29.5, 32.5),
                   help='standing window in rollator time (s)')
    p.add_argument('--lag', type=float, default=0.45,
                   help='rollator time = marker time + lag (s)')
    p.add_argument('--leg', choices=['r', 'l'], default='r')
    p.add_argument('--joints', nargs='+', default=list(JOINTS),
                   choices=list(JOINTS), help='knee only for a '
                   'marker_gait_knee.py (two-marker) folder')
    p.add_argument('--out', help='plot path; default output/pipeline/<name>/'
                   '<name>_joints_vs_markers.png')
    a = p.parse_args()
    side = 'right' if a.leg == 'r' else 'left'

    df3d = pd.read_csv(f'output/pipeline/{a.name}/{a.name}_3d.csv')
    mk = pd.read_csv(f'{a.markers}/angles.csv')
    t, ours = zeroed_3d(df3d, a.stand, side)
    tm = mk['time'].to_numpy(float)

    lag, r = best_lag(t, ours['knee'], tm, mk[f'knee_angle_{a.leg}']
                      .to_numpy(float), a.lag)
    print(f'lag check on the knee: best {lag:.3f} s (r {r:.3f}); using '
          f'--lag {a.lag}')

    fig, axes = plt.subplots(len(a.joints), 2, squeeze=False,
                             figsize=(18, 4.2 * len(a.joints)),
                             gridspec_kw=dict(width_ratios=(4, 1)))
    rows = []
    for (ax, sc), j in zip(axes, a.joints):
        col = f'{j}_angle_{a.leg}'
        gold = mk[col].to_numpy(float) if col in mk else np.full(len(mk), np.nan)
        g = np.interp(t, tm + a.lag, gold, left=np.nan, right=np.nan)
        # np.interp bridges NaN gaps badly; mask frames near a missing marker
        near = np.interp(t, tm + a.lag, np.isfinite(gold).astype(float))
        g[near < 1] = np.nan
        x = ours[j]
        ok = np.isfinite(g) & np.isfinite(x)
        e = x[ok] - g[ok]
        s = np.sum(x[ok] * g[ok]) / np.sum(x[ok] ** 2)
        rows.append({'joint': j, 'frames': int(ok.sum()),
                     'r': np.corrcoef(x[ok], g[ok])[0, 1],
                     'RMSE': np.sqrt(np.mean(e ** 2)),
                     'MAE': np.mean(np.abs(e)), 'bias (3D-mk)': e.mean(),
                     'peak mk': np.nanpercentile(g[ok], 99),
                     'peak 3D': np.nanpercentile(x[ok], 99),
                     'scale fit': s,
                     'RMSE @ fit': np.sqrt(np.mean((s * x[ok] - g[ok]) ** 2))})
        ax.plot(tm + a.lag, gold, color='tab:green', lw=1.4, label='markers')
        ax.plot(t, x, color='tab:red', lw=1.2, label='3D (zeroed)')
        ax.axvspan(*a.stand, color='0.8', alpha=0.5, label='standing (zero)')
        ax.set_ylabel(f'{j} (deg)' + ('  [3D: thigh vs camera vertical]'
                                      if j == 'hip' else ''))
        ax.set_xlim(t[0], t[-1])
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', ncol=3)
        ax.set_title(f'{side} {j}: r {rows[-1]["r"]:.2f}, RMSE '
                     f'{rows[-1]["RMSE"]:.1f} deg, scale fit {s:.2f}')
        sc.plot(x[ok], g[ok], '.', ms=2, alpha=0.4, color='tab:purple')
        lim = [min(x[ok].min(), g[ok].min()), max(x[ok].max(), g[ok].max())]
        sc.plot(lim, lim, 'k--', lw=1, label='1:1')
        sc.plot(lim, [s * v for v in lim], 'r-', lw=1, label=f'{s:.2f} x')
        sc.set_xlabel('3D (deg)')
        sc.set_ylabel('markers (deg)')
        sc.legend(loc='upper left')
        sc.grid(alpha=0.3)
    axes[-1, 0].set_xlabel(f'{a.name} time (s)   [marker time = this - '
                           f'{a.lag} s]')
    fig.tight_layout()
    out = a.out or f'output/pipeline/{a.name}/{a.name}_joints_vs_markers.png'
    fig.savefig(out, dpi=110)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).set_index('joint').round(2))
    print('Saved', out)


if __name__ == '__main__':
    main()
