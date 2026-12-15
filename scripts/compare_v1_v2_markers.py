"""v1 (notebook: DLT + Butterworth) vs v2 (skeleton fit) vs the phone markers,
knee (and optionally hip) of both legs, in one figure.

    python scripts/compare_v1_v2_markers.py --name walk1Dec15 --stand 75 79 \
        --markers-l output/markers/leftWalk1Dec15_markers --lag-l 14.67 \
        --markers-r output/markers/rightWalk1Dec15_markers --lag-r 21.37

Inputs: output/pipeline/<name>/<name>_3d.csv (v1), output/skeleton_fit/<name>/
<name>_3d_fit.csv (v2), <markers>/angles.csv (marker_gait.py analyze, zeroed
with --static). Angles are computed the same way from both 3D files
(compare_joints_3d.angles_3d) and zeroed on --stand. --lag-l / --lag-r are
rollator time = marker time + lag (the notebook's find_lag values); the
script rechecks them within +-0.5 s on v1 and prints the best.

Each joint gets a row: the whole walk, a --zoom window, and a scatter of
both versions against the markers. Scores (r, RMSE unscaled and at --scale,
least-squares scale) go in the titles and are printed as a table.
Writes output/pipeline/<name>/<name>_v1_v2_markers.png.
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_joints_3d import angles_3d, best_lag

COLORS = {'v1': 'tab:blue', 'v2': 'tab:red', 'markers': 'k'}


def zeroed(df, stand, side, t):
    """Joint angles of one 3D file, zeroed on stand, on the time axis t."""
    tv = df['time'].to_numpy(float)
    m = (tv >= stand[0]) & (tv <= stand[1])
    return {j: np.interp(t, tv, v - np.nanmean(v[m]), left=np.nan, right=np.nan)
            for j, v in angles_3d(df, side).items()}


def scores(x, g, scale):
    ok = np.isfinite(x) & np.isfinite(g)
    x, g = x[ok], g[ok]
    s = np.sum(x * g) / np.sum(x * x)
    rmse = lambda k: float(np.sqrt(np.mean((k * x - g) ** 2)))
    return {'frames': int(ok.sum()), 'r': np.corrcoef(x, g)[0, 1], 'RMSE @1.0': rmse(1.0),
            f'RMSE @{scale}': rmse(scale), 'scale (LS)': s, 'RMSE @LS': rmse(s),
            'peak 3D': np.percentile(x, 99), 'peak mk': np.percentile(g, 99)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--stand', type=float, nargs=2, required=True, help='standing window, rollator time (s)')
    p.add_argument('--markers-l', help='marker_gait.py output folder for the left leg')
    p.add_argument('--lag-l', type=float, help='left: rollator time = marker time + lag (s)')
    p.add_argument('--markers-r', help='marker_gait.py output folder for the right leg')
    p.add_argument('--lag-r', type=float, help='right: rollator time = marker time + lag (s)')
    p.add_argument('--joints', nargs='+', default=['knee'], choices=['knee', 'hip'],
                   help='hip = 3D thigh vs camera vertical (approximation, no trunk in the 3D)')
    p.add_argument('--scale', type=float, default=0.59, help='knee correction scale, scored as well')
    p.add_argument('--zoom', type=float, nargs=2, default=(100, 115), help='zoom window (s)')
    p.add_argument('--v1', help='default output/pipeline/<name>/<name>_3d.csv')
    p.add_argument('--v2', help='default output/skeleton_fit/<name>/<name>_3d_fit.csv')
    p.add_argument('--out', help='default output/pipeline/<name>/<name>_v1_v2_markers.png')
    a = p.parse_args()

    v1 = pd.read_csv(a.v1 or f'output/pipeline/{a.name}/{a.name}_3d.csv')
    v2 = pd.read_csv(a.v2 or f'output/skeleton_fit/{a.name}/{a.name}_3d_fit.csv')
    t = v1['time'].to_numpy(float)
    legs = [(s, l, mk, lag) for s, l, mk, lag in (('left', 'l', a.markers_l, a.lag_l),
                                                   ('right', 'r', a.markers_r, a.lag_r)) if mk]
    rows_fig = [(leg, j) for leg in legs for j in a.joints]
    fig, axes = plt.subplots(len(rows_fig), 3, figsize=(22, 4.2 * len(rows_fig)), squeeze=False,
                             gridspec_kw=dict(width_ratios=(3.2, 1.6, 1)))
    table = []
    for (ax, zx, sc), ((side, l, mk, lag), j) in zip(axes, rows_fig):
        ang = {'v1': zeroed(v1, a.stand, side, t)[j], 'v2': zeroed(v2, a.stand, side, t)[j]}
        g = pd.read_csv(f'{mk}/angles.csv')
        tm, gv = g['time'].to_numpy(float), g[f'{j}_angle_{l}'].to_numpy(float)
        if j == 'knee':
            best, r = best_lag(t, ang['v1'], tm, gv, lag)
            print(f'{side}: lag check on v1 knee: best {best:.3f} s (r {r:.3f}); using {lag}')
        gold = np.interp(t, tm + lag, gv, left=np.nan, right=np.nan)
        gold[np.interp(t, tm + lag, np.isfinite(gv).astype(float)) < 1] = np.nan  # no bridging of gaps
        title = []
        for ver in ('v1', 'v2'):
            s = scores(ang[ver], gold, a.scale)
            table.append({'leg': side, 'joint': j, 'version': ver, **s})
            title.append(f'{ver} r {s["r"]:.2f}, RMSE {s["RMSE @1.0"]:.1f}° '
                         f'(@{a.scale}: {s[f"RMSE @{a.scale}"]:.1f}°), scale {s["scale (LS)"]:.2f}')
        for axis in (ax, zx):
            axis.plot(t, gold, color=COLORS['markers'], lw=1.6, label='markers')
            for ver in ('v1', 'v2'):
                axis.plot(t, ang[ver], color=COLORS[ver], lw=1, alpha=0.85,
                          label={'v1': 'v1 DLT + Butterworth', 'v2': 'v2 skeleton fit'}[ver])
            axis.axhline(0, color='0.5', lw=0.5)
            axis.grid(alpha=0.3)
        ax.axvspan(*a.stand, color='tab:green', alpha=0.15, label='standing (zero)')
        ax.set_xlim(t[0], t[-1])
        ax.set_title(f'{side} {j} (zeroed, unscaled):  ' + '   |   '.join(title), fontsize=9)
        ax.set_ylabel(f'{side} {j} (deg)' + ('\n[3D: thigh vs vertical]' if j == 'hip' else ''))
        ax.legend(loc='upper left', ncol=4, fontsize=8)
        zx.set_xlim(*a.zoom)
        zx.set_title(f'zoom {a.zoom[0]:.0f}-{a.zoom[1]:.0f} s', fontsize=9)
        for ver in ('v1', 'v2'):
            ok = np.isfinite(ang[ver]) & np.isfinite(gold)
            sc.plot(ang[ver][ok], gold[ok], '.', ms=1.5, alpha=0.25, color=COLORS[ver], label=ver)
        lim = [np.nanmin(gold), np.nanmax(gold)]
        sc.plot(lim, lim, 'k--', lw=1, label='1:1')
        sc.set_xlabel('3D (deg)'); sc.set_ylabel('markers (deg)')
        sc.legend(loc='upper left', fontsize=8, markerscale=6); sc.grid(alpha=0.3)
    for axis in axes[-1, :2]:
        axis.set_xlabel(f'{a.name} rollator time (s)')
    fig.tight_layout()
    out = a.out or f'output/pipeline/{a.name}/{a.name}_v1_v2_markers.png'
    fig.savefig(out, dpi=100)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', None)
    print(pd.DataFrame(table).set_index(['leg', 'joint', 'version']).round(2))
    print('Saved', out)


if __name__ == '__main__':
    main()
