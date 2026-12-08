"""Overlay the knee angle of walk1dec8 and test2 over the 13 shared segments
listed in knee_marker_timestamps.md (test2 time = walk1dec8 time + 31 s)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OFFSET = 31.0
SEGMENTS = [(26.70, 28.30), (32.13, 32.67), (33.23, 33.97), (38.83, 41.47),
            (44.43, 47.70), (52.00, 52.90), (56.00, 56.70), (66.77, 68.07),
            (68.43, 70.30), (75.87, 77.20), (79.83, 86.57), (88.60, 105.50),
            (105.93, 108.53)]  # walk1dec8 times, seconds
A = pd.read_csv('walk1dec8/walk1dec8_right_knee/angles.csv')
B = pd.read_csv('recordings/test2_knee/angles.csv')
COL = 'knee_angle_r'

fig, axes = plt.subplots(5, 3, figsize=(15, 16))
for k, (ax, (s, e)) in enumerate(zip(axes.flat, SEGMENTS), 1):
    for df, shift, color, label in ((A, 0, 'tab:blue', 'walk1dec8'),
                                    (B, OFFSET, 'tab:red', 'test2')):
        m = (df['time'] >= s + shift) & (df['time'] <= e + shift)
        ax.plot(df['time'][m] - shift - s, df[COL][m], color=color,
                label=label, lw=1.8)
    ax.set_xlim(0, e - s)
    ax.set_title(f'#{k}  walk1dec8 {s:.2f}-{e:.2f} s', fontsize=10)
    ax.grid(alpha=0.3)
    if k == 1:
        ax.legend(loc='upper right')
for ax in axes.flat[len(SEGMENTS):]:
    ax.axis('off')
for ax in axes[:, 0]:
    ax.set_ylabel('knee flexion (deg)')
for ax in axes[-2:].flat:
    ax.set_xlabel('time in segment (s)')
fig.suptitle('Knee angle, thigh+shin markers: walk1dec8 (right view) vs test2',
             y=0.995)
fig.tight_layout()
fig.savefig('recordings/test2_knee/compare_walk1dec8.png', dpi=110)

print('segment  frames_both_valid  mean_abs_diff_deg  corr')
for k, (s, e) in enumerate(SEGMENTS, 1):
    a = A[(A.time >= s) & (A.time <= e)][COL].to_numpy()
    b = B[(B.time >= s + OFFSET) & (B.time <= e + OFFSET)][COL].to_numpy()
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    corr = np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 5 else np.nan
    print(f'{k:7d}  {ok.sum():17d}  '
          f'{np.abs(a[ok] - b[ok]).mean() if ok.any() else np.nan:17.1f}  {corr:5.2f}')
