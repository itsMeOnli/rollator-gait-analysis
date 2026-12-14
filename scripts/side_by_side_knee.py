"""2x2 comparison video over the 13 shared segments, one after another:

    walk1dec8 left pose overlay   |  walk1dec8 right pose overlay
    walk1dec8 3D skeleton         |  test2 marker overlay (knee angle)

and to the right of all of it a scrolling (ECG-style) graph of the knee angle
(x axis = walk1dec8 time; test2 is shifted by -OFFSET): the current time stays
in the centre and the curves slide past, +-2 s visible. It shows the 3D angle,
and the marker angle only where both markers were detected, with dotted lines
across the undetected gaps. The chosen clips are shaded and numbered.

Defaults are walk1dec8 vs test2 over the knee_segments.py clips. Another
recording, whole video (marker video lags the rollator by 0.45 s):

    python scripts/side_by_side_knee.py --name walk2dec8 \
        --markers output/markers/marker_walk2dec8_knee --marker-name marker_walk2dec8 \
        --offset -0.45 --no-clips

Full marker set (marker_gait.py), hip and knee graphs, 3D zeroed on standing:

    python scripts/side_by_side_knee.py --name walk2dec8 \
        --markers output/markers/marker_walk2dec8_markers --marker-name marker_walk2dec8 \
        --offset -0.45 --no-clips --joints hip knee --stand 29.5 32.5

Needs, from earlier steps:
  output/pose/walk1dec8_{left,right}_legs/pose.mp4  (video_pose_legs.py)
  output/pipeline/walk1dec8/walk1dec8_3d.csv       (gait_3d_pipeline_interactive.ipynb)
  output/markers/test2_knee/camera_a_overlay.mp4    (marker_gait_knee.py,
                                                     run without --no-video)
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_joints_3d import angles_3d
from knee_segments import OFFSET, SEGMENTS

GRAPH_W = 1200  # graph panel width; it is 1920 tall like the 2x2
W, H = 540, 960  # each panel; the video is 1080 x 1920
VIEW = dict(elev=12, azim=-35)  # 3D camera angle

BONES = [('left_hip', 'right_hip'),
         *[(f'{s}_{a}', f'{s}_{b}') for s in ('left', 'right') for a, b in
           (('hip', 'knee'), ('knee', 'ankle'), ('ankle', 'heel'),
            ('ankle', 'big_toe'), ('heel', 'big_toe'),
            ('big_toe', 'small_toe'), ('heel', 'small_toe'))]]
JOINTS = sorted({j for b in BONES for j in b})
COLORS = {'left': 'tab:blue', 'right': 'tab:red'}


def put_label(img, text, dark=False):
    fg, bg = ((0, 0, 0), (255, 255, 255)) if dark else \
        ((255, 255, 255), (0, 0, 0))
    cv2.putText(img, text, (12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bg, 4)
    cv2.putText(img, text, (12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fg, 2)


def fit(frame):
    """Scale into a W x H panel, keeping the aspect ratio (black bars)."""
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    img = cv2.resize(frame, (round(w * s), round(h * s)),
                     interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W, 3), np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


class Skeleton3D:
    """Draws one 3D frame to an image. Camera frame is x right, y down,
    z forward; plotted with up = -y and depth along the horizontal axis."""

    def __init__(self, df):
        self.by_frame = df.drop_duplicates('video_frame').set_index(
            'video_frame')
        pts = np.concatenate([df[[f'{j}_{c}' for c in 'xyz']].to_numpy()
                              for j in JOINTS])
        lo, hi = np.nanpercentile(pts, 0.5, 0), np.nanpercentile(pts, 99.5, 0)
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1], projection='3d')
        ax = self.ax
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[2], hi[2])
        ax.set_zlim(-hi[1], -lo[1])
        ax.set_box_aspect((hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]))
        ax.view_init(**VIEW)
        ax.set_xlabel('x (cm)', labelpad=-8)
        ax.set_ylabel('depth z (cm)', labelpad=-8)
        ax.tick_params(labelsize=7, pad=-4)
        self.lines = []
        for a, b in BONES:
            side = 'left' if a.startswith('left') or b.startswith('left') \
                else 'right'
            if a == 'left_hip' and b == 'right_hip':
                side = 'left'
            ln, = ax.plot([], [], [], '-o', color=COLORS[side], lw=2.5,
                          ms=3.5)
            self.lines.append(ln)

    def render(self, frame_no):
        if frame_no not in self.by_frame.index:
            for ln in self.lines:
                ln.set_data_3d([], [], [])
        else:
            row = self.by_frame.loc[frame_no]
            for ln, (a, b) in zip(self.lines, BONES):
                p = [[row[f'{j}_{c}'] for j in (a, b)] for c in 'xyz']
                ln.set_data_3d(p[0], p[2], [-v for v in p[1]])
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[..., :3][..., ::-1]
        img = np.ascontiguousarray(img)
        if frame_no not in self.by_frame.index:
            cv2.putText(img, 'no 3D for this frame', (12, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        return img


class JointGraph:
    """Scrolling angle plots, like an ECG strip, one stacked axis per joint:
    the current time is always in the centre and the curves slide past it
    from right to left. Only HALF_WIN seconds either side are shown, so the
    x axis is zoomed in; the y axes stay fixed so the scale never jumps."""

    HALF_WIN = 2.0  # seconds shown either side of the current time

    def __init__(self, df3d, angles, fps, offset, segments, a):
        self.fps, self.offset, self.joints = fps, offset, a.joints
        self.tm = angles['time'].to_numpy()  # marker video time
        d = df3d.drop_duplicates('video_frame').set_index('video_frame')
        n = int(d.index.max()) + 1
        side = 'right' if a.leg == 'r' else 'left'
        raw = angles_3d(d, side)
        if a.stand:  # zero the 3D on standing, like the markers
            td = d['time'].to_numpy(float)
            m = (td >= a.stand[0]) & (td <= a.stand[1])
            raw = {j: v - np.nanmean(v[m]) for j, v in raw.items()}
        # NaN where the pipeline dropped a frame / a marker was not detected
        self.a3 = {j: pd.Series(raw[j], index=d.index).reindex(np.arange(n))
                   .to_numpy() for j in self.joints}
        self.am = {j: angles[f'{j}_angle_{a.leg}'].to_numpy()
                   for j in self.joints}
        t3 = np.arange(n) / fps
        tm = self.tm - offset
        in_clip = lambda t: np.any([(t >= s) & (t <= e) for s, e in segments],
                                   0)

        self.fig = fig = plt.figure(figsize=(GRAPH_W / 100, H * 2 / 100),
                                    dpi=100)
        k_ax = len(self.joints)
        top, bottom, gap = 0.92, 0.045, 0.04
        h = (top - bottom - gap * (k_ax - 1)) / k_ax
        self.axes, self.dots, self.readouts = [], [], []
        for k, j in enumerate(self.joints):
            ax = fig.add_axes([0.085, top - (k + 1) * h - k * gap, 0.89, h])
            dotted = pd.Series(self.am[j], index=tm) \
                .interpolate(limit_area='inside')
            ax.plot(dotted.index, dotted.values, ':', color='tab:green',
                    lw=2.5, label='markers, interpolated (not detected)')
            ax.plot(tm, self.am[j], '-o', color='tab:green', lw=2.5, ms=4,
                    label=f'markers ({a.marker_name}, detected only)')
            ax.plot(t3, self.a3[j], '-o', color='tab:red', lw=2.5, ms=4,
                    label=f'3D ({a.name})' + (', zeroed on standing'
                                              if a.stand else ''))
            for c, (s_, e_) in enumerate(segments if a.clips else [], 1):
                ax.axvspan(s_, e_, color='gold', alpha=0.35, lw=0,
                           label='selected clips' if c == 1 else None)
                for x in (s_, e_):
                    ax.text(x, 0.99, f'#{c}', ha='center', va='top',
                            transform=ax.get_xaxis_transform(), fontsize=14,
                            clip_on=True)
            # fixed y range from the selected clips only, so outliers
            # elsewhere in the 3D do not squash the curves
            vals = np.r_[self.a3[j][in_clip(t3)], self.am[j][in_clip(tm)]]
            lo, hi = np.nanpercentile(vals, [1, 99])
            pad = 0.1 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
            ax.axvline(0, color='k', lw=2)  # cursor, moved with the x limits
            self.dots.append([ax.plot([], [], 'o', ms=16, mfc=c, mec='k',
                                      mew=2, zorder=5)[0]
                              for c in ('tab:red', 'tab:green')])
            self.readouts.append(ax.text(
                0.01, 0.02, '', transform=ax.transAxes, fontsize=16,
                family='monospace', va='bottom',
                bbox=dict(fc='white', ec='0.6', alpha=0.9)))
            ax.set_ylabel(f'{j} (deg)' + ('   [3D: thigh vs camera vertical]'
                                          if j == 'hip' else ''), fontsize=15)
            ax.tick_params(labelsize=14)
            ax.grid(alpha=0.3)
            self.axes.append(ax)
        self.axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.01),
                            ncol=2, fontsize=13, frameon=False)
        self.axes[-1].set_xlabel(f'{a.name} time (s)   [{a.marker_name} time '
                                 f'= this {offset:+g} s]', fontsize=15)

    def values(self, f_walk):
        """{joint: (3D, markers)} at this rollator frame, NaN if missing."""
        f_m = int(np.argmin(np.abs(self.tm - (f_walk / self.fps
                                              + self.offset))))
        get = lambda v, f: v[f] if 0 <= f < len(v) else np.nan
        return {j: (get(self.a3[j], f_walk), get(self.am[j], f_m))
                for j in self.joints}

    def frame(self, f_walk):
        t = f_walk / self.fps
        for ax, dots, ro, (j, vals) in zip(self.axes, self.dots,
                                           self.readouts,
                                           self.values(f_walk).items()):
            ax.set_xlim(t - self.HALF_WIN, t + self.HALF_WIN)
            ax.lines[3].set_xdata([t, t])
            txt = []
            for dot, v, name in zip(dots, vals, ('3D     ', 'markers')):
                ok = np.isfinite(v)
                dot.set_data([t] if ok else [], [v] if ok else [])
                txt.append(f'{name} {v:6.1f} deg' if ok else f'{name}    --')
            if all(np.isfinite(vals)):
                txt.append(f'3D - mk {vals[0] - vals[1]:+6.1f} deg')
            ro.set_text('\n'.join(txt))
        self.fig.canvas.draw()
        return np.ascontiguousarray(
            np.asarray(self.fig.canvas.buffer_rgba())[..., :3][..., ::-1])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', default='walk1dec8',
                   help='rollator recording (pose videos + 3D csv)')
    p.add_argument('--markers', default='output/markers/test2_knee',
                   help='marker_gait_knee.py or marker_gait.py output '
                   'folder')
    p.add_argument('--marker-name', default='test2')
    p.add_argument('--offset', type=float, default=OFFSET,
                   help='marker video time = rollator time + this (s)')
    p.add_argument('--joints', nargs='+', default=['knee'],
                   choices=['hip', 'knee'], help='graphs, top to bottom; hip '
                   'needs a marker_gait.py (full marker set) folder')
    p.add_argument('--leg', choices=['r', 'l'], default='r')
    p.add_argument('--csv3d', help='3D csv; default '
                   'output/pipeline/<name>/<name>_3d.csv')
    p.add_argument('--stand', type=float, nargs=2, metavar=('START', 'END'),
                   help='zero the 3D angles on this standing window '
                   '(rollator time); default: raw 3D')
    p.add_argument('--clips', action=argparse.BooleanOptionalAction,
                   default=True, help='use the segments in knee_segments.py; '
                   '--no-clips plays the whole video')
    p.add_argument('--out', help='default: <markers>/comparison_2x2.mp4, or '
                   'comparison_<name>.mp4 when --name is not walk1dec8')
    a = p.parse_args()
    if a.out is None:
        a.out = f'{a.markers}/comparison_2x2.mp4' if a.name == 'walk1dec8' \
            else f'{a.markers}/comparison_{a.name}.mp4'
    return a


def main():
    a = parse_args()
    pose_l, pose_r = (f'output/pose/{a.name}_{s}_legs/pose.mp4'
                      for s in ('left', 'right'))
    df3d = pd.read_csv(a.csv3d or
                       f'output/pipeline/{a.name}/{a.name}_3d.csv')
    skel = Skeleton3D(df3d)
    pl, pr, mk = (cv2.VideoCapture(p) for p in
                  (pose_l, pose_r, f'{a.markers}/camera_a_overlay.mp4'))
    fps = pl.get(cv2.CAP_PROP_FPS) or 30
    fps_m = mk.get(cv2.CAP_PROP_FPS) or 30
    # pose.mp4 starts at --skip-seconds of video_pose_legs.py, not at 0
    meta = os.path.join(os.path.dirname(pose_l), 'meta.json')
    skip = round(json.load(open(meta)).get('skipped_seconds', 0) * fps) \
        if os.path.isfile(meta) else 0
    n_walk = int(pl.get(cv2.CAP_PROP_FRAME_COUNT)) + skip
    t0 = df3d['video_frame'].min() / fps  # pipeline START cut
    segments = SEGMENTS if a.clips else \
        [(t0, min(n_walk / fps, (mk.get(cv2.CAP_PROP_FRAME_COUNT) - 1)
                  / fps_m - a.offset))]
    graph = JointGraph(df3d, pd.read_csv(f'{a.markers}/angles.csv'), fps,
                      a.offset, segments, a)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (2 * W + GRAPH_W, 2 * H))
    for k, (s, e) in enumerate(segments, 1):
        f0 = round(s * fps)
        pl.set(cv2.CAP_PROP_POS_FRAMES, f0 - skip)
        pr.set(cv2.CAP_PROP_POS_FRAMES, f0 - skip)
        g_next = max(0, round((s + a.offset) * fps_m))  # next marker frame
        mk.set(cv2.CAP_PROP_POS_FRAMES, g_next)
        m = None
        for i in range(round((e - s) * fps)):
            ok = [c.read() for c in (pl, pr)]
            # marker video can have another frame rate: read up to the
            # frame closest in time
            g = round((s + i / fps + a.offset) * fps_m)
            while g_next <= g:
                okm, fm = mk.read()
                g_next += 1
                if okm:
                    m = fm
            if not all(o for o, _ in ok) or m is None:
                break
            (pa, pb), mm = (fit(f) for _, f in ok), fit(m)
            c = skel.render(f0 + i)
            for r, (j, (v3, _)) in enumerate(graph.values(f0 + i).items()):
                if np.isfinite(v3):
                    cv2.putText(c, f'{a.leg.upper()} {j} {v3:5.1f} deg',
                                (12, 55 + 55 * r), cv2.FONT_HERSHEY_SIMPLEX,
                                1.4, (40, 40, 220) if a.leg == 'r'
                                else (200, 120, 30), 4)
            t = s + i / fps
            put_label(pa, f'{a.name} left cam  #{k}  {t:6.2f} s')
            put_label(pb, f'{a.name} right cam')
            put_label(c, f'{a.name} 3D (blue left, red right)', dark=True)
            put_label(mm, f'{a.marker_name} markers  {t + a.offset:6.2f} s')
            grid = np.vstack([np.hstack([pa, pb]), np.hstack([c, mm])])
            writer.write(np.hstack([grid, graph.frame(f0 + i)]))
            if i % 300 == 0:
                print(f'  {t:6.1f} s', flush=True)
        print(f'segment {k}/{len(segments)} done', flush=True)
    writer.release()
    print('Saved', a.out)


if __name__ == '__main__':
    main()
