"""2x2 comparison video over the 13 shared segments, one after another:

    walk1dec8 left pose overlay   |  walk1dec8 right pose overlay
    walk1dec8 3D skeleton         |  test2 marker overlay (knee angle)

and to the right of all of it a graph of the knee angle over the WHOLE video
(x axis = walk1dec8 time; test2 is shifted by -OFFSET): the 3D angle, and the
marker angle drawn only where both markers were detected, with dotted lines
across the undetected gaps. The chosen clips are shaded and numbered, and a
cursor follows the playback.

Needs, from earlier steps:
  recordings/walk1dec8_{left,right}_legs/pose.mp4   (video_pose_legs.py)
  pipeline_output/walk1dec8/walk1dec8_3d.csv        (gait_3d_pipeline.ipynb)
  recordings/test2_knee/camera_a_overlay.mp4        (marker_gait_knee.py,
                                                     run without --no-video)
"""
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from knee_segments import OFFSET, SEGMENTS

POSE_L = 'recordings/walk1dec8_left_legs/pose.mp4'
POSE_R = 'recordings/walk1dec8_right_legs/pose.mp4'
CSV_3D = 'pipeline_output/walk1dec8/walk1dec8_3d.csv'
MARKERS = 'recordings/test2_knee/camera_a_overlay.mp4'
ANGLES = 'recordings/test2_knee/angles.csv'
OUT = 'recordings/test2_knee/comparison_2x2.mp4'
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


def knee_angle_3d(src, side):
    """Flexion from 3D points: 0 = straight leg, bigger = more bent. src is
    one row or a whole DataFrame of walk1dec8_3d.csv."""
    p = {j: np.stack([np.asarray(src[f'{side}_{j}_{c}'], float)
                      for c in 'xyz'], -1) for j in ('hip', 'knee', 'ankle')}
    thigh, shin = p['knee'] - p['hip'], p['ankle'] - p['knee']
    cos = (thigh * shin).sum(-1) / np.linalg.norm(thigh, axis=-1) \
        / np.linalg.norm(shin, axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def put_label(img, text, dark=False):
    fg, bg = ((0, 0, 0), (255, 255, 255)) if dark else \
        ((255, 255, 255), (0, 0, 0))
    cv2.putText(img, text, (12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bg, 4)
    cv2.putText(img, text, (12, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fg, 2)


def fit(frame):
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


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
        else:
            row = self.by_frame.loc[frame_no]
            r, l = (knee_angle_3d(row, s) for s in ('right', 'left'))
            cv2.putText(img, f'R knee {r:5.1f} deg', (12, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (40, 40, 220), 4)
            cv2.putText(img, f'L knee {l:5.1f} deg', (12, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 120, 30), 2)
        return img


class KneeGraph:
    """Whole-video knee angle plot, drawn once; per frame only a cursor and
    two dots are added on top with cv2."""

    C3D, CMK = (40, 40, 220), (120, 160, 20)  # BGR: red, green

    def __init__(self, df3d, angles, fps, duration):
        self.fps = fps
        d = df3d.drop_duplicates('video_frame').set_index('video_frame')
        n = int(d.index.max()) + 1
        a3 = pd.Series(knee_angle_3d(d, 'right'), index=d.index) \
            .reindex(np.arange(n))  # NaN where the pipeline dropped a frame
        self.a3 = a3.to_numpy()
        self.am = angles['knee_angle_r'].to_numpy()  # NaN = not detected
        t3 = np.arange(n) / fps
        tm = angles['time'].to_numpy() - OFFSET
        mk = pd.Series(self.am, index=tm)
        dotted = mk.interpolate(limit_area='inside')

        fig = plt.figure(figsize=(GRAPH_W / 100, H * 2 / 100), dpi=100)
        ax = fig.add_axes([0.085, 0.045, 0.89, 0.875])
        ax.plot(dotted.index, dotted.values, ':', color='tab:green', lw=2,
                label='markers, interpolated (not detected)')
        ax.plot(tm, self.am, '-', color='tab:green', lw=2.5,
                label='markers (test2, detected only)')
        ax.plot(t3, self.a3, '-', color='tab:red', lw=2, label='3D (walk1dec8)')
        for k, (s_, e_) in enumerate(SEGMENTS, 1):
            ax.axvspan(s_, e_, color='gold', alpha=0.45, lw=0,
                       label='selected clips' if k == 1 else None)
            ax.text((s_ + e_) / 2, 0.985 - 0.03 * (k % 3), f'#{k}',
                    transform=ax.get_xaxis_transform(), ha='center',
                    va='top', fontsize=14)
        ax.set_xlim(0, duration)
        ax.set_xlabel('walk1dec8 time (s)   [test2 time = this + 31 s]',
                      fontsize=15)
        ax.set_ylabel('knee flexion (deg)', fontsize=15)
        ax.tick_params(labelsize=14)
        ax.grid(alpha=0.3)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2,
                  fontsize=13, frameon=False)
        fig.canvas.draw()
        self.base = np.ascontiguousarray(
            np.asarray(fig.canvas.buffer_rgba())[..., :3][..., ::-1])
        self.to_px = lambda t, y: (lambda p: (int(p[0]),
                                              self.base.shape[0] - int(p[1])))(
            ax.transData.transform((t, y)))
        self.ylim = ax.get_ylim()
        plt.close(fig)

    def frame(self, f_walk, f_test2):
        img = self.base.copy()
        t = f_walk / self.fps
        x, y0 = self.to_px(t, self.ylim[0])
        cv2.line(img, (x, y0), (x, self.to_px(t, self.ylim[1])[1]),
                 (0, 0, 0), 2)
        for vals, f, col in ((self.a3, f_walk, self.C3D),
                             (self.am, f_test2, self.CMK)):
            if 0 <= f < len(vals) and np.isfinite(vals[f]):
                cv2.circle(img, self.to_px(t, vals[f]), 9, col, -1)
                cv2.circle(img, self.to_px(t, vals[f]), 9, (0, 0, 0), 2)
        return img


def main():
    df3d = pd.read_csv(CSV_3D)
    skel = Skeleton3D(df3d)
    pl, pr, mk = (cv2.VideoCapture(p) for p in (POSE_L, POSE_R, MARKERS))
    fps = pl.get(cv2.CAP_PROP_FPS) or 30
    duration = pl.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    graph = KneeGraph(df3d, pd.read_csv(ANGLES), fps, duration)
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (2 * W + GRAPH_W, 2 * H))
    for k, (s, e) in enumerate(SEGMENTS, 1):
        f0 = round(s * fps)
        g0 = round((s + OFFSET) * fps)
        pl.set(cv2.CAP_PROP_POS_FRAMES, f0)
        pr.set(cv2.CAP_PROP_POS_FRAMES, f0)
        mk.set(cv2.CAP_PROP_POS_FRAMES, g0)
        for i in range(round((e - s) * fps)):
            ok = [c.read() for c in (pl, pr, mk)]
            if not all(o for o, _ in ok):
                break
            a, b, m = (fit(f) for _, f in ok)
            c = skel.render(f0 + i)
            t = s + i / fps
            put_label(a, f'walk1dec8 left cam  #{k}  {t:6.2f} s')
            put_label(b, 'walk1dec8 right cam')
            put_label(c, 'walk1dec8 3D (blue left, red right)', dark=True)
            put_label(m, f'test2 markers  {t + OFFSET:6.2f} s')
            grid = np.vstack([np.hstack([a, b]), np.hstack([c, m])])
            writer.write(np.hstack([grid, graph.frame(f0 + i, g0 + i)]))
        print(f'segment {k}/{len(SEGMENTS)} done', flush=True)
    writer.release()
    print('Saved', OUT)


if __name__ == '__main__':
    main()
