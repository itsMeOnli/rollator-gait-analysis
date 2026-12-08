"""2x2 comparison video over the 13 shared segments, one after another:

    walk1dec8 left pose overlay   |  walk1dec8 right pose overlay
    walk1dec8 3D skeleton         |  test2 marker overlay (knee angle)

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
OUT = 'recordings/test2_knee/comparison_2x2.mp4'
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
            r, l = (self.knee_angle(row, s) for s in ('right', 'left'))
            cv2.putText(img, f'R knee {r:5.1f} deg', (12, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (40, 40, 220), 4)
            cv2.putText(img, f'L knee {l:5.1f} deg', (12, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 120, 30), 2)
        return img

    @staticmethod
    def knee_angle(row, side):
        """Flexion from 3D: 0 = straight leg, bigger = more bent."""
        p = {j: np.array([row[f'{side}_{j}_{c}'] for c in 'xyz'])
             for j in ('hip', 'knee', 'ankle')}
        thigh, shin = p['knee'] - p['hip'], p['ankle'] - p['knee']
        cos = thigh @ shin / np.linalg.norm(thigh) / np.linalg.norm(shin)
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def main():
    skel = Skeleton3D(pd.read_csv(CSV_3D))
    pl, pr, mk = (cv2.VideoCapture(p) for p in (POSE_L, POSE_R, MARKERS))
    fps = pl.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (2 * W, 2 * H))
    for k, (s, e) in enumerate(SEGMENTS, 1):
        f0 = round(s * fps)
        pl.set(cv2.CAP_PROP_POS_FRAMES, f0)
        pr.set(cv2.CAP_PROP_POS_FRAMES, f0)
        mk.set(cv2.CAP_PROP_POS_FRAMES, round((s + OFFSET) * fps))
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
            writer.write(np.vstack([np.hstack([a, b]), np.hstack([c, m])]))
        print(f'segment {k}/{len(SEGMENTS)} done', flush=True)
    writer.release()
    print('Saved', OUT)


if __name__ == '__main__':
    main()
