"""Draw saved RTMPose keypoints onto the rollator video, without running
RTMPose again: makes the pose.mp4 that video_pose_legs.py would have made
(lower-body joints only, no boxes), for runs done with --no-video or
elsewhere.

    python scripts/draw_pose_video.py data/videos/walk1Dec14.mov \
        --keypoints output/walk1Dec14/pose --name walk1Dec14

Reads <keypoints>/<name>_{left,right}_legs/keypoints.jsonl, splits each frame
of the side-by-side video into its halves, and writes
output/pose/<name>_{left,right}_legs/pose.mp4 (whole video, frame numbers
match the source; --scale 0.5 by default to keep the files small).
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np
from rtmlib import draw_skeleton

from lower_body import LOWER_BODY


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get('keypoints'):
            out[r['video_frame']] = (np.array(r['keypoints']),
                                     np.array(r['scores']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video', help='side-by-side rollator video')
    p.add_argument('--keypoints', required=True,
                   help='folder with <name>_<side>_legs/keypoints.jsonl')
    p.add_argument('--name', required=True)
    p.add_argument('--scale', type=float, default=0.5)
    p.add_argument('--kpt-thr', type=float, default=0.3)
    a = p.parse_args()

    kp, writers = {}, {}
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w2 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (round(w2 * a.scale), round(h * a.scale))
    for side in ('left', 'right'):
        src = os.path.join(a.keypoints, f'{a.name}_{side}_legs')
        dst = os.path.join('output/pose', f'{a.name}_{side}_legs')
        os.makedirs(dst, exist_ok=True)
        for f in ('keypoints.jsonl', 'meta.json'):
            if os.path.abspath(src) != os.path.abspath(dst) and \
                    os.path.isfile(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), dst)
        kp[side] = load(os.path.join(src, 'keypoints.jsonl'))
        writers[side] = cv2.VideoWriter(os.path.join(dst, 'pose.mp4'),
                                        cv2.VideoWriter_fourcc(*'mp4v'),
                                        fps, size)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for k, side in enumerate(('left', 'right')):
            half = frame[:, k * w2:(k + 1) * w2]
            if n in kp[side]:
                pts, sc = kp[side][n]
                shown = np.zeros_like(sc)
                idx = list(LOWER_BODY[sc.shape[1]])
                shown[:, idx] = sc[:, idx]
                half = draw_skeleton(half.copy(), pts, shown,
                                     kpt_thr=a.kpt_thr)
            writers[side].write(cv2.resize(half, size,
                                           interpolation=cv2.INTER_AREA))
        n += 1
        if n % 300 == 0:
            print(f'  {n} frames', flush=True)
    for wr in writers.values():
        wr.release()
    print(f'Saved output/pose/{a.name}_{{left,right}}_legs/pose.mp4 '
          f'({n} frames)')


if __name__ == '__main__':
    main()
