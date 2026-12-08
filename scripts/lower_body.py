"""Keep only the waist-and-down keypoints from a video_pose.py run.

Usage:
    .venv/bin/python scripts/lower_body.py output/pose/take1combined_left_2026-11-26_15-42-12
    .venv/bin/python scripts/lower_body.py path/to/keypoints.jsonl --out gait.csv

Reads keypoints.jsonl (and meta.json for the model type) and writes
lower_body.csv next to it, one row per frame:
    time, video_frame, <name>_x, <name>_y, <name>_conf, ... per keypoint
If several people are detected in a frame, the one with the highest mean
confidence over the lower-body points is kept. Frames with nobody detected
get empty cells.
"""
import argparse
import csv
import json
import os

import numpy as np

# keypoint index -> name, per model layout (keyed by keypoints per person)
LOWER_BODY = {
    # COCO-17 (model 'body'): no feet points
    17: {11: 'left_hip', 12: 'right_hip', 13: 'left_knee', 14: 'right_knee',
         15: 'left_ankle', 16: 'right_ankle'},
    # Halpe-26 (model 'body_with_feet')
    26: {11: 'left_hip', 12: 'right_hip', 19: 'hip_center',
         13: 'left_knee', 14: 'right_knee',
         15: 'left_ankle', 16: 'right_ankle',
         20: 'left_big_toe', 21: 'right_big_toe',
         22: 'left_small_toe', 23: 'right_small_toe',
         24: 'left_heel', 25: 'right_heel'},
    # COCO-WholeBody-133 (model 'wholebody'): body 0-16, feet 17-22
    133: {11: 'left_hip', 12: 'right_hip',
          13: 'left_knee', 14: 'right_knee',
          15: 'left_ankle', 16: 'right_ankle',
          17: 'left_big_toe', 18: 'left_small_toe', 19: 'left_heel',
          20: 'right_big_toe', 21: 'right_small_toe', 22: 'right_heel'},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('path',
                        help='run folder or keypoints.jsonl from video_pose.py')
    parser.add_argument('--out', help='output csv (default lower_body.csv)')
    args = parser.parse_args()

    jsonl = (os.path.join(args.path, 'keypoints.jsonl')
             if os.path.isdir(args.path) else args.path)
    out_path = args.out or os.path.join(os.path.dirname(jsonl),
                                        'lower_body.csv')

    with open(jsonl) as f:
        frames = [json.loads(line) for line in f]

    n_kpts = next((len(fr['scores'][0]) for fr in frames if fr['scores']),
                  None)
    if n_kpts is None:
        raise SystemExit('No person detected in any frame.')
    if n_kpts not in LOWER_BODY:
        raise SystemExit(f'Unknown keypoint layout ({n_kpts} points).')
    layout = LOWER_BODY[n_kpts]
    idx = list(layout)

    header = ['time', 'video_frame']
    for name in layout.values():
        header += [f'{name}_x', f'{name}_y', f'{name}_conf']

    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for fr in frames:
            row = [fr['time'], fr['video_frame']]
            if fr['scores']:
                kpts = np.asarray(fr['keypoints'])[:, idx]  # (N, M, 2)
                conf = np.asarray(fr['scores'])[:, idx]  # (N, M)
                best = int(conf.mean(axis=1).argmax())
                for (x, y), c in zip(kpts[best], conf[best]):
                    row += [x, y, c]
            else:
                row += [''] * (3 * len(idx))
            writer.writerow(row)
    print(f'Saved {len(frames)} frames, {len(idx)} keypoints to {out_path}')


if __name__ == '__main__':
    main()
