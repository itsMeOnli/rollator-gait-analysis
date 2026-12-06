"""Compare RTMPose 2D joint angles against a GaitAnalysis marker recording.

Usage:
    .venv/bin/python compare_gait.py recordings/camera_a_rtmpose \\
        ../GaitAnalysis/recordings/markers_20261117_121143

Both recordings must come from the same video, so frames line up 1:1.

RTMPose angles here are 2D: measured in the image, from one camera. The
marker angles are 3D. Anything the camera sees end-on (e.g. knee flexion when
the leg swings toward the lens) is foreshortened in 2D, so expect RTMPose to
read smaller than the markers when the camera is not side-on. Hip flexion is
not compared: it needs the forward direction, which one frontal camera can't
give.

Writes into the RTMPose folder:
    comparison.csv     per frame: marker angle, RTMPose angle, for each joint
    comparison.json    per joint: frames compared, bias, RMSE, correlation
    side_by_side.mp4   marker overlay | RTMPose overlay (with --video)
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

# Halpe-26 indices (rtmlib BodyWithFeet).
IDX = {
    'LHip': 11, 'RHip': 12, 'LKnee': 13, 'RKnee': 14, 'LAnkle': 15,
    'RAnkle': 16, 'LBigToe': 20, 'RBigToe': 21, 'LHeel': 24, 'RHeel': 25,
}
JOINTS = {'knee': 'Knee flexion', 'ankle': 'Ankle dorsiflexion'}
# Out-of-frame guesses (e.g. legs "found" on a chair) score ~0.3.
KPT_THR = 0.5
# Marker angles were smoothed at 3 Hz; a 5-frame window at 24 fps is close.
SMOOTH_FRAMES = 5


def _angle_between(a, b):
    with np.errstate(invalid='ignore', divide='ignore'):
        cos = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) *
                                        np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def load_rtmpose(run_dir):
    """Returns keypoints (T, 26, 2) and scores (T, 26); NaN when no person."""
    kpts, scores = [], []
    with open(os.path.join(run_dir, 'keypoints.jsonl')) as f:
        for line in f:
            rec = json.loads(line)
            k = np.asarray(rec['keypoints'], dtype=float)
            s = np.asarray(rec['scores'], dtype=float)
            if k.size == 0:
                kpts.append(np.full((26, 2), np.nan))
                scores.append(np.zeros(26))
                continue
            # Several detections: keep the one with the most confident legs.
            leg = list(IDX.values())
            best = int(np.argmax(s[:, leg].mean(axis=1)))
            kpts.append(k[best])
            scores.append(s[best])
    return np.stack(kpts), np.stack(scores)


def angles_2d(kpts, scores):
    """Knee flexion and ankle dorsiflexion in the image, same signs as
    gaitrig/angles.py. Low-confidence points give NaN."""
    k = np.where((scores >= KPT_THR)[..., None], kpts, np.nan)
    out = {}
    for s, S in (('r', 'R'), ('l', 'L')):
        hip, knee, ankle = (k[:, IDX[f'{S}{p}']] for p in ('Hip', 'Knee',
                                                            'Ankle'))
        heel, toe = k[:, IDX[f'{S}Heel']], k[:, IDX[f'{S}BigToe']]
        thigh, shank = knee - hip, ankle - knee
        out[f'knee_{s}'] = _angle_between(thigh, shank)
        out[f'ankle_{s}'] = 90.0 - _angle_between(-shank, toe - heel)
    df = pd.DataFrame(out)
    # Fill gaps up to 3 frames, then smooth like the marker pipeline.
    df = df.interpolate(limit=3, limit_area='inside')
    return df.rolling(SMOOTH_FRAMES, center=True, min_periods=3).median()


def load_markers(marker_dir):
    df = pd.read_csv(os.path.join(marker_dir, 'angles.csv'))
    return pd.DataFrame({
        'frame': df['frame'],
        'time': df['time'],
        **{f'{j}_{s}': df[f'{j}_angle_{s}'] for j in JOINTS for s in 'rl'},
    })


def stats(ref, est):
    ok = ref.notna() & est.notna()
    n = int(ok.sum())
    if n < 10:
        return {'frames': n}
    r, e = ref[ok], est[ok]
    return {
        'frames': n,
        'bias_deg': round(float((e - r).mean()), 2),
        'rmse_deg': round(float(np.sqrt(((e - r)**2).mean())), 2),
        'mae_deg': round(float((e - r).abs().mean()), 2),
        'pearson_r': round(float(np.corrcoef(r, e)[0, 1]), 3),
        'marker_range_deg': [round(float(r.min()), 1),
                             round(float(r.max()), 1)],
        'rtmpose_range_deg': [round(float(e.min()), 1),
                              round(float(e.max()), 1)],
    }


def compare(run_dir, marker_dir):
    kpts, scores = load_rtmpose(run_dir)
    rtm = angles_2d(kpts, scores)
    ref = load_markers(marker_dir)
    if len(rtm) != len(ref):
        print(f'Warning: {len(rtm)} RTMPose frames vs {len(ref)} marker '
              'frames; comparing the overlap.')
    n = min(len(rtm), len(ref))
    rtm, ref = rtm.iloc[:n].reset_index(drop=True), ref.iloc[:n]

    table = ref[['frame', 'time']].copy()
    summary = {}
    for col in rtm.columns:
        table[f'marker_{col}'] = ref[col]
        table[f'rtmpose_{col}'] = rtm[col]
        summary[col] = stats(ref[col], rtm[col])

    table.to_csv(os.path.join(run_dir, 'comparison.csv'),
                 index=False,
                 float_format='%.2f')
    with open(os.path.join(run_dir, 'comparison.json'), 'w') as f:
        json.dump({'marker_dir': os.path.abspath(marker_dir), **summary},
                  f,
                  indent=2)
    return table, summary


def side_by_side(run_dir, marker_dir, width=960):
    """marker overlay | RTMPose overlay, each scaled to `width`, H.264."""
    out_path = os.path.join(run_dir, 'side_by_side.mp4')
    left = cv2.VideoCapture(os.path.join(marker_dir, 'camera_a_overlay.mp4'))
    right = cv2.VideoCapture(os.path.join(run_dir, 'pose.mp4'))
    fps = right.get(cv2.CAP_PROP_FPS) or 24
    writer = None
    while True:
        ok_l, a = left.read()
        ok_r, b = right.read()
        if not (ok_l and ok_r):
            break
        h = int(a.shape[0] * width / a.shape[1])
        a, b = cv2.resize(a, (width, h)), cv2.resize(b, (width, h))
        for img, label in ((a, 'Markers (ArUco, 3D)'), (b, 'RTMPose (2D)')):
            cv2.putText(img, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
        frame = np.hstack([a, b])
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            for codec in ('avc1', 'mp4v'):
                writer = cv2.VideoWriter(out_path,
                                         cv2.VideoWriter_fourcc(*codec), fps,
                                         size)
                if writer.isOpened():
                    break
        writer.write(frame)
    left.release()
    right.release()
    if writer is not None:
        writer.release()
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run_dir', help='folder written by video_pose.py')
    parser.add_argument('marker_dir', help='GaitAnalysis markers_* folder')
    parser.add_argument('--video',
                        action='store_true',
                        help='also write side_by_side.mp4')
    args = parser.parse_args()

    _, summary = compare(args.run_dir, args.marker_dir)
    print(f'{"joint":10s} {"frames":>6s} {"bias":>7s} {"RMSE":>6s} '
          f'{"r":>6s}   marker range    RTMPose range')
    for name, s in summary.items():
        if 'rmse_deg' not in s:
            print(f'{name:10s} {s["frames"]:6d}  (too few frames)')
            continue
        print(f'{name:10s} {s["frames"]:6d} {s["bias_deg"]:7.1f} '
              f'{s["rmse_deg"]:6.1f} {s["pearson_r"]:6.2f}   '
              f'{str(s["marker_range_deg"]):15s} {s["rtmpose_range_deg"]}')
    if args.video:
        print('Wrote', side_by_side(args.run_dir, args.marker_dir))


if __name__ == '__main__':
    main()
