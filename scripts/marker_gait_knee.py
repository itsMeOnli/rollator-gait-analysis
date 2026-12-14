"""Knee angle from just two ArUco markers: one on the thigh, one on the shin.

Variant of marker_gait.py for a recording that only has the thigh marker
(ID 3) and the shin marker (ID 4) of one leg. There are no hip, ankle or toe
markers, so the leg is reconstructed from the two markers alone:

  * Each marker is assumed to be strapped on parallel to its bone, so the
    marker's own vertical edge direction IS the bone direction. The thigh line
    runs through the thigh marker centre along that direction, the shin line
    through the shin marker centre.
  * Knee angle = angle between the thigh line and the shin line (+ = flexion,
    0 = standing straight after --static zeroing).

Because only the angle between the two markers matters, both markers must be
worn the same way up (same edge towards the head), and a constant mounting
tilt cancels out in the --static zeroing. Calibrate and record with
marker_gait.py, then:

    python scripts/marker_gait_knee.py data/videos/take_01.avi --calib calibration/calib.json --static 0 3

  --leg l          use IDs 13 and 14 instead of 3 and 4
  --thigh-id/--shin-id   use other marker IDs, e.g. --thigh-id 13 when the
                   left thigh marker was strapped to the right thigh
  --facing         right / left = which way the subject faces in the image.
                   Default auto: the sign that makes the knee bend positive.
  --calib          optional; removes lens distortion from the marker corners.

The angle is measured in the image plane, so film the leg from the side
(camera perpendicular to the direction of walking), same as marker_gait.py.

Outputs (in output/markers/<video name>_knee/)
  markers.csv        per frame and marker: pixel centre, bone direction
  angles.csv         frame, time, knee_angle_<leg> (zeroed, filtered) and
                     raw_knee_angle_<leg>; same names as marker_gait.py
  camera_a_overlay.mp4   video with the thigh/shin lines and the angle drawn
  angles.png         knee angle over time
"""
import argparse
import os

import cv2
import numpy as np

from marker_gait import load_calib, make_detector, signed_angle, smooth

LEG_OFFSET = {'r': 0, 'l': 10}
THIGH_ID, SHIN_ID = 3, 4  # right leg; add 10 for the left


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def circular_mean(deg):
    deg = deg[np.isfinite(deg)]
    if len(deg) == 0:
        return np.nan
    return np.degrees(np.angle(np.exp(1j * np.radians(deg)).mean()))


def detect_video(video, K, dist, want, every=1):
    import pandas as pd
    detector = make_detector()
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f'Could not open {video}')
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30) / every
    rows, seen, n = [], set(), 0
    while True:
        for _ in range(every - 1):  # --every: skip frames, decode only 1 in N
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            break
        corners, ids, _ = detector.detectMarkers(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            seen.update(ids.ravel().tolist())
            for c, i in zip(corners, ids.ravel()):
                if int(i) not in want:
                    continue
                c = c.reshape(4, 2).astype(np.float64)  # TL, TR, BR, BL
                cu = c
                if K is not None:
                    cu = cv2.undistortPoints(c.reshape(-1, 1, 2), K, dist,
                                             P=K).reshape(4, 2)
                # bone direction: marker bottom -> top, averaged over both
                # vertical edges
                up = ((cu[0] - cu[3]) + (cu[1] - cu[2])) / 2
                rows.append({'frame': n, 'id': int(i),
                             'u_px': c[:, 0].mean(), 'v_px': c[:, 1].mean(),
                             'side_px': np.linalg.norm(
                                 c - np.roll(c, 1, 0), axis=1).mean(),
                             'up_x': up[0], 'up_y': up[1]})
        n += 1
        if n % 100 == 0:
            print(f'  detected {n} frames', flush=True)
    cap.release()
    if not rows:
        raise SystemExit(
            f'Markers {sorted(want)} were not found in any frame. IDs seen in '
            f'the video: {sorted(seen) or "none"}. Use --leg l for the left '
            'leg; otherwise the markers may be too small or blurred (film '
            'closer, 40+ px wide, at 60 fps).')
    return pd.DataFrame(rows), n, fps


def bone_vectors(df, n, marker_id):
    """(n, 2) bone direction per frame, NaN where the marker was not seen."""
    sub = df[df['id'] == marker_id].drop_duplicates('frame')
    v = np.full((n, 2), np.nan)
    v[sub['frame'].to_numpy()] = sub[['up_x', 'up_y']].to_numpy()
    return v


def cmd_analyze(a):
    import pandas as pd
    K = dist = None
    if a.calib:
        K, dist, calib_size = load_calib(a.calib)
    off = LEG_OFFSET[a.leg]
    thigh_id = THIGH_ID + off if a.thigh_id is None else a.thigh_id
    shin_id = SHIN_ID + off if a.shin_id is None else a.shin_id
    print(f'Thigh marker ID {thigh_id}, shin marker ID {shin_id}')
    stem = os.path.splitext(a.video)[0]
    out = a.out or os.path.join('output/markers', os.path.basename(stem) + '_knee')
    os.makedirs(out, exist_ok=True)

    df, n, fps = detect_video(a.video, K, dist, {thigh_id, shin_id}, a.every)
    if a.calib:
        cap = cv2.VideoCapture(a.video)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        if size != tuple(calib_size):
            print(f'Warning: video is {size}, calibration was {calib_size}. '
                  'Calibrate at the same resolution you record at.')

    ts_path = stem + '_timestamps.csv'
    if os.path.isfile(ts_path):
        t = pd.read_csv(ts_path)['time'].to_numpy()[:n]
        t = np.r_[t, np.arange(len(t), n) / fps] if len(t) < n else t
    else:
        t = np.arange(n) / fps
    df.insert(1, 'time', t[df['frame'].to_numpy()])
    df.round(3).to_csv(os.path.join(out, 'markers.csv'), index=False)

    # angle from the thigh direction to the shin direction, image plane
    raw = signed_angle(bone_vectors(df, n, thigh_id),
                       bone_vectors(df, n, shin_id))
    zero = 0.0
    if a.static:
        m = (t >= a.static[0]) & (t <= a.static[1])
        zero = circular_mean(raw[m])
        if not np.isfinite(zero):
            print('No data in the static window; not zeroed.')
            zero = 0.0
    else:
        print('Note: no --static window given, the angle is not zeroed (it '
              'includes the marker-placement offset).')
    rel = wrap(raw - zero)

    if a.facing == 'auto':
        hi, lo = np.nanpercentile(rel, 98), np.nanpercentile(rel, 2)
        f = 1.0 if abs(hi) >= abs(lo) else -1.0
        print(f'Facing: auto-picked image {"right" if f > 0 else "left"} '
              '(the sign that makes the knee bend positive). If the curve '
              'looks upside down, pass --facing explicitly.')
    else:
        f = 1.0 if a.facing == 'right' else -1.0

    angles = pd.DataFrame({'frame': np.arange(n), 'time': np.round(t, 4)})
    angles[f'raw_knee_angle_{a.leg}'] = f * raw
    angles[f'knee_angle_{a.leg}'] = smooth(f * rel, fps, a.cutoff, a.max_gap)
    angles.round(2).to_csv(os.path.join(out, 'angles.csv'), index=False)

    print('\nDetection rate per marker:')
    for i, name in ((thigh_id, 'thigh'), (shin_id, 'shin')):
        r = df[df['id'] == i]
        if len(r):
            print(f'  ID {i:2d} {name:5s} {100 * len(r) / n:5.1f}% of frames, '
                  f'median {r["side_px"].median():.0f} px wide')
        else:
            print(f'  ID {i:2d} {name:5s} never detected')
    k = angles[f'knee_angle_{a.leg}']
    print(f'\nKnee angle (zeroed, filtered): min {k.min():.1f}  '
          f'max {k.max():.1f}  valid {100 * k.notna().mean():.1f}%')

    plot_angle(angles, a.leg, os.path.join(out, 'angles.png'))
    if not a.no_video:
        draw_overlay(a.video, df, angles, a.leg, thigh_id, shin_id,
                     os.path.join(out, 'camera_a_overlay.mp4'), fps,
                     a.every)
    print(f'\nSaved to {out}')


def plot_angle(angles, leg, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(angles['time'], angles[f'knee_angle_{leg}'], color='tab:red')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('knee flexion (deg)')
    ax.set_title(f'{"Right" if leg == "r" else "Left"} knee')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_overlay(video, df, angles, leg, thigh_id, shin_id, path, fps,
                 every=1):
    cap = cv2.VideoCapture(video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (w, h))
    by_frame = {f: g for f, g in df.groupby('frame')}
    scale = max(h / 1080, 0.6)
    colors = {thigh_id: (60, 60, 230), shin_id: (230, 140, 40)}
    col = f'knee_angle_{leg}'
    n = 0
    while True:
        for _ in range(every - 1):
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            break
        g = by_frame.get(n)
        if g is not None:
            for r in g.drop_duplicates('id').itertuples():
                up = np.array([r.up_x, r.up_y])
                p = np.array([r.u_px, r.v_px])
                half = 3 * r.side_px * up / np.linalg.norm(up)
                cv2.line(frame, tuple(int(x) for x in p - half),
                         tuple(int(x) for x in p + half), colors[r.id],
                         max(2, int(3 * scale)))
                cv2.circle(frame, (int(p[0]), int(p[1])), int(6 * scale),
                           (0, 255, 255), -1)
        if np.isfinite(angles.at[n, col]):
            txt = f'knee {angles.at[n, col]:5.1f} deg'
            fs, y = 1.6 * scale, int(70 * scale)  # big enough to read when
            # the video is shrunk into a side-by-side
            cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (0, 0, 0), int(8 * scale))
            cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), int(3 * scale))
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video')
    p.add_argument('--leg', choices=list(LEG_OFFSET), default='r')
    p.add_argument('--thigh-id', type=int,
                   help='override the thigh marker ID (e.g. 13 if the left '
                        'thigh marker was worn on the right leg)')
    p.add_argument('--shin-id', type=int, help='override the shin marker ID')
    p.add_argument('--calib', help='calib.json from marker_gait.py calibrate')
    p.add_argument('--static', type=float, nargs=2, metavar=('START', 'END'),
                   help='seconds of standing still, used to zero the angle')
    p.add_argument('--facing', choices=['auto', 'right', 'left'],
                   default='auto')
    p.add_argument('--cutoff', type=float, default=6.0,
                   help='low-pass cutoff in Hz (default 6)')
    p.add_argument('--max-gap', type=int, default=5,
                   help='fill marker dropouts up to this many frames')
    p.add_argument('--every', type=int, default=1,
                   help='use every Nth frame (e.g. 4 for a 120 fps video -> '
                        '30 fps); frame numbers and fps in the outputs are '
                        'those of the reduced video')
    p.add_argument('--out')
    p.add_argument('--no-video', action='store_true')
    cmd_analyze(p.parse_args())


if __name__ == '__main__':
    main()
