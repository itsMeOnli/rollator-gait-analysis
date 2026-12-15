"""Record a side-view walk and measure hip, knee and ankle angles from the
printed ArUco markers (aruco_gait_markers_A4.pdf).

Three steps, each a command:

  1. calibrate  Find the camera's lens parameters from a printed checkerboard.
                Do this once per camera AND resolution.
        python scripts/marker_gait.py calibrate --camera 0 --board 9x6 --square 23.75

  2. record     Live preview with marker detection; SPACE starts/stops a take,
                Q quits. Each take is saved raw (no drawing on it).
        python scripts/marker_gait.py record --camera 0 --out data/sessions/s1

  3. analyze    Detect markers in a take, get each marker's position in mm,
                compute the angles and write CSVs, a plot and an overlay video.
        python scripts/marker_gait.py analyze data/sessions/s1/take_01.avi \\
            --calib calibration/calib.json --static 0 3

Printed size
  The sheets were designed at 30/25/20 mm, but the 50 mm check bar printed at
  47.5 mm, so the printer scaled everything by 0.95. The real marker sides are
  28.5 mm (IDs 1-4, 11-14), 23.75 mm (5, 15) and 19.0 mm (6, 16). If you
  reprint, measure the bar again and pass --bar-mm.

Markers (right leg IDs 1-6, left leg IDs 11-16)
  1 waist (navel level)   2 hip (greater trochanter)   3 thigh above knee
  4 shin below knee       5 ankle (lateral malleolus)  6 big toe (top of foot)

Angles (side view, degrees)
  hip   = trunk line 1->2 vs thigh line 2->3      + = flexion (thigh forward)
  knee  = thigh line 2->3 vs shin line 4->5        + = flexion (knee bent)
  ankle = shin line 5->4 vs foot line 5->6         + = dorsiflexion (toes up)
  With --static START END (seconds of standing still) the mean angle in that
  window is subtracted, so standing = 0. Do this: the markers sit on the skin
  surface, not on the joint centres, so the raw angles carry a fixed offset.

Outputs of analyze (in output/markers/<video name>_markers/)
  markers.csv            per frame and marker: pixel centre, X/Y/Z in mm
  angles.csv             frame, time, hip/knee/ankle_angle_r/l (zeroed and
                         filtered) + raw_* columns. Same column names as the
                         GaitAnalysis angles.csv, so compare_gait.py reads it.
  camera_a_overlay.mp4   video with markers, segment lines and angles drawn
  angles.png             angle curves over time

Requires: opencv-contrib-python or opencv-python >= 4.7, numpy, pandas,
matplotlib; scipy is optional (Butterworth filter).
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

# ---------------------------------------------------------------- markers ---
DICT = cv2.aruco.DICT_4X4_50
DESIGN_MM = {1: 30.0, 2: 30.0, 3: 30.0, 4: 30.0, 5: 25.0, 6: 20.0}
NAMES = {1: 'waist', 2: 'hip', 3: 'thigh', 4: 'shin', 5: 'ankle', 6: 'toe'}
LEG_OFFSET = {'r': 0, 'l': 10}
SEGMENTS = [(1, 2), (2, 3), (4, 5), (5, 6)]  # lines drawn / used for angles
DESIGN_BAR_MM = 50.0
DEFAULT_BAR_MM = 47.5  # what the check bar measured after printing


def marker_sizes(bar_mm):
    """Real printed side length (mm) of every marker ID."""
    scale = bar_mm / DESIGN_BAR_MM
    return {n + off: DESIGN_MM[n] * scale
            for n in DESIGN_MM for off in LEG_OFFSET.values()}


def make_detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    # OpenCV's default ignores markers smaller than 3% of the image size
    # (about 29 px on a 4K frame); ours are smaller than that.
    params.minMarkerPerimeterRate = 0.01
    params.perspectiveRemovePixelPerCell = 8
    params.perspectiveRemoveIgnoredMarginPerCell = 0.25
    params.polygonalApproxAccuracyRate = 0.05
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT),
                                   params)


def square_points(size):
    """Marker corners in its own frame, OpenCV order TL, TR, BR, BL."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]],
                    np.float32)


# ----------------------------------------------------------------- camera ---
def open_camera(index, width, height, fps):
    backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise SystemExit(f'Could not open camera {index}')
    # MJPG lets most USB webcams deliver 1080p at 30-60 fps
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = cap.get(cv2.CAP_PROP_FPS) or fps
    print(f'Camera {index}: {w}x{h} @ {f:.0f} fps (asked {width}x{height} '
          f'@ {fps})')
    return cap, w, h, f


def load_calib(path):
    with open(path) as f:
        c = json.load(f)
    return (np.array(c['K'], float), np.array(c['dist'], float),
            tuple(c['image_size']))


# ------------------------------------------------------------- calibrate ---
def cmd_calibrate(a):
    cols, rows = (int(v) for v in a.board.lower().split('x'))
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts, size = [], [], None

    def try_add(frame):
        nonlocal size
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
        if ok:
            obj_pts.append(objp)
            img_pts.append(corners)
            size = gray.shape[::-1]
        return ok, corners

    if a.images:
        for p in sorted(glob.glob(a.images)):
            ok, _ = try_add(cv2.imread(p))
            print(f'{p}: {"board found" if ok else "no board"}')
    else:
        cap, *_ = open_camera(a.camera, a.width, a.height, a.fps)
        print('SPACE = keep this view (board must be found), C = compute, '
              'Q = quit. Aim for 15-25 views: tilt the board, cover the '
              'corners and centre of the image, and the distance you will '
              'film at.')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
            vis = frame.copy()
            if found:
                cv2.drawChessboardCorners(vis, (cols, rows), corners, found)
            cv2.putText(vis, f'views: {len(obj_pts)}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.imshow('calibrate', preview(vis))
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and found:
                obj_pts.append(objp)
                img_pts.append(corners)
                size = gray.shape[::-1]
                print(f'kept view {len(obj_pts)}')
            elif key == ord('c'):
                break
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return
        cap.release()
        cv2.destroyAllWindows()

    if len(obj_pts) < 8:
        raise SystemExit(f'Only {len(obj_pts)} usable views; need at least 8 '
                         '(15+ is better).')
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None,
                                             None)
    with open(a.out, 'w') as f:
        json.dump({'K': K.tolist(), 'dist': dist.ravel().tolist(),
                   'image_size': list(size), 'rms_px': rms,
                   'views': len(obj_pts), 'board': a.board,
                   'square_mm': a.square}, f, indent=2)
    print(f'Saved {a.out}: reprojection error {rms:.2f} px over '
          f'{len(obj_pts)} views ({"good" if rms < 1 else "redo with more/better views"})')


def preview(img, max_w=1280):
    if img.shape[1] <= max_w:
        return img
    s = max_w / img.shape[1]
    return cv2.resize(img, None, fx=s, fy=s)


# ---------------------------------------------------------------- record ---
def cmd_record(a):
    cap, w, h, fps = open_camera(a.camera, a.width, a.height, a.fps)
    os.makedirs(a.out, exist_ok=True)
    detector = make_detector()
    writer, stamps, take, t0 = None, [], 0, 0.0
    shown_ids, frame_no = set(), 0
    print('SPACE = start/stop a take, Q = quit. Start each take with ~3 s of '
          'standing still (used to zero the angles).')
    while True:
        ok, frame = cap.read()
        now = time.perf_counter()
        if not ok:
            print('Camera stopped delivering frames.')
            break
        if writer is not None:
            writer.write(frame)
            stamps.append((len(stamps), now - t0))

        # detection on a half-size copy, every 2nd frame, to keep up
        if frame_no % 2 == 0:
            small = cv2.resize(frame, None, fx=0.5, fy=0.5)
            corners, ids, _ = detector.detectMarkers(small)
            shown_ids = set() if ids is None else set(ids.ravel().tolist())
            vis = small
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            status = 'REC ' + f'{stamps[-1][1]:5.1f}s' if writer else 'ready'
            cv2.putText(vis, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 0, 255) if writer else (0, 200, 0), 2)
            for leg, off in LEG_OFFSET.items():
                seen = ''.join(str(n) if n + off in shown_ids else '-'
                               for n in NAMES)
                cv2.putText(vis, f'{leg.upper()} leg markers: {seen}',
                            (15, 70 if leg == 'r' else 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow('record (preview)', preview(vis))
        frame_no += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if writer is None:
                take += 1
                name = os.path.join(a.out, f'take_{take:02d}')
                writer = cv2.VideoWriter(name + '.avi',
                                         cv2.VideoWriter_fourcc(*'MJPG'),
                                         fps, (w, h))
                stamps, t0 = [], now
                print(f'Recording {name}.avi')
            else:
                close_take(writer, stamps, name, a, w, h, fps)
                writer = None
        elif key == ord('q'):
            break
    if writer is not None:
        close_take(writer, stamps, name, a, w, h, fps)
    cap.release()
    cv2.destroyAllWindows()


def close_take(writer, stamps, name, a, w, h, fps):
    writer.release()
    with open(name + '_timestamps.csv', 'w') as f:
        f.write('frame,time\n')
        f.writelines(f'{i},{t:.4f}\n' for i, t in stamps)
    dur = stamps[-1][1] if stamps else 0
    real_fps = (len(stamps) - 1) / dur if dur > 0 else 0
    with open(name + '_meta.json', 'w') as f:
        json.dump({'camera': a.camera, 'frame_size': [w, h],
                   'fps_set': fps, 'fps_measured': round(real_fps, 2),
                   'frames': len(stamps), 'duration_sec': round(dur, 2),
                   'bar_mm': a.bar_mm}, f, indent=2)
    print(f'Saved {name}.avi: {len(stamps)} frames, {dur:.1f} s, measured '
          f'{real_fps:.1f} fps' + ('  (lower than set: frames were dropped; '
                                  'try a lower resolution)'
                                  if real_fps < 0.9 * fps else ''))


# --------------------------------------------------------------- analyze ---
def signed_angle(a, b):
    """Angle from vector a to b in the image plane (x right, y down), deg."""
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = (a * b).sum(-1)
    return np.degrees(np.arctan2(cross, dot))


def detect_video(video, K, dist, sizes, every_px_warn=20, remap=None):
    import pandas as pd
    detector = make_detector()
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f'Could not open {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rows, n, small = [], 0, set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        corners, ids, _ = detector.detectMarkers(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                i = int(i)
                i = (remap or {}).get(i, i)  # marker worn in another place
                if i not in sizes:
                    continue
                c = c.reshape(4, 2)
                ok_p, rvec, tvec = cv2.solvePnP(
                    square_points(sizes[i]), c, K, dist,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok_p:
                    continue
                side_px = np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1))
                if side_px < every_px_warn:
                    small.add(i)
                leg = 'r' if i < 10 else 'l'
                rows.append({'frame': n, 'id': i, 'name': NAMES[i % 10],
                             'leg': leg,
                             'u_px': c[:, 0].mean(), 'v_px': c[:, 1].mean(),
                             'side_px': side_px,
                             'X_mm': tvec[0, 0], 'Y_mm': tvec[1, 0],
                             'Z_mm': tvec[2, 0],
                             'rx': rvec[0, 0], 'ry': rvec[1, 0],
                             'rz': rvec[2, 0]})
        n += 1
        if n % 100 == 0:
            print(f'  detected {n} frames', flush=True)
    cap.release()
    if small:
        print(f'Warning: markers {sorted(small)} were under {every_px_warn} px '
              'wide in some frames; move the camera closer for steadier '
              'angles.')
    return pd.DataFrame(rows), n, fps


def leg_angles(df, n_frames, leg, facing='auto'):
    """Raw hip/knee/ankle angles (deg) per frame for one leg, NaN if a
    marker is missing. Uses each marker's X/Y position in mm (side plane).
    facing: 'auto', 'right' or 'left' (toe direction in the image)."""
    off = LEG_OFFSET[leg]
    P = {}
    for k in NAMES:
        sub = df[df['id'] == k + off].drop_duplicates('frame')
        p = np.full((n_frames, 2), np.nan)
        p[sub['frame'].to_numpy()] = sub[['X_mm', 'Y_mm']].to_numpy()
        P[k] = p
    trunk, thigh = P[2] - P[1], P[3] - P[2]
    shin, shin_up, foot = P[5] - P[4], P[4] - P[5], P[6] - P[5]
    if facing != 'auto':
        f = 1.0 if facing == 'right' else -1.0
    else:
        # The knee bends much further one way (flexion) than the other, so the
        # sign that makes the large knee angles positive gives the facing.
        # The toe-vs-ankle test is kept as a cross-check only: a toe marker
        # that is rarely or wrongly detected flipped every angle of the right
        # leg in walk1Dec15.
        k = signed_angle(thigh, shin)
        f_knee = None
        if np.isfinite(k).sum() >= 50:
            lo, hi = np.nanpercentile(k, [2, 98])
            f_knee = 1.0 if hi >= -lo else -1.0
        dx = P[6][:, 0] - P[5][:, 0]
        f_toe = None if np.isfinite(dx).sum() == 0 else \
            (1.0 if np.nanmedian(dx) >= 0 else -1.0)
        if f_knee is not None and f_toe is not None and f_knee != f_toe:
            print(f'  {leg.upper()} leg: toe marker says facing '
                  f'{"right" if f_toe > 0 else "left"}, knee bending says '
                  f'{"right" if f_knee > 0 else "left"}; using the knee '
                  '(override with --facing)')
        f = f_knee if f_knee is not None else (f_toe if f_toe is not None else 1.0)
    return {
        'hip': -f * signed_angle(trunk, thigh),
        'knee': f * signed_angle(thigh, shin),
        'ankle': 90.0 - f * signed_angle(shin_up, foot),
    }, f


def smooth(x, fps, cutoff, max_gap):
    """Fill gaps up to max_gap frames, then zero-lag low-pass each
    continuous run. Longer gaps stay NaN."""
    import pandas as pd
    s = pd.Series(x).interpolate(limit=max_gap, limit_area='inside')
    y = s.to_numpy().copy()
    try:
        from scipy.signal import butter, filtfilt
    except ImportError:
        return pd.Series(y).rolling(5, center=True, min_periods=3).median() \
            .to_numpy()
    b, a = butter(4, cutoff / (fps / 2), btype='low')
    ok = np.isfinite(y)
    i = 0
    while i < len(y):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(y) and ok[j]:
            j += 1
        if j - i > 3 * max(len(a), len(b)):
            y[i:j] = filtfilt(b, a, y[i:j])
        i = j
    return y


def cmd_analyze(a):
    import pandas as pd
    K, dist, calib_size = load_calib(a.calib)
    sizes = marker_sizes(a.bar_mm)
    print('Marker sides used (mm): ' + ', '.join(
        f'{i}={sizes[i]:.2f}' for i in sorted(sizes) if i < 10))
    stem = os.path.splitext(a.video)[0]
    out = a.out or os.path.join('output/markers', os.path.basename(stem) + '_markers')
    os.makedirs(out, exist_ok=True)

    remap = dict(map(int, r.split('=')) for r in a.remap)
    if remap:
        print('Treating marker IDs as: ' + ', '.join(
            f'{k} -> {v}' for k, v in remap.items()))
    df, n, fps = detect_video(a.video, K, dist, sizes, remap=remap)
    if len(df) == 0:
        raise SystemExit('No markers were detected in any frame. They are '
                         'probably too small or blurred in this video: film '
                         'closer (markers 40+ px wide) at 60 fps.')
    cap = cv2.VideoCapture(a.video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    if tuple(size) != tuple(calib_size):
        print(f'Warning: video is {size}, calibration was {calib_size}. '
              'Calibrate at the same resolution you record at.')

    ts_path = stem + '_timestamps.csv'
    if os.path.isfile(ts_path):
        t = pd.read_csv(ts_path)['time'].to_numpy()[:n]
        t = np.r_[t, np.arange(len(t), n) / fps] if len(t) < n else t
    else:
        t = np.arange(n) / fps
    df.insert(1, 'time', t[df['frame'].to_numpy()] if len(df) else [])
    df.round(3).to_csv(os.path.join(out, 'markers.csv'), index=False)

    angles = pd.DataFrame({'frame': np.arange(n), 'time': np.round(t, 4)})
    for leg in LEG_OFFSET:
        if len(df) == 0 or not (df['leg'] == leg).any():
            continue
        raw, facing = leg_angles(df, n, leg, a.facing)
        print(f'{leg.upper()} leg: facing image '
              f'{"right" if facing > 0 else "left"}')
        for j, v in raw.items():
            angles[f'raw_{j}_angle_{leg}'] = v
            zero = 0.0
            if a.static:
                m = (t >= a.static[0]) & (t <= a.static[1])
                zero = np.nanmean(v[m]) if np.isfinite(v[m]).any() else 0.0
                if not np.isfinite(v[m]).any():
                    print(f'  {j}_{leg}: no data in the static window; '
                          'not zeroed')
            angles[f'{j}_angle_{leg}'] = smooth(v - zero, fps, a.cutoff,
                                                a.max_gap)
    if a.static is None:
        print('Note: no --static window given, angles are not zeroed '
              '(they include the marker-placement offset).')
    angles.round(2).to_csv(os.path.join(out, 'angles.csv'), index=False)

    # detection report
    print('\nDetection rate per marker:')
    for i in sorted(df['id'].unique()) if len(df) else []:
        r = df[df['id'] == i]
        print(f'  ID {i:2d} {NAMES[i % 10]:6s} {100 * len(r) / n:5.1f}% of '
              f'frames, median {r["side_px"].median():.0f} px wide, '
              f'distance {r["Z_mm"].median() / 1000:.2f} m')
    print('\nAngle ranges (zeroed, filtered):')
    for c in angles.columns:
        if c.endswith(('_r', '_l')) and not c.startswith('raw_'):
            v = angles[c]
            if v.notna().any():
                print(f'  {c:16s} min {v.min():6.1f}  max {v.max():6.1f}  '
                      f'valid {100 * v.notna().mean():5.1f}%')

    plot_angles(angles, os.path.join(out, 'angles.png'))
    if not a.no_video:
        draw_overlay(a.video, df, angles, os.path.join(
            out, 'camera_a_overlay.mp4'), fps)
    print(f'\nSaved to {out}')


def plot_angles(angles, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, j in zip(axes, ('hip', 'knee', 'ankle')):
        for leg, color in (('r', 'tab:red'), ('l', 'tab:blue')):
            c = f'{j}_angle_{leg}'
            if c in angles:
                ax.plot(angles['time'], angles[c], color=color,
                        label=f'{"right" if leg == "r" else "left"}')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_ylabel(f'{j} (deg)')
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('time (s)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_overlay(video, df, angles, path, fps):
    cap = cv2.VideoCapture(video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # mp4v plays in VLC and OpenCV everywhere without extra codec DLLs
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (w, h))
    by_frame = {f: g for f, g in df.groupby('frame')} if len(df) else {}
    scale = max(h / 1080, 0.6)
    colors = {'r': (60, 60, 230), 'l': (230, 140, 40)}
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = by_frame.get(n)
        if g is not None:
            pts = {int(r.id): (int(r.u_px), int(r.v_px))
                   for r in g.itertuples()}
            for leg, off in LEG_OFFSET.items():
                for a_, b_ in SEGMENTS:
                    if a_ + off in pts and b_ + off in pts:
                        cv2.line(frame, pts[a_ + off], pts[b_ + off],
                                 colors[leg], max(2, int(3 * scale)))
            for i, p in pts.items():
                cv2.circle(frame, p, int(6 * scale), (0, 255, 255), -1)
                cv2.putText(frame, str(i), (p[0] + 10, p[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                            (0, 255, 255), 2)
        y = int(40 * scale)
        for leg in LEG_OFFSET:
            parts = []
            for j in ('hip', 'knee', 'ankle'):
                c = f'{j}_angle_{leg}'
                if c in angles and np.isfinite(angles.at[n, c]):
                    parts.append(f'{j} {angles.at[n, c]:5.1f}')
            if parts:
                txt = f'{leg.upper()}: ' + '   '.join(parts)
                cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0 * scale, (0, 0, 0), int(5 * scale))
                cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0 * scale, (255, 255, 255), int(2 * scale))
                y += int(40 * scale)
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()


# ------------------------------------------------------------------ main ---
def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def cam_args(sp):
        sp.add_argument('--camera', type=int, default=0)
        sp.add_argument('--width', type=int, default=1920)
        sp.add_argument('--height', type=int, default=1080)
        sp.add_argument('--fps', type=int, default=60)

    c = sub.add_parser('calibrate', help='camera lens calibration')
    cam_args(c)
    c.add_argument('--board', default='9x6',
                   help='inner corners, columns x rows (a 10x7-square board '
                   'has 9x6 inner corners)')
    c.add_argument('--square', type=float, required=True,
                   help='square side in mm, MEASURED on the print')
    c.add_argument('--images', help='use saved images instead, e.g. "cal/*.png"')
    c.add_argument('--out', default='calibration/calib.json')

    r = sub.add_parser('record', help='record takes with live preview')
    cam_args(r)
    r.add_argument('--out', default='data/sessions/session1')
    r.add_argument('--bar-mm', type=float, default=DEFAULT_BAR_MM)

    an = sub.add_parser('analyze', help='markers -> positions and angles')
    an.add_argument('video')
    an.add_argument('--calib', required=True)
    an.add_argument('--bar-mm', type=float, default=DEFAULT_BAR_MM,
                    help='measured length of the 50 mm check bar '
                    f'(default {DEFAULT_BAR_MM})')
    an.add_argument('--static', type=float, nargs=2, metavar=('START', 'END'),
                    help='seconds of standing still, used to zero the angles')
    an.add_argument('--cutoff', type=float, default=6.0,
                    help='low-pass cutoff in Hz (default 6)')
    an.add_argument('--max-gap', type=int, default=5,
                    help='fill marker dropouts up to this many frames')
    an.add_argument('--remap', nargs='+', default=[], metavar='WORN=AS',
                    help='use a marker in another place, e.g. 13=3 when the '
                    'left thigh marker was strapped to the right thigh')
    an.add_argument('--facing', choices=('auto', 'right', 'left'), default='auto',
                    help='toe direction in the image; auto = from the knee bending direction')
    an.add_argument('--out')
    an.add_argument('--no-video', action='store_true')

    a = p.parse_args()
    {'calibrate': cmd_calibrate, 'record': cmd_record,
     'analyze': cmd_analyze}[a.cmd](a)


if __name__ == '__main__':
    main()
