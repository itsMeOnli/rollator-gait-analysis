"""Stereo-calibrate the two rollator cameras from a checkerboard video.

Record ONE side-by-side video (same setup as the walking videos) while you
move a printed checkerboard in front of both cameras, then run:

    .venv/bin/python scripts/calibrate_stereo.py data/videos/calib.mov --cols 9 --rows 6 --square 2.292

--cols / --rows are INNER corners (a board with 10 x 7 squares has 9 x 6).
--square is the size of one square in cm; the 3D output will be in cm.

Writes calibration/stereo_calib.npz (K_L, D_L, K_R, D_R, R, T, size, errors) and a few
debug images with the detected corners drawn in output/calib_debug/.
"""
import argparse
import os
import sys

import cv2
import numpy as np

CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


_FIX_REST = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
LENS = {'full': 0,
        'k1k2': _FIX_REST,
        'k1': _FIX_REST | cv2.CALIB_FIX_K2}

def find_corners(gray, board, scale=0.5):
    """Detect on a downscaled image (fast), then refine at full resolution."""
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(small, board, flags)
    if not ok:
        return None
    c = (c.reshape(-1, 1, 2) / scale).astype(np.float32)
    return cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), CRIT)


def moved(c, last, min_px):
    """True if the board moved enough since the last accepted frame."""
    return last is None or np.mean(np.linalg.norm((c - last).reshape(-1, 2), axis=1)) > min_px


def collect(video, board, every, min_move, debug_dir):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f'Cannot open {video}')
    single = {'L': [], 'R': []}      # corners seen by one camera (for intrinsics)
    pairs = []                       # (cL, cR) seen by both cameras at once
    last = {'L': None, 'R': None, 'pair': None}
    size, i, n_debug = None, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % every:
            continue
        h, w = frame.shape[:2]
        halves = {'L': frame[:, : w // 2], 'R': frame[:, w // 2:]}
        size = (w // 2, h)
        found = {}
        for side, img in halves.items():
            c = find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), board)
            if c is not None:
                found[side] = c
                if moved(c, last[side], min_move):
                    single[side].append(c)
                    last[side] = c
        if len(found) == 2 and moved(found['L'], last['pair'], min_move):
            pairs.append((found['L'], found['R']))
            last['pair'] = found['L']
            if debug_dir and n_debug < 6:
                vis = [cv2.drawChessboardCorners(halves[s].copy(), board, found[s], True) for s in 'LR']
                cv2.imwrite(os.path.join(debug_dir, f'pair_{len(pairs):02d}.jpg'),
                            cv2.resize(np.hstack(vis), None, fx=0.25, fy=0.25))
                n_debug += 1
        if i % (every * 50) == 0:
            print(f'frame {i}: L {len(single["L"])}  R {len(single["R"])}  pairs {len(pairs)}', flush=True)
    print(f'done: L {len(single["L"])}  R {len(single["R"])}  pairs {len(pairs)}')
    cap.release()
    return single, pairs, size


def spread(items, n):
    """Keep at most n items, evenly spread through the video."""
    if len(items) <= n:
        return items
    return [items[k] for k in np.linspace(0, len(items) - 1, n).astype(int)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('video', help='side-by-side calibration video')
    p.add_argument('--cols', type=int, default=9, help='inner corners per row')
    p.add_argument('--rows', type=int, default=6, help='inner corners per column')
    p.add_argument('--square', type=float, default=2.292, help='square size in cm (printed board: 24 mm x 0.955 = 22.92 mm)')
    p.add_argument('--every', type=int, default=5, help='check every Nth frame')
    p.add_argument('--min-move', type=float, default=40, help='px the board must move to keep a frame')
    p.add_argument('--max-views', type=int, default=40, help='max frames used per calibration')
    p.add_argument('--out', default='calibration/stereo_calib.npz')
    p.add_argument('--debug-dir', default='output/calib_debug')
    p.add_argument('--lens', choices=list(LENS), default='full',
                   help='distortion terms fitted. full = k1 k2 p1 p2 k3; use k1k2 or k1 when the '
                        'board did not reach the image edges (otherwise k3 blows up there)')
    a = p.parse_args()

    board = (a.cols, a.rows)
    os.makedirs(a.debug_dir, exist_ok=True)
    single, pairs, size = collect(a.video, board, a.every, a.min_move, a.debug_dir)
    if len(pairs) < 8:
        sys.exit(f'Only {len(pairs)} frames where BOTH cameras see the board. Need 8+ (15+ is better).')

    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square

    # 1. Each lens on its own (uses every frame that camera saw the board)
    K, D, err = {}, {}, {}
    for side in 'LR':
        views = spread(single[side], a.max_views)
        err[side], K[side], D[side], _, _ = cv2.calibrateCamera([objp] * len(views), views, size, None,
                                                                np.zeros(5), flags=LENS[a.lens])
        print(f'cam {side}: {len(views)} views, error {err[side]:.2f} px, '
              f'focal {K[side][0, 0]:.0f} px, center ({K[side][0, 2]:.0f}, {K[side][1, 2]:.0f})')

    # 2. Position of cam R relative to cam L (uses frames both saw)
    pv = spread(pairs, a.max_views)
    cL, cR = [x[0] for x in pv], [x[1] for x in pv]
    err_st, K_L, D_L, K_R, D_R, R, T, _, _ = cv2.stereoCalibrate(
        [objp] * len(pv), cL, cR, K['L'], D['L'], K['R'], D['R'], size,
        criteria=CRIT, flags=cv2.CALIB_FIX_INTRINSIC)

    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print(f'stereo: {len(pv)} pairs, error {err_st:.2f} px  (below ~1 px is good)')
    print(f'distance between cameras: {np.linalg.norm(T):.1f} cm  <- check with a ruler')
    print(f'angle between cameras:    {angle:.1f} deg')

    np.savez(a.out, K_L=K_L, D_L=D_L, K_R=K_R, D_R=D_R, R=R, T=T, size=np.array(size),
             err_L=err['L'], err_R=err['R'], err_stereo=err_st, square_cm=a.square)
    print(f'Saved {a.out}; corner images in {a.debug_dir}/')


if __name__ == '__main__':
    main()
