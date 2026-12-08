"""Run RTMPose on the legs only: detect the person, crop to the lower body.

Usage:
    .venv/bin/python scripts/video_pose_legs.py data/split/take1combined/take1combined_left.mov
    .venv/bin/python scripts/video_pose_legs.py in.mov --compare output/pose/<old run>/keypoints.jsonl

For every frame:
  1. the person detector finds people and the biggest box is kept,
  2. the box is cut down to its lower part (--leg-frac; 1.0 keeps the whole
     box). Use ~0.55 (hips and below) only if the box includes the upper
     body. On close-up leg footage the box is already the whole frame and
     cutting it removes thighs, which lowers confidence,
  3. RTMPose runs on that crop only. Keypoints come back in full-frame pixels.

Output folder (default output/pose/<video name>_legs_<timestamp>/) has the same
files as video_pose.py (pose.mp4, keypoints.jsonl, meta.json), so
lower_body.py works on it unchanged. keypoints.jsonl also stores the person_bbox
and leg_bbox used per frame. One person per frame.

--compare prints lower-body quality numbers for a previous video_pose.py run
next to this one. They are proxies (no ground truth): mean confidence, share
of confident points, frame-to-frame jitter, and how much missing data sits in
gaps too long to interpolate.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from lower_body import LOWER_BODY
from rtmlib import draw_skeleton
from video_pose import MODELS, open_writer

GAP_FILL = 5  # frames; gaps longer than this are "unfillable" (see interpolate notebook)


def biggest(bboxes):
    if len(bboxes) == 0:
        return None
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
    return np.asarray(bboxes[int(np.argmax(areas))], dtype=float)


def leg_box(person, frac, width, height):
    x1, y1, x2, y2 = person
    top = y2 - (y2 - y1) * frac
    return [max(x1, 0), max(top, 0), min(x2, width - 1), min(y2, height - 1)]


def load_lower(path, min_frame=0):
    """(T, M) x, y, conf for the lower-body joints; best person per frame."""
    with open(path) as f:
        frames = [json.loads(line) for line in f]
    frames = [fr for fr in frames if fr['video_frame'] >= min_frame]
    n_kpts = next((len(fr['scores'][0]) for fr in frames if fr['scores']),
                  None)
    idx = list(LOWER_BODY[n_kpts])
    x, y, c = (np.full((len(frames), len(idx)), np.nan) for _ in range(3))
    for t, fr in enumerate(frames):
        if not fr['scores']:
            continue
        kpts = np.asarray(fr['keypoints'])[:, idx]
        conf = np.asarray(fr['scores'])[:, idx]
        best = int(conf.mean(axis=1).argmax())
        x[t], y[t], c[t] = kpts[best, :, 0], kpts[best, :, 1], conf[best]
    return x, y, c


def stats(path, thr, min_frame=0):
    x, y, c = load_lower(path, min_frame)
    good = c >= thr  # NaN (no detection) compares False
    # jitter: |second difference| of position over frame triples that are all good
    both = good[:-2] & good[1:-1] & good[2:]
    acc = np.hypot(x[:-2] - 2 * x[1:-1] + x[2:], y[:-2] - 2 * y[1:-1] + y[2:])
    # share of all joint-frames that are low confidence AND in a gap > GAP_FILL
    # (or at the video edge), i.e. cannot be repaired by time interpolation
    unfillable = 0
    for j in range(good.shape[1]):
        t = 0
        while t < len(good):
            if good[t, j]:
                t += 1
                continue
            s = t
            while t < len(good) and not good[t, j]:
                t += 1
            if t - s > GAP_FILL or s == 0 or t == len(good):
                unfillable += t - s
    return {
        'mean conf': np.nanmean(c),
        f'% points conf>={thr}': 100 * good.mean(),
        'jitter px (median |accel|)': np.median(acc[both]),
        f'% unfillable (gap>{GAP_FILL})': 100 * unfillable / good.size,
    }


def print_comparison(baseline, new, thr, min_frame=0):
    a, b = stats(baseline, thr, min_frame), stats(new, thr, min_frame)
    print(f'\n{"":32}{"baseline":>12}{"legs crop":>12}')
    for k in a:
        print(f'{k:32}{a[k]:>12.2f}{b[k]:>12.2f}')
    print('(higher is better for the first two, lower for the last two)')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('video', help='input video file')
    parser.add_argument('--out', help='output folder')
    parser.add_argument('--leg-frac',
                        type=float,
                        default=1.0,
                        help='bottom fraction of the person box to keep '
                        '(default 1.0 = whole box)')
    parser.add_argument('--box-ema',
                        type=float,
                        default=0.5,
                        help='weight of the new frame\'s box when smoothing '
                        'the person box over time (1 = no smoothing)')
    parser.add_argument('--model',
                        choices=list(MODELS),
                        default='body_with_feet')
    parser.add_argument('--mode',
                        choices=['lightweight', 'balanced', 'performance'],
                        default='balanced')
    parser.add_argument('--backend',
                        choices=['opencv', 'onnxruntime', 'openvino'],
                        default='onnxruntime')
    parser.add_argument('--device',
                        choices=['cpu', 'cuda', 'mps'],
                        default='cpu')
    parser.add_argument('--kpt-thr', type=float, default=0.3)
    parser.add_argument('--no-video',
                        action='store_true',
                        help='skip writing pose.mp4 (faster)')
    parser.add_argument('--skip-seconds',
                        type=float,
                        default=0,
                        help='ignore the first N seconds of the video '
                        '(also excluded from --compare)')
    parser.add_argument('--max-frames', type=int, help='stop early (testing)')
    parser.add_argument('--compare',
                        help='keypoints.jsonl of a video_pose.py run to '
                        'compare against')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'Could not open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total = min(total, args.max_frames)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = args.out or os.path.join(
        'output/pose', f'{stem}_legs_{time.strftime("%Y-%m-%d_%H-%M-%S")}')
    os.makedirs(out_dir, exist_ok=True)

    model = MODELS[args.model](mode=args.mode,
                               backend=args.backend,
                               device=args.device)
    writer = None if args.no_video else open_writer(
        os.path.join(out_dir, 'pose.mp4'), fps, (width, height))

    start_frame = round(args.skip_seconds * fps)
    for _ in range(start_frame):  # decode and discard; seeking is inexact
        cap.grab()
    start = time.time()
    frame_idx = start_frame
    person = None  # smoothed person box, held when the detector misses
    undetected = 0
    kp_path = os.path.join(out_dir, 'keypoints.jsonl')
    with open(kp_path, 'w') as kp_file:
        while frame_idx < total:
            ok, frame = cap.read()
            if not ok:
                break
            found = biggest(model.det_model(frame))
            if found is None:
                undetected += 1
            elif person is None:
                person = found
            else:
                person = args.box_ema * found + (1 - args.box_ema) * person

            record = {'time': round(frame_idx / fps, 4),
                      'video_frame': frame_idx,
                      'detected': found is not None}
            if person is None:
                record.update(keypoints=[], scores=[])
                keypoints = scores = np.zeros((0, 26, 2))
            else:
                leg = leg_box(person, args.leg_frac, width, height)
                keypoints, scores = model.pose_model(frame, bboxes=[leg])
                record.update(
                    person_bbox=np.round(person, 1).tolist(),
                    leg_bbox=np.round(leg, 1).tolist(),
                    keypoints=np.asarray(keypoints).round(2).tolist(),
                    scores=np.asarray(scores).round(3).tolist())
            kp_file.write(json.dumps(record) + '\n')

            if writer is not None:
                vis = frame.copy()
                if person is not None:
                    # only show the lower-body joints that we keep
                    shown = np.zeros_like(scores)
                    idx = list(LOWER_BODY[scores.shape[1]])
                    shown[:, idx] = scores[:, idx]
                    vis = draw_skeleton(vis, keypoints, shown,
                                        kpt_thr=args.kpt_thr)
                    p = np.round(person).astype(int)
                    cv2.rectangle(vis, tuple(p[:2]), tuple(p[2:]),
                                  (200, 200, 200), 3)
                    cv2.rectangle(vis, (int(leg[0]), int(leg[1])),
                                  (int(leg[2]), int(leg[3])), (0, 255, 255),
                                  5)
                writer.write(vis)

            frame_idx += 1
            if frame_idx % 50 == 0 or frame_idx == total:
                print(f'{frame_idx}/{total} frames '
                      f'({(frame_idx - start_frame) / (time.time() - start):.1f} fps)',
                      flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(
            {
                'source_video': os.path.abspath(args.video),
                'started': time.strftime('%Y-%m-%d %H:%M:%S',
                                         time.localtime(start)),
                'processing_sec': round(time.time() - start, 2),
                'duration_sec': round((frame_idx - start_frame) / fps, 2),
                'video_fps': fps,
                'frame_size': [width, height],
                'skipped_seconds': args.skip_seconds,
                'frames_analyzed': frame_idx - start_frame,
                'frames_without_detection': undetected,
                'model_type': args.model,
                'mode': args.mode,
                'backend': args.backend,
                'device': args.device,
                'leg_frac': args.leg_frac,
                'box_ema': args.box_ema,
            },
            f,
            indent=2)
    print(f'Saved to {out_dir} ({undetected} frames had no detection)')

    if args.compare:
        print_comparison(args.compare, kp_path, args.kpt_thr, start_frame)


if __name__ == '__main__':
    main()
