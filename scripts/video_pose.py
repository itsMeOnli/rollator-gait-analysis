"""Run RTMPose on a video file and save the pose video and keypoints.

Usage:
    .venv/bin/python scripts/video_pose.py data/videos/camera_a_input.mp4
    .venv/bin/python scripts/video_pose.py in.mp4 --model wholebody --out output/pose/x

Output folder (default output/pose/<video name>_<timestamp>/) uses the same
layout as the webcam recordings from webui2.py:
    pose.mp4         input video with the skeleton drawn
    keypoints.jsonl  per frame: time, video_frame, keypoints (x, y), scores
    meta.json        source video, settings, timing
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from rtmlib import Body, BodyWithFeet, Wholebody, draw_skeleton

MODELS = {
    'body': Body,
    'body_with_feet': BodyWithFeet,
    'wholebody': Wholebody,
}


def open_writer(path, fps, size):
    # Prefer H.264 so the files play in the browser; fall back to mp4v.
    for codec in ('avc1', 'mp4v'):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps,
                                 size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f'Could not open video writer for {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('video', help='input video file')
    parser.add_argument('--out', help='output folder')
    parser.add_argument('--model',
                        choices=list(MODELS),
                        default='body_with_feet',
                        help='keypoint set (body_with_feet adds heel/toes)')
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
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'Could not open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = args.out or os.path.join(
        'output/pose', f'{stem}_{time.strftime("%Y-%m-%d_%H-%M-%S")}')
    os.makedirs(out_dir, exist_ok=True)

    model = MODELS[args.model](mode=args.mode,
                               backend=args.backend,
                               device=args.device)
    writer = open_writer(os.path.join(out_dir, 'pose.mp4'), fps, size)

    start = time.time()
    frame_idx = 0
    with open(os.path.join(out_dir, 'keypoints.jsonl'), 'w') as kp_file:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            keypoints, scores = model(frame)
            writer.write(
                draw_skeleton(frame.copy(),
                              keypoints,
                              scores,
                              kpt_thr=args.kpt_thr))
            kp_file.write(
                json.dumps({
                    'time': round(frame_idx / fps, 4),
                    'video_frame': frame_idx,
                    'keypoints': np.asarray(keypoints).round(2).tolist(),
                    'scores': np.asarray(scores).round(3).tolist(),
                }) + '\n')
            frame_idx += 1
            if frame_idx % 50 == 0 or frame_idx == total:
                elapsed = time.time() - start
                print(f'{frame_idx}/{total} frames '
                      f'({frame_idx / elapsed:.1f} fps)',
                      flush=True)

    cap.release()
    writer.release()

    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(
            {
                'source_video': os.path.abspath(args.video),
                'started': time.strftime('%Y-%m-%d %H:%M:%S',
                                         time.localtime(start)),
                'processing_sec': round(time.time() - start, 2),
                'duration_sec': round(frame_idx / fps, 2),
                'video_fps': fps,
                'frame_size': size,
                'frames_analyzed': frame_idx,
                'model_type': args.model,
                'mode': args.mode,
                'backend': args.backend,
                'device': args.device,
            },
            f,
            indent=2)
    print(f'Saved to {out_dir}')


if __name__ == '__main__':
    main()
