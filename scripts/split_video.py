"""Split a side-by-side two-camera video into its left and right halves.

Usage:
    .venv/bin/python scripts/split_video.py data/videos/walk.mov
    .venv/bin/python scripts/split_video.py data/videos/walk.mov --out-root splits

A 4320x3840 video becomes two 2160x3840 videos in a folder named after the
video (walk/walk_left.mov, walk/walk_right.mov). Audio is copied unchanged.
"""
import argparse
import os
import subprocess
import sys


def split(video, out_root, crf):
    stem, ext = os.path.splitext(os.path.basename(video))
    out_dir = os.path.join(out_root, stem)
    os.makedirs(out_dir, exist_ok=True)

    # Crop is evaluated after ffmpeg applies any rotation metadata, so iw/ih
    # are the dimensions you see when playing the video.
    halves = {
        'left': 'crop=iw/2:ih:0:0',
        'right': 'crop=iw/2:ih:iw/2:0',
    }
    for side, crop in halves.items():
        out_path = os.path.join(out_dir, f'{stem}_{side}{ext}')
        cmd = [
            'ffmpeg', '-y', '-i', video,
            '-vf', crop,
            '-c:v', 'libx264', '-crf', str(crf), '-preset', 'medium',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'copy',
            out_path,
        ]
        print(f'Writing {out_path}', flush=True)
        subprocess.run(cmd, check=True)
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('video', help='input video (e.g. .mov)')
    parser.add_argument('--out-root',
                        default='data/split',
                        help='folder to create the per-video folder in '
                        '(default: data/split)')
    parser.add_argument('--crf',
                        type=int,
                        default=18,
                        help='x264 quality, lower is better (default 18)')
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        sys.exit(f'No such file: {args.video}')
    out_dir = split(args.video, args.out_root, args.crf)
    print(f'Saved to {out_dir}')


if __name__ == '__main__':
    main()
