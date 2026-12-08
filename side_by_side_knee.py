"""Side-by-side video of the two knee overlays (walk1dec8 left, test2 right)
over the 13 shared segments, one after another. Run marker_gait_knee.py on
both videos first (without --no-video)."""
import cv2
import numpy as np

from knee_segments import OFFSET, SEGMENTS

LEFT = 'walk1dec8/walk1dec8_right_knee/camera_a_overlay.mp4'
RIGHT = 'recordings/test2_knee/camera_a_overlay.mp4'
OUT = 'recordings/test2_knee/side_by_side_walk1dec8_test2.mp4'
H = 960  # height of each panel


def label(img, text):
    cv2.putText(img, text, (15, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 0), 5)
    cv2.putText(img, text, (15, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2)


def fit(frame):
    return cv2.resize(frame, (int(frame.shape[1] * H / frame.shape[0]), H))


def main():
    a, b = cv2.VideoCapture(LEFT), cv2.VideoCapture(RIGHT)
    fps = a.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    for k, (s, e) in enumerate(SEGMENTS, 1):
        fa, fb = round(s * fps), round((s + OFFSET) * fps)
        a.set(cv2.CAP_PROP_POS_FRAMES, fa)
        b.set(cv2.CAP_PROP_POS_FRAMES, fb)
        for i in range(round((e - s) * fps)):
            ok_a, x = a.read()
            ok_b, y = b.read()
            if not (ok_a and ok_b):
                break
            x, y = fit(x), fit(y)
            label(x, f'walk1dec8  #{k}  {s + i / fps:6.2f} s')
            label(y, f'test2  {s + OFFSET + i / fps:6.2f} s')
            frame = np.hstack([x, y])
            if writer is None:
                writer = cv2.VideoWriter(
                    OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                    (frame.shape[1], frame.shape[0]))
            writer.write(frame)
    writer.release()
    print('Saved', OUT)


if __name__ == '__main__':
    main()
