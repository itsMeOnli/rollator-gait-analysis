import json
import os
import tempfile
import threading
import time

import cv2
import gradio as gr
import numpy as np

from rtmlib import Body, Wholebody, draw_skeleton

cached_model = {}


def get_model(model_type, openpose_skeleton, backend, device):
    if model_type == 'body':
        constructor = Body
    elif model_type == 'wholebody':
        constructor = Wholebody
    else:
        raise NotImplementedError

    model_id = str((constructor.__qualname__, openpose_skeleton, backend,
                    device))

    if model_id in cached_model:
        model = cached_model[model_id]
    else:
        model = constructor(to_openpose=openpose_skeleton,
                            backend=backend,
                            device=device)
        cached_model[model_id] = model
    return model


def predict(img,
            openpose_skeleton,
            model_type,
            black_bg=False,
            backend='onnxruntime',
            device='cpu'):

    model = get_model(model_type, openpose_skeleton, backend, device)

    keypoints, scores = model(img)

    if black_bg:
        img_show = np.zeros_like(img, dtype=np.uint8)
    else:
        img_show = img.copy()

    img_show = draw_skeleton(img_show,
                             keypoints,
                             scores,
                             openpose_skeleton=openpose_skeleton,
                             kpt_thr=0.4)
    return img_show[:, :, ::-1]


def annotate_frame(frame_bgr, model, openpose_skeleton, black_bg):
    keypoints, scores = model(frame_bgr)

    if black_bg:
        frame_show = np.zeros_like(frame_bgr, dtype=np.uint8)
    else:
        frame_show = frame_bgr.copy()

    return draw_skeleton(frame_show,
                         keypoints,
                         scores,
                         openpose_skeleton=openpose_skeleton,
                         kpt_thr=0.4)


# Joint angles: (name, side, point A, joint, point B), using COCO-17 indices
# (the first 17 points of every rtmlib model). Big toes exist only in
# Wholebody: index 17 (left) and 20 (right).
ANGLE_JOINTS = [
    ('Knee', 'L', 11, 13, 15), ('Knee', 'R', 12, 14, 16),
    ('Hip', 'L', 5, 11, 13), ('Hip', 'R', 6, 12, 14),
    ('Ankle', 'L', 13, 15, 17), ('Ankle', 'R', 14, 16, 20),
    ('Elbow', 'L', 5, 7, 9), ('Elbow', 'R', 6, 8, 10),
    ('Shoulder', 'L', 11, 5, 7), ('Shoulder', 'R', 12, 6, 8),
]
# to_openpose inserts a neck at 17 and reorders the body points.
COCO_TO_OPENPOSE = {6: 2, 8: 3, 10: 4, 7: 6, 9: 7, 12: 8, 14: 9, 16: 10,
                    13: 12, 15: 13, 2: 14, 1: 15, 4: 16, 3: 17}
ANGLE_THR = 0.4


def joint_angles(keypoints, scores):
    """Angle at each joint between its two limb lines, from the dot product
    (180 = straight). Uses the most confident person. Returns
    {(name, side): (degrees, (x, y))}, or degrees None if a point is unsure."""
    out = {(name, side): (None, None) for name, side, *_ in ANGLE_JOINTS}
    if len(keypoints) == 0:
        return out
    person = int(np.argmax(np.mean(scores, axis=1)))
    k, s = keypoints[person], scores[person]
    openpose = len(k) in (18, 134)

    def idx(i):
        if not openpose:
            return i
        return i + 1 if i >= 17 else COCO_TO_OPENPOSE.get(i, i)

    for name, side, a, j, b in ANGLE_JOINTS:
        a, j, b = idx(a), idx(j), idx(b)
        if max(a, j, b) >= len(k):
            continue
        if min(s[a], s[j], s[b]) < ANGLE_THR:
            out[(name, side)] = (None, tuple(k[j]))
            continue
        u, v = k[a] - k[j], k[b] - k[j]
        norm = np.linalg.norm(u) * np.linalg.norm(v)
        if norm == 0:
            continue
        cos = np.clip(np.dot(u, v) / norm, -1.0, 1.0)
        out[(name, side)] = (float(np.degrees(np.arccos(cos))), tuple(k[j]))
    return out


def draw_angles(img, angles):
    scale = max(img.shape[0] / 720, 0.5)
    font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale
    for (name, side), (deg, xy) in angles.items():
        if deg is None:
            continue
        text = f'{side} {deg:.0f}'
        (w, h), _ = cv2.getTextSize(text, font, size, 2)
        pad = int(12 * scale)
        # Put the label on the outer side, away from the other leg/arm, so
        # left and right labels don't overlap when the joints are close.
        other = angles[(name, 'R' if side == 'L' else 'L')][1]
        outward_left = other is not None and xy[0] < other[0]
        x = int(xy[0]) - w - pad if outward_left else int(xy[0]) + pad
        y = int(xy[1]) + h // 2
        for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(img, text, (x, y), font, size, color,
                        max(int(thick * scale), 1), cv2.LINE_AA)
    return img


def angles_table(angles):
    rows = []
    for name in dict.fromkeys(n for n, *_ in ANGLE_JOINTS):
        row = [name]
        for side in ('L', 'R'):
            deg = angles[(name, side)][0]
            row.append('–' if deg is None else f'{deg:.0f}°')
        rows.append(row)
    return rows


def open_writer(path, fps, size):
    # Prefer H.264 so the files play in the browser; fall back to mp4v.
    for codec in ('avc1', 'mp4v'):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps,
                                 size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f'Could not open video writer for {path}')


class WebcamRecorder:
    """Saves raw video, pose video and per-frame keypoints for a session.

    Webcam frames arrive at an irregular rate, so each frame is repeated as
    needed to keep the saved videos in sync with wall-clock time.
    """

    def __init__(self, root, fps, settings):
        self.dir = os.path.join(root, time.strftime('%Y-%m-%d_%H-%M-%S'))
        os.makedirs(self.dir, exist_ok=True)
        self.fps = fps
        self.settings = settings
        self.start = time.time()
        self.size = None
        self.raw_writer = None
        self.pose_writer = None
        self.frames_written = 0
        self.frames_analyzed = 0
        self.keypoints_file = open(os.path.join(self.dir, 'keypoints.jsonl'),
                                   'w')

    def write(self, raw_bgr, pose_bgr, keypoints, scores, angles):
        t = time.time() - self.start
        if self.size is None:
            self.size = (raw_bgr.shape[1], raw_bgr.shape[0])
            self.raw_writer = open_writer(os.path.join(self.dir, 'raw.mp4'),
                                          self.fps, self.size)
            self.pose_writer = open_writer(
                os.path.join(self.dir, 'pose.mp4'), self.fps, self.size)
        if (raw_bgr.shape[1], raw_bgr.shape[0]) != self.size:
            raw_bgr = cv2.resize(raw_bgr, self.size)
            pose_bgr = cv2.resize(pose_bgr, self.size)

        target = max(int(t * self.fps) + 1, self.frames_written + 1)
        while self.frames_written < target:
            self.raw_writer.write(raw_bgr)
            self.pose_writer.write(pose_bgr)
            self.frames_written += 1

        self.keypoints_file.write(
            json.dumps({
                'time': round(t, 3),
                'video_frame': self.frames_written - 1,
                'keypoints': np.asarray(keypoints).round(2).tolist(),
                'scores': np.asarray(scores).round(3).tolist(),
                'angles': {
                    f'{name}_{side}':
                    None if deg is None else round(deg, 1)
                    for (name, side), (deg, _) in angles.items()
                },
            }) + '\n')
        self.frames_analyzed += 1

    def close(self):
        if self.raw_writer is not None:
            self.raw_writer.release()
            self.pose_writer.release()
        self.keypoints_file.close()
        duration = time.time() - self.start
        with open(os.path.join(self.dir, 'meta.json'), 'w') as f:
            json.dump(
                {
                    'started': time.strftime('%Y-%m-%d %H:%M:%S',
                                             time.localtime(self.start)),
                    'duration_sec': round(duration, 2),
                    'video_fps': self.fps,
                    'frame_size': self.size,
                    'frames_analyzed': self.frames_analyzed,
                    **self.settings,
                },
                f,
                indent=2)
        return self.dir


RECORDINGS_DIR = 'recordings'
RECORD_FPS = 10
recorder = None
recorder_lock = threading.Lock()


def start_recording(openpose_skeleton, model_type, black_bg, backend,
                    device):
    global recorder
    with recorder_lock:
        if recorder is not None:
            recorder.close()
        recorder = WebcamRecorder(
            RECORDINGS_DIR, RECORD_FPS, {
                'model_type': model_type,
                'openpose_skeleton': openpose_skeleton,
                'black_bg': black_bg,
                'backend': backend,
                'device': device,
            })
        return f'🔴 Recording to `{recorder.dir}`'


def stop_recording():
    global recorder
    with recorder_lock:
        if recorder is None:
            return 'Not recording.', gr.skip()
        captured = recorder.frames_analyzed > 0
        path = recorder.close()
        recorder = None
    if not captured:
        return (f'Stopped. No frames were captured, so `{path}` only has '
                'metadata. Is the webcam running?'), gr.skip()
    return (f'✅ Saved to `{path}`',
            gr.Dropdown(choices=list_recordings(),
                        value=os.path.basename(path)))


def list_recordings():
    if not os.path.isdir(RECORDINGS_DIR):
        return []
    return sorted(
        (d for d in os.listdir(RECORDINGS_DIR)
         if os.path.isfile(os.path.join(RECORDINGS_DIR, d, 'pose.mp4'))),
        reverse=True)


def load_recording(name):
    if not name:
        return None, None, None
    d = os.path.join(RECORDINGS_DIR, name)
    meta = None
    if os.path.isfile(os.path.join(d, 'meta.json')):
        with open(os.path.join(d, 'meta.json')) as f:
            meta = json.load(f)
    return os.path.join(d, 'raw.mp4'), os.path.join(d, 'pose.mp4'), meta


def predict_webcam(frame,
                   openpose_skeleton,
                   model_type,
                   black_bg=False,
                   backend='onnxruntime',
                   device='cpu'):
    # Gradio delivers RGB frames; rtmlib expects BGR like cv2.imread.
    if frame is None:
        return None, gr.skip()
    model = get_model(model_type, openpose_skeleton, backend, device)
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    keypoints, scores = model(frame_bgr)
    angles = joint_angles(keypoints, scores)

    if black_bg:
        out = np.zeros_like(frame_bgr, dtype=np.uint8)
    else:
        out = frame_bgr.copy()
    out = draw_skeleton(out,
                        keypoints,
                        scores,
                        openpose_skeleton=openpose_skeleton,
                        kpt_thr=0.4)
    out = draw_angles(out, angles)

    with recorder_lock:
        if recorder is not None:
            recorder.write(frame_bgr, out, keypoints, scores, angles)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), angles_table(angles)


def predict_video(video_path,
                  openpose_skeleton,
                  model_type,
                  black_bg=False,
                  backend='onnxruntime',
                  device='cpu'):
    # Yields each annotated frame as it is processed for a live preview,
    # then the finished annotated video file at the end.
    if video_path is None:
        raise gr.Error('Please upload a video first.')

    model = get_model(model_type, openpose_skeleton, backend, device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error('Could not open video.')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(tempfile.mkdtemp(), 'pose_output.mp4')
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (width, height))

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            out = annotate_frame(frame_bgr, model, openpose_skeleton,
                                 black_bg)
            writer.write(out)
            yield cv2.cvtColor(out, cv2.COLOR_BGR2RGB), None
    finally:
        cap.release()
        writer.release()

    yield gr.skip(), out_path


def model_options():
    openpose_skeleton = gr.Checkbox(label='openpose-skeleton',
                                    info='Draw OpenPose-style Skeleton')
    black_bg = gr.Checkbox(
        label='black background',
        info='Whether to draw skeleton on black background')
    model_type = gr.Dropdown(['body', 'wholebody'],
                             label='Keypoint Type',
                             info='Body / Wholebody',
                             value='body')
    backend = gr.Dropdown(['opencv', 'onnxruntime', 'openvino'],
                          label='Choose backend',
                          info='opencv / onnxruntime / openvino',
                          value='onnxruntime')
    device = gr.Dropdown(['cpu', 'cuda', 'mps'],
                         label='Choose device',
                         info='cpu / cuda / mps',
                         value='cpu')
    return openpose_skeleton, model_type, black_bg, backend, device


with gr.Blocks() as demo:

    with gr.Tab('Upload-Image'):
        input_img = gr.Image(type='numpy')
        button = gr.Button('Inference', variant='primary')
        options = model_options()

        gr.Markdown('## Output')
        out_image = gr.Image(type='numpy')
        gr.Examples(['./demo.jpg'], input_img)

        button.click(predict, [input_img, *options], out_image)

    with gr.Tab('Live-Webcam'):
        with gr.Row():
            webcam = gr.Image(sources=['webcam'],
                              type='numpy',
                              streaming=True,
                              label='Webcam')
            webcam_out = gr.Image(type='numpy', label='Pose')
            with gr.Column(scale=0, min_width=220):
                angle_table = gr.Dataframe(
                    headers=['Joint', 'Left', 'Right'],
                    value=angles_table(joint_angles([], [])),
                    label='Joint angles (live)',
                    interactive=False)
                gr.Markdown(
                    'Angle between the two limb lines at each joint, from '
                    'their dot product. 180° = straight. Ankle needs the '
                    '`wholebody` model (toe points). "–" = a point is below '
                    f'{ANGLE_THR} confidence.')
        with gr.Row():
            record_button = gr.Button('Start Recording', variant='primary')
            stop_button = gr.Button('Stop Recording', variant='stop')
        record_status = gr.Markdown('Not recording.')
        webcam_options = model_options()

        webcam.stream(predict_webcam, [webcam, *webcam_options],
                      [webcam_out, angle_table],
                      stream_every=1 / RECORD_FPS,
                      concurrency_limit=1)
        record_button.click(start_recording, list(webcam_options),
                            record_status)

    with gr.Tab('Recordings'):
        gr.Markdown(
            f'Saved webcam sessions from `{RECORDINGS_DIR}/`. Each folder has '
            '`raw.mp4`, `pose.mp4`, `keypoints.jsonl` (per-frame keypoints '
            'and scores) and `meta.json` (settings used).')
        with gr.Row():
            recording_select = gr.Dropdown(list_recordings(),
                                           label='Recording',
                                           scale=4)
            refresh_button = gr.Button('Refresh', scale=1)
        with gr.Row():
            rec_raw = gr.Video(label='Original')
            rec_pose = gr.Video(label='Pose')
        rec_meta = gr.JSON(label='Details')

        recording_select.change(load_recording, recording_select,
                                [rec_raw, rec_pose, rec_meta])
        refresh_button.click(lambda: gr.Dropdown(choices=list_recordings()),
                             None, recording_select)

    stop_button.click(stop_recording, None, [record_status, recording_select])

    with gr.Tab('Upload-Video'):
        input_video = gr.Video(sources=['upload'], label='Input Video')
        video_button = gr.Button('Inference', variant='primary')
        video_options = model_options()

        gr.Markdown('## Output')
        with gr.Row():
            live_frame = gr.Image(type='numpy', label='Live Preview')
            out_video = gr.Video(label='Annotated Video')

        video_button.click(predict_video, [input_video, *video_options],
                           [live_frame, out_video])

gr.close_all()
demo.queue()
demo.launch()
