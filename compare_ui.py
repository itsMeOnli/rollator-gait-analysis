"""Web page comparing an RTMPose run with a GaitAnalysis marker recording.

    .venv/bin/python compare_ui.py
"""
import os

import gradio as gr
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from compare_gait import JOINTS, compare, side_by_side  # noqa: E402

RTMPOSE_DIR = 'recordings'
MARKERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                           'GaitAnalysis', 'recordings')


def list_runs():
    if not os.path.isdir(RTMPOSE_DIR):
        return []
    return sorted(d for d in os.listdir(RTMPOSE_DIR) if os.path.isfile(
        os.path.join(RTMPOSE_DIR, d, 'keypoints.jsonl')))


def list_marker_sessions():
    if not os.path.isdir(MARKERS_DIR):
        return []
    return sorted((d for d in os.listdir(MARKERS_DIR) if os.path.isfile(
        os.path.join(MARKERS_DIR, d, 'angles.csv'))),
                  reverse=True)


def plot_angles(table):
    fig, axes = plt.subplots(len(JOINTS), 2, figsize=(14, 7), sharex=True)
    for row, (joint, title) in enumerate(JOINTS.items()):
        for col, (side, side_name) in enumerate((('r', 'Right'),
                                                 ('l', 'Left'))):
            ax = axes[row, col]
            ax.plot(table['time'],
                    table[f'marker_{joint}_{side}'],
                    label='Markers (3D)',
                    color='#1f77b4',
                    lw=1.2)
            ax.plot(table['time'],
                    table[f'rtmpose_{joint}_{side}'],
                    label='RTMPose (2D)',
                    color='#ff7f0e',
                    lw=1.2,
                    alpha=0.85)
            ax.set_title(f'{side_name} {title.lower()}')
            ax.set_ylabel('degrees')
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel('time (s)')
    axes[0, 0].legend(loc='upper right')
    fig.tight_layout()
    return fig


def stats_table(summary):
    rows = []
    for name, s in summary.items():
        joint, side = name.split('_')
        rows.append({
            'Joint': f'{"Right" if side == "r" else "Left"} '
                     f'{JOINTS[joint].lower()}',
            'Frames compared': s['frames'],
            'Bias (°)': s.get('bias_deg'),
            'RMSE (°)': s.get('rmse_deg'),
            'Correlation r': s.get('pearson_r'),
            'Marker range (°)': str(s.get('marker_range_deg', '')),
            'RTMPose range (°)': str(s.get('rtmpose_range_deg', '')),
        })
    return pd.DataFrame(rows)


def run_compare(run, marker_session):
    if not run or not marker_session:
        raise gr.Error('Pick an RTMPose run and a marker recording.')
    run_dir = os.path.join(RTMPOSE_DIR, run)
    marker_dir = os.path.join(MARKERS_DIR, marker_session)

    table, summary = compare(run_dir, marker_dir)
    video = os.path.join(run_dir, 'side_by_side.mp4')
    have_video = os.path.isfile(video)
    yield (stats_table(summary), plot_angles(table),
           video if have_video else None,
           'Ready.' if have_video else 'Building side-by-side video…')

    if not have_video:
        side_by_side(run_dir, marker_dir)
        yield gr.skip(), gr.skip(), video, 'Ready.'


with gr.Blocks(title='RTMPose vs Markers') as demo:
    gr.Markdown(
        '# RTMPose vs marker recording\n'
        'RTMPose angles are **2D**, measured in the image from one camera. '
        'Marker angles are **3D**. When the camera isn\'t side-on, 2D knee '
        'and ankle angles are foreshortened, so expect RTMPose to read '
        'smaller. Hip flexion isn\'t compared: one frontal camera can\'t see '
        'which way is forward.')
    with gr.Row():
        run_select = gr.Dropdown(list_runs(),
                                 label='RTMPose run (recordings/)',
                                 value=(list_runs() or [None])[0])
        marker_select = gr.Dropdown(
            list_marker_sessions(),
            label='Marker recording (GaitAnalysis/recordings/)',
            value=(list_marker_sessions() or [None])[0])
        compare_button = gr.Button('Compare', variant='primary', scale=0)
    status = gr.Markdown()
    video = gr.Video(label='Markers | RTMPose')
    stats = gr.Dataframe(label='Agreement (RTMPose minus markers)')
    plot = gr.Plot(label='Angles over time')

    compare_button.click(run_compare, [run_select, marker_select],
                         [stats, plot, video, status])

if __name__ == '__main__':
    demo.queue()
    demo.launch()
