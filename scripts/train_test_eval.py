"""Train/test accuracy of a knee-angle curve against the phone markers (walk1Dec15).

Fits y = scale * ours + offset on the TRAIN windows only, then scores the fitted
curve on the TEST windows. The test score is the accuracy number to compare
pipeline settings with (Butterworth cutoff, confidence threshold, ...): the
settings change `ours`, the windows and the fit rule stay fixed.

All windows are in rollator video time (s). Marker time is moved to rollator
time with a fixed lag per phone (rollator time = marker time + lag), set in the
notebook config, so nothing is fitted to the test windows.

Used by notebooks/gait_3d_pipeline_v1_eval.ipynb (steps 14-15).
"""
import numpy as np
import pandas as pd

# (start, end) s in rollator time; segment numbers and activities from the walk1Dec15 notes
TRAIN = [(28, 34), (36, 46), (76, 88), (92, 97), (100, 110), (112, 112.5), (116, 126), (130, 170),
         (232, 252), (256, 262), (266, 272), (276, 286), (290, 298), (302, 316), (320, 344),
         (382, 392), (436, 460)]
TEST = [(208, 208.5), (212, 228), (174, 204), (402, 412), (418, 432), (362, 378), (464, 488)]

LABELS = {  # window start -> (segment, activity)
    28: (2, 'standing'), 36: (3, 'small bends'), 76: (5, 'standing'), 92: (6, 'curl hold'),
    100: (7, 'swings'), 112: (8, 'standing'), 116: (9, 'hip extension'), 130: (10, 'curls, rollator'),
    174: (11, 'knee raises'), 208: (12, 'standing'), 212: (13, 'mixed kicks'), 232: (14, 'other'),
    256: (15, 'curls, rollator'), 266: (16, 'squats, rollator'), 276: (17, 'standing'),
    290: (18, 'hip swings'), 302: (19, 'other'), 320: (20, 'standing'), 362: (22, 'squats, no rollator'),
    382: (23, 'standing'), 402: (24, 'squat hold'), 418: (25, 'curls, hands off'),
    436: (26, 'knee-up hold'), 464: (27, 'standing'),
}


def in_windows(t, windows):
    """True where t falls inside any (start, end) window."""
    t = np.asarray(t, float)
    m = np.zeros(t.shape, bool)
    for s, e in windows:
        m |= (t >= s) & (t <= e)
    return m


def metrics(pred, y):
    e = pred - y
    return dict(frames=len(y), RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                bias=float(e.mean()), r=float(np.corrcoef(pred, y)[0, 1]) if len(y) > 2 else np.nan,
                peak_err=float(pred.max() - y.max()))


def marker_glitches(t_gold, gold, raw=None, angle_range=(-30, 170), max_speed=1500):
    """True on marker samples that are physically impossible: angle outside angle_range,
    or changing faster than max_speed deg/s (smoothed angle, or the raw one if given)."""
    g = np.zeros(len(gold), bool)
    for v in (gold, raw) if raw is not None else (gold,):
        with np.errstate(invalid='ignore'):
            g |= (v < angle_range[0]) | (v > angle_range[1]) | (np.abs(np.gradient(v, t_gold)) > max_speed)
    return g


def marker_mask(t_gold, gold, lag, glitch, pad=0.5, max_missing=0.5, train=TRAIN, test=TEST):
    """Which marker samples may be used for fitting and scoring.

    - glitches are cut out with +-pad s around them;
    - missing (NaN) samples are not used;
    - a window whose marker angle is missing for more than max_missing of its time is dropped entirely.

    Returns (use, quality): use = bool per marker sample; quality = one row per window and its status."""
    tr = t_gold + lag
    gt = tr[glitch]
    cut = np.zeros(len(tr), bool)
    if len(gt):
        i = np.clip(np.searchsorted(gt, tr), 1, len(gt) - 1) if len(gt) > 1 else np.zeros(len(tr), int)
        near = np.minimum(np.abs(tr - gt[i]), np.abs(tr - gt[np.maximum(i - 1, 0)]))
        cut = near <= pad
    missing = ~np.isfinite(gold)
    use = ~cut & ~missing
    dt = np.median(np.diff(t_gold))
    rows = []
    for split, windows in (('train', train), ('test', test)):
        for s, e in windows:
            m = (tr >= s) & (tr <= e)
            miss = missing[m].mean() if m.any() else 1.0
            drop = miss > max_missing
            if drop:
                use[m] = False
            seg, act = LABELS.get(s, (None, ''))
            rows.append(dict(split=split, seg=seg, activity=act, window=f'{s}-{e}',
                             **{'missing %': round(100 * miss, 1), 'glitch cut (s)': round(cut[m].sum() * dt, 2),
                                'used (s)': round(use[m].sum() * dt, 2),
                                'status': 'DROPPED (missing)' if drop else ('cut' if cut[m].any() else 'ok')}))
    return use, pd.DataFrame(rows)


def paired(t, ours, t_gold, gold, lag, use=None):
    """Marker samples in rollator time with our curve interpolated onto them
    (NaN and samples outside `use` dropped)."""
    tr = t_gold + lag
    o = np.interp(tr, t, ours, left=np.nan, right=np.nan)
    ok = np.isfinite(o) & np.isfinite(gold)
    if use is not None:
        ok &= use
    return tr[ok], o[ok], gold[ok]


def evaluate(t, knee, gold, lags, use=None, train=TRAIN, test=TEST):
    """Fit on train, score on test, for each knee.

    t     : our time axis (rollator s)
    knee  : {'left': raw knee flexion, 'right': ...} on t (any zero; the offset is fitted)
    gold  : {'left': (marker time, marker knee angle), ...}
    lags  : {'left': lag, ...}  rollator time = marker time + lag
    use   : {'left': bool per marker sample, ...} from marker_mask (None = all non-NaN)

    Returns (summary, per_window, fits):
      summary    : rows (knee, split) with RMSE / MAE / bias / r; knee 'both' pools the frames
      per_window : test (and train) score of each window, with its activity
      fits       : {side: dict(scale, offset, pred)}; pred = fitted curve on t
    """
    rows, wrows, fits = [], [], {}
    pooled = {'train': ([], []), 'test': ([], [])}
    for side in knee:
        if side not in gold:
            continue
        tr, o, y = paired(t, knee[side], *gold[side], lags[side], None if use is None else use[side])
        mtr, mte = in_windows(tr, train), in_windows(tr, test)
        scale, offset = np.polyfit(o[mtr], y[mtr], 1)          # least squares, train only
        fits[side] = dict(scale=scale, offset=offset, pred=scale * knee[side] + offset)
        for split, m in (('train', mtr), ('test', mte)):
            p = scale * o[m] + offset
            rows.append(dict(knee=side, split=split, **metrics(p, y[m])))
            pooled[split][0].append(p); pooled[split][1].append(y[m])
        for split, windows in (('train', train), ('test', test)):
            for s, e in windows:
                m = (tr >= s) & (tr <= e)
                if m.sum() < 3:
                    continue
                seg, act = LABELS.get(s, (None, ''))
                wrows.append(dict(knee=side, split=split, seg=seg, activity=act, window=f'{s}-{e}',
                                  **metrics(scale * o[m] + offset, y[m])))
    for split, (p, y) in pooled.items():
        if p:
            rows.append(dict(knee='both', split=split, **metrics(np.concatenate(p), np.concatenate(y))))
    summary = pd.DataFrame(rows).set_index(['knee', 'split']).round(2)
    per_window = pd.DataFrame(wrows).round(2)
    return summary, per_window, fits


def split_of(t, train=TRAIN, test=TEST):
    """'train' / 'test' / 'unused' for each time."""
    return np.where(in_windows(t, test), 'test', np.where(in_windows(t, train), 'train', 'unused'))


def error_events(t, err, thr, merge=0.3, min_dur=0.0):
    """Runs where |err| > thr, merged when closer than `merge` s.
    Returns a list of (start, end, index of the largest |err|)."""
    big = np.flatnonzero(np.abs(err) > thr)
    if not len(big):
        return []
    runs, s, e = [], big[0], big[0]
    for i in big[1:]:
        if t[i] - t[e] > merge:
            runs.append((s, e)); s = i
        e = i
    runs.append((s, e))
    return [(t[a], t[b], a + int(np.argmax(np.abs(err[a:b + 1]))))
            for a, b in runs if t[b] - t[a] >= min_dur]
