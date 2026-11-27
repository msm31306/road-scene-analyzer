"""Lane-departure warning (LDW): lateral offset of the vehicle from the ego-lane centre, and E7.

Geometry (all in ORIGINAL image px at one image row, cfg ldw.row_y = 710 = the bottom row of the
TuSimple trapezoid, i.e. the bottom row of the top view):
  * lane centre  c = (x_left + x_right) / 2 of the ego lane boundaries at that row.
  * camera       cfg ldw.camera_x (default 640 = image centre column).
    ASSUMPTION: the camera is mounted on the vehicle's centre line and looks straight ahead, so the
    image centre column at the bottom row is where the vehicle centre is. TuSimple does not publish the
    mounting; the median train ego-lane centre at y=710 is about 676 px, so either the camera sits
    ~0.1 m left of the vehicle centre or drivers keep slightly right. GT and predictions use the same
    reference, so the evaluation is not biased by this; an absolute "0 m" may be off by ~0.1 m.
  * offset       o = camera_x - c  (px; > 0: the vehicle is RIGHT of the lane centre, drifting right).
  * metres       o_m = o * lane_width_m / W_px, with lane_width_m = 3.7 m (ASSUMPTION: US interstate lane,
    12 ft = 3.66 m) and W_px the CALIBRATED ego-lane width at that row: lane.fit.expected_x (the median
    train ego boundaries in the top view) mapped back to the image (about 1006 px at y = 710). The top
    view is not metrically calibrated (camera_tusimple.yaml: scale arbitrary), so the scale comes from
    the lane-width assumption, applied as ONE constant, not per frame: a per-frame width would make the
    metre scale jump whenever one boundary is wrong.
  * one side only: c = x_side +- W_px / 2 (the calibrated half width), counted as a one-sided estimate.

Warning (per frame, with hysteresis): ON after k consecutive frames with |o_m| > threshold_m, OFF after
k consecutive frames with |o_m| <= threshold_m; a frame without an offset (no lane) breaks both streaks
and keeps the state. The side of the warning is the sign of the offset on the frame it switched on
(updated while on). Ground truth (frame 20 only, TuSimple labels): |o_gt_m| > threshold_m, no hysteresis.

E7 (run_e7): frame 20 of every TuSimple val / test clip, three arms:
  cnn          single-frame cnn lanes (the final E1 arm) on frame 20 only; warning without history (k = 1).
  cnn_hyst     single-frame cnn lanes on frames 1..20, warning with hysteresis k.
  cnn_temporal E1b tracker (cnn + temporal, the final lane arm) on frames 1..20, warning with hysteresis k.
threshold_m and k are picked on val (rule in tune_ldw), never on test.
"""
from __future__ import annotations

import json
import logging
import os
import time

import cv2
import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

SIDES = ('left', 'right')


# ---------------------------------------------------------------- geometry

def calibrated_lane_width_px(cfg, cam, row_y=None) -> float:
    """Ego-lane width in IMAGE px at row_y from the calibrated prior lane.fit.expected_x (TOP px at the
    bottom top-view row) mapped to the image with H_inv. Falls back to 0.55 * image width without a prior."""
    from rsa import lanes
    row_y = float(cfg['ldw']['row_y'] if row_y is None else row_y)
    exp = cfg['lane']['fit'].get('expected_x')
    img_w = float(cam.get('image_wh', (1280, 720))[0])
    if not exp:
        return 0.55 * img_w
    _, H_inv = lanes.road_homography(cam)
    wh = cam['topview_wh']
    xs = []
    for x in exp:
        lane = (0.0, float(x))                       # vertical line in the top view: x = const
        xs.append(lanes.to_image({'left': lane}, H_inv, wh, [row_y])['left'][0])
    return float(xs[1] - xs[0])


def lateral_offset(x_left, x_right, camera_x, lane_width_px) -> tuple[float, int]:
    """Vehicle offset from the ego-lane centre at one image row (px, > 0 = vehicle right of centre).

    Inputs: x of the left / right ego boundary at that row (nan = missing), camera column, calibrated
    lane width in px (used only when one side is missing: centre = side +- width / 2).
    Output: (offset px or nan, number of sides used 0 / 1 / 2)."""
    l_ok, r_ok = np.isfinite(x_left), np.isfinite(x_right)
    if l_ok and r_ok:
        return float(camera_x - (x_left + x_right) / 2.0), 2
    if l_ok:
        return float(camera_x - (x_left + lane_width_px / 2.0)), 1
    if r_ok:
        return float(camera_x - (x_right - lane_width_px / 2.0)), 1
    return float('nan'), 0


def gt_bottom_x(lanes_gt, h_samples, img_w, row_y, max_extrap_px=160.0) -> dict:
    """Ground-truth ego boundaries at image row row_y from the TuSimple labels.

    Ego lanes are data.ego_lanes (nearest each side of the image centre). TuSimple labels often stop
    above y = 710 (the paint leaves the image or is occluded by the hood), so the x at row_y is taken from
    a straight line through the lowest (up to 5) labeled samples of that lane. A straight lane is a
    straight line in the image (the homography maps lines to lines), and in the near field TuSimple lanes
    are straight. ASSUMPTION / guard: no value when the lowest labeled sample is more than max_extrap_px
    rows above row_y (a far extrapolation would invent ground truth).
    Output: {'left': x or nan, 'right': x or nan, 'extrapolated_left': bool, 'extrapolated_right': bool}."""
    from rsa import data
    ys = np.asarray(h_samples, np.float64)
    li, ri = data.ego_lanes(lanes_gt, h_samples, img_w)
    out = {}
    for side, idx in (('left', li), ('right', ri)):
        out[side], out[f'extrapolated_{side}'] = np.nan, False
        if idx is None:
            continue
        xs = np.asarray(lanes_gt[idx], np.float64)
        ok = np.isfinite(xs)
        if not ok.any():
            continue
        y_v, x_v = ys[ok], xs[ok]
        if np.any(y_v == row_y):
            out[side] = float(x_v[y_v == row_y][0])
            continue
        order = np.argsort(y_v)[::-1][:5]
        if row_y - y_v[order[0]] > max_extrap_px or order.size < 2 or np.ptp(y_v[order]) == 0:
            continue
        a, b = np.polyfit(y_v[order], x_v[order], 1)
        out[side] = float(a * row_y + b)
        out[f'extrapolated_{side}'] = bool(row_y > y_v[order[0]])
    return out


def px_to_m(offset_px, lane_width_px, lane_width_m=3.7):
    """Image px at the LDW row -> metres, with the constant scale lane_width_m / lane_width_px."""
    return np.asarray(offset_px, float) * (float(lane_width_m) / float(lane_width_px))


# ---------------------------------------------------------------- warning state

def warning_new() -> dict:
    """Empty hysteresis state."""
    return {'on': 0, 'above': 0, 'below': 0}


def warning_step(state, offset_m, threshold_m, k) -> dict:
    """One frame of the hysteresis rule (see module docstring). state['on'] is 0 (no warning),
    -1 (warning, vehicle LEFT of centre, drifting left) or +1 (drifting right)."""
    s = dict(state)
    if offset_m is None or not np.isfinite(offset_m):
        s['above'] = s['below'] = 0                 # no evidence: keep the state, restart both streaks
        return s
    if abs(offset_m) > threshold_m:
        s['above'], s['below'] = s['above'] + 1, 0
        if s['on'] != 0 or s['above'] >= int(k):
            s['on'] = int(np.sign(offset_m))
    else:
        s['below'], s['above'] = s['below'] + 1, 0
        if s['on'] != 0 and s['below'] >= int(k):
            s['on'] = 0
    return s


def warning_sequence(offsets_m, threshold_m, k) -> np.ndarray:
    """Warning state (-1 / 0 / +1) after each frame of a sequence of offsets (nan = no lanes)."""
    s, out = warning_new(), []
    for o in offsets_m:
        s = warning_step(s, o, threshold_m, k)
        out.append(s['on'])
    return np.asarray(out, np.int64)


def gt_warning(offset_gt_m, threshold_m) -> np.ndarray:
    """Ground-truth warning on a labeled frame: sign(o) if |o| > threshold else 0 (nan -> 0)."""
    o = np.asarray(offset_gt_m, float)
    w = np.where(np.abs(np.nan_to_num(o, nan=0.0)) > threshold_m, np.sign(np.nan_to_num(o)), 0)
    return w.astype(np.int64)


def warning_metrics(pred, gt) -> dict:
    """Decision metrics for sided warnings (-1 / 0 / +1). A true positive needs the same side.
    Returns n, accuracy, precision, recall, f1 of the 'warn' decision, n_gt_pos, n_pred_pos."""
    p, g = np.asarray(pred, int), np.asarray(gt, int)
    tp = int(((p == g) & (g != 0)).sum())
    fp = int(((p != 0) & (p != g)).sum())
    fn = int(((g != 0) & (p != g)).sum())
    prec = tp / (tp + fp) if tp + fp else float('nan')
    rec = tp / (tp + fn) if tp + fn else float('nan')
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')
    return {'n': int(len(p)), 'accuracy': float((p == g).mean()) if len(p) else float('nan'),
            'precision': prec, 'recall': rec, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn,
            'n_gt_pos': int((g != 0).sum()), 'n_pred_pos': int((p != 0).sum())}


def paired_f1_ci(pred_a, pred_b, gt, n_resamples=10000, seed=0, confidence=0.95) -> dict:
    """Percentile bootstrap over images of F1(b) - F1(a) (paired: the same resampled images for both).
    F1 is not a mean of per-image values, so evaluate.paired_bootstrap_ci (a mean of diffs) does not
    apply; resampling indices with numpy is the plain way. Resamples where F1 is undefined are dropped
    (counted). Returns {'mean' (point diff), 'low', 'high', 'n', 'n_undefined', 'method'}."""
    a, b, g = (np.asarray(v, int) for v in (pred_a, pred_b, gt))
    point = warning_metrics(b, g)['f1'] - warning_metrics(a, g)['f1']
    rng = np.random.default_rng(seed)
    n = len(g)
    diffs = []
    for _ in range(int(n_resamples)):
        i = rng.integers(0, n, n)
        d = warning_metrics(b[i], g[i])['f1'] - warning_metrics(a[i], g[i])['f1']
        if np.isfinite(d):
            diffs.append(d)
    alpha = (1 - confidence) / 2
    lo, hi = (np.quantile(diffs, [alpha, 1 - alpha]) if diffs else (np.nan, np.nan))
    return {'mean': float(point), 'low': float(lo), 'high': float(hi), 'n': int(n),
            'n_undefined': int(n_resamples - len(diffs)), 'method': 'percentile'}


def f1_ci(pred, gt, n_resamples=10000, seed=0, confidence=0.95) -> dict:
    """Percentile bootstrap CI of one arm's F1 (resampling images)."""
    p, g = np.asarray(pred, int), np.asarray(gt, int)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_resamples)):
        i = rng.integers(0, len(g), len(g))
        v = warning_metrics(p[i], g[i])['f1']
        if np.isfinite(v):
            vals.append(v)
    alpha = (1 - confidence) / 2
    lo, hi = (np.quantile(vals, [alpha, 1 - alpha]) if vals else (np.nan, np.nan))
    return {'f1': warning_metrics(p, g)['f1'], 'low': float(lo), 'high': float(hi)}


# ---------------------------------------------------------------- per-frame lanes over a clip

def clip_offsets(frames, cam, cfg, scorer) -> dict:
    """Run the cnn lane evidence once per frame and two lane arms on it.

    frames: list of BGR images (None = unreadable) in time order. Per frame: lanes.lane_evidence (hard
    CNN patch filter) -> fit_context -> lanes.sequence_step. sequence_step fits the frame twice from the
    same evidence: with the calibrated prior ('cal' = exactly the single-frame cnn fit, lanes.fit) and with
    the tracked prior (Kalman update). So the single-frame arm costs nothing extra.
    Returns {'single': {'left': [x per frame], 'right': [...]}, 'temporal': {...}} (IMAGE x at ldw.row_y),
    'x20_single' / 'x20_temporal' (x at cfg eval_rows on the last frame, for the E1 / E1b regression check),
    'ms' (per-frame ms) and 'tracker' counts."""
    from rsa import lanes
    wh = cam['topview_wh']
    h, w = int(wh[1]), int(wh[0])
    row = [float(cfg['ldw']['row_y'])]
    _, H_inv = lanes.road_homography(cam)
    track = lanes.track_new()
    out = {'single': {s: [] for s in SIDES}, 'temporal': {s: [] for s in SIDES}, 'ms': []}
    single_last, temporal_last = None, None
    for img in frames:
        t0 = time.perf_counter()
        if img is None:
            track, _ = lanes.track_step(track, {}, {}, cfg, h, w)
            single = {s: None for s in SIDES}
        else:
            ev = lanes.lane_evidence(img, cam, cfg, scorer)
            ctx = lanes.fit_context(ev['fit_mask'], cfg, ev['top_weights'])
            track, si = lanes.sequence_step(track, ctx, cfg)
            single = si['cal']
        tl = lanes.track_lanes(track, cfg, h)
        for name, ln in (('single', single), ('temporal', tl)):
            xr = lanes.to_image(ln, H_inv, wh, row)
            for s in SIDES:
                out[name][s].append(float(xr[s][0]))
        out['ms'].append((time.perf_counter() - t0) * 1000)
        single_last, temporal_last = single, tl
    out['x20_single'] = {s: v.tolist() for s, v in lanes.to_image(single_last or {}, H_inv, wh,
                                                                   cfg['eval_rows']).items()}
    out['x20_temporal'] = {s: v.tolist() for s, v in lanes.to_image(temporal_last or {}, H_inv, wh,
                                                                     cfg['eval_rows']).items()}
    out['tracker'] = {k: int(track[k]) for k in ('n_rejected', 'n_missing', 'n_reacquired', 'n_dropped')}
    return out


def offsets_cache(cfg, split, scorer=None, cam=None, limit=None) -> pd.DataFrame:
    """Per-clip lane x at the LDW row for every frame, both arms, cached in runs/<name>/cache/<split>.jsonl.

    Resumable: one JSON line per finished clip; clips already in the file are skipped, so an interrupted
    run continues where it stopped. Returns a DataFrame with one row per clip (image_id, single, temporal,
    x20_single, x20_temporal, ms, tracker)."""
    from rsa import data, lanes, models
    p = cfg['paths']
    out_dir = os.path.join(p['runs'], cfg['name'], 'cache')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{split}.jsonl')
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        done[r['image_id']] = r
                    except json.JSONDecodeError:   # a line cut by an interrupt: recompute that clip
                        pass
    ids = sorted(data.read_splits(p['splits'], 'tusimple')[split])
    if limit:
        ids = ids[:int(limit)]
    todo = [i for i in ids if i not in done]
    if todo:
        cam = cam or lanes.load_camera(cfg['camera'])
        if scorer is None:
            scorer = models.make_patch_scorer(p['lane_weights'], models.get_device(cfg.get('device', 'auto')))
        log.info('%s: %d clips cached, %d to run', split, len(ids) - len(todo), len(todo))
        with open(path, 'a') as f:
            for j, iid in enumerate(todo):
                frames = [cv2.imread(os.path.join(p['tusimple_root'], q), cv2.IMREAD_COLOR)
                          for q in data.clip_frame_paths(iid)]
                r = clip_offsets(frames, cam, cfg, scorer)
                r['image_id'] = iid
                f.write(json.dumps(r, allow_nan=True) + '\n')
                f.flush()
                done[iid] = r
                if j % 50 == 0:
                    log.info('%s clip %d / %d (%.0f ms/frame)', split, j, len(todo), np.mean(r['ms']))
    return pd.DataFrame([done[i] for i in ids])


# ---------------------------------------------------------------- E7 evaluation

def gt_table(cfg, split, cam) -> pd.DataFrame:
    """Ground-truth offsets on frame 20: image_id, gt_left, gt_right (px at ldw.row_y), extrapolated,
    gt_offset_px, gt_offset_m, gt_sides, gt_mae_e1 (eval-row gts kept for the regression check)."""
    from rsa import data
    p, lc = cfg['paths'], cfg['ldw']
    ids = set(data.read_splits(p['splits'], 'tusimple')[split])
    df = data.read_tusimple(p['tusimple_root'], p['tusimple_train_labels'] + p['tusimple_test_labels'])
    df = df[df['image_id'].isin(ids)].sort_values('image_id')
    img_w = int(cam.get('image_wh', (1280, 720))[0])
    W = calibrated_lane_width_px(cfg, cam)
    rows = []
    for r in df.itertuples():
        g = gt_bottom_x(r.lanes, r.h_samples, img_w, float(lc['row_y']), float(lc['gt_max_extrap_px']))
        # GT needs BOTH boundaries: a one-sided GT would mix the calibrated width into the ground truth.
        off = float(lc['camera_x']) - (g['left'] + g['right']) / 2.0
        rows.append({'image_id': r.image_id, 'gt_left': g['left'], 'gt_right': g['right'],
                     'gt_extrapolated': bool(g['extrapolated_left'] or g['extrapolated_right']),
                     'gt_width_px': g['right'] - g['left'], 'gt_offset_px': off,
                     'gt_offset_m': float(px_to_m(off, W, lc['lane_width_m'])),
                     'gt_eval': data.ego_ground_truth(r.lanes, r.h_samples, img_w, cfg['eval_rows'])})
    return pd.DataFrame(rows)


def arm_offsets(cache: pd.DataFrame, cfg, W) -> dict:
    """{arm: (n_clips, n_frames) offsets in m, plus 'sides'} from the cached lane x. Arms per module doc."""
    lc = cfg['ldw']
    out = {}
    for key in ('single', 'temporal'):
        offs, sides = [], []
        for d in cache[key]:
            o, s = zip(*[lateral_offset(xl, xr, float(lc['camera_x']), W) for xl, xr in zip(d['left'], d['right'])])
            offs.append(o)
            sides.append(s)
        out[key] = (px_to_m(np.asarray(offs, float), W, lc['lane_width_m']), np.asarray(sides))
    return out


def decisions(offs_m, threshold_m, k, hysteresis=True) -> np.ndarray:
    """Warning state at the LAST frame for each clip row of offs_m (n_clips, n_frames)."""
    if not hysteresis:
        return gt_warning(offs_m[:, -1], threshold_m)    # frame 20 alone, same rule as the GT
    return np.array([warning_sequence(o, threshold_m, k)[-1] for o in offs_m], np.int64)


ARMS = ('cnn', 'cnn_hyst', 'cnn_temporal')


def arm_decisions(offs, threshold_m, k_by_arm) -> dict:
    """Frame-20 warning per arm (see module doc)."""
    return {'cnn': decisions(offs['single'][0], threshold_m, 1, hysteresis=False),
            'cnn_hyst': decisions(offs['single'][0], threshold_m, k_by_arm['cnn_hyst']),
            'cnn_temporal': decisions(offs['temporal'][0], threshold_m, k_by_arm['cnn_temporal'])}


def tune_ldw(offs, gt_m, cfg) -> tuple[dict, pd.DataFrame]:
    """Validation rule for threshold_m and k (never run on test).

    The GT warning moves with the threshold, so maximising F1 over the threshold alone favours thresholds
    with very few positives (F1 of 1 on two easy cases); a low threshold makes "warning" the normal state
    (on val, 0.3 m flags 48% of frames, mostly the camera's lateral mounting bias), which is not a departure.
    Rule: among thresholds with at least ldw.tune.min_gt_pos val positives and at most a fraction
    ldw.tune.max_gt_frac of val frames positive, take the one with the best val F1 of the final arm (cnn_temporal,
    best k), then per hysteresis arm the k with the best val F1 at that threshold. Ties keep the smaller
    threshold / smaller k (grids are sorted). Returns (choice dict, full grid table)."""
    tc = cfg['ldw']['tune']
    rows = []
    for t in sorted(tc['threshold_m']):
        g = gt_warning(gt_m, t)
        for k in sorted(tc['k']):
            for arm, key in (('cnn_hyst', 'single'), ('cnn_temporal', 'temporal')):
                m = warning_metrics(decisions(offs[key][0], t, k), g)
                rows.append({'threshold_m': t, 'k': k, 'arm': arm, **m})
        m = warning_metrics(decisions(offs['single'][0], t, 1, hysteresis=False), g)
        rows.append({'threshold_m': t, 'k': 1, 'arm': 'cnn', **m})
    grid = pd.DataFrame(rows)
    max_frac = float(tc.get('max_gt_frac', 1.0))
    fin = grid[(grid['arm'] == 'cnn_temporal') & (grid['n_gt_pos'] >= int(tc['min_gt_pos']))
               & (grid['n_gt_pos'] <= max_frac * grid['n'])].copy()
    if fin.empty:
        raise ValueError('no threshold has enough val positives; lower ldw.tune.min_gt_pos')
    fin['f1'] = fin['f1'].fillna(-1.0)
    best_t = float(fin.sort_values(['f1', 'threshold_m', 'k'], ascending=[False, True, True]).iloc[0]['threshold_m'])
    ks = {}
    for arm in ('cnn_hyst', 'cnn_temporal'):
        sub = grid[(grid['arm'] == arm) & (grid['threshold_m'] == best_t)].copy()
        sub['f1'] = sub['f1'].fillna(-1.0)
        ks[arm] = int(sub.sort_values(['f1', 'k'], ascending=[False, True]).iloc[0]['k'])
    return {'threshold_m': best_t, 'k': ks}, grid


def _e1_mae(x20, gt_eval) -> tuple[float, bool]:
    from rsa import evaluate
    s = evaluate.lane_image_summary({k: np.asarray(v, float) for k, v in x20.items()}, gt_eval)
    return s['mae'], bool(s['valid'])


def e7_split_table(cache, gtt, cfg, W, threshold_m, k_by_arm) -> pd.DataFrame:
    """Per-image table on frame 20: GT, offsets and warnings of each arm, errors, crossing flag."""
    lc = cfg['ldw']
    df = gtt.merge(cache[['image_id', 'single', 'temporal', 'x20_single', 'x20_temporal']], on='image_id')
    offs = arm_offsets(df, cfg, W)
    dec = arm_decisions(offs, threshold_m, k_by_arm)
    df['gt_warning'] = gt_warning(df['gt_offset_m'].to_numpy(float), threshold_m)
    df['crossing'] = np.abs(df['gt_offset_m']) >= float(lc['crossing_frac']) * float(lc['lane_width_m'])
    for arm, key in (('cnn', 'single'), ('cnn_hyst', 'single'), ('cnn_temporal', 'temporal')):
        o_m, sides = offs[key]
        df[f'offset_m_{arm}'] = o_m[:, -1]
        df[f'offset_px_{arm}'] = o_m[:, -1] * W / float(lc['lane_width_m'])
        df[f'sides_{arm}'] = sides[:, -1]
        df[f'abs_err_m_{arm}'] = np.abs(df[f'offset_m_{arm}'] - df['gt_offset_m'])
        df[f'abs_err_px_{arm}'] = np.abs(df[f'offset_px_{arm}'] - df['gt_offset_px'])
        df[f'warning_{arm}'] = dec[arm]
        df[f'correct_{arm}'] = df[f'warning_{arm}'] == df['gt_warning']
    for key in ('single', 'temporal'):
        res = [_e1_mae(x, g) for x, g in zip(df[f'x20_{key}'], df['gt_eval'])]
        df[f'e1_mae_{key}'] = [r[0] for r in res]
        df[f'e1_valid_{key}'] = [r[1] for r in res]
    return df.drop(columns=['single', 'temporal', 'x20_single', 'x20_temporal', 'gt_eval'])


def e7_summary(df, cfg, subset_name) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Arm summary and paired CIs (cnn_temporal - cnn, cnn_hyst - cnn, cnn_temporal - cnn_hyst) on df."""
    from rsa import evaluate
    bs = cfg['bootstrap']
    has = np.isfinite(df['gt_offset_m'])
    d = df[has]
    rows = []
    for arm in ARMS:
        e_m, e_px = d[f'abs_err_m_{arm}'], d[f'abs_err_px_{arm}']
        wm = warning_metrics(d[f'warning_{arm}'], d['gt_warning'])
        ci = f1_ci(d[f'warning_{arm}'], d['gt_warning'], bs['n_resamples'], cfg.get('seed', 0), bs['confidence'])
        rows.append({'subset': subset_name, 'arm': arm, 'n_gt': int(len(d)),
                     'coverage': float(np.isfinite(e_m).mean()) if len(d) else np.nan,
                     'mae_m': float(e_m.mean()), 'median_m': float(e_m.median()), 'mae_px': float(e_px.mean()),
                     'p90_m': float(np.nanpercentile(e_m, 90)) if np.isfinite(e_m).any() else np.nan,
                     'accuracy': wm['accuracy'], 'precision': wm['precision'], 'recall': wm['recall'],
                     'f1': wm['f1'], 'f1_low': ci['low'], 'f1_high': ci['high'],
                     'n_gt_pos': wm['n_gt_pos'], 'n_pred_pos': wm['n_pred_pos']})
    summ = pd.DataFrame(rows)
    pairs = [('cnn', 'cnn_temporal'), ('cnn', 'cnn_hyst'), ('cnn_hyst', 'cnn_temporal')]
    crows = []
    for a, b in pairs:
        both = np.isfinite(d[f'abs_err_m_{a}']) & np.isfinite(d[f'abs_err_m_{b}'])
        for q, col in (('abs_err_m', 'abs_err_m'), ('abs_err_px', 'abs_err_px')):
            r = evaluate.paired_bootstrap_ci((d[f'{col}_{b}'] - d[f'{col}_{a}'])[both], bs['n_resamples'],
                                             cfg.get('seed', 0), bs['confidence'])
            crows.append({'subset': subset_name, 'pair (b - a)': f'{b} - {a}', 'quantity': q,
                          'mean': r['mean'], 'low': r['low'], 'high': r['high'], 'n': r['n'], 'method': r['method']})
        r = evaluate.paired_bootstrap_ci(d[f'correct_{b}'].astype(float) - d[f'correct_{a}'].astype(float),
                                         bs['n_resamples'], cfg.get('seed', 0), bs['confidence'])
        mc = evaluate.mcnemar_exact(d[f'correct_{a}'], d[f'correct_{b}'])
        crows.append({'subset': subset_name, 'pair (b - a)': f'{b} - {a}', 'quantity': 'accuracy',
                      'mean': r['mean'], 'low': r['low'], 'high': r['high'], 'n': r['n'],
                      'method': f"{r['method']}; McNemar p={mc['p_value']:.3g}"})
        r = paired_f1_ci(d[f'warning_{a}'], d[f'warning_{b}'], d['gt_warning'], bs['n_resamples'],
                         cfg.get('seed', 0), bs['confidence'])
        crows.append({'subset': subset_name, 'pair (b - a)': f'{b} - {a}', 'quantity': 'f1',
                      'mean': r['mean'], 'low': r['low'], 'high': r['high'], 'n': r['n'],
                      'method': f"percentile ({r['n_undefined']} undefined resamples)"})
    return summ, pd.DataFrame(crows)


def lane_tuned_status(cfg) -> str:
    """The E7 lane settings must be the E1b val-tuned ones (runs/E1b/tuned.yaml)."""
    path = os.path.join(cfg['paths']['runs'], 'E1b', 'tuned.yaml')
    if not os.path.exists(path):
        return f'not checked ({path} missing)'
    with open(path) as f:
        tuned = yaml.safe_load(f)['values']
    from rsa.pipeline import cfg_get
    diff = {k: (cfg_get(cfg, k), v) for k, v in tuned.items() if cfg_get(cfg, k) != v}
    return 'lane settings = runs/E1b/tuned.yaml' if not diff else f'UNTUNED lane settings: {diff}'


def run_e7(cfg: dict, limit: int | None = None) -> dict:
    """E7 end to end: lane x per frame for val and test (cached, resumable), val tuning of threshold_m and
    k, test evaluation with paired bootstrap CIs. Writes runs/<name>/{metrics.md, metrics.json,
    per_image.csv, per_image_val.csv, tune_grid.csv, tuned.yaml}. limit: first N clips per split (smoke)."""
    from rsa import evaluate, lanes, models
    p, lc, bs = cfg['paths'], cfg['ldw'], cfg['bootstrap']
    out_dir = os.path.join(p['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    cam = lanes.load_camera(cfg['camera'])
    W = calibrated_lane_width_px(cfg, cam)
    scorer = models.make_patch_scorer(p['lane_weights'], models.get_device(cfg.get('device', 'auto')))
    t0 = time.perf_counter()
    caches = {s: offsets_cache(cfg, s, scorer, cam, limit) for s in ('val', 'test')}
    wall = time.perf_counter() - t0

    # ---- validation: tune threshold_m and k
    gv = gt_table(cfg, 'val', cam)
    gv = gv[gv['image_id'].isin(caches['val']['image_id'])]
    vmerged = gv.merge(caches['val'], on='image_id')
    vmask = np.isfinite(vmerged['gt_offset_m'].to_numpy(float))
    voffs = arm_offsets(vmerged[vmask], cfg, W)
    choice, grid = tune_ldw(voffs, vmerged['gt_offset_m'].to_numpy(float)[vmask], cfg)
    grid.to_csv(os.path.join(out_dir, 'tune_grid.csv'), index=False)
    with open(os.path.join(out_dir, 'tuned.yaml'), 'w') as f:
        yaml.safe_dump({'values': {'ldw.threshold_m': choice['threshold_m'], 'ldw.k_hyst': choice['k']['cnn_hyst'],
                                   'ldw.k_temporal': choice['k']['cnn_temporal']},
                        'rule': tune_ldw.__doc__.split('Rule: ')[1].split(' Returns')[0].replace('\n', ' '),
                        'split': 'tusimple val', 'n_images_with_gt': int(vmask.sum())}, f, sort_keys=False)
    cfg_vals = (lc.get('threshold_m'), lc.get('k_hyst'), lc.get('k_temporal'))
    tuned_vals = (choice['threshold_m'], choice['k']['cnn_hyst'], choice['k']['cnn_temporal'])
    if all(v is None for v in cfg_vals):
        used, ldw_status = tuned_vals, 'tuned on val in this run (config values null)'
    else:
        used = cfg_vals
        ldw_status = ('config = val-tuned values' if tuple(cfg_vals) == tuned_vals
                      else f'UNTUNED: config {cfg_vals} differs from val choice {tuned_vals}')
    thr, k_by_arm = float(used[0]), {'cnn_hyst': int(used[1]), 'cnn_temporal': int(used[2])}

    tabs, summs, cis = {}, [], []
    for split in ('val', 'test'):
        gtt = gt_table(cfg, split, cam)
        gtt = gtt[gtt['image_id'].isin(caches[split]['image_id'])]
        tabs[split] = e7_split_table(caches[split], gtt, cfg, W, thr, k_by_arm)
    for split, d in tabs.items():
        for name, sub in ((f'{split}: all', d), (f'{split}: no crossing', d[~d['crossing']]),
                          (f'{split}: GT not extrapolated', d[~d['gt_extrapolated']])):
            if split == 'val' and name != 'val: all':
                continue
            s, c = e7_summary(sub, cfg, name)
            summs.append(s)
            if split == 'test':
                cis.append(c)
    summ, ci = pd.concat(summs, ignore_index=True), pd.concat(cis, ignore_index=True)
    tabs['test'].to_csv(os.path.join(out_dir, 'per_image.csv'), index=False)
    tabs['val'].to_csv(os.path.join(out_dir, 'per_image_val.csv'), index=False)

    # Regression check: frame-20 eval-row MAE of the single / temporal arms vs runs/E1b/per_image.csv.
    repro = {}
    e1b = os.path.join(p['runs'], 'E1b', 'per_image.csv')
    if os.path.exists(e1b):
        old = pd.read_csv(e1b)
        m = tabs['test'][['image_id', 'e1_mae_single', 'e1_mae_temporal']].merge(old, on='image_id')
        for mine, theirs in (('e1_mae_single', 'mae_cnn'), ('e1_mae_temporal', 'mae_cnn_temporal')):
            a_, b_ = m[mine].to_numpy(float), m[theirs].to_numpy(float)
            same = np.isclose(a_, b_, atol=1e-6) | (np.isnan(a_) & np.isnan(b_))
            repro[theirs] = {'n': int(len(m)), 'n_mismatch': int((~same).sum())}

    t = tabs['test']
    gt_desc = pd.DataFrame([{
        'split': s, 'n_frames': int(len(d)), 'n_with_gt_offset': int(np.isfinite(d['gt_offset_m']).sum()),
        'gt_extrapolated': int(d['gt_extrapolated'].sum()),
        'median_gt_offset_m': float(np.nanmedian(d['gt_offset_m'])),
        'p95_abs_gt_offset_m': float(np.nanpercentile(np.abs(d['gt_offset_m']), 95)),
        'max_abs_gt_offset_m': float(np.nanmax(np.abs(d['gt_offset_m']))),
        'n_crossing': int(d['crossing'].sum()), 'n_gt_warning': int((d['gt_warning'] != 0).sum())}
        for s, d in tabs.items()])
    big = t[np.isfinite(t['gt_offset_m'])].assign(a=lambda x: np.abs(x['gt_offset_m'])).nlargest(10, 'a')
    big = big[['image_id', 'gt_offset_m', 'gt_width_px', 'gt_extrapolated', 'offset_m_cnn', 'offset_m_cnn_temporal',
               'warning_cnn_temporal', 'gt_warning']]
    ms = np.concatenate([np.asarray(v, float) for v in caches['test']['ms']])
    run_tab = pd.DataFrame([{'what': 'lane evidence + both fits + offsets, per frame (test)', 'n_frames': int(ms.size),
                             'mean_ms': float(ms.mean()), 'median_ms': float(np.median(ms)),
                             'p90_ms': float(np.percentile(ms, 90))}])
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'ldw': lc,
               'lane_width_px_at_row': W, 'm_per_px': float(lc['lane_width_m']) / W,
               'lane_tuning': lane_tuned_status(cfg), 'ldw_tuning': ldw_status, 'val_choice': choice,
               'used': {'threshold_m': thr, 'k': k_by_arm}, 'summary': summ.to_dict('records'),
               'paired': ci.to_dict('records'), 'gt': gt_desc.to_dict('records'), 'reproduces_E1b': repro,
               'largest_gt_offsets': big.to_dict('records'), 'runtime': run_tab.to_dict('records'),
               'wall_s_lane_pass_this_run': wall}
    sections = [
        ('Setup', f"Offset at image row y={lc['row_y']} (bottom row of the top view), camera column "
                  f"{lc['camera_x']} (ASSUMPTION: camera on the vehicle centre line). Metres: lane width "
                  f"{lc['lane_width_m']} m (ASSUMPTION) / calibrated ego-lane width {W:.1f} px at that row = "
                  f"{float(lc['lane_width_m']) / W * 1000:.2f} mm per px (constant). "
                  f"Lane settings: {metrics['lane_tuning']}. LDW settings: {ldw_status}. Used: threshold "
                  f"{thr} m, k {k_by_arm}. Crossing = |GT offset| >= {lc['crossing_frac']} x lane width."),
        ('Ground-truth offsets (frame 20)', gt_desc),
        ('Summary per arm (MAE over images with GT offset and a predicted offset; coverage = fraction with a '
         'predicted offset; warning F1 with 95% percentile bootstrap CI; a missing offset = no warning)', summ),
        ('Paired differences on test, b - a (95% bootstrap CI; negative error = b better; accuracy / F1 '
         'positive = b better)', ci),
        ('Reproduces runs/E1b frame-20 MAE (cnn, cnn_temporal)', json.dumps(repro) if repro else 'not checked'),
        ('Ten largest |GT offset| on test', big),
        ('Runtime (M3)', run_tab)]
    evaluate.write_metrics(out_dir, metrics, sections)
    return metrics
