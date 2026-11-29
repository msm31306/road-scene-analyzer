"""E11: held-out lane test on our own phone videos (Egyptian roads), with our own manual labels.

Nothing is trained or tuned on this data: every lane value comes from configs/E1b.yaml (tuned on the
TuSimple validation split). The own frames are a pure test set, grouped by capture session (one drive),
so related frames never sit in different splits.

Pipeline (commands in annotations/own_lanes/README.md):
  tools/own_data.py extract   video -> data/own/<session>/<frame>.jpg (1280x720) + data/own/manifest.csv
  tools/own_data.py select    fixed rule -> annotations/own_lanes/selection.json (+ context frames for temporal arms)
  tools/own_data.py camera    per session -> configs/camera_own_<session>.yaml (manual clicks or auto vanishing point)
  tools/label_lanes.py        clicks -> annotations/own_lanes/<session>.json
  python main.py exp configs/E11.yaml   -> runs/E11/

Coordinate frames: every x in a label file is IMAGE px of the normalized 1280x720 frame, at the image rows
cfg['eval_rows'] (the 8 E1 rows). A label record per frame stores {'left': [x | null] * 8, 'right': ...}:
the same per-row ego ground truth that rsa.data.ego_ground_truth builds from TuSimple, with null = not
visible (nan after loading), so rsa.evaluate scores both data sets with the same code.

Label file schema (annotations/own_lanes/<session>.json, written by tools/label_lanes.py):
  {'session', 'eval_rows', 'image_wh', 'convention', 'annotator', 'tool', 'created',
   'frames': {frame: {'left': [...], 'right': [...], 'n_set': int, 'tag': str | None, 'done': bool, 'updated'}}}
  n_set counts the decided slots in click order (left boundary bottom to top, then right): it tells an
  undecided slot from a slot marked not visible (both are null). Only frames with done = true are scored.
"""
from __future__ import annotations

import datetime
import json
import logging
import math
import os
import re
import time

import cv2
import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

SIDES = ('left', 'right')
TAGS = ('easy', 'shadow', 'night', 'faded', 'occluded', 'curve')
SESSION_RE = re.compile(r'^[A-Za-z0-9_-]+$')
PENDING = 'pending: no labels yet'
CONVENTION = 'lane line centre (TuSimple): x of the middle of the painted line, through dash gaps'


# ---------------------------------------------------------------- paths

def check_session(name: str) -> str:
    """Session names become folder and file names, so only letters, digits, _ and - are allowed."""
    if not SESSION_RE.match(name or ''):
        raise ValueError(f'session name {name!r}: use letters, digits, _ or - only')
    return name


def image_id(session: str, frame: str) -> str:
    return f'{session}/{frame}'


def frame_path(root: str, session: str, frame: str) -> str:
    return os.path.join(root, session, f'{frame}.jpg')


def context_dir(root: str, session: str, frame: str) -> str:
    """Folder with the frames just BEFORE a selected frame (01.jpg earliest), for the temporal arms."""
    return os.path.join(root, session, 'context', frame)


def context_paths(root: str, session: str, frame: str) -> list[str]:
    d = context_dir(root, session, frame)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.jpg'))


def camera_path(oc: dict, session: str) -> str:
    return oc['camera_pattern'].format(session=session)


def label_path(labels_dir: str, session: str) -> str:
    return os.path.join(labels_dir, f'{session}.json')


def save_json(obj, path: str) -> None:
    """Atomic write (tmp file + rename), so a crash while labeling never leaves half a file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- frame choice rules

def keep_by_difference(thumbs: list[np.ndarray], thresh: float) -> list[bool]:
    """Near-duplicate rule for extraction: keep a candidate frame only if its mean absolute difference to
    the LAST KEPT frame (gray 64x36 thumbnails, 0..255) is >= thresh. The first frame is always kept.
    Why: when the car waits at a light every 2 s sample is the same picture; labeling it twice adds no
    information and would weigh that scene twice."""
    keep, last = [], None
    for t in thumbs:
        ok = last is None or frame_difference(t, last) >= thresh
        keep.append(ok)
        if ok:
            last = t
    return keep


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute gray difference of two thumbnails (0..255)."""
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def thumbnail(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA)


def selection_rule_text(per_session: int, min_total: int) -> str:
    return (f'per session n = max({per_session}, ceil({min_total} / number of sessions)) frames at indices '
            f'round(linspace(0, N - 1, n)) of its N extracted frames in time order (all N if N <= n); '
            f'fixed before labeling, no frame chosen by eye')


def select_frames(manifest: pd.DataFrame, per_session: int, min_total: int) -> pd.DataFrame:
    """The frames to label, by the fixed rule of selection_rule_text (evenly spaced in time per session).

    manifest: columns session, frame, time_s (one row per extracted frame). Returns the chosen rows,
    sessions in sorted order, frames in time order. Deterministic: no randomness, no look at the images."""
    sessions = sorted(manifest['session'].unique())
    if not sessions:
        return manifest.iloc[0:0].copy()
    n = max(int(per_session), math.ceil(int(min_total) / len(sessions)))
    out = []
    for s in sessions:
        d = manifest[manifest['session'] == s].sort_values(['time_s', 'frame']).reset_index(drop=True)
        if len(d) <= n:
            idx = np.arange(len(d))
        else:
            idx = np.unique(np.round(np.linspace(0, len(d) - 1, n)).astype(int))
        out.append(d.iloc[idx])
    return pd.concat(out).reset_index(drop=True)


def read_selection(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- label files

def new_label_file(session: str, eval_rows, image_wh=(1280, 720), annotator: str = '') -> dict:
    return {'session': check_session(session), 'eval_rows': [int(y) for y in eval_rows],
            'image_wh': [int(v) for v in image_wh], 'convention': CONVENTION, 'annotator': annotator,
            'tool': 'tools/label_lanes.py', 'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'frames': {}}


def new_frame_record(n_rows: int) -> dict:
    return {'left': [None] * n_rows, 'right': [None] * n_rows, 'n_set': 0, 'tag': None, 'done': False,
            'updated': None}


def record_to_gt(rec: dict, n_rows: int) -> dict:
    """{'left': (n_rows,) float, 'right': ...} IMAGE x at the eval rows, nan = not visible. Same format as
    rsa.data.ego_ground_truth, so rsa.evaluate.lane_eval_table takes it unchanged."""
    out = {}
    for s in SIDES:
        v = rec.get(s) or [None] * n_rows
        if len(v) != n_rows:
            raise ValueError(f'{s}: {len(v)} rows, expected {n_rows}')
        out[s] = np.array([np.nan if x is None else float(x) for x in v], dtype=float)
    return out


def load_label_file(path: str, eval_rows) -> dict:
    with open(path) as f:
        d = json.load(f)
    if [int(y) for y in d.get('eval_rows', [])] != [int(y) for y in eval_rows]:
        raise ValueError(f'{path}: eval_rows {d.get("eval_rows")} differ from the config {list(eval_rows)}')
    return d


def load_labels(labels_dir: str, eval_rows, selection: dict | None = None) -> dict:
    """All done frames of all session files in labels_dir.

    If a selection is given, only selected frames are scored (labels of other frames are counted, not used),
    so the test set is exactly the rule-chosen one. Returns {'gts': {image_id: gt}, 'tags': {image_id: tag},
    'session_of': {image_id: session}, 'frame_of': {image_id: frame}, 'counts': {...}}."""
    n = len(eval_rows)
    chosen = None
    if selection is not None:
        chosen = {image_id(r['session'], r['frame']) for r in selection.get('frames', [])}
    gts, tags, session_of, frame_of = {}, {}, {}, {}
    counts = {'files': 0, 'frames_in_files': 0, 'done': 0, 'not_done': 0, 'done_not_selected': 0}
    if not os.path.isdir(labels_dir):
        return {'gts': gts, 'tags': tags, 'session_of': session_of, 'frame_of': frame_of, 'counts': counts}
    for fn in sorted(os.listdir(labels_dir)):
        if not fn.endswith('.json') or fn == 'selection.json':
            continue
        d = load_label_file(os.path.join(labels_dir, fn), eval_rows)
        counts['files'] += 1
        s = d['session']
        for frame, rec in sorted(d.get('frames', {}).items()):
            counts['frames_in_files'] += 1
            if not rec.get('done'):
                counts['not_done'] += 1
                continue
            iid = image_id(s, frame)
            if chosen is not None and iid not in chosen:
                counts['done_not_selected'] += 1
                continue
            counts['done'] += 1
            gts[iid] = record_to_gt(rec, n)
            tags[iid] = rec.get('tag') or 'untagged'
            session_of[iid], frame_of[iid] = s, frame
    return {'gts': gts, 'tags': tags, 'session_of': session_of, 'frame_of': frame_of, 'counts': counts}


# ---------------------------------------------------------------- cameras

def _x_on_line(p, q, y):
    (x0, y0), (x1, y1) = p, q
    return x0 + (x1 - x0) * (y - y0) / (y1 - y0)


# Top and bottom rows of every own camera trapezoid: the rows of configs/camera_tusimple.yaml. Why fixed:
# the top view must cover the top eval row (430) or that row can never be predicted, and with the same rows
# the top view spans the same image band as on TuSimple, so the tuned fit values keep their meaning.
CAMERA_ROWS = (420.0, 710.0)


def camera_from_lane_clicks(pts, widen: float = 0.4, topview_wh=(640, 720), image_wh=(1280, 720),
                            rows=CAMERA_ROWS) -> dict:
    """Road camera from 4 clicks ON the ego lane lines (TL = left line far, TR = right line far, BR = right
    line near, BL = left line near), built with the same rule as configs/camera_tusimple.yaml.

    Rule: the left and right lines are the lines through the two clicks of each side, evaluated at the
    fixed rows CAMERA_ROWS (420 and 710, as TuSimple; the clicks themselves may be at any height); at each
    row the trapezoid is widened by `widen` (0.4) lane widths on both sides. Widening by a fraction of the
    local lane width keeps the sides on lines through the vanishing point. Result: the ego lines land at
    0.4/1.8 and 1.4/1.8 of the top-view width (142.2 and 497.8 px for 640), i.e. where the calibrated prior
    lane.fit.expected_x expects them, so the E1b prior stays valid for this camera.
    Fed the TuSimple train medians (461, 420), (863, 420), (1180, 710), (173.5, 710) it reproduces
    configs/camera_tusimple.yaml. Raises ValueError on clicks that cannot describe a lane (for example a
    horizon below row 420: then the lines cross inside the band)."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    tl, tr, br, bl = p
    if abs(bl[1] - tl[1]) < 20 or abs(br[1] - tr[1]) < 20:
        raise ValueError('far and near clicks of a side must be at least 20 rows apart')
    y_top, y_bot = float(rows[0]), float(rows[1])
    xs = {}
    for y in (y_top, y_bot):
        xl, xr = _x_on_line(tl, bl, y), _x_on_line(tr, br, y)
        if not xr - xl > 1:
            raise ValueError(f'at row {y:.0f} the left line (x={xl:.0f}) is not left of the right line (x={xr:.0f}); '
                             'click order is TL, TR, BR, BL, and the horizon must be above row 420')
        xs[y] = (xl, xr)
    (lt, rt), (lb, rb) = xs[y_top], xs[y_bot]
    if not (rb - lb) > (rt - lt):
        raise ValueError('the lane must be wider at the near row than at the far row')
    wt, wb = rt - lt, rb - lb
    src = np.array([[lt - widen * wt, y_top], [rt + widen * wt, y_top],
                    [rb + widen * wb, y_bot], [lb - widen * wb, y_bot]], dtype=np.float64)
    tw, th = int(topview_wh[0]), int(topview_wh[1])
    return {'src': src.astype(np.float32), 'dst': np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32),
            'topview_wh': (tw, th), 'image_wh': [int(image_wh[0]), int(image_wh[1])]}


def camera_from_vp(vp, base_cam: dict, topview_wh=(640, 720), rows=CAMERA_ROWS) -> dict:
    """The GUI's automatic camera: the base (TuSimple) trapezoid moved to vanishing point vp with
    rsa.gui_helpers.params_for_new_vp, then its top and bottom rows put back on CAMERA_ROWS (the GUI would
    move the top row with the horizon, which can leave eval row 430 outside the top view).
    ASSUMPTION: same mounting height and lateral position as the TuSimple camera (only the horizon and the
    heading change). Raises ValueError if the horizon is not above the top row."""
    from rsa import gui_helpers as gh
    if not float(vp[1]) < rows[0] - gh.MIN_GAP_PX:
        raise ValueError(f'vanishing point y={vp[1]:.0f} is not above row {rows[0]:.0f}')
    p = gh.params_for_new_vp(gh.params_from_camera(base_cam), vp)
    p.update(top_y=float(rows[0]), bottom_y=float(rows[1]))
    return gh.camera_from_params(gh.sanitize_params(p), gh.PIPELINE_WH, topview_wh)


def write_camera(path: str, cam: dict, obtained_by: str, extra: dict | None = None, note: str = '') -> None:
    """Camera yaml in the camera_tusimple.yaml format plus provenance keys (obtained_by, ...). rsa.lanes
    .load_camera keeps unknown keys, so the file works as cfg['camera'] anywhere."""
    body = {'src': [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(cam['src']).reshape(4, 2)],
            'dst': [[int(round(float(x))), int(round(float(y)))] for x, y in np.asarray(cam['dst']).reshape(4, 2)],
            'topview_wh': [int(v) for v in cam['topview_wh']],
            'image_wh': [int(v) for v in cam.get('image_wh', (1280, 720))],
            'obtained_by': obtained_by}
    body.update(extra or {})
    head = ('# Road-plane homography for one own capture session (E11), written by tools/own_data.py camera.\n'
            '# Points are in the normalized 1280x720 frame. Order: TL, TR, BR, BL (image px).\n'
            f'# obtained_by: {obtained_by} (manual_clicks = 4 points clicked by a team member, REPORT THIS;\n'
            '#   auto_vp = vanishing point estimate (rsa.gui_helpers); tusimple_copy = no estimate, TuSimple camera)\n')
    head += ''.join(f'# {line}\n' for line in note.splitlines() if line)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    with open(path, 'w') as f:
        f.write(head + yaml.safe_dump(body, default_flow_style=None, sort_keys=False))


# ---------------------------------------------------------------- lane arms on one labeled frame

def arm_cfg(cfg: dict, arm: dict) -> dict:
    """Config of one arm: only lane.patch_filter, lane.patch_filter_mode and lane.fit.model change (as E1b)."""
    from rsa.pipeline import cfg_set
    if arm.get('patch_filter') and arm.get('patch_filter_mode', 'hard') != 'hard':
        raise ValueError(f"E11 arm {arm['name']}: only the hard patch filter is supported")
    c = cfg_set(cfg, 'lane.patch_filter', bool(arm['patch_filter']))
    c = cfg_set(c, 'lane.patch_filter_mode', 'hard')
    return cfg_set(c, 'lane.fit.model', arm.get('model', 'line'))


def frame_predictions(paths: list[str], cam: dict, arms: list[dict], cfg: dict, scorer) -> dict:
    """Run lane arms on one labeled frame (paths[-1]) and its context frames (paths[:-1], time order).

    arms: [{'name', 'cfg' (arm_cfg), 'cnn' (bool), 'temporal' (bool)}]. Per frame the candidates, warp and CNN
    filter are computed once and shared (as main.clip_pass). Single-frame arms see only the labeled frame
    and equal lanes.run_lanes. Temporal arms run lanes.sequence_step over all paths and report the track at
    the labeled frame. An unreadable context frame is a predict-only step; an unreadable labeled frame
    gives no prediction (counted invalid by the gt-driven table).
    Returns {arm name: x_at_rows dict} for the arms that produced a prediction."""
    from rsa import lanes
    from rsa.pipeline import cfg_set
    H_road, H_inv = lanes.road_homography(cam)
    wh, rows_y = cam['topview_wh'], cfg['eval_rows']
    h, w = int(wh[1]), int(wh[0])
    need_cnn = any(a['cnn'] for a in arms)
    cfg_cnn = cfg_set(cfg, 'lane.patch_filter', True)
    temporal = [a for a in arms if a['temporal']]
    tracks = {a['name']: lanes.track_new() for a in temporal}
    preds = {}
    for k, p in enumerate(paths):
        last = k == len(paths) - 1
        if not last and not temporal:
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            log.warning('unreadable frame %s', p)
            if not last:
                for a in temporal:
                    tracks[a['name']], _ = lanes.track_step(tracks[a['name']], {}, {}, a['cfg'], h, w)
            continue
        if img.shape[1::-1] != (1280, 720):
            from rsa import video
            img = video.to_pipeline_frame(img)
        mask = lanes.candidates(img, cam, cfg)
        top_img, top_mask = lanes.to_topview(img, mask, H_road, wh)
        masks = {False: top_mask}
        if need_cnn:
            masks[True], _ = lanes.patch_filter(top_img, top_mask, scorer, cfg_cnn)
        ctx = {key: lanes.fit_context(m, cfg) for key, m in masks.items()}
        caches = {key: {} for key in masks}
        for a in arms:
            n, c, e = a['name'], a['cfg'], a['cnn']
            if a['temporal']:
                tracks[n], _ = lanes.sequence_step(tracks[n], ctx[e], c, caches[e])
                if last:
                    preds[n] = lanes.to_image(lanes.track_lanes(tracks[n], c, h), H_inv, wh, rows_y)
            elif last:
                ln, _, _ = lanes.fit_frame(ctx[e], c, None, caches[e])
                preds[n] = lanes.to_image(ln, H_inv, wh, rows_y)
    return preds


# ---------------------------------------------------------------- E11 runner

def _pairs(cfg: dict, base_names: list[str], cams: list[str]) -> list[tuple[str, str]]:
    """(a, b) reported as b - a. Within each camera: the own.pairs list (CNN vs classical, temporal vs
    single frame). Across cameras: arm@tusimple -> arm@own for every arm (the camera mismatch effect:
    negative MAE = the session's own camera is better)."""
    oc = cfg['own']
    pairs = []
    for c in cams:
        for a, b in oc['pairs']:
            if a in base_names and b in base_names:
                pairs.append((f'{a}@{c}', f'{b}@{c}'))
    if 'own' in cams and 'tusimple' in cams:
        pairs += [(f'{n}@tusimple', f'{n}@own') for n in base_names]
    return pairs


def _summary_row(table: pd.DataFrame) -> dict:
    from rsa import evaluate
    s = evaluate.lane_summary(table)
    return {k: s[k] for k in ('n_with_gt', 'n_valid', 'valid_fraction', 'mae_valid', 'median_mae_valid',
                              'mae_penalized')}


def _restrict(table: pd.DataFrame, ids) -> pd.DataFrame:
    return table[table['image_id'].isin(ids)].reset_index(drop=True)


def _group_tables(tables, pairs, groups: dict, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per group (session or tag): one summary row per arm, and the paired MAE diff (bootstrap CI) per pair.
    groups: {group label: set of image_ids}."""
    from rsa import evaluate
    bs = cfg['bootstrap']
    summ, paired = [], []
    for g, ids in groups.items():
        for n, t in tables.items():
            sub = _restrict(t, ids)
            if len(sub):
                summ.append({'group': g, 'arm': n, **_summary_row(sub)})
        for a, b in pairs:
            common = set(tables[a]['image_id']) & set(tables[b]['image_id']) & set(ids)
            if not common:
                continue
            pr = evaluate.lane_paired_comparison(_restrict(tables[a], common), _restrict(tables[b], common),
                                                 n_resamples=bs['n_resamples'], seed=cfg.get('seed', 0),
                                                 confidence=bs['confidence'])
            paired.append({'group': g, 'pair (b - a)': f'{b} - {a}', 'n_both_valid': pr['counts']['n_both_valid'],
                           'mae_diff': pr['mae_diff']['mean'], 'low': pr['mae_diff']['low'],
                           'high': pr['mae_diff']['high'], 'method': pr['mae_diff']['method'],
                           'valid_diff': pr['valid_diff']['mean'], 'valid_low': pr['valid_diff']['low'],
                           'valid_high': pr['valid_diff']['high']})
    return pd.DataFrame(summ), pd.DataFrame(paired)


def tuning_provenance(cfg: dict) -> str:
    """E11 tunes nothing; check that the lane values equal the ones tuned on TuSimple val (own.tuned_from)."""
    from rsa.pipeline import cfg_get
    path = cfg['own'].get('tuned_from')
    if not path or not os.path.exists(path):
        return f'values copied from configs/E1b.yaml; {path} not found, so not checked'
    with open(path) as f:
        tuned = (yaml.safe_load(f) or {}).get('values', {})
    diff = {k: (cfg_get(cfg, k), v) for k, v in tuned.items() if cfg_get(cfg, k) != v}
    if diff:
        log.warning('E11 lane values differ from %s: %s', path, diff)
        return f'WARNING: values differ from {path} (config, tuned): {diff}'
    return f'same values as {path} (tuned on TuSimple val); nothing tuned on own data'


def _draw_example(img, gt, preds: dict, rows, title: str) -> np.ndarray:
    """Labeled frame with guide rows, GT (white rings) and the predictions of a few arms (colored dots)."""
    out = img.copy()
    colors = [(0, 0, 255), (0, 220, 0), (0, 220, 255), (255, 0, 255)]
    for y in rows:
        cv2.line(out, (0, int(y)), (out.shape[1] - 1, int(y)), (120, 120, 120), 1)
    for s in SIDES:
        for x, y in zip(gt[s], rows):
            if np.isfinite(x):
                cv2.circle(out, (int(round(x)), int(y)), 9, (255, 255, 255), 2)
    for (name, pr), col in zip(preds.items(), colors):
        for s in SIDES:
            v = (pr or {}).get(s)
            if v is None:
                continue
            for x, y in zip(np.asarray(v, float), rows):
                if np.isfinite(x):
                    cv2.circle(out, (int(round(x)), int(y)), 4, col, -1)
    lines = [title] + [n.replace('@', ', camera ') for n in preds]   # Hershey fonts have no '@'
    for i, t in enumerate(lines):
        col = (255, 255, 255) if i == 0 else colors[i - 1]
        cv2.putText(out, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    return out


def pick_examples(per_img: pd.DataFrame, ref: str, other: str | None) -> list[tuple[str, str]]:
    """Examples by rule, not by eye: best, median and worst valid frame of the ref arm, the first invalid
    frame of the ref arm, and the frame with the largest |MAE ref - MAE other| (camera mismatch)."""
    out = []
    v = per_img[per_img[f'valid_{ref}'].astype(bool)].sort_values([f'mae_{ref}', 'image_id'])
    if len(v):
        out += [('best', v.iloc[0]['image_id']), ('median', v.iloc[len(v) // 2]['image_id']),
                ('worst', v.iloc[-1]['image_id'])]
    inv = per_img[~per_img[f'valid_{ref}'].astype(bool) & per_img['has_gt'].astype(bool)].sort_values('image_id')
    if len(inv):
        out.append(('invalid', inv.iloc[0]['image_id']))
    if other and f'mae_{other}' in per_img:
        d = (per_img[f'mae_{ref}'] - per_img[f'mae_{other}']).abs()
        if d.notna().any():
            out.append(('camera_mismatch', per_img.loc[d.idxmax(), 'image_id']))
    seen, uniq = set(), []
    for k, i in out:
        if (k, i) not in seen:
            seen.add((k, i))
            uniq.append((k, i))
    return uniq


def run_e11(cfg: dict, scorer=None, limit: int | None = None) -> dict:
    """E11: classical, CNN-filtered and temporal lane arms on our own labeled frames.

    Each arm runs twice: with the session's own camera (configs/camera_own_<session>.yaml) and with the
    TuSimple camera and prior unchanged (cfg['camera']), to show the effect of a camera mismatch.
    Temporal arms are scored only on frames whose context frames exist (own.context). Reports valid
    fraction, MAE and median (E1 definitions), paired bootstrap CIs overall, per session and per challenge
    tag, and rule-chosen example images. Writes runs/<name>/{metrics.md, metrics.json, per_image.csv,
    examples/}. With no done labels it writes nothing and returns {'status': PENDING}.
    scorer: patch scorer (default: the lane CNN at paths.lane_weights)."""
    from rsa import evaluate, lanes
    oc = cfg['own']
    rows = cfg['eval_rows']
    selection = read_selection(oc['selection'])
    lab = load_labels(oc['labels_dir'], rows, selection)
    gts_all = lab['gts']
    if selection is None or not gts_all:
        steps = ('film -> tools/own_data.py extract -> select -> camera -> tools/label_lanes.py '
                 '(see annotations/own_lanes/README.md)')
        detail = ('no selection file ' + oc['selection']) if selection is None else (
            f"no done frames in {oc['labels_dir']} ({lab['counts']})")
        print(f'E11 {PENDING} ({detail}). Steps: {steps}')
        log.info('E11 %s: %s', PENDING, detail)
        return {'name': cfg['name'], 'status': PENDING, 'detail': detail, 'counts': lab['counts']}
    ids = sorted(gts_all)
    if limit:
        ids = ids[:int(limit)]
    gts = {i: gts_all[i] for i in ids}
    tags = {i: lab['tags'][i] for i in ids}
    sessions = sorted({lab['session_of'][i] for i in ids})

    cams_wanted = list(oc.get('cameras', ['own', 'tusimple']))
    tus_cam = lanes.load_camera(cfg['camera'])
    own_cams, cam_rows = {}, []
    missing = []
    for s in sessions:
        p = camera_path(oc, s)
        if os.path.exists(p):
            own_cams[s] = lanes.load_camera(p)
            cam_rows.append({'session': s, 'camera': p, 'obtained_by': own_cams[s].get('obtained_by', 'unknown'),
                             'source_frame': own_cams[s].get('source_frame', '')})
        else:
            missing.append(s)
    if missing and 'own' in cams_wanted:
        raise SystemExit(f'E11: no camera file for sessions {missing} ({camera_path(oc, missing[0])}). '
                         f'Run `python tools/own_data.py camera --session {missing[0]} --method manual` first.')

    if scorer is None and any(a['patch_filter'] for a in cfg['arms']):
        from rsa import models
        scorer = models.make_patch_scorer(cfg['paths']['lane_weights'], models.get_device(cfg.get('device', 'auto')))
    base = [{'name': a['name'], 'cfg': arm_cfg(cfg, a), 'cnn': bool(a['patch_filter']),
             'temporal': bool(a.get('temporal', False))} for a in cfg['arms']]
    base_names = [a['name'] for a in base]
    temporal_names = {a['name'] for a in base if a['temporal']}
    names = [f'{a}@{c}' for c in cams_wanted for a in base_names]
    min_ctx = int(oc['context'].get('min_frames', 1))

    preds = {n: {} for n in names}
    has_ctx, ms = set(), []
    t0 = time.perf_counter()
    for k, iid in enumerate(ids):
        s, fr = lab['session_of'][iid], lab['frame_of'][iid]
        ctx_p = context_paths(oc['root'], s, fr)
        if len(ctx_p) >= min_ctx:
            has_ctx.add(iid)
        arms_here = [a for a in base if not a['temporal'] or iid in has_ctx]
        paths = (ctx_p if iid in has_ctx else []) + [frame_path(oc['root'], s, fr)]
        for c in cams_wanted:
            cam = own_cams[s] if c == 'own' else tus_cam
            t1 = time.perf_counter()
            try:
                pr = frame_predictions(paths, cam, arms_here, cfg, scorer)
            except Exception:
                log.exception('E11 failed on %s (%s camera): counted invalid', iid, c)
                pr = {}
            ms.append((time.perf_counter() - t1) * 1000)
            for n, x in pr.items():
                preds[f'{n}@{c}'][iid] = x
        if k % 20 == 0:
            log.info('E11 frame %d / %d', k, len(ids))
    wall_s = time.perf_counter() - t0

    # Temporal arms: gt restricted to frames with context, so a missing context never counts as a failure.
    tables = {}
    for n in names:
        a = n.split('@')[0]
        g = {i: gts[i] for i in ids if a not in temporal_names or i in has_ctx}
        tables[n] = evaluate.lane_eval_table(preds[n], g, tags)
    pairs = _pairs(cfg, base_names, cams_wanted)
    bs = cfg['bootstrap']
    paired = {}
    for a, b in pairs:
        common = set(tables[a]['image_id']) & set(tables[b]['image_id'])
        if common:
            paired[f'{b} - {a}'] = evaluate.lane_paired_comparison(
                _restrict(tables[a], common), _restrict(tables[b], common), n_resamples=bs['n_resamples'],
                seed=cfg.get('seed', 0), confidence=bs['confidence'])

    # Per-image table: one row per labeled frame, columns per arm.
    per_img = pd.DataFrame({'image_id': ids, 'session': [lab['session_of'][i] for i in ids],
                            'tag': [tags[i] for i in ids], 'has_context': [i in has_ctx for i in ids]})
    per_img['has_gt'] = [bool(any(np.isfinite(gts[i][s]).any() for s in SIDES)) for i in ids]
    for n in names:
        t = tables[n].set_index('image_id')
        per_img[f'valid_{n}'] = per_img['image_id'].map(t['valid']).fillna(False).astype(bool)
        per_img[f'mae_{n}'] = per_img['image_id'].map(t['mae']).astype(float)
        per_img[f'mae_penalized_{n}'] = per_img['image_id'].map(t['mae_penalized']).astype(float)
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    per_img.to_csv(os.path.join(out_dir, 'per_image.csv'), index=False)

    groups_s = {s: {i for i in ids if lab['session_of'][i] == s} for s in sessions}
    tag_list = evaluate.tag_order({tags[i] for i in ids})
    groups_t = {t: {i for i in ids if tags[i] == t} for t in tag_list}
    sess_summ, sess_pair = _group_tables(tables, pairs, groups_s, cfg)
    tag_summ, tag_pair = _group_tables(tables, pairs, groups_t, cfg)

    # Examples (rule-chosen) for the cnn arm with the own camera.
    ex_rows = []
    ref = 'cnn@own' if 'cnn@own' in names else names[0]
    other = 'cnn@tusimple' if 'cnn@tusimple' in names else None
    ex_dir = os.path.join(out_dir, 'examples')
    for kind, iid in pick_examples(per_img, ref, other)[:int(oc.get('n_examples', 5))]:
        s, fr = lab['session_of'][iid], lab['frame_of'][iid]
        img = cv2.imread(frame_path(oc['root'], s, fr), cv2.IMREAD_COLOR)
        if img is None:
            continue
        show = {n: preds[n].get(iid) for n in (f'classical@{ref.split("@")[1]}', ref, other) if n and n in preds}
        maes = ', '.join(f'{n} {per_img.loc[per_img.image_id == iid, f"mae_{n}"].iloc[0]:.1f}px' for n in show)
        canvas = _draw_example(img, gts[iid], show, rows, f'{kind}: {iid} [{tags[iid]}]')
        os.makedirs(ex_dir, exist_ok=True)
        fn = f'{len(ex_rows) + 1:02d}_{kind}_{iid.replace("/", "_")}.jpg'
        cv2.imwrite(os.path.join(ex_dir, fn), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        ex_rows.append({'file': fn, 'case': kind, 'image_id': iid, 'tag': tags[iid], 'mae': maes})

    n_lab = len(ids)
    brief_note = ('ok' if n_lab >= int(oc['min_total']) else
                  f'ONLY {n_lab} labeled frames: the brief asks for at least {oc["min_total"]}')
    summ = pd.DataFrame([{'arm': n, **_summary_row(tables[n])} for n in names])
    ci = pd.DataFrame([{'pair (b - a)': key, 'quantity': q, **{kk: pr[q][kk] for kk in ('mean', 'low', 'high', 'n')},
                        'method': pr[q]['method']}
                       for key, pr in paired.items() for q in ('mae_diff', 'valid_diff', 'mae_penalized_diff')])
    counts = pd.DataFrame([{'pair (b - a)': key, **pr['counts']} for key, pr in paired.items()])
    cam_tab = pd.DataFrame(cam_rows)
    sess_tab = pd.DataFrame([{'session': s, 'n_labeled': len(groups_s[s]),
                              'n_with_context': len(groups_s[s] & has_ctx),
                              **{f'n_{t}': sum(tags[i] == t for i in groups_s[s]) for t in tag_list}}
                             for s in sessions])
    metrics = {'name': cfg['name'], 'status': 'ok', 'hardware': evaluate.hardware_string(),
               'tuning': tuning_provenance(cfg), 'lane_weights': cfg['paths'].get('lane_weights'),
               'brief_min_labeled': brief_note, 'n_labeled': n_lab, 'n_with_context': len(has_ctx),
               'label_counts': lab['counts'], 'selection_rule': selection.get('rule'),
               'cameras': cam_rows, 'arms': names, 'pairs': [list(p) for p in pairs], 'wall_s': wall_s,
               'ms_per_frame_and_camera': float(np.mean(ms)) if ms else None,
               'summary': {n: evaluate.lane_summary(tables[n]) for n in names}, 'paired': paired,
               'per_session': sess_summ.to_dict('records'), 'per_session_paired': sess_pair.to_dict('records'),
               'per_tag': tag_summ.to_dict('records'), 'per_tag_paired': tag_pair.to_dict('records'),
               'examples': ex_rows}
    evaluate.write_metrics(out_dir, metrics, [
        ('Status', f'{n_lab} labeled own frames from {len(sessions)} sessions ({brief_note}); '
                   f'{len(has_ctx)} with context frames for the temporal arms. Held-out test only: '
                   f'{metrics["tuning"]}.'),
        ('Sessions', sess_tab),
        ('Camera per session (manual_clicks must be reported as manual point selection)',
         cam_tab if len(cam_tab) else 'own camera not used'),
        ('Lane summary per arm (px, original image; arm@own = session camera, arm@tusimple = TuSimple camera '
         'and prior unchanged; temporal arms on frames with context only)', summ),
        ('Paired differences b - a (95% bootstrap CI; negative MAE = b better)', ci),
        ('Valid/invalid counts (a = first arm of the pair)', counts),
        ('Per session: summary per arm', sess_summ),
        ('Per session: paired MAE / valid differences', sess_pair),
        ('Per challenge tag: summary per arm', tag_summ),
        ('Per challenge tag: paired MAE / valid differences', tag_pair),
        ('Examples (rule: best / median / worst valid and first invalid of ' + ref + ', largest |'
         + ref + ' - ' + str(other) + '|)', pd.DataFrame(ex_rows) if ex_rows else 'none')])
    print(summ.to_string(index=False))
    return metrics
