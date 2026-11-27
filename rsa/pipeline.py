"""Integration layer: one image + its boxes -> FrameResult -> overlay, top view, CSV rows, geometry JSON.

The lane, object and sign paths run independently on the same image and write into one
FrameResult. Every saved file is rendered from that record, so the outputs cannot disagree.

Coordinate frames (see docs/contracts.md):
  * original image px, origin top-left: boxes, overlay, lane x at eval rows, sign corners
  * top-view px (arbitrary scale): lane models x = a*y + b, top-view PNG
  * reference px: SIFT reference images only

Other modules are imported lazily (inside the functions that need them) for two reasons:
they are developed in parallel, and the tests inject stub modules through sys.modules so the
pipeline can be tested without them.
"""
from __future__ import annotations

import copy
import importlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

BOX_COLS = ['image_id', 'x', 'y', 'width', 'height']
CSV_COLS = BOX_COLS + ['predicted_class', 'score', 'status']
SIDES = ('left', 'right')
H_ROAD_DIRECTION = 'image_px -> topview_px'
H_REF_DIRECTION = 'reference_px -> image_px'
LANE_MODEL = 'x = a*y + b in topview px'
LANE_MODEL_QUAD = 'x = a*y^2 + b*y + c in topview px (per side: model tag, coeffs highest power first)'

# Drawing colors (BGR).
GREEN = (0, 200, 0)
MAGENTA = (255, 0, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BOX_COLORS = {'processed': (255, 160, 0), 'not_classified': (0, 200, 255), 'failed': RED}


class ConfigError(ValueError):
    """A programmer or configuration mistake (not an image failure). Never converted to a status."""


@dataclass
class FrameResult:
    image_id: str
    image_wh: tuple[int, int]
    H_road: np.ndarray
    lanes: dict          # {'left': (a,b)|None, 'right': ...} top view
    lane_status: str
    lane_x_at_rows: dict  # {'left': list, 'right': list}, original px at eval_rows
    lane_polylines: dict  # {'left': (n,2) array or None, ...} original px for drawing
    boxes: pd.DataFrame  # input columns image_id,x,y,width,height + predicted_class, score, status
    signs: list[dict]
    timings_ms: dict[str, float]
    top_img: np.ndarray | None = None
    top_mask: np.ndarray | None = None
    # Additive extension to the contract (defaulted, so contract-style construction still works):
    # per-path status and error strings, camera points and eval rows needed by the geometry JSON.
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- seams and config

def dummy_patch_scorer(patches: np.ndarray) -> np.ndarray:
    """All-ones lane scorer: every cell is accepted, so the CNN path equals the classical path."""
    return np.ones(len(patches), dtype=np.float32)


def dummy_crop_classifier(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Constant classifier for the end-to-end stub: label index 1 ('car'), score 0.0."""
    n = len(crops)
    return np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.float32)


def load_config(path: str) -> dict:
    """Read one experiment YAML into a plain dict (no inheritance, no includes)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f'{path}: top level must be a mapping')
    return cfg


def cfg_get(cfg: dict, dotted: str):
    """cfg value at a dotted key such as 'lane.fit.min_inliers' (None if absent)."""
    d = cfg
    for k in dotted.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def cfg_set(cfg: dict, dotted: str, value) -> dict:
    """Deep copy of cfg with one dotted key replaced (arms and grids change exactly one key)."""
    c = copy.deepcopy(cfg)
    d = c
    keys = dotted.split('.')
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value
    return c


def _mod(name: str):
    """Import rsa.<name> lazily; tests replace it via sys.modules."""
    return importlib.import_module(f'rsa.{name}')


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------- run

def run(image, image_id, boxes, cam, cfg, score_patches=None, classify_crops=None, refs=None) -> FrameResult:
    """Run lane, object and sign paths on one image.

    image: BGR uint8 (H, W, 3). boxes: DataFrame with image_id,x,y,width,height in original px
    (extra columns are ignored, so ground truth never reaches the outputs).
    cam: dict from lanes.load_camera (src, dst, topview_wh). Seams are optional callables.
    Each path is wrapped: an exception becomes status 'failed' plus an error string in
    fr.info['errors'] and is logged with its traceback, and the other paths still run.
    Raises ConfigError only for programmer mistakes (patch filter on without a scorer).
    """
    use_filter = bool(cfg['lane'].get('patch_filter', False))
    if use_filter and score_patches is None:
        raise ConfigError('cfg lane.patch_filter is true but no score_patches callable was given; '
                          'pass a scorer (rsa.models.make_patch_scorer or dummy_patch_scorer) or set it false')
    t_all = time.perf_counter()
    h, w = image.shape[:2]
    timings: dict[str, float] = {}
    info = {'errors': {}, 'path_status': {},
            'camera': {k: cam.get(k) for k in ('src', 'dst', 'topview_wh')},
            'eval_rows': list(cfg.get('eval_rows', [])),
            'patch_filter': use_filter}

    lane = _lane_path(image, cam, cfg, score_patches if use_filter else None, timings, info)
    box_df = _object_path(image, boxes, cfg, classify_crops, timings, info)
    signs = _sign_path(image, refs, cfg, timings, info)

    timings['total'] = _ms(t_all)
    return FrameResult(image_id=str(image_id), image_wh=(int(w), int(h)), H_road=lane['H_road'],
                       lanes=lane['lanes'], lane_status=lane['status'], lane_x_at_rows=lane['x_at_rows'],
                       lane_polylines=lane['polylines'], boxes=box_df, signs=signs, timings_ms=timings,
                       top_img=lane['top_img'], top_mask=lane['top_mask'], info=info)


def _lane_path(image, cam, cfg, score_patches, timings, info) -> dict:
    """Lane path via rsa.lanes.run_lanes. Returns a dict of FrameResult fields; never raises."""
    t0 = time.perf_counter()
    n_rows = len(cfg.get('eval_rows', []))
    out = {'H_road': np.full((3, 3), np.nan), 'H_inv': np.full((3, 3), np.nan),
           'lanes': {s: None for s in SIDES}, 'status': 'failed',
           'x_at_rows': {s: [float('nan')] * n_rows for s in SIDES},
           'polylines': {s: None for s in SIDES}, 'top_img': None, 'top_mask': None}
    try:
        lanes = _mod('lanes')
        H_road, H_inv = lanes.road_homography(cam)
        out['H_road'], out['H_inv'] = np.asarray(H_road, np.float64), np.asarray(H_inv, np.float64)
        res = lanes.run_lanes(image, cam, cfg, score_patches=score_patches)
        topview_wh = tuple(int(v) for v in cam['topview_wh'])
        out['lanes'] = {s: res['lanes'].get(s) for s in SIDES}
        out['status'] = res['status']
        out['x_at_rows'] = {s: [float(v) for v in np.asarray(res['x_at_rows'][s], float)] for s in SIDES}
        out['polylines'] = {s: (None if out['lanes'][s] is None else
                                lanes.lane_polyline_image(out['lanes'][s], out['H_inv'], topview_wh))
                            for s in SIDES}
        out['top_img'] = res.get('top_img')
        # Show the mask RANSAC actually saw: the filtered one when the patch filter ran.
        filt = res.get('top_mask_filtered')
        out['top_mask'] = filt if (score_patches is not None and filt is not None) else res.get('top_mask')
        for k, v in (res.get('timings_ms') or {}).items():
            timings[f'lane.{k}'] = float(v)
        info['lane_info'] = _small_info(res.get('info') or {})
    except Exception as e:  # failure is a value; the traceback is still logged for the developer
        log.exception('lane path failed')
        info['errors']['lanes'] = f'{type(e).__name__}: {e}'
        out['status'] = 'failed'
    info['path_status']['lanes'] = out['status']
    info['H_inv'] = out['H_inv']
    timings['lanes'] = _ms(t0)
    return out


def _small_info(d: dict) -> dict:
    """Keep scalars and short sequences from a (nested) lane info dict, so no masks or
    point clouds end up in the geometry JSON."""
    keep = {}
    for k, v in d.items():
        if isinstance(v, dict):
            keep[k] = _small_info(v)
        elif isinstance(v, np.ndarray) and v.size > 64:
            continue
        elif isinstance(v, (list, tuple)) and len(v) > 64:
            continue
        else:
            keep[k] = v
    return keep


def clip_box(x, y, bw, bh, img_w, img_h, min_side=2.0):
    """Clip a box to the image. Returns (x0, y0, w, h) floats or None if degenerate or outside."""
    vals = [x, y, bw, bh]
    if not all(isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)) for v in vals):
        return None
    if bw <= 0 or bh <= 0:
        return None
    x0, y0 = max(0.0, float(x)), max(0.0, float(y))
    x1, y1 = min(float(img_w), float(x) + bw), min(float(img_h), float(y) + bh)
    if x1 - x0 < min_side or y1 - y0 < min_side:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _object_path(image, boxes, cfg, classify_crops, timings, info) -> pd.DataFrame:
    """Classify every supplied box with one batched call. Rows are never dropped.

    Output keeps the input columns image_id,x,y,width,height (values unchanged) and appends
    predicted_class, score, status. Invalid boxes get 'failed'; no classifier gives 'not_classified'.
    """
    t0 = time.perf_counter()
    if boxes is None or len(boxes) == 0:
        df = pd.DataFrame(columns=CSV_COLS)
        info['path_status']['objects'] = 'no_boxes'
        timings['objects'] = _ms(t0)
        return df
    missing = [c for c in BOX_COLS if c not in boxes.columns]
    if missing:
        raise ConfigError(f'boxes DataFrame is missing columns {missing}')
    df = boxes[BOX_COLS].copy().reset_index(drop=True)
    df['image_id'] = df['image_id'].astype(str)
    df['predicted_class'] = ''
    df['score'] = np.nan
    df['status'] = 'failed'
    h, w = image.shape[:2]
    clipped = [clip_box(r.x, r.y, r.width, r.height, w, h) for r in df.itertuples()]
    ok_idx = [i for i, c in enumerate(clipped) if c is not None]
    info['n_boxes_invalid'] = len(df) - len(ok_idx)
    if not ok_idx:
        info['path_status']['objects'] = 'no_valid_boxes'
    elif classify_crops is None:
        df.loc[ok_idx, 'status'] = 'not_classified'
        info['path_status']['objects'] = 'not_classified'
    else:
        try:
            data = _mod('data')
            classes = list(cfg['object']['classes'])
            size, pad = int(cfg['object'].get('crop', 64)), float(cfg['object'].get('pad', 0.10))
            crops = np.stack([data.letterbox_crop(image, *clipped[i], size=size, pad=pad) for i in ok_idx])
            t1 = time.perf_counter()
            labels, scores = classify_crops(crops)
            timings['objects.classify'] = _ms(t1)
            labels, scores = np.asarray(labels).reshape(-1), np.asarray(scores, float).reshape(-1)
            if len(labels) != len(ok_idx) or len(scores) != len(ok_idx):
                raise ValueError(f'classifier returned {len(labels)} labels for {len(ok_idx)} crops')
            df.loc[ok_idx, 'predicted_class'] = [classes[int(k)] for k in labels]
            df.loc[ok_idx, 'score'] = scores
            df.loc[ok_idx, 'status'] = 'processed'
            info['path_status']['objects'] = 'ok'
        except Exception as e:
            log.exception('object path failed')
            info['errors']['objects'] = f'{type(e).__name__}: {e}'
            info['path_status']['objects'] = 'failed'
            df.loc[ok_idx, ['predicted_class', 'status']] = ['', 'failed']
            df.loc[ok_idx, 'score'] = np.nan
    timings['objects'] = _ms(t0)
    return df


def _sign_path(image, refs, cfg, timings, info) -> list[dict]:
    """SIFT reference matching via rsa.signs.match, only when references are given."""
    t0 = time.perf_counter()
    if not refs:
        info['path_status']['signs'] = 'no_references'
        timings['signs'] = _ms(t0)
        return []
    try:
        signs = _mod('signs')
        results = list(signs.match(image, refs, cfg, model=cfg['sign'].get('model', 'homography')))
        info['path_status']['signs'] = 'ok'
    except Exception as e:
        log.exception('sign path failed')
        info['errors']['signs'] = f'{type(e).__name__}: {e}'
        info['path_status']['signs'] = 'failed'
        results = [{'ref_id': None, 'H_ref_to_img': None, 'n_matches': 0, 'inliers': 0,
                    'corners_img': None, 'status': 'failed'}]
    timings['signs'] = _ms(t0)
    return results


# ---------------------------------------------------------------- export

def safe_name(image_id: str) -> str:
    """File-system safe stem: TuSimple ids like clips/0313-1/6040/20.jpg -> clips_0313-1_6040_20."""
    stem = re.sub(r'\.(jpg|jpeg|png|bmp)$', '', str(image_id), flags=re.IGNORECASE)
    return re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('_') or 'image'


def label_rect(box_xywh, text_wh, image_wh, gap=3):
    """Top-left (x, y) of a text label beside a box, kept fully inside the image.

    Prefer the right side of the box, aligned with its top edge; fall back to the left side;
    then clamp, so labels of boxes at the border stay readable instead of being cut off.
    """
    x, y, bw, bh = box_xywh
    tw, th = text_wh
    W, H = image_wh
    lx = x + bw + gap
    if lx + tw > W:
        lx = x - gap - tw
    lx = min(max(0, lx), max(0, W - tw))
    ly = min(max(0, y), max(0, H - th))
    return int(lx), int(ly)


def _put_label(img, text, xy_anchor_box, color, scale=0.5, thick=1):
    """Draw text on a filled background beside a box; returns the label rect (x, y, w, h)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    tw, th = tw + 4, th + base + 4
    lx, ly = label_rect(xy_anchor_box, (tw, th), (img.shape[1], img.shape[0]))
    cv2.rectangle(img, (lx, ly), (lx + tw - 1, ly + th - 1), color, -1)
    cv2.putText(img, text, (lx + 2, ly + th - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick, cv2.LINE_AA)
    return lx, ly, tw, th


def _finite_pts(pts):
    if pts is None:
        return None
    p = np.asarray(pts, float).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1)]
    return p if len(p) >= 2 else None


def render_overlay(fr: FrameResult, image) -> np.ndarray:
    """Overlay in original px: green lane polylines, boxes with class+score labels, matched sign quads."""
    out = image.copy()
    for side in SIDES:
        p = _finite_pts(fr.lane_polylines.get(side))
        if p is not None:
            cv2.polylines(out, [np.round(p).astype(np.int32)], False, GREEN, 4, cv2.LINE_AA)
    for r in fr.boxes.itertuples():
        color = BOX_COLORS.get(r.status, RED)
        clip = clip_box(r.x, r.y, r.width, r.height, out.shape[1], out.shape[0])
        if clip is None:
            continue  # nothing visible to draw; the row is still in the CSV with status failed
        x, y, bw, bh = clip
        cv2.rectangle(out, (int(x), int(y)), (int(x + bw) - 1, int(y + bh) - 1), color, 2)
        if r.status == 'processed':
            text = f'{r.predicted_class} {float(r.score):.2f}'
        else:
            text = str(r.status)
        _put_label(out, text, (x, y, bw, bh), color)
    for s in fr.signs:
        if s.get('status') == 'matched' and s.get('corners_img') is not None:
            q = _finite_pts(s['corners_img'])
            if q is not None and len(q) == 4:
                cv2.polylines(out, [np.round(q).astype(np.int32)], True, MAGENTA, 3, cv2.LINE_AA)
                bx, by = q.min(axis=0)
                bw, bh = q.max(axis=0) - q.min(axis=0)
                _put_label(out, f"sign {s.get('ref_id')}", (bx, by, bw, bh), MAGENTA)
    if fr.lane_status != 'ok':
        # Failures must be visible in the overlay, not only in the JSON.
        _status_text(out, f'lanes: {fr.lane_status}', (10, 30))
    return out


def _status_text(img, text, org):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLACK, 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2, cv2.LINE_AA)


def render_topview(fr: FrameResult) -> np.ndarray:
    """Top view (arbitrary scale): rectified road, candidate pixels tinted red, fitted lines in green."""
    tw, th = (int(v) for v in fr.info.get('camera', {}).get('topview_wh') or (640, 720))
    if fr.top_img is not None:
        out = fr.top_img.copy()
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        th, tw = out.shape[:2]
    else:
        out = np.zeros((th, tw, 3), np.uint8)
        _status_text(out, 'lane path failed', (10, 60))
    if fr.top_mask is not None and fr.top_mask.shape[:2] == out.shape[:2]:
        m = fr.top_mask > 0
        out[m] = (0.5 * out[m] + 0.5 * np.array(RED)).astype(np.uint8)
    ys = np.linspace(0, th - 1, 50)
    for side in SIDES:
        ab = fr.lanes.get(side)
        if ab is not None:
            # coefficients highest power first: (a, b) line or (a, b, c) quadratic
            pts = np.stack([np.polyval(np.asarray(ab, float), ys), ys], axis=1)
            cv2.polylines(out, [np.round(pts).astype(np.int32)], False, GREEN, 3, cv2.LINE_AA)
    cv2.putText(out, 'top view, arbitrary scale', (10, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
    if fr.lane_status != 'ok':
        _status_text(out, f'lanes: {fr.lane_status}', (10, 30))
    return out


def to_jsonable(v):
    """Recursively convert numpy types to plain Python; NaN/inf become None so the JSON is strict."""
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return to_jsonable(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if v is None or isinstance(v, str):
        return v
    return str(v)


def _count(v):
    """Inlier count from either an int or an inlier mask array."""
    if v is None:
        return None
    a = np.asarray(v)
    return int(a) if a.ndim == 0 else int(np.count_nonzero(a))


def lane_params(lane):
    """Geometry-JSON entry of one TOP-frame lane: model tag, coefficient list (highest power first,
    np.polyval order), and the same coefficients by name (a, b[, c]); None for a missing lane."""
    if lane is None:
        return None
    coeffs = [float(v) for v in lane]
    tag = {2: 'line', 3: 'quadratic'}.get(len(coeffs), f'poly{len(coeffs) - 1}')
    return {'model': tag, 'coeffs': coeffs, **dict(zip('abc', coeffs))}


def lane_model_text(lanes: dict) -> str:
    """Top-level model string: the line text (unchanged) unless a quadratic lane is present."""
    if any(v is not None and len(v) == 3 for v in lanes.values()):
        return LANE_MODEL_QUAD
    return LANE_MODEL


def geometry_record(fr: FrameResult) -> dict:
    """Plain-dict geometry record: homographies with directions, lane models, sign matches, timings."""
    H_inv = fr.info.get('H_inv')
    if H_inv is None and np.all(np.isfinite(fr.H_road)):
        H_inv = np.linalg.inv(fr.H_road)
    lanes = {s: lane_params(fr.lanes.get(s)) for s in SIDES}
    signs = [{'ref_id': s.get('ref_id'), 'status': s.get('status'), 'n_matches': s.get('n_matches'),
              'inliers': _count(s.get('inliers')), 'H_ref_to_img': s.get('H_ref_to_img'),
              'direction': H_REF_DIRECTION, 'corners_img': s.get('corners_img')} for s in fr.signs]
    return to_jsonable({
        'image_id': fr.image_id,
        'image_resolution_wh': list(fr.image_wh),
        'units': 'pixels; top-view scale is arbitrary (no physical measurements)',
        'H_road': {'matrix': fr.H_road, 'direction': H_ROAD_DIRECTION},
        'H_inv': {'matrix': H_inv, 'direction': 'topview_px -> image_px'},
        'camera': fr.info.get('camera'),
        'lanes': {'model': lane_model_text(fr.lanes), 'params': lanes, 'status': fr.lane_status,
                  'eval_rows_image_px': fr.info.get('eval_rows'),
                  'x_at_eval_rows_image_px': fr.lane_x_at_rows,
                  'patch_filter': fr.info.get('patch_filter'), 'info': fr.info.get('lane_info')},
        'signs': signs,
        'path_status': fr.info.get('path_status'),
        'errors': fr.info.get('errors'),
        'timings_ms': fr.timings_ms,
    })


def append_predictions(rows: pd.DataFrame, csv_path: str) -> None:
    """Append prediction rows; write the header only when the file is new or empty."""
    new = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    out = rows.reindex(columns=CSV_COLS)
    out.to_csv(csv_path, mode='a', header=new, index=False, float_format='%.4f')


def export(fr: FrameResult, image, out_dir: str) -> dict:
    """Write {id}_overlay.png, {id}_topview.png, {id}_geometry.json and append to predictions.csv.

    Returns {'overlay', 'topview', 'geometry', 'predictions'} -> paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = safe_name(fr.image_id)
    paths = {'overlay': os.path.join(out_dir, f'{stem}_overlay.png'),
             'topview': os.path.join(out_dir, f'{stem}_topview.png'),
             'geometry': os.path.join(out_dir, f'{stem}_geometry.json'),
             'predictions': os.path.join(out_dir, 'predictions.csv')}
    cv2.imwrite(paths['overlay'], render_overlay(fr, image))
    cv2.imwrite(paths['topview'], render_topview(fr))
    with open(paths['geometry'], 'w') as f:
        json.dump(geometry_record(fr), f, indent=2, allow_nan=False)
    append_predictions(fr.boxes, paths['predictions'])
    return paths


# ---------------------------------------------------------------- folder driver (used by main.py predict/demo)

def failed_rows(boxes: pd.DataFrame) -> pd.DataFrame:
    """Rows for boxes whose image could not be read: kept, marked failed, never dropped."""
    df = boxes[BOX_COLS].copy()
    df['predicted_class'], df['score'], df['status'] = '', np.nan, 'failed'
    return df


def match_image_id(path: str, root: str | None, known_ids: set) -> str:
    """Pick the boxes.csv image_id for an image file: relative path, basename, or stem, else the stem."""
    rel = os.path.relpath(path, root).replace(os.sep, '/') if root else os.path.basename(path)
    base = os.path.basename(path)
    stem = os.path.splitext(base)[0]
    for cand in (rel, base, stem):
        if cand in known_ids:
            return cand
    return stem


def predict_images(image_paths, boxes: pd.DataFrame, cam, cfg, out_dir, images_root=None,
                   score_patches=None, classify_crops=None, refs=None) -> pd.DataFrame:
    """Run + export on many images. Starts a fresh predictions.csv in out_dir.

    Boxes whose image_id matches no readable image are written as failed rows.
    Returns a per-image summary (image_id, lane_status, n_boxes, timings) also saved as summary.csv.
    """
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'predictions.csv')
    if os.path.exists(csv_path):
        os.remove(csv_path)  # export appends; a new run must not mix with an old one
    boxes = boxes.copy()
    boxes['image_id'] = boxes['image_id'].astype(str)
    known = set(boxes['image_id'])
    used, summary = set(), []
    for p in image_paths:
        iid = match_image_id(p, images_root, known)
        b = boxes[boxes['image_id'] == iid]
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            log.error('could not read %s', p)
            continue  # its boxes are emitted as failed below
        used.add(iid)
        fr = run(img, iid, b, cam, cfg, score_patches=score_patches, classify_crops=classify_crops, refs=refs)
        export(fr, img, out_dir)
        summary.append({'image_id': iid, 'lane_status': fr.lane_status, 'n_boxes': len(fr.boxes),
                        'n_failed_boxes': int((fr.boxes['status'] == 'failed').sum()) if len(fr.boxes) else 0,
                        'errors': json.dumps(fr.info.get('errors', {})),
                        **{f'ms_{k}': round(v, 2) for k, v in fr.timings_ms.items()}})
    orphan = boxes[~boxes['image_id'].isin(used)]
    if len(orphan):
        log.warning('%d boxes refer to images that were not found or not readable', len(orphan))
        append_predictions(failed_rows(orphan), csv_path)
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(out_dir, 'summary.csv'), index=False)
    return summ
