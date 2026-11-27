"""Dataset readers, label geometry, splits and cached training arrays (owner D).

Everything here runs once in `main.py prep`; training only reads the `.npz` caches.

Coordinate frames used below:
- image frame: original TuSimple/BDD pixels, origin top-left, x right, y down.
- top view: the bird's-eye image produced by `H_road` (image -> top view), size `topview_wh`.

Failure is a value: per-image work returns a status and the prep functions count failures
instead of raising, so one corrupt JPEG never stops a multi-hour prep run.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import GroupShuffleSplit

log = logging.getLogger(__name__)

TUSIMPLE_ABSENT = -2          # TuSimple writes x = -2 where a lane is not visible on that row
CLIP_FRAMES = 20              # TuSimple: 20 frames per clip at 20 fps, only frame 20 is labeled
SPLIT_NAMES = ('train', 'val', 'test')
TAGS = ('easy', 'shadow', 'night', 'faded', 'occluded')

# Heuristic TuSimple tag thresholds (TuSimple has no condition attributes). Chosen by
# reasoning about typical daytime highway frames, not tuned on test data. Override per image
# with annotations/tags.csv when a manual tag is available.
NIGHT_MEDIAN_GRAY = 50        # median road brightness below this -> 'night'
SHADOW_REL = 0.6              # a road pixel darker than 0.6 x median road gray is "in shadow"
SHADOW_FRAC = 0.10            # more than 10% of the road in shadow -> 'shadow'
FADED_FRAC = 0.06             # fewer than 6% of label-band pixels bright by top-hat -> 'faded'. Calibrated by eye on real TuSimple: <0.05 were Botts-dots-only roads, 0.10-0.15 had clear dashed paint


# --------------------------------------------------------------------------------------
# TuSimple reading and label geometry
# --------------------------------------------------------------------------------------

def read_tusimple(root: str, label_files: list[str]) -> pd.DataFrame:
    """Read TuSimple json-lines label files into one row per labeled frame.

    Inputs: `root` dataset folder; `label_files` names relative to `root` (or absolute).
    Each line holds `raw_file` (e.g. 'clips/0313-1/6040/20.jpg'), `h_samples` (row y values,
    image frame) and `lanes` (one list of x per lane, -2 = absent).
    Output columns: image_id (raw_file, str), clip_id (parent folder of the frame, e.g.
    'clips/0313-1/6040'), drive_id ('clips/0313-1', coarser recording group), path (absolute
    image path), h_samples (list[int]), lanes (list[list[float]], np.nan where absent),
    label_file (name of the file the row came from).
    Image paths are resolved relative to the label file's folder first (the official layout
    puts each label file next to its `clips/` folder), then relative to `root`.
    Missing label files and malformed lines are skipped and counted in `df.attrs`.
    """
    rows, n_bad, missing = [], 0, []
    for lf in label_files:
        lpath = lf if os.path.isabs(lf) else os.path.join(root, lf)
        if not os.path.isfile(lpath):
            missing.append(lf)
            log.warning('TuSimple label file missing: %s', lpath)
            continue
        base = os.path.dirname(os.path.abspath(lpath))
        with open(lpath) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    raw = rec['raw_file']
                    hs = [int(v) for v in rec['h_samples']]
                    lanes = [[np.nan if v == TUSIMPLE_ABSENT else float(v) for v in lane]
                             for lane in rec['lanes']]
                    if any(len(lane) != len(hs) for lane in lanes):
                        raise ValueError('lane length != h_samples length')
                except (ValueError, KeyError, TypeError):
                    n_bad += 1
                    continue
                path = os.path.join(base, raw)
                if not os.path.exists(path):
                    path = os.path.join(root, raw)
                clip = os.path.dirname(raw)
                rows.append({'image_id': raw, 'clip_id': clip, 'drive_id': os.path.dirname(clip),
                             'path': os.path.abspath(path), 'h_samples': hs, 'lanes': lanes,
                             'label_file': os.path.basename(lf)})
    df = pd.DataFrame(rows, columns=['image_id', 'clip_id', 'drive_id', 'path', 'h_samples',
                                     'lanes', 'label_file'])
    # A frame labeled twice would leak across splits through its id; keep the first copy.
    df = df.drop_duplicates('image_id').reset_index(drop=True)
    df.attrs['n_bad_lines'] = n_bad
    df.attrs['missing_label_files'] = missing
    return df


def clip_frame_paths(path: str, n: int = CLIP_FRAMES) -> list[str]:
    """Frames 1..n of the clip that holds the labeled frame `path` (clips/<date>/<clip>/20.jpg), in time order.
    Works for absolute paths and for image ids relative to the TuSimple root."""
    d = os.path.dirname(path)
    return [os.path.join(d, f'{k}.jpg') for k in range(1, n + 1)]


def _valid_runs(xs: np.ndarray) -> list[np.ndarray]:
    """Index arrays of consecutive non-nan samples (a lane is broken wherever x is nan)."""
    idx = np.flatnonzero(np.isfinite(xs))
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return np.split(idx, cuts)


def rasterize_lanes(lanes, h_samples, shape_hw, thickness=10) -> np.ndarray:
    """Draw labeled lanes as a binary mask in the image frame.

    Inputs: `lanes` list of x lists (nan = absent), `h_samples` row y values, `shape_hw` (H, W).
    Output: uint8 mask (H, W) with 0/255. Each lane is drawn with `cv2.polylines` as separate
    polylines for every run of consecutive labeled samples, so a nan gap is never bridged by a
    straight segment that the annotator did not draw. Single isolated samples are skipped
    (no direction, so no line). LINE_8 keeps the mask strictly binary (LINE_AA would not).
    """
    mask = np.zeros(tuple(shape_hw[:2]), np.uint8)
    ys = np.asarray(h_samples, np.float64)
    polys = []
    for lane in lanes:
        xs = np.asarray(lane, np.float64)
        for run in _valid_runs(xs):
            if run.size >= 2:
                polys.append(np.round(np.stack([xs[run], ys[run]], 1)).astype(np.int32))
    if polys:
        cv2.polylines(mask, polys, isClosed=False, color=255, thickness=int(thickness),
                      lineType=cv2.LINE_8)
    return mask


def ego_lanes(lanes, h_samples, img_w) -> tuple[int | None, int | None]:
    """Pick the ego lane boundaries: nearest labeled lane on each side of the image center.

    Inputs: lanes (nan = absent), h_samples (image rows), img_w (pixels).
    Output: (left_index, right_index) into `lanes`, None when a side has no lane.
    Each lane's x is taken at the bottom-most labeled row of the frame (y_ref). A lane whose
    labels stop above y_ref is extended with a line through its lowest (up to 5) samples: this is
    only used to decide which side of center a lane is on, never as ground truth. Without it an
    ego lane that is labeled only to y=600 would be compared at a different depth than its
    neighbour and could be mis-sorted.
    """
    ys = np.asarray(h_samples, np.float64)
    xs_all = [np.asarray(lane, np.float64) for lane in lanes]
    valid_rows = [ys[np.isfinite(xs)] for xs in xs_all]
    if not any(v.size for v in valid_rows):
        return None, None
    y_ref = max(v.max() for v in valid_rows if v.size)
    center = img_w / 2.0
    best_left, best_right = (None, -np.inf), (None, np.inf)
    for i, xs in enumerate(xs_all):
        ok = np.isfinite(xs)
        if not ok.any():
            continue
        y_v, x_v = ys[ok], xs[ok]
        order = np.argsort(y_v)[::-1][:5]            # lowest (nearest) samples first
        if order.size >= 2 and np.ptp(y_v[order]) > 0:
            a, b = np.polyfit(y_v[order], x_v[order], 1)
            x_ref = a * y_ref + b
        else:
            x_ref = x_v[order[0]]
        if x_ref < center and x_ref > best_left[1]:
            best_left = (i, x_ref)
        elif x_ref >= center and x_ref < best_right[1]:
            best_right = (i, x_ref)
    return best_left[0], best_right[0]


def _lane_x_at(xs: np.ndarray, ys: np.ndarray, y: float) -> float:
    """x of one labeled lane at row y, interpolated only between two adjacent labeled samples.

    Returns nan if y is outside the labeled range or either neighbouring sample is unlabeled,
    so the ground truth never invents lane positions the annotator did not give.
    """
    j = np.searchsorted(ys, y)
    if j < len(ys) and ys[j] == y:
        return float(xs[j])
    if j == 0 or j >= len(ys):
        return np.nan
    x0, x1 = xs[j - 1], xs[j]
    if not (np.isfinite(x0) and np.isfinite(x1)):
        return np.nan
    t = (y - ys[j - 1]) / (ys[j] - ys[j - 1])
    return float(x0 + t * (x1 - x0))


def ego_ground_truth(lanes, h_samples, img_w, eval_rows) -> dict:
    """Ego lane ground truth at the evaluation rows.

    Inputs: lanes, h_samples (image frame), img_w, eval_rows (image y values).
    Output: {'left': (len(eval_rows),) float array, 'right': ...} with x in original image px,
    nan where that lane is unlabeled (or the side has no lane). Interpolation is linear between
    adjacent labeled samples only, never extrapolated.
    """
    ys = np.asarray(h_samples, np.float64)
    order = np.argsort(ys)
    ys = ys[order]
    left, right = ego_lanes(lanes, h_samples, img_w)
    out = {}
    for side, idx in (('left', left), ('right', right)):
        vals = np.full(len(eval_rows), np.nan)
        if idx is not None:
            xs = np.asarray(lanes[idx], np.float64)[order]
            vals = np.array([_lane_x_at(xs, ys, float(y)) for y in eval_rows])
        out[side] = vals
    return out


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------

def _group_split(idx: np.ndarray, groups: np.ndarray, test_size: float, seed: int):
    """One GroupShuffleSplit of `idx` -> (keep_idx, held_idx); all groups intact."""
    if test_size <= 0 or idx.size == 0:
        return idx, idx[:0]
    if test_size >= 1:
        return idx[:0], idx
    if np.unique(groups).size < 2:     # cannot split a single group; keep it on the larger side
        return idx, idx[:0]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    keep, held = next(gss.split(idx, groups=groups))
    return idx[keep], idx[held]


def _natural_key(name: str) -> list:
    """Sort key that compares digit runs as numbers: '9_0' < '10_0', '6040' < '10060'.

    TuSimple clip names are plain integers in some drives and long timestamps with a '_<n>' suffix
    in others; a plain string sort would interleave them wrongly ('10060' < '6040').
    """
    return [(0, int(t), '') if t.isdigit() else (1, 0, t) for t in re.split(r'(\d+)', name) if t]


def tusimple_groups(df: pd.DataFrame, block_size: int) -> pd.Series:
    """Recording groups for TuSimple: contiguous blocks of clips within one drive folder.

    Input: df with clip_id ('clips/<drive>/<clip>') and drive_id ('clips/<drive>'), block_size.
    Output: Series (aligned with df) of group ids f'{drive_id}/{block_index}'.
    Why: only one frame per clip is labeled, so grouping by clip is grouping by image, and
    neighbouring clips of one drive are seconds apart (near-duplicate scenes). Sorting clips by
    name (numeric-aware) within each drive and cutting runs of block_size makes each group a
    stretch of road; leakage can remain only between the two clips at a block boundary.
    ASSUMPTION to verify on the real data: clip names sort in recording order within a drive.
    """
    out = pd.Series(index=df.index, dtype=object)
    for drive, sub in df.groupby('drive_id'):
        clips = sorted(sub['clip_id'].unique(), key=lambda c: _natural_key(os.path.basename(c)))
        block = {c: i // int(block_size) for i, c in enumerate(clips)}
        out.loc[sub.index] = [f'{drive}/{block[c]}' for c in sub['clip_id']]
    return out


def make_splits(df, group_col, seed, fracs=(0.7, 0.15, 0.15)) -> dict[str, list[str]]:
    """Split image ids into train/val/test so that no group spans two splits.

    Inputs: df with columns image_id and `group_col` (clip or video id), seed, fracs
    (train, val, test), any of which may be 0. Fractions are fractions of GROUPS (that is what
    GroupShuffleSplit controls), so image fractions are approximate when groups differ in size.
    Output: {'train': [...], 'val': [...], 'test': [...]} sorted image_id lists.
    Two GroupShuffleSplit calls: first carve off test, then split the rest into train/val.
    """
    f = np.asarray(fracs, np.float64)
    f = f / f.sum()
    idx = np.arange(len(df))
    groups = df[group_col].to_numpy()
    rest, test = _group_split(idx, groups, f[2], seed)
    rem = f[0] + f[1]
    val_size = f[1] / rem if rem > 0 else 0.0
    train, val = _group_split(rest, groups[rest], val_size, seed + 1)
    ids = df['image_id'].to_numpy()
    return {name: sorted(ids[part].tolist()) for name, part in
            (('train', train), ('val', val), ('test', test))}


def write_splits(splits: dict, out_dir: str, prefix: str) -> list[str]:
    """Write `{out_dir}/{prefix}_{split}.txt`, one image_id per line. Returns written paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, ids in splits.items():
        p = os.path.join(out_dir, f'{prefix}_{name}.txt')
        with open(p, 'w') as fh:
            fh.write(''.join(f'{i}\n' for i in ids))
        paths.append(p)
    return paths


def read_splits(out_dir: str, prefix: str) -> dict:
    """Read the split lists written by `write_splits`; a missing file gives an empty list."""
    out = {}
    for name in SPLIT_NAMES:
        p = os.path.join(out_dir, f'{prefix}_{name}.txt')
        if os.path.isfile(p):
            with open(p) as fh:
                out[name] = [line.strip() for line in fh if line.strip()]
        else:
            out[name] = []
    return out


# --------------------------------------------------------------------------------------
# Lane patches (top view)
# --------------------------------------------------------------------------------------

def _cells(arr2d: np.ndarray, size: int, stride: int) -> np.ndarray:
    """(gh, gw, size, size) strided view of all size x size cells (no copy)."""
    return sliding_window_view(arr2d, (size, size))[::stride, ::stride]


def _tophat_bright(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Bright thin structures (markings) via white top-hat: image minus its opening.

    The opening with a kernel wider than a marking removes the marking but keeps the road, so the
    difference is large only on thin bright paint, independent of overall illumination.
    """
    k = int(cfg['lane']['tophat']['ksize'])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return th > int(cfg['lane']['tophat']['thresh'])


def _warp_to_top(image, label_mask, H_road, topview_wh):
    """Warp image (linear), label mask (nearest, stays binary) and a ones mask to the top view."""
    w, h = int(topview_wh[0]), int(topview_wh[1])
    top_img = cv2.warpPerspective(image, H_road, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    top_lab = cv2.warpPerspective(label_mask, H_road, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(image.shape[:2], 255, np.uint8)
    valid = cv2.warpPerspective(ones, H_road, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return top_img, top_lab, valid


def _cell_labels(top_img, top_lab, valid, cfg) -> dict:
    """Per-cell bookkeeping on the top view grid.

    Output dict of (gh, gw) arrays: 'pos' (bool), 'neg' (bool), 'neg_ambiguous' (bool),
    'edges' (Canny pixel count), plus 'size' and 'stride'. A cell on the label line but without enough marking pixels is
    neither positive nor negative: that is a dash gap (TuSimple lines run through gaps), and
    training on it as either class would teach the CNN a label artifact.
    """
    size = int(cfg['lane']['patch']['size'])
    stride = int(cfg['patches']['stride'])
    k = int(cfg['patches']['min_marking_pixels'])
    thick = int(cfg['patches']['label_thickness'])
    gray = cv2.cvtColor(top_img, cv2.COLOR_BGR2GRAY)
    bright = _tophat_bright(gray, cfg)
    lab = top_lab > 0
    # Marking pixels must lie on (or within a few px of) the label line: TuSimple points are a
    # few px off the paint, and an unrelated bright blob next to the line must not make it positive.
    near = cv2.dilate(lab.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # Negatives keep a wider margin so a negative patch never contains a slice of a labeled line.
    far_k = np.ones((2 * thick + 1, 2 * thick + 1), np.uint8)
    band = cv2.dilate(lab.astype(np.uint8), far_k) > 0
    # Canny on a lightly blurred image so JPEG noise does not count as "hard"; edges at the
    # border of the valid region are artifacts of the warp, so mask them with an eroded valid map.
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), int(cfg['lane']['canny']['low']),
                      int(cfg['lane']['canny']['high'])) > 0
    valid_b = valid > 0
    edges &= cv2.erode(valid_b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    full = _cells(valid_b, size, stride).all(axis=(-2, -1))   # skip cells touching the black border
    on_line = _cells(lab, size, stride).any(axis=(-2, -1))
    n_mark = _cells(bright & near, size, stride).sum(axis=(-2, -1))
    in_band = _cells(band, size, stride).any(axis=(-2, -1))
    pos = full & on_line & (n_mark >= k)
    # An off-line cell with lots of bright thin paint most likely holds a marking the annotator did
    # not label (TuSimple labels at most ~5 lanes). Calling it "not lane" would be label noise, so
    # such cells are dropped and counted; hard negatives then come from edges WITHOUT strong paint
    # (shadow borders, cracks, vehicle edges), which is the clutter the filter must learn to reject.
    # Top-hat with a horizontal 1 x ksize line: it only responds to paint that is NARROW IN x, i.e.
    # roughly vertical stripes in the top view (where lanes are vertical). A sunlit strip between
    # two shadow bands is wide in x, gives no response, and so stays available as a hard negative.
    kk = int(cfg['lane']['tophat']['ksize'])
    th_x = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, 1)))
    n_bright = _cells(th_x > int(cfg['lane']['tophat']['thresh']), size, stride).sum(axis=(-2, -1))
    off_line = full & ~in_band
    ambiguous = off_line & (n_bright >= 2 * k)
    neg = off_line & ~ambiguous
    return {'pos': pos, 'neg': neg, 'neg_ambiguous': ambiguous, 'edges': _cells(edges, size, stride).sum(axis=(-2, -1)),
            'size': size, 'stride': stride}


def _lane_patches_impl(image, label_mask, H_road, topview_wh, cfg, rng):
    """lane_patches plus the intermediate top views (used for tagging in prep)."""
    top_img, top_lab, valid = _warp_to_top(image, label_mask, H_road, topview_wh)
    c = _cell_labels(top_img, top_lab, valid, cfg)
    size, stride = c['size'], c['stride']

    pos_idx = np.argwhere(c['pos'])
    max_pos = int(cfg['patches']['max_pos_per_image'])
    if len(pos_idx) > max_pos:      # cap: bounds cache size and keeps lane-dense frames from dominating
        pos_idx = pos_idx[np.sort(rng.choice(len(pos_idx), max_pos, replace=False))]
    neg_idx = np.argwhere(c['neg'])
    n_neg = min(int(cfg['patches']['neg_per_image']), len(neg_idx))
    n_hard = int(round(float(cfg['patches']['hard_neg_frac']) * n_neg))
    e = c['edges'][neg_idx[:, 0], neg_idx[:, 1]] if len(neg_idx) else np.zeros(0)
    # Hard negatives = highest Canny response (shadow borders, cracks, car edges): the clutter the
    # classical candidate step lets through. Random tie-break so flat images do not bias to one corner.
    order = np.lexsort((rng.random(len(neg_idx)), -e))
    hard_sel = [i for i in order[:n_hard] if e[i] > 0]
    rest = np.setdiff1d(np.arange(len(neg_idx)), hard_sel)
    easy_sel = rng.choice(rest, size=min(n_neg - len(hard_sel), len(rest)), replace=False) \
        if len(rest) else np.zeros(0, int)
    neg_pick = np.concatenate([np.asarray(hard_sel, int), np.asarray(easy_sel, int)])

    cells_rc = np.concatenate([pos_idx, neg_idx[neg_pick]]) if len(neg_pick) else pos_idx
    labels = np.concatenate([np.ones(len(pos_idx), np.int64), np.zeros(len(neg_pick), np.int64)])
    hard = np.concatenate([np.zeros(len(pos_idx), np.uint8), np.ones(len(hard_sel), np.uint8),
                           np.zeros(len(neg_pick) - len(hard_sel), np.uint8)])
    win = sliding_window_view(top_img, (size, size), axis=(0, 1))[::stride, ::stride]
    if len(cells_rc):
        x = np.ascontiguousarray(win[cells_rc[:, 0], cells_rc[:, 1]].transpose(0, 2, 3, 1))
    else:
        x = np.zeros((0, size, size, 3), np.uint8)
    return x, labels, hard, {'top_img': top_img, 'top_lab': top_lab, 'valid': valid,
                             'neg_ambiguous': int(c['neg_ambiguous'].sum())}


def lane_patches(image, label_mask, H_road, topview_wh, cfg, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut labeled 32x32 lane / non-lane patches from the top view of one TuSimple frame.

    Inputs: image BGR (image frame), label_mask uint8 0/255 from `rasterize_lanes` (image frame),
    H_road (image -> top view), topview_wh (w, h), cfg (keys lane.patch.size, lane.tophat,
    lane.canny, patches.*), rng (np.random.Generator).
    Output: x (N, 32, 32, 3) uint8 top-view BGR, y (N,) int64 {0, 1}, hard (N,) uint8 (1 = hard
    negative). Positives come first. Cells: sliding_window_view with stride patches.stride; only
    cells fully inside the warped image area are used.
    Positive: on the label line AND >= patches.min_marking_pixels (k) top-hat bright pixels on the
    line, at most patches.max_pos_per_image per frame (random subset). Negative: away from every
    labeled line and with < 2k bright pixels (else probably an unlabeled marking: dropped);
    patches.hard_neg_frac of them by top Canny count.
    """
    x, y, hard, _ = _lane_patches_impl(image, label_mask, H_road, topview_wh, cfg, rng)
    return x, y, hard


# --------------------------------------------------------------------------------------
# BDD100K
# --------------------------------------------------------------------------------------

BDD_COLUMNS = ['image_id', 'x', 'y', 'width', 'height', 'label', 'weather', 'timeofday',
               'scene', 'occluded', 'truncated']


def _load_bdd_frames(labels_json: str) -> list[dict]:
    """det_20 json: a list of frames {name, attributes, labels?}. Missing file -> []."""
    if not os.path.isfile(labels_json):
        log.warning('BDD labels missing: %s', labels_json)
        return []
    with open(labels_json) as fh:
        return json.load(fh)


def _bdd_rows(frames: list[dict], keep) -> pd.DataFrame:
    """Flatten det_20 frames into one row per box (see read_bdd)."""
    keep = None if keep is None else set(keep)
    rows = []
    for fr in frames:
        a = fr.get('attributes') or {}
        for lab in fr.get('labels') or []:       # frames without objects have no 'labels' key
            cat, b = lab.get('category'), lab.get('box2d')
            if b is None or (keep is not None and cat not in keep):
                continue
            la = lab.get('attributes') or {}
            x1, y1, x2, y2 = (float(b[k]) for k in ('x1', 'y1', 'x2', 'y2'))
            rows.append({'image_id': fr['name'], 'x': x1, 'y': y1, 'width': x2 - x1,
                         'height': y2 - y1, 'label': cat, 'weather': a.get('weather', 'undefined'),
                         'timeofday': a.get('timeofday', 'undefined'),
                         'scene': a.get('scene', 'undefined'),
                         'occluded': bool(la.get('occluded', False)),
                         'truncated': bool(la.get('truncated', False))})
    return pd.DataFrame(rows, columns=BDD_COLUMNS)


def read_bdd(labels_json: str, keep=('car', 'bus', 'motorcycle')) -> pd.DataFrame:
    """Read a BDD100K det_20 label file into one row per box.

    Inputs: labels_json path; keep = categories to keep, or None for every category (needed when
    sampling background crops, which must avoid trucks, riders, signs and so on too).
    Output columns: image_id (frame name, e.g. 'b1c66a42-6f7d68ca.jpg'), x, y, width, height
    (image frame px, top-left corner), label, weather, timeofday, scene, occluded, truncated.
    Size filtering (object.min_short_side) is done in `object_crops`, which has the config.
    """
    return _bdd_rows(_load_bdd_frames(labels_json), keep)


def letterbox_crop(image, x, y, w, h, size=64, pad=0.10) -> np.ndarray:
    """Crop a box with context and letterbox it to size x size without distorting aspect.

    Inputs: image BGR (image frame), box x, y, w, h (top-left + size, px), output size, pad
    (fraction of w and h added on each side for context).
    Output: (size, size, 3) uint8. The padded box is resized so its longer side = size and centered;
    the bars and any part of the padded box outside the image are ZEROS (black). Why zeros and not
    border replicate: replicate smears edge pixels into stripes that look like texture (and, at the
    image border, like a vehicle continuing), while a constant bar carries no fake content and is
    identical at train and inference time. The bar shape also leaks box aspect, which is a fair cue
    (bus vs motorcycle) available at inference too. Degenerate boxes give an all-zero crop.
    """
    out = np.zeros((size, size, 3), np.uint8)
    if not all(np.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return out
    x0, y0 = int(np.floor(x - pad * w)), int(np.floor(y - pad * h))
    x1, y1 = int(np.ceil(x + w + pad * w)), int(np.ceil(y + h + pad * h))
    pw, ph = x1 - x0, y1 - y0
    H, W = image.shape[:2]
    canvas = np.zeros((ph, pw, 3), np.uint8)
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = image[iy0:iy1, ix0:ix1]
    scale = size / max(pw, ph)
    nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR   # AREA avoids aliasing on shrink
    small = cv2.resize(canvas, (nw, nh), interpolation=interp)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    return out


def _intersection(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection area of one (x, y, w, h) box with (N, 4) boxes."""
    ax1, ay1, ax2, ay2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    bx1, by1 = boxes[:, 0], boxes[:, 1]
    bx2, by2 = bx1 + boxes[:, 2], by1 + boxes[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    return iw * ih


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one (x, y, w, h) box against (N, 4) boxes."""
    if len(boxes) == 0:
        return np.zeros(0)
    ax1, ay1, ax2, ay2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    bx1, by1 = boxes[:, 0], boxes[:, 1]
    bx2, by2 = bx1 + boxes[:, 2], by1 + boxes[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def _sample_background_boxes(all_boxes: np.ndarray, img_wh, n, min_side, pad, rng,
                             max_iou=0.1, tries=100) -> np.ndarray:
    """Sample up to n (x, y, w, h) boxes whose PADDED extent has IoU < max_iou with every box.

    all_boxes must include every vehicle-like labeled object of the frame (dropped classes too)
    so that a "background" crop is not secretly a truck or rider. Short side is log-uniform in
    [min_side, min(W, H) / 3] (box sizes are roughly log-distributed), aspect in [0.5, 2].
    """
    W, H = img_wh
    hi = max(min_side + 1, min(W, H) / 3)
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        s = float(np.exp(rng.uniform(np.log(min_side), np.log(hi))))
        ar = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        w, h = (s * ar, s) if ar >= 1 else (s, s / ar)
        if w >= W or h >= H:
            continue
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        padded = np.array([x - pad * w, y - pad * h, w * (1 + 2 * pad), h * (1 + 2 * pad)])
        if np.all(_iou(padded, all_boxes) < max_iou):
            out.append([x, y, w, h])
    return np.asarray(out, np.float64).reshape(-1, 4)


# Signs and lights are not vehicles but share their scale and strong edges: ideal hard negatives.
# Every other labeled category (car, bus, motorcycle, truck, bicycle, rider, train, other vehicle,
# pedestrian, ...) is excluded from background so a "background" crop is never secretly a vehicle.
HARD_BG_CATEGORIES = ('traffic sign', 'traffic light')
KIND_POS, KIND_HARD_BG, KIND_BG = 0, 1, 2


def _object_crops_impl(image, boxes_df, cfg, rng):
    """object_crops plus per crop: source row in boxes_df (-1 for random background) and kind
    (KIND_POS, KIND_HARD_BG, KIND_BG)."""
    oc = cfg['object']
    classes, size, pad = list(oc['classes']), int(oc['crop']), float(oc['pad'])
    min_side = float(oc['min_short_side'])
    df = boxes_df.reset_index(drop=True)
    big = np.minimum(df['width'], df['height']) >= min_side
    is_pos = df['label'].isin(classes[1:]) & big
    if 'use' in df.columns:        # prep marks the rows that survived the car cap
        is_pos &= df['use'].astype(bool)
    is_hard = (df['label'].isin(HARD_BG_CATEGORIES) & big).to_numpy()
    excl = df.loc[~df['label'].isin(HARD_BG_CATEGORIES), ['x', 'y', 'width', 'height']]
    excl = excl.to_numpy(np.float64)
    crops, labels, rows, kinds = [], [], [], []

    def add(box, label, row, kind):
        crops.append(letterbox_crop(image, *box, size=size, pad=pad))
        labels.append(label)
        rows.append(row)
        kinds.append(kind)

    for i in np.flatnonzero(is_pos.to_numpy()):
        r = df.iloc[i]
        add((r['x'], r['y'], r['width'], r['height']), classes.index(r['label']), i, KIND_POS)
    # Hard background: padded sign/light boxes. IoU is the wrong test here: a small sign in front of
    # a bus has tiny IoU with the bus but its crop is mostly bus. So require that vehicle-like
    # boxes cover < 10% of the padded crop area.
    hard_rows = rng.permutation(np.flatnonzero(is_hard))
    n_hard = 0
    for i in hard_rows:
        if n_hard >= int(oc['hard_bg_per_image']):
            break
        r = df.iloc[i]
        box = (r['x'], r['y'], r['width'], r['height'])
        padded = np.array([box[0] - pad * box[2], box[1] - pad * box[3],
                           box[2] * (1 + 2 * pad), box[3] * (1 + 2 * pad)])
        covered = _intersection(padded, excl).sum() / max(padded[2] * padded[3], 1e-9) \
            if len(excl) else 0.0
        if covered < 0.1:
            add(box, 0, i, KIND_HARD_BG)
            n_hard += 1
    H, W = image.shape[:2]
    for bb in _sample_background_boxes(excl, (W, H), int(oc['background_per_image']),
                                       min_side, pad, rng):
        add(tuple(bb), 0, -1, KIND_BG)
    x = np.stack(crops) if crops else np.zeros((0, size, size, 3), np.uint8)
    return x, np.asarray(labels, np.int64), np.asarray(rows, np.int64), np.asarray(kinds, np.int64)


def object_crops(image, boxes_df, cfg, rng) -> tuple[np.ndarray, np.ndarray]:
    """Letterboxed object crops and background crops for one image.

    Inputs: image BGR; boxes_df = ALL boxes of this image (every category, from
    read_bdd(keep=None)) with columns x, y, width, height, label and optionally a bool 'use'
    column (rows with use=False are not cropped but still block background sampling);
    cfg keys object.classes, crop, pad, min_short_side, background_per_image, hard_bg_per_image;
    rng. Output: crops (N, 64, 64, 3) uint8, labels (N,) int64 in CLASSES order, in this order:
    1) positives: kept classes with short side >= min_short_side;
    2) up to hard_bg_per_image HARD background crops centered on traffic sign / traffic light
       boxes (same padding, letterbox and min size rule; skipped if vehicle-like boxes cover
       >= 10% of the padded crop);
    3) background_per_image random crops whose padded box has IoU < 0.1 with every non-sign,
       non-light box. Partly visible vehicles are never used as background (ambiguous label).
    """
    x, y, _, _ = _object_crops_impl(image, boxes_df, cfg, rng)
    return x, y


# --------------------------------------------------------------------------------------
# Difficulty tags
# --------------------------------------------------------------------------------------

def load_tag_overrides(path: str = 'annotations/tags.csv') -> dict:
    """Manual tags from a CSV with columns image_id, tag. Missing file -> {}."""
    if not os.path.isfile(path):
        return {}
    df = pd.read_csv(path, dtype=str)
    df = df[df['tag'].isin(TAGS)]
    return dict(zip(df['image_id'], df['tag']))


def tag_stats(image, roi=None, label_mask=None, cfg=None) -> dict:
    """Image statistics behind the TuSimple tag HEURISTIC.

    Inputs: image BGR (prep passes the top view, so the road region is the whole frame), roi uint8
    mask of pixels to consider (None = all), label_mask (same frame, 0/255) or None, cfg for the
    top-hat parameters (None = ksize 15, thresh 20).
    Output: {'median_gray', 'dark_frac' (share of ROI darker than SHADOW_REL x median),
    'marking_frac' (share of label pixels that are top-hat bright; nan without labels)}.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi_b = np.ones(gray.shape, bool) if roi is None else roi > 0
    vals = gray[roi_b]
    if vals.size == 0:
        return {'median_gray': np.nan, 'dark_frac': np.nan, 'marking_frac': np.nan}
    med = float(np.median(vals))
    dark = float(np.mean(vals < SHADOW_REL * med))
    mfrac = np.nan
    if label_mask is not None and (label_mask > 0).any():
        c = cfg or {'lane': {'tophat': {'ksize': 15, 'thresh': 20}}}
        bright = _tophat_bright(gray, c)
        lab = (label_mask > 0) & roi_b
        mfrac = float(bright[lab].mean()) if lab.any() else np.nan
    return {'median_gray': med, 'dark_frac': dark, 'marking_frac': mfrac}


def difficulty_tag(source: str, attrs: dict | None = None, stats: dict | None = None,
                   image_id: str | None = None, overrides: dict | None = None) -> str:
    """One difficulty tag in ('easy', 'shadow', 'night', 'faded', 'occluded').

    A manual tag in `overrides` (image_id -> tag, see load_tag_overrides) always wins.
    source='bdd': attrs = {'timeofday', 'weather', 'occluded'} from the det_20 labels.
      night -> 'night'; else occluded box -> 'occluded'; else 'easy'. BDD weather has no tag in
      the fixed vocabulary, so it is not used for the tag (it stays available in the data).
    source='tusimple': HEURISTIC from `tag_stats` (TuSimple has no condition attributes), checked in
      order: median road gray < NIGHT_MEDIAN_GRAY -> 'night'; dark_frac > SHADOW_FRAC -> 'shadow';
      marking_frac < FADED_FRAC -> 'faded'; else 'easy'. These are image statistics, not
      annotations: report them as heuristic tags and spot-check a sample by eye.
    """
    if overrides and image_id in overrides:
        return overrides[image_id]
    if source == 'bdd':
        a = attrs or {}
        if a.get('timeofday') == 'night':
            return 'night'
        if bool(a.get('occluded', False)):
            return 'occluded'
        return 'easy'
    s = stats or {}
    if np.isfinite(s.get('median_gray', np.nan)) and s['median_gray'] < NIGHT_MEDIAN_GRAY:
        return 'night'
    if np.isfinite(s.get('dark_frac', np.nan)) and s['dark_frac'] > SHADOW_FRAC:
        return 'shadow'
    if np.isfinite(s.get('marking_frac', np.nan)) and s['marking_frac'] < FADED_FRAC:
        return 'faded'
    return 'easy'


# --------------------------------------------------------------------------------------
# Cache I/O
# --------------------------------------------------------------------------------------

def save_npz(path, **arrays) -> None:
    """np.savez_compressed with parent folders created. uint8 images compress well."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path) -> dict:
    """Load every array of an .npz into a plain dict (no pickle: str arrays are numpy unicode)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------------------
# Prep (main.py prep)
# --------------------------------------------------------------------------------------

def _image_seed(seed: int, image_id: str) -> list[int]:
    """Per-image RNG seed from the global seed and the id, so results do not depend on worker order."""
    return [int(seed), zlib.crc32(image_id.encode())]


def _pool(workers: int | None):
    """One process pool for the whole prep (spawning costs seconds per pool on macOS).

    workers=0 gives a null context: jobs then run in-process, which is what tests and debugging
    want. None = all cores but one.
    """
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    return contextlib.nullcontext(None) if workers == 0 else ProcessPoolExecutor(workers)


def _run_jobs(fn, jobs: list, ex) -> list:
    """Map fn over jobs on executor `ex` (None = serial), results in job order."""
    if ex is None or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    chunk = max(1, len(jobs) // (8 * (os.cpu_count() or 2)))
    return list(ex.map(fn, jobs, chunksize=chunk))


def _load_camera_h(path: str):
    """H_road and topview_wh from the camera yaml (same math as rsa.lanes.road_homography)."""
    with open(path) as fh:
        cam = yaml.safe_load(fh)
    H = cv2.getPerspectiveTransform(np.float32(cam['src']), np.float32(cam['dst']))
    return H.astype(np.float64), tuple(int(v) for v in cam['topview_wh']), cam


def _tusimple_job(job: dict) -> dict:
    """Worker: one TuSimple frame -> patches + tag stats, or a failure status."""
    try:
        img = cv2.imread(job['path'], cv2.IMREAD_COLOR)
        if img is None:
            return {'status': 'failed', 'reason': 'unreadable', 'image_id': job['image_id']}
        if img.shape[:2] != tuple(job['image_hw']):
            # H_road was picked for 1280x720; another size would put patches in the wrong place.
            return {'status': 'failed', 'reason': 'size', 'image_id': job['image_id']}
        cfg = job['cfg']
        lab = rasterize_lanes(job['lanes'], job['h_samples'], img.shape[:2],
                              cfg['patches']['label_thickness'])
        rng = np.random.default_rng(job['seed'])
        x, y, hard, top = _lane_patches_impl(img, lab, job['H'], job['topview_wh'], cfg, rng)
        stats = tag_stats(top['top_img'], top['valid'], top['top_lab'], cfg)
        return {'status': 'ok', 'image_id': job['image_id'], 'x': x, 'y': y, 'hard': hard,
                'stats': stats, 'neg_ambiguous': top['neg_ambiguous']}
    except Exception as e:  # noqa: BLE001  one bad frame must not stop prep; reason is logged
        return {'status': 'failed', 'reason': f'error: {type(e).__name__}: {e}',
                'image_id': job['image_id']}


def prep_tusimple(cfg: dict, workers: int | None = None) -> dict:
    """Build TuSimple splits, lane patch caches, heuristic tags and counts.

    Splits: the official train label files are split into train/val by recording block
    (tusimple_groups: splits.block_size consecutive clips of one drive per group; GroupShuffleSplit,
    85/15 of blocks, seed cfg.seed); the official test labels stay the lane test
    set untouched, so lane results are comparable with the benchmark and no test clip is ever
    tuned on. Writes splits/tusimple_{train,val,test}.txt, cache/lane_patches_{split}.npz
    (x, y, src, hard), cache/tusimple_tags.csv (image_id, split, tag, tag_source, stats) and
    cache/lane_counts.json (true per-split counts incl. failures). Returns the counts dict.
    """
    p = cfg['paths']
    root, cache, split_dir = p['tusimple_root'], p['cache'], p['splits']
    seed = int(cfg['seed'])
    H, topview_wh, cam = _load_camera_h(cfg['camera'])
    image_hw = (int(cam.get('image_wh', [1280, 720])[1]), int(cam.get('image_wh', [1280, 720])[0]))

    df_tr = read_tusimple(root, p['tusimple_train_labels'])
    df_te = read_tusimple(root, p['tusimple_test_labels'])
    # Labeled frames whose image was never downloaded (e.g. a partial mirror) are NOT part of the
    # dataset: drop them before splitting, so they cannot appear as "failed inputs" in the test set.
    # This is different from an image that exists but cannot be decoded, which is a real failure.
    n_lab = {'train': len(df_tr), 'test': len(df_te)}
    df_tr = df_tr[df_tr['path'].map(os.path.exists)].reset_index(drop=True)
    df_te = df_te[df_te['path'].map(os.path.exists)].reset_index(drop=True)
    log.info('tusimple labeled frames with an image on disk: train %d/%d, test %d/%d',
             len(df_tr), n_lab['train'], len(df_te), n_lab['test'])
    # Splits are made on ids BEFORE any patch is cut, so no patch can cross a split boundary.
    df_tr['block_id'] = tusimple_groups(df_tr, cfg['splits']['block_size'])
    s = make_splits(df_tr, 'block_id', seed, fracs=(0.85, 0.15, 0.0))
    splits = {'train': s['train'], 'val': s['val'], 'test': sorted(df_te['image_id'].tolist())}
    write_splits(splits, split_dir, 'tusimple')

    df_all = pd.concat([df_tr, df_te], ignore_index=True).drop_duplicates('image_id')
    df_all = df_all.set_index('image_id')
    overrides = load_tag_overrides(os.path.join('annotations', 'tags.csv'))
    counts, tag_rows = {}, []
    with _pool(workers) as ex:
        for name in SPLIT_NAMES:
            ids = splits[name]
            jobs = [{'path': df_all.at[i, 'path'], 'image_id': i, 'lanes': df_all.at[i, 'lanes'],
                     'h_samples': df_all.at[i, 'h_samples'], 'H': H, 'topview_wh': topview_wh,
                     'image_hw': image_hw, 'cfg': cfg, 'seed': _image_seed(seed, i)} for i in ids]
            # Save each split as soon as it is done, so only one split's patches sit in memory.
            res = _run_jobs(_tusimple_job, jobs, ex)
            ok = [r for r in res if r['status'] == 'ok']
            xs = [r['x'] for r in ok]
            size = int(cfg['lane']['patch']['size'])
            x = np.concatenate(xs) if xs else np.zeros((0, size, size, 3), np.uint8)
            y = np.concatenate([r['y'] for r in ok]) if ok else np.zeros(0, np.int64)
            hard = np.concatenate([r['hard'] for r in ok]) if ok else np.zeros(0, np.uint8)
            src = np.concatenate([np.full(len(r['y']), r['image_id']) for r in ok]) if ok \
                else np.zeros(0, '<U1')
            save_npz(os.path.join(cache, f'lane_patches_{name}.npz'), x=x, y=y, src=src, hard=hard)
            tags = Counter()
            for r in ok:
                tag = difficulty_tag('tusimple', stats=r['stats'], image_id=r['image_id'],
                                     overrides=overrides)
                tags[tag] += 1
                tag_rows.append({'image_id': r['image_id'], 'split': name, 'tag': tag,
                                 'tag_source': 'manual' if r['image_id'] in overrides else 'heuristic',
                                 **r['stats']})
            counts[name] = {'n_images': len(ids), 'n_ok': len(ok), 'n_failed': len(res) - len(ok),
                            'failed_reasons': dict(Counter(r['reason'] for r in res
                                                           if r['status'] != 'ok')),
                            'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum()),
                            'n_hard': int(hard.sum()),
                            'neg_ambiguous_dropped': int(sum(r['neg_ambiguous'] for r in ok)),
                            'tags': dict(tags),
                            'n_clips': int(df_all.loc[ids, 'clip_id'].nunique()) if ids else 0}
            log.info('tusimple %s: %s', name, counts[name])
    counts['label_file_issues'] = {'bad_lines': int(df_tr.attrs['n_bad_lines'] +
                                                    df_te.attrs['n_bad_lines']),
                                   'missing': df_tr.attrs['missing_label_files'] +
                                   df_te.attrs['missing_label_files']}
    pd.DataFrame(tag_rows).to_csv(os.path.join(cache, 'tusimple_tags.csv'), index=False)
    with open(os.path.join(cache, 'lane_counts.json'), 'w') as fh:
        json.dump(counts, fh, indent=2)
    return counts


def _bdd_job(job: dict) -> dict:
    """Worker: one BDD image -> object + background crops with per-crop tags."""
    try:
        img = cv2.imread(job['path'], cv2.IMREAD_COLOR)
        if img is None:
            return {'status': 'failed', 'reason': 'unreadable', 'image_id': job['image_id']}
        boxes = pd.DataFrame(job['boxes'])
        rng = np.random.default_rng(job['seed'])
        x, y, rows, kinds = _object_crops_impl(img, boxes, job['cfg'], rng)
        a = job['attrs']
        tags = [difficulty_tag('bdd', attrs={**a, 'occluded': bool(boxes.at[r, 'occluded'])
                                             if k == KIND_POS else False})
                for r, k in zip(rows, kinds)]
        return {'status': 'ok', 'image_id': job['image_id'], 'x': x, 'y': y, 'tag': tags,
                'kind': kinds}
    except Exception as e:  # noqa: BLE001  one bad image must not stop prep; reason is logged
        return {'status': 'failed', 'reason': f'error: {type(e).__name__}: {e}',
                'image_id': job['image_id']}


def prep_bdd(cfg: dict, workers: int | None = None) -> dict:
    """Build BDD100K splits, object crop caches and counts.

    Splits: official train -> train; the official val set is the pool for val and test, split
    50/50 by image name (GroupShuffleSplit with group = image_id; every BDD image comes from a
    different video, so an image is already a recording). The official BDD test set has no public
    labels, which is why val is split. Splits are written before any crop is cut.
    Crops: kept classes with short side >= object.min_short_side; cars are capped at
    object.car_cap per split (random, seeded) to limit imbalance, true counts are logged before the
    cap. Only images that contribute at least one positive crop are decoded; each gives up to
    object.hard_bg_per_image sign/light crops and object.background_per_image random crops
    (counted separately as background_hard / background_random).
    Writes splits/bdd_{split}.txt, cache/object_crops_{split}.npz (x, y, src, tag) and
    cache/object_counts.json. Returns the counts dict.
    """
    p = cfg['paths']
    cache, split_dir, seed = p['cache'], p['splits'], int(cfg['seed'])
    frames = {'train': _load_bdd_frames(p['bdd_labels']['train']),
              'val': _load_bdd_frames(p['bdd_labels']['val'])}
    pool = pd.DataFrame({'image_id': [f['name'] for f in frames['val']]})
    s = make_splits(pool, 'image_id', seed, fracs=(0.0, 0.5, 0.5))
    splits = {'train': sorted(f['name'] for f in frames['train']), 'val': s['val'], 'test': s['test']}
    write_splits(splits, split_dir, 'bdd')

    # image_id -> (official folder, frame attributes); all boxes of every category for background.
    where, attrs, box_parts = {}, {}, []
    for off in ('train', 'val'):
        for f in frames[off]:
            where[f['name']] = off
            attrs[f['name']] = {k: (f.get('attributes') or {}).get(k, 'undefined')
                                for k in ('weather', 'timeofday', 'scene')}
        box_parts.append(_bdd_rows(frames[off], keep=None))
    boxes = pd.concat(box_parts, ignore_index=True)
    rng = np.random.default_rng(seed)
    counts = {}
    with _pool(workers) as ex:
        for name in SPLIT_NAMES:
            counts[name] = _bdd_split(name, splits[name], boxes, where, attrs, cfg, rng, ex)
    with open(os.path.join(cache, 'object_counts.json'), 'w') as fh:
        json.dump(counts, fh, indent=2)
    return counts


def _bdd_split(name, split_ids, boxes, where, attrs, cfg, rng, ex) -> dict:
    """Crop one BDD split (positives after size filter and car cap, plus backgrounds), save it."""
    p, oc = cfg['paths'], cfg['object']
    classes, seed, cache = list(oc['classes']), int(cfg['seed']), p['cache']
    ids = set(split_ids)
    b = boxes[boxes['image_id'].isin(ids)].copy()
    kept = b['label'].isin(classes[1:])
    big = np.minimum(b['width'], b['height']) >= float(oc['min_short_side'])
    b['use'] = kept & big
    true_counts = b.loc[b['use'], 'label'].value_counts().to_dict()
    dropped_small = b.loc[kept & ~big, 'label'].value_counts().to_dict()
    car_rows = np.flatnonzero((b['use'] & (b['label'] == 'car')).to_numpy())
    cap = int(oc['car_cap'])
    if len(car_rows) > cap:
        drop = rng.choice(car_rows, len(car_rows) - cap, replace=False)
        b.iloc[drop, b.columns.get_loc('use')] = False
    img_ids = sorted(b.loc[b['use'], 'image_id'].unique())
    groups = dict(tuple(b.groupby('image_id')))
    jobs = [{'path': os.path.join(p['bdd_images'], where[i], i), 'image_id': i,
             'boxes': groups[i].reset_index(drop=True).to_dict('list'), 'attrs': attrs[i],
             'cfg': cfg, 'seed': _image_seed(seed, i)} for i in img_ids]
    res = _run_jobs(_bdd_job, jobs, ex)
    ok = [r for r in res if r['status'] == 'ok' and len(r['y'])]
    size = int(oc['crop'])
    x = np.concatenate([r['x'] for r in ok]) if ok else np.zeros((0, size, size, 3), np.uint8)
    y = np.concatenate([r['y'] for r in ok]) if ok else np.zeros(0, np.int64)
    src = np.concatenate([np.full(len(r['y']), r['image_id']) for r in ok]) if ok \
        else np.zeros(0, '<U1')
    tag = np.concatenate([np.asarray(r['tag'], str) for r in ok]) if ok else np.zeros(0, '<U1')
    save_npz(os.path.join(cache, f'object_crops_{name}.npz'), x=x, y=y, src=src, tag=tag)
    counts = {'n_images_in_split': len(ids), 'n_images_cropped': len(jobs),
              'n_failed': sum(r['status'] != 'ok' for r in res),
              'failed_reasons': dict(Counter(r['reason'] for r in res if r['status'] != 'ok')),
              'true_counts': {c: int(true_counts.get(c, 0)) for c in classes[1:]},
              'dropped_small': {c: int(dropped_small.get(c, 0)) for c in classes[1:]},
              'saved_counts': {c: int((y == k).sum()) for k, c in enumerate(classes)},
              'background_hard': int(sum((r['kind'] == KIND_HARD_BG).sum() for r in ok)),
              'background_random': int(sum((r['kind'] == KIND_BG).sum() for r in ok)),
              'tags': dict(Counter(tag.tolist()))}
    log.info('bdd %s: %s', name, counts)
    return counts
