"""Performance by challenge type and difficulty level (easy / moderate / difficult), plus run details.

The course brief asks for results "by challenge type and difficulty (easy, moderate, difficult) as well as
overall", with challenge counts, image resolution, processing time and hardware. This tool adds that
breakdown WITHOUT retraining or re-running any experiment:

1. Lanes (TuSimple test, frame 20, 2,782 images). Per-image features from the ground-truth labels only
   (GT straight-line residual = curvature, number of labeled lanes, ego boundaries labeled near the
   bottom, the E7 lane-change / crossing flag) plus the existing heuristic tag (cache/tusimple_tags.csv).
   Levels follow configs/challenge_levels.yaml, which was written before any result was joined. Then the
   existing per-image results of E1 (classical, cnn, cnn_soft), the E1 nearest-centre ablation, E1b
   (cnn_quad, cnn_temporal, cnn_quad_temporal, classical_temporal) and E7 (cnn, cnn_hyst, cnn_temporal)
   are scored per level and per tag, with paired bootstrap CIs (rsa.evaluate.paired_bootstrap_ci).
2. Objects (BDD100K test crops, 7,731). cache/object_crops_test.npz stores only the image name per crop
   (src), not the box. The crop order is deterministic (rsa.data.prep_bdd / _bdd_split /
   _object_crops_impl: global rng for the car cap over train, val, test; per-image rng for hard and
   random backgrounds), so it is reproduced here and checked crop by crop (label, tag, and pixels when
   the images are on disk). The replica (_replica_* below) mirrors rsa/data.py and lives in this tool
   because rsa/ must not be edited. Then the existing weights predict the test crops (CPU, no
   training): E2 dense vs CNN, E3 aug vs no-aug, and the deployed model (no-aug + E5 bias + E6
   temperature), 3 seeds each, mean and seed std per group.
3. Run details: resolutions, hardware and timings collected from runs/*/metrics*, runtime files and
   meta.json, written to runs/run_details.md.

Outputs: runs/challenges/{metrics.md, metrics.json, lane_levels.csv, lane_by_group.csv,
lane_contrasts.csv, e7_by_group.csv, e7_contrasts.csv, object_crops_join.csv, object_predictions.csv,
object_by_group.csv, object_contrasts.csv}, runs/run_details.md.
No network. Usage: .venv/bin/python tools/challenge_breakdown.py [--no-pixel-check] [--no-gradcam-timing]
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rsa import data, evaluate  # noqa: E402

OUT = os.path.join('runs', 'challenges')
LEVELS = ('easy', 'moderate', 'difficult')
RULES = 'configs/challenge_levels.yaml'
BS = {'n_resamples': 10000, 'seed': 0, 'confidence': 0.95}


def _fmt(v, f='.3f'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return 'nan'
    return format(v, f) if isinstance(v, (float, np.floating)) else str(v)


def _ci(r, f='.2f'):
    return f"{_fmt(r['mean'], f)} [{_fmt(r['low'], f)}, {_fmt(r['high'], f)}]"


# ======================================================================================
# 1. Lanes
# ======================================================================================

def line_residual_px(xs, ys):
    """Max |residual| of a least-squares straight line x = a*y + b through the finite GT points; nan if < 3."""
    ok = np.isfinite(xs)
    if ok.sum() < 3:
        return np.nan
    a, b = np.polyfit(ys[ok], xs[ok], 1)
    return float(np.max(np.abs(xs[ok] - (a * ys[ok] + b))))


def lane_features(rules) -> pd.DataFrame:
    """Per test image: GT-only features and the level. Uses NO prediction column of any run."""
    lr = rules['lanes']
    cfg = yaml.safe_load(open('configs/E1.yaml'))
    p = cfg['paths']
    df = data.read_tusimple(p['tusimple_root'], p['tusimple_test_labels'])
    tags = pd.read_csv('cache/tusimple_tags.csv')
    tags = dict(zip(tags.loc[tags['split'] == 'test', 'image_id'], tags.loc[tags['split'] == 'test', 'tag']))
    rows_eval = np.asarray(lr['eval_rows'], float)
    bottom = [list(lr['eval_rows']).index(y) for y in lr['bottom_rows']]
    # GT offset only (columns written from the labels in rsa.ldw); crossing as in E7.
    e7 = pd.read_csv('runs/E7/per_image.csv', usecols=['image_id', 'gt_offset_m'])
    gt_off = dict(zip(e7['image_id'], e7['gt_offset_m']))
    recs = []
    for r in df.itertuples():
        if r.image_id not in tags:
            continue
        gt = data.ego_ground_truth(r.lanes, r.h_samples, 1280, rows_eval)
        n_lanes = int(sum(np.isfinite(np.asarray(l, float)).sum() >= 2 for l in r.lanes))
        sides = [s for s in ('left', 'right') if np.isfinite(gt[s]).any()]
        bottom_ok = all(np.isfinite(gt[s][bottom]).all() for s in ('left', 'right'))
        curv = [line_residual_px(gt[s], rows_eval) for s in ('left', 'right')]
        curv = float(np.nanmax(curv)) if np.isfinite(curv).any() else np.nan
        off = gt_off.get(r.image_id, np.nan)
        crossing = bool(np.isfinite(off) and abs(off) >= lr['crossing_frac'] * lr['lane_width_m'])
        recs.append({'image_id': r.image_id, 'tag': tags[r.image_id], 'n_lanes': n_lanes,
                     'n_ego_sides': len(sides), 'ego_bottom_complete': bottom_ok,
                     'curvature_px': curv, 'gt_offset_m': off, 'crossing': crossing})
    f = pd.DataFrame(recs).sort_values('image_id').reset_index(drop=True)
    lo, hi = lr['curvature_low_px'], lr['curvature_high_px']
    f['curvature_bin'] = np.where(f['curvature_px'] >= hi, 'high',
                                  np.where(f['curvature_px'] <= lo, 'low',
                                           np.where(f['curvature_px'].notna(), 'medium', 'unknown')))
    hard = (f['tag'].isin(lr['difficult_tags']) | (f['curvature_px'] >= hi) | f['crossing']
            | (f['n_ego_sides'] < 2))
    easy = (~hard & (f['tag'] == 'easy') & (f['curvature_px'] <= lo) & f['ego_bottom_complete'])
    f['level'] = np.where(hard, 'difficult', np.where(easy, 'easy', 'moderate'))
    # Which rule made an image difficult (several can apply), for the challenge-count table.
    f['why_difficult'] = [
        ';'.join(k for k, c in (('tag:' + t, t in lr['difficult_tags']), ('high_curvature', cv >= hi),
                                ('crossing', cr), ('one_ego_side', ns < 2)) if c)
        for t, cv, cr, ns in zip(f['tag'], f['curvature_px'].fillna(-1), f['crossing'], f['n_ego_sides'])]
    f['n_lanes_bin'] = f['n_lanes'].clip(upper=5).astype(str).replace({'5': '5+'})
    return f


def lane_arm_frames():
    """{arm: DataFrame(image_id, valid, mae)} from the existing per-image files."""
    e1 = pd.read_csv('runs/E1/per_image.csv')
    e1b = pd.read_csv('runs/E1b/per_image.csv')
    nc = pd.read_csv('runs/E1_ablation_nearest_center/per_image.csv')
    arms, checks = {}, {}

    def take(d, arm, name):
        return d[['image_id', f'valid_{arm}', f'mae_{arm}']].rename(
            columns={f'valid_{arm}': 'valid', f'mae_{arm}': 'mae'}).assign(arm=name)

    for a in ('classical', 'cnn', 'cnn_soft'):
        arms[a] = take(e1, a, a)
    for a in ('cnn_quad', 'cnn_temporal', 'cnn_quad_temporal', 'classical_temporal'):
        arms[a] = take(e1b, a, a)
    for a in ('classical', 'cnn'):
        if f'valid_{a}' in nc.columns:
            arms[f'nearest_centre_{a}'] = take(nc, a, f'nearest_centre_{a}')
    # E1b says its classical / cnn arms reproduce E1 image for image: check it here too.
    for a in ('classical', 'cnn'):
        m = e1[['image_id', f'mae_{a}', f'valid_{a}']].merge(
            e1b[['image_id', f'mae_{a}', f'valid_{a}']], on='image_id', suffixes=('_e1', '_e1b'))
        same = (np.isclose(m[f'mae_{a}_e1'], m[f'mae_{a}_e1b'], equal_nan=True)
                & (m[f'valid_{a}_e1'] == m[f'valid_{a}_e1b']))
        checks[f'E1b_{a}_reproduces_E1'] = {'n': int(len(m)), 'n_mismatch': int((~same).sum())}
    for a in arms:
        arms[a]['valid'] = arms[a]['valid'].astype(bool)
    return arms, checks


ARM_ORDER = ['classical', 'cnn', 'cnn_soft', 'cnn_quad', 'cnn_temporal', 'cnn_quad_temporal',
             'classical_temporal', 'nearest_centre_classical', 'nearest_centre_cnn']
LANE_CONTRASTS = [('cnn', 'classical', 'E1: CNN filter vs classical'),
                  ('cnn_temporal', 'cnn', 'E1b: temporal vs single frame (CNN)'),
                  ('cnn_temporal', 'classical_temporal', 'E1b: CNN contribution under smoothing'),
                  ('nearest_centre_cnn', 'nearest_centre_classical', 'E1 ablation (weak picker): CNN vs classical')]
GROUP_COLS_LANE = [('level', LEVELS), ('tag', evaluate.TAG_ORDER), ('curvature_bin', ('low', 'medium', 'high', 'unknown')),
                   ('crossing', (False, True)), ('ego_bottom_complete', (True, False)),
                   ('n_lanes_bin', ('2', '3', '4', '5+')), ('n_ego_sides', (2, 1, 0))]


def _groups(feat, cols):
    yield 'overall', 'all', np.ones(len(feat), bool)
    for col, order in cols:
        vals = list(order) + sorted(set(feat[col].unique()) - set(order), key=str)
        for v in vals:
            m = (feat[col] == v).to_numpy()
            if m.any():
                yield col, str(v), m


def lane_tables(feat, arms):
    rows = []
    merged = {a: feat[['image_id']].merge(d, on='image_id', how='left') for a, d in arms.items()}
    for a, d in merged.items():
        if d['valid'].isna().any():
            raise RuntimeError(f'{a}: image ids do not match the test labels')
    for gcol, gval, m in _groups(feat, GROUP_COLS_LANE):
        for a in [x for x in ARM_ORDER if x in merged]:
            d = merged[a][m]
            v = d['valid'].astype(bool)
            rows.append({'group_type': gcol, 'group': gval, 'arm': a, 'n': int(m.sum()),
                         'n_valid': int(v.sum()), 'valid_fraction': float(v.mean()),
                         'mae_valid': float(d.loc[v, 'mae'].mean()) if v.any() else np.nan,
                         'median_mae_valid': float(d.loc[v, 'mae'].median()) if v.any() else np.nan})
    by_group = pd.DataFrame(rows)
    crow = []
    for gcol, gval, m in _groups(feat, [('level', LEVELS), ('tag', evaluate.TAG_ORDER)]):
        for b, a, label in LANE_CONTRASTS:
            if a not in merged or b not in merged:
                continue
            da, db = merged[a][m].reset_index(drop=True), merged[b][m].reset_index(drop=True)
            both = (da['valid'].astype(bool) & db['valid'].astype(bool)).to_numpy()
            r_mae = evaluate.paired_bootstrap_ci((db['mae'] - da['mae']).to_numpy()[both], **BS)
            r_val = evaluate.paired_bootstrap_ci(db['valid'].astype(int).to_numpy() - da['valid'].astype(int).to_numpy(), **BS)
            crow.append({'group_type': gcol, 'group': gval, 'contrast': f'{b} - {a}', 'label': label,
                         'n': int(m.sum()), 'n_both_valid': int(both.sum()),
                         'mae_diff': r_mae['mean'], 'mae_low': r_mae['low'], 'mae_high': r_mae['high'],
                         'mae_method': r_mae['method'],
                         'valid_diff': r_val['mean'], 'valid_low': r_val['low'], 'valid_high': r_val['high']})
    return by_group, pd.DataFrame(crow)


E7_ARMS = ('cnn', 'cnn_hyst', 'cnn_temporal')


def e7_tables(feat):
    from rsa.ldw import warning_metrics
    e7 = pd.read_csv('runs/E7/per_image.csv')
    n_cross_diff = int((feat.set_index('image_id')['crossing'] != e7.set_index('image_id')['crossing']
                        .reindex(feat['image_id']).fillna(False).astype(bool)).sum())
    if n_cross_diff:
        raise RuntimeError(f'crossing flag differs from runs/E7 on {n_cross_diff} images')
    d = feat.merge(e7.drop(columns=['gt_offset_m', 'crossing']), on='image_id', how='left')
    d = d[d['gt_offset_m'].notna()].reset_index(drop=True)      # E7 scores frames with a GT offset
    rows, crow = [], []
    for gcol, gval, m in _groups(d, [('level', LEVELS), ('tag', evaluate.TAG_ORDER), ('crossing', (False, True))]):
        s = d[m]
        for a in E7_ARMS:
            err = s[f'abs_err_m_{a}']
            wm = warning_metrics(s[f'warning_{a}'].fillna(0), s['gt_warning'])
            rows.append({'group_type': gcol, 'group': gval, 'arm': a, 'n_gt': int(len(s)),
                         'coverage': float(s[f'offset_m_{a}'].notna().mean()),
                         'offset_mae_m': float(err.mean()), 'offset_median_m': float(err.median()),
                         'accuracy': wm['accuracy'], 'warning_f1': wm['f1'], 'n_gt_warn': wm['n_gt_pos']})
        diff = (s['abs_err_m_cnn_temporal'] - s['abs_err_m_cnn']).to_numpy()
        r = evaluate.paired_bootstrap_ci(diff[np.isfinite(diff)], **BS)
        rc = evaluate.paired_bootstrap_ci(s['correct_cnn_temporal'].astype(float).to_numpy()
                                          - s['correct_cnn'].astype(float).to_numpy(), **BS)
        crow.append({'group_type': gcol, 'group': gval, 'contrast': 'cnn_temporal - cnn', 'n': int(len(s)),
                     'abs_err_m_diff': r['mean'], 'low': r['low'], 'high': r['high'],
                     'accuracy_diff': rc['mean'], 'acc_low': rc['low'], 'acc_high': rc['high']})
    return pd.DataFrame(rows), pd.DataFrame(crow)


# ======================================================================================
# 2. Objects: reproduce the crop order of rsa.data.prep_bdd and join crops to boxes
# ======================================================================================

def _replica_crop_plan(image, boxes_df, cfg, rng, img_wh):
    """Mirror of rsa.data._object_crops_impl that also returns each crop's box and metadata.

    Same order (positives, hard backgrounds, random backgrounds) and the same rng calls in the same
    order, so the per-image rng gives the same boxes. image may be None (no pixels, boxes only)."""
    oc = cfg['object']
    classes, size, pad = list(oc['classes']), int(oc['crop']), float(oc['pad'])
    min_side = float(oc['min_short_side'])
    df = boxes_df.reset_index(drop=True)
    big = np.minimum(df['width'], df['height']) >= min_side
    is_pos = df['label'].isin(classes[1:]) & big
    if 'use' in df.columns:
        is_pos &= df['use'].astype(bool)
    is_hard = (df['label'].isin(data.HARD_BG_CATEGORIES) & big).to_numpy()
    excl = df.loc[~df['label'].isin(data.HARD_BG_CATEGORIES), ['x', 'y', 'width', 'height']].to_numpy(np.float64)
    plan = []
    for i in np.flatnonzero(is_pos.to_numpy()):
        r = df.iloc[i]
        plan.append({'kind': 'object', 'label': classes.index(r['label']), 'box': (r['x'], r['y'], r['width'], r['height']),
                     'occluded': bool(r['occluded']), 'truncated': bool(r['truncated']), 'category': r['label']})
    hard_rows = rng.permutation(np.flatnonzero(is_hard))
    n_hard = 0
    for i in hard_rows:
        if n_hard >= int(oc['hard_bg_per_image']):
            break
        r = df.iloc[i]
        box = (r['x'], r['y'], r['width'], r['height'])
        padded = np.array([box[0] - pad * box[2], box[1] - pad * box[3], box[2] * (1 + 2 * pad), box[3] * (1 + 2 * pad)])
        covered = data._intersection(padded, excl).sum() / max(padded[2] * padded[3], 1e-9) if len(excl) else 0.0
        if covered < 0.1:
            plan.append({'kind': 'hard_bg', 'label': 0, 'box': box, 'occluded': False, 'truncated': False,
                         'category': r['label']})
            n_hard += 1
    for bb in data._sample_background_boxes(excl, img_wh, int(oc['background_per_image']), min_side, pad, rng):
        plan.append({'kind': 'random_bg', 'label': 0, 'box': tuple(bb), 'occluded': False, 'truncated': False,
                     'category': 'background'})
    crops = None
    if image is not None:
        crops = np.stack([data.letterbox_crop(image, *p['box'], size=size, pad=pad) for p in plan]) if plan \
            else np.zeros((0, size, size, 3), np.uint8)
    return plan, crops


def _image_wh(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001  missing image: BDD100K images are all 1280x720
        return None


def join_object_crops(pixel_check=True):
    cfg = yaml.safe_load(open('configs/E2.yaml'))
    p, oc, seed = cfg['paths'], cfg['object'], int(cfg['seed'])
    classes = list(oc['classes'])
    frames = {'train': data._load_bdd_frames(p['bdd_labels']['train']),
              'val': data._load_bdd_frames(p['bdd_labels']['val'])}
    splits = data.read_splits(p['splits'], 'bdd')
    where, attrs, parts = {}, {}, []
    for off in ('train', 'val'):
        for fr in frames[off]:
            where[fr['name']] = off
            attrs[fr['name']] = {k: (fr.get('attributes') or {}).get(k, 'undefined') for k in ('weather', 'timeofday', 'scene')}
        parts.append(data._bdd_rows(frames[off], keep=None))
    boxes = pd.concat(parts, ignore_index=True)
    rng = np.random.default_rng(seed)
    test_b = None
    for name in data.SPLIT_NAMES:           # the car cap consumes the GLOBAL rng in this order
        b = boxes[boxes['image_id'].isin(set(splits[name]))].copy()
        kept = b['label'].isin(classes[1:])
        big = np.minimum(b['width'], b['height']) >= float(oc['min_short_side'])
        b['use'] = kept & big
        car_rows = np.flatnonzero((b['use'] & (b['label'] == 'car')).to_numpy())
        if len(car_rows) > int(oc['car_cap']):
            drop = rng.choice(car_rows, len(car_rows) - int(oc['car_cap']), replace=False)
            b.iloc[drop, b.columns.get_loc('use')] = False
        if name == 'test':
            test_b = b
    img_ids = sorted(test_b.loc[test_b['use'], 'image_id'].unique())
    groups = dict(tuple(test_b.groupby('image_id')))
    npz = data.load_npz('cache/object_crops_test.npz')
    recs, n_pix_checked, n_pix_bad, sizes = [], 0, 0, {}
    pos = 0
    for i in img_ids:
        path = os.path.join(p['bdd_images'], where[i], i)
        img = cv2.imread(path, cv2.IMREAD_COLOR) if pixel_check else None
        wh = (img.shape[1], img.shape[0]) if img is not None else (_image_wh(path) or (1280, 720))
        sizes[wh] = sizes.get(wh, 0) + 1
        bx = pd.DataFrame(groups[i].reset_index(drop=True).to_dict('list'))
        plan, crops = _replica_crop_plan(img, bx, cfg, np.random.default_rng(data._image_seed(seed, i)), wh)
        if not plan:
            continue
        sl = slice(pos, pos + len(plan))
        if not (npz['src'][sl] == i).all() or not (npz['y'][sl] == [q['label'] for q in plan]).all():
            raise RuntimeError(f'crop order mismatch at image {i} (crop {pos})')
        if crops is not None:
            n_pix_checked += len(plan)
            n_pix_bad += int(sum(not np.array_equal(a, b) for a, b in zip(crops, npz['x'][sl])))
        a = attrs[i]
        for k, q in enumerate(plan):
            x, y, w, h = (float(v) for v in q['box'])
            recs.append({'crop_index': pos + k, 'image_id': i, 'kind': q['kind'], 'category': q['category'],
                         'y': q['label'], 'class': classes[q['label']], 'x': x, 'y_px': y, 'w': w, 'h': h,
                         'short_side': min(w, h), 'timeofday': a['timeofday'], 'weather': a['weather'],
                         'scene': a['scene'], 'occluded': q['occluded'], 'truncated': q['truncated'],
                         'tag_cache': str(npz['tag'][pos + k])})
        pos += len(plan)
    if pos != len(npz['y']):
        raise RuntimeError(f'replica made {pos} crops, cache has {len(npz["y"])}')
    j = pd.DataFrame(recs)
    # The cache tag (rsa.data.difficulty_tag on BDD) must follow from the joined attributes.
    tag_re = np.where(j['timeofday'] == 'night', 'night', np.where(j['occluded'], 'occluded', 'easy'))
    check = {'n_crops': int(len(j)), 'n_images': len(img_ids), 'order_label_src_match': True,
             'tag_mismatch': int((tag_re != j['tag_cache']).sum()),
             'pixel_checked': n_pix_checked, 'pixel_mismatch': n_pix_bad,
             'image_sizes': {f'{w}x{h}': n for (w, h), n in sizes.items()}}
    return j, check


def object_levels(j, rules):
    orl = rules['objects']
    s1, s2, _ = orl['size_bins_px'][0], orl['size_bins_px'][1], None
    b = orl['size_bins_px']
    j['size_bin'] = np.where(j['short_side'] >= b[2], 'large', np.where(j['short_side'] >= b[1], 'medium', 'small'))
    j['size_bin'] = j['size_bin'].map({'small': f'small {b[0]}-{b[1]-1}', 'medium': f'medium {b[1]}-{b[2]-1}',
                                       'large': f'large >={b[2]}'})
    f_low = j['timeofday'].isin(['night', 'dawn/dusk'])
    f_adv = j['weather'].isin(orl['adverse_weather'])
    f_small = j['short_side'] < b[1]
    nf = f_low.astype(int) + f_adv.astype(int) + j['occluded'].astype(int) + j['truncated'].astype(int) + f_small.astype(int)
    j['n_factors'] = nf
    j['level'] = np.where(nf >= 2, 'difficult', np.where((nf == 0) & (j['timeofday'] == 'daytime'), 'easy', 'moderate'))
    return j


OBJ_ARMS = {  # arm -> (run prefix, logit_bias, temperature)
    'dense': ('dense_aug', None, None),
    'cnn_aug': ('object_cnn_aug', None, None),
    'cnn_noaug': ('object_cnn_noaug', None, None),
    'noaug_bias': ('object_cnn_noaug', 'auto', None),
    'deployed': ('object_cnn_noaug', 'auto', 'auto'),
}
OBJ_CONTRASTS = [('cnn_aug', 'dense', 'E2: CNN - dense'), ('cnn_aug', 'cnn_noaug', 'E3: aug - no-aug'),
                 ('deployed', 'cnn_noaug', 'E5+E6: deployed - no-aug baseline')]


def predict_objects(device='cpu'):
    from rsa import models
    x = data.load_npz('cache/object_crops_test.npz')['x']
    pred, conf = {}, {}
    dev = models.get_device(device)
    for arm, (prefix, bias, temp) in OBJ_ARMS.items():
        for s in (0, 1, 2):
            w = os.path.join('runs', f'{prefix}_s{s}', 'best.pt')
            pr = models.make_prob_classifier(w, dev, logit_bias=bias, temperature=temp)(x)
            pred[(arm, s)] = pr.argmax(1)
            conf[(arm, s)] = pr.max(1)
    return pred, conf


def macro_f1_present(y, p):
    """Macro-F1 over the classes PRESENT in y of the group (a class absent from a subgroup would add a 0)."""
    labels = sorted(set(np.asarray(y).tolist()))
    return float(f1_score(y, p, labels=labels, average='macro', zero_division=0)) if len(y) else np.nan


def ece(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


GROUP_COLS_OBJ = [('level', LEVELS), ('timeofday', ('daytime', 'night', 'dawn/dusk', 'undefined')),
                  ('weather', ('clear', 'partly cloudy', 'overcast', 'rainy', 'snowy', 'foggy', 'undefined')),
                  ('occluded', (False, True)), ('truncated', (False, True)), ('size_bin', ()), ('kind', ('object', 'hard_bg', 'random_bg')),
                  ('tag_cache', ('easy', 'occluded', 'night'))]


def object_tables(j, pred, conf):
    y = j['y'].to_numpy()
    rows, crow = [], []
    j = j.copy()
    j['size_bin'] = pd.Categorical(j['size_bin'])
    size_order = sorted(j['size_bin'].unique(), key=lambda s: ['small', 'medium', 'large'].index(s.split()[0]))
    cols = [(c, tuple(size_order) if c == 'size_bin' else o) for c, o in GROUP_COLS_OBJ]
    j['size_bin'] = j['size_bin'].astype(str)
    for gcol, gval, m in _groups(j, cols):
        # occluded / truncated are box flags: only defined for object crops
        mm = m & (j['kind'] == 'object').to_numpy() if gcol in ('occluded', 'truncated') else m
        if not mm.any():
            continue
        sup = {c: int(((y == k) & mm).sum()) for k, c in enumerate(['bg', 'car', 'bus', 'moto'])}
        per = {}
        for arm in OBJ_ARMS:
            accs, f1s, eces = [], [], []
            for s in (0, 1, 2):
                p = pred[(arm, s)][mm]
                accs.append(float((p == y[mm]).mean()))
                f1s.append(macro_f1_present(y[mm], p))
                eces.append(ece(conf[(arm, s)][mm], (p == y[mm]).astype(float)))
            per[arm] = (accs, f1s)
            rows.append({'group_type': gcol, 'group': gval, 'arm': arm, 'n': int(mm.sum()), **{f'n_{k}': v for k, v in sup.items()},
                         'acc_mean': np.mean(accs), 'acc_std': np.std(accs, ddof=1),
                         'macro_f1_mean': np.mean(f1s), 'macro_f1_std': np.std(f1s, ddof=1),
                         'ece_mean': np.mean(eces), 'ece_std': np.std(eces, ddof=1),
                         'acc_seeds': accs, 'macro_f1_seeds': f1s})
        if gcol in ('overall', 'level', 'timeofday', 'size_bin', 'occluded', 'truncated', 'weather'):
            for b, a, label in OBJ_CONTRASTS:
                da = np.subtract(per[b][1], per[a][1])
                dacc = np.subtract(per[b][0], per[a][0])
                crow.append({'group_type': gcol, 'group': gval, 'contrast': label, 'n': int(mm.sum()),
                             'macro_f1_diff_mean': float(da.mean()), 'macro_f1_diff_std': float(da.std(ddof=1)),
                             'seeds_b_better_f1': int((da > 0).sum()),
                             'acc_diff_mean': float(dacc.mean()), 'acc_diff_std': float(dacc.std(ddof=1))})
    return pd.DataFrame(rows), pd.DataFrame(crow)


# ======================================================================================
# 3. Run details
# ======================================================================================

def gradcam_timing(n=50):
    """Wall time of one Grad-CAM explanation (rsa.gradcam.explain_crop, deployed seed-0 CNN) per crop."""
    from rsa import gradcam
    x = data.load_npz('cache/object_crops_test.npz')['x'][:n]
    w = 'runs/object_cnn_noaug_s0/best.pt'
    out = {}
    for dev in ('cpu', 'mps'):
        try:
            import torch
            if dev == 'mps' and not torch.backends.mps.is_available():
                continue
            gradcam.explain_crop(w, x[0], device=dev)               # warm-up, loads and caches the model
            ts = []
            for c in x:
                t0 = time.perf_counter()
                gradcam.explain_crop(w, c, device=dev)              # same call the GUI Explain tab makes
                ts.append((time.perf_counter() - t0) * 1000)
            out[dev] = {'n': len(ts), 'median_ms': float(np.median(ts)), 'mean_ms': float(np.mean(ts))}
        except Exception as e:  # noqa: BLE001  timing is optional, record why it failed
            out[dev] = {'error': f'{type(e).__name__}: {e}'}
    return out


def _md(df, f='.1f'):
    return evaluate.write_markdown_table(df, floatfmt=f)


def run_details(obj_check, gc_time):
    L = ['# Run details: resolution, hardware, processing time, training time\n',
         'Collected by `tools/challenge_breakdown.py` from existing run files (sources named per row); '
         'only the Grad-CAM per-crop latency was measured by the tool itself. Nothing was retrained.\n']
    # ---- resolution
    cam = yaml.safe_load(open('configs/camera_tusimple.yaml'))
    cfg = yaml.safe_load(open('configs/E1.yaml'))
    tus = data.read_tusimple(cfg['paths']['tusimple_root'], cfg['paths']['tusimple_test_labels'])
    tus_sizes = {}
    for pth in tus['path'].iloc[::50]:
        im = cv2.imread(pth)
        if im is not None:
            tus_sizes[f'{im.shape[1]}x{im.shape[0]}'] = tus_sizes.get(f'{im.shape[1]}x{im.shape[0]}', 0) + 1
    sign_sizes = {}
    for fn in sorted(os.listdir('annotations/sign_scenes')):
        im = cv2.imread(os.path.join('annotations/sign_scenes', fn))
        if im is not None:
            sign_sizes.setdefault(f'{im.shape[1]}x{im.shape[0]}', 0)
            sign_sizes[f'{im.shape[1]}x{im.shape[0]}'] += 1
    lp = cfg['lane']['patch']
    res = pd.DataFrame([
        {'data / stage': 'TuSimple frames (lanes, E1/E1b/E7, video)', 'native': ', '.join(f'{k} ({v} sampled)' for k, v in tus_sizes.items()),
         'processed': 'full 1280x720, no resize (pipeline frame); eval rows y=430..710'},
        {'data / stage': 'Top view (inverse perspective)', 'native': 'road trapezoid of the 1280x720 frame',
         'processed': f"{cam['topview_wh'][0]}x{cam['topview_wh'][1]} (configs/camera_tusimple.yaml)"},
        {'data / stage': 'Lane patches (lane CNN, pipeline filter)', 'native': 'top view',
         'processed': f"{lp['size']}x{lp['size']} px, stride {lp['stride']} at inference; training cache stride {cfg['patches']['stride']}"},
        {'data / stage': 'BDD100K images (object crops)', 'native': ', '.join(f'{k} ({v} test images)' for k, v in obj_check.get('image_sizes', {}).items()) or '1280x720',
         'processed': f"{cfg['object']['crop']}x{cfg['object']['crop']} letterbox crops, {int(cfg['object']['pad']*100)}% context pad, box short side >= {cfg['object']['min_short_side']} px"},
        {'data / stage': 'Sign scenes (E4 real)', 'native': ', '.join(f'{k} ({v})' for k, v in sign_sizes.items()),
         'processed': f"native size; references downscaled to max side {cfg['sign']['max_ref_side']} px"},
        {'data / stage': 'E4 synthetic', 'native': 'TuSimple 1280x720 backgrounds', 'processed': 'native'},
        {'data / stage': 'GUI uploads', 'native': 'any', 'processed': '1280x720 (resize + centre crop or pad to 16:9, rsa/gui_helpers.py); preview 960x540'},
    ])
    L += ['## Image resolution\n', evaluate.write_markdown_table(res), '']
    # ---- hardware
    hw_lines = {}
    for e in ('E1', 'E1b', 'E2', 'E3', 'E4', 'E6', 'E7'):
        try:
            hw_lines[e] = json.load(open(f'runs/{e}/metrics.json')).get('hardware', '')
        except Exception:  # noqa: BLE001
            pass
    try:
        prof = subprocess.run(['system_profiler', 'SPHardwareDataType'], capture_output=True, text=True, timeout=20).stdout
        model = [l.split(':', 1)[1].strip() for l in prof.splitlines() if 'Model Name' in l or 'Chip' in l
                 or 'Total Number of Cores' in l or 'Memory' in l]
    except Exception:  # noqa: BLE001
        model = []
    import torch
    import sklearn
    import scipy
    hw = pd.DataFrame([
        {'item': 'Machine', 'value': ', '.join(model) or platform.machine()},
        {'item': 'GPU', 'value': 'Apple M3 integrated GPU (10 cores), used through PyTorch MPS; no CUDA'},
        {'item': 'OS', 'value': f'macOS {platform.mac_ver()[0]} ({platform.platform()})'},
        {'item': 'Python', 'value': platform.python_version()},
        {'item': 'PyTorch', 'value': f'{torch.__version__} (MPS available: {torch.backends.mps.is_available()})'},
        {'item': 'OpenCV', 'value': cv2.__version__},
        {'item': 'NumPy / scikit-learn / SciPy / pandas', 'value': f'{np.__version__} / {sklearn.__version__} / {scipy.__version__} / {pd.__version__}'},
        {'item': 'Device per stage', 'value': 'training and CNN inference in E1/E1b/E7/video: MPS; lane geometry, RANSAC, SIFT: CPU; '
                                              'challenge breakdown inference: CPU'},
    ])
    L += ['## Hardware and software\n', evaluate.write_markdown_table(hw),
          'Hardware lines recorded in the runs (all identical): `' + (sorted(set(hw_lines.values()))[0] if hw_lines else 'n/a') + '`\n']
    # ---- timings
    t = []
    e1 = json.load(open('runs/E1/metrics.json'))['runtime_ms']
    for arm, st in e1.items():
        tot = [s for s in st if s['stage'] == 'total'][0]
        pf = [s for s in st if s['stage'] == 'patch_filter']
        t.append({'source': 'runs/E1/metrics.md', 'what': f'lane path, {arm}, per 1280x720 image', 'n': tot['n'],
                  'median_ms': tot['median_ms'], 'mean_ms': tot['mean_ms'],
                  'note': f"patch filter median {pf[0]['median_ms']:.1f} ms" if pf else 'no CNN'})
    e1b = json.load(open('runs/E1b/metrics.json'))
    for arm, st in e1b['runtime_ms'].items():
        tot = [s for s in st if s['stage'] == 'total'][0]
        pf = [s for s in st if s['stage'] == 'patch_filter']
        t.append({'source': 'runs/E1b/metrics.md', 'what': f'lane path, {arm}, per processed frame', 'n': tot['n'],
                  'median_ms': tot['median_ms'], 'mean_ms': tot['mean_ms'],
                  'note': f"patch filter median {pf[0]['median_ms']:.1f} ms" if pf else 'no CNN'})
    for r in e1b['runtime_clip_ms']:
        t.append({'source': 'runs/E1b/metrics.md', 'what': f"{r['arm']}, per 20-frame clip", 'n': r['n_clips'],
                  'median_ms': r['median_ms_per_clip'], 'mean_ms': r['mean_ms_per_clip'],
                  'note': f"{r['mean_ms_per_frame']:.1f} ms per frame"})
    for r in json.load(open('runs/E7/metrics.json'))['runtime']:
        t.append({'source': 'runs/E7/metrics.md', 'what': 'E7 ' + r['what'], 'n': r['n_frames'],
                  'median_ms': r['median_ms'], 'mean_ms': r['mean_ms'], 'note': 'lanes + offsets, MPS'})
    vr = json.load(open('runs/video/runtime.json'))
    for r in vr['rows']:
        t.append({'source': 'runs/video/runtime.md', 'what': f"video mode, proposals every {r['propose_every']} frame(s), per frame",
                  'n': r['frames'], 'median_ms': r['median_ms'], 'mean_ms': r['mean_ms'],
                  'note': f"{r['fps']:.1f} fps; lanes {r['stage_lanes_ms']:.0f}, COCO proposer {r['stage_proposals_ms']:.0f} per call, "
                          f"classify {r['stage_classify_ms']:.1f}, tracking {r['stage_tracking_ms']:.2f}, draw/write {r['stage_draw_write_ms']:.1f} ms"})
    e4 = pd.read_csv('runs/E4/trials.csv')
    for (strength, model), g in e4.groupby(['strength', 'model']):
        t.append({'source': 'runs/E4/trials.csv', 'what': f'sign matching (SIFT + RANSAC), {model}, {strength} warp, per trial',
                  'n': len(g), 'median_ms': float(g['time_ms'].median()), 'mean_ms': float(g['time_ms'].mean()),
                  'note': '5 references, CPU'})
    demo = pd.read_csv('runs/demo/summary.csv')
    for c, label in (('ms_lanes', 'lanes (CNN filter)'), ('ms_objects', 'objects (classify given boxes)'),
                     ('ms_signs', 'signs (5 references)'), ('ms_total', 'whole pipeline')):
        t.append({'source': 'runs/demo/summary.csv', 'what': f'single-image pipeline (same rsa.pipeline.run as the GUI): {label}',
                  'n': len(demo), 'median_ms': float(demo[c].median()), 'mean_ms': float(demo[c].mean()),
                  'note': 'samples/road_01..03; road_01 patch filter 147 ms vs 27-46 ms on the others, likely warm-up' if c == 'ms_total' else ''})
    for dev, r in gc_time.items():
        if 'median_ms' in r:
            t.append({'source': 'measured by tools/challenge_breakdown.py', 'what': f'Grad-CAM, one 64x64 crop ({dev})',
                      'n': r['n'], 'median_ms': r['median_ms'], 'mean_ms': r['mean_ms'], 'note': 'deployed seed-0 object CNN, after warm-up'})
    e9 = json.load(open('runs/E9/metrics.json'))
    t.append({'source': 'runs/E9/metrics.md', 'what': 'E9 whole faithfulness evaluation (500 crops x maps x curves, lane maps, 3 seeds)',
              'n': 1, 'median_ms': e9['runtime_s'] * 1000, 'mean_ms': e9['runtime_s'] * 1000, 'note': f"{e9['runtime_s']:.0f} s wall"})
    t.append({'source': 'runs/E1b/metrics.json', 'what': 'E1b whole test run (all arms, 2,782 clips)', 'n': 1,
              'median_ms': e1b['wall_s'] * 1000, 'mean_ms': e1b['wall_s'] * 1000, 'note': f"{e1b['wall_s']/60:.0f} min wall"})
    tdf = pd.DataFrame(t)
    L += ['## Processing time (Apple M3; CNNs on MPS unless noted)\n', _md(tdf),
          'Notes: E1 and E1b ran the same single-frame lane code; E1 timings are about twice the E1b ones, '
          'although E1b reproduces E1 image for image, so the work is identical. The logs do not record why (machine load during the E1 run is '
          'the likely cause, not verified). Both are reported; the E1b numbers are the later and lower measurement, the E1 numbers an upper bound. '
          'The GUI Timings tab shows `rsa.pipeline.run` stage timings live per upload plus GUI extras '
          '(camera check, proposals, distances, stage images); it does not save them, so the demo run of the same pipeline is used here. '
          'The COCO proposer (about 408 ms per call on MPS) dominates every mode that uses automatic boxes.\n']
    # ---- training
    tr = []
    for d in sorted(os.listdir('runs')):
        mp = os.path.join('runs', d, 'meta.json')
        if os.path.isfile(mp):
            m = json.load(open(mp))
            tr.append({'run': d, 'model': m.get('model'), 'params': m.get('num_params'), 'epochs': m.get('epochs_run'),
                       'best_epoch': m.get('best_epoch'), 'train_min': (m.get('total_sec') or np.nan) / 60,
                       's_per_epoch': (m.get('total_sec') or np.nan) / max(1, m.get('epochs_run') or 1)})
    L += ['## Training time (runs/*/meta.json; MPS, batch 128, 30 epochs, cosine LR)\n', _md(pd.DataFrame(tr)),
          'E5 / E6 post-hoc steps (logit bias, temperature) are fitted on val in seconds and are not separate trainings.\n']
    with open('runs/run_details.md', 'w') as fh:
        fh.write('\n'.join(L))
    return {'resolution': res, 'hardware': hw, 'timing': tdf, 'training': pd.DataFrame(tr)}


# ======================================================================================
# Report
# ======================================================================================

def wide(by_group, gtype, value, arms, groups=None):
    d = by_group[by_group['group_type'].isin([gtype, 'overall'])]
    piv = d.pivot_table(index='group', columns='arm', values=value, aggfunc='first')
    n = d.groupby('group')['n'].first()
    order = ['all'] + [g for g in (groups or []) if g in piv.index] + [g for g in piv.index if g not in (groups or []) and g != 'all']
    piv = piv.reindex(order)[[a for a in arms if a in piv.columns]]
    piv.insert(0, 'n', n.reindex(order))
    return piv.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-pixel-check', action='store_true', help='join crops by order only, without re-cutting pixels')
    ap.add_argument('--no-gradcam-timing', action='store_true')
    ap.add_argument('--device', default='cpu', help='device for object CNN inference (cpu is deterministic)')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rules = yaml.safe_load(open(RULES))
    metrics = {'name': 'challenge_breakdown', 'hardware': evaluate.hardware_string(), 'rules_file': RULES,
               'rules': rules}

    # ---- lanes: levels first (GT only), written before any result is read
    feat = lane_features(rules)
    feat.to_csv(os.path.join(OUT, 'lane_levels.csv'), index=False)
    arms, checks = lane_arm_frames()
    lane_bg, lane_c = lane_tables(feat, arms)
    e7_bg, e7_c = e7_tables(feat)
    lane_bg.to_csv(os.path.join(OUT, 'lane_by_group.csv'), index=False)
    lane_c.to_csv(os.path.join(OUT, 'lane_contrasts.csv'), index=False)
    e7_bg.to_csv(os.path.join(OUT, 'e7_by_group.csv'), index=False)
    e7_c.to_csv(os.path.join(OUT, 'e7_contrasts.csv'), index=False)
    counts_lane = pd.crosstab(feat['tag'], feat['level'], margins=True, margins_name='all').reindex(
        columns=list(LEVELS) + ['all']).reindex([t for t in evaluate.TAG_ORDER if t in feat['tag'].unique()] + ['all']).fillna(0).astype(int)
    why = feat.loc[feat['level'] == 'difficult', 'why_difficult'].str.split(';').explode().value_counts()
    challenge_counts = pd.DataFrame([
        {'challenge': 'tag: ' + t, 'n': int((feat['tag'] == t).sum())} for t in evaluate.TAG_ORDER if (feat['tag'] == t).any()] + [
        {'challenge': f'curvature {b}', 'n': int((feat['curvature_bin'] == b).sum())} for b in ('low', 'medium', 'high', 'unknown') if (feat['curvature_bin'] == b).any()] + [
        {'challenge': 'lane change / crossing (E7 rule)', 'n': int(feat['crossing'].sum())},
        {'challenge': 'ego boundaries not both labeled at rows ' + '/'.join(str(r) for r in rules['lanes']['bottom_rows']), 'n': int((~feat['ego_bottom_complete']).sum())},
        {'challenge': 'only one ego boundary labeled', 'n': int((feat['n_ego_sides'] < 2).sum())}] + [
        {'challenge': f'{k} labeled lanes', 'n': int((feat['n_lanes_bin'] == k).sum())} for k in ('2', '3', '4', '5+') if (feat['n_lanes_bin'] == k).any()])
    metrics['lanes'] = {'n_images': int(len(feat)), 'counts_tag_x_level': counts_lane.reset_index().to_dict('records'),
                        'difficult_reasons': why.to_dict(), 'challenge_counts': challenge_counts,
                        'curvature_px_quantiles': feat['curvature_px'].quantile([.1, .25, .5, .75, .9, .99]).to_dict(),
                        'checks': checks, 'by_group': lane_bg, 'contrasts': lane_c,
                        'e7_by_group': e7_bg, 'e7_contrasts': e7_c}

    # ---- objects
    j, ocheck = join_object_crops(pixel_check=not a.no_pixel_check)
    j = object_levels(j, rules)
    j.to_csv(os.path.join(OUT, 'object_crops_join.csv'), index=False)
    pred, conf = predict_objects(a.device)
    pcols = {f'pred_{k}_s{s}': v for (k, s), v in pred.items()}
    pcols.update({f'conf_deployed_s{s}': conf[('deployed', s)] for s in (0, 1, 2)})
    pd.DataFrame({'crop_index': j['crop_index'], 'y': j['y'], **pcols}).to_csv(os.path.join(OUT, 'object_predictions.csv'), index=False)
    obj_bg, obj_c = object_tables(j, pred, conf)
    obj_bg.drop(columns=['acc_seeds', 'macro_f1_seeds']).to_csv(os.path.join(OUT, 'object_by_group.csv'), index=False)
    obj_c.to_csv(os.path.join(OUT, 'object_contrasts.csv'), index=False)
    # sanity: overall numbers must match the published E2 / E3 / E6 tables
    ref = {}
    for e, arm, key in (('E2', 'dense', 'dense'), ('E2', 'cnn_aug', 'cnn'), ('E3', 'cnn_noaug', 'noaug')):
        ss = json.load(open(f'runs/{e}/metrics.json'))['seed_summary'].get(key, {})
        ref[arm] = ss.get('macro_f1', {}).get('mean') if isinstance(ss.get('macro_f1'), dict) else None
    ov = obj_bg[obj_bg['group_type'] == 'overall'].set_index('arm')
    ocheck['overall_macro_f1_this_tool'] = ov['macro_f1_mean'].to_dict()
    ocheck['overall_macro_f1_published'] = ref
    counts_obj = pd.crosstab(j['class'], j['level'], margins=True, margins_name='all').reindex(
        columns=list(LEVELS) + ['all']).reindex(['background', 'car', 'bus', 'motorcycle', 'all']).fillna(0).astype(int)
    metrics['objects'] = {'join_check': ocheck, 'counts_class_x_level': counts_obj.reset_index().to_dict('records'),
                          'by_group': obj_bg, 'contrasts': obj_c}

    gc_time = {} if a.no_gradcam_timing else gradcam_timing()
    rd = run_details(ocheck, gc_time)
    metrics['run_details'] = rd
    evaluate.dump_json(metrics, os.path.join(OUT, 'metrics.json'))
    write_report(feat, counts_lane, challenge_counts, why, lane_bg, lane_c, e7_bg, e7_c, checks,
                 j, counts_obj, obj_bg, obj_c, ocheck, rules)
    print('wrote', OUT, 'and runs/run_details.md')


def write_report(feat, counts_lane, challenge_counts, why, lane_bg, lane_c, e7_bg, e7_c, checks,
                 j, counts_obj, obj_bg, obj_c, ocheck, rules):
    L = ['# Challenge breakdown (easy / moderate / difficult, per challenge type, overall)\n',
         f'hardware: {evaluate.hardware_string()}\n',
         f'Rules: `{RULES}`, written and fixed on 2026-11-27 BEFORE any result was joined to the levels '
         '(the tool writes `lane_levels.csv` from labels only, then reads the run outputs). Nothing was retrained; '
         'lane numbers are re-aggregations of `runs/E1`, `runs/E1_ablation_nearest_center`, `runs/E1b`, `runs/E7` per-image files; '
         'object numbers come from the existing weights predicting the existing test crops on CPU.\n',
         '## Lanes: difficulty rule\n', '```\n' + rules['lanes']['rule'].strip() + '\n```\n',
         rules['lanes']['why'].strip().replace('\n', ' ') + '\n',
         'Curvature = max |residual| of the best straight line through the GT ego boundary at the 8 eval rows (image px): '
         'the error a perfect straight-line model must make. Lane change = E7 crossing rule. '
         f"Curvature quantiles (px): " + ', '.join(f'p{int(q*100)} {v:.1f}' for q, v in feat['curvature_px'].quantile([.5, .9, .99]).items()) + '.\n',
         '### Counts (TuSimple test, 2,782 images): tag x level\n', evaluate.write_markdown_table(counts_lane.reset_index().rename(columns={'tag': 'tag'})),
         '### Challenge counts (an image can have several)\n', evaluate.write_markdown_table(challenge_counts),
         'Reasons for "difficult" (several can apply): ' + ', '.join(f'{k} {v}' for k, v in why.items()) + '.\n',
         f"Check: E1b classical / cnn reproduce E1 per image: {checks}.\n"]
    arms_main = ['classical', 'cnn', 'cnn_soft', 'cnn_quad', 'cnn_temporal', 'cnn_quad_temporal', 'classical_temporal',
                 'nearest_centre_classical', 'nearest_centre_cnn']
    for gtype, order, title in (('level', LEVELS, 'per level'), ('tag', evaluate.TAG_ORDER, 'per tag'),
                                ('curvature_bin', ('low', 'medium', 'high'), 'per GT curvature bin'),
                                ('crossing', ('False', 'True'), 'by lane change / crossing'),
                                ('ego_bottom_complete', ('True', 'False'), 'by ego boundaries labeled at the bottom rows'),
                                ('n_lanes_bin', ('2', '3', '4', '5+'), 'by number of labeled lanes')):
        L += [f'### Lane arms {title}: MAE over valid images (px)\n', _md(wide(lane_bg, gtype, 'mae_valid', arms_main, list(order)), '.2f'),
              f'Valid fraction {title}:\n', _md(wide(lane_bg, gtype, 'valid_fraction', arms_main, list(order)), '.3f')]
        if gtype in ('level', 'tag'):
            L += [f'Median MAE over valid images {title} (px):\n', _md(wide(lane_bg, gtype, 'median_mae_valid', arms_main, list(order)), '.2f')]
    c = lane_c.copy()
    c['MAE diff [95% BCa CI]'] = [f"{_fmt(m, '.2f')} [{_fmt(lo, '.2f')}, {_fmt(hi, '.2f')}]" for m, lo, hi in zip(c['mae_diff'], c['mae_low'], c['mae_high'])]
    c['valid diff [95% CI]'] = [f"{_fmt(m, '+.3f')} [{_fmt(lo, '+.3f')}, {_fmt(hi, '+.3f')}]" for m, lo, hi in zip(c['valid_diff'], c['valid_low'], c['valid_high'])]
    L += ['### Paired contrasts per level and tag (b - a; negative MAE = b better; MAE over images valid in both arms)\n',
          _md(c[['group_type', 'group', 'contrast', 'n', 'n_both_valid', 'MAE diff [95% BCa CI]', 'valid diff [95% CI]']])]
    e7w = e7_bg.copy()
    L += ['### E7 lane departure per level, tag and crossing (frames with a GT offset)\n',
          _md(e7w[['group_type', 'group', 'arm', 'n_gt', 'coverage', 'offset_mae_m', 'offset_median_m', 'accuracy', 'warning_f1', 'n_gt_warn']], '.3f')]
    e7c = e7_c.copy()
    e7c['offset error diff m [95% CI]'] = [f"{_fmt(m, '+.3f')} [{_fmt(lo, '+.3f')}, {_fmt(hi, '+.3f')}]" for m, lo, hi in zip(e7c['abs_err_m_diff'], e7c['low'], e7c['high'])]
    e7c['accuracy diff [95% CI]'] = [f"{_fmt(m, '+.3f')} [{_fmt(lo, '+.3f')}, {_fmt(hi, '+.3f')}]" for m, lo, hi in zip(e7c['accuracy_diff'], e7c['acc_low'], e7c['acc_high'])]
    L += ['E7 paired cnn_temporal - cnn:\n', _md(e7c[['group_type', 'group', 'n', 'offset error diff m [95% CI]', 'accuracy diff [95% CI]']])]

    L += ['## Objects: join of the test crops to BDD boxes\n',
          'The crop cache stores the image name per crop but no box id, so the deterministic crop order of `rsa.data.prep_bdd` was '
          're-run without saving anything (global rng for the car cap over train, val, test; per-image rng for the hard and random '
          'backgrounds). Check: ' + json.dumps({k: v for k, v in ocheck.items() if not k.startswith('overall')}) + '.\n',
          'Overall macro-F1 from this tool vs published (mean of 3 seeds): ' + json.dumps({k: round(v, 4) for k, v in ocheck['overall_macro_f1_this_tool'].items()})
          + ' vs ' + json.dumps({k: (round(v, 4) if v else v) for k, v in ocheck['overall_macro_f1_published'].items()}) + '.\n',
          '## Objects: difficulty rule\n', '```\n' + rules['objects']['rule'].strip() + '\n```\n',
          rules['objects']['why'].strip().replace('\n', ' ') + ' Factors: low light (night or dawn/dusk), adverse weather (rainy, snowy, foggy), '
          'occluded, truncated, small (short side < 48 px). Background crops have no occluded / truncated flags.\n',
          '### Counts (BDD100K test crops): class x level\n', evaluate.write_markdown_table(counts_obj.reset_index())]
    cc = []
    for col in ('timeofday', 'weather', 'size_bin', 'kind'):
        for v, n in j[col].value_counts().items():
            cc.append({'attribute': col, 'value': v, 'n_crops': int(n), 'n_objects': int(((j[col] == v) & (j['kind'] == 'object')).sum())})
    for col in ('occluded', 'truncated'):
        cc.append({'attribute': col, 'value': True, 'n_crops': int(j[col].sum()), 'n_objects': int(j[col].sum())})
    L += ['### Challenge counts\n', _md(pd.DataFrame(cc))]
    ob = obj_bg.copy()
    ob['accuracy'] = [f'{m:.3f} +- {s:.3f}' for m, s in zip(ob['acc_mean'], ob['acc_std'])]
    ob['macro-F1'] = [f'{m:.3f} +- {s:.3f}' for m, s in zip(ob['macro_f1_mean'], ob['macro_f1_std'])]
    ob['ECE'] = [f'{m:.3f} +- {s:.3f}' for m, s in zip(ob['ece_mean'], ob['ece_std'])]
    for gtype in ('overall', 'level', 'timeofday', 'weather', 'occluded', 'truncated', 'size_bin', 'kind', 'tag_cache'):
        s = ob[ob['group_type'] == gtype]
        piv_f = s.pivot_table(index='group', columns='arm', values='macro-F1', aggfunc='first')
        piv_a = s.pivot_table(index='group', columns='arm', values='accuracy', aggfunc='first')
        sup = s.groupby('group')[['n', 'n_bg', 'n_car', 'n_bus', 'n_moto']].first()
        order = list(dict.fromkeys(s['group']))
        cols = list(OBJ_ARMS)
        t = sup.reindex(order).join(piv_f.reindex(order)[cols].add_prefix('F1 ')).join(piv_a.reindex(order)[cols].add_prefix('acc '))
        L += [f'### Object classifier by {gtype} (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)\n',
              _md(t.reset_index())]
    s = ob[ob['arm'].isin(['noaug_bias', 'deployed']) & ob['group_type'].isin(['overall', 'level', 'timeofday'])]
    L += ['### Calibration per level (ECE, 15 bins): bias only vs deployed (bias + temperature)\n',
          _md(s[['group_type', 'group', 'arm', 'n', 'ECE']])]
    oc = obj_c.copy()
    oc['macro-F1 diff (mean +- std over seeds)'] = [f'{m:+.3f} +- {s:.3f}' for m, s in zip(oc['macro_f1_diff_mean'], oc['macro_f1_diff_std'])]
    oc['acc diff'] = [f'{m:+.3f} +- {s:.3f}' for m, s in zip(oc['acc_diff_mean'], oc['acc_diff_std'])]
    L += ['### Object contrasts per group (b - a, paired by seed; seeds_b_better = how many of 3 seeds favour b)\n',
          _md(oc[['group_type', 'group', 'contrast', 'n', 'macro-F1 diff (mean +- std over seeds)', 'seeds_b_better_f1', 'acc diff']])]
    L += ['## Caveats\n',
          '- Lane tags are the image-statistics heuristic of `rsa/data.py`; `faded` has 13 images and no TuSimple image is tagged `occluded`.\n'
          '- Only 29 test frames are lane changes by the E7 rule; their CIs are wide.\n'
          '- Lane MAE per group is over the images valid in that arm, so arms with different valid sets are not exactly paired; the contrast table is paired.\n'
          '- Object macro-F1 in small groups (few motorcycles or buses) is noisy; supports are shown per group. With 3 seeds the std is a rough spread, not a CI.\n'
          '- BDD val and test share one split and class mix (cars capped at 3,000); the bias and temperature were fitted on val.\n']
    with open(os.path.join(OUT, 'metrics.md'), 'w') as fh:
        fh.write('\n'.join(L))


if __name__ == '__main__':
    main()
