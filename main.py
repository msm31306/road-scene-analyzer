"""Road Scene Analyzer command line: prep, train, tune, exp-preproc, predict, evaluate, exp, pick-points, demo.

Thin argparse layer. Experiment logic lives in run_e1 .. run_e4 below; the per-image work is
in rsa.pipeline. Every number an experiment reports is written to runs/<name>/metrics.json and
metrics.md, so each table in the report traces back to one config file and one run folder.

Examples:
  python main.py prep
  python main.py train configs/E2.yaml --model object_cnn --seed 0
  python main.py predict --config configs/demo.yaml --images samples --boxes samples/boxes.csv --out runs/predict_x
  python main.py tune configs/E1.yaml
  python main.py exp configs/E1.yaml
  python main.py demo
"""
from __future__ import annotations

import argparse
import json
import copy
import glob
import logging
import os

import cv2
import numpy as np
import pandas as pd
import yaml

from rsa import pipeline

log = logging.getLogger('rsa')
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
# Outputs this program writes next to images; never treat them as inputs.
OUTPUT_SUFFIXES = ('_overlay.png', '_topview.png')


# ---------------------------------------------------------------- small helpers

def load_camera(cfg: dict) -> dict:
    """Camera dict (src, dst, topview_wh) from the path in cfg['camera']."""
    from rsa import lanes
    return lanes.load_camera(cfg['camera'])


def list_images(items: list[str]) -> list[str]:
    """Expand files and directories (recursive) into a sorted list of image paths."""
    out = []
    for it in items:
        if os.path.isdir(it):
            for p in glob.glob(os.path.join(it, '**', '*'), recursive=True):
                if p.lower().endswith(IMAGE_EXTS) and not p.endswith(OUTPUT_SUFFIXES):
                    out.append(p)
        elif os.path.isfile(it):
            out.append(it)
        else:
            log.warning('not found: %s', it)
    return sorted(out)


def run_name(tcfg: dict) -> str:
    """Run folder name shared by all experiments, e.g. object_cnn_aug_s0, dense_aug_s1, lane_cnn_s0.

    E2 and E3 share runs with identical settings (object_cnn, augment on, same seed), so a
    model is trained once and reused; train_if_missing guards against silent reuse.
    """
    if tcfg['model'] == 'lane_cnn':
        return f"lane_cnn_s{tcfg.get('seed', 0)}"
    aug = 'aug' if tcfg.get('augment', False) else 'noaug'
    return f"{tcfg['model']}_{aug}_s{tcfg.get('seed', 0)}"


def train_if_missing(tcfg: dict, cfg: dict, run_dir: str) -> str:
    """Train into run_dir unless best.pt exists with the same settings. Returns the weights path."""
    from rsa import train
    weights = os.path.join(run_dir, 'best.pt')
    saved_cfg = os.path.join(run_dir, 'config.yaml')
    if os.path.exists(weights):
        if os.path.exists(saved_cfg):
            with open(saved_cfg) as f:
                saved = yaml.safe_load(f) or {}
            # device is a runtime choice ('auto' resolves differently per machine), not a training setting.
            diff = {k: (saved.get(k), v) for k, v in tcfg.items()
                    if k in saved and k != 'device' and saved.get(k) != v}
            if diff:
                raise SystemExit(f'{run_dir} was trained with different settings {diff}; '
                                 'delete the folder or change the seed to retrain')
        log.info('reusing %s', weights)
        return weights
    cache = cfg['paths']['cache']
    data_name = tcfg.get('data', 'object_crops')
    if not os.path.exists(os.path.join(cache, f'{data_name}_train.npz')):
        raise SystemExit(f'missing {cache}/{data_name}_train.npz: run `python main.py prep` first')
    log.info('training %s -> %s', tcfg['model'], run_dir)
    train.train(tcfg, cache, run_dir)
    return weights


def object_train_cfg(cfg: dict, arm: dict, seed: int) -> dict:
    """train.object block with one arm's overrides, the seed, the class list and the device."""
    tcfg = dict(cfg['train']['object'])
    tcfg.update({k: v for k, v in arm.items() if k != 'name'})
    tcfg.update(seed=int(seed), classes=list(cfg['object']['classes']), device=cfg.get('device', 'auto'))
    return tcfg


def build_seams(cfg, lane_weights=None, object_weights=None, object_model=None, allow_stub=False):
    """Return (score_patches, classify_crops) from weight files, or dummy seams when allowed.

    A missing lane scorer while lane.patch_filter is true is fatal unless allow_stub, because
    silently running the classical arm would mislabel the result. A missing object model gives
    classify_crops=None (boxes are kept with status not_classified).
    """
    score, classify = None, None
    lane_w = lane_weights or cfg['paths'].get('lane_weights')
    obj_w = object_weights or cfg['paths'].get('object_weights')
    if cfg['lane'].get('patch_filter', False):
        if lane_w and os.path.exists(lane_w):
            from rsa import models
            score = models.make_patch_scorer(lane_w, models.get_device(cfg.get('device', 'auto')))
        elif allow_stub:
            log.warning('lane weights %s not found: using the all-ones dummy scorer (= classical arm)', lane_w)
            score = pipeline.dummy_patch_scorer
        else:
            raise SystemExit(f'lane.patch_filter is true but lane weights {lane_w} do not exist; '
                             'train them, pass --lane-weights, or use --stub')
    if obj_w and os.path.exists(obj_w):
        from rsa import models
        classify = models.make_crop_classifier(obj_w, models.get_device(cfg.get('device', 'auto')), object_model)
    elif allow_stub:
        log.warning('object weights %s not found: using the constant dummy classifier', obj_w)
        classify = pipeline.dummy_crop_classifier
    else:
        log.warning('object weights %s not found: boxes will be not_classified', obj_w)
    return score, classify


def load_refs(cfg: dict, ref_dir: str | None):
    """SIFT references from ref_dir (or cfg paths.refs); None when the folder has no images."""
    ref_dir = ref_dir or cfg['paths'].get('refs')
    if not ref_dir or not list_images([ref_dir]):
        return None
    from rsa import signs
    sc = cfg['sign']
    kw = {'max_side': sc['max_ref_side']} if 'max_ref_side' in sc else {}
    return signs.load_references(ref_dir, sc.get('nfeatures', 2000), **kw)


def write_metrics(run_dir: str, metrics: dict, sections: list[tuple[str, pd.DataFrame | str]]) -> None:
    """Write metrics.json (strict JSON) and metrics.md (one titled table or text per section)."""
    from rsa import evaluate
    os.makedirs(run_dir, exist_ok=True)
    evaluate.dump_json(metrics, os.path.join(run_dir, 'metrics.json'))
    parts = [f"# {metrics.get('name', '')} metrics\n", f"hardware: {metrics.get('hardware', '')}\n"]
    for title, body in sections:
        text = evaluate.write_markdown_table(body) if isinstance(body, pd.DataFrame) else str(body)
        parts.append(f'## {title}\n\n{text}\n')
    with open(os.path.join(run_dir, 'metrics.md'), 'w') as f:
        f.write('\n'.join(parts))
    log.info('wrote %s/metrics.json and metrics.md', run_dir)


def pm(s: dict, fmt='.3f') -> str:
    """mean +- std cell for seed summaries."""
    return f"{s['mean']:{fmt}} +- {s['std']:{fmt}} (n={s['n']})"


# ---------------------------------------------------------------- subcommands

def cmd_prep(args):
    """Read raw datasets once, write fixed split files and the .npz caches."""
    from rsa import data
    cfg = pipeline.load_config(args.config)
    if args.which in ('all', 'tusimple'):
        data.prep_tusimple(cfg)
    if args.which in ('all', 'bdd'):
        data.prep_bdd(cfg)


def cmd_train(args):
    """Train one train block of a config (or all blocks) into runs/<run_name>."""
    cfg = pipeline.load_config(args.config)
    blocks = cfg['train']
    if args.model:
        # A block key ('object', 'lane_cnn') or a model name ('dense', 'object_cnn').
        if args.model in blocks:
            selected = {args.model: dict(blocks[args.model])}
        else:
            key = next((k for k, b in blocks.items() if b['model'] == args.model), 'object')
            selected = {key: {**blocks[key], 'model': args.model}}
    else:
        selected = {k: dict(b) for k, b in blocks.items()}
    for key, tcfg in selected.items():
        if args.seed is not None:
            tcfg['seed'] = args.seed
        if tcfg['model'] != 'lane_cnn':
            tcfg.setdefault('classes', list(cfg['object']['classes']))
        tcfg.setdefault('device', cfg.get('device', 'auto'))
        train_if_missing(tcfg, cfg, os.path.join(cfg['paths']['runs'], run_name(tcfg)))


def cmd_predict(args):
    """Images + boxes.csv -> overlays, top views, geometry JSON, predictions.csv in --out."""
    cfg = pipeline.load_config(args.config)
    predict(cfg, args.images, args.boxes, args.out, args.lane_weights, args.object_weights,
            args.object_model, args.refs, args.stub)


def predict(cfg, images, boxes_csv, out_dir, lane_weights=None, object_weights=None,
            object_model=None, refs_dir=None, allow_stub=False):
    """Shared by predict and demo."""
    paths = list_images(images)
    if not paths:
        raise SystemExit(f'no images found in {images}')
    boxes = pd.read_csv(boxes_csv) if boxes_csv else pd.DataFrame(columns=pipeline.BOX_COLS)
    root = images[0] if len(images) == 1 and os.path.isdir(images[0]) else None
    score, classify = build_seams(cfg, lane_weights, object_weights, object_model, allow_stub)
    summary = pipeline.predict_images(paths, boxes, load_camera(cfg), cfg, out_dir, images_root=root,
                                      score_patches=score, classify_crops=classify,
                                      refs=load_refs(cfg, refs_dir))
    print(summary.to_string(index=False) if len(summary) else 'no images processed')
    print(f'outputs in {out_dir}')


def cmd_evaluate(args):
    """Join predictions.csv with ground-truth boxes on (image_id,x,y,width,height) and score them.

    Failed or unclassified boxes count as wrong (fair evaluation: nothing is dropped).
    """
    from rsa import evaluate
    cfg = pipeline.load_config(args.config)
    classes = list(cfg['object']['classes'])
    pred = pd.read_csv(args.pred)
    gt = pd.read_csv(args.gt)
    for d in (pred, gt):
        d['image_id'] = d['image_id'].astype(str)
    m = gt.merge(pred, on=pipeline.BOX_COLS, how='left')
    idx = {c: i for i, c in enumerate(classes)}
    y_true = m[args.label_col].map(idx)
    keep = y_true.notna()  # gt rows with a label outside CLASSES (e.g. truck) are not scored
    y_pred = m['predicted_class'].map(idx).fillna(-1)  # -1: failed / missing, never a correct class
    met = evaluate.classification_metrics(y_true[keep].astype(int), y_pred[keep].astype(int), classes)
    met.update(name='evaluate', n_unscored_gt=int((~keep).sum()),
               n_failed_or_missing=int((y_pred[keep] < 0).sum()), hardware=evaluate.hardware_string())
    out_dir = os.path.dirname(os.path.abspath(args.pred))
    evaluate.save_confusion(met['confusion'], classes, os.path.join(out_dir, 'confusion.png'))
    write_metrics(out_dir, met, [('Classification', pd.DataFrame([{k: met[k] for k in ('n', 'accuracy', 'macro_f1')}]))])


def cmd_exp(args):
    """Run one experiment end to end, dispatching on cfg['name']."""
    cfg = pipeline.load_config(args.config)
    runners = {'E1': run_e1, 'E2': run_e2, 'E3': run_e3, 'E4': run_e4}
    if cfg.get('name') not in runners:
        raise SystemExit(f"cfg name {cfg.get('name')!r} is not one of {sorted(runners)}")
    if cfg['name'] == 'E1':
        run_e1(cfg, allow_untuned=args.allow_untuned)
    else:
        runners[cfg['name']](cfg)


def cmd_tune(args):
    """Tune lane thresholds on the validation split; writes runs/<name>/tuned.yaml."""
    run_tune(pipeline.load_config(args.config))


def cmd_preproc(args):
    """Compare gray/hsv x gaussian/bilateral candidates on the validation split."""
    run_preproc(pipeline.load_config(args.config))


def cmd_pick_points(args):
    """Click 4 road-plane points (TL, TR, BR, BL) once per camera; save a camera YAML."""
    import matplotlib.pyplot as plt  # needs an interactive backend (not Agg)
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f'cannot read {args.image}')
    h, w = img.shape[:2]
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('click 4 road points: top-left, top-right, bottom-right, bottom-left')
    pts = plt.ginput(4, timeout=0)
    plt.close()
    if len(pts) != 4:
        raise SystemExit('need exactly 4 clicks')
    tw, th = args.topview_wh
    cam = {'src': [[round(x, 1), round(y, 1)] for x, y in pts],
           'dst': [[0, 0], [tw, 0], [tw, th], [0, th]], 'topview_wh': [tw, th], 'image_wh': [w, h]}
    with open(args.out, 'w') as f:
        f.write(f'# Picked manually with `python main.py pick-points {args.image}` (plt.ginput).\n'
                '# Order: TL, TR, BR, BL in image px. Top-view scale is arbitrary.\n')
        yaml.safe_dump(cam, f, default_flow_style=None, sort_keys=False)
    print(yaml.safe_dump(cam, default_flow_style=None, sort_keys=False))
    print(f'saved {args.out}')


def cmd_demo(args):
    """One-command end-to-end example on the bundled samples/ images."""
    cfg = pipeline.load_config(args.config)
    d = cfg['demo']
    if not os.path.isdir(d['images']) or not os.path.exists(d['boxes']):
        raise SystemExit(f"demo needs {d['images']}/ and {d['boxes']}: run `python tools/make_samples.py`")
    if args.stub:
        # Force the dummy seams even if weights exist (the fresh-clone path).
        cfg = cfg_set(cfg_set(cfg, 'paths.lane_weights', ''), 'paths.object_weights', '')
    # Stubs are allowed: the demo must run before any model is trained.
    predict(cfg, [d['images']], d['boxes'], d['out'], object_model=d.get('object_model'),
            refs_dir=d.get('refs', 'annotations/ref_signs/demo'), allow_stub=True)


# ---------------------------------------------------------------- lane evaluation helpers (E1, tune, preproc)

def lane_split(cfg: dict, split: str) -> tuple[pd.DataFrame, dict]:
    """Labeled TuSimple frames of one fixed split and their ego ground truth.

    Ground truth comes from the labels only (image width from the camera yaml image_wh), so an
    image that later fails to load still has a gt entry and is counted as invalid, not dropped.
    Returns (df sorted by image_id, gts {image_id: {'left','right'} x at eval rows}).
    """
    from rsa import data
    p = cfg['paths']
    ids = set(data.read_splits(p['splits'], 'tusimple')[split])
    df = data.read_tusimple(p['tusimple_root'], p['tusimple_train_labels'] + p['tusimple_test_labels'])
    df = df[df['image_id'].isin(ids)].sort_values('image_id').reset_index(drop=True)
    img_w = int(load_camera(cfg).get('image_wh', (1280, 720))[0])
    gts = {r.image_id: data.ego_ground_truth(r.lanes, r.h_samples, img_w, cfg['eval_rows'])
           for r in df.itertuples()}
    log.info('tusimple %s: %d labeled frames', split, len(df))
    return df, gts


def lane_pass(df: pd.DataFrame, prepare, arms: list) -> tuple[dict, dict, list]:
    """Run several lane arms on each image, reading and preparing the image once.

    prepare(row, img) -> state shared by all arms (e.g. top view, warped label).
    arms: list of (name, fn) with fn(state) -> dict with 'x_at_rows' and optionally
    'timings_ms' and 'extra' (a dict of per-image numbers, e.g. pixel counts).
    Failure is a value: an unreadable image, or an exception in prepare or in one arm, leaves
    no prediction for that image (in every arm, or in that arm). The gt-driven
    evaluate.lane_eval_table then counts it as invalid. Returns (preds, timings, extras).
    """
    preds = {n: {} for n, _ in arms}
    timings = {n: [] for n, _ in arms}
    extras = []
    for row in df.itertuples():
        img = cv2.imread(row.path, cv2.IMREAD_COLOR)
        if img is None:
            log.error('unreadable image %s: counted as invalid in every arm', row.path)
            continue
        try:
            state = prepare(row, img)
        except Exception:
            log.exception('prepare failed on %s: counted as invalid in every arm', row.image_id)
            continue
        for name, fn in arms:
            try:
                res = fn(state)
            except Exception:
                log.exception('arm %s failed on %s: counted as invalid in that arm', name, row.image_id)
                continue
            preds[name][row.image_id] = res['x_at_rows']
            timings[name].append(res.get('timings_ms') or {})
            if res.get('extra'):
                extras.append({'image_id': row.image_id, 'arm': name, **res['extra']})
    return preds, timings, extras


def warped_label(cfg, cam, H_road, row, img) -> np.ndarray:
    """TuSimple label lines rasterized in the image and warped to the top view (nearest)."""
    from rsa import data, lanes
    h, w = img.shape[:2]
    label = data.rasterize_lanes(row.lanes, row.h_samples, (h, w), cfg['patches']['label_thickness'])
    return lanes.to_topview(img, label, H_road, cam['topview_wh'])[1]


def arm_summary(preds: dict, gts: dict) -> dict:
    """evaluate.lane_summary for one arm (gt-driven: missing predictions count as invalid)."""
    from rsa import evaluate
    return evaluate.lane_summary(evaluate.lane_eval_table(preds, gts))


def pick_best(rows: list[dict], valid_tol: float) -> dict:
    """Tuning rule (validation only).

    Objective: lowest mae_valid, but only among settings whose valid_fraction is within
    valid_tol of the best valid_fraction in the grid. Why: mae_valid alone rewards strict
    settings that give up on hard images (they leave the valid set), so the valid fraction acts
    as a guard. Remaining ties keep the earlier grid entry (grids are listed default first).
    """
    best_vf = max(r['valid_fraction'] for r in rows if np.isfinite(r['valid_fraction']))
    ok = [r for r in rows if r['valid_fraction'] >= best_vf - valid_tol and np.isfinite(r['mae_valid'])]
    return min(ok, key=lambda r: r['mae_valid']) if ok else rows[0]


def tuned_path(cfg: dict) -> str:
    return os.path.join(cfg['paths']['runs'], cfg['name'], 'tuned.yaml')


def check_tuned(cfg: dict, allow_untuned: bool) -> str:
    """Refuse to touch the test split unless the config holds the values tuned on validation."""
    path = tuned_path(cfg)
    problem = None
    if not os.path.exists(path):
        problem = f'{path} is missing: lane thresholds were not tuned on validation'
    else:
        with open(path) as f:
            tuned = yaml.safe_load(f)['values']
        diff = {k: (cfg_get(cfg, k), v) for k, v in tuned.items() if cfg_get(cfg, k) != v}
        if diff:
            problem = f'config values differ from {path} (config, tuned): {diff}'
    if problem is None:
        return 'tuned'
    if not allow_untuned:
        raise SystemExit(f'{problem}. Run `python main.py tune <config>` and paste the printed lines, '
                         'or pass --allow-untuned (the result is then marked UNTUNED).')
    log.warning('!' * 60)
    log.warning('UNTUNED RUN ON THE TEST SPLIT: %s', problem)
    log.warning('!' * 60)
    return f'UNTUNED: {problem}'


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


def lane_scorer(cfg: dict):
    """Patch scorer from paths.lane_weights, training the lane CNN first if it is missing."""
    from rsa import models
    lane_w = cfg['paths']['lane_weights']
    if not os.path.exists(lane_w):
        lane_w = train_if_missing(dict(cfg['train']['lane_cnn'], device=cfg.get('device', 'auto')),
                                  cfg, os.path.dirname(lane_w))
    return models.make_patch_scorer(lane_w, models.get_device(cfg.get('device', 'auto'))), lane_w


# ---------------------------------------------------------------- validation tuning and preprocessing

# Grids used when the config has no `tune:` block. Default values come first so ties keep them.
DEFAULT_TUNE = {'residual_threshold': [8.0, 4.0, 12.0], 'min_inliers': [50, 30, 100],
                'patch_threshold': [0.5, 0.3, 0.4, 0.6, 0.7, 0.8], 'valid_tol': 0.02}


def run_tune(cfg: dict) -> dict:
    """Tune lane thresholds on the TuSimple VAL split (never test).

    Step 1, classical arm: grid over lane.fit.residual_threshold x lane.fit.min_inliers. These are
    shared by both E1 arms, so they are fixed first on the classical arm.
    Step 2, CNN arm: grid over lane.patch.threshold with the step-1 fit values.
    Rule: see pick_best. Writes runs/<name>/tuned.yaml and prints lines to paste into configs.
    """
    from rsa import lanes
    tc = {**DEFAULT_TUNE, **(cfg.get('tune') or {})}
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    cam = lanes.load_camera(cfg['camera'])
    H_road, H_inv = lanes.road_homography(cam)
    wh, rows_y = cam['topview_wh'], cfg['eval_rows']
    df, gts = lane_split(cfg, 'val')

    def prepare(row, img):
        # Candidates and warp do not depend on the tuned keys, so they are computed once per image.
        mask = lanes.candidates(img, cam, cfg)
        top_img, top_mask = lanes.to_topview(img, mask, H_road, wh)
        return {'top_img': top_img, 'top_mask': top_mask}

    def fit_arm(c, scorer=None):
        def fn(state):
            m = state['top_mask']
            if scorer is not None:
                m, _ = lanes.patch_filter(state['top_img'], m, scorer, c)
            ln, _, _ = lanes.fit(m, c)
            return {'x_at_rows': lanes.to_image(ln, H_inv, wh, rows_y)}
        return fn

    # Step 1: classical fit grid.
    grid1 = [(r, m) for r in tc['residual_threshold'] for m in tc['min_inliers']]
    cfgs1 = {f'r{r}_m{m}': cfg_set(cfg_set(cfg, 'lane.fit.residual_threshold', r), 'lane.fit.min_inliers', m)
             for r, m in grid1}
    preds, _, _ = lane_pass(df, prepare, [(n, fit_arm(c)) for n, c in cfgs1.items()])
    rows1 = [{'setting': n, 'residual_threshold': r, 'min_inliers': m, **arm_summary(preds[n], gts)}
             for n, (r, m) in zip(cfgs1, grid1)]
    best1 = pick_best(rows1, tc['valid_tol'])
    cfg_fit = cfgs1[best1['setting']]

    # Step 2: patch threshold for the CNN arm, with the chosen fit values (classical row for reference).
    scorer, lane_w = lane_scorer(cfg)
    cfgs2 = {f't{t}': cfg_set(cfg_fit, 'lane.patch.threshold', t) for t in tc['patch_threshold']}
    arms2 = [('classical', fit_arm(cfg_fit))] + [(n, fit_arm(c, scorer)) for n, c in cfgs2.items()]
    preds2, _, _ = lane_pass(df, prepare, arms2)
    rows2 = [{'setting': n, 'patch_threshold': t, **arm_summary(preds2[n], gts)}
             for n, t in zip(cfgs2, tc['patch_threshold'])]
    best2 = pick_best(rows2, tc['valid_tol'])
    ref = {'setting': 'classical (reference)', 'patch_threshold': None, **arm_summary(preds2['classical'], gts)}

    values = {'lane.fit.residual_threshold': best1['residual_threshold'],
              'lane.fit.min_inliers': best1['min_inliers'],
              'lane.patch.threshold': best2['patch_threshold']}
    rule = (f"lowest mae_valid among settings with valid_fraction >= best - {tc['valid_tol']}; "
            'ties keep the earlier grid entry')
    os.makedirs(out_dir, exist_ok=True)
    with open(tuned_path(cfg), 'w') as f:
        yaml.safe_dump({'values': values, 'rule': rule, 'split': 'tusimple val', 'n_images': len(df),
                        'lane_weights': lane_w}, f, sort_keys=False)
    t1, t2 = pd.DataFrame(rows1), pd.DataFrame(rows2 + [ref])
    t1.to_csv(os.path.join(out_dir, 'tune_fit.csv'), index=False)
    t2.to_csv(os.path.join(out_dir, 'tune_patch_threshold.csv'), index=False)
    cols = ['setting', 'n_with_gt', 'valid_fraction', 'mae_valid', 'mae_penalized']
    print(t1[cols].to_string(index=False), '\n')
    print(t2[cols].to_string(index=False), '\n')
    print(f'rule: {rule}\nwrote {tuned_path(cfg)}\nPaste into configs (E1..E4, demo):')
    print(f"  lane.fit:   residual_threshold: {values['lane.fit.residual_threshold']}")
    print(f"  lane.fit:   min_inliers: {values['lane.fit.min_inliers']}")
    print(f"  lane.patch: threshold: {values['lane.patch.threshold']}")
    return values


def run_preproc(cfg: dict) -> dict:
    """Preprocessing comparison on VAL: lane.color {gray, hsv} x lane.filter {gaussian, bilateral}.

    Per setting: candidate pixel precision / recall in the top view against the warped label
    (pooled over images: counts summed first), recall over painted label pixels only (removes
    TuSimple dash gaps from the denominator), and classical lane MAE / valid fraction.
    """
    from rsa import evaluate, lanes
    pc = {'colors': ['gray', 'hsv'], 'filters': ['gaussian', 'bilateral'], 'tol_px': 5.0,
          **(cfg.get('preproc') or {})}
    out_dir = os.path.join(cfg['paths']['runs'], f"{cfg['name']}_preproc")
    cam = lanes.load_camera(cfg['camera'])
    H_road, H_inv = lanes.road_homography(cam)
    wh, th = cam['topview_wh'], cfg['lane']['tophat']
    df, gts = lane_split(cfg, 'val')

    def prepare(row, img):
        top_label = warped_label(cfg, cam, H_road, row, img)
        top_gray = cv2.cvtColor(lanes.to_topview(img, top_label, H_road, wh)[0], cv2.COLOR_BGR2GRAY)
        return {'img': img, 'top_label': top_label,
                'marking': evaluate.tophat_marking_mask(top_gray, th['ksize'], th['thresh'])}

    def arm(c):
        def fn(state):
            mask = lanes.candidates(state['img'], cam, c)
            _, top_mask = lanes.to_topview(state['img'], mask, H_road, wh)
            pr = evaluate.candidate_pr(top_mask, state['top_label'], pc['tol_px'], state['marking'])
            ln, _, _ = lanes.fit(top_mask, c)
            keep = ('n_pred', 'n_label', 'n_pred_near_label', 'n_label_near_pred',
                    'n_label_marking', 'n_label_marking_near_pred')
            return {'x_at_rows': lanes.to_image(ln, H_inv, wh, cfg['eval_rows']),
                    'extra': {k: pr[k] for k in keep if k in pr}}
        return fn

    settings = {f'{col}+{flt}': cfg_set(cfg_set(cfg, 'lane.color', col), 'lane.filter', flt)
                for col in pc['colors'] for flt in pc['filters']}
    preds, _, extras = lane_pass(df, prepare, [(n, arm(c)) for n, c in settings.items()])
    ex = pd.DataFrame(extras)
    rows = []
    for n in settings:
        e = ex[ex['arm'] == n].sum(numeric_only=True) if len(ex) else pd.Series(dtype=float)

        def ratio(a, b):
            return float(e[a] / e[b]) if b in e and e[b] > 0 else np.nan
        s = arm_summary(preds[n], gts)
        rows.append({'setting': n, 'precision': ratio('n_pred_near_label', 'n_pred'),
                     'recall': ratio('n_label_near_pred', 'n_label'),
                     'recall_marking': ratio('n_label_marking_near_pred', 'n_label_marking'),
                     **{k: s[k] for k in ('n_with_gt', 'valid_fraction', 'mae_valid', 'mae_penalized')}})
    table = pd.DataFrame(rows)
    metrics = {'name': f"{cfg['name']}_preproc", 'hardware': evaluate.hardware_string(), 'split': 'tusimple val',
               'tol_px': pc['tol_px'], 'settings': rows,
               'note': 'choose on validation; copy lane.color / lane.filter of the chosen row into the configs'}
    write_metrics(out_dir, metrics, [('Preprocessing on validation (top view, pooled pixel counts)', table)])
    print(table.to_string(index=False))
    return metrics


# ---------------------------------------------------------------- experiments

def run_e1(cfg: dict, allow_untuned: bool = False) -> dict:
    """E1: classical vs CNN-filtered lane candidates, same RANSAC, on the fixed TuSimple test split.

    Both arms run on the same image; per-image paired differences give the bootstrap CI.
    Attribution per tag: share of false candidate pixels the filter removes (top view, label
    warped with the same H_road), and the change in valid fraction. Refuses to run on test
    unless the config holds the values tuned on validation (or allow_untuned).
    """
    from rsa import evaluate, lanes
    tuned = check_tuned(cfg, allow_untuned)
    p, out_dir = cfg['paths'], os.path.join(cfg['paths']['runs'], cfg['name'])
    arms = cfg.get('arms') or [{'name': 'classical', 'patch_filter': False},
                               {'name': 'cnn', 'patch_filter': True}]
    scorer, lane_w = lane_scorer(cfg)
    cam = lanes.load_camera(cfg['camera'])
    H_road, _ = lanes.road_homography(cam)
    df, gts = lane_split(cfg, 'test')
    # Difficulty tags are computed once by `prep` (heuristic or manual override) and read here.
    tag_csv = os.path.join(p['cache'], 'tusimple_tags.csv')
    tag_map = dict(pd.read_csv(tag_csv, dtype=str)[['image_id', 'tag']].values) if os.path.exists(tag_csv) else {}
    if not tag_map:
        log.warning('no %s: per-tag rows will be "untagged"', tag_csv)
    tags = {i: tag_map.get(i) for i in gts}

    def prepare(row, img):
        return {'img': img, 'top_label': warped_label(cfg, cam, H_road, row, img)}

    def arm_fn(c, sc):
        def fn(state):
            res = lanes.run_lanes(state['img'], cam, c, score_patches=sc)
            out = {'x_at_rows': res['x_at_rows'], 'timings_ms': res['timings_ms']}
            if sc is not None:
                out['extra'] = evaluate.removed_candidate_shares(res['top_mask'], res['top_mask_filtered'],
                                                                 state['top_label'])
            return out
        return fn

    arm_list = [(a['name'], arm_fn(cfg_set(cfg, 'lane.patch_filter', bool(a['patch_filter'])),
                                   scorer if a['patch_filter'] else None)) for a in arms]
    preds, timings, shares = lane_pass(df, prepare, arm_list)
    na, nb = arm_list[0][0], arm_list[1][0]
    tables = {n: evaluate.lane_eval_table(preds[n], gts, tags) for n in preds}
    bs = cfg['bootstrap']
    paired = evaluate.lane_paired_comparison(tables[na], tables[nb], n_resamples=bs['n_resamples'],
                                             seed=cfg.get('seed', 0), confidence=bs['confidence'])
    per_img = tables[na].merge(tables[nb][['image_id', 'pred_present', 'mae', 'valid', 'mae_penalized']],
                               on='image_id', suffixes=(f'_{na}', f'_{nb}'))
    both = per_img[f'valid_{na}'].astype(bool) & per_img[f'valid_{nb}'].astype(bool)
    per_img['mae_diff'] = np.where(both, per_img[f'mae_{nb}'] - per_img[f'mae_{na}'], np.nan)
    sh = pd.DataFrame(shares)
    if len(sh):
        per_img = per_img.merge(sh[['image_id', 'n_false_cand', 'n_false_removed', 'n_true_cand',
                                    'n_true_removed']], on='image_id', how='left')
    os.makedirs(out_dir, exist_ok=True)
    per_img.to_csv(os.path.join(out_dir, 'per_image.csv'), index=False)

    tag_tab = per_tag_e1(per_img, na, nb)
    run_tabs = {n: evaluate.runtime_summary(timings[n]) for n in timings}
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'arms': [na, nb],
               'tuning': tuned, 'lane_weights': lane_w,
               'summary': {n: evaluate.lane_summary(tables[n]) for n in tables},
               'paired_b_minus_a': paired, 'per_tag': tag_tab.to_dict('records'),
               'runtime_ms': {n: t.to_dict('records') for n, t in run_tabs.items()}}
    summ = pd.DataFrame([{'arm': n, **{k: v for k, v in metrics['summary'][n].items()
                                       if k in ('n_with_gt', 'n_valid', 'valid_fraction', 'mae_valid',
                                                'median_mae_valid', 'mae_penalized')}} for n in tables])
    ci = pd.DataFrame([{'quantity': k, **{kk: paired[k][kk] for kk in ('mean', 'low', 'high', 'n')}}
                       for k in ('mae_diff', 'valid_diff', 'mae_penalized_diff')])
    write_metrics(out_dir, metrics, [
        ('Tuning status', tuned),
        ('Lane summary per arm (px, original image)', summ),
        (f'Paired difference {nb} - {na} (95% bootstrap CI; negative MAE = CNN better)', ci),
        ('Valid/invalid counts', pd.DataFrame([paired['counts']])),
        ('Per tag', tag_tab)] + [(f'Runtime {n} (ms)', t) for n, t in run_tabs.items()])
    return metrics


def per_tag_e1(per_img: pd.DataFrame, na: str, nb: str) -> pd.DataFrame:
    """Per-tag E1 table: MAE and valid fraction per arm, paired MAE diff, pooled false-removed share."""
    from rsa import evaluate
    d = per_img.copy()
    for n in (na, nb):
        # Same definition as the per-arm summary (mae_valid): an arm's MAE averages only the images
        # that arm got valid, so the 'overall' row matches the summary table.
        d[f'mae_{n}'] = d[f'mae_{n}'].where(d[f'valid_{n}'].astype(bool))
        d[f'valid_{n}'] = d[f'valid_{n}'].astype(float)
    cols = [f'mae_{na}', f'mae_{nb}', 'mae_diff', f'valid_{na}', f'valid_{nb}']
    agg = {c: 'mean' for c in cols}
    count_cols = [c for c in ('n_false_cand', 'n_false_removed', 'n_true_cand', 'n_true_removed') if c in d]
    agg.update({c: 'sum' for c in count_cols})
    tab = evaluate.per_tag_table(d[d['has_gt'].astype(bool)], 'tag', cols + count_cols, agg=agg)
    if 'n_false_cand' in tab:
        # Pooled shares: sum counts per tag first, so tiny masks do not weigh like big ones.
        tab['share_false_removed'] = tab['n_false_removed'] / tab['n_false_cand'].replace(0, np.nan)
        tab['share_true_removed'] = tab['n_true_removed'] / tab['n_true_cand'].replace(0, np.nan)
    return tab


def tusimple_box_set(cfg: dict):
    """Hand-labeled TuSimple boxes as classifier input (domain-transfer row of E2/E3).

    Returns None when paths.tusimple_boxes does not exist, else a dict with crops of the usable
    boxes, their labels, and labels of boxes that could not be cropped (unreadable image or
    degenerate box): those count as wrong predictions, never dropped. Labels outside
    object.classes (e.g. truck) are not scored and are counted in n_unscored.
    """
    from rsa import data
    path = cfg['paths'].get('tusimple_boxes')
    if not path or not os.path.exists(path):
        return None
    classes = list(cfg['object']['classes'])
    oc = cfg['object']
    gt = pd.read_csv(path)
    gt['image_id'] = gt['image_id'].astype(str)
    scored = gt[gt['label'].isin(classes)]
    crops, y_ok, y_fail = [], [], []
    for iid, g in scored.groupby('image_id', sort=True):
        img = cv2.imread(os.path.join(cfg['paths']['tusimple_root'], iid), cv2.IMREAD_COLOR)
        for r in g.itertuples():
            box = None if img is None else pipeline.clip_box(r.x, r.y, r.width, r.height, img.shape[1], img.shape[0])
            if box is None:
                y_fail.append(classes.index(r.label))
                continue
            crops.append(data.letterbox_crop(img, *box, size=int(oc.get('crop', 64)), pad=float(oc.get('pad', 0.10))))
            y_ok.append(classes.index(r.label))
    return {'x': np.stack(crops) if crops else np.zeros((0, 64, 64, 3), np.uint8),
            'y_ok': np.asarray(y_ok, np.int64), 'y_fail': np.asarray(y_fail, np.int64),
            'n_unscored': int(len(gt) - len(scored)), 'path': path}


def run_classifier_exp(cfg: dict) -> dict:
    """E2 and E3: train each arm x seed if missing, score the fixed BDD test crops, mean +- std.

    Extra row: each trained model on the pseudo-labeled TuSimple boxes (domain transfer), if present.
    """
    from rsa import evaluate, models
    classes = list(cfg['object']['classes'])
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    test_npz = os.path.join(cfg['paths']['cache'], 'object_crops_test.npz')
    if not os.path.exists(test_npz):
        raise SystemExit(f'missing {test_npz}: run `python main.py prep` first')
    with np.load(test_npz, allow_pickle=False) as z:
        x_test, y_test = z['x'], z['y'].astype(np.int64)
    tus = tusimple_box_set(cfg)
    device = models.get_device(cfg.get('device', 'auto'))
    per_run, rows = [], []
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            tcfg = object_train_cfg(cfg, arm, seed)
            run_dir = os.path.join(cfg['paths']['runs'], run_name(tcfg))
            weights = train_if_missing(tcfg, cfg, run_dir)
            classify = models.make_crop_classifier(weights, device, tcfg['model'])
            y_pred, _ = classify(x_test)
            met = evaluate.classification_metrics(y_test, y_pred, classes)
            evaluate.save_confusion(met['confusion'], classes,
                                    os.path.join(out_dir, f"confusion_{arm['name']}_s{seed}.png"),
                                    title=f"{arm['name']} seed {seed}")
            row = {'arm': arm['name'], 'seed': seed, 'accuracy': met['accuracy'], 'macro_f1': met['macro_f1'],
                   **{f'f1_{c}': met['per_class'][c]['f1'] for c in classes}}
            run_rec = {'arm': arm['name'], 'seed': seed, 'run_dir': run_dir, **met}
            if tus is not None:
                yp = classify(tus['x'])[0] if len(tus['x']) else np.zeros(0, np.int64)
                y_true = np.concatenate([tus['y_ok'], tus['y_fail']])
                y_hat = np.concatenate([yp, np.full(len(tus['y_fail']), -1)])  # -1: never a correct class
                mt = evaluate.classification_metrics(y_true, y_hat, classes)
                # The TuSimple box set is highway traffic: almost only car and background (1 bus, 0
                # motorcycle), so 4-class macro-F1 would average in classes with no support. Report
                # macro-F1 over classes with >= 5 true boxes instead, plus the per-class F1 of those.
                present = [c for i, c in enumerate(classes) if int((y_true == i).sum()) >= 5]
                row.update(tusimple_accuracy=mt['accuracy'],
                           tusimple_macro_f1=float(np.mean([mt['per_class'][c]['f1'] for c in present])),
                           **{f'tusimple_f1_{c}': mt['per_class'][c]['f1'] for c in present})
                run_rec['tusimple_boxes'] = {**mt, 'n_failed_crops': int(len(tus['y_fail'])),
                                             'n_unscored': tus['n_unscored']}
            per_run.append(run_rec)
            rows.append({**row, 'curves': os.path.join(run_dir, 'curves.png')})
    runs = pd.DataFrame(rows)
    mets = ['accuracy', 'macro_f1'] + [f'f1_{c}' for c in classes]
    if tus is not None:
        mets += ['tusimple_accuracy', 'tusimple_macro_f1'] + sorted(
            c for c in rows[0] if c.startswith('tusimple_f1_'))
    seeds = {a['name']: {m: evaluate.seed_summary(runs.loc[runs.arm == a['name'], m]) for m in mets}
             for a in cfg['arms']}
    table = pd.DataFrame([{'arm': a, **{m: pm(s[m]) for m in mets if not m.startswith('tusimple')}}
                          for a, s in seeds.items()])
    if tus is not None:
        transfer = pd.DataFrame([{'arm': a, 'bdd_macro_f1': pm(s['macro_f1']),
                                  'tusimple_accuracy': pm(s['tusimple_accuracy']),
                                  'tusimple_macro_f1_present_classes': pm(s['tusimple_macro_f1']),
                                  **{m: pm(s[m]) for m in mets if m.startswith('tusimple_f1_')},
                                  'n_boxes': int(len(tus['y_ok']) + len(tus['y_fail']))} for a, s in seeds.items()])
        transfer_status = f"evaluated on {tus['path']}"
    else:
        transfer, transfer_status = 'skipped: no tusimple_boxes.csv', 'skipped: no tusimple_boxes.csv'
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'test_set': test_npz,
               'n_test': int(len(y_test)), 'test_class_counts': np.bincount(y_test, minlength=len(classes)).tolist(),
               'seed_summary': seeds, 'domain_transfer': transfer_status, 'runs': per_run}
    write_metrics(out_dir, metrics, [('Mean +- std over seeds (BDD100K test crops)', table),
                                     ('Domain transfer: TuSimple boxes (PSEUDO-LABELS from a COCO detector, spot-checked; '
                                      'see annotations/tusimple_boxes_README.md)', transfer),
                                     ('Per seed (learning curves in each run folder)', runs)])
    return metrics


def run_e2(cfg: dict) -> dict:
    """E2: dense MLP vs object CNN (arms differ only in train.object.model)."""
    return run_classifier_exp(cfg)


def run_e3(cfg: dict) -> dict:
    """E3: object CNN without vs with affine augmentation (arms differ only in train.object.augment)."""
    return run_classifier_exp(cfg)


def e4_backgrounds(cfg: dict) -> list[np.ndarray]:
    """Road backgrounds for synthetic sign warps: TuSimple test images, else the fallback folder."""
    eb = cfg.get('e4_backgrounds', {})
    n = int(eb.get('n', 20))
    paths = []
    try:
        from rsa import data
        ids = data.read_splits(cfg['paths']['splits'], 'tusimple')['test'][:n]
        paths = [os.path.join(cfg['paths']['tusimple_root'], i) for i in ids]
    except Exception as e:  # TuSimple not prepared yet: fall back, and say so
        log.warning('no TuSimple test split for E4 backgrounds (%s); using fallback folder', e)
    bgs = [b for b in (cv2.imread(p) for p in paths) if b is not None]
    if not bgs:
        bgs = [b for b in (cv2.imread(p) for p in list_images([eb.get('fallback_dir', 'samples')])[:n])
               if b is not None]
    if not bgs:
        raise SystemExit('E4 needs road background images (TuSimple test split or samples/)')
    return bgs


def run_e4(cfg: dict) -> dict:
    """E4: affine vs homography. Synthetic warps (mild vs strong, paired per trial, exact H) and,
    when annotations/sign_corners.json exists, real photos (success rate, normalized corner
    error, false positives). Success = matched AND corner error / true diagonal < sign.success_norm.
    """
    from rsa import evaluate, signs
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    refs = load_refs(cfg, None)
    if not refs:
        raise SystemExit(f"no reference images in {cfg['paths']['refs']}")
    sc, bs = cfg['sign'], cfg['bootstrap']
    models_ = [a['model'] for a in cfg['arms']]
    df = signs.run_e4(refs, e4_backgrounds(cfg), cfg, sc['e4']['n_per_ref'], cfg.get('seed', 0))
    df = df[df['model'].isin(models_)]
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'trials.csv'), index=False)
    summ = signs.summarize_e4(df)
    # Paired CI in normalized units, so 'success' below is the same rule as signs.summarize_e4.
    success_norm = float(sc.get('success_norm', 0.03))
    paired = evaluate.sign_paired_comparison(df.assign(corner_err=df['corner_err_norm']), 'affine', 'homography',
                                             success_px=success_norm, n_resamples=bs['n_resamples'],
                                             seed=cfg.get('seed', 0), confidence=bs['confidence'])
    ptab = pd.DataFrame([{'strength': k, **v['counts'],
                          **{f'err_norm_diff_{q}': v['err_diff'][q] for q in ('mean', 'low', 'high')},
                          **{f'success_diff_{q}': v['success_diff'][q] for q in ('mean', 'low', 'high')}}
                         for k, v in paired.items()])
    real, real_tab, fp_tab = run_e4_real(cfg, refs, models_, out_dir)
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'n_refs': len(refs),
               'success_norm': success_norm, 'synthetic': summ.to_dict('records'),
               'paired_homography_minus_affine': paired, 'real_photos': real}
    write_metrics(out_dir, metrics, [
        ('Synthetic warps per strength and model (succ@t = matched and normalized corner error < t)', summ),
        ('Paired homography - affine on synthetic trials (normalized median error diff, success diff; 95% CI)', ptab),
        ('Real photos per model', real_tab), ('Real photos: false positives', fp_tab)])
    return metrics


def run_e4_real(cfg: dict, refs: list, models_: list, out_dir: str):
    """Real-photo part of E4 via signs.run_real; skipped (and said so) without sign_corners.json."""
    from rsa import signs
    corners = cfg['paths'].get('sign_corners', 'annotations/sign_corners.json')
    if not os.path.exists(corners):
        msg = f'skipped: no {corners}'
        return msg, msg, msg
    # Image paths in sign_corners.json are relative to its folder (annotations/).
    root = os.path.dirname(os.path.abspath(corners))
    # Negative scenes (no reference visible) only add false-positive opportunities.
    neg_path = cfg['paths'].get('sign_negatives', os.path.join(root, 'sign_negatives.json'))
    negatives = json.load(open(neg_path)) if os.path.exists(neg_path) else []
    rows, fps = zip(*(signs.run_real(refs, corners, root, cfg, m, negatives=negatives) for m in models_))
    real, fp = pd.concat(rows, ignore_index=True), pd.concat(fps, ignore_index=True)
    real.to_csv(os.path.join(out_dir, 'real_trials.csv'), index=False)
    fp.to_csv(os.path.join(out_dir, 'real_false_positives.csv'), index=False)
    tab = signs.summarize_e4(real, by=('model',))
    # FP opportunities: every (image, reference) pair that was not annotated.
    n_img = real.groupby('model')['image'].nunique() + len(negatives)
    n_ann = real.groupby('model').size()
    fp_tab = pd.DataFrame([{'model': m, 'n_false_pos': int((fp['model'] == m).sum()),
                            'n_opportunities': int(n_img.get(m, 0) * len(refs) - n_ann.get(m, 0))}
                           for m in models_])
    fp_tab['fp_rate'] = fp_tab['n_false_pos'] / fp_tab['n_opportunities'].replace(0, np.nan)
    return {'per_model': tab.to_dict('records'), 'false_positives': fp_tab.to_dict('records'),
            'corners': corners}, tab, fp_tab


# ---------------------------------------------------------------- argparse

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Road Scene Analyzer (CSE 353)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('prep', help='read datasets once, write splits/ and cache/*.npz')
    s.add_argument('--config', default='configs/E1.yaml')
    s.add_argument('--which', choices=['all', 'tusimple', 'bdd'], default='all')
    s.set_defaults(func=cmd_prep)

    s = sub.add_parser('train', help='train the models of a config into runs/')
    s.add_argument('config')
    s.add_argument('--model', help='train block key or model name (lane_cnn, object_cnn, dense)')
    s.add_argument('--seed', type=int)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser('predict', help='images + boxes.csv -> overlay, top view, CSV, geometry JSON')
    s.add_argument('--config', required=True)
    s.add_argument('--images', nargs='+', required=True, help='image files or one folder')
    s.add_argument('--boxes', help='CSV with image_id,x,y,width,height')
    s.add_argument('--out', required=True)
    s.add_argument('--lane-weights')
    s.add_argument('--object-weights')
    s.add_argument('--object-model', help='architecture check for the object weights')
    s.add_argument('--refs', help='folder of reference sign images')
    s.add_argument('--stub', action='store_true', help='use dummy seams when weights are missing')
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser('evaluate', help='score predictions.csv against ground-truth boxes')
    s.add_argument('--pred', required=True)
    s.add_argument('--gt', default='annotations/tusimple_boxes.csv')
    s.add_argument('--label-col', default='label')
    s.add_argument('--config', default='configs/E1.yaml')
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser('exp', help='run one experiment end to end (E1..E4)')
    s.add_argument('config')
    s.add_argument('--allow-untuned', action='store_true',
                   help='E1 only: run on test without runs/<name>/tuned.yaml (result marked UNTUNED)')
    s.set_defaults(func=cmd_exp)

    s = sub.add_parser('tune', help='tune lane thresholds on the TuSimple validation split')
    s.add_argument('config')
    s.set_defaults(func=cmd_tune)

    s = sub.add_parser('exp-preproc', help='gray/hsv x gaussian/bilateral comparison on validation')
    s.add_argument('config')
    s.set_defaults(func=cmd_preproc)

    s = sub.add_parser('pick-points', help='click 4 road points and save a camera YAML')
    s.add_argument('image')
    s.add_argument('--out', required=True)
    s.add_argument('--topview-wh', type=int, nargs=2, default=[640, 720])
    s.set_defaults(func=cmd_pick_points)

    s = sub.add_parser('demo', help='end-to-end example on samples/')
    s.add_argument('--config', default='configs/demo.yaml')
    s.add_argument('--stub', action='store_true', help='use the dummy seams even if weights exist')
    s.set_defaults(func=cmd_demo)
    return ap


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
