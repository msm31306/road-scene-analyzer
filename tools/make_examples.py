"""Render the visual examples the brief asks for (at least 6, at least 3 failures or difficult cases).

Selection is made from runs/E1/per_image.csv (TuSimple TEST split, both E1 arms), by rule, not by eye:
  success      : 2 'easy' images where both arms are valid and the CNN-arm MAE is lowest
  cnn_fixed    : 2 images with the largest MAE drop (classical -> CNN), both arms valid
  shadow       : 1 'shadow' image with median CNN-arm MAE (a typical difficult case)
  failure      : 2 images where the CNN arm has the highest MAE (wrong boundary chosen)
  invalid      : 1 image where the CNN arm reports insufficient_evidence
Each example is a side-by-side panel: classical arm overlay | CNN-filtered arm overlay, with ground-truth
lane points (blue/red dots) at the evaluation rows, plus object boxes (pseudo-label boxes when the image
has them, else none) classified by the object CNN, and a caption line with tag and MAE of both arms.

Usage: .venv/bin/python tools/make_examples.py [--config configs/E1.yaml] [--out docs/examples]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsa import data, lanes, models, pipeline  # noqa: E402


def pick(df):
    both = df[df.valid_classical.astype(bool) & df.valid_cnn.astype(bool)]
    sel = []
    sel += [('success', r) for r in both[both.tag == 'easy'].nsmallest(2, 'mae_cnn').itertuples()]
    sel += [('cnn_fixed', r) for r in both.nsmallest(2, 'mae_diff').itertuples()]
    sh = both[both.tag == 'shadow'].sort_values('mae_cnn')
    if len(sh):
        sel.append(('shadow_typical', list(sh.itertuples())[len(sh) // 2]))
    sel += [('failure', r) for r in df[df.valid_cnn.astype(bool)].nlargest(2, 'mae_cnn').itertuples()]
    inv = df[~df.valid_cnn.astype(bool)]
    if len(inv):
        sel.append(('invalid', next(inv.itertuples())))
    return sel


def render(img, image_id, boxes, cam, cfg, scorer, classify, gt, patch_filter):
    c = dict(cfg, lane=dict(cfg['lane'], patch_filter=patch_filter))
    fr = pipeline.run(img, image_id, boxes, cam, c, score_patches=scorer if patch_filter else None,
                      classify_crops=classify)
    tmp = os.path.join('runs', '_examples_tmp')
    paths = pipeline.export(fr, img, tmp)
    out = cv2.imread(paths['overlay'])
    for side, col in (('left', (255, 0, 0)), ('right', (0, 0, 255))):
        for y, x in zip(cfg['eval_rows'], gt[side]):
            if np.isfinite(x):
                cv2.circle(out, (int(round(x)), int(y)), 6, col, -1)
    return out, fr.lane_status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/E1.yaml')
    ap.add_argument('--out', default='docs/examples')
    a = ap.parse_args()
    cfg = pipeline.load_config(a.config)
    cam = lanes.load_camera(cfg['camera'])
    dev = models.get_device('cpu')
    scorer = models.make_patch_scorer(cfg['paths']['lane_weights'], dev)
    classify = models.make_crop_classifier(cfg['paths']['object_weights'], dev)
    per = pd.read_csv(os.path.join(cfg['paths']['runs'], 'E1', 'per_image.csv'))
    labels = data.read_tusimple(cfg['paths']['tusimple_root'], cfg['paths']['tusimple_test_labels']).set_index('image_id')
    bx = pd.read_csv(cfg['paths']['tusimple_boxes']) if os.path.exists(cfg['paths']['tusimple_boxes']) else None
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for i, (kind, r) in enumerate(pick(per)):
        lab = labels.loc[r.image_id]
        img = cv2.imread(lab.path)
        gt = data.ego_ground_truth(lab.lanes, lab.h_samples, img.shape[1], cfg['eval_rows'])
        b = (bx[bx.image_id == r.image_id][['image_id', 'x', 'y', 'width', 'height']].reset_index(drop=True)
             if bx is not None else None)
        if b is None or not len(b):
            b = pd.DataFrame(columns=['image_id', 'x', 'y', 'width', 'height'])
        left, st_a = render(img, r.image_id, b, cam, cfg, scorer, classify, gt, False)
        right, st_b = render(img, r.image_id, b, cam, cfg, scorer, classify, gt, True)
        panel = np.hstack([left, right])
        cap = (f'{i + 1}. {kind} | tag {r.tag} | classical MAE {r.mae_classical:.1f}px ({st_a}) | '
               f'CNN-filtered MAE {r.mae_cnn:.1f}px ({st_b}) | dots = ground truth')
        bar = np.full((48, panel.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, cap, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        name = f'{i + 1:02d}_{kind}.jpg'
        cv2.imwrite(os.path.join(a.out, name), cv2.resize(np.vstack([bar, panel]), None, fx=0.5, fy=0.5))
        rows.append({'file': name, 'kind': kind, 'image_id': r.image_id, 'tag': r.tag,
                     'mae_classical': r.mae_classical, 'mae_cnn': r.mae_cnn,
                     'status_classical': st_a, 'status_cnn': st_b, 'n_boxes': len(b)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'examples.csv'), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
