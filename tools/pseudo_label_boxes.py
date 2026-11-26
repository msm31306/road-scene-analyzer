"""Pseudo-label object boxes on a seeded, tag-stratified subset of TuSimple TEST images.

These boxes replace hand-drawn boxes for the domain-transfer row of E2/E3 and the overlay
examples. They are PSEUDO-LABELS from a COCO-pretrained detector (see
annotations/tusimple_boxes_README.md); the metric computed on them measures agreement with that
detector, not true accuracy.

Pipeline:
  1. select images: seeded, stratified over cache/tusimple_tags.csv tags (all rare tags kept);
  2. torchvision fasterrcnn_resnet50_fpn_v2 (COCO weights), keep car/bus/motorcycle (+ truck as
     an unscored 'truck' label) with merged vehicle score >= --thr, short side >= --min-side, clipped to image;
  3. 1-2 background boxes per image, IoU < 0.05 (padded extent) to EVERY detection of any COCO
     class with score >= --bg-exclude-thr, short side drawn from the kept vehicle box sizes;
  4. apply annotations/tusimple_boxes_corrections.csv (drop / relabel / add, matched by IoU);
  5. write annotations/tusimple_boxes.csv and optional contact sheets for the spot check.

Usage:
  .venv/bin/python tools/pseudo_label_boxes.py [--device cpu] [--raw-cache path.json] [--sheets]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO_MAP = {3: 'car', 6: 'bus', 4: 'motorcycle', 8: 'truck'}  # truck -> unscored label
COLORS = {'car': (0, 255, 0), 'bus': (255, 128, 0), 'motorcycle': (255, 0, 255),
          'truck': (0, 255, 255), 'background': (255, 255, 255)}


def select_images(tags_csv, split_txt, n_total, seed):
    """Tag-stratified seeded sample: every image of tags with <= 5 test images, shadow and easy
    share the rest (shadow over-represented relative to its frequency, about 45/55)."""
    test = [l.strip() for l in open(split_txt) if l.strip()]
    tags = pd.read_csv(tags_csv)
    tags = tags[tags['image_id'].isin(set(test))].drop_duplicates('image_id')
    tags = tags.sort_values('image_id').reset_index(drop=True)
    rng = np.random.default_rng(seed)
    counts = tags['tag'].value_counts()
    rare = [t for t in counts.index if counts[t] <= 5]
    picked = list(tags[tags['tag'].isin(rare)]['image_id'])
    rest = n_total - len(picked)
    common = sorted([t for t in counts.index if t not in rare and t != 'easy'])
    quota = {t: min(int(counts[t]), int(round(rest * 0.45 / max(len(common), 1)))) for t in common}
    quota['easy'] = rest - sum(quota.values())
    for t, q in sorted(quota.items()):
        ids = list(tags[tags['tag'] == t]['image_id'])
        picked += [ids[i] for i in sorted(rng.choice(len(ids), size=min(q, len(ids)), replace=False))]
    tag_of = dict(zip(tags['image_id'], tags['tag']))
    return sorted(picked), tag_of


def run_detector(paths, root, device):
    import torch
    from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                              fasterrcnn_resnet50_fpn_v2)
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05).eval().to(device)
    out = {}
    with torch.no_grad():
        for i, iid in enumerate(paths):
            img = cv2.imread(os.path.join(root, iid), cv2.IMREAD_COLOR)
            t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
            r = model([t.to(device)])[0]
            out[iid] = {'boxes': r['boxes'].cpu().numpy().round(2).tolist(),
                        'labels': r['labels'].cpu().numpy().tolist(),
                        'scores': r['scores'].cpu().numpy().round(4).tolist(),
                        'wh': [img.shape[1], img.shape[0]]}
            print(f'  [{i + 1}/{len(paths)}] {iid}: {len(r["boxes"])} raw', file=sys.stderr)
    return out, str(weights)


def iou_xywh(box, boxes):
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter, 1e-9)


def vehicle_boxes(det, thr, min_side, merge_iou=0.7):
    """Vehicle boxes with a class-agnostic VEHICLE score.

    Faster R-CNN scores each proposal with a softmax over COCO classes, then regresses and NMSes
    per class, so one pickup/SUV often appears twice (car 0.65 + truck 0.30 on the same box) and
    falls below the threshold in both classes. We therefore cluster car/bus/motorcycle/truck
    detections that overlap with IoU >= merge_iou (greedy, highest score first), score a cluster
    by the SUM of its best score per class (capped at 1, i.e. P(vehicle) for that proposal),
    label it with the highest-scoring class, and keep the box of that top detection. This also
    removes cross-class duplicates (e.g. one trailer as both bus and truck).
    Returns rows [x, y, w, h, label, source, vehicle_score, class_score].
    """
    W, H = det['wh']
    cand = sorted([(s, lab, b) for b, lab, s in zip(det['boxes'], det['labels'], det['scores'])
                   if lab in COCO_MAP], key=lambda t: -t[0])
    used = [False] * len(cand)
    rows = []
    for i, (s, lab, b) in enumerate(cand):
        if used[i]:
            continue
        xywh = [b[0], b[1], b[2] - b[0], b[3] - b[1]]
        best = {lab: s}
        for j in range(i + 1, len(cand)):
            if used[j]:
                continue
            bj = cand[j][2]
            if iou_xywh(xywh, [[bj[0], bj[1], bj[2] - bj[0], bj[3] - bj[1]]])[0] >= merge_iou:
                used[j] = True
                best[cand[j][1]] = max(best.get(cand[j][1], 0), cand[j][0])
        vscore = min(1.0, sum(best.values()))
        if vscore < thr:
            continue
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
        w, h = x2 - x1, y2 - y1
        if min(w, h) < min_side:
            continue
        rows.append([x1, y1, w, h, COCO_MAP[lab], 'pseudo_fasterrcnn', round(vscore, 4), s])
    return rows


def overlap_min(box, boxes):
    """Intersection over the SMALLER of the two areas: catches containment, which IoU misses
    (a small background box inside a large truck, or a large one swallowing a distant car)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(np.minimum(box[2] * box[3], boxes[:, 2] * boxes[:, 3]), 1e-9)


def background_boxes(det, sizes, rng, bg_thr, pad=0.10, max_iou=0.05, tries=500):
    """1-2 boxes whose padded extent has IoU < 0.05 AND intersection/min-area < 0.05 with every
    detection of any COCO class with score >= bg_thr (low on purpose: a background crop must not
    hide a vehicle the detector was unsure about). Short side drawn from the kept vehicle boxes."""
    W, H = det['wh']
    excl = [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2), s in zip(det['boxes'], det['scores'])
            if s >= bg_thr]
    n = int(rng.integers(1, 3))
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        s = float(rng.choice(sizes)) * float(np.exp(rng.uniform(-0.2, 0.2)))
        ar = float(np.exp(rng.uniform(np.log(0.67), np.log(1.5))))
        w, h = (s * ar, s) if ar >= 1 else (s, s / ar)
        if w >= W or h >= H:
            continue
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        padded = np.array([x - pad * w, y - pad * h, w * (1 + 2 * pad), h * (1 + 2 * pad)])
        if (np.all(iou_xywh(padded, excl + [b[:4] for b in out]) < max_iou)
                and np.all(overlap_min(padded, excl) < max_iou)):
            out.append([round(x, 2), round(y, 2), round(w, 2), round(h, 2)])
    return [b + ['background', 'sampled_background', np.nan, np.nan] for b in out]


def apply_corrections(df, path):
    """Each correction row matches the output box of the same image with the highest IoU (>= 0.5)
    to (x, y, width, height). action: drop | relabel (to new_label) | add (new box, new_label)."""
    if not os.path.exists(path):
        return df, []
    corr = pd.read_csv(path, comment='#')
    log = []
    df = df.copy()
    keep = np.ones(len(df), bool)
    adds = []
    for c in corr.itertuples():
        box = [c.x, c.y, c.width, c.height]
        if c.action == 'add':
            adds.append({'image_id': c.image_id, 'x': c.x, 'y': c.y, 'width': c.width,
                         'height': c.height, 'label': c.new_label, 'source': 'manual_correction',
                         'score': np.nan, 'class_score': np.nan})
            log.append(f'add {c.new_label} {c.image_id}')
            continue
        idx = np.flatnonzero((df['image_id'] == c.image_id).to_numpy())
        if len(idx) == 0:
            raise SystemExit(f'correction for unknown image {c.image_id}')
        ious = iou_xywh(box, df.iloc[idx][['x', 'y', 'width', 'height']].to_numpy())
        j = idx[int(np.argmax(ious))]
        if ious.max() < 0.5:
            raise SystemExit(f'correction matches no box (best IoU {ious.max():.2f}): {c}')
        if c.action == 'drop':
            keep[j] = False
        elif c.action == 'relabel':
            df.iloc[j, df.columns.get_loc('label')] = c.new_label
            df.iloc[j, df.columns.get_loc('source')] = df.iloc[j]['source'] + '+relabel'
        else:
            raise SystemExit(f'unknown action {c.action}')
        log.append(f'{c.action} {df.iloc[j]["label"]} {c.image_id} ({c.note})')
    df = df[keep]
    if adds:
        df = pd.concat([df, pd.DataFrame(adds)], ignore_index=True)
    return df.sort_values(['image_id', 'source', 'x']).reset_index(drop=True), log


def contact_sheets(df, ids, tag_of, root, out_path, per_sheet=12, cols=3, tw=640):
    """Downscaled images with numbered boxes; several sheets (_1, _2, ...) for legibility."""
    paths = []
    sc = tw / 1280
    for k in range(0, len(ids), per_sheet):
        tiles = []
        for n, iid in enumerate(ids[k:k + per_sheet]):
            img = cv2.imread(os.path.join(root, iid))
            img = cv2.resize(img, (tw, int(img.shape[0] * tw / img.shape[1])))
            for i, r in enumerate(df[df['image_id'] == iid].itertuples()):
                col = COLORS.get(r.label, (0, 0, 255))
                p1 = (int(r.x * sc), int(r.y * sc)); p2 = (int((r.x + r.width) * sc), int((r.y + r.height) * sc))
                cv2.rectangle(img, p1, p2, col, 2 if r.label != 'background' else 1)
                txt = f'{i}:{r.label[:4]}' + ('' if np.isnan(r.score) else f' {r.score:.2f}')
                cv2.putText(img, txt, (p1[0], max(12, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(img, txt, (p1[0], max(12, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            head = f'#{k + n} [{tag_of.get(iid, "?")}] {iid}'
            cv2.putText(img, head, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, head, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        p = out_path if k == 0 and len(ids) <= per_sheet else out_path.replace('.jpg', f'_{k // per_sheet + 1}.jpg')
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--seed', type=int, default=353)
    ap.add_argument('--thr', type=float, default=0.7)
    ap.add_argument('--min-side', type=float, default=24)
    ap.add_argument('--bg-exclude-thr', type=float, default=0.2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--raw-cache', default=None, help='json of raw detections (reused if present)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'annotations', 'tusimple_boxes.csv'))
    ap.add_argument('--corrections', default=os.path.join(ROOT, 'annotations', 'tusimple_boxes_corrections.csv'))
    ap.add_argument('--no-corrections', action='store_true')
    ap.add_argument('--sheets', action='store_true')
    a = ap.parse_args()
    root = os.path.join(ROOT, 'data', 'tusimple')
    ids, tag_of = select_images(os.path.join(ROOT, 'cache', 'tusimple_tags.csv'),
                                os.path.join(ROOT, 'splits', 'tusimple_test.txt'), a.n, a.seed)
    print('selected', len(ids), pd.Series([tag_of[i] for i in ids]).value_counts().to_dict(), file=sys.stderr)
    if a.raw_cache and os.path.exists(a.raw_cache):
        raw = json.load(open(a.raw_cache))
        assert set(ids) <= set(raw), 'raw cache does not cover the selection'
    else:
        raw, wname = run_detector(ids, root, a.device)
        print('weights', wname, file=sys.stderr)
        if a.raw_cache:
            json.dump(raw, open(a.raw_cache, 'w'))
    rows = []
    for iid in ids:
        rows += [[iid] + r for r in vehicle_boxes(raw[iid], a.thr, a.min_side)]
    sizes = np.array([min(r[3], r[4]) for r in rows]) if rows else np.array([48.0])
    rng = np.random.default_rng(a.seed)
    for iid in ids:
        rows += [[iid] + r for r in background_boxes(raw[iid], sizes, rng, a.bg_exclude_thr)]
    df = pd.DataFrame(rows, columns=['image_id', 'x', 'y', 'width', 'height', 'label', 'source', 'score',
                                     'class_score'])
    for c in ('x', 'y', 'width', 'height'):
        df[c] = df[c].astype(float).round(1)
    df = df.sort_values(['image_id', 'source', 'x']).reset_index(drop=True)
    log = []
    if not a.no_corrections:
        df, log = apply_corrections(df, a.corrections)
    df.to_csv(a.out, index=False)
    print('\n'.join(log), file=sys.stderr)
    print('wrote', a.out, len(df), 'boxes on', df['image_id'].nunique(), 'images;',
          df['label'].value_counts().to_dict(), file=sys.stderr)
    if a.sheets:
        for p in contact_sheets(df, ids, tag_of, root, a.out.replace('.csv', '_check.jpg')):
            print('sheet', p, file=sys.stderr)


if __name__ == '__main__':
    main()
