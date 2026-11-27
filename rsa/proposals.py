"""Automatic vehicle box PROPOSALS for the GUI, so a dropped photo needs no manual box clicks.

The project brief makes automatic box detection optional: the graded object task is to CLASSIFY
given boxes with our own CNN. This module only answers "where might a vehicle be"; the class that
the GUI shows and exports is always the one predicted by OUR object CNN
(rsa.models.make_crop_classifier) on rsa.data.letterbox_crop crops of these boxes.

Two proposal sources:
  * detector_proposals: a pretrained COCO detector (torchvision fasterrcnn_resnet50_fpn_v2,
    weights='DEFAULT'), used ONLY as an optional region proposer. Its class name is kept as
    'proposal_label' for transparency and is never used as the final class.
  * sliding_window_proposals: classical multi-scale sliding windows below the horizon, scored by
    our own CNN only (no external model). Slower and noisier, but fully our model.

All boxes are x, y, width, height in px of the image that was passed in (the GUI passes the
normalized 1280x720 frame).
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd

PROPOSAL_COLS = ['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score']

# COCO category ids of the torchvision detection models (91-id convention) we accept as vehicles.
COCO_VEHICLES = {2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus', 8: 'truck'}
DEFAULT_VEHICLES = ('car', 'motorcycle', 'bus', 'truck')

_DET_CACHE: dict = {}
_DET_LOCK = threading.Lock()  # gradio runs handlers in worker threads; load the detector once


def empty_proposals() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float if c != 'proposal_label' else object) for c in PROPOSAL_COLS})


def nms(boxes_xywh, scores, iou=0.5) -> np.ndarray:
    """Class-agnostic non-maximum suppression. Returns kept indices (int64), highest score first.

    boxes_xywh: (N, 4) x, y, width, height. Uses torchvision.ops.nms, which works on x1,y1,x2,y2,
    so the boxes are converted first. A box suppresses another when their IoU is > iou.
    """
    import torch
    from torchvision.ops import nms as tv_nms
    b = np.asarray(boxes_xywh, np.float32).reshape(-1, 4)
    s = np.asarray(scores, np.float32).reshape(-1)
    if len(b) == 0:
        return np.zeros(0, np.int64)
    xyxy = np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], axis=1)
    keep = tv_nms(torch.from_numpy(xyxy), torch.from_numpy(s), float(iou))
    return keep.numpy().astype(np.int64)


def load_detector(device='cpu'):
    """Pretrained COCO Faster R-CNN (ResNet50-FPN v2), loaded once per device and cached.

    The weights come from the torch hub cache (downloaded earlier by tools/pseudo_label_boxes.py);
    torchvision downloads them on first use if missing. Raises if they cannot be loaded; the
    caller reports that and falls back to manual boxes.
    """
    with _DET_LOCK:
        if device not in _DET_CACHE:
            from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                                      fasterrcnn_resnet50_fpn_v2)
            # Low internal threshold: our own score_thr is applied afterwards, per vehicle class.
            m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                           box_score_thresh=0.05)
            _DET_CACHE[device] = m.eval().to(device)
        return _DET_CACHE[device]


def detector_proposals(img_bgr, score_thr=0.4, min_side=16, device='cpu', nms_iou=0.6,
                       vehicles=DEFAULT_VEHICLES) -> pd.DataFrame:
    """Vehicle box proposals from a pretrained COCO detector (optional proposal step only).

    The detector (torchvision fasterrcnn_resnet50_fpn_v2, COCO weights) is NOT our model and its
    class is NOT the reported class: it only proposes regions. Each kept box is later cropped with
    rsa.data.letterbox_crop and classified by our object CNN, whose label is what the GUI shows.

    Steps: run the detector on the RGB image; keep detections whose COCO class is in `vehicles`
    (bicycle can be added) with score >= score_thr; drop boxes whose short side < min_side px
    (our CNN was trained on crops with short side >= 24, tiny boxes are guesses); class-agnostic
    NMS at nms_iou, because COCO often fires both 'car' and 'truck' on one pickup and we want one
    box per vehicle.
    Input: img_bgr uint8 (H, W, 3). Output: DataFrame PROPOSAL_COLS sorted by score descending.
    """
    import cv2
    import torch
    model = load_detector(device)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0)
    with torch.no_grad():
        r = model([t.to(device)])[0]
    boxes = r['boxes'].cpu().numpy().reshape(-1, 4)
    labels = r['labels'].cpu().numpy().reshape(-1)
    scores = r['scores'].cpu().numpy().reshape(-1)
    names = np.array([COCO_VEHICLES.get(int(k), '') for k in labels], dtype=object)
    h, w = img_bgr.shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    wh = boxes[:, 2:] - boxes[:, :2]
    keep = np.isin(names, list(vehicles)) & (scores >= score_thr) & (wh.min(axis=1) >= min_side)
    if not keep.any():
        return empty_proposals()
    xywh = np.concatenate([boxes[keep, :2], wh[keep]], axis=1)
    k = nms(xywh, scores[keep], nms_iou)
    out = pd.DataFrame(xywh[k].astype(float), columns=['x', 'y', 'width', 'height'])
    out['proposal_label'] = names[keep][k]
    out['proposal_score'] = scores[keep][k].astype(float)
    return out.reset_index(drop=True)


def clean_proposals(props: pd.DataFrame, img_wh, contain_thr=0.85, hood_bottom=0.95, hood_width=0.6) -> pd.DataFrame:
    """GUI/video post-filter for detector proposals (not used by any reported experiment).

    1) Ego hood: on dash-cam footage that shows the own bonnet, the detector proposes it as a car. A box whose
       bottom is at >= hood_bottom * H and whose width is >= hood_width * W is dropped (assumption: a real
       vehicle that wide and that close is rare while driving).
    2) Part duplicates: NMS misses a small box lying inside a bigger one (low IoU). A box is dropped when
       >= contain_thr of its own area lies inside a larger kept box with a higher proposal score.
    """
    if props is None or len(props) == 0:
        return props
    w, h = img_wh
    b = props[['x', 'y', 'width', 'height']].to_numpy(float)
    hood = (b[:, 1] + b[:, 3] >= hood_bottom * h) & (b[:, 2] >= hood_width * w)
    order = np.argsort(-props['proposal_score'].to_numpy(float), kind='stable')
    kept = []
    for i in order:
        if hood[i]:
            continue
        x1, y1, x2, y2 = b[i, 0], b[i, 1], b[i, 0] + b[i, 2], b[i, 1] + b[i, 3]
        area = max(b[i, 2] * b[i, 3], 1e-9)
        inside = False
        for j in kept:
            if b[j, 2] * b[j, 3] <= area:
                continue
            iw = min(x2, b[j, 0] + b[j, 2]) - max(x1, b[j, 0])
            ih = min(y2, b[j, 1] + b[j, 3]) - max(y1, b[j, 1])
            if iw > 0 and ih > 0 and iw * ih / area >= contain_thr:
                inside = True
                break
        if not inside:
            kept.append(i)
    return props.iloc[sorted(kept)].reset_index(drop=True)


def window_grid(img_wh, horizon_y, sizes=(48, 80, 128, 192), stride_frac=0.5, below_frac=0.25):
    """(N, 4) float x, y, w, h square windows for the sliding-window search.

    Why only near the road: a vehicle stands on the road, so its bottom edge is below the horizon.
    A window is kept when its bottom edge is at least below_frac * size below horizon_y (a car
    that sits right on the horizon is far away and small, so this mostly removes sky and
    building windows). Windows are clipped to lie fully inside the image.
    """
    w, h = int(img_wh[0]), int(img_wh[1])
    out = []
    for s in sizes:
        s = int(s)
        if s > min(w, h):
            continue
        step = max(1, int(round(s * stride_frac)))
        xs = list(range(0, w - s + 1, step))
        ys = [y for y in range(0, h - s + 1, step) if y + s >= horizon_y + below_frac * s]
        out += [(x, y, s, s) for y in ys for x in xs]
    return np.asarray(out, np.float64).reshape(-1, 4)


def sliding_window_proposals(img_bgr, classify_crops, cam=None, sizes=(48, 80, 128, 192), stride_frac=0.5,
                             score_thr=0.9, nms_iou=0.3, horizon_y=None, crop=64, pad=0.10,
                             classes=('background', 'car', 'bus', 'motorcycle'), max_windows=6000) -> pd.DataFrame:
    """Classical sliding-window proposals scored by OUR object CNN only (no external model).

    classify_crops: rsa.models.make_crop_classifier output, (N, crop, crop, 3) uint8 BGR ->
    (labels in `classes` order, max softmax scores). Each window is cropped with
    rsa.data.letterbox_crop (same crop and pad as training and the pipeline), classified in one
    batch, and windows our CNN calls non-background with score > score_thr are kept, then
    class-agnostic NMS. The horizon is horizon_y if given, else the vanishing point row of `cam`
    (intersection of the trapezoid sides), else 40% of the image height.
    Expect noise: square windows on a 4-class crop classifier were not trained as a detector, so
    road texture, signs and guard rails can pass. That is the honest cost of using only our model.
    Output: DataFrame PROPOSAL_COLS, proposal_label = our CNN class, proposal_score = its score.
    """
    from rsa import data
    h, w = img_bgr.shape[:2]
    if horizon_y is None:
        horizon_y = _horizon_from_cam(cam, h)
    win = window_grid((w, h), horizon_y, sizes, stride_frac)
    if len(win) > max_windows:
        # Bound the CPU time on huge inputs; an even subsample keeps every region represented.
        win = win[np.linspace(0, len(win) - 1, max_windows).round().astype(int)]
    if len(win) == 0:
        return empty_proposals()
    crops = np.stack([data.letterbox_crop(img_bgr, *b, size=crop, pad=pad) for b in win])
    labels, scores = classify_crops(crops)
    labels = np.asarray(labels).reshape(-1).astype(int)
    scores = np.asarray(scores, float).reshape(-1)
    keep = (labels != 0) & (scores > score_thr)  # index 0 is background in CLASSES
    if not keep.any():
        return empty_proposals()
    k = nms(win[keep], scores[keep], nms_iou)
    out = pd.DataFrame(win[keep][k], columns=['x', 'y', 'width', 'height'])
    out['proposal_label'] = [classes[i] for i in labels[keep][k]]
    out['proposal_score'] = scores[keep][k]
    return out.reset_index(drop=True)


def _horizon_from_cam(cam, img_h):
    """Row of the vanishing point of the camera trapezoid (sides TL-BL and TR-BR), or 0.4 * img_h."""
    if cam is None:
        return 0.4 * img_h
    s = np.asarray(cam['src'], np.float64).reshape(4, 2)
    tl, tr, br, bl = s
    d1, d2 = tl - bl, tr - br
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return 0.4 * img_h
    t = ((br[0] - bl[0]) * d2[1] - (br[1] - bl[1]) * d2[0]) / den
    y = bl[1] + t * d1[1]
    return float(np.clip(y, 0, img_h)) if np.isfinite(y) else 0.4 * img_h
