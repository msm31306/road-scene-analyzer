"""Grad-CAM for our own CNNs (ObjectCNN, LaneCNN), its faithfulness test and the GUI helper (E9).

Written by us with a forward hook plus a tensor gradient hook (no pytorch-grad-cam, no captum).
Grad-CAM (Selvaraju et al. 2017): for a target class c and a conv activation A (K, h, w),
    alpha_k = mean over (i, j) of d y_c / d A_k[i, j]       (y_c = class logit, before softmax)
    L_c     = ReLU(sum_k alpha_k A_k)                        (h, w), upsampled to the input size.

Conventions: crops are OpenCV BGR uint8 (N, H, W, 3), the same input the classifier gets
(rsa.models.to_input). Maps are float32 (N, H, W) in [0, 1] in CROP pixel coordinates.

Faithfulness (Petsiuk et al. 2018, RISE): deletion removes pixels most-important-first and
records the target-class probability (a faithful map makes it fall fast: low AUC is better);
insertion starts from a blurred crop and puts pixels back (a faithful map makes it rise fast:
high AUC is better). Baselines: a random map and a centre Gaussian (BDD crops are letterboxed
around the object, so "the middle matters" is the honest prior a map must beat).
Sanity check (Adebayo et al. 2018): maps of a randomly initialised network must differ from
the trained network's maps; reported as Spearman rank correlation per crop.
"""
import json
import logging
import os
import time

import cv2
import numpy as np
import torch
from torch import nn

from rsa import models

log = logging.getLogger(__name__)

# Default target layer per model type, chosen on VAL by run_e9 (rule: max mean insertion AUC -
# deletion AUC; runs/E9/layer_choice_val.csv, runs/E9/tuned.yaml). ObjectCNN: the ReLU of block
# 3 (16x16 on a 64 px crop), which beat the last-block ReLU (8x8) and the last-block pool output
# (4x4): on 64 px crops the 8x8 grid is too coarse to separate the object from its context.
# LaneCNN: the ReLU of the last block (8x8 on a 32 px patch), ahead of block 2 (16x16) and the
# pooled output (4x4).
DEFAULT_LAYER = {'ObjectCNN': 'features.2.2', 'LaneCNN': 'features.2.2'}


# --------------------------------------------------------------------------------------
# Core Grad-CAM
# --------------------------------------------------------------------------------------
def resolve_layer(model, layer=None) -> nn.Module:
    """layer: None (DEFAULT_LAYER of the model class, else the last nn.Sequential conv block),
    a dotted submodule name ('features.3.2') or an nn.Module of the model -> nn.Module."""
    if isinstance(layer, nn.Module):
        return layer
    if layer is None:
        layer = DEFAULT_LAYER.get(type(model).__name__)
        if layer is None:                  # unknown CNN: last child of model.features
            return list(model.features.children())[-1]
    return model.get_submodule(layer)


def _target_scores(logits, target):
    """logits (N, C) and target (N,) long -> (N,) score to differentiate. A one-logit binary
    model (LaneCNN, C == 1) has score +logit for class 1 and -logit for class 0, because
    log P(1)/P(0) = logit, so -logit is the evidence for class 0."""
    if logits.shape[1] == 1:
        sign = target.float() * 2 - 1
        return logits[:, 0] * sign
    return logits.gather(1, target.view(-1, 1))[:, 0]


def predicted_class(logits, logit_bias=None):
    """(N, C) numpy logits -> (N,) int64 predicted class, with the post-hoc logit bias the GUI
    uses (the bias moves the argmax; temperature never does). C == 1: logit > 0."""
    logits = np.asarray(logits, np.float32)
    if logits.shape[1] == 1:
        return (logits[:, 0] > 0).astype(np.int64)
    if logit_bias is not None:
        logits = logits + np.asarray(logit_bias, np.float32)
    return logits.argmax(1).astype(np.int64)


def gradcam(model, x, target_class=None, layer=None, logit_bias=None, return_logits=False):
    """Grad-CAM maps for a batch.

    model: an nn.Module in eval mode (BN on running stats, dropout off). x: float32 tensor
    (N, 3, H, W), ALREADY normalized (rsa.models.to_input), or uint8 (N, H, W, 3) BGR numpy,
    which is converted with the model's own normalization. target_class: None (the predicted
    class, after logit_bias if given), an int, or an (N,) array. layer: see resolve_layer.
    Returns float32 numpy (N, H, W) in [0, 1] (each map divided by its own max; an all-zero
    map stays zero), plus the (N, C) logits if return_logits.

    Why a tensor hook and not register_full_backward_hook: our conv blocks use
    ReLU(inplace=True), and a module backward hook on an in-place module raises in PyTorch. The
    forward hook keeps the activation and registers a hook on that tensor, which receives
    d score / d activation during backward. Batched: in eval mode the samples are independent,
    so the gradient of the SUM of the target scores is each sample's own gradient."""
    model.eval()
    device = next(model.parameters()).device
    if isinstance(x, np.ndarray) and x.dtype == np.uint8:
        x = models.to_input(x, device, getattr(model, 'normalize', None))
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    module = resolve_layer(model, layer)
    store = {}

    def fwd_hook(_m, _inp, out):
        store['act'] = out

        def grad_hook(g):
            store['grad'] = g
        out.register_hook(grad_hook)

    handle = module.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            if target_class is None:
                tgt = predicted_class(logits.detach().cpu().numpy(), logit_bias)
            else:
                tgt = np.broadcast_to(np.asarray(target_class, np.int64), (x.shape[0],))
            tgt_t = torch.tensor(np.array(tgt, dtype=np.int64), device=device)
            score = _target_scores(logits, tgt_t).sum()
            model.zero_grad(set_to_none=True)
            score.backward()
    finally:
        handle.remove()
    model.zero_grad(set_to_none=True)     # leave no parameter gradients behind
    act, grad = store['act'].detach(), store['grad'].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)                       # alpha_k, (N, K, 1, 1)
    cam = torch.relu((weights * act).sum(1, keepdim=True))              # (N, 1, h, w)
    cam = nn.functional.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)[:, 0]
    mx = cam.flatten(1).max(1).values.view(-1, 1, 1)
    cam = torch.where(mx > 0, cam / mx.clamp_min(1e-12), torch.zeros_like(cam))
    out = cam.clamp(0, 1).float().cpu().numpy()
    if return_logits:
        return out, logits.detach().float().cpu().numpy()
    return out


def overlay(img_bgr, heat, alpha=0.45, colormap=cv2.COLORMAP_JET, size=None):
    """Blend a heat map over a BGR uint8 image. heat (H, W) in [0, 1] (resized to the image if
    needed). size: optional output side in px (nearest-neighbour upscale of a 64 px crop keeps
    the pixels visible). Returns BGR uint8 (H, W, 3); red = high Grad-CAM."""
    img = np.asarray(img_bgr, np.uint8)
    h = np.clip(np.nan_to_num(np.asarray(heat, np.float32)), 0, 1)
    if h.shape != img.shape[:2]:
        h = cv2.resize(h, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap((h * 255).astype(np.uint8), colormap)
    out = cv2.addWeighted(img, 1 - alpha, color, alpha, 0)
    if size:
        out = cv2.resize(out, (int(size), int(size)), interpolation=cv2.INTER_NEAREST)
    return out


# --------------------------------------------------------------------------------------
# GUI helper: explain the class the GUI predicts
# --------------------------------------------------------------------------------------
_MODEL_CACHE = {}


def load_explainer(weights_path, device='cpu', logit_bias='auto', temperature='auto'):
    """Checkpoint -> (model, bias (K,) or None, temperature or None), cached per file + mtime.
    bias / temperature resolve exactly as in rsa.models.make_crop_classifier, so the explained
    class is the class the GUI shows. Default device cpu: one 64 px crop is faster on the CPU
    than an MPS round trip."""
    key = (os.path.abspath(weights_path), os.path.getmtime(weights_path), str(device), str(logit_bias),
           str(temperature))
    if key not in _MODEL_CACHE:
        model, _ = models.load_checkpoint(weights_path, models.get_device(device))
        bias = models.load_logit_bias(weights_path, logit_bias)
        temp = models.load_temperature(weights_path, temperature, bias)
        _MODEL_CACHE[key] = (model, bias, temp)
    return _MODEL_CACHE[key]


def class_probs(logits, bias=None, temperature=None):
    """(N, C) logits -> (N, C) probabilities as the GUI computes them: + bias, / T, softmax.
    C == 1 (LaneCNN): [1 - sigmoid, sigmoid]."""
    z = np.asarray(logits, np.float64)
    if z.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-z[:, 0]))
        return np.stack([1 - p1, p1], 1).astype(np.float32)
    if bias is not None:
        z = z + np.asarray(bias, np.float64)
    if temperature is not None:
        z = z / float(temperature)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def explain_crop(model_or_weights, crop_bgr, target_class=None, layer=None, logit_bias='auto',
                 temperature='auto', device='cpu', alpha=0.45, size=192, return_info=False):
    """Grad-CAM overlay for one crop, explaining the class the GUI predicts.

    model_or_weights: checkpoint path (bias.json / temperature.json next to it are applied when
    'auto', as in app.get_seams) or a loaded model (then logit_bias must be None or numbers).
    crop_bgr: uint8 BGR crop. Pass the letterboxed 64x64 crop the classifier saw
    (rsa.data.letterbox_crop, or use explain_box); any other size is resized to the model input
    (ASSUMPTION: aspect is then not preserved). target_class None = the biased argmax.
    Returns the BGR overlay (size x size, size None = crop size), or (overlay, info) with info
    {'class', 'class_name', 'prob', 'probs', 'heat'} if return_info."""
    if isinstance(model_or_weights, (str, os.PathLike)):
        model, bias, temp = load_explainer(model_or_weights, device, logit_bias, temperature)
    else:
        model = model_or_weights
        bias = None if logit_bias in (None, 'auto') else np.asarray(logit_bias, np.float32)
        temp = None if temperature in (None, 'auto') else float(temperature)
    side = 32 if isinstance(model, models.LaneCNN) else 64
    crop = np.asarray(crop_bgr, np.uint8)
    if crop.shape[:2] != (side, side):
        crop = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    heat, logits = gradcam(model, crop[None], target_class, layer, logit_bias=bias, return_logits=True)
    probs = class_probs(logits, bias, temp)[0]
    c = int(predicted_class(logits, bias)[0]) if target_class is None else int(target_class)
    ov = overlay(crop, heat[0], alpha=alpha, size=size)
    if not return_info:
        return ov
    names = models.LANE_CLASSES if probs.shape[0] == 2 else models.CLASSES
    return ov, {'class': c, 'class_name': names[c], 'prob': float(probs[c]), 'probs': probs.tolist(),
                'heat': heat[0]}


def explain_box(model_or_weights, image_bgr, box_xywh, crop=64, pad=0.10, **kw):
    """Grad-CAM overlay for a detected box (x, y, w, h IMAGE px): cuts the same letterboxed
    crop as rsa.pipeline (rsa.data.letterbox_crop, object.crop / object.pad) and calls
    explain_crop with the remaining keyword arguments."""
    from rsa import data
    c = data.letterbox_crop(image_bgr, *[float(v) for v in box_xywh], size=int(crop), pad=float(pad))
    return explain_crop(model_or_weights, c, **kw)


# --------------------------------------------------------------------------------------
# Faithfulness: deletion / insertion curves and baselines
# --------------------------------------------------------------------------------------
def centre_map(h, w, sigma_frac=0.25):
    """(h, w) float32 isotropic Gaussian at the crop centre, sigma = sigma_frac * side."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = sigma_frac * max(h, w)
    g = np.exp(-(((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2) / (2 * s * s)))
    return (g / g.max()).astype(np.float32)


def pixel_ranks(heat, rng):
    """(N, H, W) maps -> (N, H, W) int rank of each pixel, 0 = most important. Ties (flat
    regions, the rings of the centre Gaussian, all-zero Grad-CAM maps) are broken at random
    with rng, so no map gets a scan-order advantage."""
    n, h, w = heat.shape
    flat = heat.reshape(n, -1).astype(np.float64)
    jitter = rng.random(flat.shape)
    ranks = np.empty_like(flat, dtype=np.int64)
    for i in range(n):
        o = np.lexsort((jitter[i], -flat[i]))       # primary key: -heat (descending), then jitter
        ranks[i, o] = np.arange(flat.shape[1])
    return ranks.reshape(n, h, w)


def _probs_of(model, x_uint8, target, bias, temp, batch=2048):
    """uint8 (M, H, W, 3) -> (M,) probability of target (M,) as the GUI computes it."""
    dev = next(model.parameters()).device
    logits = models.predict_logits(model, x_uint8, dev, batch)
    p = class_probs(logits, bias, temp)
    return p[np.arange(len(p)), target]


def deletion_insertion(model, crops, heat, target, steps=64, blur_ksize=11, blur_sigma=5.0, bias=None,
                       temp=None, rng=None, chunk=32):
    """Deletion and insertion curves (Petsiuk et al. 2018) for one kind of map.

    crops uint8 (N, H, W, 3) BGR, heat (N, H, W) (any real values, higher = more important),
    target (N,) the explained class. steps: number of equal pixel steps (H*W/steps pixels each).
    Deletion: the top-k pixels are set to 0 (black, the same value as the letterbox bars, so the
    edit stays close to the training distribution). Insertion: start from a Gaussian-blurred crop
    (ksize, sigma) and copy the top-k original pixels back.
    Also deletion_blur: deletion that replaces the top-k pixels with the BLURRED crop instead of
    black. Black salt-and-pepper holes are far outside the training distribution and can kill a
    prediction whatever pixels they hit (a random map then scores well); the blur variant mirrors
    insertion and is reported as a secondary metric (added after the 40-crop smoke run showed
    exactly that artefact; Petsiuk's black deletion stays the primary number).
    Returns {'deletion', 'deletion_blur', 'insertion': (N, steps+1), 'del_auc', 'delb_auc',
    'ins_auc': (N,)}; AUC = trapezoid area with the x axis = fraction of pixels in [0, 1]."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, h, w = heat.shape
    ranks = pixel_ranks(heat, rng)
    ks = np.round(np.linspace(0, h * w, steps + 1)).astype(np.int64)
    dele = np.zeros((n, steps + 1), np.float32)
    ins = np.zeros((n, steps + 1), np.float32)
    delb = np.zeros((n, steps + 1), np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        cr = crops[a:b]
        bl = np.stack([cv2.GaussianBlur(c, (blur_ksize, blur_ksize), blur_sigma) for c in cr])
        m = ranks[a:b, None] < ks[None, :, None, None]                  # (n', S, H, W) True = pixel in top-k
        m4 = m[..., None]
        xd = np.where(m4, np.uint8(0), cr[:, None]).reshape(-1, h, w, 3)
        xi = np.where(m4, cr[:, None], bl[:, None]).reshape(-1, h, w, 3)
        xb = np.where(m4, bl[:, None], cr[:, None]).reshape(-1, h, w, 3)
        t = np.repeat(target[a:b], steps + 1)
        dele[a:b] = _probs_of(model, xd, t, bias, temp).reshape(b - a, steps + 1)
        ins[a:b] = _probs_of(model, xi, t, bias, temp).reshape(b - a, steps + 1)
        delb[a:b] = _probs_of(model, xb, t, bias, temp).reshape(b - a, steps + 1)
    x = ks / float(h * w)
    auc = lambda c: np.trapezoid(c, x, axis=1) if hasattr(np, 'trapezoid') else np.trapz(c, x, axis=1)  # noqa: E731
    return {'deletion': dele, 'deletion_blur': delb, 'insertion': ins, 'del_auc': auc(dele).astype(np.float64),
            'delb_auc': auc(delb).astype(np.float64), 'ins_auc': auc(ins).astype(np.float64)}


def stratified_subset(y, n_per_class, seed=0):
    """Rule-chosen subset: n_per_class indices of every class (all of a class if it has fewer),
    drawn without replacement with numpy default_rng(seed), returned sorted."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool, size=min(n_per_class, len(pool)), replace=False))
    return np.sort(np.concatenate(idx))


def randomized_copy(model, seed=0):
    """Same architecture and normalization, freshly initialised weights (PyTorch default init,
    torch seed `seed`), eval mode, same device. BN running stats are the init values (mean 0,
    var 1). This is the model-randomization test of Adebayo et al. 2018."""
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    if isinstance(model, models.LaneCNN):
        r = models.LaneCNN()
    else:
        r = models.ObjectCNN(models.model_out_dim(model))
    r.to(dev).eval()
    r.normalize = getattr(model, 'normalize', None)
    return r


def spearman_maps(a, b):
    """Per-map Spearman rank correlation of two (N, H, W) map stacks -> (N,) float (nan when a
    map is constant, where rank correlation is undefined)."""
    from scipy.stats import spearmanr
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        u, v = a[i].ravel(), b[i].ravel()
        if np.ptp(u) > 0 and np.ptp(v) > 0:
            out[i] = spearmanr(u, v).statistic
    return out


def gradcam_batched(model, crops, target, layer=None, chunk=256):
    """gradcam over a large uint8 stack in chunks -> (N, H, W)."""
    return np.concatenate([gradcam(model, crops[i:i + chunk], target[i:i + chunk], layer)
                           for i in range(0, len(crops), chunk)]) if len(crops) else np.zeros((0,) + crops.shape[1:3])


def faithfulness(model, crops, target, maps, gc, bias=None, temp=None, seed=0):
    """Deletion / insertion for a dict of named maps {name: (N, H, W)} on the same crops and
    targets. gc = config gradcam block. Returns {name: deletion_insertion result}. Every map
    gets its own rng from the same seed, so tie breaking does not depend on the arm order."""
    out = {}
    for name, heat in maps.items():
        out[name] = deletion_insertion(model, crops, heat, target, steps=int(gc['steps']),
                                       blur_ksize=int(gc['insert_blur']['ksize']),
                                       blur_sigma=float(gc['insert_blur']['sigma']), bias=bias, temp=temp,
                                       rng=np.random.default_rng(seed))
    return out


# --------------------------------------------------------------------------------------
# E9
# --------------------------------------------------------------------------------------
def _load_xy(path, idx=None):
    """x, y of an npz cache without loading other keys; idx selects rows after loading."""
    with np.load(path, allow_pickle=False) as z:
        x, y = z['x'], z['y']
    return (x, y) if idx is None else (x[idx], y[idx])


def _arm_maps(model, crops, target, layer, seed, sigma_frac):
    """The compared maps for one crop set: gradcam, random (uniform, seeded), centre Gaussian."""
    n, h, w = crops.shape[:3]
    rng = np.random.default_rng(seed + 1)
    return {'gradcam': gradcam_batched(model, crops, target, layer),
            'random': rng.random((n, h, w)).astype(np.float32),
            'centre': np.broadcast_to(centre_map(h, w, sigma_frac), (n, h, w)).copy()}


def _ci(x, bs, seed):
    from rsa import evaluate
    return evaluate.paired_bootstrap_ci(np.asarray(x, np.float64), n_resamples=int(bs['n_resamples']),
                                        seed=seed, confidence=float(bs['confidence']))


def _fmt(c, d=3):
    return f"{c['mean']:.{d}f} [{c['low']:.{d}f}, {c['high']:.{d}f}]"


def _tune_on_val(model, xv, tv, gc, bias, temp, seed, layer_candidates):
    """VAL only. (1) Grad-CAM layer = max mean(insertion AUC - deletion AUC) over the candidates;
    (2) centre-baseline sigma = the same rule over gc.centre_sigma_fracs, so the baseline gets
    its best shot. Note: the curves only use the pixel ORDER, and every sigma gives the same
    radial order, so (2) always ties (kept as a recorded check, the first value wins). Ties keep the earlier candidate. Returns (layer, sigma_frac, rows)."""
    rows = []
    best_l, best_s = None, -np.inf
    for lyr in layer_candidates:
        r = faithfulness(model, xv, tv, {'gradcam': gradcam_batched(model, xv, tv, lyr)}, gc, bias, temp, seed)['gradcam']
        s = float(np.mean(r['ins_auc'] - r['del_auc']))
        rows.append({'what': 'layer', 'value': lyr, 'del_auc': float(r['del_auc'].mean()),
                     'ins_auc': float(r['ins_auc'].mean()), 'ins_minus_del': s})
        if s > best_s:
            best_l, best_s = lyr, s
    best_f, best_s = None, -np.inf
    h, w = xv.shape[1:3]
    for f in gc['centre_sigma_fracs']:
        heat = np.broadcast_to(centre_map(h, w, f), (len(xv), h, w)).copy()
        r = faithfulness(model, xv, tv, {'centre': heat}, gc, bias, temp, seed)['centre']
        s = float(np.mean(r['ins_auc'] - r['del_auc']))
        rows.append({'what': 'centre_sigma_frac', 'value': f, 'del_auc': float(r['del_auc'].mean()),
                     'ins_auc': float(r['ins_auc'].mean()), 'ins_minus_del': s})
        if s > best_s:
            best_f, best_s = f, s
    return best_l, float(best_f), rows


def _evaluate_model(model, x, y, gc, bias, temp, layer, sigma_frac, bs, seed, names, with_randinit=True):
    """Test-set faithfulness + sanity check for one model on one crop set. Returns (summary dict,
    per-crop DataFrame, maps dict, target)."""
    import pandas as pd
    dev = next(model.parameters()).device
    logits = models.predict_logits(model, x, dev)
    target = predicted_class(logits, bias)
    maps = _arm_maps(model, x, target, layer, seed, sigma_frac)
    if with_randinit:
        rmodel = randomized_copy(model, int(gc['randinit_seed']))
        maps['gradcam_randinit'] = gradcam_batched(rmodel, x, target, layer)
    res = faithfulness(model, x, target, maps, gc, bias, temp, seed)
    per = pd.DataFrame({'y': y, 'target': target, 'correct': target == y})
    for a, r in res.items():
        per[f'del_{a}'] = r['del_auc']
        per[f'ins_{a}'] = r['ins_auc']
        per[f'delb_{a}'] = r['delb_auc']
    summ = {'n': int(len(x)), 'accuracy_on_subset': float((target == y).mean()), 'arms': {}, 'paired': {},
            'per_class': {}}
    for a in res:
        summ['arms'][a] = {'deletion_auc': _ci(per[f'del_{a}'], bs, seed),
                           'insertion_auc': _ci(per[f'ins_{a}'], bs, seed),
                           'deletion_blur_auc': _ci(per[f'delb_{a}'], bs, seed)}
    for b in [a for a in res if a != 'gradcam']:
        summ['paired'][f'gradcam - {b}'] = {
            'deletion_auc': _ci(per['del_gradcam'] - per[f'del_{b}'], bs, seed),
            'insertion_auc': _ci(per['ins_gradcam'] - per[f'ins_{b}'], bs, seed),
            'deletion_blur_auc': _ci(per['delb_gradcam'] - per[f'delb_{b}'], bs, seed)}
    for c in np.unique(y):
        m = y == c
        summ['per_class'][names[int(c)]] = {
            'n': int(m.sum()), **{f'{k}_{a}': float(per.loc[m, f'{k}_{a}'].mean())
                                  for a in res for k in ('del', 'ins', 'delb')}}
    if with_randinit:
        rho = spearman_maps(maps['gradcam'], maps['gradcam_randinit'])
        per['spearman_randinit'] = rho
        summ['sanity'] = {'spearman_trained_vs_randinit': _ci(rho, bs, seed),
                          'median': float(np.nanmedian(rho)),
                          'frac_abs_rho_gt_0.5': float(np.nanmean(np.abs(rho) > 0.5)),
                          'n_undefined': int(np.isnan(rho).sum()),
                          'n_zero_map_trained': int((maps['gradcam'].reshape(len(x), -1).max(1) == 0).sum()),
                          'n_zero_map_randinit': int((maps['gradcam_randinit'].reshape(len(x), -1).max(1) == 0).sum())}
    summ['n_zero_map_gradcam'] = int((maps['gradcam'].reshape(len(x), -1).max(1) == 0).sum())
    curves = {a: {'deletion': r['deletion'].mean(0).tolist(), 'insertion': r['insertion'].mean(0).tolist(),
                  'deletion_blur': r['deletion_blur'].mean(0).tolist()}
              for a, r in res.items()}
    summ['mean_curves'] = curves
    return summ, per, maps, target


def make_panels(model, x, y, gc, bias, temp, layer, out_dir, names):
    """Rule-chosen qualitative panels on the FULL test crop set. For each true class c:
    the top_k most confident correct crops (predicted c, highest P(c)) and the top_k most
    confident wrong crops (true c, predicted d != c, highest P(d)). Each tile row: crop |
    Grad-CAM of the predicted class | Grad-CAM of the true class. Writes panel_<class>.png and
    panels.json (indices into cache/object_crops_test.npz, probabilities) to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    dev = next(model.parameters()).device
    logits = models.predict_logits(model, x, dev)
    p = class_probs(logits, bias, temp)
    pred = predicted_class(logits, bias)
    conf = p[np.arange(len(p)), pred]
    k, up = int(gc['panels']['top_k']), int(gc['panels']['upscale'])
    side = x.shape[1] * up
    alpha = float(gc['alpha'])
    chosen = {}
    for c in range(len(names)):
        ok = np.flatnonzero((y == c) & (pred == c))
        bad = np.flatnonzero((y == c) & (pred != c))
        sel = {'correct': ok[np.argsort(-conf[ok], kind='stable')[:k]].tolist(),
               'wrong': bad[np.argsort(-conf[bad], kind='stable')[:k]].tolist()}
        chosen[names[c]] = {kind: [{'index': int(i), 'true': names[int(y[i])], 'pred': names[int(pred[i])],
                                    'p_pred': float(conf[i]), 'p_true': float(p[i, int(y[i])])} for i in ids]
                            for kind, ids in sel.items()}
        rows = []
        for kind, ids in sel.items():
            for i in ids:
                hp = gradcam(model, x[i:i + 1], int(pred[i]), layer)[0]
                ht = gradcam(model, x[i:i + 1], int(y[i]), layer)[0]
                tiles = [cv2.resize(x[i], (side, side), interpolation=cv2.INTER_NEAREST),
                         overlay(x[i], hp, alpha, size=side), overlay(x[i], ht, alpha, size=side)]
                row = np.concatenate(tiles, 1)
                bar = np.full((22, row.shape[1], 3), 255, np.uint8)
                txt = (f'{kind}: true {names[int(y[i])]}, pred {names[int(pred[i])]} '
                       f'p={conf[i]:.2f} | cam(pred) | cam(true)')
                cv2.putText(bar, txt, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
                rows.append(np.concatenate([bar, row], 0))
            if not ids:
                bar = np.full((22, 3 * side, 3), 255, np.uint8)
                cv2.putText(bar, f'{kind}: none in test', (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1,
                            cv2.LINE_AA)
                rows.append(bar)
        cv2.imwrite(os.path.join(out_dir, f'panel_{names[c]}.png'), np.concatenate(rows, 0))
    with open(os.path.join(out_dir, 'panels.json'), 'w') as f:
        json.dump({'rule': 'per true class: top_k highest P(pred) among correct, and among wrong; '
                           'source cache/object_crops_test.npz', 'layer': layer, 'top_k': k, 'chosen': chosen},
                  f, indent=1)
    return chosen


def _curve_figure(curves, path, title):
    """Mean deletion and insertion curves per arm -> png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, c in curves.items():
        xs = np.linspace(0, 1, len(c['deletion']))
        ax[0].plot(xs, c['deletion'], label=a)
        ax[1].plot(xs, c['insertion'], label=a)
        ax[2].plot(xs, c['deletion_blur'], label=a)
    ax[0].set_title('deletion to black (lower = better)')
    ax[1].set_title('insertion from blur (higher = better)')
    ax[2].set_title('deletion to blur (lower = better)')
    for a in ax:
        a.set_xlabel('fraction of pixels removed / inserted')
        a.set_ylabel('P(target class)')
        a.set_ylim(0, 1)
    ax[1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _table(summ, arms):
    lines = ['| Map | Deletion AUC, to black (lower better) | Insertion AUC (higher better) | '
             'Deletion AUC, to blur (secondary, lower better) |', '|---|---|---|---|']
    for a in arms:
        if a in summ['arms']:
            s = summ['arms'][a]
            lines.append(f"| {a} | {_fmt(s['deletion_auc'])} | {_fmt(s['insertion_auc'])} | "
                         f"{_fmt(s['deletion_blur_auc'])} |")
    lines += ['', '| Paired difference (per crop) | Deletion (black) | Insertion | Deletion (blur) |',
              '|---|---|---|---|']
    for k, s in summ['paired'].items():
        lines.append(f"| {k} | {_fmt(s['deletion_auc'])} | {_fmt(s['insertion_auc'])} | "
                     f"{_fmt(s['deletion_blur_auc'])} |")
    return lines


def run_e9(cfg, limit=None):
    """E9 end to end. Writes runs/<name>/{metrics.md, metrics.json, layer_choice_val.csv,
    per_crop_test.csv, lane_per_patch_test.csv, curves_object.png, curves_lane.png, seeds.csv,
    panels/}. limit: crops per class (smoke runs) instead of gradcam.n_per_class.

    Steps: (1) VAL: pick the Grad-CAM layer and the centre-baseline sigma (rule: max mean
    insertion - deletion AUC). (2) TEST, rule-chosen stratified subset (n_per_class per class,
    seed): deletion / insertion AUC for gradcam, random, centre and gradcam of a randomly
    initialised net, paired bootstrap CIs of gradcam - baseline. (3) Sanity: Spearman rank
    correlation trained vs random-init maps. (4) Seeds 1, 2 of the object CNN, same subset.
    (5) LaneCNN, same protocol on lane patches. (6) Panels on the full test set."""
    import pandas as pd
    import yaml
    t0 = time.perf_counter()
    gc, bs = cfg['gradcam'], cfg['bootstrap']
    seed = int(cfg.get('seed', 0))
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    cache = cfg['paths']['cache']
    dev = models.get_device(gc['device'])
    npc = int(limit) if limit else int(gc['n_per_class'])
    lnpc = int(limit) if limit else int(gc['lane_n_per_class'])
    names = cfg['object']['classes']

    wpath = cfg['paths']['object_weights']
    model, bias, temp = load_explainer(wpath, dev, gc['logit_bias'], gc['temperature'])

    # (1) VAL tuning
    xv_all, yv_all = _load_xy(os.path.join(cache, 'object_crops_val.npz'))
    iv = stratified_subset(yv_all, npc, seed)
    xv = xv_all[iv]
    tv = predicted_class(models.predict_logits(model, xv, dev), bias)
    layer, sigma_frac, rows = _tune_on_val(model, xv, tv, gc, bias, temp, seed, gc['layer_candidates'])
    log.info('val choice: layer %s, centre sigma_frac %.2f', layer, sigma_frac)

    # (2)+(3) TEST
    xt_all, yt_all = _load_xy(os.path.join(cache, 'object_crops_test.npz'))
    it = stratified_subset(yt_all, npc, seed)
    summ, per, maps, target = _evaluate_model(model, xt_all[it], yt_all[it], gc, bias, temp, layer, sigma_frac,
                                              bs, seed, names)
    per.insert(0, 'test_index', it)
    per.to_csv(os.path.join(out_dir, 'per_crop_test.csv'), index=False)
    _curve_figure(summ['mean_curves'], os.path.join(out_dir, 'curves_object.png'),
                  f'ObjectCNN s0, layer {layer}, BDD test subset n={len(it)}')
    log.info('object test done (%.0f s)', time.perf_counter() - t0)

    # (4) other seeds: gradcam vs centre only (same subset, same layer and sigma)
    seed_rows = []
    for wp in [wpath] + list(gc.get('seed_weights') or []):
        m, b, tt = load_explainer(wp, dev, gc['logit_bias'], gc['temperature'])
        if wp == wpath:
            s = summ
        else:
            s, _, _, _ = _evaluate_model(m, xt_all[it], yt_all[it], gc, b, tt, layer, sigma_frac, bs, seed, names,
                                         with_randinit=False)
        seed_rows.append({'weights': wp, **{f'{k}_{a}': s['arms'][a][f'{k}_auc']['mean']
                                            for a in ('gradcam', 'centre', 'random')
                                            for k in ('deletion', 'insertion')},
                          'd_ins_gradcam_minus_centre': s['paired']['gradcam - centre']['insertion_auc']['mean'],
                          'd_ins_low': s['paired']['gradcam - centre']['insertion_auc']['low'],
                          'd_ins_high': s['paired']['gradcam - centre']['insertion_auc']['high'],
                          'd_del_gradcam_minus_centre': s['paired']['gradcam - centre']['deletion_auc']['mean'],
                          'd_del_low': s['paired']['gradcam - centre']['deletion_auc']['low'],
                          'd_del_high': s['paired']['gradcam - centre']['deletion_auc']['high']})
    seeds_df = pd.DataFrame(seed_rows)
    seeds_df.to_csv(os.path.join(out_dir, 'seeds.csv'), index=False)

    # (5) LaneCNN
    lane = None
    if gc.get('lane', True):
        lm, _, _ = load_explainer(cfg['paths']['lane_weights'], dev, None, None)
        xlv_all, ylv_all = _load_xy(os.path.join(cache, 'lane_patches_val.npz'))
        ilv = stratified_subset(ylv_all, lnpc, seed)
        xlv = xlv_all[ilv]
        del xlv_all
        tlv = predicted_class(models.predict_logits(lm, xlv, dev))
        llayer, lsig, lrows = _tune_on_val(lm, xlv, tlv, gc, None, None, seed, gc['lane_layer_candidates'])
        rows += [{**r, 'what': 'lane_' + r['what']} for r in lrows]
        xlt_all, ylt_all = _load_xy(os.path.join(cache, 'lane_patches_test.npz'))
        ilt = stratified_subset(ylt_all, lnpc, seed)
        xlt, ylt = xlt_all[ilt], ylt_all[ilt]
        del xlt_all
        lsumm, lper, _, _ = _evaluate_model(lm, xlt, ylt, gc, None, None, llayer, lsig, bs, seed,
                                            models.LANE_CLASSES)
        lper.insert(0, 'test_index', ilt)
        lper.to_csv(os.path.join(out_dir, 'lane_per_patch_test.csv'), index=False)
        _curve_figure(lsumm['mean_curves'], os.path.join(out_dir, 'curves_lane.png'),
                      f'LaneCNN, layer {llayer}, TuSimple lane patch test subset n={len(ilt)}')
        lane = {'layer': llayer, 'centre_sigma_frac': lsig, **lsumm}
        log.info('lane done (%.0f s)', time.perf_counter() - t0)

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'layer_choice_val.csv'), index=False)

    # (6) panels on the full test set
    chosen = make_panels(model, xt_all, yt_all, gc, bias, temp, layer, os.path.join(out_dir, 'panels'), names)

    metrics = {'name': cfg['name'], 'object_weights': wpath, 'logit_bias': None if bias is None else bias.tolist(),
               'temperature': temp, 'layer': layer, 'centre_sigma_frac': sigma_frac, 'n_per_class': npc,
               'object': summ, 'lane': lane, 'seeds': seed_rows, 'panels': chosen,
               'runtime_s': round(time.perf_counter() - t0, 1)}
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=1, default=float)
    with open(os.path.join(out_dir, 'tuned.yaml'), 'w') as f:
        yaml.safe_dump({'object_layer': layer, 'object_centre_sigma_frac': sigma_frac,
                        'lane_layer': lane and lane['layer'], 'lane_centre_sigma_frac': lane and lane['centre_sigma_frac'],
                        'tuned_on': 'val (object_crops_val.npz, lane_patches_val.npz)'}, f, sort_keys=False)
    _write_md(metrics, gc, os.path.join(out_dir, 'metrics.md'), seeds_df)
    log.info('E9 done in %.0f s', time.perf_counter() - t0)
    return metrics


def _write_md(m, gc, path, seeds_df):
    o = m['object']
    arms = ['gradcam', 'centre', 'random', 'gradcam_randinit']
    L = [f"# {m['name']}: Grad-CAM faithfulness and sanity check", '',
         f"Object CNN `{m['object_weights']}` with logit bias {m['logit_bias']} and temperature "
         f"{m['temperature'] if m['temperature'] is None else round(m['temperature'], 4)} (the GUI's probabilities). "
         f"Explained class = the biased argmax. Layer `{m['layer']}` and centre-baseline sigma "
         f"{m['centre_sigma_frac']} x side chosen on VAL (`layer_choice_val.csv`; every sigma ties because the curves "
         f"use only the pixel order, which is the same radial order for any sigma).",
         f"Test subset: {o['n']} BDD100K test crops, {m['n_per_class']} per class (seed 0, rule in "
         f"`stratified_subset`); classifier accuracy on it {o['accuracy_on_subset']:.3f}. "
         f"Curves: {gc['steps']} steps; deletion sets pixels to 0 (black), insertion starts from a "
         f"Gaussian blur (ksize {gc['insert_blur']['ksize']}, sigma {gc['insert_blur']['sigma']}). "
         f"AUC over the pixel fraction in [0, 1]. Mean with {int(100 * 0.95)}% BCa bootstrap CI.", '',
         '## Object CNN (seed 0, deployed)', ''] + _table(o, arms)
    s = o['sanity']['spearman_trained_vs_randinit']
    L += ['', '## Sanity check (Adebayo et al. 2018, model randomization)', '',
          f"Spearman rank correlation per crop between Grad-CAM of the trained net and of a randomly "
          f"initialised copy (same layer, same target class): mean {_fmt(s)}, median "
          f"{o['sanity']['median']:.3f}, |rho| > 0.5 on {100 * o['sanity']['frac_abs_rho_gt_0.5']:.1f}% of crops "
          f"({o['sanity']['n_undefined']} undefined: a constant map; all-zero maps: trained "
          f"{o['sanity']['n_zero_map_trained']}, random init {o['sanity']['n_zero_map_randinit']}). An all-zero "
          f"Grad-CAM map (ReLU of a negative weighted sum) ranks pixels at random in the curves.", '',
          '## Per true class (means)', '', '| Class | n | del gradcam | del centre | ins gradcam | ins centre |',
          '|---|---|---|---|---|---|']
    for c, d in o['per_class'].items():
        L.append(f"| {c} | {d['n']} | {d['del_gradcam']:.3f} | {d['del_centre']:.3f} | {d['ins_gradcam']:.3f} | "
                 f"{d['ins_centre']:.3f} |")
    L += ['', '## Object CNN seeds (same subset, layer and sigma)', '',
          '| Weights | del gradcam | del centre | ins gradcam | ins centre | ins gradcam - centre [CI] | '
          'del gradcam - centre [CI] |', '|---|---|---|---|---|---|---|']
    for _, r in seeds_df.iterrows():
        L.append(f"| {r['weights']} | {r['deletion_gradcam']:.3f} | {r['deletion_centre']:.3f} | "
                 f"{r['insertion_gradcam']:.3f} | {r['insertion_centre']:.3f} | "
                 f"{r['d_ins_gradcam_minus_centre']:+.3f} [{r['d_ins_low']:+.3f}, {r['d_ins_high']:+.3f}] | "
                 f"{r['d_del_gradcam_minus_centre']:+.3f} [{r['d_del_low']:+.3f}, {r['d_del_high']:+.3f}] |")
    if m['lane']:
        ln = m['lane']
        sl = ln['sanity']['spearman_trained_vs_randinit']
        L += ['', f"## Lane CNN (layer `{ln['layer']}`, centre sigma {ln['centre_sigma_frac']} x side, "
                  f"{ln['n']} TuSimple test patches, accuracy on subset {ln['accuracy_on_subset']:.3f})", '']
        L += _table(ln, arms)
        L += ['', f"Sanity: Spearman trained vs random init mean {_fmt(sl)}, median {ln['sanity']['median']:.3f}."]
    L += ['', '## Panels', '', 'Rule-chosen (`panels/panels.json`): per true class, the 3 most confident correct and '
          'the 3 most confident wrong test crops; columns crop | Grad-CAM of predicted class | Grad-CAM of true class.',
          '', f"Runtime {m['runtime_s']} s."]
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')
