"""Hand-written training loop for the lane CNN, the object CNN and the dense baseline.

One function, train(cfg_train, data_dir, run_dir), so E2 and E3 differ only in config.
Data lives on the device as uint8 tensors (no DataLoader): the cached sets are a few
hundred MB at most and indexing a resident tensor is far faster than per-item Python.
"""
import json
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import nn

from rsa.models import (CLASSES, LANE_CLASSES, build_model, channel_stats, count_params,
                        get_device, load_checkpoint, load_logit_bias, normalize_batch, predict_logits,
                        save_checkpoint, to_unit_float)


def set_seed(seed):
    """Seed python, numpy and torch (CPU and all devices). MPS kernels are still not
    bit-exact, which is why E2/E3 report mean +- std over 3 seeds; CPU runs repeat exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_affine_batch(x, gen, degrees=10.0, translate=0.1, scale=(0.9, 1.1), shear=5.0,
                        flip=True):
    """Per-sample random affine + horizontal flip on a GPU batch.

    x: float32 (B, C, H, W) in [0, 1], square images. gen: CPU torch.Generator.
    Returns float32 (B, C, H, W), out-of-image pixels filled with 0 (black).

    Why not transforms.v2.RandomAffine: on a batched tensor it draws ONE set of parameters
    and applies it to the whole batch, so all 128 images move together and the batch has
    far less diversity. Here every sample gets its own matrix, and all samples are warped
    in one F.affine_grid + F.grid_sample call (one kernel, no Python loop over images).
    Ranges match RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5)
    and RandomHorizontalFlip(p=0.5). The flip is folded into the same matrix (x -> -x).
    Parameters are drawn on the CPU generator so runs are reproducible on every device.
    """
    b = x.shape[0]
    u = lambda lo, hi: torch.rand(b, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    ang = torch.deg2rad(u(-degrees, degrees))
    sh = torch.deg2rad(u(-shear, shear))
    s = u(*scale)
    # affine_grid uses normalized coords in [-1, 1], so a shift of t * width is 2 * t.
    tx, ty = 2 * u(-translate, translate), 2 * u(-translate, translate)
    fx = torch.where(torch.rand(b, generator=gen) < 0.5, -1.0, 1.0).double() if flip \
        else torch.ones(b, dtype=torch.float64)
    cos, sin, one, zero = torch.cos(ang), torch.sin(ang), torch.ones(b, dtype=torch.float64), torch.zeros(b, dtype=torch.float64)
    def mat(r0, r1):                                        # rows -> (B, 3, 3)
        return torch.stack([torch.stack(r0, 1), torch.stack(r1, 1),
                            torch.stack([zero, zero, one], 1)], 1)
    rot = mat([cos, -sin, zero], [sin, cos, zero])
    shr = mat([one, torch.tan(sh), zero], [zero, one, zero])
    scl_flip = mat([s * fx, zero, zero], [zero, s, zero])
    trn = mat([one, zero, tx], [zero, one, ty])
    fwd = trn @ rot @ shr @ scl_flip                        # input coords -> output coords
    # affine_grid wants, for each OUTPUT pixel, where to sample in the INPUT: the inverse.
    theta = torch.linalg.inv(fwd)[:, :2, :].float().to(x.device)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def _load_split(data_dir, data, split):
    """Read {data_dir}/{data}_{split}.npz -> (x uint8 (N,H,W,3), y int64 (N,)). Only x and
    y are read: npz loads keys lazily, so the src string column is never touched."""
    with np.load(os.path.join(data_dir, f'{data}_{split}.npz'), allow_pickle=False) as z:
        return z['x'], z['y'].astype(np.int64)


def class_weights(y_train, num_classes, mode='inverse'):
    """Per-class loss weights from TRAIN counts only -> float64 (K,) array, or None.

    'inverse':      w_c = N / (K * n_c). Every class gets the same total weight, i.e. the
                    loss behaves as if the classes were balanced (the E2/E3 setting).
    'sqrt_inverse': w_c proportional to 1 / sqrt(n_c): half way (on a log scale) between
                    no weighting and full balancing. Scaled so the average weight PER SAMPLE
                    is 1, which keeps the loss scale (and so the lr) comparable.
    'none':         None (plain, unweighted loss).
    """
    if mode == 'none':
        return None
    counts = np.maximum(np.bincount(y_train, minlength=num_classes)[:num_classes], 1).astype(np.float64)
    if mode == 'inverse':
        return len(y_train) / (num_classes * counts)
    if mode == 'sqrt_inverse':
        w = 1.0 / np.sqrt(counts)
        return w * len(y_train) / (counts * w).sum()
    raise ValueError(f'unknown class_weights {mode!r}')


class FocalLoss(nn.Module):
    """Focal loss (Lin et al. 2017): FL_i = w_{y_i} * (1 - p_i)^gamma * CE_i, with p_i the
    softmax probability of the true class. (1 - p)^gamma shrinks the loss of samples the
    model already gets right with high confidence, so the gradient concentrates on hard
    (often rare or ambiguous) samples. Mean reduction divides by sum of w_{y_i}, exactly as
    nn.CrossEntropyLoss does, so gamma = 0 gives the same number as CrossEntropyLoss."""

    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma, self.label_smoothing = float(gamma), float(label_smoothing)
        self.register_buffer('weight', weight)

    def forward(self, logits, y):
        # per-sample CE, already multiplied by w_{y_i} (and smoothed if label_smoothing > 0)
        ce = F.cross_entropy(logits, y, weight=self.weight, reduction='none',
                             label_smoothing=self.label_smoothing)
        p_true = F.softmax(logits, 1).gather(1, y[:, None])[:, 0]
        mod = (1.0 - p_true).clamp(min=0.0) ** self.gamma
        denom = self.weight[y].sum() if self.weight is not None else ce.new_tensor(float(len(y)))
        return (mod * ce).sum() / denom


def _loss_fn(is_lane, y_train, num_classes, device, cfg_train=None):
    """Loss from TRAIN counts only.

    Lane: BCE with pos_weight = neg/pos (positives and negatives contribute equally in total).
    Object, from cfg_train (defaults = the E2/E3 setting):
      loss: ce | focal, focal_gamma (2.0), class_weights: inverse | sqrt_inverse | none,
      label_smoothing (0.0).
    """
    cfg_train = cfg_train or {}
    if is_lane:
        counts = np.bincount(y_train, minlength=2).astype(np.float64)
        pw = counts[0] / max(counts[1], 1.0)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device))
    w = class_weights(y_train, num_classes, cfg_train.get('class_weights', 'inverse'))
    w = None if w is None else torch.tensor(w, dtype=torch.float32, device=device)
    ls = float(cfg_train.get('label_smoothing', 0.0))
    kind = cfg_train.get('loss', 'ce')
    if kind == 'ce':
        return nn.CrossEntropyLoss(weight=w, label_smoothing=ls)
    if kind == 'focal':
        return FocalLoss(float(cfg_train.get('focal_gamma', 2.0)), w, ls).to(device)
    raise ValueError(f'unknown loss {kind!r}')


def epoch_order(y_train_cpu, gen, sampler='shuffle', num_classes=None):
    """Sample order for one epoch -> int64 CPU tensor of N indices (N = len(y_train_cpu)).

    'shuffle':  a random permutation, every sample once (the E2/E3 setting).
    'balanced': N indices drawn WITH replacement, each with probability proportional to
                1 / n_{class}, so every class is drawn ~N/K times per epoch: rare classes
                repeat, common ones are subsampled. Use it with class_weights: none, or
                the imbalance is corrected twice.
    Drawn on the CPU generator so the order is reproducible on every device.
    """
    n = len(y_train_cpu)
    if sampler == 'shuffle':
        return torch.randperm(n, generator=gen)
    if sampler == 'balanced':
        counts = torch.bincount(y_train_cpu, minlength=num_classes or 0).double()
        p = 1.0 / counts.clamp(min=1)[y_train_cpu]           # per-sample probability (unnormalized)
        return torch.multinomial(p, n, replacement=True, generator=gen)
    raise ValueError(f'unknown sampler {sampler!r}')


def _batch_loss(criterion, logits, y, is_lane):
    """logits (B, C) float32, y (B,) int64 -> scalar loss. BCE needs a float target."""
    return criterion(logits[:, 0], y.float()) if is_lane else criterion(logits, y)


def _validate(model, x_val, y_val_np, criterion, is_lane, num_classes, device, batch):
    """Validation pass -> dict(val_loss, val_acc, val_f1, val_prec, val_rec).
    Lane: binary F1/precision/recall of class 'lane' at threshold 0.5.
    Object: macro averages over all classes (labels fixed so a missing class counts as 0)."""
    logits_np = predict_logits(model, x_val, device, batch=max(batch, 512))
    # Same (class-weighted) criterion as training so train and val loss curves are comparable.
    with torch.inference_mode():
        loss = _batch_loss(criterion, torch.from_numpy(logits_np).to(device),
                           torch.from_numpy(y_val_np).to(device), is_lane).item()
    if is_lane:
        pred = (logits_np[:, 0] > 0).astype(np.int64)     # logit > 0  <=>  P(lane) > 0.5
        kw = dict(average='binary', zero_division=0)
    else:
        pred = logits_np.argmax(1)
        kw = dict(average='macro', labels=list(range(num_classes)), zero_division=0)
    return {'val_loss': loss, 'val_acc': float((pred == y_val_np).mean()),
            'val_f1': float(f1_score(y_val_np, pred, **kw)),
            'val_prec': float(precision_score(y_val_np, pred, **kw)),
            'val_rec': float(recall_score(y_val_np, pred, **kw))}


def train(cfg_train, data_dir, run_dir, device=None):
    """Train one model and write its run folder.

    cfg_train: dict with model, data, epochs, batch, lr, weight_decay, patience, augment,
    seed (optional: device, classes; object models also loss, focal_gamma, class_weights,
    label_smoothing, sampler, see _loss_fn and epoch_order; absent keys = E2/E3 setting). Reads {data_dir}/{data}_{train,val}.npz.
    Writes run_dir/best.pt (best val macro-F1), curves.csv, curves.png, config.yaml,
    meta.json. Returns a summary dict (best_epoch, best_val_f1, ..., paths).
    """
    t_start = time.perf_counter()
    os.makedirs(run_dir, exist_ok=True)
    seed = int(cfg_train.get('seed', 0))
    set_seed(seed)
    device = get_device(device if device is not None else cfg_train.get('device', 'auto'))
    name, is_lane = cfg_train['model'], cfg_train['model'] == 'lane_cnn'
    classes = LANE_CLASSES if is_lane else list(cfg_train.get('classes', CLASSES))
    num_classes = 1 if is_lane else len(classes)
    batch, epochs = int(cfg_train['batch']), int(cfg_train['epochs'])

    x_tr, y_tr = _load_split(data_dir, cfg_train['data'], 'train')
    x_va, y_va = _load_split(data_dir, cfg_train['data'], 'val')
    norm = channel_stats(x_tr)                              # TRAIN statistics only
    # Whole splits resident on the device as uint8 (4x smaller than float32).
    xtr_d, ytr_d = torch.from_numpy(x_tr).to(device), torch.from_numpy(y_tr).to(device)
    xva_d = torch.from_numpy(x_va).to(device)

    model = build_model(name, num_classes).to(device)
    model.normalize = norm
    criterion = _loss_fn(is_lane, y_tr, num_classes, device, cfg_train)
    sampler = cfg_train.get('sampler', 'shuffle')
    y_tr_cpu = torch.from_numpy(y_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg_train['lr']),
                            weight_decay=float(cfg_train['weight_decay']))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)               # shuffling + augmentation draws
    best_f1, best_epoch, bad_epochs, rows = -1.0, 0, 0, []
    ckpt_path = os.path.join(run_dir, 'best.pt')

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()                                       # BN batch stats, dropout on
        perm = epoch_order(y_tr_cpu, gen, sampler, num_classes).to(device)  # shuffle | balanced
        loss_sum = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = to_unit_float(xtr_d[idx], device)          # (B,3,H,W) float in [0,1]
            if cfg_train.get('augment', False):
                xb = random_affine_batch(xb, gen)           # augment before normalizing
            logits = model(normalize_batch(xb, norm))
            loss = _batch_loss(criterion, logits, ytr_d[idx], is_lane)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)              # .item() syncs; once per batch is cheap
        lr_used = opt.param_groups[0]['lr']
        sched.step()                                        # cosine decay once per epoch
        val = _validate(model, xva_d, y_va, criterion, is_lane, num_classes, device, batch)
        rows.append({'epoch': epoch, 'train_loss': loss_sum / len(x_tr), **val,
                     'lr': lr_used, 'sec': time.perf_counter() - t0})
        if val['val_f1'] > best_f1:                         # model selection on val macro-F1
            best_f1, best_epoch, bad_epochs = val['val_f1'], epoch, 0
            save_checkpoint(ckpt_path, model, name, num_classes, norm, classes)
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg_train['patience']):    # early stopping
                break

    total_sec = time.perf_counter() - t_start
    _write_curves(rows, run_dir)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(dict(cfg_train), f, sort_keys=False)
    meta = {'seed': seed, 'git_commit': _git_hash(), 'hardware': _hardware(device),
            'model': name, 'num_params': count_params(model), 'classes': classes,
            'train_counts': np.bincount(y_tr, minlength=len(classes)).tolist(),
            'val_counts': np.bincount(y_va, minlength=len(classes)).tolist(),
            'normalize': norm, 'best_epoch': best_epoch, 'best_val_f1': best_f1,
            'epochs_run': len(rows), 'total_sec': total_sec}
    with open(os.path.join(run_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return {**meta, 'best_row': rows[best_epoch - 1], 'run_dir': run_dir, 'weights': ckpt_path}


def _write_curves(rows, run_dir):
    """curves.csv (one row per epoch) and curves.png (loss and val F1/acc vs epoch)."""
    cols = ['epoch', 'train_loss', 'val_loss', 'val_acc', 'val_f1', 'val_prec', 'val_rec', 'lr', 'sec']
    with open(os.path.join(run_dir, 'curves.csv'), 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')
    import matplotlib
    matplotlib.use('Agg')                                   # no display needed (headless runs)
    import matplotlib.pyplot as plt
    ep = [r['epoch'] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(ep, [r['train_loss'] for r in rows], label='train loss')
    a1.plot(ep, [r['val_loss'] for r in rows], label='val loss')
    a2.plot(ep, [r['val_f1'] for r in rows], label='val F1')
    a2.plot(ep, [r['val_acc'] for r in rows], label='val acc')
    for a in (a1, a2):
        a.set_xlabel('epoch')
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, 'curves.png'), dpi=100)
    plt.close(fig)


def _git_hash():
    """Commit hash of the project repo, or 'nogit' (no repo, no commits, no git binary)."""
    try:
        r = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                           cwd=os.path.dirname(os.path.abspath(__file__)), timeout=10)
        return r.stdout.strip() if r.returncode == 0 else 'nogit'
    except (OSError, subprocess.SubprocessError):
        return 'nogit'


def _hardware(device):
    """Human readable hardware string for the report's runtime table."""
    return (f'{platform.platform()} | {platform.machine()} {platform.processor()} | '
            f'python {platform.python_version()} | torch {torch.__version__} | device {device}')


def macro_f1_from_pred(y, pred, num_classes):
    """Macro-F1 over classes 0..K-1 from int arrays (same value as sklearn f1_score with
    average='macro', labels=range(K), zero_division=0), via one bincount: fast enough to
    call thousands of times inside the bias search."""
    cm = np.bincount(y * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1)                           # (tp + fp) + (tp + fn)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def tune_logit_bias(logits, y, grid=np.round(np.arange(-4.0, 4.01, 0.1), 2), rounds=3):
    """Per-class additive logit bias b (K,) that maximizes macro-F1 of argmax(logits + b).

    Why: training balanced the classes (inverse-frequency weights), so the model acts as if
    every class were equally common, while val/test hold ~2% motorcycles and ~9% buses. A
    per-class shift of the logits corrects that prior mismatch (logit adjustment) without
    retraining. Coordinate ascent: b starts at 0, then each class c >= 1 in turn tries every
    value in grid and keeps the best; class 0 stays 0 as the reference (only differences
    between logits matter). A change is kept only if it STRICTLY raises macro-F1, so the
    result is never worse than b = 0 on the data it is tuned on. Tune on VAL only.
    Returns (bias float64 (K,), f1_before, f1_after).
    """
    logits, y = np.asarray(logits, np.float64), np.asarray(y, np.int64)
    k = logits.shape[1]
    b = np.zeros(k)
    f1_0 = best = macro_f1_from_pred(y, logits.argmax(1), k)
    for _ in range(rounds):
        changed = False
        for c in range(1, k):
            for v in grid:
                trial = b.copy()
                trial[c] = v
                f = macro_f1_from_pred(y, (logits + trial).argmax(1), k)
                if f > best + 1e-12:
                    best, b, changed = f, trial, True
        if not changed:
            break
    return b, f1_0, best


def fit_logit_bias(weights_path, val_npz, device=None, batch=512):
    """Tune the logit bias of one object checkpoint on the VAL split and store it next to the
    weights as bias.json ({bias, classes, val_macro_f1_before, val_macro_f1_after, tuned_on}).
    Evaluation applies it only when asked (make_crop_classifier(logit_bias='auto')),
    so experiments that read plain argmax are unchanged. Returns the dict."""
    device = get_device(device if device is not None else 'auto')
    model, ckpt = load_checkpoint(weights_path, device)
    with np.load(val_npz, allow_pickle=False) as z:
        x, y = z['x'], z['y'].astype(np.int64)
    b, f0, f1 = tune_logit_bias(predict_logits(model, x, device, batch), y)
    out = {'bias': b.tolist(), 'classes': list(ckpt['classes']), 'val_macro_f1_before': f0,
           'val_macro_f1_after': f1, 'tuned_on': os.path.basename(val_npz)}
    with open(os.path.join(os.path.dirname(weights_path), 'bias.json'), 'w') as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------- temperature scaling (E6)

def fit_temperature_file(weights_path, val_npz, device=None, batch=512, logit_bias='auto'):
    """Fit one temperature T on the VAL logits of an object checkpoint (after adding the logit
    bias resolved by load_logit_bias(weights_path, logit_bias), so T calibrates the scores the
    app shows) and store it next to the weights as temperature.json ({temperature, logit_bias,
    val_nll_before, val_nll_after, tuned_on}). Applied only on request
    (make_crop_classifier(temperature='auto')). Returns the dict."""
    from rsa import calibration
    device = get_device(device if device is not None else 'auto')
    model, _ = load_checkpoint(weights_path, device)
    with np.load(val_npz, allow_pickle=False) as z:
        x, y = z['x'], z['y'].astype(np.int64)
    logits = predict_logits(model, x, device, batch).astype(np.float64)
    bias = load_logit_bias(weights_path, logit_bias)
    if bias is not None:
        logits = logits + bias
    t = calibration.fit_temperature(logits, y)
    out = {'temperature': t, 'logit_bias': None if bias is None else [float(b) for b in bias],
           'val_nll_before': calibration.nll(calibration.softmax(logits), y),
           'val_nll_after': calibration.nll(calibration.softmax(logits, t), y),
           'tuned_on': os.path.basename(val_npz)}
    with open(os.path.join(os.path.dirname(weights_path), 'temperature.json'), 'w') as f:
        json.dump(out, f, indent=2)
    return out
