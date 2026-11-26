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
                        get_device, load_checkpoint, normalize_batch, predict_logits,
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


def _loss_fn(is_lane, y_train, num_classes, device):
    """Class-balanced loss from TRAIN counts only.
    Object: CrossEntropy weight_c = N / (K * n_c) (inverse frequency, mean weight ~1 so the
    loss scale and lr stay comparable to the unweighted case). Lane: pos_weight = neg/pos,
    which makes positives and negatives contribute equally in total."""
    counts = np.bincount(y_train, minlength=max(num_classes, 2)).astype(np.float64)
    if is_lane:
        pw = counts[0] / max(counts[1], 1.0)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device))
    w = len(y_train) / (num_classes * np.maximum(counts[:num_classes], 1.0))
    return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))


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
    seed (optional: device, classes). Reads {data_dir}/{data}_{train,val}.npz.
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
    criterion = _loss_fn(is_lane, y_tr, num_classes, device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg_train['lr']),
                            weight_decay=float(cfg_train['weight_decay']))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)               # shuffling + augmentation draws
    best_f1, best_epoch, bad_epochs, rows = -1.0, 0, 0, []
    ckpt_path = os.path.join(run_dir, 'best.pt')

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()                                       # BN batch stats, dropout on
        perm = torch.randperm(len(x_tr), generator=gen).to(device)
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


def predict(model, x_uint8, device, batch=512):
    """uint8 (N, H, W, 3) BGR -> float32 numpy logits (N, C) (C=1 for the lane CNN).
    Uses the normalization attached to the model (model.normalize)."""
    return predict_logits(model, x_uint8, device, batch)


def evaluate_split(weights_path, npz_path, device=None, batch=512):
    """Score a cached split with a saved model.

    Returns (y_true int64 (N,), y_pred int64 (N,), scores float32 (N,)).
    Lane: scores = P(lane), y_pred = scores > 0.5. Object: scores = max softmax prob,
    y_pred = argmax class index in CLASSES order.
    """
    device = get_device(device if device is not None else 'auto')
    model, ckpt = load_checkpoint(weights_path, device)
    with np.load(npz_path, allow_pickle=False) as z:
        x, y = z['x'], z['y'].astype(np.int64)
    logits = predict_logits(model, x, device, batch)
    if ckpt['model_name'] == 'lane_cnn':
        p = 1.0 / (1.0 + np.exp(-logits[:, 0]))
        return y, (p > 0.5).astype(np.int64), p.astype(np.float32)
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return y, p.argmax(1).astype(np.int64), p.max(1).astype(np.float32)
