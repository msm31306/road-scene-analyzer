"""Tests for rsa/models.py and rsa/train.py. All on CPU so they are fast and deterministic."""
import json
import os

import numpy as np
import pytest
import torch

from rsa.models import (build_model, count_params, get_device, make_crop_classifier,
                        make_patch_scorer, to_input)
from rsa.train import random_affine_batch, set_seed, train

CPU = torch.device('cpu')


@pytest.mark.parametrize('name,hw,n_out,lo,hi', [
    ('lane_cnn', 32, 1, 80_000, 120_000),
    ('object_cnn', 64, 4, 350_000, 450_000),
    ('dense', 64, 4, 6_000_000, 6_600_000),
])
def test_shapes_and_param_counts(name, hw, n_out, lo, hi):
    m = build_model(name, 4).eval()
    out = m(torch.zeros(2, 3, hw, hw))
    assert out.shape == (2, n_out)
    assert lo <= count_params(m) <= hi


def test_get_device_and_to_input():
    assert get_device('cpu').type == 'cpu'
    assert get_device('auto').type in ('mps', 'cuda', 'cpu')
    x = np.full((2, 8, 8, 3), 255, np.uint8)
    x[..., 0] = 0                                           # B channel black, G, R white
    t = to_input(x, CPU)
    assert t.shape == (2, 3, 8, 8) and t.dtype == torch.float32
    assert t[:, 0].max() == 0 and t[:, 1].min() == 1        # channel order kept (BGR)
    t2 = to_input(x, CPU, {'mean': [0.0, 0.5, 0.5], 'std': [1.0, 0.5, 0.5]})
    assert torch.allclose(t2[:, 1], torch.ones(2, 8, 8))


# ---------- synthetic, linearly separable data ----------

def _lane_data(n, rng):
    """Positives: noise plus a bright vertical stripe at a random column. Negatives: noise."""
    x = rng.integers(0, 90, (n, 32, 32, 3), dtype=np.uint8)
    y = rng.integers(0, 2, n).astype(np.int64)
    for i in np.flatnonzero(y):
        c = rng.integers(4, 26)
        x[i, :, c:c + 4] = 230
    return x, y


def _object_data(n, rng):
    """Class k is a 24x24 square of a fixed BGR color at a random position on noise."""
    colors = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    x = rng.integers(60, 120, (n, 64, 64, 3), dtype=np.uint8)
    y = rng.integers(0, 4, n).astype(np.int64)
    for i in range(n):
        r, c = rng.integers(4, 36, 2)
        x[i, r:r + 24, c:c + 24] = colors[y[i]]
    return x, y


def _write(tmp, data, maker, n_tr, n_va, seed=0):
    rng = np.random.default_rng(seed)
    for split, n in (('train', n_tr), ('val', n_va)):
        x, y = maker(n, rng)
        np.savez(os.path.join(tmp, f'{data}_{split}.npz'), x=x, y=y,
                 src=np.array([f'img{i}' for i in range(n)]))


def _cfg(model, data, **kw):
    cfg = {'model': model, 'data': data, 'epochs': 4, 'batch': 64, 'lr': 0.003,
           'weight_decay': 0.0001, 'patience': 5, 'augment': False, 'seed': 0}
    cfg.update(kw)
    return cfg


ARTIFACTS = ['best.pt', 'curves.csv', 'curves.png', 'config.yaml', 'meta.json']


def test_train_lane_cnn_synthetic(tmp_path):
    data_dir, run = str(tmp_path / 'cache'), str(tmp_path / 'run_lane')
    os.makedirs(data_dir)
    _write(data_dir, 'lane_patches', _lane_data, 600, 200)
    out = train(_cfg('lane_cnn', 'lane_patches'), data_dir, run, device='cpu')
    assert out['best_val_f1'] > 0.95
    for f in ARTIFACTS:
        assert os.path.exists(os.path.join(run, f)), f
    meta = json.load(open(os.path.join(run, 'meta.json')))
    assert meta['seed'] == 0 and meta['git_commit'] and 'cpu' in meta['hardware']
    assert sum(meta['train_counts']) == 600

    # scorer: N=0 and N=5, probabilities in [0, 1]
    score = make_patch_scorer(os.path.join(run, 'best.pt'), 'cpu')
    assert score(np.zeros((0, 32, 32, 3), np.uint8)).shape == (0,)
    x, y = _lane_data(5, np.random.default_rng(1))
    p = score(x)
    assert p.shape == (5,) and p.dtype == np.float32 and ((p >= 0) & (p <= 1)).all()


def test_train_object_cnn_synthetic_and_roundtrip(tmp_path):
    data_dir, run = str(tmp_path / 'cache'), str(tmp_path / 'run_obj')
    os.makedirs(data_dir)
    _write(data_dir, 'object_crops', _object_data, 400, 160)
    out = train(_cfg('object_cnn', 'object_crops', epochs=5, augment=True), data_dir, run,
                device='cpu')
    assert out['best_val_f1'] > 0.9
    lines = open(os.path.join(run, 'curves.csv')).read().strip().splitlines()
    assert lines[0].startswith('epoch,train_loss,val_loss,val_acc,val_f1')
    assert len(lines) == out['epochs_run'] + 1

    weights = os.path.join(run, 'best.pt')
    classify = make_crop_classifier(weights, 'cpu', 'object_cnn')
    lab, sc = classify(np.zeros((0, 64, 64, 3), np.uint8))
    assert lab.shape == (0,) and sc.shape == (0,)
    x, _ = _object_data(5, np.random.default_rng(2))
    lab1, sc1 = classify(x)
    assert lab1.shape == (5,) and lab1.dtype == np.int64 and ((sc1 > 0) & (sc1 <= 1)).all()
    # round trip: a second, independent load gives identical predictions
    lab2, sc2 = make_crop_classifier(weights, 'cpu')(x)
    assert np.array_equal(lab1, lab2) and np.array_equal(sc1, sc2)
    # the loaded classifier on the val file reproduces the best val accuracy recorded in training
    with np.load(os.path.join(data_dir, 'object_crops_val.npz')) as z:
        xv, y_true = z['x'], z['y']
    y_pred, scores = classify(xv)
    assert len(y_true) == len(y_pred) == len(scores) == 160
    assert abs((y_true == y_pred).mean() - out['best_row']['val_acc']) < 1e-9


def test_cpu_training_is_deterministic(tmp_path):
    data_dir = str(tmp_path / 'cache')
    os.makedirs(data_dir)
    _write(data_dir, 'lane_patches', _lane_data, 200, 80)
    cfg = _cfg('lane_cnn', 'lane_patches', epochs=2, augment=True)
    a = train(cfg, data_dir, str(tmp_path / 'a'), device='cpu')
    b = train(cfg, data_dir, str(tmp_path / 'b'), device='cpu')
    assert a['best_row']['train_loss'] == b['best_row']['train_loss']


def test_augmentation_differs_per_sample():
    set_seed(0)
    x = torch.zeros(8, 3, 32, 32)
    x[:, :, 8:24, 12:16] = 1.0                              # same asymmetric bar in all 8
    x[:, :, 8:12, 12:24] = 1.0
    out = random_affine_batch(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    diffs = [(out[i] - out[j]).abs().sum().item() for i in range(8) for j in range(i + 1, 8)]
    assert min(diffs) > 1.0                                 # every pair transformed differently
    # with all ranges zero and no flip it must be the identity (sanity of the matrix math)
    ident = random_affine_batch(x, torch.Generator(), degrees=0, translate=0, scale=(1, 1),
                                shear=0, flip=False)
    assert torch.allclose(ident, x, atol=1e-5)


# ---------- E5: loss / sampler options and post-hoc logit bias ----------

def _fixed_batch():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 4, generator=g)
    y_train = np.array([0] * 50 + [1] * 10 + [2] * 30 + [3] * 7)   # imbalanced train counts
    y = torch.from_numpy(np.resize(np.arange(4), 64)).long()
    return logits, y_train, y


def test_default_loss_options_reproduce_old_loss():
    from torch import nn
    from rsa.train import _loss_fn
    logits, y_train, y = _fixed_batch()
    counts = np.bincount(y_train, minlength=4)
    old = nn.CrossEntropyLoss(weight=torch.tensor(len(y_train) / (4 * counts), dtype=torch.float32))
    want = old(logits, y).item()
    for cfg in (None, {}, {'loss': 'ce', 'class_weights': 'inverse', 'sampler': 'shuffle',
                           'label_smoothing': 0.0, 'focal_gamma': 2.0}):
        assert _loss_fn(False, y_train, 4, CPU, cfg)(logits, y).item() == want


@pytest.mark.parametrize('weights', ['inverse', 'sqrt_inverse', 'none'])
@pytest.mark.parametrize('ls', [0.0, 0.1])
def test_focal_gamma0_equals_ce(weights, ls):
    from rsa.train import _loss_fn
    logits, y_train, y = _fixed_batch()
    base = {'class_weights': weights, 'label_smoothing': ls}
    ce = _loss_fn(False, y_train, 4, CPU, {**base, 'loss': 'ce'})(logits, y)
    fl = _loss_fn(False, y_train, 4, CPU, {**base, 'loss': 'focal', 'focal_gamma': 0.0})(logits, y)
    assert torch.allclose(ce, fl, atol=1e-6)
    fl2 = _loss_fn(False, y_train, 4, CPU, {**base, 'loss': 'focal', 'focal_gamma': 2.0})(logits, y)
    assert fl2.item() < fl.item()                           # (1-p)^2 <= 1 only down-weights


def test_class_weights_modes():
    from rsa.train import class_weights
    y = np.array([0] * 90 + [1] * 10)
    inv, sq = class_weights(y, 2, 'inverse'), class_weights(y, 2, 'sqrt_inverse')
    assert class_weights(y, 2, 'none') is None
    assert np.allclose(inv * [90, 10], [50, 50])             # equal total weight per class
    assert np.isclose((sq * [90, 10]).sum(), 100)            # mean weight per sample = 1
    assert np.isclose(sq[1] / sq[0], 3.0)                    # sqrt(90 / 10)


def test_balanced_sampler_gives_near_equal_class_counts():
    from rsa.train import epoch_order
    y = torch.from_numpy(np.array([0] * 8000 + [1] * 1000 + [2] * 500 + [3] * 100)).long()
    idx = epoch_order(y, torch.Generator().manual_seed(0), 'balanced', 4)
    assert len(idx) == len(y) and idx.dtype == torch.int64
    frac = np.bincount(y[idx].numpy(), minlength=4) / len(idx)
    assert np.all(np.abs(frac - 0.25) < 0.02), frac
    perm = epoch_order(y, torch.Generator().manual_seed(0), 'shuffle', 4)
    assert torch.equal(perm, torch.randperm(len(y), generator=torch.Generator().manual_seed(0)))


def test_macro_f1_from_pred_matches_sklearn():
    from sklearn.metrics import f1_score
    from rsa.train import macro_f1_from_pred
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 500), rng.integers(0, 3, 500)  # class 3 never predicted
    want = f1_score(y, p, labels=range(4), average='macro', zero_division=0)
    assert abs(macro_f1_from_pred(y, p, 4) - want) < 1e-12


def test_logit_bias_never_lowers_val_macro_f1(tmp_path):
    from rsa.models import load_logit_bias
    from rsa.train import macro_f1_from_pred, tune_logit_bias
    rng = np.random.default_rng(0)
    for trial in range(5):
        y = rng.choice(4, 600, p=[0.6, 0.25, 0.12, 0.03])
        logits = rng.normal(0, 1, (600, 4))
        logits[np.arange(600), y] += 1.0
        logits[:, 3] += 1.5 * (trial % 2)                    # over-predicted rare class (as in E3)
        b, f0, f1 = tune_logit_bias(logits, y)
        assert f0 == macro_f1_from_pred(y, logits.argmax(1), 4)
        assert f1 >= f0 and b[0] == 0.0
        assert abs(macro_f1_from_pred(y, (logits + b).argmax(1), 4) - f1) < 1e-12
    # stored next to the weights, applied only when asked
    (tmp_path / 'bias.json').write_text(json.dumps({'bias': [0, 0.5, -1, -2]}))
    w = str(tmp_path / 'best.pt')
    assert load_logit_bias(w, None) is None
    assert np.allclose(load_logit_bias(w, 'auto'), [0, 0.5, -1, -2])
    assert load_logit_bias(str(tmp_path / 'sub' / 'best.pt'), 'auto') is None


def test_train_with_focal_and_balanced_sampler(tmp_path):
    data_dir = str(tmp_path / 'cache')
    os.makedirs(data_dir)
    _write(data_dir, 'object_crops', _object_data, 400, 160)
    cfg = {**_cfg('object_cnn', 'object_crops', epochs=3, augment=False),
           'loss': 'focal', 'focal_gamma': 2.0, 'class_weights': 'none', 'sampler': 'balanced'}
    out = train(cfg, data_dir, str(tmp_path / 'run'), device='cpu')
    assert out['best_val_f1'] > 0.8


def test_run_name_default_options_keep_old_names():
    import main
    base = {'model': 'object_cnn', 'augment': False, 'seed': 1}
    assert main.run_name(base) == 'object_cnn_noaug_s1'
    assert main.run_name({**base, 'loss': 'ce', 'class_weights': 'inverse', 'sampler': 'shuffle',
                          'label_smoothing': 0.0}) == 'object_cnn_noaug_s1'
    assert main.run_name({**base, 'loss': 'focal', 'class_weights': 'sqrt_inverse'}) == \
        'object_cnn_noaug_focal2_wsqrt_s1'


# ---------------------------------------------------------------- E6: calibration

def test_ece_of_perfectly_calibrated_set_is_near_zero():
    from rsa.calibration import ece_mce
    from sklearn.calibration import calibration_curve
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.25, 1.0, 200_000)
    correct = (rng.uniform(size=conf.size) < conf).astype(int)   # P(correct | conf) = conf
    e, m = ece_mce(conf, correct, 15)
    assert e < 0.005 and m < 0.02
    # same bin edges as sklearn: identical per-bin accuracy / confidence
    frac, mc = calibration_curve(correct, conf, n_bins=15, strategy='uniform', pos_label=1)
    from rsa.calibration import bin_stats
    cnt, acc, mconf = bin_stats(conf, correct, 15)
    assert np.allclose(frac, acc[cnt > 0]) and np.allclose(mc, mconf[cnt > 0])
    # an always-overconfident model: conf 0.9, accuracy 0.6 -> ECE = MCE = 0.3
    e2, m2 = ece_mce(np.full(1000, 0.9), np.r_[np.ones(600), np.zeros(400)], 15)
    assert abs(e2 - 0.3) < 1e-9 and abs(m2 - 0.3) < 1e-9


def test_temperature_fit_recovers_known_t_and_keeps_argmax():
    from rsa.calibration import fit_temperature, softmax
    rng = np.random.default_rng(1)
    t_true = 2.5
    z = rng.normal(0, 3.0, (40_000, 4))                         # "true" calibrated logits
    y = np.array([rng.choice(4, p=p) for p in softmax(z)])
    t = fit_temperature(z * t_true, y)                         # overconfident model: logits scaled by T
    assert abs(t - t_true) / t_true < 0.05
    for temp in (0.05, 0.5, 1.0, t, 20.0):
        assert np.array_equal(softmax(z, temp).argmax(1), z.argmax(1))


def test_temperature_auto_without_file_is_noop_and_file_keeps_labels(tmp_path):
    from rsa.models import load_temperature, save_checkpoint
    torch.manual_seed(0)
    w = str(tmp_path / 'best.pt')
    save_checkpoint(w, build_model('object_cnn', 4), 'object_cnn', 4, None, ['background', 'car', 'bus', 'motorcycle'])
    x, _ = _object_data(64, np.random.default_rng(3))
    lab0, sc0 = make_crop_classifier(w, 'cpu')(x)
    lab1, sc1 = make_crop_classifier(w, 'cpu', temperature='auto')(x)   # no temperature.json
    assert load_temperature(w, 'auto') is None
    assert np.array_equal(lab0, lab1) and np.array_equal(sc0, sc1)
    # with a file: labels (hence accuracy / F1) identical, scores change
    (tmp_path / 'temperature.json').write_text(json.dumps({'temperature': 3.0, 'logit_bias': None}))
    lab2, sc2 = make_crop_classifier(w, 'cpu', temperature='auto')(x)
    assert np.array_equal(lab0, lab2) and not np.allclose(sc0, sc2)
    # T fitted after a bias is not applied to unbiased logits
    (tmp_path / 'temperature.json').write_text(json.dumps({'temperature': 3.0, 'logit_bias': [0, 1, 0, 0]}))
    assert load_temperature(w, 'auto', None) is None
    assert load_temperature(w, 'auto', np.array([0, 1, 0, 0], np.float32)) == 3.0
    with pytest.raises(ValueError):
        load_temperature(w, -1.0)
