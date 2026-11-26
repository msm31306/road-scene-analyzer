"""Tests for rsa/models.py and rsa/train.py. All on CPU so they are fast and deterministic."""
import json
import os

import numpy as np
import pytest
import torch

from rsa.models import (build_model, count_params, get_device, make_crop_classifier,
                        make_patch_scorer, to_input)
from rsa.train import evaluate_split, random_affine_batch, set_seed, train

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
    # evaluate_split on the val file reproduces the best val accuracy recorded in training
    y_true, y_pred, scores = evaluate_split(weights, os.path.join(data_dir, 'object_crops_val.npz'), 'cpu')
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
