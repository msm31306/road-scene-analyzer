"""rsa.gradcam: map shape and range, hook hygiene, a planted-evidence check, deletion / insertion
curves, baselines, subset rule, GUI helper and E9 config parity."""
import os

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from rsa import gradcam, models

ROOT = os.path.join(os.path.dirname(__file__), '..')


def _obj_model(seed=0):
    torch.manual_seed(seed)
    m = models.ObjectCNN(4).eval()
    m.normalize = None
    return m


def test_gradcam_shape_range_and_no_leftovers():
    m = _obj_model()
    x = np.random.default_rng(0).integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    n_hooks = len(m.features[3][2]._forward_hooks)
    h = gradcam.gradcam(m, x, target_class=1)
    assert h.shape == (5, 64, 64) and h.dtype == np.float32
    assert h.min() >= 0 and h.max() <= 1
    assert len(m.features[3][2]._forward_hooks) == n_hooks          # hook removed
    assert all(p.grad is None for p in m.parameters())               # no parameter grads left


def test_gradcam_lane_cnn_and_layer_names():
    torch.manual_seed(0)
    m = models.LaneCNN().eval()
    m.normalize = None
    x = np.random.default_rng(1).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    for layer in (None, 'features.2', 'features.1.2', m.features[2][2]):
        h = gradcam.gradcam(m, x, target_class=[0, 1, 1], layer=layer)
        assert h.shape == (3, 32, 32) and np.isfinite(h).all()


def test_binary_target_sign():
    # class 0 of a one-logit model is explained by -logit, class 1 by +logit
    lg = torch.tensor([[2.0], [-1.0]])
    s = gradcam._target_scores(lg, torch.tensor([1, 0]))
    assert torch.allclose(s, torch.tensor([2.0, 1.0]))


class _Planted(nn.Module):
    """Tiny conv net whose class-1 logit is the mean of channel 0 inside the top-left quadrant:
    Grad-CAM for class 1 must peak there."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 2, 1, bias=False), nn.ReLU())
        with torch.no_grad():
            self.features[0].weight.zero_()
            self.features[0].weight[0, 0] = 1.0
            self.features[0].weight[1, 1] = 1.0

    def forward(self, x):
        a = self.features(x)
        c1 = a[:, 0, :8, :8].mean((1, 2))
        return torch.stack([torch.zeros_like(c1), c1], 1)


def test_gradcam_finds_planted_evidence():
    m = _Planted().eval()
    x = torch.zeros(1, 3, 16, 16)
    x[:, 0, :8, :8] = 1.0
    x[:, 1] = 1.0                      # evidence for nothing everywhere
    h = gradcam.gradcam(m, x, target_class=1, layer='features.1')
    assert h[0, :8, :8].mean() > 0.9 and h[0, 8:, 8:].max() < 1e-6


def test_predicted_class_uses_bias():
    lg = np.array([[1.0, 0.5, 0, 0]], np.float32)
    assert gradcam.predicted_class(lg)[0] == 0
    assert gradcam.predicted_class(lg, [0, 1.5, 0, 0])[0] == 1


def test_pixel_ranks_order_and_ties():
    heat = np.zeros((1, 4, 4), np.float32)
    heat[0, 1, 2] = 1.0
    heat[0, 3, 3] = 0.5
    r = gradcam.pixel_ranks(heat, np.random.default_rng(0))
    assert r[0, 1, 2] == 0 and r[0, 3, 3] == 1
    assert sorted(r.ravel()) == list(range(16))


def test_deletion_insertion_endpoints_and_auc():
    m = _obj_model()
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    t = gradcam.predicted_class(models.predict_logits(m, x, torch.device('cpu')))
    r = gradcam.deletion_insertion(m, x, rng.random((4, 64, 64)), t, steps=8, rng=np.random.default_rng(0))
    assert r['deletion'].shape == (4, 9) and r['insertion'].shape == (4, 9)
    p_orig = gradcam.class_probs(models.predict_logits(m, x, torch.device('cpu')))[np.arange(4), t]
    np.testing.assert_allclose(r['deletion'][:, 0], p_orig, atol=1e-5)    # nothing deleted yet
    np.testing.assert_allclose(r['insertion'][:, -1], p_orig, atol=1e-5)  # everything inserted
    assert np.all((r['del_auc'] >= 0) & (r['del_auc'] <= 1))


def test_centre_map_and_subset_rule():
    c = gradcam.centre_map(64, 64, 0.25)
    assert c.max() == pytest.approx(1.0) and c[31:33, 31:33].min() > c[0, 0]
    y = np.array([0] * 10 + [1] * 3 + [2] * 6)
    i = gradcam.stratified_subset(y, 5, seed=0)
    assert np.bincount(y[i]).tolist() == [5, 3, 5]
    assert np.array_equal(i, gradcam.stratified_subset(y, 5, seed=0))


def test_spearman_and_randomized_copy():
    m = _obj_model()
    r = gradcam.randomized_copy(m, seed=1)
    assert type(r) is type(m) and r.normalize is m.normalize
    assert not torch.equal(r.features[0][0].weight, m.features[0][0].weight)
    a = np.random.default_rng(0).random((2, 8, 8))
    rho = gradcam.spearman_maps(a, a)
    np.testing.assert_allclose(rho, 1.0)
    assert np.isnan(gradcam.spearman_maps(np.zeros((1, 4, 4)), a[:1, :4, :4])[0])


def test_explain_crop_with_weights_file(tmp_path):
    m = _obj_model()
    p = str(tmp_path / 'best.pt')
    models.save_checkpoint(p, m, 'object_cnn', 4, None, models.CLASSES)
    with open(tmp_path / 'bias.json', 'w') as f:
        f.write('{"bias": [0, 50, 0, 0]}')                          # huge car bias: argmax must be car
    crop = np.random.default_rng(0).integers(0, 256, (80, 50, 3), dtype=np.uint8)   # any size is resized
    ov, info = gradcam.explain_crop(p, crop, return_info=True, size=128)
    assert ov.shape == (128, 128, 3) and ov.dtype == np.uint8
    assert info['class'] == 1 and info['class_name'] == 'car' and info['heat'].shape == (64, 64)
    img = np.zeros((100, 200, 3), np.uint8)
    ov2 = gradcam.explain_box(p, img, (50, 20, 40, 30), size=None)
    assert ov2.shape == (64, 64, 3)


def test_e9_config_is_complete_copy_of_e8():
    def keys(d, prefix=''):
        out = set()
        for k, v in d.items():
            out.add(prefix + k)
            if isinstance(v, dict):
                out |= keys(v, prefix + k + '.')
        return out
    with open(os.path.join(ROOT, 'configs', 'E9.yaml')) as f:
        e9 = yaml.safe_load(f)
    with open(os.path.join(ROOT, 'configs', 'E8.yaml')) as f:
        e8 = yaml.safe_load(f)
    missing = keys(e8) - keys(e9)
    assert not missing, f'E9.yaml lacks {sorted(missing)}'
    assert e9['name'] == 'E9' and 'gradcam' in e9
    assert gradcam.DEFAULT_LAYER['ObjectCNN'] in e9['gradcam']['layer_candidates']
    assert gradcam.DEFAULT_LAYER['LaneCNN'] in e9['gradcam']['lane_layer_candidates']
    tuned = os.path.join(ROOT, 'runs', 'E9', 'tuned.yaml')
    if os.path.exists(tuned):                   # the code default must be the val choice of the run
        with open(tuned) as f:
            t = yaml.safe_load(f)
        assert gradcam.DEFAULT_LAYER['ObjectCNN'] == t['object_layer']
        assert gradcam.DEFAULT_LAYER['LaneCNN'] == t['lane_layer']
