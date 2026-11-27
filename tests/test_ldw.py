"""rsa.ldw: offset geometry, metre scale, hysteresis, GT, metrics, val tuning rule, E7 config parity."""
import os

import numpy as np
import yaml

from rsa import ldw, lanes

ROOT = os.path.join(os.path.dirname(__file__), '..')


def _cfg(name='E7'):
    with open(os.path.join(ROOT, 'configs', f'{name}.yaml')) as f:
        return yaml.safe_load(f)


def _keys(d, prefix=''):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + '.')
    return out


def test_e7_config_is_complete_copy_of_e1_and_e1b():
    e7 = _cfg('E7')
    for ref in ('E1', 'E1b'):
        missing = {k for k in _keys(_cfg(ref)) if not k.startswith('train')} - _keys(e7)
        assert not missing, f'E7.yaml lacks {sorted(missing)} of {ref}'
    assert e7['name'] == 'E7' and e7['lane']['patch_filter'] is True
    assert e7['lane']['temporal'] == _cfg('E1b')['lane']['temporal']
    assert e7['lane']['fit'] == _cfg('E1b')['lane']['fit']
    assert {'ldw', 'video'} <= set(e7)


def test_lateral_offset_sign_and_one_sided_fallback():
    assert ldw.lateral_offset(140.0, 1140.0, 640.0, 1000.0) == (0.0, 2)
    o, n = ldw.lateral_offset(40.0, 1040.0, 640.0, 1000.0)       # lane centre 540: vehicle 100 px right
    assert o == 100.0 and n == 2
    assert ldw.lateral_offset(40.0, np.nan, 640.0, 1000.0) == (100.0, 1)
    assert ldw.lateral_offset(np.nan, 1040.0, 640.0, 1000.0) == (100.0, 1)
    o, n = ldw.lateral_offset(np.nan, np.nan, 640.0, 1000.0)
    assert np.isnan(o) and n == 0


def test_metre_scale_uses_calibrated_lane_width():
    cfg = _cfg()
    cam = lanes.load_camera(os.path.join(ROOT, cfg['camera']))
    w = ldw.calibrated_lane_width_px(cfg, cam)
    assert 950 < w < 1060                      # median train ego width at y = 710 is ~1006 px
    assert np.isclose(ldw.px_to_m(w / 2, w, 3.7), 1.85)


def test_hysteresis_needs_k_frames_on_and_off():
    offs = [0.1, 0.5, 0.5, 0.5, 0.1, 0.5, 0.1, 0.1, 0.1]
    assert ldw.warning_sequence(offs, 0.4, 1).tolist() == [0, 1, 1, 1, 0, 1, 0, 0, 0]
    assert ldw.warning_sequence(offs, 0.4, 2).tolist() == [0, 0, 1, 1, 1, 1, 1, 0, 0]
    left = ldw.warning_sequence([-0.5, -0.6, np.nan, -0.6], 0.4, 2)
    assert left.tolist() == [0, -1, -1, -1]        # nan keeps the state


def test_gt_warning_and_sided_metrics():
    g = ldw.gt_warning([0.5, -0.5, 0.1, np.nan], 0.4)
    assert g.tolist() == [1, -1, 0, 0]
    m = ldw.warning_metrics([1, 1, 0, 0], g)       # second: wrong side counts as fp and fn
    assert (m['tp'], m['fp'], m['fn']) == (1, 1, 1) and m['accuracy'] == 0.75
    assert np.isclose(m['f1'], 0.5)


def test_gt_bottom_x_extrapolates_near_rows_only():
    hs = list(range(160, 720, 10))
    lane_l = [np.nan if y < 400 or y > 650 else 600 - (y - 400) * 0.8 for y in hs]
    lane_r = [np.nan if y < 400 else 700 + (y - 400) * 0.8 for y in hs]
    g = ldw.gt_bottom_x([lane_l, lane_r], hs, 1280, 710.0, 160.0)
    assert np.isclose(g['left'], 600 - 310 * 0.8) and g['extrapolated_left']
    assert np.isclose(g['right'], 700 + 310 * 0.8) and not g['extrapolated_right']
    lane_far = [np.nan if y < 300 or y > 500 else 600 - (y - 300) for y in hs]
    assert np.isnan(ldw.gt_bottom_x([lane_far, lane_r], hs, 1280, 710.0, 160.0)['left'])


def test_tune_rule_respects_min_positives_and_prefers_small_k():
    cfg = _cfg()
    cfg['ldw']['tune'] = {'threshold_m': [0.3, 0.5], 'k': [1, 2], 'min_gt_pos': 2}
    gt = np.array([0.35, -0.35, 0.6, 0.0, 0.0, 0.0])
    o = np.tile(gt[:, None], (1, 5))                 # perfect, constant offsets: every k is right
    offs = {'single': (o, np.full(o.shape, 2)), 'temporal': (o, np.full(o.shape, 2))}
    choice, grid = ldw.tune_ldw(offs, gt, cfg)
    assert choice['threshold_m'] == 0.3              # 0.5 has one positive only: not eligible
    assert choice['k'] == {'cnn_hyst': 1, 'cnn_temporal': 1}
    assert set(grid['arm']) == {'cnn', 'cnn_hyst', 'cnn_temporal'}


def test_paired_f1_ci_zero_for_identical_arms():
    g = np.array([1, 0, 0, -1, 0, 1, 0, 0])
    p = np.array([1, 0, 1, -1, 0, 0, 0, 0])
    r = ldw.paired_f1_ci(p, p, g, n_resamples=200)
    assert r['mean'] == 0 and r['low'] == 0 and r['high'] == 0
