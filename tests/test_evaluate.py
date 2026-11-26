"""Hand-computed checks for rsa/evaluate.py."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from rsa import evaluate as ev

NAN = np.nan
CLASSES = ['background', 'car', 'bus', 'motorcycle']


# ----------------------------------------------------------------------------- lanes

def test_lane_abs_errors_and_missing():
    gt = {'left': [100, 110, NAN, 130], 'right': [500, NAN, 520, 530]}
    pred = {'left': [104, 108, 50, NAN], 'right': [490, 600, 523, 530]}
    e = ev.lane_abs_errors(pred, gt)
    np.testing.assert_allclose(e['left'], [4, 2, NAN, NAN])
    np.testing.assert_allclose(e['right'], [10, NAN, 3, 0])
    # gt row 3 on the left has no prediction: missing, not an error of 0
    assert e['left_missing'].tolist() == [False, False, False, True]
    assert not e['right_missing'].any()


def test_lane_image_summary_valid_and_penalized():
    gt = {'left': [100, 110, NAN, 130], 'right': [500, NAN, 520, 530]}
    pred = {'left': [104, 108, 50, NAN], 'right': [490, 600, 523, 530]}
    s = ev.lane_image_summary(pred, gt, penalty_px=320)
    assert s['has_gt'] and not s['valid']
    assert s['valid_left'] is False and s['valid_right'] is True
    assert s['mae'] == pytest.approx((4 + 2 + 10 + 3 + 0) / 5)
    assert s['mae_penalized'] == pytest.approx((4 + 2 + 10 + 3 + 0 + 320) / 6)
    assert (s['n_gt_rows'], s['n_err_rows'], s['n_missing_rows']) == (6, 5, 1)

    pred_ok = {'left': [101, 111, NAN, 131], 'right': [502, NAN, 522, 532]}
    s2 = ev.lane_image_summary(pred_ok, gt)
    assert s2['valid'] and s2['mae'] == pytest.approx((1 * 3 + 2 * 3) / 6)
    assert s2['mae_penalized'] == pytest.approx(s2['mae'])


def test_one_sided_gt_and_no_gt():
    gt = {'left': [NAN, NAN], 'right': [500, 510]}
    # left side has no gt, so a missing left prediction does not make it invalid
    s = ev.lane_image_summary({'left': [NAN, NAN], 'right': [505, 510]}, gt)
    assert s['valid'] and s['mae'] == pytest.approx(2.5)
    assert np.isnan(s['valid_left'])
    s0 = ev.lane_image_summary(None, {'left': [NAN], 'right': [NAN]})
    assert not s0['has_gt'] and not s0['valid']


def test_failed_images_counted_not_dropped():
    gts = {f'im{i}': {'left': [100.0, 110.0], 'right': [500.0, 510.0]} for i in range(4)}
    gts['nogt'] = {'left': [NAN, NAN], 'right': [NAN, NAN]}
    preds = {
        'im0': {'left': [102, 112], 'right': [500, 510]},      # valid, mae 1
        'im1': {'left': [100, 110], 'right': [NAN, NAN]},      # partial
        'im2': None,                                           # explicit failure
        # im3 absent entirely: pipeline crashed, must still count
    }
    t = ev.lane_eval_table(preds, gts, penalty_px=100)
    assert len(t) == 5 and set(t['image_id']) == set(gts)
    s = ev.lane_summary(t)
    assert s['n_with_gt'] == 4 and s['n_no_gt'] == 1
    assert s['n_valid'] == 1 and s['n_partial'] == 1 and s['n_no_pred'] == 2
    assert s['valid_fraction'] == pytest.approx(0.25)
    assert s['mae_valid'] == pytest.approx(1.0)
    # penalized: im0 1, im1 (0+0+100+100)/4=50, im2 100, im3 100
    assert s['mae_penalized'] == pytest.approx((1 + 50 + 100 + 100) / 4)


def test_lane_paired_comparison_counts():
    gts = {f'im{i}': {'left': [100.0], 'right': [500.0]} for i in range(6)}
    pa = {'im0': {'left': [110], 'right': [500]}, 'im1': {'left': [104], 'right': [500]},
          'im2': {'left': [100], 'right': [510]}, 'im3': None}
    pb = {'im0': {'left': [102], 'right': [500]}, 'im1': {'left': [100], 'right': [500]},
          'im3': {'left': [100], 'right': [500]}, 'im4': {'left': [100], 'right': [NAN]}}
    ta, tb = ev.lane_eval_table(pa, gts), ev.lane_eval_table(pb, gts)
    r = ev.lane_paired_comparison(ta, tb, n_resamples=2000)
    c = r['counts']
    assert (c['n_both_valid'], c['n_only_a_valid'], c['n_only_b_valid'],
            c['n_neither_valid']) == (2, 1, 1, 2)
    assert sum(c[k] for k in ('n_both_valid', 'n_only_a_valid', 'n_only_b_valid',
                              'n_neither_valid')) == c['n_with_gt'] == 6
    # mae per image: A im0 5, im1 2; B im0 1, im1 0 -> diffs -4, -2
    assert r['mae_diff']['n'] == 2 and r['mae_diff']['mean'] == pytest.approx(-3)
    assert r['valid_diff']['n'] == 6 and r['valid_diff']['mean'] == pytest.approx(0)
    assert r['mae_penalized_diff']['n'] == 6
    with pytest.raises(ValueError):
        ev.lane_paired_comparison(ta, tb.iloc[:-1])


# ----------------------------------------------------------------------------- bootstrap

def test_bootstrap_contains_true_mean_and_reproducible():
    x = np.random.default_rng(1).normal(2.0, 1.0, size=200)
    r1 = ev.paired_bootstrap_ci(x, n_resamples=3000, seed=7)
    r2 = ev.paired_bootstrap_ci(x, n_resamples=3000, seed=7)
    assert r1['method'] == 'BCa'
    assert r1['low'] < 2.0 < r1['high']
    assert r1['low'] < r1['mean'] < r1['high']
    assert (r1['low'], r1['high']) == (r2['low'], r2['high'])


@pytest.mark.parametrize('diffs,method', [
    ([], 'none'), ([3.0], 'point_only'), ([0, 0, 0, 0], 'constant'), ([1.5] * 10, 'constant'),
])
def test_bootstrap_degenerate_inputs(diffs, method):
    r = ev.paired_bootstrap_ci(diffs, n_resamples=500)
    assert r['method'] == method and r['n'] == len(diffs)
    if method == 'constant':
        assert r['low'] == r['high'] == diffs[0]
    if method == 'point_only':
        assert r['mean'] == 3.0 and np.isnan(r['low'])


def test_bootstrap_small_discrete_and_nonfinite():
    r = ev.paired_bootstrap_ci([0, 0, 0, 1, np.nan, np.inf], n_resamples=500)
    assert r['n'] == 4 and r['n_nonfinite'] == 2
    assert r['method'] in ('BCa', 'percentile')
    assert r['low'] <= r['mean'] <= r['high']


# ----------------------------------------------------------------------------- masks

def test_candidate_pr_hand_case():
    label = np.zeros((20, 20), np.uint8)
    label[:, 10] = 255                      # vertical line, 20 px
    pred = np.zeros_like(label)
    pred[0:10, 11] = 255                    # 10 px, 1 px off: within tol
    pred[0:5, 18] = 255                     # 5 px, 8 px off: false
    r = ev.candidate_pr(pred, label, tol_px=2)
    assert r['precision'] == pytest.approx(10 / 15)
    # label rows 0..9 are 1 px from pred; row 10 is diagonal sqrt(2) away; rows 11+ are not
    assert r['n_label_near_pred'] == 11
    assert r['recall'] == pytest.approx(11 / 20)
    # marking_only: only the top half of the line is paint (the rest is a dash gap)
    marking = np.zeros_like(label)
    marking[0:10, :] = 255
    rm = ev.candidate_pr(pred, label, tol_px=2, marking_mask=marking)
    assert rm['recall_marking'] == pytest.approx(1.0)
    assert rm['precision'] == r['precision']


def test_candidate_pr_empty_pred():
    label = np.zeros((10, 10), np.uint8)
    label[5, :] = 255
    r = ev.candidate_pr(np.zeros_like(label), label)
    assert np.isnan(r['precision']) and r['recall'] == 0 and r['n_pred'] == 0


def test_removed_candidate_shares():
    label = np.zeros((20, 20), np.uint8)
    label[:, 5] = 255
    cls = np.zeros_like(label)
    cls[0:10, 5] = 255          # 10 true candidates
    cls[0:8, 15] = 255          # 8 false candidates
    filt = cls.copy()
    filt[0:6, 15] = 0           # remove 6 false
    filt[0:1, 5] = 0            # remove 1 true
    r = ev.removed_candidate_shares(cls, filt, label, tol_px=2)
    assert (r['n_true_cand'], r['n_false_cand']) == (10, 8)
    assert r['share_false_removed'] == pytest.approx(6 / 8)
    assert r['share_true_removed'] == pytest.approx(1 / 10)
    assert r['n_added'] == 0


# ----------------------------------------------------------------------------- classification

def test_classification_keeps_absent_class(tmp_path):
    y_true = [0, 0, 1, 1, 2, 3]
    y_pred = [0, 1, 1, 1, 2, 2]             # motorcycle (3) never predicted
    m = ev.classification_metrics(y_true, y_pred, CLASSES)
    assert np.array(m['confusion']).shape == (4, 4)
    assert m['confusion'][3] == [0, 0, 1, 0]
    assert m['accuracy'] == pytest.approx(4 / 6)
    # per-class F1: bg p1 r.5 -> 2/3; car p2/3 r1 -> .8; bus p.5 r1 -> 2/3; moto 0
    assert m['per_class']['motorcycle']['f1'] == 0
    assert m['macro_f1'] == pytest.approx((2 / 3 + 0.8 + 2 / 3 + 0) / 4)
    paths = ev.save_confusion(m['confusion'], CLASSES, str(tmp_path / 'cm.png'))
    assert all(os.path.getsize(p) > 0 for p in paths)
    assert paths[1].endswith('cm_rownorm.png')


def test_binary_patch_metrics():
    y = [1, 1, 1, 0, 0, 0]
    s = [0.9, 0.6, 0.4, 0.7, 0.2, 0.1]
    m = ev.binary_patch_metrics(y, s, threshold=0.5)
    assert (m['tp'], m['fp'], m['fn'], m['tn']) == (2, 1, 1, 2)
    assert m['precision'] == pytest.approx(2 / 3) and m['recall'] == pytest.approx(2 / 3)
    assert m['f1'] == pytest.approx(2 / 3)


# ----------------------------------------------------------------------------- tables

def test_per_tag_table_counts_and_order():
    df = pd.DataFrame({'tag': ['night', 'easy', 'zz', None, 'shadow', 'easy', 'night'],
                       'mae': [1, 2, 3, 4, 5, NAN, 7],
                       'valid': [1, 1, 0, 1, 1, 0, 1]})
    t = ev.per_tag_table(df, 'tag', ['mae', 'valid'], count_nonnull=True)
    assert t['tag'].tolist() == ['overall', 'easy', 'shadow', 'night', 'untagged', 'zz']
    assert t['n'].iloc[0] == 7 and t['n'].iloc[1:].sum() == 7
    easy = t[t['tag'] == 'easy'].iloc[0]
    assert easy['mae'] == 2 and easy['n_mae'] == 1 and easy['valid'] == 0.5


def test_seed_summary():
    s = ev.seed_summary([0.8, 0.9, 1.0])
    assert s['mean'] == pytest.approx(0.9) and s['std'] == pytest.approx(0.1) and s['n'] == 3
    assert np.isnan(ev.seed_summary([0.5])['std'])


# ----------------------------------------------------------------------------- signs

def _e4_df():
    rows = []
    errs = {'affine': [5, 8, np.inf, 12], 'homography': [2, 3, 4, np.inf]}
    for model, es in errs.items():
        for trial, e in enumerate(es):
            rows.append({'ref_id': 'r0', 'strength': 'mild' if trial < 2 else 'strong',
                         'trial': trial, 'model': model,
                         'status': 'matched' if np.isfinite(e) else 'rejected_few_inliers',
                         'n_matches': 50, 'inliers': 20, 'corner_err': e, 'time_ms': 10.0})
    return pd.DataFrame(rows)


def test_sign_summary():
    t = ev.sign_summary(_e4_df())
    a_strong = t[(t['model'] == 'affine') & (t['strength'] == 'strong')].iloc[0]
    assert a_strong['n_trials'] == 2 and a_strong['success_rate'] == 0.5
    assert a_strong['err_median'] == 12 and a_strong['n_err'] == 1
    assert np.isinf(a_strong['err_median_all'])
    h_mild = t[(t['model'] == 'homography') & (t['strength'] == 'mild')].iloc[0]
    assert h_mild['err_mean'] == 2.5 and h_mild['success_rate'] == 1.0
    # success threshold makes a matched-but-poor trial count as a failure
    t5 = ev.sign_summary(_e4_df(), success_px=6)
    assert t5[(t5['model'] == 'affine') & (t5['strength'] == 'mild')]['success_rate'].iloc[0] == 0.5


def test_sign_paired_comparison():
    r = ev.sign_paired_comparison(_e4_df(), statistic=np.mean, n_resamples=500)
    c = r['all']['counts']
    assert (c['n_pairs'], c['n_both_finite'], c['only_a_fail'], c['only_b_fail']) == (4, 2, 1, 1)
    assert r['all']['err_diff']['mean'] == pytest.approx(((2 - 5) + (3 - 8)) / 2)
    assert r['all']['success_diff']['mean'] == pytest.approx(0)
    assert r['mild']['counts']['n_both_finite'] == 2


# ----------------------------------------------------------------------------- runtime / io

def test_runtime_summary():
    t = ev.runtime_summary([{'cand': 10, 'fit': 2}, {'cand': 20, 'fit': 4, 'patch': 6}])
    d = t.set_index('stage')
    assert d.loc['cand', 'mean_ms'] == 15 and d.loc['patch', 'n'] == 1
    assert d.loc['total', 'mean_ms'] == pytest.approx((12 + 30) / 2)
    assert isinstance(ev.hardware_string(), str)


def test_markdown_and_json(tmp_path):
    df = pd.DataFrame({'tag': ['a|b'], 'mae': [1.23456], 'e': [np.inf]})
    txt = ev.write_markdown_table(df, str(tmp_path / 't.md'))
    assert '| a\\|b | 1.235 | inf |' in txt
    p = str(tmp_path / 'm.json')
    ev.dump_json({'a': np.float32(1.5), 'b': np.int64(2), 'c': np.nan, 'd': np.inf,
                  'e': np.array([1, 2]), 'f': np.bool_(True)}, p)
    with open(p) as f:
        assert json.load(f) == {'a': 1.5, 'b': 2, 'c': None, 'd': 'inf', 'e': [1, 2], 'f': True}
