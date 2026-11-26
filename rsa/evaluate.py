"""Evaluation metrics and report helpers for the Road Scene Analyzer (owner E).

Everything here is a plain function over numpy arrays or pandas DataFrames, so the
experiment runner (main.py exp) only has to collect per-image predictions and call
these. Library first: sklearn.metrics for classification, scipy.stats.bootstrap for
confidence intervals, OpenCV distance transforms for pixel tolerance.

Fair-evaluation rule from the brief, applied throughout: failed inputs are counted,
never dropped. Every summary returns the counts it was computed from, so a reader can
see exactly how many images, rows or trials entered each number.

Lane metric definition (used by E1 and the per-tag tables)
----------------------------------------------------------
Inputs per image: predicted and ground-truth ego lane x positions (original image px)
at the fixed EVAL_ROWS, as {'left': (R,), 'right': (R,)} with np.nan where absent.

* Row error: |pred_x - gt_x| at a row where gt is finite AND pred is finite.
* Missing row: gt is finite but pred is nan (no lane, or the fitted line does not reach
  that row). Missing rows have no error value; they are counted.
* A side "has ground truth" if at least one row has finite gt.
* valid (per image): every side that has ground truth has a prediction at ALL of its
  gt rows. An image with no gt on either side is has_gt=False and is excluded from
  every lane number, with its count reported (n_no_gt). There is nothing to score.
* mae (per image): mean of all row errors pooled over both sides. Defined whenever at
  least one row error exists, even for invalid (partial) images, so partial
  predictions are visible, but headline numbers use valid images only (below).
* mae_penalized (per image, sensitivity analysis): mean over ALL gt rows, where a
  missing row contributes a fixed penalty (default image width / 4 = 320 px on
  TuSimple). Defined for every image with gt, so it never needs to drop anything.

Dataset level (lane_summary): valid_fraction = n_valid / n_with_gt; mae_valid = mean of
per-image mae over valid images (each image weighs the same, matching the paired
bootstrap unit); mae_penalized = mean over all images with gt.

E1 paired comparison (lane_paired_comparison), three complementary numbers:
1. MAE difference (B - A) on images valid in BOTH arms. Pairing on a common image set
   is what keeps the comparison fair: if the CNN arm becomes valid on hard images the
   classical arm fails on, comparing each arm's own valid set would charge the CNN
   for attempting harder images. The cost is that the common set is selected on the
   outcome of both arms (it is the easier subset), so this number alone is not enough.
2. Valid-fraction difference: bootstrap of per-image (valid_B - valid_A) in {-1,0,1}
   over all images with gt. This is where failures enter, counted, not dropped.
3. Penalized-MAE difference over all images with gt: one number that combines both,
   sensitive to the penalty choice, so it is reported as a sensitivity analysis.
The function returns the 2x2 valid/invalid counts (both, only A, only B, neither).
"""

from __future__ import annotations

import json
import math
import os
import platform
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as skm

SIDES = ('left', 'right')
TAG_ORDER = ('easy', 'shadow', 'night', 'faded', 'occluded')
DEFAULT_IMG_W = 1280


# --------------------------------------------------------------------------------------
# Lane metric
# --------------------------------------------------------------------------------------

def _side_array(d, side, n=None):
    """Return d[side] as a float array; a missing or None side becomes all-nan.

    A failed image may arrive as None or without a side; treating it as all-nan is
    what makes it count as a failure instead of crashing or vanishing.
    """
    v = None if d is None else d.get(side)
    if v is None:
        return np.full(n if n is not None else 0, np.nan)
    return np.asarray(v, dtype=float).ravel()


def lane_abs_errors(pred: dict | None, gt: dict) -> dict:
    """Per-side absolute horizontal errors at the eval rows.

    Inputs: pred, gt as {'left': (R,), 'right': (R,)} x in original image px, nan where
    absent. pred may be None (the whole image failed).
    Output: {'left': (R,), 'right': (R,)} |pred - gt|, nan where gt is nan or pred is
    missing, plus 'left_missing'/'right_missing' bool (R,) arrays marking rows where gt
    exists but pred is nan (these make the image invalid; they are not errors of 0).
    """
    out = {}
    for side in SIDES:
        g = _side_array(gt, side)
        p = _side_array(pred, side, n=len(g))
        if len(p) != len(g):
            raise ValueError(f'{side}: pred has {len(p)} rows, gt has {len(g)}')
        has_gt = np.isfinite(g)
        has_pred = np.isfinite(p)
        err = np.full(len(g), np.nan)
        both = has_gt & has_pred
        err[both] = np.abs(p[both] - g[both])
        out[side] = err
        out[f'{side}_missing'] = has_gt & ~has_pred
    return out


def lane_image_summary(pred: dict | None, gt: dict, penalty_px: float | None = None,
                       img_w: int = DEFAULT_IMG_W) -> dict:
    """Per-image lane metrics following the definition in the module docstring.

    Inputs: pred, gt as in lane_abs_errors; penalty_px for a missing gt row in the
    penalized MAE (default img_w / 4).
    Output dict: has_gt, valid, mae, mae_left, mae_right, mae_penalized, n_gt_rows,
    n_err_rows, n_missing_rows, valid_left, valid_right (nan if that side has no gt).
    """
    if penalty_px is None:
        penalty_px = img_w / 4.0
    e = lane_abs_errors(pred, gt)
    res = {}
    all_err, all_pen = [], []
    n_gt = n_missing = 0
    side_valid = []
    for side in SIDES:
        err, miss = e[side], e[f'{side}_missing']
        finite = err[np.isfinite(err)]
        side_gt = int(np.isfinite(err).sum() + miss.sum())
        n_gt += side_gt
        n_missing += int(miss.sum())
        all_err.extend(finite.tolist())
        all_pen.extend(finite.tolist() + [penalty_px] * int(miss.sum()))
        res[f'mae_{side}'] = float(finite.mean()) if finite.size else np.nan
        if side_gt > 0:
            v = bool(miss.sum() == 0)
            res[f'valid_{side}'] = v
            side_valid.append(v)
        else:
            res[f'valid_{side}'] = np.nan
    has_gt = n_gt > 0
    res.update({
        'has_gt': has_gt,
        # Vacuous truth would make a no-gt image "valid"; we mark it False and rely on
        # has_gt to exclude it, so it can never inflate the valid fraction.
        'valid': bool(has_gt and all(side_valid)),
        'mae': float(np.mean(all_err)) if all_err else np.nan,
        'mae_penalized': float(np.mean(all_pen)) if has_gt else np.nan,
        'n_gt_rows': n_gt,
        'n_err_rows': len(all_err),
        'n_missing_rows': n_missing,
    })
    return res


def lane_eval_table(preds: dict, gts: dict, tags: dict | None = None,
                    penalty_px: float | None = None, img_w: int = DEFAULT_IMG_W) -> pd.DataFrame:
    """Per-image lane table for one arm, driven by the ground-truth image list.

    Inputs: preds {image_id: pred dict or None}, gts {image_id: gt dict},
    tags {image_id: difficulty tag} (optional).
    Output: DataFrame, one row per gt image (sorted by image_id), columns image_id,
    pred_present, tag, plus lane_image_summary fields.
    Why gt-driven: an image the pipeline crashed on (absent from preds) still gets a row,
    with an all-nan prediction, so it counts as invalid instead of disappearing.
    """
    rows = []
    for image_id in sorted(gts):
        pred = preds.get(image_id)
        r = {'image_id': image_id, 'pred_present': image_id in preds}
        if tags is not None:
            r['tag'] = tags.get(image_id)
        r.update(lane_image_summary(pred, gts[image_id], penalty_px, img_w))
        rows.append(r)
    return pd.DataFrame(rows)


def lane_summary(table: pd.DataFrame) -> dict:
    """Dataset-level lane numbers for one arm from lane_eval_table output.

    Output: n_images, n_no_gt, n_with_gt, n_valid, n_partial (some rows predicted but
    not valid), n_no_pred (no row predicted), valid_fraction, mae_valid (mean of
    per-image mae over valid images), median_mae_valid, mae_penalized (all images
    with gt), plus row-level counts.
    """
    t = table[table['has_gt'].astype(bool)]
    valid = t['valid'].astype(bool)
    n_with_gt = len(t)
    return {
        'n_images': int(len(table)),
        'n_no_gt': int(len(table) - n_with_gt),
        'n_with_gt': int(n_with_gt),
        'n_valid': int(valid.sum()),
        'n_partial': int(((~valid) & (t['n_err_rows'] > 0)).sum()),
        'n_no_pred': int((t['n_err_rows'] == 0).sum()),
        'valid_fraction': float(valid.mean()) if n_with_gt else np.nan,
        'mae_valid': float(t.loc[valid, 'mae'].mean()) if valid.any() else np.nan,
        'median_mae_valid': float(t.loc[valid, 'mae'].median()) if valid.any() else np.nan,
        'mae_penalized': float(t['mae_penalized'].mean()) if n_with_gt else np.nan,
        'n_gt_rows': int(t['n_gt_rows'].sum()),
        'n_missing_rows': int(t['n_missing_rows'].sum()),
    }


def lane_paired_comparison(table_a: pd.DataFrame, table_b: pd.DataFrame,
                           n_resamples: int = 10000, seed: int = 0,
                           confidence: float = 0.95) -> dict:
    """E1 paired comparison of two arms (B minus A, e.g. B = CNN-filtered).

    Inputs: two lane_eval_table outputs over the SAME image_ids (both are gt-driven, so
    this holds when they come from the same gts). A mismatch is a runner bug and raises.
    Output: {'counts': 2x2 valid table and exclusions,
             'mae_diff': CI over images valid in both arms,
             'valid_diff': CI of per-image valid_B - valid_A over all images with gt,
             'mae_penalized_diff': CI over all images with gt}.
    Negative mae diffs mean B is better; positive valid_diff means B is valid more often.
    """
    ids_a, ids_b = set(table_a['image_id']), set(table_b['image_id'])
    if ids_a != ids_b:
        raise ValueError(f'arms differ in image_ids: {len(ids_a - ids_b)} only in A, '
                         f'{len(ids_b - ids_a)} only in B')
    m = table_a.merge(table_b, on='image_id', suffixes=('_a', '_b'))
    has_gt = m['has_gt_a'].astype(bool)
    g = m[has_gt]
    va, vb = g['valid_a'].astype(bool), g['valid_b'].astype(bool)
    both = va & vb
    kw = dict(n_resamples=n_resamples, seed=seed, confidence=confidence)
    counts = {
        'n_images': int(len(m)),
        'n_no_gt': int((~has_gt).sum()),
        'n_with_gt': int(len(g)),
        'n_both_valid': int(both.sum()),
        'n_only_a_valid': int((va & ~vb).sum()),
        'n_only_b_valid': int((~va & vb).sum()),
        'n_neither_valid': int((~va & ~vb).sum()),
    }
    mae_d = (g.loc[both, 'mae_b'] - g.loc[both, 'mae_a']).to_numpy()
    valid_d = (vb.astype(int) - va.astype(int)).to_numpy()
    pen_d = (g['mae_penalized_b'] - g['mae_penalized_a']).to_numpy()
    return {
        'counts': counts,
        'mae_a_on_both': float(g.loc[both, 'mae_a'].mean()) if both.any() else np.nan,
        'mae_b_on_both': float(g.loc[both, 'mae_b'].mean()) if both.any() else np.nan,
        'mae_diff': paired_bootstrap_ci(mae_d, **kw),
        'valid_fraction_a': float(va.mean()) if len(g) else np.nan,
        'valid_fraction_b': float(vb.mean()) if len(g) else np.nan,
        'valid_diff': paired_bootstrap_ci(valid_d, **kw),
        'mae_penalized_diff': paired_bootstrap_ci(pen_d, **kw),
    }


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------

def paired_bootstrap_ci(diffs, n_resamples: int = 10000, seed: int = 0,
                        confidence: float = 0.95, statistic=np.mean) -> dict:
    """Bootstrap CI of statistic(diffs) for already-paired per-unit differences.

    Inputs: diffs (n,) array of B - A per image or trial; statistic must accept axis
    (np.mean, np.median) so scipy can vectorize.
    Output: {'mean' (the point estimate, kept under this key for the contract),
    'statistic', 'low', 'high', 'se', 'n', 'n_nonfinite', 'method', 'confidence'}.

    Non-finite diffs are excluded and counted in n_nonfinite (callers should already
    have handled failures; this makes any leftover visible instead of poisoning the CI).
    method says what produced the bounds:
      'none'      n == 0: everything nan.
      'point_only' n == 1: point estimate, nan bounds (no spread to resample).
      'constant'  all values identical: the bootstrap distribution is a single point,
                  so low == high == value. BCa is undefined here (zero jackknife variance).
      'BCa'       the normal case.
      'percentile' BCa warned or returned nan (small or very discrete samples): the
                  percentile interval is recomputed from the same seed.
    """
    d = np.asarray(diffs, dtype=float).ravel()
    finite = np.isfinite(d)
    n_nonfinite = int((~finite).sum())
    d = d[finite]
    n = int(d.size)
    out = {'n': n, 'n_nonfinite': n_nonfinite, 'confidence': confidence,
           'n_resamples': n_resamples, 'seed': seed, 'se': np.nan,
           'low': np.nan, 'high': np.nan}
    if n == 0:
        point, method = np.nan, 'none'
    else:
        point = float(statistic(d))
        if n == 1:
            method = 'point_only'
        elif np.all(d == d[0]):
            method = 'constant'
            out.update(low=float(d[0]), high=float(d[0]), se=0.0)
        else:
            method = None
            for m in ('BCa', 'percentile'):
                # Same seed for both so the fallback is reproducible and comparable.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    res = stats.bootstrap((d,), statistic, n_resamples=n_resamples,
                                          confidence_level=confidence, method=m,
                                          rng=np.random.default_rng(seed))
                lo, hi = res.confidence_interval
                ok = np.isfinite(lo) and np.isfinite(hi)
                if m == 'percentile' or (ok and not caught):
                    method = m
                    out.update(low=float(lo), high=float(hi),
                               se=float(res.standard_error))
                    break
    out.update({'mean': point, 'statistic': point, 'method': method})
    return out


# --------------------------------------------------------------------------------------
# Candidate masks (pixel precision / recall, E1 attribution)
# --------------------------------------------------------------------------------------

def _dist_to(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (px) from every pixel to the nearest nonzero pixel of mask.

    distanceTransform measures distance to the nearest ZERO pixel, so we pass the
    inverted mask. Thresholding this at tol equals dilating with a disk of radius tol.
    An empty mask gives +inf everywhere (nothing is within any tolerance).
    """
    if not np.any(mask):
        return np.full(mask.shape[:2], np.inf, dtype=np.float32)
    inv = np.where(mask > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def tophat_marking_mask(gray: np.ndarray, kernel_px: int = 15, thresh: float = 20) -> np.ndarray:
    """Bright thin structures (paint) via white top-hat, uint8 0/255.

    kernel_px should exceed the marking width in the frame used (constant in the top
    view, which is why the top view is the natural frame for marking_only scoring).
    """
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_px, kernel_px))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    return np.where(th > thresh, 255, 0).astype(np.uint8)


def candidate_pr(pred_mask: np.ndarray, label_mask: np.ndarray, tol_px: float = 5.0,
                 marking_mask: np.ndarray | None = None) -> dict:
    """Pixel precision and recall of a lane candidate mask against the label line.

    Inputs: pred_mask, label_mask uint8 0/255 in the same frame (image or top view);
    tol_px tolerance; optional marking_mask (e.g. tophat_marking_mask) for marking_only.
    Precision = share of pred pixels within tol_px of a label pixel.
    Recall = share of label pixels within tol_px of a pred pixel.

    Caveat: the label is rasterized TuSimple polylines, which run straight through dash
    gaps, so a perfect marking detector still misses the gap pixels and plain recall is
    pessimistic (precision is unaffected). With marking_mask, recall is computed only
    over label pixels that are also bright paint (label AND marking), which removes the
    dash gaps; precision still uses the full label line. Both versions are returned
    when marking_mask is given.
    Output: precision, recall (nan if undefined), f1, counts, tol_px.
    """
    pred = pred_mask > 0
    label = label_mask > 0
    n_pred, n_label = int(pred.sum()), int(label.sum())
    tp_pred = int((pred & (_dist_to(label_mask) <= tol_px)).sum())
    near_pred = _dist_to(pred_mask) <= tol_px
    tp_label = int((label & near_pred).sum())
    p = tp_pred / n_pred if n_pred else np.nan
    r = tp_label / n_label if n_label else np.nan
    out = {'precision': p, 'recall': r, 'f1': _f1(p, r), 'n_pred': n_pred,
           'n_label': n_label, 'n_pred_near_label': tp_pred,
           'n_label_near_pred': tp_label, 'tol_px': tol_px}
    if marking_mask is not None:
        lab_m = label & (marking_mask > 0)
        n_lm = int(lab_m.sum())
        tp_lm = int((lab_m & near_pred).sum())
        r_m = tp_lm / n_lm if n_lm else np.nan
        out.update({'recall_marking': r_m, 'f1_marking': _f1(p, r_m),
                    'n_label_marking': n_lm, 'n_label_marking_near_pred': tp_lm})
    return out


def _f1(p, r):
    """Harmonic mean, nan if either is nan, 0 if both are 0."""
    if not (np.isfinite(p) and np.isfinite(r)):
        return np.nan
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def removed_candidate_shares(classical_mask: np.ndarray, filtered_mask: np.ndarray,
                             label_mask: np.ndarray, tol_px: float = 5.0) -> dict:
    """E1 attribution: which candidates did the patch filter remove?

    Inputs: classical (before filter), filtered (after) and label masks, uint8 0/255, all
    in the SAME frame. The filter runs in the top view, so pass top_mask,
    top_mask_filtered and the label warped to the top view with nearest interpolation.
    A classical pixel is a true candidate if within tol_px of the label line, else false.
    Output: share_false_removed (of false candidates, how many were removed: higher is
    better), share_true_removed (of true candidates: lower is better), all counts, and
    n_added (pixels in filtered but not classical; should be 0, reported as a check).
    For per-tag shares, sum the counts per tag and divide (pooled), so large masks do not
    get the same weight as nearly empty ones by accident.
    """
    cls = classical_mask > 0
    filt = filtered_mask > 0
    near = _dist_to(label_mask) <= tol_px
    true_c, false_c = cls & near, cls & ~near
    removed = cls & ~filt
    n_true, n_false = int(true_c.sum()), int(false_c.sum())
    n_true_rm, n_false_rm = int((removed & true_c).sum()), int((removed & false_c).sum())
    return {
        'n_true_cand': n_true, 'n_false_cand': n_false,
        'n_true_removed': n_true_rm, 'n_false_removed': n_false_rm,
        'share_false_removed': n_false_rm / n_false if n_false else np.nan,
        'share_true_removed': n_true_rm / n_true if n_true else np.nan,
        'n_added': int((filt & ~cls).sum()), 'tol_px': tol_px,
    }


# --------------------------------------------------------------------------------------
# Classification (E2, E3, patch CNN)
# --------------------------------------------------------------------------------------

def classification_metrics(y_true, y_pred, classes) -> dict:
    """Accuracy, macro-F1, per-class P/R/F and a fixed-shape confusion matrix.

    Inputs: integer label arrays, classes list in index order (CLASSES).
    labels=range(len(classes)) everywhere so a class absent from y_pred (or y_true)
    still gets a row/column and a 0 F1, instead of silently shrinking the macro mean.
    Output: accuracy, macro_f1, per_class {name: {precision, recall, f1, support}},
    confusion (list of lists, rows = true, cols = pred), n.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(classes)))
    p, r, f, s = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = skm.confusion_matrix(y_true, y_pred, labels=labels)
    return {
        'n': int(len(y_true)),
        'accuracy': float(skm.accuracy_score(y_true, y_pred)),
        'macro_f1': float(skm.f1_score(y_true, y_pred, labels=labels, average='macro',
                                       zero_division=0)),
        'per_class': {c: {'precision': float(p[i]), 'recall': float(r[i]),
                          'f1': float(f[i]), 'support': int(s[i])}
                      for i, c in enumerate(classes)},
        'confusion': cm.tolist(),
        'classes': list(classes),
    }


def save_confusion(cm, classes, path: str, title: str | None = None) -> list[str]:
    """Save the confusion matrix as raw counts (path) and row-normalized (<stem>_rownorm).

    Row normalization divides by the true-class count, so the diagonal is per-class
    recall; an empty true class gives a zero row rather than nan.
    Returns the two written paths.
    """
    import matplotlib
    matplotlib.use('Agg')  # headless, also fine on a lab machine without a display
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    stem, ext = os.path.splitext(path)
    out_paths = [path, f'{stem}_rownorm{ext or ".png"}']
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for mat, p, fmt, sub in ((cm.astype(int), out_paths[0], 'd', 'counts'),
                             (norm, out_paths[1], '.2f', 'row-normalized')):
        fig, ax = plt.subplots(figsize=(5, 4.5))
        skm.ConfusionMatrixDisplay(mat, display_labels=list(classes)).plot(
            ax=ax, values_format=fmt, cmap='Blues', colorbar=False)
        ax.set_title(f'{title} ({sub})' if title else sub)
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
    return out_paths


def binary_patch_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    """Lane-class precision, recall, F1 for the patch CNN at a threshold.

    Inputs: y_true (N,) {0,1}, scores (N,) P(lane). Pred = score > threshold, the same
    rule patch_filter uses, so the reported numbers describe the deployed decision.
    Output: precision, recall, f1, tp/fp/fn/tn, n, threshold, average_precision
    (threshold-free, nan if only one class present).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores > threshold).astype(int)
    p, r, f, _ = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=[1], zero_division=0)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ap = (float(skm.average_precision_score(y_true, scores))
          if len(np.unique(y_true)) == 2 else np.nan)
    return {'precision': float(p[0]), 'recall': float(r[0]), 'f1': float(f[0]),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
            'n': int(len(y_true)), 'threshold': threshold, 'average_precision': ap}


# --------------------------------------------------------------------------------------
# Tables over tags and seeds
# --------------------------------------------------------------------------------------

def tag_order(tags) -> list:
    """Deterministic tag order: easy, shadow, night, faded, occluded, then others sorted."""
    present = {t for t in tags}
    known = [t for t in TAG_ORDER if t in present]
    return known + sorted(present - set(TAG_ORDER), key=str)


def per_tag_table(df: pd.DataFrame, tag_col: str, metric_cols: list[str],
                  agg='mean', count_nonnull: bool = False) -> pd.DataFrame:
    """Overall row plus one row per tag, each with n (rows in the group).

    Inputs: per-image (or per-sample) DataFrame; agg is any pandas agg (str, callable,
    or dict col -> agg); use agg='sum' on count columns and divide for pooled shares.
    Missing tags become 'untagged' so the per-tag n always add up to the overall n.
    count_nonnull adds n_<col> = number of non-null values used per metric (useful for
    mae, which is nan on invalid images).
    Output: DataFrame with columns tag, n, metric_cols (and n_<col>), overall first.
    """
    d = df.copy()
    d[tag_col] = d[tag_col].where(d[tag_col].notna(), 'untagged')
    aggs = agg if isinstance(agg, dict) else {c: agg for c in metric_cols}

    def row(sub, name):
        r = {'tag': name, 'n': int(len(sub))}
        for c in metric_cols:
            r[c] = sub[c].agg(aggs[c]) if len(sub) else np.nan
            if count_nonnull:
                r[f'n_{c}'] = int(sub[c].notna().sum())
        return r

    rows = [row(d, 'overall')]
    for t in tag_order(d[tag_col].unique()):
        rows.append(row(d[d[tag_col] == t], t))
    return pd.DataFrame(rows)


def seed_summary(values) -> dict:
    """Mean, sample std (ddof=1) and n over seeds; std is nan for a single seed."""
    v = np.asarray(values, dtype=float)
    n = int(v.size)
    return {'mean': float(v.mean()) if n else np.nan,
            'std': float(v.std(ddof=1)) if n > 1 else np.nan,
            'n': n, 'values': v.tolist()}


# --------------------------------------------------------------------------------------
# Signs (E4)
# --------------------------------------------------------------------------------------

def _sign_success(df: pd.DataFrame, success_px: float | None) -> pd.Series:
    """matched status, finite corner error, and (optionally) error below success_px."""
    ok = (df['status'] == 'matched') & np.isfinite(df['corner_err'].astype(float))
    if success_px is not None:
        ok &= df['corner_err'].astype(float) <= success_px
    return ok


def sign_summary(df: pd.DataFrame, success_px: float | None = None,
                 by=('model', 'strength')) -> pd.DataFrame:
    """Success rate and corner-error summary per model x strength from signs.run_e4.

    Inputs: DataFrame with ref_id, strength, trial, model, status, n_matches, inliers,
    corner_err (inf when no H), time_ms. success_px optionally requires a matched
    trial to also be within that corner error (a "matched" with a 200 px error is not a
    localization success).
    Output columns: n_trials, n_matched, matched_rate, n_success, success_rate, n_err
    (finite errors), err_median, err_mean, err_p90 (over finite errors only),
    err_median_all (median with failures as inf: finite only if failures < 50%, an
    honest single number), inliers_median, time_ms_median.
    """
    d = df.copy()
    d['corner_err'] = d['corner_err'].astype(float)
    d['_matched'] = d['status'] == 'matched'
    d['_success'] = _sign_success(d, success_px)
    rows = []
    for key, g in d.groupby(list(by), sort=True):
        e = g['corner_err'].to_numpy()
        fin = e[np.isfinite(e)]
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        r.update({
            'n_trials': len(g), 'n_matched': int(g['_matched'].sum()),
            'matched_rate': float(g['_matched'].mean()),
            'n_success': int(g['_success'].sum()),
            'success_rate': float(g['_success'].mean()),
            'n_err': int(fin.size),
            'err_median': float(np.median(fin)) if fin.size else np.nan,
            'err_mean': float(fin.mean()) if fin.size else np.nan,
            'err_p90': float(np.percentile(fin, 90)) if fin.size else np.nan,
            'err_median_all': float(np.median(np.where(np.isnan(e), np.inf, e))),
            'inliers_median': float(g['inliers'].median()) if 'inliers' in g else np.nan,
            'time_ms_median': float(g['time_ms'].median()) if 'time_ms' in g else np.nan,
        })
        rows.append(r)
    return pd.DataFrame(rows)


def sign_paired_comparison(df: pd.DataFrame, model_a: str = 'affine',
                           model_b: str = 'homography', statistic=np.median,
                           success_px: float | None = None, n_resamples: int = 10000,
                           seed: int = 0, confidence: float = 0.95) -> dict:
    """Paired affine vs homography comparison on the same synthetic trials (B - A).

    Trials are paired on (ref_id, strength, trial): same reference, same warp.
    Corner-error CI uses only trials where both models produced a finite error; trials
    where either failed are excluded from that CI but counted (only_a_fail, only_b_fail,
    both_fail) and enter the success-rate difference, a bootstrap over per-trial
    success_B - success_A. Done per strength and for 'all'.
    Output: {strength: {'counts', 'err_diff', 'success_diff'}}.
    """
    keys = ['ref_id', 'strength', 'trial']
    d = df.copy()
    d['corner_err'] = d['corner_err'].astype(float)
    d['_success'] = _sign_success(d, success_px)
    cols = keys + ['corner_err', '_success']
    m = d.loc[d['model'] == model_a, cols].merge(
        d.loc[d['model'] == model_b, cols], on=keys, how='outer',
        suffixes=('_a', '_b'), validate='one_to_one')
    # A trial run for only one model is an unpaired leftover; count it, do not pair it.
    unpaired = m['_success_a'].isna() | m['_success_b'].isna()
    m_paired = m[~unpaired]
    kw = dict(n_resamples=n_resamples, seed=seed, confidence=confidence)
    out = {}
    groups = [('all', m_paired)] + [(s, g) for s, g in m_paired.groupby('strength', sort=True)]
    for name, g in groups:
        fa = np.isfinite(g['corner_err_a'].to_numpy())
        fb = np.isfinite(g['corner_err_b'].to_numpy())
        both = fa & fb
        diff = (g['corner_err_b'] - g['corner_err_a']).to_numpy()[both]
        sd = g['_success_b'].astype(int).to_numpy() - g['_success_a'].astype(int).to_numpy()
        out[name] = {
            'counts': {'n_pairs': int(len(g)), 'n_both_finite': int(both.sum()),
                       'only_a_fail': int((~fa & fb).sum()),
                       'only_b_fail': int((fa & ~fb).sum()),
                       'both_fail': int((~fa & ~fb).sum()),
                       'n_unpaired_total': int(unpaired.sum())},
            'err_diff': paired_bootstrap_ci(diff, statistic=statistic, **kw),
            'success_diff': paired_bootstrap_ci(sd, **kw),
        }
    return out


# --------------------------------------------------------------------------------------
# Runtime and hardware
# --------------------------------------------------------------------------------------

def runtime_summary(timings: list[dict]) -> pd.DataFrame:
    """Per-stage runtime from per-image timings_ms dicts.

    A stage absent from an image (e.g. patch filter off) is nan there, not 0, so its n
    shows how many images actually ran it. 'total' is the per-image sum of stages unless
    the dicts already carry a 'total' key (then that measured value is used, since it
    also includes overhead between stages).
    Output: DataFrame stage, n, mean_ms, median_ms, p90_ms; stages in first-seen order.
    """
    t = pd.DataFrame(list(timings), dtype=float)
    if t.empty:
        return pd.DataFrame(columns=['stage', 'n', 'mean_ms', 'median_ms', 'p90_ms'])
    if 'total' not in t.columns:
        t['total'] = t.sum(axis=1, min_count=1)
    rows = []
    for c in [c for c in t.columns if c != 'total'] + ['total']:
        v = t[c].dropna()
        rows.append({'stage': c, 'n': int(len(v)), 'mean_ms': float(v.mean()),
                     'median_ms': float(v.median()),
                     'p90_ms': float(np.percentile(v, 90)) if len(v) else np.nan})
    return pd.DataFrame(rows)


def hardware_string() -> str:
    """Platform, CPU and torch device (if torch is importable) for the report."""
    parts = [platform.platform(), platform.processor() or platform.machine(),
             f'python {platform.python_version()}']
    try:
        import torch
        dev = ('mps' if torch.backends.mps.is_available() else
               'cuda' if torch.cuda.is_available() else 'cpu')
        parts.append(f'torch {torch.__version__} device {dev}')
    except Exception:  # torch missing or broken: the string is still useful without it
        parts.append('torch not available')
    return ' | '.join(parts)


# --------------------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------------------

def _fmt_cell(v, floatfmt):
    """Format one markdown cell: floats with floatfmt, nan/inf spelled out, pipes escaped."""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return 'nan'
        if np.isinf(v):
            return 'inf' if v > 0 else '-inf'
        return format(float(v), floatfmt)
    return str(v).replace('|', '\\|')


def write_markdown_table(df: pd.DataFrame, path: str | None = None,
                         floatfmt: str = '.3f') -> str:
    """Render df as a GitHub markdown table (no tabulate dependency) and optionally write it.

    Returns the markdown text.
    """
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for rec in df.itertuples(index=False):
        lines.append('| ' + ' | '.join(_fmt_cell(v, floatfmt) for v in rec) + ' |')
    text = '\n'.join(lines) + '\n'
    if path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            f.write(text)
    return text


def to_jsonable(obj):
    """Recursively convert numpy / pandas values to plain JSON types.

    nan becomes None (JSON has no NaN); +-inf becomes the string 'inf' / '-inf' so a
    failed corner error stays distinguishable from a missing value.
    """
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient='records'))
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return 'inf' if f > 0 else '-inf'
        return f
    return obj


def dump_json(obj, path: str) -> None:
    """Write obj as indented JSON after to_jsonable (strict JSON, no NaN tokens)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(to_jsonable(obj), f, indent=2, allow_nan=False)
