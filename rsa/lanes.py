"""Lane detection: classical candidates, road rectification, RANSAC fit, CNN patch seam.

Coordinate frames used in this file:
- IMAGE: original camera pixels, (x, y), origin top-left, e.g. 1280x720 for TuSimple.
- TOP: bird's-eye view produced by H_road, size topview_wh = (w, h). Its scale is
  ARBITRARY: the dst rectangle in the camera yaml is chosen, not measured, so one
  top-view pixel is not a known number of centimetres. Only straightness and
  parallelism of lanes are meaningful there, not absolute distances.

Lane model (TOP frame, lane.fit.model): 'line' x = a * y + b (default), or 'quadratic'
x = a * y**2 + b * y + c for curves. A lane is a tuple of coefficients, highest power first
((a, b) or (a, b, c), np.polyval order). x is written as a function of y because
lanes are near-vertical in the top view; y = f(x) would need near-infinite slopes.
sequence_step adds temporal smoothing over a clip (see the block comment above track_rows).
Failure is a value: functions return None / nan / a status string instead of raising
on bad images.
"""
import time

import cv2
import numpy as np
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures

SIDES = ('left', 'right')


# ---------------------------------------------------------------- camera / geometry

def load_camera(path):
    """Read a camera yaml.

    Input: path to yaml with src (4x2 IMAGE px, order TL, TR, BR, BL), dst (4x2 TOP px),
    topview_wh [w, h]. Output: dict with src, dst as float32 (4, 2) arrays (the dtype
    cv2.getPerspectiveTransform requires), topview_wh as a tuple of ints, plus any other keys.
    """
    with open(path) as f:
        cam = yaml.safe_load(f)
    cam['src'] = np.asarray(cam['src'], dtype=np.float32).reshape(4, 2)
    cam['dst'] = np.asarray(cam['dst'], dtype=np.float32).reshape(4, 2)
    cam['topview_wh'] = tuple(int(v) for v in cam['topview_wh'])
    return cam


def road_homography(cam):
    """Road-plane homographies from the 4 point pairs of the camera dict.

    Output: (H_road, H_inv), 3x3 float64. H_road maps IMAGE -> TOP, H_inv maps TOP -> IMAGE.
    Exactly 4 pairs, so getPerspectiveTransform solves the system directly (no RANSAC needed).
    The top-view scale is arbitrary (dst is a chosen rectangle, not a measurement).
    """
    src = np.asarray(cam['src'], dtype=np.float32)
    dst = np.asarray(cam['dst'], dtype=np.float32)
    H_road = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    H_inv = np.linalg.inv(H_road)
    return H_road, H_inv


def roi_mask(shape_hw, cam):
    """Trapezoid ROI given by the 4 src points. Output: uint8 0/255 mask in IMAGE frame.

    Why: everything outside the trapezoid is not mapped into the top view anyway, and
    it removes sky, hood and roadside clutter before the candidate AND/OR logic.
    """
    h, w = shape_hw[:2]
    mask = np.zeros((h, w), np.uint8)
    pts = np.round(np.asarray(cam['src'], np.float64)).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


# ---------------------------------------------------------------- candidates (IMAGE frame)

def preprocess(img, cfg):
    """Smooth the BGR image and build gray / HSV views.

    Input: BGR uint8 (H, W, 3), full config. Output: {'smooth': BGR uint8, 'gray': uint8,
    'hsv': uint8 HSV (OpenCV H in 0..179)}, all IMAGE frame.
    cfg lane.filter: 'gaussian' (fast, blurs edges a bit) or 'bilateral' (keeps marking
    edges sharp while smoothing asphalt texture, but is roughly 10x slower).
    """
    lc = cfg['lane']
    if lc['filter'] == 'bilateral':
        b = lc['bilateral']
        smooth = cv2.bilateralFilter(img, b['d'], b['sigma_color'], b['sigma_space'])
    else:
        k = int(lc.get('gaussian_ksize', 5))
        smooth = cv2.GaussianBlur(img, (k, k), 0)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    return {'smooth': smooth, 'gray': gray, 'hsv': hsv}


def color_mask(pre, cfg):
    """Bright-marking color mask, uint8 0/255, IMAGE frame.

    gray mode: plain brightness threshold. hsv mode: white = low saturation and high
    value; yellow = hue 15..35 on OpenCV's 0..179 scale with high saturation. HSV is
    used because yellow paint is not much brighter than asphalt in gray.
    """
    lc = cfg['lane']
    if lc['color'] == 'gray':
        return np.where(pre['gray'] > lc['gray_thresh'], 255, 0).astype(np.uint8)
    hw, hy = lc['hsv_white'], lc['hsv_yellow']
    white = cv2.inRange(pre['hsv'], (0, 0, hw['v_min']), (179, hw['s_max'], 255))
    yellow = cv2.inRange(pre['hsv'], (hy['h_min'], hy['s_min'], hy['v_min']), (hy['h_max'], 255, 255))
    return cv2.bitwise_or(white, yellow)


def candidates(img, cam, cfg):
    """Binary lane-candidate mask in IMAGE frame (uint8 0/255), ROI applied.

    candidates = (color OR top-hat) AND dilate(edge).
    - color catches well-lit paint; top-hat (image minus its opening) catches thin
      structures brighter than their surroundings, so paint inside a shadow survives
      even when it fails the absolute color threshold.
    - The edge term (Sobel-x magnitude or Canny) rejects large bright flat regions
      (sky, bright concrete, glare) that pass color but have no marking-shaped edge.
      Sobel-x is used because markings are near-vertical in the image, so their
      edges are strong in x; horizontal shadow borders respond mostly in y.
    - The edge map is dilated so the interior of a marking (no gradient there) is not
      wiped out by the AND. Caveat: at the default edge_dilate=15 on 1280x720 the edge
      term is nearly a no-op within ~7 px of any vertical edge (it mainly removes large
      flat bright areas); the value is a default to be tuned on validation.
    """
    if img is None or img.ndim != 3 or img.size == 0:
        return np.zeros(img.shape[:2] if img is not None and img.ndim >= 2 else (0, 0), np.uint8)
    lc = cfg['lane']
    pre = preprocess(img, cfg)
    gray = pre['gray']

    bright = color_mask(pre, cfg)
    k = int(lc['tophat']['ksize'])
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bright = cv2.bitwise_or(bright, np.where(tophat > lc['tophat']['thresh'], 255, 0).astype(np.uint8))

    if lc['edge'] == 'canny':
        edge = cv2.Canny(gray, lc['canny']['low'], lc['canny']['high'])
    else:
        # float output so negative gradients (dark->bright vs bright->dark) are not clipped
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=int(lc['sobel']['ksize']))
        edge = np.where(np.abs(gx) > lc['sobel']['thresh'], 255, 0).astype(np.uint8)
    d = int(lc.get('edge_dilate', 0))
    if d > 1:
        edge = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_RECT, (d, d)))

    mask = cv2.bitwise_and(bright, edge)
    return cv2.bitwise_and(mask, roi_mask(img.shape, cam))


# ---------------------------------------------------------------- rectification

def to_topview(img, mask, H_road, topview_wh):
    """Warp image and mask from IMAGE to TOP frame with H_road.

    Output: (top_img BGR uint8 (h, w, 3), top_mask uint8 0/255 (h, w)).
    The image uses linear interpolation (smooth patches for the CNN and the saved view);
    the mask uses nearest neighbour so it stays strictly binary (linear would create
    in-between values that a later threshold would have to guess about).
    The top-view scale is arbitrary (see module docstring).
    """
    w, h = int(topview_wh[0]), int(topview_wh[1])
    top_img = cv2.warpPerspective(img, H_road, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    top_mask = cv2.warpPerspective(mask, H_road, (w, h), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return top_img, top_mask


# ---------------------------------------------------------------- CNN seam (TOP frame)

def patch_scores(top_img, top_mask, score_patches, cfg):
    """Per-pixel CNN score map for the candidate mask. TOP frame. Shared by the hard and soft modes.

    Inputs as patch_filter. Output: (score_map float32 (h, w), info dict). score_map holds, per
    pixel, the MAX score over the scored cells covering it, and -inf where no scored cell covers
    it (sparse area or image border). info has cells_total, cells_scored, pixels_before and
    'scores' (the (N,) cell scores, for counting accepted cells).

    - Cells of size x size with the given stride come from sliding_window_view (views,
      no copies). Only cells with >= min_candidates candidate pixels are scored, all in
      ONE batched call (one forward pass per image instead of hundreds).
    """
    pc = cfg['lane']['patch']
    size, stride, k_min = int(pc['size']), int(pc['stride']), int(pc['min_candidates'])
    binary = top_mask > 0
    h, w = binary.shape
    score_map = np.full((h, w), -np.inf, np.float32)
    info = {'cells_total': 0, 'cells_scored': 0, 'pixels_before': int(binary.sum()),
            'scores': np.zeros(0, np.float32)}
    if h < size or w < size:
        return score_map, info

    # (gy, gx, size, size) grid of mask cells; counting via a view is cheap.
    mcells = sliding_window_view(binary, (size, size))[::stride, ::stride]
    counts = mcells.sum(axis=(2, 3))
    gy, gx = np.nonzero(counts >= k_min)
    info['cells_total'] = int(counts.size)
    info['cells_scored'] = int(len(gy))
    if len(gy):
        # (gy, gx, 1, size, size, 3) -> pick scored cells -> contiguous (N, size, size, 3) batch
        icells = sliding_window_view(top_img, (size, size, 3))[::stride, ::stride, 0]
        batch = np.ascontiguousarray(icells[gy, gx]).astype(np.uint8, copy=False)
        scores = np.asarray(score_patches(batch), dtype=np.float32).reshape(-1)
        if scores.shape[0] != len(gy):
            raise ValueError(f'score_patches returned {scores.shape[0]} scores for {len(gy)} patches')
        info['scores'] = scores
        # Loop over scored cells only (a few hundred at most, 1634 cells total for 640x720):
        # each step is one in-place np.maximum on a 32x32 slice, well under a millisecond
        # overall, and much easier to explain than a stride-specific vectorised trick.
        # np.maximum.at is not needed because one slice never repeats an index.
        for y0, x0, s in zip(gy * stride, gx * stride, scores):
            view = score_map[y0:y0 + size, x0:x0 + size]
            np.maximum(view, s, out=view)
    return score_map, info


def patch_filter(top_img, top_mask, score_patches, cfg):
    """HARD mode: keep candidate pixels that a patch scorer (e.g. the lane CNN) accepts. TOP frame.

    Inputs: top_img BGR uint8 (h, w, 3), top_mask uint8 0/255 (h, w), score_patches any
    callable (N, 32, 32, 3) uint8 -> (N,) probabilities, full config (lane.patch: size,
    stride, min_candidates, threshold, keep_unscored).
    Output: (filtered top mask uint8 0/255, info dict).

    Rules:
    - Score map from patch_scores (max over the scored cells covering a pixel).
    - A candidate pixel covered by at least one scored cell survives iff the max score
      over the scored cells covering it is > threshold.
    - A candidate pixel covered by NO scored cell (sparse area, or image border not
      covered by the grid) has no CNN opinion. With keep_unscored true (default) it is
      kept. Why: the E1 CNN arm must differ from the classical arm in exactly one box.
      Dropping unscored pixels would add a hidden density filter, so even the
      all-ones scorer would change the mask. With keep_unscored true the identity
      patch_filter(.., lambda p: np.ones(len(p)), ..) == top_mask holds exactly
      (tested). Sparse leftovers carry few pixels, so they barely move the histogram
      or RANSAC. Set keep_unscored false to study the dropping variant.
    """
    pc = cfg['lane']['patch']
    thr = float(pc['threshold'])
    keep_unscored = bool(pc.get('keep_unscored', True))
    binary = top_mask > 0
    score_map, info = patch_scores(top_img, top_mask, score_patches, cfg)
    scores = info.pop('scores')
    info['cells_accepted'] = int((scores > thr).sum())
    covered = np.isfinite(score_map)
    keep = binary & ((score_map > thr) | (~covered if keep_unscored else False))
    out = np.where(keep, 255, 0).astype(np.uint8)

    info['pixels_after'] = int(keep.sum())
    info['pixels_unscored'] = int((binary & ~covered).sum())
    info['n_cells_scored'] = info['cells_scored']                      # contract alias
    info['n_removed_pixels'] = info['pixels_before'] - info['pixels_after']  # contract alias
    info['score_map'] = score_map
    return out, info


def weights_from_scores(score_map, top_mask, cfg):
    """Soft weights from a patch_scores map (see soft_weights). float32 (h, w), 0 off the candidates."""
    sc = cfg['lane']['soft']
    covered = np.isfinite(score_map)
    p = np.clip(np.where(covered, score_map, 0.0), 0.0, 1.0)
    w = np.where(covered, p ** float(sc['gamma']), float(sc['unscored_weight']))
    return np.where(top_mask > 0, w, 0.0).astype(np.float32)


def soft_weights(top_img, top_mask, score_patches, cfg):
    """SOFT mode: per-pixel evidence weights in [0, 1] instead of a keep/drop decision. TOP frame.

    Same score map as the hard mode (patch_scores). Weight of a candidate pixel:
      covered by a scored cell: w = P(lane) ** gamma   (lane.soft.gamma; 2 sharpens: 0.9 -> 0.81, 0.5 -> 0.25)
      covered by no scored cell: w = lane.soft.unscored_weight (no CNN opinion; 0.5 = the
        uninformative midpoint, so sparse leftovers count half instead of being dropped or trusted)
    Non-candidate pixels have weight 0. fit() uses the weights for the column histogram and for
    RANSAC; pixels with w < lane.soft.min_weight are left out of RANSAC (see fit).
    Output: (weights float32 (h, w), info dict with cells_*, pixels_*, weight_mass).
    """
    score_map, info = patch_scores(top_img, top_mask, score_patches, cfg)
    info.pop('scores')
    w = weights_from_scores(score_map, top_mask, cfg)
    binary, covered, sc = top_mask > 0, np.isfinite(score_map), cfg['lane']['soft']
    info['pixels_unscored'] = int((binary & ~covered).sum())
    info['pixels_below_min_weight'] = int((binary & (w < float(sc['min_weight']))).sum())
    info['weight_mass'] = float(w.sum())
    info['n_cells_scored'] = info['cells_scored']
    info['score_map'] = score_map
    return w, info


# ---------------------------------------------------------------- fitting (TOP frame)

def ransac_line(ys, xs, residual_threshold, max_trials, seed=0, sample_weight=None):
    """Robust fit of x = a * y + b. TOP frame.

    Inputs: ys, xs 1-D arrays of point coordinates, optional per-point sample_weight.
    Output: ((a, b), inlier bool mask) or (None, None) when RANSAC finds no consensus (sklearn
    raises ValueError then; we turn that into a value). y is the feature and x the target
    because lanes are near-vertical in the top view.

    What sample_weight does in sklearn 1.9 RANSACRegressor.fit (read from its source): it is
    forwarded to LinearRegression.fit both for each 2-point minimal-subset fit (where it has no
    effect: two points define the line exactly) and for the FINAL least-squares fit on the
    inliers (a weighted fit: low-weight inliers pull the line less). It is NOT used for the
    consensus: inliers are counted (unweighted) and ties are broken by the unweighted R^2. fit()
    makes the consensus decision weight-aware itself (min_weight drop, weighted min_inliers).
    """
    ys = np.asarray(ys, np.float64).reshape(-1, 1)
    xs = np.asarray(xs, np.float64)
    if len(xs) < 2:
        return None, None
    model = RANSACRegressor(LinearRegression(), residual_threshold=residual_threshold,
                            max_trials=max_trials, random_state=seed)
    try:
        model.fit(ys, xs, sample_weight=None if sample_weight is None else np.asarray(sample_weight, np.float64))
    except ValueError:
        return None, None
    est = model.estimator_
    return (float(est.coef_[0]), float(est.intercept_)), model.inlier_mask_


def ransac_quadratic(ys, xs, residual_threshold, max_trials, seed=0, sample_weight=None, max_abs_a=None):
    """Robust fit of x = a * y**2 + b * y + c. TOP frame.

    Same contract as ransac_line: ((a, b, c), inlier mask) or (None, None). Coefficients are
    highest power first (np.polyval order), so a lane tuple of length 2 is a line, length 3 a parabola.
    Features [y, y**2] come from PolynomialFeatures; the base estimator is a plain LinearRegression
    with min_samples 3 (three points define a parabola). Why not a Pipeline as base estimator:
    sklearn's RANSAC forwards sample_weight as a plain keyword, which a Pipeline rejects.
    max_abs_a: hypotheses with |a| above it are rejected INSIDE the consensus loop (is_model_valid),
    so a wildly bent parabola through three noise points can never win the vote.
    """
    ys = np.asarray(ys, np.float64).reshape(-1, 1)
    xs = np.asarray(xs, np.float64)
    if len(xs) < 3:
        return None, None
    X = PolynomialFeatures(degree=2, include_bias=False).fit_transform(ys)   # columns y, y**2
    valid = None if max_abs_a is None else (lambda est, X_, y_: abs(est.coef_[1]) <= float(max_abs_a))
    model = RANSACRegressor(LinearRegression(), min_samples=3, residual_threshold=residual_threshold,
                            max_trials=max_trials, random_state=seed, is_model_valid=valid)
    try:
        model.fit(X, xs, sample_weight=None if sample_weight is None else np.asarray(sample_weight, np.float64))
    except ValueError:
        return None, None
    est = model.estimator_
    return (float(est.coef_[1]), float(est.coef_[0]), float(est.intercept_)), model.inlier_mask_


def lane_x(lane, ys):
    """x of a TOP-frame lane at TOP rows ys. A line (a, b) is evaluated as a * y + b exactly as before
    (bit-identical to the old code); longer tuples are polynomials, highest power first."""
    ys = np.asarray(ys, np.float64)
    if len(lane) == 2:
        return lane[0] * ys + lane[1]
    return np.polyval(np.asarray(lane, np.float64), ys)


def lane_model_name(lane) -> str | None:
    """'line' for (a, b), 'quadratic' for (a, b, c), None for a missing lane."""
    return None if lane is None else {2: 'line', 3: 'quadratic'}.get(len(lane), f'poly{len(lane) - 1}')


def fit_context(top_mask, cfg, weights=None):
    """Per-image fitting state shared by every side, prior and model: peaks of the column histogram
    and the candidate points. TOP frame. Split out of fit() so a sequence (or several arms) can try
    different priors on one image without recomputing the histogram. See fit() for the rules."""
    fc = cfg['lane']['fit']
    h, w = top_mask.shape[:2]
    binary = top_mask > 0
    y_start = int(round(h * (1.0 - float(fc['hist_frac']))))
    evidence = binary if weights is None else np.where(binary, weights, 0.0)
    hist = evidence[y_start:].sum(axis=0).astype(np.float64)
    # Shape test, independent of other lanes: painted marks stack in a few columns of the
    # top view (narrow peak), a crack, shadow border or tar seam is spread across many
    # columns (wide peak). So peaks wider than max_peak_width at half prominence are
    # dropped. The absolute floor peak_min_height is applied to the PROMINENCE too (height
    # above the surrounding baseline), so a 2-count wiggle on top of a wide crack plateau
    # is not a "narrow peak". No test relative to the tallest peak: a dashed line has only
    # about its duty cycle (0.25 to 0.4) of a solid line's count and must not lose to it.
    m = fc['peak_min_height']
    peaks, _ = find_peaks(hist, distance=max(1, int(fc['peak_distance'])), height=m, prominence=m,
                          width=(None, fc['max_peak_width']), rel_height=0.5)
    if weights is None:
        ys_all, xs_all = np.nonzero(binary)
        ws_all = None
    else:
        min_w = float(cfg['lane']['soft']['min_weight'])
        ys_all, xs_all = np.nonzero(binary & (weights >= min_w) & (weights > 0))
        ws_all = weights[ys_all, xs_all].astype(np.float64)
    return {'peaks': peaks, 'center': w / 2.0, 'h': h, 'w': w, 'ys': ys_all, 'xs': xs_all, 'ws': ws_all}


def pick_peaks(ctx, cfg, expected_x=None):
    """Chosen peak column per side: {'left': int | None, 'right': ...}.

    Peaks left of the centre column are left candidates, the others right candidates. Per side the
    peak nearest expected_x[side] is taken; expected_x defaults to the calibrated prior
    lane.fit.expected_x, and when that is null the peak nearest the centre is taken.
    Why a prior instead of "nearest to centre": on real TuSimple frames a pavement seam or crack
    between the car and the true boundary often makes a narrow peak too, and the nearest-to-centre
    rule then locks onto it (a ~half-lane error). The calibrated camera tells us where the ego
    boundaries usually are, so pick the peak closest to that. In a sequence the prior is the
    previous frame's boundary instead (sequence_step).
    """
    peaks, center = ctx['peaks'], ctx['center']
    left_peaks, right_peaks = peaks[peaks < center], peaks[peaks >= center]
    exp = expected_x if expected_x is not None else cfg['lane']['fit'].get('expected_x')
    if exp:
        pick = lambda ps, e: int(ps[np.argmin(np.abs(ps - e))]) if len(ps) else None
        return {'left': pick(left_peaks, float(exp[0])), 'right': pick(right_peaks, float(exp[1]))}
    return {'left': int(left_peaks.max()) if len(left_peaks) else None,
            'right': int(right_peaks.min()) if len(right_peaks) else None}


def _robust_fit(ctx, p, cfg, model):
    """RANSAC on points within +-window of peak column p, then one refit on points within +-window of
    that first curve (a slanted or bent lane leaves a fixed vertical window). Returns
    (coeffs | None, inlier mask | None, sel bool mask over the context points)."""
    fc = cfg['lane']['fit']
    seed = int(cfg.get('seed', 0))
    ys_all, xs_all, ws_all = ctx['ys'], ctx['xs'], ctx['ws']
    sw = lambda sel: None if ws_all is None else ws_all[sel]
    if model == 'quadratic':
        cap = fc.get('quad_max_abs_a')
        rfit = lambda y, x, w: ransac_quadratic(y, x, fc['residual_threshold'], int(fc['max_trials']), seed, w, cap)
    else:
        rfit = lambda y, x, w: ransac_line(y, x, fc['residual_threshold'], int(fc['max_trials']), seed, w)
    sel = np.abs(xs_all - p) <= fc['window']
    lane, inl = rfit(ys_all[sel], xs_all[sel], sw(sel))
    if lane is not None:
        sel2 = np.abs(xs_all - lane_x(lane, ys_all)) <= fc['window']
        lane2, inl2 = rfit(ys_all[sel2], xs_all[sel2], sw(sel2))
        if lane2 is not None:
            lane, inl, sel = lane2, inl2, sel2
    return lane, inl, sel


def hough_line(top_mask_side, cfg):
    """Probabilistic Hough fit of x = m * y + b on ONE side's band mask. TOP frame (E12).

    Input: uint8 mask holding only the candidate pixels of this side's band (0/255), cfg with
    lane.fit.hough {rho, theta_deg, threshold, min_line_length, max_line_gap, angle_max_deg}.
    Steps: cv2.HoughLinesP -> keep segments within angle_max_deg of vertical (lanes are near-vertical
    in the top view) -> each kept segment's line gets a length-weighted vote: the summed length of the
    segments whose two endpoints lie within lane.fit.residual_threshold px of it (the dashes of one marking;
    the same tolerance RANSAC uses for inliers) -> the segments supporting the top-voted line are chosen
    -> least squares x = m*y + b on their endpoints, each endpoint weighted by its segment length ->
    re-select the segments near that line and refit once (corrects a seed slanted across a wide dash).
    Output: ((m, b), info) or (None, info) with info['reason'] = 'hough_no_line' when no segment passes.
    Weights (soft mode) are not used: Hough votes on the binary band.
    """
    fc = cfg['lane']['fit']
    hc = fc['hough']
    segs = cv2.HoughLinesP(top_mask_side, float(hc['rho']), np.deg2rad(float(hc['theta_deg'])),
                           int(hc['threshold']), minLineLength=float(hc['min_line_length']),
                           maxLineGap=float(hc['max_line_gap']))
    info = {'n_segments': 0 if segs is None else len(segs), 'n_chosen': 0, 'reason': None}
    if segs is not None:
        x1, y1, x2, y2 = segs.reshape(-1, 4).astype(np.float64).T
        length = np.hypot(x2 - x1, y2 - y1)
        keep = (np.degrees(np.arctan2(np.abs(x2 - x1), np.abs(y2 - y1))) <= float(hc['angle_max_deg'])) & (y1 != y2)
        if keep.any():
            x1, y1, x2, y2, length = x1[keep], y1[keep], x2[keep], y2[keep], length[keep]
            tol = float(fc['residual_threshold'])
            ex, ey = np.stack([x1, x2], 1), np.stack([y1, y2], 1)       # (n, 2) endpoints
            near = lambda m_, b_: (np.abs(ex - (m_ * ey + b_)) <= tol).all(axis=-1)   # both endpoints within tol
            m0 = (x2 - x1) / (y2 - y1)
            b0 = x1 - m0 * y1
            votes = near(m0[:, None, None], b0[:, None, None]) @ length             # (n,) summed supporting length
            chosen = near(m0[np.argmax(votes)], b0[np.argmax(votes)])
            w = np.sqrt(np.stack([length, length], 1))   # polyfit weights residuals: sqrt -> length-weighted squares
            fit_ = lambda c: np.polyfit(ey[c].ravel(), ex[c].ravel(), 1, w=w[c].ravel())
            m, b = fit_(chosen)
            again = near(m, b)                           # re-select with the fitted line, refit once
            if again.any() and (again != chosen).any():
                chosen = again
                m, b = fit_(chosen)
            info['n_chosen'] = int(chosen.sum())
            return (float(m), float(b)), info
    info['reason'] = 'hough_no_line'
    return None, info


def _hough_fit(ctx, p, cfg):
    """Same band logic as _robust_fit with hough_line in place of RANSAC: Hough on the candidates within
    +-window of peak p, then once more within +-window of that first line. Inliers of the final line are
    the band points within residual_threshold of it (used for min_inliers / min_ratio exactly as RANSAC).
    Returns (lane | None, inlier mask | None, sel bool mask over the context points)."""
    fc = cfg['lane']['fit']
    ys_all, xs_all = ctx['ys'], ctx['xs']

    def band(sel):
        m = np.zeros((ctx['h'], ctx['w']), np.uint8)
        m[ys_all[sel], xs_all[sel]] = 255
        return m

    sel = np.abs(xs_all - p) <= fc['window']
    lane, _ = hough_line(band(sel), cfg)
    if lane is None:
        return None, None, sel
    sel2 = np.abs(xs_all - lane_x(lane, ys_all)) <= fc['window']
    lane2, _ = hough_line(band(sel2), cfg)
    if lane2 is not None:
        lane, sel = lane2, sel2
    inl = np.abs(xs_all[sel] - lane_x(lane, ys_all[sel])) <= float(fc['residual_threshold'])
    return lane, inl, sel


def fit_side(ctx, p, cfg):
    """Fit one ego boundary from chosen peak p (None = no peak). TOP frame.

    Output: (lane coeff tuple | None, side info dict). Model per lane.fit.model (default 'line'):
    - line: x = a * y + b, exactly the original fit.
    - quadratic: x = a * y**2 + b * y + c with two guards against wild curvature, falling back to the
      line fit when either trips (a straight line is the safe degenerate model; rejecting the side
      instead would turn a usable boundary into a failure):
        |a| <= lane.fit.quad_max_abs_a (also enforced inside RANSAC). A parabola bends by
          |a| * h**2 / 4 px from its chord over the full height h, so on the 720-row top view
          1.5e-4 is about 20 px, 3e-4 about 39 px;
        inlier rows must span >= lane.fit.quad_min_span of the top-view height. Why: inliers only
          in the near field fix the curvature badly, and the far field is then pure extrapolation.
    Then min_inliers / min_ratio as before (on weight sums in soft mode).
    lane.fit.method (E12): 'ransac' (default, also when the key is absent) or 'hough' (_hough_fit: same band,
    same min_inliers / min_ratio on the band points within residual_threshold of the Hough line; failure
    reason 'hough_no_line'). Peak picking does not depend on the method.
    """
    fc = cfg['lane']['fit']
    model = fc.get('model', 'line')
    si = {'peak': p, 'n_points': 0, 'n_inliers': 0, 'ratio': 0.0, 'reason': None, 'model': None}
    if p is None:
        si['reason'] = 'no_peak'
        return None, si
    ws_all = ctx['ws']

    def mass(sel, inl=None):          # point count, or weight sum in soft mode
        if ws_all is None:
            return int(sel.sum()) if inl is None else int(inl.sum())
        return float(ws_all[sel].sum()) if inl is None else float(ws_all[sel][inl].sum())

    lane, inl, sel = None, None, None
    method = fc.get('method', 'ransac')      # E12: absent = ransac, the code path below is unchanged
    fail = 'ransac_failed'
    if method == 'hough':
        if model != 'line':
            raise ValueError("cfg lane.fit.method 'hough' fits lines only; set lane.fit.model: line")
        lane, inl, sel = _hough_fit(ctx, p, cfg)
        fail = 'hough_no_line'
    elif method != 'ransac':
        raise ValueError(f"cfg lane.fit.method must be 'ransac' or 'hough', got {method!r}")
    elif model == 'quadratic':
        lane, inl, sel = _robust_fit(ctx, p, cfg, 'quadratic')
        if lane is None:
            si['quad_fallback'] = 'ransac_failed'
        elif abs(lane[0]) > float(fc['quad_max_abs_a']):
            si['quad_fallback'] = 'curvature_cap'      # the final least-squares refit can exceed the cap
            lane = None
        else:
            iy = ctx['ys'][sel][inl]
            span = (iy.max() - iy.min()) / max(ctx['h'] - 1, 1) if len(iy) else 0.0
            if span < float(fc['quad_min_span']):
                si['quad_fallback'] = 'short_support'
                lane = None
    elif model != 'line':
        raise ValueError(f"cfg lane.fit.model must be 'line' or 'quadratic', got {model!r}")
    if lane is None and method == 'ransac':
        lane, inl, sel = _robust_fit(ctx, p, cfg, 'line')
    if lane is None:
        si['n_points'] = mass(sel)
        si['reason'] = fail
        return None, si
    si['model'] = lane_model_name(lane)
    si['n_points'] = mass(sel)
    si['n_inliers'] = mass(sel, inl)   # weight sum in soft mode
    si['ratio'] = si['n_inliers'] / max(si['n_points'], 1)
    if si['n_inliers'] < fc['min_inliers']:
        si['reason'] = 'few_inliers'
    elif si['ratio'] < fc['min_ratio']:
        si['reason'] = 'low_ratio'
    else:
        return lane, si
    return None, si


def fit(top_mask, cfg, weights=None, expected_x=None):
    """Fit the ego left and right lane boundaries in the TOP frame.

    Steps (fit_context, pick_peaks, fit_side): column histogram of the bottom hist_frac of the mask
    (near the car the lanes are most reliable and close to straight) -> find_peaks with a minimum
    lane spacing -> drop peaks wider than max_peak_width (cracks, shadow edges)
    -> per side, the peak nearest the EXPECTED ego-boundary column (expected_x argument, else the
    calibrated prior lane.fit.expected_x: where the median train-set ego lane lands in the top view;
    if that is null, the peak nearest the centre column)
    -> points within +-window of each peak, over the FULL top-view height so the far
    field constrains the slope -> RANSAC (line, or quadratic per lane.fit.model) -> one refit on all
    points within +-window of that first curve (a slanted lane leaves a fixed vertical window).
    Using peaks instead of a fixed centre split still works when the car is off-centre.

    Output: (lanes {'left': coeffs | None, 'right': ...}, status, info). coeffs is (a, b) for a line
    x = a*y + b, (a, b, c) for x = a*y**2 + b*y + c (highest power first).
    status is 'ok' only if both sides fitted, otherwise 'insufficient_evidence'.
    A side fails on: no peak, inliers < min_inliers, or inlier ratio < min_ratio.

    weights (soft CNN mode, from soft_weights): float (h, w) evidence per candidate pixel. Then
    (a) the column histogram sums weights instead of counting pixels, so peak_min_height is in
        "pixel-equivalents" of evidence;
    (b) RANSAC sees only candidates with w >= lane.soft.min_weight (the consensus count inside
        sklearn is unweighted, so near-zero-evidence pixels must not vote at all), the final
        least-squares fit is weighted (sample_weight), and min_inliers / min_ratio are checked on
        the SUM of inlier weights (and weighted point mass), not on counts.
    With all weights 1 every step reduces to the unweighted one (tested).
    """
    ctx = fit_context(top_mask, cfg, weights)
    chosen = pick_peaks(ctx, cfg, expected_x)
    lanes, info = {}, {'peaks': ctx['peaks'].tolist(), 'center': ctx['center']}
    for side in SIDES:
        lanes[side], info[side] = fit_side(ctx, chosen[side], cfg)
    status = 'ok' if all(lanes[s] is not None for s in SIDES) else 'insufficient_evidence'
    return lanes, status, info


# ---------------------------------------------------------------- back to IMAGE frame

def _line_to_image(lane, H_inv, topview_wh, n):
    """Sample a TOP-frame lane (line or polynomial) at n rows spanning y in [0, h] and map to IMAGE frame. (n, 2)."""
    h = float(topview_wh[1])
    ty = np.linspace(0.0, h, n)
    pts = np.stack([lane_x(lane, ty), ty], axis=1).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts.astype(np.float64), np.asarray(H_inv, np.float64)).reshape(-1, 2)


def to_image(lanes, H_inv, topview_wh, eval_rows, n=200):
    """x of each lane at eval_rows in the original IMAGE frame.

    Inputs: lanes {'left': coeffs | None, ...} in TOP frame (line (a, b) or quadratic (a, b, c)),
    H_inv (TOP -> IMAGE), topview_wh, eval_rows (IMAGE y). Output: {'left': np.ndarray
    len(eval_rows), ...} with np.nan for a missing lane or for rows outside the image span of the top view.
    Why sample and interpolate: a TOP line is still a line in the IMAGE (homographies keep lines),
    but a TOP parabola is not a parabola in the IMAGE; sampling densely then np.interp handles both
    with the same code. Image y is monotonic in top-view y along a lane, so the interpolation is valid.
    """
    rows = np.asarray(eval_rows, np.float64)
    out = {}
    for side in SIDES:
        lane = lanes.get(side) if lanes else None
        if lane is None:
            out[side] = np.full(len(rows), np.nan)
            continue
        pts = _line_to_image(lane, H_inv, topview_wh, n)
        order = np.argsort(pts[:, 1])
        iy, ix = pts[order, 1], pts[order, 0]
        # Rows exactly on the border of the span (e.g. y=710 = bottom of the trapezoid)
        # can land 1e-9 px outside after the float round trip; clamp within 0.5 px.
        r = rows.copy()
        r[(r < iy[0]) & (r > iy[0] - 0.5)] = iy[0]
        r[(r > iy[-1]) & (r < iy[-1] + 0.5)] = iy[-1]
        out[side] = np.interp(r, iy, ix, left=np.nan, right=np.nan)
    return out


def lane_polyline_image(lane, H_inv, topview_wh, n=50):
    """(n, 2) float IMAGE-frame points of a TOP-frame lane (line or quadratic), for cv2.polylines; None if lane is None."""
    if lane is None:
        return None
    return _line_to_image(lane, H_inv, topview_wh, n)


# ---------------------------------------------------------------- convenience

def lane_evidence(img, cam, cfg, score_patches=None):
    """Everything before the fit, for one BGR image: candidates -> to_topview -> CNN step.

    Output dict: mask (IMAGE), top_img, top_mask, top_mask_filtered (TOP), top_weights (soft mode,
    else None), fit_mask (the mask fit() must see: top_mask in soft mode, else top_mask_filtered),
    info {'patch': ...}, timings_ms, H_road, H_inv. Shared by run_lanes and the clip loops (sequence_step).
    """
    t = {}
    H_road, H_inv = road_homography(cam)
    wh = cam['topview_wh']

    s = time.perf_counter()
    mask = candidates(img, cam, cfg)
    t['candidates'] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    top_img, top_mask = to_topview(img, mask, H_road, wh)
    t['topview'] = (time.perf_counter() - s) * 1000

    info = {'patch': None}
    top_filtered, weights = top_mask, None
    if cfg['lane'].get('patch_filter', False):
        if score_patches is None:
            raise ValueError('cfg lane.patch_filter is true but score_patches is None')
        mode = cfg['lane'].get('patch_filter_mode', 'hard')
        s = time.perf_counter()
        if mode == 'hard':
            top_filtered, info['patch'] = patch_filter(top_img, top_mask, score_patches, cfg)
        elif mode == 'soft':
            weights, info['patch'] = soft_weights(top_img, top_mask, score_patches, cfg)
            kept = (top_mask > 0) & (weights >= float(cfg['lane']['soft']['min_weight'])) & (weights > 0)
            top_filtered = np.where(kept, 255, 0).astype(np.uint8)
        else:
            raise ValueError(f"cfg lane.patch_filter_mode must be 'hard' or 'soft', got {mode!r}")
        t['patch_filter'] = (time.perf_counter() - s) * 1000
    return {'mask': mask, 'top_img': top_img, 'top_mask': top_mask, 'top_mask_filtered': top_filtered,
            'top_weights': weights, 'fit_mask': top_mask if weights is not None else top_filtered,
            'info': info, 'timings_ms': t, 'H_road': H_road, 'H_inv': H_inv}


def run_lanes(img, cam, cfg, score_patches=None):
    """Full lane stage for one BGR image, each step timed with time.perf_counter.

    candidates -> to_topview -> (CNN step if cfg lane.patch_filter) -> fit -> to_image.
    CNN step per lane.patch_filter_mode: 'hard' (default) = patch_filter, the fit sees the kept
    pixels; 'soft' = soft_weights, the fit sees all candidates with their weights
    (top_mask_filtered then shows the pixels with w >= lane.soft.min_weight, the RANSAC input).
    Output dict: mask (IMAGE), top_img, top_mask, top_mask_filtered (TOP), top_weights (TOP float
    weights in soft mode, else None), lanes (TOP coeff tuples, see fit),
    status, x_at_rows (IMAGE x at cfg eval_rows), info {'patch': ..., 'fit': ...},
    timings_ms {stage: ms}, H_road, H_inv.
    If lane.patch_filter is true but no scorer is given we raise: silently running the
    classical arm inside the CNN experiment would corrupt E1 without anyone noticing.
    """
    t0 = time.perf_counter()
    ev = lane_evidence(img, cam, cfg, score_patches)
    t, info, wh = ev['timings_ms'], ev['info'], cam['topview_wh']

    s = time.perf_counter()
    lanes, status, info['fit'] = fit(ev['fit_mask'], cfg, weights=ev['top_weights'])
    t['fit'] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    x_at_rows = to_image(lanes, ev['H_inv'], wh, cfg['eval_rows'])
    t['to_image'] = (time.perf_counter() - s) * 1000
    t['total'] = (time.perf_counter() - t0) * 1000

    return {'mask': ev['mask'], 'top_img': ev['top_img'], 'top_mask': ev['top_mask'],
            'top_mask_filtered': ev['top_mask_filtered'], 'top_weights': ev['top_weights'], 'lanes': lanes,
            'status': status, 'x_at_rows': x_at_rows, 'info': info, 'timings_ms': t,
            'H_road': ev['H_road'], 'H_inv': ev['H_inv']}


# ---------------------------------------------------------------- temporal smoothing over a clip (TOP frame)
#
# TuSimple clips are 20 frames at 20 fps (1 s); only frame 20 is labeled. The clip loops (main.clip_pass,
# ldw.clip_offsets, video.run_video) call sequence_step on frames 1..20 in order and report the frame-20
# result, so the evaluation is unchanged.
#
# Filter: one constant-position Kalman filter per side. Why Kalman and not plain exponential smoothing:
# with equal noise on every state component it IS exponential smoothing with a gain K that starts at
# 1/2 and settles at a steady value set by q / r, but it also says what to do on a frame without a
# measurement (predict only: keep the state, grow the uncertainty P, so the next good frame counts more).
# State per side: the lane's x at TRACK_ROWS (top, middle, bottom row of the top view). This is the same
# lane as its coefficients (a line or parabola through those points, an invertible linear map), but in
# pixels, so q, r and the gate are pixel numbers anyone can read, and line and quadratic lanes share it.
# With identical noise on all three components P stays a scalar times the identity, so the filter is
# the scalar recursion below (no matrices needed):
#   predict: P <- P + q                    (constant position: the lane is expected where it was)
#   update:  K = P / (P + r); x <- x + K (z - x); P <- (1 - K) P
# Gate: a measurement whose bottom x is more than gate_px from the prediction is rejected (predict only),
# so one bad frame that picks the neighbouring boundary (a lane width, ~356 px, away) cannot move the track.
# Lane change: the history-free fit (calibrated prior, as single-frame E1) is computed too. If on
# reacq_k consecutive frames BOTH of its sides sit about one lane width (within reacq_tol of the calibrated
# lane width) from the prediction, in the same direction, the car has changed lanes: the track is reset to it.
# A side rejected or missing on more than max_miss consecutive frames is dropped and re-initialized
# from the calibrated prior (recovers from a wrong start).
#
# Lane-change handling (E1c; every key below is optional and its default reproduces E1b exactly):
#   assoc 'side' (default): E1b. A tracked side takes the peak nearest its prediction among the peaks on
#     ITS side of the centre column (pick_peaks with the tracked prior).
#   assoc 'nearest': a tracked side takes the peak nearest its prediction among ALL peaks (greedy, nearest
#     pair first, one peak per side), so a boundary can be followed across the centre column. A side with
#     no track while the other side is tracked uses the width prior (other side -+ lane width) and accepts
#     the nearest peak on its own side of the other boundary only within init_tol x lane width of it.
#     With no track at all, the calibrated prior (pick_peaks, as E1b).
#   swap_centre: when a tracked boundary's predicted bottom x passes the centre column (the car's position,
#     the same rule data.ego_lanes uses for the ground truth) by more than swap_margin px, the car has driven
#     over it: that boundary becomes the other side's track and its old side is emptied (re-initialized by
#     the width prior). Needs assoc 'nearest' to follow the boundary to the centre.
#   gate_sigma > 0: gate = max(gate_px, gate_sigma * sqrt(P + r)) (innovation-based, widens after misses).
#   reacq_mode 'both_shift' (default, E1b rule above) | 'side': additionally re-initialize ONE side from the
#     calibrated fit when that fit is outside the gate on reacq_k consecutive frames and stable between
#     those frames (within the gate of its previous value).
#   implied_side (output only, track_lanes): with exactly one side tracked, report the other as the tracked
#     one shifted by the lane width (the far boundary is often outside the top view when off-centre).
#   width_source 'calibrated' (default: lane.fit.expected_x spacing) | 'tracked': the width used by the width
#     prior and implied_side is the last one seen with both sides tracked (if within 30% of calibrated).

def track_rows(h):
    """Top-view rows where the tracked state is stored: top, middle, bottom."""
    return np.array([0.0, (h - 1) / 2.0, h - 1.0])


def track_new():
    """Empty track (no state on either side yet)."""
    return {'left': None, 'right': None, 'reacq': 0,
            'n_rejected': 0, 'n_missing': 0, 'n_reacquired': 0, 'n_dropped': 0, 'n_swapped': 0,
            'side_reacq': {'left': 0, 'right': 0}, 'cal_prev': {'left': None, 'right': None}, 'width': None}


def track_prior(track, cfg, center):
    """Peak-picking prior [left, right] for this frame: the predicted bottom x of each tracked side,
    else the calibrated lane.fit.expected_x (else the centre column: the nearest-to-centre rule)."""
    exp = cfg['lane']['fit'].get('expected_x') or [center, center]
    return [float(track[s]['x'][-1]) if track[s] is not None else float(exp[i]) for i, s in enumerate(SIDES)]


def track_lanes(track, cfg, h, w=None):
    """Current lanes as coefficient tuples (degree from lane.fit.model) from the tracked row positions.
    lane.temporal.implied_side (default false): with exactly one side tracked, the other is reported as
    the tracked one shifted by the calibrated lane width (needs lane.fit.expected_x, or w for the fallback)."""
    deg = 2 if cfg['lane']['fit'].get('model', 'line') == 'quadratic' else 1
    ys = track_rows(h)
    out = {s: (None if track[s] is None else tuple(float(v) for v in np.polyfit(ys, track[s]['x'], deg)))
           for s in SIDES}
    tc = cfg['lane'].get('temporal') or {}
    have = [s for s in SIDES if out[s] is not None]
    if tc.get('implied_side', False) and len(have) == 1 and (cfg['lane']['fit'].get('expected_x') or w):
        lw = _track_width(track, cfg, w if w is not None else 0)
        s = have[0]
        o = 'right' if s == 'left' else 'left'
        out[o] = tuple(float(v) for v in np.polyfit(ys, track[s]['x'] + (lw if o == 'right' else -lw), deg))
    return out


def _lane_width(cfg, w):
    exp = cfg['lane']['fit'].get('expected_x')
    return float(exp[1] - exp[0]) if exp else 0.55 * float(w)


def _track_width(track, cfg, w):
    """Lane width (px, vector over track_rows) for the width prior and implied_side: the calibrated width,
    or with lane.temporal.width_source 'tracked' the last width seen with both sides tracked (stored only
    when within 30% of the calibrated width at the bottom row)."""
    lw = _lane_width(cfg, w)
    tc = cfg['lane'].get('temporal') or {}
    if tc.get('width_source', 'calibrated') == 'tracked' and track.get('width') is not None:
        return np.asarray(track['width'], float)
    return np.full(3, lw)


def track_step(track, meas, cal, cfg, h, w):
    """One frame of the per-side Kalman filter. Inputs: track (track_new), meas {'left': coeffs | None, ..}
    fitted with the tracked prior, cal {side: coeffs | None} fitted with the calibrated prior, TOP height
    and width. Returns (new track, info {side: 'init' | 'update' | 'rejected' | 'missing' | 'dropped' |
    'reacquired' | 'none'}). See the block comment above for the rules."""
    tc = cfg['lane']['temporal']
    q, r, gate = float(tc['q']), float(tc['r']), float(tc['gate_px'])
    gate_sigma = float(tc.get('gate_sigma', 0.0))
    ys = track_rows(h)
    tr = {k: (dict(v) if isinstance(v, dict) else v) for k, v in track.items()}
    for k_, v_ in track_new().items():               # tracks made before E1c keys existed
        tr.setdefault(k_, dict(v_) if isinstance(v_, dict) else v_)
    info = {}
    for s in SIDES:                                  # predict
        if tr[s] is not None:
            tr[s]['P'] = tr[s]['P'] + q
    gates = {s: (gate if (tr[s] is None or gate_sigma <= 0) else max(gate, gate_sigma * float(np.sqrt(tr[s]['P'] + r))))
             for s in SIDES}

    # Lane change: both calibrated sides about one lane width away from the prediction, same direction.
    lw, tol = _lane_width(cfg, w), float(tc['reacq_tol'])
    shifts = [None if (tr[s] is None or cal.get(s) is None) else float(lane_x(cal[s], ys[-1:])[0] - tr[s]['x'][-1])
              for s in SIDES]
    jump = (all(d is not None for d in shifts) and np.sign(shifts[0]) == np.sign(shifts[1])
            and all(abs(abs(d) - lw) <= tol * lw for d in shifts))
    tr['reacq'] = tr['reacq'] + 1 if jump else 0
    if tr['reacq'] >= int(tc['reacq_k']):
        for s in SIDES:
            tr[s] = {'x': lane_x(cal[s], ys), 'P': r, 'miss': 0}
            info[s] = 'reacquired'
        tr['reacq'] = 0
        tr['n_reacquired'] += 1
        return tr, info

    if tc.get('reacq_mode', 'both_shift') == 'side':   # one side: calibrated fit outside the gate, stable, k frames
        for s in SIDES:
            c = cal.get(s)
            cx = None if c is None else float(lane_x(c, ys[-1:])[0])
            prev = tr['cal_prev'][s]
            out_gate = cx is not None and tr[s] is not None and abs(cx - tr[s]['x'][-1]) > gates[s]
            stable = prev is not None and cx is not None and abs(cx - prev) <= gate
            tr['side_reacq'] = dict(tr['side_reacq'])     # count restarts at 1 when the calibrated fit jumps
            tr['side_reacq'][s] = (tr['side_reacq'][s] + 1 if stable else 1) if out_gate else 0
            tr['cal_prev'] = dict(tr['cal_prev'])
            tr['cal_prev'][s] = cx
            if tr['side_reacq'][s] >= int(tc['reacq_k']):
                tr[s] = {'x': lane_x(c, ys), 'P': r, 'miss': 0}
                tr['side_reacq'][s] = 0
                tr['n_reacquired'] += 1
                info[s] = 'reacquired'

    for s in SIDES:                                  # update
        if s in info:
            continue
        z = meas.get(s)
        st = tr[s]
        if z is None:
            info[s] = 'missing' if st is not None else 'none'
            if st is not None:
                tr['n_missing'] += 1
        elif st is None:
            tr[s] = {'x': lane_x(z, ys), 'P': r, 'miss': 0}
            info[s] = 'init'
            continue
        else:
            zx = lane_x(z, ys)
            if abs(zx[-1] - st['x'][-1]) > gates[s]:
                info[s] = 'rejected'
                tr['n_rejected'] += 1
            else:
                k = st['P'] / (st['P'] + r)
                tr[s] = {'x': st['x'] + k * (zx - st['x']), 'P': (1.0 - k) * st['P'], 'miss': 0}
                info[s] = 'update'
                continue
        if tr[s] is not None:                         # missing or rejected: prediction only
            tr[s]['miss'] += 1
            if tr[s]['miss'] > int(tc['max_miss']):
                tr[s] = None
                info[s] = 'dropped'
                tr['n_dropped'] += 1
    if tc.get('width_source', 'calibrated') == 'tracked' and tr['left'] is not None and tr['right'] is not None:
        wv = tr['right']['x'] - tr['left']['x']
        if abs(wv[-1] - lw) <= 0.3 * lw:
            tr['width'] = wv
    return tr, info


def track_swap(track, cfg, center):
    """lane.temporal.swap_centre: a tracked boundary whose predicted bottom x has passed the centre column
    by more than swap_margin px changes identity (left -> right when the car drove left over it, and the
    reverse); its old side is emptied. Returns a new track (counts n_swapped)."""
    m = float((cfg['lane'].get('temporal') or {}).get('swap_margin', 0.0))
    tr = dict(track)
    tr.setdefault('n_swapped', 0)
    if tr['left'] is not None and tr['left']['x'][-1] > center + m:
        tr['right'], tr['left'] = tr['left'], None
        tr['n_swapped'] += 1
    elif tr['right'] is not None and tr['right']['x'][-1] < center - m:
        tr['left'], tr['right'] = tr['right'], None
        tr['n_swapped'] += 1
    return tr


def assoc_nearest(track, ctx, cfg):
    """lane.temporal.assoc 'nearest': chosen peak per side (see the block comment above track_rows)."""
    tracked = [s for s in SIDES if track[s] is not None]
    if not tracked:
        return pick_peaks(ctx, cfg, None)
    peaks = [int(p) for p in ctx['peaks']]
    chosen = {'left': None, 'right': None}
    pairs = sorted((abs(p - float(track[s]['x'][-1])), i, s, p) for s in tracked for i, p in enumerate(peaks))
    used = set()
    for _, _, s, p in pairs:
        if chosen[s] is None and p not in used:
            chosen[s] = p
            used.add(p)
    if len(tracked) == 1:
        o = tracked[0]
        s = 'right' if o == 'left' else 'left'
        xo = float(track[o]['x'][-1])
        lw = float(_track_width(track, cfg, ctx['w'])[-1])
        prior = xo + lw if s == 'right' else xo - lw
        tol = float(cfg['lane']['temporal'].get('init_tol', 0.25)) * _lane_width(cfg, ctx['w'])
        cand = [p for p in peaks if p not in used and (p > xo if s == 'right' else p < xo) and abs(p - prior) <= tol]
        chosen[s] = min(cand, key=lambda p: abs(p - prior)) if cand else None
    return chosen


def fit_cached(ctx, p, cfg, cache):
    """fit_side with a cache: ((lane, side info), compute ms). Key = peak + the model knobs, so arms
    with different models or quadratic guards never share an entry; one cache per frame and mask."""
    fc = cfg['lane']['fit']
    key = (p, fc.get('model', 'line'), fc.get('quad_max_abs_a'), fc.get('quad_min_span'))
    if fc.get('method', 'ransac') == 'hough':          # E12; ransac keys stay as before
        key += ('hough', tuple(sorted(fc['hough'].items())))
    if key not in cache:
        s = time.perf_counter()
        res = fit_side(ctx, p, cfg)
        cache[key] = (res, (time.perf_counter() - s) * 1000)
    return cache[key]


def fit_frame(ctx, cfg, expected_x=None, cache=None):
    """fit() from a precomputed context, optionally cached: (lanes, info, ms of the side fits used).
    With expected_x None and no cache it returns exactly what fit() returns."""
    cache = {} if cache is None else cache
    chosen = pick_peaks(ctx, cfg, expected_x)
    lanes, info, ms = {}, {}, 0.0
    for p in set(chosen.values()):
        ms += fit_cached(ctx, p, cfg, cache)[1]
    for s in SIDES:
        (lanes[s], info[s]), _ = fit_cached(ctx, chosen[s], cfg, cache)
    return lanes, info, ms


def sequence_step(track, ctx, cfg, fit_cache=None):
    """Fit one frame with the tracked prior (and the calibrated prior, for lane-change detection) and
    advance the track. ctx from fit_context. fit_cache (optional dict, one per frame and evidence mask)
    lets several arms reuse a side fit for the same peak; each entry keeps its compute time, so
    info['fit_ms'] is what this arm would pay on its own. Returns (track, info)."""
    cache = {} if fit_cache is None else fit_cache
    tc = cfg['lane'].get('temporal') or {}
    assoc = tc.get('assoc', 'side')
    if tc.get('swap_centre', False):
        track = track_swap(track, cfg, ctx['center'])
    if assoc == 'side':
        chosen = pick_peaks(ctx, cfg, track_prior(track, cfg, ctx['center']))
    elif assoc == 'nearest':
        chosen = assoc_nearest(track, ctx, cfg)
    else:
        raise ValueError(f"cfg lane.temporal.assoc must be 'side' or 'nearest', got {assoc!r}")
    chosen_cal = pick_peaks(ctx, cfg, None)
    meas, cal, fit_info = {}, {}, {}
    for s in SIDES:
        (meas[s], fit_info[s]), _ = fit_cached(ctx, chosen[s], cfg, cache)
        (cal[s], _), _ = fit_cached(ctx, chosen_cal[s], cfg, cache)
    fit_ms = sum(fit_cached(ctx, p, cfg, cache)[1] for p in set(chosen.values()) | set(chosen_cal.values()))
    track, step = track_step(track, meas, cal, cfg, ctx['h'], ctx['w'])
    return track, {'meas': meas, 'cal': cal, 'step': step, 'fit_info': fit_info, 'fit_ms': fit_ms}
