"""Lane detection: classical candidates, road rectification, RANSAC fit, CNN patch seam.

Coordinate frames used in this file:
- IMAGE: original camera pixels, (x, y), origin top-left, e.g. 1280x720 for TuSimple.
- TOP: bird's-eye view produced by H_road, size topview_wh = (w, h). Its scale is
  ARBITRARY: the dst rectangle in the camera yaml is chosen, not measured, so one
  top-view pixel is not a known number of centimetres. Only straightness and
  parallelism of lanes are meaningful there, not absolute distances.

Lane model (TOP frame): x = a * y + b. x is written as a function of y because
lanes are near-vertical in the top view; y = f(x) would need near-infinite slopes.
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

def patch_filter(top_img, top_mask, score_patches, cfg):
    """Keep candidate pixels that a patch scorer (e.g. the lane CNN) accepts. TOP frame.

    Inputs: top_img BGR uint8 (h, w, 3), top_mask uint8 0/255 (h, w), score_patches any
    callable (N, 32, 32, 3) uint8 -> (N,) probabilities, full config (lane.patch: size,
    stride, min_candidates, threshold, keep_unscored).
    Output: (filtered top mask uint8 0/255, info dict).

    Rules:
    - Cells of size x size with the given stride come from sliding_window_view (views,
      no copies). Only cells with >= min_candidates candidate pixels are scored, all in
      ONE batched call (one forward pass per image instead of hundreds).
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
    size, stride = int(pc['size']), int(pc['stride'])
    k_min, thr = int(pc['min_candidates']), float(pc['threshold'])
    keep_unscored = bool(pc.get('keep_unscored', True))

    binary = top_mask > 0
    h, w = binary.shape
    info = {'cells_total': 0, 'cells_scored': 0, 'cells_accepted': 0,
            'pixels_before': int(binary.sum()), 'pixels_after': 0, 'pixels_unscored': 0}
    if h < size or w < size:
        out = top_mask.copy() if keep_unscored else np.zeros_like(top_mask)
        info.update(pixels_after=int((out > 0).sum()), pixels_unscored=info['pixels_before'])
        info['n_cells_scored'], info['n_removed_pixels'] = 0, info['pixels_before'] - info['pixels_after']
        return out, info

    # (gy, gx, size, size) grid of mask cells; counting via a view is cheap.
    mcells = sliding_window_view(binary, (size, size))[::stride, ::stride]
    counts = mcells.sum(axis=(2, 3))
    gy, gx = np.nonzero(counts >= k_min)
    info['cells_total'] = int(counts.size)
    info['cells_scored'] = int(len(gy))

    # Per-pixel max score over scored cells; -inf = not covered by any scored cell.
    score_map = np.full((h, w), -np.inf, np.float32)
    if len(gy):
        # (gy, gx, 1, size, size, 3) -> pick scored cells -> contiguous (N, size, size, 3) batch
        icells = sliding_window_view(top_img, (size, size, 3))[::stride, ::stride, 0]
        batch = np.ascontiguousarray(icells[gy, gx]).astype(np.uint8, copy=False)
        scores = np.asarray(score_patches(batch), dtype=np.float32).reshape(-1)
        if scores.shape[0] != len(gy):
            raise ValueError(f'score_patches returned {scores.shape[0]} scores for {len(gy)} patches')
        info['cells_accepted'] = int((scores > thr).sum())
        # Loop over scored cells only (a few hundred at most, 1634 cells total for 640x720):
        # each step is one in-place np.maximum on a 32x32 slice, well under a millisecond
        # overall, and much easier to explain than a stride-specific vectorised trick.
        # np.maximum.at is not needed because one slice never repeats an index.
        for y0, x0, s in zip(gy * stride, gx * stride, scores):
            view = score_map[y0:y0 + size, x0:x0 + size]
            np.maximum(view, s, out=view)
    covered = np.isfinite(score_map)
    keep = binary & ((score_map > thr) | (~covered if keep_unscored else False))
    out = np.where(keep, 255, 0).astype(np.uint8)

    info['pixels_after'] = int(keep.sum())
    info['pixels_unscored'] = int((binary & ~covered).sum())
    info['n_cells_scored'] = info['cells_scored']                      # contract alias
    info['n_removed_pixels'] = info['pixels_before'] - info['pixels_after']  # contract alias
    info['score_map'] = score_map
    return out, info


# ---------------------------------------------------------------- fitting (TOP frame)

def ransac_line(ys, xs, residual_threshold, max_trials, seed=0):
    """Robust fit of x = a * y + b. TOP frame.

    Inputs: ys, xs 1-D arrays of point coordinates. Output: ((a, b), inlier bool mask)
    or (None, None) when RANSAC finds no consensus (sklearn raises ValueError then; we
    turn that into a value). y is the feature and x the target because lanes are
    near-vertical in the top view.
    """
    ys = np.asarray(ys, np.float64).reshape(-1, 1)
    xs = np.asarray(xs, np.float64)
    if len(xs) < 2:
        return None, None
    model = RANSACRegressor(LinearRegression(), residual_threshold=residual_threshold,
                            max_trials=max_trials, random_state=seed)
    try:
        model.fit(ys, xs)
    except ValueError:
        return None, None
    est = model.estimator_
    return (float(est.coef_[0]), float(est.intercept_)), model.inlier_mask_


def fit(top_mask, cfg):
    """Fit the ego left and right lane lines in the TOP frame.

    Steps: column histogram of the bottom hist_frac of the mask (near the car the lanes
    are most reliable and close to straight) -> find_peaks with a minimum lane spacing
    -> drop peaks wider than max_peak_width (cracks, shadow edges)
    -> per side, the peak nearest the EXPECTED ego-boundary column (lane.fit.expected_x, a prior
    from the camera calibration: where the median train-set ego lane lands in the top view), or,
    if expected_x is null, the peak nearest the centre column (the camera / car position)
    -> points within +-window of each peak, over the FULL top-view height so the far
    field constrains the slope -> RANSAC on x = a * y + b -> one refit on all points
    within +-window of that first line (a slanted lane leaves a fixed vertical window).
    Using peaks instead of a fixed centre split still works when the car is off-centre.

    Output: (lanes {'left': (a, b) | None, 'right': ...}, status, info).
    status is 'ok' only if both sides fitted, otherwise 'insufficient_evidence'.
    A side fails on: no peak, inliers < min_inliers, or inlier ratio < min_ratio.
    """
    fc = cfg['lane']['fit']
    seed = int(cfg.get('seed', 0))
    h, w = top_mask.shape[:2]
    binary = top_mask > 0
    y_start = int(round(h * (1.0 - float(fc['hist_frac']))))
    hist = binary[y_start:].sum(axis=0).astype(np.float64)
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
    center = w / 2.0
    ys_all, xs_all = np.nonzero(binary)

    lanes, info = {}, {'peaks': peaks.tolist(), 'center': center}
    left_peaks, right_peaks = peaks[peaks < center], peaks[peaks >= center]
    exp = fc.get('expected_x')
    if exp:
        # Why a prior instead of "nearest to centre": on real TuSimple frames a pavement seam or
        # crack between the car and the true boundary often makes a narrow peak too, and the
        # nearest-to-centre rule then locks onto it (a ~half-lane error). The calibrated
        # camera tells us where the ego boundaries usually are, so pick the peak closest to that.
        pick = lambda ps, e: int(ps[np.argmin(np.abs(ps - e))]) if len(ps) else None
        chosen = {'left': pick(left_peaks, float(exp[0])), 'right': pick(right_peaks, float(exp[1]))}
    else:
        chosen = {'left': int(left_peaks.max()) if len(left_peaks) else None,
                  'right': int(right_peaks.min()) if len(right_peaks) else None}
    for side in SIDES:
        p = chosen[side]
        si = {'peak': p, 'n_points': 0, 'n_inliers': 0, 'ratio': 0.0, 'reason': None}
        lanes[side] = None
        if p is None:
            si['reason'] = 'no_peak'
        else:
            sel = np.abs(xs_all - p) <= fc['window']
            si['n_points'] = int(sel.sum())
            line, inl = ransac_line(ys_all[sel], xs_all[sel], fc['residual_threshold'],
                                    int(fc['max_trials']), seed)
            if line is not None:
                # Refit once on points near the fitted line instead of near the peak column,
                # so a slanted lane is not clipped where it leaves the vertical window.
                sel2 = np.abs(xs_all - (line[0] * ys_all + line[1])) <= fc['window']
                line2, inl2 = ransac_line(ys_all[sel2], xs_all[sel2], fc['residual_threshold'],
                                          int(fc['max_trials']), seed)
                if line2 is not None:
                    line, inl, sel = line2, inl2, sel2
                    si['n_points'] = int(sel.sum())
            if line is None:
                si['reason'] = 'ransac_failed'
            else:
                si['n_inliers'] = int(inl.sum())
                si['ratio'] = si['n_inliers'] / max(si['n_points'], 1)
                if si['n_inliers'] < fc['min_inliers']:
                    si['reason'] = 'few_inliers'
                elif si['ratio'] < fc['min_ratio']:
                    si['reason'] = 'low_ratio'
                else:
                    lanes[side] = line
        info[side] = si
    status = 'ok' if all(lanes[s] is not None for s in SIDES) else 'insufficient_evidence'
    return lanes, status, info


# ---------------------------------------------------------------- back to IMAGE frame

def _line_to_image(lane, H_inv, topview_wh, n):
    """Sample a TOP-frame line at n rows spanning y in [0, h] and map to IMAGE frame. (n, 2)."""
    h = float(topview_wh[1])
    a, b = lane
    ty = np.linspace(0.0, h, n)
    pts = np.stack([a * ty + b, ty], axis=1).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts.astype(np.float64), np.asarray(H_inv, np.float64)).reshape(-1, 2)


def to_image(lanes, H_inv, topview_wh, eval_rows, n=200):
    """x of each lane at eval_rows in the original IMAGE frame.

    Inputs: lanes {'left': (a, b) | None, ...} in TOP frame, H_inv (TOP -> IMAGE),
    topview_wh, eval_rows (IMAGE y). Output: {'left': np.ndarray len(eval_rows), ...}
    with np.nan for a missing lane or for rows outside the image span of the top view.
    Why sample and interpolate: a TOP line is still a line in the IMAGE (homographies
    keep lines), but sampling densely then np.interp keeps the code identical for any
    future curve model.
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
    """(n, 2) float IMAGE-frame points of a TOP-frame lane, for cv2.polylines; None if lane is None."""
    if lane is None:
        return None
    return _line_to_image(lane, H_inv, topview_wh, n)


# ---------------------------------------------------------------- convenience

def run_lanes(img, cam, cfg, score_patches=None):
    """Full lane stage for one BGR image, each step timed with time.perf_counter.

    candidates -> to_topview -> (patch_filter if cfg lane.patch_filter) -> fit -> to_image.
    Output dict: mask (IMAGE), top_img, top_mask, top_mask_filtered (TOP), lanes (TOP),
    status, x_at_rows (IMAGE x at cfg eval_rows), info {'patch': ..., 'fit': ...},
    timings_ms {stage: ms}, H_road, H_inv.
    If lane.patch_filter is true but no scorer is given we raise: silently running the
    classical arm inside the CNN experiment would corrupt E1 without anyone noticing.
    """
    t = {}
    t0 = time.perf_counter()
    H_road, H_inv = road_homography(cam)
    wh = cam['topview_wh']

    s = time.perf_counter()
    mask = candidates(img, cam, cfg)
    t['candidates'] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    top_img, top_mask = to_topview(img, mask, H_road, wh)
    t['topview'] = (time.perf_counter() - s) * 1000

    info = {'patch': None}
    top_filtered = top_mask
    if cfg['lane'].get('patch_filter', False):
        if score_patches is None:
            raise ValueError('cfg lane.patch_filter is true but score_patches is None')
        s = time.perf_counter()
        top_filtered, info['patch'] = patch_filter(top_img, top_mask, score_patches, cfg)
        t['patch_filter'] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    lanes, status, info['fit'] = fit(top_filtered, cfg)
    t['fit'] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    x_at_rows = to_image(lanes, H_inv, wh, cfg['eval_rows'])
    t['to_image'] = (time.perf_counter() - s) * 1000
    t['total'] = (time.perf_counter() - t0) * 1000

    return {'mask': mask, 'top_img': top_img, 'top_mask': top_mask, 'top_mask_filtered': top_filtered,
            'lanes': lanes, 'status': status, 'x_at_rows': x_at_rows, 'info': info,
            'timings_ms': t, 'H_road': H_road, 'H_inv': H_inv}
