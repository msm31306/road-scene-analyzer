"""Optical flow for video input (experiment E10): sparse Lucas-Kanade tracks, ego-motion, failures.

Library first (OpenCV), our code is the glue and the evaluation:
  * features: Shi-Tomasi corners, cv2.goodFeaturesToTrack (corners have two strong gradient
    directions, so the LK 2x2 system is well conditioned there; the aperture problem is smallest),
  * motion: pyramidal Lucas-Kanade, cv2.calcOpticalFlowPyrLK (the pyramid handles displacements
    larger than the window, e.g. near-field road moving tens of px per frame),
  * forward-backward check (Kalman, Mikolajczyk and Matas 2010): track p0 -> p1 forward, then
    p1 -> p0' backward; a track is kept only if |p0 - p0'| <= flow.fb_thresh_px. A wrong match
    (occlusion, aliasing on a repeated pattern, low texture) rarely maps back to where it started,
  * dense Farneback field (cv2.calcOpticalFlowFarneback), only for a colour motion-field picture,
  * camera (ego) motion: one global model per frame pair fitted to all kept vectors with RANSAC
    (cv2.findHomography, or cv2.estimateAffinePartial2D). What the model explains is camera
    motion of the dominant plane (mostly the road); the residual p1 - H p0 is object motion PLUS
    parallax of things off that plane (barriers, trees, signs). Vectors inside vehicle boxes are
    marked so object motion can be told apart.

Coordinate frame: IMAGE px of the 1280x720 TuSimple frame, points (N, 2) float32 (x, y).
Frames: lists of grayscale uint8 images in time order (frame index 0 = TuSimple '1.jpg').
Failure is a value: a lost point is np.nan in a position array, never an exception.

Why the forward camera matters: with forward motion, flow of static points radiates from the focus
of expansion (FOE, near the vanishing point) and grows with 1 / depth, so near-field road points
move fast (LK needs the pyramid) and nothing in the image is static. A constant-position assumption
therefore fails everywhere except near the FOE.
"""
from __future__ import annotations

import json
import logging
import os
import time

import cv2
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

KEPT_COLOR = (0, 220, 0)       # BGR: kept by the forward-backward check
LOST_COLOR = (0, 0, 255)       # rejected
BOX_COLOR = (255, 160, 0)      # vehicle boxes
ARMS = ('lk_fb', 'lk_nofb', 'lk_ego_init', 'ego_h', 'const')
ARM_TEXT = {'lk_fb': 'LK + forward-backward check', 'lk_nofb': 'LK, no forward-backward check',
            'lk_ego_init': 'LK + FB, initial guess from ego homography', 'ego_h': 'ego-motion homography only',
            'const': 'constant position'}
FAIL_CATS = ('left_frame', 'on_vehicle', 'occluded_by_vehicle', 'large_motion_or_blur', 'low_texture', 'other')


# ---------------------------------------------------------------- features and LK

def to_gray(img):
    """BGR or gray uint8 image -> gray uint8."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def detect_corners(gray, fc, mask=None) -> np.ndarray:
    """Shi-Tomasi corners. gray uint8 (H, W); fc = config flow.features; mask uint8 0/255 or None.
    Returns (N, 2) float32 image px (N may be 0)."""
    p = cv2.goodFeaturesToTrack(gray, maxCorners=int(fc['max_corners']), qualityLevel=float(fc['quality_level']),
                                minDistance=float(fc['min_distance']), blockSize=int(fc['block_size']), mask=mask)
    return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2).astype(np.float32)


def _lk_params(lk):
    return dict(winSize=(int(lk['win_size']), int(lk['win_size'])), maxLevel=int(lk['max_level']),
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(lk['max_iter']), float(lk['eps'])),
                minEigThreshold=float(lk['min_eig_threshold']))


def in_frame(pts, shape_hw, border=0.0) -> np.ndarray:
    """(N,) bool: finite and at least `border` px inside the image."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    h, w = shape_hw[:2]
    with np.errstate(invalid='ignore'):
        return (np.isfinite(pts).all(1) & (pts[:, 0] >= border) & (pts[:, 0] <= w - 1 - border)
                & (pts[:, 1] >= border) & (pts[:, 1] <= h - 1 - border))


def lk_step(g0, g1, p0, cfg, init=None) -> dict:
    """One frame pair of pyramidal LK with the forward-backward check.

    g0, g1 gray uint8; p0 (N, 2) float image px in g0; cfg = full config (flow block used);
    init (N, 2) optional initial guess for p1 (cv2.OPTFLOW_USE_INITIAL_FLOW), e.g. the ego homography.
    Returns {'p1' (N, 2) float32, 'fb_err' (N,) px (inf where LK failed), 'status_lk' (N,) bool (LK
    converged both ways and p1 inside the frame), 'status' (N,) bool (status_lk and fb_err <= fb_thresh_px)}.
    """
    fc = cfg['flow']
    p0 = np.asarray(p0, np.float32).reshape(-1, 2)
    n = len(p0)
    if n == 0:
        z = np.zeros(0, bool)
        return {'p1': np.zeros((0, 2), np.float32), 'fb_err': np.zeros(0), 'status_lk': z, 'status': z}
    prm = _lk_params(fc['lk'])
    if init is not None:
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0.reshape(-1, 1, 2),
                                              np.asarray(init, np.float32).reshape(-1, 1, 2).copy(),
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **prm)
    else:
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0.reshape(-1, 1, 2), None, **prm)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **prm)
    p1, pb = p1.reshape(-1, 2), pb.reshape(-1, 2)
    ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & in_frame(p1, g1.shape, float(fc['border_px']))
    fb = np.linalg.norm(p0 - pb, axis=1).astype(float)
    fb[~ok] = np.inf
    return {'p1': p1.astype(np.float32), 'fb_err': fb, 'status_lk': ok, 'status': ok & (fb <= float(fc['fb_thresh_px']))}


def dense_flow(g0, g1, fb_cfg) -> np.ndarray:
    """Farneback dense flow (H, W, 2) float32 px, g0 -> g1. fb_cfg = config flow.farneback."""
    return cv2.calcOpticalFlowFarneback(g0, g1, None, float(fb_cfg['pyr_scale']), int(fb_cfg['levels']),
                                        int(fb_cfg['winsize']), int(fb_cfg['iterations']), int(fb_cfg['poly_n']),
                                        float(fb_cfg['poly_sigma']), 0)


def flow_to_color(flow, max_mag=None) -> np.ndarray:
    """Dense flow -> BGR picture: hue = direction, brightness = magnitude (clipped at max_mag px,
    default the 99th percentile). The usual HSV coding of optical flow."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    m = float(np.percentile(mag, 99)) if max_mag is None else float(max_mag)
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max(m, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_flow_arrows(img, p0, p1, status, scale=1.0, thickness=1, tip_length=0.3, draw_lost=True,
                     color=KEPT_COLOR, lost_color=LOST_COLOR) -> np.ndarray:
    """Copy of img with one cv2.arrowedLine per vector p0 -> p0 + scale * (p1 - p0).
    status (N,) bool: True drawn in `color`, False in `lost_color` (or skipped if draw_lost is False).
    scale > 1 makes per-frame motions of 1 to 3 px visible; state the scale in the caption."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    p0 = np.asarray(p0, float).reshape(-1, 2)
    p1 = np.asarray(p1, float).reshape(-1, 2)
    status = np.asarray(status, bool).reshape(-1)
    for a, b, s in zip(p0, p1, status):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        if not s and not draw_lost:
            continue
        e = a + scale * (b - a)
        cv2.arrowedLine(out, (int(round(a[0])), int(round(a[1]))), (int(round(e[0])), int(round(e[1]))),
                        color if s else lost_color, thickness, cv2.LINE_AA, tipLength=tip_length)
    return out


# ---------------------------------------------------------------- ego motion

def fit_ego_motion(p0, p1, ec) -> tuple[np.ndarray | None, np.ndarray]:
    """Global camera-motion model p1 ~ H p0 by RANSAC. ec = config flow.ego {method homography|affine,
    ransac_thr_px, min_points}. Returns (H 3x3 float64 or None, inlier mask (N,) bool).
    'affine' = cv2.estimateAffinePartial2D (rotation, uniform scale, translation: 4 dof), stored 3x3."""
    p0 = np.asarray(p0, np.float32).reshape(-1, 2)
    p1 = np.asarray(p1, np.float32).reshape(-1, 2)
    n = len(p0)
    if n < max(int(ec['min_points']), 4):
        return None, np.zeros(n, bool)
    thr = float(ec['ransac_thr_px'])
    if ec['method'] == 'homography':
        H, m = cv2.findHomography(p0, p1, cv2.RANSAC, thr)
    elif ec['method'] == 'affine':
        A, m = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=thr)
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    else:
        raise ValueError(f"flow.ego.method must be 'homography' or 'affine', got {ec['method']!r}")
    if H is None:
        return None, np.zeros(n, bool)
    return H.astype(np.float64), m.reshape(-1).astype(bool)


def apply_h(H, pts) -> np.ndarray:
    """Map (N, 2) points with a 3x3 homography (nan stays nan)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts.copy()
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def residual_flow(p0, p1, H) -> np.ndarray:
    """(N, 2) residual p1 - H p0: motion the camera model does not explain (object motion + parallax)."""
    return np.asarray(p1, float).reshape(-1, 2) - apply_h(H, p0)


def focus_of_expansion(p0, p1, min_mag=0.5) -> np.ndarray:
    """Least-squares point closest to all flow lines (through p0 along p1 - p0), for vectors longer
    than min_mag px. Returns (2,) image px, nan if fewer than 2 usable vectors. For a forward-moving
    camera with no rotation this is the FOE, near the vanishing point of the road."""
    p0 = np.asarray(p0, float).reshape(-1, 2)
    d = np.asarray(p1, float).reshape(-1, 2) - p0
    mag = np.linalg.norm(d, axis=1)
    k = np.isfinite(mag) & (mag > min_mag)
    if k.sum() < 2:
        return np.full(2, np.nan)
    nrm = np.stack([-d[k, 1], d[k, 0]], 1) / mag[k, None]   # unit normal of each line
    A = nrm
    b = (nrm * p0[k]).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol


def vanishing_point(cam) -> np.ndarray:
    """Intersection of the camera yaml trapezoid's left and right edges (the road vanishing point)."""
    s = np.asarray(cam['src'], float)          # TL, TR, BR, BL
    l1 = np.cross(np.r_[s[3], 1], np.r_[s[0], 1])
    l2 = np.cross(np.r_[s[2], 1], np.r_[s[1], 1])
    v = np.cross(l1, l2)
    return v[:2] / v[2]


def points_in_boxes(pts, boxes, pad=0.0) -> np.ndarray:
    """(N,) bool: point inside any box (x, y, w, h) image px, grown by pad px."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    b = np.asarray(boxes, float).reshape(-1, 4)
    if len(pts) == 0 or len(b) == 0:
        return np.zeros(len(pts), bool)
    x, y = pts[:, :1], pts[:, 1:]
    with np.errstate(invalid='ignore'):
        inside = ((x >= b[:, 0] - pad) & (x <= b[:, 0] + b[:, 2] + pad)
                  & (y >= b[:, 1] - pad) & (y <= b[:, 1] + b[:, 3] + pad))
    return inside.any(1)


# ---------------------------------------------------------------- clip tracking

def _redetect_mask(shape_hw, pts, radius):
    """Mask that forbids new corners within radius px of existing tracks (so re-detection adds new points)."""
    m = np.full(shape_hw[:2], 255, np.uint8)
    for x, y in np.asarray(pts).reshape(-1, 2):
        cv2.circle(m, (int(x), int(y)), int(radius), 0, -1)
    return m


def ego_select(p0, cfg, boxes=None) -> np.ndarray:
    """(N,) bool: vectors used to fit the ego model. flow.ego.region 'all' = every kept vector; 'road' =
    points at least ego.road_margin_px below the vanishing-point row and outside vehicle boxes. Why 'road':
    two views of a PLANE are related exactly by a homography, so on the road plane H is the camera motion;
    over the whole 3D scene (far background + near road) no single homography fits a forward-moving camera
    and RANSAC locks onto whichever set is largest (often the far background, which barely moves)."""
    ec = cfg['flow']['ego']
    p0 = np.asarray(p0, float).reshape(-1, 2)
    if ec.get('region', 'all') == 'all':
        return np.ones(len(p0), bool)
    sel = p0[:, 1] > float(ec['horizon_y']) + float(ec['road_margin_px'])
    if boxes is not None:
        sel &= ~points_in_boxes(p0, boxes)
    return sel


def fit_pair_ego(p0, p1, keep, cfg, boxes=None) -> tuple[np.ndarray | None, np.ndarray]:
    """Ego model for one frame pair from the kept vectors in the configured region; falls back to all kept
    vectors when the region has fewer than ego.min_points. Returns (H or None, inlier mask over all N)."""
    ec = cfg['flow']['ego']
    use = keep & ego_select(p0, cfg, boxes)
    if use.sum() < int(ec['min_points']):
        use = keep.copy()
    H, inl = fit_ego_motion(p0[use], p1[use], ec)
    out = np.zeros(len(p0), bool)
    out[np.flatnonzero(use)] = inl
    return H, out


def track_clip(grays, cfg, boxes=None) -> dict:
    """Track Shi-Tomasi corners over a clip with LK + forward-backward check, re-detecting when fewer
    than flow.min_tracks survive, and fit the ego-motion model for every frame pair (fit_pair_ego).

    grays: list of T gray uint8 frames; boxes: optional per-frame vehicle boxes (excluded from the ego fit).
    Returns {
      'pairs': list of T-1 dicts {t, ids, p0, p1, status, status_lk, fb_err, H, ego_inliers, n_redetected},
      'tracks': {track_id: (T, 2) float array, nan where not tracked},
      'n_redetect_events': int}.
    A track is one corner followed from its detection until it is lost (lost points are not revived).
    """
    fc = cfg['flow']
    T = len(grays)
    pts = detect_corners(grays[0], fc['features'])
    ids = np.arange(len(pts))
    next_id = len(pts)
    tracks = {int(i): np.full((T, 2), np.nan) for i in ids}
    for i, p in zip(ids, pts):
        tracks[int(i)][0] = p
    pairs, n_events = [], 0
    for t in range(T - 1):
        n_new = 0
        if len(pts) < int(fc['min_tracks']):       # re-detect on frame t, away from surviving points
            new = detect_corners(grays[t], fc['features'],
                                 _redetect_mask(grays[t].shape, pts, fc['features']['min_distance']))
            if len(new):
                n_events += 1
                n_new = len(new)
                new_ids = np.arange(next_id, next_id + n_new)
                next_id += n_new
                for i, p in zip(new_ids, new):
                    tracks[int(i)] = np.full((T, 2), np.nan)
                    tracks[int(i)][t] = p
                pts = np.vstack([pts, new]).astype(np.float32)
                ids = np.concatenate([ids, new_ids])
        r = lk_step(grays[t], grays[t + 1], pts, cfg)
        keep = r['status']
        H, ego_inl = fit_pair_ego(pts, r['p1'], keep, cfg, None if boxes is None else boxes[t])
        pairs.append({'t': t, 'ids': ids.copy(), 'p0': pts.copy(), 'p1': r['p1'], 'status': keep,
                      'status_lk': r['status_lk'], 'fb_err': r['fb_err'], 'H': H, 'ego_inliers': ego_inl,
                      'n_redetected': n_new})
        for i, p in zip(ids[keep], r['p1'][keep]):
            tracks[int(i)][t + 1] = p
        pts, ids = r['p1'][keep].astype(np.float32), ids[keep]
    return {'pairs': pairs, 'tracks': tracks, 'n_redetect_events': n_events}


def ego_chain(pairs, n_frames) -> list:
    """Cumulative ego homographies frame 0 -> t from track_clip pairs (identity at t = 0).
    A pair whose fit failed is treated as identity (and so becomes a constant-position step)."""
    Hs = [np.eye(3)]
    for p in pairs[:n_frames - 1]:
        H = p['H'] if p['H'] is not None else np.eye(3)
        Hs.append(H @ Hs[-1])
    return Hs


def track_points(grays, pts, cfg, use_fb=True, pair_hs=None) -> np.ndarray:
    """Follow given points (e.g. clicked on frame 0) frame by frame with LK. Returns (P, T, 2) positions,
    nan from the first frame a point is lost onwards. use_fb False = keep any converged LK track.
    pair_hs: list of per-pair homographies (t -> t+1); if given, LK starts from H p (ego initial guess)."""
    P, T = len(pts), len(grays)
    out = np.full((P, T, 2), np.nan)
    cur = np.asarray(pts, np.float32).reshape(-1, 2)
    alive = in_frame(cur, grays[0].shape)
    out[alive, 0] = cur[alive]
    for t in range(T - 1):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        init = None
        if pair_hs is not None and pair_hs[t] is not None:
            init = apply_h(pair_hs[t], cur[idx]).astype(np.float32)
        r = lk_step(grays[t], grays[t + 1], cur[idx], cfg, init=init)
        ok = r['status'] if use_fb else r['status_lk']
        alive[idx[~ok]] = False
        cur[idx[ok]] = r['p1'][ok]
        out[idx[ok], t + 1] = r['p1'][ok]
    return out


def predict_arms(grays, pts, cfg, clip=None, boxes=None) -> dict:
    """Positions (P, T, 2) of the given frame-0 points under every arm in ARMS. clip: a track_clip result
    for the same frames (computed if None); it gives the ego homographies (fitted on ALL corners, not the
    evaluated points). The 'ego_h' arm is what the point would do if it moved only with the camera."""
    clip = clip or track_clip(grays, cfg, boxes)
    T = len(grays)
    Hs = ego_chain(clip['pairs'], T)
    pts = np.asarray(pts, float).reshape(-1, 2)
    ego = np.stack([apply_h(H, pts) for H in Hs], 1) if len(pts) else np.zeros((0, T, 2))
    ego[~in_frame(ego.reshape(-1, 2), grays[0].shape).reshape(ego.shape[:2])] = np.nan
    pair_hs = [p['H'] for p in clip['pairs']]
    return {'lk_fb': track_points(grays, pts, cfg, True), 'lk_nofb': track_points(grays, pts, cfg, False),
            'lk_ego_init': track_points(grays, pts, cfg, True, pair_hs), 'ego_h': ego,
            'const': np.repeat(pts[:, None, :], T, 1)}


# ---------------------------------------------------------------- metrics shared by synthetic and manual labels

def point_errors(gt, pred) -> np.ndarray:
    """(P, T) endpoint error px; nan where gt is missing; inf where gt exists but pred is lost (nan)."""
    e = np.linalg.norm(np.asarray(pred, float) - np.asarray(gt, float), axis=-1)
    g = np.isfinite(gt).all(-1)
    p = np.isfinite(pred).all(-1)
    e[~g] = np.nan
    e[g & ~p] = np.inf
    return e


def gap_metrics(err, frames, drift_px) -> pd.DataFrame:
    """Per evaluated frame index (gap = frame - 0): n (gt points), lost fraction, drifted fraction
    (tracked but > drift_px off), fail = lost or drifted, EPE mean / median over tracked points."""
    rows = []
    for f in frames:
        e = err[:, f]
        e = e[~np.isnan(e)]
        tracked = e[np.isfinite(e)]
        n = len(e)
        rows.append({'gap': int(f), 'n': n, 'lost': float(np.mean(np.isinf(e))) if n else np.nan,
                     'drifted': float(np.mean(np.isfinite(e) & (e > drift_px))) if n else np.nan,
                     'fail': float(np.mean(np.isinf(e) | (e > drift_px))) if n else np.nan,
                     'epe_mean': float(tracked.mean()) if len(tracked) else np.nan,
                     'epe_median': float(np.median(tracked)) if len(tracked) else np.nan})
    return pd.DataFrame(rows)


def unit_summary(errs, frames, drift_px) -> dict:
    """Per-unit (sequence or clip) numbers at each gap, for paired bootstrap over units:
    {arm: {gap: {'fail', 'epe_mean'}}} plus 'epe_on_lk' {arm: {gap: mean EPE on points lk_fb tracked}}
    (same points for every arm, so the difference is paired at the point level too)."""
    out, on_lk = {}, {}
    lk = errs['lk_fb']
    for a, e in errs.items():
        out[a], on_lk[a] = {}, {}
        for f in frames:
            g = ~np.isnan(e[:, f])
            ef = e[g, f]
            fin = ef[np.isfinite(ef)]
            out[a][f] = {'fail': float(np.mean(np.isinf(ef) | (ef > drift_px))) if len(ef) else np.nan,
                         'epe_mean': float(fin.mean()) if len(fin) else np.nan}
            both = np.isfinite(lk[:, f]) & np.isfinite(e[:, f])
            on_lk[a][f] = float(e[both, f].mean()) if both.any() else np.nan
    return {'arms': out, 'epe_on_lk': on_lk}


def paired_table(units, frames, bs, seed) -> pd.DataFrame:
    """Paired bootstrap (rsa.evaluate.paired_bootstrap_ci, BCa) over units of lk_fb - other arm:
    fail rate and mean EPE on the points lk_fb kept. Units are sequences / clips, not points, because
    points of one sequence share the same warp and are not independent."""
    from rsa import evaluate
    rows = []
    for f in frames:
        for other in ARMS:
            if other == 'lk_fb':
                continue
            for metric in ('fail', 'epe_on_lk'):
                if metric == 'fail':
                    d = [u['arms']['lk_fb'][f]['fail'] - u['arms'][other][f]['fail'] for u in units]
                else:
                    d = [u['epe_on_lk']['lk_fb'][f] - u['epe_on_lk'][other][f] for u in units]
                ci = evaluate.paired_bootstrap_ci(d, int(bs['n_resamples']), seed, float(bs['confidence']))
                rows.append({'gap': int(f), 'comparison': f'lk_fb - {other}', 'metric': metric,
                             'mean': ci['mean'], 'low': ci['low'], 'high': ci['high'], 'n_units': ci['n']})
    return pd.DataFrame(rows)


def arm_table(all_err, frames, drift_px) -> pd.DataFrame:
    """Pooled point-level table: one row per arm and gap (all units concatenated)."""
    rows = []
    for a in ARMS:
        e = np.concatenate([x[a] for x in all_err], 0) if all_err else np.zeros((0, max(frames) + 1))
        g = gap_metrics(e, frames, drift_px)
        g.insert(0, 'arm', a)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- synthetic sequences (exact ground truth)

def _about(H, c):
    """Conjugate H so it acts about point c instead of the origin."""
    T = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1]], float)
    return T @ H @ np.linalg.inv(T)


def synthetic_homographies(motion, n_frames, sc, vp, rng, image_wh=(1280, 720)) -> list:
    """Cumulative homographies frame 0 -> t (t = 0..n_frames-1) for one synthetic sequence.

    motion: 'forward' (zoom about the vanishing point vp by s**t, s ~ U(forward_scale)), 'fast_forward' (same,
    s ~ U(fast_forward_scale): near-field displacements of 15 to 30 px per frame, as on a highway), 'yaw' (camera
    rotation about the vertical axis, H = K R K^-1 with f = sc.f_px, principal point = image centre,
    yaw t * U(yaw_deg) with random sign), 'shake' (independent per-frame jitter: translation N(0, shake_px),
    roll N(0, shake_roll_deg) about the image centre; no drift), 'combined' (shake o yaw o forward).
    ASSUMPTION: forward motion as a zoom about the VP is exact for a fronto-parallel plane only; a real
    road plane has depth-dependent flow. It is a fair test of the tracker (known motion, real texture),
    not a model of real ego-motion.
    """
    w, h = image_wh
    c = (w / 2.0, h / 2.0)
    K = np.array([[sc['f_px'], 0, c[0]], [0, sc['f_px'], c[1]], [0, 0, 1]], float)
    s = rng.uniform(*sc['fast_forward_scale' if motion == 'fast_forward' else 'forward_scale'])
    yaw = np.deg2rad(rng.uniform(*sc['yaw_deg'])) * rng.choice([-1, 1])
    Hs = []
    for t in range(n_frames):
        Hf = _about(np.diag([s ** t, s ** t, 1.0]), vp)
        a = yaw * t
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Hy = K @ R @ np.linalg.inv(K)
        if t == 0:
            Hs_ = np.eye(3)
        else:
            dx, dy = rng.normal(0, sc['shake_px'], 2)
            r = np.deg2rad(rng.normal(0, sc['shake_roll_deg']))
            Hs_ = _about(np.array([[np.cos(r), -np.sin(r), dx], [np.sin(r), np.cos(r), dy], [0, 0, 1]]), c)
        H = {'forward': Hf, 'fast_forward': Hf, 'yaw': Hy, 'shake': Hs_, 'combined': Hs_ @ Hy @ Hf}[motion]
        Hs.append(H / H[2, 2])
    return Hs


def synthetic_sequence(src_bgr, Hs, noise_sigma, rng) -> list:
    """Warp one real frame by each H (frame 0 -> t, BORDER_REFLECT101) and add Gaussian sensor noise.
    Every frame is warped from the source (not chained), so blur does not accumulate. Returns gray frames."""
    g = to_gray(src_bgr).astype(np.float32)
    h, w = g.shape
    out = []
    for H in Hs:
        f = cv2.warpPerspective(g, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        f = f + rng.normal(0, noise_sigma, f.shape).astype(np.float32)
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return out


def _paint_mask(gray):
    """Bright thin markings (lane paint), white top-hat > 25: used to tag drifted points that sit on dashes."""
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    return th > 25


def run_synthetic(cfg, sources, seed) -> dict:
    """E10 synthetic part. sources: list of (name, BGR frame). For every source and motion type, build a
    sequence, detect corners on frame 0, predict every arm, compare with exact GT H_t p.
    Returns {'units': [...], 'err': {motion: [per-unit err dict]}, 'drift_fb_ok': {...}, 'examples': {...}}."""
    fc = cfg['flow']
    sc, drift = fc['synthetic'], float(fc['eval']['drift_px'])
    from rsa import lanes
    vp = vanishing_point(lanes.load_camera(cfg['camera']))
    frames = [int(f) - 1 for f in fc['labels']['frames'][1:]]
    rng = np.random.default_rng(seed)
    units, errs, drift_info, examples = [], {m: [] for m in sc['motions']}, {m: [0, 0, 0] for m in sc['motions']}, {}
    for name, img in sources:
        for motion in sc['motions']:
            Hs = synthetic_homographies(motion, int(sc['n_frames']), sc, vp, rng)
            grays = synthetic_sequence(img, Hs, float(sc['noise_sigma']), rng)
            p0 = detect_corners(grays[0], fc['features'])
            gt = np.stack([apply_h(H, p0) for H in Hs], 1)
            gt[~in_frame(gt.reshape(-1, 2), grays[0].shape).reshape(gt.shape[:2])] = np.nan
            arms = predict_arms(grays, p0, cfg)
            e = {a: point_errors(gt, arms[a]) for a in ARMS}
            errs[motion].append(e)
            u = unit_summary(e, frames, drift)
            u.update(source=name, motion=motion, n_points=len(p0))
            units.append(u)
            # drifted although the FB check kept them: the failures FB cannot see (aliasing-like)
            last = frames[-1]
            el = e['lk_fb'][:, last]
            bad = np.isfinite(el) & (el > drift)
            paint = _paint_mask(grays[0])
            on_paint = np.array([paint[int(y), int(x)] for x, y in p0[bad]], bool) if bad.any() else np.zeros(0, bool)
            drift_info[motion][0] += int(np.isfinite(el).sum())
            drift_info[motion][1] += int(bad.sum())
            drift_info[motion][2] += int(on_paint.sum())
            if motion not in examples:
                examples[motion] = (grays, p0, arms, gt)
    return {'units': units, 'err': errs, 'drift_fb_ok': drift_info, 'examples': examples, 'frames': frames}


# ---------------------------------------------------------------- real clips

def clip_dirs(cfg, lc) -> list[str]:
    """Rule-chosen clip folders: every lc.every-th clip of the sorted TuSimple lc.split split, from the first,
    at most lc.n_clips. The rule is fixed in the config before any result is looked at."""
    from rsa import data
    ids = sorted(data.read_splits(cfg['paths']['splits'], 'tusimple')[lc['split']])
    ids = ids[::int(lc['every'])][:int(lc.get('n_clips') or len(ids))]
    return [os.path.join(cfg['paths']['tusimple_root'], os.path.dirname(i)) for i in ids]


def clip_key(clip_dir) -> str:
    """'<date>_<clip>' file-safe id of a TuSimple clip folder (used for label file names)."""
    parts = os.path.normpath(clip_dir).split(os.sep)
    return f'{parts[-2]}_{parts[-1]}'


def load_clip(clip_dir, n=20) -> list:
    """Frames 1..n of a TuSimple clip as BGR images (None where unreadable)."""
    return [cv2.imread(os.path.join(clip_dir, f'{k}.jpg'), cv2.IMREAD_COLOR) for k in range(1, n + 1)]


def vehicle_boxes(frames_bgr, cfg, cache_path=None) -> list:
    """Per-frame tracked vehicle boxes (list of (M, 4) x, y, w, h) for one clip: COCO detector proposals
    (rsa.proposals, region proposer only, as in video mode) on every frame -> rsa.tracking (SORT-style),
    so a box survives a frame where the detector misses it. Class is not needed here: any vehicle.
    Cached as JSON (the detector is the slow part). On a detector error: empty boxes and a warning."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            return [np.asarray(b, float).reshape(-1, 4) for b in json.load(f)]
    from rsa import proposals, tracking
    from rsa import models
    bc = cfg['flow']['boxes']
    tc = {k: float(v) if k not in ('max_age', 'min_hits') else int(v) for k, v in cfg['video']['track'].items()}
    dev = str(models.get_device(bc['device'])).split(':')[0]
    st, out = tracking.tracker_new(), []
    try:
        for img in frames_bgr:
            props = proposals.detector_proposals(img, float(bc['score_thr']), float(bc['min_side']), dev)
            d = props[['x', 'y', 'width', 'height']].to_numpy(float)
            probs = np.tile([0.0, 1.0, 0.0, 0.0], (len(d), 1))
            st, rows = tracking.tracker_step(st, d, probs, tc)
            out.append(np.array([[r['x'], r['y'], r['width'], r['height']] for r in rows], float).reshape(-1, 4))
    except Exception as e:  # detector weights missing etc.: the flow part still runs, without boxes
        log.warning('vehicle boxes unavailable (%s); flow runs without boxes', e)
        return [np.zeros((0, 4)) for _ in frames_bgr]
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'w') as f:
            json.dump([b.tolist() for b in out], f)
    return out


def classify_failures(pair, g0, g1, boxes0, boxes1, cfg) -> np.ndarray:
    """Cause of each LOST point of one frame pair (status False), by a fixed rule cascade (first match):
    left_frame (ego-predicted position, or LK p1, outside the frame), on_vehicle (p0 inside a vehicle box),
    occluded_by_vehicle (predicted p1 inside a box at t+1 but p0 outside boxes at t), large_motion_or_blur
    (predicted displacement > failures.large_motion_px, or frame t+1 sharpness < failures.blur_frac of
    frame t), low_texture (std of the 15x15 patch at p0 < failures.low_texture_std), other.
    Returns an object array of category names for the lost points (in pair order)."""
    fcf = cfg['flow']['failures']
    lost = ~pair['status']
    p0 = pair['p0'][lost]
    if len(p0) == 0:
        return np.zeros(0, object)
    pred = apply_h(pair['H'], p0) if pair['H'] is not None else pair['p1'][lost].astype(float)
    h, w = g0.shape
    left = ~in_frame(pred, g0.shape, float(cfg['flow']['border_px'])) | \
        ~in_frame(pair['p1'][lost], g0.shape, float(cfg['flow']['border_px']))
    onv = points_in_boxes(p0, boxes0)
    occ = points_in_boxes(pred, boxes1) & ~onv
    big = np.linalg.norm(pred - p0, axis=1) > float(fcf['large_motion_px'])
    sharp0 = cv2.Laplacian(g0, cv2.CV_64F).var()
    sharp1 = cv2.Laplacian(g1, cv2.CV_64F).var()
    blur = sharp1 < float(fcf['blur_frac']) * sharp0
    r = 7
    std = np.array([g0[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1].std() for x, y in p0])
    low = std < float(fcf['low_texture_std'])
    cats = np.full(len(p0), 'other', object)
    for name, m in reversed([('left_frame', left), ('on_vehicle', onv), ('occluded_by_vehicle', occ),
                             ('large_motion_or_blur', big | blur), ('low_texture', low)]):
        cats[m] = name
    return cats


def analyze_clip(frames_bgr, boxes, cfg, vp) -> dict:
    """Real-clip statistics for one clip: forward-backward errors, survival, ego fit, residuals inside /
    outside vehicle boxes, outward-flow fraction, FOE, failure causes. Returns a dict of numbers plus
    'clip' (track_clip result), 'causes' (list per pair) for drawing examples."""
    fc = cfg['flow']
    grays = [to_gray(f) for f in frames_bgr]
    clip = track_clip(grays, cfg, boxes)
    fb_all, rin, rout, outward, foes, inl, causes, n_kept, n_tried, sus, mov = [], [], [], [], [], [], [], 0, 0, 0, 0
    roff = []
    big_res = float(fc['residual_thr_px'])
    horizon = float(fc['ego']['horizon_y'])
    for k, p in enumerate(clip['pairs']):
        t = p['t']
        fb_all.append(p['fb_err'][np.isfinite(p['fb_err'])])
        n_tried += len(p['p0'])
        kept = p['status']
        n_kept += int(kept.sum())
        c = classify_failures(p, grays[t], grays[t + 1], boxes[t], boxes[t + 1], cfg)
        causes.append(c)
        if p['H'] is None or not kept.any():
            continue
        q0, q1 = p['p0'][kept], p['p1'][kept]
        used = kept & ego_select(p['p0'], cfg, boxes[t])
        inl.append(float(p['ego_inliers'][used].mean()) if used.any() else np.nan)
        res = np.linalg.norm(residual_flow(q0, q1, p['H']), axis=1)
        inb = points_in_boxes(q0, boxes[t])
        road = q0[:, 1] > horizon + float(fc['ego']['road_margin_px'])
        rin.extend(res[inb])
        rout.extend(res[~inb & road])
        roff.extend(res[~inb & ~road])
        below = road
        flow = q1 - q0
        mv = np.linalg.norm(flow, axis=1) > 0.5
        sel = below & mv & ~inb
        if sel.any():
            outward.append(float(np.mean(((q0[sel] - vp) * flow[sel]).sum(1) > 0)))
        foes.append(focus_of_expansion(q0[~inb], q1[~inb]))
        sus += int((~inb & below & (res > big_res)).sum())
        mov += int((inb & (res > big_res)).sum())
    fb = np.concatenate(fb_all) if fb_all else np.zeros(0)
    tr = np.stack(list(clip['tracks'].values())) if clip['tracks'] else np.zeros((0, len(grays), 2))
    first = np.isfinite(tr[:, 0]).all(1)
    surv = float(np.isfinite(tr[first, -1]).all(1).mean()) if first.any() else np.nan
    allc = np.concatenate(causes) if causes else np.zeros(0, object)
    foes = np.array(foes).reshape(-1, 2)
    return {'n_pairs': len(clip['pairs']), 'n_point_steps': n_tried, 'kept_frac': n_kept / max(n_tried, 1),
            'fb_median': float(np.median(fb)) if len(fb) else np.nan,
            'fb_p90': float(np.percentile(fb, 90)) if len(fb) else np.nan,
            'fb_over_thr': float(np.mean(fb > float(fc['fb_thresh_px']))) if len(fb) else np.nan,
            'lk_fail_frac': 1 - len(fb) / max(n_tried, 1),
            'survival_19': surv, 'redetect_events': clip['n_redetect_events'],
            'ego_inlier_frac': float(np.mean(inl)) if inl else np.nan,
            'res_median_in_box': float(np.median(rin)) if rin else np.nan,
            'res_median_road': float(np.median(rout)) if rout else np.nan,
            'res_median_offroad': float(np.median(roff)) if roff else np.nan,
            'n_in_box': len(rin), 'n_road': len(rout), 'n_offroad': len(roff),
            'outward_frac': float(np.mean(outward)) if outward else np.nan,
            'foe_x': float(np.nanmedian(foes[:, 0])) if len(foes) else np.nan,
            'foe_y': float(np.nanmedian(foes[:, 1])) if len(foes) else np.nan,
            'ego_inconsistent_road': sus, 'kept_moving_vehicle': mov,
            **{f'fail_{c}': int((allc == c).sum()) for c in FAIL_CATS},
            'clip': clip, 'causes': causes, 'fb': fb}


# ---------------------------------------------------------------- manual labels

def label_path(label_dir, clip_dir) -> str:
    return os.path.join(label_dir, f'{clip_key(clip_dir)}.json')


def read_point_labels(path, frames) -> tuple[np.ndarray, list[dict]]:
    """Read one label JSON (written by tools/label_points.py). Returns (gt (P, 20, 2) with nan where the
    point was not clicked / marked not visible, the point records). Frames are 1-based in the file."""
    with open(path) as f:
        d = json.load(f)
    pts = d['points']
    gt = np.full((len(pts), 20, 2), np.nan)
    for i, p in enumerate(pts):
        for k, xy in p['xy'].items():
            if xy is not None and int(k) in frames:
                gt[i, int(k) - 1] = xy
    return gt, pts


def evaluate_labels(cfg, clips) -> dict:
    """Compare every arm with the clicked points on the rule-chosen clips. Tracking starts from the point
    clicked on frame 1 (points not clicked on frame 1 are skipped). Returns {'status': 'pending manual
    labels' | 'ok', 'n_files', 'missing' [...], 'units', 'err', 'by_kind'}."""
    lc = cfg['flow']['labels']
    frames = [int(f) - 1 for f in lc['frames'][1:]]
    drift = float(cfg['flow']['eval']['drift_px'])
    missing, units, errs, kinds = [], [], [], []
    for c in clips:
        p = label_path(lc['dir'], c)
        if not os.path.exists(p):
            missing.append(os.path.basename(p))
            continue
        gt, recs = read_point_labels(p, lc['frames'])
        keep = np.isfinite(gt[:, 0]).all(1)
        gt, recs = gt[keep], [r for r, k in zip(recs, keep) if k]
        if not len(gt):
            continue
        grays = [to_gray(f) for f in load_clip(c)]
        arms = predict_arms(grays, gt[:, 0], cfg)
        e = {a: point_errors(gt, arms[a]) for a in ARMS}
        errs.append(e)
        kinds.extend(r.get('kind', 'other') for r in recs)
        u = unit_summary(e, frames, drift)
        u.update(clip=clip_key(c), n_points=len(gt))
        units.append(u)
    status = 'ok' if units else 'pending manual labels'
    return {'status': status, 'n_files': len(units), 'missing': missing, 'units': units, 'err': errs,
            'kinds': kinds, 'frames': frames}


# ---------------------------------------------------------------- pictures

def _crop(img, c, r=60):
    h, w = img.shape[:2]
    x, y = int(np.clip(c[0], r, w - r - 1)), int(np.clip(c[1], r, h - r - 1))
    return img[y - r:y + r, x - r:x + r], (c[0] - (x - r), c[1] - (y - r))


def failure_examples(frames_bgr, pair, causes, cat, n=2, r=60) -> np.ndarray | None:
    """Side-by-side crops (frame t | frame t+1, 3x) of up to n lost points of category cat in one pair.
    Yellow dot = point at t; red = LK p1 (rejected); cyan = ego-predicted position."""
    lost = np.flatnonzero(~pair['status'])
    sel = lost[causes == cat][:n]
    if len(sel) == 0:
        return None
    t = pair['t']
    tiles = []
    for i in sel:
        p0 = pair['p0'][i]
        a, q0 = _crop(frames_bgr[t], p0, r)
        b, _ = _crop(frames_bgr[t + 1], p0, r)
        a, b = a.copy(), b.copy()
        off = np.asarray(q0) - p0
        cv2.circle(a, tuple(int(v) for v in q0), 3, (0, 255, 255), -1)
        cv2.circle(b, tuple(int(v) for v in pair['p1'][i] + off), 3, (0, 0, 255), -1)
        if pair['H'] is not None:
            e = apply_h(pair['H'], p0[None])[0] + off
            cv2.circle(b, tuple(int(v) for v in e), 3, (255, 255, 0), 1)
        tiles.append(cv2.resize(np.hstack([a, np.full((2 * r, 4, 3), 255, np.uint8), b]), None, fx=3, fy=3,
                                interpolation=cv2.INTER_NEAREST))
    return np.vstack(tiles)


def arrow_picture(frame_bgr, pair, boxes, cfg, residual=False) -> np.ndarray:
    """Flow arrows for one pair (green kept, red FB-rejected), vehicle boxes in blue. residual True:
    arrows of the residual after removing the ego homography (only kept vectors), drawn from p0."""
    dc = cfg['flow']['draw']
    img = frame_bgr.copy()
    for x, y, w, h in np.asarray(boxes).reshape(-1, 4):
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), BOX_COLOR, 2)
    if residual and pair['H'] is not None:
        k = pair['status']
        q0 = pair['p0'][k].astype(float)
        q1 = q0 + residual_flow(q0, pair['p1'][k], pair['H'])
        inb = points_in_boxes(q0, boxes)
        out = draw_flow_arrows(img, q0[~inb], q1[~inb], np.ones((~inb).sum(), bool), float(dc['residual_scale']),
                               2, float(dc['tip_length']))
        return draw_flow_arrows(out, q0[inb], q1[inb], np.ones(inb.sum(), bool), float(dc['residual_scale']), 2,
                                float(dc['tip_length']), color=(255, 0, 255))
    return draw_flow_arrows(img, pair['p0'], pair['p1'], pair['status'], float(dc['arrow_scale']), 2,
                            float(dc['tip_length']))


def _caption(img, text):
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- video overlay (optional, off by default)

def video_arrows_step(state, img_bgr, cfg, canvas=None) -> tuple[dict, np.ndarray]:
    """Per-frame helper for rsa.video (video.flow_arrows true): LK + FB from the previous frame on the clean
    frame img_bgr, kept arrows (previous -> current position, x flow.draw.arrow_scale) drawn on canvas
    (default img_bgr). state {} on the first frame. Returns (state, drawn image)."""
    g = to_gray(img_bgr)
    out = img_bgr if canvas is None else canvas
    if state.get('g') is not None and len(state['p']):
        r = lk_step(state['g'], g, state['p'], cfg)
        out = draw_flow_arrows(out, state['p'], r['p1'], r['status'], float(cfg['flow']['draw']['arrow_scale']),
                               2, float(cfg['flow']['draw']['tip_length']), draw_lost=False)
        p = r['p1'][r['status']]
    else:
        p = np.zeros((0, 2), np.float32)
    if len(p) < int(cfg['flow']['min_tracks']):
        p = detect_corners(g, cfg['flow']['features'])
    return {'g': g, 'p': p}, out


# ---------------------------------------------------------------- E10 runner

def _bs_rows(vals, bs, seed, label):
    from rsa import evaluate
    ci = evaluate.paired_bootstrap_ci(vals, int(bs['n_resamples']), seed, float(bs['confidence']))
    return {'quantity': label, 'mean': ci['mean'], 'low': ci['low'], 'high': ci['high'], 'n_clips': ci['n']}


def run_e10(cfg, limit=None) -> dict:
    """E10 end to end. Writes runs/<name>/{metrics.md, metrics.json, synthetic_units.csv, real_clips.csv,
    arrows_*.png, residual_*.png, farneback_*.png, synthetic_*.png, failures_*.png, cache/}.
    limit: number of synthetic sources and real clips (smoke runs).
    (1) synthetic sequences with exact GT: every arm, paired bootstrap over sequences;
    (2) real rule-chosen clips: forward-backward stats, ego-motion fit, residual inside / outside boxes,
        failure causes, example pictures;
    (3) manual labels: compared if annotations/flow_points/*.json exist, else 'pending manual labels'."""
    from rsa import evaluate, lanes
    t0 = time.perf_counter()
    fc, bs = cfg['flow'], cfg['bootstrap']
    seed = int(cfg.get('seed', 0))
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    drift = float(fc['eval']['drift_px'])
    vp = vanishing_point(lanes.load_camera(cfg['camera']))

    # (1) synthetic
    src_clips = clip_dirs(cfg, fc['synthetic'])[:limit]
    sources = [(clip_key(c), cv2.imread(os.path.join(c, '1.jpg'))) for c in src_clips]
    sources = [s for s in sources if s[1] is not None]
    syn = run_synthetic(cfg, sources, seed)
    frames = syn['frames']
    syn_tabs, syn_paired = [], []
    for m in fc['synthetic']['motions']:
        t = arm_table(syn['err'][m], frames, drift)
        t.insert(0, 'motion', m)
        syn_tabs.append(t)
        pt = paired_table([u for u in syn['units'] if u['motion'] == m], frames, bs, seed)
        pt.insert(0, 'motion', m)
        syn_paired.append(pt)
    syn_tab = pd.concat(syn_tabs, ignore_index=True)
    syn_pair = pd.concat(syn_paired, ignore_index=True)
    syn_tab.to_csv(os.path.join(out_dir, 'synthetic_arms.csv'), index=False)
    syn_pair.to_csv(os.path.join(out_dir, 'synthetic_paired.csv'), index=False)
    drift_rows = pd.DataFrame([{'motion': m, 'tracked_at_last_gap': v[0], 'drifted_but_fb_kept': v[1],
                                'of_which_on_lane_paint': v[2]} for m, v in syn['drift_fb_ok'].items()])
    for m, (grays, p0, arms, gt) in syn['examples'].items():
        g = cv2.cvtColor(grays[-1], cv2.COLOR_GRAY2BGR)
        lk = arms['lk_fb'][:, -1]
        ok = np.isfinite(lk).all(1) & np.isfinite(gt[:, -1]).all(1)
        pic = draw_flow_arrows(g, gt[ok, -1], lk[ok], np.linalg.norm(lk[ok] - gt[ok, -1], axis=1) <= drift, 1.0, 1)
        pic = draw_flow_arrows(pic, p0[ok], gt[ok, -1], np.ones(ok.sum(), bool), 1.0, 1, color=(255, 255, 0))
        cv2.imwrite(os.path.join(out_dir, f'synthetic_{m}.png'),
                    _caption(pic, f'synthetic {m}: cyan = true motion frame 1 -> 20; green/red = LK error (red > {drift:g} px)'))
    log.info('synthetic done: %d sequences (%.0f s)', len(syn['units']), time.perf_counter() - t0)

    # (2) real clips
    clips = clip_dirs(cfg, fc['labels'])[:limit]
    rows, fbs, saved_fail = [], [], {c: 0 for c in FAIL_CATS}
    for ci, c in enumerate(clips):
        fr = load_clip(c)
        if any(f is None for f in fr):
            log.warning('clip %s has unreadable frames, skipped', c)
            continue
        boxes = vehicle_boxes(fr, cfg, os.path.join(out_dir, 'cache', f'boxes_{clip_key(c)}.json'))
        a = analyze_clip(fr, boxes, cfg, vp)
        fbs.append(a['fb'])
        rows.append({'clip': clip_key(c), **{k: v for k, v in a.items() if k not in ('clip', 'causes', 'fb')}})
        pairs = a['clip']['pairs']
        mid = min(9, len(pairs) - 1)
        if ci < int(fc['draw']['n_clip_pictures']):
            key = clip_key(c)
            cv2.imwrite(os.path.join(out_dir, f'arrows_{key}.png'), _caption(
                arrow_picture(fr[mid], pairs[mid], boxes[mid], cfg),
                f'LK frame {mid + 1}->{mid + 2}, arrows x{fc["draw"]["arrow_scale"]:g}: green kept, red FB-rejected'))
            cv2.imwrite(os.path.join(out_dir, f'residual_{key}.png'), _caption(
                arrow_picture(fr[mid], pairs[mid], boxes[mid], cfg, residual=True),
                f'residual after ego homography x{fc["draw"]["residual_scale"]:g}: green road/static, magenta in vehicle boxes'))
            dfl = dense_flow(to_gray(fr[mid]), to_gray(fr[mid + 1]), fc['farneback'])
            cv2.imwrite(os.path.join(out_dir, f'farneback_{key}.png'),
                        _caption(np.hstack([fr[mid], flow_to_color(dfl)]), 'Farneback: hue = direction, brightness = speed'))
        for p, causes in zip(pairs, a['causes']):
            for cat in FAIL_CATS:
                if saved_fail[cat] < int(fc['failures']['n_examples']):
                    pic = failure_examples(fr, p, causes, cat, n=1)
                    if pic is not None:
                        saved_fail[cat] += 1
                        cv2.imwrite(os.path.join(out_dir, f'failures_{cat}_{saved_fail[cat]}.png'), pic)
        log.info('clip %d/%d %s done (%.0f s)', ci + 1, len(clips), c, time.perf_counter() - t0)
    real = pd.DataFrame(rows)
    real.to_csv(os.path.join(out_dir, 'real_clips.csv'), index=False)
    fb = np.concatenate(fbs) if fbs else np.zeros(0)
    real_ci = pd.DataFrame([
        _bs_rows(real['fb_median'], bs, seed, 'per-clip median FB error (px)'),
        _bs_rows(real['kept_frac'], bs, seed, 'kept fraction per frame pair'),
        _bs_rows(real['survival_19'], bs, seed, 'frame-1 corners alive at frame 20'),
        _bs_rows(real['ego_inlier_frac'], bs, seed, 'ego homography inlier fraction'),
        _bs_rows(real['outward_frac'], bs, seed, 'road vectors pointing away from the VP'),
        _bs_rows(real['res_median_road'], bs, seed, 'median ego residual, road points outside boxes (px)'),
        _bs_rows(real['res_median_offroad'], bs, seed, 'median ego residual, above the road (px)'),
        _bs_rows(real['res_median_in_box'] - real['res_median_road'], bs, seed,
                 'median ego residual in vehicle boxes - road (px)'),
    ]) if len(real) else pd.DataFrame()
    fails = pd.DataFrame([{'category': c, 'count': int(real[f'fail_{c}'].sum()) if len(real) else 0} for c in FAIL_CATS])
    if len(real):
        tot = fails['count'].sum()
        fails['share'] = fails['count'] / max(tot, 1)
    kept_odd = pd.DataFrame([
        {'kept_vector_type': 'inside a vehicle box, ego residual > residual_thr_px (moving car: tracked, not ego motion)',
         'count': int(real['kept_moving_vehicle'].sum()) if len(real) else 0},
        {'kept_vector_type': 'road (below horizon + margin), outside boxes, ego residual > residual_thr_px (off-plane parallax, e.g. barriers, or a wrong match such as dash aliasing)',
         'count': int(real['ego_inconsistent_road'].sum()) if len(real) else 0}])

    # (3) manual labels
    lab = evaluate_labels(cfg, clips)
    if lab['status'] == 'ok':
        lab_tab = arm_table(lab['err'], lab['frames'], drift)
        lab_pair = paired_table(lab['units'], lab['frames'], bs, seed)
        lab_text = None
    else:
        lab_tab = lab_pair = None
        lab_text = (f"pending manual labels: 0 of {len(clips)} label files found in {fc['labels']['dir']}. "
                    f"Make them with `python tools/label_points.py --config configs/E10.yaml --clip <i>` for i = 0..{len(clips) - 1}, "
                    f"then rerun `python main.py exp configs/E10.yaml`.")

    met = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'seed': seed,
           'flow_cfg': fc, 'vanishing_point': vp.tolist(), 'eval_frame_gaps': frames,
           'synthetic': {'n_sequences': len(syn['units']), 'sources': [s[0] for s in sources],
                         'arms': syn_tab.to_dict('records'), 'paired': syn_pair.to_dict('records'),
                         'drifted_but_fb_kept': drift_rows.to_dict('records')},
           'real': {'clips': [clip_key(c) for c in clips], 'per_clip': real.to_dict('records'),
                    'pooled_fb': {'n': int(len(fb)), 'median': float(np.median(fb)) if len(fb) else None,
                                  'p90': float(np.percentile(fb, 90)) if len(fb) else None,
                                  'p99': float(np.percentile(fb, 99)) if len(fb) else None,
                                  'frac_over_thr': float(np.mean(fb > float(fc['fb_thresh_px']))) if len(fb) else None},
                    'ci': real_ci.to_dict('records'), 'failures': fails.to_dict('records'),
                    'kept_unexplained': kept_odd.to_dict('records')},
           'manual_labels': {'status': lab['status'], 'n_files': lab['n_files'], 'missing': lab['missing'],
                             'arms': None if lab_tab is None else lab_tab.to_dict('records'),
                             'paired': None if lab_pair is None else lab_pair.to_dict('records')},
           'seconds': time.perf_counter() - t0}
    gaps = ', '.join(str(f) for f in frames)
    sections = [
        ('Setup', f"Synthetic: {len(sources)} real TuSimple frames (frame 1 of every {fc['synthetic']['every']}th clip of the sorted "
                  f"{fc['synthetic']['split']} split) x motions {', '.join(fc['synthetic']['motions'])} = {len(syn['units'])} sequences of "
                  f"{fc['synthetic']['n_frames']} frames with known homographies (exact GT). Real: {len(real)} clips (every "
                  f"{fc['labels']['every']}th {fc['labels']['split']} clip, max {fc['labels']['n_clips']}), all 20 frames. Evaluated frame gaps "
                  f"from frame 1: {gaps} (frames {', '.join(str(f) for f in fc['labels']['frames'][1:])}). fail = lost or > {drift:g} px off. "
                  f"LK window {fc['lk']['win_size']}, {fc['lk']['max_level']} pyramid levels, FB threshold {fc['fb_thresh_px']} px, "
                  f"ego model {fc['ego']['method']} RANSAC {fc['ego']['ransac_thr_px']} px; standard values, not tuned on these data. "
                  f"Arms: " + '; '.join(f'{k} = {v}' for k, v in ARM_TEXT.items()) + '.'),
        ('Synthetic: point-level results per arm (pooled over sequences)', syn_tab),
        ('Synthetic: paired bootstrap over sequences, lk_fb minus other arm (95% BCa CI)', syn_pair),
        ('Synthetic: points the FB check kept that still drifted at the last gap (aliasing-like failures FB cannot see)', drift_rows),
        ('Real clips: per clip', real),
        ('Real clips: pooled forward-backward error (px, all LK point steps that converged)',
         pd.DataFrame([met['real']['pooled_fb']])),
        ('Real clips: bootstrap CIs over clips', real_ci),
        ('Real clips: causes of lost points (rule cascade, rsa.flow.classify_failures)', fails),
        ('Real clips: kept vectors the ego model does not explain', kept_odd),
        ('Manual labels (clicked points, tools/label_points.py)', lab_text if lab_text else lab_tab),
    ]
    if lab_pair is not None:
        sections.append(('Manual labels: paired bootstrap over clips, lk_fb minus other arm', lab_pair))
    evaluate.write_metrics(out_dir, met, sections)
    log.info('E10 done (%.0f s)', time.perf_counter() - t0)
    return met
