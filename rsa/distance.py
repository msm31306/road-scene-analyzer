"""Monocular distance to detected objects (phase 3, feature C, experiment E8).

Two estimators, both from one calibrated camera and no ground-truth depth:

1. ground plane: the bottom-centre of a box is ASSUMED to touch a flat road. It is mapped with the
   calibrated road homography H_road (IMAGE -> TOP px) and the top view is converted to metres with
   two scale factors: sx (lateral, m per TOP px) from the lane width ASSUMPTION (3.7 m) over the
   measured lane pair, sy (longitudinal) from the dashed-lane period ASSUMPTION (12.19 m) over the
   period measured in an extended top view of TuSimple TRAIN images (autocorrelation).
2. size prior: depth Z = f * H_real / h_px with ASSUMED typical class heights H_real.

What a homography gives about f (reasoning, checked in tests/test_distance.py):
H_road alone relates image px to TOP px of ARBITRARY anisotropic scale, so it cannot give f: any f
fits once the unknown top-view scales absorb it. With metric scales sx, sy the plane -> image map
G = H_inv @ diag(1/sx, -1/sy, 1) equals K [r1 r2 t] up to scale. ASSUMING square pixels, zero skew and
the principal point at the image centre, r1 . r2 = 0 and |r1| = |r2| constrain f. For a camera with
(almost) no yaw and roll relative to the lanes, r1 . r2 = 0 holds for every f, so only |r1| = |r2| is
left: one equation linking f and sy. f is therefore exactly as good as the dash-period assumption
(f * sy is roughly constant); it is not independent evidence. The same decomposition gives the camera
height, pitch and the camera foot point, hence the distance from the camera to the near edge of the
top view, all under the same assumptions.

Frames: IMAGE px (origin top-left), TOP px (camera_tusimple dst rectangle, extended upward for the
period measurement), PLANE metres X = sx * u (right), Y = -sy * v (forward), Z up. Reported
distances are in the VEHICLE frame: forward_m = Y - C_Y, lateral_m = X - C_X (C = camera centre).
"""
from __future__ import annotations

import json
import logging
import os
import time

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq
from scipy.signal import find_peaks

log = logging.getLogger('rsa.distance')

# Flags returned by estimate_distances (list per box).
FLAGS = ('outside_ground_plane',   # bottom point above the horizon or farther than max_distance_m
         'beyond_calibrated_range',  # ground point farther than the measured (extended) top view
         'truncated_bottom',       # box touches the image bottom: contact point not visible
         'truncated_top',          # box touches the image top: size prior unusable
         'unknown_class_height',   # no height prior for this label
         'high_variance_class',    # class height prior is wide (e.g. truck: pickup .. semi)
         'camera_mismatch')        # image size differs from the calibrated camera


# --------------------------------------------------------------------------------------
# Scale factors
# --------------------------------------------------------------------------------------

def extended_homography(H_road, extend_px):
    """IMAGE -> extended TOP: the calibrated top view shifted down by extend_px rows, so the band
    v in [-extend_px, 0) of the original top view (farther road) becomes visible. Same plane, same scale."""
    T = np.array([[1, 0, 0], [0, 1, float(extend_px)], [0, 0, 1]], np.float64)
    return T @ np.asarray(H_road, np.float64)


def label_lane_top(xs, ys, H, min_points=4, deg=1, v_min=None):
    """Fit x = poly(v) to labeled lane points mapped with H (IMAGE -> TOP). Returns np.polyval
    coefficients or None. Points above v_min (farther) are ignored (the fit is only used near the band
    where the profile is read)."""
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    ok = np.isfinite(xs)
    if ok.sum() < min_points:
        return None
    p = cv2.perspectiveTransform(np.stack([xs[ok], ys[ok]], 1)[None], np.asarray(H, np.float64))[0]
    if v_min is not None:
        p = p[p[:, 1] >= v_min]
    if len(p) < min_points or np.ptp(p[:, 1]) < 1:
        return None
    return np.polyfit(p[:, 1], p[:, 0], deg)


def measure_lane_width(df, H_road, rows=(0, 360, 719)):
    """Ego-lane width in TOP px from labels: per frame, line fits of the left / right ego labels in
    the top view, width = x_right - x_left at the given TOP rows. Returns (n_frames, len(rows))."""
    from rsa import data
    out = []
    for r in df.itertuples():
        li, ri = data.ego_lanes(r.lanes, r.h_samples, 1280)
        if li is None or ri is None:
            continue
        fl = label_lane_top(r.lanes[li], r.h_samples, H_road, min_points=5)
        fr = label_lane_top(r.lanes[ri], r.h_samples, H_road, min_points=5)
        if fl is None or fr is None:
            continue
        out.append([np.polyval(fr, v) - np.polyval(fl, v) for v in rows])
    return np.asarray(out, np.float64).reshape(-1, len(rows))


def lane_profile(top_bright, coeffs, half_width):
    """Max of a TOP-view brightness map within +-half_width px of the lane x(v), for every row v.
    Returns float (h,). Rows where the lane leaves the image give 0."""
    h, w = top_bright.shape[:2]
    v = np.arange(h)
    x = np.round(np.polyval(coeffs, v)).astype(np.int64)
    cols = x[:, None] + np.arange(-half_width, half_width + 1)[None, :]
    inside = (cols >= 0) & (cols < w)
    vals = top_bright[v[:, None], np.clip(cols, 0, w - 1)].astype(np.float64)
    return np.where(inside, vals, 0.0).max(1)


def _runs(on):
    """(starts, lengths) of True runs that are COMPLETE (do not touch either end of the profile)."""
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (st > 0) & (en < on.size)
    return st[keep], (en - st)[keep]


def dash_period(profile, mc, near_start=None):
    """Dash period (TOP rows) of one lane brightness profile by autocorrelation.

    Paint = profile > mc['tophat_thresh']. The binary profile is mean-subtracted and autocorrelated
    (biased estimate, so the first period wins over its multiples); the period is the highest local
    maximum between the first zero crossing and mc['lag_max'], refined with a parabola through the
    three samples around it. Quality gates (a solid line, Botts' dots or no paint must not count):
    paint fraction in [min_frac, max_frac], >= min_runs complete paint runs of >= min_run_px rows
    (Botts' dots are ~20 rows), autocorrelation peak >= min_ac.
    near_start: first row of the original top view; the median dash length is also reported for runs
    starting there (least blur). Returns a dict with ok, reason, period_px, ac_peak, frac, n_runs,
    dash_px, dash_px_near."""
    on = np.asarray(profile) > float(mc['tophat_thresh'])
    out = {'ok': False, 'reason': '', 'period_px': np.nan, 'ac_peak': np.nan, 'frac': float(on.mean()),
           'n_runs': 0, 'dash_px': np.nan, 'dash_px_near': np.nan}
    st, ln = _runs(on)
    big = ln >= int(mc['min_run_px'])
    out['n_runs'] = int(big.sum())
    if big.any():
        out['dash_px'] = float(np.median(ln[big]))
        if near_start is not None and (st[big] >= near_start).any():
            out['dash_px_near'] = float(np.median(ln[big][st[big] >= near_start]))
    if not (float(mc['min_frac']) <= out['frac'] <= float(mc['max_frac'])):
        out['reason'] = 'paint_fraction'
        return out
    if out['n_runs'] < int(mc['min_runs']):
        out['reason'] = 'few_dashes'
        return out
    s = on.astype(np.float64) - on.mean()
    n = s.size
    spec = np.fft.rfft(s, 2 * n)                    # autocorrelation via FFT (zero padded: no wrap)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    ac = ac / ac[0]
    neg = np.flatnonzero(ac < 0)
    if neg.size == 0:
        out['reason'] = 'no_zero_crossing'
        return out
    z0, hi = int(neg[0]), min(int(mc['lag_max']), n - 2)
    pk, _ = find_peaks(ac[z0:hi + 1])
    if pk.size == 0:
        out['reason'] = 'no_peak'
        return out
    j = int(pk[np.argmax(ac[z0 + pk])] + z0)
    a, b, c = ac[j - 1], ac[j], ac[j + 1]
    den = a - 2 * b + c
    out['period_px'] = float(j + (0.5 * (a - c) / den if den != 0 else 0.0))
    out['ac_peak'] = float(b)
    if b < float(mc['min_ac']):
        out['reason'] = 'weak_autocorrelation'
        return out
    out['ok'] = True
    return out


def measure_dash_periods(df, H_road, mc, limit=None):
    """Dash period per ego lane boundary for the frames of df (data.read_tusimple rows).

    Per frame: grey image warped with the EXTENDED homography (mc['extend_px'] rows of farther road),
    white top-hat with a horizontal kernel (vertical paint), profile along a line fitted to the labeled
    ego lane in the extended top view, dash_period. Labels only give the lane POSITION; the period comes
    from the image. Returns a DataFrame: image_id, side, ok, reason, period_px, ac_peak, frac, n_runs,
    dash_px, dash_px_near."""
    from rsa import data
    ext = int(mc['extend_px'])
    He = extended_homography(H_road, ext)
    tw, th_ = 640, 720 + ext
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (int(mc['tophat_ksize']), 1))
    rows = []
    sub = df if limit is None else df.iloc[:int(limit)]
    for r in sub.itertuples():
        img = cv2.imread(r.path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            rows.append({'image_id': r.image_id, 'side': 'both', 'ok': False, 'reason': 'unreadable'})
            continue
        top = cv2.warpPerspective(img, He, (tw, th_), flags=cv2.INTER_LINEAR)
        bright = cv2.morphologyEx(top, cv2.MORPH_TOPHAT, kern)
        li, ri = data.ego_lanes(r.lanes, r.h_samples, img.shape[1])
        for side, i in (('left', li), ('right', ri)):
            if i is None:
                continue
            co = label_lane_top(r.lanes[i], r.h_samples, He, min_points=4, deg=int(mc.get('lane_deg', 1)),
                                v_min=-200)
            if co is None:
                rows.append({'image_id': r.image_id, 'side': side, 'ok': False, 'reason': 'no_label_fit'})
                continue
            prof = lane_profile(bright, co, int(mc['half_width']))
            res = dash_period(prof, mc, near_start=ext)
            rows.append({'image_id': r.image_id, 'side': side, **res})
    cols = ['image_id', 'side', 'ok', 'reason', 'period_px', 'ac_peak', 'frac', 'n_runs', 'dash_px', 'dash_px_near']
    return pd.DataFrame(rows).reindex(columns=cols)


# --------------------------------------------------------------------------------------
# Camera from the metric homography
# --------------------------------------------------------------------------------------

def plane_to_image(H_road, sx, sy):
    """G: PLANE metres (X, Y, 1) -> IMAGE px, with X = sx * u, Y = -sy * v (v grows toward the camera)."""
    D = np.diag([float(sx), -float(sy), 1.0])
    return np.linalg.inv(np.asarray(H_road, np.float64)) @ np.linalg.inv(D)


def _norm_ratio(G, f, cx, cy):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.solve(K, G)
    return np.linalg.norm(M[:, 0]) / np.linalg.norm(M[:, 1]) - 1.0


def camera_from_homography(H_road, sx, sy, image_wh, principal_point=None, f_range=(50.0, 50000.0)):
    """Pinhole camera (K, R, t) from the road homography and metric top-view scales.

    ASSUMPTIONS: square pixels, zero skew, no lens distortion, principal point = image centre unless
    given, flat road. f solves |r1| = |r2| (brentq over f_range); r1 . r2 is reported as a check
    (cos of the angle between the recovered plane axes; 0 for a perfect fit). R is the nearest rotation
    (SVD) to [r1 r2 r1 x r2]. Returns a dict: K, R, t, f, C (camera centre, PLANE metres; C[2] = height),
    pitch_deg (> 0 = looking down), ortho_cos, sx, sy, H_road, image_wh, status ('ok' | 'no_focal')."""
    W, Hh = image_wh
    cx, cy = (W / 2.0, Hh / 2.0) if principal_point is None else principal_point
    G = plane_to_image(H_road, sx, sy)
    out = {'sx': float(sx), 'sy': float(sy), 'H_road': np.asarray(H_road, np.float64),
           'image_wh': (int(W), int(Hh)), 'principal_point': (float(cx), float(cy))}
    lo, hi = f_range
    try:
        f = brentq(lambda f: _norm_ratio(G, f, cx, cy), lo, hi)
    except ValueError:
        out['status'] = 'no_focal'
        return out
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.solve(K, G)
    lam = 1.0 / np.linalg.norm(M[:, 0])
    if M[2, 2] < 0:                                  # plane origin must be in front of the camera
        lam = -lam
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    C = -R.T @ t
    out.update({'status': 'ok', 'K': K, 'R': R, 't': t, 'f': float(f), 'C': C,
                'height_m': float(C[2]), 'ortho_cos': float(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2))),
                'pitch_deg': float(np.degrees(np.arcsin(np.clip(-R[2, 2], -1, 1))))})
    return out


def near_edge_distance(camera, topview_h=720):
    """Forward distance (m) from the camera foot point to the bottom row of the calibrated top view
    (TOP v = topview_h): the closest road the homography was fitted on. Derived, not measured."""
    return float(-camera['sy'] * topview_h - camera['C'][1])


def build_camera(cfg, cam=None):
    """Distance camera from config: the road homography of cfg['camera'] (or the lane camera dict
    cam) and the measured scales in cfg['distance']['calib'] (written by run_e8). Returns the
    camera_from_homography dict plus extend_px, max_distance_m, topview_h."""
    from rsa import lanes
    dc = cfg['distance']
    cam = lanes.load_camera(cfg['camera']) if cam is None else cam
    H_road, _ = lanes.road_homography(cam)
    cal = dc['calib']
    camera = camera_from_homography(H_road, cal['sx_m_per_px'], cal['sy_m_per_px'],
                                    tuple(cam.get('image_wh', (1280, 720))), dc.get('principal_point'))
    if dc.get('focal_px') is not None:               # explicit override (an ASSUMED f, e.g. other cameras)
        camera['f'] = float(dc['focal_px'])
        camera['K'][0, 0] = camera['K'][1, 1] = camera['f']
    camera.update({'extend_px': int(dc['measure']['extend_px']), 'max_distance_m': float(dc['max_distance_m']),
                   'topview_h': int(cam['topview_wh'][1])})
    return camera


# --------------------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------------------

def ground_points(xy, camera):
    """IMAGE px (N, 2) -> VEHICLE metres via the metric homography (flat-road ASSUMPTION).

    Returns dict of (N,) arrays: forward_m, lateral_m, v_top (TOP row), valid (point below the horizon,
    i.e. its ray hits the road in front of the camera)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    Hr = camera['H_road']
    p = np.c_[xy, np.ones(len(xy))] @ Hr.T
    w = p[:, 2]
    # The overall sign of a homography is arbitrary: a road point is one whose w has the sign of w at the
    # bottom-centre pixel (on the road by construction). w = 0 is the horizon line; the other sign is sky.
    W, Hh = camera['image_wh']
    ref = float(Hr[2] @ [W / 2.0, Hh - 1.0, 1.0])
    valid = w * np.sign(ref) > 1e-12
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = p[:, 0] / w, p[:, 1] / w
    X, Y = camera['sx'] * u, -camera['sy'] * v
    fwd = np.where(valid, Y - camera['C'][1], np.nan)
    lat = np.where(valid, X - camera['C'][0], np.nan)
    return {'forward_m': fwd, 'lateral_m': lat, 'v_top': np.where(valid, v, np.nan), 'valid': valid}


def size_depth(h_px, H_real, f):
    """Pinhole size prior: depth along the optical axis Z = f * H_real / h_px (m). Exact for an
    upright object of height H_real centred on the optical axis height range; under pitch the error is
    of order tan(pitch) * (vertical offset) / Z (small, see the unit test)."""
    h_px = np.asarray(h_px, np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(h_px > 0, float(f) * np.asarray(H_real, np.float64) / h_px, np.nan)


def depth_to_forward(xy, depth, camera):
    """Forward (VEHICLE) distance of the 3D point at optical-axis depth `depth` on the ray of IMAGE
    point xy: P = C + depth * R^T K^-1 [x, y, 1]; forward = (P - C)_Y. Converts the size-prior depth to
    the same quantity the ground-plane method reports."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    rays = np.linalg.solve(camera['K'], np.c_[xy, np.ones(len(xy))].T)   # z component 1 -> scale = depth
    d_world = camera['R'].T @ rays
    return np.asarray(depth, np.float64) * d_world[1]


def _boxes_array(boxes):
    if isinstance(boxes, pd.DataFrame):
        return boxes[['x', 'y', 'width', 'height']].to_numpy(np.float64).reshape(-1, 4)
    return np.asarray(boxes, np.float64).reshape(-1, 4)


def estimate_distances(boxes, labels, cfg, camera, image_wh=None):
    """Distance to each box for the GUI / pipeline.

    Inputs: boxes (N, 4) x, y, width, height IMAGE px (array or DataFrame with those columns); labels
    (N,) class names; cfg with a `distance` block; camera from build_camera (a lane camera dict with
    'src' is converted); image_wh (w, h) of THIS image (None = assume the calibrated size).
    Output: list of N dicts: distance_m (forward, VEHICLE frame, m; the ground-plane value when usable,
    else the size-prior value, else nan), method ('ground_plane' | 'size_prior' | 'none'), ground_m,
    lateral_m, size_m (forward from the size prior), ground_sigma_1px_m (change of ground_m for a
    1 px error of the box bottom), flags (list of FLAGS)."""
    dc = cfg['distance']
    if 'K' not in camera:
        camera = build_camera(cfg, camera)
    B = _boxes_array(boxes)
    labels = [str(lb) for lb in labels]
    W, Hh = camera['image_wh']
    mismatch = image_wh is not None and tuple(int(v) for v in image_wh) != (W, Hh)
    heights = dc['class_height_m']
    wide = set(dc.get('high_variance_classes', []))
    bottom = np.c_[B[:, 0] + B[:, 2] / 2.0, B[:, 1] + B[:, 3]]
    g = ground_points(bottom, camera)
    g1 = ground_points(bottom + [0.0, 1.0], camera)
    H_real = np.array([heights.get(lb, np.nan) for lb in labels], np.float64)
    zs = size_depth(B[:, 3], H_real, camera['f'])
    fs = depth_to_forward(bottom, np.nan_to_num(zs, nan=0.0), camera)
    fs = np.where(np.isfinite(zs), fs, np.nan)
    far_v = -float(camera.get('extend_px', 0))
    max_d = float(camera.get('max_distance_m', dc.get('max_distance_m', 150.0)))
    tol = float(dc.get('edge_tol_px', 2.0))
    out = []
    for i in range(len(B)):
        flags = []
        on_plane = bool(g['valid'][i]) and 0 < g['forward_m'][i] <= max_d
        if not on_plane:
            flags.append('outside_ground_plane')
        elif g['v_top'][i] < far_v:
            flags.append('beyond_calibrated_range')
        if B[i, 1] + B[i, 3] >= Hh - tol:
            flags.append('truncated_bottom')
        if B[i, 1] <= tol:
            flags.append('truncated_top')
        if not np.isfinite(H_real[i]):
            flags.append('unknown_class_height')
        if labels[i] in wide:
            flags.append('high_variance_class')
        if mismatch:
            flags.append('camera_mismatch')
        gm = float(g['forward_m'][i]) if on_plane else np.nan
        sm = float(fs[i]) if np.isfinite(fs[i]) and 'truncated_top' not in flags and 'truncated_bottom' not in flags else np.nan
        if mismatch:
            method, d = 'none', np.nan               # TuSimple calibration does not apply to this image
        elif np.isfinite(gm):
            method, d = 'ground_plane', gm
        elif np.isfinite(sm):
            method, d = 'size_prior', sm
        else:
            method, d = 'none', np.nan
        sig = abs(float(g1['forward_m'][i]) - gm) if on_plane and np.isfinite(g1['forward_m'][i]) else np.nan
        out.append({'distance_m': d, 'method': method, 'ground_m': gm,
                    'lateral_m': float(g['lateral_m'][i]) if on_plane else np.nan,
                    'size_m': sm, 'ground_sigma_1px_m': sig, 'flags': flags})
    return out


DEFAULT_CLASS_LENGTH_M = {'car': 4.5, 'bus': 12.0, 'motorcycle': 2.2, 'truck': 7.0}


def lead_gaps(dists, labels, cfg):
    """Gap from each vehicle to the vehicle in front of it in the same lane (GUI feature).

    Inputs: dists from estimate_distances (same order as labels), labels (N,) class names, cfg with a
    `distance` block. Lane of a vehicle = round(lateral_m / lane_width_m): 0 is the ego lane, -1 left,
    +1 right (ASSUMPTION: the camera sits near the centre of its lane and the road is straight).
    Only ground-plane estimates within gap_max_m are used (the size prior has no lateral position), and a
    gap is given only from vehicles within gap_from_max_m.
    The box bottom is the rear of a vehicle, so the bumper-to-bumper gap from vehicle A to the next
    vehicle B ahead in its lane = forward(B) - forward(A) - length(A) (class length ASSUMED); a value <= 0
    (overlapping or duplicate boxes, or a length error) gives no gap and overlap=True.
    Output: list of N dicts {lane (int or None), ahead (index of the vehicle ahead or None),
    gap_m (float, nan when there is no vehicle ahead or an overlap), overlap (bool), lead (True for the nearest
    vehicle in the ego lane)}."""
    dc = cfg['distance']
    lane_w = float(dc.get('lane_width_m', 3.7))
    lengths = dc.get('class_length_m', DEFAULT_CLASS_LENGTH_M)
    max_m = float(dc.get('gap_max_m', 80.0))
    from_m = float(dc.get('gap_from_max_m', 50.0))
    out = [{'lane': None, 'ahead': None, 'gap_m': float('nan'), 'overlap': False, 'lead': False} for _ in dists]
    lanes = {}
    for i, d in enumerate(dists):
        f, lat = d.get('ground_m', np.nan), d.get('lateral_m', np.nan)
        if d.get('method') != 'ground_plane' or not (np.isfinite(f) and np.isfinite(lat)) or f > max_m:
            continue
        k = int(np.round(lat / lane_w))
        out[i]['lane'] = k
        lanes.setdefault(k, []).append(i)
    for k, idx in lanes.items():
        idx = sorted(idx, key=lambda i: dists[i]['ground_m'])
        if k == 0:
            out[idx[0]]['lead'] = True
        for a, b in zip(idx[:-1], idx[1:]):
            if dists[a]['ground_m'] > from_m:      # far boxes crowd and 1 px is metres there: no gap label
                continue
            ln = float(lengths.get(str(labels[a]), DEFAULT_CLASS_LENGTH_M['car']))
            out[a]['ahead'] = b
            gap = dists[b]['ground_m'] - dists[a]['ground_m'] - ln
            out[a]['gap_m'] = gap if gap > 0 else float('nan')     # <= 0: boxes overlap or duplicate, no gap
            out[a]['overlap'] = gap <= 0
    return out


def gap_label(g) -> str:
    """Overlay / table text for one lead_gaps dict: 'gap 12 m' or ''."""
    return f"gap {g['gap_m']:.0f} m" if np.isfinite(g.get('gap_m', np.nan)) else ''


def distance_label(d) -> str:
    """Short overlay text for one estimate_distances dict, e.g. '23 m' or '~41 m*' (size prior) or ''."""
    if not np.isfinite(d.get('distance_m', np.nan)):
        return ''
    s = f"{d['distance_m']:.0f} m"
    return s if d['method'] == 'ground_plane' else f'~{s}*'


# --------------------------------------------------------------------------------------
# Synthetic road (exact ground truth for the period measurement)
# --------------------------------------------------------------------------------------

def pinhole(f, h, pitch_deg, image_wh=(1280, 720)):
    """K, R, t of a camera at height h (m) over the plane Z = 0, pitched down by pitch_deg, no yaw or roll.
    World: X right, Y forward, Z up. Camera: x right, y down, z forward. Principal point = image centre."""
    s, c = np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg))
    R = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]], np.float64)
    K = np.array([[f, 0, image_wh[0] / 2.0], [0, f, image_wh[1] / 2.0], [0, 0, 1]], np.float64)
    return K, R, -R @ np.array([0, 0, h], np.float64)


def project_points(K, R, t, P):
    """World points (N, 3) -> IMAGE px (N, 2)."""
    p = (K @ (R @ np.asarray(P, np.float64).reshape(-1, 3).T + t[:, None])).T
    return p[:, :2] / p[:, 2:3]


def render_dashed_road(f, h, pitch_deg, period_m, dash_m, phase_m=0.0, blur_px=0.0, rect=(3.7, 7.0, 17.66),
                       lane_x=(-1.85, 1.85), paint_w=0.15):
    """Grey road with two dashed lane lines of known period, seen by pinhole(f, h, pitch_deg); and the road
    homography built like configs/camera_tusimple.yaml (4 road points -> the 640 x 720 top view).
    rect = (A, Y0, Y1): top view covers X in [-A, A], Y in [Y0, Y1] (m), so sx = 2A / 640, sy = (Y1 - Y0) / 720.
    Returns dict: image (720, 1280, 3) uint8, H_road, sx, sy, h_samples, lanes (TuSimple-style labels)."""
    K, R, t = pinhole(f, h, pitch_deg)
    A, Y0, Y1 = rect
    world = np.array([[-A, Y1, 0], [A, Y1, 0], [A, Y0, 0], [-A, Y0, 0]], np.float64)
    H = cv2.getPerspectiveTransform(project_points(K, R, t, world).astype(np.float32),
                                    np.float32([[0, 0], [640, 0], [640, 720], [0, 720]])).astype(np.float64)
    img = np.full((720, 1280, 3), 90, np.uint8)
    for x in lane_x:
        for y0 in np.arange(phase_m, 250.0, period_m):
            q = [[x - paint_w / 2, y0, 0], [x + paint_w / 2, y0, 0], [x + paint_w / 2, y0 + dash_m, 0],
                 [x - paint_w / 2, y0 + dash_m, 0]]
            cv2.fillPoly(img, [np.round(project_points(K, R, t, q) * 16).astype(np.int32)], (235, 235, 235),
                         cv2.LINE_AA, shift=4)
    if blur_px:
        img = cv2.GaussianBlur(img, (0, 0), blur_px)
    horizon = 360.0 - f * np.tan(np.radians(pitch_deg))
    y_near = min(project_points(K, R, t, [[0, 0.8 * Y0, 0]])[0, 1], 715)
    hs = list(range(int(horizon) + 25, int(y_near), 10))
    Ys = np.linspace(0.5 * Y0, 600, 6000)
    lanes = []
    for x in lane_x:
        pts = project_points(K, R, t, np.c_[np.full_like(Ys, x), Ys, np.zeros_like(Ys)])
        lanes.append(list(np.interp(hs, pts[::-1, 1], pts[::-1, 0])))
    return {'image': img, 'H_road': H, 'sx': 2 * A / 640, 'sy': (Y1 - Y0) / 720, 'h_samples': hs, 'lanes': lanes}


def synthetic_period_bias(mc, tmp_dir, f=1960.0, h=1.74, pitch_deg=3.9, period_m=12.19, dash_m=3.05,
                          phases=(0.0, 3.0, 6.0, 9.0), blurs=(0.0, 1.5)):
    """Relative error of the measured period (period_px * sy / period_m - 1) on rendered roads with a
    TuSimple-like camera (defaults = the E8 TuSimple calibration), over dash phases and image blur.
    Exact ground truth, so this is the method's own bias. Returns a DataFrame phase, blur, side, ok, rel_err."""
    rows = []
    rect = (3.7, 7.0, 7.0 + 720 * 0.0148)
    for ph in phases:
        for bl in blurs:
            r = render_dashed_road(f, h, pitch_deg, period_m, dash_m, ph, bl, rect)
            path = os.path.join(tmp_dir, f'e8_synth_{ph:g}_{bl:g}.png')
            cv2.imwrite(path, r['image'])
            df = pd.DataFrame([{'image_id': os.path.basename(path), 'path': path, 'h_samples': r['h_samples'],
                                'lanes': r['lanes']}])
            per = measure_dash_periods(df, r['H_road'], mc)
            for p in per.itertuples():
                rows.append({'phase_m': ph, 'blur_px': bl, 'side': p.side, 'ok': bool(p.ok),
                             'rel_err': float(p.period_px * r['sy'] / period_m - 1) if p.ok else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Experiment E8
# --------------------------------------------------------------------------------------

def _frames(cfg, split):
    from rsa import data
    p = cfg['paths']
    files = p['tusimple_test_labels'] if split == 'test' else p['tusimple_train_labels']
    df = data.read_tusimple(p['tusimple_root'], files)
    ids = set(data.read_splits(p['splits'], 'tusimple')[split])
    return df[df['image_id'].isin(ids)].sort_values('image_id').reset_index(drop=True)


def _per_image_period(per):
    """Mean of the valid sides' periods per image (one unit per image for the bootstrap: the two sides
    of one frame are not independent)."""
    ok = per[per['ok'] == True]  # noqa: E712 (column may be object dtype)
    return ok.groupby('image_id')['period_px'].mean()


def agreement_table(cfg, camera, boxes_csv=None):
    """Both estimators on the pseudo-labeled TuSimple boxes. One row per box with ground_m, size_m,
    flags, rel_diff = (size_m - ground_m) / ground_m, used (both finite, no truncation / unknown class,
    min box height)."""
    p = cfg['paths']
    path = boxes_csv or p['tusimple_boxes']
    gt = pd.read_csv(path)
    gt = gt[gt['label'].isin(list(cfg['distance']['class_height_m']))].reset_index(drop=True)
    res = estimate_distances(gt, gt['label'].tolist(), cfg, camera, image_wh=camera['image_wh'])
    df = gt[['image_id', 'x', 'y', 'width', 'height', 'label']].copy()
    df['ground_m'] = [r['ground_m'] for r in res]
    df['size_m'] = [r['size_m'] for r in res]
    df['lateral_m'] = [r['lateral_m'] for r in res]
    df['sigma_1px_m'] = [r['ground_sigma_1px_m'] for r in res]
    df['flags'] = [';'.join(r['flags']) for r in res]
    min_h = float(cfg['distance']['agree']['min_box_h'])
    bad = df['flags'].str.contains('truncated|outside_ground_plane|unknown_class', regex=True)
    df['used'] = (~bad) & (df['height'] >= min_h) & np.isfinite(df['ground_m']) & np.isfinite(df['size_m'])
    df['rel_diff'] = (df['size_m'] - df['ground_m']) / df['ground_m']
    return df


def run_e8(cfg, limit=None):
    """E8 end to end. Writes runs/<name>/{metrics.md, metrics.json, periods_<split>.csv, agreement.csv,
    calib.yaml, e8_figure.png, e8_overlay.png}. limit: first N frames per split (smoke runs).

    Steps: (1) lateral scale sx from TRAIN label lane widths; (2) dash period on TRAIN images ->
    sy; (3) camera (f, height, pitch, near-edge distance) from the metric homography; (4) VAL and
    held-out TEST dash periods in metres vs the assumed period; (5) agreement of the two estimators on
    the pseudo-labeled TuSimple boxes, with bootstrap CIs; (6) sensitivity of (5) to the period
    assumption. Nothing here is tuned on test; the gates in distance.measure were fixed on a TRAIN
    sample before the run."""
    from rsa import evaluate, lanes
    dc, bs = cfg['distance'], cfg['bootstrap']
    mc = dc['measure']
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    cam = lanes.load_camera(cfg['camera'])
    H_road, _ = lanes.road_homography(cam)
    t0 = time.perf_counter()
    ci = lambda x, stat=np.median: evaluate.paired_bootstrap_ci(  # noqa: E731
        np.asarray(x, np.float64), n_resamples=int(bs['n_resamples']), seed=int(cfg.get('seed', 0)),
        confidence=float(bs['confidence']), statistic=stat)

    frames = {s: _frames(cfg, s) for s in ('train', 'val', 'test')}
    if limit:
        frames = {s: d.iloc[:int(limit)] for s, d in frames.items()}

    # (1) lateral scale
    widths = measure_lane_width(frames['train'], H_road)
    w_med = np.median(widths, 0)
    w_px = float(np.median(widths))                  # all rows pooled
    sx = float(dc['lane_width_m']) / w_px
    log.info('lane width TOP px median %.1f (rows 0/360/719: %s), sx %.5f m/px', w_px, np.round(w_med, 1), sx)

    # (2) dash period on train -> sy; (4) val / test
    periods = {}
    for s in ('train', 'val', 'test'):
        per = measure_dash_periods(frames[s], H_road, mc)
        per.to_csv(os.path.join(out_dir, f'periods_{s}.csv'), index=False)
        periods[s] = per
        log.info('%s: %d lane profiles, %d ok', s, len(per), int((per['ok'] == True).sum()))  # noqa: E712
    tr_img = _per_image_period(periods['train'])
    P_px = float(np.median(tr_img))
    P_ci = ci(tr_img.to_numpy())
    sy = float(dc['dash_period_m']) / P_px

    # (3) camera
    camera = camera_from_homography(H_road, sx, sy, tuple(cam['image_wh']), dc.get('principal_point'))
    camera.update({'extend_px': int(mc['extend_px']), 'max_distance_m': float(dc['max_distance_m']),
                   'topview_h': int(cam['topview_wh'][1])})
    d_near = near_edge_distance(camera, cam['topview_wh'][1])
    d_far = float(-sy * (-mc['extend_px']) - camera['C'][1])
    horizon_y = float(-(H_road[2, 0] * cam['image_wh'][0] / 2 + H_road[2, 2]) / H_road[2, 1])

    # period sensitivity of f: f for the period CI bounds
    f_lo = camera_from_homography(H_road, sx, float(dc['dash_period_m']) / P_ci['high'], tuple(cam['image_wh']))
    f_hi = camera_from_homography(H_road, sx, float(dc['dash_period_m']) / P_ci['low'], tuple(cam['image_wh']))

    # (4) held-out periods in metres
    held = {}
    for s in ('val', 'test'):
        pi = _per_image_period(periods[s]) * sy
        rel = (pi.to_numpy() - float(dc['dash_period_m'])) / float(dc['dash_period_m'])
        held[s] = {'n_images': int(len(pi)), 'n_profiles': int(len(periods[s])),
                   'n_ok_profiles': int((periods[s]['ok'] == True).sum()),  # noqa: E712
                   'median_period_m': ci(pi.to_numpy()), 'median_rel_diff_vs_assumed': ci(rel)}
    ok_tr = periods['train'][periods['train']['ok'] == True]  # noqa: E712
    dash_near_m = ok_tr['dash_px_near'].dropna().to_numpy() * sy
    dash_all_m = ok_tr['dash_px'].dropna().to_numpy() * sy

    # (5) agreement
    cfg_cal = {**cfg, 'distance': {**dc, 'calib': {'sx_m_per_px': sx, 'sy_m_per_px': sy}}}
    agree = agreement_table(cfg_cal, camera)
    agree.to_csv(os.path.join(out_dir, 'agreement.csv'), index=False)
    u = agree[agree['used']]
    uh = u[~u['label'].isin(dc.get('high_variance_classes', []))]
    agr = {'n_boxes_total': int(len(agree)), 'n_used': int(len(u)), 'n_images_used': int(u['image_id'].nunique()),
           'excluded': {k: int(agree['flags'].str.contains(k).sum()) for k in
                        ('truncated_bottom', 'truncated_top', 'outside_ground_plane')},
           'excluded_small': int((agree['height'] < float(dc['agree']['min_box_h'])).sum()),
           'all': {'median_rel_diff': ci(u['rel_diff']), 'median_abs_rel_diff': ci(u['rel_diff'].abs())},
           'per_image_median_rel_diff': ci(u.groupby('image_id')['rel_diff'].median().to_numpy()),
           # headline: classes with a narrow height prior (high_variance_classes, e.g. truck, reported apart)
           'headline': {'classes': sorted(set(u['label']) - set(dc.get('high_variance_classes', []))),
                        'median_rel_diff': ci(uh['rel_diff']), 'median_abs_rel_diff': ci(uh['rel_diff'].abs()),
                        'per_image_median_rel_diff': ci(uh.groupby('image_id')['rel_diff'].median().to_numpy())},
           'per_class': {}}
    for lb, g in u.groupby('label'):
        agr['per_class'][lb] = {'n': int(len(g)), 'median_rel_diff': ci(g['rel_diff']),
                                'median_abs_rel_diff': ci(g['rel_diff'].abs()),
                                'median_ground_m': float(g['ground_m'].median()),
                                # height that would make the two agree: H = h_px * Z / f with Z ~ ground forward
                                # distance (forward = depth * cos(small pitch angle of the ray), < 1% apart)
                                'height_implied_m': ci(g['height'].to_numpy() * g['ground_m'].to_numpy() / camera['f'])}
    rel_by_bin = []
    for lo, hi in ((0, 20), (20, 40), (40, 80), (80, 1e9)):
        g = u[(u['ground_m'] >= lo) & (u['ground_m'] < hi)]
        rel_by_bin.append({'bin_m': [lo, hi if hi < 1e9 else None], 'n': int(len(g)),
                           'median_rel_diff': float(g['rel_diff'].median()) if len(g) else np.nan,
                           'median_sigma_1px_m': float(g['sigma_1px_m'].median()) if len(g) else np.nan})
    agr['by_ground_distance'] = rel_by_bin

    # (6) sensitivity: alternative period assumption (both estimators scale with f, see module doc)
    sens = {}
    for alt in dc.get('alt_dash_period_m', []):
        sy_a = float(alt) / P_px
        cam_a = camera_from_homography(H_road, sx, sy_a, tuple(cam['image_wh']), dc.get('principal_point'))
        cam_a.update({'extend_px': int(mc['extend_px']), 'max_distance_m': float(dc['max_distance_m']), 'topview_h': 720})
        cfg_a = {**cfg, 'distance': {**dc, 'calib': {'sx_m_per_px': sx, 'sy_m_per_px': sy_a}}}
        a = agreement_table(cfg_a, cam_a)
        ua = a[a['used']]
        sens[str(alt)] = {'f_px': cam_a['f'], 'height_m': cam_a['height_m'], 'near_edge_m': near_edge_distance(cam_a),
                          'median_rel_diff': float(ua['rel_diff'].median()),
                          'median_ground_m_car': float(ua[ua['label'] == 'car']['ground_m'].median())}

    # (a) method bias of the period measurement on rendered TuSimple-like roads (exact ground truth)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        bias = synthetic_period_bias(mc, td, f=camera['f'], h=camera['height_m'], pitch_deg=camera['pitch_deg'],
                                     period_m=float(dc['dash_period_m']), dash_m=float(dc['dash_length_m']))
    bias.to_csv(os.path.join(out_dir, 'synthetic_period_bias.csv'), index=False)

    calib = {'sx_m_per_px': sx, 'sy_m_per_px': sy, 'focal_px': camera['f'], 'camera_height_m': camera['height_m'],
             'pitch_deg': camera['pitch_deg'], 'near_edge_m': d_near, 'far_edge_m': d_far,
             'camera_foot_top_u_px': float(camera['C'][0] / sx), 'ortho_cos': camera['ortho_cos'],
             'horizon_y_px': horizon_y}
    with open(os.path.join(out_dir, 'calib.yaml'), 'w') as f:
        yaml.safe_dump({k: round(float(v), 6) for k, v in calib.items()}, f, sort_keys=False)
    cfg_calib = dc.get('calib') or {}
    same = all(cfg_calib.get(k) is not None and abs(float(cfg_calib[k]) - v) < 1e-6
               for k, v in (('sx_m_per_px', sx), ('sy_m_per_px', sy)))
    cal_status = ('config calib = this run' if same
                  else 'config calib differs from this run: copy runs/E8/calib.yaml into distance.calib')

    metrics = {
        'name': cfg['name'], 'wall_s': round(time.perf_counter() - t0, 1), 'limit': limit,
        'no_ground_truth_depth': True, 'calib_status': cal_status,
        'lane_width': {'n_frames': int(len(widths)), 'median_px_rows_0_360_719': [float(v) for v in w_med],
                       'median_px': w_px, 'assumed_m': float(dc['lane_width_m']), 'sx_m_per_px': sx},
        'dash_train': {'n_frames': int(len(frames['train'])), 'n_profiles': int(len(periods['train'])),
                       'n_ok_profiles': int(len(ok_tr)), 'n_images': int(len(tr_img)),
                       'reasons': periods['train']['reason'].fillna('').value_counts().to_dict(),
                       'median_period_px': P_ci, 'assumed_period_m': float(dc['dash_period_m']), 'sy_m_per_px': sy,
                       'median_dash_m_near': float(np.median(dash_near_m)) if dash_near_m.size else np.nan,
                       'median_dash_m_all': float(np.median(dash_all_m)) if dash_all_m.size else np.nan,
                       'assumed_dash_m': float(dc['dash_length_m'])},
        'camera': {**calib, 'f_px_at_period_ci': [f_lo.get('f', np.nan), f_hi.get('f', np.nan)],
                   'hfov_deg': float(np.degrees(2 * np.arctan(cam['image_wh'][0] / 2 / camera['f'])))},
        'synthetic_period_bias': {'n': int(len(bias)), 'n_ok': int(bias['ok'].sum()),
                                  'median_rel_err': float(bias['rel_err'].median()),
                                  'min_rel_err': float(bias['rel_err'].min()), 'max_rel_err': float(bias['rel_err'].max())},
        'held_out_period': held, 'agreement': agr, 'period_sensitivity': sens,
    }
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2, default=float)
    _figures(out_dir, periods, sy, dc, agree, camera, cfg_cal)
    with open(os.path.join(out_dir, 'metrics.md'), 'w') as f:
        f.write(_markdown(metrics, dc))
    return metrics


def _fmt(c, k=2):
    return f"{c['mean']:.{k}f} [{c['low']:.{k}f}, {c['high']:.{k}f}] (n={c['n']})"


def _markdown(m, dc):
    L, D, C, A = m['lane_width'], m['dash_train'], m['camera'], m['agreement']
    s = [f"# {m['name']}: monocular distance (ground plane vs size prior)", '',
         'No ground-truth depth exists for TuSimple. Evidence = exact synthetic tests (tests/test_distance.py), '
         'agreement of two independent estimators on pseudo-labeled boxes, and the dash period recovered on '
         'held-out images. CIs: 95% bootstrap (BCa) of the median.', '',
         f"Calib status: {m['calib_status']}. Wall time {m['wall_s']} s.", '',
         '## Scale factors (measured on TuSimple TRAIN)', '',
         '| Quantity | Value | Basis |', '|---|---|---|',
         f"| ego-lane width, TOP px (rows 0 / 360 / 719) | {' / '.join(f'{v:.1f}' for v in L['median_px_rows_0_360_719'])} | median over {L['n_frames']} train frames (labels) |",
         f"| sx (lateral) | {L['sx_m_per_px']*1000:.3f} mm/px | ASSUMED lane width {L['assumed_m']} m / {L['median_px']:.1f} px |",
         f"| dash period, extended TOP px | {_fmt(D['median_period_px'], 1)} | autocorrelation, {D['n_ok_profiles']} of {D['n_profiles']} lane profiles pass the gates |",
         f"| sy (longitudinal) | {D['sy_m_per_px']*1000:.3f} mm/px | ASSUMED period {D['assumed_period_m']} m |",
         f"| dash length (near field / all) | {D['median_dash_m_near']:.2f} / {D['median_dash_m_all']:.2f} m | assumed {D['assumed_dash_m']} m (blur lengthens dashes) |",
         '', '## Camera recovered from the metric homography (principal point = image centre ASSUMED)', '',
         '| Quantity | Value |', '|---|---|',
         f"| focal length f | {C['focal_px']:.0f} px (at period CI bounds: {C['f_px_at_period_ci'][0]:.0f} .. {C['f_px_at_period_ci'][1]:.0f}); HFOV {C['hfov_deg']:.1f} deg |",
         f"| camera height | {C['camera_height_m']:.2f} m |",
         f"| pitch (down) | {C['pitch_deg']:.2f} deg |",
         f"| camera foot to near edge of top view (TOP v=720) | {C['near_edge_m']:.2f} m |",
         f"| far edge of the measured band (TOP v=-{dc['measure']['extend_px']}) | {C['far_edge_m']:.1f} m |",
         f"| camera lateral position | TOP u = {C['camera_foot_top_u_px']:.1f} px (lane centre ~320) |",
         f"| cos(angle r1, r2), check | {C['ortho_cos']:.4f} |",
         f"| horizon row at x=640 | {C['horizon_y_px']:.1f} px |",
         '', '## Period measurement bias on rendered roads (exact ground truth)', '',
         f"Rendered TuSimple-like camera (f, height, pitch above), 4 dash phases x 2 blur levels x 2 sides: "
         f"{m['synthetic_period_bias']['n_ok']}/{m['synthetic_period_bias']['n']} pass the gates; relative error of the "
         f"measured period median {m['synthetic_period_bias']['median_rel_err']:+.3f}, range "
         f"[{m['synthetic_period_bias']['min_rel_err']:+.3f}, {m['synthetic_period_bias']['max_rel_err']:+.3f}] "
         "(blur stretches far dashes toward the horizon in the top view). A negative bias means sy, and so every "
         "distance, is overestimated by about the same fraction.",
         '', '## Dash period on held-out images (sy from train)', '',
         '| Split | images | median period (m) | median relative diff vs assumed |', '|---|---|---|---|']
    for k, h in m['held_out_period'].items():
        s.append(f"| {k} | {h['n_images']} | {_fmt(h['median_period_m'])} | {_fmt(h['median_rel_diff_vs_assumed'], 3)} |")
    s += ['', '## Agreement of the two estimators (pseudo-labeled TuSimple boxes)', '',
          f"rel_diff = (size_prior - ground_plane) / ground_plane per box. Boxes: {A['n_boxes_total']} with a height "
          f"prior, {A['n_used']} used in {A['n_images_used']} images; excluded: {A['excluded']}, "
          f"height < {dc['agree']['min_box_h']} px: {A['excluded_small']}.", '',
          '| Set | n | median rel diff | median abs rel diff | height that would make them agree (m) |', '|---|---|---|---|---|',
          f"| headline: {', '.join(A['headline']['classes'])} | {A['headline']['median_rel_diff']['n']} | {_fmt(A['headline']['median_rel_diff'], 3)} | {_fmt(A['headline']['median_abs_rel_diff'], 3)} | |",
          f"| headline, per-image medians | {A['headline']['per_image_median_rel_diff']['n']} | {_fmt(A['headline']['per_image_median_rel_diff'], 3)} | | |",
          f"| all used boxes | {A['all']['median_rel_diff']['n']} | {_fmt(A['all']['median_rel_diff'], 3)} | {_fmt(A['all']['median_abs_rel_diff'], 3)} | |",
          f"| all, per-image medians (cluster check) | {A['per_image_median_rel_diff']['n']} | {_fmt(A['per_image_median_rel_diff'], 3)} | | |"]
    for lb, c in A['per_class'].items():
        s.append(f"| {lb} (H = {dc['class_height_m'][lb]} m) | {c['n']} | {_fmt(c['median_rel_diff'], 3)} | {_fmt(c['median_abs_rel_diff'], 3)} | {_fmt(c['height_implied_m'])} |")
    s += ['', '| ground distance bin (m) | n | median rel diff | median ground error per 1 px of box bottom (m) |', '|---|---|---|---|']
    for b in A['by_ground_distance']:
        s.append(f"| {b['bin_m'][0]}..{b['bin_m'][1] or 'inf'} | {b['n']} | {b['median_rel_diff']:.3f} | {b['median_sigma_1px_m']:.2f} |")
    s += ['', '## Sensitivity to the period assumption', '',
          '| assumed period (m) | f (px) | camera height (m) | near edge (m) | median rel diff | median car ground distance (m) |',
          '|---|---|---|---|---|---|']
    for k, v in m['period_sensitivity'].items():
        s.append(f"| {k} | {v['f_px']:.0f} | {v['height_m']:.2f} | {v['near_edge_m']:.2f} | {v['median_rel_diff']:.3f} | {v['median_ground_m_car']:.1f} |")
    s += ['', 'Both estimators scale with f (ground: Z = f * h_cam / (y - y_horizon); size: Z = f * H / h), and the '
          'camera height is fixed by the lateral scale, so their agreement tests the class-height priors against the '
          'camera height, not the period assumption. The period assumption moves ALL distances together.', '']
    return '\n'.join(s)


def _figures(out_dir, periods, sy, dc, agree, camera, cfg):
    """e8_figure.png: (a) dash period in metres per split, (b) size prior vs ground plane per box,
    (c) relative difference vs ground distance. e8_overlay.png: one TuSimple image with both estimates."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    bins = np.linspace(0, 30, 61)
    for s, c in (('train', '#4a6fa5'), ('val', '#c98b2b'), ('test', '#3f8f5f')):
        pi = _per_image_period(periods[s]) * sy
        ax[0].hist(pi, bins=bins, histtype='step', lw=1.6, color=c, label=f'{s} (n={len(pi)})', density=True)
    ax[0].axvline(dc['dash_period_m'], color='k', ls='--', lw=1, label=f"assumed {dc['dash_period_m']} m")
    ax[0].set_xlabel('dash period (m), sy from train'); ax[0].set_ylabel('density'); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title('(a) dash period per image')
    u = agree[agree['used']]
    for lb, c in (('car', '#4a6fa5'), ('bus', '#c98b2b'), ('motorcycle', '#3f8f5f'), ('truck', '#a54a4a')):
        g = u[u['label'] == lb]
        if len(g):
            ax[1].scatter(g['ground_m'], g['size_m'], s=12, color=c, label=f'{lb} (n={len(g)})', alpha=0.8)
    mx = float(np.nanmax(np.r_[u['ground_m'], u['size_m'], 10])) * 1.05
    ax[1].plot([0, mx], [0, mx], 'k--', lw=1); ax[1].set_xlim(0, mx); ax[1].set_ylim(0, mx)
    ax[1].set_xlabel('ground plane (m)'); ax[1].set_ylabel('size prior (m)'); ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title('(b) forward distance per box')
    ax[2].scatter(u['ground_m'], u['rel_diff'], s=10, color='#4a6fa5')
    ax[2].axhline(0, color='k', lw=1); ax[2].set_xlabel('ground plane (m)'); ax[2].set_ylabel('(size - ground) / ground')
    ax[2].set_title('(c) relative difference vs distance')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'e8_figure.png'), dpi=130); plt.close(fig)

    if not len(u):
        return
    # a readable example (deterministic, not chosen by error): 3..5 used boxes, the largest smallest
    # horizontal gap between box centres, so the labels do not overlap
    vc = u['image_id'].value_counts()
    small = vc[(vc >= 3) & (vc <= 5)].index
    if len(small):
        gap = {i: np.diff(np.sort((u[u['image_id'] == i]['x'] + u[u['image_id'] == i]['width'] / 2).to_numpy())).min()
               for i in small}
        iid = max(sorted(gap), key=lambda i: gap[i])
    else:
        iid = vc.index[0]
    img = cv2.imread(os.path.join(cfg['paths']['tusimple_root'], iid))
    if img is None:
        return
    g = u[u['image_id'] == iid]
    for r in g.itertuples():
        p0, p1 = (int(r.x), int(r.y)), (int(r.x + r.width), int(r.y + r.height))
        cv2.rectangle(img, p0, p1, (0, 200, 255), 2)
        txt = f'G {r.ground_m:.0f} / S {r.size_m:.0f} m' if np.isfinite(r.ground_m) else 'n/a'
        cv2.putText(img, txt, (p0[0], max(12, p0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, txt, (p0[0], max(12, p0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for dm in (10, 20, 30, 50, 80):                  # ground-plane range lines (forward distance) on the road
        Y = dm + camera['C'][1]
        v = -Y / camera['sy']
        pts = cv2.perspectiveTransform(np.array([[[160, v], [480, v]]], np.float64), np.linalg.inv(camera['H_road']))[0]
        cv2.line(img, tuple(int(c) for c in pts[0]), tuple(int(c) for c in pts[1]), (80, 255, 80), 1)
        cv2.putText(img, f'{dm} m', (int(pts[0][0]) - 48, int(pts[0][1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 80), 1)
    cv2.imwrite(os.path.join(out_dir, 'e8_overlay.png'), img)
