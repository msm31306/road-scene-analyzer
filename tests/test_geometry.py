"""Geometry tests for rsa/lanes.py: homography round trip, RANSAC line, to_image mapping."""
import os

import cv2
import numpy as np

from rsa import lanes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = lanes.load_camera(os.path.join(ROOT, 'tests', 'camera_synthetic.yaml'))


def _apply(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def test_homography_round_trip():
    H_road, H_inv = lanes.road_homography(CAM)
    # the 4 src points must land on the 4 dst points
    assert np.allclose(_apply(H_road, CAM['src']), CAM['dst'], atol=1e-3)
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(100, 1180, 500), rng.uniform(430, 710, 500)], axis=1)
    back = _apply(H_inv, _apply(H_road, pts))
    assert np.abs(back - pts).max() < 1e-6


def test_ransac_recovers_line_with_outliers():
    rng = np.random.default_rng(1)
    n_in, n_out = 300, 200                       # 40% outliers
    y_in = rng.uniform(0, 720, n_in)
    x_in = 0.1 * y_in + 200 + rng.normal(0, 1.0, n_in)
    y_out = rng.uniform(0, 720, n_out)
    x_out = rng.uniform(0, 640, n_out)
    ys = np.concatenate([y_in, y_out])
    xs = np.concatenate([x_in, x_out])
    line, inl = lanes.ransac_line(ys, xs, residual_threshold=4.0, max_trials=200, seed=0)
    assert line is not None
    a, b = line
    assert abs(a - 0.1) < 0.01
    assert abs(b - 200) < 3.0
    assert inl[:n_in].mean() > 0.95


def test_ransac_too_few_points_is_a_value():
    assert lanes.ransac_line([1.0], [2.0], 4.0, 50) == (None, None)


def test_fit_on_synthetic_topview_mask():
    cfg = {'seed': 0, 'lane': {'fit': {'hist_frac': 0.5, 'peak_distance': 150, 'peak_min_height': 10,
                                       'max_peak_width': 40, 'window': 40, 'residual_threshold': 8.0, 'max_trials': 200,
                                       'min_inliers': 50, 'min_ratio': 0.3}}}
    m = np.zeros((720, 640), np.uint8)
    cv2.line(m, (160, 0), (172, 719), 255, 8)      # x = (12/719) y + 160
    cv2.line(m, (480, 0), (470, 719), 255, 8)
    ln, status, info = lanes.fit(m, cfg)
    assert status == 'ok'
    for side, (x0, x1) in {'left': (160, 172), 'right': (480, 470)}.items():
        a, b = ln[side]
        assert abs(b - x0) < 2 and abs(a * 719 + b - x1) < 2


def test_to_image_maps_known_line():
    H_road, H_inv = lanes.road_homography(CAM)
    wh = CAM['topview_wh']
    # The left edge of the top view (x=0) is the image line from TL src (431,420) to BL src (0,710).
    rows = np.array([420, 470, 550, 630, 710], float)
    expected = 431.0 * (710.0 - rows) / 290.0
    out = lanes.to_image({'left': (0.0, 0.0), 'right': None}, H_inv, wh, rows)
    assert np.allclose(out['left'], expected, atol=1e-3)
    assert np.isnan(out['right']).all()
    # rows outside the top-view span (above the trapezoid) are nan
    out2 = lanes.to_image({'left': (0.0, 320.0), 'right': None}, H_inv, wh, [300, 715])
    assert np.isnan(out2['left']).all()
    # a general line: map image points of a top-view line through H_inv and compare
    a, b = 0.05, 200.0
    ty = np.linspace(0, 720, 7)
    img_pts = _apply(H_inv, np.stack([a * ty + b, ty], 1))
    out3 = lanes.to_image({'left': (a, b), 'right': None}, H_inv, wh, img_pts[:, 1])
    assert np.allclose(out3['left'], img_pts[:, 0], atol=0.05)


def test_polyline_shape():
    _, H_inv = lanes.road_homography(CAM)
    assert lanes.lane_polyline_image(None, H_inv, CAM['topview_wh']) is None
    p = lanes.lane_polyline_image((0.0, 320.0), H_inv, CAM['topview_wh'], n=30)
    assert p.shape == (30, 2)
    assert np.allclose(p[:, 0], 640.0, atol=1.0)   # top-view centre column = image centre line


# ---------------------------------------------------------------- quadratic lane model (E1b)

def test_ransac_quadratic_recovers_parabola_with_outliers():
    rng = np.random.default_rng(2)
    a, b, c = 2.0e-4, -0.1, 250.0               # bends ~26 px from its chord over 720 rows
    n_in, n_out = 300, 200                       # 40% outliers
    y_in = rng.uniform(0, 720, n_in)
    x_in = a * y_in ** 2 + b * y_in + c + rng.normal(0, 1.0, n_in)
    y_out, x_out = rng.uniform(0, 720, n_out), rng.uniform(0, 640, n_out)
    coef, inl = lanes.ransac_quadratic(np.concatenate([y_in, y_out]), np.concatenate([x_in, x_out]),
                                       residual_threshold=4.0, max_trials=500, seed=0, max_abs_a=1e-3)
    assert coef is not None and len(coef) == 3
    ty = np.linspace(0, 720, 50)
    assert np.abs(np.polyval(coef, ty) - (a * ty ** 2 + b * ty + c)).max() < 2.0
    assert inl[:n_in].mean() > 0.95 and inl[n_in:].mean() < 0.1
    # The cap acts on the minimal-sample hypotheses only; the final least-squares refit on their inliers
    # can exceed it, which is why fit_side checks |a| again (test_quadratic_guards_fall_back_to_line).
    assert lanes.ransac_quadratic([1.0, 2.0], [3.0, 4.0], 4.0, 50) == (None, None)


def _quad_cfg(**fit):
    cfg = {'seed': 0, 'lane': {'fit': {'hist_frac': 0.5, 'peak_distance': 150, 'peak_min_height': 10,
                                       'max_peak_width': 40, 'window': 40, 'residual_threshold': 4.0, 'max_trials': 300,
                                       'min_inliers': 50, 'min_ratio': 0.3, 'model': 'quadratic',
                                       'quad_max_abs_a': 1e-3, 'quad_min_span': 0.5}}}
    cfg['lane']['fit'].update(fit)
    return cfg


def _curved_mask(a=1.5e-4):
    """Top-view mask with two parallel parabolic lanes x = a*(y - 719)**2 + x0 (straight at the car)."""
    m = np.zeros((720, 640), np.uint8)
    ys = np.arange(720)
    for x0 in (160, 480):
        pts = np.stack([a * (ys - 719.0) ** 2 + x0, ys], 1).round().astype(np.int32)
        cv2.polylines(m, [pts], False, 255, 6)
    return m


def test_fit_quadratic_follows_curve_and_line_does_not():
    m = _curved_mask()
    ys = np.arange(0, 720, 10.0)
    for side, x0 in (('left', 160), ('right', 480)):
        truth = 1.5e-4 * (ys - 719.0) ** 2 + x0
        lq, st, info = lanes.fit(m, _quad_cfg())
        assert st == 'ok' and info[side]['model'] == 'quadratic'
        assert np.abs(lanes.lane_x(lq[side], ys) - truth).max() < 3.0
        ll, _, _ = lanes.fit(m, _quad_cfg(model='line'))
        assert len(ll[side]) == 2
        assert np.abs(lanes.lane_x(ll[side], ys) - truth).max() > 10.0   # the line bends away in the far field


def test_quadratic_guards_fall_back_to_line():
    m = _curved_mask()
    ln, st, info = lanes.fit(m, _quad_cfg(quad_max_abs_a=1e-5))       # cap far below the true |a| = 1.5e-4
    assert st == 'ok' and len(ln['left']) == 2 and info['left']['model'] == 'line'
    ln2, _, info2 = lanes.fit(m, _quad_cfg(quad_min_span=1.01))       # support can never span > 100%
    assert len(ln2['left']) == 2 and info2['left']['quad_fallback'] == 'short_support'


def test_to_image_and_polyline_evaluate_the_polynomial():
    H_road, H_inv = lanes.road_homography(CAM)
    wh = CAM['topview_wh']
    q = (1.0e-4, -0.05, 300.0)
    ty = np.linspace(0, 720, 9)
    img_pts = _apply(H_inv, np.stack([np.polyval(q, ty), ty], 1))
    out = lanes.to_image({'left': q, 'right': None}, H_inv, wh, img_pts[:, 1])
    assert np.allclose(out['left'], img_pts[:, 0], atol=0.1)
    p = lanes.lane_polyline_image(q, H_inv, wh, n=9)
    assert np.allclose(p, img_pts, atol=1e-6)
    # a quadratic with a = 0 is the same lane as the line (b, c)
    assert np.allclose(lanes.to_image({'left': (0.0, 0.05, 200.0)}, H_inv, wh, [500, 600])['left'],
                       lanes.to_image({'left': (0.05, 200.0)}, H_inv, wh, [500, 600])['left'], atol=1e-9)


def test_geometry_json_lane_params_carry_model_tag():
    from rsa import pipeline
    assert pipeline.lane_params(None) is None
    assert pipeline.lane_params((0.1, 200.0)) == {'model': 'line', 'coeffs': [0.1, 200.0], 'a': 0.1, 'b': 200.0}
    q = pipeline.lane_params((1e-4, -0.05, 300.0))
    assert q['model'] == 'quadratic' and q['coeffs'] == [1e-4, -0.05, 300.0] and q['c'] == 300.0
    assert pipeline.lane_model_text({'left': (0.1, 2.0), 'right': None}) == pipeline.LANE_MODEL
    assert pipeline.lane_model_text({'left': (0.1, 2.0), 'right': (1e-4, 0.1, 2.0)}) == pipeline.LANE_MODEL_QUAD
