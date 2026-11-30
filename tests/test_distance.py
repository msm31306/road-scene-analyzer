"""Exact synthetic tests for rsa/distance.py: a known pinhole camera over a flat plane, so every
distance has a true value (TuSimple has no ground-truth depth)."""
import os

import cv2
import numpy as np
import pytest
import yaml

from rsa import distance as D

ROOT = os.path.join(os.path.dirname(__file__), '..')
F, CX, CY, H_CAM = 1000.0, 640.0, 360.0, 1.5
A, Y0, Y1 = 3.7, 8.0, 20.0          # calibration rectangle on the road: X in [-A, A], Y in [Y0, Y1] (m)
SX, SY = 2 * A / 640, (Y1 - Y0) / 720


def make_camera(pitch_deg=5.0, h=H_CAM, f=F):
    """World: X right, Y forward, Z up, camera at (0, 0, h). Camera: x right, y down, z forward."""
    s, c = np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg))
    R = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]], np.float64)
    K = np.array([[f, 0, CX], [0, f, CY], [0, 0, 1]], np.float64)
    t = -R @ np.array([0, 0, h], np.float64)
    return K, R, t


def project(K, R, t, P):
    p = (K @ (R @ np.asarray(P, np.float64).T + t[:, None])).T
    return p[:, :2] / p[:, 2:3]


def road_h(K, R, t):
    """H_road as camera_tusimple builds it: 4 road points -> the 640 x 720 top-view rectangle."""
    world = np.array([[-A, Y1, 0], [A, Y1, 0], [A, Y0, 0], [-A, Y0, 0]], np.float64)
    src = project(K, R, t, world).astype(np.float32)
    dst = np.array([[0, 0], [640, 0], [640, 720], [0, 720]], np.float32)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def cam_dict(pitch_deg=5.0):
    K, R, t = make_camera(pitch_deg)
    cam = D.camera_from_homography(road_h(K, R, t), SX, SY, (1280, 720))
    cam.update({'extend_px': 2500, 'max_distance_m': 150.0, 'topview_h': 720})
    return cam


CFG = {'distance': {'class_height_m': {'car': 1.5, 'bus': 3.2, 'motorcycle': 1.4, 'truck': 3.0},
                    'high_variance_classes': ['truck'], 'max_distance_m': 150.0, 'edge_tol_px': 2.0}}


def test_camera_recovered_exactly_from_metric_homography():
    cam = cam_dict(5.0)
    assert cam['status'] == 'ok'
    assert cam['f'] == pytest.approx(F, rel=1e-6)
    assert cam['height_m'] == pytest.approx(H_CAM, rel=1e-6)
    assert cam['pitch_deg'] == pytest.approx(5.0, abs=1e-6)
    assert abs(cam["ortho_cos"]) < 1e-6
    assert D.near_edge_distance(cam) == pytest.approx(Y0, rel=1e-6)   # camera foot -> bottom TOP row


def test_homography_alone_does_not_fix_f():
    """Zero yaw / roll: r1 . r2 = 0 for every f, so a wrong longitudinal scale still yields a
    'consistent' camera with a different f. f is only as good as the period assumption."""
    K, R, t = make_camera(5.0)
    H = road_h(K, R, t)
    wrong = D.camera_from_homography(H, SX, SY * 1.2, (1280, 720))
    assert wrong['status'] == 'ok' and abs(wrong["ortho_cos"]) < 1e-6
    assert abs(wrong['f'] - F) / F > 0.1
    # camera height is set by the lateral scale and barely moves with the longitudinal one
    assert wrong['height_m'] == pytest.approx(H_CAM, rel=0.02)


def test_ground_points_exact():
    K, R, t = make_camera(5.0)
    cam = cam_dict(5.0)
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-6, 6, 50), rng.uniform(6, 120, 50), np.zeros(50)]
    g = D.ground_points(project(K, R, t, P), cam)
    assert g['valid'].all()
    np.testing.assert_allclose(g['forward_m'], P[:, 1], rtol=1e-6)
    np.testing.assert_allclose(g['lateral_m'], P[:, 0], atol=1e-5)


def test_above_horizon_is_invalid():
    cam = cam_dict(5.0)
    horizon_y = CY - F * np.tan(np.radians(5.0))
    g = D.ground_points([[640, horizon_y - 5], [640, horizon_y + 5]], cam)
    assert list(g['valid']) == [False, True]


def test_size_prior_exact_without_pitch():
    K, R, t = make_camera(0.0)
    cam = cam_dict(0.0)
    for Y in (10.0, 30.0, 70.0):
        top, bot = project(K, R, t, [[1.0, Y, 1.5], [1.0, Y, 0.0]])
        h = bot[1] - top[1]
        z = D.size_depth(h, 1.5, cam['f'])
        assert z == pytest.approx(Y, rel=1e-6)
        assert D.depth_to_forward(bot[None], z, cam)[0] == pytest.approx(Y, rel=1e-6)


def test_size_prior_error_small_under_pitch():
    K, R, t = make_camera(5.0)
    cam = cam_dict(5.0)
    for Y in (20.0, 40.0, 80.0):
        top, bot = project(K, R, t, [[0.0, Y, 1.5], [0.0, Y, 0.0]])
        z = D.size_depth(bot[1] - top[1], 1.5, cam['f'])
        assert D.depth_to_forward(bot[None], z, cam)[0] == pytest.approx(Y, rel=0.02)


def test_estimate_distances_values_and_flags():
    K, R, t = make_camera(5.0)
    cam = cam_dict(5.0)
    top, bot = project(K, R, t, [[0.0, 30.0, 1.5], [0.0, 30.0, 0.0]])
    h = bot[1] - top[1]
    boxes = np.array([[bot[0] - 40, top[1], 80, h],          # car at 30 m
                      [600, 100, 80, 50],                     # bottom above the horizon
                      [500, 600, 200, 120],                   # touches the image bottom
                      [bot[0] - 40, top[1], 80, h]], float)   # same box, unknown class
    res = D.estimate_distances(boxes, ['car', 'car', 'truck', 'tree'], CFG, cam)
    assert res[0]['method'] == 'ground_plane' and res[0]['distance_m'] == pytest.approx(30.0, rel=1e-6)
    assert res[0]['size_m'] == pytest.approx(30.0, rel=0.02) and res[0]['flags'] == []
    assert res[0]['ground_sigma_1px_m'] > 0
    assert 'outside_ground_plane' in res[1]['flags'] and res[1]['method'] == 'size_prior'
    assert {'truncated_bottom', 'high_variance_class'} <= set(res[2]['flags'])
    assert np.isnan(res[2]['size_m'])
    assert 'unknown_class_height' in res[3]['flags'] and res[3]['method'] == 'ground_plane'
    mm = D.estimate_distances(boxes[:1], ['car'], CFG, cam, image_wh=(4032, 3024))
    assert mm[0]['method'] == 'none' and 'camera_mismatch' in mm[0]['flags']
    assert D.distance_label(res[0]) == '30 m' and D.distance_label(res[1]).startswith('~')


MC = {'tophat_thresh': 25, 'min_run_px': 80, 'min_runs': 2, 'min_frac': 0.05, 'max_frac': 0.6,
      'min_ac': 0.2, 'lag_max': 2000, 'extend_px': 2500, 'tophat_ksize': 21, 'half_width': 6, 'lane_deg': 1}


def test_dash_period_square_wave_and_gates():
    rng = np.random.default_rng(0)
    v = np.arange(3220)
    prof = np.where(((v + 137) % 811) < 200, 80.0, 0.0) + rng.normal(0, 5, v.size)
    r = D.dash_period(prof, MC, near_start=2500)
    assert r['ok'] and r['period_px'] == pytest.approx(811, abs=2) and r['dash_px'] == pytest.approx(200, abs=2)
    assert D.dash_period(np.full(3220, 80.0), MC)['reason'] == 'paint_fraction'          # solid line
    dots = np.where((v % 60) < 15, 80.0, 0.0)                                            # Botts' dots
    assert D.dash_period(dots, MC)['reason'] == 'few_dashes'


@pytest.mark.parametrize('phase', [0.0, 3.0, 6.0, 9.0])
def test_dash_period_end_to_end_on_rendered_road(tmp_path, phase):
    """Dashes of known period painted on the plane, rendered by a TuSimple-like camera, measured in the
    extended top view of the calibrated homography: period_px * sy gives back the true period within the
    method bias (blur stretches far dashes; measured -2% .. +1% here, reported in runs/E8)."""
    r = D.render_dashed_road(1960.0, 1.74, 3.9, 12.19, 3.05, phase_m=phase)
    path = tmp_path / 'road.png'
    cv2.imwrite(str(path), r['image'])
    import pandas as pd
    df = pd.DataFrame([{'image_id': 'road', 'path': str(path), 'h_samples': r['h_samples'], 'lanes': r['lanes']}])
    per = D.measure_dash_periods(df, r['H_road'], MC)
    ok = per[per['ok'] == True]  # noqa: E712
    assert len(ok) == 2
    np.testing.assert_allclose(ok['period_px'].to_numpy() * r['sy'], 12.19, rtol=0.03)


def test_renderer_matches_test_camera():
    K, R, t = D.pinhole(F, H_CAM, 5.0)
    K2, R2, t2 = make_camera(5.0)
    np.testing.assert_allclose(K, K2)
    np.testing.assert_allclose(R, R2)
    np.testing.assert_allclose(t, t2)


def test_e8_config_and_calibrated_camera():
    with open(os.path.join(ROOT, 'configs', 'E8.yaml')) as f:
        cfg = yaml.safe_load(f)
    assert cfg['name'] == 'E8' and len(cfg['arms']) == 2
    if cfg['distance']['calib']['sx_m_per_px'] is None:
        pytest.skip('E8 calib not measured yet')
    cfg['camera'] = os.path.join(ROOT, cfg['camera'])
    cam = D.build_camera(cfg)
    assert cam['status'] == 'ok' and 500 < cam['f'] < 5000 and 1.0 < cam['height_m'] < 3.0
    res = D.estimate_distances([[600, 400, 80, 60]], ['car'], cfg, cam)
    assert res[0]['method'] == 'ground_plane' and 5 < res[0]['distance_m'] < 60
    calib = os.path.join(ROOT, 'runs', 'E8', 'calib.yaml')
    if os.path.exists(calib):
        with open(calib) as f:
            c = yaml.safe_load(f)
        assert c['sx_m_per_px'] == pytest.approx(cfg['distance']['calib']['sx_m_per_px'], abs=1e-6)
        assert c['sy_m_per_px'] == pytest.approx(cfg['distance']['calib']['sy_m_per_px'], abs=1e-6)


def _gd(fwd, lat, method='ground_plane'):
    return {'distance_m': fwd, 'method': method, 'ground_m': fwd, 'lateral_m': lat, 'flags': []}


def test_lead_gaps_same_lane_bumper_to_bumper():
    cfg = {'distance': {'lane_width_m': 3.7, 'class_length_m': {'car': 4.5, 'bus': 12.0}, 'gap_max_m': 80}}
    d = [_gd(30.0, 0.3), _gd(10.0, -0.4), _gd(20.0, 3.9), _gd(45.0, 0.1), _gd(12.0, 4.0)]
    g = D.lead_gaps(d, ['car', 'bus', 'car', 'car', 'car'], cfg)
    assert [x['lane'] for x in g] == [0, 0, 1, 0, 1]
    assert g[1]['lead'] and not g[0]['lead']
    assert g[1]['ahead'] == 0 and abs(g[1]['gap_m'] - (30.0 - 10.0 - 12.0)) < 1e-9    # bus length
    assert g[0]['ahead'] == 3 and abs(g[0]['gap_m'] - (45.0 - 30.0 - 4.5)) < 1e-9
    assert g[4]['ahead'] == 2 and abs(g[4]['gap_m'] - 3.5) < 1e-9
    assert np.isnan(g[3]['gap_m']) and g[3]['ahead'] is None                            # nothing ahead
    assert D.gap_label(g[0]) == 'gap 10 m' and D.gap_label(g[3]) == ''


def test_lead_gaps_skips_size_prior_far_and_overlap():
    cfg = {'distance': {'lane_width_m': 3.7, 'gap_max_m': 80, 'gap_from_max_m': 50}}    # default lengths
    d = [_gd(10.0, 0.0), _gd(12.0, 0.2), _gd(90.0, 0.0), _gd(np.nan, np.nan, 'size_prior')]
    g = D.lead_gaps(d, ['car'] * 4, cfg)
    assert np.isnan(g[0]['gap_m']) and g[0]['overlap']  # 2 m apart minus 4.5 m length: no gap
    assert g[2]['lane'] is None and g[3]['lane'] is None
    assert np.isnan(g[1]['gap_m']) and not g[1]['overlap']   # the 90 m car is beyond gap_max_m
    g = D.lead_gaps([_gd(60.0, 0.0), _gd(75.0, 0.0)], ['car', 'car'], cfg)
    assert np.isnan(g[0]['gap_m']) and g[0]['lane'] == 0     # nearer car beyond gap_from_max_m: no label
