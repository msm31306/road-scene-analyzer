"""rsa.flow (E10): LK + forward-backward check, ego homography, metrics, synthetic GT, labels, video flag."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from rsa import flow

ROOT = os.path.join(os.path.dirname(__file__), '..')


def _cfg():
    with open(os.path.join(ROOT, 'configs', 'E10.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['camera'] = os.path.join(ROOT, cfg['camera'])
    return cfg


def _texture(seed=0, h=360, w=640):
    """Smooth random texture (corners everywhere) as a gray image."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0, 255, (h // 8, w // 8)).astype(np.float32)
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(cv2.GaussianBlur(g, (0, 0), 1.5), 0, 255).astype(np.uint8)


def _shift(g, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(g, M, g.shape[::-1], borderMode=cv2.BORDER_REFLECT101)


def test_lk_recovers_translation_and_fb_is_small():
    cfg = _cfg()
    g0 = _texture()
    g1 = _shift(g0, 3.0, -2.0)
    p0 = flow.detect_corners(g0, cfg['flow']['features'])
    assert len(p0) > 50
    r = flow.lk_step(g0, g1, p0, cfg)
    k = r['status']
    assert k.mean() > 0.8
    d = np.median(r['p1'][k] - p0[k], axis=0)
    assert np.allclose(d, [3.0, -2.0], atol=0.1)
    assert np.median(r['fb_err'][k]) < 0.1


def test_fb_check_rejects_unrelated_frame():
    cfg = _cfg()
    g0, g1 = _texture(0), _texture(1)            # frame 1 has nothing to do with frame 0
    p0 = flow.detect_corners(g0, cfg['flow']['features'])
    r = flow.lk_step(g0, g1, p0, cfg)
    assert r['status'].mean() < 0.3
    assert r['status_lk'].sum() >= r['status'].sum()


def test_lk_step_empty_points():
    cfg = _cfg()
    g = _texture()
    r = flow.lk_step(g, g, np.zeros((0, 2)), cfg)
    assert r['p1'].shape == (0, 2) and r['status'].shape == (0,)


def test_ego_homography_exact_and_residual_marks_mover():
    cfg = _cfg()
    rng = np.random.default_rng(0)
    p0 = rng.uniform([0, 300], [1280, 720], (200, 2))
    H = np.array([[1.02, 0.001, -5], [0.0, 1.02, -3], [1e-6, 0, 1]])
    p1 = flow.apply_h(H, p0)
    p1[:20] += [15.0, 0.0]                       # 20 "car" points move on their own
    Hest, inl = flow.fit_ego_motion(p0, p1, cfg['flow']['ego'])
    assert not inl[:20].any() and inl[20:].mean() > 0.95
    res = np.linalg.norm(flow.residual_flow(p0, p1, Hest), axis=1)
    assert np.all(res[:20] > 10) and np.median(res[20:]) < 0.1
    boxes = np.array([[0, 0, 10, 10]])
    assert flow.points_in_boxes(np.array([[5, 5], [20, 20]]), boxes).tolist() == [True, False]
    A, inl2 = flow.fit_ego_motion(p0[20:], flow.apply_h(H, p0[20:]), dict(cfg['flow']['ego'], method='affine'))
    assert A.shape == (3, 3) and inl2.mean() > 0.5


def test_fit_ego_too_few_points():
    cfg = _cfg()
    H, inl = flow.fit_ego_motion(np.zeros((3, 2)), np.zeros((3, 2)), cfg['flow']['ego'])
    assert H is None and inl.shape == (3,)


def test_focus_of_expansion_of_radial_flow():
    vp = np.array([640.0, 230.0])
    rng = np.random.default_rng(1)
    p0 = rng.uniform([0, 250], [1280, 720], (100, 2))
    p1 = vp + 1.05 * (p0 - vp)
    assert np.allclose(flow.focus_of_expansion(p0, p1), vp, atol=1e-6)


def test_vanishing_point_of_tusimple_camera_matches_e8_horizon():
    from rsa import lanes
    vp = flow.vanishing_point(lanes.load_camera(os.path.join(ROOT, 'configs', 'camera_tusimple.yaml')))
    assert abs(vp[1] - 227.1) < 1.0 and 600 < vp[0] < 700


def test_point_errors_and_gap_metrics():
    gt = np.zeros((3, 5, 2))
    gt[2, 4] = np.nan                            # point 2 not labeled at frame 4
    pred = np.zeros((3, 5, 2))
    pred[0, 4] = [3, 4]                          # 5 px off
    pred[1, 4] = np.nan                          # lost
    e = flow.point_errors(gt, pred)
    assert e[0, 4] == 5 and np.isinf(e[1, 4]) and np.isnan(e[2, 4])
    g = flow.gap_metrics(e, [4], drift_px=4.0).iloc[0]
    assert g['n'] == 2 and g['lost'] == 0.5 and g['drifted'] == 0.5 and g['fail'] == 1.0 and g['epe_mean'] == 5


def test_synthetic_gt_is_exact_and_lk_beats_constant(tmp_path):
    """Known homographies: GT = H_t p0 exactly. LK must track forward motion; constant position must not."""
    cfg = _cfg()
    sc = dict(cfg['flow']['synthetic'], forward_scale=[1.01, 1.01])
    img = cv2.cvtColor(_texture(2, 720, 1280), cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(0)
    Hs = flow.synthetic_homographies('forward', 6, sc, np.array([640.0, 230.0]), rng)
    assert np.allclose(Hs[0], np.eye(3)) and np.isclose(Hs[5][0, 0], 1.01 ** 5)
    grays = flow.synthetic_sequence(img, Hs, 0.0, rng)
    p0 = flow.detect_corners(grays[0], cfg['flow']['features'])[:100]
    gt = np.stack([flow.apply_h(H, p0) for H in Hs], 1)
    arms = flow.predict_arms(grays, p0, cfg)
    e = {a: flow.point_errors(gt, arms[a]) for a in flow.ARMS}
    lk = e['lk_fb'][:, 5]
    assert np.median(lk[np.isfinite(lk)]) < 0.5
    assert np.nanmedian(e['const'][:, 5]) > 2
    u = flow.unit_summary(e, [5], 10.0)
    assert set(u['arms']) == set(flow.ARMS)


def test_shake_has_no_drift():
    cfg = _cfg()
    rng = np.random.default_rng(0)
    Hs = flow.synthetic_homographies('shake', 50, cfg['flow']['synthetic'], np.array([640.0, 230.0]), rng)
    tx = np.array([H[0, 2] for H in Hs[1:]])
    assert abs(tx.mean()) < 1.0               # jitter around zero, not a trend


def test_track_clip_redetects_and_draws():
    cfg = _cfg()
    cfg['flow']['min_tracks'] = 10_000           # force re-detection on every frame
    g = _texture()
    grays = [_shift(g, 2.0 * t, 0.0) for t in range(4)]
    c = flow.track_clip(grays, cfg)
    assert len(c['pairs']) == 3 and c['n_redetect_events'] >= 1
    assert c['pairs'][0]['H'] is not None
    Hs = flow.ego_chain(c['pairs'], 4)
    assert np.allclose(Hs[3][0, 2], 6.0, atol=0.3)
    p = c['pairs'][0]
    out = flow.draw_flow_arrows(g, p['p0'], p['p1'], p['status'], scale=3.0)
    assert out.shape == g.shape + (3,) and not np.array_equal(out[..., 0], g)
    col = flow.flow_to_color(flow.dense_flow(grays[0], grays[1], cfg['flow']['farneback']))
    assert col.shape == g.shape + (3,)


def test_classify_failures_left_frame_and_vehicle():
    cfg = _cfg()
    g = _texture(h=720, w=1280)
    pair = {'t': 0, 'p0': np.float32([[1276, 400], [500, 500], [800, 600]]),
            'p1': np.float32([[1290, 400], [500, 500], [800, 600]]),
            'status': np.array([False, False, False]), 'H': np.eye(3)}
    boxes = np.array([[450, 450, 100, 100]])
    c = flow.classify_failures(pair, g, g, boxes, boxes, cfg)
    assert c[0] == 'left_frame' and c[1] == 'on_vehicle' and c[2] in flow.FAIL_CATS


def _fake_clip(tmp_path, n=20):
    d = tmp_path / 'clips' / '0601' / 'fakeclip'
    d.mkdir(parents=True)
    g = _texture(3, 720, 1280)
    for t in range(1, n + 1):
        cv2.imwrite(str(d / f'{t}.jpg'), cv2.cvtColor(_shift(g, 1.5 * (t - 1), 0.5 * (t - 1)), cv2.COLOR_GRAY2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 98])
    return str(d)


def test_labels_pending_then_evaluated(tmp_path):
    """No label file -> 'pending manual labels'. A label file in the tool's format (here written by the test
    from the KNOWN shift of a synthetic clip, not a real annotation) -> LK error small, constant large."""
    cfg = _cfg()
    cfg['flow']['labels']['dir'] = str(tmp_path / 'labels')
    clip = _fake_clip(tmp_path)
    r = flow.evaluate_labels(cfg, [clip])
    assert r['status'] == 'pending manual labels' and r['missing'] == ['0601_fakeclip.json']
    import importlib.util
    spec = importlib.util.spec_from_file_location('label_points', os.path.join(ROOT, 'tools', 'label_points.py'))
    lp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lp)
    rec = lp.new_record(clip, [1, 5, 10, 15, 20], 'test')
    g = cv2.imread(os.path.join(clip, '1.jpg'), cv2.IMREAD_GRAYSCALE)
    starts = flow.detect_corners(g, cfg['flow']['features'])[:6]
    for i, (x, y) in enumerate(starts):
        xy = {str(f): [float(x + 1.5 * (f - 1)), float(y + 0.5 * (f - 1))] for f in [1, 5, 10, 15, 20]}
        xy['15'] = None                                       # 'not visible' click
        rec['points'].append({'id': i, 'kind': 'other', 'xy': xy})
    lp.save(rec, flow.label_path(cfg['flow']['labels']['dir'], clip))
    r = flow.evaluate_labels(cfg, [clip])
    assert r['status'] == 'ok' and r['n_files'] == 1
    t = flow.arm_table(r['err'], r['frames'], 10.0)
    last = t[t['gap'] == 19].set_index('arm')
    assert last.loc['lk_fb', 'epe_mean'] < 1.0 and last.loc['const', 'fail'] == 1.0
    assert (t[t['gap'] == 14]['n'] == 0).all()               # the null clicks are not scored


def test_e10_config_is_complete_copy_of_e9():
    def keys(d, prefix=''):
        out = set()
        for k, v in d.items():
            out.add(prefix + k)
            if isinstance(v, dict):
                out |= keys(v, prefix + k + '.')
        return out
    with open(os.path.join(ROOT, 'configs', 'E9.yaml')) as f:
        e9 = yaml.safe_load(f)
    e10 = _cfg()
    missing = keys(e9) - keys(e10)
    assert not missing, f'E10.yaml lacks {sorted(missing)}'
    assert e10['name'] == 'E10' and e10['video']['flow_arrows'] is False
    assert e10['flow']['labels']['frames'][0] == 1


def test_run_video_flow_arrows_flag(tmp_path, monkeypatch):
    """video.flow_arrows true draws arrows and times a 'flow' stage; the default (absent / false) does not."""
    from rsa import video
    cfg = _cfg()
    d = tmp_path / 'clip'
    d.mkdir()
    g = _texture(4, 720, 1280)
    for k in range(1, 4):
        cv2.imwrite(str(d / f'{k}.jpg'), cv2.cvtColor(_shift(g, 3.0 * k, 0), cv2.COLOR_GRAY2BGR))
    monkeypatch.setattr(video, 'propose', lambda *a, **k: pd.DataFrame(
        {'x': [], 'y': [], 'width': [], 'height': [], 'proposal_label': [], 'proposal_score': []}))
    models_ = (lambda p: np.ones(len(p), np.float32),
               lambda c: np.tile(np.array([[0.7, 0.1, 0.1, 0.1]], np.float32), (len(c), 1)))
    s0 = video.run_video(cfg, str(d), str(tmp_path / 'a.mp4'), models_=models_, write_video=False)
    assert 'flow' not in s0['ms_per_stage']
    cfg['video']['flow_arrows'] = True
    seen = []
    s1 = video.run_video(cfg, str(d), str(tmp_path / 'b.mp4'), models_=models_, write_video=False,
                         frame_hook=lambda img, frame, i, rows: seen.append(frame.copy()) or frame)
    assert 'flow' in s1['ms_per_stage'] and len(seen) == 3
