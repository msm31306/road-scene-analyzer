"""End-to-end tests for rsa/lanes.py on a synthetic 1280x720 road image."""
import copy
import os

import cv2
import numpy as np
import pytest
import yaml

from rsa import lanes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = lanes.load_camera(os.path.join(ROOT, 'tests', 'camera_synthetic.yaml'))
with open(os.path.join(ROOT, 'configs', 'E1.yaml')) as f:
    CFG = yaml.safe_load(f)

VP = (640.0, 280.0)                 # vanishing point consistent with the camera src points
BOTTOM_X = {'left': 320.0, 'right': 960.0}   # lane x at image row 710


def true_x(side, y):
    """Ground-truth image x of a synthetic lane at image row y (line through VP)."""
    return VP[0] + (BOTTOM_X[side] - VP[0]) * (np.asarray(y, float) - VP[1]) / (710.0 - VP[1])


def make_road(seed=0):
    """Gray road, two white dashed lanes converging to VP, a dark shadow band with a
    bright crack-like edge as distractor, mild sensor noise. BGR uint8 1280x720."""
    rng = np.random.default_rng(seed)
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:300] = (200, 170, 140)                     # sky
    img[300:] = (100, 100, 100)                     # asphalt
    # shadow band across the road
    y0, y1 = 520, 580
    img[y0:y1] = (45, 45, 45)
    # dashes: 10 dashes along y, perspective width ~ distance below the horizon
    def half_w(y):
        return max(1.5, 0.025 * (y - VP[1]))
    edges = np.linspace(330, 720, 14)
    for side in ('left', 'right'):
        for i in range(0, len(edges) - 1, 2):
            ya, yb = edges[i], edges[i + 1]
            xa, xb = true_x(side, ya), true_x(side, yb)
            poly = np.array([[xa - half_w(ya), ya], [xa + half_w(ya), ya],
                             [xb + half_w(yb), yb], [xb - half_w(yb), yb]], np.int32)
            cv2.fillConvexPoly(img, poly, (235, 235, 235))
    # paint inside the shadow is darker (realistic: fails the color threshold, top-hat keeps it)
    band = img[y0:y1]
    band[band.sum(axis=2) > 600] = (140, 140, 140)
    # crack: a jagged bright thin line along the band, the distractor
    xs = np.arange(380, 900, 20)
    ys = y0 + 10 + rng.integers(-6, 7, len(xs))
    cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, (210, 210, 210), 2)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def cfg_with(**lane_overrides):
    cfg = copy.deepcopy(CFG)
    cfg['lane'].update(lane_overrides)
    return cfg


def test_synthetic_road_both_lanes_accurate():
    img = make_road()
    res = lanes.run_lanes(img, CAM, cfg_with(patch_filter=False))
    assert res['status'] == 'ok', res['info']['fit']
    rows = np.asarray(CFG['eval_rows'], float)
    for side in ('left', 'right'):
        err = np.abs(res['x_at_rows'][side] - true_x(side, rows))
        assert np.isfinite(err).all()
        assert err.max() < 10.0, (side, err)
    assert res['mask'].dtype == np.uint8 and set(np.unique(res['mask'])) <= {0, 255}
    assert set(np.unique(res['top_mask'])) <= {0, 255}
    for k in ('candidates', 'topview', 'fit', 'to_image', 'total'):
        assert k in res['timings_ms']


def test_all_ones_scorer_is_identity():
    img = make_road()
    classical = lanes.run_lanes(img, CAM, cfg_with(patch_filter=False))
    cnn = lanes.run_lanes(img, CAM, cfg_with(patch_filter=True), score_patches=lambda p: np.ones(len(p)))
    assert np.array_equal(cnn['top_mask_filtered'], classical['top_mask'])
    assert cnn['lanes'] == classical['lanes']
    info = cnn['info']['patch']
    assert info['cells_scored'] > 0 and info['cells_accepted'] == info['cells_scored']
    assert info['pixels_after'] == info['pixels_before']


def test_scorer_sees_uint8_batches_once():
    img = make_road()
    calls = []

    def scorer(p):
        calls.append((p.shape, p.dtype))
        return np.ones(len(p))

    lanes.run_lanes(img, CAM, cfg_with(patch_filter=True), score_patches=scorer)
    assert len(calls) == 1
    assert calls[0][0][1:] == (32, 32, 3) and calls[0][1] == np.uint8


def test_drop_unscored_variant_only_removes_sparse_pixels():
    img = make_road()
    cfg = cfg_with(patch_filter=True)
    cfg['lane']['patch'] = dict(cfg['lane']['patch'], keep_unscored=False)
    res = lanes.run_lanes(img, CAM, cfg, score_patches=lambda p: np.ones(len(p)))
    info = res['info']['patch']
    assert info['pixels_before'] - info['pixels_after'] == info['pixels_unscored']


def test_all_zeros_scorer_gives_insufficient_evidence():
    img = make_road()
    res = lanes.run_lanes(img, CAM, cfg_with(patch_filter=True), score_patches=lambda p: np.zeros(len(p)))
    assert res['status'] == 'insufficient_evidence'
    assert res['info']['patch']['cells_accepted'] == 0


def test_blank_image_is_insufficient_evidence():
    img = np.full((720, 1280, 3), 100, np.uint8)
    res = lanes.run_lanes(img, CAM, cfg_with(patch_filter=False))
    assert res['status'] == 'insufficient_evidence'
    assert res['lanes'] == {'left': None, 'right': None}
    assert np.isnan(res['x_at_rows']['left']).all() and np.isnan(res['x_at_rows']['right']).all()
    # also through the CNN path: zero scored cells means the scorer is never called
    res2 = lanes.run_lanes(img, CAM, cfg_with(patch_filter=True), score_patches=lambda p: 1 / 0)
    assert res2['status'] == 'insufficient_evidence'


def test_patch_filter_without_scorer_raises():
    with pytest.raises(ValueError):
        lanes.run_lanes(make_road(), CAM, cfg_with(patch_filter=True))


@pytest.mark.parametrize('color', ['gray', 'hsv'])
@pytest.mark.parametrize('filt', ['gaussian', 'bilateral'])
@pytest.mark.parametrize('edge', ['sobel', 'canny'])
def test_preprocessing_variants_run(color, filt, edge):
    img = make_road()
    res = lanes.run_lanes(img, CAM, cfg_with(color=color, filter=filt, edge=edge, patch_filter=False))
    assert res['mask'].shape == (720, 1280)
    assert res['status'] == 'ok', (color, filt, edge, res['info']['fit'])
    rows = np.asarray(CFG['eval_rows'], float)
    for side in ('left', 'right'):
        assert np.nanmax(np.abs(res['x_at_rows'][side] - true_x(side, rows))) < 10.0


def test_candidates_respect_roi():
    img = make_road()
    m = lanes.candidates(img, CAM, CFG)
    roi = lanes.roi_mask(img.shape, CAM)
    assert not np.any(m[roi == 0])


def test_patch_filter_max_rule_and_unscored_pixels():
    """Pixel survives if ANY scored covering cell is accepted; sparse pixels are kept."""
    cfg = cfg_with()
    top_img = np.zeros((64, 64, 3), np.uint8)
    top_mask = np.zeros((64, 64), np.uint8)
    top_mask[20:28, 20:28] = 255          # 64 px blob at the centre: covered by all 9 cells
    top_img[:, 40:] = 255                 # cells whose window reaches x >= 40 look "bright"
    top_mask[2, 62] = 255                 # lone pixel: only cells with < 20 candidates cover it

    def scorer(p):                        # accept only bright-looking cells
        return (p.mean(axis=(1, 2, 3)) > 50).astype(float)

    out, info = lanes.patch_filter(top_img, top_mask, scorer, cfg)
    assert info['cells_total'] == 9
    assert info['cells_scored'] == 4      # cells with origin x,y in {0,16} contain the whole blob
    # cell at x origin 16 spans 16..47 (bright part) -> accepted; it covers the blob, so the blob survives
    assert (out[20:28, 20:28] == 255).all()
    assert out[2, 62] == 255 and info['pixels_unscored'] == 1
    # same blob with every cell rejected is removed, the unscored pixel stays
    out0, _ = lanes.patch_filter(top_img, top_mask, lambda p: np.zeros(len(p)), cfg)
    assert not out0[20:28, 20:28].any() and out0[2, 62] == 255


def make_mixed_road(seed=0):
    """Solid left ego line, dashed right ego line (duty 0.3 in the top view), and a solid
    adjacent lane line beyond the dashed one. Returns (BGR image, bottom x of each line).
    Dashes are laid out in TOP-view y (equal ground length) and mapped to image rows, so
    the duty cycle is the one the column histogram sees."""
    rng = np.random.default_rng(seed)
    bottom = {'left': 360.0, 'right': 800.0, 'adjacent': 1240.0}   # top-view x 180, 400, 620
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:300] = (200, 170, 140)
    img[300:] = (100, 100, 100)
    _, H_inv = lanes.road_homography(CAM)

    def img_row(ty):        # top-view y -> image y (horizontal lines stay horizontal here)
        p = cv2.perspectiveTransform(np.array([[[320.0, ty]]]), H_inv)
        return float(p[0, 0, 1])

    def x_at(bx, y):
        return VP[0] + (bx - VP[0]) * (y - VP[1]) / (710.0 - VP[1])

    def half_w(y):
        return max(1.5, 0.025 * (y - VP[1]))

    def paint(bx, ya, yb):
        xa, xb = x_at(bx, ya), x_at(bx, yb)
        poly = np.array([[xa - half_w(ya), ya], [xa + half_w(ya), ya],
                         [xb + half_w(yb), yb], [xb - half_w(yb), yb]], np.int32)
        cv2.fillConvexPoly(img, poly, (235, 235, 235))

    paint(bottom['left'], 400, 719)
    paint(bottom['adjacent'], 400, 719)
    period, duty = 120.0, 0.3
    for t0 in np.arange(0.0, 720.0, period):
        paint(bottom['right'], img_row(t0), img_row(min(t0 + duty * period, 720.0)))
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8), bottom


def test_dashed_ego_line_beside_solid_lines():
    img, bottom = make_mixed_road()
    res = lanes.run_lanes(img, CAM, cfg_with(patch_filter=False))
    assert res['status'] == 'ok', res['info']['fit']
    rows = np.asarray(CFG['eval_rows'], float)
    for side in ('left', 'right'):
        truth = VP[0] + (bottom[side] - VP[0]) * (rows - VP[1]) / (710.0 - VP[1])
        err = np.abs(res['x_at_rows'][side] - truth)
        assert err.max() < 10.0, (side, err, res['info']['fit'])


# ---------------------------------------------------------------- soft CNN mode (P(lane) as evidence weight)

def soft_cfg(unscored_weight=0.5, min_weight=0.1, gamma=1):
    cfg = cfg_with(patch_filter=True, patch_filter_mode='soft')
    cfg['lane']['soft'] = {'unscored_weight': unscored_weight, 'min_weight': min_weight, 'gamma': gamma}
    return cfg


def test_soft_all_ones_scorer_reproduces_classical_fit():
    """Weights all 1 (scored cells P=1, unscored weight 1): same peaks, same lines (float tolerance)."""
    img = make_road()
    classical = lanes.run_lanes(img, CAM, cfg_with(patch_filter=False))
    soft = lanes.run_lanes(img, CAM, soft_cfg(unscored_weight=1.0), score_patches=lambda p: np.ones(len(p)))
    assert np.all(soft['top_weights'][soft['top_mask'] > 0] == 1.0)
    assert soft['info']['fit']['peaks'] == classical['info']['fit']['peaks']
    assert soft['status'] == classical['status'] == 'ok'
    for side in ('left', 'right'):
        np.testing.assert_allclose(soft['lanes'][side], classical['lanes'][side], atol=1e-6)
        assert soft['info']['fit'][side]['n_inliers'] == pytest.approx(classical['info']['fit'][side]['n_inliers'])
    # the default neutral weight for unscored (sparse) pixels barely moves the fit on this road
    soft05 = lanes.run_lanes(img, CAM, soft_cfg(unscored_weight=0.5), score_patches=lambda p: np.ones(len(p)))
    for side in ('left', 'right'):
        assert np.nanmax(np.abs(soft05['x_at_rows'][side] - classical['x_at_rows'][side])) < 1.0


def test_soft_weights_math():
    """w = P**gamma on scored pixels, unscored_weight where no scored cell covers, 0 off the candidates."""
    score_map = np.array([[0.8, 0.8, -np.inf], [0.5, 0.0, -np.inf]], np.float32)
    mask = np.array([[255, 0, 255], [255, 255, 0]], np.uint8)
    w = lanes.weights_from_scores(score_map, mask, soft_cfg(unscored_weight=0.4, gamma=2))
    np.testing.assert_allclose(w, [[0.64, 0.0, 0.4], [0.25, 0.0, 0.0]], atol=1e-6)


def _two_column_mask(h=720, w=640):
    """Top-view mask: column A at x=140 (100 % rows), column B at x=200 (50 % rows), right lane x=500."""
    m = np.zeros((h, w), np.uint8)
    m[:, 140] = 255
    m[::2, 200] = 255
    m[:, 500] = 255
    return m


def test_weighted_histogram_peak_choice():
    """Histogram = sum of weights per column: 360 px at w=0.2 (mass 72) loses to 180 px at w=1 (mass 180)."""
    m = _two_column_mask()
    cfg = soft_cfg(min_weight=0.1)
    cfg['lane']['fit'] = dict(cfg['lane']['fit'], min_inliers=50)
    _, _, info_u = lanes.fit(m, cfg)                                   # unweighted: counts 360 vs 180
    assert 140 in info_u['peaks'] and 200 not in info_u['peaks']       # distance 150 keeps the taller one
    wts = np.where(m > 0, 1.0, 0.0).astype(np.float32)
    wts[:, 140] = 0.2
    _, _, info_w = lanes.fit(m, cfg, weights=wts)
    assert 200 in info_w['peaks'] and 140 not in info_w['peaks']


@pytest.mark.parametrize('crack_w', [0.05, 0.2])   # below min_weight (dropped from RANSAC) and above it (weighted only)
def test_soft_fit_ignores_low_confidence_crack(crack_w):
    """A dense bright crack beside a dashed ego line: the unweighted fit locks onto the crack, the soft
    fit (crack has low CNN weight) recovers the true line."""
    h, w = 720, 640
    m = np.zeros((h, w), np.uint8)
    true_x, crack_x = 140, 186
    for y0 in range(0, h, 100):                     # dashed ego line, duty 0.4, 2 px wide
        m[y0:y0 + 40, true_x - 1:true_x + 1] = 255
    m[:, crack_x - 2:crack_x + 2] = 255             # solid crack, 4 px wide: taller peak
    m[:, 499:501] = 255                             # right ego line
    wts = np.where(m > 0, 0.97, 0.0).astype(np.float32)
    wts[:, crack_x - 2:crack_x + 2] = crack_w
    cfg = soft_cfg(min_weight=0.1)
    lanes_u, status_u, _ = lanes.fit(m, cfg)
    lanes_s, status_s, info_s = lanes.fit(m, cfg, weights=wts)
    ys = np.arange(0, h, 50)
    xu = lanes_u['left'][0] * ys + lanes_u['left'][1]
    xs = lanes_s['left'][0] * ys + lanes_s['left'][1]
    assert np.abs(xu - crack_x).max() < 3            # unweighted is pulled onto the crack
    assert status_s == 'ok' and np.abs(xs - (true_x - 0.5)).max() < 1.5
    assert abs(info_s['left']['peak'] - true_x) <= 2
    assert isinstance(info_s['left']['n_inliers'], float)   # weighted inlier mass


def test_soft_mode_needs_scorer_and_valid_mode():
    with pytest.raises(ValueError):
        lanes.run_lanes(make_road(), CAM, soft_cfg())
    bad = cfg_with(patch_filter=True, patch_filter_mode='fuzzy')
    with pytest.raises(ValueError):
        lanes.run_lanes(make_road(), CAM, bad, score_patches=lambda p: np.ones(len(p)))


# ---------------------------------------------------------------- E1b: line model unchanged, temporal smoothing

def test_line_config_reproduces_pre_quadratic_results_exactly():
    """Golden values printed by the lane code BEFORE the quadratic / temporal refactor (2026-11-26):
    the default line model must give bit-identical coefficients."""
    golden = {'road': {'left': (-0.0008413652175215219, 162.16975997162285),
                       'right': (0.0021715757501109397, 477.9198088566355)},
              'mixed': {'left': (-0.007591690699118838, 183.6469103808531),
                        'right': (0.006046548667412397, 396.64052121372055)}}
    for name, img in (('road', make_road()), ('mixed', make_mixed_road()[0])):
        for c in (cfg_with(patch_filter=False), copy.deepcopy(CFG)):
            c['lane']['patch_filter'] = False
            c['lane']['fit'] = {k: v for k, v in c['lane']['fit'].items()
                                if k != 'model' or c is not CFG}      # also without the key (old configs)
            res = lanes.run_lanes(img, CAM, c)
            assert res['lanes'] == golden[name], (name, res['lanes'])


def temporal_cfg(**t):
    cfg = cfg_with(patch_filter=False)
    cfg['lane']['temporal'] = {'q': 16.0, 'r': 16.0, 'gate_px': 60.0, 'reacq_k': 3, 'reacq_tol': 0.25,
                               'max_miss': 5, **t}
    return cfg


def test_temporal_constant_scene_equals_single_frame():
    img = make_road()
    for model in ('line', 'quadratic'):
        cfg = temporal_cfg()
        cfg['lane']['fit']['model'] = model
        one = lanes.run_lanes(img, CAM, cfg)
        track = lanes.track_new()
        for _ in range(6):                    # the clip loop of main.clip_pass / ldw.clip_offsets
            ev = lanes.lane_evidence(img, CAM, cfg)
            track, _ = lanes.sequence_step(track, lanes.fit_context(ev['fit_mask'], cfg, ev['top_weights']), cfg)
        h = CAM['topview_wh'][1]
        seq = lanes.track_lanes(track, cfg, h)
        x_seq = lanes.to_image(seq, lanes.road_homography(CAM)[1], CAM['topview_wh'], cfg['eval_rows'])
        assert one['status'] == 'ok' and all(seq[side] is not None for side in ('left', 'right'))
        for side in ('left', 'right'):
            assert len(seq[side]) == len(one['lanes'][side])
            assert np.allclose(seq[side], one['lanes'][side], rtol=0, atol=1e-6)
            assert np.allclose(x_seq[side], one['x_at_rows'][side], atol=1e-6, equal_nan=True)
        assert track['n_rejected'] == 0


def _top_mask(cols):
    m = np.zeros((720, 640), np.uint8)
    for x in cols:
        cv2.line(m, (int(x), 0), (int(x), 719), 255, 6)
    return m


def test_single_outlier_frame_does_not_flip_boundary():
    """Frame 4 loses the true left line and shows only one a lane width further left. The single-frame
    fit jumps there; the tracked fit is gated and keeps the boundary."""
    cfg = temporal_cfg()
    good, bad = _top_mask([150, 490]), _top_mask([40, 490])
    single, _, _ = lanes.fit(bad, cfg)
    assert abs(single['left'][1] - 40) < 3                          # the single-frame result flips
    track = lanes.track_new()
    for m in [good] * 3 + [bad] + [good] * 2:
        track, info = lanes.sequence_step(track, lanes.fit_context(m, cfg), cfg)
        out = lanes.track_lanes(track, cfg, 720)
        assert abs(lanes.lane_x(out['left'], [719.0])[0] - 150) < 3, info['step']
    assert track['n_rejected'] == 1 and track['n_reacquired'] == 0


def test_failed_frame_is_prediction_only():
    cfg = temporal_cfg()
    track = lanes.track_new()
    for m in [_top_mask([150, 490]), np.zeros((720, 640), np.uint8)]:
        track, info = lanes.sequence_step(track, lanes.fit_context(m, cfg), cfg)
    assert info['step'] == {'left': 'missing', 'right': 'missing'}
    out = lanes.track_lanes(track, cfg, 720)
    assert abs(lanes.lane_x(out['right'], [719.0])[0] - 490) < 3


def test_sustained_shift_is_reacquired_after_k_frames():
    """Lane change: from some frame on, both boundaries sit one lane width (expected_x spacing) to the
    left in every frame. The gate rejects them, then after reacq_k frames the track takes them over."""
    k = 3
    cfg = temporal_cfg(reacq_k=k)
    lw = cfg['lane']['fit']['expected_x'][1] - cfg['lane']['fit']['expected_x'][0]
    old = {'left': (0.0, 150.0), 'right': (0.0, 490.0)}
    new = {s: (0.0, v[1] - lw) for s, v in old.items()}
    track = lanes.track_new()
    for _ in range(4):
        track, _ = lanes.track_step(track, old, old, cfg, 720, 640)
    for i in range(1, k + 1):
        track, info = lanes.track_step(track, new, new, cfg, 720, 640)
        x = {s: lanes.lane_x(lanes.track_lanes(track, cfg, 720)[s], [719.0])[0] for s in ('left', 'right')}
        if i < k:
            assert info == {'left': 'rejected', 'right': 'rejected'}
            assert abs(x['left'] - 150) < 1e-6 and abs(x['right'] - 490) < 1e-6
        else:
            assert info == {'left': 'reacquired', 'right': 'reacquired'}
            assert abs(x['left'] - (150 - lw)) < 1e-6 and abs(x['right'] - (490 - lw)) < 1e-6
    # a shift on ONE side only (off-centre pick of the calibrated prior) never re-acquires
    track = lanes.track_new()
    for _ in range(4):
        track, _ = lanes.track_step(track, old, old, cfg, 720, 640)
    half = {'left': new['left'], 'right': old['right']}
    for _ in range(2 * k):
        track, _ = lanes.track_step(track, old, half, cfg, 720, 640)
    assert track['n_reacquired'] == 0


# ---------------------------------------------------------------- E1c: lane-change handling (defaults = E1b)

FIXTURE = os.path.join(ROOT, 'tests', 'fixtures', 'e1b_val_clips.json')
E1B_EQUIV = {'assoc': 'side', 'init_tol': 0.25, 'swap_centre': False, 'swap_margin': 0.0, 'gate_sigma': 0.0,
             'reacq_mode': 'both_shift', 'implied_side': False, 'width_source': 'calibrated'}


def _replay_clip(frames, cfg):
    """Replay the tracker on cached peaks and side fits (fit_cached keys) of a real clip; frame-20 lanes."""
    fc = cfg['lane']['fit']
    track, h, w = lanes.track_new(), 720, 640
    for fr in frames:
        if fr is None:
            track, _ = lanes.track_step(track, {}, {}, cfg, h, w)
            continue
        h, w = fr['h'], fr['w']
        ctx = {'peaks': np.asarray(fr['peaks'], int), 'center': fr['center'], 'h': h, 'w': w}
        cache = {(p, fc.get('model', 'line'), fc.get('quad_max_abs_a'), fc.get('quad_min_span')):
                 (((None if ln is None else tuple(ln)), {'reason': why}), 0.0) for p, ln, why in fr['fits']}
        track, _ = lanes.sequence_step(track, ctx, cfg, cache)
    return track


def _replay_mae(clip, cfg):
    from rsa import evaluate
    cam = lanes.load_camera(os.path.join(ROOT, 'configs', 'camera_tusimple.yaml'))
    track = _replay_clip(clip['frames'], cfg)
    x = lanes.to_image(lanes.track_lanes(track, cfg, 720), lanes.road_homography(cam)[1], cam['topview_wh'],
                       cfg['eval_rows'])
    gt = {s: np.array([np.nan if v is None else v for v in clip['gt'][s]]) for s in ('left', 'right')}
    r = evaluate.lane_image_summary(x, gt)
    return r['mae'], r['valid']


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason='fixture missing')
def test_e1b_per_image_output_pinned_on_real_clips():
    """Six TuSimple val clips (cached peaks and side fits): the E1b config, and the E1b config with every E1c
    key set to its E1b-equivalent value, both give the published runs/E1b/val cnn_temporal frame-20 MAE and
    valid flag; the E1c config gives its own (different on the first three clips)."""
    import json
    with open(FIXTURE) as f:
        clips = json.load(f)['clips']
    with open(os.path.join(ROOT, 'configs', 'E1b.yaml')) as f:
        e1b = yaml.safe_load(f)
    with open(os.path.join(ROOT, 'configs', 'E1c.yaml')) as f:
        e1c = yaml.safe_load(f)
    equiv = copy.deepcopy(e1b)
    equiv['lane']['temporal'].update(E1B_EQUIV)
    assert len(clips) >= 5
    n_diff = 0
    for iid, clip in clips.items():
        for cfg in (e1b, equiv):
            mae, valid = _replay_mae(clip, cfg)
            assert valid == clip['e1b_valid'], iid
            assert np.isclose(mae, clip['e1b_mae'], rtol=0, atol=1e-9), (iid, mae, clip['e1b_mae'])
        mae, valid = _replay_mae(clip, e1c)
        assert valid == clip['e1c_valid'] and np.isclose(mae, clip['e1c_mae'], rtol=0, atol=1e-9), iid
        n_diff += (valid != clip['e1b_valid']) or not np.isclose(mae, clip['e1b_mae'], atol=1e-6)
    assert n_diff >= 3


def test_e1c_configs_keep_e1b_values():
    """E1c is E1b plus the new lane.temporal keys: every other value is identical (one factor changed)."""
    with open(os.path.join(ROOT, 'configs', 'E1b.yaml')) as f:
        e1b = yaml.safe_load(f)
    with open(os.path.join(ROOT, 'configs', 'E1c.yaml')) as f:
        e1c = yaml.safe_load(f)
    assert e1c['name'] == 'E1c'
    for k in set(e1b) - {'name', 'arms'}:
        if k != 'lane':
            assert e1c[k] == e1b[k], k
    for k in set(e1b['lane']) - {'temporal'}:
        assert e1c['lane'][k] == e1b['lane'][k], k
    t = e1c['lane']['temporal']
    assert {k: t[k] for k in e1b['lane']['temporal']} == e1b['lane']['temporal']
    assert set(t) - set(e1b['lane']['temporal']) == set(E1B_EQUIV)


def _lc_cfg(**t):
    return temporal_cfg(gate_px=20.0, q=4.0, **t)


def _bottom(track, cfg):
    out = lanes.track_lanes(track, cfg, 720)
    return {s: None if out[s] is None else float(lanes.lane_x(out[s], [719.0])[0]) for s in ('left', 'right')}


def test_nearest_assoc_follows_a_boundary_across_the_centre_and_swap_renames_it():
    """Lane change to the left: the left boundary drifts 6 px per frame from 260 past the centre (320), the
    right one leaves the view. With side association the left track cannot take a peak right of the centre;
    with nearest association it follows it, and swap_centre turns it into the right boundary."""
    path = [260 + 6 * i for i in range(20)]                       # ends at 374
    masks = [_top_mask([x] + ([x + 356] if x + 356 < 630 else [])) for x in path]
    res = {}
    for name, cfg in (('side', _lc_cfg()), ('nearest', _lc_cfg(assoc='nearest')),
                      ('swap', _lc_cfg(assoc='nearest', swap_centre=True))):
        track = lanes.track_new()
        for m in masks:
            track, _ = lanes.sequence_step(track, lanes.fit_context(m, cfg), cfg)
        res[name] = (track, _bottom(track, cfg))
    assert res['side'][1]['left'] is None or abs(res['side'][1]['left'] - path[-1]) > 20
    assert abs(res['nearest'][1]['left'] - path[-1]) < 15         # followed (Kalman lag), but still called left
    tr, b = res['swap']
    assert tr['n_swapped'] == 1 and b['left'] is None and abs(b['right'] - path[-1]) < 15


def test_width_prior_initializes_the_missing_side_only_near_one_lane_width():
    cfg = _lc_cfg(assoc='nearest', init_tol=0.1)
    lw = cfg['lane']['fit']['expected_x'][1] - cfg['lane']['fit']['expected_x'][0]
    for far, ok in ((470 + lw - 300, False), (130 + lw, True)):    # right peak at 300 px or exactly 1 lane width
        track = lanes.track_new()
        track, _ = lanes.sequence_step(track, lanes.fit_context(_top_mask([130]), cfg), cfg)   # left only
        track, info = lanes.sequence_step(track, lanes.fit_context(_top_mask([130, far]), cfg), cfg)
        b = _bottom(track, cfg)
        assert (info['step']['right'] == 'init') == ok, (far, info['step'])
        if ok:
            assert abs(b['right'] - far) < 3


def test_implied_side_reports_the_other_boundary_one_lane_width_away():
    cfg = _lc_cfg(implied_side=True)
    lw = cfg['lane']['fit']['expected_x'][1] - cfg['lane']['fit']['expected_x'][0]
    track = lanes.track_new()
    track, _ = lanes.sequence_step(track, lanes.fit_context(_top_mask([330]), cfg), cfg)     # right only
    b = _bottom(track, cfg)
    assert abs(b['right'] - 330) < 3 and abs(b['left'] - (b['right'] - lw)) < 1e-6
    off = _lc_cfg()
    assert _bottom(track, off)['left'] is None


def test_gate_sigma_widens_the_gate_after_misses():
    old = {'left': (0.0, 150.0), 'right': (0.0, 490.0)}
    moved = {'left': (0.0, 175.0), 'right': (0.0, 490.0)}         # 25 px: outside the fixed 20 px gate
    for gs, want in ((0.0, 'rejected'), (6.0, 'update')):
        cfg = _lc_cfg(gate_sigma=gs)
        track = lanes.track_new()
        track, _ = lanes.track_step(track, old, old, cfg, 720, 640)
        for _ in range(3):                                        # misses grow P
            track, _ = lanes.track_step(track, {'right': old['right']}, {}, cfg, 720, 640)
        track, info = lanes.track_step(track, moved, moved, cfg, 720, 640)
        assert info['left'] == want, gs


def test_side_reacquire_needs_k_stable_frames_outside_the_gate():
    k = 3
    cfg = _lc_cfg(reacq_mode='side', reacq_k=k)
    old = {'left': (0.0, 150.0), 'right': (0.0, 490.0)}
    cal = {'left': (0.0, 220.0), 'right': (0.0, 490.0)}
    track = lanes.track_new()
    track, _ = lanes.track_step(track, old, old, cfg, 720, 640)
    for i in range(1, k + 1):
        track, info = lanes.track_step(track, old, cal, cfg, 720, 640)
        assert info['left'] == ('reacquired' if i == k else 'update'), i
    assert abs(_bottom(track, cfg)['left'] - 220) < 1e-6 and info['right'] == 'update'


# ---------------------------------------------------------------- E12: RANSAC vs probabilistic Hough line fit

E12_HOUGH = {'rho': 1, 'theta_deg': 1, 'threshold': 30, 'min_line_length': 40, 'max_line_gap': 20, 'angle_max_deg': 20}


def _hough_cfg(**h):
    c = copy.deepcopy(CFG)
    c['lane']['fit']['method'] = 'hough'
    c['lane']['fit']['hough'] = {**E12_HOUGH, **h}
    return c


def _dashed_top_mask(lines, h=720, w=640, half=3, noise=0.0, seed=0):
    """Top-view mask with dashed lines x = m*y + b (60 px dash, 60 px gap), optional salt noise."""
    m = np.zeros((h, w), np.uint8)
    for a, b in lines:
        for y in range(h):
            if (y // 60) % 2 == 0:
                x = int(round(a * y + b))
                m[y, max(0, x - half):x + half + 1] = 255
    if noise:
        m[np.random.default_rng(seed).random((h, w)) < noise] = 255
    return m


def test_default_fit_method_is_ransac_bit_for_bit():
    """No lane.fit.method key, and method: ransac with hough keys present, give identical fits and infos
    (E12's ransac arms must reproduce E1)."""
    for img in (make_road(), make_mixed_road()[0]):
        top = lanes.run_lanes(img, CAM, cfg_with(patch_filter=False))['top_mask']
        base = copy.deepcopy(CFG)
        base['lane']['fit'].pop('method', None)
        explicit = _hough_cfg()
        explicit['lane']['fit']['method'] = 'ransac'
        assert lanes.fit(top, base) == lanes.fit(top, explicit)
    m = _dashed_top_mask([(0.05, 140.0), (-0.03, 500.0)], noise=0.01)
    assert lanes.fit(m, base) == lanes.fit(m, explicit)


def test_hough_recovers_synthetic_dashed_lines():
    m = _dashed_top_mask([(0.05, 140.0), (-0.03, 500.0)], noise=0.005)
    ln, status, info = lanes.fit(m, _hough_cfg())
    assert status == 'ok'
    ys = np.arange(0, 720, 40)
    assert np.abs(lanes.lane_x(ln['left'], ys) - (0.05 * ys + 140)).max() < 3
    assert np.abs(lanes.lane_x(ln['right'], ys) - (-0.03 * ys + 500)).max() < 3
    assert info['left']['model'] == 'line' and info['left']['reason'] is None
    assert lanes.fit(m, _hough_cfg()) == (ln, status, info)          # deterministic (OpenCV's fixed PPHT seed)
    # hough_line directly: one clean vertical line
    one = _dashed_top_mask([(0.0, 300.0)], half=0)
    lane, hi = lanes.hough_line(one, _hough_cfg())
    assert lane is not None and abs(lane[0]) < 1e-6 and abs(lane[1] - 300) < 1e-6 and hi['n_chosen'] >= 2


def test_hough_reports_failure_on_empty_or_sparse_mask():
    c = _hough_cfg()
    lane, hi = lanes.hough_line(np.zeros((720, 640), np.uint8), c)
    assert lane is None and hi['reason'] == 'hough_no_line'
    sparse = _dashed_top_mask([], noise=0.002)
    lane, hi = lanes.hough_line(sparse, c)
    assert lane is None and hi['reason'] == 'hough_no_line'
    # side level: a peak exists (a short column of dots far apart) but no segment passes -> hough_no_line
    m = np.zeros((720, 640), np.uint8)
    m[360::25, 140] = 255
    m[:, 500] = 255
    ctx = lanes.fit_context(m, c)
    lane, si = lanes.fit_side(ctx, 140, c)
    assert lane is None and si['reason'] == 'hough_no_line'
    assert lanes.fit_side(ctx, 500, c)[0] is not None
    # a horizontal bar fails the angle limit
    bar = np.zeros((720, 640), np.uint8)
    bar[400:403, 100:400] = 255
    assert lanes.hough_line(bar, c)[0] is None
    with pytest.raises(ValueError):
        bad = _hough_cfg()
        bad['lane']['fit']['method'] = 'houghp'
        lanes.fit(m, bad)


def test_e12_config_is_e1_plus_hough_keys_and_pairs():
    """E12.yaml = E1.yaml + lane.fit.method / lane.fit.hough / tune.hough, same values elsewhere; e1_pairs adds
    each hough arm vs its ransac twin and leaves the E1 pairs unchanged."""
    import main
    with open(os.path.join(ROOT, 'configs', 'E12.yaml')) as f:
        e12 = yaml.safe_load(f)
    assert e12['name'] == 'E12' and e12['lane']['fit']['method'] == 'ransac'
    for k in ('name', 'arms', 'tune'):
        e12.pop(k)
    e1 = copy.deepcopy(CFG)
    for k in ('name', 'arms', 'tune'):
        e1.pop(k)
    for k in ('method', 'hough'):
        e12['lane']['fit'].pop(k)
    assert e12 == e1
    with open(os.path.join(ROOT, 'configs', 'E12.yaml')) as f:
        arms = yaml.safe_load(f)['arms']
    assert main.e1_pairs(arms) == [('classical', 'cnn'), ('classical', 'classical_hough'), ('classical', 'cnn_hough'),
                                   ('cnn', 'cnn_hough')]
    assert main.e1_pairs(CFG['arms']) == [('classical', 'cnn'), ('classical', 'cnn_soft'), ('cnn', 'cnn_soft')]
