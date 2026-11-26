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
