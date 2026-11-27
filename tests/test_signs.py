"""Tests for rsa/signs.py on generated placeholder references and synthetic road backgrounds."""
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from rsa import signs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = {'sign': {'model': 'homography', 'nfeatures': 2000, 'ratio': 0.75, 'ransac_thresh': 5.0,
                'min_inliers': 10, 'success_px': 10.0,
                'e4': {'n_per_ref': 4, 'strengths': ['mild', 'strong']}}}


def synthetic_background(rng: np.random.Generator, wh: tuple[int, int] = signs.SCENE_WH) -> np.ndarray:
    """A textured fake road scene (BGR uint8) used as the scene for the sign tests.

    Sky gradient, grey asphalt with noise, dashed lane paint and random rectangles, so the
    scene has its own SIFT features that act as distractors for the matcher.
    """
    w, h = wh
    img = np.zeros((h, w, 3), np.uint8)
    horizon = h // 2
    sky = np.linspace(230, 150, horizon)[:, None, None]          # bright at top, darker to horizon
    img[:horizon] = (sky * np.array([1.0, 0.85, 0.6])).astype(np.uint8)  # bluish (BGR)
    img[horizon:] = 90
    noise = rng.normal(0, 12, (h, w, 1))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    for x0 in (w * 0.3, w * 0.7):                     # two dashed lane lines in perspective
        for t in np.arange(0.0, 1.0, 0.12):
            y1, y2 = horizon + t * (h - horizon), horizon + (t + 0.06) * (h - horizon)
            xa = w / 2 + (x0 - w / 2) * (y1 - horizon) / (h - horizon)
            xb = w / 2 + (x0 - w / 2) * (y2 - horizon) / (h - horizon)
            cv2.line(img, (int(xa), int(y1)), (int(xb), int(y2)), (230, 230, 230), 6)
    for _ in range(int(rng.integers(5, 12))):          # buildings / cars as clutter
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(horizon - 150, h - 60))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 160)), y + int(rng.integers(20, 120))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


@pytest.fixture(scope='module')
def refs(tmp_path_factory):
    out = tmp_path_factory.mktemp('refs')
    subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'make_demo_refs.py'),
                    '--out', str(out), '--seed', '0'], check=True, capture_output=True)
    r = signs.load_references(str(out), 2000)
    assert len(r) == 5 and all(len(x['kp']) > 100 for x in r)
    return r


@pytest.fixture(scope='module')
def background():
    return synthetic_background(np.random.default_rng(123))


def test_identity_scene_matches(refs, background):
    """Reference pasted unwarped (pure translation) must match with near-zero corner error."""
    ref = refs[0]
    h, w = ref['image'].shape[:2]
    scene = background.copy()
    x0, y0 = 300, 200
    scene[y0:y0 + h, x0:x0 + w] = ref['image']
    r = signs.match(scene, [ref], CFG)[0]
    assert r['status'] == 'matched'
    assert signs.corner_error(r['H_ref_to_img'], ref['corners'] + [x0, y0], ref['corners']) < 0.5


def test_mild_homography_error_small(refs, background):
    rng = np.random.default_rng(1)
    errs = []
    for ref in refs:
        scene, H, c = signs.synthetic_warp(ref['image'], background, 'mild', rng)
        assert signs.corner_error(H, c, ref['corners']) < 1e-3   # ground truth self-consistent (solver round-off only)
        r = signs.match(scene, [ref], CFG, model='homography')[0]
        assert r['status'] == 'matched'
        errs.append(signs.corner_error(r['H_ref_to_img'], c, ref['corners']))
    assert max(errs) < 3.0, errs


def test_strong_homography_beats_affine(refs, background):
    """Expected E4 finding: an affine model cannot express independent corner motion."""
    df = signs.run_e4(refs, [background], {**CFG, 'sign': {**CFG['sign'],
                      'e4': {'n_per_ref': 4, 'strengths': ['strong']}}}, seed=7)
    # use the raw estimate so a rejected trial still contributes its real misalignment,
    # and the median so one RANSAC blow-up cannot decide the comparison
    med = df.replace(np.inf, np.nan).groupby('model')['corner_err_raw'].median()
    assert med['homography'] < med['affine'], med
    paired = df.pivot_table(index=['ref_id', 'trial'], columns='model', values='corner_err_raw')
    assert (paired['homography'] < paired['affine']).mean() > 0.7


def test_scene_without_reference_is_rejected(refs, background):
    rng = np.random.default_rng(5)
    scene, _, _ = signs.synthetic_warp(refs[1]['image'], background, 'mild', rng)
    # refs[1] is in the scene, refs[0], [2], [3], [4] are not
    res = signs.match(scene, refs, CFG)
    by_id = {r['ref_id']: r for r in res}
    assert len(res) == len(refs)
    assert by_id[refs[1]['ref_id']]['status'] == 'matched'
    for ref in refs[:1] + refs[2:]:
        r = by_id[ref['ref_id']]
        assert r['status'] != 'matched' and r['H_ref_to_img'] is None and r['corners_img'] is None


def test_bad_scenes_do_not_raise(refs):
    for scene in (np.zeros((720, 1280, 3), np.uint8), np.zeros((5, 5, 3), np.uint8)):
        res = signs.match(scene, refs, CFG)
        assert [r['status'] for r in res] == ['rejected_no_matches'] * len(refs)


def test_corner_error_known_h():
    rc = signs.ref_corners_of(101, 51)
    H = np.array([[1, 0, 10], [0, 1, 20], [0, 0, 1]], np.float64)
    true = rc + [10, 20]
    assert signs.corner_error(H, true, rc) == pytest.approx(0.0)
    assert signs.corner_error(H, true + [3, 4], rc) == pytest.approx(5.0)    # 3-4-5 shift
    assert signs.corner_error(None, true, rc) == float('inf')


def test_affine_result_is_valid_3x3(refs, background):
    rng = np.random.default_rng(2)
    scene, _, _ = signs.synthetic_warp(refs[2]['image'], background, 'mild', rng)
    r = signs.match(scene, [refs[2]], CFG, model='affine')[0]
    assert r['status'] == 'matched'
    H = r['H_ref_to_img']
    assert H.shape == (3, 3) and H.dtype == np.float64
    np.testing.assert_array_equal(H[2], [0.0, 0.0, 1.0])


def test_nonconvex_quad_rejected(refs):
    ref = refs[0]
    rc = ref['corners']
    bowtie = rc[[0, 2, 1, 3]] + 100      # swapped corners self-intersect
    mirrored = rc[:, ::-1].copy() + 100  # transposed axes flips winding
    assert not signs._quad_ok(bowtie, rc, (720, 1280))
    assert not signs._quad_ok(mirrored, rc, (720, 1280))
    assert signs._quad_ok(rc + 100, rc, (720, 1280))


def test_quad_diagonal():
    rc = signs.ref_corners_of(301, 401)          # diagonal of the true quad = 500 px
    assert signs.quad_diagonal(rc) == pytest.approx(500.0)

def test_opencv_error_gets_failed_error_status(refs, background):
    bad = dict(refs[0], des=np.zeros((50, 64), np.float32))   # wrong descriptor width -> cv2.error
    res = signs.match(background, [bad, refs[1]], CFG)
    assert res[0]['status'] == 'failed_error' and res[0]['error']
    assert res[1]['status'] != 'failed_error' and res[1]['error'] is None


def test_run_real_counts_failures_and_false_positives(refs, background, tmp_path):
    rng = np.random.default_rng(11)
    ann = []
    s1, _, c1 = signs.synthetic_warp(refs[0]['image'], background, 'mild', rng)
    cv2.imwrite(str(tmp_path / 'a.png'), s1)
    ann.append({'image': 'a.png', 'ref_id': refs[0]['ref_id'], 'corners': c1.tolist()})
    # b.png holds refs[2] but is annotated ONLY with refs[3] (absent): one miss, one false positive
    s2, _, _ = signs.synthetic_warp(refs[2]['image'], background, 'mild', rng)
    cv2.imwrite(str(tmp_path / 'b.png'), s2)
    ann.append({'image': 'b.png', 'ref_id': refs[3]['ref_id'], 'corners': c1.tolist()})
    ann.append({'image': 'missing.png', 'ref_id': refs[0]['ref_id'], 'corners': c1.tolist()})
    path = tmp_path / 'sign_corners.json'
    path.write_text(__import__('json').dumps(ann))
    rows, fps = signs.run_real(refs, str(path), str(tmp_path), CFG)
    assert len(rows) == 3
    a = rows.set_index('image')
    assert a.loc['a.png', 'status'] == 'matched' and a.loc['a.png', 'success']
    assert a.loc['a.png', 'corner_err_norm'] < 0.01
    assert a.loc['b.png', 'status'] != 'matched' and a.loc['b.png', 'corner_err'] == float('inf')
    assert a.loc['missing.png', 'status'] == 'failed_error'
    assert rows['success'].mean() == pytest.approx(1 / 3)      # failures count in the denominator
    assert list(fps['image']) == ['b.png'] and list(fps['ref_id']) == [refs[2]['ref_id']]
