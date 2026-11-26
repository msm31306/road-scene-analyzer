"""Pipeline tests with injected stub modules, so they run before rsa.lanes / rsa.data / rsa.signs exist.

The stubs are installed in sys.modules; rsa.pipeline imports rsa.<name> lazily, so it picks them up.
"""
import json
import os
import sys
import types

import cv2
import numpy as np
import pandas as pd
import pytest

from rsa import pipeline as P

CAM = {'src': [[431, 420], [849, 420], [1280, 710], [0, 710]],
       'dst': [[0, 0], [640, 0], [640, 720], [0, 720]], 'topview_wh': [640, 720]}
CFG = {'eval_rows': [430, 470, 510, 550, 590, 630, 670, 710],
       'lane': {'patch_filter': False},
       'object': {'classes': ['background', 'car', 'bus', 'motorcycle'], 'crop': 64, 'pad': 0.10},
       'sign': {'model': 'homography'}}
W, H = 1280, 720


def _fake_lanes(fail=False):
    """Stub rsa.lanes with the contract signatures and a fixed straight-lane result."""
    m = types.ModuleType('rsa.lanes')

    def road_homography(cam):
        Hm = cv2.getPerspectiveTransform(np.float32(cam['src']), np.float32(cam['dst']))
        return Hm.astype(np.float64), np.linalg.inv(Hm).astype(np.float64)

    def run_lanes(img, cam, cfg, score_patches=None):
        if fail:
            raise RuntimeError('lane boom')
        tw, th = cam['topview_wh']
        top_mask = np.zeros((th, tw), np.uint8)
        top_mask[:, 150:160] = 255
        n = len(cfg['eval_rows'])
        return {'mask': np.zeros(img.shape[:2], np.uint8), 'top_img': np.full((th, tw, 3), 90, np.uint8),
                'top_mask': top_mask, 'top_mask_filtered': top_mask, 'lanes': {'left': (0.0, 155.0), 'right': None},
                'status': 'insufficient_evidence', 'x_at_rows': {'left': np.linspace(400, 100, n),
                                                                 'right': np.full(n, np.nan)},
                'info': {'peaks': np.array([155]), 'inliers_left': np.int64(700)}, 'timings_ms': {'fit': 1.5}}

    def lane_polyline_image(lane, H_inv, topview_wh, n=50):
        ys = np.linspace(0, topview_wh[1] - 1, n)
        pts = np.stack([lane[0] * ys + lane[1], ys], 1).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)

    m.road_homography, m.run_lanes, m.lane_polyline_image = road_homography, run_lanes, lane_polyline_image
    return m


def _fake_data():
    m = types.ModuleType('rsa.data')

    def letterbox_crop(image, x, y, w, h, size=64, pad=0.10):
        c = image[int(y):int(y + h), int(x):int(x + w)]
        return cv2.resize(c, (size, size))

    m.letterbox_crop = letterbox_crop
    return m


def _fake_signs():
    m = types.ModuleType('rsa.signs')

    def match(image, refs, cfg, model='homography'):
        return [{'ref_id': 'stop', 'H_ref_to_img': np.eye(3), 'n_matches': np.int64(40),
                 'inliers': np.ones(25, np.uint8), 'status': 'matched',
                 'corners_img': np.array([[1000, 100], [1270, 100], [1270, 300], [1000, 300]], float)}]

    m.match = match
    return m


@pytest.fixture
def stubs(monkeypatch):
    monkeypatch.setitem(sys.modules, 'rsa.lanes', _fake_lanes())
    monkeypatch.setitem(sys.modules, 'rsa.data', _fake_data())
    monkeypatch.setitem(sys.modules, 'rsa.signs', _fake_signs())


IMG_ID = 'clips/0313-1/6040/20.jpg'
BOXES = pd.DataFrame({'image_id': [IMG_ID] * 4,
                      'x': [360, 1200, 5000, 100], 'y': [310, 650, 5000, 100],
                      'width': [140, 200, 10, 0], 'height': [110, 150, 10, 50],
                      'label': ['car', 'bus', 'car', 'car']})  # ground truth column must not leak out


def _image():
    return np.full((H, W, 3), 60, np.uint8)


def _classifier(crops):
    return np.full(len(crops), 2), np.full(len(crops), 0.9)


def test_export_writes_all_outputs_and_csv_contract(stubs, tmp_path):
    img = _image()
    fr = P.run(img, IMG_ID, BOXES, CAM, CFG, classify_crops=_classifier, refs=[{'ref_id': 'stop'}])
    paths = P.export(fr, img, str(tmp_path))
    for k in ('overlay', 'topview', 'geometry', 'predictions'):
        assert os.path.exists(paths[k]), k
    assert '/' not in os.path.basename(paths['overlay']) and 'clips_0313-1_6040_20' in paths['overlay']
    assert cv2.imread(paths['overlay']).shape == (H, W, 3)
    csv = pd.read_csv(paths['predictions'])
    assert list(csv.columns) == P.CSV_COLS  # no ground truth column
    # input box columns and order preserved
    assert csv[['x', 'y', 'width', 'height']].values.tolist() == BOXES[['x', 'y', 'width', 'height']].values.tolist()
    assert csv['status'].tolist() == ['processed', 'processed', 'failed', 'failed']
    assert csv['predicted_class'].iloc[0] == 'bus'
    assert csv['predicted_class'].iloc[2:].isna().all()  # empty string reads back as NaN
    # header written once on append
    P.export(fr, img, str(tmp_path))
    assert len(pd.read_csv(paths['predictions'])) == 8


def test_geometry_json_strict_with_directions(stubs, tmp_path):
    img = _image()
    fr = P.run(img, IMG_ID, BOXES, CAM, CFG, classify_crops=_classifier, refs=[{'ref_id': 'stop'}])
    paths = P.export(fr, img, str(tmp_path))
    txt = open(paths['geometry']).read()
    assert 'NaN' not in txt and 'Infinity' not in txt
    g = json.loads(txt)
    assert g['H_road']['direction'] == 'image_px -> topview_px'
    assert g['signs'][0]['direction'] == 'reference_px -> image_px'
    assert g['signs'][0]['inliers'] == 25
    assert g['lanes']['model'] == 'x = a*y + b in topview px'
    assert g['lanes']['params']['right'] is None and g['lanes']['status'] == 'insufficient_evidence'
    assert len(g['H_road']['matrix']) == 3 and g['camera']['topview_wh'] == [640, 720]
    assert g['image_resolution_wh'] == [W, H]
    # geometry_record must contain only plain Python types (dump without default= would fail otherwise)
    json.dumps(P.geometry_record(fr), allow_nan=False)


def test_no_classifier_gives_not_classified(stubs):
    fr = P.run(_image(), IMG_ID, BOXES, CAM, CFG)
    assert fr.boxes['status'].tolist() == ['not_classified', 'not_classified', 'failed', 'failed']


def test_classifier_exception_does_not_kill_lane_path(stubs):
    def broken(crops):
        raise RuntimeError('classifier boom')
    fr = P.run(_image(), IMG_ID, BOXES, CAM, CFG, classify_crops=broken)
    assert fr.lane_status == 'insufficient_evidence' and fr.lanes['left'] == (0.0, 155.0)
    assert (fr.boxes['status'] == 'failed').all() and len(fr.boxes) == len(BOXES)
    assert 'classifier boom' in fr.info['errors']['objects']
    assert 'lanes' in fr.timings_ms and 'objects' in fr.timings_ms


def test_lane_exception_keeps_objects(monkeypatch, stubs, tmp_path):
    monkeypatch.setitem(sys.modules, 'rsa.lanes', _fake_lanes(fail=True))
    img = _image()
    fr = P.run(img, IMG_ID, BOXES, CAM, CFG, classify_crops=_classifier)
    assert fr.lane_status == 'failed' and 'lane boom' in fr.info['errors']['lanes']
    assert fr.boxes['status'].iloc[0] == 'processed'
    paths = P.export(fr, img, str(tmp_path))  # export still works with no lane result
    json.loads(open(paths['geometry']).read())


def test_patch_filter_without_scorer_is_config_error(stubs):
    cfg = {**CFG, 'lane': {'patch_filter': True}}
    with pytest.raises(P.ConfigError):
        P.run(_image(), IMG_ID, BOXES, CAM, cfg)
    P.run(_image(), IMG_ID, BOXES, CAM, cfg, score_patches=P.dummy_patch_scorer)


@pytest.mark.parametrize('box', [(0, 0, 50, 50), (1270, 0, 10, 10), (1200, 700, 80, 20),
                                 (0, 715, 1280, 5), (600, 300, 100, 100)])
def test_label_rect_inside_image(box):
    for tw, th in [(60, 18), (200, 30)]:
        lx, ly = P.label_rect(box, (tw, th), (W, H))
        assert 0 <= lx and lx + tw <= W and 0 <= ly and ly + th <= H


def test_label_beside_box():
    lx, ly = P.label_rect((100, 100, 50, 50), (60, 18), (W, H))
    assert lx >= 150 and ly == 100  # right of the box, top-aligned


def test_safe_name():
    assert P.safe_name('clips/0313-1/6040/20.jpg') == 'clips_0313-1_6040_20'
    assert P.safe_name('road_01') == 'road_01'


def test_predict_images_keeps_boxes_of_missing_images(stubs, tmp_path):
    img_path = tmp_path / 'road_01.jpg'
    cv2.imwrite(str(img_path), _image())
    boxes = pd.DataFrame({'image_id': ['road_01', 'road_02'], 'x': [360, 10], 'y': [310, 10],
                          'width': [140, 20], 'height': [110, 20]})
    out = tmp_path / 'out'
    P.predict_images([str(img_path)], boxes, CAM, CFG, str(out), classify_crops=P.dummy_crop_classifier)
    csv = pd.read_csv(out / 'predictions.csv')
    assert csv['image_id'].tolist() == ['road_01', 'road_02']
    assert csv['predicted_class'].iloc[0] == 'car' and csv['status'].tolist() == ['processed', 'failed']


def test_real_modules_if_present(tmp_path):
    """Smoke test against the real lane module once it exists (skipped until then)."""
    lanes = pytest.importorskip('rsa.lanes')
    pytest.importorskip('rsa.data')
    if not hasattr(lanes, 'run_lanes'):
        pytest.skip('rsa.lanes incomplete')
    cfg = P.load_config(os.path.join(os.path.dirname(__file__), '..', 'configs', 'E1.yaml'))
    img = _image()
    fr = P.run(img, 'road_01', BOXES, CAM, cfg, classify_crops=P.dummy_crop_classifier)
    P.export(fr, img, str(tmp_path))


def _keys(d, prefix=''):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + '.')
    return out


@pytest.mark.parametrize('name', ['E2', 'E3', 'E4', 'demo'])
def test_configs_are_complete_copies_of_e1(name):
    """Each config is one complete file: every E1 key (outside train) must exist, so configs
    do not drift when E1 gains a key (e.g. a new lane.fit threshold)."""
    root = os.path.join(os.path.dirname(__file__), '..', 'configs')
    e1 = P.load_config(os.path.join(root, 'E1.yaml'))
    c = P.load_config(os.path.join(root, f'{name}.yaml'))
    missing = {k for k in _keys(e1) if not k.startswith('train')} - _keys(c)
    assert not missing, f'{name}.yaml lacks {sorted(missing)}'
    assert c['name'] == name
    if name != 'demo':
        assert len(c['arms']) == 2


def test_e1_unreadable_image_counts_invalid_in_both_arms(tmp_path):
    """run_e1's lane_pass: gt exists from labels, the image cannot be read -> invalid in both arms,
    never dropped from the gt-driven table. An exception inside one arm is invalid in that arm only."""
    evaluate = pytest.importorskip('rsa.evaluate')
    import main
    good = tmp_path / 'good.jpg'
    cv2.imwrite(str(good), np.zeros((8, 8, 3), np.uint8))
    df = pd.DataFrame({'image_id': ['good', 'missing', 'boom'],
                       'path': [str(good), str(tmp_path / 'missing.jpg'), str(good)]})
    rows = len(CFG['eval_rows'])
    gt = {'left': np.full(rows, 300.0), 'right': np.full(rows, 900.0)}
    gts = {i: gt for i in df['image_id']}
    seen = []

    def prepare(row, img):
        seen.append(row.image_id)
        return row.image_id

    def arm_ok(state):
        return {'x_at_rows': {'left': np.full(rows, 302.0), 'right': np.full(rows, 899.0)}}

    def arm_fragile(state):
        if state == 'boom':
            raise RuntimeError('arm boom')
        return arm_ok(state)

    preds, _, _ = main.lane_pass(df, prepare, [('classical', arm_ok), ('cnn', arm_fragile)])
    assert 'missing' not in seen
    for arm, expect in (('classical', [True, False, True]), ('cnn', [True, False, False])):
        t = evaluate.lane_eval_table(preds[arm], gts).set_index('image_id').loc[['good', 'missing', 'boom']]
        assert t['has_gt'].all() and t['valid'].tolist() == expect, arm
        assert evaluate.lane_summary(evaluate.lane_eval_table(preds[arm], gts))['n_with_gt'] == 3


def test_pick_best_guards_valid_fraction():
    import main
    rows = [{'setting': 'a', 'valid_fraction': 0.90, 'mae_valid': 5.0},
            {'setting': 'strict', 'valid_fraction': 0.60, 'mae_valid': 2.0},  # better mae, gives up on images
            {'setting': 'b', 'valid_fraction': 0.89, 'mae_valid': 4.0}]
    assert main.pick_best(rows, 0.02)['setting'] == 'b'


def test_check_tuned_refuses_without_tuned_yaml(tmp_path):
    import main
    cfg = {'name': 'E1', 'paths': {'runs': str(tmp_path)}, 'lane': {'fit': {'min_inliers': 50}}}
    with pytest.raises(SystemExit):
        main.check_tuned(cfg, allow_untuned=False)
    assert main.check_tuned(cfg, allow_untuned=True).startswith('UNTUNED')
    os.makedirs(tmp_path / 'E1')
    (tmp_path / 'E1' / 'tuned.yaml').write_text('values: {lane.fit.min_inliers: 50}\n')
    assert main.check_tuned(cfg, allow_untuned=False) == 'tuned'
