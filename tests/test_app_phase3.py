"""Phase 3 GUI wiring (app.py): distances in the image tab, Grad-CAM explain, the video tab, and the
backward-compatible rsa.video options it uses (fit, rotate, fourcc fallback, frame hook)."""
import os
import warnings

import cv2
import numpy as np
import pandas as pd
import pytest

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
import app  # noqa: E402
from rsa import video  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALS = [app.DEFAULT_PARAMS[k] for k in app.gh.PARAM_KEYS]
DUMMY = ['configs/demo.yaml', 'runs/__missing__/lane.pt', 'runs/__missing__/obj.pt', 'annotations/ref_signs/demo', 'cpu']
LANE_W = os.path.join(ROOT, app.BASE_CFG['paths']['lane_weights'])
OBJ_W = os.path.join(ROOT, app.BASE_CFG['paths']['object_weights'])
REAL = ['configs/demo.yaml', LANE_W, OBJ_W, 'annotations/ref_signs', 'cpu']
need_weights = pytest.mark.skipif(not (os.path.exists(LANE_W) and os.path.exists(OBJ_W)), reason='trained weights missing')


def test_calibration_rule():
    p = dict(app.DEFAULT_PARAMS)
    assert app.camera_is_calibrated((1280, 720), p, 'slider')
    rounded = {k: round(v, 1) for k, v in p.items()}               # what the sliders hold
    assert app.camera_is_calibrated((1280, 720), rounded, 'slider')
    assert not app.camera_is_calibrated((1600, 1200), p, 'slider')  # resized photo
    assert not app.camera_is_calibrated(None, p, 'slider')          # unknown size
    assert not app.camera_is_calibrated((1280, 720), p, 'auto')     # auto vanishing point camera
    moved = dict(p, vp_y=p['vp_y'] + 20)
    assert not app.camera_is_calibrated((1280, 720), moved, 'slider')


def test_demo_config_has_phase3_blocks():
    import yaml
    with open(os.path.join(ROOT, 'configs', 'demo.yaml')) as f:
        demo = yaml.safe_load(f)
    with open(os.path.join(ROOT, 'configs', 'E8.yaml')) as f:
        e8 = yaml.safe_load(f)
    assert demo['distance'] == e8['distance']
    assert demo['ldw'] == e8['ldw']
    assert {k: v for k, v in demo['video'].items() if k != 'fourcc'} == \
        {k: v for k, v in e8['video'].items() if k != 'fourcc'}


def test_analyze_ui_uncalibrated_photo_says_na(tmp_path):
    img = np.full((1200, 1600, 3), 120, np.uint8)
    p = str(tmp_path / 'photo.jpg')
    cv2.imwrite(p, img)
    norm, _, wh = app.load_image_wh(p, 'crop')
    assert wh == (1600, 1200)
    out = app.analyze_ui(norm, wh, app.boxes_frame([(100, 400, 80, 60)]), True, True, False, True, False, *DUMMY,
                         'manual', True, 0.4, 0.9, 16, *VALS)
    assert len(out) == 18
    bt = out[3]
    assert list(bt.columns) == app.TABLE_COLS
    assert bt['distance'].iloc[0] == app.NO_CALIB
    assert 'uncalibrated camera' in out[2]
    assert len(app.analyze(norm, app.boxes_frame([]), True, True, False, True, False, *DUMMY, 'manual', True,
                           0.4, 0.9, 16, *VALS)) == 14   # the old 14-output API is unchanged


def test_distance_text_and_label():
    assert app.distance_text({'distance_m': 23.4, 'method': 'ground_plane', 'flags': []}) == '23 m (ground plane)'
    assert app.distance_text({'distance_m': 41.0, 'method': 'size_prior', 'flags': []}) == '~41 m* (size prior)'
    assert app.distance_text({'distance_m': np.nan, 'method': 'none', 'flags': ['camera_mismatch']}) == \
        'n/a (camera mismatch)'
    img = np.zeros((720, 1280, 3), np.uint8)
    app.draw_distance_label(img, (100, 700, 50, 19), '12 m')   # box at the bottom: label goes inside the image
    assert img.any()


@need_weights
def test_sample_image_metres_and_gradcam_match_table():
    img, _, wh = app.load_image_wh(os.path.join(ROOT, 'samples', 'road_01.jpg'), 'crop')
    assert wh == (1280, 720)
    boxes = app.SAMPLE_BOXES[app.SAMPLE_BOXES['image_id'] == 'road_01'][app.BOX_HEADERS]
    df = app.boxes_frame([tuple(r) for r in boxes.itertuples(index=False)])
    out = app.analyze_ui(img, wh, df, True, True, False, True, False, *REAL, 'manual', True, 0.4, 0.9, 16, *VALS)
    bt, ex = out[3], out[17]
    veh = bt[(bt['status'] == 'processed') & (bt['predicted_class'] != 'background')]
    assert len(veh) and veh['distance'].str.contains(' m').all()
    assert out[15] is not None and out[15].ndim == 3 and 'p = ' in out[16]
    for i in ex['rows']:                                   # every explainable row: same class and probability
        _, cap = app.explain_row(img, ex, i, OBJ_W)
        assert f"{bt['predicted_class'].iloc[i]}, p = {bt['score'].iloc[i]:.3f}" in cap
    evt = gr.SelectData(None, {'index': [0, 2], 'value': None, 'selected': True})
    upd, im, cap = app.on_box_select(img, ex, OBJ_W, evt)
    assert upd['value'] == 0 and im.ndim == 3 and 'Box 1' in cap


def test_video_options_are_backward_compatible(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (1920, 1080, 3), dtype=np.uint8)
    assert np.array_equal(video.to_pipeline_frame(img), app.gh.normalize_image(img, (1280, 720), mode='crop'))
    padded = video.prepare_frame(img, fit='pad')
    assert padded.shape == (720, 1280, 3) and padded[:, :100].max() == 0      # letterbox bars
    rot = video.prepare_frame(img, fit='crop', rotate=90)                      # portrait turned landscape
    assert rot.shape == (720, 1280, 3)
    assert video.rotate_frame(img, 0) is img
    w, fc = video.open_writer(str(tmp_path / 'x.mp4'), 20, 'zzzz', 'mp4v')    # unknown codec -> fallback
    w.release()
    assert fc == 'mp4v'
    with pytest.raises(RuntimeError):
        video.open_writer(str(tmp_path / 'y.mp4'), 20, 'zzzz')


def test_video_hook_draws_distances_and_episodes():
    cfg = app.video_cfg('configs/demo.yaml')
    stats = {}
    hook = app.make_video_hook(cfg, None, 10, False, True, stats)
    img = np.full((720, 1280, 3), 100, np.uint8)
    rows = [{'track_id': 1, 'x': 600, 'y': 400, 'width': 120, 'height': 90, 'label': 1, 'prob': 0.9, 'observed': True}]
    out = hook(img, img.copy(), 1, rows)
    assert not np.array_equal(out, img) and len(stats['dist_ms']) == 1
    assert app._episodes([0, 1, 1, 0, -1, 0, 0, 1]) == 3 and app._episodes([]) == 0


@need_weights
def test_on_video_portrait_clip(tmp_path):
    src = str(tmp_path / 'portrait.mp4')
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*'mp4v'), 20, (360, 640))
    for k in range(6):
        f = np.full((640, 360, 3), 110, np.uint8)
        f[:300] = (200, 170, 140)
        cv2.line(f, (40, 639), (180, 300), (255, 255, 255), 6)
        cv2.line(f, (320, 639), (180, 300), (255, 255, 255), 6)
        w.write(f)
    w.release()
    out = app.on_video(src, 5, 6, 'sliding', 0, 'auto', False, 10, True, 'configs/demo.yaml', LANE_W, OBJ_W,
                       'annotations/ref_signs', progress=lambda *a, **k: None)
    path, files, status, _ = out
    assert path and os.path.exists(path), status
    assert 'letterboxed' in status and 'Processed 6 frames' in status and app.NO_CALIB in status
    assert all(os.path.exists(f) for f in files)
    assert len(pd.read_csv(files[1])) == 6
    cap = cv2.VideoCapture(path)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 6 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280


@need_weights
def test_gradcam_uses_exact_box_not_rounded_table(monkeypatch):
    """Detector boxes are fractional; the table rounds to 0.1 px, which changes small crops. Grad-CAM must use
    the exact box, so its probability equals the table score (bug seen in the GUI: 0.971 vs 0.984)."""
    img, _, wh = app.load_image_wh(os.path.join(ROOT, 'samples', 'road_01.jpg'), 'crop')
    fake = pd.DataFrame({'x': [495.17208862, 860.88970947], 'y': [238.32131958, 234.80464172],
                         'width': [31.81588745, 186.58282471], 'height': [24.22955322, 139.03562927],
                         'proposal_label': ['car', 'car'], 'proposal_score': [0.9, 0.9]})
    monkeypatch.setattr(app.props_mod, 'detector_proposals', lambda *a, **k: fake.copy())
    app._PROP_CACHE.clear()
    out = app.analyze_ui(img, wh, app.boxes_frame([]), True, True, False, True, False, *REAL, 'detector', True,
                         0.4, 0.9, 16, *VALS)
    bt, ex = out[3], out[17]
    app._PROP_CACHE.clear()
    for i in ex['rows']:
        _, cap = app.explain_row(img, ex, i, OBJ_W)
        assert f"p = {bt['score'].iloc[i]:.3f}" in cap


def test_clean_proposals_drops_hood_and_part_duplicates():
    import pandas as pd
    from rsa import proposals
    df = pd.DataFrame({'x': [100, 120, 0, 600], 'y': [300, 320, 600, 300], 'width': [200, 50, 1280, 80],
                       'height': [150, 40, 120, 60], 'proposal_label': ['car'] * 4,
                       'proposal_score': [0.9, 0.8, 0.95, 0.7]})
    out = proposals.clean_proposals(df, (1280, 720))
    assert sorted(out['x'].tolist()) == [100, 600]   # hood (x=0, full width at the bottom) and inner box gone


def test_horizon_mismatch_flags_other_camera_only():
    import cv2
    import app
    from rsa import gui_helpers as gh
    img = cv2.imread('samples/road_01.jpg')
    off, vy = app.horizon_mismatch([gh.normalize_image(img, gh.PIPELINE_WH, mode='crop')])
    assert not off
    shifted = np.zeros_like(img)
    shifted[:-200] = img[200:]                       # same road, horizon moved up by 200 px
    off2, vy2 = app.horizon_mismatch([shifted])
    assert off2                                       # moved horizon, or no VP found: no metres


def test_sample_video_labels():
    assert app.video_example_label('samples/video_lane_change.mp4') == 'Lane changes'
    assert app.video_example_label('x/video_new_one.mp4') == 'video new one'
    assert all(p.endswith('.mp4') and os.path.basename(p).startswith('video_') for p in app.sample_videos())


@need_weights
def test_gap_column_only_when_ticked():
    img, _, wh = app.load_image_wh(os.path.join(ROOT, 'samples', 'road_01.jpg'), 'crop')
    boxes = app.SAMPLE_BOXES[app.SAMPLE_BOXES['image_id'] == 'road_01'][app.BOX_HEADERS]
    df = app.boxes_frame([tuple(r) for r in boxes.itertuples(index=False)])
    args = (img, wh, df, True, True, False, True, False, *REAL, 'manual', True, 0.4, 0.9, 16, *VALS)
    off = app.analyze_ui_g(False, *args)
    on = app.analyze_ui_g(True, *args)
    assert list(off[3].columns) == app.TABLE_COLS and app.GAP_COL not in off[3].columns
    cols = list(on[3].columns)
    assert cols[cols.index('distance') + 1] == app.GAP_COL
    assert (on[3]['distance'] == off[3]['distance']).all()     # distances unchanged by the toggle
    assert 'Gaps:' in on[2] and 'Gaps:' not in off[2]
