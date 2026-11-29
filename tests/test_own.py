"""E11 own-camera lane test: extraction and selection rules, camera from clicks, label record logic, label
schema, the pending path, config parity, and one synthetic end-to-end run (video -> frames -> selection ->
cameras -> simulated clicks -> run_e11).

Every label in this file is a TEST FIXTURE: synthetic, written to tmp_path or read from tests/fixtures/,
never to annotations/."""
import importlib.util
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from rsa import lanes, own

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, 'tests', 'fixtures', 'own_lanes', 'FIXTURE_synthetic.json')
ROWS = [430, 470, 510, 550, 590, 630, 670, 710]


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'tools', f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope='module')
def ll():
    return _tool('label_lanes')


@pytest.fixture(scope='module')
def od():
    return _tool('own_data')


def _cfg():
    with open(os.path.join(ROOT, 'configs', 'E11.yaml')) as f:
        return yaml.safe_load(f)


def _keys(d, prefix=''):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + '.')
    return out


# ---------------------------------------------------------------- config

def test_e11_config_is_complete_copy_of_e1b():
    with open(os.path.join(ROOT, 'configs', 'E1b.yaml')) as f:
        e1b = yaml.safe_load(f)
    e11 = _cfg()
    missing = _keys(e1b) - _keys(e11)
    assert not missing, f'E11.yaml lacks {sorted(missing)}'
    assert e11['name'] == 'E11'
    for k in ('lane', 'eval_rows', 'camera', 'bootstrap'):
        assert e11[k] == e1b[k], k                       # nothing tuned on own data
    assert {a['name'] for a in e11['arms']} == {'classical', 'cnn', 'cnn_temporal', 'classical_temporal'}
    assert tuple(e11['own']['tags']) == own.TAGS
    assert e11['own']['select']['min_total'] >= 30


# ---------------------------------------------------------------- camera

def test_camera_from_lane_clicks_reproduces_tusimple_camera():
    """The TuSimple train median ego points (docs in camera_tusimple.yaml) give camera_tusimple.yaml back."""
    cam = own.camera_from_lane_clicks([(461, 420), (863, 420), (1180, 710), (173.5, 710)], 0.4)
    ref = lanes.load_camera(os.path.join(ROOT, 'configs', 'camera_tusimple.yaml'))
    np.testing.assert_allclose(cam['src'], ref['src'], atol=0.15)
    np.testing.assert_allclose(cam['dst'], ref['dst'])
    # The clicked lines land where the calibrated prior expects them in the top view.
    H, _ = lanes.road_homography(cam)
    pts = cv2.perspectiveTransform(np.array([[[461, 420], [863, 420], [1180, 710], [173.5, 710]]], np.float32), H)[0]
    np.testing.assert_allclose(pts[:, 0], [142.2, 497.8, 497.8, 142.2], atol=0.2)


def test_camera_from_lane_clicks_rejects_bad_clicks():
    with pytest.raises(ValueError):
        own.camera_from_lane_clicks([(863, 420), (461, 420), (173.5, 710), (1180, 710)])   # sides swapped
    with pytest.raises(ValueError):
        own.camera_from_lane_clicks([(461, 700), (863, 700), (1180, 710), (173.5, 710)])   # rows too close
    with pytest.raises(ValueError):
        own.camera_from_lane_clicks([(300, 420), (1000, 420), (900, 710), (400, 710)])     # narrower when near


def test_write_camera_roundtrip(tmp_path):
    cam = own.camera_from_lane_clicks([(461, 420), (863, 420), (1180, 710), (173.5, 710)])
    p = str(tmp_path / 'camera_own_x.yaml')
    own.write_camera(p, cam, 'manual_clicks', {'source_frame': 'v0_000040'})
    back = lanes.load_camera(p)
    assert back['obtained_by'] == 'manual_clicks' and back['source_frame'] == 'v0_000040'
    np.testing.assert_allclose(back['src'], cam['src'], atol=0.06)


# ---------------------------------------------------------------- extraction and selection rules

def test_keep_by_difference_skips_near_duplicates():
    a = np.zeros((36, 64), np.uint8)
    b = np.full((36, 64), 50, np.uint8)
    assert own.keep_by_difference([a, a + 1, b, b, a], 3.0) == [True, False, True, False, True]


def test_candidate_and_context_indices(od):
    assert od.candidate_indices(200, 30.0, 2.0, 2.0) == [60, 120, 180]
    assert od.candidate_indices(100, 20.0, 1.0, 0.95) == [19, 39, 59, 79, 99]
    assert od.context_indices(60, 30.0, 3, 20.0) == [54, 56, 58]        # step round(30 / 20) = 2
    assert od.context_indices(60, 60.0, 3, 20.0) == [51, 54, 57]
    assert od.context_indices(2, 20.0, 5, 20.0) == [0, 1]               # never before the video start


def test_select_frames_rule():
    man = pd.DataFrame({'session': ['a'] * 40 + ['b'] * 10,
                        'frame': [f'v0_{i:06d}' for i in range(40)] + [f'v0_{i:06d}' for i in range(10)],
                        'time_s': list(np.arange(40) * 2.0) + list(np.arange(10) * 2.0)})
    sel = own.select_frames(man, 15, 30)
    per = sel['session'].value_counts().to_dict()
    assert per == {'a': 15, 'b': 10}                       # b has fewer frames than n: all of them
    a = sel[sel['session'] == 'a']['frame'].tolist()
    assert a[0] == 'v0_000000' and a[-1] == 'v0_000039'    # evenly spaced, both ends
    sel3 = own.select_frames(pd.concat([man.assign(session=s) for s in 'xy']), 10, 30)
    assert sel3['session'].value_counts().to_dict() == {'x': 15, 'y': 15}   # ceil(30 / 2) > 10
    pd.testing.assert_frame_equal(sel, own.select_frames(man.sample(frac=1, random_state=0), 15, 30))


def test_check_session():
    assert own.check_session('drive_1-cairo') == 'drive_1-cairo'
    for bad in ('', 'a b', '../x', 'a/b'):
        with pytest.raises(ValueError):
            own.check_session(bad)


# ---------------------------------------------------------------- label record logic

def test_record_click_order_skip_undo_tag(ll):
    rec = own.new_frame_record(8)
    assert ll.current_slot(rec) == ('left', 7)             # bottom row of the left line first
    for k in range(5):
        ll.click(rec, 300 - 10 * k)
    ll.skip_side(rec)                                       # rows 2..0 of the left line not visible
    assert rec['left'] == [None, None, None, 260.0, 270.0, 280.0, 290.0, 300.0]
    assert ll.current_slot(rec) == ('right', 7)
    ll.click(rec, 5000)                                     # clipped to the image
    assert rec['right'][7] == 1279.0
    ll.undo(rec)
    assert rec['right'][7] is None and ll.current_slot(rec) == ('right', 7)
    for k in range(7):
        ll.click(rec, 1000 - 20 * k)
    ll.skip(rec)
    assert ll.is_complete(rec) and not rec['done']          # complete but no tag yet
    ll.set_tag(rec, 'shadow')
    assert rec['done']
    ll.click(rec, 1)                                        # no slot left: no-op
    assert rec['n_set'] == 16 and rec['right'][0] is None
    ll.undo(rec)
    assert not rec['done'] and ll.current_slot(rec) == ('right', 0)
    with pytest.raises(ValueError):
        ll.set_tag(rec, 'rain')
    gt = own.record_to_gt(dict(rec, done=True), 8)
    assert np.isnan(gt['left'][:3]).all() and gt['left'][7] == 300.0 and np.isnan(gt['right'][0])
    ll.reset(rec)
    assert rec['n_set'] == 0 and rec['left'] == [None] * 8


def test_check_record_and_resume(ll):
    rec = own.new_frame_record(8)
    rec['left'][7], rec['right'][7] = 700.0, 600.0
    assert ll.check_record(rec) == ['row 7: left x 700.0 >= right x 600.0']
    files = {'s': {'frames': {'a': {'done': True}, 'b': {'done': False}}}}
    assert ll.resume_index([('s', 'a'), ('s', 'b'), ('s', 'c')], files) == 1
    assert ll.resume_index([('s', 'a')], files) == 1


def test_label_file_save_load_roundtrip(tmp_path, ll):
    p = str(tmp_path / 'lab' / 's1.json')
    d = ll.load_or_new(p, 's1', ROWS, 'TEST FIXTURE')
    rec = ll.get_record(d, 'v0_000001', 8)
    for _ in range(16):
        ll.click(rec, 640)
    ll.set_tag(rec, 'easy')
    ll.save_file(d, p)
    back = ll.load_or_new(p, 's1', ROWS, '')
    assert back['frames']['v0_000001']['done'] and back['annotator'] == 'TEST FIXTURE'
    with pytest.raises(ValueError):
        own.load_label_file(p, ROWS[:-1])                   # eval rows must match the config


def test_fixture_label_file_loads_like_tusimple_gt():
    """Static fixture in the committed schema: done frames only, null -> nan, tags, selection filter."""
    d = os.path.dirname(FIXTURE)
    lab = own.load_labels(d, ROWS)
    assert set(lab['gts']) == {'FIXTURE_synthetic/v0_000019', 'FIXTURE_synthetic/v0_000039'}
    g = lab['gts']['FIXTURE_synthetic/v0_000019']
    assert g['left'].shape == (8,) and np.isnan(g['right'][0]) and g['left'][7] == 330.0
    assert lab['tags']['FIXTURE_synthetic/v0_000039'] == 'night'
    assert lab['counts']['not_done'] == 1
    sel = {'frames': [{'session': 'FIXTURE_synthetic', 'frame': 'v0_000039'}]}
    lab2 = own.load_labels(d, ROWS, sel)
    assert list(lab2['gts']) == ['FIXTURE_synthetic/v0_000039'] and lab2['counts']['done_not_selected'] == 1
    from rsa import evaluate
    t = evaluate.lane_eval_table({'FIXTURE_synthetic/v0_000019': {'left': g['left'] + 2, 'right': g['right'] - 2}},
                                 lab['gts'], lab['tags'])
    assert t.set_index('image_id').loc['FIXTURE_synthetic/v0_000019', 'mae'] == pytest.approx(2.0)


# ---------------------------------------------------------------- pending

def test_run_e11_pending_without_labels(tmp_path, capsys):
    cfg = _cfg()
    cfg['own'].update(selection=str(tmp_path / 'none.json'), labels_dir=str(tmp_path / 'labels'))
    cfg['paths']['runs'] = str(tmp_path / 'runs')
    m = own.run_e11(cfg)
    assert m['status'] == own.PENDING == 'pending: no labels yet'
    assert 'pending: no labels yet' in capsys.readouterr().out
    assert not os.path.exists(tmp_path / 'runs')           # nothing written
    own.save_json({'frames': [{'session': 's', 'frame': 'f'}]}, cfg['own']['selection'])
    assert own.run_e11(cfg)['status'] == own.PENDING      # selection but no done labels


# ---------------------------------------------------------------- synthetic end to end

def _write_video(path, frames, fps=20.0):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 720))
    assert vw.isOpened()
    for f in frames:
        vw.write(f)
    vw.release()


def test_e11_end_to_end_synthetic_video(tmp_path, od, ll):
    """Fake TuSimple clips (20 frames each) -> one mp4 per session -> extract frame 20 of every clip
    (every 1 s from 0.95 s at 20 fps) -> select all -> 19 context frames per selected frame -> session A
    camera from simulated clicks on its lane lines, session B auto vanishing point -> simulated clicks from
    the fake ground truth (TEST FIXTURE labels in tmp_path) -> run_e11 with an all-pass scorer."""
    from tests import fake_data
    from rsa import data
    fk = fake_data.make_fake_tusimple(str(tmp_path / 'tus'), n_clips=0, frames_per_clip=20, n_test_clips=8, seed=3)
    df = data.read_tusimple(fk['root'], fk['test_labels']).sort_values('image_id').reset_index(drop=True)
    cfg = _cfg()
    oc = cfg['own']
    oc.update(root=str(tmp_path / 'own'), manifest=str(tmp_path / 'own' / 'manifest.csv'),
              selection=str(tmp_path / 'labels' / 'selection.json'), labels_dir=str(tmp_path / 'labels'),
              camera_pattern=str(tmp_path / 'cams' / 'camera_own_{session}.yaml'), tuned_from=None)
    oc['extract'].update(every_s=1.0, start_s=0.95, dup_thresh=1.0)
    oc['select'].update(per_session=4, min_total=8)
    oc['context'].update(n_frames=19, fps=20, min_frames=10)
    cfg['paths']['runs'] = str(tmp_path / 'runs')
    cfg['bootstrap']['n_resamples'] = 2000
    cfg_path = str(tmp_path / 'E11.yaml')
    with open(cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f)

    sessions = {'synA': df.iloc[:4], 'synB': df.iloc[4:]}
    clip_of = {}
    for s, d in sessions.items():
        frames = []
        for r in d.itertuples():
            frames += [cv2.imread(p) for p in data.clip_frame_paths(r.path)]
        _write_video(str(tmp_path / f'{s}.mp4'), frames)
        od.main(['--config', cfg_path, 'extract', str(tmp_path / f'{s}.mp4'), '--session', s])
        for k, r in enumerate(d.itertuples()):
            clip_of[(s, f'v0_{20 * k + 19:06d}')] = r
    man = od.read_manifest(oc['manifest'])
    assert len(man) == 8 and set(man['frame']) == {fr for _, fr in clip_of}
    img = cv2.imread(man['path'].iloc[0])
    assert img.shape == (720, 1280, 3)

    od.main(['--config', cfg_path, 'select'])
    sel = own.read_selection(oc['selection'])
    assert len(sel['frames']) == 8 and 'linspace' in sel['rule']
    assert len(own.context_paths(oc['root'], 'synA', 'v0_000019')) == 19
    with pytest.raises(SystemExit):
        od.main(['--config', cfg_path, 'select'])            # made once

    # Session A: manual camera, the 4 clicks simulated on the lane lines of the middle frame.
    mid = od.middle_frame([r['frame'] for r in sel['frames'] if r['session'] == 'synA'])
    r = clip_of[('synA', mid)]
    gt20 = data.ego_ground_truth(r.lanes, r.h_samples, 1280, [450, 710])
    clicks = str(tmp_path / 'clicks.yaml')
    with open(clicks, 'w') as f:
        yaml.safe_dump({'src': [[float(gt20['left'][0]), 450], [float(gt20['right'][0]), 450],
                                [float(gt20['right'][1]), 710], [float(gt20['left'][1]), 710]]}, f)
    od.main(['--config', cfg_path, 'camera', '--session', 'synA', '--method', 'manual', '--from-clicks', clicks])
    od.main(['--config', cfg_path, 'camera', '--session', 'synB', '--method', 'auto'])
    camA = lanes.load_camera(own.camera_path(oc, 'synA'))
    camB = lanes.load_camera(own.camera_path(oc, 'synB'))
    assert camA['obtained_by'] == 'manual_clicks' and camB['obtained_by'] in ('auto_vp', 'tusimple_copy')

    # Labels: simulated clicks with the tool's own record functions (TEST FIXTURE, tmp_path only).
    for s in sessions:
        d = ll.load_or_new(own.label_path(oc['labels_dir'], s), s, ROWS, 'TEST FIXTURE (synthetic)')
        for k, it in enumerate([x for x in sel['frames'] if x['session'] == s]):
            r = clip_of[(s, it['frame'])]
            gt = data.ego_ground_truth(r.lanes, r.h_samples, 1280, ROWS)
            rec = ll.get_record(d, it['frame'], 8)
            for side, row in ll.slot_order(8):
                x = gt[side][row]
                ll.click(rec, x) if np.isfinite(x) else ll.skip(rec)
            ll.set_tag(rec, own.TAGS[k % 3])
            assert rec['done']
        ll.save_file(d, own.label_path(oc['labels_dir'], s))

    m = own.run_e11(cfg, scorer=lambda x: np.ones(len(x), np.float32))
    assert m['status'] == 'ok' and m['n_labeled'] == 8 and m['n_with_context'] == 8
    assert 'ONLY 8' in m['brief_min_labeled']                # fewer than the brief's 30 is flagged
    s = m['summary']
    for n in ('classical@own', 'cnn@own', 'cnn_temporal@own', 'classical_temporal@own', 'cnn@tusimple'):
        assert s[n]['n_with_gt'] == 8, n
    # All-pass scorer: the CNN filter is an identity, so cnn equals classical exactly.
    assert s['cnn@own']['mae_valid'] == s['classical@own']['mae_valid']
    own_a = [x for x in m['per_session'] if x['group'] == 'synA' and x['arm'] == 'cnn@own'][0]
    assert own_a['valid_fraction'] >= 0.75 and own_a['mae_valid'] < 3.0
    assert s['cnn@own']['mae_valid'] < s['cnn@tusimple']['mae_valid']   # synthetic VP != TuSimple camera VP
    assert {x['group'] for x in m['per_session']} == {'synA', 'synB'}
    assert {x['group'] for x in m['per_tag']} == {'easy', 'shadow', 'night'}
    assert 'cnn@own - cnn@tusimple' in m['paired']
    assert any(c['obtained_by'] == 'manual_clicks' for c in m['cameras'])
    out = tmp_path / 'runs' / 'E11'
    assert (out / 'metrics.md').exists() and (out / 'per_image.csv').exists()
    assert m['examples'] and all((out / 'examples' / e['file']).exists() for e in m['examples'])
    json.loads((out / 'metrics.json').read_text())


def test_label_tool_drawing_smoke(ll):
    """The interactive loop only draws and dispatches keys; the drawing itself runs headless."""
    img = np.zeros((720, 1280, 3), np.uint8)
    rec = own.new_frame_record(8)
    ll.click(rec, 300)
    ll.skip(rec)
    out = ll.draw(img, rec, ROWS, (640.0, 600.0), ['top line', 'bottom line'])
    assert out.shape == img.shape and out.any() and not img.any()
