"""Tests for rsa/data.py on the fake datasets from tests/fake_data.py."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from rsa import data as D
from tests.fake_data import fake_cfg, make_fake_bdd, make_fake_tusimple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, 'configs', 'E1.yaml')) as _fh:
    CFG = yaml.safe_load(_fh)


@pytest.fixture(scope='module')
def fake(tmp_path_factory):
    """Fake TuSimple + BDD, prepped once (serial, so the test does not depend on process spawning)."""
    base = tmp_path_factory.mktemp('fake')
    tus = make_fake_tusimple(str(base / 'tus'), n_clips=7, frames_per_clip=2, seed=1, n_test_clips=2)
    bdd = make_fake_bdd(str(base / 'bdd'), n_images=14, seed=1)
    cfg = fake_cfg(str(base / 'tus'), str(base / 'bdd'), str(base / 'out'))
    lane_counts = D.prep_tusimple(cfg, workers=0)
    obj_counts = D.prep_bdd(cfg, workers=0)
    return {'tus': tus, 'bdd': bdd, 'cfg': cfg, 'lane_counts': lane_counts, 'obj_counts': obj_counts}


# ---------------------------------------------------------------- TuSimple reader and geometry

def test_read_tusimple_fake(fake):
    df = D.read_tusimple(fake['tus']['root'], fake['tus']['train_labels'])
    assert sorted(df['image_id']) == sorted(fake['tus']['train_ids'])
    r = df.iloc[0]
    assert r['clip_id'] == os.path.dirname(r['image_id']) and r['clip_id'].startswith('clips/')
    assert os.path.isabs(r['path']) and os.path.exists(r['path'])
    assert all(len(lane) == len(r['h_samples']) for lane in r['lanes'])
    flat = np.concatenate([np.asarray(lane) for lane in r['lanes']])
    assert np.isnan(flat).any() and not (flat == -2).any()      # -2 became nan


def test_read_tusimple_skips_bad_lines_and_missing_files(tmp_path):
    good = {'lanes': [[-2, 100, 110]], 'h_samples': [160, 170, 180], 'raw_file': 'clips/a/b/20.jpg'}
    with open(tmp_path / 'lab.json', 'w') as fh:
        fh.write(json.dumps(good) + '\n{not json\n' +
                 json.dumps({'lanes': [[1, 2]], 'h_samples': [1, 2, 3], 'raw_file': 'x'}) + '\n')
    df = D.read_tusimple(str(tmp_path), ['lab.json', 'missing.json'])
    assert len(df) == 1 and df.attrs['n_bad_lines'] == 2
    assert df.attrs['missing_label_files'] == ['missing.json']
    assert np.isnan(df.iloc[0]['lanes'][0][0]) and df.iloc[0]['lanes'][0][1] == 100.0


def test_rasterize_breaks_at_nan_gap():
    hs = [100, 110, 120, 130, 140, 150]
    lane = [10, 10, 10, np.nan, 90, 90]       # a straight segment 10 -> 90 must not be drawn
    m = D.rasterize_lanes([lane], hs, (200, 200), thickness=3)
    assert set(np.unique(m)) <= {0, 255}
    assert m[105, 10] == 255 and m[145, 90] == 255
    assert m[130:136, 30:70].max() == 0       # nothing across the gap
    assert D.rasterize_lanes([[np.nan] * 6], hs, (200, 200)).max() == 0


def test_ego_lanes_and_ground_truth():
    hs = list(range(400, 720, 10))
    n = len(hs)
    xs = lambda x0, slope: [x0 + slope * (y - 400) for y in hs]
    far_left = xs(300, -1.0)
    left = xs(560, -0.6)
    right = xs(720, 0.6)
    right_short = right[:20] + [np.nan] * (n - 20)        # right lane labeled only down to y=590
    lanes = [far_left, right_short, left, xs(900, 1.0)]   # deliberately unsorted
    assert D.ego_lanes(lanes, hs, 1280) == (2, 1)
    rows = [405, 430, 590, 595, 710]
    gt = D.ego_ground_truth(lanes, hs, 1280, rows)
    np.testing.assert_allclose(gt['left'], [560 - 0.6 * (y - 400) for y in rows])
    assert gt['right'][0] == pytest.approx(723.0) and gt['right'][2] == pytest.approx(834.0)
    assert np.isnan(gt['right'][3]) and np.isnan(gt['right'][4])   # no extrapolation below 590


def test_ground_truth_interpolates_only_between_labeled_neighbours():
    hs = [400, 410, 420, 430]
    lanes = [[300, np.nan, 320, 330], [900, 900, 900, 900]]
    gt = D.ego_ground_truth(lanes, hs, 1280, [405, 420, 425, 399])
    assert np.isnan(gt['left'][0])                     # neighbour 410 unlabeled
    assert gt['left'][1] == 320 and gt['left'][2] == 325
    assert np.isnan(gt['left'][3])                     # above first sample
    gt = D.ego_ground_truth([[np.nan] * 4], hs, 1280, [410])
    assert np.isnan(gt['left']).all() and np.isnan(gt['right']).all()


# ---------------------------------------------------------------- splits

def test_make_splits_no_group_in_two_splits():
    rng = np.random.default_rng(0)
    groups = np.repeat([f'g{i}' for i in range(40)], rng.integers(1, 6, 40))
    df = pd.DataFrame({'image_id': [f'img{i}' for i in range(len(groups))], 'g': groups})
    s = D.make_splits(df, 'g', seed=0)
    g_of = dict(zip(df['image_id'], df['g']))
    sets = {k: set(v) for k, v in s.items()}
    gsets = {k: {g_of[i] for i in v} for k, v in s.items()}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not sets[a] & sets[b] and not gsets[a] & gsets[b]
    assert sum(len(v) for v in s.values()) == len(df)
    assert all(len(v) for v in s.values())
    assert s == D.make_splits(df, 'g', seed=0)          # deterministic


def test_tusimple_blocks_keep_consecutive_clips_together():
    # Two drives: integer clip names (string sort would put '10060' before '6040') and
    # timestamp_suffix names, listed shuffled.
    rng = np.random.default_rng(0)
    rows = [('clips/0313-1', str(6040 + 20 * i)) for i in range(60)]
    rows += [('clips/0531', f'{1492626047222176976 + 1000 * i}_0') for i in range(45)]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    df = pd.DataFrame({'drive_id': [d for d, _ in rows], 'clip_id': [f'{d}/{c}' for d, c in rows]})
    df['image_id'] = df['clip_id'] + '/20.jpg'
    bs = 5
    df['block_id'] = D.tusimple_groups(df, bs)
    s = D.make_splits(df, 'block_id', seed=0, fracs=(0.85, 0.15, 0.0))
    split_of = {i: k for k, v in s.items() for i in v}
    for drive, sub in df.groupby('drive_id'):
        clips = sorted(sub['clip_id'], key=lambda c: D._natural_key(os.path.basename(c)))
        order = [split_of[c + '/20.jpg'] for c in clips]
        blocks = [order[i:i + bs] for i in range(0, len(order), bs)]
        assert all(len(set(b)) == 1 for b in blocks)          # no block straddles splits
        # val clips are exactly a union of whole blocks of consecutive clips
        val_pos = {i for i, k in enumerate(order) if k == 'val'}
        val_blocks = {i // bs for i in val_pos}
        assert val_pos == {i for i in range(len(order)) if i // bs in val_blocks}
    assert s['val'] and s['train']
    assert D._natural_key('6040') < D._natural_key('10060')


def test_split_files_roundtrip(tmp_path):
    s = {'train': ['a', 'b'], 'val': ['c'], 'test': []}
    D.write_splits(s, str(tmp_path), 'x')
    assert D.read_splits(str(tmp_path), 'x') == s


def test_prepped_splits_and_caches_do_not_leak(fake):
    p = fake['cfg']['paths']
    for prefix in ('tusimple', 'bdd'):
        s = D.read_splits(p['splits'], prefix)
        assert all(s[k] for k in ('train', 'val', 'test')), prefix
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            assert not set(s[a]) & set(s[b])
    # Group level for TuSimple: clip folders and recording blocks never shared.
    s = D.read_splits(p['splits'], 'tusimple')
    clips = {k: {os.path.dirname(i) for i in v} for k, v in s.items()}
    assert not clips['train'] & clips['val'] and not clips['train'] & clips['test']
    df = D.read_tusimple(fake['tus']['root'], fake['tus']['train_labels'])
    df['block_id'] = D.tusimple_groups(df, fake['cfg']['splits']['block_size'])
    blk = dict(zip(df['image_id'], df['block_id']))
    assert not {blk[i] for i in s['train']} & {blk[i] for i in s['val']}
    assert set(s['test']) == set(fake['tus']['test_ids'])     # official test stays test
    # Cache level: every patch / crop src id belongs to its own split only.
    for prefix, kind in (('tusimple', 'lane_patches'), ('bdd', 'object_crops')):
        s = D.read_splits(p['splits'], prefix)
        for name in ('train', 'val', 'test'):
            z = D.load_npz(os.path.join(p['cache'], f'{kind}_{name}.npz'))
            assert set(z['src'].tolist()) <= set(s[name])


# ---------------------------------------------------------------- lane patches

def _gap_scene(cfg):
    """Top-view-sized scene (identity H): one dash at x 108..115, y 0..63, gap y 64..127."""
    img = np.full((128, 192, 3), 90, np.uint8)
    img[0:64, 108:116] = 230
    lab = np.zeros((128, 192), np.uint8)
    cv2.line(lab, (112, 0), (112, 127), 255, int(cfg['patches']['label_thickness']))
    return img, lab


def test_dash_gap_cell_is_not_positive():
    img, lab = _gap_scene(CFG)
    top_img, top_lab, valid = D._warp_to_top(img, lab, np.eye(3), (192, 128))
    c = D._cell_labels(top_img, top_lab, valid, CFG)
    # stride 32: column 3 = x 96..127 holds the line; rows 0-1 painted, rows 2-3 are the gap.
    assert c['pos'][:, 3].tolist() == [True, True, False, False]
    assert not c['neg'][:, 3].any()                     # gap cells are dropped, not negatives
    assert c['pos'].sum() == 2 and c['neg'][:, 0].all()


def test_unlabeled_marking_is_not_a_negative():
    img, lab = _gap_scene(CFG)
    img[:, 20:28] = 230                                # solid paint at x 20..27, no label
    top_img, top_lab, valid = D._warp_to_top(img, lab, np.eye(3), (192, 128))
    c = D._cell_labels(top_img, top_lab, valid, CFG)
    assert not c['neg'][:, 0].any() and c['neg_ambiguous'][:, 0].all()
    assert c['neg'][:, 1].all()                        # plain asphalt next to it stays negative


def test_positive_cap():
    img = np.full((256, 192, 3), 90, np.uint8)
    img[:, 108:116] = 230                              # solid line: 8 positive cells
    lab = np.zeros((256, 192), np.uint8)
    cv2.line(lab, (112, 0), (112, 255), 255, 10)
    cfg = {**CFG, 'patches': {**CFG['patches'], 'max_pos_per_image': 3}}
    _, y, _ = D.lane_patches(img, lab, np.eye(3), (192, 256), cfg, np.random.default_rng(0))
    assert (y == 1).sum() == 3


def test_lane_patches_outputs(fake):
    img, lab = _gap_scene(CFG)
    x, y, hard = D.lane_patches(img, lab, np.eye(3), (192, 128), CFG, np.random.default_rng(0))
    assert x.dtype == np.uint8 and x.shape[1:] == (32, 32, 3)
    assert y.dtype == np.int64 and hard.dtype == np.uint8 and len(x) == len(y) == len(hard)
    assert (y == 1).sum() == 2 and (x[y == 1].max(axis=(1, 2, 3)) > 200).all()
    assert not hard[y == 1].any()
    z = D.load_npz(os.path.join(fake['cfg']['paths']['cache'], 'lane_patches_train.npz'))
    assert set(z) == {'x', 'y', 'src', 'hard'} and z['x'].shape[1:] == (32, 32, 3)
    assert (z['y'] == 1).any() and (z['y'] == 0).any()
    assert z['hard'][z['y'] == 0].any()          # fake frames have shadows -> hard negatives exist
    assert 'neg_ambiguous_dropped' in fake['lane_counts']['train']


def test_lane_patches_skip_cells_outside_warp():
    img = np.full((720, 1280, 3), 100, np.uint8)
    lab = np.zeros((720, 1280), np.uint8)
    H = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    H[0, 2] = 600              # shift right: the left 600 top-view columns are outside the image
    x, y, _ = D.lane_patches(img, lab, H, (1280, 720), CFG, np.random.default_rng(0))
    assert len(x) and (x.min(axis=(1, 2, 3)) > 0).all()    # no black border inside any patch


# ---------------------------------------------------------------- BDD

def test_read_bdd_fake(fake):
    df = D.read_bdd(fake['bdd']['labels']['train'])
    assert set(df['label']) <= {'car', 'bus', 'motorcycle'}
    assert list(df.columns[:6]) == ['image_id', 'x', 'y', 'width', 'height', 'label']
    assert (df['width'] > 0).all() and df['occluded'].dtype == bool
    allb = D.read_bdd(fake['bdd']['labels']['train'], keep=None)
    assert {'truck', 'traffic sign'} & set(allb['label'])
    assert D.read_bdd('/nonexistent.json').empty


def test_letterbox_crop_shape_and_aspect():
    img = np.full((100, 200, 3), 255, np.uint8)
    c = D.letterbox_crop(img, 50, 40, 100, 20, size=64, pad=0.10)
    assert c.shape == (64, 64, 3) and c.dtype == np.uint8
    assert c[32, 32].min() == 255 and c[0, 32].max() == 0      # wide box -> black bars top/bottom
    edge = D.letterbox_crop(img, -10, -10, 30, 30)              # partly outside -> zero filled
    assert edge.shape == (64, 64, 3) and edge[0, 0].max() == 0 and edge[40, 40].min() == 255
    assert D.letterbox_crop(img, 10, 10, 0, 5).max() == 0      # degenerate box


def test_background_crops_avoid_every_box():
    rng = np.random.default_rng(0)
    boxes = np.array([[100, 300, 200, 120], [500, 350, 300, 250], [1000, 100, 30, 30],
                      [700, 50, 200, 200]], float)
    bg = D._sample_background_boxes(boxes, (1280, 720), 50, 24, 0.1, rng, tries=2000)
    assert len(bg) == 50
    for b in bg:
        padded = np.array([b[0] - 0.1 * b[2], b[1] - 0.1 * b[3], 1.2 * b[2], 1.2 * b[3]])
        assert (D._iou(padded, boxes) < 0.1).all()
        assert b[0] >= 0 and b[1] >= 0 and b[0] + b[2] <= 1280 and b[1] + b[3] <= 720


def test_object_crops_labels_and_size_filter(fake):
    img = np.full((720, 1280, 3), 120, np.uint8)
    df = pd.DataFrame({'x': [10, 300, 600, 900, 1000], 'y': [10, 300, 300, 300, 50],
                       'width': [100, 200, 50, 20, 200], 'height': [60, 180, 90, 10, 150],
                       'label': ['car', 'bus', 'motorcycle', 'car', 'truck']})
    x, y = D.object_crops(img, df, CFG, np.random.default_rng(0))
    classes = CFG['object']['classes']
    # tiny car dropped, truck never a positive, one background crop appended
    assert y.tolist() == [classes.index('car'), classes.index('bus'),
                          classes.index('motorcycle'), 0]
    assert x.shape == (4, 64, 64, 3)
    # A traffic sign gives a hard background crop; one overlapping a vehicle is skipped.
    signs = pd.DataFrame({'x': [700, 320], 'y': [100, 320], 'width': [40, 40], 'height': [40, 40],
                          'label': ['traffic sign', 'traffic light']})
    df2 = pd.concat([df, signs], ignore_index=True)
    cfg = {**CFG, 'object': {**CFG['object'], 'hard_bg_per_image': 2, 'background_per_image': 0}}
    _, y2, rows, kinds = D._object_crops_impl(img, df2, cfg, np.random.default_rng(0))
    assert kinds.tolist().count(D.KIND_HARD_BG) == 1 and rows[kinds == D.KIND_HARD_BG][0] == 5
    assert y2[kinds == D.KIND_HARD_BG].tolist() == [0]
    z = D.load_npz(os.path.join(fake['cfg']['paths']['cache'], 'object_crops_train.npz'))
    assert z['x'].shape[1:] == (64, 64, 3) and set(z['y'].tolist()) <= {0, 1, 2, 3}
    assert len(z['tag']) == len(z['y']) and set(z['tag'].tolist()) <= set(D.TAGS)
    oc = fake['obj_counts']['train']
    assert oc['dropped_small']['car'] >= 0 and oc['saved_counts']['background'] > 0
    assert oc['background_hard'] + oc['background_random'] == oc['saved_counts']['background']


# ---------------------------------------------------------------- tags, npz, failures

def test_difficulty_tags():
    assert D.difficulty_tag('bdd', attrs={'timeofday': 'night', 'occluded': True}) == 'night'
    assert D.difficulty_tag('bdd', attrs={'timeofday': 'daytime', 'occluded': True}) == 'occluded'
    assert D.difficulty_tag('bdd', attrs={'timeofday': 'daytime'}) == 'easy'
    road = np.full((200, 200, 3), 110, np.uint8)
    lab = np.zeros((200, 200), np.uint8)
    lab[:, 98:103] = 255
    painted = road.copy()
    painted[:, 96:105] = 230
    assert D.difficulty_tag('tusimple', stats=D.tag_stats(painted, None, lab)) == 'easy'
    assert D.difficulty_tag('tusimple', stats=D.tag_stats(road, None, lab)) == 'faded'
    shadow = painted.copy()
    shadow[50:100] = (shadow[50:100] * 0.4).astype(np.uint8)
    assert D.difficulty_tag('tusimple', stats=D.tag_stats(shadow, None, lab)) == 'shadow'
    assert D.difficulty_tag('tusimple', stats=D.tag_stats(painted // 4, None, lab)) == 'night'
    assert D.difficulty_tag('tusimple', stats={}, image_id='a', overrides={'a': 'shadow'}) == 'shadow'


def test_npz_roundtrip(tmp_path):
    p = str(tmp_path / 'sub' / 'a.npz')
    D.save_npz(p, x=np.zeros((2, 32, 32, 3), np.uint8), src=np.array(['clips/a/1.jpg', 'b']))
    z = D.load_npz(p)
    assert z['x'].shape == (2, 32, 32, 3) and z['src'].tolist() == ['clips/a/1.jpg', 'b']


def test_unreadable_image_is_counted_not_fatal(tmp_path):
    tus = make_fake_tusimple(str(tmp_path / 'tus'), n_clips=4, frames_per_clip=1, seed=3)
    bad = os.path.join(tus['root'], tus['train_ids'][0])
    with open(bad, 'wb') as fh:
        fh.write(b'not a jpeg')
    cfg = fake_cfg(str(tmp_path / 'tus'), str(tmp_path / 'nobdd'), str(tmp_path / 'out'))
    counts = D.prep_tusimple(cfg, workers=0)
    failed = sum(counts[s]['n_failed'] for s in ('train', 'val', 'test'))
    assert failed == 1
    assert sum(counts[s]['failed_reasons'].get('unreadable', 0) for s in counts if s in D.SPLIT_NAMES) == 1
    obj = D.prep_bdd(cfg, workers=0)                    # missing BDD files -> empty caches, no crash
    assert obj['train']['n_images_in_split'] == 0


def test_fake_tusimple_is_deterministic(tmp_path):
    a = make_fake_tusimple(str(tmp_path / 'a'), 2, 1, seed=5)
    b = make_fake_tusimple(str(tmp_path / 'b'), 2, 1, seed=5)
    ia = cv2.imread(os.path.join(a['root'], a['train_ids'][0]))
    ib = cv2.imread(os.path.join(b['root'], b['train_ids'][0]))
    assert np.array_equal(ia, ib) and ia.shape == (720, 1280, 3)
