"""rsa.video: frame reading, an end-to-end run on synthetic frames with stub models, proxy statistics."""
import os

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from rsa import tracking, video

ROOT = os.path.join(os.path.dirname(__file__), '..')


def _cfg(tmp_path):
    with open(os.path.join(ROOT, 'configs', 'E7.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['camera'] = os.path.join(ROOT, cfg['camera'])
    return cfg


def _road(k):
    img = np.full((720, 1280, 3), 90, np.uint8)
    cv2.line(img, (461, 420), (174 + 2 * k, 715), (255, 255, 255), 14)
    cv2.line(img, (863, 420), (1180 + 2 * k, 715), (255, 255, 255), 14)
    cv2.rectangle(img, (600 + 5 * k, 450), (680 + 5 * k, 510), (20, 20, 160), -1)
    return img


def _frames(tmp_path, n=6):
    d = tmp_path / 'clip'
    d.mkdir()
    for k in range(1, n + 1):
        cv2.imwrite(str(d / f'{k}.jpg'), _road(k))
    return d


def test_frame_source_natural_order(tmp_path):
    d = tmp_path / 'f'
    d.mkdir()
    for k in (1, 2, 10):
        cv2.imwrite(str(d / f'{k}.jpg'), np.zeros((4, 4, 3), np.uint8))
    paths, fps, n = video.frame_source(str(d), default_fps=20)
    assert [os.path.basename(p) for p in paths] == ['1.jpg', '2.jpg', '10.jpg'] and fps == 20 and n == 3


def test_to_pipeline_frame_resizes_other_sizes():
    assert video.to_pipeline_frame(np.zeros((480, 640, 3), np.uint8)).shape == (720, 1280, 3)
    img = np.zeros((720, 1280, 3), np.uint8)
    assert video.to_pipeline_frame(img) is img


def test_run_video_end_to_end_with_stubs(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    src = _frames(tmp_path)

    def fake_propose(img, vc, cam, probs_fn, classes, device):
        # The red rectangle is the "vehicle": find it so the box moves with it.
        ys, xs = np.nonzero((img[:, :, 2] > 120) & (img[:, :, 0] < 60))
        return pd.DataFrame({'x': [float(xs.min())], 'y': [float(ys.min())], 'width': [float(np.ptp(xs) + 1)],
                             'height': [float(np.ptp(ys) + 1)], 'proposal_label': ['car'], 'proposal_score': [0.9]})

    monkeypatch.setattr(video, 'propose', fake_propose)
    score = lambda p: np.ones(len(p), np.float32)                       # all-ones scorer = classical lanes
    probs = lambda c: np.tile(np.array([[0.05, 0.9, 0.03, 0.02]], np.float32), (len(c), 1))
    out = tmp_path / 'out.mp4'
    s = video.run_video(cfg, str(src), str(out), propose_every=2, models_=(score, probs))
    assert s['n_frames'] == 6 and os.path.getsize(out) > 0
    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 6
    tr = pd.read_csv(s['tracks_csv'])
    assert set(tr['track_id']) == {1} and set(tr['label_name']) == {'car'}
    fr = pd.read_csv(s['frames_csv'])
    assert fr['proposed'].tolist() == [True, False, True, False, True, False]
    assert np.isfinite(fr['offset_m']).all()
    assert s['tracks']['n_tracks'] == 1 and s['tracks']['raw_flips'] == 0


def test_track_stats_counts_flips():
    st = tracking.tracker_new()
    tc = {'iou_thr': 0.3, 'max_age': 3, 'min_hits': 1, 'q_pos': 1.0, 'q_vel': 0.01, 'r': 10.0}
    for p in ([0, .9, .1, 0], [0, .4, .6, 0], [0, .9, .1, 0]):
        st, _ = tracking.tracker_step(st, np.array([[0, 0, 30, 30]]), np.array([p]), tc)
    s = video.track_stats(tracking.all_tracks(st))
    assert (s['raw_flips'], s['smooth_flips'], s['obs_pairs']) == (2, 0, 2)
