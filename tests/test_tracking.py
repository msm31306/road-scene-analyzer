"""rsa.tracking: IoU, Hungarian association, constant-velocity Kalman, track ids and label smoothing."""
import numpy as np

from rsa import tracking as T

TC = {'iou_thr': 0.3, 'max_age': 3, 'min_hits': 2, 'q_pos': 1.0, 'q_vel': 0.01, 'r': 10.0}


def test_iou_matrix_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]])
    iou = T.iou_matrix(a, b)
    assert np.allclose(iou, [[1.0, 50 / 150, 0.0]])
    assert T.iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_associate_is_one_to_one_and_respects_threshold():
    pred = np.array([[0, 0, 10, 10], [100, 0, 10, 10]])
    det = np.array([[101, 1, 10, 10], [1, 1, 10, 10], [500, 500, 10, 10]])
    m, ut, ud = T.associate(pred, det, 0.3)
    assert sorted(m) == [(0, 1), (1, 0)] and ut == [] and ud == [2]


def test_kalman_learns_constant_velocity():
    x, P = T.kf_init([0, 0, 20, 20], TC)
    for k in range(1, 15):
        x, P = T.kf_predict(x, P, TC)
        x, P = T.kf_update(x, P, [5 * k, 0, 20, 20], TC)
    assert abs(x[4] - 5.0) < 0.5            # vx ~ 5 px / frame
    x2, _ = T.kf_predict(x, P, TC)
    assert abs(T.z_to_xywh(x2)[0] - 75) < 3  # extrapolates one frame ahead


def test_ids_stable_through_gap_and_deleted_after_max_age():
    st = T.tracker_new()
    p = np.array([[0.1, 0.9, 0.0, 0.0]])
    ids = []
    for k in range(6):
        dets = None if k in (2, 3) else np.array([[100 + 4 * k, 100, 40, 30]])   # frames 3 and 4 without proposals
        st, rows = T.tracker_step(st, dets, None if dets is None else p, TC)
        ids += [r['track_id'] for r in rows]
    assert set(ids) == {1}
    for _ in range(TC['max_age'] + 1):
        st, rows = T.tracker_step(st, np.zeros((0, 4)), np.zeros((0, 4)), TC)
    assert st['tracks'] == [] and len(T.all_tracks(st)) == 1


def test_probability_averaging_reduces_label_flips():
    st = T.tracker_new()
    seq = [[0.0, 0.9, 0.1, 0.0], [0.0, 0.45, 0.55, 0.0], [0.0, 0.9, 0.1, 0.0], [0.0, 0.4, 0.6, 0.0]]
    for p in seq:
        st, _ = T.tracker_step(st, np.array([[10, 10, 50, 50]]), np.array([p]), TC)
    t = T.all_tracks(st)[0]
    assert T.flip_rate(t['raw_labels']) == (3, 3)
    assert T.flip_rate(t['smooth_labels']) == (0, 3)
    assert T.track_label(t)[0] == 1
