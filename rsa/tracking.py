"""Multi-object tracking across video frames, SORT-style, written by us (no tracker library).

Why SORT-style: the boxes come from a per-frame proposer, so tracking is "tracking by detection":
  1. predict every track one frame ahead with a constant-velocity Kalman filter,
  2. match predicted boxes to this frame's boxes by IoU with the Hungarian algorithm
     (scipy.optimize.linear_sum_assignment), rejecting pairs with IoU < iou_thr,
  3. update matched tracks, start new tracks from unmatched boxes, delete tracks not matched
     for more than max_age frames.
On frames without proposals (propose_every > 1) step 1 runs alone, so boxes glide along their
estimated velocity until the next proposal frame.

Kalman state per track (IMAGE px): x = [cx, cy, w, h, vcx, vcy, vw, vh] (box centre and size, and their
per-frame velocities); measurement z = [cx, cy, w, h]. F adds the velocity once per frame, H picks the
first four components. Q = diag(q_pos x4, q_vel x4), R = r * I4, all in px^2 (config video.track).
These are matrices, not the scalar recursion of the lane tracker, because position and velocity are
coupled (the velocity is only seen through position changes).

Class label per track: every matched observation brings the object CNN's calibrated class
probabilities (logit bias + temperature, E5 / E6). The track's label is the argmax of the MEAN of those
probability vectors. Averaging calibrated probabilities (not votes) lets one confident frame outweigh
two unsure ones, and is only meaningful because the probabilities are calibrated.

A track is plain dict state (no class): id, x, P, hits, age, since_update, prob_sum, n_obs, history.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- boxes

def iou_matrix(a, b) -> np.ndarray:
    """IoU between every box of a (N, 4) and b (M, 4), boxes x, y, w, h in px. Output (N, M)."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def xywh_to_z(box) -> np.ndarray:
    """x, y, w, h -> measurement [cx, cy, w, h]."""
    x, y, w, h = (float(v) for v in box)
    return np.array([x + w / 2.0, y + h / 2.0, w, h])


def z_to_xywh(z) -> np.ndarray:
    """[cx, cy, w, h, ...] -> x, y, w, h (size clipped to >= 1 px)."""
    w, h = max(float(z[2]), 1.0), max(float(z[3]), 1.0)
    return np.array([float(z[0]) - w / 2.0, float(z[1]) - h / 2.0, w, h])


def associate(pred_boxes, det_boxes, iou_thr) -> tuple[list, list, list]:
    """Hungarian matching on IoU. Returns (matches [(track_i, det_j)], unmatched track idx, unmatched det idx).
    linear_sum_assignment minimises cost, so the cost is 1 - IoU; pairs below iou_thr are dropped after."""
    iou = iou_matrix(pred_boxes, det_boxes)
    n_t, n_d = iou.shape
    if n_t == 0 or n_d == 0:
        return [], list(range(n_t)), list(range(n_d))
    rows, cols = linear_sum_assignment(1.0 - iou)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols) if iou[r, c] >= iou_thr]
    mt, md = {m[0] for m in matches}, {m[1] for m in matches}
    return matches, [i for i in range(n_t) if i not in mt], [j for j in range(n_d) if j not in md]


# ---------------------------------------------------------------- Kalman filter

F = np.eye(8)
F[:4, 4:] = np.eye(4)              # position += velocity, once per frame
H = np.eye(4, 8)                   # we measure the box, not its velocity


def kf_init(box, tc) -> tuple[np.ndarray, np.ndarray]:
    """State and covariance from a first box. Velocity starts at 0 with a large variance (unknown)."""
    x = np.zeros(8)
    x[:4] = xywh_to_z(box)
    P = np.diag([tc['r']] * 4 + [100.0 * tc['r']] * 4).astype(np.float64)
    return x, P


def kf_predict(x, P, tc) -> tuple[np.ndarray, np.ndarray]:
    """One frame ahead: x <- F x, P <- F P F^T + Q."""
    Q = np.diag([tc['q_pos']] * 4 + [tc['q_vel']] * 4)
    x = F @ x
    x[2:4] = np.maximum(x[2:4], 1.0)  # a box cannot shrink below 1 px
    return x, F @ P @ F.T + Q


def kf_update(x, P, box, tc) -> tuple[np.ndarray, np.ndarray]:
    """Standard Kalman update with measurement z = box as [cx, cy, w, h]."""
    R = np.eye(4) * tc['r']
    y = xywh_to_z(box) - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    return x + K @ y, (np.eye(8) - K @ H) @ P


# ---------------------------------------------------------------- tracker

def tracker_new() -> dict:
    """Empty tracker state."""
    return {'tracks': [], 'next_id': 1, 'frame': 0, 'finished': []}


def _new_track(tid, box, probs, frame, tc) -> dict:
    x, P = kf_init(box, tc)
    p = np.asarray(probs, np.float64)
    return {'id': tid, 'x': x, 'P': P, 'hits': 1, 'age': 1, 'since_update': 0, 'first_frame': frame,
            'last_frame': frame, 'prob_sum': p.copy(), 'n_obs': 1,
            'raw_labels': [int(p.argmax())], 'smooth_labels': [int(p.argmax())]}


def track_label(track) -> tuple[int, float]:
    """(label, probability) from the mean calibrated probabilities of the track's observations."""
    m = track['prob_sum'] / max(track['n_obs'], 1)
    return int(m.argmax()), float(m.max())


def tracker_step(state, det_boxes=None, det_probs=None, tc=None) -> tuple[dict, list[dict]]:
    """Advance the tracker by one frame.

    state: tracker_new() dict. det_boxes: (N, 4) x, y, w, h IMAGE px, or None on a frame without
    proposals (predict only). det_probs: (N, K) calibrated class probabilities of the boxes (rows sum to 1).
    tc: config video.track {iou_thr, max_age, min_hits, q_pos, q_vel, r}.
    Returns (new state, rows): one row per reported track {'track_id', 'x', 'y', 'width', 'height',
    'label', 'prob' (mean-probability label and its probability), 'raw_label', 'raw_prob' (this frame's
    own CNN label, None if the track was not observed this frame), 'observed', 'hits'}.
    Reported = observed or predicted tracks with hits >= min_hits, or any track during the first
    min_hits frames (the SORT rule, so a short clip shows boxes from the start).
    """
    st = {'tracks': [dict(t) for t in state['tracks']], 'next_id': state['next_id'], 'frame': state['frame'] + 1,
          'finished': list(state.get('finished', []))}
    frame = st['frame']
    for t in st['tracks']:
        t['x'], t['P'] = kf_predict(t['x'], t['P'], tc)
        t['age'] += 1
        t['since_update'] += 1
    raw = {}
    if det_boxes is not None:
        det_boxes = np.asarray(det_boxes, np.float64).reshape(-1, 4)
        det_probs = (np.asarray(det_probs, np.float64).reshape(len(det_boxes), -1) if len(det_boxes)
                     else np.zeros((0, 1)))
        pred = np.array([z_to_xywh(t['x']) for t in st['tracks']]).reshape(-1, 4)
        matches, _, un_d = associate(pred, det_boxes, float(tc['iou_thr']))
        for ti, dj in matches:
            t = st['tracks'][ti]
            t['x'], t['P'] = kf_update(t['x'], t['P'], det_boxes[dj], tc)
            t['hits'] += 1
            t['since_update'] = 0
            t['last_frame'] = frame
            t['prob_sum'] = t['prob_sum'] + det_probs[dj]
            t['n_obs'] += 1
            t['raw_labels'] = t['raw_labels'] + [int(det_probs[dj].argmax())]
            t['smooth_labels'] = t['smooth_labels'] + [track_label(t)[0]]
            raw[t['id']] = (int(det_probs[dj].argmax()), float(det_probs[dj].max()))
        for dj in un_d:
            t = _new_track(st['next_id'], det_boxes[dj], det_probs[dj], frame, tc)
            st['tracks'].append(t)
            raw[t['id']] = (int(det_probs[dj].argmax()), float(det_probs[dj].max()))
            st['next_id'] += 1
    st['finished'] += [t for t in st['tracks'] if t['since_update'] > int(tc['max_age'])]
    st['tracks'] = [t for t in st['tracks'] if t['since_update'] <= int(tc['max_age'])]
    rows = []
    for t in st['tracks']:
        if t['hits'] < int(tc['min_hits']) and frame > int(tc['min_hits']):
            continue
        lab, p = track_label(t)
        r_lab, r_p = raw.get(t['id'], (None, None))
        x, y, w, h = z_to_xywh(t['x'])
        rows.append({'track_id': t['id'], 'x': x, 'y': y, 'width': w, 'height': h, 'label': lab, 'prob': p,
                     'raw_label': r_lab, 'raw_prob': r_p, 'observed': t['id'] in raw, 'hits': t['hits']})
    return st, rows


def all_tracks(state) -> list[dict]:
    """Deleted and active tracks (for summary statistics after a video)."""
    return list(state.get('finished', [])) + list(state['tracks'])


def flip_rate(labels) -> tuple[int, int]:
    """(number of label changes between consecutive observations, number of consecutive pairs)."""
    lab = list(labels)
    return sum(a != b for a, b in zip(lab, lab[1:])), max(len(lab) - 1, 0)
