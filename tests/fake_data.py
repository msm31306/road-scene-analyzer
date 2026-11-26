"""Small deterministic fake datasets in the real on-disk formats (TuSimple, BDD100K det_20).

Used by data tests, other modules' tests and the integration smoke test. Images are synthetic but
geometrically consistent with configs/camera_tusimple.yaml: lane lines are straight lines through
the vanishing point (640, 280), so they become vertical lines in the top view.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import yaml

W, H = 1280, 720
VP = (640.0, 280.0)                      # vanishing point = where the camera yaml trapezoid edges meet
H_SAMPLES = list(range(160, 720, 10))    # TuSimple 720p rows: 160..710 step 10 (56 samples)
# Top-view row t(y) = A - B / (y - 280): the camera homography maps image row 420 -> 0 and 710 -> 720
# with the horizon at y=280. Dashes are periodic in t, i.e. periodic in ground distance.
_B = 720.0 / (1.0 / 140.0 - 1.0 / 430.0)
_A = _B / 140.0
DASH_LEN, DASH_PERIOD = 80.0, 200.0     # top-view px: 80 paint, 120 gap (gap > one 32 px cell)
MARK_HALF_W_710 = 9.0                    # half marking width at y=710 (18 px wide near the car)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lane_x(xb: float, y):
    """Image x of a lane line through VP that is at x=xb on row 710."""
    return VP[0] + (xb - VP[0]) * (np.asarray(y, np.float64) - VP[1]) / (710.0 - VP[1])


def _topview_row(y):
    return _A - _B / (np.asarray(y, np.float64) - VP[1])


def _road_image(rng, lanes_xb, dashed, phase, y_start, n_shadows):
    """Synthetic BGR road frame: sky, gray asphalt, painted lanes, dark shadow bands, noise."""
    img = np.empty((H, W, 3), np.float32)
    img[:int(VP[1])] = (200, 185, 160)                       # sky
    rows = np.arange(int(VP[1]), H, dtype=np.float32)
    img[int(VP[1]):] = (95 + 15 * (rows - VP[1]) / (H - VP[1]))[:, None, None]   # asphalt gradient
    ys = np.arange(y_start, H)
    on_row = ((_topview_row(ys) + phase) % DASH_PERIOD) < DASH_LEN
    hw = MARK_HALF_W_710 * (ys - VP[1]) / (710.0 - VP[1])
    for xb, dash in zip(lanes_xb, dashed):
        cx = lane_x(xb, ys)
        x0 = np.clip(np.ceil(cx - hw), 0, W).astype(int)
        x1 = np.clip(np.floor(cx + hw) + 1, 0, W).astype(int)
        for y, a, b, on in zip(ys, x0, x1, on_row):     # one slice per row: a lane is an x interval
            if b > a and (on or not dash):
                img[y, a:b] = 225
    for _ in range(n_shadows):
        # Slanted band across the road, like a bridge or tree shadow.
        y0 = rng.uniform(430, 640)
        h = rng.uniform(40, 90)
        slant = rng.uniform(-60, 60)
        poly = np.array([[0, y0], [W, y0 + slant], [W, y0 + slant + h], [0, y0 + h]], np.int32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [poly], 1)
        img[m > 0] *= 0.45
    img += 4.0 * rng.standard_normal(img.shape, dtype=np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def _frame_lanes(rng):
    """Bottom x (row 710) of 4 lanes: outer solid, ego pair dashed."""
    c = 640 + rng.uniform(-60, 60)
    w = rng.uniform(560, 640)
    xb = [c - 1.5 * w, c - 0.5 * w, c + 0.5 * w, c + 1.5 * w]
    return xb, [False, True, True, False]


def _labels(lanes_xb, y_start, rng):
    """TuSimple lanes: integer x per h_sample, -2 above y_start or outside the image.

    Labels run THROUGH dash gaps (one continuous line per lane), as in real TuSimple.
    """
    out = []
    for xb in lanes_xb:
        xs = []
        for y in H_SAMPLES:
            x = float(lane_x(xb, y)) + rng.normal(0, 1.0)     # a little annotator noise
            xs.append(int(round(x)) if (y >= y_start and 0 <= x < W) else -2)
        out.append(xs)
    return out


def make_fake_tusimple(root, n_clips=4, frames_per_clip=2, seed=0, n_test_clips=None) -> dict:
    """Write a fake TuSimple dataset under `root` in the official layout.

    Files: clips/<date>/<clip>/<n>.jpg (n = 1..frames_per_clip, only the last frame is labeled,
    like frame 20 in TuSimple), label_data_0313.json / label_data_0531.json / label_data_0601.json
    (train clips spread over dates 0313-1, 0313-2, 0531, 0601) and test_label.json (date 0530).
    Every label file is written, possibly empty. Deterministic for a given seed.
    Returns {'root', 'train_labels', 'test_labels', 'train_ids', 'test_ids'}.
    """
    rng = np.random.default_rng(seed)
    n_test = max(1, n_clips // 3) if n_test_clips is None else n_test_clips
    dates = ['0313-1', '0531', '0601', '0313-2']
    file_of = {'0313-1': 'label_data_0313.json', '0313-2': 'label_data_0313.json',
               '0531': 'label_data_0531.json', '0601': 'label_data_0601.json',
               '0530': 'test_label.json'}
    lines = {f: [] for f in set(file_of.values())}
    clips = [(dates[i % len(dates)], f'{1000 + 20 * i}') for i in range(n_clips)]
    clips += [('0530', f'{9000 + 20 * i}_0') for i in range(n_test)]
    ids = {'train': [], 'test': []}
    for date, clip in clips:
        xb, dashed = _frame_lanes(rng)
        y_start = int(rng.integers(30, 35)) * 10              # labels start between rows 300 and 340
        n_shadows = int(rng.integers(0, 3))
        shadow_seed = int(rng.integers(1 << 30))
        phase0 = rng.uniform(0, DASH_PERIOD)
        d = os.path.join(root, 'clips', date, clip)
        os.makedirs(d, exist_ok=True)
        for n in range(1, frames_per_clip + 1):
            # Same shadows within a clip, dashes move toward the camera between frames.
            img = _road_image(np.random.default_rng(shadow_seed), xb, dashed,
                              phase0 + 25.0 * n, y_start, n_shadows)
            cv2.imwrite(os.path.join(d, f'{n}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        raw = f'clips/{date}/{clip}/{frames_per_clip}.jpg'
        rec = {'lanes': _labels(xb, y_start, rng), 'h_samples': H_SAMPLES, 'raw_file': raw}
        lines[file_of[date]].append(json.dumps(rec))
        ids['test' if date == '0530' else 'train'].append(raw)
    for f, ls in lines.items():
        with open(os.path.join(root, f), 'w') as fh:
            fh.write(''.join(line + '\n' for line in ls))
    return {'root': root, 'train_labels': ['label_data_0313.json', 'label_data_0531.json',
                                           'label_data_0601.json'],
            'test_labels': ['test_label.json'], 'train_ids': ids['train'], 'test_ids': ids['test']}


# Vehicle look per category: (BGR color, aspect w/h, width range px). Distinct shapes so a classifier
# can actually learn something on fake data.
_VEHICLES = {'car': ((40, 40, 200), 1.7, (110, 200)),
             'bus': ((0, 200, 230), 1.1, (170, 260)),
             'motorcycle': ((200, 90, 30), 0.6, (40, 70)),
             'truck': ((40, 160, 40), 1.3, (160, 240))}


def _draw_vehicle(img, cat, x, y, w, h):
    col, _, _ = _VEHICLES[cat]
    x, y, w, h = int(x), int(y), int(w), int(h)
    cv2.rectangle(img, (x, y), (x + w, y + h), col, -1)
    if cat == 'car':
        cv2.rectangle(img, (x + w // 6, y + 2), (x + 5 * w // 6, y + h // 3), (60, 50, 40), -1)
    elif cat == 'bus':
        for k in range(4):
            wx = x + 8 + k * (w - 16) // 4
            cv2.rectangle(img, (wx, y + h // 6), (wx + (w - 16) // 5, y + h // 2), (90, 60, 40), -1)
    elif cat == 'motorcycle':
        r = max(4, w // 3)
        cv2.circle(img, (x + w // 2, y + r), r, (20, 20, 20), -1)
        cv2.circle(img, (x + w // 2, y + h - r), r, (20, 20, 20), -1)
    else:
        cv2.rectangle(img, (x, y), (x + w // 3, y + h // 2), (30, 110, 30), -1)


def _bdd_frame(rng, idx, name):
    img = np.empty((H, W, 3), np.uint8)
    img[:300] = (190, 170, 150)
    img[300:] = (100, 100, 100)
    labels = []
    night = rng.random() < 0.3
    if idx % 7 != 6:                       # every 7th frame has no objects (no 'labels' key in BDD)
        cats = rng.choice(['car', 'car', 'bus', 'motorcycle', 'truck'], size=int(rng.integers(1, 5)))
        for slot, cat in enumerate(cats):     # one object per 320 px slot -> no overlaps
            _, ar, (lo, hi) = _VEHICLES[cat]
            w = float(rng.uniform(lo, hi))
            h = w / ar
            x = slot * 320 + rng.uniform(5, max(6, 315 - w))
            y = rng.uniform(420, 700) - h
            _draw_vehicle(img, cat, x, y, w, h)
            labels.append((cat, x, y, w, h))
        if rng.random() < 0.5:                # a tiny far car: short side < 24, dropped by prep
            x, y = rng.uniform(560, 700), rng.uniform(300, 330)
            _draw_vehicle(img, 'car', x, y, 30, 17)
            labels.append(('car', x, y, 30.0, 17.0))
        if rng.random() < 0.5:                # traffic sign: a dropped class background must avoid
            x, y = rng.uniform(50, 1200), rng.uniform(60, 200)
            cv2.rectangle(img, (int(x), int(y)), (int(x) + 30, int(y) + 30), (30, 30, 220), -1)
            labels.append(('traffic sign', x, y, 30.0, 30.0))
        if rng.random() < 0.3:                # traffic light: tall dark box with a lit lamp
            x, y = rng.uniform(50, 1200), rng.uniform(40, 180)
            cv2.rectangle(img, (int(x), int(y)), (int(x) + 26, int(y) + 60), (30, 30, 30), -1)
            cv2.circle(img, (int(x) + 13, int(y) + 12), 8, (60, 220, 60), -1)
            labels.append(('traffic light', x, y, 26.0, 60.0))
    img = img.astype(np.float32)
    if night:
        img *= 0.3
    img = np.clip(img + 3.0 * rng.standard_normal(img.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    frame = {'name': name,
             'attributes': {'weather': str(rng.choice(['clear', 'overcast', 'rainy'])),
                            'timeofday': 'night' if night else 'daytime',
                            'scene': str(rng.choice(['highway', 'city street']))}}
    if labels:
        frame['labels'] = [{'id': str(k), 'category': cat,
                            'attributes': {'occluded': bool(rng.random() < 0.3),
                                           'truncated': False, 'trafficLightColor': 'NA'},
                            'box2d': {'x1': x, 'y1': y, 'x2': x + w, 'y2': y + h}}
                           for k, (cat, x, y, w, h) in enumerate(labels)]
    return img, frame


def make_fake_bdd(root, n_images=10, seed=0) -> dict:
    """Write a fake BDD100K det_20 dataset under `root`.

    Layout (matches configs/E1.yaml): images/100k/{train,val}/<name>.jpg and
    labels/det_20/det_{train,val}.json (a list of frames). About 60% of images go to train.
    Categories: car, bus, motorcycle (kept), truck (excluded from background), traffic sign and
    traffic light (hard background), plus tiny cars
    below min_short_side. Returns {'root', 'images', 'labels': {'train','val'}, 'names': {...}}.
    """
    rng = np.random.default_rng(seed)
    n_train = max(1, int(round(0.6 * n_images)))
    out = {'train': [], 'val': []}
    names = {'train': [], 'val': []}
    for i in range(n_images):
        off = 'train' if i < n_train else 'val'
        name = f'{seed:04x}{i:04x}-fake{i:04d}.jpg'
        img, frame = _bdd_frame(rng, i, name)
        d = os.path.join(root, 'images', '100k', off)
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out[off].append(frame)
        names[off].append(name)
    ldir = os.path.join(root, 'labels', 'det_20')
    os.makedirs(ldir, exist_ok=True)
    labels = {}
    for off in ('train', 'val'):
        labels[off] = os.path.join(ldir, f'det_{off}.json')
        with open(labels[off], 'w') as fh:
            json.dump(out[off], fh)
    return {'root': root, 'images': os.path.join(root, 'images', '100k'), 'labels': labels,
            'names': names}


def fake_cfg(tusimple_root, bdd_root, out_root, base=os.path.join(PROJECT_ROOT, 'configs', 'E1.yaml')) -> dict:
    """configs/E1.yaml with paths pointed at the fake datasets and cache/splits/runs under out_root."""
    with open(base) as fh:
        cfg = yaml.safe_load(fh)
    p = cfg['paths']
    p['tusimple_root'] = tusimple_root
    p['bdd_root'] = bdd_root
    p['bdd_images'] = os.path.join(bdd_root, 'images', '100k')
    p['bdd_labels'] = {o: os.path.join(bdd_root, 'labels', 'det_20', f'det_{o}.json')
                       for o in ('train', 'val')}
    for k in ('cache', 'splits', 'runs'):
        p[k] = os.path.join(out_root, k)
    cfg['camera'] = os.path.join(PROJECT_ROOT, 'tests', 'camera_synthetic.yaml')
    return cfg
