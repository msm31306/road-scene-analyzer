"""Click tool for the E10 manual point labels (a team member clicks; nothing here guesses a position).

For one rule-chosen TuSimple clip (config flow.labels: every 278th sorted test clip, 10 clips), the
annotator picks N physical points on frame 1 (a lane-dash corner, a car's tail light, a sign corner...)
and clicks the SAME physical point again on frames 5, 10, 15 and 20. Saved to
annotations/flow_points/<date>_<clip>.json, which rsa.flow.evaluate_labels compares with LK tracks.

Usage (from the project root):
  .venv/bin/python tools/label_points.py --config configs/E10.yaml --list            # the 10 clips and their status
  .venv/bin/python tools/label_points.py --config configs/E10.yaml --clip 0 --annotator omar

Order: point by point. For point k: click it on frame 1, then on frames 5, 10, 15, 20 (one window).
  left click   set the point on the current frame
  1 / 2 / 3    kind of the NEXT frame-1 point: 1 lane marking, 2 vehicle, 3 other static (sign, pole, crack)
  x            point not visible on this frame (occluded or left the image): stored as null
  u            undo the last click
  s            save now
  q or Esc     save and quit (a partial file is fine; rerun to continue, existing points are kept)
Top-right inset: the frame-1 patch of the current point (3x), so you click the same physical point.
Top-left inset: 4x magnifier under the cursor, for pixel-accurate clicks.
Pick points that are easy to recognise again (corners, not the middle of a uniform dash); spread them
over road, vehicles and roadside; aim for at least 2 vehicle points per clip when there are vehicles.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rsa import flow  # noqa: E402

KINDS = {ord('1'): 'lane', ord('2'): 'vehicle', ord('3'): 'other'}
WIN = 'label_points (q = save and quit)'


def new_record(clip_dir, frames, annotator) -> dict:
    """Empty label record for one clip (the JSON schema read by rsa.flow.read_point_labels)."""
    return {'clip': os.path.normpath(clip_dir), 'clip_key': flow.clip_key(clip_dir), 'frames': list(frames),
            'annotator': annotator, 'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'tool': 'tools/label_points.py', 'points': []}


def save(record, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(record, f, indent=1)
    os.replace(tmp, path)


def _inset(dst, src, center, r, zoom, at):
    """Paste a zoomed (2r x 2r) patch of src around center into dst at corner `at` ('tl' or 'tr')."""
    h, w = src.shape[:2]
    x, y = int(np.clip(center[0], r, w - r - 1)), int(np.clip(center[1], r, h - r - 1))
    patch = cv2.resize(src[y - r:y + r, x - r:x + r], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = (int((center[0] - (x - r)) * zoom), int((center[1] - (y - r)) * zoom))
    cv2.drawMarker(patch, c, (0, 255, 255), cv2.MARKER_CROSS, 12, 1)
    ph, pw = patch.shape[:2]
    x0 = 0 if at == 'tl' else dst.shape[1] - pw
    dst[40:40 + ph, x0:x0 + pw] = patch
    cv2.rectangle(dst, (x0, 40), (x0 + pw - 1, 40 + ph - 1), (255, 255, 255), 1)


def run_gui(clip_dir, frames, n_points, path, annotator, scale=1.0):
    imgs = {f: cv2.imread(os.path.join(clip_dir, f'{f}.jpg'), cv2.IMREAD_COLOR) for f in frames}
    if any(v is None for v in imgs.values()):
        raise SystemExit(f'missing frames in {clip_dir}')
    if os.path.exists(path):
        with open(path) as f:
            rec = json.load(f)
        print(f'continuing {path}: {len(rec["points"])} points already labeled')
    else:
        rec = new_record(clip_dir, frames, annotator)
    # drop an unfinished last point (it would have nulls that mean 'not clicked' rather than 'not visible')
    if rec['points'] and any(str(f) not in rec['points'][-1]['xy'] for f in frames):
        rec['points'].pop()
    mouse = {'xy': (640.0, 360.0), 'click': None}

    def on_mouse(ev, x, y, *_):
        mouse['xy'] = (x / scale, y / scale)
        if ev == cv2.EVENT_LBUTTONDOWN:
            mouse['click'] = (x / scale, y / scale)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    kind = 'lane'
    cur = None          # point being labeled: {'id', 'kind', 'xy': {frame: [x, y] | None}}
    while len(rec['points']) < n_points or cur is not None:
        if cur is None:
            cur = {'id': len(rec['points']), 'kind': kind, 'xy': {}}
        todo = [f for f in frames if str(f) not in cur['xy']]
        f = todo[0]
        canvas = imgs[f].copy()
        for p in rec['points']:                 # finished points on this frame (thin)
            q = p['xy'].get(str(f))
            if q is not None:
                cv2.circle(canvas, (int(q[0]), int(q[1])), 5, (0, 200, 0), 1)
        prev = [cur['xy'][str(g)] for g in frames if str(g) in cur['xy'] and cur['xy'][str(g)] is not None]
        if prev:
            cv2.circle(canvas, (int(prev[-1][0]), int(prev[-1][1])), 9, (255, 0, 255), 1)   # last clicked position
            _inset(canvas, imgs[frames[0]], cur['xy'][str(frames[0])], 24, 3, 'tr')
        _inset(canvas, imgs[f], mouse['xy'], 20, 4, 'tl')
        hud = (f'{flow.clip_key(clip_dir)}  frame {f}  point {cur["id"] + 1}/{n_points} ({cur["kind"] if prev else kind})'
               f'   click | x not visible | u undo | 1 lane 2 vehicle 3 other | q save+quit')
        cv2.putText(canvas, hud, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, hud, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        show = canvas if scale == 1.0 else cv2.resize(canvas, None, fx=scale, fy=scale)
        cv2.imshow(WIN, show)
        k = cv2.waitKey(20) & 0xFF
        if mouse['click'] is not None:
            xy, mouse['click'] = mouse['click'], None
            if f == frames[0]:
                cur['kind'] = kind
            cur['xy'][str(f)] = [round(float(xy[0]), 1), round(float(xy[1]), 1)]
        elif k in KINDS:
            kind = KINDS[k]
        elif k == ord('x') and f != frames[0]:
            cur['xy'][str(f)] = None
        elif k == ord('u'):
            if cur['xy']:
                cur['xy'].pop(str([g for g in frames if str(g) in cur['xy']][-1]))
            elif rec['points']:
                cur = rec['points'].pop()
                cur['xy'].pop(str(frames[-1]))
        elif k == ord('s'):
            save(rec, path)
            print(f'saved {path}')
        elif k in (ord('q'), 27):
            break
        if cur is not None and all(str(g) in cur['xy'] for g in frames):
            rec['points'].append(cur)
            cur = None
            save(rec, path)
    save(rec, path)
    cv2.destroyAllWindows()
    print(f'saved {path}: {len(rec["points"])} complete points')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/E10.yaml')
    ap.add_argument('--clip', type=int, help='index into the rule-chosen clip list (see --list)')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--annotator', default='')
    ap.add_argument('--n-points', type=int, default=None, help='default config flow.labels.n_points')
    ap.add_argument('--scale', type=float, default=1.0, help='display scale (clicks are mapped back to full res)')
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    lc = cfg['flow']['labels']
    clips = flow.clip_dirs(cfg, lc)
    if a.list or a.clip is None:
        for i, c in enumerate(clips):
            p = flow.label_path(lc['dir'], c)
            n = len(json.load(open(p))['points']) if os.path.exists(p) else 0
            print(f'{i:2d}  {c}  {n} points' + ('' if os.path.exists(p) else '  (todo)'))
        return
    c = clips[a.clip]
    run_gui(c, [int(f) for f in lc['frames']], a.n_points or int(lc['n_points']), flow.label_path(lc['dir'], c),
            a.annotator, a.scale)


if __name__ == '__main__':
    main()
