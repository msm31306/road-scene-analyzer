"""Click tool for the E11 lane labels: left and right ego lane line x at the 8 evaluation rows.

For every frame in annotations/own_lanes/selection.json (rule-chosen by tools/own_data.py select) the
annotator clicks, on each of the 8 horizontal guide rows (y = 430 ... 710, the E1 rows), the x of the ego
lane lines. Convention (same as TuSimple): the CENTRE of the painted line; between two dashes, where the
line would run. Order: LEFT line from the bottom row up, then RIGHT line from the bottom row up. Only the
x of a click is used; it is snapped to the highlighted row. Saved after every frame to
annotations/own_lanes/<session>.json (schema in rsa/own.py), read by rsa.own.run_e11.

Usage (from the project root):
  .venv/bin/python tools/label_lanes.py --annotator hana                 # all sessions, resumes where you stopped
  .venv/bin/python tools/label_lanes.py --session drive1 --annotator mohamed
  .venv/bin/python tools/label_lanes.py --list                           # progress per session

Keys:
  left click   x of the line on the highlighted row
  x or space   line not visible on this row (car in the way, no paint, beyond the image): skip the row
  n            line not visible on ANY remaining row of this side (skip the rest of the side)
  u            undo the last decision           r  reset this frame
  1 easy  2 shadow  3 night  4 faded  5 occluded  6 curve   challenge tag of the frame (required)
  d or .       next frame                       a or ,  previous frame
  s            save now                         q or Esc  save and quit (rerun to resume)
A frame is done when all 16 row decisions are made and it has a tag; then the tool moves on.
Top-left inset: 4x magnifier under the cursor.
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rsa import own  # noqa: E402

TAG_KEYS = {ord(str(i + 1)): t for i, t in enumerate(own.TAGS)}
WIN = 'label_lanes (q = save and quit)'
COLORS = {'left': (0, 220, 0), 'right': (255, 0, 255)}


# ---------------------------------------------------------------- pure record logic (unit tested)

def slot_order(n_rows: int) -> list[tuple[str, int]]:
    """Click order: (side, row index), left line bottom to top, then right line bottom to top. The bottom
    rows come first because the near paint is the easiest to see; following one line upward is faster than
    alternating sides."""
    return [(s, r) for s in own.SIDES for r in range(n_rows - 1, -1, -1)]


def current_slot(rec: dict) -> tuple[str, int] | None:
    order = slot_order(len(rec['left']))
    return order[rec['n_set']] if rec['n_set'] < len(order) else None


def _touch(rec: dict) -> dict:
    rec['updated'] = datetime.datetime.now().isoformat(timespec='seconds')
    rec['done'] = is_complete(rec) and rec.get('tag') in own.TAGS
    return rec


def is_complete(rec: dict) -> bool:
    return rec['n_set'] >= 2 * len(rec['left'])


def set_slot(rec: dict, x: float | None) -> dict:
    """Decide the current slot: x in image px, or None = not visible. No-op when every slot is decided."""
    slot = current_slot(rec)
    if slot is None:
        return rec
    side, r = slot
    rec[side][r] = None if x is None else round(float(x), 1)
    rec['n_set'] += 1
    return _touch(rec)


def click(rec: dict, x: float, img_w: int = 1280) -> dict:
    """A click sets the current slot to x, clipped to the image (a click on the window border is still a line
    at the edge, not outside it)."""
    return set_slot(rec, float(np.clip(x, 0, img_w - 1)))


def skip(rec: dict) -> dict:
    return set_slot(rec, None)


def skip_side(rec: dict) -> dict:
    """Mark every remaining row of the current side not visible."""
    slot = current_slot(rec)
    if slot is None:
        return rec
    side = slot[0]
    while current_slot(rec) is not None and current_slot(rec)[0] == side:
        set_slot(rec, None)
    return rec


def undo(rec: dict) -> dict:
    """Take back the last decision (its value becomes undecided again)."""
    if rec['n_set'] == 0:
        return rec
    rec['n_set'] -= 1
    side, r = slot_order(len(rec['left']))[rec['n_set']]
    rec[side][r] = None
    return _touch(rec)


def reset(rec: dict) -> dict:
    n = len(rec['left'])
    rec.update({'left': [None] * n, 'right': [None] * n, 'n_set': 0})
    return _touch(rec)


def set_tag(rec: dict, tag: str) -> dict:
    if tag not in own.TAGS:
        raise ValueError(f'tag {tag!r} not in {own.TAGS}')
    rec['tag'] = tag
    return _touch(rec)


def check_record(rec: dict) -> list[str]:
    """Warnings shown on screen: the left line must be left of the right line on every row."""
    out = []
    for r, (xl, xr) in enumerate(zip(rec['left'], rec['right'])):
        if xl is not None and xr is not None and xl >= xr:
            out.append(f'row {r}: left x {xl} >= right x {xr}')
    return out


def get_record(data: dict, frame: str, n_rows: int) -> dict:
    return data['frames'].setdefault(frame, own.new_frame_record(n_rows))


def resume_index(items: list[tuple[str, str]], files: dict) -> int:
    """Index of the first (session, frame) that is not done; len(items) if everything is done."""
    for i, (s, fr) in enumerate(items):
        rec = files.get(s, {}).get('frames', {}).get(fr)
        if not (rec and rec.get('done')):
            return i
    return len(items)


def load_or_new(path: str, session: str, eval_rows, annotator: str) -> dict:
    if os.path.exists(path):
        return own.load_label_file(path, eval_rows)
    return own.new_label_file(session, eval_rows, annotator=annotator)


def save_file(data: dict, path: str) -> None:
    own.save_json(data, path)


# ---------------------------------------------------------------- interactive loop (thin)

def _inset(dst, src, center, r=20, zoom=4):
    h, w = src.shape[:2]
    x, y = int(np.clip(center[0], r, w - r - 1)), int(np.clip(center[1], r, h - r - 1))
    patch = cv2.resize(src[y - r:y + r, x - r:x + r], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = (int((center[0] - (x - r)) * zoom), int((center[1] - (y - r)) * zoom))
    cv2.drawMarker(patch, c, (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
    ph, pw = patch.shape[:2]
    dst[40:40 + ph, 0:pw] = patch
    cv2.rectangle(dst, (0, 40), (pw - 1, 40 + ph - 1), (255, 255, 255), 1)


def draw(img, rec, rows, mouse_xy, hud):
    out = img.copy()
    slot = current_slot(rec)
    for r, y in enumerate(rows):
        active = slot is not None and slot[1] == r
        cv2.line(out, (0, int(y)), (out.shape[1] - 1, int(y)), (0, 255, 255) if active else (200, 200, 0),
                 2 if active else 1)
    order = slot_order(len(rows))
    for k, (side, r) in enumerate(order[:rec['n_set']]):
        x = rec[side][r]
        y = int(rows[r])
        if x is None:
            xe = 12 if side == 'left' else out.shape[1] - 12
            cv2.drawMarker(out, (xe, y), COLORS[side], cv2.MARKER_TILTED_CROSS, 14, 2)
        else:
            cv2.circle(out, (int(round(x)), y), 6, COLORS[side], 2)
    if slot is not None:
        side, r = slot
        y = int(rows[r])
        cv2.line(out, (int(mouse_xy[0]), y - 25), (int(mouse_xy[0]), y + 25), COLORS[side], 1)
        cv2.putText(out, side.upper(), (int(mouse_xy[0]) + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    COLORS[side], 2, cv2.LINE_AA)
    _inset(out, img, mouse_xy)
    for i, t in enumerate(hud):
        yy = 24 + 22 * i if i == 0 else out.shape[0] - 10 - 22 * (len(hud) - 1 - i)
        cv2.putText(out, t, (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, t, (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run_gui(items, cfg, annotator, start=None, scale=1.0):
    oc, rows = cfg['own'], cfg['eval_rows']
    n = len(rows)
    files = {}
    for s in sorted({s for s, _ in items}):
        files[s] = load_or_new(own.label_path(oc['labels_dir'], s), s, rows, annotator)
    i = resume_index(items, files) if start is None else start
    if i >= len(items):
        print('every selected frame is done')
        return
    mouse = {'xy': (640.0, 600.0), 'click': None}

    def on_mouse(ev, x, y, *_):
        mouse['xy'] = (x / scale, y / scale)
        if ev == cv2.EVENT_LBUTTONDOWN:
            mouse['click'] = x / scale

    def save(s):
        save_file(files[s], own.label_path(oc['labels_dir'], s))

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    cache = {}
    while 0 <= i < len(items):
        s, fr = items[i]
        if (s, fr) not in cache:
            img = cv2.imread(own.frame_path(oc['root'], s, fr), cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f'missing frame {own.frame_path(oc["root"], s, fr)}')
            cache = {(s, fr): img}
        img = cache[(s, fr)]
        rec = get_record(files[s], fr, n)
        slot = current_slot(rec)
        n_done = sum(bool(files[ss]['frames'].get(ff, {}).get('done')) for ss, ff in items)
        where = (f'{slot[0].upper()} line, row y={rows[slot[1]]}' if slot else
                 ('press 1-6 for the tag' if not rec.get('tag') else 'done'))
        hud = [f'{s}/{fr}  frame {i + 1}/{len(items)}  done {n_done}  tag {rec.get("tag")}  ->  {where}',
               *check_record(rec)[:2],
               'click | x skip row | n skip rest of side | u undo | r reset | 1 easy 2 shadow 3 night 4 faded '
               '5 occluded 6 curve | a/d prev/next | q quit']
        canvas = draw(img, rec, rows, mouse['xy'], hud)
        cv2.imshow(WIN, canvas if scale == 1.0 else cv2.resize(canvas, None, fx=scale, fy=scale))
        k = cv2.waitKey(20) & 0xFF
        was_done = rec.get('done')
        if mouse['click'] is not None:
            x, mouse['click'] = mouse['click'], None
            click(rec, x, img.shape[1])
        elif k in (ord('x'), ord(' ')):
            skip(rec)
        elif k == ord('n'):
            skip_side(rec)
        elif k == ord('u'):
            undo(rec)
        elif k == ord('r'):
            reset(rec)
        elif k in TAG_KEYS:
            set_tag(rec, TAG_KEYS[k])
        elif k in (ord('d'), ord('.')):
            save(s)
            i += 1
        elif k in (ord('a'), ord(',')):
            save(s)
            i = max(0, i - 1)
        elif k == ord('s'):
            save(s)
            print('saved')
        elif k in (ord('q'), 27):
            break
        if rec.get('done') and not was_done:      # just finished this frame: save and move on
            save(s)
            i += 1
    for s in files:
        save(s)
    cv2.destroyAllWindows()
    print(f'saved; done {resume_index(items, files)} of {len(items)} before the first unfinished frame')


def selected_items(cfg, session=None) -> list[tuple[str, str]]:
    sel = own.read_selection(cfg['own']['selection'])
    if sel is None:
        raise SystemExit(f'{cfg["own"]["selection"]} missing: run `tools/own_data.py select` first')
    return [(r['session'], r['frame']) for r in sel['frames'] if session is None or r['session'] == session]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/E11.yaml')
    ap.add_argument('--session')
    ap.add_argument('--annotator', default='')
    ap.add_argument('--start', type=int, help='frame index to open (default: first unfinished)')
    ap.add_argument('--scale', type=float, default=1.0, help='display scale (clicks are mapped back)')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    items = selected_items(cfg, a.session)
    if a.list:
        for s in sorted({s for s, _ in items}):
            p = own.label_path(cfg['own']['labels_dir'], s)
            d = own.load_label_file(p, cfg['eval_rows'])['frames'] if os.path.exists(p) else {}
            n_sel = sum(ss == s for ss, _ in items)
            n_done = sum(bool(d.get(fr, {}).get('done')) for ss, fr in items if ss == s)
            print(f'{s}: {n_done} / {n_sel} done')
        return
    run_gui(items, cfg, a.annotator, a.start, a.scale)


if __name__ == '__main__':
    main()
