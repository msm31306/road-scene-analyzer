"""Own phone videos -> frames, the frames to label, and one road camera per capture session (E11).

Usage (from the project root; every rule and path comes from the own: block of configs/E11.yaml):
  .venv/bin/python tools/own_data.py extract data/own/videos/drive1.mp4 --session drive1
  .venv/bin/python tools/own_data.py select
  .venv/bin/python tools/own_data.py camera --session drive1 --method manual     # or --method auto
  .venv/bin/python tools/own_data.py status

extract  Decode a video, take one candidate frame every own.extract.every_s seconds (from start_s), skip
         near-duplicates (mean gray difference to the last kept frame < dup_thresh), normalize each to
         1280x720 exactly as the GUI does (rsa.gui_helpers.normalize_image, center crop), and save
         data/own/<session>/<frame>.jpg. Rows go to data/own/manifest.csv.
select   Choose the frames to label by the fixed rule in rsa.own.selection_rule_text (evenly spaced per
         session, at least own.select.min_total in total), write annotations/own_lanes/selection.json, and
         save the own.context.n_frames frames before each selected frame (at own.context.fps) for the
         temporal arms. Run once, after every session is extracted.
camera   Per session: manual = click the 4 ego lane points with `main.py pick-points` on the middle selected
         frame (converted by the camera_tusimple rule, rsa.own.camera_from_lane_clicks); auto = median
         vanishing point over the selected frames (rsa.gui_helpers), as the GUI's Auto-estimate. Writes
         configs/camera_own_<session>.yaml with obtained_by, which E11 reports.
status   What exists per session: frames, selected, labeled, camera method.
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from rsa import own  # noqa: E402

MANIFEST_COLS = ['session', 'frame', 'image_id', 'path', 'source_video', 'video_index', 'src_frame', 'fps',
                 'time_s', 'diff_to_prev_kept']


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def read_manifest(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=MANIFEST_COLS)
    return pd.read_csv(path, dtype={'session': str, 'frame': str})


# ---------------------------------------------------------------- extract

def candidate_indices(n_frames: int, fps: float, every_s: float, start_s: float) -> list[int]:
    """Source frame indices of the candidates: round((start_s + k * every_s) * fps) for k = 0, 1, ..."""
    out, k = [], 0
    while True:
        i = int(round((start_s + k * every_s) * fps))
        if i >= n_frames:
            return out
        if not out or i != out[-1]:
            out.append(i)
        k += 1


def extract_video(video: str, session: str, video_index: int, oc: dict, fps_default: float = 30.0) -> tuple[list, dict]:
    """Extract the candidate frames of one video. Returns (manifest rows, info). Sequential decode with
    grab() (skipped frames are not converted), so it is exact even where seeking in an mp4 is not."""
    from rsa import video as vid
    ec = oc['extract']
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f'cannot open video {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not fps > 0:
        fps = fps_default
        print(f'WARNING: {video} reports no fps; assuming {fps}')
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        n = 1 << 31        # unknown length: read until the stream ends
    want = set(candidate_indices(n, fps, float(ec['every_s']), float(ec['start_s'])))
    rows, last_thumb, n_cand, n_dup = [], None, 0, 0
    out_dir = os.path.join(oc['root'], session)
    os.makedirs(out_dir, exist_ok=True)
    i = -1
    try:
        while True:
            if not cap.grab():
                break
            i += 1
            if i not in want:
                continue
            ok, raw = cap.retrieve()
            if not ok:
                continue
            n_cand += 1
            img = vid.prepare_frame(raw, fit=ec.get('fit', 'crop'), rotate=int(ec.get('rotate', 0)))
            th = own.thumbnail(img)
            diff = own.frame_difference(th, last_thumb) if last_thumb is not None else float('nan')
            if last_thumb is not None and diff < float(ec['dup_thresh']):   # rule of own.keep_by_difference
                n_dup += 1
                continue
            last_thumb = th
            frame = f'v{video_index}_{i:06d}'
            path = own.frame_path(oc['root'], session, frame)
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, int(ec.get('jpeg_quality', 95))])
            rows.append({'session': session, 'frame': frame, 'image_id': own.image_id(session, frame), 'path': path,
                         'source_video': os.path.normpath(video), 'video_index': video_index, 'src_frame': i,
                         'fps': fps, 'time_s': round(i / fps, 3), 'diff_to_prev_kept': diff})
    finally:
        cap.release()
    return rows, {'video': video, 'fps': fps, 'n_decoded': i + 1, 'n_candidates': n_cand,
                  'n_near_duplicates_skipped': n_dup, 'n_kept': len(rows)}


def cmd_extract(a, cfg):
    oc = cfg['own']
    if a.every_s is not None:
        oc['extract']['every_s'] = a.every_s
    if a.start_s is not None:
        oc['extract']['start_s'] = a.start_s
    if a.rotate is not None:
        oc['extract']['rotate'] = a.rotate
    groups = {}
    for v in a.videos:
        s = a.session or os.path.splitext(os.path.basename(v))[0]
        groups.setdefault(own.check_session(s), []).append(v)
    man = read_manifest(oc['manifest'])
    for s, videos in groups.items():
        if (man['session'] == s).any() and not a.overwrite:
            raise SystemExit(f'session {s} is already extracted; pass --overwrite to redo it')
        if os.path.exists(own.label_path(oc['labels_dir'], s)):
            raise SystemExit(f'session {s} already has labels ({own.label_path(oc["labels_dir"], s)}); '
                             'refusing to re-extract its frames')
        for p in man.loc[man['session'] == s, 'path']:
            if os.path.exists(p):
                os.remove(p)       # generated frames of this session only (listed in the manifest)
        man = man[man['session'] != s]
        rows, infos = [], []
        for vi, v in enumerate(videos):
            r, info = extract_video(v, s, vi, oc)
            rows += r
            infos.append(info)
            print(f'{s}: {v}: {info["n_kept"]} frames kept, {info["n_near_duplicates_skipped"]} near-duplicates '
                  f'skipped, {info["fps"]:.2f} fps')
        man = pd.concat([man, pd.DataFrame(rows, columns=MANIFEST_COLS)], ignore_index=True)
        info_path = os.path.join(oc['root'], s, 'extract.json')
        own.save_json({'session': s, 'rule': oc['extract'], 'videos': infos,
                       'created': datetime.datetime.now().isoformat(timespec='seconds')}, info_path)
    os.makedirs(os.path.dirname(os.path.abspath(oc['manifest'])), exist_ok=True)
    man.sort_values(['session', 'video_index', 'src_frame']).to_csv(oc['manifest'], index=False)
    print(f'wrote {oc["manifest"]}')


# ---------------------------------------------------------------- select (+ context frames)

def context_indices(src_frame: int, fps: float, n: int, ctx_fps: float) -> list[int]:
    """Source indices of the n frames before src_frame, spaced at ctx_fps, earliest first (>= 0 only)."""
    step = max(1, int(round(fps / ctx_fps)))
    return [src_frame - k * step for k in range(n, 0, -1) if src_frame - k * step >= 0]


def write_context(sel: pd.DataFrame, oc: dict) -> dict:
    """Save context frames for the selected frames: one sequential pass per source video."""
    from rsa import video as vid
    cc, ec = oc['context'], oc['extract']
    n_ok, missing = 0, []
    for v, d in sel.groupby('source_video'):
        if not os.path.exists(v):
            missing.append(v)
            continue
        need = {}
        for r in d.itertuples():
            for k, idx in enumerate(context_indices(int(r.src_frame), float(r.fps), int(cc['n_frames']),
                                                    float(cc['fps'])), start=1):
                need.setdefault(idx, []).append((r.session, r.frame, k))
        cap = cv2.VideoCapture(v)
        i, last = -1, max(need) if need else -1
        while i < last and cap.grab():
            i += 1
            if i not in need:
                continue
            ok, raw = cap.retrieve()
            if not ok:
                continue
            img = vid.prepare_frame(raw, fit=ec.get('fit', 'crop'), rotate=int(ec.get('rotate', 0)))
            for s, fr, k in need[i]:
                dd = own.context_dir(oc['root'], s, fr)
                os.makedirs(dd, exist_ok=True)
                cv2.imwrite(os.path.join(dd, f'{k:02d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, int(ec.get('jpeg_quality', 95))])
                n_ok += 1
        cap.release()
    return {'n_context_frames': n_ok, 'missing_videos': missing}


def cmd_select(a, cfg):
    oc = cfg['own']
    man = read_manifest(oc['manifest'])
    if man.empty:
        raise SystemExit(f'{oc["manifest"]} is empty: run `tools/own_data.py extract` first')
    if os.path.exists(oc['selection']) and not a.force:
        raise SystemExit(f'{oc["selection"]} exists (the selection is made once). Pass --force to redo it, '
                         'for example after adding a session; labels of frames that stay selected are kept.')
    sc = oc['select']
    sel = own.select_frames(man, int(sc['per_session']), int(sc['min_total']))
    rule = own.selection_rule_text(int(sc['per_session']), int(sc['min_total']))
    doc = {'rule': rule, 'params': sc, 'created': datetime.datetime.now().isoformat(timespec='seconds'),
           'n_sessions': int(sel['session'].nunique()),
           'per_session': {s: int(c) for s, c in sel['session'].value_counts().sort_index().items()},
           'frames': [{'session': r.session, 'frame': r.frame, 'image_id': r.image_id, 'time_s': float(r.time_s)}
                      for r in sel.itertuples()]}
    own.save_json(doc, oc['selection'])
    print(f'selected {len(sel)} frames ({doc["per_session"]}); rule: {rule}')
    if len(sel) < int(sc['min_total']):
        print(f'WARNING: only {len(sel)} frames (the brief asks for at least {sc["min_total"]}): film more')
    if not a.no_context:
        info = write_context(sel, oc)
        print(f'context frames written: {info["n_context_frames"]}' +
              (f'; source videos missing (temporal arms skip these frames): {info["missing_videos"]}'
               if info['missing_videos'] else ''))
    print(f'wrote {oc["selection"]}')


# ---------------------------------------------------------------- camera

def session_frames(oc: dict, session: str) -> list[str]:
    sel = own.read_selection(oc['selection'])
    if sel is None:
        raise SystemExit(f'{oc["selection"]} missing: run `tools/own_data.py select` first')
    fr = [r['frame'] for r in sel['frames'] if r['session'] == session]
    if not fr:
        raise SystemExit(f'no selected frames for session {session}')
    return fr


def middle_frame(frames: list[str]) -> str:
    """Rule for the manual camera frame: the middle selected frame of the session (not chosen by eye).
    Override with --frame if that frame is in a curve or the lane lines are hidden."""
    return frames[(len(frames) - 1) // 2]


def auto_camera(oc: dict, session: str, base_cam: dict) -> tuple[dict | None, dict]:
    """Median vanishing point over up to own.camera.auto_max_frames selected frames (evenly spaced)."""
    from rsa import gui_helpers as gh
    frames = session_frames(oc, session)
    k = int(oc['camera']['auto_max_frames'])
    idx = np.unique(np.round(np.linspace(0, len(frames) - 1, min(k, len(frames)))).astype(int))
    vps = []
    for i in idx:
        img = cv2.imread(own.frame_path(oc['root'], session, frames[i]), cv2.IMREAD_COLOR)
        if img is not None:
            vp = gh.estimate_vanishing_point(img)
            if vp is not None:
                vps.append(vp)
    info = {'n_frames_tried': int(len(idx)), 'n_vp_found': len(vps)}
    if not vps:
        return None, info
    vp = np.median(np.asarray(vps), axis=0)
    info['vp'] = [round(float(vp[0]), 1), round(float(vp[1]), 1)]
    try:
        return own.camera_from_vp(vp, base_cam, tuple(base_cam['topview_wh'])), info
    except ValueError as e:
        info['error'] = str(e)
        return None, info


def cmd_camera(a, cfg):
    from rsa import lanes
    oc = cfg['own']
    s = own.check_session(a.session)
    out = own.camera_path(oc, s)
    base = lanes.load_camera(cfg['camera'])
    tw = tuple(base['topview_wh'])
    if a.method == 'manual':
        frame = a.frame or (None if a.from_clicks else middle_frame(session_frames(oc, s)))
        if a.from_clicks:
            clicks_path = a.from_clicks
        else:
            img_path = own.frame_path(oc['root'], s, frame)
            clicks_path = os.path.join(oc['root'], s, 'camera_clicks.yaml')
            print('Click the CENTRE of the paint of your own lane lines, in this order:\n'
                  '  1 left line, far (as high as it is still clear)   2 right line, far (same height)\n'
                  '  3 right line, near (bottom of the road)            4 left line, near (same height)\n'
                  'Use a straight stretch. Between dashes, click where the line would run.')
            import main as main_mod
            main_mod.main(['pick-points', img_path, '--out', clicks_path, '--topview-wh', str(tw[0]), str(tw[1])])
        with open(clicks_path) as f:
            clicks = yaml.safe_load(f)
        pts = np.asarray(clicks['src'], float)
        cam = own.camera_from_lane_clicks(pts, float(oc['camera']['widen']), tw)
        own.write_camera(out, cam, 'manual_clicks',
                         {'source_frame': frame or '', 'clicks_on_lane_lines': pts.round(1).tolist(),
                          'widen': float(oc['camera']['widen'])},
                         note=f'Clicked with `python main.py pick-points` (plt.ginput) on the ego lane lines, then\n'
                              f'widened by {oc["camera"]["widen"]} lane widths per side (camera_tusimple rule).')
    else:
        cam, info = auto_camera(oc, s, base)
        if cam is None:
            cam, how = base, 'tusimple_copy'
            print(f'WARNING: no usable vanishing point on {info["n_frames_tried"]} frames of {s} '
                  f'({info.get("error", "none found")}); wrote a copy of the TuSimple camera. '
                  'Prefer --method manual for this session.')
        else:
            how = 'auto_vp'
        own.write_camera(out, cam, how, {'source_frame': '', **info},
                         note='Vanishing point: median of rsa.gui_helpers.estimate_vanishing_point over the\n'
                              'selected frames; trapezoid = TuSimple shape moved to that point (params_for_new_vp).')
    print(open(out).read())
    print(f'saved {out}')


def cmd_status(a, cfg):
    from rsa import lanes
    oc = cfg['own']
    man = read_manifest(oc['manifest'])
    sel = own.read_selection(oc['selection']) or {'frames': []}
    rows = []
    sessions = sorted(set(man['session']) | {r['session'] for r in sel['frames']})
    for s in sessions:
        lp = own.label_path(oc['labels_dir'], s)
        done = 0
        if os.path.exists(lp):
            done = sum(bool(r.get('done')) for r in own.load_label_file(lp, cfg['eval_rows'])['frames'].values())
        cp = own.camera_path(oc, s)
        cam = lanes.load_camera(cp).get('obtained_by', 'unknown') if os.path.exists(cp) else 'MISSING'
        rows.append({'session': s, 'frames': int((man['session'] == s).sum()),
                     'selected': sum(r['session'] == s for r in sel['frames']), 'labeled': done, 'camera': cam})
    print(pd.DataFrame(rows).to_string(index=False) if rows else 'nothing extracted yet')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/E11.yaml')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('extract', help='video files -> data/own/<session>/<frame>.jpg + manifest')
    s.add_argument('videos', nargs='+')
    s.add_argument('--session', help='session name for ALL given videos (default: each video file stem)')
    s.add_argument('--every-s', type=float, default=None)
    s.add_argument('--start-s', type=float, default=None)
    s.add_argument('--rotate', type=int, default=None, help='clockwise degrees (90, 180, 270) if a video plays sideways')
    s.add_argument('--overwrite', action='store_true')
    s = sub.add_parser('select', help='rule-chosen frames to label + their context frames')
    s.add_argument('--force', action='store_true')
    s.add_argument('--no-context', action='store_true')
    s = sub.add_parser('camera', help='configs/camera_own_<session>.yaml')
    s.add_argument('--session', required=True)
    s.add_argument('--method', choices=['manual', 'auto'], default='manual')
    s.add_argument('--frame', help='frame name to click on (default: middle selected frame)')
    s.add_argument('--from-clicks', help='reuse a pick-points yaml instead of clicking again')
    sub.add_parser('status', help='per session: frames, selected, labeled, camera')
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    {'extract': cmd_extract, 'select': cmd_select, 'camera': cmd_camera, 'status': cmd_status}[a.cmd](a, cfg)


if __name__ == '__main__':
    main()
