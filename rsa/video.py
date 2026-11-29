"""Video mode: lanes (E1b tracker), lane-departure warning, object proposals + our CNN + tracking.

run_video(cfg, src, out_path) reads a video file or a folder of frames, runs per frame
  * lanes: lanes.lane_evidence (hard CNN patch filter) -> fit_context -> sequence_step (the E1b
    cnn + temporal arm, the final lane arm) -> track_lanes; polylines drawn in the image,
  * lane-departure warning: rsa.ldw offset at the bottom top-view row + hysteresis (config ldw),
  * objects: proposals every video.propose_every frames (COCO detector as region proposer only, or our
    sliding window), letterboxed crops -> OUR object CNN with logit_bias='auto', temperature='auto'
    -> calibrated class probabilities -> rsa.tracking (SORT-style, IoU + Hungarian + Kalman); the shown
    label of a track is the argmax of its mean calibrated probabilities,
and writes an annotated mp4 (cv2.VideoWriter, fourcc from config, default mp4v), a per-frame track CSV
and a summary JSON next to it.

run_proxy(cfg) computes proxy tracking statistics on a rule-chosen set of TuSimple test clips. There
are NO ground-truth tracks in our data (TuSimple labels lanes on frame 20 only; our boxes are per image),
so MOTA / ID switches cannot be measured; we report track lengths and how often a track's label flips
between consecutive observations, before (per-frame CNN label) and after probability averaging.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time

import cv2
import numpy as np
import pandas as pd

from rsa import ldw, tracking

log = logging.getLogger(__name__)

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
PIPELINE_WH = (1280, 720)
TRACK_COLORS = [(255, 160, 0), (0, 200, 255), (255, 0, 255), (0, 255, 128), (255, 255, 0), (128, 128, 255),
                (0, 128, 255), (255, 128, 128)]
LANE_COLOR = (0, 200, 0)
WARN_COLOR = (0, 0, 255)


# ---------------------------------------------------------------- input

def _natural_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def frame_source(src, max_frames=None, default_fps=20.0) -> tuple[list | None, float, int]:
    """Describe a video source. Returns (sorted frame paths or None for a video file, fps, n_frames).
    A folder is read as frames in natural order (1.jpg, 2.jpg, ..., 10.jpg); its fps is default_fps."""
    if os.path.isdir(src):
        paths = sorted([os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(IMAGE_EXTS)],
                       key=lambda p: _natural_key(os.path.basename(p)))
        if max_frames:
            paths = paths[:int(max_frames)]
        return paths, float(default_fps), len(paths)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f'cannot open video {src}')
    fps = cap.get(cv2.CAP_PROP_FPS) or default_fps
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if max_frames:
        n = min(n, int(max_frames)) if n else int(max_frames)
    return None, float(fps if fps > 0 else default_fps), n


def iter_frames(src, max_frames=None):
    """Yield BGR frames (None for an unreadable image in a folder) from a video file or frame folder."""
    paths, _, _ = frame_source(src, max_frames)
    if paths is not None:
        for p in paths:
            yield cv2.imread(p, cv2.IMREAD_COLOR)
        return
    cap = cv2.VideoCapture(src)
    k = 0
    try:
        while max_frames is None or k < int(max_frames):
            ok, img = cap.read()
            if not ok:
                break
            k += 1
            yield img
    finally:
        cap.release()


def to_pipeline_frame(img, fit='crop'):
    """Bring a frame to the 1280x720 pipeline size (the camera yaml is for that size).

    fit 'crop' (default, used by E7 and the CLI): center crop (rsa.gui_helpers.normalize_image), so the
    TuSimple camera geometry is only right for TuSimple-like footage. ASSUMPTION for other videos: dash
    camera, road in the lower half, horizon near y = 40%.
    fit 'pad': scale to fit and letterbox with black (nothing is lost; for portrait phone clips, where a
    center crop keeps only a thin horizontal band of the frame). Same modes as the GUI image tab."""
    if img is None or img.shape[1::-1] == PIPELINE_WH:
        return img
    from rsa import gui_helpers
    return gui_helpers.normalize_image(img, PIPELINE_WH, mode=fit)


def rotate_frame(img, deg):
    """Rotate by a multiple of 90 degrees, clockwise positive (exact, np.rot90). 0 = unchanged."""
    k = (int(deg or 0) // 90) % 4
    return img if img is None or k == 0 else np.ascontiguousarray(np.rot90(img, -k))


def prepare_frame(raw, fit='crop', rotate=0):
    """Raw decoded frame -> rotated, 1280x720 pipeline frame (None stays None)."""
    return to_pipeline_frame(rotate_frame(raw, rotate), fit)


def open_writer(out_path, fps, fourcc='mp4v', fallback_fourcc=None):
    """cv2.VideoWriter for out_path at PIPELINE_WH. Tries fourcc, then fallback_fourcc (e.g. 'avc1' for
    browser playback, falling back to 'mp4v'). Returns (writer, fourcc used); raises if neither opens."""
    tried = []
    for fc in [fourcc] + ([fallback_fourcc] if fallback_fourcc and fallback_fourcc != fourcc else []):
        w = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fc), fps, PIPELINE_WH)
        if w.isOpened():
            return w, fc
        w.release()
        tried.append(fc)
    raise RuntimeError(f'cv2.VideoWriter could not open {out_path} with fourcc {", ".join(tried)}')


# ---------------------------------------------------------------- models

def propose(img, vc, cam, probs_fn, classes, device):
    """Vehicle box proposals (x, y, w, h) for one 1280x720 frame, per config video.proposer."""
    from rsa import proposals
    if vc['proposer'] == 'detector':
        props = proposals.detector_proposals(img, float(vc['det_score_thr']), float(vc['det_min_side']), device)
        if vc.get('clean_proposals', False):  # GUI only (hood and part-duplicate filter); off for runs/video stats
            props = proposals.clean_proposals(props, (img.shape[1], img.shape[0]))
        return props
    if vc['proposer'] == 'sliding':
        def classify(crops):
            p = probs_fn(crops)
            return p.argmax(1), p.max(1)
        return proposals.sliding_window_proposals(img, classify, cam, score_thr=float(vc['sw_score_thr']),
                                                  classes=tuple(classes))
    raise ValueError(f"video.proposer must be 'detector' or 'sliding', got {vc['proposer']!r}")


def _torch_device_name(pref) -> str:
    from rsa import models
    return str(models.get_device(pref)).split(':')[0]


# ---------------------------------------------------------------- drawing

def _label(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y0 = int(max(y - th - 6, 0))
    cv2.rectangle(img, (int(x), y0), (int(x) + tw + 6, y0 + th + 6), color, -1)
    cv2.putText(img, text, (int(x) + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_frame(img, polylines, rows, classes, ldw_info, frame_idx, proposed):
    """Annotated copy of a frame: lanes, tracked boxes ('#id class p'; background tracks thin grey),
    lane-departure HUD. rows from tracking.tracker_step; ldw_info {'offset_m', 'warning'} or None."""
    out = img.copy()
    for p in polylines.values():
        if p is not None:
            q = p[np.all(np.isfinite(p), axis=1)]
            if len(q) >= 2:
                cv2.polylines(out, [np.round(q).astype(np.int32)], False, LANE_COLOR, 4, cv2.LINE_AA)
    for r in rows:
        x, y, w, h = r['x'], r['y'], r['width'], r['height']
        name = classes[r['label']] if r['label'] < len(classes) else str(r['label'])
        if name == 'background':
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (128, 128, 128), 1)
            continue
        color = TRACK_COLORS[r['track_id'] % len(TRACK_COLORS)]
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), color, 2 if r['observed'] else 1)
        _label(out, f"#{r['track_id']} {name} {r['prob']:.2f}", x, y, color)
    hud = f'frame {frame_idx}' + (' [proposals]' if proposed else '')
    if ldw_info is not None:
        o = ldw_info['offset_m']
        hud += '   offset ' + ('n/a' if not np.isfinite(o) else f'{o:+.2f} m')
        if ldw_info['warning']:
            side = 'LEFT' if ldw_info['warning'] < 0 else 'RIGHT'
            text = f'LANE DEPARTURE {side}'
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
            x0 = (out.shape[1] - tw) // 2
            cv2.rectangle(out, (x0 - 10, 50), (x0 + tw + 10, 60 + th + 10), WARN_COLOR, -1)
            cv2.putText(out, text, (x0, 60 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- main loop

def load_models(cfg, lane_weights=None, object_weights=None):
    """(score_patches, probs_fn) from cfg paths (or the given weight files). Loaded once, reusable."""
    from rsa import models
    dev = models.get_device(cfg.get('device', 'auto'))
    lw = lane_weights or cfg['paths']['lane_weights']
    ow = object_weights or cfg['paths']['object_weights']
    return models.make_patch_scorer(lw, dev), models.make_prob_classifier(ow, dev)


def ldw_settings(cfg) -> tuple[float, int]:
    """(threshold_m, k) for the cnn_temporal arm from config ldw; ASSUMPTION defaults 0.4 m, k 1 if null."""
    lc = cfg['ldw']
    thr = lc.get('threshold_m')
    k = lc.get('k_temporal')
    return (0.4 if thr is None else float(thr)), (1 if k is None else int(k))


def run_video(cfg, src, out_path, lane_weights=None, object_weights=None, propose_every=None, max_frames=None,
              proposer=None, models_=None, write_video=True, progress=None, fit='crop', rotate=0, cam=None,
              fourcc=None, fallback_fourcc=None, frame_hook=None) -> dict:
    """Annotate a video (file or frame folder) and write it as mp4.

    cfg: E7-style config (needs lane, ldw, video, object, paths, camera). src: video file or folder of
    frames. out_path: .mp4 to write (the track CSV and summary JSON go next to it: <stem>_tracks.csv,
    <stem>_summary.json). propose_every / max_frames / proposer override config video.*. models_: a
    (score_patches, probs_fn) pair from load_models to reuse across calls. progress: optional callable
    progress(i, n) (e.g. a Gradio progress bar).
    GUI options (defaults keep the E7 behaviour): fit 'crop' | 'pad' (to_pipeline_frame); rotate degrees
    clockwise (multiple of 90, applied before fit); cam: lane camera dict instead of cfg['camera'] (e.g.
    an auto vanishing-point camera); fourcc / fallback_fourcc override video.fourcc (open_writer);
    frame_hook(img, frame, i, rows) -> frame: extra drawing on the annotated frame (img = the clean 1280x720
    frame, rows = this frame's track rows), timed as stage 'hook'.
    Returns the summary dict: n_frames, fps, out paths, ms per frame (mean, per stage), track stats.
    Failure is a value: an unreadable frame gives a predict-only step for lanes and tracks and is drawn
    as a grey frame with a note.
    """
    from rsa import lanes
    vc = dict(cfg['video'])
    if propose_every is not None:
        vc['propose_every'] = int(propose_every)
    if proposer is not None:
        vc['proposer'] = proposer
    max_frames = max_frames if max_frames is not None else vc.get('max_frames')
    n_every = max(1, int(vc['propose_every']))
    tc = {k: float(v) if k not in ('max_age', 'min_hits') else int(v) for k, v in vc['track'].items()}
    cam = lanes.load_camera(cfg['camera']) if cam is None else cam
    score, probs_fn = models_ or load_models(cfg, lane_weights, object_weights)
    classes = list(cfg['object']['classes'])
    dev = _torch_device_name(vc.get('device', 'auto'))
    thr, k_ldw = ldw_settings(cfg)
    W = ldw.calibrated_lane_width_px(cfg, cam)
    row = [float(cfg['ldw']['row_y'])]
    wh = cam['topview_wh']
    h_top, w_top = int(wh[1]), int(wh[0])
    H_road, H_inv = lanes.road_homography(cam)
    _, fps, n_total = frame_source(src, max_frames, vc.get('fps', 20))

    stem = os.path.splitext(out_path)[0]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer, fourcc_used = None, None
    if write_video:
        writer, fourcc_used = open_writer(out_path, fps, fourcc or vc.get('fourcc', 'mp4v'), fallback_fourcc)
    lane_track, obj_state, warn = lanes.track_new(), tracking.tracker_new(), ldw.warning_new()
    flow_state = {} if vc.get('flow_arrows', False) else None   # E10 sparse LK arrows (needs cfg flow block); default off
    track_rows, frame_rows, timings = [], [], []
    try:
        for i, raw in enumerate(iter_frames(src, max_frames), start=1):
            t = {}
            t0 = time.perf_counter()
            img = prepare_frame(raw, fit, rotate)
            proposed = False
            if img is None:
                lane_track, _ = lanes.track_step(lane_track, {}, {}, cfg, h_top, w_top)
                obj_state, rows = tracking.tracker_step(obj_state, None, None, tc)
                img = np.full((PIPELINE_WH[1], PIPELINE_WH[0], 3), 64, np.uint8)
                cv2.putText(img, 'unreadable frame', (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            else:
                s = time.perf_counter()
                ev = lanes.lane_evidence(img, cam, cfg, score)
                ctx = lanes.fit_context(ev['fit_mask'], cfg, ev['top_weights'])
                lane_track, _ = lanes.sequence_step(lane_track, ctx, cfg)
                t['lanes'] = (time.perf_counter() - s) * 1000
                dets, probs = None, None
                if (i - 1) % n_every == 0:
                    proposed = True
                    s = time.perf_counter()
                    props = propose(img, vc, cam, probs_fn, classes, dev)
                    t['proposals'] = (time.perf_counter() - s) * 1000
                    s = time.perf_counter()
                    dets = props[['x', 'y', 'width', 'height']].to_numpy(float)
                    from rsa import data
                    crops = np.stack([data.letterbox_crop(img, *b, size=int(cfg['object']['crop']),
                                                          pad=float(cfg['object']['pad'])) for b in dets]) \
                        if len(dets) else np.zeros((0, 64, 64, 3), np.uint8)
                    probs = probs_fn(crops)
                    t['classify'] = (time.perf_counter() - s) * 1000
                s = time.perf_counter()
                obj_state, rows = tracking.tracker_step(obj_state, dets, probs, tc)
                t['tracking'] = (time.perf_counter() - s) * 1000
            ln = lanes.track_lanes(lane_track, cfg, h_top)
            xr = lanes.to_image(ln, H_inv, wh, row)
            off_px, n_sides = ldw.lateral_offset(xr['left'][0], xr['right'][0], float(cfg['ldw']['camera_x']), W)
            off_m = float(ldw.px_to_m(off_px, W, cfg['ldw']['lane_width_m']))
            warn = ldw.warning_step(warn, off_m, thr, k_ldw)
            polys = {sd: lanes.lane_polyline_image(ln[sd], H_inv, wh) for sd in ('left', 'right')}
            s = time.perf_counter()
            frame = draw_frame(img, polys, rows, classes, {'offset_m': off_m, 'warning': warn['on']}, i, proposed)
            if flow_state is not None:
                from rsa import flow
                s_f = time.perf_counter()
                flow_state, frame = flow.video_arrows_step(flow_state, img, cfg, frame)
                t['flow'] = (time.perf_counter() - s_f) * 1000
            if frame_hook is not None:
                s_h = time.perf_counter()
                frame = frame_hook(img, frame, i, rows)
                t['hook'] = (time.perf_counter() - s_h) * 1000
            if writer is not None:
                writer.write(frame)
            t['draw_write'] = (time.perf_counter() - s) * 1000
            t['total'] = (time.perf_counter() - t0) * 1000
            timings.append(t)
            frame_rows.append({'frame': i, 'offset_px': off_px, 'offset_m': off_m, 'lane_sides': n_sides,
                               'warning': warn['on'], 'proposed': proposed, 'n_tracks_shown': len(rows),
                               'ms': t['total']})
            for r in rows:
                track_rows.append({'frame': i, **r, 'label_name': classes[r['label']],
                                   'raw_label_name': None if r['raw_label'] is None else classes[r['raw_label']]})
            if progress is not None:
                progress(i, n_total)
    finally:
        if writer is not None:
            writer.release()

    tracks_csv, frames_csv, summ_json = f'{stem}_tracks.csv', f'{stem}_frames.csv', f'{stem}_summary.json'
    pd.DataFrame(track_rows).to_csv(tracks_csv, index=False)
    pd.DataFrame(frame_rows).to_csv(frames_csv, index=False)
    tstats = track_stats(tracking.all_tracks(obj_state))
    tdf = pd.DataFrame(timings)
    summary = {'src': src, 'out_path': out_path if write_video else None, 'tracks_csv': tracks_csv,
               'frames_csv': frames_csv, 'n_frames': len(timings), 'fps': fps, 'propose_every': n_every,
               'proposer': vc['proposer'], 'proposer_device': dev, 'fourcc': fourcc_used,
               'ms_per_frame': float(tdf['total'].mean()) if len(tdf) else float('nan'),
               'ms_per_frame_median': float(tdf['total'].median()) if len(tdf) else float('nan'),
               'ms_per_stage': {c: float(tdf[c].mean()) for c in tdf.columns} if len(tdf) else {},
               'ldw': {'threshold_m': thr, 'k': k_ldw, 'frames_warning': int(sum(r['warning'] != 0 for r in frame_rows)),
                       'lane_width_px': W},
               'tracks': tstats}
    with open(summ_json, 'w') as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    summary['track_list'] = track_list(tracking.all_tracks(obj_state), classes)
    return summary


# ---------------------------------------------------------------- proxy statistics

def track_list(tracks, classes) -> list[dict]:
    """One dict per track: id, first / last frame, span (frames), n_obs, final label, raw / smoothed labels."""
    out = []
    for t in tracks:
        lab, p = tracking.track_label(t)
        out.append({'track_id': t['id'], 'first_frame': t['first_frame'], 'last_frame': t['last_frame'],
                    'span': t['last_frame'] - t['first_frame'] + 1, 'n_obs': t['n_obs'], 'label': classes[lab],
                    'prob': p, 'raw_labels': [classes[k] for k in t['raw_labels']],
                    'smooth_labels': [classes[k] for k in t['smooth_labels']]})
    return out


def track_stats(tracks, min_obs=2) -> dict:
    """Proxy stats over tracks with >= min_obs observations: counts, span / observation quantiles, label
    flips between consecutive observations before (raw CNN label) and after averaging (track label)."""
    tl = [t for t in tracks if t['n_obs'] >= min_obs]
    raw = [tracking.flip_rate(t['raw_labels']) for t in tl]
    smo = [tracking.flip_rate(t['smooth_labels']) for t in tl]
    pairs = sum(p for _, p in raw)
    spans = np.array([t['last_frame'] - t['first_frame'] + 1 for t in tl], float)
    obs = np.array([t['n_obs'] for t in tl], float)
    return {'n_tracks_all': len(tracks), 'n_tracks': len(tl), 'n_singletons': len(tracks) - len(tl),
            'span_frames': _quant(spans), 'n_obs': _quant(obs), 'obs_pairs': int(pairs),
            'raw_flips': int(sum(f for f, _ in raw)), 'smooth_flips': int(sum(f for f, _ in smo)),
            'raw_flip_rate': (sum(f for f, _ in raw) / pairs) if pairs else float('nan'),
            'smooth_flip_rate': (sum(f for f, _ in smo) / pairs) if pairs else float('nan'),
            'tracks_with_raw_flip': int(sum(f > 0 for f, _ in raw)),
            'tracks_with_smooth_flip': int(sum(f > 0 for f, _ in smo))}


def _quant(v) -> dict:
    if len(v) == 0:
        return {'mean': float('nan'), 'median': float('nan'), 'p10': float('nan'), 'p90': float('nan'), 'max': float('nan')}
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'p10': float(np.percentile(v, 10)),
            'p90': float(np.percentile(v, 90)), 'max': float(v.max())}


def proxy_clips(cfg) -> list[str]:
    """Rule-chosen TuSimple clips (fixed before looking at any result): every video.proxy.every-th clip of
    the sorted split video.proxy.split, starting at the first. Returns clip folder paths."""
    from rsa import data
    pc = cfg['video']['proxy']
    ids = sorted(data.read_splits(cfg['paths']['splits'], 'tusimple')[pc['split']])
    return [os.path.join(cfg['paths']['tusimple_root'], os.path.dirname(i)) for i in ids[::int(pc['every'])]]


def run_proxy(cfg, out_dir='runs/video/proxy', propose_every=None, write_video=True) -> dict:
    """Proxy tracking stats + runtime on proxy_clips(cfg). Resumable: a clip whose summary JSON exists is
    loaded, not rerun. Writes out_dir/<date>_<clip>.mp4 (+ CSV, JSON), out_dir/proxy_summary.{json,md}."""
    pe = int(propose_every or cfg['video']['proxy']['propose_every'])
    out_dir = f'{out_dir}_every{pe}'
    os.makedirs(out_dir, exist_ok=True)
    clips = proxy_clips(cfg)
    models_ = None
    classes = list(cfg['object']['classes'])
    per_clip, tracks_all = [], []
    for j, c in enumerate(clips):
        name = '_'.join(c.rstrip('/').split(os.sep)[-2:])
        out = os.path.join(out_dir, f'{name}.mp4')
        sj = os.path.splitext(out)[0] + '_summary.json'
        tj = os.path.splitext(out)[0] + '_track_list.json'
        if os.path.exists(sj) and os.path.exists(tj):
            with open(sj) as f:
                s = json.load(f)
            with open(tj) as f:
                tl = json.load(f)
        else:
            models_ = models_ or load_models(cfg)
            s = run_video(cfg, c, out, propose_every=pe, models_=models_, write_video=write_video)
            tl = s.pop('track_list')
            with open(tj, 'w') as f:
                json.dump(tl, f)
            log.info('proxy clip %d / %d %s: %.0f ms/frame, %d tracks', j + 1, len(clips), name,
                     s['ms_per_frame'], s['tracks']['n_tracks'])
        per_clip.append({'clip': name, 'n_frames': s['n_frames'], 'ms_per_frame': s['ms_per_frame'],
                         **{f'ms_{k}': v for k, v in s['ms_per_stage'].items()},
                         'n_tracks': s['tracks']['n_tracks'], 'ldw_frames_warning': s['ldw']['frames_warning']})
        tracks_all += tl
    # Aggregate over all tracks of all clips (tracks with >= 2 observations).
    tl = [t for t in tracks_all if t['n_obs'] >= 2]
    rf = [tracking.flip_rate(t['raw_labels']) for t in tl]
    sf = [tracking.flip_rate(t['smooth_labels']) for t in tl]
    pairs = sum(p for _, p in rf)
    spans = np.array([t['span'] for t in tl], float)
    obs = np.array([t['n_obs'] for t in tl], float)
    shown = [t for t in tl if t['label'] != 'background']
    pc = pd.DataFrame(per_clip)
    agg = {'clips': len(clips), 'propose_every': pe, 'frames': int(pc['n_frames'].sum()),
           'tracks_all': len(tracks_all), 'tracks_ge2_obs': len(tl), 'tracks_ge2_obs_vehicle_label': len(shown),
           'span_frames': _quant(spans), 'n_obs': _quant(obs),
           'span_hist': {str(k): int(v) for k, v in zip(*np.unique(spans.astype(int), return_counts=True))},
           'obs_pairs': int(pairs), 'raw_flips': int(sum(f for f, _ in rf)), 'smooth_flips': int(sum(f for f, _ in sf)),
           'raw_flip_rate': sum(f for f, _ in rf) / pairs if pairs else float('nan'),
           'smooth_flip_rate': sum(f for f, _ in sf) / pairs if pairs else float('nan'),
           'tracks_with_raw_flip': int(sum(f > 0 for f, _ in rf)),
           'tracks_with_smooth_flip': int(sum(f > 0 for f, _ in sf)),
           'label_counts': pd.Series([t['label'] for t in tl]).value_counts().to_dict() if tl else {},
           'ms_per_frame_mean': float(np.average(pc['ms_per_frame'], weights=pc['n_frames'])),
           'ms_per_stage_mean': {c[3:]: float(np.average(pc[c].fillna(0), weights=pc['n_frames']))
                                 for c in pc.columns if c.startswith('ms_') and c != 'ms_per_frame'}}
    if pairs:
        from rsa import evaluate
        # Paired per-track difference of flip counts (smooth - raw) per observation pair, bootstrapped over tracks.
        d = np.array([(s_[0] - r_[0]) / r_[1] for r_, s_ in zip(rf, sf) if r_[1]], float)
        agg['flip_rate_diff_per_track_ci'] = evaluate.paired_bootstrap_ci(
            d, cfg['bootstrap']['n_resamples'], cfg.get('seed', 0), cfg['bootstrap']['confidence'])
    from rsa import evaluate
    evaluate.dump_json({'summary': agg, 'per_clip': per_clip}, os.path.join(out_dir, 'proxy_summary.json'))
    pc.to_csv(os.path.join(out_dir, 'proxy_per_clip.csv'), index=False)
    flat = {k: v for k, v in agg.items() if not isinstance(v, dict)}
    md = ['# Proxy tracking statistics (no ground-truth tracks exist; ID switches / MOTA are NOT measurable)\n',
          f"Clips (rule fixed before any result): every {cfg['video']['proxy']['every']}th clip of the sorted "
          f"TuSimple {cfg['video']['proxy']['split']} split, from the first (n = {len(clips)}). Tracks with >= 2 observations are counted; a flip = the label differs between "
          'two consecutive observations of the same track; raw = per-frame CNN label, smooth = argmax of the '
          'mean calibrated probabilities so far.\n',
          evaluate.write_markdown_table(pd.DataFrame([flat])),
          '\nTrack span (frames): ' + json.dumps(agg['span_frames']),
          '\nObservations per track: ' + json.dumps(agg['n_obs']),
          '\nSpan histogram: ' + json.dumps(agg['span_hist']),
          '\nPer-track flip-rate difference smooth - raw (95% bootstrap CI over tracks): '
          + json.dumps(agg.get('flip_rate_diff_per_track_ci', {}), default=str)]
    with open(os.path.join(out_dir, 'proxy_summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    return agg


def benchmark(cfg, out_path='runs/video/runtime.json', every_list=(1, 5, 10), n_clips=5) -> pd.DataFrame:
    """ms per frame of run_video (video written) on the first n_clips proxy clips for each propose_every.
    The first frame of the whole benchmark (detector load) is excluded. Writes out_path (+ .md)."""
    from rsa import evaluate
    models_ = load_models(cfg)
    clips = proxy_clips(cfg)[:int(n_clips)]
    tmp = os.path.join(os.path.dirname(out_path), 'bench')
    run_video(cfg, clips[0], os.path.join(tmp, 'warmup.mp4'), propose_every=1, max_frames=2, models_=models_)
    rows = []
    for pe in every_list:
        ms, stages = [], []
        for c in clips:
            s = run_video(cfg, c, os.path.join(tmp, f'e{pe}.mp4'), propose_every=pe, models_=models_)
            fr = pd.read_csv(s['frames_csv'])
            ms += fr['ms'].tolist()
            stages.append(s['ms_per_stage'])
        st = pd.DataFrame(stages).mean().to_dict()
        rows.append({'propose_every': pe, 'frames': len(ms), 'mean_ms': float(np.mean(ms)),
                     'median_ms': float(np.median(ms)), 'p90_ms': float(np.percentile(ms, 90)),
                     'fps': 1000.0 / float(np.mean(ms)), **{f'stage_{k}_ms': v for k, v in st.items() if k != 'total'}})
    df = pd.DataFrame(rows)
    evaluate.dump_json({'hardware': evaluate.hardware_string(), 'proposer': cfg['video']['proposer'],
                        'device': _torch_device_name(cfg['video'].get('device', 'auto')),
                        'rows': df.to_dict('records')}, out_path)
    evaluate.write_markdown_table(df, os.path.splitext(out_path)[0] + '.md')
    return df
