"""Road Scene Analyzer GUI: drop any road photo and get lanes, classified vehicle boxes, sign
matches and the bird's-eye view with zero clicks. Local only:  .venv/bin/python app.py
(opens http://127.0.0.1:7860; --no-browser for headless runs).

All CV work is done by the existing modules (rsa.pipeline.run, rsa.lanes, rsa.models, rsa.signs,
rsa.proposals); this file only handles input normalization, the camera trapezoid UI, box sources
and display. Results are rendered with rsa.pipeline.export / render_overlay, the same code that
main.py predict uses, so the GUI and the CLI cannot draw different results for the same input.

Box sources (radio "Boxes"):
  * Auto (detector): a pretrained COCO detector PROPOSES vehicle regions (optional step, see
    rsa/proposals.py); OUR object CNN gives the class that is shown and exported.
  * Auto (sliding window): multi-scale windows below the horizon scored by our CNN only.
  * Manual (click): two clicks on the preview per box, or edit the table.

Frames: every coordinate shown or typed in the GUI (boxes, camera points) is in the NORMALIZED
1280x720 frame (the photo after resize + center crop or pad to 16:9), see rsa/gui_helpers.py.

Phase 3 (rsa/distance.py, rsa/gradcam.py, rsa/video.py):
  * Distances: metres only with the calibrated TuSimple camera (unchanged trapezoid AND a photo that
    was already 1280x720); otherwise the table says n/a (uncalibrated camera).
  * Grad-CAM: pick a row of the box table (or the Explain dropdown) to see which crop pixels drove
    OUR CNN's class; same weights, logit bias and temperature as the table.
  * Video tab: rsa.video.run_video (lanes + LDW + proposals, our CNN, tracking) plus optional per-frame
    SIFT signs and distances, written as H.264 (avc1) mp4 so the browser plays it.
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import html
import logging
import os
import tempfile
import time

import cv2

# Local only: no usage analytics sent to gradio servers (must be set before importing gradio).
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
import gradio as gr  # noqa: E402
import numpy as np
import pandas as pd

from rsa import gui_helpers as gh
from rsa import lanes as lanes_mod
from rsa import pipeline
from rsa import proposals as props_mod
from rsa import video as video_mod

log = logging.getLogger('rsa.app')
ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(ROOT, 'configs', 'demo.yaml')
CUSTOM_CAMERA = os.path.join(ROOT, 'configs', 'camera_custom.yaml')
SAMPLES_DIR = os.path.join(ROOT, 'samples')
DEMO_REFS = os.path.join(ROOT, 'annotations', 'ref_signs', 'demo')
DISPLAY_WH = (960, 540)  # preview size sent to the browser; clicks are mapped back to 1280x720
BOX_HEADERS = ['x', 'y', 'width', 'height']
TABLE_COLS = ['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score', 'predicted_class', 'score', 'distance',
              'status']
GAP_COL = 'gap_to_vehicle_ahead'   # added after 'distance' only when the "Gap to car ahead" box is ticked
NO_CALIB = 'n/a (uncalibrated camera)'
CALIB_TOL_PX = 0.5   # slider values are rounded to 0.1 px; anything farther from the yaml is a changed camera
VIDEO_MS_PER_FRAME = 115  # measured mean of video.run_video on this Mac (runs/E7 runtime), for the time note
BOX_MODES = [('Auto (detector)', 'detector'), ('Auto (sliding window)', 'sliding'), ('Manual (click)', 'manual')]
BG_COLOR = (150, 150, 150)  # dim gray for boxes our CNN rejected as background


def _abs(p):
    """Config paths are relative to the project root; make them work from any cwd."""
    return p if not p or os.path.isabs(p) else os.path.join(ROOT, p)


# ---------------------------------------------------------------- defaults from the config files

BASE_CFG = pipeline.load_config(DEFAULT_CONFIG)
BASE_CAM = lanes_mod.load_camera(_abs(BASE_CFG['camera']))
TOPVIEW_WH = tuple(BASE_CAM['topview_wh'])
DEFAULT_PARAMS = gh.params_from_camera(BASE_CAM)  # sliders start on camera_tusimple.yaml exactly
SAMPLE_BOXES = pd.read_csv(os.path.join(SAMPLES_DIR, 'boxes.csv')) if os.path.exists(
    os.path.join(SAMPLES_DIR, 'boxes.csv')) else pd.DataFrame(columns=['image_id'] + BOX_HEADERS)


# ---------------------------------------------------------------- cached model loading

_SEAM_CACHE: dict = {}
_REF_CACHE: dict = {}
_PROP_CACHE: dict = {}  # last detector proposals per (image hash, settings): toggles do not rerun it


def _cached(key, loader):
    """Load once per key. The key includes the file mtime, so weights rewritten by a training
    run that finishes while the GUI is open are picked up on the next Analyze."""
    if key not in _SEAM_CACHE:
        _SEAM_CACHE[key] = loader()
    return _SEAM_CACHE[key]


def get_seams(lane_w, obj_w, device, object_model):
    """(score_patches, classify_crops, notes). Missing weights fall back to the dummy seams of
    rsa.pipeline, with a visible note, so the GUI always produces a result."""
    notes = []
    lane_w, obj_w = _abs(lane_w), _abs(obj_w)
    if lane_w and os.path.exists(lane_w):
        from rsa import models
        score = _cached(('lane', lane_w, os.path.getmtime(lane_w), device),
                        lambda: models.make_patch_scorer(lane_w, models.get_device(device)))
    else:
        score = pipeline.dummy_patch_scorer
        notes.append(f'Lane CNN weights not found ({lane_w}): the CNN filter uses the all-ones dummy, '
                     'so it equals the classical result.')
    if obj_w and os.path.exists(obj_w):
        from rsa import models
        classify = _cached(('obj', obj_w, os.path.getmtime(obj_w), device, object_model),
                           lambda: models.make_crop_classifier(obj_w, models.get_device(device), object_model,
                                                                       logit_bias='auto', temperature='auto'))
    else:
        classify = pipeline.dummy_crop_classifier
        notes.append(f'Object CNN weights not found ({obj_w}): dummy classifier, every box is "car" with score 0.')
    return score, classify, notes


def get_refs(ref_dir, cfg):
    """SIFT references, computed once per folder (SIFT on references is the slow part of signs)."""
    ref_dir = _abs(ref_dir)
    if not ref_dir or not os.path.isdir(ref_dir):
        return None
    files = sorted(glob.glob(os.path.join(ref_dir, '*.png')) + glob.glob(os.path.join(ref_dir, '*.jpg')))
    if not files:
        return None
    key = (ref_dir, tuple((f, os.path.getmtime(f)) for f in files))
    if key not in _REF_CACHE:
        from rsa import signs
        sc = cfg['sign']
        kw = {'max_side': sc['max_ref_side']} if 'max_ref_side' in sc else {}
        _REF_CACHE[key] = signs.load_references(ref_dir, sc.get('nfeatures', 2000), **kw)
    return _REF_CACHE[key]


def torch_device_name(device) -> str:
    from rsa import models
    return str(models.get_device(device))


_EXPLAIN_CACHE: dict = {}
_VIDEO_MODELS: dict = {}
_DIST_CAMERA: dict = {}


def get_explainer(obj_w):
    """(model, logit bias list or None, temperature or None) for Grad-CAM, loaded once per weights file.
    Same 'auto' bias and temperature files as get_seams, so the explained class and probability are the
    ones in the box table. CPU always (Grad-CAM on one 64x64 crop takes a few ms)."""
    obj_w = _abs(obj_w)
    if not obj_w or not os.path.exists(obj_w):
        return None
    key = (obj_w, os.path.getmtime(obj_w))
    if key not in _EXPLAIN_CACHE:
        from rsa import gradcam
        model, bias, temp = gradcam.load_explainer(obj_w, 'cpu', 'auto', 'auto')
        _EXPLAIN_CACHE[key] = (model, None if bias is None else np.asarray(bias, float).tolist(),
                               None if temp is None else float(temp))
    return _EXPLAIN_CACHE[key]


def get_video_models(cfg, lane_w, obj_w):
    """video.load_models once per weights pair (mtime in the key, like get_seams)."""
    lw, ow = _abs(lane_w), _abs(obj_w)
    for p in (lw, ow):
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f'video mode needs trained weights; not found: {p}')
    key = (lw, os.path.getmtime(lw), ow, os.path.getmtime(ow), str(cfg.get('device')))
    if key not in _VIDEO_MODELS:
        _VIDEO_MODELS.clear()
        _VIDEO_MODELS[key] = video_mod.load_models(cfg, lw, ow)
    return _VIDEO_MODELS[key]


def distance_cfg(cfg):
    """The config whose distance block is used: the chosen one, or demo.yaml when it has none (E1 to E7)."""
    return cfg if 'distance' in cfg else BASE_CFG


def distance_camera(cfg):
    """distance.build_camera for the calibrated TuSimple camera (configs/camera_tusimple.yaml), cached."""
    from rsa import distance
    dc = distance_cfg(cfg)
    key = (_abs(dc['camera']), repr(dc['distance'].get('calib')), dc['distance'].get('focal_px'))
    if key not in _DIST_CAMERA:
        c = copy.deepcopy(dc)
        c['camera'] = _abs(c['camera'])
        _DIST_CAMERA[key] = distance.build_camera(c)
    return _DIST_CAMERA[key]


def camera_is_calibrated(src_wh, params, cam_label) -> bool:
    """Metres are only meaningful with the camera they were calibrated for (runs/E8): the TuSimple
    trapezoid unchanged (sliders within CALIB_TOL_PX of camera_tusimple.yaml, no auto camera) AND an
    image that was already the 1280x720 pipeline size (no resize, crop or pad changed the pixels)."""
    if src_wh is None or tuple(int(v) for v in src_wh) != gh.PIPELINE_WH or cam_label != 'slider':
        return False
    p = gh.sanitize_params(params)
    return all(abs(p[k] - DEFAULT_PARAMS[k]) <= CALIB_TOL_PX for k in gh.PARAM_KEYS)


HORIZON_TOL_PX = 30.0  # TuSimple frames: auto VP row within about 20 px of the camera's; BDD100K frames 33 to 290 px off


def horizon_mismatch(imgs) -> tuple[bool, float | None]:
    """A 1280x720 frame from ANOTHER camera passes the size test, so the horizon is checked too: the median
    auto vanishing-point row (Canny + Hough, gui_helpers) over imgs must be within HORIZON_TOL_PX of the
    TuSimple camera's. Measured on 24 TuSimple test frames (0 flagged) and 11 BDD100K frames with a VP
    (11 flagged). No VP found: (True, None), the camera cannot be confirmed, so no metres (1 of 25 TuSimple
    frames had no VP; video mode tries 3 probe frames)."""
    ys = [v[1] for v in (gh.estimate_vanishing_point(im) for im in imgs) if v is not None]
    if not ys:
        return True, None
    vy = float(np.median(ys))
    return abs(vy - DEFAULT_PARAMS['vp_y']) > HORIZON_TOL_PX, vy


def horizon_note(vy) -> str:
    if vy is None:
        return 'no vanishing point was found, so the camera cannot be confirmed as the TuSimple one'
    return (f"the horizon (vanishing point row {vy:.0f}) is not the TuSimple camera's "
            f"({DEFAULT_PARAMS['vp_y']:.0f}), so this is another camera")


def box_distances(boxes_df, labels, cfg, image_wh):
    """distance.estimate_distances for vehicle boxes (x, y, width, height columns) with the TuSimple camera."""
    from rsa import distance
    if boxes_df is None or len(boxes_df) == 0:
        return []
    return distance.estimate_distances(boxes_df, list(labels), distance_cfg(cfg), distance_camera(cfg),
                                       image_wh=image_wh)


MAX_SHOWN_M = 150.0  # beyond this a few px of box error moves the estimate by tens of metres: show '>150 m'


def dist_label(d) -> str:
    """distance.distance_label, capped at MAX_SHOWN_M (far boxes near the horizon are not meaningful in metres)."""
    from rsa import distance
    if np.isfinite(d.get('distance_m', np.nan)) and d['distance_m'] > MAX_SHOWN_M:
        return f'>{MAX_SHOWN_M:.0f} m'
    return distance.distance_label(d)


def distance_text(d) -> str:
    """Table text for one estimate: '23 m (ground plane)', '~41 m* (size prior)' or 'n/a (flags)'."""
    lab = dist_label(d)
    if lab:
        return f"{lab} ({d['method'].replace('_', ' ')})"
    return 'n/a (' + (', '.join(f.replace('_', ' ') for f in d.get('flags', [])) or 'no estimate') + ')'


def gap_text(g) -> str:
    """Table text for one distance.lead_gaps dict."""
    from rsa import distance
    if np.isfinite(g.get('gap_m', np.nan)):
        return distance.gap_label(g)
    if g.get('lane') is None:
        return 'n/a (no ground-plane position within 80 m)'
    if g.get('overlap'):
        return 'n/a (overlaps the box ahead)'
    return 'none ahead in this lane'


def join_labels(*parts) -> str:
    return ', '.join(p for p in parts if p)


def draw_distance_label(img, box, text, color=(255, 255, 255)):
    """Small dark label just below a box (inside the image), e.g. '23 m'."""
    if not text:
        return img
    x, y, w, h = (int(round(float(v))) for v in box)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    H, W = img.shape[:2]
    lx = min(max(0, x), max(0, W - tw - 6))
    ly = y + h + 2 if y + h + th + base + 6 < H else max(0, y + h - th - base - 6)
    cv2.rectangle(img, (lx, ly), (lx + tw + 6, ly + th + base + 4), (20, 20, 20), -1)
    cv2.putText(img, text, (lx + 3, ly + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- small conversions

def params_from_values(vals) -> dict:
    return dict(zip(gh.PARAM_KEYS, (float(v) for v in vals)))


def boxes_list(df) -> list:
    """Editable table -> list of (x, y, w, h). Blank or non-numeric rows are ignored."""
    if df is None:
        return []
    d = pd.DataFrame(df).copy()
    if d.empty:
        return []
    d = d.iloc[:, :4]
    d.columns = BOX_HEADERS
    d = d.apply(pd.to_numeric, errors='coerce').dropna()
    return [tuple(float(v) for v in r) for r in d.itertuples(index=False)]


def boxes_frame(boxes) -> pd.DataFrame:
    """Always float columns: the Dataframe component is declared datatype='number'."""
    return pd.DataFrame([[round(float(v), 1) for v in b] for b in boxes], columns=BOX_HEADERS, dtype=float)


def to_rgb(img_bgr):
    return None if img_bgr is None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preview(img, params, boxes, pending=None, cam=None):
    """Downscaled RGB preview with the trapezoid, VP, boxes and a pending first click.
    cam overrides the slider camera (used to show the auto-estimated camera Analyze picked)."""
    if img is None:
        return None
    p = gh.sanitize_params(params) if cam is None else gh.params_from_camera(cam)
    cam = gh.camera_from_params(p, gh.PIPELINE_WH, TOPVIEW_WH) if cam is None else cam
    drawn = gh.draw_trapezoid(img, cam, vp=(p['vp_x'], p['vp_y']), boxes=boxes, pending=pending)
    return to_rgb(cv2.resize(drawn, DISPLAY_WH, interpolation=cv2.INTER_AREA))


def badge(kind, text):
    """Colored status line. kind: ok | warn | bad | info."""
    colors = {'ok': ('#e7f6ee', '#17663a'), 'warn': ('#fff6e0', '#8a5a00'),
              'bad': ('#fdecec', '#9b1c1c'), 'info': ('#eaf2fb', '#1d4f8a')}
    bg, fg = colors[kind]
    return (f'<div class="rsa-badge" style="background:{bg};color:{fg};">{text}</div>')


def geometry_note(params):
    p = gh.sanitize_params(params)
    return (f"Vanishing point ({p['vp_x']:.0f}, {p['vp_y']:.0f}); trapezoid rows {p['top_y']:.0f} to "
            f"{p['bottom_y']:.0f}; derived top width {gh.trapezoid_top_width(p):.0f} px. "
            'The sides always pass through the vanishing point, so straight lanes stay parallel in the top view.')


def placeholder(text, wh=(640, 360)):
    """Gray RGB image with a centered message. Used instead of None so a stage panel never looks
    empty or broken when a stage legitimately has nothing to show."""
    out = np.full((wh[1], wh[0], 3), 60, np.uint8)
    lines = text.split('\n')
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y = wh[1] // 2 + (i - len(lines) / 2) * 32 + th
        cv2.putText(out, line, ((wh[0] - tw) // 2, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2,
                    cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- event handlers

def rotate_bgr(img, deg):
    """Rotate by a multiple of 90 degrees, clockwise positive. Exact (np.rot90, no resampling), so
    a sideways phone photo becomes upright before it is fitted to 1280x720."""
    k = (int(deg) // 90) % 4
    return img if k == 0 else np.ascontiguousarray(np.rot90(img, -k))


def load_image_wh(path, mode, rot=0):
    """Read (EXIF-aware), rotate by rot degrees clockwise, normalize to 1280x720.
    Returns (image BGR or None, message, (w, h) of the photo after rotation, before normalization)."""
    if not path:
        return None, '', None
    img = rotate_bgr(gh.load_image_bgr(path), rot or 0)
    h, w = img.shape[:2]
    norm = gh.normalize_image(img, gh.PIPELINE_WH, mode=mode)
    msg = f'Loaded {w}x{h}' + ('' if (w, h) == gh.PIPELINE_WH else
                               f', {"center-cropped" if mode == "crop" else "padded"} to 1280x720')
    return norm, msg, (int(w), int(h))


def on_upload(path, mode, rot, *vals):
    """Outputs: normalized image, clicks, box table, preview, hint, original (w, h) (for distances)."""
    img, msg, wh = load_image_wh(path, mode, rot)
    if img is not None and rot:
        msg += f', rotated {int(rot)} deg clockwise'
    hint = badge('info', html.escape(msg) + '. Analyzing automatically...') if img is not None else ''
    return img, [], boxes_frame([]), preview(img, params_from_values(vals), []), hint, wh


def on_redraw(img, clicks, df, *vals):
    _, pending = gh.boxes_from_clicks(clicks or [])
    return preview(img, params_from_values(vals), boxes_list(df), pending), geometry_note(params_from_values(vals))


def on_click(img, clicks, df, vp_x, vp_y, top_y, bottom_y, bottom_cx, bottom_w, evt: gr.SelectData):
    """Two clicks = one box. evt.index is in preview pixels; map back to the 1280x720 frame.

    The slider values are named parameters on purpose. Gradio injects the SelectData argument by
    position (the index of the annotated parameter); after a *vals catch-all the parameter is
    keyword-only, Gradio never fills it and every click failed with "missing 1 required
    keyword-only argument: 'evt'" (the red Error badge on the preview and the box table).
    A finished box switches the Boxes radio to Manual, so Analyze uses the clicked boxes.
    """
    vals = (vp_x, vp_y, top_y, bottom_y, bottom_cx, bottom_w)
    if img is None or evt is None or evt.index is None:
        return clicks, df, gr.update(), gr.update()
    xy = gh.display_to_image_coords(evt.index[:2], DISPLAY_WH, gh.PIPELINE_WH)
    clicks = list(clicks or []) + [xy]
    boxes = boxes_list(df)
    new, pending = gh.boxes_from_clicks(clicks)
    mode = gr.update()
    if new:
        boxes += new
        clicks = []  # pair consumed; table now owns the box (it stays editable)
        mode = 'manual'
    return clicks, boxes_frame(boxes), preview(img, params_from_values(vals), boxes, pending), mode


def on_clear_boxes(img, *vals):
    return [], boxes_frame([]), preview(img, params_from_values(vals), [])


def on_auto(img, *vals):
    """Estimate the VP and move the trapezoid to it; keep the sliders on failure."""
    if img is None:
        return (*[gr.update()] * len(gh.PARAM_KEYS), badge('warn', 'Upload an image first.'))
    vp = gh.estimate_vanishing_point(img)
    if vp is None:
        return (*[gr.update()] * len(gh.PARAM_KEYS),
                badge('warn', 'Auto-estimate found no consistent pair of left and right lane lines; '
                      'the trapezoid was left unchanged. Align it by hand with the sliders.'))
    p = gh.params_for_new_vp(DEFAULT_PARAMS, vp)
    return (*[round(p[k], 1) for k in gh.PARAM_KEYS],
            badge('ok', f'Vanishing point estimated at ({vp[0]:.0f}, {vp[1]:.0f}). Check that the yellow '
                  'trapezoid sides follow the lane lines; fine-tune if needed.'))


def on_reset_camera():
    return tuple(round(DEFAULT_PARAMS[k], 1) for k in gh.PARAM_KEYS)


def on_save_camera(*vals):
    cam = gh.camera_from_params(params_from_values(vals), gh.PIPELINE_WH, TOPVIEW_WH)
    with open(CUSTOM_CAMERA, 'w') as f:
        f.write(gh.camera_yaml_text(cam, note=geometry_note(params_from_values(vals))))
    return badge('ok', f'Saved {os.path.relpath(CUSTOM_CAMERA, ROOT)}. Reuse it for this phone and mounting '
                 'via the camera key of a config.')


def stage_images(img, cam, cfg, score):
    """Candidate mask (image), top-view mask before / after the CNN patch filter, patch score map.
    One extra rsa.lanes.run_lanes call with the filter on (tens of ms plus one CNN batch).
    Never returns None for a panel: an empty stage gets a placeholder that says why."""
    c = copy.deepcopy(cfg)
    c['lane']['patch_filter'] = True
    res = lanes_mod.run_lanes(img, cam, c, score_patches=score)
    cand = img.copy()
    cand[res['mask'] > 0] = (0, 0, 255)

    def tint(top, m):
        out = top.copy()
        if m is not None:
            out[m > 0] = (0, 0, 255)
        return to_rgb(out)
    patch = res['info'].get('patch') or {}
    smap = patch.get('score_map')
    n_cand = int((res['top_mask'] > 0).sum())
    score_img = (to_rgb(gh.score_map_image(smap)) if smap is not None else
                 placeholder(f'No patch was scored\n({n_cand} candidate px in the top view)'))
    return (to_rgb(cand), tint(res['top_img'], res['top_mask']),
            tint(res['top_img'], res.get('top_mask_filtered')), score_img)


def choose_camera(img, slider_cam, cfg, score, use_cnn, timings):
    """Pick the camera for the lane path. Returns (cam, label, vp or None).

    The slider camera (TuSimple trapezoid by default) is tried first. When it does not give both
    lane boundaries, the Auto-estimate vanishing point camera is tried once (Canny + Hough
    consensus, rsa.gui_helpers.estimate_vanishing_point) and used only if IT gives both, so a
    wrong estimate never replaces a partial result silently. Both runs are lane-only (no boxes,
    no signs), so the extra cost is one lane pass.
    """
    t0 = time.perf_counter()
    sp = score if use_cnn else None
    first = pipeline.run(img, 'cam_check', None, slider_cam, cfg, score_patches=sp)
    timings['gui.camera_check'] = (time.perf_counter() - t0) * 1000
    if first.lane_status == 'ok':
        return slider_cam, 'slider', None
    t1 = time.perf_counter()
    vp = gh.estimate_vanishing_point(img)
    if vp is None:
        timings['gui.camera_auto_vp'] = (time.perf_counter() - t1) * 1000
        return slider_cam, 'slider_failed_no_vp', None
    p = gh.params_for_new_vp(DEFAULT_PARAMS, vp)
    auto_cam = gh.camera_from_params(p, gh.PIPELINE_WH, TOPVIEW_WH)
    second = pipeline.run(img, 'cam_check', None, auto_cam, cfg, score_patches=sp)
    timings['gui.camera_auto_vp'] = (time.perf_counter() - t1) * 1000
    if second.lane_status == 'ok':
        return auto_cam, 'auto', vp
    return slider_cam, 'both_failed', vp


def _image_key(img):
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def get_proposals(img, box_mode, classify, cam, cfg, det_thr, sw_thr, min_side, device, timings):
    """Auto box proposals for the current mode. Returns (DataFrame PROPOSAL_COLS, note or '')."""
    t0 = time.perf_counter()
    if box_mode == 'detector':
        dev = torch_device_name(device)
        key = (_image_key(img), float(det_thr), float(min_side), dev)
        if key not in _PROP_CACHE:
            if len(_PROP_CACHE) > 16:
                _PROP_CACHE.clear()
            _PROP_CACHE[key] = props_mod.clean_proposals(  # drop own-hood boxes and part duplicates (GUI only)
                props_mod.detector_proposals(img, float(det_thr), float(min_side), dev), (img.shape[1], img.shape[0]))
        out = _PROP_CACHE[key].copy()
        timings['gui.proposals.detector'] = (time.perf_counter() - t0) * 1000
        return out, ''
    oc = cfg['object']
    out = props_mod.sliding_window_proposals(img, classify, cam, score_thr=float(sw_thr), crop=int(oc.get('crop', 64)),
                                             pad=float(oc.get('pad', 0.10)), classes=tuple(oc['classes']))
    timings['gui.proposals.sliding_window'] = (time.perf_counter() - t0) * 1000
    note = '' if classify is not pipeline.dummy_crop_classifier else \
        'Sliding window needs the object CNN weights; the dummy classifier gives no confident windows.'
    return out, note


def _draw_background_boxes(overlay, bg_rows):
    """Thin dim boxes for proposals our CNN rejected as background (visible, clearly not a vehicle)."""
    for r in bg_rows.itertuples():
        x, y, w, h = (int(round(float(v))) for v in (r.x, r.y, r.width, r.height))
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), BG_COLOR, 1, cv2.LINE_AA)
        cv2.putText(overlay, f'bg {float(r.score):.2f}', (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    BG_COLOR, 1, cv2.LINE_AA)
    return overlay


def analyze(img, df, use_lanes, use_objects, use_signs, use_cnn, show_stages,
            cfg_path, lane_w, obj_w, refs_dir, device,
            box_mode, hide_bg, det_thr, sw_thr, min_side, *vals):
    """Run rsa.pipeline.run on the normalized image and render with rsa.pipeline.export.

    Outputs (in order): overlay, top view, status HTML, box table, sign table, timings table,
    download files, 4 stage images, the editable box table, the preview, the camera used.
    The original photo size is unknown here, so distances show n/a; the GUI calls analyze_ui.
    """
    return _analyze(img, None, df, use_lanes, use_objects, use_signs, use_cnn, show_stages, cfg_path, lane_w, obj_w,
                    refs_dir, device, box_mode, hide_bg, det_thr, sw_thr, min_side, *vals)[:14]


def analyze_ui(img, src_wh, df, *rest, show_gaps=False):
    """analyze plus the phase 3 outputs: Explain dropdown, Grad-CAM image, Grad-CAM caption, explain state.
    src_wh: (w, h) of the photo before normalization (from on_upload), needed for the distance rule.
    show_gaps: add the gap to the vehicle ahead (labels, table column, status line)."""
    return _analyze(img, src_wh, df, *rest, show_gaps=show_gaps)


def analyze_ui_g(show_gaps, *args):
    """UI entry: the "Gap to car ahead" checkbox first, then the analyze_ui inputs."""
    return analyze_ui(*args, show_gaps=bool(show_gaps))


def _explain_outputs(img, ex, obj_w, idx=None):
    """(dropdown update, Grad-CAM image, caption) for the row idx of the explain state (None = default row)."""
    choices = [(c, i) for c, i in ex.get('choices', [])]
    if not choices:
        return (gr.update(choices=[], value=None),
                placeholder('No classified box to explain.\nRun Analyze with Objects on.'),
                'Grad-CAM shows which pixels of a box crop drove our CNN; it appears once a box is classified.')
    if idx is None:
        idx = ex.get('default', choices[0][1])
    image, cap = explain_row(img, ex, idx, obj_w)
    return gr.update(choices=choices, value=idx), image, cap


def explain_row(img, ex, idx, obj_w):
    """Grad-CAM of OUR object CNN for row idx: (RGB panel: letterboxed crop | overlay, Markdown caption).
    The class and probability come from gradcam.explain_box with the table's weights, 'auto' logit bias and
    temperature (rsa.models.make_crop_classifier settings), so they equal the table row."""
    from rsa import data, gradcam
    if img is None or idx is None or idx not in ex.get('rows', {}):
        return placeholder('Pick a box to explain.'), ''
    row = ex['rows'][idx]
    exp = get_explainer(obj_w)
    if exp is None:
        return (placeholder('Object CNN weights not found:\nGrad-CAM needs the trained model.'),
                'Grad-CAM needs the trained object CNN weights.')
    model, bias, temp = exp
    crop_px, pad = int(ex.get('crop', 64)), float(ex.get('pad', 0.10))
    t0 = time.perf_counter()
    ov, info = gradcam.explain_box(model, img, row['box'], crop=crop_px, pad=pad, logit_bias=bias,
                                   temperature=temp, size=256, return_info=True)
    ms = (time.perf_counter() - t0) * 1000
    crop = data.letterbox_crop(img, *[float(v) for v in row['box']], size=crop_px, pad=pad)
    crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_NEAREST)
    panel = np.full((256 + 28, 256 * 2 + 8, 3), 255, np.uint8)
    panel[28:, :256] = crop
    panel[28:, 264:] = ov
    for x, t in ((4, 'input crop 64x64'), (268, 'Grad-CAM (red = evidence)')):
        cv2.putText(panel, t, (x, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    cap = (f"**Box {idx + 1}: {info['class_name']}, p = {info['prob']:.3f}** (calibrated probability, the same "
           f"weights, logit bias and temperature as the box table; table says {row['label']} {row['score']:.3f}). "
           'How to read it: red and yellow areas are the crop pixels that pushed our CNN most toward this '
           'class, blue areas mattered little; a good map sits on the vehicle body, not on road or sky. '
           f'({ms:.0f} ms, layer {gradcam.DEFAULT_LAYER.get(type(model).__name__, "default")})')
    return to_rgb(panel), cap


def on_explain(img, ex, idx, obj_w):
    """Explain dropdown changed by the user."""
    if not ex or idx is None:
        return placeholder('Pick a box to explain.'), ''
    return explain_row(img, ex, int(idx), obj_w)


def on_box_select(img, ex, obj_w, evt: gr.SelectData):
    """A click on a row of the result box table explains that box (row index = table index)."""
    if not ex or evt is None or evt.index is None:
        return gr.update(), gr.update(), gr.update()
    r = int(evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index)
    if r not in ex.get('rows', {}):
        return gr.update(), placeholder(f'Row {r + 1} was not classified\n(no Grad-CAM).'), ''
    image, cap = explain_row(img, ex, r, obj_w)
    return gr.update(value=r), image, cap


def _analyze(img, src_wh, df, use_lanes, use_objects, use_signs, use_cnn, show_stages,
             cfg_path, lane_w, obj_w, refs_dir, device,
             box_mode, hide_bg, det_thr, sw_thr, min_side, *vals, show_gaps=False):
    """Shared body of analyze / analyze_ui: the 14 analyze outputs followed by the explain dropdown,
    Grad-CAM image, Grad-CAM caption and explain state."""
    t_gui = time.perf_counter()
    if img is None:
        return (None, None, badge('warn', 'Upload a road photo or click one of the examples first.'),
                None, None, None, None, None, None, None, None, gr.update(), gr.update(), None,
                gr.update(choices=[], value=None), None, '', {})
    cfg = copy.deepcopy(pipeline.load_config(_abs(cfg_path) or DEFAULT_CONFIG))
    cfg['lane']['patch_filter'] = bool(use_cnn)
    params = params_from_values(vals)
    slider_cam = gh.camera_from_params(params, gh.PIPELINE_WH, TOPVIEW_WH)
    obj_model = (cfg.get('demo') or {}).get('object_model')
    score, classify, notes = get_seams(lane_w, obj_w, device, obj_model)
    timings_gui: dict = {}
    lines = []

    # ---- camera: slider first, auto vanishing point once as fallback
    cam, cam_label, vp = (slider_cam, 'slider', None)
    if use_lanes:
        cam, cam_label, vp = choose_camera(img, slider_cam, cfg, score, use_cnn, timings_gui)

    # ---- boxes
    props, box_rows = None, []
    if use_objects and box_mode in ('detector', 'sliding'):
        try:
            props, note = get_proposals(img, box_mode, classify, cam, cfg, det_thr, sw_thr, min_side, device,
                                        timings_gui)
            if note:
                notes.append(note)
            box_rows = [tuple(r) for r in props[BOX_HEADERS].itertuples(index=False)]
        except Exception as e:  # e.g. detector weights missing offline: say so, keep the rest running
            log.exception('auto proposals failed')
            notes.append(f'Automatic boxes failed ({type(e).__name__}: {e}); use Manual (click) boxes.')
            props = None
    elif use_objects:
        box_rows = boxes_list(df)
    box_df = (pd.DataFrame([('gui_image', *b) for b in box_rows], columns=pipeline.BOX_COLS)
              if box_rows else None)
    refs = get_refs(refs_dir, cfg) if use_signs else None

    fr = pipeline.run(img, 'gui_image', box_df, cam, cfg, score_patches=score if use_cnn else None,
                      classify_crops=classify, refs=refs)
    if not use_lanes:
        # The lane path is cheap and always runs inside pipeline.run; hiding it here only changes
        # what is drawn, and the status says so instead of pretending lanes were found.
        fr.lane_polylines = {s: None for s in pipeline.SIDES}
        fr.lanes = {s: None for s in pipeline.SIDES}
        fr.lane_status = 'hidden'
    out_dir = tempfile.mkdtemp(prefix='rsa_gui_')
    paths = pipeline.export(fr, img, out_dir)  # JSON and CSV keep every box, background included
    top = cv2.imread(paths['topview'])

    # Overlay for display: background-class boxes are either hidden or drawn thin and dim, so the
    # vehicles stand out; the exported CSV still lists them.
    is_bg = ((fr.boxes['status'] == 'processed') & (fr.boxes['predicted_class'] == 'background')
             if len(fr.boxes) else pd.Series(dtype=bool))
    fr_vis = copy.copy(fr)
    fr_vis.boxes = fr.boxes[~is_bg] if len(fr.boxes) else fr.boxes
    overlay = pipeline.render_overlay(fr_vis, img)
    if len(fr.boxes) and not hide_bg:
        overlay = _draw_background_boxes(overlay, fr.boxes[is_bg])

    # ---- distances (rsa/distance.py): metres only with the calibrated TuSimple camera
    calibrated = camera_is_calibrated(src_wh, params, cam_label)
    horizon_off, horizon_y = horizon_mismatch([img]) if calibrated else (False, None)
    calibrated = calibrated and not horizon_off
    is_veh = ((fr.boxes['status'] == 'processed') & ~is_bg).values if len(fr.boxes) else np.zeros(0, bool)
    dist_col = ['' for _ in range(len(fr.boxes))]
    gap_col = ['' for _ in range(len(fr.boxes))]
    n_metres, lead_txt = 0, ''
    if len(fr.boxes) and is_veh.any():
        veh = fr.boxes[is_veh]
        if calibrated:
            t_d = time.perf_counter()
            try:
                dists = box_distances(veh, veh['predicted_class'].astype(str), cfg, src_wh)
            except Exception as e:  # never lose the rest of the result over the distance step
                log.exception('distance estimate failed')
                notes.append(f'Distance estimate failed ({type(e).__name__}: {e}).')
                dists = [{'distance_m': np.nan, 'method': 'none', 'flags': ['failed']}] * len(veh)
            timings_gui['gui.distances'] = (time.perf_counter() - t_d) * 1000
            from rsa import distance as distance_mod
            gaps = (distance_mod.lead_gaps(dists, list(veh['predicted_class'].astype(str)), distance_cfg(cfg))
                    if show_gaps else [{'gap_m': np.nan, 'lane': None, 'lead': False}] * len(dists))
            for j, (pos, r) in enumerate(zip(np.flatnonzero(is_veh), veh.itertuples())):
                dist_col[pos] = distance_text(dists[j])
                gap_col[pos] = gap_text(gaps[j])
                lab = dist_label(dists[j])
                n_metres += bool(lab)
                draw_distance_label(overlay, (r.x, r.y, r.width, r.height), join_labels(lab, distance_mod.gap_label(gaps[j])))
                if gaps[j]['lead'] and lab:
                    lead_txt = f'nearest vehicle in your lane: {lab} ahead'
        else:
            for pos in np.flatnonzero(is_veh):
                dist_col[pos] = NO_CALIB

    # ---- status lines
    if not use_lanes:
        lines.append(badge('info', 'Lanes: hidden (Lanes switched off).'))
    else:
        cam_txt = {'slider': 'camera: slider trapezoid (TuSimple by default)',
                   'auto': (f'camera: auto-estimated vanishing point ({vp[0]:.0f}, {vp[1]:.0f}), used because '
                            'the slider trapezoid did not give both boundaries' if vp else ''),
                   'slider_failed_no_vp': 'camera: slider trapezoid; the auto vanishing point estimate '
                                          'found no consistent lane lines',
                   'both_failed': ('camera: slider trapezoid; the auto vanishing point camera '
                                   + (f'({vp[0]:.0f}, {vp[1]:.0f}) ' if vp else '') + 'was tried too and also '
                                   'did not give both boundaries')}[cam_label]
        if fr.lane_status == 'ok':
            mode = 'CNN-filtered candidates' if use_cnn else 'classical candidates'
            lines.append(badge('ok', f'Lanes: both ego-lane boundaries found ({mode}; {cam_txt}).'))
        elif fr.lane_status == 'insufficient_evidence':
            found = [s for s in pipeline.SIDES if fr.lanes.get(s) is not None]
            side = f' Only the {found[0]} boundary was found.' if found else ' No boundary was found.'
            lines.append(badge('warn', 'Lanes: insufficient evidence.' + side + f' ({cam_txt}.) Likely causes: no '
                               'visible painted markings, a curving road, or a camera far from the TuSimple '
                               'mounting; align the yellow trapezoid in "Advanced: road geometry".'))
        else:
            err = fr.info.get('errors', {}).get('lanes', '')
            lines.append(badge('bad', f'Lanes: {html.escape(fr.lane_status)} {html.escape(err)}'))

    n_bg = int(is_bg.sum()) if len(fr.boxes) else 0
    if not use_objects:
        lines.append(badge('info', 'Objects: switched off.'))
    elif box_mode == 'manual' and not box_rows:
        lines.append(badge('info', 'Objects (manual): no boxes yet. Click two opposite corners of a vehicle on the '
                           'preview to add a box, or switch Boxes to an Auto mode.'))
    elif not box_rows:
        src = 'detector' if box_mode == 'detector' else 'sliding window'
        lines.append(badge('info', f'Objects (auto, {src}): no vehicle proposals above the threshold.'))
    else:
        proc = fr.boxes[fr.boxes['status'] == 'processed']
        veh = proc[proc['predicted_class'] != 'background']['predicted_class'].value_counts()
        per = ', '.join(f'{v} {k}' for k, v in veh.items()) or 'none'
        src = {'detector': f'{len(box_rows)} proposals from the pretrained COCO detector (proposal step only)',
               'sliding': f'{len(box_rows)} sliding windows kept by our CNN',
               'manual': f'{len(box_rows)} manual boxes'}[box_mode]
        bg_txt = f'; {n_bg} rejected as background' + (' (hidden)' if hide_bg else ' (dim gray)') if n_bg else ''
        lines.append(badge('ok' if len(proc) == len(fr.boxes) else 'warn',
                           f'Objects: {src}; class from OUR CNN: {per}{bg_txt}.'))
        if box_mode == 'sliding':
            lines.append(badge('info', 'Sliding window uses only our crop CNN, which was not trained as a detector: '
                               'expect extra boxes on road texture and signs and misses on far cars.'))
    if use_objects and is_veh.any():
        if calibrated:
            lines.append(badge('ok', f'Distances: {n_metres} of {int(is_veh.sum())} vehicles in metres, flat-road '
                               'ground plane of the calibrated TuSimple camera (runs/E8); "~ m*" = size prior '
                               'fallback. Approximate: about 1 px of box-bottom error is several metres far away.'))
            if show_gaps:
                lines.append(badge('info', 'Gaps: "gap N m" = bumper-to-bumper distance to the next vehicle ahead in the '
                                   'same lane (lane from the lateral position, 3.7 m lanes, camera near its lane centre, '
                                   'straight road; assumed class lengths; only from vehicles within 50 m)'
                                   + (f'; {lead_txt}.' if lead_txt else '.')))
        else:
            why = (horizon_note(horizon_y) if horizon_off
                   else 'the photo was resized to 1280x720' if src_wh is not None and tuple(src_wh) != gh.PIPELINE_WH
                   else 'the auto vanishing point camera is in use' if cam_label == 'auto'
                   else 'the trapezoid differs from the TuSimple camera' if src_wh is not None
                   else 'the photo size is unknown')
            lines.append(badge('info', f'Distances: {NO_CALIB}. Metres need the TuSimple camera geometry '
                               f'(a 1280x720 dash-cam frame with the default trapezoid); here {why}.'))
    if not use_signs:
        lines.append(badge('info', 'Signs: switched off.'))
    elif refs is None:
        lines.append(badge('warn', f'Signs: no reference images in {html.escape(str(refs_dir))}.'))
    else:
        names = [str(r['ref_id']) for r in refs]
        matched = [str(s['ref_id']) for s in fr.signs if s.get('status') == 'matched']
        lines.append(badge('ok' if matched else 'info',
                           f'Signs: searched {len(names)} reference signs ({html.escape(", ".join(names))}) over the '
                           f'whole image with SIFT; {len(matched)} matched'
                           + (f' ({html.escape(", ".join(matched))}).' if matched else '.')
                           + ' Only these references can match; add photos to the reference folder for more.'))
    for n in notes:
        lines.append(badge('warn', html.escape(n)))

    # ---- tables
    bt = fr.boxes.drop(columns=['image_id']).reset_index(drop=True) if len(fr.boxes) else pd.DataFrame(
        columns=['x', 'y', 'width', 'height', 'predicted_class', 'score', 'status'])
    if props is not None and len(props) == len(bt):
        bt['proposal_label'] = props['proposal_label'].astype(str).values
        bt['proposal_score'] = props['proposal_score'].astype(float).round(3).values
    else:
        bt['proposal_label'] = 'manual' if len(bt) else []
        bt['proposal_score'] = np.nan if len(bt) else []
    if len(bt):
        bt['score'] = pd.to_numeric(bt['score'], errors='coerce').astype(float).round(3)
        bt.loc[is_bg.values, 'status'] = 'rejected: background'
        for c in BOX_HEADERS:
            bt[c] = bt[c].astype(float).round(1)
    bt['distance'] = dist_col if len(bt) else []
    bt[GAP_COL] = gap_col if len(bt) else []
    cols = TABLE_COLS[:TABLE_COLS.index('distance') + 1] + [GAP_COL] + TABLE_COLS[TABLE_COLS.index('distance') + 1:]
    bt = bt[cols if show_gaps else TABLE_COLS]
    st = pd.DataFrame([{'reference': s.get('ref_id'), 'status': s.get('status'), 'matches': s.get('n_matches'),
                        'inliers': pipeline._count(s.get('inliers'))} for s in fr.signs],
                      columns=['reference', 'status', 'matches', 'inliers'])

    stages = (None, None, None, None)
    if show_stages:
        t_st = time.perf_counter()
        stages = stage_images(img, cam, cfg, score)
        timings_gui['gui.stages'] = (time.perf_counter() - t_st) * 1000
    timings_gui['gui.total (everything above)'] = (time.perf_counter() - t_gui) * 1000
    tt = pd.DataFrame([{'stage': k, 'ms': round(v, 1)} for k, v in list(fr.timings_ms.items()) + list(timings_gui.items())])
    lines.append(f'<div class="rsa-time">Total {timings_gui["gui.total (everything above)"]:.0f} ms '
                 f'(pipeline {fr.timings_ms.get("total", float("nan")):.0f} ms; details in the Timings tab)</div>')

    shown = box_rows if (box_mode != 'manual' or not use_objects) else boxes_list(df)
    table = boxes_frame(shown) if (box_mode != 'manual') else gr.update()
    prev_img = preview(img, params, shown, cam=None if cam_label != 'auto' else cam)

    # ---- Grad-CAM state: every classified row of the box table can be explained; default = first vehicle
    ex = {'rows': {}, 'choices': [], 'crop': int(cfg['object'].get('crop', 64)),
          'pad': float(cfg['object'].get('pad', 0.10))}
    if len(bt) and classify is not pipeline.dummy_crop_classifier:
        for i, r in bt.iterrows():
            if fr.boxes['status'].iloc[i] != 'processed':
                continue
            raw = fr.boxes.iloc[i]           # exact box (the table is rounded; small crops are sensitive to it)
            ex['rows'][int(i)] = {'box': (float(raw.x), float(raw.y), float(raw.width), float(raw.height)),
                                  'label': str(r.predicted_class), 'score': float(r.score)}
            ex['choices'].append((f'Box {i + 1}: {r.predicted_class} {float(r.score):.3f}', int(i)))
        veh_rows = [int(i) for i in np.flatnonzero(is_veh)]
        if ex['rows']:
            ex['default'] = veh_rows[0] if veh_rows else next(iter(ex['rows']))
    explain = _explain_outputs(img, ex, obj_w)
    return (to_rgb(overlay), to_rgb(top), '\n'.join(lines), bt, st, tt,
            [paths['geometry'], paths['predictions']], *stages, table, prev_img, cam, *explain, ex)


def on_stages(img, show, cam, cfg_path, lane_w, obj_w, device, *vals):
    """Fill the stage panels when the checkbox is switched on AFTER an Analyze (before this,
    ticking it did nothing until the next Analyze, so the four panels stayed empty)."""
    if not show or img is None:
        return (None, None, None, None)
    cfg = copy.deepcopy(pipeline.load_config(_abs(cfg_path) or DEFAULT_CONFIG))
    if cam is None:
        cam = gh.camera_from_params(params_from_values(vals), gh.PIPELINE_WH, TOPVIEW_WH)
    score, _, _ = get_seams(lane_w, obj_w, device, (cfg.get('demo') or {}).get('object_model'))
    return stage_images(img, cam, cfg, score)


def load_example_g(show_gaps, path, mode, *rest):
    """UI entry for an example click: the "Gap to car ahead" checkbox first, then the load_example inputs."""
    return load_example(path, mode, *rest, show_gaps=bool(show_gaps))


def load_example(path, mode, *rest, show_gaps=False):
    """Example click: load the sample, preload its boxes from samples/boxes.csv (used in Manual
    mode), analyze at once. Outputs: image, clicks, original (w, h), then the analyze_ui outputs."""
    img, msg, wh = load_image_wh(path, mode)
    stem = os.path.splitext(os.path.basename(path))[0] if path else ''
    rows = SAMPLE_BOXES[SAMPLE_BOXES['image_id'].astype(str) == stem]
    boxes = [tuple(float(v) for v in r) for r in rows[BOX_HEADERS].itertuples(index=False)]
    df = boxes_frame(boxes)
    out = list(analyze_ui(img, wh, df, *rest, show_gaps=show_gaps))
    if isinstance(out[11], dict):  # manual mode leaves the table alone: show the sample boxes
        out[11] = df
    return (img, [], wh, *out)


# ---------------------------------------------------------------- video tab

ROTATIONS = [('No rotation', 0), ('Rotate right 90°', 90), ('Rotate left 90°', 270), ('Rotate 180°', 180)]
FITS = [('Auto (letterbox if not 16:9)', 'auto'), ('Center crop to 16:9', 'crop'), ('Letterbox (pad) to 16:9', 'pad')]
CAMERA_PROBE_FRAMES = (0, 10, 20)  # first-frame indices tried by choose_camera (camera then fixed for the clip)


VIDEO_EXAMPLE_LABELS = {'video_traffic': 'Traffic (most cars)', 'video_lane_change': 'Lane changes',
                        'video_highway': 'Easy highway'}


def sample_videos() -> list:
    """Sample clips for the Video tab: samples/video_*.mp4 (made by tools/make_sample_videos.py)."""
    return sorted(glob.glob(os.path.join(SAMPLES_DIR, 'video_*.mp4')))


def video_example_label(path) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return VIDEO_EXAMPLE_LABELS.get(stem, stem.replace('_', ' '))


def video_time_note(max_frames, use_signs=False, sign_every=10):
    n = int(max_frames or 0)
    s = (f'Expected time: about {VIDEO_MS_PER_FRAME} ms per frame on this Mac, so {n} frames take about '
         f'{n * VIDEO_MS_PER_FRAME / 1000:.0f} s')
    return s + (f', plus the sign search every {int(sign_every)} frames.' if use_signs else '.')


def video_cfg(cfg_path):
    """Pipeline config for video mode: the chosen config, with demo.yaml's ldw / video / distance blocks
    when it has none, and absolute paths (rsa.video reads cfg['camera'] itself)."""
    cfg = copy.deepcopy(pipeline.load_config(_abs(cfg_path) or DEFAULT_CONFIG))
    for k in ('ldw', 'video', 'distance'):
        cfg.setdefault(k, copy.deepcopy(BASE_CFG[k]))
    cfg['camera'] = _abs(cfg['camera'])
    return cfg


def probe_frames(path, rot, fit, idx=CAMERA_PROBE_FRAMES):
    """(raw (w, h) after rotation, fit mode actually used, [prepared 1280x720 frames at idx])."""
    raw_wh, frames = None, []
    for k, raw in enumerate(video_mod.iter_frames(path, max(idx) + 1)):
        if raw is None:
            continue
        r = video_mod.rotate_frame(raw, rot)
        if raw_wh is None:
            raw_wh = (int(r.shape[1]), int(r.shape[0]))
            if fit == 'auto':
                fit = 'crop' if abs(raw_wh[0] / raw_wh[1] - 16 / 9) < 0.03 else 'pad'
        if k in idx:
            frames.append(video_mod.to_pipeline_frame(r, fit))
    return raw_wh, ('crop' if fit == 'auto' else fit), frames


def video_camera(frames, cfg, score):
    """The image tab's choose_camera on the first frames, once per clip. TuSimple camera if it gives both
    lanes on any probe frame; else the first auto vanishing-point camera that does; else TuSimple.
    Returns (cam dict, 'tusimple' | 'auto' | 'tusimple_fallback', vp or None)."""
    base = lanes_mod.load_camera(cfg['camera'])
    autos = []
    for f in frames:
        cam, label, vp = choose_camera(f, base, cfg, score, True, {})
        if label == 'slider':
            return base, 'tusimple', None
        if label == 'auto':
            autos.append((cam, vp))
    if autos:
        return autos[0][0], 'auto', autos[0][1]
    return base, 'tusimple_fallback', None


def make_video_hook(cfg, refs, sign_every, use_signs, use_dist, stats, use_gaps=False):
    """frame_hook for video.run_video: per-frame SIFT signs every sign_every frames (the image tab's code
    path, pipeline._sign_path; drawn until the next search and labeled untracked) and distance labels
    under tracked vehicles (only when the caller decided the camera is calibrated)."""
    classes = list(cfg['object']['classes'])
    last = {'signs': [], 'frame': None}
    stats.update({'sign_runs': 0, 'sign_ms': [], 'sign_matches': 0, 'dist_ms': []})

    def hook(img, frame, i, rows):
        if use_signs and refs and (i - 1) % max(1, int(sign_every)) == 0:
            t0 = time.perf_counter()
            info = {'path_status': {}, 'errors': {}}
            res = pipeline._sign_path(img, refs, cfg, {}, info)
            stats['sign_ms'].append((time.perf_counter() - t0) * 1000)
            stats['sign_runs'] += 1
            last['signs'] = [s for s in res if s.get('status') == 'matched' and s.get('corners_img') is not None]
            last['frame'] = i
            stats['sign_matches'] += len(last['signs'])
        for s in last['signs']:
            q = pipeline._finite_pts(s['corners_img'])
            if q is None or len(q) != 4:
                continue
            cv2.polylines(frame, [np.round(q).astype(np.int32)], True, pipeline.MAGENTA, 3, cv2.LINE_AA)
            bx, by = q.min(axis=0)
            bw, bh = q.max(axis=0) - q.min(axis=0)
            pipeline._put_label(frame, f"sign {s.get('ref_id')} (per-frame, untracked, f{last['frame']})",
                                (bx, by, bw, bh), pipeline.MAGENTA)
        if use_dist:
            veh = [r for r in rows if r['label'] < len(classes) and classes[r['label']] != 'background']
            if veh:
                t0 = time.perf_counter()
                b = pd.DataFrame([{k: r[k] for k in ('x', 'y', 'width', 'height')} for r in veh])
                ds = box_distances(b, [classes[r['label']] for r in veh], cfg, gh.PIPELINE_WH)
                from rsa import distance as distance_mod
                labs = [classes[r['label']] for r in veh]
                gs = (distance_mod.lead_gaps(ds, labs, distance_cfg(cfg)) if use_gaps
                      else [{'gap_m': np.nan}] * len(ds))
                for r, d, g in zip(veh, ds, gs):
                    draw_distance_label(frame, (r['x'], r['y'], r['width'], r['height']),
                                        join_labels(dist_label(d), distance_mod.gap_label(g)))
                stats['dist_ms'].append((time.perf_counter() - t0) * 1000)
        return frame
    return hook


def _episodes(warn):
    """Number of lane-departure warning episodes (runs of consecutive non-zero warning frames)."""
    w = np.asarray(warn, int) != 0
    return int(np.sum(w[1:] & ~w[:-1]) + (1 if len(w) and w[0] else 0))


def on_video_g(use_gaps, path, every, max_frames, proposer, rot, fit, use_signs, sign_every, use_dist,
               cfg_path, lane_w, obj_w, refs_dir, progress=gr.Progress()):
    """UI entry: the "Gap to car ahead" checkbox first, then the on_video inputs."""
    return on_video(path, every, max_frames, proposer, rot, fit, use_signs, sign_every, use_dist,
                    cfg_path, lane_w, obj_w, refs_dir, progress=progress, use_gaps=bool(use_gaps))


def on_video(path, every, max_frames, proposer, rot, fit, use_signs, sign_every, use_dist,
             cfg_path, lane_w, obj_w, refs_dir, progress=gr.Progress(), use_gaps=False):
    """Video tab: annotate an uploaded clip. Outputs: annotated mp4, [tracks CSV, frames CSV], summary HTML,
    track table."""
    if not path:
        return (None, None, badge('warn', 'Upload a video first (mp4 or mov).'), None)
    t_all = time.perf_counter()
    try:
        cfg = video_cfg(cfg_path)
        progress(0, desc='Loading models')
        models_ = get_video_models(cfg, lane_w, obj_w)
        progress(0, desc='Choosing the camera on the first frames')
        raw_wh, fit_used, probes = probe_frames(path, int(rot or 0), fit)
        if raw_wh is None:
            return (None, None, badge('bad', 'Could not read any frame of this video (codec not supported by '
                                      'OpenCV?). Try an H.264 mp4.'), None)
        cam, cam_label, vp = video_camera(probes, cfg, models_[0])
        calibrated = cam_label == 'tusimple' and raw_wh == gh.PIPELINE_WH
        horizon_off, horizon_y = horizon_mismatch(probes) if calibrated else (False, None)
        calibrated = calibrated and not horizon_off
        cfg['video']['clean_proposals'] = True  # hood and part-duplicate filter (GUI only)
        ldw_off = cam_label == 'tusimple_fallback'  # no camera gave both lanes on the probes: offsets are guesses
        if ldw_off:
            cfg['ldw']['threshold_m'] = float('inf')  # banner never fires; the offset readout stays for reference
        refs = get_refs(refs_dir, cfg) if use_signs else None
        stats: dict = {}
        hook = make_video_hook(cfg, refs, sign_every, bool(use_signs), bool(use_dist) and calibrated, stats,
                               use_gaps=bool(use_gaps))
        out_dir = tempfile.mkdtemp(prefix='rsa_video_')
        out_path = os.path.join(out_dir, 'annotated.mp4')

        def prog(i, n):
            progress((i, n) if n else None, desc=f'Frame {i}' + (f' of {n}' if n else ''), unit='frames')
        summ = video_mod.run_video(cfg, path, out_path, propose_every=int(every), max_frames=int(max_frames),
                                   proposer=proposer, models_=models_, progress=prog, fit=fit_used,
                                   rotate=int(rot or 0), cam=None if cam_label != 'auto' else cam,
                                   fourcc='avc1', fallback_fourcc='mp4v', frame_hook=hook)
    except Exception as e:  # say what failed instead of a red Error badge
        log.exception('video failed')
        return (None, None, badge('bad', f'Video processing failed: {html.escape(type(e).__name__)}: '
                                  f'{html.escape(str(e))}'), None)
    frames = pd.read_csv(summ['frames_csv'])
    n_warn = int((frames['warning'] != 0).sum()) if len(frames) else 0
    n_ep = _episodes(frames['warning']) if len(frames) else 0
    ts = summ['tracks']
    st = summ.get('ms_per_stage', {})
    stage_txt = ', '.join(f'{k} {v:.0f}' for k, v in st.items() if k != 'total')
    cam_txt = {'tusimple': 'TuSimple camera (camera_tusimple.yaml)',
               'auto': (f'auto vanishing point camera at ({vp[0]:.0f}, {vp[1]:.0f}), chosen on the first frames '
                        'because the TuSimple trapezoid did not give both lanes') if vp else '',
               'tusimple_fallback': 'TuSimple camera; the auto vanishing point camera did not give both lanes '
                                    'on the first frames either, so lanes may be missing'}[cam_label]
    fit_txt = {'crop': 'center-cropped', 'pad': 'letterboxed'}[fit_used]
    lines = [badge('ok', f"Processed {summ['n_frames']} frames ({raw_wh[0]}x{raw_wh[1]}"
                   + (f', rotated {int(rot)}°' if rot else '') + f', {fit_txt} to 1280x720) at '
                   f"{summ['ms_per_frame']:.0f} ms per frame (median {summ['ms_per_frame_median']:.0f}); "
                   f'total {time.perf_counter() - t_all:.1f} s. Video codec: {summ.get("fourcc")}.'),
             badge('info', f'Camera: {cam_txt}.'),
             badge('info', 'Lane departure: switched off for this clip, because no camera gave both lane '
                   'boundaries on the first frames (warnings would be guesses).') if ldw_off else
             badge('warn' if n_warn else 'ok', f'Lane departure: {n_ep} warning episode(s), {n_warn} frame(s) '
                   f"with the banner (threshold {summ['ldw']['threshold_m']:.2f} m, hysteresis {summ['ldw']['k']} "
                   'frames; assumes the camera on the vehicle centre line).'
                   + ('' if calibrated else ' Not verified for this camera: the metre scale is the TuSimple '
                      "camera's, so treat these warnings as unreliable.")),
             badge('info', f"Tracks: {ts['n_tracks_all']} in total, {ts['n_tracks']} seen at least twice "
                   f"(proposals every {summ['propose_every']} frames by the {summ['proposer']}; class = mean of "
                   'our CNN calibrated probabilities per track).')]
    if use_signs:
        if not refs:
            lines.append(badge('warn', f'Signs: no reference images in {html.escape(str(refs_dir))}.'))
        else:
            ms = float(np.mean(stats['sign_ms'])) if stats['sign_ms'] else float('nan')
            lines.append(badge('info', f"Signs: SIFT searched every {int(sign_every)} frames ({stats['sign_runs']} "
                               f"runs, {ms:.0f} ms each, about {ms / max(1, int(sign_every)):.0f} ms per frame on "
                               f"average); {stats['sign_matches']} matches. Sign boxes are per-frame and untracked."))
    if use_dist and not calibrated:
        lines.append(badge('info', f'Distances: {NO_CALIB}. ' + (horizon_note(horizon_y)[0].upper() + horizon_note(horizon_y)[1:] + '. '
                           if horizon_off else '') + 'Metres need 1280x720 TuSimple-like footage with the '
                           'TuSimple camera.'))
    elif use_dist:
        lines.append(badge('ok', 'Distances: metres under each tracked vehicle (flat-road ground plane of the '
                           'calibrated TuSimple camera, approximate).'))
    lines.append(f'<div class="rsa-time">Mean ms per stage: {html.escape(stage_txt)}</div>')
    tl = pd.DataFrame(summ.get('track_list') or [])
    if len(tl):
        tl = tl[['track_id', 'label', 'prob', 'first_frame', 'last_frame', 'n_obs']]
        is_bg = tl['label'] == 'background'          # drawn thin grey in the video; listed last here
        tl = (tl.assign(_bg=is_bg).sort_values(['_bg', 'n_obs'], ascending=[True, False]).drop(columns='_bg')
              .reset_index(drop=True))
        tl.loc[tl['label'] == 'background', 'label'] = 'background (not a vehicle)'
        tl['prob'] = tl['prob'].astype(float).round(3)
    return out_path, [summ['tracks_csv'], summ['frames_csv']], '\n'.join(lines), tl


# ---------------------------------------------------------------- layout

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
#rsa-title h1 {margin-bottom: 0; font-weight: 700; letter-spacing: -0.02em;}
#rsa-title p {margin-top: 2px; color: var(--body-text-color-subdued); font-size: 1.02rem;}
.rsa-badge {padding: 8px 12px; border-radius: 8px; margin: 4px 0; font-size: 0.93rem; line-height: 1.35;}
.rsa-time {color: var(--body-text-color-subdued); font-size: 0.85rem; margin-top: 4px;}
#rsa-analyze {min-height: 52px; font-size: 1.1rem;}
"""

THEME = gr.themes.Soft(primary_hue='teal', secondary_hue='sky', neutral_hue='slate',
                       font=['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
                       radius_size='md')


def build_ui():
    """Build the Blocks app (no launch), so tests can import and call the handlers directly."""
    lane_w0 = BASE_CFG['paths'].get('lane_weights', '')
    obj_w0 = BASE_CFG['paths'].get('object_weights', '')
    # Real references (public-domain sign artwork, annotations/ref_signs/SOURCES.csv) by default;
    # the synthetic demo panels are only a fallback for a checkout without them.
    real_refs = BASE_CFG['paths'].get('refs', 'annotations/ref_signs')
    has_real = os.path.isdir(os.path.join(ROOT, real_refs)) and any(
        f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in os.listdir(os.path.join(ROOT, real_refs)))
    refs0 = real_refs if has_real else os.path.relpath(DEMO_REFS, ROOT)
    examples = sorted(glob.glob(os.path.join(SAMPLES_DIR, 'road_*.jpg')))

    with gr.Blocks(title='Road Scene Analyzer') as demo:
        img_state = gr.State(None)     # normalized 1280x720 BGR image
        click_state = gr.State([])     # pending corner clicks, 1280x720 frame
        rot_state = gr.State(0)        # clockwise rotation (deg) applied to the uploaded photo
        cam_state = gr.State(None)     # camera dict the last Analyze actually used (for the stage panels)
        src_state = gr.State(None)     # (w, h) of the photo before normalization (distance calibration rule)
        explain_state = gr.State({})   # classified rows of the box table, for Grad-CAM
        gr.Markdown('# Road Scene Analyzer\nDrop a road photo: lanes, vehicle boxes classified by our CNN, matched '
                    'road signs and a bird\'s-eye view are computed automatically.', elem_id='rsa-title')

        with gr.Tabs():
            with gr.Tab('Image'):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=320):
                        upload = gr.Image(type='filepath', image_mode=None, sources=['upload', 'clipboard'],
                                          label='Road photo (drag and drop; analysis starts at once)', height=230)
                        with gr.Row():
                            rot_l = gr.Button('Rotate left 90°', size='sm')
                            rot_r = gr.Button('Rotate right 90°', size='sm')
                        ex = gr.Examples(examples=[[p] for p in examples], inputs=[upload],
                                         label='Examples: click one to see a full result') if examples else None
                        box_mode = gr.Radio(BOX_MODES, value='detector', label='Boxes',
                                            info='Auto (detector): pretrained COCO detector proposes regions, our CNN '
                                                 'classifies. Auto (sliding window): our CNN only, slower and noisier. '
                                                 'Manual: click two corners per box.')
                        with gr.Row():
                            t_lanes = gr.Checkbox(True, label='Lanes', min_width=80)
                            t_objects = gr.Checkbox(True, label='Objects', min_width=80)
                            t_signs = gr.Checkbox(True, label='Signs', min_width=80)
                            t_cnn = gr.Checkbox(bool(BASE_CFG['lane'].get('patch_filter', True)),
                                                label='CNN filter', min_width=80)
                            hide_bg = gr.Checkbox(True, label='Hide background boxes', min_width=80)
                            t_gaps = gr.Checkbox(False, label='Gap to car ahead', min_width=80)
                        run_btn = gr.Button('Analyze', variant='primary', size='lg', elem_id='rsa-analyze')
                        status = gr.HTML()
                    with gr.Column(scale=3, min_width=420):
                        prev = gr.Image(label='Your image (yellow = road area used for lanes; in Manual mode click two '
                                        'opposite corners to add a box)', interactive=False, height=360, buttons=[])
                        with gr.Row():
                            boxes_df = gr.Dataframe(headers=BOX_HEADERS, datatype='number', column_count=4,
                                                    value=boxes_frame([]), interactive=True, max_height=160,
                                                    label='Boxes, px in the normalized 1280x720 frame (auto boxes land '
                                                          'here; edit them and switch to Manual to reuse)', scale=4)
                            clear_btn = gr.Button('Clear boxes', size='sm', scale=1, min_width=90)

                overlay = gr.Image(label='Result', interactive=False, height=560)
                with gr.Row(equal_height=False):
                    topview = gr.Image(label="Bird's-eye view (arbitrary scale)", interactive=False, height=420, scale=2)
                    with gr.Column(scale=3):
                        with gr.Tabs():
                            with gr.Tab('Boxes'):
                                box_out = gr.Dataframe(interactive=False, max_height=360)
                                gr.Markdown('Click a row to explain it with Grad-CAM (Explain tab). Distances '
                                            'are metres only for the calibrated TuSimple camera.',
                                            elem_classes='rsa-time')
                            with gr.Tab('Explain (Grad-CAM)', id='explain'):
                                explain_dd = gr.Dropdown(choices=[], value=None, label='Explain box',
                                                         info='Which classified box to explain')
                                gc_img = gr.Image(label='Grad-CAM of our object CNN', show_label=False,
                                                  interactive=False, height=300, buttons=[])
                                gc_cap = gr.Markdown()
                            with gr.Tab('Signs'):
                                sign_out = gr.Dataframe(interactive=False, max_height=360)
                            with gr.Tab('Timings'):
                                time_out = gr.Dataframe(interactive=False, max_height=360)
                            with gr.Tab('Downloads'):
                                files_out = gr.File(label='Geometry JSON and predictions CSV', file_count='multiple')

                with gr.Accordion('Advanced: automatic boxes', open=False):
                    with gr.Row():
                        det_thr = gr.Slider(0.05, 0.95, value=0.4, step=0.05, label='Detector proposal score threshold')
                        min_side = gr.Slider(8, 64, value=16, step=1, label='Detector min box short side (px)')
                        sw_thr = gr.Slider(0.3, 0.99, value=0.9, step=0.01,
                                           label='Sliding window: min CNN score (non-background)')

                with gr.Accordion('Advanced: road geometry', open=False):
                    gr.Markdown('Lanes are found inside the yellow trapezoid and mapped to the top view. Its sides pass '
                                'through the vanishing point (magenta cross). Defaults reproduce the TuSimple camera; '
                                'when they do not give both lanes, Analyze tries the **Auto-estimate** camera once by '
                                'itself. You can also drag the sliders until the sides follow the lane lines.')
                    with gr.Row():
                        s_vpx = gr.Slider(-640, 1920, value=round(DEFAULT_PARAMS['vp_x'], 1), step=1, label='Vanishing point x')
                        s_vpy = gr.Slider(-360, 700, value=round(DEFAULT_PARAMS['vp_y'], 1), step=1, label='Horizon y (vanishing point y)')
                        s_top = gr.Slider(0, 715, value=round(DEFAULT_PARAMS['top_y'], 1), step=1, label='Top row y')
                    with gr.Row():
                        s_bot = gr.Slider(100, 720, value=round(DEFAULT_PARAMS['bottom_y'], 1), step=1, label='Bottom row y')
                        s_bcx = gr.Slider(-640, 1920, value=round(DEFAULT_PARAMS['bottom_cx'], 1), step=1, label='Bottom center x')
                        s_bw = gr.Slider(100, 4000, value=round(DEFAULT_PARAMS['bottom_w'], 1), step=1, label='Bottom width')
                    geo_note = gr.Markdown(geometry_note(DEFAULT_PARAMS))
                    with gr.Row():
                        auto_btn = gr.Button('Auto-estimate vanishing point', variant='secondary')
                        reset_btn = gr.Button('Reset to TuSimple camera')
                        save_btn = gr.Button('Save camera YAML (configs/camera_custom.yaml)')
                    geo_msg = gr.HTML()
                    with gr.Row():
                        norm_mode = gr.Radio([('Center crop to 16:9', 'crop'), ('Pad to 16:9', 'pad')], value='crop',
                                             label='Fit photo to 1280x720 (crop avoids black bars that look like edges)')
                        device = gr.Dropdown(['cpu', 'auto', 'mps'], value='cpu', label='Inference device',
                                             info='cpu keeps the GPU free for training; the detector takes a few s on cpu')
                    with gr.Row():
                        cfg_path = gr.Textbox(os.path.relpath(DEFAULT_CONFIG, ROOT), label='Pipeline config')
                        lane_w = gr.Textbox(lane_w0, label='Lane CNN weights')
                        obj_w = gr.Textbox(obj_w0, label='Object CNN weights')
                        refs_dir = gr.Textbox(refs0, label='Sign reference folder')

                with gr.Accordion('Show pipeline stages', open=False):
                    show_stages = gr.Checkbox(False, label='Compute stages on Analyze (one extra lane pass)')
                    with gr.Row():
                        st_cand = gr.Image(label='1. Candidate pixels (image frame)', interactive=False)
                        st_top = gr.Image(label='2. Top-view candidates before CNN filter', interactive=False)
                    with gr.Row():
                        st_filt = gr.Image(label='3. After CNN patch filter', interactive=False)
                        st_score = gr.Image(label='4. Patch score map (blue 0, red 1, gray unscored)', interactive=False)


            with gr.Tab('Video'):
                gr.Markdown('Drop a dash-cam video (mp4 or mov, phone clips too). Every frame gets lanes, tracked '
                            'vehicles (track id, class from our CNN, calibrated probability) and the lane '
                            'departure banner; processing starts on upload.')
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=320):
                        v_in = gr.Video(sources=['upload'], include_audio=True, format=None,
                                        label='Video (drag and drop)', height=260)
                        v_examples = sample_videos()
                        v_ex = gr.Examples(examples=[[p] for p in v_examples], inputs=[v_in],
                                           example_labels=[video_example_label(p) for p in v_examples],
                                           label='Sample videos: click one to process it') if v_examples else None
                        with gr.Row():
                            v_rot = gr.Radio(ROTATIONS, value=0, label='Rotation (sideways phone clips)')
                        v_btn = gr.Button('Process video', variant='primary', size='lg')
                        with gr.Accordion('Video settings', open=False):
                            v_every = gr.Slider(1, 20, value=int(BASE_CFG['video']['propose_every']), step=1,
                                                label='Vehicle proposals every N frames (tracking fills the gaps)')
                            v_max = gr.Slider(20, 2000, value=300, step=10, label='Max frames to process')
                            v_note = gr.Markdown(video_time_note(300), elem_classes='rsa-time')
                            v_prop = gr.Radio([('Detector (COCO proposals)', 'detector'),
                                               ('Sliding window (our CNN only)', 'sliding')],
                                              value=BASE_CFG['video']['proposer'], label='Proposer')
                            v_fit = gr.Radio(FITS, value='auto', label='Fit frames to 1280x720',
                                             info='Letterbox keeps the whole frame (portrait clips); crop keeps '
                                                  'the TuSimple scale for 16:9 dash-cam footage')
                            with gr.Row():
                                v_signs = gr.Checkbox(True, label='Signs (SIFT, per frame, untracked)')
                                v_sign_every = gr.Slider(1, 60, value=10, step=1, label='Sign search every K frames')
                            v_dist = gr.Checkbox(True, label='Distances in metres (TuSimple-size footage only)')
                            v_gaps = gr.Checkbox(False, label='Gap to car ahead (same lane, needs distances)')
                        v_status = gr.HTML()
                    with gr.Column(scale=3, min_width=420):
                        v_out = gr.Video(label='Annotated video', interactive=False, height=420, format=None)
                        with gr.Tabs():
                            with gr.Tab('Tracks'):
                                v_tracks = gr.Dataframe(interactive=False, max_height=300)
                            with gr.Tab('Downloads'):
                                v_files = gr.File(label='Tracks CSV and frames CSV', file_count='multiple')

        sliders = [s_vpx, s_vpy, s_top, s_bot, s_bcx, s_bw]
        toggles = [t_lanes, t_objects, t_signs, t_cnn, show_stages]
        settings = [cfg_path, lane_w, obj_w, refs_dir, device]
        auto = [box_mode, hide_bg, det_thr, sw_thr, min_side]
        stage_panels = [st_cand, st_top, st_filt, st_score]
        results = [overlay, topview, status, box_out, sign_out, time_out, files_out, *stage_panels,
                   boxes_df, prev, cam_state, explain_dd, gc_img, gc_cap, explain_state]
        analyze_inputs = [img_state, src_state, boxes_df, *toggles, *settings, *auto, *sliders]

        # One drop = full result: the upload handler normalizes, then Analyze runs on its own.
        load_outs = [img_state, click_state, boxes_df, prev, status, src_state]
        load_ins = [upload, norm_mode, rot_state, *sliders]
        # A new photo starts unrotated; the rotate buttons turn it and re-run everything.
        upload.upload(lambda: 0, None, rot_state).then(on_upload, load_ins, load_outs
                                                       ).then(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        norm_mode.change(on_upload, load_ins, load_outs).then(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        rot_l.click(lambda r: (r - 90) % 360, rot_state, rot_state).then(
            on_upload, load_ins, load_outs).then(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        rot_r.click(lambda r: (r + 90) % 360, rot_state, rot_state).then(
            on_upload, load_ins, load_outs).then(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        for s in sliders:
            s.change(on_redraw, [img_state, click_state, boxes_df, *sliders], [prev, geo_note], show_progress='hidden')
        boxes_df.input(on_redraw, [img_state, click_state, boxes_df, *sliders], [prev, geo_note], show_progress='hidden')
        prev.select(on_click, [img_state, click_state, boxes_df, *sliders], [click_state, boxes_df, prev, box_mode])
        clear_btn.click(on_clear_boxes, [img_state, *sliders], [click_state, boxes_df, prev])
        auto_btn.click(on_auto, [img_state, *sliders], [*sliders, geo_msg])
        reset_btn.click(on_reset_camera, None, sliders)
        save_btn.click(on_save_camera, sliders, geo_msg)
        run_btn.click(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        t_gaps.input(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        # Changing what is shown re-runs Analyze (detector proposals are cached per image, so cheap).
        box_mode.input(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        hide_bg.input(analyze_ui_g, [t_gaps, *analyze_inputs], results)
        show_stages.input(on_stages, [img_state, show_stages, cam_state, cfg_path, lane_w, obj_w, device, *sliders],
                          stage_panels)

        if ex is not None:
            # Wire the example click ourselves so the handler also receives the toggles and settings.
            ex.load_input_event.then(lambda: 0, None, rot_state).then(load_example_g, [t_gaps, upload, norm_mode, *toggles, *settings, *auto, *sliders],
                                     [img_state, click_state, src_state, *results])

        # Grad-CAM: a click on a result row or a pick in the dropdown explains that box.
        box_out.select(on_box_select, [img_state, explain_state, obj_w], [explain_dd, gc_img, gc_cap])
        explain_dd.input(on_explain, [img_state, explain_state, explain_dd, obj_w], [gc_img, gc_cap])

        # Video: upload or button runs everything; settings only update the time note.
        v_ins = [v_in, v_every, v_max, v_prop, v_rot, v_fit, v_signs, v_sign_every, v_dist,
                 cfg_path, lane_w, obj_w, refs_dir]
        v_outs = [v_out, v_files, v_status, v_tracks]
        v_in.upload(on_video_g, [v_gaps, *v_ins], v_outs)
        if v_ex is not None:
            v_ex.load_input_event.then(on_video_g, [v_gaps, *v_ins], v_outs)
        v_btn.click(on_video_g, [v_gaps, *v_ins], v_outs)
        for c in (v_max, v_signs, v_sign_every):
            c.change(video_time_note, [v_max, v_signs, v_sign_every], v_note, show_progress='hidden')
    return demo


def main():
    ap = argparse.ArgumentParser(description='Road Scene Analyzer GUI (local only)')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--no-browser', action='store_true', help='do not open a browser tab (headless runs)')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    build_ui().launch(server_name='127.0.0.1', server_port=args.port, share=False,
                      inbrowser=not args.no_browser, theme=THEME, css=CSS)


if __name__ == '__main__':
    main()
