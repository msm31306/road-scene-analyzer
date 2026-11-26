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

log = logging.getLogger('rsa.app')
ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(ROOT, 'configs', 'demo.yaml')
CUSTOM_CAMERA = os.path.join(ROOT, 'configs', 'camera_custom.yaml')
SAMPLES_DIR = os.path.join(ROOT, 'samples')
DEMO_REFS = os.path.join(ROOT, 'annotations', 'ref_signs', 'demo')
DISPLAY_WH = (960, 540)  # preview size sent to the browser; clicks are mapped back to 1280x720
BOX_HEADERS = ['x', 'y', 'width', 'height']
TABLE_COLS = ['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score', 'predicted_class', 'score', 'status']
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
                           lambda: models.make_crop_classifier(obj_w, models.get_device(device), object_model))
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


def load_image(path, mode, rot=0):
    """Read (EXIF-aware), rotate by rot degrees clockwise, normalize to 1280x720.
    Returns (image BGR or None, message)."""
    if not path:
        return None, ''
    img = rotate_bgr(gh.load_image_bgr(path), rot or 0)
    h, w = img.shape[:2]
    norm = gh.normalize_image(img, gh.PIPELINE_WH, mode=mode)
    msg = f'Loaded {w}x{h}' + ('' if (w, h) == gh.PIPELINE_WH else
                               f', {"center-cropped" if mode == "crop" else "padded"} to 1280x720')
    return norm, msg


def on_upload(path, mode, rot, *vals):
    img, msg = load_image(path, mode, rot)
    if img is not None and rot:
        msg += f', rotated {int(rot)} deg clockwise'
    hint = badge('info', html.escape(msg) + '. Analyzing automatically...') if img is not None else ''
    return img, [], boxes_frame([]), preview(img, params_from_values(vals), []), hint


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
            _PROP_CACHE[key] = props_mod.detector_proposals(img, float(det_thr), float(min_side), dev)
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
    """
    t_gui = time.perf_counter()
    if img is None:
        return (None, None, badge('warn', 'Upload a road photo or click one of the examples first.'),
                None, None, None, None, None, None, None, None, gr.update(), gr.update(), None)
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
    bt = bt[TABLE_COLS]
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
    return (to_rgb(overlay), to_rgb(top), '\n'.join(lines), bt, st, tt,
            [paths['geometry'], paths['predictions']], *stages, table, prev_img, cam)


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


def load_example(path, mode, *rest):
    """Example click: load the sample, preload its boxes from samples/boxes.csv (used in Manual
    mode), analyze at once."""
    img, msg = load_image(path, mode)
    stem = os.path.splitext(os.path.basename(path))[0] if path else ''
    rows = SAMPLE_BOXES[SAMPLE_BOXES['image_id'].astype(str) == stem]
    boxes = [tuple(float(v) for v in r) for r in rows[BOX_HEADERS].itertuples(index=False)]
    df = boxes_frame(boxes)
    out = list(analyze(img, df, *rest))
    if isinstance(out[-3], dict):  # manual mode leaves the table alone: show the sample boxes
        out[-3] = df
    return (img, [], *out)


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
        gr.Markdown('# Road Scene Analyzer\nDrop a road photo: lanes, vehicle boxes classified by our CNN, matched '
                    'road signs and a bird\'s-eye view are computed automatically.', elem_id='rsa-title')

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

        sliders = [s_vpx, s_vpy, s_top, s_bot, s_bcx, s_bw]
        toggles = [t_lanes, t_objects, t_signs, t_cnn, show_stages]
        settings = [cfg_path, lane_w, obj_w, refs_dir, device]
        auto = [box_mode, hide_bg, det_thr, sw_thr, min_side]
        stage_panels = [st_cand, st_top, st_filt, st_score]
        results = [overlay, topview, status, box_out, sign_out, time_out, files_out, *stage_panels,
                   boxes_df, prev, cam_state]
        analyze_inputs = [img_state, boxes_df, *toggles, *settings, *auto, *sliders]

        # One drop = full result: the upload handler normalizes, then Analyze runs on its own.
        load_outs = [img_state, click_state, boxes_df, prev, status]
        load_ins = [upload, norm_mode, rot_state, *sliders]
        # A new photo starts unrotated; the rotate buttons turn it and re-run everything.
        upload.upload(lambda: 0, None, rot_state).then(on_upload, load_ins, load_outs
                                                       ).then(analyze, analyze_inputs, results)
        norm_mode.change(on_upload, load_ins, load_outs).then(analyze, analyze_inputs, results)
        rot_l.click(lambda r: (r - 90) % 360, rot_state, rot_state).then(
            on_upload, load_ins, load_outs).then(analyze, analyze_inputs, results)
        rot_r.click(lambda r: (r + 90) % 360, rot_state, rot_state).then(
            on_upload, load_ins, load_outs).then(analyze, analyze_inputs, results)
        for s in sliders:
            s.change(on_redraw, [img_state, click_state, boxes_df, *sliders], [prev, geo_note], show_progress='hidden')
        boxes_df.input(on_redraw, [img_state, click_state, boxes_df, *sliders], [prev, geo_note], show_progress='hidden')
        prev.select(on_click, [img_state, click_state, boxes_df, *sliders], [click_state, boxes_df, prev, box_mode])
        clear_btn.click(on_clear_boxes, [img_state, *sliders], [click_state, boxes_df, prev])
        auto_btn.click(on_auto, [img_state, *sliders], [*sliders, geo_msg])
        reset_btn.click(on_reset_camera, None, sliders)
        save_btn.click(on_save_camera, sliders, geo_msg)
        run_btn.click(analyze, analyze_inputs, results)
        # Changing what is shown re-runs Analyze (detector proposals are cached per image, so cheap).
        box_mode.input(analyze, analyze_inputs, results)
        hide_bg.input(analyze, analyze_inputs, results)
        show_stages.input(on_stages, [img_state, show_stages, cam_state, cfg_path, lane_w, obj_w, device, *sliders],
                          stage_panels)

        if ex is not None:
            # Wire the example click ourselves so the handler also receives the toggles and settings.
            ex.load_input_event.then(lambda: 0, None, rot_state).then(load_example, [upload, norm_mode, *toggles, *settings, *auto, *sliders],
                                     [img_state, click_state, *results])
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
