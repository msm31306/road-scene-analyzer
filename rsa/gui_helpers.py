"""Pure helpers for the Gradio GUI (app.py). No gradio import, so everything here is unit tested.

Coordinate frames:
  * PIPELINE frame: the normalized image, PIPELINE_WH = 1280x720 px, origin top-left. Camera
    src points, boxes and the vanishing point are all in this frame.
  * DISPLAY frame: the (possibly downscaled) preview image the user clicks on in the browser.
  * TOP frame: bird's-eye view of size topview_wh (arbitrary scale, see rsa/lanes.py).

Road trapezoid parametrization (why it looks like this):
  Lines that are parallel on the road plane (lane boundaries, the trapezoid sides) meet at the
  vanishing point (VP) in the image. If the two trapezoid sides do not pass through the same VP
  as the lanes, the lanes are not parallel in the top view. So the GUI does not expose a free
  "top width": the sides are the lines VP -> bottom corners, and the top corners are where those
  lines cross the top row. The parameters are
    vp_x, vp_y     vanishing point (vp_y is the horizon row)
    top_y          top row of the trapezoid (must be below the horizon)
    bottom_y       bottom row of the trapezoid
    bottom_cx      x of the bottom edge center (the camera is rarely exactly centered on the lane)
    bottom_w       bottom edge width (may exceed the image width; the homography does not care)
  The top width follows from these and is reported by trapezoid_top_width(). With these six
  numbers configs/camera_tusimple.yaml is reproduced exactly (its sides meet near (663.5, 226.8)).
"""
from __future__ import annotations

import io

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

PIPELINE_WH = (1280, 720)
PARAM_KEYS = ('vp_x', 'vp_y', 'top_y', 'bottom_y', 'bottom_cx', 'bottom_w')
MIN_GAP_PX = 10.0  # minimum vertical gap horizon -> top row -> bottom row, keeps the homography well conditioned


# ---------------------------------------------------------------- image loading and normalization

def load_image_bgr(src) -> np.ndarray:
    """Read a file path, bytes or PIL image into an OpenCV BGR uint8 array, honoring EXIF orientation.

    Why PIL and not cv2.imread: phone photos store "rotate 90" as an EXIF flag instead of rotating
    pixels. ImageOps.exif_transpose applies that flag, so a portrait photo is not processed sideways.
    """
    if isinstance(src, Image.Image):
        im = src
    elif isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    else:
        im = Image.open(str(src))
    im = ImageOps.exif_transpose(im)
    rgb = np.asarray(im.convert('RGB'))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def normalize_image(img, target_wh=PIPELINE_WH, mode='crop', return_info=False):
    """Bring any image to exactly target_wh (default 1280x720) while keeping its aspect ratio.

    img: uint8 (H, W, 3) in RGB or BGR (channel order is preserved untouched) or (H, W) gray.
    mode 'crop' (default): scale so the image COVERS the target, then center-crop the overflow.
      Chosen as default because padding adds black bars whose borders are strong straight edges:
      they would feed the Canny/Hough vanishing point estimate and the lane edge detector with
      fake evidence. The cost: a 4:3 photo loses ~12% at top and bottom (mostly sky and hood).
    mode 'pad': scale so the image FITS inside the target and pad with black (nothing is lost).
    Returns the normalized image, plus (if return_info) {'scale', 'offset_xy', 'mode'} such that
    target_px = source_px * scale + offset_xy.
    """
    tw, th = int(target_wh[0]), int(target_wh[1])
    h, w = img.shape[:2]
    if mode not in ('crop', 'pad'):
        raise ValueError(f"mode must be 'crop' or 'pad', got {mode!r}")
    scale = max(tw / w, th / h) if mode == 'crop' else min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    # INTER_AREA when shrinking avoids aliasing on thin lane paint; LINEAR when enlarging.
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    if mode == 'crop':
        x0, y0 = (nw - tw) // 2, (nh - th) // 2
        out = resized[y0:y0 + th, x0:x0 + tw]
        offset = (-x0, -y0)
    else:
        out = np.zeros((th, tw) + img.shape[2:], dtype=img.dtype)
        x0, y0 = (tw - nw) // 2, (th - nh) // 2
        out[y0:y0 + nh, x0:x0 + nw] = resized
        offset = (x0, y0)
    out = np.ascontiguousarray(out)
    if return_info:
        return out, {'scale': float(scale), 'offset_xy': offset, 'mode': mode}
    return out


# ---------------------------------------------------------------- camera parametrization

def _line_x_at(p0, p1, y):
    """x of the image line through p0 and p1 at row y (the lines are never horizontal here)."""
    (x0, y0), (x1, y1) = p0, p1
    return x0 + (x1 - x0) * (y - y0) / (y1 - y0)


def _intersect(p0, p1, q0, q1):
    """Intersection of line p0p1 with line q0q1, or None when (nearly) parallel."""
    d1 = np.subtract(p1, p0, dtype=float)
    d2 = np.subtract(q1, q0, dtype=float)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((q0[0] - p0[0]) * d2[1] - (q0[1] - p0[1]) * d2[0]) / den
    return float(p0[0] + t * d1[0]), float(p0[1] + t * d1[1])


def sanitize_params(params: dict) -> dict:
    """Clamp rows so horizon < top_y < bottom_y with MIN_GAP_PX between them and bottom_w > 0.

    Why: sliders move independently, and a top row above the horizon gives a crossed trapezoid
    and a degenerate homography. Clamping keeps the GUI responsive instead of erroring.
    """
    p = {k: float(params[k]) for k in PARAM_KEYS}
    p['bottom_w'] = max(p['bottom_w'], 2 * MIN_GAP_PX)
    p['bottom_y'] = max(p['bottom_y'], p['vp_y'] + 2 * MIN_GAP_PX)
    p['top_y'] = min(max(p['top_y'], p['vp_y'] + MIN_GAP_PX), p['bottom_y'] - MIN_GAP_PX)
    return p


def trapezoid_src(params: dict) -> np.ndarray:
    """(4, 2) float64 src points TL, TR, BR, BL in the PIPELINE frame from (sanitized) params."""
    p = sanitize_params(params)
    vp = (p['vp_x'], p['vp_y'])
    bl = (p['bottom_cx'] - p['bottom_w'] / 2, p['bottom_y'])
    br = (p['bottom_cx'] + p['bottom_w'] / 2, p['bottom_y'])
    tl = (_line_x_at(vp, bl, p['top_y']), p['top_y'])
    tr = (_line_x_at(vp, br, p['top_y']), p['top_y'])
    return np.array([tl, tr, br, bl], dtype=np.float64)


def trapezoid_top_width(params: dict) -> float:
    """Derived top edge width in px (shown in the UI, not a free slider; see module docstring)."""
    s = trapezoid_src(params)
    return float(s[1, 0] - s[0, 0])


def camera_from_params(params: dict, image_wh=PIPELINE_WH, topview_wh=(640, 720)) -> dict:
    """Camera dict in the rsa.lanes.load_camera format from slider params.

    Output: {'src' (4,2) float32 TL,TR,BR,BL PIPELINE px, 'dst' (4,2) float32 the full top-view
    rectangle (same convention as camera_tusimple.yaml), 'topview_wh' (w, h) ints, 'image_wh'}.
    """
    tw, th = int(topview_wh[0]), int(topview_wh[1])
    dst = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], dtype=np.float32)
    return {'src': trapezoid_src(params).astype(np.float32), 'dst': dst,
            'topview_wh': (tw, th), 'image_wh': [int(image_wh[0]), int(image_wh[1])]}


def params_from_camera(cam: dict) -> dict:
    """Inverse of camera_from_params: VP = intersection of the two trapezoid sides.

    Assumes src order TL, TR, BR, BL with TL/TR on one row and BR/BL on another (true for
    camera_tusimple.yaml). If the sides are parallel (no finite VP) the VP is put far above.
    """
    s = np.asarray(cam['src'], dtype=np.float64).reshape(4, 2)
    tl, tr, br, bl = s
    vp = _intersect(bl, tl, br, tr)
    top_y = float((tl[1] + tr[1]) / 2)
    bottom_y = float((bl[1] + br[1]) / 2)
    if vp is None or vp[1] >= top_y:
        vp = (float((tl[0] + tr[0]) / 2), top_y - 1e4)
    return {'vp_x': vp[0], 'vp_y': vp[1], 'top_y': top_y, 'bottom_y': bottom_y,
            'bottom_cx': float((bl[0] + br[0]) / 2), 'bottom_w': float(br[0] - bl[0])}


def params_for_new_vp(defaults: dict, vp_xy) -> dict:
    """Move the trapezoid to a new vanishing point, keeping the default camera's shape.

    Why the scaling: for a camera at the same height, the lane width at the bottom row is
    proportional to the distance between that row and the horizon. So bottom_w, the bottom
    center offset from the VP and the top row offset are scaled by that distance ratio.
    """
    d = sanitize_params(defaults)
    vx, vy = float(vp_xy[0]), float(vp_xy[1])
    old = d['bottom_y'] - d['vp_y']
    new = max(d['bottom_y'] - vy, 2 * MIN_GAP_PX)
    k = new / old
    return sanitize_params({'vp_x': vx, 'vp_y': vy, 'bottom_y': d['bottom_y'],
                            'top_y': vy + (d['top_y'] - d['vp_y']) * k,
                            'bottom_cx': vx + (d['bottom_cx'] - d['vp_x']) * k,
                            'bottom_w': d['bottom_w'] * k})


def camera_yaml_text(cam: dict, note: str = '') -> str:
    """YAML text in the camera_tusimple.yaml format (src, dst, topview_wh, image_wh)."""
    body = {'src': [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(cam['src']).reshape(4, 2)],
            'dst': [[int(round(float(x))), int(round(float(y)))] for x, y in np.asarray(cam['dst']).reshape(4, 2)],
            'topview_wh': [int(v) for v in cam['topview_wh']],
            'image_wh': [int(v) for v in cam.get('image_wh', PIPELINE_WH)]}
    head = ('# Road-plane homography for a custom camera, saved from the GUI (app.py).\n'
            '# Points are in the normalized 1280x720 frame (photo resized, then center-cropped or padded to 16:9).\n'
            '# Order: top-left, top-right, bottom-right, bottom-left (image px, origin top-left).\n')
    if note:
        head += ''.join(f'# {line}\n' for line in note.splitlines())
    return head + yaml.safe_dump(body, default_flow_style=None, sort_keys=False)


# ---------------------------------------------------------------- vanishing point

def _hough_segments(img_bgr, roi_top_frac=0.5):
    """Line segments (N, 4) x1,y1,x2,y2 from Canny + probabilistic Hough in the lower image part."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    # Only the lower part: the road is there, the upper half is sky, buildings and trees whose
    # verticals and horizontals would pull the VP estimate around.
    edges[: int(h * roi_top_frac)] = 0
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                           minLineLength=max(20, int(0.04 * w)), maxLineGap=int(0.02 * w) + 5)
    return np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)


def estimate_vanishing_point(img_bgr, min_angle_deg=15.0, max_angle_deg=75.0, max_lines=40,
                             radius_frac=0.03):
    """Estimate the road vanishing point (x, y) in the image frame, or None.

    Method:
      1. Canny + cv2.HoughLinesP in the lower half of the image.
      2. Keep segments whose angle to the horizontal is in [min_angle, max_angle]: near-horizontal
         segments are stop lines and shadows, near-vertical ones are poles and car edges.
      3. Split by slope sign into left-leaning (lane on the left, dy/dx < 0 in image coords with y
         down) and right-leaning sets; keep the longest max_lines of each.
      4. Intersect every left line with every right line (both extended to infinite lines).
      5. Robust consensus: each intersection gets weight len_i * len_j (long segments are more
         reliable); the intersection with the largest total weight within radius_frac * width is
         the winner, and the answer is the weighted median of its supporters. Outlier lines
         (curbs, car edges) produce scattered intersections and lose the vote.
    Returns None (the caller keeps its defaults) if either set is empty, no intersection lies in a
    plausible region (above the line evidence, horizontally within 1.5 image widths of center),
    or the winning cluster has fewer than 2 supporting intersections when more than 2 exist.
    """
    h, w = img_bgr.shape[:2]
    segs = _hough_segments(img_bgr)
    if len(segs) == 0:
        return None
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    ang = np.degrees(np.arctan2(np.abs(dy), np.abs(dx)))
    length = np.hypot(dx, dy)
    keep = (ang >= min_angle_deg) & (ang <= max_angle_deg)
    slope_sign = np.sign(dx * dy)  # <0: left-leaning (goes up to the right), >0: right-leaning
    left = np.nonzero(keep & (slope_sign < 0))[0]
    right = np.nonzero(keep & (slope_sign > 0))[0]
    if len(left) == 0 or len(right) == 0:
        return None
    left = left[np.argsort(-length[left])][:max_lines]
    right = right[np.argsort(-length[right])][:max_lines]

    pts, wts = [], []
    for i in left:
        for j in right:
            p = _intersect(segs[i, :2], segs[i, 2:], segs[j, :2], segs[j, 2:])
            if p is None:
                continue
            # The VP must lie above the line evidence (the segments are in the lower half) and
            # not absurdly far to the side.
            top_of_evidence = min(segs[i, 1], segs[i, 3], segs[j, 1], segs[j, 3])
            if not (-0.5 * w <= p[0] <= 1.5 * w and -0.25 * h <= p[1] <= top_of_evidence):
                continue
            pts.append(p)
            wts.append(length[i] * length[j])
    if not pts:
        return None
    pts, wts = np.asarray(pts), np.asarray(wts)
    r = radius_frac * w
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    near = d2 <= r * r
    support = near @ wts
    best = int(np.argmax(support))
    members = np.nonzero(near[best])[0]
    if len(pts) > 2 and len(members) < 2:
        return None
    return _weighted_median(pts[members, 0], wts[members]), _weighted_median(pts[members, 1], wts[members])


def _weighted_median(v, wts):
    order = np.argsort(v)
    c = np.cumsum(wts[order])
    return float(v[order][np.searchsorted(c, 0.5 * c[-1])])


# ---------------------------------------------------------------- drawing and clicks

def draw_trapezoid(img, cam, vp=None, color=(0, 255, 255), boxes=None, pending=None):
    """Copy of img (PIPELINE frame, BGR or RGB: colors are given in the same order as img) with
    the road trapezoid, optional VP marker + horizon line, user boxes and a pending first click."""
    out = img.copy()
    src = np.round(np.asarray(cam['src'], np.float64)).astype(np.int32)
    # cv2 clips drawing to the image, so src points outside the frame are fine.
    cv2.polylines(out, [src], True, color, 3, cv2.LINE_AA)
    if vp is not None and np.all(np.isfinite(vp)):
        vx, vy = int(round(vp[0])), int(round(vp[1]))
        cv2.line(out, (0, vy), (out.shape[1] - 1, vy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (vx, vy), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
        for p in (src[3], src[2]):  # guide lines from the bottom corners to the VP
            cv2.line(out, (int(p[0]), int(p[1])), (vx, vy), color, 1, cv2.LINE_AA)
    for b in boxes or []:
        x, y, bw, bh = (int(round(v)) for v in b)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 160, 0), 2)
    if pending is not None:
        cv2.drawMarker(out, (int(pending[0]), int(pending[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 20, 2)
    return out


def display_to_image_coords(xy_display, display_wh, image_wh=PIPELINE_WH):
    """Map a click in the DISPLAY frame (preview image pixels) to the PIPELINE frame.

    Pixel centers are mapped (x + 0.5) * s - 0.5 so the first and last pixels line up exactly,
    and the result is clipped to the image.
    """
    sx = image_wh[0] / float(display_wh[0])
    sy = image_wh[1] / float(display_wh[1])
    x = (float(xy_display[0]) + 0.5) * sx - 0.5
    y = (float(xy_display[1]) + 0.5) * sy - 0.5
    return min(max(x, 0.0), image_wh[0] - 1.0), min(max(y, 0.0), image_wh[1] - 1.0)


def boxes_from_clicks(clicks, min_side=4.0):
    """Turn a click list [(x, y), ...] into boxes from consecutive pairs of opposite corners.

    Corners can be clicked in any order. Returns (boxes as list of (x, y, width, height),
    pending click or None). Pairs giving a box thinner than min_side px are dropped (double click).
    """
    boxes = []
    n_pairs = len(clicks) // 2
    for k in range(n_pairs):
        (x0, y0), (x1, y1) = clicks[2 * k], clicks[2 * k + 1]
        bx, by = min(x0, x1), min(y0, y1)
        bw, bh = abs(x1 - x0), abs(y1 - y0)
        if bw >= min_side and bh >= min_side:
            boxes.append((float(bx), float(by), float(bw), float(bh)))
    pending = tuple(clicks[-1]) if len(clicks) % 2 else None
    return boxes, pending


def score_map_image(score_map, shape_hw=None):
    """Color image of a patch score map (TOP frame): JET over [0, 1], dark gray where no cell was scored."""
    s = np.asarray(score_map, np.float32)
    covered = np.isfinite(s)
    v = np.clip(np.where(covered, s, 0.0), 0, 1)
    out = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out[~covered] = (40, 40, 40)
    return out
