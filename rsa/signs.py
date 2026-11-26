"""Sign / landmark matching with SIFT + RANSAC (architecture: Classical CV item 4, Experiment E4).

Coordinate frames used in this module:
- reference frame: pixel coordinates in the STORED reference image (after the optional
  downscale done by load_references), origin top-left, (x, y).
- scene frame: pixel coordinates in the scene image passed to match(), origin top-left.
- Every homography here maps reference -> scene (H_ref_to_img), 3x3 float64.

Reference corners are the outer pixel centers TL, TR, BR, BL:
(0, 0), (w-1, 0), (w-1, h-1), (0, h-1). The same convention is used when the synthetic
ground truth is built, so corner error is measured between like points.

Failure is a value: match() never raises on a bad scene, it returns a status string
('matched', 'rejected_no_matches', 'rejected_few_inliers', 'rejected_nonconvex').
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import pandas as pd

IMG_EXTS = ('.jpg', '.jpeg', '.png')
SCENE_WH = (1280, 720)          # synthetic scenes match the TuSimple frame size
DEFAULT_MAX_REF_SIDE = 600      # SIFT on a 4000 px phone photo is slow and finds features
                                # at scales that never appear in a road scene


def ref_corners_of(w: int, h: int) -> np.ndarray:
    """Return the (4, 2) float64 corners TL, TR, BR, BL of a w x h image in its own pixel frame."""
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)


def _sift(nfeatures: int):
    """One place that builds the detector so references and scenes use identical settings."""
    return cv2.SIFT_create(nfeatures=int(nfeatures))


def _to_gray(img: np.ndarray) -> np.ndarray:
    """BGR or gray uint8 -> gray uint8 (SIFT works on intensity only)."""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def load_references(ref_dir: str, nfeatures: int = 2000,
                    max_side: int = DEFAULT_MAX_REF_SIDE) -> list[dict]:
    """Load every jpg/png in ref_dir (not recursive) and compute SIFT once per reference.

    Inputs: ref_dir folder of frontal reference photos; nfeatures SIFT cap; max_side, the
    longest side a reference is downscaled to (0 or None disables).
    Output: list of dicts sorted by file name, keys
      'ref_id'  file name without extension,
      'image'   stored BGR uint8 image (possibly downscaled),
      'kp','des' SIFT keypoints and float32 descriptors in the stored reference frame,
      'corners' (4, 2) float64 TL,TR,BR,BL in the stored reference frame,
      'scale'   stored_px / original_px (1.0 if not downscaled).
    Because kp and corners are both in the stored frame, every H_ref_to_img is consistent
    with that frame; multiply stored coords by 1/scale to get original photo px.
    Unreadable files are skipped (failure is a value, not an exception).
    """
    refs = []
    if not os.path.isdir(ref_dir):
        return refs
    sift = _sift(nfeatures)
    for name in sorted(os.listdir(ref_dir)):
        if not name.lower().endswith(IMG_EXTS):
            continue
        img = cv2.imread(os.path.join(ref_dir, name), cv2.IMREAD_COLOR)
        if img is None:
            continue
        scale = 1.0
        h, w = img.shape[:2]
        if max_side and max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            # INTER_AREA avoids aliasing when shrinking, which would create fake texture
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        kp, des = sift.detectAndCompute(_to_gray(img), None)
        refs.append({'ref_id': os.path.splitext(name)[0], 'image': img, 'kp': kp, 'des': des,
                     'corners': ref_corners_of(w, h), 'scale': scale})
    return refs


def _quad_ok(quad: np.ndarray, ref_corners: np.ndarray, image_hw: tuple[int, int]) -> bool:
    """True if the projected reference quad is a plausible view of a planar sign.

    Checks (all cheap, all geometric):
    - finite coordinates;
    - convex (cv2.isContourConvex also rejects self-intersecting bow-ties);
    - same winding as the reference, i.e. not mirrored (a real sign is never seen from behind);
    - area at least 0.01% of the image (a collapsed quad means H is near singular);
    - area at most 4x the image (a sign far larger than the frame is a RANSAC artefact).
    """
    if quad is None or not np.all(np.isfinite(quad)):
        return False
    q32 = quad.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(q32):
        return False
    area_q = cv2.contourArea(q32, oriented=True)
    area_r = cv2.contourArea(ref_corners.reshape(-1, 1, 2).astype(np.float32), oriented=True)
    if np.sign(area_q) != np.sign(area_r):
        return False
    img_area = float(image_hw[0] * image_hw[1])
    return 1e-4 * img_area <= abs(area_q) <= 4.0 * img_area


def _scene_features(image: np.ndarray, nfeatures: int):
    """SIFT keypoints/descriptors of the scene, computed once and shared by all references."""
    return _sift(nfeatures).detectAndCompute(_to_gray(image), None)


def _empty_result(ref_id: str, model: str, status: str, error: str | None = None) -> dict:
    """Result dict for a reference with no accepted geometry (same keys as a matched one)."""
    return {'ref_id': ref_id, 'H_ref_to_img': None, 'H_raw': None, 'n_matches': 0,
            'inliers': 0, 'corners_img': None, 'status': status, 'model': model, 'error': error}


def _match_one(ref: dict, kp_s, des_s, image_hw, sc: dict, model: str) -> dict:
    """Match one reference against precomputed scene features. See match() for the output."""
    out = _empty_result(ref['ref_id'], model, 'rejected_no_matches')
    min_pts = 3 if model == 'affine' else 4      # minimal sample size of each model
    if ref['des'] is None or des_s is None or len(ref['des']) < 2 or len(des_s) < 2:
        return out
    # k=2 so the Lowe ratio test can compare best vs second best: an ambiguous descriptor
    # (repeated texture) has two similar neighbours and is dropped.
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ref['des'], des_s, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < sc['ratio'] * p[1].distance]
    out['n_matches'] = len(good)
    if len(good) < min_pts:
        return out
    src = np.float32([ref['kp'][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_s[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    thr = float(sc['ransac_thresh'])
    if model == 'affine':
        A, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thr)
        H = None if A is None else np.vstack([A, [0.0, 0.0, 1.0]]).astype(np.float64)
    else:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thr)
        H = None if H is None else H.astype(np.float64)
    out['inliers'] = int(mask.sum()) if mask is not None else 0
    out['H_raw'] = H  # kept for diagnostics even when rejected; pipeline must use H_ref_to_img
    if H is None or out['inliers'] < int(sc['min_inliers']):
        # inlier support is the brief's "reject unsupported matches"
        out['status'] = 'rejected_few_inliers'
        return out
    quad = cv2.perspectiveTransform(ref['corners'].reshape(-1, 1, 2), H).reshape(4, 2)
    if not _quad_ok(quad, ref['corners'], image_hw):
        out['status'] = 'rejected_nonconvex'
        return out
    out.update(H_ref_to_img=H, corners_img=quad, status='matched')
    return out


def match(image: np.ndarray, refs: list[dict], cfg: dict, model: str | None = None) -> list[dict]:
    """Match every reference against one scene image.

    Inputs: image BGR uint8 scene; refs from load_references; cfg full config dict (reads
    cfg['sign'] keys nfeatures, ratio, ransac_thresh, min_inliers, model); model
    'homography' | 'affine' (None -> cfg['sign']['model']).
    Output: one dict per reference, in refs order:
      'ref_id', 'status', 'model',
      'H_ref_to_img' 3x3 float64 mapping reference px -> scene px, None unless matched,
      'H_raw' the RANSAC estimate before the geometric rejection (diagnostics only),
      'n_matches' ratio-test survivors, 'inliers' RANSAC inliers,
      'corners_img' (4, 2) TL,TR,BR,BL in scene px, None unless matched,
      'error' None, or the exception text when status is 'failed_error' (an OpenCV or input
      error; extends the contract vocabulary so bugs are not counted as rejections).
    The affine model is stored as 3x3 with last row [0, 0, 1].
    """
    sc = cfg['sign']
    model = model or sc.get('model', 'homography')
    # An exception here is a bug or a corrupt input, not a "no match" outcome, so it gets
    # its own status 'failed_error' plus the message, instead of being silently counted as
    # a rejection (which would hide bugs inside E4 failure rates).
    try:
        kp_s, des_s = _scene_features(image, sc.get('nfeatures', 2000))
        image_hw = image.shape[:2]
        scene_err = None
    except (cv2.error, AttributeError, ValueError, TypeError) as e:
        scene_err = f'scene: {type(e).__name__}: {e}'
    results = []
    for ref in refs:
        err = scene_err
        if err is None:
            try:
                results.append(_match_one(ref, kp_s, des_s, image_hw, sc, model))
                continue
            except (cv2.error, ValueError, IndexError) as e:
                err = f'{type(e).__name__}: {e}'
        results.append(_empty_result(ref['ref_id'], model, 'failed_error', err))
    return results


def synthetic_background(rng: np.random.Generator, wh: tuple[int, int] = SCENE_WH) -> np.ndarray:
    """A textured fake road scene (BGR uint8) for tests and E4 when no real frames are at hand.

    Sky gradient, grey asphalt with noise, dashed lane paint and random rectangles, so the
    scene has its own SIFT features that act as distractors for the matcher.
    """
    w, h = wh
    img = np.zeros((h, w, 3), np.uint8)
    horizon = h // 2
    sky = np.linspace(230, 150, horizon)[:, None, None]          # bright at top, darker to horizon
    img[:horizon] = (sky * np.array([1.0, 0.85, 0.6])).astype(np.uint8)  # bluish (BGR)
    img[horizon:] = 90
    noise = rng.normal(0, 12, (h, w, 1))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    for x0 in (w * 0.3, w * 0.7):                     # two dashed lane lines in perspective
        for t in np.arange(0.0, 1.0, 0.12):
            y1, y2 = horizon + t * (h - horizon), horizon + (t + 0.06) * (h - horizon)
            xa = w / 2 + (x0 - w / 2) * (y1 - horizon) / (h - horizon)
            xb = w / 2 + (x0 - w / 2) * (y2 - horizon) / (h - horizon)
            cv2.line(img, (int(xa), int(y1)), (int(xb), int(y2)), (230, 230, 230), 6)
    for _ in range(int(rng.integers(5, 12))):          # buildings / cars as clutter
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(horizon - 150, h - 60))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 160)), y + int(rng.integers(20, 120))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def _fit_background(background: np.ndarray, wh: tuple[int, int], rng) -> np.ndarray:
    """Resize (keeping aspect) then random-crop any BGR background to exactly wh."""
    w, h = wh
    bh, bw = background.shape[:2]
    s = max(w / bw, h / bh)
    bg = cv2.resize(background, (max(w, round(bw * s)), max(h, round(bh * s))))
    y0 = int(rng.integers(0, bg.shape[0] - h + 1))
    x0 = int(rng.integers(0, bg.shape[1] - w + 1))
    return bg[y0:y0 + h, x0:x0 + w].copy()


JITTER = {'mild': (0.05, 0.10), 'strong': (0.20, 0.30)}


def synthetic_warp(ref_img: np.ndarray, background: np.ndarray, strength: str,
                   rng: np.random.Generator, wh: tuple[int, int] = SCENE_WH,
                   blur_sigma: tuple[float, float] = (0.6, 1.2), noise_std: float = 6.0):
    """Paste a perspective-warped reference onto a road background with exact ground truth.

    Inputs: ref_img BGR uint8 (the STORED reference image, so its frame matches refs);
    background any BGR image (resized/cropped to wh); strength 'mild' (each corner moved
    5-10% of the placed sign size) or 'strong' (20-30%); rng numpy Generator.
    Output: (scene BGR uint8 wh, H_true 3x3 float64 reference px -> scene px,
             corners_true (4, 2) TL,TR,BR,BL in scene px).
    The sign is placed with its longest side 220-360 px (about a close roadside sign in a
    1280x720 frame). Blur and noise are identical for both strengths so the only factor that
    changes between arms of E4 is the perspective strength.
    """
    lo, hi = JITTER[strength]
    w_s, h_s = wh
    rh, rw = ref_img.shape[:2]
    rc = ref_corners_of(rw, rh)
    margin = 5
    for _ in range(200):
        side = rng.uniform(220, 360)
        s = side / max(rw, rh)
        pw, ph = (rw - 1) * s, (rh - 1) * s
        size = max(pw, ph)
        x0 = rng.uniform(margin + hi * size, w_s - margin - pw - hi * size)
        y0 = rng.uniform(margin + hi * size, h_s - margin - ph - hi * size)
        base = np.array([[x0, y0], [x0 + pw, y0], [x0 + pw, y0 + ph], [x0, y0 + ph]])
        # random direction, magnitude in [lo, hi] * size: independent per corner, which is
        # what makes the view projective rather than affine
        ang = rng.uniform(0, 2 * np.pi, 4)
        mag = rng.uniform(lo, hi, 4) * size
        dst = base + np.stack([np.cos(ang), np.sin(ang)], 1) * mag[:, None]
        inside = (dst[:, 0].min() >= margin and dst[:, 1].min() >= margin and
                  dst[:, 0].max() <= w_s - 1 - margin and dst[:, 1].max() <= h_s - 1 - margin)
        if inside and _quad_ok(dst, rc, (h_s, w_s)):
            break
    else:  # practically unreachable; fall back to the unjittered placement
        dst = base
    # getPerspectiveTransform takes float32; round dst to float32 first and return that
    # rounded copy, so H_true maps the reference corners exactly onto corners_true
    dst = dst.astype(np.float32).astype(np.float64)
    H = cv2.getPerspectiveTransform(rc.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    bg = _fit_background(background, wh, rng)
    warped = cv2.warpPerspective(ref_img, H, wh, flags=cv2.INTER_LINEAR)
    # warp an all-ones mask the same way so edge pixels are alpha blended, not hard cut
    alpha = cv2.warpPerspective(np.full((rh, rw), 255, np.uint8), H, wh, flags=cv2.INTER_LINEAR)
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    scene = warped.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)
    scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(*blur_sigma))   # camera defocus / motion
    scene = scene + rng.normal(0, noise_std, scene.shape)               # sensor noise
    return np.clip(scene, 0, 255).astype(np.uint8), H, dst


def corner_error(H_est: np.ndarray | None, corners_true: np.ndarray, ref_corners: np.ndarray) -> float:
    """Mean Euclidean distance (scene px) between H_est-projected reference corners and the truth.

    Inputs: H_est 3x3 reference -> scene or None; corners_true (4, 2) scene px; ref_corners
    (4, 2) reference px. Output: float, inf if H_est is None or the projection is not finite.
    The 4 corners are landmarks independent of the SIFT keypoints, so unlike the inlier count
    this measures whether the alignment is actually right.
    """
    if H_est is None:
        return float('inf')
    p = cv2.perspectiveTransform(np.asarray(ref_corners, np.float64).reshape(-1, 1, 2),
                                 np.asarray(H_est, np.float64)).reshape(-1, 2)
    err = float(np.linalg.norm(p - np.asarray(corners_true, np.float64), axis=1).mean())
    return err if np.isfinite(err) else float('inf')


def quad_diagonal(corners: np.ndarray) -> float:
    """Mean length (px) of the two diagonals TL-BR and TR-BL of a (4, 2) quad: the sign's size
    in the scene, used to normalize corner error so thresholds transfer across sign sizes."""
    c = np.asarray(corners, np.float64)
    return float((np.linalg.norm(c[2] - c[0]) + np.linalg.norm(c[3] - c[1])) / 2)


def corner_error_norm(H_est, corners_true, ref_corners) -> float:
    """corner_error divided by the TRUE quad's diagonal (unitless; inf if H_est is None)."""
    return corner_error(H_est, corners_true, ref_corners) / max(quad_diagonal(corners_true), 1e-9)


def _is_success(status: str, err_norm: float, sc: dict) -> bool:
    """Success = matched AND normalized corner error below sign.success_norm."""
    return bool(status == 'matched' and err_norm < float(sc.get('success_norm', 0.03)))


def run_e4(refs: list[dict], backgrounds: list[np.ndarray], cfg: dict,
           n_per_ref: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Experiment E4: affine vs homography under mild and strong perspective (paired design).

    For each reference, each strength in cfg['sign']['e4']['strengths'] and n_per_ref trials,
    one synthetic scene is made and BOTH models are run on that same scene, so per-trial
    differences are paired. Only the reference itself is matched (the others are not part of
    the question). Output DataFrame columns: ref_id, strength, trial, model, status,
    n_matches, inliers, corner_err (px, inf unless matched), corner_err_norm (corner_err /
    true quad diagonal), corner_err_raw (px, from the RANSAC estimate before rejection),
    success (matched and corner_err_norm < sign.success_norm), success_px (matched and
    corner_err < sign.success_px, kept for comparison), time_ms (scene SIFT + matching + estimation).
    """
    sc = cfg['sign']
    n = int(n_per_ref if n_per_ref is not None else sc['e4']['n_per_ref'])
    success_px = float(sc.get('success_px', 10.0))
    rng = np.random.default_rng(seed)
    rows = []
    for ref in refs:
        for strength in sc['e4']['strengths']:
            for t in range(n):
                bg = backgrounds[int(rng.integers(len(backgrounds)))]
                scene, _, c_true = synthetic_warp(ref['image'], bg, strength, rng)
                for model in ('homography', 'affine'):
                    t0 = time.perf_counter()
                    r = match(scene, [ref], cfg, model=model)[0]
                    ms = (time.perf_counter() - t0) * 1000.0
                    err = corner_error(r['H_ref_to_img'], c_true, ref['corners'])
                    rows.append({'ref_id': ref['ref_id'], 'strength': strength, 'trial': t,
                                 'model': model, 'status': r['status'], 'n_matches': r['n_matches'],
                                 'inliers': r['inliers'], 'corner_err': err,
                                 'corner_err_raw': corner_error(r['H_raw'], c_true, ref['corners']),
                                 'corner_err_norm': err / quad_diagonal(c_true),
                                 'success': _is_success(r['status'], err / quad_diagonal(c_true), sc),
                                 'success_px': bool(r['status'] == 'matched' and err < success_px),
                                 'time_ms': ms})
    return pd.DataFrame(rows)


SUMMARY_NORMS = (0.01, 0.03, 0.05)


def summarize_e4(df: pd.DataFrame, norms=SUMMARY_NORMS, by=('strength', 'model')) -> pd.DataFrame:
    """Per group (default strength x model): n, success rate at the configured threshold,
    success at each normalized threshold in norms (columns succ@0.01 ...; for a
    success-vs-threshold curve), median corner error in px and normalized over ALL trials
    (inf counts as failure; the median stays defined while < 50% fail), median px over
    matched only, mean inliers, mean time. Works for run_e4 and run_real output."""
    g = df.groupby(list(by))
    out = pd.DataFrame({'n': g.size(), 'success_rate': g['success'].mean()})
    for t in norms:
        out[f'succ@{t:g}'] = g.apply(lambda d, t=t: ((d.status == 'matched') & (d.corner_err_norm < t)).mean(),
                                     include_groups=False)
    out['median_err_px'] = g['corner_err'].median()
    out['median_err_norm'] = g['corner_err_norm'].median()
    out['median_err_px_matched'] = g.apply(lambda d: d.loc[d.status == 'matched', 'corner_err'].median(),
                                           include_groups=False)
    out['mean_inliers'] = g['inliers'].mean()
    if 'time_ms' in df:
        out['mean_time_ms'] = g['time_ms'].mean()
    return out.reset_index()


def run_real(refs: list[dict], corners_json: str, image_root: str, cfg: dict,
             model: str | None = None, negatives: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate matching on real annotated photos (format: annotations/ref_signs/README.md).

    Inputs: refs from load_references; corners_json path to a list of
    {image, ref_id, corners [[x, y] x4] TL,TR,BR,BL in scene px}; image_root folder the
    'image' paths are relative to; cfg full config; model as in match().
    Outputs:
      rows: one row per annotation, columns image, ref_id, model, status, inliers, corner_err,
        corner_err_norm (inf on any failure, so failures count against success), success,
        error. An unreadable image or unknown ref_id is a row with status 'failed_error'.
      false_pos: one row per (image, ref) where the ref was NOT annotated in that image but
        match() said 'matched' (columns image, ref_id, model, inliers). Its length over
        n_images * n_refs - n_annotations gives the false-positive rate.
    Each image is matched once against ALL references, as the pipeline does.
    negatives: optional image paths (relative to image_root) that contain NONE of the references
      (e.g. annotations/sign_negatives.json); every 'matched' on them is a false positive.
    """
    import json
    sc = cfg['sign']
    model = model or sc.get('model', 'homography')
    with open(corners_json) as f:
        ann = json.load(f)
    by_id = {r['ref_id']: r for r in refs}
    per_image: dict[str, list[dict]] = {}
    for a in ann:
        per_image.setdefault(a['image'], []).append(a)
    for neg in negatives or []:
        per_image.setdefault(neg, [])   # no annotations: only the false-positive loop applies
    rows, fps = [], []
    for image_rel, anns in per_image.items():
        img = cv2.imread(os.path.join(image_root, image_rel), cv2.IMREAD_COLOR)
        res = {} if img is None else {r['ref_id']: r for r in match(img, refs, cfg, model)}
        for a in anns:
            r = res.get(a['ref_id'])
            row = {'image': image_rel, 'ref_id': a['ref_id'], 'model': model, 'status': 'failed_error',
                   'inliers': 0, 'corner_err': float('inf'), 'corner_err_norm': float('inf'),
                   'success': False, 'error': None}
            if img is None:
                row['error'] = 'unreadable image'
            elif r is None:
                row['error'] = 'ref_id not among loaded references'
            else:
                c_true = np.asarray(a['corners'], np.float64)
                err = corner_error(r['H_ref_to_img'], c_true, by_id[a['ref_id']]['corners'])
                en = err / max(quad_diagonal(c_true), 1e-9)
                row.update(status=r['status'], inliers=r['inliers'], corner_err=err,
                           corner_err_norm=en, success=_is_success(r['status'], en, sc),
                           error=r.get('error'))
            rows.append(row)
        annotated = {a['ref_id'] for a in anns}
        for rid, r in res.items():
            if rid not in annotated and r['status'] == 'matched':
                fps.append({'image': image_rel, 'ref_id': rid, 'model': model, 'inliers': r['inliers']})
    return (pd.DataFrame(rows), pd.DataFrame(fps, columns=['image', 'ref_id', 'model', 'inliers']))
