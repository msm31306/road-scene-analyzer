# Module contracts (lead-owned, binding for all module builders)

Source of truth for design: `docs/architecture.md` (Revision 2). Brief: `docs/brief.txt`.
This file pins the exact function names, signatures, array conventions and config keys so
modules built in parallel plug together. If you need to change a signature, say so in your
report instead of silently diverging.

## Global conventions

- Python 3.11, run everything with `.venv/bin/python` from the project root. Tests: `.venv/bin/python -m pytest tests -q`.
- Images are OpenCV BGR `uint8` arrays, shape `(H, W, 3)`. Masks are `uint8` with values 0 or 255.
- Points are `(x, y)` float arrays in pixels, origin top-left. Shape `(N, 2)`.
- Lane model in the top view (x as a function of y), per `lane.fit.model`: `line` (default) `x = a * y + b`, or `quadratic` `x = a * y**2 + b * y + c`. A lane is a tuple of float coefficients, highest power first (np.polyval order): `(a, b)` for a line, `(a, b, c)` for a parabola, or `None`. Evaluate with `lanes.lane_x(lane, ys)`; never unpack as `a, b = lane`.
- Homographies are 3x3 float64. Names state direction: `H_road` image -> top view, `H_inv` top view -> image, `H_ref_to_img` reference -> scene image.
- Missing values are `np.nan`, never `-2` (convert TuSimple's -2 on read).
- Failure is a value: functions return a `status` string, they do not raise on bad input images.
  Status vocabulary: `'ok'`, `'insufficient_evidence'` (lanes), `'matched'`, `'rejected_few_inliers'`, `'rejected_nonconvex'`, `'rejected_no_matches'`, `'failed_error'` (signs), `'processed'`, `'failed'`, `'not_classified'` (boxes).
- Config is a plain dict from `yaml.safe_load`. Read keys with `cfg['lane']['fit']['min_inliers']` style. No config classes. Booleans are YAML `true`/`false` (never `on`/`off`).
- Seeds: `rsa.train.set_seed(seed)` sets `random`, `numpy`, `torch`.
- Device: `rsa.models.get_device(pref='auto')` returns `torch.device` (mps > cuda > cpu). Only place that picks a device.
- Library first (approved): `RANSACRegressor`, `find_peaks`, `GroupShuffleSplit`, `sklearn.metrics`, `scipy.stats.bootstrap`, `sliding_window_view`, `cv2.morphologyEx(MORPH_TOPHAT)`, `cv2.polylines`. CNNs and the training loop are hand-written (graded). No config inheritance, no Protocol/interface classes, no frameworks (Lightning etc.).
- Code style: short plain functions with a docstring that says inputs, outputs, coordinate frame. Comments explain *why* (every team member must explain the code at a demo). No em dashes in docs or comments.

## Fixed constants

- TuSimple image size 1280x720.
- `EVAL_ROWS` (original-image y, 8 rows inside the road region) live in config `eval_rows`: `[430, 470, 510, 550, 590, 630, 670, 710]`.
- Object classes, index order fixed everywhere: `CLASSES = ['background', 'car', 'bus', 'motorcycle']` (config `object.classes`).
- Lane patch: 32x32x3 uint8, from the top view. Object crop: 64x64x3 uint8 letterboxed.

## rsa/data.py  (owner D)

```python
def read_tusimple(root: str, label_files: list[str]) -> pd.DataFrame
    # one row per labeled frame: image_id (raw_file relative path, str), clip_id (str, the clip folder),
    # path (abs path), h_samples (list[int]), lanes (list[list[float]] with np.nan for -2)
def rasterize_lanes(lanes, h_samples, shape_hw, thickness=10) -> np.ndarray      # uint8 0/255 mask, cv2.polylines per lane, splits at nan gaps
def ego_lanes(lanes, h_samples, img_w) -> tuple[int | None, int | None]           # index of left and right ego lane (nearest each side of image center at bottom labeled row)
def ego_ground_truth(lanes, h_samples, img_w, eval_rows) -> dict                   # {'left': np.ndarray(len(eval_rows)), 'right': ...} x in original px, nan where unlabeled (linear interp between labeled samples only)
def make_splits(df, group_col, seed, fracs=(0.7, 0.15, 0.15)) -> dict[str, list[str]]  # GroupShuffleSplit twice; returns {'train','val','test'} -> image_ids
def write_splits(splits: dict, out_dir: str, prefix: str) / read_splits(out_dir, prefix) -> dict
def lane_patches(image, label_mask, H_road, topview_wh, cfg, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # (N,32,32,3) uint8, (N,) int64 labels {0,1}, (N,) uint8 hard_negative flag. Cut in the top view with sliding_window_view.
def read_bdd(labels_json: str, keep=('car','bus','motorcycle')) -> pd.DataFrame
    # image_id, x, y, width, height, label, plus attributes weather, timeofday, occluded, truncated
def letterbox_crop(image, x, y, w, h, size=64, pad=0.10) -> np.ndarray             # (size,size,3) uint8
def object_crops(image, boxes_df, cfg, rng) -> tuple[np.ndarray, np.ndarray]      # crops, int labels in CLASSES order, incl. sampled background crops
def difficulty_tag(...) -> str                                                     # one of 'easy','shadow','night','faded','occluded'
def save_npz(path, **arrays) / load_npz(path) -> dict
def prep_tusimple(cfg) / prep_bdd(cfg)                                             # main.py prep subcommands; write cache/*.npz and splits/*
```
Cache file names: `cache/lane_patches_{split}.npz` with keys `x (N,32,32,3) uint8, y (N,) int64, src (N,) str image_id, hard (N,) uint8`;
`cache/object_crops_{split}.npz` with keys `x (N,64,64,3) uint8, y (N,) int64, src (N,) str`.
Splits: `splits/tusimple_{train,val,test}.txt`, `splits/bdd_{train,val,test}.txt`, one image_id per line.
Test fixtures: `tests/fake_data.py` with `make_fake_tusimple(root, n_clips, frames_per_clip, seed)` and `make_fake_bdd(root, n_images, seed)` that write files in the real on-disk formats (synthetic road images with painted dashed lanes, a few dark "shadow" bands, rectangles for vehicles).

## rsa/lanes.py  (owner A; `patch_filter` owner C but built in the same file)

```python
def load_camera(path) -> dict                      # yaml with src (4x2), dst (4x2), topview_wh [w, h]
def road_homography(cam: dict) -> tuple[np.ndarray, np.ndarray]     # H_road, H_inv via cv2.getPerspectiveTransform
def roi_mask(shape_hw, cam) -> np.ndarray          # trapezoid = the 4 src points, uint8 0/255
def preprocess(img, cfg) -> dict                   # {'gray':..., 'hsv':..., 'smooth':...} per cfg lane.color / lane.filter
def candidates(img, cam, cfg) -> np.ndarray        # binary candidate mask in IMAGE space, ROI applied
def to_topview(img, mask, H_road, topview_wh) -> tuple[np.ndarray, np.ndarray]   # image linear, mask nearest
def patch_filter(top_img, top_mask, score_patches, cfg) -> tuple[np.ndarray, dict]
    # cells size=cfg patch.size stride=patch.stride via sliding_window_view; score only cells with >= min_candidates pixels,
    # one batched call; pixel survives if max score of covering cells > threshold. info: n_cells_scored, n_removed_pixels, ...
def patch_scores(top_img, top_mask, score_patches, cfg) -> tuple[np.ndarray, dict]   # float32 max-covering-cell score map, -inf = unscored
def weights_from_scores(score_map, top_mask, cfg) -> np.ndarray   # soft mode: P**lane.soft.gamma, lane.soft.unscored_weight if unscored, 0 off candidates
def soft_weights(top_img, top_mask, score_patches, cfg) -> tuple[np.ndarray, dict]   # patch_scores + weights_from_scores
def fit(top_mask, cfg, weights=None, expected_x=None) -> tuple[dict, str, dict]   # lanes {'left': coeffs|None, 'right': ...}, status, info (peaks, inlier counts, ratios, model, quad_fallback)
    # expected_x [left, right] overrides the calibrated prior lane.fit.expected_x for peak picking (temporal mode).
    # lane.fit.model quadratic: RANSAC on [y, y^2] (min_samples 3), |a| <= lane.fit.quad_max_abs_a (inside RANSAC and after the refit),
    # inlier rows must span >= lane.fit.quad_min_span of the top-view height; otherwise that side falls back to the line fit.
    # weights (soft mode): weighted column histogram; RANSAC on pixels with w >= lane.soft.min_weight, weighted final fit,
    # min_inliers / min_ratio on inlier weight sums. weights=None is the unweighted fit.
def ransac_quadratic(ys, xs, residual_threshold, max_trials, seed=0, sample_weight=None, max_abs_a=None) -> tuple[tuple | None, np.ndarray | None]   # ((a,b,c), inliers)
def lane_x(lane, ys) -> np.ndarray                 # x of a line or polynomial lane at TOP rows ys
def fit_context(top_mask, cfg, weights=None) / pick_peaks(ctx, cfg, expected_x=None) / fit_side(ctx, peak, cfg)   # the three parts of fit()
def to_image(lanes, H_inv, topview_wh, eval_rows) -> dict    # {'left': np.ndarray x at eval_rows (nan if invalid), 'right': ...}; evaluates lines and polynomials
def lane_polyline_image(lane, H_inv, topview_wh, n=50) -> np.ndarray | None   # (n,2) image-space points for drawing
def run_lanes(img, cam, cfg, score_patches=None) -> dict
    # convenience: candidates -> to_topview -> (CNN step if cfg lane.patch_filter: lane.patch_filter_mode hard = patch_filter,
    # soft = soft_weights) -> fit -> to_image.
    # returns dict with keys: mask, top_img, top_mask, top_mask_filtered, top_weights (soft mode, else None), lanes, status,
    # x_at_rows, info, timings_ms
def lane_evidence(img, cam, cfg, score_patches=None) -> dict   # candidates -> to_topview -> CNN step; shared by run_lanes and the clip loops
def track_new() / track_step(track, meas, cal, cfg, h, w) / track_lanes(track, cfg, h) / sequence_step(track, ctx, cfg, fit_cache=None)
    # temporal mode over one clip (frames in time order; main.clip_pass, ldw.clip_offsets and video.run_video loop over the frames):
    # per frame lane_evidence -> fit_context -> sequence_step (peak prior = tracked bottom x per side, calibrated prior for an
    # untracked side) -> per-side constant-position Kalman filter on the lane's x at the top / middle / bottom top-view rows
    # (lane.temporal: q, r px^2; gate_px on the bottom x; re-acquire when both calibrated-prior sides sit ~one lane width
    # (reacq_tol) from the track for reacq_k frames; drop a side after max_miss misses). An unreadable frame is track_step(track, {}, {}, ...).
```
`lane_status = 'ok'` only if BOTH left and right are fitted; per-side None otherwise. (Metric uses per side.)

## rsa/signs.py  (owner B)

```python
def load_references(ref_dir, nfeatures=2000) -> list[dict]   # {'ref_id','image','kp','des','corners' (4,2) ref px: TL,TR,BR,BL}
def match(image, refs, cfg, model='homography') -> list[dict]
    # per reference: {'ref_id','H_ref_to_img' (3x3 or None),'n_matches','inliers','corners_img' (4,2) or None,'status'}
    # affine model: cv2.estimateAffine2D, stored as 3x3 with last row [0,0,1]
def synthetic_warp(ref_img, background, strength, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # strength 'mild' (5-10% corner jitter) or 'strong' (20-30%); returns scene, H_true (ref->scene), true corners (4,2)
def corner_error(H_est, corners_true, ref_corners) -> float  # mean L2 px of projected ref corners, inf if H_est None
def run_e4(refs, backgrounds, cfg, n_per_ref, seed) -> pd.DataFrame   # rows: ref_id, strength, model, status, inliers, corner_err
```

## rsa/models.py, rsa/train.py  (owner C)

```python
# models.py
class LaneCNN(nn.Module)      # 3x[Conv3x3,BN,ReLU,MaxPool2] 32-64-128, GAP, Linear(128,1) -> logit
class ObjectCNN(nn.Module)    # 4x[...] 32-64-128-256, GAP, Dropout 0.3, Linear(256,4)
class DenseMLP(nn.Module)     # Flatten, 64*64*3 -> 512 -> 128 -> 4
def build_model(name: str, num_classes: int) -> nn.Module   # 'lane_cnn' | 'object_cnn' | 'dense'
def get_device(pref='auto') -> torch.device
def to_input(x_uint8_nhwc, device) -> torch.Tensor           # float32 NCHW in [0,1], normalized the same way in train and inference
def make_patch_scorer(weights_path, device) -> Callable      # (N,32,32,3) uint8 BGR -> (N,) float P(lane), batched, inference_mode
def make_crop_classifier(weights_path, device, model_name) -> Callable  # (N,64,64,3) -> (labels int (N,), scores float (N,))
# train.py
def set_seed(seed)
def train(cfg_train: dict, data_dir: str, run_dir: str) -> dict   # writes best.pt, curves.csv, curves.png, config.yaml, meta.json (git hash, hardware, seed, counts)
def predict(model, x_uint8, device, batch=512) -> np.ndarray      # logits/probs
```
Weights file stores `{'state_dict', 'model_name', 'num_classes', 'normalize': {...}, 'classes'}` so inference never needs the config.

## rsa/evaluate.py  (owner E)

```python
def lane_abs_errors(pred: dict, gt: dict) -> dict              # per side arrays of |pred-gt|, nan where gt nan; pred nan where gt valid counts as invalid
def lane_image_summary(pred, gt) -> dict                       # mae (mean over valid rows both sides), valid (bool: both sides predicted where gt exists)
def paired_bootstrap_ci(diffs, n_resamples=10000, seed=0, confidence=0.95) -> dict   # scipy.stats.bootstrap BCa; {'mean','low','high','n'}
def candidate_pr(pred_mask, label_mask) -> dict                # pixel precision/recall (label dilated by tolerance)
def classification_metrics(y_true, y_pred, classes) -> dict    # accuracy, macro_f1, per-class p/r/f, confusion matrix list
def save_confusion(cm, classes, path)
def per_tag_table(df, tag_col, metric_cols) -> pd.DataFrame     # overall + each tag, with n
def seed_summary(values) -> dict                                # mean, std over seeds
```

## rsa/pipeline.py, main.py  (owner E)

```python
@dataclass
class FrameResult:
    image_id: str
    image_wh: tuple[int, int]
    H_road: np.ndarray
    lanes: dict          # {'left': coeffs|None, 'right': ...} top view; (a,b) line or (a,b,c) quadratic
    lane_status: str
    lane_x_at_rows: dict # {'left': list, 'right': list}, original px at eval_rows
    lane_polylines: dict # {'left': (n,2) array or None, ...} original px for drawing
    boxes: pd.DataFrame  # input columns image_id,x,y,width,height + predicted_class, score, status
    signs: list[dict]
    timings_ms: dict[str, float]
    top_img: np.ndarray | None = None
    top_mask: np.ndarray | None = None
def load_config(path) -> dict
def run(image, image_id, boxes, cam, cfg, score_patches=None, classify_crops=None, refs=None) -> FrameResult
def export(fr, image, out_dir) -> dict      # writes {id}_overlay.png, {id}_topview.png, {id}_geometry.json, appends rows to predictions.csv; returns paths
    # geometry JSON lanes: {'model': <text>, 'params': {side: None | {'model': 'line'|'quadratic', 'coeffs': [..highest power first..],
    #   'a', 'b'[, 'c']}}, ...}; top-level 'model' stays 'x = a*y + b in topview px' unless a quadratic lane is present.
```
`main.py` subcommands: `prep`, `train`, `predict`, `evaluate`, `exp`, `demo`. `python main.py exp configs/E1.yaml` runs one experiment end to end.

## Config keys (see configs/E1.yaml for the full canonical file)

E1c (optional, `lane.temporal`): `sequence_step` / `track_step` / `track_lanes` accept keys assoc (side|nearest), init_tol, swap_centre, swap_margin, gate_sigma, reacq_mode (both_shift|side), implied_side, width_source (calibrated|tracked); absent or default = E1b behaviour. `track_lanes` gains optional `w=`; the track dict adds n_swapped, side_reacq, cal_prev, width.

E12 (optional, `lane.fit.method: ransac | hough`, absent = ransac unchanged): `hough_line(top_mask_side, cfg) -> ((m, b) | None, info)` runs cv2.HoughLinesP on one side's band mask with lane.fit.hough {rho, theta_deg, threshold, min_line_length, max_line_gap, angle_max_deg}; segments beyond angle_max_deg from vertical are dropped; each segment's line is voted by the summed length of segments within residual_threshold; the top line's supporters get a length-weighted least-squares fit, re-selected and refitted once. `_hough_fit` uses the same two-pass band and min_inliers / min_ratio checks as `_robust_fit`; failure reason 'hough_no_line'. Line model only, ignores soft weights. main.run_e1 arms accept fit_method.

## rsa/ldw.py, rsa/tracking.py, rsa/video.py  (phase 3: lane-departure warning, video mode; E7)

```python
# ldw.py: offset at image row ldw.row_y (710 = bottom row of the top view), IMAGE px, > 0 = vehicle right of lane centre.
# ASSUMPTIONS: camera on the vehicle centre line (ldw.camera_x = 640); lane width ldw.lane_width_m = 3.7 m; metres use ONE
# constant scale lane_width_m / calibrated_lane_width_px (lane.fit.expected_x mapped to the image, ~1006 px at y=710).
def calibrated_lane_width_px(cfg, cam, row_y=None) -> float
def lateral_offset(x_left, x_right, camera_x, lane_width_px) -> tuple[float, int]   # (offset px or nan, sides used 0/1/2); one side: centre = side +- width/2
def px_to_m(offset_px, lane_width_px, lane_width_m=3.7)
def gt_bottom_x(lanes_gt, h_samples, img_w, row_y, max_extrap_px=160.0) -> dict    # GT ego x at row_y (line through lowest 5 labeled samples)
def warning_new() -> dict / warning_step(state, offset_m, threshold_m, k) -> dict    # state['on'] in {-1 left, 0, +1 right}; on after k frames above, off after k below; nan keeps state
def warning_sequence(offsets_m, threshold_m, k) -> np.ndarray / gt_warning(offset_gt_m, threshold_m) -> np.ndarray
def warning_metrics(pred, gt) -> dict            # sided: a TP needs the same side; accuracy, precision, recall, f1, counts
def clip_offsets(frames, cam, cfg, scorer) -> dict   # single-frame cnn and cnn+temporal lane x at row_y per frame (one evidence pass)
def offsets_cache(cfg, split, scorer=None, cam=None, limit=None) -> pd.DataFrame   # resumable runs/<name>/cache/<split>.jsonl
def tune_ldw(offs, gt_m, cfg) -> tuple[dict, pd.DataFrame]   # VAL only: threshold_m (>= ldw.tune.min_gt_pos val positives, best cnn_temporal F1), then k per arm
def run_e7(cfg, limit=None) -> dict              # writes runs/E7/{metrics.md, metrics.json, per_image.csv, per_image_val.csv, tune_grid.csv, tuned.yaml}

# tracking.py: SORT-style, plain dict state. Boxes x, y, w, h IMAGE px. Kalman state [cx, cy, w, h, vcx, vcy, vw, vh].
def iou_matrix(a, b) -> np.ndarray / associate(pred_boxes, det_boxes, iou_thr) -> (matches, unmatched_tracks, unmatched_dets)  # Hungarian (scipy linear_sum_assignment)
def tracker_new() -> dict
def tracker_step(state, det_boxes=None, det_probs=None, tc=None) -> tuple[dict, list[dict]]
    # det_boxes None = frame without proposals (predict only). det_probs (N, K) CALIBRATED class probabilities.
    # rows: track_id, x, y, width, height, label / prob (argmax of the MEAN probabilities of the track), raw_label / raw_prob
    # (this frame's own CNN output, None if unobserved), observed, hits. tc = config video.track.
def track_label(track) / all_tracks(state) / flip_rate(labels)

# video.py
def make_prob_classifier(weights_path, device=None, logit_bias='auto', temperature='auto')   # crops -> (N, K) calibrated probs
def load_models(cfg, lane_weights=None, object_weights=None) -> (score_patches, probs_fn)      # load once, pass as models_
def run_video(cfg, src, out_path, lane_weights=None, object_weights=None, propose_every=None, max_frames=None,
              proposer=None, models_=None, write_video=True, progress=None) -> dict
    # src: video file or folder of frames (natural order). Frames are center-cropped to 1280x720 (TuSimple camera yaml).
    # Writes out_path (.mp4, fourcc video.fourcc = mp4v), <stem>_tracks.csv, <stem>_frames.csv, <stem>_summary.json.
    # Returns the summary (n_frames, fps, ms_per_frame, ms_per_stage, ldw, tracks stats, out paths, track_list).
def run_proxy(cfg, out_dir='runs/video/proxy', propose_every=None, write_video=True) -> dict   # proxy stats, resumable
def benchmark(cfg, out_path='runs/video/runtime.json', every_list=(1, 5, 10), n_clips=5) -> pd.DataFrame
```
Config blocks (configs/E7.yaml): `ldw` {row_y, camera_x, lane_width_m, gt_max_extrap_px, crossing_frac, threshold_m, k_hyst,
k_temporal, tune}, `video` {proposer, propose_every, device, det_score_thr, det_min_side, sw_score_thr, fps, fourcc, max_frames,
ldw, track {iou_thr, max_age, min_hits, q_pos, q_vel, r}, proxy {split, every, propose_every}}.
No ground-truth tracks exist in our data: tracking is reported with proxy statistics only (track lengths, label flips).

## rsa/distance.py (phase 3 feature C; E8)
```
# Frames: PLANE m X = sx*u, Y = -sy*v (TOP px); VEHICLE: forward_m = Y - C_Y, lateral_m = X - C_X.
# ASSUMPTIONS: flat road, box bottom-centre on the road, lane width 3.7 m, dash period 12.19 m, principal point = image
# centre, class heights distance.class_height_m. sx, sy MEASURED on TuSimple train (runs/E8/calib.yaml).
def build_camera(cfg, cam=None) -> dict          # K, R, t, f, C, height_m, pitch_deg, sx, sy, H_road, image_wh, status
def camera_from_homography(H_road, sx, sy, image_wh, principal_point=None) -> dict   # f from |r1| = |r2|
def ground_points(xy, camera) -> dict            # forward_m, lateral_m, v_top, valid (below horizon)
def size_depth(h_px, H_real, f) / depth_to_forward(xy, depth, camera)
def estimate_distances(boxes, labels, cfg, camera, image_wh=None) -> list[dict]
    # {distance_m, method 'ground_plane'|'size_prior'|'none', ground_m, lateral_m, size_m, ground_sigma_1px_m, flags}
    # flags: outside_ground_plane, beyond_calibrated_range, truncated_bottom, truncated_top, unknown_class_height,
    # high_variance_class, camera_mismatch (method 'none')
def distance_label(d) -> str
def lead_gaps(dists, labels, cfg) -> list[dict]   # GUI: {lane (round(lateral/lane_width), 0 = ego), ahead, gap_m, overlap, lead}
    # gap_m = forward(ahead) - forward(self) - class_length_m[self]; ground-plane only, <= gap_max_m (80); from <= gap_from_max_m (50)
def gap_label(g) -> str                          # 'gap 12 m' or ''
def run_e8(cfg, limit=None) -> dict              # runs/E8/*
```

## rsa/gradcam.py (phase 3 feature D: Grad-CAM; E9)
```
# Hand-written Grad-CAM: forward hook + tensor gradient hook (no module backward hook: our ReLUs are in place).
# Maps float32 (N, H, W) in [0, 1] in CROP px. Explained class defaults to the GUI's class (argmax after the logit bias).
DEFAULT_LAYER = {'ObjectCNN': 'features.2.2', 'LaneCNN': 'features.2.2'}   # chosen on val (runs/E9/tuned.yaml)
def gradcam(model, x, target_class=None, layer=None, logit_bias=None, return_logits=False) -> np.ndarray
def overlay(img_bgr, heat, alpha=0.45, colormap=cv2.COLORMAP_JET, size=None) -> np.ndarray
def explain_crop(model_or_weights, crop_bgr, target_class=None, layer=None, logit_bias='auto', temperature='auto',
                 device='cpu', alpha=0.45, size=192, return_info=False)   # overlay or (overlay, {class, class_name, prob, probs, heat})
def explain_box(model_or_weights, image_bgr, box_xywh, crop=64, pad=0.10, **explain_crop_kwargs)
def load_explainer(weights_path, device='cpu', logit_bias='auto', temperature='auto') -> (model, bias, T)
def deletion_insertion(model, crops, heat, target, steps=64, ...) -> dict
def run_e9(cfg, limit=None) -> dict   # runs/E9/*
```

## rsa/flow.py (optical flow for video input; E10)
```
# IMAGE px of the 1280x720 frame; lost point = nan. Ego model fitted on road points below the horizon (a plane gives an
# exact homography between two views); residual = object motion + off-plane parallax.
def detect_corners(gray, fc, mask=None) -> np.ndarray            # Shi-Tomasi
def lk_step(g0, g1, p0, cfg, init=None) -> dict                  # p1, fb_err, status (FB <= flow.fb_thresh_px)
def dense_flow(g0, g1, fb_cfg) / flow_to_color(flow)             # Farneback
def draw_flow_arrows(img, p0, p1, status, scale=1.0, ...) -> np.ndarray
def fit_ego_motion(p0, p1, ec) -> (H | None, inliers)
def track_clip(grays, cfg, boxes=None) -> dict
def predict_arms(grays, pts, cfg, clip=None, boxes=None) -> {arm: (P, T, 2)}   # lk_fb, lk_nofb, lk_ego_init, ego_h, const
def classify_failures(pair, g0, g1, boxes0, boxes1, cfg) -> causes
def evaluate_labels(cfg, clips) -> {'status': 'ok' | 'pending manual labels', ...}
def video_arrows_step(state, img_bgr, cfg, canvas=None)          # run_video when video.flow_arrows (default false)
def run_e10(cfg, limit=None) -> dict                             # runs/E10/*
# Manual labels: annotations/flow_points/<date>_<clip>.json written by tools/label_points.py
```

## rsa/own.py (own phone videos, held-out lane test; E11)
```
# image_id = '<session>/<frame>'. Labels: annotations/own_lanes/<session>.json (per-row x at the 8 eval rows, null = not visible, tag)
def select_frames(manifest, per_session, min_total) -> pd.DataFrame
def load_labels(labels_dir, eval_rows, selection=None) -> dict
def camera_from_lane_clicks(pts, widen=0.4, ...) -> cam      # camera_tusimple rule
def camera_from_vp(vp, base_cam, ...) -> cam                 # GUI auto camera, rows 420/710
def run_e11(cfg, scorer=None, limit=None) -> dict            # arms x cameras (own, tusimple); 'pending: no labels yet' without labels
# Tools: tools/own_data.py {extract, select, camera, status}; tools/label_lanes.py
```
