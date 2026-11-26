# Module contracts (lead-owned, binding for all module builders)

Source of truth for design: `docs/architecture.md` (Revision 2). Brief: `docs/brief.txt`.
This file pins the exact function names, signatures, array conventions and config keys so
modules built in parallel plug together. If you need to change a signature, say so in your
report instead of silently diverging.

## Global conventions

- Python 3.11, run everything with `.venv/bin/python` from the project root. Tests: `.venv/bin/python -m pytest tests -q`.
- Images are OpenCV BGR `uint8` arrays, shape `(H, W, 3)`. Masks are `uint8` with values 0 or 255.
- Points are `(x, y)` float arrays in pixels, origin top-left. Shape `(N, 2)`.
- Lane line model in the top view: `x = a * y + b` (x as a function of y). A lane is `(a, b)` tuple of floats or `None`.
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
def fit(top_mask, cfg) -> tuple[dict, str, dict]   # lanes {'left': (a,b)|None, 'right': ...}, status, info (peaks, inlier counts, ratios)
def to_image(lanes, H_inv, topview_wh, eval_rows) -> dict    # {'left': np.ndarray x at eval_rows (nan if invalid), 'right': ...}
def lane_polyline_image(lane, H_inv, topview_wh, n=50) -> np.ndarray | None   # (n,2) image-space points for drawing
def run_lanes(img, cam, cfg, score_patches=None) -> dict
    # convenience: candidates -> to_topview -> (patch_filter if cfg lane.patch_filter) -> fit -> to_image.
    # returns dict with keys: mask, top_img, top_mask, top_mask_filtered, lanes, status, x_at_rows, info, timings_ms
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
    lanes: dict          # {'left': (a,b)|None, 'right': ...} top view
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
```
`main.py` subcommands: `prep`, `train`, `predict`, `evaluate`, `exp`, `demo`. `python main.py exp configs/E1.yaml` runs one experiment end to end.

## Config keys (see configs/E1.yaml for the full canonical file)
