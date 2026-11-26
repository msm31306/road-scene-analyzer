

# Road Scene Analyzer: technical plan and architecture
 · 

## Summary
Build one small Python package of 7 modules on top of OpenCV, scikit-learn, SciPy and PyTorch, driven by one YAML file per experiment. The team writes the glue, the two CNNs and the training loop. Libraries do RANSAC, homographies, SIFT, splits, metrics and statistics. Revision 2 (Nov 24) applies a 12-point engineering review and a library-first pass; changes are listed in the last section.
**Design principles (each one maps to a brief requirement or a grading weight):**
- 
**Library first, hand-written only where the brief grades it.** Reason: every member must explain the code at the demo. Less custom code means less to explain and fewer bugs. The brief allows OpenCV, NumPy and PyTorch and asks you to explain the operations, not to reimplement them.
- 
**Stages are plain functions** (image + config in, result out). Reason: the brief requires comparisons that change one factor at a time; a function is swapped by one config key.
- 
**One result record per image** (`FrameResult`). Reason: the overlay, top view, prediction CSV and geometry JSON are all rendered from it, so they cannot disagree.
- 
**Splits are fixed files, made once, before any cropping.** Reason: the brief forbids leakage and requires fixed train/val/test lists.
- 
**Failure is a value, not an exception.** Reason: the brief requires failed inputs to be counted. Each stage returns a `status`.
**Assumption:** Python 3.11, OpenCV 4.x (SIFT in the main package since 4.4), PyTorch 2.x with MPS, scikit-learn 1.x, SciPy 1.x. The team writes the code; this doc only specifies it.

## System architecture
The lane, object and sign paths run independently on the same image and write into one `FrameResult`; every saved file is rendered from that record.
With the patch filter off, the warped mask goes straight to the histogram and RANSAC step, so Experiment 1 changes exactly one box. **Coordinate frames:** original image pixels (boxes, overlays, metrics), top-view pixels (patches and RANSAC, arbitrary scale), reference-sign pixels (SIFT only). Every homography is stored with its direction: `H_road` maps image to top view, `H_``ref_to_img` maps a reference to the image.

## Repository layout
Seven modules, one owner each, one CLI entry point. Data, caches and runs stay outside git.` FrameResult -> overlay, top view, CSV, JSON
    evaluate.py   # E: metrics, bootstrap CIs, per-tag tables, plots
  notebooks/      # exploration and report figures only; no logic lives here
  tests/test_geometry.py     # homography round trip, RANSAC on synthetic lines, metric sanity
  data/  cache/  runs/       # gitignored]]>

## What libraries replace
Every row below was custom code in revision 1 or would be by default. Hand-written code stays only for the parts the brief grades as your own design: the CNN architectures, the training loop, the patch-filter logic, and the pipeline glue.
Job
Library call
Replaces
Notes
Lane RANSAC fit
`sklearn.linear_model.RANSACRegressor` on x = a*y + b
~40 lines of hand-written RANSAC
Brief requires RANSAC, not your own implementation. Explain `residual_threshold`, `max_trials` in the report
Left/right lane seeds
`scipy.signal.find_peaks` on a column histogram
fixed center split
`distance` = minimum lane spacing in top-view px
Road homography
`cv2.getPerspectiveTransform`, `cv2.warpPerspective`, `cv2.perspectiveTransform`
nothing custom
4 points picked once with `matplotlib.pyplot.ginput`
Sign matching
`cv2.SIFT_create`, `cv2.BFMatcher.knnMatch`, `cv2.findHomography(RANSAC)`, `cv2.estimateAffine2D`
nothing custom
Affine vs homography = one flag
Synthetic sign warps (E4)
`cv2.getPerspectiveTransform` on jittered corners + `cv2.warpPerspective`
collecting strong-perspective photos
Exact ground-truth H, so corner error is exact
Bright-marking test
`cv2.morphologyEx(MORPH_TOPHAT)`
hand-tuned brightness rules
Used for dash-gap filtering and candidates
Label rasterizing
`cv2.polylines`
custom drawing
Lane mask from TuSimple points
Patch grid
`numpy.lib.stride_tricks.sliding_window_view`
Python loops over cells
One batch per image, no copies until needed
Splits by recording
`sklearn.model_selection.GroupShuffleSplit`
custom split script
`groups` = clip or video id
Augmentation
`torchvision.transforms.v2.RandomAffine`
custom affine code
albumentations not needed
Classification metrics
`sklearn.metrics`: `accuracy_score`, `f1_score(average='macro')`, `confusion_matrix`, `ConfusionMatrixDisplay`, `precision_recall_fscore_support`
custom metric code

Confidence intervals
`scipy.stats.bootstrap` on per-image paired differences
custom resampling
BCa method, 10k resamples
Optional ResNet-18
`torchvision.models.resnet18(weights='DEFAULT')`

Only if time remains
Optional video motion
`cv2.calcOpticalFlowPyrLK` on TuSimple 20-frame clips

Extension only
Optional Hough baseline
`cv2.HoughLinesP`

Extension only
Box and corner labeling
makesense.ai (free, browser, exports CSV) or CVAT
a custom OpenCV click tool
~50 images of boxes, ~25 sign polygons
Configs
`yaml.safe_load` into a dict
config inheritance, frozen config classes
One complete file per experiment is easier to explain
**Removed as unnecessary:** config inheritance, `Protocol` interface classes, a separate cache module (now `np.savez_compressed` in `data.py`), 6 thin CLI scripts (now one `main.py`), and hand-vectorized RANSAC.

## Interfaces and data contracts
The classical pipeline and the CNNs meet at exactly two points, both plain callables: a **patch scorer** that keeps candidate pixels in accepted top-view cells, and a **crop classifier** that labels supplied boxes. Everything else passes one dataclass.` top view
    lanes: dict                   # {'left': (a, b) or None, 'right': ...}, x = a*y + b in top view
    lane_status: str              # 'ok' | 'insufficient_evidence'
    boxes: pd.DataFrame           # input columns x, y, width, height + predicted_class, score, status
    signs: list[dict]             # {'ref_id', 'H_ref_to_img', 'inliers', 'status'}
    timings_ms: dict[str, float]

# The two CNN seams: any function with this shape plugs in
score_patches: Callable[[np.ndarray], np.ndarray]                       # (N,32,32,3) uint8 -> (N,) P(lane)
classify_crops: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]   # (N,64,64,3) -> labels, scores]]>
Function
Input
Output
Owner
`lanes.candidates`
BGR image, cfg
binary candidate mask (image space)
A
`lanes.to_topview`
image, mask, `H_road`
top-view image and mask
A
`lanes.patch_filter`
top-view image and mask, `score_patches`, threshold t
filtered top-view mask
C
`lanes.fit`
top-view mask, cfg
left and right (a, b) or None, status
A
`lanes.to_image`
lane params, `H_inv`, eval rows
x at each row in original pixels
A
`signs.match`
image, reference set, `model='homography' or 'affine'`
list of match dicts
B
`pipeline.run`
image, boxes, both seams, cfg
`FrameResult`
E
`pipeline.export`
`FrameResult`
overlay PNG, top-view PNG, CSV rows, geometry JSON
E
**Contract rules:**
- 
Every matrix name states its direction (`H_road`: image to top view; `H_ref_to_img`: reference to image). The brief asks for mapping direction and canvas offsets.
- 
Inference never reads ground truth. `evaluate.py` joins labels by `image_id` from separate files.
- 
`score_patches = lambda p: np.ones(len(p))` makes the CNN path identical to the classical path. That one-line test proves Experiment 1 changes only one factor.

## Data pipeline
Raw datasets are read once with pandas, split by recording, cut into patches and crops, and saved as `.npz`. Training never touches a JPEG. Two small hand-labeling jobs remain: object boxes on about 50 TuSimple test images, and 4 corners on about 25 real sign examples.
Dataset
Used for
Split unit
Notes (from memory: verify in the first hour after download)
TuSimple
lane pipeline, lane patches, lane metric, end-to-end overlays
clip folder
1280x720; labels = lane x at fixed rows (`h_samples`), x = -2 when absent; lines run through dash gaps
CULane
hard-case lane test set only
video folder
official test category lists (night, shadow, no line, and so on) become difficulty tags; download only the test part
BDD100K detection
object crops for training and validation
image (each is from a distinct video)
keep car, bus, motorcycle; drop truck, bicycle, rider, and so on
Own: 5-10 reference signs or landmarks
sign matching references
n/a
frontal, large, textured; phone photos
Own: ~25 real sign photos + synthetic warps
sign test set
reference id
real photos for success rate; synthetic warps with exact H for E4
Own: boxes on ~50 TuSimple test images
object test set on the lane domain + overlays
clip
needed because TuSimple has no vehicle boxes
**Steps (one ****`main.py prep`**** subcommand each):**
- 
**Splits.** `GroupShuffleSplit` with `groups` = clip or video id, 70/15/15, fixed seed, written to `splits/` and committed. TuSimple's official test set stays the lane test set.
- 
**Ego lane ground truth.** For each TuSimple image, take the nearest labeled lane on each side of the image center at the bottom labeled row as left and right. Evaluate at 8 fixed rows inside the road region; skip rows where that lane is unlabeled.
- 
**Lane patches, in the top view.** Warp image and rasterized label mask (`cv2.polylines`, width ~10 px) with `H_road`. Cut 32x32 cells with `sliding_window_view`. Positive = cell on the label line AND at least k bright marking pixels by `MORPH_TOPHAT`. Drop on-line cells with no marking (dash gaps). Negatives = off-line cells, at least 30% of them hard (high Canny response: shadows, cracks, vehicle edges).
- 
**Object crops.** BDD boxes padded 10%, letterboxed to 64x64, boxes under 24 px on the short side dropped. Background = hard crops (traffic signs, guardrails, partly visible vehicles under 30% visible) plus some road crops. Cap car to balance, log true counts per class.
- 
**Save.** One `np.savez_compressed` per split with uint8 arrays, labels and source image id. A unit test checks that no source id appears in two splits.
**Difficulty tags.** Every test image gets one tag (`easy`, `shadow`, `night`, `faded`, `occluded`) from CULane category lists and BDD weather and time-of-day attributes. Every metric is reported overall and per tag, as the brief requires.

## Classical CV components
Everything after candidate extraction happens in the bird's-eye view. There, lanes are near-parallel vertical lines of constant width, which makes the patch CNN scale-invariant and the RANSAC line model correct.
**1. Preprocess and candidates** (`lanes.candidates`)
- 
ROI: the trapezoid given by the 4 homography source points.
- 
Color: compare grayscale vs HSV. In HSV, white = low S and high V; yellow = H about 15 to 35 (OpenCV's 0 to 179 scale) with high S.
- 
Filters: compare Gaussian 5x5 vs bilateral (d=9). The brief requires at least two settings.
- 
Candidates = (color mask OR `MORPH_TOPHAT` bright response) AND (Sobel-x magnitude OR Canny).
- 
**How the comparison is measured:** candidate-pixel precision and recall against the rasterized label mask on validation, plus final lane error. The best setting is chosen on validation only.
**2. Road rectification** (`lanes.to_topview`)
- 
`cv2.getPerspectiveTransform(src4, dst4)` gives `H_road`; `np.linalg.inv` gives the inverse. Points picked once per camera with `plt.ginput`.
- 
One YAML per camera: TuSimple and CULane differ.
- 
Warp the mask with nearest-neighbor interpolation so it stays binary; warp the image with linear interpolation for patches and the saved top view.
- 
State in the report that top-view scale is arbitrary.
**3. Lane fitting** (`lanes.fit`)
- 
Column histogram of the (filtered) mask over the bottom half of the top view.
- 
`scipy.signal.find_peaks` with `distance` = minimum lane spacing; take the nearest peak on each side of the center column (the car's position).
- 
Collect mask points within ±w px of each peak.
- 
`RANSACRegressor(residual_threshold=r, max_trials=200)` per side on x = a*y + b. Parametrize x as a function of y, because lanes are near-vertical.
- 
Failure rule: no peak, or inliers < `min_inliers`, or inlier ratio < `min_ratio` gives `insufficient_evidence`. Thresholds tuned on validation.
- 
`lanes.to_image`: evaluate the line in the top view, map points with `cv2.perspectiveTransform(pts, H_inv)`, and interpolate x at the 8 evaluation rows.
**4. Sign matching** (`signs.match`)
- 
Reference descriptors computed once with `cv2.SIFT_create()` and stored in memory.
- 
`BFMatcher(NORM_L2).knnMatch(k=2)` plus Lowe ratio test at 0.75, tuned on validation.
- 
`cv2.findHomography(src, dst, cv2.RANSAC, 5.0)` vs `cv2.estimateAffine2D` (Experiment 4).
- 
Reject when inliers < 10 or the projected quad is not convex (`cv2.isContourConvex`). This is the brief's "reject unsupported matches".
- 
**Test data for E4:** synthetic warps of each reference, made by jittering its 4 corners by 5-10% (mild) or 20-30% (strong) of its size, then `getPerspectiveTransform` and `warpPerspective` onto a road background with added blur and noise. The true H is known, so corner error is exact. The ~25 real photos give the success rate on real data.

## CNN components
Two small CNNs trained from scratch, written as `nn.Sequential` blocks, plus a dense MLP baseline. Small models fit the data size, train in minutes on the M3, and every member can explain them. ResNet-18 is an extra only.
Model
Input
Architecture (starting point)
Output
Params (approx.)
Lane patch CNN
32x32x3 top-view cell
3 x [Conv3x3, BN, ReLU, MaxPool2], 32-64-128 ch, GAP, FC 1
P(lane)
~0.1M
Object CNN
64x64x3 crop
4 x [Conv3x3, BN, ReLU, MaxPool2], 32-64-128-256 ch, GAP, Dropout 0.3, FC 4
4-class logits
~0.4M
Dense baseline
the same 64x64x3 crops, flattened
MLP (512, 128)
4-class logits
~6M
Extra: ResNet-18
112x112x3
`torchvision.models.resnet18(weights='DEFAULT')`, new FC 4
4-class logits
11M
**One training loop** (`train.py`, about 60 lines, hand-written because it is graded and short): config in, `runs/<name>/` out with `best.pt` (by val macro-F1), `curves.csv`, `curves.png`, a copy of the config, and the git commit hash. All models and augmentation settings go through it, so comparisons differ only in config. A framework such as Lightning would save few lines and add a concept every member must explain.
**Training defaults:** AdamW, lr 1e-3, `CosineAnnealingLR`, batch 128, up to 30 epochs with early stopping (patience 5), `CrossEntropyLoss(weight=...)` from training class counts (`BCEWithLogitsLoss(pos_weight=...)` for the lane CNN). Tune lr and epochs on validation only.
**Affine augmentation** (Experiment 3, on/off by config): `transforms.v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5)` plus `RandomHorizontalFlip`, applied to whole GPU batches.
**Lane CNN inside the pipeline** (`lanes.patch_filter`):
- 
Cut the top-view image into 32x32 cells, stride 16, with `sliding_window_view`.
- 
Score only cells containing at least k candidate pixels, in one batched forward pass per image.
- 
A pixel survives if the maximum score over the cells covering it exceeds t. Tune t on validation for best lane error.
**MPS specifics:** set `PYTORCH_ENABLE_MPS_FALLBACK=1`; load each cached split as one tensor on the device (a few hundred MB at most) and index it directly, with no DataLoader; pick the device in one place so the code also runs on CUDA or CPU.

## Experiments, configs and reproducibility
One command runs any experiment: `python main.py exp configs/E1.yaml`. It trains what is missing, evaluates on the fixed split, and writes a metrics table, so every number in the report traces to a config file and a run folder.
ID
Brief's experiment
Only factor changed
Metrics
E1
Classical vs CNN-filtered lane candidates, same RANSAC
`lane.patch_filter: off / on`
lane MAE (px) at the 8 rows, valid fraction, per tag; paired difference with 95% bootstrap CI; false candidates removed per tag
E2
Dense classifier vs object CNN, same crops and split
`model: dense / cnn`
accuracy, macro-F1, confusion matrix; mean ± std over 3 seeds
E3
Object CNN with vs without affine augmentation
`augment: off / on`
accuracy, macro-F1, learning curves; mean ± std over 3 seeds
E4
Affine vs homography on reference-sign pairs, mild vs strong perspective
`sign.model: affine / homography`
corner error (px) on synthetic warps, success rate on real photos, inlier counts
(always)
Preprocessing choices
gray/HSV, 2 filters
candidate precision and recall, lane MAE on validation
(always)
Lane patch CNN quality
none
lane-class precision and recall on test patches
(always)
Object CNN domain transfer
none
macro-F1 on BDD100K test crops vs hand-boxed TuSimple crops
(always)
Runtime
none
ms per stage, image resolution, hardware string
**Answering "where does the CNN's improvement come from" (a required deliverable):** for each difficulty tag, report (a) lane MAE with and without the patch filter, (b) the share of false candidate pixels the filter removes, and (c) the change in valid-estimate fraction. A gain concentrated in `shadow` with many false candidates removed is a direct, measured explanation.
**Statistics:** lane MAE differences are paired per image, so use `scipy.stats.bootstrap((diffs,), np.mean, method='BCa')`. Classification comparisons use 3 seeds because MPS kernels are not bit-exact, so one run is not enough.
**Reproducibility checklist (maps to the brief's "Models and settings"):**
- 
Seeds set for `random`, `numpy`, `torch`; seed recorded in every run.
- 
Split files committed; a test asserts no source image id appears in two splits.
- 
`requirements.txt` from `pip freeze` committed.
- 
Every run folder holds config, weights, curves, metrics JSON, git commit hash, hardware string.
- 
Tuned thresholds (RANSAC residual, ratio test, patch threshold t) written back into `configs/`; the test set is used once per final run.
- 
README end-to-end example runs on 3 bundled sample images with one command.
**Fair-evaluation guards:** failed images count in the valid fraction and in end-to-end success. Nothing is dropped silently and no prediction is hand-corrected.

## Performance optimizations
The biggest wins come from doing less work: cache once, score only where candidates exist, and batch every model call. Ranked by expected payoff (induction from typical OpenCV and PyTorch profiles, moderate confidence; time each stage before and after).
- 
**Cache patches and crops as ****`.npz`****.** JPEG decoding of 1280x720 images dominates naive training loops. After caching, an epoch over tens of thousands of 32x32 patches reads a few MB.
- 
**Keep training data resident on the MPS device** and index tensors directly, with no DataLoader.
- 
**Score only candidate cells**, in one batched forward pass per image, with `torch.inference_mode()` and `model.eval()`.
- 
**Warp once per image.** Candidates, patches and RANSAC all use the same warped image and mask.
- 
**Compute reference SIFT descriptors once** and limit scene features with `SIFT_create(nfeatures=2000)`.
- 
**Parallelize offline prep** (`main.py prep`) with `concurrent.futures.ProcessPoolExecutor`, since it is CPU-bound OpenCV work.
- 
**Time every stage** into `FrameResult.timings_ms` with `time.perf_counter`. The brief asks for processing time, and this shows where the next optimization should go.
**What not to optimize:** model size, mixed precision, and custom RANSAC vectorization. The models are already small, and `RANSACRegressor` on a few thousand points per side runs in milliseconds (assumption: measure it), so these add risk for no measurable gain.

## Ownership and build order
Each member owns one or two modules behind a fixed function signature, so all five can start on Nov 28 without waiting for each other. Letters are placeholders until the team assigns names.
Owner
Modules
Hands over
Grade area it drives
A
`lanes.py`
candidate mask, `H_road`, lane fits, x at eval rows
classical CV and geometry (35%)
B
`signs.py`, reference photos, sign corner labels
match dicts, E4 results
classical CV and geometry (35%)
C (Omar)
`models.py`, `train.py`, `lanes.patch_filter`
3 weight files, curves, E2 and E3 results
CNN (35%)
D
`data.py`, splits, TuSimple box labels, difficulty tags
`.npz` sets, split lists, class counts, `tusimple_boxes.csv`
feeds every area
E
`pipeline.py`, `evaluate.py`, `main.py`, README, report
end-to-end runs, metric tables, figures, E1 analysis
integration, experiments, report (30%)
E has an end-to-end stub with dummy seams (all-ones patch scorer, constant classifier) running by Dec 1, so real modules drop in as they finish. A freezes the candidate step on Dec 7, because C tunes the patch threshold on top of it.

## Assumptions, risks and AI usage log
**Assumptions (unverified, check in the first hour after download):**
- 
TuSimple, CULane and BDD100K licenses allow academic course use. Check before registering on Nov 28.
- 
TuSimple lane labels run through dash gaps; BDD100K sign boxes are mostly too small for SIFT; BDD100K class names include car, bus, motorcycle. The dash-gap filter and the own sign set depend on these.
- 
Omar trains the CNNs on the MacBook Air M3; other members run classical code on their own machines.
Risk
Effect
Mitigation
TuSimple lanes are too easy, so the patch filter shows no gain in E1
weak E1 conclusion
per-tag analysis; CULane shadow and night subsets are where filtering should matter
Dash-gap filter discards too many positives
small lane patch set
lower k, or add CULane training patches
Lane CNN trained on TuSimple fails on CULane's camera
worse E1 on CULane
report as a domain-shift finding
BDD100K crops differ from TuSimple crops
lower F1 on the hand-boxed set
reported as the domain-transfer row; optional fine-tune on a few TuSimple crops from training clips
Synthetic sign warps are easier than real ones
E4 looks better than reality
report real-photo success separately
Integration slips to the last week
no time for experiments
end-to-end stub with dummy seams by Dec 1; classical candidates frozen Dec 7
**AI usage log (for the required AI Usage Statement):**
Date
Tool
Part
Help given
What the team must check or change
2026-11-24
Claude (Claude Code)
this architecture doc, revision 2
engineering review (12 changes) and library-first simplification
verify dataset assumptions, decide final design, write all code
2026-11-24
Claude (Claude Code)
this architecture doc, revision 1
proposed module layout, interfaces, experiment plan
team decides final design and writes all code
2026-11-24
Claude (Claude Code)
project choice
compared the 5 options and public datasets
verify dataset licenses and sizes

## Revision 2 changes (Nov 24)
#
Change
Why
1
Hand-drawn boxes on ~50 TuSimple test images
overlays need lanes and object labels on the same image; TuSimple has no boxes
2
Own reference signs, synthetic warps for E4, ~25 real photos
BDD100K sign boxes are too small for SIFT
3
Ego left/right lane definition and 8 fixed evaluation rows
TuSimple labels up to 5 lanes; the metric needs a fixed definition
4
Dash-gap filtering of lane patches with top-hat
TuSimple lines run through dash gaps, creating false positives
5
Lane patches cut in the top view
constant marking width, one patch size fits all distances
6
Histogram peaks with `find_peaks` before RANSAC
fixed center split breaks on lane changes and off-center driving
7
Candidate precision and recall for preprocessing choices
the brief's gray/HSV and filter comparison needed a metric
8
Paired bootstrap CI and per-tag gain attribution in E1
the brief asks where the CNN's improvement comes from
9
Trucks, bicycles and riders dropped; hard background crops
avoids ambiguous labels and easy negatives
10
Classical candidates frozen Dec 7; object CNN starts Nov 30
the patch threshold is tuned on top of the candidates
11
7 modules, one `main.py`, one YAML per experiment, no Protocols or inheritance
less to explain at the demo
12
ResNet-18, optical flow and Hough marked as extras
finish the required experiments first
+
Library-first pass
see "What libraries replace"

## Appendix: code blocks from the doc

### Repository layout
```
road-scene-analyzer/
  README.md                  # setup, data prep, train, predict, one end-to-end example
  requirements.txt           # pinned versions (pip freeze)
  main.py                    # argparse subcommands: prep, train, predict, evaluate, exp
  configs/
    camera_tusimple.yaml     # 4 src points + dst rectangle
    camera_culane.yaml
    E1.yaml ... E4.yaml      # one complete file per experiment, no inheritance
  splits/                    # train/val/test lists (committed)
  annotations/
    tusimple_boxes.csv       # hand-drawn boxes on ~50 TuSimple test images
    sign_corners.json        # 4 clicked corners per real sign example
    ref_signs/               # 5-10 clean reference images
  rsa/
    data.py       # D: readers, splits, patch and crop export to .npz
    lanes.py      # A: preprocess, candidates, homography, peaks, RANSAC, map back
    signs.py      # B: SIFT match, affine vs homography, synthetic warps
    models.py     # C: LaneCNN, ObjectCNN, DenseMLP
    train.py      # C: one training loop for all models
    pipeline.py   # E: image + boxes -> FrameResult -> overlay, top view, CSV, JSON
    evaluate.py   # E: metrics, bootstrap CIs, per-tag tables, plots
  notebooks/      # exploration and report figures only; no logic lives here
  tests/test_geometry.py     # homography round trip, RANSAC on synthetic lines, metric sanity
  data/  cache/  runs/       # gitignored
```

### FrameResult and seams
```python
# rsa/pipeline.py  (signature only; the team implements)
@dataclass
class FrameResult:
    image_id: str
    H_road: np.ndarray            # 3x3, image -> top view
    lanes: dict                   # {'left': (a, b) or None, 'right': ...}, x = a*y + b in top view
    lane_status: str              # 'ok' | 'insufficient_evidence'
    boxes: pd.DataFrame           # input columns x, y, width, height + predicted_class, score, status
    signs: list[dict]             # {'ref_id', 'H_ref_to_img', 'inliers', 'status'}
    timings_ms: dict[str, float]

# The two CNN seams: any function with this shape plugs in
score_patches: Callable[[np.ndarray], np.ndarray]                       # (N,32,32,3) uint8 -> (N,) P(lane)
classify_crops: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]   # (N,64,64,3) -> labels, scores
```
