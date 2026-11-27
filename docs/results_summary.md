# Results summary (input for the team's report; numbers come from the run folders named below)

Measured on 2026-11-26 on a MacBook Air M3 (macOS 27, Python 3.11, PyTorch 2.15, MPS for training).
Every number here is copied from `runs/<experiment>/metrics.md` or `metrics.json`; rerun with
`python main.py exp configs/<E>.yaml` to reproduce. Thresholds were tuned on validation only (`python main.py tune`).

## Data actually used (record counts and balance, as the brief requires)

| Set | Source | Split rule | Train | Val | Test |
|---|---|---|---|---|---|
| Lane frames | TuSimple (Kaggle mirror manideep1108/tusimple), labeled frame 20 of each clip | train+val: official train split by blocks of 20 consecutive clips per drive (GroupShuffleSplit); test: official test set | 3,066 | 560 | 2,782 |
| Lane patches 32x32 (top view) | cut from the frames above | inherit the frame split | 70,655 lane / 183,960 bg (15,247 hard) | 12,648 / 33,600 | 78,946 / 166,860 |
| Object crops 64x64 | BDD100K 100K images (HF mirror, original zips), subset with every bus/motorcycle image + 5,000 others | official train; official val split 50/50 into val/test by image | bg 16,160, car 3,000 (capped), bus 10,045, moto 2,235 | bg 3,846, car 3,000, bus 670, moto 158 | bg 3,864, car 3,000, bus 692, moto 175 |
| TuSimple boxes (transfer) | PSEUDO-LABELS: COCO Faster R-CNN v2 on 60 TuSimple test images, spot-checked, 6 manual corrections | n/a | | | 282 scored boxes: car 189, bg 92, bus 1, moto 0 (61 trucks unscored) |
| Sign references | 5 public-domain MUTCD sign artworks, Wikimedia Commons | n/a | | | 23 sign instances in 21 real CC photos + 4 negatives |

Difficulty tags on TuSimple test (image-statistics heuristic, `rsa/data.py:difficulty_tag`): easy 1,814, shadow 849, night 106, faded 13.

Verified dataset assumptions: TuSimple labels run through dash gaps (median label row has paint on 37% of rows);
BDD category names in the current release are `motor`/`bike`/`person` (renamed to motorcycle/bicycle/pedestrian);
BDD traffic signs are too small for SIFT (median short side 17 px, only 3% at least 64 px), hence own references.

## E1: classical vs CNN-filtered lane candidates (same RANSAC), TuSimple test, 2,782 images

Two baselines, both tuned on validation, reported because together they answer "where does the CNN help":

| Lane-boundary picker | Arm | Valid fraction | MAE valid (px) | Median MAE (px) | Paired diff CNN - classical, 95% BCa CI |
|---|---|---|---|---|---|
| nearest peak to image centre (`runs/E1_ablation_nearest_center`) | classical | 0.973 | 86.2 | 18.3 | |
| | CNN-filtered | 0.969 | 77.0 | 11.5 | -9.2 px [-11.2, -7.3] |
| peak nearest calibrated prior position (final, `runs/E1`) | classical | 0.956 | 14.1 | 7.2 | |
| | CNN-filtered | 0.954 | 13.4 | 7.0 | -0.33 px [-0.83, +0.19] |

Where the improvement comes from (final config, `runs/E1/metrics.md` per-tag table):
- The patch filter removes 11.4% of false candidate pixels and only 0.8% of true ones (shadow: 15.2% vs 0.7%; night: 35.9% vs 2.4%).
- With the weak picker, removing false candidates (pavement seams, shadow borders) stops the fit from locking onto the wrong line: a large, significant gain.
- With the calibrated prior, most of those wrong picks are already avoided, so the remaining gain is small and not significant overall; the largest per-tag gain is in shadow (-0.96 px), and faded roads get worse (n=13, too few to conclude).
- Valid fraction: no significant change (-0.002 [-0.006, +0.003]).

Lane-patch CNN quality on test patches (`runs/E1/lane_patch_quality.json`): at t=0.5 precision 0.948, recall 0.961; at the tuned t=0.95 precision 0.989, recall 0.905; average precision 0.992.

Runtime per 1280x720 image (M3, CNN on MPS): classical lane path median 16 ms; CNN-filtered 38 ms (patch filter 20 ms).

## E2: dense classifier vs object CNN, same crops and split (BDD100K test, 7,731 crops, 3 seeds)

| Model | Accuracy | Macro-F1 | F1 bg | F1 car | F1 bus | F1 moto | TuSimple pseudo-label accuracy |
|---|---|---|---|---|---|---|---|
| Dense MLP (6.4M params) | 0.620 +- 0.014 | 0.506 +- 0.009 | 0.740 | 0.683 | 0.470 | 0.131 | 0.745 +- 0.013 |
| Object CNN (0.39M params) | 0.880 +- 0.003 | 0.765 +- 0.003 | 0.945 | 0.871 | 0.759 | 0.484 | 0.926 +- 0.015 |

Training note: with early stopping patience 5 the CNN stopped near epoch 9 while the cosine schedule still had a high LR,
and val F1 swung by about 0.1 between epochs (seed std 0.042). Running the full 30-epoch schedule cut seed std to 0.003.
The first runs are kept in `runs/_superseded_patience5/` for the report.

## E3: object CNN with vs without affine augmentation (3 seeds)

| Augmentation | Accuracy | Macro-F1 | F1 bus | F1 moto |
|---|---|---|---|---|
| off | 0.886 +- 0.005 | 0.779 +- 0.012 | 0.733 | 0.556 |
| on (per-sample RandomAffine 10 deg, 10% shift, 0.9-1.1 scale, 5 deg shear, h-flip) | 0.880 +- 0.003 | 0.765 +- 0.003 | 0.759 | 0.484 |

Augmentation did not improve macro-F1 at 30 epochs (difference within about one std of the no-aug arm); it lowered seed variance and helped bus but hurt motorcycle.

## E4: affine vs homography for reference signs

Synthetic warps of the 5 references on TuSimple backgrounds (10 per reference and strength; success = matched and corner error < 3% of the sign diagonal):

| Perspective | Model | Success | Median corner error (px) | Mean inliers |
|---|---|---|---|---|
| mild | affine | 0.32 | 14.0 | 49.4 |
| mild | homography | 0.98 | 1.0 | 54.8 |
| strong | affine | 0.06 | 83.4 | 17.4 |
| strong | homography | 0.50 | 11.4 | 22.5 |

Real Commons photos (23 sign instances): homography success 0.52, affine 0.44; median corner error 14.2 px vs 18.4 px;
false positives 1 of 102 opportunities for both. Key finding: under strong perspective affine still reports "matched" with large corner error, so inlier count alone cannot validate an alignment.

## Visual examples (`docs/examples/`, chosen by rule in `tools/make_examples.py`, not by eye)

| File | Case |
|---|---|
| 01_success, 02_success | easy frames, both arms below 2 px |
| 03_cnn_fixed, 04_cnn_fixed | shadow frames: classical fit locks onto a shadow border / seam, CNN-filtered fit is much closer |
| 05_shadow_typical | median shadow frame |
| 06_failure, 07_failure | lane change / off-centre car: the prior picks the neighbouring boundary (both arms fail) |
| 08_invalid | one boundary has too little evidence: reported as insufficient_evidence, counted as invalid |

## Known limitations to state in the report
- Straight-line lane model; curves bend away in the far field. Lane changes break the calibrated prior (examples 06, 07).
- Difficulty tags are an image-statistics heuristic, not manual labels; `faded` has only 13 test images.
- TuSimple object boxes are pseudo-labels from a COCO detector, so the transfer row measures agreement with that detector, and it covers almost only car vs background.
- Sign references are public-domain artwork, scenes are Commons photos; corner annotations were made by Claude, independently of the matcher (uncertainty 1.5 to 5 px, per entry in `annotations/sign_corners.json`).
- The GUI's automatic box proposals use a pretrained COCO detector (optional extension per the brief); the class shown is our CNN's.

## Phase 1 improvements (2026-11-26)

### E1 third arm: CNN probabilities as soft evidence (`runs/E1/metrics.md`, tuned on val: gamma 2, unscored weight 1.0, min weight 0)
Weighted column histogram for peak picking, weighted final RANSAC fit, inlier thresholds on summed weights
(sklearn's RANSAC counts consensus unweighted, so weights act on the histogram and the final fit).

| Arm | Valid | MAE (px) | Median (px) |
|---|---|---|---|
| classical | 0.956 | 14.11 | 7.23 |
| CNN hard filter | 0.954 | 13.43 | 7.01 |
| CNN soft weights | 0.952 | 13.69 | 7.16 |

Soft minus classical: -0.02 px [-0.50, +0.51]; soft minus hard: +0.43 px [-0.05, +0.92]. Negative result: with the calibrated
prior in place the remaining errors are mostly wrong-boundary choices (lane changes, off-centre driving), not false candidates,
so weighting candidates cannot fix them. The hard filter stays the main CNN arm.

### E5: motorcycle and bus precision (`runs/E5/metrics.md`, 3 seeds, nothing tuned on test)
Diagnosis on val/test of the E3 no-aug models: the weak class scores were a PRECISION problem (motorcycle P 0.38-0.48, R about 0.8;
bus P about 0.61, R about 0.9). Inverse-frequency class weights train as if all classes were equally common, so rare classes are
over-predicted (102-147 test cars per seed called motorcycle; 260-310 cars called bus). False motorcycles are mostly dark night
cars and tall cut-off car crops; misses are night, blur, heavy occlusion and rider-only crops.

| Arm | Macro-F1 | Moto P | Moto R | Moto F1 | Bus F1 |
|---|---|---|---|---|---|
| baseline (CE, inverse weights; = E3 no-aug) | 0.779 +- 0.012 | 0.430 | 0.789 | 0.556 +- 0.044 | 0.733 |
| baseline + per-class logit bias tuned on val | **0.830 +- 0.005** | 0.698 | 0.670 | **0.683 +- 0.005** | **0.789** |
| focal loss (gamma 2, sqrt-inverse weights) | 0.762 +- 0.012 | 0.429 | 0.775 | 0.550 | 0.691 |
| focal + bias | 0.827 +- 0.011 | 0.681 | 0.659 | 0.669 | 0.780 |
| balanced sampler, plain CE | 0.778 +- 0.010 | 0.548 | 0.690 | 0.601 | 0.701 |
| balanced + bias | 0.806 +- 0.005 | 0.612 | 0.651 | 0.630 | 0.759 |

The val-tuned logit bias (no retraining) is the best fix; TuSimple pseudo-label accuracy also rises 0.928 -> 0.957.
Caveat: val and test come from the same BDD split with the same class mix (cars capped at 3,000), so the bias is tuned to
that mix; a deployment with a different mix would need its own validation set. The app and `predict` now use
`runs/object_cnn_noaug_s0` + `bias.json` by default.

### Significance (`runs/significance.md`, `tools/significance.py`)
| Comparison | Exact McNemar per seed (same test crops) | Macro-F1 paired over seeds |
|---|---|---|
| E2 dense -> CNN | p < 0.001 in all 3 seeds | +0.259, paired t p = 0.0002 |
| E3 no-aug -> aug | p = 0.004, 0.001, 0.32 (aug worse in 2 seeds) | -0.014, p = 0.21 |
| E5 baseline -> + bias | p < 0.001 in all 3 seeds | +0.052, p = 0.035 |

E4 real photos (23 sign instances): homography 0.52 vs affine 0.44 success, discordant 3 vs 1, exact McNemar p = 0.63; normalized
corner error homography minus affine on the 20 pairs where both matched: +0.014 [-0.0005, +0.055]. So on this small real set the
homography advantage is NOT shown; the clear advantage is on synthetic strong perspective (success 0.50 vs 0.06, n = 50).
With 3 seeds the t-tests have low power: "not significant" there means "not shown".

## Phase 2 improvements (2026-11-26)

### E1b: curved lanes and temporal smoothing (`runs/E1b/metrics.md`; val run in `runs/E1b/val/`)
Starts from the final E1 hard-CNN arm and changes one factor per arm. Frame 20 of each clip is scored exactly as in E1;
the classical and cnn arms reproduce `runs/E1/per_image.csv` image for image (0 mismatches). Tuned on val only (`main.py tune configs/E1b.yaml --steps 45`):
quadratic |a| cap 7.5e-5 (about 10 px of bend over the top view), min inlier span 0.3; Kalman q 4, r 16 px^2, gate 20 px, re-acquire k 3.
The temporal grid was extended once because the first optimum sat on the grid edge.

| Arm (test, 2,782 clips) | Valid | MAE (px) | Median (px) | MAE diff vs cnn, 95% BCa CI | Valid diff vs cnn |
|---|---|---|---|---|---|
| classical | 0.956 | 14.11 | 7.23 | +0.33 [-0.19, +0.83] | +0.002 |
| cnn (final E1 arm) | 0.954 | 13.43 | 7.01 | | |
| cnn + quadratic | 0.951 | 13.67 | 7.28 | +0.57 [+0.36, +0.79] | -0.003 [-0.007, -0.000] |
| cnn + temporal | 0.985 | 12.50 | 6.49 | -1.55 [-2.40, -0.66] | +0.031 [+0.024, +0.038] |
| cnn + quadratic + temporal | 0.985 | 12.60 | 6.49 | -1.66 [-2.64, -0.75] | +0.031 |
| classical + temporal | 0.985 | 12.22 | 6.48 | -1.71 [-2.73, -0.82] | +0.030 |

The CNN's contribution under temporal smoothing (cnn + temporal minus classical + temporal) is -0.17 px [-0.78, +0.70], not significant.
Of the 57 wrong-boundary test images (valid in the cnn arm with MAE > 100 px), temporal smoothing fixes 21 (MAE <= 30 px) and improves 5.
Quadratic alone fixes none. The lane-change re-acquire rule never fired on TuSimple; recovery came from dropping a side after 5 misses (about 11% of clips).
Runtime on the M3: cnn 41 ms per frame; cnn + temporal 0.83 s per clip (20 frames, 42 ms per frame); classical + temporal 0.39 s per clip.
Negative result: the quadratic model is worse on val and on test. With a looser cap the far-field fit overshoots.
Choice of final lane arm (made on val, not test): cnn + temporal, line model. It is the val winner among the line-model arms (val MAE 11.50 vs 12.77 classical + temporal).
On test, classical + temporal is numerically slightly better, and the gap is not significant. The report should say plainly that once smoothing is on, the CNN's benefit is not shown.

### E6: confidence calibration of the object CNN (`runs/E6/metrics.md`, 3 seeds, T fitted on val only)

| Arm (BDD100K test crops) | Accuracy | Macro-F1 | ECE (15 bins) | NLL | Brier | Mean confidence |
|---|---|---|---|---|---|---|
| baseline | 0.886 +- 0.005 | 0.779 +- 0.012 | 0.026 +- 0.011 | 0.345 | 0.170 | 0.910 |
| + E5 logit bias | 0.909 +- 0.006 | 0.830 +- 0.005 | 0.019 +- 0.006 | 0.274 | 0.136 | 0.927 |
| + bias + temperature (T = 1.33 +- 0.11) | 0.909 +- 0.006 | 0.830 +- 0.005 | 0.013 +- 0.001 | 0.264 | 0.136 | 0.898 |

Temperature scaling does not change labels, only the scores. The model with the bias alone is overconfident (0.927 confidence at 0.909 accuracy); after T it is slightly underconfident (0.898).
The GUI and `main.py predict` now show the calibrated score. It is fitted in-domain (BDD100K val), so on TuSimple or phone photos it is not guaranteed.
MCE is noisy (sparse low-confidence bins) and is not used for any claim. No significance test on the ECE change (n = 3 seeds); the seed spread is reported instead.

## Phase 3 features (2026-11-26)

### E7: lane-departure warning (`runs/E7/metrics.md`, TuSimple test frame 20, tuned on val)
Offset = camera column 640 minus the ego-lane centre at image row 710; metres from 3.7 m / calibrated lane width (3.68 mm per px).
Assumptions: camera on the vehicle centre line (train labels put it about 0.1 to 0.2 m left of the lane centre; GT and predictions share this reference), 3.7 m lane.
GT offsets come from the frame-20 labels; 1,604 of 2,708 needed a short extrapolation to row 710 (lowest 5 labeled points, only within 160 rows).
Val-tuned: threshold 0.5 m, hysteresis k = 3 (single frame) and 2 (temporal). Disclosure: the "at most 25% of val frames warned" eligibility cap was added after seeing the first val grid (test untouched); without it 0.3 m won and warned on 48% of val frames.

| Arm (2,708 test frames, 665 GT warnings) | Offset MAE (m) | Accuracy | Warning F1 [95% CI] |
|---|---|---|---|
| cnn, single frame | 0.070 | 0.936 | 0.864 [0.843, 0.884] |
| cnn + hysteresis | 0.070 | 0.944 | 0.878 [0.858, 0.897] |
| cnn + temporal lanes + hysteresis | 0.057 | 0.945 | 0.882 [0.862, 0.899] |

Temporal minus single frame: offset MAE -0.013 m [-0.020, -0.007], significant; F1 +0.018 [-0.003, +0.038] and accuracy McNemar p = 0.077, not significant.
On the 29 lane-crossing frames the tracker is worse (decision accuracy 0.66 vs 0.83): the Kalman gate holds the old lane during a change. Reported as a subset, not dropped.
Limitation: only frame 20 is labeled, so the k-frame hysteresis is scored against an instantaneous GT; almost all large GT offsets are on extrapolated frames.

### Video mode with tracking (`rsa/video.py`, `rsa/tracking.py`, `main.py video`)
SORT-style tracker written by us (constant-velocity Kalman on box centre and size, IoU + Hungarian, max_age 10, min_hits 2); a track's label is the argmax of its mean calibrated probabilities.
No ground-truth tracks exist in our data, so MOTA and ID switches are not measured. Proxy on 28 rule-chosen test clips (every 100th, 560 frames): 318 tracks with at least 2 observations, median span 15 frames;
label flips between consecutive observations 6.1% raw vs 1.0% after averaging (per-track difference -0.056 [-0.078, -0.040]).
Runtime on the M3: 461 ms per frame with proposals every frame, 115 ms (8.7 fps) every 5 frames (default), 73 ms every 10. The COCO detector (proposer only) is about 408 ms per call.

### E8: monocular distance (`runs/E8/metrics.md`), no ground-truth depth
Two estimators: ground plane (box bottom through the calibrated homography, top-view px to metres) and size prior (f * H_class / h_px).
Scales measured on TuSimple train: lateral 10.2 mm/px from the 3.7 m lane, longitudinal 14.8 mm/px from the dash period (823 px [816, 829], assumed 12.19 m = 10 ft dash + 30 ft gap).
Derived camera (same assumptions, not measured): f = 1961 px, height 1.74 m, pitch 3.9 deg down, horizon at y = 227.
A homography alone does not fix f; with metric scales one equation links f and the longitudinal scale, so f is only as good as the 12.19 m assumption.

| Check | Result |
|---|---|
| Synthetic camera, exact formulas | recovered exactly (no pitch), within 2% at 5 deg pitch |
| Dash period on held-out drives | val 11.92 m [11.70, 12.13], test 12.81 m [12.68, 12.95] vs assumed 12.19: expect about 5% scale error between drives |
| Size prior vs ground plane, car + bus, 177 pseudo-labeled test boxes | median relative difference +0.14 [0.09, 0.17]; +0.07 to +0.08 under 40 m, +0.32 at 40 to 80 m |

The two estimators share f, so their agreement tests the class heights against the camera height, not the dash-period assumption.
Far-field disagreement is consistent with non-flat road and 1 px box error (about 1.2 m at 40 to 80 m).
On other cameras (phone photos) the TuSimple calibration does not apply: the GUI shows distances only for the TuSimple camera and marks them otherwise.

### E9: Grad-CAM faithfulness (`runs/E9/metrics.md`; written by us with hooks, layer chosen on val)
Layer: ObjectCNN block-3 ReLU (16x16), LaneCNN last-block ReLU (8x8); the last ObjectCNN block (8x8) is too coarse on 64 px crops.
Deletion/insertion curves (Petsiuk et al. 2018), 500 class-stratified BDD test crops, deployed seed-0 object CNN with its GUI bias and temperature; per-crop paired BCa CIs.

| Grad-CAM minus baseline | Deletion to black (lower better) | Insertion (higher better) | Deletion to blur (lower better) |
|---|---|---|---|
| vs centre Gaussian (honest baseline: crops are object-centred) | -0.080 [-0.096, -0.065] | +0.051 [+0.040, +0.062] | -0.020 [-0.033, -0.009] |
| vs random map | +0.045 [+0.013, +0.077] (random wins) | +0.192 [+0.174, +0.211] | +0.004 [-0.015, +0.022] (tie) |

Grad-CAM beats the centre map on all three measures, also on seeds 1 and 2. Black deletion rewards scattered black holes (out of distribution), so random maps win it; read insertion alongside it.
The blur-deletion variant was added after a 40-crop smoke run and is secondary. Lane CNN: Grad-CAM beats centre on deletion -0.168 [-0.209, -0.125] and insertion +0.043 [+0.034, +0.055].
Sanity check (Adebayo et al. 2018, randomized weights): object CNN passes (Spearman rho -0.02 [-0.03, 0.00]); lane CNN only partly (rho 0.25 [0.22, 0.28]): a random conv net still responds to bright paint edges.
Panels (`runs/E9/panels/`): correct cars light up roof line, bumper and tail lights; failures show a "bright blob means car" shortcut at night, and the letterbox bar edge (box aspect) is used as a cue.
