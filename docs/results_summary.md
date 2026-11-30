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

## Preprocessing comparison (`runs/E1_preproc/metrics.md`, validation, 560 images, classical arm)

| Setting | Candidate precision | Recall (painted pixels) | Valid | MAE valid (px) | MAE with failures (px) |
|---|---|---|---|---|---|
| gray + gaussian | 0.598 | 0.957 | 0.920 | 15.9 | 30.5 |
| gray + bilateral | 0.757 | 0.903 | 0.846 | 11.1 | 38.2 |
| hsv + gaussian (used) | 0.578 | 0.963 | 0.914 | 16.1 | 31.4 |
| hsv + bilateral | 0.737 | 0.914 | 0.850 | 11.8 | 38.5 |

Bilateral filtering raises precision but loses faint paint, so fewer frames are valid. HSV + gaussian was chosen before this run (yellow paint); gray + gaussian is marginally better on validation. Disclosed, not changed, to keep the reported experiments as run.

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

## Results by challenge and difficulty (`runs/challenges/metrics.md`, `tools/challenge_breakdown.py`)
Levels are fixed by rule before scoring (`configs/challenge_levels.yaml`); no retraining, existing predictions and weights only.
Lanes: difficult = night, faded or occluded tag, GT curvature >= 8 px, lane change, or fewer than 2 ego boundaries labeled; easy = easy tag, curvature <= 3 px, both ego boundaries labeled near the bottom; moderate = the rest.
Objects: five factors (low light, bad weather, occluded, truncated, short side < 48 px); easy = none, difficult = 2 or more, moderate = the rest.

| Lanes, TuSimple test | easy (n=1,387) | moderate (1,217) | difficult (178) |
|---|---|---|---|
| classical: MAE px / valid | 9.88 / 0.981 | 17.25 / 0.949 | 28.95 / 0.809 |
| cnn | 9.72 / 0.986 | 16.15 / 0.942 | 27.15 / 0.798 |
| cnn + temporal | 7.77 / 0.999 | 14.88 / 0.984 | 35.88 / 0.893 |
| cnn minus classical, MAE [95% CI] | -0.14 [-0.59, +0.17] | -0.66 [-1.65, +0.46] | +0.50 [-1.63, +4.12] |
| temporal minus cnn, MAE [95% CI] | -1.95 [-2.61, -1.33] | -1.81 [-3.24, -0.52] | +4.46 [-3.72, +16.93] |

The CNN filter is not significant at any level and loses valid frames at night (-0.028 [-0.075, -0.009]). Temporal smoothing helps on easy and moderate, not on difficult; on the 29 lane-change frames it is clearly worse (153 vs 91 px). The strongest single predictor of error is a missing near-field ego label (about 30 vs 10 px).
Lane departure (E7, cnn + temporal) offset MAE: easy 0.034 m, moderate 0.070 m, difficult 0.162 m; warning F1 0.813 / 0.905 / 0.840.

| Objects, BDD100K test crops, accuracy / macro-F1 (3 seeds) | easy (1,217) | moderate (2,972) | difficult (3,542) |
|---|---|---|---|
| E2 dense | 0.692 / 0.522 | 0.660 / 0.541 | 0.562 / 0.472 |
| CNN with augmentation | 0.944 / 0.776 | 0.914 / 0.815 | 0.830 / 0.723 |
| CNN without augmentation | 0.938 / 0.779 | 0.911 / 0.814 | 0.847 / 0.748 |
| Deployed (no aug + bias + temperature) | 0.952 / 0.859 | 0.920 / 0.843 | 0.886 / 0.811 |

CNN beats dense by about +0.25 macro-F1 at every level. Augmentation's harm is concentrated in hard crops (difficult -0.025, occluded -0.031, dawn/dusk -0.060, 0 of 3 seeds favour aug). Deployed model by time of day: day 0.851, night 0.764, dawn/dusk 0.788 macro-F1.
Negative finding: one global temperature lowers ECE in daytime (0.025 to 0.007) but raises it at night (0.015 to 0.030).
Run details (resolution, hardware, per-stage timing, training time): `runs/run_details.md`.

## E10: optical flow on video (`runs/E10/metrics.md`, `rsa/flow.py`)
Shi-Tomasi corners + pyramidal Lucas-Kanade (window 21, 3 levels) with a 1 px forward-backward check (standard OpenCV values, not tuned); motion arrows with cv2.arrowedLine; Farneback for a dense picture.
Camera motion: a homography fitted with RANSAC on road points below the horizon and outside vehicle boxes; the residual is object motion plus off-plane parallax.

Synthetic sequences (28 TuSimple frames x 5 motions, warped by known homographies, exact ground truth), frame 1 to 20:

| Motion | LK+FB fail / error px | Constant position fail | LK+FB minus constant, fail rate [95% CI] |
|---|---|---|---|
| forward | 0.021 / 0.62 | 0.971 | -0.951 [-0.958, -0.941] |
| fast forward | 0.054 / 2.56 | 0.996 | -0.937 [-0.951, -0.923] |
| yaw | 0.021 / 0.06 | 1.000 | -0.979 [-0.983, -0.972] |
| shake | 0.043 / 0.04 | 0.000 | +0.043 [+0.034, +0.054] |

The ego-homography-only baseline wins on synthetic data by construction (the true motion is one homography), so this part only validates the tracker; the comparison with manually labeled points follows below.
The FB check removes drift (fast forward: mean error 2.56 vs 3.06 px) at the cost of a few correct tracks; 13 of 3,414 kept fast-forward points still drifted, 9 on lane paint (repeated-dash aliasing).
Real clips (10 rule-chosen test clips): 39% [30, 47] of frame-1 corners survive to frame 20; 92% of road vectors point away from the vanishing point (forward camera motion); ego residual 0.74 px on the road vs 6.97 px above it (parallax) and +2.11 px [1.10, 4.27] more inside vehicle boxes (moving cars).
Lost points: left the frame 59%, large motion or blur in the near field 34%, guardrail repeats and parallax 5%, moving cars 1.4%, occlusion by a vehicle 0.2%, low-texture road 0.1% (rule-based causes, not ground truth).

Manual labels (10 rule-chosen test clips, 8 points each clicked on frames 1, 5, 10, 15, 20 by one team member, 80 points; fail = lost or more than 10 px from the click; tracking starts from the frame-1 click):

| method | fail, 4 frames | fail, 19 frames | median error, 19 frames (px) |
|---|---|---|---|
| LK + FB check | 0.075 | 0.194 | 2.0 |
| LK, no FB check | 0.062 | 0.194 | 2.0 |
| ego homography only | 0.325 | 0.806 | 32.9 |
| constant position | 0.525 | 0.847 | 28.4 |

Paired over clips (95% bootstrap CI, LK + FB minus other): at 19 frames fail -0.61 [-0.89, -0.31] vs ego homography and -0.65 [-0.89, -0.33] vs constant position; mean error on the points LK keeps -23.6 px [-56.0, -4.8] vs ego homography. The FB check makes no measurable difference on these points (fail +0.00 at 19 frames; it drops 1 more point at 4 frames). Unlike the synthetic sequences, one road-plane homography does not explain real motion: clicked points on cars and roadside objects are off the plane or move on their own. Mean errors (14.7 px at 19 frames) are pulled up by a few drifted points; the median stays near 2 px. Caveat: one annotator, 80 points, 9 clips usable at gaps 9 to 19 (in one clip every point was marked hidden after frame 5).

## E1c: lane-change tracker (`runs/E1c/vs_E1b.md`, `configs/E1c.yaml`): negative result, E1b stays final

Goal: fix the E1b failure on lane changes (29 test frames flagged as crossing; E1b MAE 153 px there). Cause: `pick_peaks` splits peaks at the centre column, so a boundary crossing the centre is invisible to its tracked side, gets gated out, and the side re-initialises from the centred prior.
New optional `lane.temporal` keys (nearest-peak association with a width prior, centre swap, uncertainty-scaled gate, per-side re-acquire, implied second side, tracked width); defaults reproduce E1b exactly (pin test on cached val clips).
Tuned on validation only (400 settings, `main.pick_best`): chosen assoc nearest, init_tol 0.10, implied_side true. Val: valid 0.988 / MAE 11.06 vs E1b 0.959 / 11.50. Test, run once (E1c minus E1b, paired 95% BCa CI):

| subset | E1b valid / MAE | E1c valid / MAE | penalized MAE diff |
|---|---|---|---|
| all (2,782) | 0.985 / 12.50 | 1.000 / 13.86 | -0.66 [-1.99, +0.89] |
| lane change (29) | 0.828 / 153.4 | 1.000 / 227.0 | +73.5 [-13.9, +174.2] |
| no lane change (2,753) | 0.987 / 11.26 | 1.000 / 11.61 | -1.44 [-2.48, -0.38] |
| difficult (178) | 0.893 / 35.88 | 1.000 / 50.59 | +2.21 [-14.66, +21.30] |

Valid fraction rises by construction (implied side always outputs two lanes), so penalized MAE is the like-for-like number. Off lane changes E1c is slightly better; on lane changes it is worse because nearest association keeps following the old boundaries.
Why validation could not catch it: the val split has only 2 lane-change frames, so the choice was driven by the common case. Lesson for the report: a tuning split must contain the failure mode you are tuning for.
Ablations replayed on the same test pass (defined before looking at test, not used for any choice): implied side alone on E1b gives penalized -1.19 [-1.73, -0.71] overall and -15.0 [-32.6, -4.5] on lane changes; it is the one helpful piece but cannot be adopted from test results.
E7 with the E1c arm: offset MAE 0.063 m vs 0.057 m, warning F1 0.879 vs 0.882. Runtime 69 ms/frame vs about 40 ms for E1b (machine shared at the time).

## E12: Hough vs RANSAC line fitting (optional comparison; `runs/E12/metrics.md`, `configs/E12.yaml`)

Only `lane.fit.method` changes: same top-view candidates, peak picking with the expected_x prior, per-side band and min_inliers / min_ratio checks. Hough (cv2.HoughLinesP, segments within 20 deg of vertical, length-weighted vote, least-squares line on the supporters) tuned on the 560 validation frames with pick_best (192 settings, classical candidates): rho 1, theta 1 deg, threshold 30, minLineLength 10, maxLineGap 5. The RANSAC arms reproduce E1 exactly. Test, run once:

| arm | valid | MAE valid (px) | penalized MAE (px) | fit ms |
|---|---|---|---|---|
| classical RANSAC | 0.956 | 14.11 | 21.49 | 15.8 |
| classical Hough | 0.947 | 12.07 | 21.14 | 7.4 |
| cnn RANSAC | 0.954 | 13.43 | 20.71 | 15.4 |
| cnn Hough | 0.939 | 10.74 | 20.73 | 7.2 |

Paired Hough minus RANSAC (95% BCa CI): classical MAE both valid -0.59 [-0.81, -0.39], valid -0.009 [-0.014, -0.004], penalized -0.35 [-1.08, +0.34]; cnn MAE -0.34 [-0.58, -0.13], valid -0.015 [-0.021, -0.011], penalized +0.03 [-0.62, +0.67].
Hough is slightly more accurate where both fit and about twice as fast in the fit step, but refuses more frames (on those, RANSAC's MAE was already about 130 px). Penalized MAE shows no difference, so neither fitter wins; RANSAC stays the default (the brief asks for it and it reaches more frames). Most of the headline gap (14.11 vs 12.07) is which frames count as valid; the paired gain is 0.59 px. Caveat: minLineLength and maxLineGap are at the edge of the widened validation grid.
