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
