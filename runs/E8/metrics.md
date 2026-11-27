# E8: monocular distance (ground plane vs size prior)

No ground-truth depth exists for TuSimple. Evidence = exact synthetic tests (tests/test_distance.py), agreement of two independent estimators on pseudo-labeled boxes, and the dash period recovered on held-out images. CIs: 95% bootstrap (BCa) of the median.

Calib status: config calib = this run. Wall time 40.1 s.

## Scale factors (measured on TuSimple TRAIN)

| Quantity | Value | Basis |
|---|---|---|
| ego-lane width, TOP px (rows 0 / 360 / 719) | 356.4 / 361.7 / 367.8 | median over 3055 train frames (labels) |
| sx (lateral) | 10.215 mm/px | ASSUMED lane width 3.7 m / 362.2 px |
| dash period, extended TOP px | 823.0 [816.4, 829.4] (n=1756) | autocorrelation, 2419 of 6131 lane profiles pass the gates |
| sy (longitudinal) | 14.812 mm/px | ASSUMED period 12.19 m |
| dash length (near field / all) | 3.64 / 3.53 m | assumed 3.05 m (blur lengthens dashes) |

## Camera recovered from the metric homography (principal point = image centre ASSUMED)

| Quantity | Value |
|---|---|
| focal length f | 1961 px (at period CI bounds: 1945 .. 1977); HFOV 36.2 deg |
| camera height | 1.74 m |
| pitch (down) | 3.88 deg |
| camera foot to near edge of top view (TOP v=720) | 6.96 m |
| far edge of the measured band (TOP v=-2500) | 54.7 m |
| camera lateral position | TOP u = 305.9 px (lane centre ~320) |
| cos(angle r1, r2), check | 0.0062 |
| horizon row at x=640 | 227.1 px |

## Period measurement bias on rendered roads (exact ground truth)

Rendered TuSimple-like camera (f, height, pitch above), 4 dash phases x 2 blur levels x 2 sides: 16/16 pass the gates; relative error of the measured period median -0.010, range [-0.020, +0.000] (blur stretches far dashes toward the horizon in the top view). A negative bias means sy, and so every distance, is overestimated by about the same fraction.

## Dash period on held-out images (sy from train)

| Split | images | median period (m) | median relative diff vs assumed |
|---|---|---|---|
| val | 312 | 11.92 [11.70, 12.13] (n=312) | -0.022 [-0.040, -0.005] (n=312) |
| test | 2038 | 12.81 [12.68, 12.95] (n=2038) | 0.051 [0.040, 0.062] (n=2038) |

## Agreement of the two estimators (pseudo-labeled TuSimple boxes)

rel_diff = (size_prior - ground_plane) / ground_plane per box. Boxes: 251 with a height prior, 235 used in 52 images; excluded: {'truncated_bottom': 0, 'truncated_top': 0, 'outside_ground_plane': 16}, height < 10 px: 0.

| Set | n | median rel diff | median abs rel diff | height that would make them agree (m) |
|---|---|---|---|---|
| headline: bus, car | 177 | 0.140 [0.088, 0.174] (n=177) | 0.150 [0.126, 0.208] (n=177) | |
| headline, per-image medians | 49 | 0.149 [0.080, 0.237] (n=49) | | |
| all used boxes | 235 | 0.218 [0.156, 0.261] (n=235) | 0.223 [0.189, 0.261] (n=235) | |
| all, per-image medians (cluster check) | 52 | 0.247 [0.168, 0.347] (n=52) | | |
| bus (H = 3.2 m) | 1 | 1.147 [nan, nan] (n=1) | 1.147 [nan, nan] (n=1) | 1.49 [nan, nan] (n=1) |
| car (H = 1.5 m) | 176 | 0.136 [0.088, 0.173] (n=176) | 0.150 [0.126, 0.203] (n=176) | 1.32 [1.28, 1.38] (n=176) |
| truck (H = 3.0 m) | 58 | 0.701 [0.618, 0.782] (n=58) | 0.701 [0.618, 0.782] (n=58) | 1.76 [1.68, 1.85] (n=58) |

| ground distance bin (m) | n | median rel diff | median ground error per 1 px of box bottom (m) |
|---|---|---|---|
| 0..20 | 10 | 0.080 | 0.07 |
| 20..40 | 44 | 0.072 | 0.32 |
| 40..80 | 127 | 0.319 | 1.17 |
| 80..inf | 54 | 0.181 | 2.28 |

## Sensitivity to the period assumption

| assumed period (m) | f (px) | camera height (m) | near edge (m) | median rel diff | median car ground distance (m) |
|---|---|---|---|---|---|
| 14.63 | 2355 | 1.74 | 8.41 | 0.217 | 77.6 |

Both estimators scale with f (ground: Z = f * h_cam / (y - y_horizon); size: Z = f * H / h), and the camera height is fixed by the lateral scale, so their agreement tests the class-height priors against the camera height, not the period assumption. The period assumption moves ALL distances together.
