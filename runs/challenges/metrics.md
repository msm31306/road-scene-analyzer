# Challenge breakdown (easy / moderate / difficult, per challenge type, overall)

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

Rules: `configs/challenge_levels.yaml`, written and fixed on 2026-11-27 BEFORE any result was joined to the levels (the tool writes `lane_levels.csv` from labels only, then reads the run outputs). Nothing was retrained; lane numbers are re-aggregations of `runs/E1`, `runs/E1_ablation_nearest_center`, `runs/E1b`, `runs/E7` per-image files; object numbers come from the existing weights predicting the existing test crops on CPU.

## Lanes: difficulty rule

```
difficult = tag in difficult_tags OR curvature >= curvature_high_px OR crossing
            OR fewer than 2 ego boundaries labeled
easy      = (not difficult) AND tag == easy AND curvature <= curvature_low_px
            AND both ego boundaries labeled at every bottom_rows row
moderate  = everything else (shadow tag, medium curvature, ego boundaries missing near the bottom)
```

Night / faded paint attack the candidate stage; high curvature attacks the straight-line model; a lane change breaks the calibrated position prior and the Kalman gate (E1b / E7 failure cases, known before this breakdown from the examples in docs/examples 06, 07). One of these alone is enough to be hard. Easy needs all nuisances absent. Shadow and missing near-field labels (usually a car over the line) are milder: they go to moderate.

Curvature = max |residual| of the best straight line through the GT ego boundary at the 8 eval rows (image px): the error a perfect straight-line model must make. Lane change = E7 crossing rule. Curvature quantiles (px): p50 0.5, p90 0.8, p99 6.3.

### Counts (TuSimple test, 2,782 images): tag x level

| tag | easy | moderate | difficult | all |
|---|---|---|---|---|
| easy | 1387 | 381 | 46 | 1814 |
| shadow | 0 | 836 | 13 | 849 |
| night | 0 | 0 | 106 | 106 |
| faded | 0 | 0 | 13 | 13 |
| all | 1387 | 1217 | 178 | 2782 |

### Challenge counts (an image can have several)

| challenge | n |
|---|---|
| tag: easy | 1814 |
| tag: shadow | 849 |
| tag: night | 106 |
| tag: faded | 13 |
| curvature low | 2644 |
| curvature medium | 130 |
| curvature high | 8 |
| lane change / crossing (E7 rule) | 29 |
| ego boundaries not both labeled at rows 630/670 | 574 |
| only one ego boundary labeled | 23 |
| 2 labeled lanes | 6 |
| 3 labeled lanes | 1741 |
| 4 labeled lanes | 466 |
| 5+ labeled lanes | 569 |

Reasons for "difficult" (several can apply): tag:night 106, crossing 29, one_ego_side 23, tag:faded 13, high_curvature 8.

Check: E1b classical / cnn reproduce E1 per image: {'E1b_classical_reproduces_E1': {'n': 2782, 'n_mismatch': 0}, 'E1b_cnn_reproduces_E1': {'n': 2782, 'n_mismatch': 0}}.

### Lane arms per level: MAE over valid images (px)

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 14.11 | 13.43 | 13.69 | 13.67 | 12.50 | 12.60 | 12.22 | 86.23 | 77.00 |
| easy | 1387 | 9.88 | 9.72 | 9.71 | 10.35 | 7.77 | 7.93 | 8.07 | 79.94 | 72.35 |
| moderate | 1217 | 17.25 | 16.15 | 16.53 | 16.20 | 14.88 | 15.68 | 15.34 | 99.56 | 87.85 |
| difficult | 178 | 28.95 | 27.15 | 28.95 | 25.23 | 35.88 | 30.03 | 24.86 | 40.89 | 34.64 |

Valid fraction per level:

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 0.956 | 0.954 | 0.952 | 0.951 | 0.985 | 0.985 | 0.985 | 0.973 | 0.969 |
| easy | 1387 | 0.981 | 0.986 | 0.985 | 0.982 | 0.999 | 0.999 | 0.998 | 0.991 | 0.990 |
| moderate | 1217 | 0.949 | 0.942 | 0.936 | 0.939 | 0.984 | 0.982 | 0.984 | 0.966 | 0.964 |
| difficult | 178 | 0.809 | 0.798 | 0.809 | 0.792 | 0.893 | 0.899 | 0.882 | 0.871 | 0.843 |

Median MAE over valid images per level (px):

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 7.23 | 7.01 | 7.16 | 7.28 | 6.49 | 6.49 | 6.48 | 18.32 | 11.53 |
| easy | 1387 | 7.40 | 7.25 | 7.42 | 7.58 | 6.51 | 6.56 | 6.48 | 11.78 | 10.18 |
| moderate | 1217 | 7.15 | 6.78 | 6.99 | 7.32 | 6.48 | 6.47 | 6.49 | 109.96 | 41.33 |
| difficult | 178 | 6.08 | 5.85 | 6.12 | 5.55 | 6.42 | 6.05 | 6.29 | 5.41 | 5.24 |

### Lane arms per tag: MAE over valid images (px)

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 14.11 | 13.43 | 13.69 | 13.67 | 12.50 | 12.60 | 12.22 | 86.23 | 77.00 |
| easy | 1814 | 13.68 | 13.28 | 13.55 | 13.82 | 12.65 | 12.66 | 11.97 | 80.82 | 73.08 |
| shadow | 849 | 15.46 | 13.98 | 14.27 | 13.89 | 12.65 | 12.93 | 13.18 | 105.94 | 92.01 |
| night | 106 | 5.60 | 5.34 | 5.62 | 5.05 | 5.80 | 6.12 | 6.08 | 7.54 | 7.69 |
| faded | 13 | 55.50 | 77.20 | 72.99 | 56.65 | 40.99 | 39.73 | 35.76 | 111.80 | 128.38 |

Valid fraction per tag:

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 0.956 | 0.954 | 0.952 | 0.951 | 0.985 | 0.985 | 0.985 | 0.973 | 0.969 |
| easy | 1814 | 0.957 | 0.958 | 0.956 | 0.955 | 0.988 | 0.989 | 0.988 | 0.978 | 0.973 |
| shadow | 849 | 0.971 | 0.968 | 0.963 | 0.966 | 0.994 | 0.991 | 0.991 | 0.979 | 0.981 |
| night | 106 | 0.849 | 0.821 | 0.840 | 0.821 | 0.906 | 0.915 | 0.906 | 0.849 | 0.830 |
| faded | 13 | 0.769 | 0.615 | 0.615 | 0.538 | 0.692 | 0.692 | 0.692 | 0.846 | 0.769 |

Median MAE over valid images per tag (px):

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 7.23 | 7.01 | 7.16 | 7.28 | 6.49 | 6.49 | 6.48 | 18.32 | 11.53 |
| easy | 1814 | 7.53 | 7.35 | 7.53 | 7.71 | 6.69 | 6.72 | 6.69 | 12.97 | 10.39 |
| shadow | 849 | 6.97 | 6.64 | 6.80 | 7.12 | 6.31 | 6.20 | 6.18 | 122.43 | 86.40 |
| night | 106 | 3.85 | 4.14 | 3.88 | 4.57 | 4.35 | 4.64 | 4.28 | 3.71 | 3.71 |
| faded | 13 | 44.37 | 31.11 | 44.39 | 18.81 | 12.27 | 11.91 | 12.00 | 58.15 | 93.07 |

### Lane arms per GT curvature bin: MAE over valid images (px)

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 14.11 | 13.43 | 13.69 | 13.67 | 12.50 | 12.60 | 12.22 | 86.23 | 77.00 |
| low | 2644 | 14.08 | 13.45 | 13.52 | 13.72 | 12.48 | 12.66 | 12.17 | 86.63 | 77.34 |
| medium | 130 | 13.97 | 12.57 | 16.15 | 12.70 | 12.93 | 11.39 | 12.97 | 78.25 | 69.36 |
| high | 8 | 27.09 | 20.33 | 27.12 | 14.71 | 14.86 | 13.19 | 14.49 | 82.36 | 85.29 |

Valid fraction per GT curvature bin:

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 0.956 | 0.954 | 0.952 | 0.951 | 0.985 | 0.985 | 0.985 | 0.973 | 0.969 |
| low | 2644 | 0.956 | 0.954 | 0.952 | 0.950 | 0.986 | 0.986 | 0.985 | 0.973 | 0.969 |
| medium | 130 | 0.954 | 0.962 | 0.962 | 0.962 | 0.962 | 0.962 | 0.969 | 0.962 | 0.962 |
| high | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Lane arms by lane change / crossing: MAE over valid images (px)

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 14.11 | 13.43 | 13.69 | 13.67 | 12.50 | 12.60 | 12.22 | 86.23 | 77.00 |
| False | 2753 | 13.50 | 12.93 | 13.00 | 13.16 | 11.26 | 11.40 | 11.41 | 86.25 | 77.11 |
| True | 29 | 130.12 | 90.89 | 121.14 | 92.82 | 153.37 | 148.08 | 111.39 | 83.57 | 63.69 |

Valid fraction by lane change / crossing:

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 0.956 | 0.954 | 0.952 | 0.951 | 0.985 | 0.985 | 0.985 | 0.973 | 0.969 |
| False | 2753 | 0.961 | 0.958 | 0.956 | 0.955 | 0.987 | 0.987 | 0.987 | 0.974 | 0.971 |
| True | 29 | 0.483 | 0.586 | 0.586 | 0.586 | 0.828 | 0.828 | 0.759 | 0.828 | 0.793 |

### Lane arms by ego boundaries labeled at the bottom rows: MAE over valid images (px)

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 14.11 | 13.43 | 13.69 | 13.67 | 12.50 | 12.60 | 12.22 | 86.23 | 77.00 |
| True | 2208 | 10.32 | 9.86 | 9.98 | 10.43 | 8.20 | 8.43 | 8.58 | 85.85 | 76.09 |
| False | 574 | 30.26 | 28.88 | 29.88 | 27.83 | 29.82 | 29.32 | 26.79 | 87.78 | 80.77 |

Valid fraction by ego boundaries labeled at the bottom rows:

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 0.956 | 0.954 | 0.952 | 0.951 | 0.985 | 0.985 | 0.985 | 0.973 | 0.969 |
| True | 2208 | 0.976 | 0.977 | 0.976 | 0.975 | 0.994 | 0.994 | 0.993 | 0.984 | 0.983 |
| False | 574 | 0.882 | 0.868 | 0.861 | 0.859 | 0.951 | 0.953 | 0.953 | 0.929 | 0.915 |

### Lane arms by number of labeled lanes: MAE over valid images (px)

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 14.11 | 13.43 | 13.69 | 13.67 | 12.50 | 12.60 | 12.22 | 86.23 | 77.00 |
| 2 | 6 | 8.00 | 6.32 | 7.97 | 7.84 | 8.24 | 8.49 | 11.00 | 66.27 | 6.20 |
| 3 | 1741 | 13.60 | 12.83 | 12.90 | 12.76 | 12.08 | 12.28 | 12.24 | 88.28 | 80.93 |
| 4 | 466 | 16.17 | 15.41 | 16.06 | 15.95 | 14.16 | 14.14 | 13.27 | 86.86 | 71.56 |
| 5+ | 569 | 14.02 | 13.66 | 14.14 | 14.57 | 12.52 | 12.37 | 11.30 | 79.59 | 70.06 |

Valid fraction by number of labeled lanes:

| group | n | classical | cnn | cnn_soft | cnn_quad | cnn_temporal | cnn_quad_temporal | classical_temporal | nearest_centre_classical | nearest_centre_cnn |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2782 | 0.956 | 0.954 | 0.952 | 0.951 | 0.985 | 0.985 | 0.985 | 0.973 | 0.969 |
| 2 | 6 | 0.833 | 0.833 | 0.833 | 0.833 | 1.000 | 1.000 | 1.000 | 0.833 | 0.833 |
| 3 | 1741 | 0.949 | 0.947 | 0.943 | 0.943 | 0.989 | 0.988 | 0.986 | 0.972 | 0.970 |
| 4 | 466 | 0.979 | 0.979 | 0.976 | 0.976 | 0.979 | 0.983 | 0.983 | 0.979 | 0.976 |
| 5+ | 569 | 0.961 | 0.958 | 0.963 | 0.958 | 0.981 | 0.979 | 0.981 | 0.972 | 0.963 |

### Paired contrasts per level and tag (b - a; negative MAE = b better; MAE over images valid in both arms)

| group_type | group | contrast | n | n_both_valid | MAE diff [95% BCa CI] | valid diff [95% CI] |
|---|---|---|---|---|---|---|
| overall | all | cnn - classical | 2782 | 2637 | -0.33 [-0.83, 0.19] | -0.002 [-0.006, +0.003] |
| overall | all | cnn_temporal - cnn | 2782 | 2645 | -1.55 [-2.39, -0.66] | +0.031 [+0.024, +0.038] |
| overall | all | cnn_temporal - classical_temporal | 2782 | 2730 | -0.16 [-0.78, 0.70] | +0.001 [-0.002, +0.004] |
| overall | all | nearest_centre_cnn - nearest_centre_classical | 2782 | 2690 | -9.19 [-11.15, -7.28] | -0.004 [-0.007, -0.001] |
| level | easy | cnn - classical | 1387 | 1358 | -0.14 [-0.59, 0.17] | +0.004 [+0.000, +0.009] |
| level | easy | cnn_temporal - cnn | 1387 | 1366 | -1.95 [-2.61, -1.33] | +0.013 [+0.007, +0.020] |
| level | easy | cnn_temporal - classical_temporal | 1387 | 1383 | -0.33 [-0.88, -0.07] | +0.001 [-0.001, +0.004] |
| level | easy | nearest_centre_cnn - nearest_centre_classical | 1387 | 1371 | -7.51 [-10.06, -5.19] | -0.001 [-0.005, +0.001] |
| level | moderate | cnn - classical | 1217 | 1141 | -0.66 [-1.65, 0.46] | -0.007 [-0.015, -0.001] |
| level | moderate | cnn_temporal - cnn | 1217 | 1139 | -1.81 [-3.24, -0.52] | +0.042 [+0.030, +0.056] |
| level | moderate | cnn_temporal - classical_temporal | 1217 | 1192 | -0.71 [-1.88, 0.27] | -0.001 [-0.007, +0.004] |
| level | moderate | nearest_centre_cnn - nearest_centre_classical | 1217 | 1169 | -11.79 [-15.25, -8.43] | -0.002 [-0.008, +0.002] |
| level | difficult | cnn - classical | 178 | 138 | 0.50 [-1.63, 4.12] | -0.011 [-0.045, +0.022] |
| level | difficult | cnn_temporal - cnn | 178 | 140 | 4.46 [-3.72, 16.93] | +0.096 [+0.051, +0.146] |
| level | difficult | cnn_temporal - classical_temporal | 178 | 155 | 5.48 [-0.77, 21.43] | +0.011 [-0.011, +0.039] |
| level | difficult | nearest_centre_cnn - nearest_centre_classical | 178 | 150 | -4.29 [-14.01, 0.81] | -0.028 [-0.062, -0.011] |
| tag | easy | cnn - classical | 1814 | 1725 | -0.15 [-0.60, 0.49] | +0.001 [-0.004, +0.007] |
| tag | easy | cnn_temporal - cnn | 1814 | 1731 | -1.47 [-2.50, -0.29] | +0.030 [+0.021, +0.039] |
| tag | easy | cnn_temporal - classical_temporal | 1814 | 1785 | 0.12 [-0.58, 1.43] | -0.001 [-0.005, +0.003] |
| tag | easy | nearest_centre_cnn - nearest_centre_classical | 1814 | 1763 | -7.68 [-10.01, -5.50] | -0.005 [-0.009, -0.002] |
| tag | shadow | cnn - classical | 849 | 817 | -0.96 [-2.24, 0.11] | -0.002 [-0.011, +0.006] |
| tag | shadow | cnn_temporal - cnn | 849 | 820 | -1.54 [-3.11, -0.11] | +0.026 [+0.015, +0.039] |
| tag | shadow | cnn_temporal - classical_temporal | 849 | 841 | -0.76 [-2.18, 0.25] | +0.004 [+0.001, +0.009] |
| tag | shadow | nearest_centre_cnn - nearest_centre_classical | 849 | 829 | -13.63 [-17.88, -9.57] | +0.002 [-0.002, +0.008] |
| tag | night | cnn - classical | 106 | 87 | 0.09 [-0.11, 0.36] | -0.028 [-0.075, -0.009] |
| tag | night | cnn_temporal - cnn | 106 | 87 | -0.31 [-1.00, 0.32] | +0.085 [+0.038, +0.151] |
| tag | night | cnn_temporal - classical_temporal | 106 | 96 | -0.28 [-0.87, -0.04] | +0.000 [+0.000, +0.000] |
| tag | night | nearest_centre_cnn - nearest_centre_classical | 106 | 88 | 0.09 [-0.08, 0.40] | -0.019 [-0.066, +0.000] |
| tag | faded | cnn - classical | 13 | 8 | 19.59 [-5.05, 76.79] | -0.154 [-0.462, +0.000] |
| tag | faded | cnn_temporal - cnn | 13 | 7 | -37.62 [-101.74, -13.66] | +0.077 [-0.154, +0.308] |
| tag | faded | cnn_temporal - classical_temporal | 13 | 8 | -0.73 [-8.33, 6.09] | +0.000 [-0.231, +0.231] |
| tag | faded | nearest_centre_cnn - nearest_centre_classical | 13 | 10 | 11.21 [-1.51, 47.70] | -0.077 [-0.385, +0.000] |

### E7 lane departure per level, tag and crossing (frames with a GT offset)

| group_type | group | arm | n_gt | coverage | offset_mae_m | offset_median_m | accuracy | warning_f1 | n_gt_warn |
|---|---|---|---|---|---|---|---|---|---|
| overall | all | cnn | 2708 | 0.998 | 0.070 | 0.031 | 0.936 | 0.864 | 665 |
| overall | all | cnn_hyst | 2708 | 0.998 | 0.070 | 0.031 | 0.944 | 0.878 | 665 |
| overall | all | cnn_temporal | 2708 | 1.000 | 0.057 | 0.024 | 0.945 | 0.882 | 665 |
| level | easy | cnn | 1387 | 1.000 | 0.047 | 0.029 | 0.960 | 0.783 | 121 |
| level | easy | cnn_hyst | 1387 | 1.000 | 0.047 | 0.029 | 0.965 | 0.800 | 121 |
| level | easy | cnn_temporal | 1387 | 1.000 | 0.034 | 0.023 | 0.967 | 0.813 | 121 |
| level | moderate | cnn | 1168 | 0.999 | 0.084 | 0.032 | 0.913 | 0.886 | 480 |
| level | moderate | cnn_hyst | 1168 | 0.999 | 0.084 | 0.032 | 0.925 | 0.902 | 480 |
| level | moderate | cnn_temporal | 1168 | 1.000 | 0.070 | 0.025 | 0.926 | 0.905 | 480 |
| level | difficult | cnn | 153 | 0.967 | 0.174 | 0.040 | 0.902 | 0.866 | 64 |
| level | difficult | cnn_hyst | 153 | 0.967 | 0.174 | 0.040 | 0.895 | 0.855 | 64 |
| level | difficult | cnn_temporal | 153 | 1.000 | 0.162 | 0.024 | 0.889 | 0.840 | 64 |
| tag | easy | cnn | 1768 | 0.999 | 0.068 | 0.031 | 0.945 | 0.873 | 414 |
| tag | easy | cnn_hyst | 1768 | 0.999 | 0.068 | 0.031 | 0.949 | 0.882 | 414 |
| tag | easy | cnn_temporal | 1768 | 1.000 | 0.056 | 0.025 | 0.949 | 0.885 | 414 |
| tag | shadow | cnn | 824 | 1.000 | 0.072 | 0.031 | 0.919 | 0.846 | 220 |
| tag | shadow | cnn_hyst | 824 | 1.000 | 0.072 | 0.031 | 0.933 | 0.872 | 220 |
| tag | shadow | cnn_temporal | 824 | 1.000 | 0.060 | 0.024 | 0.934 | 0.871 | 220 |
| tag | night | cnn | 104 | 0.952 | 0.073 | 0.019 | 0.952 | 0.900 | 30 |
| tag | night | cnn_hyst | 104 | 0.952 | 0.073 | 0.019 | 0.942 | 0.885 | 30 |
| tag | night | cnn_temporal | 104 | 1.000 | 0.034 | 0.017 | 0.962 | 0.933 | 30 |
| tag | faded | cnn | 12 | 1.000 | 0.251 | 0.115 | 0.750 | 0.400 | 1 |
| tag | faded | cnn_hyst | 12 | 1.000 | 0.251 | 0.115 | 0.917 | 0.667 | 1 |
| tag | faded | cnn_temporal | 12 | 1.000 | 0.145 | 0.031 | 0.917 | 0.000 | 1 |
| crossing | False | cnn | 2679 | 0.998 | 0.065 | 0.030 | 0.937 | 0.863 | 636 |
| crossing | False | cnn_hyst | 2679 | 0.998 | 0.065 | 0.030 | 0.946 | 0.880 | 636 |
| crossing | False | cnn_temporal | 2679 | 1.000 | 0.050 | 0.024 | 0.948 | 0.886 | 636 |
| crossing | True | cnn | 29 | 1.000 | 0.505 | 0.108 | 0.828 | 0.889 | 29 |
| crossing | True | cnn_hyst | 29 | 1.000 | 0.505 | 0.108 | 0.759 | 0.846 | 29 |
| crossing | True | cnn_temporal | 29 | 1.000 | 0.655 | 0.313 | 0.655 | 0.760 | 29 |

E7 paired cnn_temporal - cnn:

| group_type | group | n | offset error diff m [95% CI] | accuracy diff [95% CI] |
|---|---|---|---|---|
| overall | all | 2708 | -0.013 [-0.020, -0.007] | +0.008 [-0.001, +0.018] |
| level | easy | 1387 | -0.013 [-0.016, -0.009] | +0.007 [-0.003, +0.017] |
| level | moderate | 1168 | -0.014 [-0.026, -0.004] | +0.013 [-0.003, +0.028] |
| level | difficult | 153 | -0.010 [-0.088, +0.059] | -0.013 [-0.065, +0.039] |
| tag | easy | 1768 | -0.012 [-0.019, -0.005] | +0.004 [-0.007, +0.015] |
| tag | shadow | 824 | -0.011 [-0.023, +0.000] | +0.016 [-0.001, +0.033] |
| tag | night | 104 | -0.043 [-0.166, -0.013] | +0.010 [-0.029, +0.058] |
| tag | faded | 12 | -0.107 [-0.381, +0.068] | +0.167 [-0.167, +0.500] |
| crossing | False | 2679 | -0.015 [-0.021, -0.010] | +0.010 [+0.002, +0.019] |
| crossing | True | 29 | +0.150 [-0.188, +0.437] | -0.172 [-0.379, +0.000] |

## Objects: join of the test crops to BDD boxes

The crop cache stores the image name per crop but no box id, so the deterministic crop order of `rsa.data.prep_bdd` was re-run without saving anything (global rng for the car cap over train, val, test; per-image rng for the hard and random backgrounds). Check: {"n_crops": 7731, "n_images": 2533, "order_label_src_match": true, "tag_mismatch": 0, "pixel_checked": 7731, "pixel_mismatch": 0, "image_sizes": {"1280x720": 2533}}.

Overall macro-F1 from this tool vs published (mean of 3 seeds): {"dense": 0.5059, "cnn_aug": 0.7645, "cnn_noaug": 0.7785, "noaug_bias": 0.8303, "deployed": 0.8303} vs {"dense": 0.5059, "cnn_aug": 0.7645, "cnn_noaug": 0.7785}.

## Objects: difficulty rule

```
easy      = timeofday == daytime AND zero factors (so also not small)
difficult = two or more factors
moderate  = everything else (exactly one factor, or zero factors with undefined time of day)
```

Each factor is a known nuisance for a 64 px crop classifier (E5 diagnosis: false motorcycles are dark night cars and cut-off cars; misses are night, blur, heavy occlusion). Factors compound, so a count rule is used instead of hand-picked combinations; it is symmetric and needs no tuning. Factors: low light (night or dawn/dusk), adverse weather (rainy, snowy, foggy), occluded, truncated, small (short side < 48 px). Background crops have no occluded / truncated flags.

### Counts (BDD100K test crops): class x level

| class | easy | moderate | difficult | all |
|---|---|---|---|---|
| background | 870 | 1790 | 1204 | 3864 |
| car | 273 | 849 | 1878 | 3000 |
| bus | 67 | 251 | 374 | 692 |
| motorcycle | 7 | 82 | 86 | 175 |
| all | 1217 | 2972 | 3542 | 7731 |

### Challenge counts

| attribute | value | n_crops | n_objects |
|---|---|---|---|
| timeofday | daytime | 4379 | 2236 |
| timeofday | night | 2745 | 1326 |
| timeofday | dawn/dusk | 590 | 295 |
| timeofday | undefined | 17 | 10 |
| weather | clear | 3981 | 1974 |
| weather | overcast | 1047 | 529 |
| weather | undefined | 918 | 469 |
| weather | snowy | 655 | 329 |
| weather | partly cloudy | 575 | 292 |
| weather | rainy | 539 | 265 |
| weather | foggy | 16 | 9 |
| size_bin | small 24-47 | 3675 | 1654 |
| size_bin | medium 48-95 | 2186 | 1209 |
| size_bin | large >=96 | 1870 | 1004 |
| kind | object | 3867 | 3867 |
| kind | random_bg | 2533 | 0 |
| kind | hard_bg | 1331 | 0 |
| occluded | True | 2333 | 2333 |
| truncated | True | 586 | 586 |

### Object classifier by overall (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 7731 | 3864 | 3000 | 692 | 175 | 0.506 +- 0.009 | 0.765 +- 0.003 | 0.779 +- 0.012 | 0.830 +- 0.005 | 0.830 +- 0.005 | 0.620 +- 0.014 | 0.880 +- 0.003 | 0.886 +- 0.005 | 0.909 +- 0.006 | 0.909 +- 0.006 |

### Object classifier by level (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easy | 1217 | 870 | 273 | 67 | 7 | 0.522 +- 0.006 | 0.776 +- 0.016 | 0.779 +- 0.019 | 0.859 +- 0.052 | 0.859 +- 0.052 | 0.692 +- 0.015 | 0.944 +- 0.007 | 0.938 +- 0.008 | 0.952 +- 0.011 | 0.952 +- 0.011 |
| moderate | 2972 | 1790 | 849 | 251 | 82 | 0.541 +- 0.009 | 0.815 +- 0.010 | 0.814 +- 0.015 | 0.843 +- 0.004 | 0.843 +- 0.004 | 0.660 +- 0.018 | 0.914 +- 0.004 | 0.911 +- 0.007 | 0.920 +- 0.011 | 0.920 +- 0.011 |
| difficult | 3542 | 1204 | 1878 | 374 | 86 | 0.472 +- 0.012 | 0.723 +- 0.007 | 0.748 +- 0.009 | 0.811 +- 0.004 | 0.811 +- 0.004 | 0.562 +- 0.014 | 0.830 +- 0.006 | 0.847 +- 0.004 | 0.886 +- 0.001 | 0.886 +- 0.001 |

### Object classifier by timeofday (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| daytime | 4379 | 2143 | 1624 | 471 | 141 | 0.533 +- 0.007 | 0.806 +- 0.007 | 0.815 +- 0.008 | 0.851 +- 0.005 | 0.851 +- 0.005 | 0.634 +- 0.008 | 0.890 +- 0.005 | 0.891 +- 0.005 | 0.915 +- 0.003 | 0.915 +- 0.003 |
| night | 2745 | 1419 | 1139 | 158 | 29 | 0.456 +- 0.012 | 0.681 +- 0.005 | 0.692 +- 0.015 | 0.764 +- 0.013 | 0.764 +- 0.013 | 0.596 +- 0.023 | 0.868 +- 0.004 | 0.877 +- 0.007 | 0.902 +- 0.013 | 0.902 +- 0.013 |
| dawn/dusk | 590 | 295 | 231 | 59 | 5 | 0.500 +- 0.011 | 0.703 +- 0.027 | 0.763 +- 0.020 | 0.788 +- 0.034 | 0.788 +- 0.034 | 0.630 +- 0.021 | 0.865 +- 0.017 | 0.893 +- 0.020 | 0.911 +- 0.007 | 0.911 +- 0.007 |
| undefined | 17 | 7 | 6 | 4 | 0 | 0.458 +- 0.023 | 0.696 +- 0.056 | 0.723 +- 0.047 | 0.717 +- 0.070 | 0.717 +- 0.070 | 0.490 +- 0.034 | 0.706 +- 0.059 | 0.725 +- 0.034 | 0.725 +- 0.068 | 0.725 +- 0.068 |

### Object classifier by weather (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear | 3981 | 2007 | 1578 | 323 | 73 | 0.494 +- 0.008 | 0.741 +- 0.005 | 0.755 +- 0.014 | 0.809 +- 0.009 | 0.809 +- 0.009 | 0.619 +- 0.015 | 0.878 +- 0.002 | 0.885 +- 0.006 | 0.906 +- 0.009 | 0.906 +- 0.009 |
| partly cloudy | 575 | 283 | 212 | 48 | 32 | 0.562 +- 0.014 | 0.831 +- 0.006 | 0.850 +- 0.012 | 0.856 +- 0.007 | 0.856 +- 0.007 | 0.656 +- 0.022 | 0.899 +- 0.004 | 0.909 +- 0.010 | 0.919 +- 0.004 | 0.919 +- 0.004 |
| overcast | 1047 | 518 | 407 | 98 | 24 | 0.528 +- 0.007 | 0.804 +- 0.020 | 0.803 +- 0.006 | 0.841 +- 0.010 | 0.841 +- 0.010 | 0.649 +- 0.008 | 0.902 +- 0.008 | 0.902 +- 0.005 | 0.921 +- 0.007 | 0.921 +- 0.007 |
| rainy | 539 | 274 | 209 | 45 | 11 | 0.495 +- 0.023 | 0.742 +- 0.017 | 0.759 +- 0.018 | 0.840 +- 0.020 | 0.840 +- 0.020 | 0.597 +- 0.013 | 0.866 +- 0.012 | 0.870 +- 0.021 | 0.898 +- 0.018 | 0.898 +- 0.018 |
| snowy | 655 | 326 | 256 | 72 | 1 | 0.449 +- 0.009 | 0.665 +- 0.009 | 0.674 +- 0.019 | 0.778 +- 0.020 | 0.778 +- 0.020 | 0.573 +- 0.020 | 0.876 +- 0.008 | 0.881 +- 0.020 | 0.927 +- 0.012 | 0.927 +- 0.012 |
| foggy | 16 | 7 | 9 | 0 | 0 | 0.668 +- 0.024 | 0.926 +- 0.019 | 0.860 +- 0.085 | 0.895 +- 0.072 | 0.895 +- 0.072 | 0.583 +- 0.036 | 0.917 +- 0.036 | 0.854 +- 0.095 | 0.896 +- 0.072 | 0.896 +- 0.072 |
| undefined | 918 | 449 | 329 | 106 | 34 | 0.534 +- 0.005 | 0.782 +- 0.009 | 0.798 +- 0.012 | 0.844 +- 0.003 | 0.844 +- 0.003 | 0.617 +- 0.011 | 0.867 +- 0.007 | 0.873 +- 0.004 | 0.898 +- 0.005 | 0.898 +- 0.005 |

### Object classifier by occluded (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| False | 1534 | 0 | 1226 | 256 | 52 | 0.541 +- 0.005 | 0.764 +- 0.012 | 0.756 +- 0.020 | 0.813 +- 0.018 | 0.813 +- 0.018 | 0.677 +- 0.009 | 0.841 +- 0.011 | 0.850 +- 0.014 | 0.894 +- 0.017 | 0.894 +- 0.017 |
| True | 2333 | 0 | 1774 | 436 | 123 | 0.485 +- 0.012 | 0.732 +- 0.010 | 0.763 +- 0.008 | 0.823 +- 0.005 | 0.823 +- 0.005 | 0.543 +- 0.018 | 0.797 +- 0.015 | 0.816 +- 0.002 | 0.867 +- 0.008 | 0.867 +- 0.008 |

### Object classifier by truncated (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| False | 3281 | 0 | 2589 | 546 | 146 | 0.528 +- 0.011 | 0.761 +- 0.006 | 0.784 +- 0.011 | 0.845 +- 0.005 | 0.845 +- 0.005 | 0.628 +- 0.016 | 0.842 +- 0.011 | 0.849 +- 0.005 | 0.893 +- 0.009 | 0.893 +- 0.009 |
| True | 586 | 0 | 411 | 146 | 29 | 0.402 +- 0.002 | 0.645 +- 0.005 | 0.657 +- 0.018 | 0.699 +- 0.017 | 0.699 +- 0.017 | 0.422 +- 0.008 | 0.656 +- 0.023 | 0.721 +- 0.019 | 0.792 +- 0.029 | 0.792 +- 0.029 |

### Object classifier by size_bin (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small 24-47 | 3675 | 2021 | 1383 | 196 | 75 | 0.474 +- 0.012 | 0.731 +- 0.002 | 0.736 +- 0.010 | 0.807 +- 0.003 | 0.807 +- 0.003 | 0.616 +- 0.017 | 0.878 +- 0.002 | 0.882 +- 0.006 | 0.912 +- 0.006 | 0.912 +- 0.006 |
| medium 48-95 | 2186 | 977 | 938 | 208 | 63 | 0.536 +- 0.011 | 0.796 +- 0.011 | 0.809 +- 0.004 | 0.850 +- 0.012 | 0.850 +- 0.012 | 0.645 +- 0.015 | 0.890 +- 0.007 | 0.897 +- 0.001 | 0.913 +- 0.008 | 0.913 +- 0.008 |
| large >=96 | 1870 | 866 | 679 | 288 | 37 | 0.510 +- 0.001 | 0.781 +- 0.004 | 0.796 +- 0.028 | 0.822 +- 0.007 | 0.822 +- 0.007 | 0.600 +- 0.010 | 0.874 +- 0.007 | 0.883 +- 0.011 | 0.900 +- 0.007 | 0.900 +- 0.007 |

### Object classifier by kind (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| object | 3867 | 0 | 3000 | 692 | 175 | 0.508 +- 0.009 | 0.742 +- 0.005 | 0.762 +- 0.012 | 0.822 +- 0.007 | 0.822 +- 0.007 | 0.596 +- 0.014 | 0.814 +- 0.013 | 0.829 +- 0.005 | 0.877 +- 0.011 | 0.877 +- 0.011 |
| hard_bg | 1331 | 1331 | 0 | 0 | 0 | 0.785 +- 0.019 | 0.963 +- 0.008 | 0.963 +- 0.006 | 0.966 +- 0.012 | 0.966 +- 0.012 | 0.646 +- 0.026 | 0.930 +- 0.014 | 0.929 +- 0.011 | 0.935 +- 0.023 | 0.935 +- 0.023 |
| random_bg | 2533 | 2533 | 0 | 0 | 0 | 0.782 +- 0.025 | 0.977 +- 0.004 | 0.974 +- 0.004 | 0.972 +- 0.012 | 0.972 +- 0.012 | 0.643 +- 0.033 | 0.955 +- 0.007 | 0.950 +- 0.008 | 0.945 +- 0.023 | 0.945 +- 0.023 |

### Object classifier by tag_cache (mean +- seed std over 3 seeds; macro-F1 over the classes present in the group)

| group | n | n_bg | n_car | n_bus | n_moto | F1 dense | F1 cnn_aug | F1 cnn_noaug | F1 noaug_bias | F1 deployed | acc dense | acc cnn_aug | acc cnn_noaug | acc noaug_bias | acc deployed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easy | 3446 | 2445 | 770 | 189 | 42 | 0.501 +- 0.008 | 0.761 +- 0.008 | 0.760 +- 0.021 | 0.809 +- 0.005 | 0.809 +- 0.005 | 0.673 +- 0.015 | 0.921 +- 0.003 | 0.921 +- 0.010 | 0.938 +- 0.007 | 0.938 +- 0.007 |
| occluded | 1540 | 0 | 1091 | 345 | 104 | 0.514 +- 0.012 | 0.780 +- 0.017 | 0.808 +- 0.005 | 0.842 +- 0.010 | 0.842 +- 0.010 | 0.545 +- 0.017 | 0.810 +- 0.018 | 0.823 +- 0.007 | 0.859 +- 0.009 | 0.859 +- 0.009 |
| night | 2745 | 1419 | 1139 | 158 | 29 | 0.456 +- 0.012 | 0.681 +- 0.005 | 0.692 +- 0.015 | 0.764 +- 0.013 | 0.764 +- 0.013 | 0.596 +- 0.023 | 0.868 +- 0.004 | 0.877 +- 0.007 | 0.902 +- 0.013 | 0.902 +- 0.013 |

### Calibration per level (ECE, 15 bins): bias only vs deployed (bias + temperature)

| group_type | group | arm | n | ECE |
|---|---|---|---|---|
| overall | all | noaug_bias | 7731 | 0.019 +- 0.006 |
| overall | all | deployed | 7731 | 0.013 +- 0.001 |
| level | easy | noaug_bias | 1217 | 0.015 +- 0.001 |
| level | easy | deployed | 1217 | 0.012 +- 0.002 |
| level | moderate | noaug_bias | 2972 | 0.015 +- 0.003 |
| level | moderate | deployed | 2972 | 0.019 +- 0.001 |
| level | difficult | noaug_bias | 3542 | 0.028 +- 0.010 |
| level | difficult | deployed | 3542 | 0.013 +- 0.002 |
| timeofday | daytime | noaug_bias | 4379 | 0.025 +- 0.006 |
| timeofday | daytime | deployed | 4379 | 0.007 +- 0.001 |
| timeofday | night | noaug_bias | 2745 | 0.015 +- 0.008 |
| timeofday | night | deployed | 2745 | 0.030 +- 0.005 |
| timeofday | dawn/dusk | noaug_bias | 590 | 0.026 +- 0.014 |
| timeofday | dawn/dusk | deployed | 590 | 0.024 +- 0.006 |
| timeofday | undefined | noaug_bias | 17 | 0.253 +- 0.038 |
| timeofday | undefined | deployed | 17 | 0.234 +- 0.029 |

### Object contrasts per group (b - a, paired by seed; seeds_b_better = how many of 3 seeds favour b)

| group_type | group | contrast | n | macro-F1 diff (mean +- std over seeds) | seeds_b_better_f1 | acc diff |
|---|---|---|---|---|---|---|
| overall | all | E2: CNN - dense | 7731 | +0.259 +- 0.007 | 3 | +0.260 +- 0.012 |
| overall | all | E3: aug - no-aug | 7731 | -0.014 +- 0.013 | 1 | -0.006 +- 0.008 |
| overall | all | E5+E6: deployed - no-aug baseline | 7731 | +0.052 +- 0.017 | 3 | +0.023 +- 0.010 |
| level | easy | E2: CNN - dense | 1217 | +0.254 +- 0.009 | 3 | +0.252 +- 0.012 |
| level | easy | E3: aug - no-aug | 1217 | -0.002 +- 0.035 | 2 | +0.006 +- 0.015 |
| level | easy | E5+E6: deployed - no-aug baseline | 1217 | +0.080 +- 0.061 | 3 | +0.014 +- 0.016 |
| level | moderate | E2: CNN - dense | 2972 | +0.274 +- 0.011 | 3 | +0.254 +- 0.015 |
| level | moderate | E3: aug - no-aug | 2972 | +0.001 +- 0.009 | 1 | +0.003 +- 0.005 |
| level | moderate | E5+E6: deployed - no-aug baseline | 2972 | +0.029 +- 0.019 | 3 | +0.009 +- 0.017 |
| level | difficult | E2: CNN - dense | 3542 | +0.251 +- 0.006 | 3 | +0.268 +- 0.011 |
| level | difficult | E3: aug - no-aug | 3542 | -0.025 +- 0.016 | 0 | -0.017 +- 0.009 |
| level | difficult | E5+E6: deployed - no-aug baseline | 3542 | +0.063 +- 0.013 | 3 | +0.039 +- 0.005 |
| timeofday | daytime | E2: CNN - dense | 4379 | +0.273 +- 0.002 | 3 | +0.256 +- 0.006 |
| timeofday | daytime | E3: aug - no-aug | 4379 | -0.009 +- 0.014 | 1 | -0.001 +- 0.010 |
| timeofday | daytime | E5+E6: deployed - no-aug baseline | 4379 | +0.037 +- 0.012 | 3 | +0.024 +- 0.008 |
| timeofday | night | E2: CNN - dense | 2745 | +0.226 +- 0.017 | 3 | +0.272 +- 0.024 |
| timeofday | night | E3: aug - no-aug | 2745 | -0.011 +- 0.016 | 1 | -0.009 +- 0.004 |
| timeofday | night | E5+E6: deployed - no-aug baseline | 2745 | +0.072 +- 0.028 | 3 | +0.025 +- 0.019 |
| timeofday | dawn/dusk | E2: CNN - dense | 590 | +0.203 +- 0.031 | 3 | +0.235 +- 0.034 |
| timeofday | dawn/dusk | E3: aug - no-aug | 590 | -0.060 +- 0.045 | 0 | -0.028 +- 0.034 |
| timeofday | dawn/dusk | E5+E6: deployed - no-aug baseline | 590 | +0.025 +- 0.054 | 2 | +0.018 +- 0.017 |
| timeofday | undefined | E2: CNN - dense | 17 | +0.238 +- 0.073 | 3 | +0.216 +- 0.090 |
| timeofday | undefined | E3: aug - no-aug | 17 | -0.027 +- 0.094 | 1 | -0.020 +- 0.090 |
| timeofday | undefined | E5+E6: deployed - no-aug baseline | 17 | -0.007 +- 0.072 | 1 | -0.000 +- 0.059 |
| weather | clear | E2: CNN - dense | 3981 | +0.247 +- 0.012 | 3 | +0.258 +- 0.016 |
| weather | clear | E3: aug - no-aug | 3981 | -0.014 +- 0.017 | 0 | -0.007 +- 0.008 |
| weather | clear | E5+E6: deployed - no-aug baseline | 3981 | +0.054 +- 0.023 | 3 | +0.022 +- 0.016 |
| weather | partly cloudy | E2: CNN - dense | 575 | +0.269 +- 0.020 | 3 | +0.243 +- 0.026 |
| weather | partly cloudy | E3: aug - no-aug | 575 | -0.020 +- 0.012 | 0 | -0.010 +- 0.013 |
| weather | partly cloudy | E5+E6: deployed - no-aug baseline | 575 | +0.006 +- 0.013 | 2 | +0.010 +- 0.013 |
| weather | overcast | E2: CNN - dense | 1047 | +0.276 +- 0.014 | 3 | +0.253 +- 0.004 |
| weather | overcast | E3: aug - no-aug | 1047 | +0.001 +- 0.026 | 2 | -0.000 +- 0.010 |
| weather | overcast | E5+E6: deployed - no-aug baseline | 1047 | +0.038 +- 0.012 | 3 | +0.019 +- 0.004 |
| weather | rainy | E2: CNN - dense | 539 | +0.247 +- 0.017 | 3 | +0.269 +- 0.002 |
| weather | rainy | E3: aug - no-aug | 539 | -0.017 +- 0.035 | 1 | -0.003 +- 0.029 |
| weather | rainy | E5+E6: deployed - no-aug baseline | 539 | +0.081 +- 0.029 | 3 | +0.028 +- 0.010 |
| weather | snowy | E2: CNN - dense | 655 | +0.216 +- 0.010 | 3 | +0.303 +- 0.013 |
| weather | snowy | E3: aug - no-aug | 655 | -0.010 +- 0.025 | 1 | -0.005 +- 0.026 |
| weather | snowy | E5+E6: deployed - no-aug baseline | 655 | +0.104 +- 0.004 | 3 | +0.046 +- 0.012 |
| weather | foggy | E2: CNN - dense | 16 | +0.258 +- 0.010 | 3 | +0.333 +- 0.036 |
| weather | foggy | E3: aug - no-aug | 16 | +0.066 +- 0.101 | 2 | +0.062 +- 0.125 |
| weather | foggy | E5+E6: deployed - no-aug baseline | 16 | +0.035 +- 0.032 | 2 | +0.042 +- 0.036 |
| weather | undefined | E2: CNN - dense | 918 | +0.248 +- 0.006 | 3 | +0.250 +- 0.006 |
| weather | undefined | E3: aug - no-aug | 918 | -0.016 +- 0.017 | 1 | -0.006 +- 0.010 |
| weather | undefined | E5+E6: deployed - no-aug baseline | 918 | +0.046 +- 0.015 | 3 | +0.025 +- 0.009 |
| occluded | False | E2: CNN - dense | 1534 | +0.224 +- 0.014 | 3 | +0.164 +- 0.006 |
| occluded | False | E3: aug - no-aug | 1534 | +0.008 +- 0.009 | 2 | -0.009 +- 0.021 |
| occluded | False | E5+E6: deployed - no-aug baseline | 1534 | +0.057 +- 0.009 | 3 | +0.044 +- 0.004 |
| occluded | True | E2: CNN - dense | 2333 | +0.247 +- 0.002 | 3 | +0.253 +- 0.003 |
| occluded | True | E3: aug - no-aug | 2333 | -0.031 +- 0.018 | 0 | -0.019 +- 0.015 |
| occluded | True | E5+E6: deployed - no-aug baseline | 2333 | +0.060 +- 0.013 | 3 | +0.051 +- 0.009 |
| truncated | False | E2: CNN - dense | 3281 | +0.233 +- 0.006 | 3 | +0.215 +- 0.005 |
| truncated | False | E3: aug - no-aug | 3281 | -0.023 +- 0.016 | 0 | -0.006 +- 0.016 |
| truncated | False | E5+E6: deployed - no-aug baseline | 3281 | +0.062 +- 0.010 | 3 | +0.044 +- 0.006 |
| truncated | True | E2: CNN - dense | 586 | +0.243 +- 0.006 | 3 | +0.234 +- 0.023 |
| truncated | True | E3: aug - no-aug | 586 | -0.012 +- 0.023 | 1 | -0.064 +- 0.029 |
| truncated | True | E5+E6: deployed - no-aug baseline | 586 | +0.043 +- 0.024 | 3 | +0.071 +- 0.010 |
| size_bin | small 24-47 | E2: CNN - dense | 3675 | +0.257 +- 0.014 | 3 | +0.262 +- 0.019 |
| size_bin | small 24-47 | E3: aug - no-aug | 3675 | -0.005 +- 0.008 | 1 | -0.004 +- 0.005 |
| size_bin | small 24-47 | E5+E6: deployed - no-aug baseline | 3675 | +0.072 +- 0.012 | 3 | +0.031 +- 0.008 |
| size_bin | medium 48-95 | E2: CNN - dense | 2186 | +0.260 +- 0.010 | 3 | +0.245 +- 0.008 |
| size_bin | medium 48-95 | E3: aug - no-aug | 2186 | -0.014 +- 0.011 | 0 | -0.007 +- 0.008 |
| size_bin | medium 48-95 | E5+E6: deployed - no-aug baseline | 2186 | +0.040 +- 0.016 | 3 | +0.016 +- 0.010 |
| size_bin | large >=96 | E2: CNN - dense | 1870 | +0.272 +- 0.005 | 3 | +0.275 +- 0.011 |
| size_bin | large >=96 | E3: aug - no-aug | 1870 | -0.015 +- 0.031 | 1 | -0.008 +- 0.017 |
| size_bin | large >=96 | E5+E6: deployed - no-aug baseline | 1870 | +0.026 +- 0.029 | 3 | +0.018 +- 0.017 |

## Caveats

- Lane tags are the image-statistics heuristic of `rsa/data.py`; `faded` has 13 images and no TuSimple image is tagged `occluded`.
- Only 29 test frames are lane changes by the E7 rule; their CIs are wide.
- Lane MAE per group is over the images valid in that arm, so arms with different valid sets are not exactly paired; the contrast table is paired.
- Object macro-F1 in small groups (few motorcycles or buses) is noisy; supports are shown per group. With 3 seeds the std is a rough spread, not a CI.
- BDD val and test share one split and class mix (cars capped at 3,000); the bias and temperature were fitted on val.
