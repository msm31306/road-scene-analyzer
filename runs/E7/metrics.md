# E7 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Setup

Offset at image row y=710 (bottom row of the top view), camera column 640 (ASSUMPTION: camera on the vehicle centre line). Metres: lane width 3.7 m (ASSUMPTION) / calibrated ego-lane width 1006.6 px at that row = 3.68 mm per px (constant). Lane settings: lane settings = runs/E1b/tuned.yaml. LDW settings: config = val-tuned values. Used: threshold 0.5 m, k {'cnn_hyst': 3, 'cnn_temporal': 2}. Crossing = |GT offset| >= 0.3333 x lane width.

## Ground-truth offsets (frame 20)

| split | n_frames | n_with_gt_offset | gt_extrapolated | median_gt_offset_m | p95_abs_gt_offset_m | max_abs_gt_offset_m | n_crossing | n_gt_warning |
|---|---|---|---|---|---|---|---|---|
| val | 560 | 552 | 371 | -0.222 | 0.684 | 1.428 | 2 | 94 |
| test | 2782 | 2708 | 1604 | -0.176 | 0.820 | 1.708 | 29 | 665 |


## Summary per arm (MAE over images with GT offset and a predicted offset; coverage = fraction with a predicted offset; warning F1 with 95% percentile bootstrap CI; a missing offset = no warning)

| subset | arm | n_gt | coverage | mae_m | median_m | mae_px | p90_m | accuracy | precision | recall | f1 | f1_low | f1_high | n_gt_pos | n_pred_pos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val: all | cnn | 552 | 0.986 | 0.069 | 0.036 | 18.857 | 0.151 | 0.938 | 0.800 | 0.851 | 0.825 | 0.761 | 0.879 | 94 | 100 |
| val: all | cnn_hyst | 552 | 0.986 | 0.069 | 0.036 | 18.857 | 0.151 | 0.966 | 0.887 | 0.915 | 0.901 | 0.852 | 0.942 | 94 | 97 |
| val: all | cnn_temporal | 552 | 0.989 | 0.056 | 0.032 | 15.232 | 0.099 | 0.957 | 0.871 | 0.862 | 0.866 | 0.808 | 0.917 | 94 | 93 |
| test: all | cnn | 2708 | 0.998 | 0.070 | 0.031 | 19.057 | 0.118 | 0.936 | 0.869 | 0.859 | 0.864 | 0.843 | 0.884 | 665 | 657 |
| test: all | cnn_hyst | 2708 | 0.998 | 0.070 | 0.031 | 19.057 | 0.118 | 0.944 | 0.883 | 0.874 | 0.878 | 0.858 | 0.897 | 665 | 658 |
| test: all | cnn_temporal | 2708 | 1.000 | 0.057 | 0.024 | 15.477 | 0.085 | 0.945 | 0.896 | 0.868 | 0.882 | 0.862 | 0.899 | 665 | 644 |
| test: no crossing | cnn | 2679 | 0.998 | 0.065 | 0.030 | 17.773 | 0.116 | 0.937 | 0.866 | 0.860 | 0.863 | 0.842 | 0.883 | 636 | 632 |
| test: no crossing | cnn_hyst | 2679 | 0.998 | 0.065 | 0.030 | 17.773 | 0.116 | 0.946 | 0.880 | 0.879 | 0.880 | 0.860 | 0.898 | 636 | 635 |
| test: no crossing | cnn_temporal | 2679 | 1.000 | 0.050 | 0.024 | 13.715 | 0.082 | 0.948 | 0.896 | 0.877 | 0.886 | 0.867 | 0.904 | 636 | 623 |
| test: GT not extrapolated | cnn | 1132 | 0.996 | 0.047 | 0.027 | 12.831 | 0.099 | 0.986 | 0.211 | 0.800 | 0.333 | 0.087 | 0.564 | 5 | 19 |
| test: GT not extrapolated | cnn_hyst | 1132 | 0.996 | 0.047 | 0.027 | 12.831 | 0.099 | 0.988 | 0.263 | 1.000 | 0.417 | 0.133 | 0.645 | 5 | 19 |
| test: GT not extrapolated | cnn_temporal | 1132 | 1.000 | 0.037 | 0.023 | 9.950 | 0.076 | 0.994 | 0.417 | 1.000 | 0.588 | 0.250 | 0.842 | 5 | 12 |


## Paired differences on test, b - a (95% bootstrap CI; negative error = b better; accuracy / F1 positive = b better)

| subset | pair (b - a) | quantity | mean | low | high | n | method |
|---|---|---|---|---|---|---|---|
| test: all | cnn_temporal - cnn | abs_err_m | -0.013 | -0.020 | -0.007 | 2702 | BCa |
| test: all | cnn_temporal - cnn | abs_err_px | -3.604 | -5.327 | -1.902 | 2702 | BCa |
| test: all | cnn_temporal - cnn | accuracy | 0.008 | -0.001 | 0.018 | 2708 | BCa; McNemar p=0.0769 |
| test: all | cnn_temporal - cnn | f1 | 0.018 | -0.003 | 0.038 | 2708 | percentile (0 undefined resamples) |
| test: all | cnn_hyst - cnn | abs_err_m | 0.000 | 0.000 | 0.000 | 2702 | constant |
| test: all | cnn_hyst - cnn | abs_err_px | 0.000 | 0.000 | 0.000 | 2702 | constant |
| test: all | cnn_hyst - cnn | accuracy | 0.007 | -0.001 | 0.016 | 2708 | BCa; McNemar p=0.0953 |
| test: all | cnn_hyst - cnn | f1 | 0.014 | -0.003 | 0.032 | 2708 | percentile (0 undefined resamples) |
| test: all | cnn_temporal - cnn_hyst | abs_err_m | -0.013 | -0.020 | -0.007 | 2702 | BCa |
| test: all | cnn_temporal - cnn_hyst | abs_err_px | -3.604 | -5.327 | -1.902 | 2702 | BCa |
| test: all | cnn_temporal - cnn_hyst | accuracy | 0.001 | -0.006 | 0.008 | 2708 | BCa; McNemar p=0.828 |
| test: all | cnn_temporal - cnn_hyst | f1 | 0.003 | -0.013 | 0.020 | 2708 | percentile (0 undefined resamples) |
| test: no crossing | cnn_temporal - cnn | abs_err_m | -0.015 | -0.021 | -0.010 | 2673 | BCa |
| test: no crossing | cnn_temporal - cnn | abs_err_px | -4.087 | -5.674 | -2.654 | 2673 | BCa |
| test: no crossing | cnn_temporal - cnn | accuracy | 0.010 | 0.002 | 0.019 | 2679 | BCa; McNemar p=0.0251 |
| test: no crossing | cnn_temporal - cnn | f1 | 0.024 | 0.004 | 0.044 | 2679 | percentile (0 undefined resamples) |
| test: no crossing | cnn_hyst - cnn | abs_err_m | 0.000 | 0.000 | 0.000 | 2673 | constant |
| test: no crossing | cnn_hyst - cnn | abs_err_px | 0.000 | 0.000 | 0.000 | 2673 | constant |
| test: no crossing | cnn_hyst - cnn | accuracy | 0.008 | 0.000 | 0.016 | 2679 | BCa; McNemar p=0.0609 |
| test: no crossing | cnn_hyst - cnn | f1 | 0.017 | -0.001 | 0.035 | 2679 | percentile (0 undefined resamples) |
| test: no crossing | cnn_temporal - cnn_hyst | abs_err_m | -0.015 | -0.021 | -0.010 | 2673 | BCa |
| test: no crossing | cnn_temporal - cnn_hyst | abs_err_px | -4.087 | -5.674 | -2.654 | 2673 | BCa |
| test: no crossing | cnn_temporal - cnn_hyst | accuracy | 0.002 | -0.004 | 0.009 | 2679 | BCa; McNemar p=0.567 |
| test: no crossing | cnn_temporal - cnn_hyst | f1 | 0.007 | -0.008 | 0.023 | 2679 | percentile (0 undefined resamples) |
| test: GT not extrapolated | cnn_temporal - cnn | abs_err_m | -0.011 | -0.015 | -0.007 | 1128 | BCa |
| test: GT not extrapolated | cnn_temporal - cnn | abs_err_px | -2.899 | -4.162 | -1.825 | 1128 | BCa |
| test: GT not extrapolated | cnn_temporal - cnn | accuracy | 0.008 | 0.002 | 0.016 | 1132 | BCa; McNemar p=0.0352 |
| test: GT not extrapolated | cnn_temporal - cnn | f1 | 0.255 | 0.046 | 0.493 | 1132 | percentile (0 undefined resamples) |
| test: GT not extrapolated | cnn_hyst - cnn | abs_err_m | 0.000 | 0.000 | 0.000 | 1128 | constant |
| test: GT not extrapolated | cnn_hyst - cnn | abs_err_px | 0.000 | 0.000 | 0.000 | 1128 | constant |
| test: GT not extrapolated | cnn_hyst - cnn | accuracy | 0.002 | -0.005 | 0.009 | 1132 | BCa; McNemar p=0.815 |
| test: GT not extrapolated | cnn_hyst - cnn | f1 | 0.083 | -0.084 | 0.281 | 1132 | percentile (0 undefined resamples) |
| test: GT not extrapolated | cnn_temporal - cnn_hyst | abs_err_m | -0.011 | -0.015 | -0.007 | 1128 | BCa |
| test: GT not extrapolated | cnn_temporal - cnn_hyst | abs_err_px | -2.899 | -4.162 | -1.825 | 1128 | BCa |
| test: GT not extrapolated | cnn_temporal - cnn_hyst | accuracy | 0.006 | 0.002 | 0.012 | 1132 | BCa; McNemar p=0.0391 |
| test: GT not extrapolated | cnn_temporal - cnn_hyst | f1 | 0.172 | 0.033 | 0.336 | 1132 | percentile (0 undefined resamples) |


## Reproduces runs/E1b frame-20 MAE (cnn, cnn_temporal)

{"mae_cnn": {"n": 2782, "n_mismatch": 0}, "mae_cnn_temporal": {"n": 2782, "n_mismatch": 0}}

## Ten largest |GT offset| on test

| image_id | gt_offset_m | gt_width_px | gt_extrapolated | offset_m_cnn | offset_m_cnn_temporal | warning_cnn_temporal | gt_warning |
|---|---|---|---|---|---|---|---|
| clips/0530/1492628677160276184_0/20.jpg | -1.708 | 980.300 | True | -1.713 | -0.340 | 0 | -1 |
| clips/0531/1492638228146895567/20.jpg | 1.680 | 1044.200 | True | 1.087 | 0.992 | 1 | 1 |
| clips/0601/1495058525644785689/20.jpg | 1.673 | 1022.200 | True | 0.409 | -0.246 | 0 | 1 |
| clips/0530/1492628394930313634_0/20.jpg | -1.651 | 1023.500 | True | -1.735 | -0.378 | 0 | -1 |
| clips/0601/1494453899428331705/20.jpg | 1.650 | 1051.800 | True | 1.635 | 1.691 | 0 | 1 |
| clips/0531/1492638621175073249/20.jpg | 1.577 | 1154.000 | True | 0.703 | -0.472 | 0 | 1 |
| clips/0601/1495492712572976070/20.jpg | 1.556 | 1014.600 | True | 1.616 | 0.618 | 1 | 1 |
| clips/0530/1492626127172745520_0/20.jpg | 1.532 | 1075.800 | True | 1.457 | 1.482 | 1 | 1 |
| clips/0530/1492627471490503361_0/20.jpg | -1.492 | 1003.700 | True | -1.626 | 0.123 | 0 | -1 |
| clips/0530/1492722380083241850_0/20.jpg | -1.469 | 917.500 | True | 0.134 | -0.501 | 0 | -1 |


## Runtime (M3)

| what | n_frames | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| lane evidence + both fits + offsets, per frame (test) | 55640 | 37.878 | 31.215 | 61.368 |

