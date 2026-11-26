# E4 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Synthetic warps per strength and model (succ@t = matched and normalized corner error < t)

| strength | model | n | success_rate | succ@0.01 | succ@0.03 | succ@0.05 | median_err_px | median_err_norm | median_err_px_matched | mean_inliers | mean_time_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mild | affine | 50 | 0.320 | 0.000 | 0.320 | 0.740 | 14.026 | 0.034 | 13.623 | 49.440 | 140.050 |
| mild | homography | 50 | 0.980 | 0.940 | 0.980 | 0.980 | 0.969 | 0.003 | 0.961 | 54.760 | 133.625 |
| strong | affine | 50 | 0.060 | 0.000 | 0.060 | 0.100 | 83.446 | 0.213 | 40.554 | 17.440 | 149.345 |
| strong | homography | 50 | 0.500 | 0.380 | 0.500 | 0.560 | 11.414 | 0.030 | 2.807 | 22.480 | 147.024 |


## Paired homography - affine on synthetic trials (normalized median error diff, success diff; 95% CI)

| strength | n_pairs | n_both_finite | only_a_fail | only_b_fail | both_fail | n_unpaired_total | err_norm_diff_mean | err_norm_diff_low | err_norm_diff_high | success_diff_mean | success_diff_low | success_diff_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 100 | 76 | 3 | 0 | 21 | 0 | -0.037 | -0.054 | -0.031 | 0.550 | 0.450 | 0.650 |
| mild | 50 | 48 | 1 | 0 | 1 | 0 | -0.031 | -0.036 | -0.028 | 0.660 | 0.520 | 0.780 |
| strong | 50 | 28 | 2 | 0 | 20 | 0 | -0.108 | -0.142 | -0.081 | 0.440 | 0.300 | 0.580 |


## Real photos per model

| model | n | success_rate | succ@0.01 | succ@0.03 | succ@0.05 | median_err_px | median_err_norm | median_err_px_matched | mean_inliers |
|---|---|---|---|---|---|---|---|---|---|
| affine | 23 | 0.435 | 0.043 | 0.435 | 0.652 | 18.442 | 0.043 | 17.600 | 25.000 |
| homography | 23 | 0.522 | 0.000 | 0.522 | 0.609 | 14.165 | 0.029 | 12.457 | 28.609 |


## Real photos: false positives

| model | n_false_pos | n_opportunities | fp_rate |
|---|---|---|---|
| affine | 1 | 102 | 0.010 |
| homography | 1 | 102 | 0.010 |

