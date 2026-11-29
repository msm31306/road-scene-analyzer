# E12 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Tuning status

tuned

## Lane summary per arm (px, original image)

| arm | n_with_gt | n_valid | valid_fraction | mae_valid | median_mae_valid | mae_penalized |
|---|---|---|---|---|---|---|
| classical | 2782 | 2660 | 0.956 | 14.113 | 7.233 | 21.489 |
| cnn | 2782 | 2655 | 0.954 | 13.428 | 7.011 | 20.706 |
| classical_hough | 2782 | 2635 | 0.947 | 12.065 | 6.731 | 21.142 |
| cnn_hough | 2782 | 2612 | 0.939 | 10.742 | 6.667 | 20.732 |


## Paired differences b - a (95% bootstrap CI; negative MAE = b better)

| pair (b - a) | quantity | mean | low | high | n |
|---|---|---|---|---|---|
| cnn - classical | mae_diff | -0.330 | -0.833 | 0.193 | 2637 |
| cnn - classical | valid_diff | -0.002 | -0.006 | 0.003 | 2782 |
| cnn - classical | mae_penalized_diff | -0.783 | -1.807 | 0.049 | 2782 |
| classical_hough - classical | mae_diff | -0.589 | -0.806 | -0.393 | 2622 |
| classical_hough - classical | valid_diff | -0.009 | -0.014 | -0.004 | 2782 |
| classical_hough - classical | mae_penalized_diff | -0.347 | -1.082 | 0.336 | 2782 |
| cnn_hough - classical | mae_diff | -0.748 | -1.201 | -0.372 | 2595 |
| cnn_hough - classical | valid_diff | -0.017 | -0.024 | -0.011 | 2782 |
| cnn_hough - classical | mae_penalized_diff | -0.757 | -1.836 | 0.104 | 2782 |
| cnn_hough - cnn | mae_diff | -0.339 | -0.576 | -0.134 | 2605 |
| cnn_hough - cnn | valid_diff | -0.015 | -0.021 | -0.011 | 2782 |
| cnn_hough - cnn | mae_penalized_diff | 0.025 | -0.616 | 0.666 | 2782 |


## Valid/invalid counts (a = first arm of the pair)

| pair (b - a) | n_images | n_no_gt | n_with_gt | n_both_valid | n_only_a_valid | n_only_b_valid | n_neither_valid |
|---|---|---|---|---|---|---|---|
| cnn - classical | 2782 | 0 | 2782 | 2637 | 23 | 18 | 104 |
| classical_hough - classical | 2782 | 0 | 2782 | 2622 | 38 | 13 | 109 |
| cnn_hough - classical | 2782 | 0 | 2782 | 2595 | 65 | 17 | 105 |
| cnn_hough - cnn | 2782 | 0 | 2782 | 2605 | 50 | 7 | 120 |


## Per tag: MAE (valid images of each arm), paired MAE diffs, valid fraction

| tag | n | mae_classical | mae_cnn | mae_classical_hough | mae_cnn_hough | mae_diff_cnn_vs_classical | mae_diff_classical_hough_vs_classical | mae_diff_cnn_hough_vs_classical | mae_diff_cnn_hough_vs_cnn | valid_classical | valid_cnn | valid_classical_hough | valid_cnn_hough |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 14.113 | 13.428 | 12.065 | 10.742 | -0.330 | -0.589 | -0.748 | -0.339 | 0.956 | 0.954 | 0.947 | 0.939 |
| easy | 1814 | 13.677 | 13.277 | 11.682 | 10.923 | -0.147 | -0.608 | -0.587 | -0.438 | 0.957 | 0.958 | 0.950 | 0.945 |
| shadow | 849 | 15.460 | 13.983 | 13.410 | 10.727 | -0.957 | -0.653 | -1.286 | -0.105 | 0.971 | 0.968 | 0.962 | 0.947 |
| night | 106 | 5.599 | 5.336 | 5.415 | 5.349 | 0.094 | 0.172 | -0.256 | -0.156 | 0.849 | 0.821 | 0.840 | 0.830 |
| faded | 13 | 55.501 | 77.203 | 37.547 | 45.756 | 19.589 | 1.954 | 21.614 | -7.077 | 0.769 | 0.615 | 0.462 | 0.385 |


## Per tag: candidate attribution (pooled; soft arm = weighted mass 1 - w removed)

| tag | n | share_false_removed_cnn | share_true_removed_cnn | share_false_removed_cnn_hough | share_true_removed_cnn_hough |
|---|---|---|---|---|---|
| overall | 2782 | 0.114 | 0.008 | 0.114 | 0.008 |
| easy | 1814 | 0.088 | 0.007 | 0.088 | 0.007 |
| shadow | 849 | 0.152 | 0.007 | 0.152 | 0.007 |
| night | 106 | 0.359 | 0.024 | 0.359 | 0.024 |
| faded | 13 | 0.118 | 0.081 | 0.118 | 0.081 |


## Runtime classical (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.539 | 3.451 | 3.799 |
| topview | 2782 | 0.682 | 0.649 | 0.739 |
| fit | 2782 | 15.754 | 12.953 | 26.228 |
| to_image | 2782 | 0.054 | 0.052 | 0.063 |
| total | 2782 | 20.060 | 17.282 | 30.526 |


## Runtime cnn (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.509 | 3.410 | 3.780 |
| topview | 2782 | 0.696 | 0.654 | 0.748 |
| patch_filter | 2782 | 28.976 | 20.478 | 62.235 |
| fit | 2782 | 15.359 | 12.677 | 25.406 |
| to_image | 2782 | 0.057 | 0.056 | 0.067 |
| total | 2782 | 48.625 | 38.698 | 88.277 |


## Runtime classical_hough (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.511 | 3.434 | 3.757 |
| topview | 2782 | 0.684 | 0.655 | 0.749 |
| fit | 2782 | 7.379 | 6.935 | 11.118 |
| to_image | 2782 | 0.050 | 0.049 | 0.058 |
| total | 2782 | 11.658 | 11.196 | 15.412 |


## Runtime cnn_hough (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.472 | 3.396 | 3.744 |
| topview | 2782 | 0.678 | 0.652 | 0.735 |
| patch_filter | 2782 | 18.656 | 16.410 | 30.605 |
| fit | 2782 | 7.242 | 6.791 | 10.794 |
| to_image | 2782 | 0.050 | 0.049 | 0.059 |
| total | 2782 | 30.120 | 27.384 | 45.264 |


## RANSAC arms vs runs/E1/per_image.csv (0 mismatches = E1 reproduced)

| arm | n | n_mae_mismatch | n_valid_mismatch |
|---|---|---|---|
| classical | 2782 | 0 | 0 |
| cnn | 2782 | 0 | 0 |


## Per challenge level (runs/challenges/lane_levels.csv): MAE valid, paired diffs, valid fraction

| tag | n | mae_classical | mae_cnn | mae_classical_hough | mae_cnn_hough | mae_diff_classical_hough_vs_classical | mae_diff_cnn_hough_vs_classical | mae_diff_cnn_hough_vs_cnn | valid_classical | valid_cnn | valid_classical_hough | valid_cnn_hough |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 14.113 | 13.428 | 12.065 | 10.742 | -0.589 | -0.748 | -0.339 | 0.956 | 0.954 | 0.947 | 0.939 |
| easy | 1387 | 9.879 | 9.723 | 9.135 | 9.120 | -0.633 | -0.592 | -0.457 | 0.981 | 0.986 | 0.984 | 0.984 |
| difficult | 178 | 28.954 | 27.147 | 19.994 | 12.288 | 0.320 | 0.538 | -0.479 | 0.809 | 0.798 | 0.764 | 0.747 |
| moderate | 1217 | 17.253 | 16.148 | 14.641 | 12.544 | -0.645 | -1.089 | -0.177 | 0.949 | 0.942 | 0.932 | 0.915 |

