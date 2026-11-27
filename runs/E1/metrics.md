# E1 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Tuning status

tuned

## Lane summary per arm (px, original image)

| arm | n_with_gt | n_valid | valid_fraction | mae_valid | median_mae_valid | mae_penalized |
|---|---|---|---|---|---|---|
| classical | 2782 | 2660 | 0.956 | 14.113 | 7.233 | 21.489 |
| cnn | 2782 | 2655 | 0.954 | 13.428 | 7.011 | 20.706 |
| cnn_soft | 2782 | 2649 | 0.952 | 13.690 | 7.157 | 21.404 |


## Paired differences b - a (95% bootstrap CI; negative MAE = b better)

| pair (b - a) | quantity | mean | low | high | n |
|---|---|---|---|---|---|
| cnn - classical | mae_diff | -0.330 | -0.833 | 0.193 | 2637 |
| cnn - classical | valid_diff | -0.002 | -0.006 | 0.003 | 2782 |
| cnn - classical | mae_penalized_diff | -0.783 | -1.807 | 0.049 | 2782 |
| cnn_soft - classical | mae_diff | -0.024 | -0.502 | 0.510 | 2639 |
| cnn_soft - classical | valid_diff | -0.004 | -0.008 | 0.000 | 2782 |
| cnn_soft - classical | mae_penalized_diff | -0.085 | -0.877 | 0.612 | 2782 |
| cnn_soft - cnn | mae_diff | 0.426 | -0.054 | 0.923 | 2637 |
| cnn_soft - cnn | valid_diff | -0.002 | -0.006 | 0.001 | 2782 |
| cnn_soft - cnn | mae_penalized_diff | 0.698 | -0.003 | 1.434 | 2782 |


## Valid/invalid counts (a = first arm of the pair)

| pair (b - a) | n_images | n_no_gt | n_with_gt | n_both_valid | n_only_a_valid | n_only_b_valid | n_neither_valid |
|---|---|---|---|---|---|---|---|
| cnn - classical | 2782 | 0 | 2782 | 2637 | 23 | 18 | 104 |
| cnn_soft - classical | 2782 | 0 | 2782 | 2639 | 21 | 10 | 112 |
| cnn_soft - cnn | 2782 | 0 | 2782 | 2637 | 18 | 12 | 115 |


## Per tag: MAE (valid images of each arm), paired MAE diffs, valid fraction

| tag | n | mae_classical | mae_cnn | mae_cnn_soft | mae_diff_cnn_vs_classical | mae_diff_cnn_soft_vs_classical | mae_diff_cnn_soft_vs_cnn | valid_classical | valid_cnn | valid_cnn_soft |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 14.113 | 13.428 | 13.690 | -0.330 | -0.024 | 0.426 | 0.956 | 0.954 | 0.952 |
| easy | 1814 | 13.677 | 13.277 | 13.555 | -0.147 | 0.028 | 0.321 | 0.957 | 0.958 | 0.956 |
| shadow | 849 | 15.460 | 13.983 | 14.273 | -0.957 | -0.287 | 0.747 | 0.971 | 0.968 | 0.963 |
| night | 106 | 5.599 | 5.336 | 5.620 | 0.094 | -0.001 | -0.084 | 0.849 | 0.821 | 0.840 |
| faded | 13 | 55.501 | 77.203 | 72.989 | 19.589 | 15.376 | -4.214 | 0.769 | 0.615 | 0.615 |


## Per tag: candidate attribution (pooled; soft arm = weighted mass 1 - w removed)

| tag | n | share_false_removed_cnn | share_true_removed_cnn | share_false_removed_cnn_soft | share_true_removed_cnn_soft |
|---|---|---|---|---|---|
| overall | 2782 | 0.114 | 0.008 | 0.073 | 0.004 |
| easy | 1814 | 0.088 | 0.007 | 0.053 | 0.004 |
| shadow | 849 | 0.152 | 0.007 | 0.101 | 0.003 |
| night | 106 | 0.359 | 0.024 | 0.312 | 0.012 |
| faded | 13 | 0.118 | 0.081 | 0.088 | 0.035 |


## Runtime classical (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 6.576 | 6.489 | 7.679 |
| topview | 2782 | 1.063 | 1.018 | 1.168 |
| fit | 2782 | 30.774 | 26.571 | 48.596 |
| to_image | 2782 | 0.106 | 0.105 | 0.131 |
| total | 2782 | 38.578 | 34.471 | 56.102 |


## Runtime cnn (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 6.758 | 6.628 | 7.740 |
| topview | 2782 | 1.080 | 1.026 | 1.185 |
| patch_filter | 2782 | 48.772 | 32.558 | 108.692 |
| fit | 2782 | 27.829 | 23.963 | 43.694 |
| to_image | 2782 | 0.105 | 0.102 | 0.131 |
| total | 2782 | 84.596 | 67.665 | 151.255 |


## Runtime cnn_soft (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 6.491 | 6.436 | 7.578 |
| topview | 2782 | 1.042 | 1.017 | 1.160 |
| patch_filter | 2782 | 36.367 | 31.021 | 64.076 |
| fit | 2782 | 34.926 | 29.826 | 55.419 |
| to_image | 2782 | 0.102 | 0.100 | 0.125 |
| total | 2782 | 78.988 | 68.608 | 125.361 |

