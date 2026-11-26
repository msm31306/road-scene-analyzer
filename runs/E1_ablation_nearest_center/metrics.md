# E1 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Tuning status

tuned

## Lane summary per arm (px, original image)

| arm | n_with_gt | n_valid | valid_fraction | mae_valid | median_mae_valid | mae_penalized |
|---|---|---|---|---|---|---|
| classical | 2782 | 2706 | 0.973 | 86.226 | 18.321 | 88.766 |
| cnn | 2782 | 2696 | 0.969 | 76.998 | 11.529 | 79.652 |


## Paired difference cnn - classical (95% bootstrap CI; negative MAE = CNN better)

| quantity | mean | low | high | n |
|---|---|---|---|---|
| mae_diff | -9.192 | -11.155 | -7.276 | 2690 |
| valid_diff | -0.004 | -0.007 | -0.001 | 2782 |
| mae_penalized_diff | -9.114 | -11.195 | -7.185 | 2782 |


## Valid/invalid counts

| n_images | n_no_gt | n_with_gt | n_both_valid | n_only_a_valid | n_only_b_valid | n_neither_valid |
|---|---|---|---|---|---|---|
| 2782 | 0 | 2782 | 2690 | 16 | 6 | 70 |


## Per tag

| tag | n | mae_classical | mae_cnn | mae_diff | valid_classical | valid_cnn | n_false_cand | n_false_removed | n_true_cand | n_true_removed | share_false_removed | share_true_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 86.226 | 76.998 | -9.192 | 0.973 | 0.969 | 20434960 | 2321077 | 28834803 | 223260 | 0.114 | 0.008 |
| easy | 1814 | 80.823 | 73.080 | -7.683 | 0.978 | 0.973 | 13092151 | 1153264 | 17972837 | 127620 | 0.088 | 0.007 |
| shadow | 849 | 105.944 | 92.006 | -13.631 | 0.979 | 0.981 | 7034235 | 1071605 | 9879072 | 69143 | 0.152 | 0.007 |
| night | 106 | 7.542 | 7.685 | 0.085 | 0.849 | 0.830 | 247754 | 89061 | 933955 | 22524 | 0.359 | 0.024 |
| faded | 13 | 111.804 | 128.376 | 11.207 | 0.846 | 0.769 | 60820 | 7147 | 48939 | 3973 | 0.118 | 0.081 |


## Runtime classical (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.450 | 3.404 | 3.656 |
| topview | 2782 | 0.658 | 0.640 | 0.718 |
| fit | 2782 | 14.868 | 11.568 | 27.282 |
| to_image | 2782 | 0.054 | 0.053 | 0.061 |
| total | 2782 | 19.062 | 15.796 | 31.413 |


## Runtime cnn (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.416 | 3.377 | 3.571 |
| topview | 2782 | 0.665 | 0.646 | 0.724 |
| patch_filter | 2782 | 29.778 | 21.418 | 64.535 |
| fit | 2782 | 14.419 | 10.752 | 26.575 |
| to_image | 2782 | 0.057 | 0.056 | 0.064 |
| total | 2782 | 48.361 | 38.523 | 91.971 |

