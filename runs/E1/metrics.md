# E1 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Tuning status

tuned

## Lane summary per arm (px, original image)

| arm | n_with_gt | n_valid | valid_fraction | mae_valid | median_mae_valid | mae_penalized |
|---|---|---|---|---|---|---|
| classical | 2782 | 2660 | 0.956 | 14.113 | 7.233 | 21.489 |
| cnn | 2782 | 2655 | 0.954 | 13.428 | 7.011 | 20.706 |


## Paired difference cnn - classical (95% bootstrap CI; negative MAE = CNN better)

| quantity | mean | low | high | n |
|---|---|---|---|---|
| mae_diff | -0.330 | -0.833 | 0.193 | 2637 |
| valid_diff | -0.002 | -0.006 | 0.003 | 2782 |
| mae_penalized_diff | -0.783 | -1.807 | 0.049 | 2782 |


## Valid/invalid counts

| n_images | n_no_gt | n_with_gt | n_both_valid | n_only_a_valid | n_only_b_valid | n_neither_valid |
|---|---|---|---|---|---|---|
| 2782 | 0 | 2782 | 2637 | 23 | 18 | 104 |


## Per tag

| tag | n | mae_classical | mae_cnn | mae_diff | valid_classical | valid_cnn | n_false_cand | n_false_removed | n_true_cand | n_true_removed | share_false_removed | share_true_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 14.113 | 13.428 | -0.330 | 0.956 | 0.954 | 20434960 | 2321077 | 28834803 | 223260 | 0.114 | 0.008 |
| easy | 1814 | 13.677 | 13.277 | -0.147 | 0.957 | 0.958 | 13092151 | 1153264 | 17972837 | 127620 | 0.088 | 0.007 |
| shadow | 849 | 15.460 | 13.983 | -0.957 | 0.971 | 0.968 | 7034235 | 1071605 | 9879072 | 69143 | 0.152 | 0.007 |
| night | 106 | 5.599 | 5.336 | 0.094 | 0.849 | 0.821 | 247754 | 89061 | 933955 | 22524 | 0.359 | 0.024 |
| faded | 13 | 55.501 | 77.203 | 19.589 | 0.769 | 0.615 | 60820 | 7147 | 48939 | 3973 | 0.118 | 0.081 |


## Runtime classical (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.317 | 3.272 | 3.439 |
| topview | 2782 | 0.647 | 0.635 | 0.685 |
| fit | 2782 | 15.135 | 12.479 | 24.910 |
| to_image | 2782 | 0.047 | 0.047 | 0.053 |
| total | 2782 | 19.175 | 16.501 | 28.980 |


## Runtime cnn (ms)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.255 | 3.224 | 3.329 |
| topview | 2782 | 0.647 | 0.640 | 0.669 |
| patch_filter | 2782 | 27.853 | 20.184 | 58.939 |
| fit | 2782 | 14.782 | 12.186 | 24.609 |
| to_image | 2782 | 0.052 | 0.050 | 0.061 |
| total | 2782 | 46.609 | 38.087 | 83.988 |

