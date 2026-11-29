# E1c metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Tuning status

tuned

## Reproduces runs/E1 (classical, cnn per-image MAE / valid)

{"classical": {"n": 2782, "n_valid_mismatch": 0, "n_mae_mismatch": 0}, "cnn": {"n": 2782, "n_valid_mismatch": 0, "n_mae_mismatch": 0}}

## Lane summary per arm (px, original image, frame 20)

| arm | n_with_gt | n_valid | valid_fraction | mae_valid | median_mae_valid | mae_penalized |
|---|---|---|---|---|---|---|
| classical | 2782 | 2660 | 0.956 | 14.113 | 7.233 | 21.489 |
| cnn | 2782 | 2655 | 0.954 | 13.428 | 7.011 | 20.706 |
| cnn_temporal_lc | 2782 | 2782 | 1.000 | 13.858 | 6.589 | 13.858 |


## Paired differences b - a (95% bootstrap CI; negative MAE = b better)

| pair (b - a) | quantity | mean | low | high | n | method |
|---|---|---|---|---|---|---|
| classical - cnn | mae_diff | 0.330 | -0.193 | 0.833 | 2637 | BCa |
| classical - cnn | valid_diff | 0.002 | -0.003 | 0.006 | 2782 | BCa |
| classical - cnn | mae_penalized_diff | 0.783 | -0.049 | 1.807 | 2782 | BCa |
| cnn_temporal_lc - cnn | mae_diff | -1.341 | -2.518 | 0.167 | 2655 | BCa |
| cnn_temporal_lc - cnn | valid_diff | 0.046 | 0.038 | 0.054 | 2782 | BCa |
| cnn_temporal_lc - cnn | mae_penalized_diff | -6.848 | -8.741 | -4.851 | 2782 | BCa |
| cnn_temporal_lc - classical | mae_diff | -2.257 | -3.526 | -0.782 | 2660 | BCa |
| cnn_temporal_lc - classical | valid_diff | 0.044 | 0.037 | 0.052 | 2782 | BCa |
| cnn_temporal_lc - classical | mae_penalized_diff | -7.631 | -9.626 | -5.624 | 2782 | BCa |


## Valid/invalid counts (a = first arm of the pair)

| pair (b - a) | n_images | n_no_gt | n_with_gt | n_both_valid | n_only_a_valid | n_only_b_valid | n_neither_valid |
|---|---|---|---|---|---|---|---|
| classical - cnn | 2782 | 0 | 2782 | 2637 | 18 | 23 | 104 |
| cnn_temporal_lc - cnn | 2782 | 0 | 2782 | 2655 | 0 | 127 | 0 |
| cnn_temporal_lc - classical | 2782 | 0 | 2782 | 2660 | 0 | 122 | 0 |


## Per tag: MAE (valid images of each arm), paired MAE diffs vs cnn, valid fraction

| tag | n | mae_classical | mae_cnn | mae_cnn_temporal_lc | mae_diff_classical_vs_cnn | mae_diff_cnn_temporal_lc_vs_cnn | valid_classical | valid_cnn | valid_cnn_temporal_lc |
|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 14.113 | 13.428 | 13.858 | 0.330 | -1.341 | 0.956 | 0.954 | 1.000 |
| easy | 1814 | 13.677 | 13.277 | 15.056 | 0.147 | -0.694 | 0.957 | 0.958 | 1.000 |
| shadow | 849 | 15.460 | 13.983 | 11.418 | 0.957 | -2.914 | 0.971 | 0.968 | 1.000 |
| night | 106 | 5.599 | 5.336 | 7.726 | -0.094 | -0.010 | 0.849 | 0.821 | 1.000 |
| faded | 13 | 55.501 | 77.203 | 56.120 | -19.589 | 5.252 | 0.769 | 0.615 | 1.000 |


## Wrong-boundary images of the cnn arm (valid, MAE > 100 px); fixed = MAE <= 30 px

| arm | n_wrong_in_ref | fixed | improved | still_wrong | invalid |
|---|---|---|---|---|---|
| classical | 57 | 3 | 3 | 48 | 3 |
| cnn | 57 | 0 | 0 | 57 | 0 |
| cnn_temporal_lc | 57 | 28 | 6 | 23 | 0 |


## Temporal tracker events

| arm | clips | clips_with_reacquire | mean_rejected_per_clip | mean_missing_per_clip | clips_with_drop |
|---|---|---|---|---|---|
| cnn_temporal_lc | 2782 | 0 | 2.126 | 0.518 | 280 |


## Runtime per clip (temporal arms process 20 frames)

| arm | n_clips | frames_per_clip | mean_ms_per_clip | median_ms_per_clip | mean_ms_per_frame |
|---|---|---|---|---|---|
| cnn_temporal_lc | 2782 | 20 | 711.414 | 604.333 | 35.571 |


## Runtime classical (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.308 | 3.264 | 3.336 |
| topview | 2782 | 0.657 | 0.645 | 0.663 |
| fit | 2782 | 15.088 | 12.440 | 24.924 |
| to_image | 2782 | 0.057 | 0.057 | 0.061 |
| total | 2782 | 19.109 | 16.446 | 28.978 |


## Runtime cnn (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.308 | 3.264 | 3.336 |
| topview | 2782 | 0.657 | 0.645 | 0.663 |
| patch_filter | 2782 | 16.496 | 13.913 | 27.569 |
| fit | 2782 | 14.518 | 11.958 | 24.298 |
| to_image | 2782 | 0.042 | 0.040 | 0.043 |
| total | 2782 | 35.020 | 29.741 | 56.524 |


## Runtime cnn_temporal_lc (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 55640 | 3.292 | 3.264 | 3.338 |
| topview | 55640 | 0.654 | 0.645 | 0.665 |
| patch_filter | 55640 | 16.671 | 13.927 | 28.079 |
| fit | 55640 | 14.949 | 12.119 | 24.870 |
| to_image | 2782 | 0.102 | 0.101 | 0.106 |
| total | 55640 | 35.571 | 29.928 | 57.182 |

