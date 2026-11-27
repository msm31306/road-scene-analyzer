# E1b metrics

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
| cnn_quad | 2782 | 2646 | 0.951 | 13.670 | 7.285 | 21.371 |
| cnn_temporal | 2782 | 2741 | 0.985 | 12.505 | 6.490 | 14.519 |
| cnn_quad_temporal | 2782 | 2741 | 0.985 | 12.599 | 6.494 | 14.836 |
| classical_temporal | 2782 | 2739 | 0.985 | 12.215 | 6.477 | 14.635 |


## Paired differences b - a (95% bootstrap CI; negative MAE = b better)

| pair (b - a) | quantity | mean | low | high | n | method |
|---|---|---|---|---|---|---|
| classical - cnn | mae_diff | 0.330 | -0.193 | 0.833 | 2637 | BCa |
| classical - cnn | valid_diff | 0.002 | -0.003 | 0.006 | 2782 | BCa |
| classical - cnn | mae_penalized_diff | 0.783 | -0.049 | 1.807 | 2782 | BCa |
| cnn_quad - cnn | mae_diff | 0.566 | 0.360 | 0.788 | 2641 | BCa |
| cnn_quad - cnn | valid_diff | -0.003 | -0.007 | -0.000 | 2782 | BCa |
| cnn_quad - cnn | mae_penalized_diff | 0.664 | 0.258 | 1.114 | 2782 | BCa |
| cnn_temporal - cnn | mae_diff | -1.548 | -2.395 | -0.656 | 2645 | BCa |
| cnn_temporal - cnn | valid_diff | 0.031 | 0.024 | 0.038 | 2782 | BCa |
| cnn_temporal - cnn | mae_penalized_diff | -6.187 | -7.633 | -4.821 | 2782 | BCa |
| cnn_quad_temporal - cnn | mae_diff | -1.657 | -2.636 | -0.752 | 2645 | BCa |
| cnn_quad_temporal - cnn | valid_diff | 0.031 | 0.024 | 0.038 | 2782 | BCa |
| cnn_quad_temporal - cnn | mae_penalized_diff | -5.870 | -7.417 | -4.447 | 2782 | BCa |
| classical_temporal - cnn | mae_diff | -1.709 | -2.729 | -0.823 | 2645 | BCa |
| classical_temporal - cnn | valid_diff | 0.030 | 0.023 | 0.038 | 2782 | BCa |
| classical_temporal - cnn | mae_penalized_diff | -6.072 | -7.618 | -4.642 | 2782 | BCa |
| cnn_quad - classical | mae_diff | 0.072 | -0.415 | 0.586 | 2626 | BCa |
| cnn_quad - classical | valid_diff | -0.005 | -0.010 | 0.000 | 2782 | BCa |
| cnn_quad - classical | mae_penalized_diff | -0.118 | -1.176 | 0.809 | 2782 | BCa |
| cnn_temporal - classical | mae_diff | -2.254 | -3.191 | -1.343 | 2647 | BCa |
| cnn_temporal - classical | valid_diff | 0.029 | 0.022 | 0.037 | 2782 | BCa |
| cnn_temporal - classical | mae_penalized_diff | -6.969 | -8.576 | -5.511 | 2782 | BCa |
| cnn_quad_temporal - classical | mae_diff | -2.365 | -3.479 | -1.398 | 2649 | BCa |
| cnn_quad_temporal - classical | valid_diff | 0.029 | 0.022 | 0.037 | 2782 | BCa |
| cnn_quad_temporal - classical | mae_penalized_diff | -6.653 | -8.361 | -5.145 | 2782 | BCa |
| classical_temporal - classical | mae_diff | -2.375 | -3.500 | -1.405 | 2651 | BCa |
| classical_temporal - classical | valid_diff | 0.028 | 0.022 | 0.036 | 2782 | BCa |
| classical_temporal - classical | mae_penalized_diff | -6.854 | -8.584 | -5.415 | 2782 | BCa |
| cnn_temporal - classical_temporal | mae_diff | -0.165 | -0.777 | 0.703 | 2730 | BCa |
| cnn_temporal - classical_temporal | valid_diff | 0.001 | -0.002 | 0.004 | 2782 | BCa |
| cnn_temporal - classical_temporal | mae_penalized_diff | -0.115 | -0.851 | 0.795 | 2782 | BCa |


## Valid/invalid counts (a = first arm of the pair)

| pair (b - a) | n_images | n_no_gt | n_with_gt | n_both_valid | n_only_a_valid | n_only_b_valid | n_neither_valid |
|---|---|---|---|---|---|---|---|
| classical - cnn | 2782 | 0 | 2782 | 2637 | 18 | 23 | 104 |
| cnn_quad - cnn | 2782 | 0 | 2782 | 2641 | 14 | 5 | 122 |
| cnn_temporal - cnn | 2782 | 0 | 2782 | 2645 | 10 | 96 | 31 |
| cnn_quad_temporal - cnn | 2782 | 0 | 2782 | 2645 | 10 | 96 | 31 |
| classical_temporal - cnn | 2782 | 0 | 2782 | 2645 | 10 | 94 | 33 |
| cnn_quad - classical | 2782 | 0 | 2782 | 2626 | 34 | 20 | 102 |
| cnn_temporal - classical | 2782 | 0 | 2782 | 2647 | 13 | 94 | 28 |
| cnn_quad_temporal - classical | 2782 | 0 | 2782 | 2649 | 11 | 92 | 30 |
| classical_temporal - classical | 2782 | 0 | 2782 | 2651 | 9 | 88 | 34 |
| cnn_temporal - classical_temporal | 2782 | 0 | 2782 | 2730 | 9 | 11 | 32 |


## Per tag: MAE (valid images of each arm), paired MAE diffs vs cnn, valid fraction

| tag | n | mae_classical | mae_cnn | mae_cnn_quad | mae_cnn_temporal | mae_cnn_quad_temporal | mae_classical_temporal | mae_diff_classical_vs_cnn | mae_diff_cnn_quad_vs_cnn | mae_diff_cnn_temporal_vs_cnn | mae_diff_cnn_quad_temporal_vs_cnn | mae_diff_classical_temporal_vs_cnn | valid_classical | valid_cnn | valid_cnn_quad | valid_cnn_temporal | valid_cnn_quad_temporal | valid_classical_temporal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2782 | 14.113 | 13.428 | 13.670 | 12.505 | 12.599 | 12.215 | 0.330 | 0.566 | -1.548 | -1.657 | -1.709 | 0.956 | 0.954 | 0.951 | 0.985 | 0.985 | 0.985 |
| easy | 1814 | 13.677 | 13.277 | 13.824 | 12.651 | 12.660 | 11.972 | 0.147 | 0.659 | -1.467 | -1.783 | -2.138 | 0.957 | 0.958 | 0.955 | 0.988 | 0.989 | 0.988 |
| shadow | 849 | 15.460 | 13.983 | 13.893 | 12.652 | 12.925 | 13.183 | 0.957 | 0.454 | -1.544 | -1.233 | -0.852 | 0.971 | 0.968 | 0.966 | 0.994 | 0.991 | 0.991 |
| night | 106 | 5.599 | 5.336 | 5.046 | 5.800 | 6.121 | 6.083 | -0.094 | -0.291 | -0.307 | -0.110 | -0.303 | 0.849 | 0.821 | 0.821 | 0.906 | 0.915 | 0.906 |
| faded | 13 | 55.501 | 77.203 | 56.645 | 40.988 | 39.732 | 35.757 | -19.589 | 1.306 | -37.623 | -39.122 | -15.054 | 0.769 | 0.615 | 0.538 | 0.692 | 0.692 | 0.692 |


## Wrong-boundary images of the cnn arm (valid, MAE > 100 px); fixed = MAE <= 30 px

| arm | n_wrong_in_ref | fixed | improved | still_wrong | invalid |
|---|---|---|---|---|---|
| classical | 57 | 3 | 3 | 48 | 3 |
| cnn | 57 | 0 | 0 | 57 | 0 |
| cnn_quad | 57 | 0 | 2 | 49 | 6 |
| cnn_temporal | 57 | 21 | 5 | 30 | 1 |
| cnn_quad_temporal | 57 | 21 | 6 | 28 | 2 |
| classical_temporal | 57 | 22 | 6 | 27 | 2 |


## Temporal tracker events

| arm | clips | clips_with_reacquire | mean_rejected_per_clip | mean_missing_per_clip | clips_with_drop |
|---|---|---|---|---|---|
| cnn_temporal | 2782 | 0 | 2.112 | 0.627 | 293 |
| cnn_quad_temporal | 2782 | 0 | 2.703 | 0.698 | 336 |
| classical_temporal | 2782 | 0 | 2.287 | 0.577 | 309 |


## Runtime per clip (temporal arms process 20 frames)

| arm | n_clips | frames_per_clip | mean_ms_per_clip | median_ms_per_clip | mean_ms_per_frame |
|---|---|---|---|---|---|
| cnn_temporal | 2782 | 20 | 833.023 | 736.177 | 41.651 |
| cnn_quad_temporal | 2782 | 20 | 1092.243 | 906.337 | 54.612 |
| classical_temporal | 2782 | 20 | 390.266 | 333.888 | 19.513 |


## Runtime classical (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.460 | 3.409 | 3.693 |
| topview | 2782 | 0.683 | 0.646 | 0.748 |
| fit | 2782 | 15.556 | 12.799 | 25.861 |
| to_image | 2782 | 0.063 | 0.061 | 0.072 |
| total | 2782 | 19.762 | 17.007 | 30.066 |


## Runtime cnn (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.460 | 3.409 | 3.693 |
| topview | 2782 | 0.683 | 0.646 | 0.748 |
| patch_filter | 2782 | 22.229 | 20.331 | 35.223 |
| fit | 2782 | 14.880 | 12.271 | 24.824 |
| to_image | 2782 | 0.046 | 0.042 | 0.063 |
| total | 2782 | 41.298 | 36.837 | 64.039 |


## Runtime cnn_quad (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 2782 | 3.460 | 3.409 | 3.693 |
| topview | 2782 | 0.683 | 0.646 | 0.748 |
| patch_filter | 2782 | 22.229 | 20.331 | 35.223 |
| fit | 2782 | 27.915 | 20.930 | 53.613 |
| to_image | 2782 | 0.053 | 0.048 | 0.074 |
| total | 2782 | 54.341 | 45.430 | 92.668 |


## Runtime cnn_temporal (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 55640 | 3.460 | 3.410 | 3.671 |
| topview | 55640 | 0.682 | 0.645 | 0.755 |
| patch_filter | 55640 | 22.152 | 19.956 | 35.187 |
| fit | 55640 | 15.353 | 12.492 | 25.613 |
| to_image | 2782 | 0.103 | 0.101 | 0.108 |
| total | 55640 | 41.651 | 36.578 | 65.269 |


## Runtime cnn_quad_temporal (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 55640 | 3.460 | 3.410 | 3.671 |
| topview | 55640 | 0.682 | 0.645 | 0.755 |
| patch_filter | 55640 | 22.152 | 19.956 | 35.187 |
| fit | 55640 | 28.315 | 20.908 | 53.371 |
| to_image | 2782 | 0.080 | 0.078 | 0.084 |
| total | 55640 | 54.612 | 45.096 | 92.860 |


## Runtime classical_temporal (ms per processed frame)

| stage | n | mean_ms | median_ms | p90_ms |
|---|---|---|---|---|
| candidates | 55640 | 3.460 | 3.410 | 3.671 |
| topview | 55640 | 0.682 | 0.645 | 0.755 |
| fit | 55640 | 15.368 | 12.433 | 25.842 |
| to_image | 2782 | 0.066 | 0.065 | 0.070 |
| total | 55640 | 19.513 | 16.588 | 30.015 |

