# E1_preproc metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Preprocessing on validation (top view, pooled pixel counts)

| setting | precision | recall | recall_marking | n_with_gt | valid_fraction | mae_valid | mae_penalized |
|---|---|---|---|---|---|---|---|
| gray+gaussian | 0.598 | 0.412 | 0.957 | 560 | 0.920 | 15.910 | 30.452 |
| gray+bilateral | 0.757 | 0.335 | 0.903 | 560 | 0.846 | 11.063 | 38.172 |
| hsv+gaussian | 0.578 | 0.422 | 0.963 | 560 | 0.914 | 16.126 | 31.368 |
| hsv+bilateral | 0.737 | 0.347 | 0.914 | 560 | 0.850 | 11.806 | 38.546 |

