# E2 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Mean +- std over seeds (BDD100K test crops)

| arm | accuracy | macro_f1 | f1_background | f1_car | f1_bus | f1_motorcycle |
|---|---|---|---|---|---|---|
| dense | 0.620 +- 0.014 (n=3) | 0.506 +- 0.009 (n=3) | 0.740 +- 0.011 (n=3) | 0.683 +- 0.014 (n=3) | 0.470 +- 0.019 (n=3) | 0.131 +- 0.005 (n=3) |
| cnn | 0.880 +- 0.003 (n=3) | 0.765 +- 0.003 (n=3) | 0.945 +- 0.002 (n=3) | 0.871 +- 0.006 (n=3) | 0.759 +- 0.009 (n=3) | 0.484 +- 0.013 (n=3) |


## Domain transfer: TuSimple boxes (PSEUDO-LABELS from a COCO detector, spot-checked; see annotations/tusimple_boxes_README.md)

| arm | bdd_macro_f1 | tusimple_accuracy | tusimple_macro_f1_present_classes | tusimple_f1_background | tusimple_f1_car | n_boxes |
|---|---|---|---|---|---|---|
| dense | 0.506 +- 0.009 (n=3) | 0.745 +- 0.013 (n=3) | 0.856 +- 0.003 (n=3) | 0.873 +- 0.008 (n=3) | 0.838 +- 0.012 (n=3) | 282 |
| cnn | 0.765 +- 0.003 (n=3) | 0.926 +- 0.015 (n=3) | 0.957 +- 0.006 (n=3) | 0.955 +- 0.006 (n=3) | 0.959 +- 0.008 (n=3) | 282 |


## Per seed (learning curves in each run folder)

| arm | seed | accuracy | macro_f1 | f1_background | f1_car | f1_bus | f1_motorcycle | tusimple_accuracy | tusimple_macro_f1 | tusimple_f1_background | tusimple_f1_car | curves |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.628 | 0.503 | 0.749 | 0.673 | 0.454 | 0.137 | 0.759 | 0.858 | 0.864 | 0.851 | runs/dense_aug_s0/curves.png |
| dense | 1 | 0.604 | 0.499 | 0.727 | 0.677 | 0.465 | 0.127 | 0.734 | 0.853 | 0.878 | 0.827 | runs/dense_aug_s1/curves.png |
| dense | 2 | 0.628 | 0.515 | 0.744 | 0.699 | 0.491 | 0.129 | 0.741 | 0.856 | 0.878 | 0.834 | runs/dense_aug_s2/curves.png |
| cnn | 0 | 0.880 | 0.766 | 0.943 | 0.866 | 0.758 | 0.498 | 0.936 | 0.962 | 0.961 | 0.962 | runs/object_cnn_aug_s0/curves.png |
| cnn | 1 | 0.878 | 0.761 | 0.945 | 0.868 | 0.750 | 0.480 | 0.908 | 0.950 | 0.949 | 0.950 | runs/object_cnn_aug_s1/curves.png |
| cnn | 2 | 0.884 | 0.766 | 0.946 | 0.878 | 0.769 | 0.473 | 0.933 | 0.960 | 0.955 | 0.965 | runs/object_cnn_aug_s2/curves.png |

