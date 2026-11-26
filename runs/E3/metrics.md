# E3 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Mean +- std over seeds (BDD100K test crops)

| arm | accuracy | macro_f1 | f1_background | f1_car | f1_bus | f1_motorcycle |
|---|---|---|---|---|---|---|
| noaug | 0.886 +- 0.005 (n=3) | 0.779 +- 0.012 (n=3) | 0.949 +- 0.003 (n=3) | 0.876 +- 0.003 (n=3) | 0.733 +- 0.009 (n=3) | 0.556 +- 0.044 (n=3) |
| aug | 0.880 +- 0.003 (n=3) | 0.765 +- 0.003 (n=3) | 0.945 +- 0.002 (n=3) | 0.871 +- 0.006 (n=3) | 0.759 +- 0.009 (n=3) | 0.484 +- 0.013 (n=3) |


## Domain transfer: TuSimple boxes (PSEUDO-LABELS from a COCO detector, spot-checked; see annotations/tusimple_boxes_README.md)

| arm | bdd_macro_f1 | tusimple_accuracy | tusimple_macro_f1_present_classes | tusimple_f1_background | tusimple_f1_car | n_boxes |
|---|---|---|---|---|---|---|
| noaug | 0.779 +- 0.012 (n=3) | 0.928 +- 0.010 (n=3) | 0.953 +- 0.008 (n=3) | 0.940 +- 0.009 (n=3) | 0.965 +- 0.006 (n=3) | 282 |
| aug | 0.765 +- 0.003 (n=3) | 0.926 +- 0.015 (n=3) | 0.957 +- 0.006 (n=3) | 0.955 +- 0.006 (n=3) | 0.959 +- 0.008 (n=3) | 282 |


## Per seed (learning curves in each run folder)

| arm | seed | accuracy | macro_f1 | f1_background | f1_car | f1_bus | f1_motorcycle | tusimple_accuracy | tusimple_macro_f1 | tusimple_f1_background | tusimple_f1_car | curves |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noaug | 0 | 0.889 | 0.790 | 0.951 | 0.878 | 0.728 | 0.601 | 0.940 | 0.961 | 0.950 | 0.973 | runs/object_cnn_noaug_s0/curves.png |
| noaug | 1 | 0.889 | 0.781 | 0.949 | 0.877 | 0.743 | 0.552 | 0.922 | 0.947 | 0.932 | 0.962 | runs/object_cnn_noaug_s1/curves.png |
| noaug | 2 | 0.880 | 0.765 | 0.946 | 0.872 | 0.729 | 0.514 | 0.922 | 0.950 | 0.939 | 0.962 | runs/object_cnn_noaug_s2/curves.png |
| aug | 0 | 0.880 | 0.766 | 0.943 | 0.866 | 0.758 | 0.498 | 0.936 | 0.962 | 0.961 | 0.962 | runs/object_cnn_aug_s0/curves.png |
| aug | 1 | 0.878 | 0.761 | 0.945 | 0.868 | 0.750 | 0.480 | 0.908 | 0.950 | 0.949 | 0.950 | runs/object_cnn_aug_s1/curves.png |
| aug | 2 | 0.884 | 0.766 | 0.946 | 0.878 | 0.769 | 0.473 | 0.933 | 0.960 | 0.955 | 0.965 | runs/object_cnn_aug_s2/curves.png |

