# E9: Grad-CAM faithfulness and sanity check

Object CNN `runs/object_cnn_noaug_s0/best.pt` with logit bias [0.0, 1.5, -0.8999999761581421, -0.30000001192092896] and temperature 1.2082 (the GUI's probabilities). Explained class = the biased argmax. Layer `features.2.2` and centre-baseline sigma 0.25 x side chosen on VAL (`layer_choice_val.csv`; every sigma ties because the curves use only the pixel order, which is the same radial order for any sigma).
Test subset: 500 BDD100K test crops, 125 per class (seed 0, rule in `stratified_subset`); classifier accuracy on it 0.854. Curves: 64 steps; deletion sets pixels to 0 (black), insertion starts from a Gaussian blur (ksize 11, sigma 5.0). AUC over the pixel fraction in [0, 1]. Mean with 95% BCa bootstrap CI.

## Object CNN (seed 0, deployed)

| Map | Deletion AUC, to black (lower better) | Insertion AUC (higher better) | Deletion AUC, to blur (secondary, lower better) |
|---|---|---|---|
| gradcam | 0.388 [0.364, 0.412] | 0.764 [0.744, 0.783] | 0.574 [0.549, 0.600] |
| centre | 0.468 [0.447, 0.489] | 0.713 [0.694, 0.733] | 0.594 [0.568, 0.620] |
| random | 0.342 [0.318, 0.367] | 0.572 [0.544, 0.600] | 0.570 [0.542, 0.598] |
| gradcam_randinit | 0.360 [0.336, 0.385] | 0.559 [0.531, 0.587] | 0.573 [0.546, 0.600] |

| Paired difference (per crop) | Deletion (black) | Insertion | Deletion (blur) |
|---|---|---|---|
| gradcam - random | 0.045 [0.013, 0.077] | 0.192 [0.174, 0.211] | 0.004 [-0.015, 0.022] |
| gradcam - centre | -0.080 [-0.096, -0.065] | 0.051 [0.040, 0.062] | -0.020 [-0.033, -0.009] |
| gradcam - gradcam_randinit | 0.028 [-0.003, 0.057] | 0.205 [0.187, 0.223] | 0.001 [-0.017, 0.019] |

## Sanity check (Adebayo et al. 2018, model randomization)

Spearman rank correlation per crop between Grad-CAM of the trained net and of a randomly initialised copy (same layer, same target class): mean -0.017 [-0.033, 0.000], median -0.018, |rho| > 0.5 on 0.4% of crops (145 undefined: a constant map; all-zero maps: trained 2, random init 143). An all-zero Grad-CAM map (ReLU of a negative weighted sum) ranks pixels at random in the curves.

## Per true class (means)

| Class | n | del gradcam | del centre | ins gradcam | ins centre |
|---|---|---|---|---|---|
| background | 125 | 0.493 | 0.562 | 0.928 | 0.902 |
| car | 125 | 0.568 | 0.668 | 0.843 | 0.790 |
| bus | 125 | 0.276 | 0.341 | 0.671 | 0.561 |
| motorcycle | 125 | 0.214 | 0.301 | 0.614 | 0.600 |

## Object CNN seeds (same subset, layer and sigma)

| Weights | del gradcam | del centre | ins gradcam | ins centre | ins gradcam - centre [CI] | del gradcam - centre [CI] |
|---|---|---|---|---|---|---|
| runs/object_cnn_noaug_s0/best.pt | 0.388 | 0.468 | 0.764 | 0.713 | +0.051 [+0.040, +0.062] | -0.080 [-0.096, -0.065] |
| runs/object_cnn_noaug_s1/best.pt | 0.409 | 0.475 | 0.749 | 0.717 | +0.032 [+0.020, +0.044] | -0.065 [-0.082, -0.048] |
| runs/object_cnn_noaug_s2/best.pt | 0.393 | 0.475 | 0.749 | 0.716 | +0.033 [+0.021, +0.044] | -0.082 [-0.100, -0.064] |

## Lane CNN (layer `features.2.2`, centre sigma 0.25 x side, 500 TuSimple test patches, accuracy on subset 0.976)

| Map | Deletion AUC, to black (lower better) | Insertion AUC (higher better) | Deletion AUC, to blur (secondary, lower better) |
|---|---|---|---|
| gradcam | 0.504 [0.480, 0.529] | 0.969 [0.959, 0.976] | 0.898 [0.876, 0.916] |
| centre | 0.672 [0.647, 0.695] | 0.926 [0.908, 0.940] | 0.945 [0.932, 0.955] |
| random | 0.513 [0.474, 0.553] | 0.946 [0.932, 0.957] | 0.946 [0.932, 0.956] |
| gradcam_randinit | 0.448 [0.416, 0.481] | 0.945 [0.930, 0.956] | 0.922 [0.903, 0.937] |

| Paired difference (per crop) | Deletion (black) | Insertion | Deletion (blur) |
|---|---|---|---|
| gradcam - random | -0.009 [-0.030, 0.012] | 0.023 [0.016, 0.031] | -0.048 [-0.062, -0.035] |
| gradcam - centre | -0.168 [-0.209, -0.125] | 0.043 [0.034, 0.055] | -0.046 [-0.061, -0.035] |
| gradcam - gradcam_randinit | 0.057 [0.040, 0.072] | 0.024 [0.018, 0.033] | -0.023 [-0.033, -0.015] |

Sanity: Spearman trained vs random init mean 0.249 [0.224, 0.275], median 0.234.

## Panels

Rule-chosen (`panels/panels.json`): per true class, the 3 most confident correct and the 3 most confident wrong test crops; columns crop | Grad-CAM of predicted class | Grad-CAM of true class.

Runtime 1812.3 s.
