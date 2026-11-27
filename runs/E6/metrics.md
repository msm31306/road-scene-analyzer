# E6 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Mean +- std over seeds (BDD100K test crops, top-label calibration)

| arm | accuracy | macro_f1 | ece | mce | nll | brier | mean_confidence | temperature |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.886 +- 0.005 (n=3) | 0.779 +- 0.012 (n=3) | 0.026 +- 0.011 (n=3) | 0.181 +- 0.012 (n=3) | 0.345 +- 0.028 (n=3) | 0.170 +- 0.011 (n=3) | 0.910 +- 0.008 (n=3) | 1.000 +- 0.000 (n=3) |
| baseline_bias | 0.909 +- 0.006 (n=3) | 0.830 +- 0.005 (n=3) | 0.019 +- 0.006 (n=3) | 0.256 +- 0.074 (n=3) | 0.274 +- 0.002 (n=3) | 0.136 +- 0.007 (n=3) | 0.927 +- 0.012 (n=3) | 1.000 +- 0.000 (n=3) |
| baseline_bias_temp | 0.909 +- 0.006 (n=3) | 0.830 +- 0.005 (n=3) | 0.013 +- 0.001 (n=3) | 0.240 +- 0.122 (n=3) | 0.264 +- 0.008 (n=3) | 0.136 +- 0.007 (n=3) | 0.898 +- 0.006 (n=3) | 1.325 +- 0.114 (n=3) |


## Definitions

ECE: 15 equal-width bins on the max softmax probability (conf); bin m holds conf in ((m-1)/15, m/15]. ECE = sum_m |B_m|/N * |acc(B_m) - conf(B_m)|, acc = fraction of argmax predictions that are correct, conf = mean max-prob in the bin. MCE = max of the same gap over non-empty bins. NLL = mean -ln p(true class). Brier = mean over crops of sum_k (p_k - 1[y=k])^2 (multiclass, range 0..2). Reliability curves come from sklearn.calibration.calibration_curve (strategy=uniform, same bin edges) with correctness as the binary target (top-label calibration). T is fitted on VAL only (bounded 1-D minimization of NLL over log T); test is never used for a choice. Vector / matrix scaling was not done: they change argmax and would interfere with the macro-F1 tuned bias.

## Reliability diagrams

- baseline: `reliability_baseline_pooled.png` (per seed: `reliability_baseline_s<seed>.png`)
- baseline_bias: `reliability_baseline_bias_pooled.png` (per seed: `reliability_baseline_bias_s<seed>.png`)
- baseline_bias_temp: `reliability_baseline_bias_temp_pooled.png` (per seed: `reliability_baseline_bias_temp_s<seed>.png`)

## What the GUI score now means

The GUI score is the max softmax probability. With the E5 bias alone it averages 0.927 on test while accuracy is 0.909 (ECE 0.019). The app and `main.py predict` now load the checkpoint with logit_bias='auto' and temperature='auto', i.e. score = max softmax((z + b) / T) with T = s0 1.208, s1 1.332, s2 1.436. That score averages 0.898 at accuracy 0.909 (ECE 0.013): read it as an estimate of P(label correct) on BDD100K-like crops. Labels are identical to the bias-only model. The calibration is fitted in-domain (BDD100K val); on other cameras (TuSimple, phone photos) it is not guaranteed.

## Per seed

| arm | seed | accuracy | macro_f1 | ece | mce | nll | brier | mean_confidence | temperature |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 0.889 | 0.790 | 0.015 | 0.187 | 0.324 | 0.164 | 0.901 | 1.000 |
| baseline_bias | 0 | 0.902 | 0.825 | 0.013 | 0.172 | 0.276 | 0.144 | 0.914 | 1.000 |
| baseline_bias_temp | 0 | 0.902 | 0.825 | 0.012 | 0.100 | 0.274 | 0.144 | 0.892 | 1.208 |
| baseline | 1 | 0.889 | 0.781 | 0.024 | 0.188 | 0.333 | 0.163 | 0.912 | 1.000 |
| baseline_bias | 1 | 0.912 | 0.830 | 0.019 | 0.312 | 0.273 | 0.133 | 0.930 | 1.000 |
| baseline_bias_temp | 1 | 0.912 | 0.830 | 0.013 | 0.296 | 0.262 | 0.133 | 0.901 | 1.332 |
| baseline | 2 | 0.880 | 0.765 | 0.038 | 0.167 | 0.376 | 0.182 | 0.916 | 1.000 |
| baseline_bias | 2 | 0.914 | 0.836 | 0.025 | 0.285 | 0.274 | 0.132 | 0.937 | 1.000 |
| baseline_bias_temp | 2 | 0.914 | 0.836 | 0.013 | 0.325 | 0.257 | 0.131 | 0.902 | 1.436 |

