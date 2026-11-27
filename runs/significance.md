# Significance tests

Exact McNemar on per-crop correctness (same BDD100K test crops, per seed); paired t-test on macro-F1 across the 3 seeds (n=3: low power, "not significant" means "not shown").

| experiment | a | b | seed | acc_a | acc_b | a_wrong_b_right | a_right_b_wrong | mcnemar_p |
|---|---|---|---|---|---|---|---|---|
| E2 | dense | cnn | 0 | 0.628 | 0.880 | 2169 | 227 | 0.000 |
| E2 | dense | cnn | 1 | 0.604 | 0.878 | 2331 | 217 | 0.000 |
| E2 | dense | cnn | 2 | 0.628 | 0.884 | 2221 | 244 | 0.000 |
| E3 | noaug | aug | 0 | 0.889 | 0.880 | 298 | 373 | 0.004 |
| E3 | noaug | aug | 1 | 0.889 | 0.878 | 309 | 396 | 0.001 |
| E3 | noaug | aug | 2 | 0.880 | 0.884 | 383 | 355 | 0.320 |
| E5 | baseline | baseline+bias | 0 | 0.889 | 0.902 | 365 | 264 | 0.000 |
| E5 | baseline | baseline+bias | 1 | 0.889 | 0.912 | 307 | 126 | 0.000 |
| E5 | baseline | baseline+bias | 2 | 0.880 | 0.914 | 365 | 103 | 0.000 |


| experiment | a | b | macro-F1 diffs b-a per seed | mean diff | paired t p |
|---|---|---|---|---|---|
| E2 | dense | cnn | +0.263, +0.262, +0.251 | +0.259 | 0.000213 |
| E3 | noaug | aug | -0.023, -0.020, +0.001 | -0.014 | 0.208 |
| E5 | baseline | baseline+bias | +0.036, +0.049, +0.070 | +0.052 | 0.0354 |

## E4 real photos (homography vs affine, same sign instances)

- Success: affine 0.435, homography 0.522 on 23 instances; discordant: homography-only 3, affine-only 1; exact McNemar p = 0.625.
- Normalized corner error, homography minus affine, on 20 of 23 pairs where both matched: mean +0.0139, 95% CI [-0.0005, +0.0551] (BCa).
