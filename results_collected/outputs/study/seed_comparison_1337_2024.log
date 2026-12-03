# Seed comparison: seed1337 vs seed2024

Each seed's SELECTED checkpoint, scored with its own (model) decoder on identical images. Per-epoch checkpoints are not saved, so these are final-model comparisons. Bootstrap CIs resample patients (both eyes together); paired differences use the same resamples for every seed (1000 draws). Balanced = 0.6·QWK + 0.4·macro-F1.


## VAL  (n = 5267 images, 2634 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed1337**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3047 | 525 | 294 | 6 | 7 | 3879 |
| 1 | 209 | 99 | 60 | 1 | 0 | 369 |
| 2 | 138 | 115 | 428 | 93 | 13 | 787 |
| 3 | 7 | 6 | 37 | 67 | 11 | 128 |
| 4 | 1 | 1 | 20 | 24 | 58 | 104 |

**seed2024**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3533 | 200 | 138 | 3 | 5 | 3879 |
| 1 | 284 | 50 | 34 | 0 | 1 | 369 |
| 2 | 217 | 94 | 399 | 67 | 10 | 787 |
| 3 | 9 | 3 | 51 | 51 | 14 | 128 |
| 4 | 3 | 1 | 22 | 24 | 54 | 104 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed1337 predicted | seed1337 P | seed1337 R | seed1337 F1 | seed2024 predicted | seed2024 P | seed2024 R | seed2024 F1 |
|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 3879 | 3402 | 0.896 | 0.786 | 0.837 | 4046 | 0.873 | 0.911 | 0.892 |
| 1 Mild | 369 | 746 | 0.133 | 0.268 | 0.178 | 348 | 0.144 | 0.136 | 0.139 |
| 2 Moderate | 787 | 839 | 0.510 | 0.544 | 0.526 | 644 | 0.620 | 0.507 | 0.558 |
| 3 Severe | 128 | 191 | 0.351 | 0.523 | 0.420 | 145 | 0.352 | 0.398 | 0.374 |
| 4 PDR | 104 | 89 | 0.652 | 0.558 | 0.601 | 84 | 0.643 | 0.519 | 0.574 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed1337 | 0.0989 | 0.0732 | 0.1823 | 0.1041 | 0.0463 | 0.0256 | 0.0074 | 0.0603 | 0.3666 |
| seed2024 | 0.0349 | 0.0250 | 0.0528 | 0.0311 | 0.0173 | 0.0186 | 0.0053 | 0.0343 | 0.3100 |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed1337 | 0.8995 | 0.663 | 0.409 | 0.761 | 0.737 / 0.913 |
| seed2024 | 0.9072 | 0.671 | 0.464 | 0.773 | 0.679 / 0.957 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed1337 | seed2024 |
|---|---|---|
| qwk | 0.681 [0.654, 0.708] | 0.725 [0.698, 0.750] |
| macro_f1 | 0.512 [0.485, 0.536] | 0.507 [0.477, 0.532] |
| balanced | 0.614 [0.590, 0.635] | 0.638 [0.613, 0.660] |
| accuracy | 0.702 [0.688, 0.716] | 0.776 [0.762, 0.789] |
| balanced_accuracy | 0.536 [0.506, 0.566] | 0.494 [0.462, 0.523] |
| ref_auc | 0.899 [0.885, 0.913] | 0.907 [0.894, 0.920] |
| recall_g0 | 0.786 [0.771, 0.799] | 0.911 [0.901, 0.921] |
| recall_g1 | 0.268 [0.222, 0.312] | 0.136 [0.104, 0.172] |
| recall_g2 | 0.544 [0.508, 0.580] | 0.507 [0.470, 0.544] |
| recall_g3 | 0.523 [0.432, 0.618] | 0.398 [0.302, 0.489] |
| recall_g4 | 0.558 [0.458, 0.652] | 0.519 [0.406, 0.626] |

**Paired difference seed2024 - seed1337** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.044 ✱ | [+0.030, +0.058] | 1.00 |
| macro_f1 | -0.005 | [-0.029, +0.018] | 0.33 |
| balanced | +0.024 ✱ | [+0.009, +0.039] | 1.00 |
| accuracy | +0.074 ✱ | [+0.063, +0.084] | 1.00 |
| balanced_accuracy | -0.042 ✱ | [-0.069, -0.017] | 0.00 |
| ref_auc | +0.008 ✱ | [+0.003, +0.013] | 1.00 |
| recall_g0 | +0.125 ✱ | [+0.114, +0.137] | 1.00 |
| recall_g1 | -0.133 ✱ | [-0.181, -0.082] | 0.00 |
| recall_g2 | -0.037 ✱ | [-0.068, -0.007] | 0.01 |
| recall_g3 | -0.125 ✱ | [-0.213, -0.048] | 0.00 |
| recall_g4 | -0.038 | [-0.115, +0.029] | 0.13 |

✱ = 95% CI excludes zero.


## TEST  (n = 5266 images, 2634 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed1337**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3107 | 505 | 253 | 9 | 4 | 3878 |
| 1 | 216 | 88 | 63 | 1 | 0 | 368 |
| 2 | 144 | 131 | 395 | 101 | 11 | 782 |
| 3 | 9 | 5 | 35 | 61 | 15 | 125 |
| 4 | 3 | 2 | 23 | 17 | 68 | 113 |

**seed2024**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3545 | 177 | 146 | 7 | 3 | 3878 |
| 1 | 289 | 41 | 36 | 2 | 0 | 368 |
| 2 | 244 | 104 | 343 | 75 | 16 | 782 |
| 3 | 12 | 3 | 37 | 66 | 7 | 125 |
| 4 | 5 | 0 | 17 | 29 | 62 | 113 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed1337 predicted | seed1337 P | seed1337 R | seed1337 F1 | seed2024 predicted | seed2024 P | seed2024 R | seed2024 F1 |
|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 3878 | 3479 | 0.893 | 0.801 | 0.845 | 4095 | 0.866 | 0.914 | 0.889 |
| 1 Mild | 368 | 731 | 0.120 | 0.239 | 0.160 | 325 | 0.126 | 0.111 | 0.118 |
| 2 Moderate | 782 | 769 | 0.514 | 0.505 | 0.509 | 579 | 0.592 | 0.439 | 0.504 |
| 3 Severe | 125 | 189 | 0.323 | 0.488 | 0.389 | 179 | 0.369 | 0.528 | 0.434 |
| 4 PDR | 113 | 98 | 0.694 | 0.602 | 0.645 | 88 | 0.705 | 0.549 | 0.617 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed1337 | 0.0908 | 0.0709 | 0.1753 | 0.1032 | 0.0415 | 0.0255 | 0.0089 | 0.0533 | 0.3667 |
| seed2024 | 0.0291 | 0.0236 | 0.0508 | 0.0322 | 0.0118 | 0.0187 | 0.0046 | 0.0283 | 0.3178 |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed1337 | 0.8930 | 0.658 | 0.376 | 0.735 | 0.712 / 0.922 |
| seed2024 | 0.8990 | 0.670 | 0.443 | 0.746 | 0.639 / 0.954 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed1337 | seed2024 |
|---|---|---|
| qwk | 0.691 [0.665, 0.717] | 0.712 [0.683, 0.738] |
| macro_f1 | 0.509 [0.480, 0.534] | 0.513 [0.480, 0.539] |
| balanced | 0.619 [0.594, 0.641] | 0.632 [0.607, 0.655] |
| accuracy | 0.706 [0.692, 0.720] | 0.770 [0.757, 0.783] |
| balanced_accuracy | 0.527 [0.494, 0.558] | 0.508 [0.474, 0.538] |
| ref_auc | 0.893 [0.879, 0.906] | 0.899 [0.886, 0.911] |
| recall_g0 | 0.801 [0.786, 0.816] | 0.914 [0.905, 0.925] |
| recall_g1 | 0.239 [0.193, 0.288] | 0.111 [0.080, 0.146] |
| recall_g2 | 0.505 [0.470, 0.538] | 0.439 [0.402, 0.475] |
| recall_g3 | 0.488 [0.392, 0.582] | 0.528 [0.427, 0.633] |
| recall_g4 | 0.602 [0.490, 0.705] | 0.549 [0.437, 0.657] |

**Paired difference seed2024 - seed1337** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.021 ✱ | [+0.007, +0.036] | 1.00 |
| macro_f1 | +0.003 | [-0.020, +0.026] | 0.62 |
| balanced | +0.014 | [-0.001, +0.027] | 0.97 |
| accuracy | +0.064 ✱ | [+0.053, +0.075] | 1.00 |
| balanced_accuracy | -0.019 | [-0.044, +0.005] | 0.07 |
| ref_auc | +0.006 ✱ | [+0.001, +0.012] | 0.98 |
| recall_g0 | +0.113 ✱ | [+0.101, +0.125] | 1.00 |
| recall_g1 | -0.128 ✱ | [-0.176, -0.078] | 0.00 |
| recall_g2 | -0.066 ✱ | [-0.097, -0.037] | 0.00 |
| recall_g3 | +0.040 | [-0.050, +0.131] | 0.78 |
| recall_g4 | -0.053 | [-0.122, +0.008] | 0.03 |

✱ = 95% CI excludes zero.


## EXTERNAL  (n = 2999 images, 1918 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed1337**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 441 | 40 | 20 | 1 | 2 | 504 |
| 1 | 608 | 51 | 42 | 0 | 0 | 701 |
| 2 | 342 | 57 | 125 | 45 | 14 | 583 |
| 3 | 147 | 43 | 223 | 147 | 72 | 632 |
| 4 | 42 | 20 | 127 | 240 | 150 | 579 |

**seed2024**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 485 | 8 | 8 | 0 | 3 | 504 |
| 1 | 660 | 21 | 19 | 1 | 0 | 701 |
| 2 | 400 | 33 | 92 | 35 | 23 | 583 |
| 3 | 190 | 22 | 179 | 141 | 100 | 632 |
| 4 | 50 | 13 | 76 | 199 | 241 | 579 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed1337 predicted | seed1337 P | seed1337 R | seed1337 F1 | seed2024 predicted | seed2024 P | seed2024 R | seed2024 F1 |
|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 504 | 1580 | 0.279 | 0.875 | 0.423 | 1785 | 0.272 | 0.962 | 0.424 |
| 1 Mild | 701 | 211 | 0.242 | 0.073 | 0.112 | 97 | 0.216 | 0.030 | 0.053 |
| 2 Moderate | 583 | 537 | 0.233 | 0.214 | 0.223 | 374 | 0.246 | 0.158 | 0.192 |
| 3 Severe | 632 | 433 | 0.339 | 0.233 | 0.276 | 376 | 0.375 | 0.223 | 0.280 |
| 4 PDR | 579 | 238 | 0.630 | 0.259 | 0.367 | 367 | 0.657 | 0.416 | 0.510 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed1337 | 0.3817 | 0.1654 | 0.2855 | 0.1206 | 0.1637 | 0.1324 | 0.1250 | 0.4197 | 0.9882 |
| seed2024 | 0.4272 | 0.1834 | 0.3712 | 0.1672 | 0.1584 | 0.1219 | 0.0985 | 0.4302 | 1.0158 |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed1337 | 0.8313 | 0.334 | 0.117 | 0.687 | 0.637 / 0.946 |
| seed2024 | 0.8509 | 0.408 | 0.237 | 0.690 | 0.605 / 0.974 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed1337 | seed2024 |
|---|---|---|
| qwk | 0.582 [0.558, 0.608] | 0.595 [0.570, 0.620] |
| macro_f1 | 0.280 [0.264, 0.297] | 0.292 [0.274, 0.308] |
| balanced | 0.462 [0.443, 0.481] | 0.474 [0.455, 0.492] |
| accuracy | 0.305 [0.288, 0.322] | 0.327 [0.308, 0.346] |
| balanced_accuracy | 0.331 [0.317, 0.345] | 0.358 [0.344, 0.371] |
| ref_auc | 0.831 [0.814, 0.848] | 0.851 [0.836, 0.866] |
| recall_g0 | 0.875 [0.844, 0.905] | 0.962 [0.946, 0.977] |
| recall_g1 | 0.073 [0.054, 0.093] | 0.030 [0.018, 0.043] |
| recall_g2 | 0.214 [0.183, 0.248] | 0.158 [0.131, 0.189] |
| recall_g3 | 0.233 [0.197, 0.269] | 0.223 [0.184, 0.258] |
| recall_g4 | 0.259 [0.220, 0.299] | 0.416 [0.370, 0.463] |

**Paired difference seed2024 - seed1337** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.013 ✱ | [+0.002, +0.024] | 0.99 |
| macro_f1 | +0.011 | [-0.005, +0.026] | 0.91 |
| balanced | +0.012 ✱ | [+0.001, +0.023] | 0.98 |
| accuracy | +0.022 ✱ | [+0.008, +0.036] | 1.00 |
| balanced_accuracy | +0.027 ✱ | [+0.014, +0.041] | 1.00 |
| ref_auc | +0.020 ✱ | [+0.012, +0.027] | 1.00 |
| recall_g0 | +0.087 ✱ | [+0.062, +0.116] | 1.00 |
| recall_g1 | -0.043 ✱ | [-0.064, -0.021] | 0.00 |
| recall_g2 | -0.057 ✱ | [-0.083, -0.027] | 0.00 |
| recall_g3 | -0.009 | [-0.045, +0.025] | 0.28 |
| recall_g4 | +0.157 ✱ | [+0.120, +0.197] | 1.00 |

✱ = 95% CI excludes zero.


## 5. Cumulative training exposure per grade (sampled images over all epochs)

| Seed | Epochs | 0 No DR | 1 Mild | 2 Moderate | 3 Severe | 4 PDR | Total |
|---|---|---|---|---|---|---|---|
| seed1337 | 48 | 107,149 (37.2%) | 57,001 (19.8%) | 69,717 (24.2%) | 31,499 (10.9%) | 22,634 (7.9%) | 288,000 |
| seed2024 | 43 | 132,995 (51.5%) | 33,568 (13.0%) | 60,302 (23.4%) | 18,079 (7.0%) | 13,056 (5.1%) | 258,000 |

Figures: confusion_<split>.png, referable_roc_<split>.png, exposure.png

