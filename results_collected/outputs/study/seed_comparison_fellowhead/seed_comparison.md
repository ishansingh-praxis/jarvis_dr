# Seed comparison: seed1337/fellow_head vs seed2024/fellow_head vs seed7/fellow_head

Each seed's SELECTED checkpoint, scored with its own (model) decoder on identical images. Per-epoch checkpoints are not saved, so these are final-model comparisons. Bootstrap CIs resample patients (both eyes together); paired differences use the same resamples for every seed (1000 draws). Balanced = 0.6·QWK + 0.4·macro-F1.


## VAL  (n = 5267 images, 2634 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed1337/fellow_head**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3461 | 275 | 132 | 4 | 7 | 3879 |
| 1 | 249 | 72 | 46 | 2 | 0 | 369 |
| 2 | 173 | 109 | 408 | 84 | 13 | 787 |
| 3 | 9 | 2 | 39 | 68 | 10 | 128 |
| 4 | 1 | 0 | 16 | 30 | 57 | 104 |

**seed2024/fellow_head**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3437 | 310 | 126 | 0 | 6 | 3879 |
| 1 | 240 | 81 | 46 | 1 | 1 | 369 |
| 2 | 168 | 108 | 427 | 73 | 11 | 787 |
| 3 | 7 | 1 | 45 | 68 | 7 | 128 |
| 4 | 1 | 0 | 22 | 24 | 57 | 104 |

**seed7/fellow_head**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3536 | 209 | 125 | 3 | 6 | 3879 |
| 1 | 252 | 67 | 49 | 0 | 1 | 369 |
| 2 | 199 | 76 | 396 | 105 | 11 | 787 |
| 3 | 7 | 1 | 36 | 75 | 9 | 128 |
| 4 | 3 | 0 | 19 | 24 | 58 | 104 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed1337/fellow_head predicted | seed1337/fellow_head P | seed1337/fellow_head R | seed1337/fellow_head F1 | seed2024/fellow_head predicted | seed2024/fellow_head P | seed2024/fellow_head R | seed2024/fellow_head F1 | seed7/fellow_head predicted | seed7/fellow_head P | seed7/fellow_head R | seed7/fellow_head F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 3879 | 3893 | 0.889 | 0.892 | 0.891 | 3853 | 0.892 | 0.886 | 0.889 | 3997 | 0.885 | 0.912 | 0.898 |
| 1 Mild | 369 | 458 | 0.157 | 0.195 | 0.174 | 500 | 0.162 | 0.220 | 0.186 | 353 | 0.190 | 0.182 | 0.186 |
| 2 Moderate | 787 | 641 | 0.637 | 0.518 | 0.571 | 666 | 0.641 | 0.543 | 0.588 | 625 | 0.634 | 0.503 | 0.561 |
| 3 Severe | 128 | 188 | 0.362 | 0.531 | 0.430 | 166 | 0.410 | 0.531 | 0.463 | 207 | 0.362 | 0.586 | 0.448 |
| 4 PDR | 104 | 87 | 0.655 | 0.548 | 0.597 | 82 | 0.695 | 0.548 | 0.613 | 85 | 0.682 | 0.558 | 0.614 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed1337/fellow_head | 0.0493 | 0.0470 | 0.0842 | 0.0683 | 0.0437 | 0.0258 | 0.0132 | nan | nan |
| seed2024/fellow_head | 0.0390 | 0.0448 | 0.0980 | 0.0783 | 0.0227 | 0.0159 | 0.0092 | nan | nan |
| seed7/fellow_head | 0.0377 | 0.0350 | 0.0770 | 0.0603 | 0.0156 | 0.0165 | 0.0056 | nan | nan |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed1337/fellow_head | 0.9241 | 0.748 | 0.568 | 0.804 | 0.711 / 0.955 |
| seed2024/fellow_head | 0.9263 | 0.732 | 0.585 | 0.814 | 0.720 / 0.958 |
| seed7/fellow_head | 0.9218 | 0.730 | 0.527 | 0.802 | 0.719 / 0.957 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed1337/fellow_head | seed2024/fellow_head | seed7/fellow_head |
|---|---|---|---|
| qwk | 0.748 [0.722, 0.775] | 0.753 [0.727, 0.778] | 0.751 [0.724, 0.777] |
| macro_f1 | 0.533 [0.504, 0.560] | 0.548 [0.518, 0.576] | 0.541 [0.512, 0.570] |
| balanced | 0.662 [0.637, 0.685] | 0.671 [0.646, 0.693] | 0.667 [0.644, 0.691] |
| accuracy | 0.772 [0.756, 0.786] | 0.773 [0.758, 0.787] | 0.785 [0.771, 0.798] |
| balanced_accuracy | 0.537 [0.507, 0.569] | 0.545 [0.513, 0.578] | 0.548 [0.516, 0.581] |
| ref_auc | 0.924 [0.912, 0.936] | 0.926 [0.914, 0.938] | 0.922 [0.909, 0.934] |
| recall_g0 | 0.892 [0.878, 0.904] | 0.886 [0.872, 0.899] | 0.912 [0.900, 0.922] |
| recall_g1 | 0.195 [0.152, 0.241] | 0.220 [0.171, 0.268] | 0.182 [0.142, 0.226] |
| recall_g2 | 0.518 [0.477, 0.561] | 0.543 [0.499, 0.587] | 0.503 [0.458, 0.548] |
| recall_g3 | 0.531 [0.432, 0.639] | 0.531 [0.426, 0.631] | 0.586 [0.487, 0.678] |
| recall_g4 | 0.548 [0.446, 0.643] | 0.548 [0.426, 0.655] | 0.558 [0.446, 0.676] |

**Paired difference seed2024/fellow_head - seed1337/fellow_head** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.005 | [-0.007, +0.018] | 0.79 |
| macro_f1 | +0.015 | [-0.011, +0.039] | 0.89 |
| balanced | +0.009 | [-0.006, +0.024] | 0.88 |
| accuracy | +0.001 | [-0.009, +0.011] | 0.55 |
| balanced_accuracy | +0.008 | [-0.020, +0.036] | 0.70 |
| ref_auc | +0.002 | [-0.003, +0.008] | 0.79 |
| recall_g0 | -0.006 | [-0.016, +0.003] | 0.09 |
| recall_g1 | +0.024 | [-0.027, +0.074] | 0.81 |
| recall_g2 | +0.024 | [-0.010, +0.059] | 0.91 |
| recall_g3 | +0.000 | [-0.097, +0.096] | 0.47 |
| recall_g4 | +0.000 | [-0.079, +0.073] | 0.48 |

**Paired difference seed7/fellow_head - seed1337/fellow_head** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.003 | [-0.012, +0.018] | 0.65 |
| macro_f1 | +0.009 | [-0.019, +0.036] | 0.75 |
| balanced | +0.005 | [-0.011, +0.022] | 0.75 |
| accuracy | +0.013 ✱ | [+0.002, +0.023] | 0.99 |
| balanced_accuracy | +0.011 | [-0.019, +0.040] | 0.76 |
| ref_auc | -0.002 | [-0.010, +0.005] | 0.29 |
| recall_g0 | +0.019 ✱ | [+0.009, +0.029] | 1.00 |
| recall_g1 | -0.014 | [-0.063, +0.033] | 0.29 |
| recall_g2 | -0.015 | [-0.051, +0.024] | 0.20 |
| recall_g3 | +0.055 | [-0.063, +0.155] | 0.80 |
| recall_g4 | +0.010 | [-0.067, +0.092] | 0.54 |

**Paired difference seed7/fellow_head - seed2024/fellow_head** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.002 | [-0.014, +0.011] | 0.38 |
| macro_f1 | -0.007 | [-0.030, +0.018] | 0.30 |
| balanced | -0.004 | [-0.017, +0.011] | 0.29 |
| accuracy | +0.012 ✱ | [+0.002, +0.021] | 0.99 |
| balanced_accuracy | +0.002 | [-0.024, +0.029] | 0.57 |
| ref_auc | -0.005 | [-0.011, +0.001] | 0.06 |
| recall_g0 | +0.026 ✱ | [+0.016, +0.035] | 1.00 |
| recall_g1 | -0.038 | [-0.084, +0.007] | 0.05 |
| recall_g2 | -0.039 ✱ | [-0.069, -0.009] | 0.00 |
| recall_g3 | +0.055 | [-0.022, +0.136] | 0.90 |
| recall_g4 | +0.010 | [-0.077, +0.100] | 0.55 |

✱ = 95% CI excludes zero.


## TEST  (n = 5266 images, 2634 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed1337/fellow_head**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3449 | 257 | 160 | 7 | 5 | 3878 |
| 1 | 267 | 54 | 47 | 0 | 0 | 368 |
| 2 | 198 | 96 | 396 | 82 | 10 | 782 |
| 3 | 7 | 8 | 31 | 74 | 5 | 125 |
| 4 | 5 | 1 | 17 | 28 | 62 | 113 |

**seed2024/fellow_head**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3454 | 263 | 153 | 3 | 5 | 3878 |
| 1 | 266 | 65 | 35 | 2 | 0 | 368 |
| 2 | 189 | 112 | 375 | 95 | 11 | 782 |
| 3 | 8 | 5 | 28 | 81 | 3 | 125 |
| 4 | 6 | 0 | 13 | 32 | 62 | 113 |

**seed7/fellow_head**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3517 | 220 | 135 | 0 | 6 | 3878 |
| 1 | 281 | 46 | 38 | 3 | 0 | 368 |
| 2 | 231 | 89 | 338 | 111 | 13 | 782 |
| 3 | 10 | 1 | 30 | 78 | 6 | 125 |
| 4 | 3 | 2 | 13 | 30 | 65 | 113 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed1337/fellow_head predicted | seed1337/fellow_head P | seed1337/fellow_head R | seed1337/fellow_head F1 | seed2024/fellow_head predicted | seed2024/fellow_head P | seed2024/fellow_head R | seed2024/fellow_head F1 | seed7/fellow_head predicted | seed7/fellow_head P | seed7/fellow_head R | seed7/fellow_head F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 3878 | 3926 | 0.879 | 0.889 | 0.884 | 3923 | 0.880 | 0.891 | 0.886 | 4042 | 0.870 | 0.907 | 0.888 |
| 1 Mild | 368 | 416 | 0.130 | 0.147 | 0.138 | 445 | 0.146 | 0.177 | 0.160 | 358 | 0.128 | 0.125 | 0.127 |
| 2 Moderate | 782 | 651 | 0.608 | 0.506 | 0.553 | 604 | 0.621 | 0.480 | 0.541 | 554 | 0.610 | 0.432 | 0.506 |
| 3 Severe | 125 | 191 | 0.387 | 0.592 | 0.468 | 213 | 0.380 | 0.648 | 0.479 | 222 | 0.351 | 0.624 | 0.450 |
| 4 PDR | 113 | 82 | 0.756 | 0.549 | 0.636 | 81 | 0.765 | 0.549 | 0.639 | 90 | 0.722 | 0.575 | 0.640 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed1337/fellow_head | 0.0377 | 0.0461 | 0.0752 | 0.0654 | 0.0520 | 0.0254 | 0.0126 | nan | nan |
| seed2024/fellow_head | 0.0293 | 0.0444 | 0.0885 | 0.0764 | 0.0273 | 0.0212 | 0.0085 | nan | nan |
| seed7/fellow_head | 0.0258 | 0.0367 | 0.0706 | 0.0591 | 0.0286 | 0.0184 | 0.0068 | nan | nan |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed1337/fellow_head | 0.9161 | 0.717 | 0.573 | 0.778 | 0.691 / 0.948 |
| seed2024/fellow_head | 0.9168 | 0.706 | 0.533 | 0.790 | 0.686 / 0.953 |
| seed7/fellow_head | 0.9130 | 0.710 | 0.537 | 0.769 | 0.671 / 0.957 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed1337/fellow_head | seed2024/fellow_head | seed7/fellow_head |
|---|---|---|---|
| qwk | 0.725 [0.697, 0.751] | 0.734 [0.705, 0.761] | 0.731 [0.704, 0.757] |
| macro_f1 | 0.536 [0.504, 0.565] | 0.541 [0.508, 0.570] | 0.522 [0.491, 0.552] |
| balanced | 0.649 [0.622, 0.673] | 0.657 [0.630, 0.680] | 0.648 [0.622, 0.670] |
| accuracy | 0.766 [0.752, 0.781] | 0.767 [0.751, 0.780] | 0.768 [0.753, 0.781] |
| balanced_accuracy | 0.537 [0.503, 0.570] | 0.549 [0.512, 0.583] | 0.533 [0.498, 0.566] |
| ref_auc | 0.916 [0.904, 0.927] | 0.917 [0.904, 0.929] | 0.913 [0.900, 0.925] |
| recall_g0 | 0.889 [0.877, 0.902] | 0.891 [0.878, 0.904] | 0.907 [0.895, 0.919] |
| recall_g1 | 0.147 [0.104, 0.189] | 0.177 [0.132, 0.221] | 0.125 [0.087, 0.164] |
| recall_g2 | 0.506 [0.466, 0.545] | 0.480 [0.437, 0.522] | 0.432 [0.390, 0.472] |
| recall_g3 | 0.592 [0.479, 0.692] | 0.648 [0.538, 0.756] | 0.624 [0.512, 0.726] |
| recall_g4 | 0.549 [0.440, 0.655] | 0.549 [0.423, 0.662] | 0.575 [0.455, 0.686] |

**Paired difference seed2024/fellow_head - seed1337/fellow_head** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.009 | [-0.006, +0.023] | 0.88 |
| macro_f1 | +0.005 | [-0.018, +0.027] | 0.66 |
| balanced | +0.007 | [-0.008, +0.022] | 0.83 |
| accuracy | +0.000 | [-0.010, +0.010] | 0.51 |
| balanced_accuracy | +0.012 | [-0.014, +0.037] | 0.82 |
| ref_auc | +0.001 | [-0.005, +0.007] | 0.62 |
| recall_g0 | +0.001 | [-0.009, +0.013] | 0.60 |
| recall_g1 | +0.030 | [-0.014, +0.072] | 0.90 |
| recall_g2 | -0.027 | [-0.064, +0.007] | 0.06 |
| recall_g3 | +0.056 | [-0.034, +0.146] | 0.86 |
| recall_g4 | +0.000 | [-0.074, +0.067] | 0.45 |

**Paired difference seed7/fellow_head - seed1337/fellow_head** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.007 | [-0.009, +0.022] | 0.80 |
| macro_f1 | -0.014 | [-0.038, +0.012] | 0.15 |
| balanced | -0.001 | [-0.017, +0.014] | 0.41 |
| accuracy | +0.002 | [-0.009, +0.012] | 0.61 |
| balanced_accuracy | -0.004 | [-0.034, +0.024] | 0.36 |
| ref_auc | -0.003 | [-0.010, +0.004] | 0.20 |
| recall_g0 | +0.018 ✱ | [+0.007, +0.029] | 1.00 |
| recall_g1 | -0.022 | [-0.068, +0.023] | 0.15 |
| recall_g2 | -0.074 ✱ | [-0.115, -0.038] | 0.00 |
| recall_g3 | +0.032 | [-0.078, +0.150] | 0.70 |
| recall_g4 | +0.027 | [-0.043, +0.091] | 0.72 |

**Paired difference seed7/fellow_head - seed2024/fellow_head** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.002 | [-0.016, +0.012] | 0.36 |
| macro_f1 | -0.019 | [-0.038, +0.002] | 0.04 |
| balanced | -0.009 | [-0.022, +0.005] | 0.11 |
| accuracy | +0.001 | [-0.008, +0.012] | 0.59 |
| balanced_accuracy | -0.016 | [-0.037, +0.007] | 0.09 |
| ref_auc | -0.004 | [-0.011, +0.002] | 0.13 |
| recall_g0 | +0.016 ✱ | [+0.006, +0.026] | 1.00 |
| recall_g1 | -0.052 ✱ | [-0.099, -0.005] | 0.01 |
| recall_g2 | -0.047 ✱ | [-0.079, -0.016] | 0.00 |
| recall_g3 | -0.024 | [-0.100, +0.055] | 0.23 |
| recall_g4 | +0.027 | [-0.028, +0.080] | 0.79 |

✱ = 95% CI excludes zero.


## 5. Cumulative training exposure per grade (sampled images over all epochs)

| Seed | Epochs | 0 No DR | 1 Mild | 2 Moderate | 3 Severe | 4 PDR | Total |
|---|---|---|---|---|---|---|---|
| seed1337/fellow_head | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |
| seed2024/fellow_head | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |
| seed7/fellow_head | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |

Figures: confusion_<split>.png, referable_roc_<split>.png, exposure.png

