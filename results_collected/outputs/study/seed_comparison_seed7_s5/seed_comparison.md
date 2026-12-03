# Seed comparison: seed7 vs seed7_s5_avg vs seed7_s5_best

Each seed's SELECTED checkpoint, scored with its own (model) decoder on identical images. Per-epoch checkpoints are not saved, so these are final-model comparisons. Bootstrap CIs resample patients (both eyes together); paired differences use the same resamples for every seed (1000 draws). Balanced = 0.6·QWK + 0.4·macro-F1.


## VAL  (n = 5267 images, 2634 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed7**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3534 | 208 | 129 | 2 | 6 | 3879 |
| 1 | 286 | 45 | 37 | 0 | 1 | 369 |
| 2 | 226 | 114 | 340 | 99 | 8 | 787 |
| 3 | 9 | 4 | 42 | 64 | 9 | 128 |
| 4 | 2 | 1 | 20 | 28 | 53 | 104 |

**seed7_s5_avg**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 2693 | 869 | 300 | 11 | 6 | 3879 |
| 1 | 183 | 117 | 66 | 2 | 1 | 369 |
| 2 | 90 | 152 | 350 | 173 | 22 | 787 |
| 3 | 4 | 4 | 21 | 75 | 24 | 128 |
| 4 | 0 | 1 | 11 | 35 | 57 | 104 |

**seed7_s5_best**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 2896 | 707 | 261 | 9 | 6 | 3879 |
| 1 | 207 | 104 | 56 | 1 | 1 | 369 |
| 2 | 114 | 156 | 339 | 164 | 14 | 787 |
| 3 | 6 | 2 | 24 | 78 | 18 | 128 |
| 4 | 1 | 0 | 14 | 33 | 56 | 104 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed7 predicted | seed7 P | seed7 R | seed7 F1 | seed7_s5_avg predicted | seed7_s5_avg P | seed7_s5_avg R | seed7_s5_avg F1 | seed7_s5_best predicted | seed7_s5_best P | seed7_s5_best R | seed7_s5_best F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 3879 | 4057 | 0.871 | 0.911 | 0.891 | 2970 | 0.907 | 0.694 | 0.786 | 3224 | 0.898 | 0.747 | 0.815 |
| 1 Mild | 369 | 372 | 0.121 | 0.122 | 0.121 | 1143 | 0.102 | 0.317 | 0.155 | 969 | 0.107 | 0.282 | 0.155 |
| 2 Moderate | 787 | 568 | 0.599 | 0.432 | 0.502 | 748 | 0.468 | 0.445 | 0.456 | 694 | 0.488 | 0.431 | 0.458 |
| 3 Severe | 128 | 193 | 0.332 | 0.500 | 0.399 | 296 | 0.253 | 0.586 | 0.354 | 285 | 0.274 | 0.609 | 0.378 |
| 4 PDR | 104 | 77 | 0.688 | 0.510 | 0.586 | 110 | 0.518 | 0.548 | 0.533 | 95 | 0.589 | 0.538 | 0.563 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed7 | 0.0368 | 0.0264 | 0.0555 | 0.0353 | 0.0167 | 0.0182 | 0.0061 | 0.0311 | 0.3149 |
| seed7_s5_avg | 0.1339 | 0.0964 | 0.2408 | 0.1050 | 0.0834 | 0.0351 | 0.0175 | 0.0486 | 0.3952 |
| seed7_s5_best | 0.1256 | 0.0836 | 0.2088 | 0.0973 | 0.0663 | 0.0312 | 0.0142 | 0.0461 | 0.3716 |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed7 | 0.9056 | 0.690 | 0.465 | 0.768 | 0.651 / 0.959 |
| seed7_s5_avg | 0.9056 | 0.692 | 0.500 | 0.765 | 0.754 / 0.909 |
| seed7_s5_best | 0.9046 | 0.683 | 0.468 | 0.768 | 0.726 / 0.921 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed7 | seed7_s5_avg | seed7_s5_best |
|---|---|---|---|
| qwk | 0.723 [0.695, 0.749] | 0.676 [0.649, 0.701] | 0.689 [0.662, 0.714] |
| macro_f1 | 0.500 [0.471, 0.525] | 0.457 [0.431, 0.480] | 0.474 [0.447, 0.498] |
| balanced | 0.634 [0.610, 0.655] | 0.588 [0.565, 0.609] | 0.603 [0.580, 0.625] |
| accuracy | 0.766 [0.752, 0.780] | 0.625 [0.609, 0.641] | 0.659 [0.644, 0.675] |
| balanced_accuracy | 0.495 [0.464, 0.524] | 0.518 [0.488, 0.548] | 0.521 [0.492, 0.552] |
| ref_auc | 0.906 [0.891, 0.918] | 0.906 [0.893, 0.918] | 0.905 [0.892, 0.918] |
| recall_g0 | 0.911 [0.901, 0.921] | 0.694 [0.677, 0.712] | 0.747 [0.730, 0.762] |
| recall_g1 | 0.122 [0.090, 0.158] | 0.317 [0.269, 0.367] | 0.282 [0.234, 0.331] |
| recall_g2 | 0.432 [0.395, 0.469] | 0.445 [0.406, 0.483] | 0.431 [0.394, 0.468] |
| recall_g3 | 0.500 [0.401, 0.593] | 0.586 [0.491, 0.677] | 0.609 [0.509, 0.696] |
| recall_g4 | 0.510 [0.402, 0.622] | 0.548 [0.432, 0.655] | 0.538 [0.429, 0.646] |

**Paired difference seed7_s5_avg - seed7** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.047 ✱ | [-0.062, -0.033] | 0.00 |
| macro_f1 | -0.043 ✱ | [-0.065, -0.022] | 0.00 |
| balanced | -0.046 ✱ | [-0.059, -0.032] | 0.00 |
| accuracy | -0.141 ✱ | [-0.155, -0.128] | 0.00 |
| balanced_accuracy | +0.023 | [-0.003, +0.048] | 0.96 |
| ref_auc | +0.000 | [-0.003, +0.003] | 0.49 |
| recall_g0 | -0.217 ✱ | [-0.232, -0.202] | 0.00 |
| recall_g1 | +0.195 ✱ | [+0.141, +0.252] | 1.00 |
| recall_g2 | +0.013 | [-0.021, +0.045] | 0.76 |
| recall_g3 | +0.086 | [-0.016, +0.190] | 0.93 |
| recall_g4 | +0.038 | [-0.009, +0.085] | 0.93 |

**Paired difference seed7_s5_best - seed7** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.035 ✱ | [-0.047, -0.021] | 0.00 |
| macro_f1 | -0.026 ✱ | [-0.046, -0.007] | 0.01 |
| balanced | -0.031 ✱ | [-0.043, -0.018] | 0.00 |
| accuracy | -0.107 ✱ | [-0.118, -0.096] | 0.00 |
| balanced_accuracy | +0.026 ✱ | [+0.003, +0.049] | 0.98 |
| ref_auc | -0.001 | [-0.004, +0.003] | 0.28 |
| recall_g0 | -0.164 ✱ | [-0.178, -0.152] | 0.00 |
| recall_g1 | +0.160 ✱ | [+0.113, +0.204] | 1.00 |
| recall_g2 | -0.001 | [-0.032, +0.028] | 0.46 |
| recall_g3 | +0.109 ✱ | [+0.013, +0.205] | 0.98 |
| recall_g4 | +0.029 | [-0.011, +0.073] | 0.86 |

**Paired difference seed7_s5_best - seed7_s5_avg** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.013 ✱ | [+0.006, +0.019] | 1.00 |
| macro_f1 | +0.017 ✱ | [+0.007, +0.028] | 1.00 |
| balanced | +0.015 ✱ | [+0.009, +0.020] | 1.00 |
| accuracy | +0.034 ✱ | [+0.028, +0.041] | 1.00 |
| balanced_accuracy | +0.003 | [-0.010, +0.017] | 0.69 |
| ref_auc | -0.001 | [-0.002, +0.000] | 0.04 |
| recall_g0 | +0.052 ✱ | [+0.045, +0.060] | 1.00 |
| recall_g1 | -0.035 ✱ | [-0.065, -0.008] | 0.01 |
| recall_g2 | -0.014 | [-0.029, +0.001] | 0.04 |
| recall_g3 | +0.023 | [-0.024, +0.071] | 0.79 |
| recall_g4 | -0.010 | [-0.044, +0.020] | 0.18 |

✱ = 95% CI excludes zero.


## TEST  (n = 5266 images, 2634 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed7**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 3504 | 213 | 151 | 6 | 4 | 3878 |
| 1 | 288 | 48 | 29 | 3 | 0 | 368 |
| 2 | 256 | 113 | 309 | 90 | 14 | 782 |
| 3 | 10 | 6 | 33 | 72 | 4 | 125 |
| 4 | 5 | 0 | 18 | 28 | 62 | 113 |

**seed7_s5_avg**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 2778 | 778 | 304 | 11 | 7 | 3878 |
| 1 | 197 | 97 | 67 | 7 | 0 | 368 |
| 2 | 100 | 175 | 316 | 157 | 34 | 782 |
| 3 | 2 | 9 | 20 | 66 | 28 | 125 |
| 4 | 3 | 2 | 7 | 24 | 77 | 113 |

**seed7_s5_best**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 2968 | 637 | 258 | 8 | 7 | 3878 |
| 1 | 213 | 91 | 59 | 5 | 0 | 368 |
| 2 | 129 | 175 | 306 | 146 | 26 | 782 |
| 3 | 3 | 9 | 22 | 72 | 19 | 125 |
| 4 | 3 | 2 | 11 | 25 | 72 | 113 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed7 predicted | seed7 P | seed7 R | seed7 F1 | seed7_s5_avg predicted | seed7_s5_avg P | seed7_s5_avg R | seed7_s5_avg F1 | seed7_s5_best predicted | seed7_s5_best P | seed7_s5_best R | seed7_s5_best F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 3878 | 4063 | 0.862 | 0.904 | 0.883 | 3080 | 0.902 | 0.716 | 0.799 | 3316 | 0.895 | 0.765 | 0.825 |
| 1 Mild | 368 | 380 | 0.126 | 0.130 | 0.128 | 1061 | 0.091 | 0.264 | 0.136 | 914 | 0.100 | 0.247 | 0.142 |
| 2 Moderate | 782 | 540 | 0.572 | 0.395 | 0.467 | 714 | 0.443 | 0.404 | 0.422 | 656 | 0.466 | 0.391 | 0.426 |
| 3 Severe | 125 | 199 | 0.362 | 0.576 | 0.444 | 265 | 0.249 | 0.528 | 0.338 | 256 | 0.281 | 0.576 | 0.378 |
| 4 PDR | 113 | 84 | 0.738 | 0.549 | 0.629 | 146 | 0.527 | 0.681 | 0.595 | 124 | 0.581 | 0.637 | 0.608 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed7 | 0.0342 | 0.0265 | 0.0577 | 0.0381 | 0.0122 | 0.0181 | 0.0064 | 0.0242 | 0.3253 |
| seed7_s5_avg | 0.1268 | 0.0939 | 0.2344 | 0.1042 | 0.0787 | 0.0337 | 0.0186 | 0.0452 | 0.3970 |
| seed7_s5_best | 0.1182 | 0.0811 | 0.2024 | 0.0963 | 0.0617 | 0.0299 | 0.0150 | 0.0379 | 0.3744 |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed7 | 0.8938 | 0.659 | 0.470 | 0.721 | 0.618 / 0.955 |
| seed7_s5_avg | 0.8981 | 0.696 | 0.523 | 0.723 | 0.715 / 0.907 |
| seed7_s5_best | 0.8979 | 0.699 | 0.512 | 0.722 | 0.685 / 0.921 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed7 | seed7_s5_avg | seed7_s5_best |
|---|---|---|---|
| qwk | 0.700 [0.672, 0.728] | 0.675 [0.648, 0.700] | 0.686 [0.660, 0.712] |
| macro_f1 | 0.510 [0.479, 0.538] | 0.458 [0.432, 0.480] | 0.476 [0.449, 0.500] |
| balanced | 0.624 [0.599, 0.647] | 0.588 [0.566, 0.609] | 0.602 [0.579, 0.623] |
| accuracy | 0.759 [0.745, 0.771] | 0.633 [0.620, 0.648] | 0.666 [0.653, 0.680] |
| balanced_accuracy | 0.511 [0.477, 0.540] | 0.519 [0.487, 0.550] | 0.523 [0.494, 0.556] |
| ref_auc | 0.894 [0.880, 0.906] | 0.898 [0.885, 0.910] | 0.898 [0.885, 0.910] |
| recall_g0 | 0.904 [0.893, 0.914] | 0.716 [0.701, 0.732] | 0.765 [0.751, 0.781] |
| recall_g1 | 0.130 [0.096, 0.166] | 0.264 [0.220, 0.307] | 0.247 [0.199, 0.294] |
| recall_g2 | 0.395 [0.360, 0.430] | 0.404 [0.368, 0.439] | 0.391 [0.357, 0.424] |
| recall_g3 | 0.576 [0.478, 0.672] | 0.528 [0.425, 0.627] | 0.576 [0.471, 0.674] |
| recall_g4 | 0.549 [0.435, 0.659] | 0.681 [0.578, 0.781] | 0.637 [0.527, 0.738] |

**Paired difference seed7_s5_avg - seed7** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.026 ✱ | [-0.040, -0.010] | 0.00 |
| macro_f1 | -0.052 ✱ | [-0.076, -0.025] | 0.00 |
| balanced | -0.036 ✱ | [-0.051, -0.020] | 0.00 |
| accuracy | -0.126 ✱ | [-0.138, -0.113] | 0.00 |
| balanced_accuracy | +0.008 | [-0.019, +0.038] | 0.72 |
| ref_auc | +0.004 ✱ | [+0.001, +0.008] | 0.99 |
| recall_g0 | -0.187 ✱ | [-0.201, -0.174] | 0.00 |
| recall_g1 | +0.133 ✱ | [+0.077, +0.190] | 1.00 |
| recall_g2 | +0.009 | [-0.026, +0.044] | 0.68 |
| recall_g3 | -0.048 | [-0.157, +0.068] | 0.20 |
| recall_g4 | +0.133 ✱ | [+0.069, +0.209] | 1.00 |

**Paired difference seed7_s5_best - seed7** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.014 ✱ | [-0.027, -0.001] | 0.02 |
| macro_f1 | -0.035 ✱ | [-0.055, -0.012] | 0.00 |
| balanced | -0.022 ✱ | [-0.035, -0.008] | 0.00 |
| accuracy | -0.092 ✱ | [-0.103, -0.081] | 0.00 |
| balanced_accuracy | +0.013 | [-0.010, +0.039] | 0.84 |
| ref_auc | +0.004 ✱ | [+0.001, +0.008] | 0.99 |
| recall_g0 | -0.138 ✱ | [-0.150, -0.127] | 0.00 |
| recall_g1 | +0.117 ✱ | [+0.068, +0.165] | 1.00 |
| recall_g2 | -0.004 | [-0.033, +0.026] | 0.39 |
| recall_g3 | +0.000 | [-0.096, +0.090] | 0.47 |
| recall_g4 | +0.088 ✱ | [+0.034, +0.158] | 1.00 |

**Paired difference seed7_s5_best - seed7_s5_avg** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.012 ✱ | [+0.005, +0.017] | 1.00 |
| macro_f1 | +0.018 ✱ | [+0.007, +0.030] | 1.00 |
| balanced | +0.014 ✱ | [+0.007, +0.021] | 1.00 |
| accuracy | +0.033 ✱ | [+0.027, +0.040] | 1.00 |
| balanced_accuracy | +0.005 | [-0.009, +0.019] | 0.72 |
| ref_auc | -0.000 | [-0.001, +0.001] | 0.40 |
| recall_g0 | +0.049 ✱ | [+0.042, +0.056] | 1.00 |
| recall_g1 | -0.016 | [-0.042, +0.011] | 0.10 |
| recall_g2 | -0.013 | [-0.032, +0.005] | 0.07 |
| recall_g3 | +0.048 | [-0.000, +0.102] | 0.95 |
| recall_g4 | -0.044 ✱ | [-0.083, -0.009] | 0.00 |

✱ = 95% CI excludes zero.


## EXTERNAL  (n = 2999 images, 1918 patients)

### 1. Confusion matrices (rows = true grade, columns = predicted)

**seed7**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 487 | 11 | 3 | 1 | 2 | 504 |
| 1 | 677 | 10 | 13 | 0 | 1 | 701 |
| 2 | 404 | 42 | 96 | 27 | 14 | 583 |
| 3 | 171 | 35 | 173 | 174 | 79 | 632 |
| 4 | 40 | 10 | 75 | 229 | 225 | 579 |

**seed7_s5_avg**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 425 | 62 | 13 | 2 | 2 | 504 |
| 1 | 550 | 113 | 36 | 2 | 0 | 701 |
| 2 | 260 | 111 | 126 | 62 | 24 | 583 |
| 3 | 95 | 57 | 129 | 229 | 122 | 632 |
| 4 | 13 | 22 | 42 | 195 | 307 | 579 |

**seed7_s5_best**

| true \ pred | 0 | 1 | 2 | 3 | 4 | support |
|---|---|---|---|---|---|---|
| 0 | 431 | 57 | 13 | 1 | 2 | 504 |
| 1 | 560 | 103 | 36 | 2 | 0 | 701 |
| 2 | 265 | 113 | 124 | 62 | 19 | 583 |
| 3 | 105 | 54 | 130 | 242 | 101 | 632 |
| 4 | 13 | 22 | 49 | 217 | 278 | 579 |

### 2. Per-grade precision / recall / F1 (support = true count)

| Grade | Support | seed7 predicted | seed7 P | seed7 R | seed7 F1 | seed7_s5_avg predicted | seed7_s5_avg P | seed7_s5_avg R | seed7_s5_avg F1 | seed7_s5_best predicted | seed7_s5_best P | seed7_s5_best R | seed7_s5_best F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 No DR | 504 | 1779 | 0.274 | 0.966 | 0.427 | 1343 | 0.316 | 0.843 | 0.460 | 1374 | 0.314 | 0.855 | 0.459 |
| 1 Mild | 701 | 108 | 0.093 | 0.014 | 0.025 | 365 | 0.310 | 0.161 | 0.212 | 349 | 0.295 | 0.147 | 0.196 |
| 2 Moderate | 583 | 360 | 0.267 | 0.165 | 0.204 | 346 | 0.364 | 0.216 | 0.271 | 352 | 0.352 | 0.213 | 0.265 |
| 3 Severe | 632 | 431 | 0.404 | 0.275 | 0.327 | 490 | 0.467 | 0.362 | 0.408 | 524 | 0.462 | 0.383 | 0.419 |
| 4 PDR | 579 | 321 | 0.701 | 0.389 | 0.500 | 455 | 0.675 | 0.530 | 0.594 | 400 | 0.695 | 0.480 | 0.568 |

### 3. Calibration error (15-bin ECE; lower is better)

Per-grade and macro ECE are computed from the saved probabilities, which are taken BEFORE the temperature calibrator. The last two columns are the model's reported calibrated top-label ECE and Brier score from its evaluation file.

| | ece_top_label (uncal.) | ece_macro_ovr (uncal.) | ece_g0 (uncal.) | ece_g1 (uncal.) | ece_g2 (uncal.) | ece_g3 (uncal.) | ece_g4 (uncal.) | ECE calibrated (reported) | Brier calibrated (reported) |
|---|---|---|---|---|---|---|---|---|---|
| seed7 | 0.4155 | 0.1843 | 0.3830 | 0.1826 | 0.1546 | 0.1109 | 0.0903 | 0.4277 | 1.0303 |
| seed7_s5_avg | 0.2229 | 0.1053 | 0.2149 | 0.1136 | 0.0646 | 0.0814 | 0.0521 | 0.3051 | 0.8519 |
| seed7_s5_best | 0.2373 | 0.1121 | 0.2291 | 0.1172 | 0.0739 | 0.0808 | 0.0595 | 0.3161 | 0.8698 |

### 4. Referable DR (grade ≥ 2): recall vs specificity

| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |
|---|---|---|---|---|---|
| seed7 | 0.8745 | 0.520 | 0.305 | 0.726 | 0.609 / 0.983 |
| seed7_s5_avg | 0.8830 | 0.527 | 0.344 | 0.747 | 0.689 / 0.954 |
| seed7_s5_best | 0.8773 | 0.500 | 0.311 | 0.737 | 0.681 / 0.955 |

### 6. Patient-level bootstrap 95% CIs

| Metric | seed7 | seed7_s5_avg | seed7_s5_best |
|---|---|---|---|
| qwk | 0.614 [0.590, 0.639] | 0.698 [0.676, 0.720] | 0.689 [0.667, 0.712] |
| macro_f1 | 0.296 [0.280, 0.313] | 0.389 [0.371, 0.407] | 0.381 [0.363, 0.398] |
| balanced | 0.487 [0.469, 0.506] | 0.574 [0.557, 0.592] | 0.566 [0.549, 0.583] |
| accuracy | 0.331 [0.312, 0.350] | 0.400 [0.381, 0.420] | 0.393 [0.374, 0.412] |
| balanced_accuracy | 0.362 [0.348, 0.376] | 0.423 [0.406, 0.439] | 0.416 [0.400, 0.431] |
| ref_auc | 0.874 [0.860, 0.889] | 0.883 [0.869, 0.895] | 0.877 [0.864, 0.890] |
| recall_g0 | 0.966 [0.951, 0.981] | 0.843 [0.808, 0.876] | 0.855 [0.820, 0.887] |
| recall_g1 | 0.014 [0.007, 0.024] | 0.161 [0.132, 0.189] | 0.147 [0.119, 0.175] |
| recall_g2 | 0.165 [0.136, 0.198] | 0.216 [0.180, 0.254] | 0.213 [0.180, 0.249] |
| recall_g3 | 0.275 [0.236, 0.314] | 0.362 [0.320, 0.401] | 0.383 [0.339, 0.422] |
| recall_g4 | 0.389 [0.346, 0.430] | 0.530 [0.483, 0.576] | 0.480 [0.436, 0.526] |

**Paired difference seed7_s5_avg - seed7** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.084 ✱ | [+0.074, +0.094] | 1.00 |
| macro_f1 | +0.093 ✱ | [+0.075, +0.110] | 1.00 |
| balanced | +0.087 ✱ | [+0.077, +0.098] | 1.00 |
| accuracy | +0.069 ✱ | [+0.054, +0.085] | 1.00 |
| balanced_accuracy | +0.061 ✱ | [+0.045, +0.076] | 1.00 |
| ref_auc | +0.009 ✱ | [+0.005, +0.012] | 1.00 |
| recall_g0 | -0.123 ✱ | [-0.155, -0.095] | 0.00 |
| recall_g1 | +0.147 ✱ | [+0.115, +0.176] | 1.00 |
| recall_g2 | +0.051 ✱ | [+0.011, +0.087] | 0.99 |
| recall_g3 | +0.087 ✱ | [+0.049, +0.128] | 1.00 |
| recall_g4 | +0.142 ✱ | [+0.111, +0.174] | 1.00 |

**Paired difference seed7_s5_best - seed7** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | +0.075 ✱ | [+0.066, +0.084] | 1.00 |
| macro_f1 | +0.085 ✱ | [+0.068, +0.102] | 1.00 |
| balanced | +0.079 ✱ | [+0.069, +0.089] | 1.00 |
| accuracy | +0.062 ✱ | [+0.047, +0.077] | 1.00 |
| balanced_accuracy | +0.054 ✱ | [+0.040, +0.068] | 1.00 |
| ref_auc | +0.003 | [-0.001, +0.006] | 0.94 |
| recall_g0 | -0.111 ✱ | [-0.143, -0.084] | 0.00 |
| recall_g1 | +0.133 ✱ | [+0.102, +0.161] | 1.00 |
| recall_g2 | +0.048 ✱ | [+0.010, +0.083] | 0.99 |
| recall_g3 | +0.108 ✱ | [+0.075, +0.145] | 1.00 |
| recall_g4 | +0.092 ✱ | [+0.064, +0.117] | 1.00 |

**Paired difference seed7_s5_best - seed7_s5_avg** (same patients; P(diff > 0) across resamples)

| Metric | Difference | 95% CI | P(>0) |
|---|---|---|---|
| qwk | -0.009 ✱ | [-0.013, -0.006] | 0.00 |
| macro_f1 | -0.008 | [-0.015, +0.000] | 0.03 |
| balanced | -0.009 ✱ | [-0.013, -0.004] | 0.00 |
| accuracy | -0.007 ✱ | [-0.014, -0.000] | 0.02 |
| balanced_accuracy | -0.007 ✱ | [-0.013, -0.000] | 0.02 |
| ref_auc | -0.006 ✱ | [-0.007, -0.004] | 0.00 |
| recall_g0 | +0.012 ✱ | [+0.002, +0.026] | 0.98 |
| recall_g1 | -0.014 ✱ | [-0.027, -0.003] | 0.00 |
| recall_g2 | -0.003 | [-0.017, +0.009] | 0.27 |
| recall_g3 | +0.021 ✱ | [+0.003, +0.039] | 0.99 |
| recall_g4 | -0.050 ✱ | [-0.070, -0.031] | 0.00 |

✱ = 95% CI excludes zero.


## 5. Cumulative training exposure per grade (sampled images over all epochs)

| Seed | Epochs | 0 No DR | 1 Mild | 2 Moderate | 3 Severe | 4 PDR | Total |
|---|---|---|---|---|---|---|---|
| seed7 | 45 | 137,445 (50.9%) | 37,712 (14.0%) | 62,514 (23.2%) | 18,277 (6.8%) | 14,052 (5.2%) | 270,000 |
| seed7_s5_avg | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |
| seed7_s5_best | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 |

Figures: confusion_<split>.png, referable_roc_<split>.png, exposure.png

