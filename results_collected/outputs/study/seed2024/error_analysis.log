# Error analysis: seed2024

Selected checkpoint, model decoder, on saved predictions. Lesion burden comes from the cached morphological lesion priors (not expert annotation); quality from the A1 quality gate.


# TEST (n = 5266 images)

QWK 0.7121 · accuracy 0.7704 · per-grade recall [0.914, 0.111, 0.439, 0.528, 0.549]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 3545 | 177 | 146 | 7 | 3 |
| 1 | 289 | 41 | 36 | 2 | 0 |

Grade-1 recall 0.111 (41/368); grade-1 precision 0.126 (325 predicted). Grade-1 called grade 0: 289; grade 0 called grade 1: 177.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.323 | 0.847 | 0.167 |
| 0.600 | 0.280 | 0.878 | 0.179 |
| 0.700 | 0.247 | 0.899 | 0.188 |
| 0.800 | 0.212 | 0.918 | 0.197 |
| 0.900 | 0.188 | 0.932 | 0.207 |
| 1.000 | 0.160 | 0.940 | 0.202 |
| 1.100 | 0.122 | 0.949 | 0.184 |
| 1.200 | 0.117 | 0.955 | 0.198 |
| 1.300 | 0.101 | 0.960 | 0.193 |
| 1.400 | 0.092 | 0.966 | 0.207 |
| 1.500 | 0.079 | 0.971 | 0.204 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.003 | 0.002 |
| burden_EX_H | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.632 | 0.659 | 0.648 | 0.814 | 0.790 | 0.787 |
| q_blur | 0.590 | 0.588 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.688 | 0.717 | 0.721 | 0.907 | 0.925 | 0.921 |
| q_gradability | 0.613 | 0.631 | 0.615 | 0.768 | 0.783 | 0.778 |
| q_artifact | 0.993 | 0.992 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.947 | 0.951 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=125, recall 0.528, precision 0.369 (179 predicted); called as {0: 12, 1: 3, 2: 37, 3: 66, 4: 7}
- **Grade 4**: n=113, recall 0.549, precision 0.705 (88 predicted); called as {0: 5, 2: 17, 3: 29, 4: 62}

Severe/PDR (grade ≥ 3) called below grade 3: **74 of 238** (31.1%); called grade 2: 54, grade 1: 3, grade 0: 17. Median P(grade ≥ 3) for these: 0.328.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.637 | 0.601 | 0.788 | 0.727 |
| q_blur | 0.547 | 0.510 | 1.000 | 0.916 |
| q_illumination | 0.722 | 0.631 | 0.928 | 0.902 |
| q_gradability | 0.547 | 0.549 | 0.746 | 0.798 |
| q_artifact | 0.994 | 0.997 | 1.000 | 1.000 |
| q_fov | 0.950 | 0.951 | 0.957 | 0.956 |

Review list for an ophthalmologist: `missed_severe_test.csv` (74 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 177 | 289 | 0.169 |
| 1↔2 | 36 | 104 | 0.051 |
| 2↔3 | 75 | 37 | 0.041 |
| 3↔4 | 7 | 29 | 0.013 |

Errors of two or more grades account for **72.7%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 2 → predicted 0: 244 images, **35.3%** of the QWK disagreement
- true 0 → predicted 2: 146 images, **21.1%** of the QWK disagreement
- true 1 → predicted 0: 289 images, **10.5%** of the QWK disagreement
- true 0 → predicted 1: 177 images, **6.4%** of the QWK disagreement
- true 3 → predicted 0: 12 images, **3.9%** of the QWK disagreement
- true 2 → predicted 1: 104 images, **3.8%** of the QWK disagreement
- true 4 → predicted 0: 5 images, **2.9%** of the QWK disagreement
- true 2 → predicted 3: 75 images, **2.7%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3550 | 0.704 | 0.777 | 0.923 | 0.089 | 0.422 | 0.617 | 0.567 | 0.622 | 0.963 |
| decision: enhance | 1705 | 0.729 | 0.759 | 0.897 | 0.158 | 0.476 | 0.372 | 0.528 | 0.673 | 0.938 |
| decision: retake | 11 | 0.174 | 0.364 | 0.600 | 0.000 | 0.333 | 0.000 | nan | 0.500 | 0.714 |
| score: low third | 1757 | 0.729 | 0.758 | 0.897 | 0.154 | 0.477 | 0.364 | 0.518 | 0.672 | 0.938 |
| score: middle third | 1754 | 0.729 | 0.781 | 0.917 | 0.102 | 0.442 | 0.559 | 0.538 | 0.667 | 0.961 |
| score: top third | 1755 | 0.672 | 0.773 | 0.928 | 0.079 | 0.400 | 0.660 | 0.667 | 0.580 | 0.964 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.0357 | 0.0545 | 0.0329 | 0.0146 | 0.0559 | 0.0481 | 0.3180 |

Reliability diagrams: `reliability_test.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 146 | 0.034 | 0.959 | 0.034 | 0.557 | 0.141 | 0.425 |
| true 2 → predicted 0 | 244 | 0.619 | 0.242 | 0.242 | 0.757 | 0.093 | 0.283 |
| true 0, correct | 3545 | 0.026 | 0.941 | 0.026 | 0.898 | 0.898 | 0.314 |
| true 2, correct | 343 | 0.869 | 0.082 | 0.093 | 0.573 | 0.573 | 0.347 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.4% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_test.csv` (390 images).

## 7. Cached lesion-burden priors vs grade

| prior | mean G0 | mean G1 | mean G2 | mean G3 | mean G4 | Spearman ρ with grade | AUROC for referable |
|---|---|---|---|---|---|---|---|
| burden_MA | 0.0005 | 0.0005 | 0.0005 | 0.0005 | 0.0005 | 0.0060 | 0.4947 |
| burden_HE | 0.0017 | 0.0017 | 0.0017 | 0.0017 | 0.0016 | -0.0181 | 0.4839 |
| burden_EX_H | 0.0005 | 0.0005 | 0.0005 | 0.0006 | 0.0006 | 0.0314 | 0.5238 |
| burden_EX_S | 0.0009 | 0.0009 | 0.0009 | 0.0009 | 0.0010 | 0.0421 | 0.5307 |
| burden_NV | 0.0010 | 0.0010 | 0.0011 | 0.0011 | 0.0012 | 0.0523 | 0.5469 |
| burden_ME | 0.0012 | 0.0012 | 0.0011 | 0.0010 | 0.0012 | -0.0671 | 0.4400 |

AUROC 0.5 and ρ ≈ 0 mean the prior carries no grade information.

## 8. Severe under-grading (true 3 → 2, true 4 → 2)

| case | n | median P(grade≥3) | fellow eye true ≥3 | fellow eye predicted ≥3 |
|---|---|---|---|---|
| true 3 → predicted 2 | 37 | 0.407 | 0.730 | 0.297 |
| true 4 → predicted 2 | 17 | 0.381 | 0.706 | 0.647 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 3 → predicted 2: accept 0.198 → enhance 0.465 (+0.268)
- true 1 → predicted 0: accept 0.837 → enhance 0.675 (-0.162)
- true 1 → predicted 2: accept 0.069 → enhance 0.158 (+0.089)
- true 2 → predicted 0: accept 0.327 → enhance 0.276 (-0.051)
- true 3 → predicted 0: accept 0.111 → enhance 0.070 (-0.041)
- true 2 → predicted 3: accept 0.106 → enhance 0.076 (-0.030)
- true 4 → predicted 0: accept 0.033 → enhance 0.057 (+0.023)
- true 2 → predicted 1: accept 0.127 → enhance 0.148 (+0.021)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.038 | 0.031 | 0.044 |
| P(pred 1 | true 0) | 0.046 | 0.039 | 0.053 |
| P(pred 0 | true 1) | 0.785 | 0.738 | 0.830 |
| P(pred 0 | true 2) | 0.312 | 0.279 | 0.347 |
| P(pred 2 | true 3) | 0.296 | 0.203 | 0.389 |
| P(pred 2 | true 4) | 0.150 | 0.087 | 0.223 |
| P(pred <3 | true ≥3) | 0.311 | 0.244 | 0.382 |


# VAL (n = 5267 images)

QWK 0.7253 · accuracy 0.7760 · per-grade recall [0.911, 0.136, 0.507, 0.398, 0.519]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 3533 | 200 | 138 | 3 | 5 |
| 1 | 284 | 50 | 34 | 0 | 1 |

Grade-1 recall 0.136 (50/369); grade-1 precision 0.144 (348 predicted). Grade-1 called grade 0: 284; grade 0 called grade 1: 200.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.350 | 0.833 | 0.166 |
| 0.600 | 0.301 | 0.872 | 0.183 |
| 0.700 | 0.252 | 0.895 | 0.186 |
| 0.800 | 0.222 | 0.915 | 0.200 |
| 0.900 | 0.176 | 0.931 | 0.195 |
| 1.000 | 0.157 | 0.941 | 0.202 |
| 1.100 | 0.130 | 0.949 | 0.197 |
| 1.200 | 0.111 | 0.956 | 0.192 |
| 1.300 | 0.095 | 0.962 | 0.193 |
| 1.400 | 0.087 | 0.968 | 0.203 |
| 1.500 | 0.062 | 0.974 | 0.184 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.625 | 0.667 | 0.651 | 0.752 | 0.801 | 0.784 |
| q_blur | 0.584 | 0.595 | 0.557 | 0.994 | 1.000 | 1.000 |
| q_illumination | 0.710 | 0.743 | 0.721 | 0.926 | 0.926 | 0.923 |
| q_gradability | 0.627 | 0.638 | 0.609 | 0.792 | 0.784 | 0.775 |
| q_artifact | 0.984 | 0.994 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.949 | 0.952 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=128, recall 0.398, precision 0.352 (145 predicted); called as {0: 9, 1: 3, 2: 51, 3: 51, 4: 14}
- **Grade 4**: n=104, recall 0.519, precision 0.643 (84 predicted); called as {0: 3, 1: 1, 2: 22, 3: 24, 4: 54}

Severe/PDR (grade ≥ 3) called below grade 3: **89 of 232** (38.4%); called grade 2: 73, grade 1: 4, grade 0: 12. Median P(grade ≥ 3) for these: 0.331.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.633 | 0.622 | 0.788 | 0.749 |
| q_blur | 0.496 | 0.518 | 1.000 | 0.937 |
| q_illumination | 0.709 | 0.639 | 0.916 | 0.907 |
| q_gradability | 0.561 | 0.563 | 0.734 | 0.785 |
| q_artifact | 0.997 | 0.984 | 1.000 | 1.000 |
| q_fov | 0.949 | 0.940 | 0.957 | 0.957 |

Review list for an ophthalmologist: `missed_severe_val.csv` (89 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 200 | 284 | 0.187 |
| 1↔2 | 34 | 94 | 0.050 |
| 2↔3 | 67 | 51 | 0.046 |
| 3↔4 | 14 | 24 | 0.015 |

Errors of two or more grades account for **70.3%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 2 → predicted 0: 217 images, **33.6%** of the QWK disagreement
- true 0 → predicted 2: 138 images, **21.4%** of the QWK disagreement
- true 1 → predicted 0: 284 images, **11.0%** of the QWK disagreement
- true 0 → predicted 1: 200 images, **7.7%** of the QWK disagreement
- true 2 → predicted 1: 94 images, **3.6%** of the QWK disagreement
- true 4 → predicted 2: 22 images, **3.4%** of the QWK disagreement
- true 3 → predicted 0: 9 images, **3.1%** of the QWK disagreement
- true 0 → predicted 4: 5 images, **3.1%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3628 | 0.736 | 0.798 | 0.929 | 0.115 | 0.548 | 0.393 | 0.525 | 0.698 | 0.966 |
| decision: enhance | 1603 | 0.706 | 0.734 | 0.875 | 0.185 | 0.427 | 0.429 | 0.526 | 0.643 | 0.943 |
| decision: retake | 36 | 0.532 | 0.472 | 0.526 | 0.000 | 0.556 | 0.000 | 0.400 | 0.688 | 0.600 |
| score: low third | 1756 | 0.702 | 0.733 | 0.872 | 0.184 | 0.435 | 0.426 | 0.512 | 0.646 | 0.940 |
| score: middle third | 1758 | 0.744 | 0.800 | 0.933 | 0.144 | 0.555 | 0.364 | 0.594 | 0.703 | 0.964 |
| score: top third | 1753 | 0.731 | 0.794 | 0.926 | 0.081 | 0.545 | 0.405 | 0.448 | 0.696 | 0.968 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.0386 | 0.0546 | 0.0344 | 0.0216 | 0.0549 | 0.0479 | 0.3103 |

Reliability diagrams: `reliability_val.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 138 | 0.036 | 0.884 | 0.036 | 0.559 | 0.153 | 0.391 |
| true 2 → predicted 0 | 217 | 0.618 | 0.267 | 0.272 | 0.783 | 0.082 | 0.369 |
| true 0, correct | 3533 | 0.025 | 0.945 | 0.025 | 0.894 | 0.894 | 0.284 |
| true 2, correct | 399 | 0.892 | 0.058 | 0.070 | 0.584 | 0.584 | 0.286 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.6% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_val.csv` (355 images).

## 7. Cached lesion-burden priors vs grade

| prior | mean G0 | mean G1 | mean G2 | mean G3 | mean G4 | Spearman ρ with grade | AUROC for referable |
|---|---|---|---|---|---|---|---|
| burden_MA | 0.0005 | 0.0005 | 0.0005 | 0.0005 | 0.0005 | 0.0046 | 0.5022 |
| burden_HE | 0.0017 | 0.0017 | 0.0016 | 0.0016 | 0.0015 | -0.0394 | 0.4680 |
| burden_EX_H | 0.0005 | 0.0005 | 0.0005 | 0.0006 | 0.0006 | 0.0602 | 0.5347 |
| burden_EX_S | 0.0009 | 0.0009 | 0.0009 | 0.0010 | 0.0012 | 0.0662 | 0.5465 |
| burden_NV | 0.0010 | 0.0010 | 0.0011 | 0.0012 | 0.0013 | 0.0700 | 0.5566 |
| burden_ME | 0.0012 | 0.0011 | 0.0011 | 0.0010 | 0.0012 | -0.0671 | 0.4482 |

AUROC 0.5 and ρ ≈ 0 mean the prior carries no grade information.

## 8. Severe under-grading (true 3 → 2, true 4 → 2)

| case | n | median P(grade≥3) | fellow eye true ≥3 | fellow eye predicted ≥3 |
|---|---|---|---|---|
| true 3 → predicted 2 | 51 | 0.377 | 0.745 | 0.235 |
| true 4 → predicted 2 | 22 | 0.305 | 0.591 | 0.409 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.812 → enhance 0.676 (-0.136)
- true 1 → predicted 2: accept 0.069 → enhance 0.139 (+0.070)
- true 3 → predicted 4: accept 0.131 → enhance 0.071 (-0.060)
- true 3 → predicted 2: accept 0.369 → enhance 0.429 (+0.060)
- true 2 → predicted 1: accept 0.098 → enhance 0.154 (+0.056)
- true 4 → predicted 3: accept 0.213 → enhance 0.263 (+0.050)
- true 4 → predicted 0: accept 0.049 → enhance 0.000 (-0.049)
- true 3 → predicted 0: accept 0.083 → enhance 0.048 (-0.036)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.036 | 0.029 | 0.042 |
| P(pred 1 | true 0) | 0.052 | 0.044 | 0.060 |
| P(pred 0 | true 1) | 0.770 | 0.723 | 0.813 |
| P(pred 0 | true 2) | 0.276 | 0.241 | 0.310 |
| P(pred 2 | true 3) | 0.398 | 0.301 | 0.496 |
| P(pred 2 | true 4) | 0.212 | 0.131 | 0.303 |
| P(pred <3 | true ≥3) | 0.384 | 0.309 | 0.460 |

