# Error analysis: seed7

Selected checkpoint, model decoder, on saved predictions. Lesion burden comes from the cached morphological lesion priors (not expert annotation); quality from the A1 quality gate.


# TEST (n = 5266 images)

QWK 0.7001 · accuracy 0.7586 · per-grade recall [0.904, 0.13, 0.395, 0.576, 0.549]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 3504 | 213 | 151 | 6 | 4 |
| 1 | 288 | 48 | 29 | 3 | 0 |

Grade-1 recall 0.130 (48/368); grade-1 precision 0.126 (380 predicted). Grade-1 called grade 0: 288; grade 0 called grade 1: 213.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.359 | 0.822 | 0.161 |
| 0.600 | 0.293 | 0.861 | 0.167 |
| 0.700 | 0.242 | 0.885 | 0.167 |
| 0.800 | 0.215 | 0.907 | 0.179 |
| 0.900 | 0.190 | 0.922 | 0.188 |
| 1.000 | 0.158 | 0.936 | 0.190 |
| 1.100 | 0.130 | 0.945 | 0.183 |
| 1.200 | 0.106 | 0.951 | 0.170 |
| 1.300 | 0.087 | 0.959 | 0.167 |
| 1.400 | 0.073 | 0.967 | 0.174 |
| 1.500 | 0.065 | 0.973 | 0.188 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.003 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.628 | 0.660 | 0.648 | 0.791 | 0.803 | 0.787 |
| q_blur | 0.558 | 0.597 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.703 | 0.713 | 0.721 | 0.917 | 0.923 | 0.921 |
| q_gradability | 0.619 | 0.630 | 0.615 | 0.769 | 0.780 | 0.778 |
| q_artifact | 0.993 | 0.993 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.950 | 0.951 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=125, recall 0.576, precision 0.362 (199 predicted); called as {0: 10, 1: 6, 2: 33, 3: 72, 4: 4}
- **Grade 4**: n=113, recall 0.549, precision 0.738 (84 predicted); called as {0: 5, 2: 18, 3: 28, 4: 62}

Severe/PDR (grade ≥ 3) called below grade 3: **72 of 238** (30.3%); called grade 2: 51, grade 1: 6, grade 0: 15. Median P(grade ≥ 3) for these: 0.262.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.633 | 0.609 | 0.787 | 0.728 |
| q_blur | 0.542 | 0.522 | 1.000 | 0.932 |
| q_illumination | 0.725 | 0.620 | 0.931 | 0.902 |
| q_gradability | 0.544 | 0.556 | 0.740 | 0.798 |
| q_artifact | 0.995 | 0.996 | 1.000 | 1.000 |
| q_fov | 0.952 | 0.946 | 0.957 | 0.957 |

Review list for an ophthalmologist: `missed_severe_test.csv` (72 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 213 | 288 | 0.174 |
| 1↔2 | 29 | 113 | 0.049 |
| 2↔3 | 90 | 33 | 0.043 |
| 3↔4 | 4 | 28 | 0.011 |

Errors of two or more grades account for **72.3%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 2 → predicted 0: 256 images, **35.6%** of the QWK disagreement
- true 0 → predicted 2: 151 images, **21.0%** of the QWK disagreement
- true 1 → predicted 0: 288 images, **10.0%** of the QWK disagreement
- true 0 → predicted 1: 213 images, **7.4%** of the QWK disagreement
- true 2 → predicted 1: 113 images, **3.9%** of the QWK disagreement
- true 3 → predicted 0: 10 images, **3.1%** of the QWK disagreement
- true 2 → predicted 3: 90 images, **3.1%** of the QWK disagreement
- true 4 → predicted 0: 5 images, **2.8%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3550 | 0.693 | 0.769 | 0.917 | 0.106 | 0.386 | 0.617 | 0.567 | 0.604 | 0.959 |
| decision: enhance | 1705 | 0.714 | 0.741 | 0.877 | 0.183 | 0.416 | 0.512 | 0.528 | 0.645 | 0.947 |
| decision: retake | 11 | 0.091 | 0.273 | 0.400 | 0.000 | 0.333 | 0.000 | nan | 0.500 | 0.429 |
| score: low third | 1757 | 0.712 | 0.739 | 0.876 | 0.179 | 0.419 | 0.500 | 0.518 | 0.644 | 0.944 |
| score: middle third | 1754 | 0.730 | 0.771 | 0.914 | 0.110 | 0.380 | 0.588 | 0.513 | 0.648 | 0.962 |
| score: top third | 1755 | 0.651 | 0.766 | 0.920 | 0.102 | 0.386 | 0.638 | 0.722 | 0.562 | 0.957 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.0406 | 0.0616 | 0.0377 | 0.0119 | 0.0551 | 0.0496 | 0.3262 |

Reliability diagrams: `reliability_test.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 151 | 0.046 | 0.947 | 0.046 | 0.544 | 0.154 | 0.351 |
| true 2 → predicted 0 | 256 | 0.625 | 0.234 | 0.238 | 0.753 | 0.097 | 0.293 |
| true 0, correct | 3504 | 0.026 | 0.942 | 0.026 | 0.886 | 0.886 | 0.310 |
| true 2, correct | 309 | 0.893 | 0.068 | 0.081 | 0.566 | 0.566 | 0.337 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.4% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_test.csv` (407 images).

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
| true 3 → predicted 2 | 33 | 0.365 | 0.727 | 0.364 |
| true 4 → predicted 2 | 18 | 0.318 | 0.833 | 0.500 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.825 → enhance 0.700 (-0.125)
- true 3 → predicted 2: accept 0.222 → enhance 0.326 (+0.103)
- true 3 → predicted 1: accept 0.025 → enhance 0.093 (+0.068)
- true 3 → predicted 0: accept 0.099 → enhance 0.047 (-0.052)
- true 2 → predicted 0: accept 0.340 → enhance 0.300 (-0.040)
- true 1 → predicted 2: accept 0.065 → enhance 0.100 (+0.035)
- true 4 → predicted 3: accept 0.233 → enhance 0.264 (+0.031)
- true 0 → predicted 1: accept 0.045 → enhance 0.076 (+0.031)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.039 | 0.032 | 0.045 |
| P(pred 1 | true 0) | 0.055 | 0.047 | 0.063 |
| P(pred 0 | true 1) | 0.783 | 0.735 | 0.828 |
| P(pred 0 | true 2) | 0.327 | 0.295 | 0.364 |
| P(pred 2 | true 3) | 0.264 | 0.180 | 0.351 |
| P(pred 2 | true 4) | 0.159 | 0.088 | 0.241 |
| P(pred <3 | true ≥3) | 0.303 | 0.236 | 0.370 |


# VAL (n = 5267 images)

QWK 0.7232 · accuracy 0.7663 · per-grade recall [0.911, 0.122, 0.432, 0.5, 0.51]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 3534 | 208 | 129 | 2 | 6 |
| 1 | 286 | 45 | 37 | 0 | 1 |

Grade-1 recall 0.122 (45/369); grade-1 precision 0.121 (372 predicted). Grade-1 called grade 0: 286; grade 0 called grade 1: 208.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.358 | 0.817 | 0.157 |
| 0.600 | 0.282 | 0.861 | 0.161 |
| 0.700 | 0.247 | 0.893 | 0.180 |
| 0.800 | 0.222 | 0.915 | 0.200 |
| 0.900 | 0.184 | 0.929 | 0.199 |
| 1.000 | 0.160 | 0.937 | 0.193 |
| 1.100 | 0.136 | 0.948 | 0.198 |
| 1.200 | 0.114 | 0.958 | 0.204 |
| 1.300 | 0.103 | 0.965 | 0.217 |
| 1.400 | 0.095 | 0.971 | 0.238 |
| 1.500 | 0.070 | 0.975 | 0.213 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.624 | 0.667 | 0.651 | 0.750 | 0.801 | 0.784 |
| q_blur | 0.547 | 0.606 | 0.557 | 0.985 | 1.000 | 1.000 |
| q_illumination | 0.718 | 0.740 | 0.721 | 0.926 | 0.926 | 0.923 |
| q_gradability | 0.615 | 0.641 | 0.609 | 0.789 | 0.786 | 0.775 |
| q_artifact | 0.984 | 0.994 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.948 | 0.952 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=128, recall 0.500, precision 0.332 (193 predicted); called as {0: 9, 1: 4, 2: 42, 3: 64, 4: 9}
- **Grade 4**: n=104, recall 0.510, precision 0.688 (77 predicted); called as {0: 2, 1: 1, 2: 20, 3: 28, 4: 53}

Severe/PDR (grade ≥ 3) called below grade 3: **78 of 232** (33.6%); called grade 2: 62, grade 1: 5, grade 0: 11. Median P(grade ≥ 3) for these: 0.295.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.634 | 0.618 | 0.788 | 0.749 |
| q_blur | 0.505 | 0.502 | 1.000 | 0.917 |
| q_illumination | 0.703 | 0.640 | 0.916 | 0.908 |
| q_gradability | 0.563 | 0.559 | 0.737 | 0.801 |
| q_artifact | 0.997 | 0.982 | 1.000 | 1.000 |
| q_fov | 0.950 | 0.937 | 0.957 | 0.957 |

Review list for an ophthalmologist: `missed_severe_val.csv` (78 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 208 | 286 | 0.189 |
| 1↔2 | 37 | 114 | 0.058 |
| 2↔3 | 99 | 42 | 0.054 |
| 3↔4 | 9 | 28 | 0.014 |

Errors of two or more grades account for **68.5%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 2 → predicted 0: 226 images, **34.6%** of the QWK disagreement
- true 0 → predicted 2: 129 images, **19.7%** of the QWK disagreement
- true 1 → predicted 0: 286 images, **10.9%** of the QWK disagreement
- true 0 → predicted 1: 208 images, **8.0%** of the QWK disagreement
- true 2 → predicted 1: 114 images, **4.4%** of the QWK disagreement
- true 2 → predicted 3: 99 images, **3.8%** of the QWK disagreement
- true 0 → predicted 4: 6 images, **3.7%** of the QWK disagreement
- true 3 → predicted 0: 9 images, **3.1%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3628 | 0.731 | 0.784 | 0.926 | 0.096 | 0.458 | 0.500 | 0.492 | 0.659 | 0.968 |
| decision: enhance | 1603 | 0.707 | 0.735 | 0.884 | 0.185 | 0.375 | 0.524 | 0.553 | 0.628 | 0.943 |
| decision: retake | 36 | 0.575 | 0.417 | 0.368 | 0.000 | 0.667 | 0.000 | 0.400 | 0.812 | 0.600 |
| score: low third | 1756 | 0.705 | 0.729 | 0.874 | 0.184 | 0.388 | 0.511 | 0.535 | 0.635 | 0.940 |
| score: middle third | 1758 | 0.745 | 0.783 | 0.931 | 0.106 | 0.453 | 0.477 | 0.531 | 0.669 | 0.971 |
| score: top third | 1753 | 0.721 | 0.786 | 0.927 | 0.081 | 0.463 | 0.514 | 0.448 | 0.651 | 0.965 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.0445 | 0.0612 | 0.0390 | 0.0225 | 0.0547 | 0.0481 | 0.3163 |

Reliability diagrams: `reliability_val.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 129 | 0.039 | 0.907 | 0.039 | 0.545 | 0.152 | 0.426 |
| true 2 → predicted 0 | 226 | 0.628 | 0.257 | 0.257 | 0.744 | 0.101 | 0.363 |
| true 0, correct | 3534 | 0.025 | 0.943 | 0.025 | 0.881 | 0.881 | 0.287 |
| true 2, correct | 340 | 0.871 | 0.065 | 0.074 | 0.569 | 0.569 | 0.294 |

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
| true 3 → predicted 2 | 42 | 0.359 | 0.714 | 0.262 |
| true 4 → predicted 2 | 20 | 0.313 | 0.800 | 0.400 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.815 → enhance 0.685 (-0.130)
- true 3 → predicted 0: accept 0.095 → enhance 0.024 (-0.071)
- true 3 → predicted 2: accept 0.298 → enhance 0.357 (+0.060)
- true 4 → predicted 3: accept 0.295 → enhance 0.237 (-0.058)
- true 1 → predicted 2: accept 0.085 → enhance 0.130 (+0.045)
- true 3 → predicted 4: accept 0.083 → enhance 0.048 (-0.036)
- true 4 → predicted 0: accept 0.033 → enhance 0.000 (-0.033)
- true 2 → predicted 0: accept 0.280 → enhance 0.307 (+0.027)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.033 | 0.027 | 0.040 |
| P(pred 1 | true 0) | 0.054 | 0.046 | 0.062 |
| P(pred 0 | true 1) | 0.775 | 0.726 | 0.820 |
| P(pred 0 | true 2) | 0.287 | 0.253 | 0.323 |
| P(pred 2 | true 3) | 0.328 | 0.236 | 0.425 |
| P(pred 2 | true 4) | 0.192 | 0.115 | 0.274 |
| P(pred <3 | true ≥3) | 0.336 | 0.269 | 0.411 |

