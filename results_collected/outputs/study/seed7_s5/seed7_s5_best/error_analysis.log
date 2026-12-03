# Error analysis: seed7_s5_best

Selected checkpoint, model decoder, on saved predictions. Lesion burden comes from the cached morphological lesion priors (not expert annotation); quality from the A1 quality gate.


# TEST (n = 5266 images)

QWK 0.6863 · accuracy 0.6664 · per-grade recall [0.765, 0.247, 0.391, 0.576, 0.637]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 2968 | 637 | 258 | 8 | 7 |
| 1 | 213 | 91 | 59 | 5 | 0 |

Grade-1 recall 0.247 (91/368); grade-1 precision 0.100 (914 predicted). Grade-1 called grade 0: 213; grade 0 called grade 1: 637.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.649 | 0.537 | 0.118 |
| 0.600 | 0.527 | 0.643 | 0.123 |
| 0.700 | 0.473 | 0.719 | 0.138 |
| 0.800 | 0.405 | 0.778 | 0.148 |
| 0.900 | 0.340 | 0.824 | 0.155 |
| 1.000 | 0.293 | 0.858 | 0.164 |
| 1.100 | 0.253 | 0.888 | 0.176 |
| 1.200 | 0.220 | 0.910 | 0.188 |
| 1.300 | 0.179 | 0.929 | 0.194 |
| 1.400 | 0.155 | 0.941 | 0.201 |
| 1.500 | 0.106 | 0.953 | 0.175 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.003 | 0.002 |
| burden_EX_H | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.637 | 0.665 | 0.648 | 0.797 | 0.799 | 0.787 |
| q_blur | 0.566 | 0.605 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.667 | 0.742 | 0.721 | 0.913 | 0.927 | 0.921 |
| q_gradability | 0.612 | 0.639 | 0.615 | 0.768 | 0.788 | 0.778 |
| q_artifact | 0.995 | 0.991 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.949 | 0.952 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=125, recall 0.576, precision 0.281 (256 predicted); called as {0: 3, 1: 9, 2: 22, 3: 72, 4: 19}
- **Grade 4**: n=113, recall 0.637, precision 0.581 (124 predicted); called as {0: 3, 1: 2, 2: 11, 3: 25, 4: 72}

Severe/PDR (grade ≥ 3) called below grade 3: **50 of 238** (21.0%); called grade 2: 33, grade 1: 11, grade 0: 6. Median P(grade ≥ 3) for these: 0.210.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.626 | 0.623 | 0.772 | 0.736 |
| q_blur | 0.532 | 0.550 | 1.000 | 0.944 |
| q_illumination | 0.709 | 0.635 | 0.930 | 0.902 |
| q_gradability | 0.542 | 0.571 | 0.741 | 0.806 |
| q_artifact | 0.995 | 0.994 | 1.000 | 1.000 |
| q_fov | 0.952 | 0.945 | 0.957 | 0.956 |

Review list for an ophthalmologist: `missed_severe_test.csv` (50 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 637 | 213 | 0.256 |
| 1↔2 | 59 | 175 | 0.070 |
| 2↔3 | 146 | 22 | 0.051 |
| 3↔4 | 19 | 25 | 0.013 |

Errors of two or more grades account for **61.0%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 0 → predicted 2: 258 images, **31.0%** of the QWK disagreement
- true 0 → predicted 1: 637 images, **19.2%** of the QWK disagreement
- true 2 → predicted 0: 129 images, **15.5%** of the QWK disagreement
- true 1 → predicted 0: 213 images, **6.4%** of the QWK disagreement
- true 2 → predicted 1: 175 images, **5.3%** of the QWK disagreement
- true 2 → predicted 3: 146 images, **4.4%** of the QWK disagreement
- true 0 → predicted 4: 7 images, **3.4%** of the QWK disagreement
- true 2 → predicted 4: 26 images, **3.1%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3550 | 0.685 | 0.690 | 0.802 | 0.232 | 0.376 | 0.543 | 0.650 | 0.660 | 0.931 |
| decision: enhance | 1705 | 0.689 | 0.619 | 0.691 | 0.283 | 0.420 | 0.628 | 0.623 | 0.734 | 0.901 |
| decision: retake | 11 | 0.167 | 0.273 | 0.000 | 0.000 | 0.667 | 1.000 | nan | 0.750 | 0.286 |
| score: low third | 1757 | 0.690 | 0.619 | 0.691 | 0.276 | 0.427 | 0.636 | 0.625 | 0.736 | 0.899 |
| score: middle third | 1754 | 0.704 | 0.689 | 0.790 | 0.237 | 0.380 | 0.618 | 0.590 | 0.689 | 0.937 |
| score: top third | 1755 | 0.661 | 0.691 | 0.814 | 0.228 | 0.368 | 0.489 | 0.778 | 0.629 | 0.925 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.1190 | 0.2001 | 0.0988 | 0.0612 | 0.0606 | 0.0565 | 0.3941 |

Reliability diagrams: `reliability_test.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 258 | 0.043 | 0.942 | 0.043 | 0.539 | 0.159 | 0.368 |
| true 2 → predicted 0 | 129 | 0.566 | 0.279 | 0.279 | 0.631 | 0.153 | 0.194 |
| true 0, correct | 2968 | 0.023 | 0.946 | 0.023 | 0.729 | 0.729 | 0.288 |
| true 2, correct | 306 | 0.824 | 0.124 | 0.134 | 0.563 | 0.563 | 0.343 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.4% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_test.csv` (387 images).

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
| true 3 → predicted 2 | 22 | 0.323 | 0.682 | 0.364 |
| true 4 → predicted 2 | 11 | 0.296 | 0.818 | 0.545 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.638 → enhance 0.458 (-0.180)
- true 1 → predicted 2: accept 0.122 → enhance 0.233 (+0.111)
- true 2 → predicted 0: accept 0.197 → enhance 0.100 (-0.097)
- true 0 → predicted 1: accept 0.135 → enhance 0.226 (+0.091)
- true 3 → predicted 1: accept 0.099 → enhance 0.023 (-0.076)
- true 3 → predicted 4: accept 0.173 → enhance 0.116 (-0.057)
- true 3 → predicted 2: accept 0.160 → enhance 0.209 (+0.049)
- true 2 → predicted 1: accept 0.212 → enhance 0.248 (+0.036)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.067 | 0.058 | 0.075 |
| P(pred 1 | true 0) | 0.164 | 0.152 | 0.177 |
| P(pred 0 | true 1) | 0.579 | 0.523 | 0.640 |
| P(pred 0 | true 2) | 0.165 | 0.139 | 0.194 |
| P(pred 2 | true 3) | 0.176 | 0.109 | 0.246 |
| P(pred 2 | true 4) | 0.097 | 0.042 | 0.161 |
| P(pred <3 | true ≥3) | 0.210 | 0.148 | 0.275 |


# VAL (n = 5267 images)

QWK 0.6886 · accuracy 0.6594 · per-grade recall [0.747, 0.282, 0.431, 0.609, 0.538]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 2896 | 707 | 261 | 9 | 6 |
| 1 | 207 | 104 | 56 | 1 | 1 |

Grade-1 recall 0.282 (104/369); grade-1 precision 0.107 (969 predicted). Grade-1 called grade 0: 207; grade 0 called grade 1: 707.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.710 | 0.524 | 0.124 |
| 0.600 | 0.607 | 0.616 | 0.131 |
| 0.700 | 0.509 | 0.699 | 0.139 |
| 0.800 | 0.420 | 0.763 | 0.144 |
| 0.900 | 0.350 | 0.812 | 0.150 |
| 1.000 | 0.298 | 0.855 | 0.163 |
| 1.100 | 0.238 | 0.889 | 0.170 |
| 1.200 | 0.198 | 0.913 | 0.178 |
| 1.300 | 0.157 | 0.929 | 0.173 |
| 1.400 | 0.117 | 0.942 | 0.160 |
| 1.500 | 0.108 | 0.955 | 0.188 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.636 | 0.674 | 0.651 | 0.770 | 0.802 | 0.784 |
| q_blur | 0.544 | 0.630 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.699 | 0.764 | 0.721 | 0.925 | 0.928 | 0.923 |
| q_gradability | 0.628 | 0.641 | 0.609 | 0.777 | 0.794 | 0.775 |
| q_artifact | 0.990 | 0.994 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.949 | 0.954 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=128, recall 0.609, precision 0.274 (285 predicted); called as {0: 6, 1: 2, 2: 24, 3: 78, 4: 18}
- **Grade 4**: n=104, recall 0.538, precision 0.589 (95 predicted); called as {0: 1, 2: 14, 3: 33, 4: 56}

Severe/PDR (grade ≥ 3) called below grade 3: **47 of 232** (20.3%); called grade 2: 38, grade 1: 2, grade 0: 7. Median P(grade ≥ 3) for these: 0.208.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 |
| quality_score | 0.630 | 0.625 | 0.771 | 0.723 |
| q_blur | 0.496 | 0.539 | 1.000 | 0.940 |
| q_illumination | 0.696 | 0.627 | 0.914 | 0.914 |
| q_gradability | 0.561 | 0.564 | 0.752 | 0.712 |
| q_artifact | 0.996 | 0.976 | 1.000 | 1.000 |
| q_fov | 0.947 | 0.943 | 0.957 | 0.957 |

Review list for an ophthalmologist: `missed_severe_val.csv` (47 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 707 | 207 | 0.282 |
| 1↔2 | 56 | 156 | 0.065 |
| 2↔3 | 164 | 24 | 0.058 |
| 3↔4 | 18 | 33 | 0.016 |

Errors of two or more grades account for **57.9%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 0 → predicted 2: 261 images, **32.2%** of the QWK disagreement
- true 0 → predicted 1: 707 images, **21.8%** of the QWK disagreement
- true 2 → predicted 0: 114 images, **14.1%** of the QWK disagreement
- true 1 → predicted 0: 207 images, **6.4%** of the QWK disagreement
- true 2 → predicted 3: 164 images, **5.1%** of the QWK disagreement
- true 2 → predicted 1: 156 images, **4.8%** of the QWK disagreement
- true 0 → predicted 4: 6 images, **3.0%** of the QWK disagreement
- true 0 → predicted 3: 9 images, **2.5%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3628 | 0.702 | 0.692 | 0.790 | 0.238 | 0.446 | 0.560 | 0.525 | 0.726 | 0.936 |
| decision: enhance | 1603 | 0.659 | 0.589 | 0.652 | 0.389 | 0.386 | 0.690 | 0.579 | 0.715 | 0.896 |
| decision: retake | 36 | 0.548 | 0.472 | 0.263 | 0.000 | 0.889 | 1.000 | 0.400 | 1.000 | 0.300 |
| score: low third | 1756 | 0.660 | 0.592 | 0.653 | 0.386 | 0.401 | 0.702 | 0.558 | 0.724 | 0.891 |
| score: middle third | 1758 | 0.722 | 0.691 | 0.797 | 0.220 | 0.433 | 0.500 | 0.594 | 0.737 | 0.940 |
| score: top third | 1753 | 0.684 | 0.695 | 0.787 | 0.252 | 0.463 | 0.622 | 0.448 | 0.718 | 0.931 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.1263 | 0.2052 | 0.0995 | 0.0657 | 0.0615 | 0.0553 | 0.3927 |

Reliability diagrams: `reliability_val.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 261 | 0.034 | 0.904 | 0.034 | 0.537 | 0.158 | 0.395 |
| true 2 → predicted 0 | 114 | 0.570 | 0.325 | 0.325 | 0.648 | 0.144 | 0.281 |
| true 0, correct | 2896 | 0.021 | 0.952 | 0.021 | 0.733 | 0.733 | 0.258 |
| true 2, correct | 339 | 0.841 | 0.086 | 0.091 | 0.557 | 0.557 | 0.304 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.6% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_val.csv` (375 images).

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
| true 3 → predicted 2 | 24 | 0.372 | 0.583 | 0.542 |
| true 4 → predicted 2 | 14 | 0.221 | 0.786 | 0.500 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.623 → enhance 0.417 (-0.206)
- true 4 → predicted 3: accept 0.344 → enhance 0.237 (-0.107)
- true 0 → predicted 1: accept 0.153 → enhance 0.253 (+0.100)
- true 3 → predicted 4: accept 0.167 → enhance 0.095 (-0.071)
- true 2 → predicted 1: accept 0.176 → enhance 0.247 (+0.071)
- true 4 → predicted 2: accept 0.115 → enhance 0.184 (+0.069)
- true 1 → predicted 2: accept 0.135 → enhance 0.194 (+0.060)
- true 2 → predicted 0: accept 0.160 → enhance 0.120 (-0.041)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.067 | 0.059 | 0.076 |
| P(pred 1 | true 0) | 0.182 | 0.170 | 0.196 |
| P(pred 0 | true 1) | 0.561 | 0.503 | 0.617 |
| P(pred 0 | true 2) | 0.145 | 0.119 | 0.172 |
| P(pred 2 | true 3) | 0.188 | 0.124 | 0.264 |
| P(pred 2 | true 4) | 0.135 | 0.073 | 0.208 |
| P(pred <3 | true ≥3) | 0.203 | 0.149 | 0.262 |

