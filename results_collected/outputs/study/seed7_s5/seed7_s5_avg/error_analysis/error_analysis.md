# Error analysis: seed7_s5_avg

Selected checkpoint, model decoder, on saved predictions. Lesion burden comes from the cached morphological lesion priors (not expert annotation); quality from the A1 quality gate.


# TEST (n = 5266 images)

QWK 0.6745 · accuracy 0.6331 · per-grade recall [0.716, 0.264, 0.404, 0.528, 0.681]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 2778 | 778 | 304 | 11 | 7 |
| 1 | 197 | 97 | 67 | 7 | 0 |

Grade-1 recall 0.264 (97/368); grade-1 precision 0.091 (1061 predicted). Grade-1 called grade 0: 197; grade 0 called grade 1: 778.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.736 | 0.441 | 0.111 |
| 0.600 | 0.622 | 0.567 | 0.120 |
| 0.700 | 0.511 | 0.662 | 0.126 |
| 0.800 | 0.454 | 0.736 | 0.140 |
| 0.900 | 0.389 | 0.790 | 0.149 |
| 1.000 | 0.329 | 0.833 | 0.157 |
| 1.100 | 0.280 | 0.865 | 0.164 |
| 1.200 | 0.231 | 0.893 | 0.170 |
| 1.300 | 0.201 | 0.916 | 0.185 |
| 1.400 | 0.171 | 0.930 | 0.188 |
| 1.500 | 0.144 | 0.942 | 0.192 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.003 | 0.002 |
| burden_EX_H | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.640 | 0.665 | 0.648 | 0.790 | 0.810 | 0.787 |
| q_blur | 0.566 | 0.608 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.675 | 0.741 | 0.721 | 0.913 | 0.927 | 0.921 |
| q_gradability | 0.619 | 0.635 | 0.615 | 0.771 | 0.786 | 0.778 |
| q_artifact | 0.993 | 0.993 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.948 | 0.952 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=125, recall 0.528, precision 0.249 (265 predicted); called as {0: 2, 1: 9, 2: 20, 3: 66, 4: 28}
- **Grade 4**: n=113, recall 0.681, precision 0.527 (146 predicted); called as {0: 3, 1: 2, 2: 7, 3: 24, 4: 77}

Severe/PDR (grade ≥ 3) called below grade 3: **43 of 238** (18.1%); called grade 2: 27, grade 1: 11, grade 0: 5. Median P(grade ≥ 3) for these: 0.153.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.626 | 0.624 | 0.764 | 0.732 |
| q_blur | 0.529 | 0.565 | 1.000 | 0.889 |
| q_illumination | 0.702 | 0.656 | 0.928 | 0.902 |
| q_gradability | 0.542 | 0.575 | 0.735 | 0.806 |
| q_artifact | 0.995 | 0.996 | 1.000 | 1.000 |
| q_fov | 0.950 | 0.951 | 0.957 | 0.956 |

Review list for an ophthalmologist: `missed_severe_test.csv` (43 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 778 | 197 | 0.272 |
| 1↔2 | 67 | 175 | 0.068 |
| 2↔3 | 157 | 20 | 0.049 |
| 3↔4 | 28 | 24 | 0.015 |

Errors of two or more grades account for **59.7%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 0 → predicted 2: 304 images, **33.9%** of the QWK disagreement
- true 0 → predicted 1: 778 images, **21.7%** of the QWK disagreement
- true 2 → predicted 0: 100 images, **11.2%** of the QWK disagreement
- true 1 → predicted 0: 197 images, **5.5%** of the QWK disagreement
- true 2 → predicted 1: 175 images, **4.9%** of the QWK disagreement
- true 2 → predicted 3: 157 images, **4.4%** of the QWK disagreement
- true 2 → predicted 4: 34 images, **3.8%** of the QWK disagreement
- true 0 → predicted 4: 7 images, **3.1%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3550 | 0.677 | 0.666 | 0.765 | 0.244 | 0.391 | 0.519 | 0.683 | 0.687 | 0.918 |
| decision: enhance | 1705 | 0.670 | 0.566 | 0.616 | 0.308 | 0.424 | 0.535 | 0.679 | 0.766 | 0.885 |
| decision: retake | 11 | 0.240 | 0.364 | 0.000 | 0.000 | 1.000 | 1.000 | nan | 1.000 | 0.286 |
| score: low third | 1757 | 0.671 | 0.567 | 0.616 | 0.301 | 0.435 | 0.545 | 0.679 | 0.769 | 0.883 |
| score: middle third | 1754 | 0.694 | 0.672 | 0.761 | 0.237 | 0.409 | 0.618 | 0.641 | 0.721 | 0.921 |
| score: top third | 1755 | 0.655 | 0.660 | 0.770 | 0.252 | 0.371 | 0.447 | 0.778 | 0.652 | 0.916 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.1279 | 0.2313 | 0.1086 | 0.0770 | 0.0628 | 0.0590 | 0.4191 |

Reliability diagrams: `reliability_test.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 304 | 0.039 | 0.934 | 0.039 | 0.546 | 0.153 | 0.375 |
| true 2 → predicted 0 | 100 | 0.530 | 0.280 | 0.280 | 0.612 | 0.165 | 0.140 |
| true 0, correct | 2778 | 0.021 | 0.950 | 0.021 | 0.698 | 0.698 | 0.275 |
| true 2, correct | 316 | 0.810 | 0.127 | 0.142 | 0.556 | 0.556 | 0.335 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.4% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_test.csv` (404 images).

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
| true 3 → predicted 2 | 20 | 0.326 | 0.650 | 0.400 |
| true 4 → predicted 2 | 7 | 0.295 | 0.714 | 0.571 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.593 → enhance 0.417 (-0.177)
- true 0 → predicted 1: accept 0.161 → enhance 0.285 (+0.124)
- true 2 → predicted 0: accept 0.163 → enhance 0.056 (-0.107)
- true 1 → predicted 2: accept 0.150 → enhance 0.242 (+0.091)
- true 3 → predicted 1: accept 0.099 → enhance 0.023 (-0.076)
- true 3 → predicted 2: accept 0.136 → enhance 0.209 (+0.073)
- true 2 → predicted 3: accept 0.180 → enhance 0.248 (+0.068)
- true 4 → predicted 3: accept 0.233 → enhance 0.189 (-0.045)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.078 | 0.070 | 0.087 |
| P(pred 1 | true 0) | 0.201 | 0.188 | 0.214 |
| P(pred 0 | true 1) | 0.535 | 0.484 | 0.593 |
| P(pred 0 | true 2) | 0.128 | 0.104 | 0.152 |
| P(pred 2 | true 3) | 0.160 | 0.096 | 0.232 |
| P(pred 2 | true 4) | 0.062 | 0.021 | 0.108 |
| P(pred <3 | true ≥3) | 0.181 | 0.123 | 0.240 |


# VAL (n = 5267 images)

QWK 0.6758 · accuracy 0.6250 · per-grade recall [0.694, 0.317, 0.445, 0.586, 0.548]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 2693 | 869 | 300 | 11 | 6 |
| 1 | 183 | 117 | 66 | 2 | 1 |

Grade-1 recall 0.317 (117/369); grade-1 precision 0.102 (1143 predicted). Grade-1 called grade 0: 183; grade 0 called grade 1: 869.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.786 | 0.439 | 0.118 |
| 0.600 | 0.683 | 0.550 | 0.126 |
| 0.700 | 0.569 | 0.639 | 0.130 |
| 0.800 | 0.474 | 0.712 | 0.135 |
| 0.900 | 0.404 | 0.775 | 0.146 |
| 1.000 | 0.331 | 0.824 | 0.151 |
| 1.100 | 0.271 | 0.866 | 0.161 |
| 1.200 | 0.222 | 0.894 | 0.166 |
| 1.300 | 0.187 | 0.917 | 0.176 |
| 1.400 | 0.141 | 0.933 | 0.167 |
| 1.500 | 0.119 | 0.946 | 0.173 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.635 | 0.679 | 0.651 | 0.772 | 0.802 | 0.784 |
| q_blur | 0.534 | 0.652 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.700 | 0.771 | 0.721 | 0.926 | 0.927 | 0.923 |
| q_gradability | 0.623 | 0.647 | 0.609 | 0.776 | 0.795 | 0.775 |
| q_artifact | 0.989 | 0.995 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.949 | 0.954 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=128, recall 0.586, precision 0.253 (296 predicted); called as {0: 4, 1: 4, 2: 21, 3: 75, 4: 24}
- **Grade 4**: n=104, recall 0.548, precision 0.518 (110 predicted); called as {1: 1, 2: 11, 3: 35, 4: 57}

Severe/PDR (grade ≥ 3) called below grade 3: **41 of 232** (17.7%); called grade 2: 32, grade 1: 5, grade 0: 4. Median P(grade ≥ 3) for these: 0.193.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 |
| quality_score | 0.627 | 0.635 | 0.765 | 0.720 |
| q_blur | 0.493 | 0.556 | 1.000 | 0.951 |
| q_illumination | 0.689 | 0.650 | 0.913 | 0.917 |
| q_gradability | 0.559 | 0.579 | 0.750 | 0.717 |
| q_artifact | 0.996 | 0.974 | 1.000 | 1.000 |
| q_fov | 0.947 | 0.942 | 0.957 | 0.957 |

Review list for an ophthalmologist: `missed_severe_val.csv` (41 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 869 | 183 | 0.302 |
| 1↔2 | 66 | 152 | 0.062 |
| 2↔3 | 173 | 21 | 0.056 |
| 3↔4 | 24 | 35 | 0.017 |

Errors of two or more grades account for **56.3%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 0 → predicted 2: 300 images, **34.4%** of the QWK disagreement
- true 0 → predicted 1: 869 images, **24.9%** of the QWK disagreement
- true 2 → predicted 0: 90 images, **10.3%** of the QWK disagreement
- true 1 → predicted 0: 183 images, **5.2%** of the QWK disagreement
- true 2 → predicted 3: 173 images, **5.0%** of the QWK disagreement
- true 2 → predicted 1: 152 images, **4.4%** of the QWK disagreement
- true 0 → predicted 3: 11 images, **2.8%** of the QWK disagreement
- true 0 → predicted 4: 6 images, **2.8%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3628 | 0.693 | 0.666 | 0.750 | 0.277 | 0.458 | 0.512 | 0.557 | 0.747 | 0.929 |
| decision: enhance | 1603 | 0.637 | 0.536 | 0.570 | 0.417 | 0.408 | 0.714 | 0.553 | 0.755 | 0.873 |
| decision: retake | 36 | 0.549 | 0.444 | 0.263 | 0.000 | 0.778 | 1.000 | 0.400 | 1.000 | 0.300 |
| score: low third | 1756 | 0.638 | 0.543 | 0.577 | 0.412 | 0.422 | 0.723 | 0.535 | 0.763 | 0.868 |
| score: middle third | 1758 | 0.708 | 0.663 | 0.755 | 0.258 | 0.445 | 0.432 | 0.594 | 0.755 | 0.930 |
| score: top third | 1753 | 0.684 | 0.669 | 0.746 | 0.293 | 0.472 | 0.595 | 0.517 | 0.740 | 0.927 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.1351 | 0.2377 | 0.1090 | 0.0824 | 0.0636 | 0.0582 | 0.4184 |

Reliability diagrams: `reliability_val.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 300 | 0.043 | 0.903 | 0.043 | 0.539 | 0.158 | 0.413 |
| true 2 → predicted 0 | 90 | 0.533 | 0.367 | 0.367 | 0.637 | 0.151 | 0.233 |
| true 0, correct | 2693 | 0.019 | 0.955 | 0.019 | 0.702 | 0.702 | 0.243 |
| true 2, correct | 350 | 0.829 | 0.094 | 0.100 | 0.554 | 0.554 | 0.311 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.6% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_val.csv` (390 images).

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
| true 3 → predicted 2 | 21 | 0.372 | 0.619 | 0.571 |
| true 4 → predicted 2 | 11 | 0.237 | 0.727 | 0.364 |

(Decoder / design A outputs not found for this seed yet.)

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.569 → enhance 0.324 (-0.245)
- true 0 → predicted 1: accept 0.187 → enhance 0.315 (+0.129)
- true 1 → predicted 2: accept 0.146 → enhance 0.259 (+0.113)
- true 3 → predicted 4: accept 0.226 → enhance 0.119 (-0.107)
- true 2 → predicted 1: accept 0.174 → enhance 0.236 (+0.062)
- true 2 → predicted 0: accept 0.135 → enhance 0.079 (-0.056)
- true 2 → predicted 4: accept 0.012 → enhance 0.060 (+0.048)
- true 0 → predicted 2: accept 0.060 → enhance 0.108 (+0.048)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.077 | 0.068 | 0.087 |
| P(pred 1 | true 0) | 0.224 | 0.208 | 0.240 |
| P(pred 0 | true 1) | 0.496 | 0.438 | 0.551 |
| P(pred 0 | true 2) | 0.114 | 0.092 | 0.139 |
| P(pred 2 | true 3) | 0.164 | 0.100 | 0.231 |
| P(pred 2 | true 4) | 0.106 | 0.046 | 0.179 |
| P(pred <3 | true ≥3) | 0.177 | 0.125 | 0.233 |

