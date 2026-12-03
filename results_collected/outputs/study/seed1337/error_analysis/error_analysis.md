# Error analysis: seed1337

Selected checkpoint, model decoder, on saved predictions. Lesion burden comes from the cached morphological lesion priors (not expert annotation); quality from the A1 quality gate.


# TEST (n = 5266 images)

QWK 0.6915 · accuracy 0.7062 · per-grade recall [0.801, 0.239, 0.505, 0.488, 0.602]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 3107 | 505 | 253 | 9 | 4 |
| 1 | 216 | 88 | 63 | 1 | 0 |

Grade-1 recall 0.239 (88/368); grade-1 precision 0.120 (731 predicted). Grade-1 called grade 0: 216; grade 0 called grade 1: 505.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.541 | 0.671 | 0.135 |
| 0.600 | 0.478 | 0.738 | 0.148 |
| 0.700 | 0.413 | 0.789 | 0.157 |
| 0.800 | 0.370 | 0.825 | 0.167 |
| 0.900 | 0.323 | 0.853 | 0.173 |
| 1.000 | 0.293 | 0.874 | 0.182 |
| 1.100 | 0.258 | 0.894 | 0.187 |
| 1.200 | 0.236 | 0.911 | 0.201 |
| 1.300 | 0.182 | 0.926 | 0.190 |
| 1.400 | 0.158 | 0.936 | 0.190 |
| 1.500 | 0.144 | 0.946 | 0.201 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.003 | 0.002 |
| burden_EX_H | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.649 | 0.656 | 0.648 | 0.812 | 0.792 | 0.787 |
| q_blur | 0.613 | 0.571 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.699 | 0.719 | 0.721 | 0.914 | 0.927 | 0.921 |
| q_gradability | 0.626 | 0.629 | 0.615 | 0.768 | 0.789 | 0.778 |
| q_artifact | 0.990 | 0.994 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.949 | 0.952 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=125, recall 0.488, precision 0.323 (189 predicted); called as {0: 9, 1: 5, 2: 35, 3: 61, 4: 15}
- **Grade 4**: n=113, recall 0.602, precision 0.694 (98 predicted); called as {0: 3, 1: 2, 2: 23, 3: 17, 4: 68}

Severe/PDR (grade ≥ 3) called below grade 3: **77 of 238** (32.4%); called grade 2: 58, grade 1: 7, grade 0: 12. Median P(grade ≥ 3) for these: 0.254.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.002 | 0.002 |
| quality_score | 0.628 | 0.621 | 0.787 | 0.732 |
| q_blur | 0.535 | 0.537 | 1.000 | 1.000 |
| q_illumination | 0.703 | 0.673 | 0.927 | 0.914 |
| q_gradability | 0.536 | 0.573 | 0.738 | 0.800 |
| q_artifact | 0.994 | 0.997 | 1.000 | 1.000 |
| q_fov | 0.952 | 0.947 | 0.957 | 0.956 |

Review list for an ophthalmologist: `missed_severe_test.csv` (77 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 505 | 216 | 0.231 |
| 1↔2 | 63 | 131 | 0.062 |
| 2↔3 | 101 | 35 | 0.044 |
| 3↔4 | 15 | 17 | 0.010 |

Errors of two or more grades account for **65.3%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 0 → predicted 2: 253 images, **32.4%** of the QWK disagreement
- true 2 → predicted 0: 144 images, **18.4%** of the QWK disagreement
- true 0 → predicted 1: 505 images, **16.2%** of the QWK disagreement
- true 1 → predicted 0: 216 images, **6.9%** of the QWK disagreement
- true 2 → predicted 1: 131 images, **4.2%** of the QWK disagreement
- true 2 → predicted 3: 101 images, **3.2%** of the QWK disagreement
- true 4 → predicted 2: 23 images, **2.9%** of the QWK disagreement
- true 3 → predicted 0: 9 images, **2.6%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3550 | 0.694 | 0.721 | 0.818 | 0.236 | 0.514 | 0.469 | 0.617 | 0.704 | 0.932 |
| decision: enhance | 1705 | 0.688 | 0.678 | 0.767 | 0.250 | 0.488 | 0.535 | 0.585 | 0.728 | 0.902 |
| decision: retake | 11 | 0.300 | 0.273 | 0.400 | 0.000 | 0.333 | 0.000 | nan | 0.500 | 0.857 |
| score: low third | 1757 | 0.689 | 0.677 | 0.766 | 0.244 | 0.496 | 0.523 | 0.571 | 0.731 | 0.903 |
| score: middle third | 1754 | 0.711 | 0.726 | 0.818 | 0.229 | 0.537 | 0.412 | 0.590 | 0.737 | 0.936 |
| score: top third | 1755 | 0.673 | 0.715 | 0.819 | 0.244 | 0.486 | 0.511 | 0.722 | 0.670 | 0.928 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.0923 | 0.1731 | 0.1061 | 0.0429 | 0.0598 | 0.0490 | 0.3747 |

Reliability diagrams: `reliability_test.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 253 | 0.055 | 0.917 | 0.055 | 0.577 | 0.111 | 0.391 |
| true 2 → predicted 0 | 144 | 0.611 | 0.236 | 0.236 | 0.712 | 0.091 | 0.333 |
| true 0, correct | 3107 | 0.023 | 0.945 | 0.023 | 0.781 | 0.781 | 0.306 |
| true 2, correct | 395 | 0.825 | 0.111 | 0.127 | 0.616 | 0.616 | 0.309 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.4% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_test.csv` (397 images).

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

| case | n | median P(grade≥3) | fellow eye true ≥3 | fellow eye predicted ≥3 | rescued to ≥3 by balanced fellow-eye decoder | rescued to ≥3 by design A head |
|---|---|---|---|---|---|---|
| true 3 → predicted 2 | 35 | 0.318 | 0.743 | 0.371 | 0.229 | 0.229 |
| true 4 → predicted 2 | 23 | 0.266 | 0.739 | 0.435 | 0.304 | 0.217 |

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.618 → enhance 0.517 (-0.101)
- true 1 → predicted 2: accept 0.146 → enhance 0.225 (+0.079)
- true 3 → predicted 1: accept 0.025 → enhance 0.070 (+0.045)
- true 3 → predicted 4: accept 0.136 → enhance 0.093 (-0.043)
- true 3 → predicted 0: accept 0.086 → enhance 0.047 (-0.040)
- true 4 → predicted 3: accept 0.133 → enhance 0.170 (+0.036)
- true 2 → predicted 3: accept 0.119 → enhance 0.152 (+0.033)
- true 3 → predicted 2: accept 0.284 → enhance 0.256 (-0.028)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.065 | 0.057 | 0.074 |
| P(pred 1 | true 0) | 0.130 | 0.119 | 0.142 |
| P(pred 0 | true 1) | 0.587 | 0.534 | 0.645 |
| P(pred 0 | true 2) | 0.184 | 0.155 | 0.214 |
| P(pred 2 | true 3) | 0.280 | 0.200 | 0.369 |
| P(pred 2 | true 4) | 0.204 | 0.120 | 0.296 |
| P(pred <3 | true ≥3) | 0.324 | 0.252 | 0.394 |


# VAL (n = 5267 images)

QWK 0.6811 · accuracy 0.7023 · per-grade recall [0.786, 0.268, 0.544, 0.523, 0.558]

## 1. Grade 0 / grade 1 boundary

Rows: true grade 0 / 1. Columns: predicted grade.

| true | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 3047 | 525 | 294 | 6 | 7 |
| 1 | 209 | 99 | 60 | 1 | 0 |

Grade-1 recall 0.268 (99/369); grade-1 precision 0.133 (746 predicted). Grade-1 called grade 0: 209; grade 0 called grade 1: 525.

Trade-off along the expected-grade cut-off between grade 0 and grade 1:

| cut-off (expected grade) | G1 recall (vs G0) | G0 kept as G0 | precision of 'DR' among G0+G1 |
|---|---|---|---|
| 0.500 | 0.618 | 0.658 | 0.147 |
| 0.600 | 0.507 | 0.728 | 0.150 |
| 0.700 | 0.444 | 0.777 | 0.160 |
| 0.800 | 0.363 | 0.818 | 0.160 |
| 0.900 | 0.320 | 0.846 | 0.165 |
| 1.000 | 0.285 | 0.873 | 0.175 |
| 1.100 | 0.230 | 0.889 | 0.164 |
| 1.200 | 0.201 | 0.904 | 0.165 |
| 1.300 | 0.173 | 0.916 | 0.164 |
| 1.400 | 0.152 | 0.933 | 0.177 |
| 1.500 | 0.127 | 0.944 | 0.177 |

What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):

| feature | G1 caught (mean) | G1 missed as G0 (mean) | true G0 (mean) | G1 caught (p90) | G1 missed (p90) | true G0 (p90) |
|---|---|---|---|---|---|---|
| burden_MA | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| quality_score | 0.641 | 0.669 | 0.651 | 0.774 | 0.801 | 0.784 |
| q_blur | 0.578 | 0.603 | 0.557 | 1.000 | 1.000 | 1.000 |
| q_illumination | 0.716 | 0.750 | 0.721 | 0.923 | 0.927 | 0.923 |
| q_gradability | 0.625 | 0.643 | 0.609 | 0.787 | 0.786 | 0.775 |
| q_artifact | 0.990 | 0.994 | 0.991 | 1.000 | 1.000 | 1.000 |
| q_fov | 0.951 | 0.952 | 0.950 | 0.957 | 0.957 | 0.957 |

## 2. Grade 3 / grade 4 audit

- **Grade 3**: n=128, recall 0.523, precision 0.351 (191 predicted); called as {0: 7, 1: 6, 2: 37, 3: 67, 4: 11}
- **Grade 4**: n=104, recall 0.558, precision 0.652 (89 predicted); called as {0: 1, 1: 1, 2: 20, 3: 24, 4: 58}

Severe/PDR (grade ≥ 3) called below grade 3: **72 of 232** (31.0%); called grade 2: 57, grade 1: 7, grade 0: 8. Median P(grade ≥ 3) for these: 0.238.

| feature | severe caught (mean) | severe missed (mean) | severe caught (p90) | severe missed (p90) |
|---|---|---|---|---|
| burden_MA | 0.001 | 0.000 | 0.001 | 0.001 |
| burden_HE | 0.002 | 0.002 | 0.002 | 0.002 |
| burden_EX_H | 0.001 | 0.001 | 0.001 | 0.001 |
| burden_EX_S | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_NV | 0.001 | 0.001 | 0.002 | 0.002 |
| burden_ME | 0.001 | 0.001 | 0.001 | 0.002 |
| quality_score | 0.636 | 0.613 | 0.776 | 0.751 |
| q_blur | 0.507 | 0.500 | 1.000 | 0.905 |
| q_illumination | 0.700 | 0.642 | 0.913 | 0.917 |
| q_gradability | 0.562 | 0.561 | 0.735 | 0.780 |
| q_artifact | 0.996 | 0.984 | 1.000 | 1.000 |
| q_fov | 0.950 | 0.937 | 0.957 | 0.957 |

Review list for an ophthalmologist: `missed_severe_val.csv` (72 images, least confident first).

## 3. Adjacent-grade confusion and QWK cost

| boundary | true lower → upper | true upper → lower | share of QWK disagreement |
|---|---|---|---|
| 0↔1 | 525 | 209 | 0.228 |
| 1↔2 | 60 | 115 | 0.054 |
| 2↔3 | 93 | 37 | 0.040 |
| 3↔4 | 11 | 24 | 0.011 |

Errors of two or more grades account for **66.6%** of the QWK disagreement.

Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):

- true 0 → predicted 2: 294 images, **36.6%** of the QWK disagreement
- true 2 → predicted 0: 138 images, **17.2%** of the QWK disagreement
- true 0 → predicted 1: 525 images, **16.3%** of the QWK disagreement
- true 1 → predicted 0: 209 images, **6.5%** of the QWK disagreement
- true 2 → predicted 1: 115 images, **3.6%** of the QWK disagreement
- true 0 → predicted 4: 7 images, **3.5%** of the QWK disagreement
- true 2 → predicted 3: 93 images, **2.9%** of the QWK disagreement
- true 4 → predicted 2: 20 images, **2.5%** of the QWK disagreement

## 4. Image quality vs performance

| group | n | QWK | accuracy | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | referable sens | referable spec |
|---|---|---|---|---|---|---|---|---|---|---|
| decision: accept | 3628 | 0.692 | 0.725 | 0.806 | 0.238 | 0.595 | 0.512 | 0.574 | 0.755 | 0.924 |
| decision: enhance | 1603 | 0.660 | 0.656 | 0.743 | 0.343 | 0.438 | 0.571 | 0.553 | 0.697 | 0.894 |
| decision: retake | 36 | 0.518 | 0.444 | 0.368 | 0.000 | 0.778 | 0.000 | 0.400 | 0.875 | 0.550 |
| score: low third | 1756 | 0.654 | 0.654 | 0.738 | 0.333 | 0.452 | 0.532 | 0.535 | 0.703 | 0.889 |
| score: middle third | 1758 | 0.710 | 0.735 | 0.820 | 0.250 | 0.619 | 0.432 | 0.594 | 0.768 | 0.928 |
| score: top third | 1753 | 0.682 | 0.718 | 0.797 | 0.228 | 0.577 | 0.622 | 0.552 | 0.747 | 0.922 |

## 5. Calibration (saved probabilities are before the temperature calibrator)

| top-label | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | Brier (multiclass) |
|---|---|---|---|---|---|---|
| 0.1000 | 0.1798 | 0.1064 | 0.0480 | 0.0591 | 0.0503 | 0.3749 |

Reliability diagrams: `reliability_val.png`.

## 6. Grade 0 ↔ grade 2 audit (suspected label noise)

| group | n | fellow eye TRUE grade ≥2 | fellow eye TRUE grade 0 | fellow eyes' true grades differ by ≥2 | median P(predicted class) | median P(given label) | share 'enhance' quality |
|---|---|---|---|---|---|---|---|
| true 0 → predicted 2 | 294 | 0.048 | 0.901 | 0.048 | 0.568 | 0.121 | 0.367 |
| true 2 → predicted 0 | 138 | 0.551 | 0.319 | 0.319 | 0.707 | 0.092 | 0.362 |
| true 0, correct | 3047 | 0.020 | 0.952 | 0.020 | 0.782 | 0.782 | 0.280 |
| true 2, correct | 428 | 0.857 | 0.082 | 0.091 | 0.614 | 0.614 | 0.273 |

For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in 4.6% of cases.

Ranked ophthalmologist review list (most suspicious first): `review_0_2_val.csv` (432 images).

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

| case | n | median P(grade≥3) | fellow eye true ≥3 | fellow eye predicted ≥3 | rescued to ≥3 by balanced fellow-eye decoder | rescued to ≥3 by design A head |
|---|---|---|---|---|---|---|
| true 3 → predicted 2 | 37 | 0.297 | 0.730 | 0.297 | 0.135 | 0.135 |
| true 4 → predicted 2 | 20 | 0.215 | 0.650 | 0.650 | 0.500 | 0.250 |

## 9. Where 'enhance'-quality images lose accuracy

Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):

- true 1 → predicted 0: accept 0.608 → enhance 0.472 (-0.135)
- true 3 → predicted 2: accept 0.250 → enhance 0.333 (+0.083)
- true 2 → predicted 1: accept 0.117 → enhance 0.199 (+0.081)
- true 3 → predicted 4: accept 0.107 → enhance 0.048 (-0.060)
- true 3 → predicted 0: accept 0.071 → enhance 0.024 (-0.048)
- true 4 → predicted 2: accept 0.164 → enhance 0.211 (+0.047)
- true 2 → predicted 3: accept 0.104 → enhance 0.150 (+0.046)
- true 3 → predicted 1: accept 0.060 → enhance 0.024 (-0.036)

## 10. Patient-level 95% CIs for the major confusion rates

| confusion rate | estimate | 95% CI low | 95% CI high |
|---|---|---|---|
| P(pred 2 | true 0) | 0.076 | 0.067 | 0.085 |
| P(pred 1 | true 0) | 0.135 | 0.124 | 0.146 |
| P(pred 0 | true 1) | 0.566 | 0.513 | 0.623 |
| P(pred 0 | true 2) | 0.175 | 0.149 | 0.204 |
| P(pred 2 | true 3) | 0.289 | 0.202 | 0.382 |
| P(pred 2 | true 4) | 0.192 | 0.115 | 0.269 |
| P(pred <3 | true ≥3) | 0.310 | 0.244 | 0.374 |

