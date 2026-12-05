# R8 final comparison

All models decoded by the same validation-fitted procedure (calibration, fellow-eye blend, cut-offs). 95% CIs: patient-level bootstrap. Balanced = 0.6·QWK + 0.4·macro F1.

## EyePACS internal test

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R9_ensemble | 5266 | 0.725 [0.704–0.746] | 0.826 [0.805–0.845] | 0.575 | 0.813 | 0.949 | 0.977 | 0.94 / 0.25 / 0.51 / 0.52 / 0.65 | -0.06 |
| R9_best | 5266 | 0.714 [0.693–0.735] | 0.816 [0.795–0.836] | 0.560 | 0.807 | 0.945 | 0.975 | 0.93 / 0.27 / 0.53 / 0.33 / 0.70 | -0.06 |
| R8_seed101 | 5266 | 0.684 [0.662–0.706] | 0.783 [0.759–0.807] | 0.536 | 0.788 | 0.919 | 0.968 | 0.92 / 0.18 / 0.50 / 0.43 / 0.58 | -0.07 |

Paired tests, R9_ensemble vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R9_best | +0.012 [+0.003, +0.022] | 0.012 | +0.010 [+0.003, +0.017] | 0.004 | +0.004 | 7.68e-05 |
| R8_seed101 | +0.041 [+0.028, +0.054] | 0.004 | +0.043 [+0.032, +0.054] | 0.004 | +0.030 | 6.75e-15 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R9_ensemble | 0.84 | 127 / 297 | 42 / 86 |
| R9_best | 0.85 | 135 / 318 | 48 / 84 |
| R8_seed101 | 0.84 | 206 / 333 | 25 / 106 |

## Messidor-2

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R9_ensemble | 1744 | 0.727 [0.696–0.753] | 0.799 [0.768–0.826] | 0.618 | 0.683 | 0.958 | 0.985 | 0.77 / 0.42 / 0.59 / 0.80 / 0.71 | +0.10 |
| R9_best | 1744 | 0.731 [0.700–0.755] | 0.795 [0.761–0.824] | 0.635 | 0.681 | 0.957 | 0.985 | 0.74 / 0.48 / 0.66 / 0.67 / 0.80 | +0.11 |
| R8_seed101 | 1744 | 0.733 [0.703–0.758] | 0.821 [0.793–0.843] | 0.599 | 0.722 | 0.951 | 0.982 | 0.89 / 0.24 / 0.61 / 0.76 / 0.57 | -0.03 |

Paired tests, R9_ensemble vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R9_best | -0.004 [-0.020, +0.011] | 1 | +0.004 [-0.005, +0.013] | 1 | +0.000 | 1 |
| R8_seed101 | -0.006 [-0.029, +0.017] | 1 | -0.022 [-0.043, -0.004] | 0.12 | +0.007 | 0.275 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R9_ensemble | 0.67 | 18 / 72 | 36 / 91 |
| R9_best | 0.68 | 20 / 77 | 37 / 88 |
| R8_seed101 | 0.75 | 47 / 80 | 12 / 74 |

## IDRiD (all 516)

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R9_ensemble | 516 | 0.708 [0.676–0.735] | 0.849 [0.822–0.873] | 0.495 | 0.568 | 0.979 | 0.919 | 0.80 / 0.24 / 0.30 / 0.66 / 0.66 | +0.22 |
| R9_best | 516 | 0.708 [0.675–0.735] | 0.840 [0.807–0.865] | 0.510 | 0.574 | 0.976 | 0.919 | 0.75 / 0.32 / 0.40 / 0.57 / 0.68 | +0.21 |
| R8_seed101 | 516 | 0.694 [0.662–0.722] | 0.831 [0.799–0.857] | 0.489 | 0.587 | 0.974 | 0.912 | 0.84 / 0.12 / 0.42 / 0.52 / 0.66 | +0.18 |

Paired tests, R9_ensemble vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R9_best | -0.000 [-0.016, +0.016] | 0.93 | +0.009 [-0.003, +0.023] | 0.456 | +0.003 | 0.162 |
| R8_seed101 | +0.013 [-0.008, +0.034] | 0.456 | +0.018 [+0.004, +0.032] | 0.024 | +0.005 | 0.206 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R9_ensemble | 0.50 | 7 / 21 | 5 / 15 |
| R9_best | 0.51 | 7 / 24 | 5 / 18 |
| R8_seed101 | 0.53 | 12 / 22 | 0 / 23 |

## IDRiD official test split (103)

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R9_ensemble | 103 | 0.675 [0.600–0.734] | 0.818 [0.737–0.875] | 0.462 | 0.515 | 0.952 | 0.901 | 0.74 / 0.40 / 0.22 / 0.58 / 0.62 | +0.20 |
| R9_best | 103 | 0.636 [0.560–0.700] | 0.786 [0.711–0.844] | 0.412 | 0.447 | 0.948 | 0.897 | 0.56 / 0.20 / 0.28 / 0.47 / 0.62 | +0.22 |
| R8_seed101 | 103 | 0.671 [0.587–0.741] | 0.793 [0.702–0.858] | 0.488 | 0.563 | 0.950 | 0.905 | 0.71 / 0.20 / 0.47 / 0.53 / 0.62 | +0.24 |

Paired tests, R9_ensemble vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R9_best | +0.039 [-0.002, +0.080] | 0.408 | +0.032 [-0.003, +0.068] | 0.408 | +0.004 | 1 |
| R8_seed101 | +0.004 [-0.033, +0.044] | 1 | +0.025 [-0.006, +0.059] | 0.44 | +0.001 | 1 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R9_ensemble | 0.39 | 2 / 7 | 1 / 4 |
| R9_best | 0.45 | 2 / 8 | 3 / 6 |
| R8_seed101 | 0.45 | 4 / 4 | 0 / 8 |

## FDR26

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R9_ensemble | 2999 | 0.493 [0.472–0.511] | 0.618 [0.592–0.644] | 0.305 | 0.341 | 0.878 | 0.906 | 0.98 / 0.02 / 0.14 / 0.27 / 0.45 | -0.87 |
| R9_best | 2999 | 0.493 [0.472–0.512] | 0.623 [0.598–0.648] | 0.296 | 0.335 | 0.866 | 0.901 | 0.97 / 0.02 / 0.15 / 0.19 / 0.51 | -0.84 |
| R8_seed101 | 2999 | 0.500 [0.480–0.519] | 0.625 [0.599–0.650] | 0.312 | 0.342 | 0.873 | 0.901 | 0.95 / 0.03 / 0.22 / 0.26 / 0.39 | -0.84 |

Paired tests, R9_ensemble vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R9_best | +0.000 [-0.006, +0.006] | 0.906 | -0.005 [-0.010, +0.001] | 0.36 | +0.012 | 8.87e-12 |
| R8_seed101 | -0.007 [-0.016, +0.002] | 0.456 | -0.007 [-0.016, +0.002] | 0.486 | +0.006 | 0.486 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R9_ensemble | 0.75 | 610 / 723 | 5 / 9 |
| R9_best | 0.76 | 605 / 718 | 4 / 10 |
| R8_seed101 | 0.72 | 576 / 649 | 5 / 25 |

## Published results (values from memory — verify against each paper before citing)

| study | training data | test set | metric | reported |
|---|---|---|---|---|
| Kaggle 2015 winner (Graham) | Kaggle EyePACS, full resolution, ensemble | official Kaggle test (53k) | QWK | ~0.85 |
| Gulshan et al. 2016, JAMA | ~128k images, 3-7 graders each (private) | Messidor-2 | referable AUC | ~0.99 |
| Gargeya & Leng 2017, Ophthalmology | EyePACS | Messidor-2 | AUC | ~0.94 |
| Voets et al. 2019, PLoS One | public Kaggle EyePACS only | Messidor-2 | referable AUC | ~0.85 |
| Zhou et al. 2023 (RETFound), Nature | fine-tuned on each target set (in-domain) | IDRiD / Messidor-2 | macro AUROC | ~0.82 / ~0.88 |

## XAI vs expert masks (IDRiD + DDR test)

| method | pointing | AUPR | Dice@k |
|---|---|---|---|
| hires_gxi | 0.497 | 0.095 | 0.154 |
| token_cam | 0.275 | 0.090 | 0.109 |
| lesion_ev | 0.706 | 0.323 | 0.377 |
| random | 0.105 | 0.033 | 0.032 |