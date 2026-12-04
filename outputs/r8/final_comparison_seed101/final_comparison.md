# R8 final comparison

All models decoded by the same validation-fitted procedure (calibration, fellow-eye blend, cut-offs). 95% CIs: patient-level bootstrap. Balanced = 0.6·QWK + 0.4·macro F1.

## EyePACS internal test

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R8_seed101 | 5266 | 0.684 [0.662–0.706] | 0.783 [0.759–0.807] | 0.536 | 0.788 | 0.919 | 0.968 | 0.92 / 0.18 / 0.50 / 0.43 / 0.58 | -0.07 |
| R7_seed7 | 5266 | 0.640 [0.614–0.662] | 0.737 [0.708–0.761] | 0.495 | 0.728 | 0.894 | 0.958 | 0.87 / 0.23 / 0.33 / 0.61 / 0.47 | -0.05 |
| seed2024 | 5266 | 0.658 [0.633–0.680] | 0.749 [0.721–0.773] | 0.521 | 0.758 | 0.899 | 0.952 | 0.89 / 0.17 / 0.44 / 0.54 / 0.55 | -0.05 |
| seed1337 | 5266 | 0.653 [0.629–0.676] | 0.747 [0.721–0.773] | 0.512 | 0.749 | 0.893 | 0.948 | 0.88 / 0.17 / 0.42 / 0.46 / 0.61 | -0.04 |

Paired tests, R8_seed101 vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R7_seed7 | +0.045 [+0.027, +0.062] | 0.00599 | +0.046 [+0.029, +0.064] | 0.00599 | +0.025 | 1.05e-06 |
| seed2024 | +0.026 [+0.007, +0.044] | 0.006 | +0.034 [+0.017, +0.051] | 0.00599 | +0.020 | 0.000106 |
| seed1337 | +0.031 [+0.012, +0.052] | 0.00599 | +0.036 [+0.020, +0.054] | 0.00599 | +0.026 | 2.33e-06 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R8_seed101 | 0.84 | 206 / 333 | 25 / 106 |
| R7_seed7 | 0.90 | 389 / 423 | 57 / 103 |
| seed2024 | 0.89 | 316 / 355 | 81 / 146 |
| seed1337 | 0.89 | 318 / 384 | 69 / 135 |

## Messidor-2

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R8_seed101 | 1744 | 0.733 [0.703–0.758] | 0.821 [0.793–0.843] | 0.599 | 0.722 | 0.951 | 0.982 | 0.89 / 0.24 / 0.61 / 0.76 / 0.57 | -0.03 |
| R7_seed7 | 1744 | 0.650 [0.613–0.681] | 0.740 [0.698–0.773] | 0.516 | 0.615 | 0.905 | 0.975 | 0.80 / 0.25 / 0.33 / 0.76 / 0.66 | +0.01 |
| seed2024 | 1744 | 0.657 [0.623–0.687] | 0.757 [0.721–0.788] | 0.507 | 0.628 | 0.920 | 0.976 | 0.81 / 0.18 / 0.43 / 0.69 / 0.69 | +0.04 |
| seed1337 | 1744 | 0.643 [0.605–0.674] | 0.746 [0.703–0.780] | 0.490 | 0.634 | 0.914 | 0.962 | 0.81 / 0.21 / 0.48 / 0.43 / 0.60 | -0.01 |

Paired tests, R8_seed101 vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R7_seed7 | +0.082 [+0.055, +0.110] | 0.00599 | +0.082 [+0.057, +0.108] | 0.00599 | +0.046 | 8.56e-09 |
| seed2024 | +0.075 [+0.048, +0.100] | 0.00599 | +0.064 [+0.040, +0.088] | 0.00599 | +0.031 | 1.68e-05 |
| seed1337 | +0.089 [+0.058, +0.123] | 0.00599 | +0.076 [+0.047, +0.105] | 0.00599 | +0.037 | 1.44e-06 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R8_seed101 | 0.75 | 47 / 80 | 12 / 74 |
| R7_seed7 | 0.82 | 129 / 145 | 51 / 86 |
| seed2024 | 0.81 | 95 / 103 | 64 / 101 |
| seed1337 | 0.84 | 100 / 120 | 38 / 85 |

## IDRiD (all 516)

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R8_seed101 | 516 | 0.694 [0.662–0.722] | 0.831 [0.799–0.857] | 0.489 | 0.587 | 0.974 | 0.912 | 0.84 / 0.12 / 0.42 / 0.52 / 0.66 | +0.18 |
| R7_seed7 | 516 | 0.633 [0.600–0.661] | 0.778 [0.741–0.808] | 0.416 | 0.490 | 0.970 | 0.894 | 0.77 / 0.24 / 0.22 / 0.34 / 0.77 | +0.45 |
| seed2024 | 516 | 0.650 [0.617–0.680] | 0.791 [0.753–0.822] | 0.439 | 0.527 | 0.973 | 0.899 | 0.79 / 0.16 / 0.33 / 0.35 / 0.76 | +0.37 |
| seed1337 | 516 | 0.631 [0.598–0.662] | 0.770 [0.734–0.804] | 0.423 | 0.519 | 0.962 | 0.876 | 0.70 / 0.16 / 0.49 / 0.17 / 0.77 | +0.31 |

Paired tests, R8_seed101 vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R7_seed7 | +0.061 [+0.029, +0.092] | 0.014 | +0.053 [+0.026, +0.082] | 0.014 | +0.004 | 0.558 |
| seed2024 | +0.044 [+0.014, +0.075] | 0.02 | +0.040 [+0.012, +0.070] | 0.032 | +0.001 | 0.804 |
| seed1337 | +0.063 [+0.036, +0.091] | 0.00899 | +0.061 [+0.034, +0.092] | 0.00899 | +0.012 | 0.12 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R8_seed101 | 0.53 | 12 / 22 | 0 / 23 |
| R7_seed7 | 0.61 | 21 / 22 | 8 / 26 |
| seed2024 | 0.61 | 22 / 22 | 10 / 29 |
| seed1337 | 0.76 | 17 / 20 | 13 / 31 |

## IDRiD official test split (103)

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R8_seed101 | 103 | 0.671 [0.587–0.741] | 0.793 [0.702–0.858] | 0.488 | 0.563 | 0.950 | 0.905 | 0.71 / 0.20 / 0.47 / 0.53 / 0.62 | +0.24 |
| R7_seed7 | 103 | 0.567 [0.492–0.634] | 0.721 [0.636–0.794] | 0.336 | 0.388 | 0.932 | 0.858 | 0.56 / 0.20 / 0.22 / 0.21 / 0.69 | +0.50 |
| seed2024 | 103 | 0.628 [0.552–0.693] | 0.766 [0.691–0.828] | 0.421 | 0.466 | 0.947 | 0.886 | 0.62 / 0.40 / 0.28 / 0.37 / 0.69 | +0.37 |
| seed1337 | 103 | 0.576 [0.495–0.646] | 0.714 [0.625–0.789] | 0.370 | 0.417 | 0.948 | 0.863 | 0.41 / 0.60 / 0.50 / 0.11 / 0.62 | +0.37 |

Paired tests, R8_seed101 vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R7_seed7 | +0.104 [+0.023, +0.182] | 0.07 | +0.071 [-0.002, +0.155] | 0.384 | +0.018 | 1 |
| seed2024 | +0.043 [-0.028, +0.122] | 1 | +0.026 [-0.039, +0.102] | 1 | +0.004 | 1 |
| seed1337 | +0.095 [+0.030, +0.166] | 0.018 | +0.079 [+0.019, +0.149] | 0.032 | +0.002 | 1 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R8_seed101 | 0.45 | 4 / 4 | 0 / 8 |
| R7_seed7 | 0.61 | 6 / 7 | 2 / 9 |
| seed2024 | 0.60 | 8 / 8 | 3 / 8 |
| seed1337 | 0.73 | 4 / 5 | 4 / 7 |

## FDR26

| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |
|---|---|---|---|---|---|---|---|---|---|
| R8_seed101 | 2999 | 0.500 [0.480–0.519] | 0.625 [0.599–0.650] | 0.312 | 0.342 | 0.873 | 0.901 | 0.95 / 0.03 / 0.22 / 0.26 / 0.39 | -0.84 |
| R7_seed7 | 2999 | 0.492 [0.473–0.511] | 0.620 [0.595–0.645] | 0.299 | 0.331 | 0.874 | 0.910 | 0.96 / 0.03 / 0.15 / 0.30 / 0.37 | -0.87 |
| seed2024 | 2999 | 0.485 [0.465–0.505] | 0.604 [0.577–0.630] | 0.307 | 0.339 | 0.851 | 0.889 | 0.95 / 0.04 / 0.16 / 0.25 / 0.45 | -0.85 |
| seed1337 | 2999 | 0.454 [0.434–0.474] | 0.575 [0.548–0.600] | 0.273 | 0.305 | 0.831 | 0.872 | 0.94 / 0.04 / 0.17 / 0.22 / 0.30 | -0.90 |

Paired tests, R8_seed101 vs comparator (same images; p Holm-corrected within this cohort):

| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |
|---|---|---|---|---|---|---|
| R7_seed7 | +0.008 [-0.004, +0.020] | 0.534 | +0.005 [-0.007, +0.018] | 0.812 | -0.002 | 0.812 |
| seed2024 | +0.015 [+0.002, +0.028] | 0.104 | +0.021 [+0.008, +0.035] | 0.00699 | +0.022 | 7.75e-05 |
| seed1337 | +0.045 [+0.033, +0.058] | 0.00699 | +0.050 [+0.036, +0.063] | 0.00699 | +0.042 | 6.89e-13 |

Referral (automatic decisions only):

| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |
|---|---|---|---|
| R8_seed101 | 0.72 | 576 / 649 | 5 / 25 |
| R7_seed7 | 0.74 | 696 / 711 | 9 / 20 |
| seed2024 | 0.76 | 701 / 704 | 9 / 33 |
| seed1337 | 0.78 | 689 / 699 | 16 / 45 |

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
| hires_gxi | 0.484 | 0.084 | 0.138 |
| token_cam | 0.092 | 0.067 | 0.078 |
| lesion_ev | 0.729 | 0.308 | 0.365 |
| random | 0.105 | 0.033 | 0.032 |