# Diagnostics: seed1337 vs seed1337

48 epochs of seed1337 so far (last: s5_crt e3). Checkpoints are compared on the balanced objective 0.6·QWK + 0.4·F1, so the two seeds' different selection rules don't bias the comparison.

## Drawbacks found → proposed change for seed 7

| # | Drawback (measured) | Proposed fix for seed 7 |
|---|---|---|
| 1 | `xai` loss flat in s3_unfreeze (0.990 ± 0.000): that branch is not learning | check the term's gradient path / weight before seed 7 |
| 2 | `xai` loss flat in s4_full (0.990 ± 0.000): that branch is not learning | check the term's gradient path / weight before seed 7 |
| 3 | `les` loss flat in s5_crt (2.621 ± 0.003): that branch is not learning | check the term's gradient path / weight before seed 7 |
| 4 | `xai` loss flat in s5_crt (0.990 ± 0.000): that branch is not learning | check the term's gradient path / weight before seed 7 |
| 5 | Overfitting in s2_lora: train loss still falling (-0.018/epoch) while validation is flat/down | cut s2_lora epochs (best came at e8), or raise drop-path / lower the backbone LR |
| 6 | Unstable validation in s2_lora (QWK SD 0.031 around the trend) | selection may be picking noise; consider averaging the last checkpoints or a larger --max-val |
| 7 | Overfitting in s3_unfreeze: train loss still falling (-0.009/epoch) while validation is flat/down | cut s3_unfreeze epochs (best came at e7), or raise drop-path / lower the backbone LR |
| 8 | s4_full peaked early (e3 of 14) | shorten s4_full for seed 7 and give the time to the next stage |
| 9 | Selected checkpoint gives up >0.02 val QWK vs the best-QWK epoch | re-weight the selection objective for seed 7 |
| 10 | Grade 1 over-predicted on test (precision 0.120, 7.3 false alarms per correct call) | reduce that grade's sampling share, or let the decoder thresholds absorb it |
| 11 | Calibration error 0.053 on test | check the temperature calibrator fit |
| 12 | External drop 0.109 QWK (domain shift) | stronger colour/contrast augmentation or domain-aware calibration |

## 1. Best epoch per stage (validation)

| Stage | seed1337 best (epoch) | QWK | F1 | Acc | refAUC | seed1337 best (epoch) | QWK | F1 | Δ balanced |
|---|---|---|---|---|---|---|---|---|---|
| s1_frozen | 0.458 (e5/5) | 0.511 | 0.377 | 0.671 | 0.802 | 0.458 (e5) | 0.511 | 0.377 | +0.000 |
| s2_lora | 0.612 (e8/12) | 0.692 | 0.492 | 0.766 | 0.881 | 0.612 (e8) | 0.692 | 0.492 | +0.000 |
| s3_unfreeze | 0.628 (e7/14) | 0.715 | 0.497 | 0.738 | 0.900 | 0.628 (e7) | 0.715 | 0.497 | +0.000 |
| s4_full | 0.631 (e3/14) | 0.718 | 0.500 | 0.742 | 0.902 | 0.631 (e3) | 0.718 | 0.500 | +0.000 |
| s5_crt | 0.599 (e3/3) | 0.669 | 0.493 | 0.633 | 0.897 | 0.599 (e3) | 0.669 | 0.493 | +0.000 |

## 2. Per-grade recall (validation)

| | G0 | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|
| seed1337 latest (s5_crt e3) | 0.69 | 0.44 | 0.50 | 0.48 | 0.55 |
| seed1337 same point | 0.69 | 0.44 | 0.50 | 0.48 | 0.55 |
| seed1337 best so far (e34) | 0.87 | 0.18 | 0.45 | 0.48 | 0.56 |
| seed1337 best (e34) | 0.87 | 0.18 | 0.45 | 0.48 | 0.56 |

## 3. What the model actually saw (realised class mix, latest epoch)

| | G0 | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|
| seed1337 | 0.164 | 0.286 | 0.220 | 0.187 | 0.143 |
| seed1337 same point | 0.164 | 0.286 | 0.220 | 0.187 | 0.143 |
| natural train mix | 0.734 | 0.069 | 0.151 | 0.025 | 0.020 |

Hardness by grade (mining weight drivers): G0 0.57, G1 1.26, G2 1.28, G3 0.66, G4 0.15

## 4. Loss-term health (per stage: first → last epoch)

| Stage | ord | hier | bnd | con | les | cbf | xai | dqk |
|---|---|---|---|---|---|---|---|---|
| s1_frozen | 0.479→0.395 | 0.752→0.548 | 1.122→0.819 | 3.486→3.335 | 57.026→7.484 | 0.696→0.566 | 0.000→0.000 | 0.719→0.513 |
| s2_lora | 0.404→0.316 | 0.564→0.426 | 0.843→0.603 | 3.364→3.136 | 6.747→2.731 | 0.578→0.430 | 0.000→0.000 | 0.541→0.385 |
| s3_unfreeze | 0.329→0.264 | 0.439→0.320 | 0.637→0.484 | 3.156→2.987 | 2.744→2.631 | 0.442→0.312 | 0.990→0.990 | 0.393→0.334 |
| s4_full | 0.270→0.221 | 0.320→0.214 | 0.496→0.364 | 2.996→2.770 | 2.618→2.607 | 0.322→0.224 | 0.990→0.990 | 0.330→0.289 |
| s5_crt | 0.211→0.199 | 0.172→0.149 | 0.310→0.285 | 2.429→2.344 | 2.622→2.617 | 0.214→0.190 | 0.990→0.990 | 0.229→0.223 |

## 5. Overfitting and stability

- **s1_frozen**: last-6-epoch slopes: train loss -3.5026/epoch, balanced val score +0.0343/epoch; val-QWK SD around the trend 0.0345; best at e5 of 5
- **s2_lora**: last-6-epoch slopes: train loss -0.0183/epoch, balanced val score -0.0004/epoch; val-QWK SD around the trend 0.0311; best at e8 of 12
- **s3_unfreeze**: last-6-epoch slopes: train loss -0.0087/epoch, balanced val score -0.0008/epoch; val-QWK SD around the trend 0.0065; best at e7 of 14
- **s4_full**: last-6-epoch slopes: train loss -0.0043/epoch, balanced val score +0.0012/epoch; val-QWK SD around the trend 0.0075; best at e3 of 14

## 6. Checkpoint selection

- selected so far (by the run's own rule): epoch 41 (s4_full e10): QWK 0.681, F1 0.513
- highest val QWK: epoch 34 (s4_full e3): QWK 0.718

## 7. Test set (model's own decoder)

| | QWK | Acc | Macro-F1 | ECE | External QWK |
|---|---|---|---|---|---|
| seed1337 | 0.691 | 0.706 | 0.509 | 0.053 | 0.582 |
| seed1337 | 0.691 | 0.706 | 0.509 | 0.053 | 0.582 |

| Grade | n true | n predicted | precision | recall | false positives per TP | ref precision | ref recall |
|---|---|---|---|---|---|---|---|
| 0 | 3878 | 3479 | 0.893 | 0.801 | 0.12 | 0.893 | 0.801 |
| 1 | 368 | 731 | 0.120 | 0.239 | 7.31 | 0.120 | 0.239 |
| 2 | 782 | 769 | 0.514 | 0.505 | 0.95 | 0.514 | 0.505 |
| 3 | 125 | 189 | 0.323 | 0.488 | 2.10 | 0.323 | 0.488 |
| 4 | 113 | 98 | 0.694 | 0.602 | 0.44 | 0.694 | 0.602 |

XAI (test): lesion_attr_dice 0.001, lesion_attr_iou 0.000, pointing_game 0.000, attribution_consistency 0.001, counterfactual_delta_p 0.009, lesion_expert_auroc 0.894

Decoders (test): model_decoder QWK 0.691 F1 0.509; balanced_thresholds QWK 0.715 F1 0.506; balanced_fellow_eye QWK 0.739 F1 0.501; qwk_only_thresholds QWK 0.721 F1 0.454; qwk_only_fellow_eye QWK 0.746 F1 0.463

