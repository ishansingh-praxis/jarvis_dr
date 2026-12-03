# Diagnostics: seed2024 vs seed1337

17 epochs of seed2024 so far (last: s2_lora e12). Checkpoints are compared on the balanced objective 0.6·QWK + 0.4·F1, so the two seeds' different selection rules don't bias the comparison.

## Drawbacks found → proposed change for seed 7

| # | Drawback (measured) | Proposed fix for seed 7 |
|---|---|---|
| 1 | Grade 3 recall regressed (0.53 → 0.46, validation, best epochs) | raise this grade's sampling share for seed 7 (soften noise weights if g=1, or move the sampler power from −0.25 toward −0.35) |
| 2 | Grade 4 recall regressed (0.55 → 0.48, validation, best epochs) | raise this grade's sampling share for seed 7 (soften noise weights if g=1, or move the sampler power from −0.25 toward −0.35) |
| 3 | Grade-1 recall below 0.12: the model almost never calls mild DR | soften the label-noise weight for grade-1 images (0.3 → 0.6) or exclude grade 1 from down-weighting |

## 1. Best epoch per stage (validation)

| Stage | seed2024 best (epoch) | QWK | F1 | Acc | refAUC | seed1337 best (epoch) | QWK | F1 | Δ balanced |
|---|---|---|---|---|---|---|---|---|---|
| s1_frozen | 0.437 (e5/5) | 0.502 | 0.339 | 0.711 | 0.805 | 0.458 (e5) | 0.511 | 0.377 | -0.021 |
| s2_lora | 0.600 (e11/12) | 0.680 | 0.481 | 0.760 | 0.883 | 0.612 (e8) | 0.692 | 0.492 | -0.012 |

## 2. Per-grade recall (validation)

| | G0 | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|
| seed2024 latest (s2_lora e12) | 0.91 | 0.09 | 0.43 | 0.45 | 0.49 |
| seed1337 same point | 0.87 | 0.11 | 0.40 | 0.54 | 0.61 |
| seed2024 best so far (e16) | 0.91 | 0.08 | 0.42 | 0.46 | 0.48 |
| seed1337 best up to the same epoch (e13) | 0.93 | 0.05 | 0.36 | 0.53 | 0.55 |

## 3. What the model actually saw (realised class mix, latest epoch)

| | G0 | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|
| seed2024 | 0.508 | 0.129 | 0.243 | 0.067 | 0.054 |
| seed1337 same point | 0.374 | 0.197 | 0.239 | 0.111 | 0.079 |
| natural train mix | 0.734 | 0.069 | 0.151 | 0.025 | 0.020 |

Hardness by grade (mining weight drivers): G0 0.46, G1 1.26, G2 1.68, G3 1.23, G4 1.45

## 4. Loss-term health (per stage: first → last epoch)

| Stage | ord | hier | bnd | con | les | cbf | xai | dqk |
|---|---|---|---|---|---|---|---|---|
| s1_frozen | 0.412→0.372 | 0.845→0.632 | 0.934→0.806 | 3.360→3.308 | 56.912→7.331 | 0.602→0.546 | 0.000→0.000 | 0.779→0.574 |
| s2_lora | 0.385→0.287 | 0.637→0.456 | 0.824→0.553 | 3.336→3.123 | 6.624→2.751 | 0.569→0.413 | 0.000→0.000 | 0.593→0.399 |

## 5. Overfitting and stability

- **s1_frozen**: last-6-epoch slopes: train loss -3.4791/epoch, balanced val score +0.0553/epoch; val-QWK SD around the trend 0.0353; best at e5 of 5
- **s2_lora**: last-6-epoch slopes: train loss -0.0200/epoch, balanced val score +0.0022/epoch; val-QWK SD around the trend 0.0321; best at e11 of 12

## 6. Checkpoint selection

- selected so far (by the run's own rule): epoch 16 (s2_lora e11): QWK 0.680, F1 0.481
- highest val QWK: epoch 17 (s2_lora e12): QWK 0.680

