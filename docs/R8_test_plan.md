# R8 test plan — whole pipeline

Purpose: be confident in every R8 component **before** the long runs (screen, seed 101), and keep
checking it during and after them. Each test has a pass rule decided in advance; a failure leads to a
fix or a change of method, never to a silent continue. Design decisions use only EyePACS **training /
validation** images or DDR — never the internal test split or the external cohorts.
Results go to `outputs/r8/tests/`; test code is in `r8/tests/`.

Status: ✅ passed · ⚠️ passed with a change · ⏳ pending · 🔁 runs automatically during/after training

## A. Before any long run (gate for the preprocessing screen and seed 101)

| # | Phase | Test | Pass rule | Status |
|---|---|---|---|---|
| A1 | Losses | Ordinal label smoothing: eps 0 equals hard CORAL targets; mass only on adjacent grades; cumulative targets non-increasing | exact | ✅ |
| A2 | Data | Augmentation geometry: flip/rotate/scale keep image, lesion map, anatomy, crop centres aligned (synthetic marker) | map error < 16 px median, crops within jitter | ✅ (8 px) |
| A3 | Preprocessing | Stability under 4 camera shifts (colour temperature, gamma, exposure, green cast), scale-free | lower is better; informs choice | ⚠️ colornorm+Graham dropped |
| A4 | Preprocessing | Lesion visibility (contrast vs surrounding retina) on DDR-val expert masks, per lesion type | must not reduce MA/HE contrast vs raw | ⚠️ Graham ×3.5 MA; colornorm no gain |
| A5 | Preprocessing | Rim artefact (edge halo) vs original Graham | R8 variant ≤ original | ⏳ |
| A6 | Preprocessing | Brightness/contrast invariance of the masked local mean–std candidate vs Graham variant | candidate kept only if better on A3 **and** not worse on A4/A5 | ⏳ |
| A7 | Cache | Integrity: same images, grades, split as source + frozen split; all files readable; no patient in two splits | exact | ⏳ (cache ~20 min) |
| A8 | Data | Audit: near-duplicates across splits, possible inversions, ungradable counts | cross-split duplicates of different patients reported; leaks = 0 or handled | ⏳ |
| A9 | Lesion model | Segmenter on DDR-**test** (held out): Dice per lesion, AUPR | MA ≥ 0.15, HE ≥ 0.30, EX ≥ 0.40 | ⏳ (val already above) |
| A10 | Lesion model | Lesion maps carry grading signal on EyePACS-val: AUROC of predicted lesion burden for referable DR, G1 vs G0 | referable AUROC ≥ 0.70 (old priors 0.48–0.55) | ⏳ |
| A11 | Lesion model | Visual check of overlays (one image per grade) | lesions marked on lesions, not on vessels/rim | ⏳ |
| A12 | Lesion model | Lesion maps under the training augmentation stay on the lesions | as A2 | ⏳ |
| A13 | Label noise | Out-of-fold sanity: OOF QWK, suspects per grade, fellow-eye support rate | suspects concentrated at 0/1/2; weights in [0.3, 1]; no grade loses > 15% | ⏳ |
| A14 | Training | Speed and peak GPU memory at the real R8 settings | fits in 80 GB; time per seed ≤ 20 h | ✅ 41 GB (speed confirmed in the pilot) |
| A15 | Training | Overfit-a-batch: 64 images, loss → near 0, QWK → near 1 | proves the full model + losses can learn | ⏳ |
| A16 | Training | Determinism/resume: kill and resume mid-epoch gives the same sampler order and history | identical history rows | ⏳ |
| A17 | Selection | Window averaging: saved best.pt equals the mean of the window's weights; evaluating it reproduces its val score ± 0.01 | exact / ±0.01 | ⏳ |
| A18 | Evaluation | Preprocessing travels with the checkpoint: evaluation re-applies the training transform | config check + identical predictions on a fixed image | ⏳ |
| A19 | Disk | Space for screen + seed 101 + evaluation | ≥ 10 GB margin at all times | ⏳ (31 GB free; screen checkpoints to be pruned) |

## B. During the runs (automatic, logged every epoch) 🔁

| # | Test | Alarm rule |
|---|---|---|
| B1 | Training loss decreasing per stage; no NaN | NaN or loss up > 20% over 3 epochs |
| B2 | Validation balanced score, per-grade recall, worst camera group | any grade recall = 0 for 3 epochs after stage 2 |
| B3 | Lesion and XAI loss terms actually move (unlike R7's flat 2.6) | flat (< 2% change) over 10 epochs |
| B4 | Screening constraint (NPV ≥ 0.985) met on validation | not met after stage 3 |
| B5 | Throughput and GPU memory | > 25% slower than A14 |

## C. After seed 101 trains (before seeds 202/303 are decided)

| # | Phase | Test | Pass rule |
|---|---|---|---|
| C1 | Calibration | ECE on validation before/after vector temperature; reliability curves | ECE after ≤ before |
| C2 | Decoding | Fellow-eye head + cut-offs fitted on validation; gain on validation only | report; no test peeking |
| C3 | Referral | Coverage vs error on validation; FN/FP among auto-decided cases at 90% coverage | report thresholds before test |
| C4 | Testing | Internal test once, patient-level bootstrap CIs; TTA 6 views vs 2 views | TTA kept only if validation agrees |
| C5 | External | Messidor-2, IDRiD, FDR26 once each; grade bias, AUC, calibration | report (no decisions from them) |
| C6 | XAI | Pointing game / AUPR / Dice@top-k on IDRiD + DDR-test masks; deletion/insertion curves; model-randomisation sanity check; stability across TTA; lesion-removal counterfactual | attribution beats random baseline; randomised model's maps change |
| C7 | Robustness | Corruption sweep (blur, JPEG, noise, colour) on internal test | report degradation curve |
| C8 | Subgroups | Camera/colour groups, image quality thirds | no group with balanced score < overall − 0.10 unflagged |
| C9 | Errors | Error analysis: 0↔1, 0↔2, missed severe, review lists | report |
| C10 | Seeds | After 3 seeds: seed spread, ensemble vs single | report |

## D. Proof of contribution (P13, if approved)

| # | Test |
|---|---|
| D1 | Same-protocol plain RETFound baseline vs R8: paired bootstrap (QWK, F1), DeLong (AUC) |
| D2 | Ablations, one seed each: preprocessing, lesion maps, fellow-eye; each vs full R8 |
| D3 | R8 preprocessing vs original Graham inside the full model (if the variant is claimed as a contribution) |
