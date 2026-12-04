# R8 methodology review — every step, features, drawbacks, evidence, decision

Evidence sources: seeds 1337 (old recipe), 2024 (new recipe), 7 (R7), seed 7 stage 5, the group-A tests
(`docs/R8_test_report.md`), external evaluations (Messidor-2, IDRiD, FDR26). Every "open" decision is resolved by a
sensitivity test (Part D) on **validation only**, against a measured seed-noise floor, before the main run.

## A. What the three earlier runs teach (same balanced score: 0.6·QWK + 0.4·F1, validation)

| Run | What changed | Balanced | G0 / G1 / G2 / G3 / G4 recall | Lesson |
|---|---|---|---|---|
| 1337 | sampling −0.5, class weights −0.25, minority-recall selection | 0.614 | .79 / .27 / .54 / .53 / .55 | Strong rebalancing buys G1–G3 by losing G0 |
| 2024 | sampling −0.25, no class weights, balanced selection | 0.628 | .91 / .13 / .52 / .40 / .49 | Gentle rebalancing: the reverse |
| 7 | 2024 + drop-path 0.2, layer decay 0.65, mass XAI loss, noise weights | 0.629 | .91 / .14 / .42 / .48 / .53 | Additions changed the score by +0.001 (noise level) |
| 7 s5 | late correction stage | 0.596 | .74 / .30 / .41 / .59 / .57 | Same trade-off again |

1. All recipes lie on **one G0-vs-G1 trade-off curve**: sampling/loss weights move the operating point, they did not
   improve the features separating G1 from G0. Gains must come from input and lesion evidence (tests: microaneurysm
   visibility ×3.5–4.2, MA-burden AUROC 0.705 for G1 vs G0), and the operating point is set at decoding.
2. Seed-to-seed spread with an identical recipe is unknown for R8; between 2024 and 7 it was ≤ 0.001 on validation
   but up to 0.013 on test → any R8 choice must beat a **measured noise floor**.
3. Stage 4 (full unfreeze, 14 epochs, ~30% of compute) added ≤ +0.004 (1337, 2024) and nothing for seed 7; stage 5
   (crt) lowered 1337 (0.584 → 0.577 on its own metric).
4. The best epoch came at epoch 30–41; R7's score was within 0.01 of its best from epoch ~17 → most learning happens
   in stages 2–3.

## B. Datasets — features, drawbacks, how R8 handles them

| Set | Role | Features | Drawbacks | R8 handling |
|---|---|---|---|---|
| EyePACS (35,108 img, 17,561 patients) | train / val / internal test | Large, real screening, both eyes, many cameras | Single grader; 73.5% G0; 125/113 test G3/G4; resized to 1024 (MAs 1–3 px); ~0.7% ungradable still graded; no lesion masks, no metadata | Patient split frozen; ungradable rule; OOF noise weights (0.6% of images); native-resolution crops; lesion maps from DDR segmenter; patient-level CIs |
| DDR lesion set (757) | lesion segmenter only | Expert masks, 4 lesion types, own train/val/test | China, different cameras; no NV/ME masks | Segmenter trained on DDR train, thresholds on DDR val, checked once on DDR test; NV/ME not claimed |
| Internal test (5,266) | headline internal | Same domain, patient-disjoint | Not comparable to published Kaggle-test numbers; label noise caps QWK | Reported with CIs; never used for decisions |
| Messidor-2 (1,744, 874 exams) | **primary external** | Adjudicated grades, paired eyes, screening mix | 75 G3, 35 G4 (wide CIs); France only | Main external claim; fellow-eye decoder testable |
| IDRiD (516; official test 103) | second external | Expert grades, many severe cases, India | Small; 25 G1; no patient IDs; model over-grades +0.4 | Report all 516 and the **official 103-image test split** separately (challenge-comparable) |
| FDR26 (2,999) | domain-shift stress test | Large, balanced, demographics | ALFEDIAM grades (model under-grades −0.9); cropped; no laterality | Reported as stress test, not as an accuracy claim |

## C. Methodology steps — features, drawbacks, evidence, decision

| Step | Feature | Drawback / risk | Evidence | Decision |
|---|---|---|---|---|
| Field extraction + compressed cache | One clean field per image, 7.5 GB | JPEG q95 adds tiny artefacts | Integrity test passed | Keep |
| Quality (A1 + detail rule) | 5 axes + direct retinal-detail check | A1 alone accepted blank images | 136/176 lowest-detail accepted by A1 | **Changed** (ungradable rule) |
| Preprocessing | Retina-masked Graham / masked mean–std norm | Each has a weak spot (stability vs exudates) | A3–A6 | **Open → S1** (screen) |
| **ALPP learned enhancement** | Per-image mixing of 4 enhancement branches | Now runs ON TOP of the new preprocessing (double enhancement); all old runs used it over CLAHE | Code check | **Open → S2** (on/off) |
| Resolution | Global 512, crops 320 native | 640 global costs memory/time | 41 GB at 512 | **Open → S8** (640 if it fits and helps) |
| Lesion segmenter + maps | Real lesion evidence (DDR) | DDR→EyePACS domain gap; MA Dice 0.29 | A9–A11 | Keep; binary pseudo-masks |
| Lesion experts (MoE) | Lesion-specific evidence, XAI source | Lesion loss scale | 322 → 6.8 after prior init | Keep → **S3** (weight 0.3 vs 0.1) |
| Backbone RETFound + LoRA | Strongest fundus model | — | Overfit test passed | Keep |
| Fusion / gating | Global + crops + anatomy | Anatomy from a weak disc/macula detector | Inversion audit inconclusive | Keep (flip augmentation covers side) |
| Fellow-eye | +0.03–0.04 QWK measured | Unpaired eyes fall back | Messidor-2 paired | Keep (decoder + head on embeddings) |
| CORAL ordinal head | Monotone grades | Ladder at 10× LR → threshold jumps | Score swings on memorised data | **Open → S4** (ladder LR 10 vs 3) |
| Loss terms | Grading terms + lesion + XAI | Contrastive grows with memory; 9 terms | A14b | **Open → S3/S5** |
| Label smoothing 0.1 | Absorbs boundary noise | Could blur G0/G1 further | Untested in training | **Open → S5** (0 vs 0.1) |
| Under-grading penalty 0.15 | Fewer FN | Raised FP in stage 5 (at 0.5) | 7 s5 | **Open → S6** (0 vs 0.15) |
| Sampling −0.25 | Balanced trade-off | Only moves the operating point | Part A | Keep; operating point set at decoding |
| Label-noise weights | 0.6% of images, fellow-eye backed | Weak OOF model | A13 | Keep (tightened) |
| Augmentation (rot/scale/colour/JPEG/noise/blur) | Robustness to camera/site | Slows learning | A15 vs A15b | Keep (needed for external shifts) |
| Selection (3-epoch window, averaged weights) | Removes lucky-epoch bias | — | A16, A17 | Keep |
| Stage plan 5/12/14/14/3 | Protects pretrained features | Stage 4 gave ≤ +0.004 for ~30% of compute | Part A | Kept for the main run. 4 Dec: seed 101's stage 4 at backbone lr 1e-4 declined (0.679 → 0.655); rerun at 5e-5 with lambda_XAI held at 0.02 (R8_methodology_plan.md section 5) |
| Calibration / decoding / referral (P8) | Cut-offs, fellow-eye, uncertainty referral | **Not built yet** | — | **Build + test on the pilot model before the main run** |
| Evaluation + TTA + externals (P9) | 6-view TTA, 4 cohorts, CIs | **Not built yet for R8** | — | **Build + test on the pilot model** |
| XAI (P10) | Crop-level attribution, expert masks, faithfulness | **Not built yet** | — | **Build + test on the pilot model** |
| Domain adversarial (A11), temporal (A7) | — | No domain labels used / no follow-up data | Idle in all runs | Off; not claimed |

## D. Sensitivity tests (validation only; one factor at a time against a baseline)

Baseline = current R8 settings with the preprocessing chosen in S1. Each test = identical short run (stages 2/3/3
epochs, 6,000 images/epoch, ≈2.5 h). Scored by the 3-epoch-mean balanced score **and** threshold-free measures
(referable AUC, mean one-vs-rest AUC, G1-vs-G0 AUC) so the operating point does not decide. A change is adopted only if
it beats the baseline by more than the measured noise floor (S0).

| ID | Question | Runs |
|---|---|---|
| S0 | Noise floor: baseline repeated with a second seed | 1 |
| S1 | Preprocessing: raw / retina-masked Graham / masked mean–std | 3 (already queued) |
| S2 | ALPP on vs off (with the S1 winner) | 1 |
| S3 | Lesion-loss weight 0.3 vs 0.1 | 1 |
| S4 | CORAL ladder LR ×10 vs ×3 | 1 |
| S5 | Label smoothing 0.1 vs 0 | 1 |
| S6 | Under-grading penalty 0.15 vs 0 (stage 3 in short runs) | 1 |
| S7 | Lesion maps on vs off (biggest claimed contribution) | 1 |
| S8 | Global 640 vs 512 (memory + speed first) | 1 |

Then the 16-epoch pilot with the final settings, and P8–P10 built and tested on the pilot checkpoint.
GPU time: S1 7.5 h + S0, S2–S8 ≈ 20 h + pilot ≈ 7 h + P8–P10 tests ≈ 3 h ≈ **37 h** after run_all.
Limitation: short runs rank early learning; a factor that only matters late (stage 4) cannot be judged this way.
