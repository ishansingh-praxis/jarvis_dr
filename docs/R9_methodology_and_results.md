# R8 → R9: methodology, results and reviewer brief

**Date:** 5 Dec 2026. **Scope:** five-grade diabetic-retinopathy grading trained only on public EyePACS 2015, evaluated on a held-out EyePACS test split and four external cohorts that were never trained on.
**Sources for every number:** `outputs/r9/final_comparison/final_comparison.md`, `outputs/r9/report/R9_report.pdf`, `outputs/r9/run/history.csv`, `outputs/r9/stack/stack_results.json`, `outputs/r8/final_comparison_seed101/final_comparison.md`, `outputs/r8/report/tables/baselines_v2.csv`, and the tracked `decoded_*.npz` prediction files. Interactive version: the study dashboard, section I.

Balanced score = 0.6·QWK + 0.4·macro F1 (primary metric, fixed before R8). Per-grade recall is always reported with it.

---

## 1. Problem and research gaps

Grades: 0 = no DR, 1 = mild, 2 = moderate, 3 = severe NPDR, 4 = PDR. The earlier pipeline (study seeds 1337, 2024 and 7 = R7) plateaued at about 0.63 balanced on validation, whatever the recipe. Gaps found in our own runs:

| # | Gap | Evidence | Addressed by |
|---|---|---|---|
| 1 | Mild DR missed | 59–79 % of true G1 called G0; G0-vs-G1 AUC 0.69 | R8 hard-example mining, boundary loss; R9 lesion features, R8 soft labels |
| 2 | Loss spent off-task | lesion + contrastive ≈ 60 % of the loss, flat | R8: contrastive off, lesion weight 0.3 with prior initialisation |
| 3 | Weak lesion evidence | old lesion maps AUROC 0.48–0.55 against experts | R8's own DDR segmenter (Dice MA .29 / HE .37 / EX .60 / SE .42) |
| 4 | Late stages did not help | S4 gain ≤ +0.004; seed-7 S5 corrections −0.02 to −0.04 | R9: S4 = SWA from the best S3 window; S5 = heads only with a G0 guard |
| 5 | Each eye judged alone | fellow eyes share a grade 87 % of the time | R8 fellow-eye blend at decoding; R9 cross-eye fusion in training |
| 6 | Lesion features ignored | 23 features alone: 0.574 balanced, G0-vs-G1 AUC 0.75 | R9 feeds them to the heads |
| 7 | Selection noise | ±0.006 between neighbouring epochs | R8 3-epoch weight-averaged window; R9 snapshot ensemble, held-out decoder |

## 2. Method

**R8 (seed 101).** RETFound MAE ViT-L/16 backbone; GLA-LoRA adapters; raw retinal-field input (512 px global view plus 8 lesion-centred 320 px crops); lesion mixture-of-experts initialised from a lesion prior and guided by R8's own DDR lesion segmenter; CORAL ordinal head plus a hierarchical head; out-of-fold label-noise weights (149 suspect labels at 0.5, 233 ungradable at 0.3); five stages over 48 epochs (5 / 12 / 14 / 14 / 3) at 8,000 images per epoch; selection = best 3-epoch window with averaged weights. After training: 6-view TTA, per-class temperature, fellow-eye blend, cut-offs fitted on validation, and a referral rule (ungradable, high entropy or high TTA spread).

**R9 = R8 plus five changes** (`outputs/r9/run/r9_settings.json`):

1. 23 lesion / image-quality features fed to the heads, with feature dropout 0.3.
2. Both eyes of 8 patients in every batch of 16, a zero-initialised cross-eye fusion block and a learned missing-eye token; the fellow eye is hidden 30 % of the time.
3. Self-distillation from R8 seed 101 on training images only: KL weight 0.3, temperature 2, stages 1–4, off in stage 5.
4. Stage 4 starts from the best stage-3 window, uses a 640 px global view, backbone lr 2e-5 and layer decay 0.75, and keeps a weight average (SWA) of its epochs.
5. Stage 5 freezes the backbone and retrains fusion and heads only (14.9 M of 320 M parameters) with sampling power −0.5. It is kept only if the balanced score improves and G0 recall stays ≥ 0.85.

**Gate:** every epoch had to beat R8's validation balanced score at the same epoch. A failing epoch would be rolled back and retried with a new batch order and lr × 0.7 (at most 3 tries per epoch and 12 per run). All 48 epochs passed on the first attempt. Recall rules were flagged, not enforced (G0 < 0.85 at epochs 2, 3, 5, 6 and 7).

**Selection and ensemble:** best.pt = the average of stage-5 epochs 47–49 (window mean 0.718; best single epoch 0.721). The evaluation ensemble averages best.pt, the stage-4 best checkpoint and the stage-4 SWA. The stage-4 best checkpoint is the SWA weights themselves, so in effect the ensemble is ⅓ best.pt + ⅔ SWA.

**Planned but not built:** a stage-4 cyclic learning rate (cosine was used instead) and a TTA view check.

## 3. Evaluation protocol and statistics

| Item | What was done |
|---|---|
| Split | 35,108 usable EyePACS images from 17,561 patients, split once by patient: 24,575 train / 5,267 validation / 5,266 test (12,293 / 2,634 / 2,634 patients). Frozen for all runs; cross-split duplicate audit in `outputs/r8/audit/`. |
| External cohorts | Messidor-2 (1,744, adjudicated grades), IDRiD (all 516 and the official 103-image test), FDR26 (2,999). Never used for training, selection or calibration. |
| Selection | Validation only. |
| Decoder | Temperature, fellow-eye blend and cut-offs fitted on validation and applied unchanged to every cohort and model. R9's bar uses a held-out decoder (fitted on one patient half of validation, scored on the other). |
| Single use | Test and external cohorts scored once, after every choice was fixed. Post-hoc decoders were chosen on held-out validation, and their test scores are reported even where they lose. |
| Uncertainty | Patient-cluster bootstrap, 1,000 resamples, 95 % percentile intervals. |
| Paired tests | Same resamples for both models; two-sided p; Holm correction within each cohort; DeLong for referable AUC. No correction across cohorts or metrics. |
| XAI | Pointing game, pixel AUPR and Dice@k on IDRiD (81) and DDR test (225) expert masks; random baseline; model-randomisation sanity check. |

## 4. Results

### 4.1 Validation (5,267 images)

| Run | Best epoch | Balanced | G1 recall there |
|---|---|---|---|
| R9 | 47 (S5) | 0.721 | 0.23–0.26 in S5 |
| R8 seed 101 | 29 (S3) | 0.682 | 0.17 |
| R7 / seed 2024 / seed 1337 | 30 / 35 / 34 | 0.629 / 0.628 / 0.631 | 0.13–0.18 |

### 4.2 Test and external cohorts (identical decoding)

Balanced [95 % CI] · QWK · referable AUC; recall G0 / G1 / G2 / G3 / G4.

| Cohort | R9 ensemble | R8 seed 101 | Δ balanced (Holm p) | Δ QWK (Holm p) |
|---|---|---|---|---|
| EyePACS test | 0.725 [0.704–0.746] · 0.826 · 0.949; 0.94 / 0.25 / 0.51 / 0.52 / 0.65 | 0.684 [0.662–0.706] · 0.783 · 0.919; 0.92 / 0.18 / 0.50 / 0.43 / 0.58 | **+0.041** [+0.028, +0.054] (0.004) | **+0.043** (0.004) |
| Messidor-2 | 0.727 · 0.799 · 0.958; 0.77 / 0.42 / 0.59 / 0.80 / 0.71 | 0.733 · 0.821 · 0.951; 0.89 / 0.24 / 0.61 / 0.76 / 0.57 | −0.006 (1.0) | −0.022 [−0.043, −0.004] (0.12) |
| IDRiD (516) | 0.708 · 0.849 · 0.979 | 0.694 · 0.831 · 0.974 | +0.013 (0.46) | **+0.018** (0.024) |
| IDRiD official (103) | 0.675 · 0.818 · 0.952 | 0.671 · 0.793 · 0.950 | +0.004 (1.0) | +0.025 (0.44) |
| FDR26 | 0.493 · 0.618 · 0.878 | 0.500 · 0.625 · 0.873 | −0.007 (0.46) | −0.007 (0.49) |

Earlier recipes on EyePACS test, same decoder: R7 0.640, seed 2024 0.658, seed 1337 0.653. R8 beats all three significantly.

- EyePACS referable AUC: +0.030 (DeLong p 7e-15). The ensemble beats R9 best.pt by +0.012 (p 0.012), mainly through G3 recall (0.52 vs 0.33).
- Referral, EyePACS test, about 84 % automatic: referable DR missed among automatic decisions is 127 for R9 against 206 for R8.
- Messidor-2: R9 over-grades (bias +0.10 vs −0.03), with automatic coverage 67 % vs 75 %; referable DR missed among automatic decisions is 18 vs 47.
- R9 + R8 stacking and averaging gain only +0.004–0.005 on held-out validation and do not hold on test. Accuracy-targeted cut-offs reach about 0.84 accuracy but drop G1 recall to about 0.02.

### 4.3 Explainability (306 expert-masked images)

| Method | Pointing R9 / R8 | AUPR R9 / R8 | Dice@k R9 / R8 | Randomisation rank corr. R9 / R8 |
|---|---|---|---|---|
| Lesion evidence | 0.706 / 0.729 | 0.323 / 0.308 | 0.377 / 0.365 | 0.60 / 0.60 |
| Gradient × input | 0.497 / 0.484 | 0.095 / – | 0.154 / – | 0.86 / 0.86 |
| Token CAM | 0.275 / – | 0.090 / – | 0.109 / – | 0.44 / 0.43 |
| Random | 0.105 | – | – | – |

### 4.4 Short-budget baselines and ablations (EyePACS test, baselines v2)

Complete model 0.650; without lesion-crop MoE 0.681; without fusion 0.630; without local branch 0.577. Best external baseline ConvNeXt-T 0.622; RETFound full fine-tune 0.569; RETFound linear probe 0.242. (Short matched protocol: 224 px, 6 epochs. Not comparable with the full-budget R8 / R9 numbers.)

## 5. Comparison with published work

● same test set and metric · ◐ same metric, different split · ○ context. R9 values were computed in the same way as R8's: macro AUROC from the raw 6-view TTA probabilities, everything else from the decoded predictions. **Published values come from abstracts or citing sources; check each one against the full paper before citing.**

| Study | Match | Test set · metric | Published | R8 | R9 | R9 − published |
|---|---|---|---|---|---|---|
| Voets 2019 (public data) | ● | Messidor-2 · referable AUC | 0.853 | 0.951 | 0.958 | +0.105 |
| Rakhlin 2018 (preprint) | ● | Messidor-2 · referable AUC | 0.967 | 0.951 | 0.958 | −0.009 |
| RETFound 2023 (fine-tuned on IDRiD) | ● | IDRiD-103 · macro AUROC | 0.822 | 0.838 | 0.826 | +0.004 |
| RETFound 2023 (fine-tuned on Messidor-2) | ● | Messidor-2 · macro AUROC | 0.884 | 0.880 | 0.902 | +0.018 |
| Gulshan 2016 (private) | ● | Messidor-2 · referable AUC | 0.990 | 0.951 | 0.958 | −0.032 |
| Gulshan 2016 | ● | Messidor-2 · sens. at 98.5 % spec. | 0.870 | 0.711 | 0.702 | −0.17 |
| Abràmoff 2016 (IDx-DR) | ● | Messidor-2 · referable AUC | 0.980 | 0.951 | 0.958 | −0.022 |
| Gargeya & Leng 2017 | ● | Messidor-2 · any-DR AUC | 0.94 | 0.858 | 0.887 | −0.053 |
| IDRiD challenge winner (trained on IDRiD) | ● | IDRiD-103 · accuracy | 0.748 | 0.563 | 0.515 | −0.233 |
| Voets 2019 | ◐ | EyePACS · referable AUC | 0.951 | 0.919 | 0.949 | −0.002 |
| Quellec 2017 | ◐ | EyePACS · referable AUC | 0.954 | 0.919 | 0.949 | −0.005 |
| Zoom-in-Net 2017 | ◐ | EyePACS · QWK | 0.849 | 0.783 | 0.826 | −0.023 |
| Kaggle 2015 winner | ◐ | EyePACS · QWK | 0.85 | 0.783 | 0.826 | −0.024 |
| Krause 2018 (adjudicated) | ◐ | 5-grade kappa | 0.84 | 0.783 | 0.826 | −0.014 |
| DR\|GRADUATE 2020 (public data) | ◐ | external QWK range | 0.71–0.84 | 0.78–0.83 | 0.80–0.85 | top of range |
| Ting 2017 | ○ | external referable AUC | 0.889–0.983 | 0.873–0.974 | 0.878–0.979 | similar |
| Li Z 2018 | ○ | vision-threatening AUC | 0.955 | 0.982 (M-2) | 0.985 (M-2) | different definition |
| Ruamviboonsuk 2019 | ○ | severe-or-worse AUC | 0.991 | 0.968 / 0.982 | 0.977 / 0.985 | lower |

On the nine ● rows R9 is ahead on 2, level on 1 and behind on 6. Systems that used private multi-grader data, or trained on the target set, remain ahead. Neither R8 nor R9 wins at the published high-sensitivity or high-specificity operating points.

## 6. Claims

**Supported:** (1) R8 beats the earlier recipes on EyePACS test (0.684 vs 0.640–0.658, all significant). (2) R9 beats R8 on EyePACS test (+0.041 balanced, +0.043 QWK, +0.030 referable AUC, fewer missed referable cases). (3) Both transfer without target fine-tuning to the level of published public-data models on Messidor-2 and IDRiD. (4) Lesion evidence is scored against expert masks, about 7× random on pointing.

**Not claimed:** that R9 generalises better than R8 externally; which R9 change caused the gain; that the gain holds across seeds; parity with private-data or target-trained systems; clinical readiness (G1 recall 0.25, no DME, no prospective study); faithfulness of the explanations.

## 7. Threats to validity

| Issue | Evidence | Effect | Next step |
|---|---|---|---|
| Single seed | R8, R9 = seed 101 only | Paired CI covers test noise, not training noise | R9 seeds 202 / 303 (≈ 15.5 GPU h each) |
| No R9 ablation | five changes added together | Gain not attributable | P13: one run per removed change |
| In-domain gain only | external Δ balanced −0.007 to +0.013, n.s.; Messidor-2 QWK −0.022 | Gain may fit EyePACS label style (teacher, gate and decoder are EyePACS-based) | Ablations, external error analysis |
| Messidor-2 over-grading | bias +0.10, G0 recall 0.77 vs 0.89 | More false referrals, fewer missed referable | Report as a trade-off |
| FDR26 | 0.49–0.50 for all models, bias −0.87, G1 0.02 | Probably a grading-convention shift | Label audit |
| Mild DR | G1 0.25 on test | Main clinical gap | Method-side changes only (no extra data) |
| Score-only gate | recall rules not enforced; no rejections | "48/48 epochs beat R8" is monitoring, not evidence | State plainly |
| Ensemble ≈ SWA | stage-4 best = SWA | Effectively a two-member average | Describe accurately |
| Crop MoE at short budget | no-crop ablation 0.681 > complete 0.650 | Value of crops at full budget unproven | Full-budget crop ablation |
| XAI sanity | randomised-model rank corr. 0.60 / 0.86 | Plausible, not shown faithful | Deletion / insertion tests for R9 |
| Validation reuse | gate, selection, calibration, decoder | Optimistic validation; test 0.725 ≥ validation 0.718, so no sign of overfit | Keep test single-use |
| Label noise | single grader per EyePACS image | Caps QWK | Use adjudicated Messidor-2 as the external anchor |
| Published values | abstracts and citing sources | Mis-citation risk | Verify against full papers |

## 8. Reproducibility

- Code: `r8/`, `r9/` (entry points `r8/run_r8.py`, `r9/run_r9.py`), `scripts/`, the report generators (`generate_*.py`) and the R9 dashboard export (`r9/scripts/r9_04_dashboard_export.py`).
- Configuration: each run's `config.json`, `param_summary.json`, `r9_settings.json`; seeds fixed; split frozen.
- Weights: `weights/` in Git LFS (R9 best.pt and ensemble members, R8 seed 101, DDR lesion segmenter; ≈ 3.7 GB).
- Predictions: all 84 `decoded_*.npz` files, so every table can be recomputed on a CPU.
- Reports: `outputs/r9/report/R9_report.pdf`, `outputs/r8/report/R8_report.pdf`, `outputs/epoch_ledger.pdf`, `outputs/objectives_fulfillment_report.pdf`, `outputs/session_report.pdf`, `docs/DR_Pipeline_Documentation.pdf`.
- Environment: 1 × A100-SXM4-80GB, 2 × EPYC 7543, PyTorch 2.11 / CUDA 13.0, Python 3.10; `requirements.txt`.
- Compute: R9 15.5 GPU h of training (+ ≈ 2.5 h evaluation); R8 14.7; ≈ 71 GPU h over all runs, plus 11.6 h for the archived R8 stage-4 run.
- Data: public only (EyePACS 2015, Messidor-2, IDRiD, FDR26, DDR); not redistributed.

## 9. Anticipated questions

- **Why the balanced score?** EyePACS is 73 % grade 0, so accuracy rewards ignoring mild DR (an accuracy-tuned decoder reaches 0.84 accuracy with G1 recall ≈ 0.02). QWK, accuracy, AUCs and per-grade recall are all reported alongside it.
- **Is +0.041 seed luck?** It is significant on these test images (CI +0.028 to +0.054). Training-seed variance is unmeasured until seeds 202 / 303 are run.
- **Why no external gain?** Every R9 addition leans on EyePACS: an EyePACS-trained teacher, lesion features that shift between cameras, and a decoder fitted on EyePACS. R9 also grades Messidor-2 more severely.
- **Distillation leakage?** None. The teacher was trained on the same training split, soft labels exist for training images only, and distillation is off in stage 5.
- **Did the gate use test?** No, validation only, and it never rejected an epoch.
- **Plain RETFound?** At the short budget, plain RETFound reaches 0.569 (full fine-tune) or 0.242 (linear probe) against 0.650–0.681 for our pipeline. Against the published fine-tuned RETFound, R9 is level on IDRiD and +0.018 on Messidor-2, without seeing either target.
- **IDRiD accuracy far below the winner?** The winner trained on IDRiD, while our models over-grade it (bias +0.20 to +0.24). QWK 0.818 on the same 103 images.
- **FDR26?** Every recipe under-grades it by about 0.85 of a grade while ranking it reasonably well (AUC 0.87–0.88): a grading-convention shift.
- **Mild DR?** With the common decoder, G1 recall is 0.17–0.23 for the earlier runs (R7 0.23 at G0 0.87), 0.18 for R8 and 0.25 for R9 at G0 0.94. Microaneurysm Dice is 0.29.
- **Faithful explanations?** Plausibility is shown (pointing 0.71 vs 0.105 random). Faithfulness is not: maps from a randomised model still correlate 0.60.
- **Why not more data?** The design constraint is public EyePACS training data only, so that the method, not the data, is what gets compared.
- **Before submission:** R9 seeds 202 / 303 and a 3-seed ensemble; P13 ablations and a full-budget crop ablation; verify published values; R9 faithfulness tests; FDR26 label audit; a method-side change for mild DR.
