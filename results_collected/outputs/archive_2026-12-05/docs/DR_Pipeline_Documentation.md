# RETFound Plus-LAFT-XAI — Technical Documentation (v2)

Diabetic-retinopathy grading, triage and explanation pipeline: architecture, data, training recipes, evaluation, how to run it, and what has actually been run.

**Document date:** 4 Dec 2026 (v2). Replaces v1 of 25 Nov 2026, archived in `outputs/archive_2026-11-30/docs/`. v1 was written before anything had run on real data or on a GPU; v2 describes the runs that followed.

**Entry points:** `python run_all.py` (study pipeline, seeds 1337 / 2024 / 7) and `python r8/run_r8.py` (R8 methodology, seeds 101 / 202 / 303).

**Model:** RETFound MAE ViT-Large/16 (colour-fundus weights) with GLA-LoRA adapters, lesion mixture-of-experts, bidirectional pathology-anatomy fusion and ordinal CORAL heads.

Research prototype. Not a medical device. Not for clinical use. Every number below comes from an output file named next to it; where something has not been run, the text says so.

## 1. Overview

The system takes one colour fundus photograph and produces a DR grade 0-4 from a monotone ordinal distribution, four clinical decisions (any DR, referable DR, sight-threatening DR, PDR), lesion evidence, calibrated uncertainty, a lesion-grounded explanation and a refer / automatic decision whose thresholds are fitted on validation data only.

Two pipelines share the repository:

| pipeline | code | seeds | outputs | status (4 Dec 2026) |
|---|---|---|---|---|
| Study | `src/dr`, `scripts/`, `run_all.py` | 1337 (old recipe), 2024 (newer recipe), 7 (R7, primary) | `outputs/study/` | complete: training, evaluation, external cohorts, decoding, XAI, label noise, reports |
| R8 | `r8/src/dr`, `r8/scripts/`, `r8/run_r8.py` | 101, 202, 303 (identical recipe) | `outputs/r8/` | seed 101 complete; seeds 202 / 303 and ablations not yet run |

### 1.1 Datasets

| dataset | role | notes |
|---|---|---|
| EyePACS 2015 (1024 px mirror, Kaggle) | training, validation, internal test | 35,126 graded photographs, grades 0-4 ≈ 73.5 / 7.0 / 15.1 / 2.5 / 2.0 %. Minority-first cache; frozen patient-level split (`data/split.json`): train 24,575 / val 5,267 / test 5,266 images. Validation and test are enriched for DR. |
| DDR lesion masks | lesion supervision | MA, HE, hard and soft exudates. Study: A3 expert pretraining. R8: its own segmenter, trained on DDR train, tested on DDR test. |
| IDRiD | external grading (516) + official test split (103) + XAI masks (81) | Grading cohort for external tests; the segmentation set's expert masks score explanations. |
| Messidor-2 | external test | 1,744 gradable images, 874 exams, adjudicated grades (labels: Kaggle google-brain/messidor2-dr-grades; images under the ADCIS licence). |
| FDR26 (Zenodo 23101200) | external test | 2,999 images; curated, near-balanced. Every model under-grades it by about one grade, so it is read as a grading-convention shift, not as accuracy. |
| Official Kaggle test labels | not used | Published Kaggle QWK figures are therefore context, not head-to-head comparisons. |

## 2. Repository layout

### 2.1 Study pipeline

| path | purpose |
|---|---|
| `src/dr/config.py`, `model.py` | Hyper-parameters as dataclasses; assembly of the blocks into `RETFoundPlusLAFTXAI`, optimiser groups with layer-wise LR decay. |
| `src/dr/modules/a1..a11` | A1 quality gate, A2 preprocessing (+ ALPP), A3 lesion MoE, A4 RETFound + GLA-LoRA, A5 fusion GNN, A6 ordinal heads and losses, A7 temporal (inert), A8 clinical (inert), A9 XAI, A10 uncertainty, A11 domain adversarial (inert). |
| `src/dr/data/`, `cohort.py`, `sampling.py`, `stats.py`, `metrics.py`, `screening.py` | Cache dataset, manifests and splits, re-balancing sampler and hard-example mining, statistics (bootstrap, DeLong, McNemar, Holm), 38 metrics, referral operating points. |
| `scripts/01..39` | Downloads, preprocessing, lesion pretraining, training (`03_train.py`), evaluation (`04_evaluate.py`), baselines (`07_compare_models.py`), screening, XAI vs masks, final statistics, label noise, reports, fellow-eye decoder, seed and external comparisons. |
| `run_all.py`, `cloud_start.sh` | One resumable command for the whole study. |

### 2.2 R8 fork

| path | purpose |
|---|---|
| `r8/run_r8.py` | Orchestrator: resumable steps recorded in `outputs/r8/steps.csv`; `--main --confirm-main --seeds …`, `--until STEP`, `--only STEP`, `--p13`. |
| `r8/scripts/r8_02_build_cache.py` | Compressed raw-field JPEG cache, FOV, anatomy, lesion maps and crop centres per cohort (`data/cache_r8/`). |
| `r8/scripts/r8_04_lesion_segmenter.py` | R8 lesion segmenter (DDR), DDR-test Dice MA .29 / HE .37 / EX .60 / SE .42, then lesion maps for every cohort. |
| `r8/scripts/r8_05_label_noise.py` | Out-of-fold label-noise weights; only confident, fellow-eye-supported flags are down-weighted (149 images at 0.5, 233 ungradable at 0.3). |
| `r8/scripts/03_train.py`, `04_evaluate.py` | Training with `--stage-override`, `--ablate`, 3-epoch averaged selection; 6-view TTA predictions. |
| `r8/scripts/r8_09_decode.py` | Validation-fitted decoding: vector temperature, fellow-eye blend, balanced / QWK cut-offs, referral rule, patient-level CIs. |
| `r8/scripts/r8_12_xai_eval.py` | XAI vs expert masks: pointing, AUPR, Dice@k, deletion curves, model-randomisation check. |
| `r8/scripts/r8_13_final_comparison.py`, `r8_15_ensemble.py`, `r8_18_report.py` | Identical-decoding comparison with paired tests; seed ensemble; the R8 PDF report. |

## 3. End-to-end pipelines

### 3.1 Study (`run_all.py`)

Preflight → self-test → downloads → preprocessing (A1 + A2 + priors + crop centres) → lesion pretraining → training per seed → evaluation (val / test / externals, TTA) → screening → XAI vs held-out masks → label noise → baselines comparison → final statistics → parameter log and `run_report.pdf`. State in `outputs/study/run_state.json`, one log per step in `outputs/study/logs/`. Critical steps stop the run; optional ones are recorded as failed and the reports are produced from whatever finished.

### 3.2 R8 (`r8/run_r8.py --main`)

Per seed: `p7_train_seed<N>` (48 epochs) → `p9_eval_{val,test,messidor2,idrid,fdr26}_seed<N>` (6-view TTA predictions) → `p8_decode_seed<N>` → `p10_xai_seed<N>`. After the first seed: `p11_baselines_v2` (fixed study baselines). After all seeds: `p12_ensemble`, `p12_decode_ensemble`, `p14_decode_old_seed*`, `p14_final_comparison`. With `--p13`: four ablation trainings, their evaluation and `p13_final_comparison`.

Single-seed comparison (used for seed 101): `run_r8.py --main --confirm-main --seeds 101 --until p11_baselines_v2`, then `r8_13_final_comparison.py --ref R8_seed101=…` into `outputs/r8/final_comparison_seed101/`, then `r8_18_report.py`. The 3-seed `ensemble/` and `final_comparison/` folders are left free on purpose, because those steps skip themselves when their output exists.

### 3.3 Interruption and resume

Re-running the same command skips finished steps. Training writes a checkpoint every 25 micro-batches (optimiser, scheduler, EMA, sampler state, in-epoch position) and resumes mid-epoch; this was exercised several times on the GPU machine (container restart on 3 Dec, stage-4 rerun from a snapshot on 4 Dec). There is no automatic restart after a container restart: check `ps` and re-run the command.

## 4. Data and preprocessing

### 4.1 Study cache

A1 scores five quality axes (gradability, domain, lesion contrast, blur, illumination) into Q* and routes each image to retake (< 0.32), enhance (0.32-0.60) or accept. A2 extracts the retinal field (1024 px, zero outside the circle); the enhance route bakes Graham normalisation, quality-dependent CLAHE and a lesion-contrast map into the cached pixels. Six morphological lesion priors and five anatomy maps (112 × 112) and eight crop centres (macula, disc, lesion-prior peaks) are cached with each image. At training time: horizontal flip, brightness / contrast jitter inside the circle, a 512 px global view and 8 native-resolution crops of 320 px fed at 288 px, then ALPP (four learned enhancement branches mixed per image).

### 4.2 R8 cache

- **Raw fields** as compressed JPEG (the second 1024 px numpy cache would not fit on disk), decoded and normalised on the fly.
- **Preprocessing screened:** raw, RMLN-G (retina-masked Graham, no rim halo; better lesion contrast-to-noise than the original Graham for all four lesion types, MA 1.20 vs 1.08) and RMLN-LC (masked local mean-std). The final recipe uses **raw**: the RMLN-LC run (v1) fell short at the epoch-16 check.
- **Lesion maps** from R8's own DDR segmenter, binarised with per-class thresholds (MA 0.15, HE 0.8, EX 0.8, SE 0.45) — real predicted lesions instead of morphological priors.
- **Ungradable rule:** A1 retake or detail energy ≤ 0.0236; ungradable images are referred, never auto-graded.

## 5. Model architecture

- **A4 backbone:** timm `vit_large_patch16_224` (24 blocks, 304 M parameters, dynamic image size) with real RETFound MAE colour-fundus weights; the loader fails below 95 % tensor coverage, with no silent ImageNet fallback. GLA-LoRA allocates per-block ranks (2-16) from gradient, lesion-correlation and attention signals.
- **A3 lesion MoE:** six dilated-conv experts (MA, HE, EX-H, EX-S, NV, ME) with an adaptive gate. In R8 the experts are initialised with a lesion prior (bias −4.6), which cut the initial lesion loss from 322 to 6.8.
- **A5 fusion:** bidirectional cross-attention between pathology and anatomy tokens plus a dense GAT.
- **A6 heads:** CORAL rank head with structurally monotone thresholds (rank decode, not argmax), hierarchical binary heads, auxiliary softmax head, contrastive projection.
- **A9 / A10:** differentiable attribution, Grad-CAM, counterfactuals; MC-dropout and calibration.
- **Inert on these datasets:** A7 temporal (no follow-up visits), A8 clinical (no metadata), A11 domain adversarial.

## 6. Training recipes

All recipes use five stages: S1 frozen backbone, S2 LoRA, S3 partial unfreeze, S4 full fine-tune, S5 head-only stage. Balanced = 0.6·QWK + 0.4·macro-F1.

| setting | seed 1337 (old) | seed 2024 (newer) | seed 7 = R7 | R8 (seeds 101 / 202 / 303) |
|---|---|---|---|---|
| epochs | 5 / 12 / 14 / 14 / 3 (cRT) | 45 (no cRT) | 45 (+ S5 corrections copy) | 5 / 12 / 14 / 14 / 3 |
| images per epoch | 6,000 | 6,000 | 6,000 | 8,000 |
| selection | 0.5·QWK + 0.3·F1 + 0.2·min recall | 0.6·QWK + 0.4·F1 | 0.6·QWK + 0.4·F1 | 0.6·QWK + 0.4·F1, 3-epoch average, patience 14 |
| sampler / class weights | n^-0.5 / power −0.25 | n^-0.25 / none | n^-0.25 / none | as R7 |
| label noise | none | flagged images at 0.3 | grade-1 flags at 0.6 | own out-of-fold weights (0.5; ungradable 0.3) |
| input | enhanced cache + ALPP | enhanced cache + ALPP | enhanced cache + ALPP | raw fields, ALPP off |
| lesion supervision | morphological priors | priors | priors | real predicted lesion maps, weight 0.3 |
| regularisation | – | – | drop-path 0.2 (trained blocks), layer decay 0.65, top backbone lr 2e-5 | as R7 |
| stage 4 | as stage 3 schedule | same | same | backbone lr 5e-5, layer decay 0.75 |
| XAI loss | buggy attribution | non-functional Dice version | mass loss | per stage 0 / 0 / 0.02 / 0.02 / 0 |
| contrastive loss | 0.2 | 0.2 | 0.2 | off |

**Stage-4 history in R8.** In the study runs, stage 4 stayed within ±0.005 of stage 3 because layer decay 0.65 left the newly unfrozen blocks at ≤ 2 % of the learning rate. R8 therefore made stage 4 a real full fine-tune. Run 1 (backbone lr 1e-4, layer decay 0.75) overfit (0.679 at epoch 34 → 0.655 at epoch 38) and was archived (`outputs/r8/seed101_s4run1_lr1e-4_archive/`). The rerun from the stage-3-end snapshot (lr 5e-5, XAI weight held at 0.02) stayed between 0.66 and 0.68 but did not beat stage 3, so the selected seed-101 checkpoint is from stage 3 (epoch 29) unless a later epoch beats it.

## 7. Evaluation and statistics

- **Predictions:** study 2-view TTA (original + flip); R8 6-view TTA (original, flip, ±10° rotation, 0.9 / 1.1 scale) with the spread across views saved as `tta_std`.
- **Decoding (`r8_09_decode.py`), fitted on validation only:** vector temperature scaling; fellow-eye blend (weight fitted, e.g. 0.45); cut-offs on the expected grade optimised for balanced score (primary) or QWK; referral = ungradable, or entropy above the 90 %-coverage threshold, or TTA spread above the 95th percentile. The same decoder is applied to every model in the final comparison, so differences come from the model, not the decoder.
- **Statistics:** patient-level cluster bootstrap CIs (1,000 resamples); paired patient-level bootstrap for differences; DeLong for referable AUC; Holm correction within each cohort.
- **XAI:** high-resolution gradient × input, last-block token CAM and lesion-expert evidence, scored against expert masks (IDRiD segmentation 81 images + DDR test 225) with pointing game, AUPR, Dice@k, deletion curves, a random baseline and a model-randomisation sanity check.

## 8. Results (4 Dec 2026)

### 8.1 Validation, best epoch per run (raw model output)

| run | best epoch (stage) | balanced | QWK | macro-F1 | ref AUC | recall G0 / G1 / G2 / G3 / G4 |
|---|---|---|---|---|---|---|
| R8 seed 101 | 29 (S3) | 0.682 | 0.770 | 0.550 | 0.913 | 0.90 / 0.17 / 0.51 / 0.46 / 0.62 |
| R8 v1 (RMLN-LC + aug, stopped) | 14 (S2) | 0.599 | 0.692 | 0.460 | 0.889 | 0.89 / 0.14 / 0.42 / 0.51 / 0.31 |
| R7 seed 7 | 30 (S3) | 0.629 | 0.717 | 0.498 | 0.901 | 0.91 / 0.14 / 0.42 / 0.48 / 0.53 |
| seed 2024 | 35 (S4) | 0.628 | 0.714 | 0.500 | 0.904 | 0.91 / 0.13 / 0.52 / 0.40 / 0.49 |
| seed 1337 | 34 (S4) | 0.631 | 0.718 | 0.500 | 0.902 | 0.87 / 0.18 / 0.45 / 0.48 / 0.56 |
| lesion-feature GBM | – | 0.574 | 0.667 | 0.434 | 0.899 | 0.84 / 0.36 / 0.43 / 0.46 / 0.14 |

Every study recipe plateaued at ≈ 0.63; R8 passed 0.63 at epoch 10. The R7 stage-5 corrections lowered the score (peak 0.596) and seed 1337's cRT stage did too (0.599).

### 8.2 Test and external cohorts — study seeds, identical decoding

Balanced / QWK / referable AUC:

| cohort | R7 seed 7 | seed 2024 | seed 1337 |
|---|---|---|---|
| EyePACS internal test (5,266) | 0.640 / 0.737 / 0.894 | 0.658 / 0.749 / 0.899 | 0.653 / 0.747 / 0.893 |
| Messidor-2 (1,744) | 0.650 / 0.740 / 0.905 | 0.657 / 0.757 / 0.920 | 0.643 / 0.746 / 0.914 |
| IDRiD official test (103) | 0.567 / 0.721 / 0.932 | 0.628 / 0.766 / 0.947 | 0.576 / 0.714 / 0.948 |
| FDR26 (2,999) | 0.492 / 0.620 / 0.874 | 0.485 / 0.604 / 0.851 | 0.454 / 0.575 / 0.831 |

The three study seeds do not differ significantly on the internal test. R8 seed 101's test and external results, and its paired comparison with these three seeds, are in `outputs/r8/report/R8_report.pdf` and `outputs/r8/final_comparison_seed101/final_comparison.md`.

### 8.3 Baselines

The first matched comparison (`outputs/study/comparison`, `final_matched`) is invalid for LayerNorm networks: a constant lr 3e-4 for full fine-tuning collapsed ViT, DeiT, Swin, DINOv2 and ConvNeXt to input-independent features (QWK 0.000) within about 60 steps, and inputs were never normalised. All seven BatchNorm CNNs survived. Fixed on 3 Dec in `scripts/07_compare_models.py` (per-model normalisation, backbone lr 3e-5, head / LoRA 3e-4, 1-epoch warmup); the 18 baselines are re-run into `comparison_v2` / `final_matched_v2`. They use a short matched protocol (224 px, 6 epochs) and have no validation predictions, so they are compared with each other and with `complete`, not decoded like R8.

## 9. How to run

### 9.1 Requirements

Python 3.10+, a CUDA GPU (runs here: 1 × A100-SXM4 80 GB, 28 CPU cores, 1 TB RAM), Kaggle credentials (`KAGGLE_API_TOKEN` or `KAGGLE_USERNAME` / `KAGGLE_KEY`), `HF_TOKEN` with access to `YukunZhou/RETFound_mae_natureCFP`, `pip install -r requirements.txt`.

### 9.2 Study

```
python run_all.py --preflight-only
python run_all.py --only selftest,download_eyepacs,download_retfound,download_lesions,download_fdr26
bash cloud_start.sh                      # full study, detached; re-run to resume
tail -f outputs/study/logs/run_all.log
```

### 9.3 R8

```
python r8/run_r8.py --main --confirm-main --seeds 101 --until p11_baselines_v2
python r8/scripts/r8_13_final_comparison.py --ref R8_seed101=outputs/r8/seed101/decode --cmp R7_seed7=outputs/r8/old_seeds_decode/seed7 seed2024=outputs/r8/old_seeds_decode/seed2024 seed1337=outputs/r8/old_seeds_decode/seed1337 --xai outputs/r8/seed101/xai/xai_eval.json --out outputs/r8/final_comparison_seed101
python r8/scripts/r8_18_report.py --out outputs/r8/report
python r8/run_r8.py --main --confirm-main --seeds 101,202,303 --p13     # remaining seeds, ensemble, ablations
tail -f outputs/r8/logs/run_r8.log outputs/r8/logs/epoch_watch.log
```

### 9.4 Outputs

| path | content |
|---|---|
| `outputs/study/seed<N>/` | `history.csv`, `best.pt`, `calibrator.pt`, `evaluation*.json`, `predictions_*.npz`, error analysis |
| `outputs/study/report/run_report.pdf`, `RESULTS_INDEX.md` | study report and index |
| `outputs/r8/seed<N>/` | `history.csv`, `best.pt`, 6-view predictions, `decode/decoded_results.json`, `xai/xai_eval.json` |
| `outputs/r8/final_comparison_seed101/` | identical-decoding comparison with paired tests |
| `outputs/r8/report/R8_report.pdf` | R8 report (+ `.txt`, `tables/*.csv`) |
| `outputs/epoch_ledger.pdf`, `objectives_fulfillment_report.pdf`, `session_report.pdf` | repo-level reports (`generate_*.py`) |

## 10. Measured cost

| item | measured |
|---|---|
| study seed (45-48 epochs at 6,000 images) | 11-13.5 h on the A100 |
| R8 seed (48 epochs at 8,000 images) | ≈ 14.8 h; ≈ 13 min per S1 epoch to ≈ 22 min per S4 epoch (≈ 8 img/s in full fine-tuning, ≈ 21 img/s in early stages with 20 data workers) |
| R8 per-seed evaluation | ≈ 2 h (6-view TTA on five cohorts, decoding, XAI) |
| fixed baselines (18) | ≈ 6.5 h |
| R8 ablation run (P13) | ≈ 16 h each |

Data loading was the bottleneck: going from 8 to 20 workers raised R8 throughput from 10 to 21.6 img/s and GPU use from 53 % to 88 %.

## 11. Verification status and known issues

### 11.1 What has run

- Study: three seeds trained and evaluated on real EyePACS; external evaluation on FDR26, IDRiD and Messidor-2; label-noise flagging; screening; XAI vs held-out masks; reports.
- R8: cache audit, segmenter, label noise, preprocessing screen (partial), seed 101 (48 epochs, stage-4 rerun), its evaluation, decoding and XAI, the fixed baselines, and the final comparison.

### 11.2 Not yet run

- R8 seeds 202 / 303 and the 3-seed ensemble — R8 is a single-seed result until they finish.
- R8 P13 ablations: plain RETFound with the R8 recipe and R8 without lesion maps (component attribution). Two further planned runs (original Graham, ALPP on) test options R8 dropped and are under review. The ablation launcher does not yet pass the stage-4 `xai_weight` setting; this must be fixed before they run.

### 11.3 Known issues and limits

| issue | detail |
|---|---|
| grade 1 (mild DR) | recall 0.13-0.18 in every run, R8 included |
| enriched validation / test | minority-first subsampling precedes the split; natural-distribution screening figures are not measured |
| FDR26 grade shift | every model under-grades by ≈ 1 grade; IDRiD slightly over-graded; Messidor-2 unbiased |
| different caches | R8 and the study seeds use different image caches; the comparison removes decoder differences but not cache differences |
| published results | Kaggle official test labels unused; published figures (Kaggle winner ≈ 0.85 QWK; Messidor-2 AUCs) are context only and must be verified before citing |
| disk | ≈ 12 GB free on 4 Dec; archived R8 snapshots (≈ 22 GB) can be deleted once the user approves |
| container restarts | kill every job; check `ps` and re-run the commands (resume is exact) |

## 12. Changes since v1 (25 Nov → 4 Dec 2026)

- First real-data runs on a CUDA GPU: study seeds 1337, 2024 and 7 with three recipes (R7 approved 1 Dec as the primary).
- Seed 2024 extended to epochs 44-45 and seed 7 stage 4 extended (epochs 9-14); R7 stage-5 corrections run on a copy (worse, not adopted).
- Messidor-2 and IDRiD added as external tests (`scripts/39_external_comparison.py`).
- Bugs fixed: two XAI bugs (attribution and Grad-CAM); NaN input gradients from the ALPP contrast branch on the black surround; collapsed baselines (07_compare_models.py); no-op ablations; validation / inference speed-ups.
- R8 methodology built as a fork: raw-field cache, own lesion segmenter, out-of-fold label noise, RMLN preprocessing family, lesion-prior expert initialisation, stage-4 override, 3-epoch selection, 6-view TTA, validation-fitted decoding with fellow-eye blend and referral, XAI vs expert masks, identical-decoding comparison, epoch-16 check, ensemble and report scripts.

## Appendix A. Glossary

| term | meaning |
|---|---|
| Balanced score | 0.6·QWK + 0.4·macro-F1, the selection and reporting objective |
| CORAL | rank-consistent ordinal regression: one score, ordered thresholds |
| QWK | quadratic weighted kappa |
| referable / STDR | grade ≥ 2 / grade ≥ 3 |
| TTA | test-time augmentation (averaging over label-preserving views) |
| cRT | classifier re-training on class-balanced data |
| ALPP | adaptive lesion-preserving preprocessing (learned per-image enhancement mix) |
| RMLN-G / RMLN-LC | retina-masked Graham / retina-masked local mean-std normalisation (R8) |
| R7 / R8 | the study's final recipe (seed 7) / the new methodology |
| P13 | R8's ablation runs |
