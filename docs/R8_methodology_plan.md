# R8 — methodology (version 2, after the pre-run tests)

Status (2 Dec 2026, evening): code built and tested; preprocessing screen, sensitivity study and pilot queued after
run_all; **main run starts only on the user's confirmation** (`r8/run_r8.py --confirm-main`).
Companion documents: `R8_methodology_review.md` (every step: features, drawbacks, evidence),
`R8_test_plan.md`, `R8_test_report.md`.

R8 is a self-contained methodology: own code fork (`r8/`), seeds 101 / 202 / 303, own lesion segmenter, own label-noise
estimates, own decoders, outputs in `outputs/r8/`. Seeds 1337, 2024 and 7 are used only in the final comparison. Shared
with them, for a fair comparison: the frozen patient split and the external cohorts.

---

## 1. The problems R8 is built to solve

| # | Problem | Evidence (1337 · 2024 · 7 · tests) | R8 answer |
|---|---|---|---|
| P1 | Grade 1 barely detected | G1 recall 0.27 / 0.13 / 0.14 (val); 0.15 on adjudicated Messidor-2 | Lesion visibility (RMLN), native 320 px crops, real lesion maps |
| P2 | One G0-vs-G1 trade-off curve | 1337 (strong rebalancing) G0 .79 G1 .27; 2024/7 G0 .91 G1 .13; stage 5 G0 .74 G1 .30 | Better features, not sampling; operating point set at decoding on validation |
| P3 | Lesions hard to see in the input | microaneurysm contrast 0.34 (raw) | RMLN: 1.20 (G) / 1.42 (LC) |
| P4 | Two preprocessing paths by image quality | 31% EyePACS, 72% Messidor-2 processed differently | One preprocessing for every image and cohort |
| P5 | Site-dependent grade shifts | FDR26 −0.9, IDRiD +0.4, Messidor-2 0.0 | RMLN stability (LC 2.5× more exposure-robust than Graham); robustness augmentation in main training |
| P6 | Lesion guidance was noise | old maps AUROC 0.48–0.55; lesion encoder Dice 0.05 | DDR segmenter: DDR-test Dice MA .29 HE .37 EX .60 SE .42; G1-vs-G0 AUROC 0.705 |
| P7 | Loss dominated by off-task terms | old: lesion + contrastive = 60%; R8 untuned: lesion 95% (322) | Lesion-expert prior init (322 → 6.8); binary pseudo-masks; contrastive 0.1; PA term off; lesion weight tested (S3) |
| P8 | Ungradable images graded and trusted | A1 accepted 136 of the 176 lowest-detail images | Ungradable = A1 retake OR retinal detail ≤ 0.0236 (train 0.5%): weight 0.3, referred at test |
| P9 | Single-grader label noise | 0↔2 confusions 57% of QWK disagreement | Out-of-fold, fellow-eye-backed weights: 149 images at 0.5 (0.6%) |
| P10 | Lucky-epoch selection, threshold jumps | val SD 0.006 over 28 epochs; swings even on memorised data | Full validation set; 3-epoch window; averaged weights; window persisted across resumes |
| P11 | Short training | ~11 views/image | 8,000 images/epoch (~16 views), 48 epochs |
| P12 | One eye at a time | +0.03–0.04 QWK available | Fellow-eye head + decoder (paired on EyePACS and Messidor-2) |
| P13 | Untested additions | drop-path / layer decay / mass XAI / noise weights: +0.001 | Every R8 choice tested against a measured seed-noise floor (S0) |
| P14 | Double enhancement | ALPP still mixes enhancement branches on top of RMLN | Tested on/off (S2); simpler wins a tie |
| P15 | Late-stage compute with little gain | stage 4 ≤ +0.004; stage 5 crt negative for 1337 | Kept for seed 101 (cannot be judged in short runs); revisited after seed 101 |
| P16 | Post-training chain untested | calibration/decoding/referral/TTA/XAI not built for R8 | Built and tested end to end on the pilot model **before** the main run |
| P17 | Claims not comparable to published | internal split ≠ Kaggle test; RETFound papers in-domain | Claims: same-protocol baselines, Messidor-2 vs same-public-data work, IDRiD official 103-image split |

## 2. The methodology, step by step

| Step | R8 method | Status |
|---|---|---|
| Data | EyePACS 35,108 images, frozen patient split; compressed raw-field cache (1024 px) | ✅ tested (A7, A8) |
| Quality | A1 five axes + retinal-detail rule → ungradable flag | ✅ (A8c) |
| **Preprocessing: RMLN** | Retina-Masked Local Normalisation: **RMLN-G** = retina-masked local-mean subtraction (extends Graham 2015) · **RMLN-LC** = + retina-masked local contrast (std) scaling; rim trimmed; identical for every cohort | variant chosen by the screen (raw / RMLN-G / RMLN-LC) |
| Learned enhancement (ALPP) | on or off | decided by S2 |
| Resolution | global 512 px; 8 lesion crops 320 px at native resolution | ✅ memory 41 GB (A14) |
| Lesion segmenter | U-Net (ResNet-34), DDR train, thresholds on DDR val, checked on DDR test; binary pseudo-masks for MA, HE, EX, SE; crop centres from lesion peaks + macula + disc | ✅ (A9–A12) |
| Label noise | 5-fold out-of-fold RETFound features + fellow eye; ungradable ×0.3 | ✅ (A13) |
| Model | RETFound ViT-L + GLA-LoRA; global + crop views; lesion experts (prior-initialised); pathology–anatomy fusion; CORAL ordinal head (ladder from class prior) | ✅ learns (A15b) |
| Losses | ordinal (label smoothing 0.1) · hierarchical 0.5 · class-balanced focal 0.3 · kappa 0.5 · boundary 0.2 · under-grading 0.15 (stages 3–4) · lesion 0.3 or 0.1 · contrastive 0.1 (4,096 memory) · XAI mass 0→0.02→0.05 | lesion weight by S3; lesion on/off by S7 |
| Sampling | class power −0.25 + hard-example mining; 8,000 images/epoch | fixed (P2 lesson) |
| Augmentation | flip, ±15° rotation, 0.9–1.1 scale; colour/gamma/JPEG/noise/blur from stage 2 | ✅ (A2) |
| Schedule | stages 5 / 12 / 14 / 14 / 3 (frozen → LoRA → top third → full → balanced head), patience 14 | ✅ dry run (A20) |
| Selection | full validation set; 3-epoch moving average; best.pt = average of that window | ✅ (A16, A17) |
| Calibration & decoding | per-class temperature; cut-offs on validation; fellow-eye head + blend; balanced (primary) and QWK-optimised operating points | built + tested on the pilot model |
| Referral | ungradable, high entropy or TTA disagreement → human; coverage-vs-error curves | built + tested on the pilot model |
| Testing | 6-view TTA; internal test + Messidor-2 + IDRiD (all + official 103) + FDR26; patient-level bootstrap CIs; once per final model | built + tested on the pilot model |
| XAI | crop-level high-resolution attribution, gradient-weighted transformer attribution; IDRiD + DDR-test expert masks; deletion/insertion; randomisation sanity check | built + tested on the pilot model |
| Proof | plain-RETFound baseline + ablations (P13) | decided after the pilot |

## 3. Execution order

| Phase | What | GPU time | Decision rule (validation only) |
|---|---|---|---|
| Done | caches, audit, segmenter, lesion maps, label noise, all group-A tests | — | — |
| S1 | Screen: raw / RMLN-G / RMLN-LC (8 epochs each) | ~7.5 h | best mean of last 3 epochs; ties (≤ 0.003) to the simpler |
| S0, S2, S3, S7 | Noise floor (seed 202), ALPP off, lesion weight 0.1, lesion maps off | ~10 h | `r8/scripts/r8_08_decide.py`: changes adopted only beyond the noise floor |
| Pilot | 16 epochs with the final settings | ~7 h | GO: ≥ 0.629 (R7's whole-run best), G1 ≥ 0.25 with G0 ≥ 0.85, ahead of R7 at most epochs; alarms B1–B4 |
| P8–P10 | Build + run calibration, decoding, referral, TTA, externals, XAI on the pilot model | ~3 h | chain runs end to end |
| **User decision** | Report → final instructions | — | — |
| Main | Seed 101 (≈ 20 h), then 202 and 303 if confirmed | ≈ 60 h | — |

Start: after run_all (expected 3 Dec, 8 AM–2 PM IST). Sensitivity + pilot report: about 4 Dec afternoon.

## 4. Claims R8 is designed to support

1. R8 beats R7 and a same-protocol plain-RETFound baseline (paired bootstrap, DeLong).
2. Messidor-2 referable AUC above published results on the same public data (Voets et al. ≈ 0.85; target Gargeya
   ≈ 0.94), with no grade shift.
3. Competitive on the official IDRiD 103-image test split.
4. RMLN improves lesion visibility over Graham (+8–22%, all lesion types) and removes its edge halo (−90%).
5. Grade-1 detection improved through lesion evidence, with explanations validated against expert masks.

Honest limits: published results built on large multi-graded private data (Gulshan 2016) are not a fair target; the
Kaggle official test set is not used, so no head-to-head EyePACS leaderboard claim.
