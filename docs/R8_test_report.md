# R8 pre-run test report — group A (2 Dec 2026)

Plan: `docs/R8_test_plan.md`. Code: `r8/tests/`. Results: `outputs/r8/tests/`, `outputs/r8/audit/`,
`outputs/r8/lesion/`, `outputs/r8/label_noise/`. All design decisions used EyePACS training/validation
images or DDR only; the internal test split and external cohorts were not used for any decision.

## Summary

25 checks run · 21 passed first time or after a fix · **7 real problems found and fixed** ·
**4 method changes made from the evidence** · 1 check moved to the pilot (exact training speed).

## Results

| # | Test | Result | Outcome |
|---|---|---|---|
| A1 | Ordinal label smoothing | grade 2 -> 0.05 / 0.90 / 0.05 on grades 1/2/3; eps 0 = hard targets | ✅ |
| A2 | Augmentation geometry | lesion map within 8 px of the marker (1 grid cell = 9 px); crops within jitter | ✅ |
| A3 | Stability under 4 camera shifts (EyePACS train, 60 img) | masked local norm 0.088, colour-norm 0.095, our Graham 0.163, original Graham 0.172, raw 1.20 | ⚠️ method change |
| A4 | Lesion visibility, DDR-val expert masks (51 img) | MA: raw 0.34, original Graham 1.08, **our Graham 1.20**, masked local norm **1.42** | ⚠️ method change |
| A5 | Edge halo | original Graham 1.66, **our Graham 0.17 (-90%)**, masked local norm 0.22 | ✅ |
| A7 | Cache integrity | 35,108 images, 0 failed, grades and frozen split identical, no patient in two splits | ✅ (after a test bug fix) |
| A8 | Duplicates (retinal-detail nearest neighbour) | most similar pairs are featureless images of different eyes, not duplicates; no leak found | ✅ |
| A8c | Ungradable images | A1 gate accepted 136 of the 176 lowest-detail images (incl. a blank photo) | ❌ -> fixed (new rule) |
| A9 | Segmenter, DDR **test** (held out) | Dice MA 0.29, HE 0.37, EX 0.60, SE 0.42; AUPR 0.24 / 0.36 / 0.63 / 0.43 | ✅ |
| A10 | Lesion maps carry signal (EyePACS val) | MA burden: referable AUROC 0.80, **grade 1 vs 0 AUROC 0.705** (old maps 0.48–0.55) | ✅ |
| A11 | Lesion overlays | marks on real exudates/haemorrhages/cotton-wool spots; none on vessels or rim | ✅ |
| A12 | Lesion maps under augmentation | same transform path as A2 | ✅ |
| A13 | Label noise (out-of-fold) | first rule down-weighted 10% of every grade on a weak model (OOF QWK 0.44) | ❌ -> fixed |
| A14 | GPU memory at real settings | 41.3 GB peak (80 GB card) | ✅ |
| A14b | Loss balance at real settings | lesion term 322 at start (~95% of the loss) | ❌ -> fixed (6.8) |
| A15 | Overfit 16 images, full regularisation | QWK 0.3–0.5 after 240 steps | expected (regularised) |
| A15b | Overfit 16 images, regularisation off | **QWK 1.0, accuracy 1.0** by epoch 26; lesion loss falls 1.72 -> 1.12 | ✅ no pipeline bug |
| A16 | Kill + resume mid-stage | selection window lost on resume -> no best.pt -> crash | ❌ -> fixed, re-tested ✅ |
| A17 | Window averaging | saved best.pt = exact mean of its 3 epochs (max diff 0.0) | ✅ |
| A18 | Preprocessing travels with the checkpoint | recorded and re-applied at evaluation | ✅ |
| A19 | Disk | 31 GB free; screen checkpoints pruned automatically | ✅ |
| A20 | Dry run of every command (3 screens, pilot, main) | all parse, find inputs, build datasets; stage plans correct | ✅ (after a bug fix) |
| — | Training speed | ~7 img/s estimated -> ~20 h per seed | measured in the pilot (B5) |

## Problems found and fixed

1. **Graham edge halo** created false lesion contrast at the rim -> retina-masked normalised blur (A5: -90%).
2. **Selection window not saved on resume** -> crash / lost selection after a restart -> persisted to disk, plus a
   guaranteed best.pt.
3. **Lesion loss swamped training** (322, ~95% of the loss) because the lesion experts started from random large
   logits -> prior initialisation (p = 1%) -> 6.8.
4. **New preprocessing not accepted by the trainer** -> would have crashed the screen run at launch.
5. **Stage-list bug** silently dropped stage 5 -> fixed in the orchestrator.
6. **A1 quality gate misses ungradable images** -> R8 rule: A1 retake OR retinal detail <= 0.0236 (train 0.5%
   quantile): 233 train / 53 val / 35 test images, weight 0.3 in training, referred to a human at test time.
7. **Label-noise rule too aggressive** for a weak OOF model -> only confident disagreement backed by the fellow eye:
   149 images at 0.5 (16 of them grade 1, instead of 135).

## Method changes made from the evidence

| Change | Evidence |
|---|---|
| Colour-norm + Graham dropped | worse than Graham alone on stability (0.30 vs 0.17) and lesion visibility, all 4 types |
| Colour-norm dropped | dominated by masked local norm on stability (0.095 vs 0.088) and visibility (MA 0.31 vs 1.42) |
| **Retina-masked Graham (ours)** kept | beats original Graham on lesion visibility for all 4 types (+8–22%) and removes 90% of the halo |
| **Masked local mean–std normalisation** added | most stable under camera shifts (2.5x more exposure-robust than Graham) and best microaneurysm visibility; -15% on hard exudates |
| Lesion targets binarised at the segmenter's DDR-val thresholds | standard pseudo-mask practice; thresholds MA 0.15, HE 0.80, EX 0.80, SE 0.45 |

Preprocessing screen (validation decides): **raw · retina-masked Graham · masked local mean–std normalisation**.

## Watch items for the pilot

- Lesion term share of the loss (alarm if > 40% after stage 2); contrastive term grows with its memory (expected).
- Epoch-to-epoch score swings: CORAL thresholds train at 10x LR; R8's 3-epoch window counters it; a lower ladder LR is
  the fallback if the pilot still swings.
- Exact speed per epoch (B5) -> final time per seed.

## Pilot go/no-go rules (validation only, fixed now; `r8/scripts/r8_07_pilot_report.py`)

GO = all of: best 3-epoch mean balanced score >= 0.629 (R7's whole-run best) within 16 epochs; at that point grade-1
recall >= 0.25 and grade-0 recall >= 0.85; ahead of R7 at the same epoch for most epochs >= 8. Alarms B1–B4 reported.

---

# Addendum (2 Dec, ~9:40 PM IST): post-training chain built and tested (CPU)

| # | Item | Result |
|---|---|---|
| P8 | `r8/scripts/r8_09_decode.py`: vector temperature, fellow-eye blend, balanced + QWK cut-offs, referral (ungradable OR entropy OR 6-view disagreement), patient-level CIs, per-image decoded outputs | Tested on seed 7 predictions: internal balanced 0.624 -> 0.640, QWK 0.700 -> 0.737; ECE 0.034 -> 0.016 internal but WORSE on Messidor-2/FDR26 (EyePACS-fitted calibration does not transfer: reported as measured) |
| P9 | 6-view TTA (`--tta-views orig,hflip,rot10,rotm10,scale09,scale11`), per-image view spread saved | View geometry exact (0 px); runs on the pilot model (validation only) |
| P10 | `r8/scripts/r8_12_xai_eval.py`: high-res gradient x input (global + 8 crops), last-block token attribution, lesion-expert evidence, random baseline; pointing / AUPR / Dice@k vs expert masks; deletion curves; cascading-randomisation sanity check | Runs end to end on CPU; XAI caches with aligned expert masks: IDRiD seg 81, DDR test 225 |
| P14 | `r8/scripts/r8_13_final_comparison.py`: identical decoding for every model, paired bootstrap + DeLong, Holm, referral and published-results tables | Tested on seeds 7 / 2024 / 1337 |
| P13 | 4 full-length runs (baseline without lesion pathway/crops; original Graham; lesion maps off; ALPP flipped), gated by `--p13` | All dry runs pass |
| Data | External R8 caches: integrity, detail scores, lesion features | All pass (Messidor-2: 870 paired exams) |

Bugs found and fixed: ALPP sqrt(0) -> NaN input gradients (safe sqrt); undetached tensors; sanity check covered one method only; sanity check could not reach the lesion experts (cascading randomisation now); LayerNorm gains zeroed during randomisation; decode now saves per-image outputs.

Finding: with identical decoding the earlier runs rank 2024 (internal balanced 0.658) > 1337 (0.653) > 7 (0.640), differences
not significant (Holm p 0.12–0.34). **The bar for R8 is the best earlier run under the same decoding: internal 0.658.**

Watch item: on the 16-image test checkpoint the sanity rank correlations were gradient x input 0.79, token attribution 0.55,
lesion evidence 0.51 — only methods that pass the sanity check on the pilot model will be claimed.
