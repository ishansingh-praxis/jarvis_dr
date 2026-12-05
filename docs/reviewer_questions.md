# Reviewer question bank

491 questions a reviewer, examiner or mentor may ask about the RETFound-LAFT-XAI study, with short answers based on the run logs, evaluation outputs and code as of 5 Dec 2026.

Numbers refer to the EyePACS test set unless another cohort is named. Balanced = 0.6·QWK + 0.4·macro F1. Published values are from abstracts or citing sources and must be checked against the full papers before citing.

## Contents

- [Project scope and novelty](#project-scope-and-novelty) (20)
- [Datasets: EyePACS](#datasets-eyepacs) (20)
- [Datasets: external cohorts and lesion data](#datasets-external-cohorts-and-lesion-data) (18)
- [Data split, leakage and protocol](#data-split-leakage-and-protocol) (15)
- [Image quality and ungradable images](#image-quality-and-ungradable-images) (15)
- [Preprocessing](#preprocessing) (20)
- [Label noise](#label-noise) (15)
- [Proposed model and backbone](#proposed-model-and-backbone) (26)
- [Lesion segmenter and lesion evidence](#lesion-segmenter-and-lesion-evidence) (15)
- [Loss functions](#loss-functions) (20)
- [Training schedule and optimisation](#training-schedule-and-optimisation) (29)
- [R9 additions](#r9-additions) (21)
- [Uncertainty and calibration](#uncertainty-and-calibration) (20)
- [Decoding and thresholds](#decoding-and-thresholds) (12)
- [Evaluation metrics](#evaluation-metrics) (20)
- [Statistics](#statistics) (15)
- [Results: in-domain (EyePACS)](#results-in-domain-eyepacs) (15)
- [Results: external generalisation](#results-external-generalisation) (15)
- [Baselines and ablations](#baselines-and-ablations) (20)
- [Published comparisons](#published-comparisons) (25)
- [Explainability](#explainability) (25)
- [Robustness to image noise and corruption](#robustness-to-image-noise-and-corruption) (10)
- [Clinical relevance, deployment and safety](#clinical-relevance-deployment-and-safety) (25)
- [Reproducibility and compute](#reproducibility-and-compute) (20)
- [Limitations and future work](#limitations-and-future-work) (20)
- [Ethics, fairness and privacy](#ethics-fairness-and-privacy) (15)

## Project scope and novelty

**Q1. What problem does the project solve?**

Five-grade diabetic retinopathy (DR) grading from one colour fundus photograph, with lesion evidence, calibrated confidence and referral of uncertain images, trained only on public data.

**Q2. What is the one-sentence contribution?**

A RETFound-based grading pipeline that adds lesion-grounded crops and experts, staged parameter-efficient fine-tuning, fellow-eye fusion and self-distillation (R9), and reaches 0.725 balanced score and QWK 0.826 on a held-out EyePACS test split while transferring to three external cohorts without retraining.

**Q3. What is new compared with plain RETFound fine-tuning?**

Lesion maps from our own DDR segmenter drive 8 lesion-centred crops and six lesion experts; staged LoRA then partial unfreezing; ordinal and hierarchical heads; label-noise and quality weighting; a validation-only decoder with fellow-eye blending; and, in R9, cross-eye fusion, 23 lesion/quality features in the heads, R8 soft labels, SWA in stage 4 and a guarded heads-only stage 5.

**Q4. Is this an engineering combination or a methodological contribution?**

Both. The individual parts exist in the literature; the contribution is the combination under a strict public-data constraint, the per-epoch must-beat gate, and the measured evidence (paired statistics, expert-mask XAI scoring, four external cohorts). The ablations still need to show which parts carry the gain.

**Q5. Why five grades instead of referable versus non-referable?**

Screening programmes act differently on mild, moderate, severe and proliferative DR, and a binary AUC can look excellent while mild DR is missed entirely. Five grades with per-grade recall make the weak grade visible.

**Q6. Why restrict training to public data?**

So that the method, not a private data advantage, is compared, and anyone can rerun the study. It is also a standing study rule: no additional training data.

**Q7. Who is the intended user of the model?**

A screening programme that grades fundus photographs and refers uncertain or referable cases to a human grader. It is a research prototype, not a medical device.

**Q8. What are the study's objectives?**

O1 beat our own best run, O2 raise mild-DR recall while keeping grade-0 recall at or above 0.85, O3 hold or improve external results, O4 lesion evidence that matches expert masks, O5 calibrated screening with referral, O6 honest reporting of every epoch and every attempt.

**Q9. Which objectives were met?**

O1 on EyePACS test (R9 0.725 vs R8 0.684), O4 (pointing 7× random), O5 (referral and NPV mode built) and O6. O2 is partly met (G1 recall 0.25) and O3 is met for Messidor-2 and IDRiD but not FDR26.

**Q10. What is the primary endpoint?**

Balanced score = 0.6·QWK + 0.4·macro F1 on the held-out EyePACS test split, fixed before R8 was designed.

**Q11. What are the secondary endpoints?**

QWK, macro F1, accuracy, per-grade recall, referable and sight-threatening AUC, macro AUROC, calibration (ECE, Brier, NLL), referral coverage and missed referable DR, and the same on four external cohorts.

**Q12. What does R1 to R9 mean?**

Successive recipes of the same pipeline. The earlier study runs (seed 1337 old recipe, seed 2024 new recipe, R7 seed 7) were followed by R8 (seed 101) and R9 (a fork of R8 that had to beat R8 at every epoch).

**Q13. Why is R9 called a fork of R8?**

It keeps R8's entire pipeline, split, decoder and schedule and adds five changes on top, so differences can be traced to those changes.

**Q14. What is the final proposed model?**

The R9 ensemble: one third R9 best.pt (average of the three stage-5 epochs) and two thirds the stage-4 SWA weights, scored with 6-view TTA and the validation-fitted decoder.

**Q15. How long did the full project take on the GPU?**

About 71 GPU hours of training across all runs listed, plus 11.6 hours for the archived R8 stage-4 run; R9 alone took 15.5 hours and R8 14.7.

**Q16. What is the clinical motivation for lesion grounding?**

DR grades are defined by lesions (microaneurysms, haemorrhages, exudates, new vessels). Tying the grade to lesion evidence makes the decision checkable and should transfer better across cameras.

**Q17. Is the project name "RETFound-LAFT-XAI" accurate?**

Mostly. RETFound (backbone), Lesion-Aware, Adaptive (LoRA, staging), Foundation Transfer and XAI all describe what was built and measured. "Temporal Prognosis" in the long title is not supported: there is no longitudinal data and prognosis metrics were not computed, so it should be dropped.

**Q18. What would be a better final title?**

For example: "Lesion-aware, fellow-eye-aware transfer of a retinal foundation model for explainable five-grade DR grading from public data". The short name can stay RETFound-LAFT-XAI with LAFT = Lesion-Aware Adaptive Foundation Transfer.

**Q19. What is the single most important limitation?**

R8 and R9 are each one training seed, and no R9 ablation has been run, so the +0.041 gain is real on these test images but not yet shown to be robust across seeds or attributable to a specific change.

**Q20. What is out of scope?**

Diabetic macular oedema grading, prognosis over time, OCT, prospective clinical evaluation and any use of private or additional training data.


## Datasets: EyePACS

**Q21. Which dataset is used for training?**

EyePACS 2015 (Kaggle Diabetic Retinopathy Detection, training portion): 35,126 labelled images; 35,108 were usable after preprocessing, from 17,561 patients.

**Q22. How large is the EyePACS data on disk?**

The raw copy we hold is a 1024 px JPEG version (6.2 GB, 35,113 files including the label file). The R8/R9 cache is 13 GB; the earlier uncompressed R7-era cache was 108 GB (a 103 GB image array of 35,108 × 1024 × 1024 × 3 bytes plus lesion and anatomy maps).

**Q23. Why 35,108 and not 35,126 images?**

The 1024 px source version we hold contains 35,108 of the 35,126 Kaggle training images; the 18 others are absent from it. The R8 cache built all 35,108 with zero failures (integrity test a7).

**Q24. How is EyePACS split?**

Once, by patient, into 24,575 training, 5,267 validation and 5,266 test images (12,293 / 2,634 / 2,634 patients). The split is frozen in data/split.json and used by every run.

**Q25. Why split by patient?**

The two eyes of one patient share a grade 87% of the time and look alike; an image-level split would leak one eye into training and the other into test, inflating results.

**Q26. What is the grade distribution?**

Training split: 73.4% no DR, 6.9% mild, 15.1% moderate, 2.5% severe NPDR, 2.0% PDR. Validation and test have the same mix within 0.2 points.

**Q27. Who graded EyePACS?**

One clinician grader per image under the EyePACS protocol (ETDRS-based international scale). There is no adjudication, so labels are noisy.

**Q28. Why not use the official Kaggle test set?**

Its labels were released later and its images (53k) are a different distribution of cameras; we kept all evaluation on a frozen patient-level split we control, and say so wherever we compare with Kaggle-test numbers.

**Q29. How many cameras or domains does EyePACS contain?**

Many. Each image is fingerprinted by shape, colour temperature and field fill (e.g. "square-cool-full"); these camera domains are used for the subgroup analysis and the domain-adversarial head.

**Q30. How was such a large dataset handled in training?**

The retinal field is extracted once into a compressed 1024 px JPEG cache (13 GB instead of 110 GB), with FOV masks, lesion maps, anatomy maps and crop centres precomputed. Each epoch samples 8,000 images with class and hardness weighting, read by 20 worker processes and preprocessed on the fly.

**Q31. Does every epoch see every image?**

No. Each epoch draws 8,000 of the 24,575 training images, weighted by class (power −0.25) and by hardness; over 48 epochs each image is seen about 16 times on average.

**Q32. Why sample 8,000 per epoch instead of the full set?**

It gives frequent validation checkpoints (about 20 minutes per epoch) for the gate and window selection, and lets the sampler emphasise rare and hard cases.

**Q33. Were duplicates checked?**

Yes. A 64-bit difference hash audit across splits is stored in outputs/r8/audit (a8_duplicates); near-duplicates do not cross the patient split.

**Q34. How many ungradable images are there?**

233 images in training were flagged ungradable by the quality module; they train at weight 0.3 and are referred to a human at test time.

**Q35. What image resolution does the model see?**

The cache stores 1024 px; the global view is 512 px (640 px in R9 stage 4) and eight lesion-centred crops are 320 px.

**Q36. Is EyePACS representative of a screening population?**

It is a US primary-care screening programme with mixed cameras and ethnicities. It is skewed towards no DR, which matches screening, but its labels are single-grader.

**Q37. What metadata is available?**

Patient id, eye (left/right), grade, and our derived quality scores, domain fingerprint, optic-disc and macula centres and lesion burdens. Age, sex, ethnicity and HbA1c are not available.

**Q38. How much RAM or disk does training need?**

The R8 cache needs 13 GB of disk for EyePACS; training ran on a 1 TB RAM machine but does not need it, because images are read from JPEG on demand.

**Q39. Why was the earlier 108 GB cache replaced?**

It stored preprocessed pixels uncompressed, which fixed the preprocessing at cache time. R8 stores the untouched field once and applies one preprocessing at load time, so preprocessing options can be compared without rebuilding.

**Q40. How long does the cache take to build?**

It is a one-off multi-process CPU job (hours, not days); the build is resumable and skips rows already written, and the a7 integrity test checks the result.


## Datasets: external cohorts and lesion data

**Q41. Which external cohorts are used?**

Messidor-2 (1,744 images, 874 patients), IDRiD grading set (516 images, plus its official 103-image test split) and FDR26 (2,999 images, 1,918 patients). None is used for training, selection or calibration.

**Q42. How large are the external datasets on disk?**

Raw: Messidor-2 4.6 GB, FDR26 1.7 GB, IDRiD (grading and segmentation) 1.4 GB. R8 caches: Messidor-2 631 MB, FDR26 1.1 GB, IDRiD 194 MB.

**Q43. Which Messidor-2 labels are used?**

The adjudicated five-grade labels released with Krause et al. 2018, the same reference standard used by Gulshan and Voets for referable DR.

**Q44. Why does Messidor-2 matter most?**

It is the standard external test set for DR, has adjudicated labels and is where most published public-data models report results, so it gives the closest head-to-head comparisons.

**Q45. What is IDRiD?**

The Indian Diabetic Retinopathy Image Dataset (ISBI 2018 challenge): 516 grading images (413 train, 103 official test) from a Kowa camera, plus 81 images with pixel-level lesion masks.

**Q46. Why report both IDRiD 516 and IDRiD 103?**

516 gives tighter intervals; the official 103 is what the challenge and RETFound report, so it is the like-for-like comparison.

**Q47. What is FDR26?**

An external cohort of 2,999 graded images (1,918 patients, no laterality) with a near-uniform grade mix and a different grading convention; it is the hardest cohort for every model.

**Q48. Which lesion-annotated data are used?**

DDR lesion segmentation (757 images with MA, HE, hard and soft exudate masks; 913 MB) to train the segmenter, and IDRiD segmentation (81 images) plus DDR test (225 images) to score explanations.

**Q49. Is DDR grading data used for training the grader?**

No. Only DDR's lesion masks are used, to train the lesion segmenter; its grades are not used.

**Q50. How much data is there in total?**

About 14.8 GB of raw images (EyePACS 6.2, Messidor-2 4.6, lesion sets 2.3, FDR26 1.7), about 15 GB of R8 caches, 124 GB of older R7-era caches and 3.7 GB of checkpoints: 157 GB in the data folder.

**Q51. Were the external cohorts preprocessed differently?**

No. The same field extraction and the same preprocessing apply to every image of every cohort; quality references are calibrated on EyePACS training images and reused unchanged.

**Q52. Do external grade mixes differ from EyePACS?**

Yes. Messidor-2 is 58% no DR, IDRiD 33%, FDR26 17%, against 73% in EyePACS, so accuracy is not comparable across cohorts; balanced score and QWK are.

**Q53. Could external labels be noisier than EyePACS?**

Messidor-2 is adjudicated and likely cleaner. FDR26's grading convention differs: every model under-grades it by about 0.85 of a grade, which suggests a label-scale shift.

**Q54. Why not use APTOS 2019?**

It was not part of the frozen study design; the APTOS winner (QWK 0.936) is listed as context only and R8/R9 were not tested on it.

**Q55. Are any external images seen during model selection?**

No. Selection, calibration, cut-offs and referral thresholds are fitted on EyePACS validation only; external cohorts are scored once.

**Q56. How were external camera differences handled?**

Quality-aware training, a domain-adversarial head (weight 0.1), photometric augmentation and validation-only calibration; no target-site adaptation, which would use target data.

**Q57. Why not fine-tune on the external sets like RETFound did?**

The question is how well a model trained once transfers; fine-tuning on each target would answer a different question and would use the test labels.

**Q58. What is the role of the colour reference?**

It is the LAB mean and standard deviation of 2,000 EyePACS training fields, computed in the audit. It is needed only for the colour-normalisation preprocessing options; in the chosen raw mode it is stored but not applied to pixels.


## Data split, leakage and protocol

**Q59. Is there any patient overlap between train, validation and test?**

No. The split is by patient id and checked in the audit; both eyes of a patient are always in the same split.

**Q60. Was the test set ever used before the final evaluation?**

No. Every choice was fixed on validation, and test and external cohorts were scored once per model. Post-hoc decoders were chosen on held-out validation and their test scores are reported even when they lose.

**Q61. Could the R8 teacher leak test information into R9?**

No. R8 was trained on the same training split and its soft labels were computed only for training images; validation and test images never passed through the teacher during R9 training.

**Q62. Could validation be overfitted, given it drives so many choices?**

It drives the gate, window selection, calibration and decoder, so validation scores may be optimistic. Test (0.725) is not below validation (0.718), so there is no sign of overfitting to validation.

**Q63. What is the held-out decoder?**

Decoder cut-offs fitted on one patient half of validation and scored on the other half, so the validation bar for R9 is not inflated by fitting cut-offs on the same images.

**Q64. Are hyper-parameters tuned on test?**

No. Hyper-parameters come from the earlier runs' validation results and fixed design decisions recorded before R8.

**Q65. Is the split stratified by grade?**

Yes, the patient-level split keeps grade proportions within 0.2 percentage points across train, validation and test.

**Q66. Why is the validation set as large as the test set?**

Calibration, cut-offs and the per-epoch gate need enough minority-grade images (about 128 severe and 104 PDR) to be stable.

**Q67. What happens to images that fail quality checks at test time?**

They are scored but flagged for referral; all metrics are reported on all images, so no image is silently dropped.

**Q68. Are results reported per image or per patient?**

Per image (eye). Confidence intervals resample patients so the correlation between two eyes is respected.

**Q69. How do you make sure earlier runs are compared fairly?**

All models are re-decoded with the same validation-fitted procedure and 6-view TTA on the same images before comparison.

**Q70. Is there a risk that the must-beat-R8 gate leaks information?**

It compares validation scores only; it never touched test. It also never triggered, since all 48 epochs passed on the first attempt.

**Q71. Was any data cleaning done using test labels?**

No. Suspect-label detection used out-of-fold predictions on training data and fellow-eye checks only.

**Q72. Was the study pre-registered?**

Not formally, but the primary metric, split and decision rules were fixed and written down (R8 plan document, run settings) before the runs that are reported.

**Q73. How are failed or stopped runs handled?**

Reported, not hidden: R8 v1 (stopped at epoch 14) and R8 stage-4 run 1 (archived) are on the dashboard with their scores.


## Image quality and ungradable images

**Q74. How is image quality assessed?**

A quality module scores gradability, artefacts, field of view, blur, illumination, domain distance and lesion contrast, combined into one quality score with fixed weights (quality 0.3, lesion 0.25, blur 0.2, illumination 0.15, domain 0.1).

**Q75. Are ungradable images removed?**

No. 233 ungradable training images train at weight 0.3, and at test time ungradable images are referred to a human.

**Q76. Why not discard ungradable images?**

Screening must handle them; discarding would make test results look better than deployment. Down-weighting keeps their signal without letting them dominate.

**Q77. Does performance depend on image quality?**

Only slightly for R9: accuracy across low, mid and high quality buckets spreads by 0.009 (R8 0.027, earlier seeds 0.010–0.061).

**Q78. How is blur measured?**

Variance of the Laplacian inside the field, normalised to a reference of 220.

**Q79. How is the domain score computed?**

From red/green ratio, field fill and saturation against EyePACS training references; it measures how far an image is from the training domain.

**Q80. Are quality references recalibrated for external cohorts?**

No. They are fitted on EyePACS training images and reused unchanged, so the domain score always measures distance from the training domain.

**Q81. Does quality feed into the model?**

Yes: quality scores enter the expert gate context and, in R9, the 23 lesion/quality features feed the heads.

**Q82. What is lesion contrast-to-noise ratio used for?**

It measures whether lesions are visible after preprocessing; it was used to check that preprocessing options do not wash out small lesions.

**Q83. How many images were referred on EyePACS test?**

The R9 ensemble decides 84% automatically and refers 16%.

**Q84. Does the referral rule use labels?**

No. It uses ungradability, prediction entropy and disagreement between TTA views, with a threshold set on validation for about 90% automatic coverage.

**Q85. Are low-quality images a source of label noise?**

Partly; graders disagree more on poor images. That is why quality and label-noise weights are both used.

**Q86. Is image quality balanced across splits?**

Yes, the patient-level split keeps the quality distribution similar; the audit compares quality axes between splits.

**Q87. How does quality compare across external cohorts?**

Messidor-2 and IDRiD are higher quality and more uniform than EyePACS; FDR26 differs in field shape and colour, which raises its domain distance.

**Q88. Could the quality score itself be biased by camera?**

Yes, the domain component is camera-dependent by design; it is used for weighting and referral, not to exclude images.


## Preprocessing

**Q89. What preprocessing does the final model use?**

Retinal-field extraction only: the field of view is detected, the image is cropped to it, padded to a square, resized to 1024 px with the surround black, and the mask stored. No rim trim, intensity or colour normalisation is applied in this mode.

**Q90. What should the preprocessing step be called?**

We propose "RFX-1024: native retinal-field extraction". It names what it does (field extraction at 1024 px, native colour kept) and avoids implying normalisation.

**Q91. Why no Graham or CLAHE normalisation?**

RETFound was pre-trained on unnormalised colour fundus images, so the raw field matches its input distribution. In a frozen-feature screen, raw scored macro AUROC 0.699 and QWK 0.416 against 0.679 / 0.393 for retina-masked Graham and 0.679 / 0.318 for retina-masked local normalisation.

**Q92. Was a normalised preprocessing tried in a full run?**

Yes. R8 v1 used RMLN-LC (retina-masked local mean/std normalisation); at epoch 14 it scored 0.599 balanced against 0.654 for R8 FINAL with the raw field, so it was stopped.

**Q93. What were the earlier runs' preprocessing?**

CLAHE-based enhancement with two quality-dependent paths (Graham / ALPP); about 31% of EyePACS went through a different path, which mixed image styles.

**Q94. What is RMLN?**

Retina-Masked Local Normalisation, our variant of Graham's local-mean subtraction computed only inside the field so the black surround does not create a bright rim, with the outer 3% of the field trimmed. RMLN-G subtracts the local mean; RMLN-LC also divides by the local standard deviation.

**Q95. Is the same preprocessing applied to every cohort?**

Yes. One preprocessing for every image of every cohort, applied at load time.

**Q96. Is augmentation applied before or after preprocessing?**

Before, so any normalisation would see realistic camera variation. With the raw field this order does not matter for pixels but keeps the geometry of masks and crops consistent.

**Q97. What augmentation is used?**

Horizontal flip, rotation ±15°, scale 0.9–1.1 (image, mask, lesion maps and crop centres move together) and photometric jitter. The stronger "robust" set (colour temperature, gamma, JPEG, noise, blur) is off in every stage of R8 FINAL and R9; the run logs show robust_from_stage 0 and stage-5 corrections off.

**Q98. Why is robust augmentation not used?**

R8 v1 used it from stage 2 (with RMLN-LC preprocessing) and reached 0.599 at epoch 14 against 0.654 for R8 FINAL, so the final recipe dropped it. An earlier note said "stage 5 only"; the logs show that was never switched on.

**Q99. Why 1024 px cache but 512 px model input?**

1024 px preserves microaneurysm detail for the 320 px lesion crops, while the 512 px global view keeps the ViT-L affordable.

**Q100. How are lesion crops chosen?**

Eight crop centres per image are precomputed from the lesion maps (stored in crops.npy, in the 1024 px grid), with 12% position jitter during training.

**Q101. Is JPEG compression in the cache a problem?**

The cache is JPEG quality 95 at 1024 px and the source images were already JPEG. The integrity test (a7) checks that all 35,108 files are readable, the right shape and matched to labels and splits; pixel error against the source was not measured separately.

**Q102. Does the black surround affect the model?**

It is constant across images and outside the field mask, so the crops, attribution maps and pointing scores ignore it.

**Q103. How is the field of view detected?**

Grey-level threshold at max(7, 0.18 × mean brightness), morphological opening and closing, and the largest connected component kept; the image is cropped to the mask's bounding box, padded to a square and resized to 1024 px.

**Q104. Why not colour-normalise to handle camera differences?**

Colour normalisation (Reinhard) was available, but the raw field transferred better in the screen and kept RETFound's pre-training distribution; camera variation is handled by augmentation and the domain head instead.

**Q105. Is the preprocessing reproducible?**

Yes; r8/scripts/r8_02_build_cache.py rebuilds the cache deterministically and is resumable.

**Q106. What is ALPP?**

Adaptive Lesion-Preserving Preprocessing from the earlier recipe: a learned gate over normalised, contrast, vessel and lesion branches. It is disabled in R8 and R9.

**Q107. Did preprocessing change the lesion segmenter's input?**

The segmenter runs on the same extracted fields, so its maps align pixel for pixel with the grader's input.

**Q108. Does preprocessing take time at inference?**

Field extraction takes a fraction of a second per image on CPU; the raw mode adds no further cost.


## Label noise

**Q109. How noisy are EyePACS labels?**

Single-grader labels without adjudication. Krause et al. 2018 show that individual graders disagree noticeably with an adjudicated reference, most often between adjacent grades such as mild and moderate.

**Q110. How were suspect labels found?**

Out-of-fold predictions on the training split plus a fellow-eye consistency check; 149 images where both disagreed strongly with the label were flagged.

**Q111. What happens to suspect labels?**

They stay in training at weight 0.5 rather than being removed or relabelled.

**Q112. Why not relabel them?**

Relabelling with our own model would bake its errors into the targets; down-weighting limits harm without assuming we know the true grade.

**Q113. Does label smoothing help with noise?**

Label smoothing 0.1 is used on the classification targets to soften overconfident fitting of possibly wrong labels.

**Q114. Is the ordinal loss robust to noise?**

CORAL ordinal thresholds penalise a one-grade error less than a large one, which matches the most common kind of label noise (adjacent grades).

**Q115. Does self-distillation help with noise?**

R8's soft probabilities (KD weight 0.3, temperature 2) carry information about grade boundaries that a single noisy hard label cannot; this is one motivation for R9's distillation.

**Q116. How does noise limit achievable QWK?**

With single-grader references, even a perfect model cannot exceed the agreement between graders; Krause et al. report individual specialists at kappa 0.82–0.91 against adjudication.

**Q117. Is label noise worse for mild DR?**

Yes; mild DR depends on a few microaneurysms that graders easily miss, so G0/G1 confusion is both a model and a label problem.

**Q118. How do adjudicated labels change the picture?**

On Messidor-2 (adjudicated), R9 reaches QWK 0.799 and referable AUC 0.958 without training on it, which suggests the model is not merely fitting EyePACS noise.

**Q119. What fraction of the training set is down-weighted?**

About 1.6%: 233 ungradable (weight 0.3) and 149 suspect labels (weight 0.5).

**Q120. Were noise weights validated?**

They were set once before R8 and not tuned on test; their separate effect is part of the planned ablations.

**Q121. Could hard-example mining amplify noise?**

Yes, mislabelled images look hard. Hardness weights are clipped at 4 and smoothed (EMA 0.7) to limit this, and suspect labels are down-weighted.

**Q122. How is noise handled at evaluation?**

It is not corrected: we report against the given labels, and use adjudicated Messidor-2 as a cleaner check.

**Q123. Would a noise-robust loss such as GCE help?**

Possibly; it was not tried. Our choice was weighting plus ordinal and soft targets.


## Proposed model and backbone

**Q124. What is the backbone?**

RETFound MAE, a ViT-Large/16 (305 M parameters) pre-trained by masked autoencoding on about 904k colour fundus images. All 294 tensors of the public checkpoint load with no missing or unexpected keys.

**Q125. How many parameters does the whole model have?**

About 320 M (319,994,058), including heads, lesion experts, fusion and LoRA adapters.

**Q126. How many are trained in each stage?**

Stage 1 heads only (about 14.9 M), stage 2 LoRA + heads (about 15.8 M), stage 3 top third of the backbone (about 116 M), stage 4 the whole model (about 318.5 M), stage 5 fusion and heads (14.9 M).

**Q127. Why RETFound and not an ImageNet model?**

It is pre-trained on retinal images, so its features already encode vessels and lesions. In our short-budget baselines, a ConvNeXt-T reached 0.622 balanced, plain RETFound fine-tuning 0.569, and our pipeline 0.650–0.681.

**Q128. Why does plain RETFound fine-tuning score below ConvNeXt?**

At the short comparison budget a full ViT-L fine-tune with a plain head under-fits the rare grades; the staging, lesion crops and ordinal heads in our pipeline are what make the large backbone pay off.

**Q129. What does the global branch see?**

The whole retinal field at 512 px (640 px in R9 stage 4), giving context such as disc, macula and overall lesion spread.

**Q130. What does the local branch see?**

Eight 320 px crops centred on lesion candidates, processed by the same shared backbone, so small lesions are seen at higher effective resolution.

**Q131. Why share the backbone between global view and crops?**

It halves memory and keeps both views in one feature space; a second ViT-L would not fit at batch 16.

**Q132. What are the lesion experts?**

A mixture of six expert modules (MA, HE, hard exudate, soft exudate, NV, ME; NV and ME inputs are empty because DDR has no masks for them), each reading crop features gated by the matching lesion map, combined by a gate that uses global, lesion, quality and hardness context.

**Q133. How are experts initialised?**

From a lesion prior: the experts are pre-trained for 8 epochs at lr 3e-4 on the lesion maps before grading training, and the grade ladder is initialised from the prior.

**Q134. What is the anatomy fusion?**

Features are pooled over five anatomical regions (optic disc, macula, superior and inferior arcade, periphery) and mixed by a 2-layer graph network (6 nearest neighbours) with 8-head attention into a 384-dimensional fused vector.

**Q135. What is GLA-LoRA?**

Low-rank adapters on the qkv and projection layers of every block, with rank between 2 and 16 assigned per layer from gradient, lesion and attention signals (weights 0.35 / 0.45 / 0.2), alpha 16, dropout 0.05.

**Q136. Why LoRA before unfreezing?**

It adapts the backbone with about 1 M extra parameters while the heads settle, which avoids destroying pre-trained features with large early gradients.

**Q137. What heads does the model have?**

A CORAL ordinal head for the five grades, a hierarchical head for any DR / referable / sight-threatening / PDR, and in R9 the 23 lesion/quality features enter the heads.

**Q138. Why an ordinal head?**

DR grades are ordered; CORAL predicts cumulative thresholds so a one-grade error costs less than a four-grade error and predictions stay rank-consistent.

**Q139. Why a hierarchical head?**

Clinical decisions are binary cut-offs (refer or not, urgent or not); training them directly sharpens the referable and sight-threatening boundaries.

**Q140. What is the domain-adversarial head?**

A small classifier behind a gradient-reversal layer that tries to predict the camera domain (2 domains, weight 0.1), pushing the shared features to be less camera-specific.

**Q141. What is drop-path and why 0.2?**

Stochastic depth that randomly skips residual blocks during training; 0.2 is the usual value for ViT-L fine-tuning and reduces over-fitting.

**Q142. What is layer decay?**

Lower layers get geometrically smaller learning rates (factor 0.65 per block, 0.75 in stage 4) so general low-level features change least.

**Q143. Is EMA used?**

Yes, an exponential moving average of weights with decay 0.995 is kept and evaluated.

**Q144. What is cross-eye fusion in R9?**

A small attention block that mixes each eye's features with its fellow eye's. It is zero-initialised so it starts as an identity, and a learned missing-eye token stands in when the fellow eye is absent or hidden (30% of the time in training).

**Q145. Does the model need both eyes?**

No. The missing-eye token and 30% fellow dropout train it to work with one eye; at test time the fellow eye is used when available.

**Q146. How are the 23 lesion/quality features built?**

Counts and areas of MA, HE, hard and soft exudates from the segmenter maps plus image-quality axes, computed per image; in R9 they pass through 30% feature dropout into the heads.

**Q147. What is the memory footprint?**

Training at batch 16 with 512 px global and 8 × 320 px crops fits on an 80 GB A100 with bfloat16 and gradient checkpointing.

**Q148. How fast is inference?**

Not re-measured for R8/R9. The earlier study seeds measured about 178 ms per image (5.6 images/s) for the full model; R9 with 6-view TTA and two ensemble members costs roughly 12 forward passes per image.

**Q149. Is the model too large for deployment?**

One network is about 1.28 GB in float32 (the R9 ensemble 2.56 GB). It suits a server or cloud screening service; edge deployment would need distillation or quantisation, which was not done.


## Lesion segmenter and lesion evidence

**Q150. How are lesion maps produced?**

By R8's own lesion segmenter: a U-Net with a ResNet-34 encoder trained on DDR lesion masks, producing four maps (MA, HE, hard and soft exudates) per image at 112 × 112 for the experts.

**Q151. How good is the segmenter?**

Dice on DDR test: MA 0.29, HE 0.37, hard exudate 0.60, soft exudate 0.42. Microaneurysms are the hardest, which matches the weak mild-DR recall.

**Q152. How were the binary thresholds chosen?**

Per lesion type on DDR validation: 0.15 (MA), 0.8 (HE), 0.8 (hard exudate), 0.45 (soft exudate).

**Q153. Why train a new segmenter?**

The earlier lesion encoder had Dice 0.05 and its maps scored AUROC 0.48–0.55 against expert masks, which is chance.

**Q154. Is the segmenter trained on any test cohort?**

No. It is trained on DDR only; IDRiD's 81 masked images and DDR test are used only to score explanations.

**Q155. Why are NV and ME channels empty?**

DDR provides no neovascularisation or macular-oedema masks, so those expert inputs are zero; the experts still exist for compatibility.

**Q156. Do lesion maps feed the grade directly?**

Yes: they choose crop centres, gate the lesion experts and, in R9, give the 23 lesion features. The lesion loss (weight 0.3) also trains the model to predict them.

**Q157. What is the lesion loss?**

A segmentation-style loss between the model's lesion predictions and the segmenter maps, weight 0.3. In R7 it was about 60% of the loss with contrastive; after prior initialisation it dropped from 322 to 6.8.

**Q158. Could errors in the segmenter propagate?**

Yes; missed microaneurysms mean fewer crops on mild lesions. The global branch and 30% feature dropout limit the dependence, and the short-budget ablation without crop experts scored 0.681 vs 0.650, so their full-budget value must be confirmed.

**Q159. Why is the lesion-expert ablation better at short budget?**

Without crop experts the model trains faster and has fewer parameters to fit in a short schedule; whether the experts help at the full 48-epoch budget is an open P13 ablation.

**Q160. What do the lesion features add on their own?**

A gradient-boosted model on the 23 features alone reaches 0.574 balanced and grade-0 vs grade-1 AUC 0.75, better than the image model's 0.69 on that pair.

**Q161. Do lesion features transfer across cameras?**

Not fully. Stackers that rely on them lost 0.02–0.18 balanced on external cohorts, which is why the heads use feature dropout and the ensemble keeps the image model's decoder.

**Q162. Is the segmenter used at test time?**

Yes, it runs on every image to give the lesion maps, crop centres and features; it is a fixed part of inference.

**Q163. How long did the segmenter take to train?**

It is a small ResNet-34 U-Net trained once before R8 on 757 DDR images; its cost is negligible next to the grader's 15 GPU hours.

**Q164. Could a better segmenter improve mild DR?**

Probably; MA Dice 0.29 is the bottleneck. Higher-resolution MA crops or a dedicated MA detector are method-side options that need no new grading data.


## Loss functions

**Q165. What losses are used?**

CORAL ordinal loss (weight 1.0), differentiable quadratic-kappa loss (0.5), hierarchical binary losses (0.5), class-balanced focal loss (0.3, gamma 2, beta 0.999), boundary loss (0.2, gamma 1.5), lesion loss (0.3), domain-adversarial loss (0.1), an XAI mass loss (0.02 in stages 3–4) and an under-grading penalty (0.15 in stages 3–4). R9 adds knowledge distillation (0.3, T 2, stages 1–4).

**Q166. Why combine ordinal and kappa losses?**

CORAL keeps predictions ordered; the kappa loss directly optimises the agreement measure used in the primary metric.

**Q167. Why class-balanced focal loss?**

Grades 1, 3 and 4 are rare (2–7%); class-balanced weighting (effective number of samples, beta 0.999) and focusing (gamma 2) shift attention to rare and hard examples.

**Q168. What is the boundary loss?**

An extra focal-style term (gamma 1.5, weight 0.2) that puts more weight on examples close to a grade boundary, to sharpen the hardest decisions.

**Q169. What is the under-grading penalty?**

An extra cost for predicting a grade lower than the label (weight 0.15, stages 3–4), because under-grading is clinically worse than over-grading.

**Q170. What is the XAI mass loss?**

It encourages attribution mass to fall on lesion-map pixels (top-3 grounding), weight 0.02 in stages 3 and 4 only, so explanations align with lesions without dominating the grading loss.

**Q171. Why was contrastive loss switched off?**

In R7 the lesion and contrastive terms took about 60% of the loss and stayed flat, competing with grading. R8 v1 used 0.1 and R8 FINAL 0.0.

**Q172. How are loss weights chosen?**

Fixed by hand from earlier runs' validation behaviour; learned (uncertainty) weighting was available but off.

**Q173. Is label smoothing used?**

Yes, 0.1.

**Q174. How does distillation work?**

R8 FINAL's softened probabilities (temperature 2) on each training image are a second target via a KL term, weight 0.3, in stages 1–4.

**Q175. Why switch distillation off in stage 5?**

Stage 5 rebalances the heads towards rare grades; the teacher is biased towards grade 0, so distillation would fight the rebalancing.

**Q176. Did any loss dominate?**

In R8/R9 the ordinal and kappa terms carry most of the gradient; the lesion loss settled at a small value after prior initialisation. Per-term curves for stage 5 are on the dashboard (D2).

**Q177. Is the kappa loss stable with batch 16?**

It is noisy on a batch of 16, which is why it is weighted 0.5 alongside CORAL rather than used alone.

**Q178. Why not a regression loss on the grade?**

Regression assumes equal spacing between grades and tends to collapse to the mean; CORAL keeps an ordinal structure without assuming distances.

**Q179. How is the loss weighted per sample?**

By label-noise weight (0.5 for suspect labels), ungradable weight (0.3), and hardness through the sampler rather than the loss.

**Q180. Is the hierarchical loss consistent with the ordinal head?**

Both are thresholds on the same ordered scale (≥1, ≥2, ≥3, 4), so they reinforce each other.

**Q181. What is the domain loss weight schedule?**

The gradient-reversal strength ramps up during training (gamma 10), the usual DANN schedule, with loss weight 0.1.

**Q182. Did you try focal loss alone?**

Earlier recipes used class weighting more heavily (seed 1337, power −0.5); the R8 mix was chosen because it lifted rare-grade recall without collapsing grade 0.

**Q183. Does the under-grading penalty bias the model?**

Slightly towards higher grades; R9's mean bias on EyePACS test is −0.06 grade, so overall it remains close to unbiased.

**Q184. How is the training objective related to the selection metric?**

Selection uses the balanced score (0.6 QWK + 0.4 macro F1) on validation, averaged over a 3-epoch window, not the loss.


## Training schedule and optimisation

**Q185. What is the training schedule?**

48 epochs in five stages: stage 1 frozen backbone (5 epochs), stage 2 LoRA (12), stage 3 top third unfrozen (14), stage 4 full model (14; SWA in R9), stage 5 heads only (3).

**Q186. What optimiser and learning rates are used?**

AdamW, weight decay 0.02, 10% warm-up, cosine decay, gradient clip 1.0. Head lr 1e-4 (stages 1–2), 5e-5 (stage 3), 2e-5 (stage 4), 3e-5 (stage 5); LoRA 5e-5; backbone 2e-5 (R8 rerun 5e-5 in stage 4).

**Q187. What batch size?**

16 images (8 patients with both eyes in R9), no gradient accumulation.

**Q188. How many steps per epoch?**

8,000 images / 16 = 500 steps.

**Q189. How long is one epoch?**

19.4 minutes for R9 and 18.4 for R8 on one A100, including validation on 5,267 images.

**Q190. How is the class imbalance handled in sampling?**

Class-weighted sampling with power −0.25 (−0.5 in stage 5), plus hardness weighting (EMA 0.7, clipped at 4) and bonuses for boundary and low-confidence examples.

**Q191. What is hard-example mining here?**

Per-image hardness is tracked from recent losses and raises the image's sampling probability; boundary and low-confidence cases get extra bonuses (0.6 and 0.4).

**Q192. How is the model selected?**

By the balanced score on validation, using the best 3-epoch window; the weights of those three epochs are averaged into best.pt.

**Q193. Why average a 3-epoch window?**

Validation scores move about ±0.006 between neighbouring epochs; averaging both smooths selection noise and gives flatter weights.

**Q194. What is early stopping?**

Patience of 14 epochs per stage; it never triggered in R8 FINAL or R9.

**Q195. Why did R8's stage 4 need a rerun?**

Run 1 at backbone lr 1e-4 slid after its third stage-4 epoch and was archived; the rerun at 5e-5 with XAI weight 0.02 recovered but never beat the best stage-3 epoch.

**Q196. Why does R9 use SWA in stage 4?**

R8's full fine-tune in stage 4 never improved on stage 3. R9 restarts stage 4 from the best stage-3 window and averages weights along a gentle cosine schedule, which is less likely to drift.

**Q197. Why 640 px in R9 stage 4?**

Higher resolution for the global view once the backbone is fully trainable, to help small lesions; it needed a matching evaluation fix (the stage-4 checkpoint is evaluated at 640 px).

**Q198. Why is stage 5 heads only in R9?**

R8's stage 5 retrained the whole model with strong rebalancing and fell to 0.60 with grade-0 recall 0.58; freezing the backbone limits the damage.

**Q199. What is the stage-5 guard?**

Stage 5 is kept only if the balanced score beats its starting checkpoint and grade-0 recall stays at or above 0.85; R9's stage 5 passed (0.721, 0.714, 0.719 vs start 0.715; G0 0.933–0.940).

**Q200. What is the must-beat-R8 gate?**

After each epoch R9's validation score must exceed R8 FINAL's at the same epoch; otherwise the epoch is rolled back and retried with a new batch order and lr × 0.7 (at most 3 per epoch, 12 per run). It never triggered.

**Q201. Did the gate shape the result?**

No. All 48 epochs passed on the first attempt, so "48/48 above R8" is a monitoring fact, not evidence of a better model; test results are the evidence.

**Q202. How many GPU hours did each run take?**

R9 15.5, R8 FINAL 14.7, R8 v1 4.4 (stopped), R7 11.9, seed 2024 13.5, seed 1337 11.1, plus 11.6 for the archived R8 stage-4 run.

**Q203. Is mixed precision safe?**

bfloat16 autocast on the A100 has the float32 exponent range, so no loss scaling is needed and no divergence was seen.

**Q204. Is gradient checkpointing used?**

Yes, it trades compute for memory so the full ViT-L trains at batch 16 in stage 4.

**Q205. How are random seeds controlled?**

One seed (101) for R8 and R9 fixes data order, augmentation and initialisation; data loader workers are seeded from it.

**Q206. Is training deterministic?**

Not bit-exact: cuDNN and atomic GPU operations introduce small differences, so a rerun would vary slightly, which is another reason seeds 202 and 303 are needed.

**Q207. Can training resume after a crash?**

Yes, a checkpoint is saved every 25 steps; the run resumed after GPU interruptions without changing results beyond normal nondeterminism.

**Q208. How many data workers?**

20 worker processes for R8 and R9 (4 in the earlier study runs), on a 64-core machine.

**Q209. What does the training curve look like?**

R9 rises from 0.550 at epoch 1 to 0.640 at the end of stage 1 and 0.703 at the end of stage 2, reaches 0.715 in stage 3 and peaks at 0.721 in stage 5; R8 peaks at 0.682 in stage 3. Every epoch is on the dashboard (section D).

**Q210. Was any hyper-parameter search done?**

No grid search. Settings came from earlier runs and design decisions; two stage-level overrides (stage 4 lr and layer decay, stage 5 sampling power) were fixed before R9 started.

**Q211. Why 48 epochs?**

The schedule was inherited from the earlier study (5+12+14+14+3) so runs are comparable epoch by epoch; epochs were never shortened.

**Q212. Is the cosine schedule restarted per stage?**

Yes, each stage has its own warm-up and cosine decay.

**Q213. What would you change in the schedule next?**

Test the stages separately in the P13 ablations; candidates are dropping the full fine-tune entirely and making stage 4 SWA-only from stage 3.


## R9 additions

**Q214. What exactly does R9 add to R8?**

Five changes: R8 soft-label distillation (stages 1–4), paired-eye batches with cross-eye fusion, 23 lesion/quality features in the heads, SWA in stage 4 from the best stage-3 window at 640 px, and a guarded heads-only stage 5. Plus a must-beat-R8 gate, snapshot ensemble and held-out decoder around them.

**Q215. Which R9 change helped most?**

Unknown; all five were added together and no ablation has been run. The P13 ablations (remove one change per run) are the next step.

**Q216. Is distillation from R8 just copying R8?**

No. R9 beats its teacher on test by +0.041 balanced; the teacher's soft labels are one of several targets (weight 0.3) next to the true labels, and the student has extra inputs (fellow eye, lesion features) the teacher lacks.

**Q217. Why distil from a same-size model?**

Self-distillation (born-again networks) is known to regularise and pass on boundary information even when teacher and student share an architecture; a pilot stack of R8's outputs suggested about +0.04.

**Q218. How does paired-eye batching work?**

Each batch of 16 holds both eyes of 8 patients, so cross-eye fusion always has a fellow image; FDR26 lacks laterality, so there the model runs single-eye.

**Q219. Could fellow-eye fusion propagate one eye's error to the other?**

It can: if one eye is mis-graded the fusion pulls the other. Hiding the fellow 30% of the time and zero-initialising the block limit this; per-eye errors are reported, not per-patient.

**Q220. Does fellow-eye fusion leak labels?**

No. Only the fellow image (pixels) is used, never its label.

**Q221. Why add hand-made lesion features to a deep model?**

They carry explicit counts the network learns poorly from 512 px (MA count especially), and alone they separated grade 0 from 1 better than the image model.

**Q222. What does the snapshot ensemble contain?**

In practice ⅓ best.pt (stage-5 3-epoch average) + ⅔ the stage-4 SWA weights, because the "stage-4 best" checkpoint turned out to be the SWA weights themselves.

**Q223. How much does the ensemble add?**

+0.012 balanced over best.pt alone on EyePACS test (p = 0.012), mainly by restoring grade-3 recall from 0.33 to 0.52.

**Q224. Why did best.pt lose grade-3 recall on test?**

Stage 5 rebalanced the heads; on validation grade 3 rose, but on test best.pt's G3 fell to 0.33, a sign of variance in a grade with only 125 test images. The SWA member stabilises it.

**Q225. What did stage 5 change on validation?**

Balanced from 0.715 to 0.714–0.721, grade-3 recall 0.469 → 0.539–0.578, grade-4 0.529 → 0.577–0.596, grade 0 stayed 0.933–0.940, grade 1 unchanged at 0.23–0.26.

**Q226. Why did R9 not improve mild DR more?**

Even with 17% mild images per stage-5 epoch, G1 recall stayed at 0.23–0.26 on validation; the limit seems to be the visibility of microaneurysms at the input resolution and the segmenter's MA Dice of 0.29.

**Q227. Did R9 ever fall below R8 during training?**

No. Its smallest same-epoch lead over R8 is positive at every one of the 48 epochs.

**Q228. Why does R9 have no epoch 46?**

Stage 4 stopped after epoch 45 and stage 5 started from the best stage-3 checkpoint; the logged stage-5 epochs are 47, 48 and 49, so the history has 48 rows numbered 1–45 and 47–49.

**Q229. Did the 640 px stage 4 cause problems?**

Its checkpoint was first evaluated at 512 px by mistake (1:55 PM, 5 Dec); the evaluation script was fixed to use the training resolution and rerun from 3:27 PM IST.

**Q230. How long did R9's evaluation take?**

About 2 hours (3:27–5:27 PM IST on 5 Dec) for 6-view TTA on every cohort, decoding and XAI.

**Q231. Is R9 better than R8 everywhere?**

No. Clearly better on EyePACS test; level on Messidor-2, IDRiD and FDR26 balanced score (no significant difference); worse on Messidor-2 QWK (−0.022, not significant after Holm) and IDRiD-103 5-grade accuracy.

**Q232. Would an R8+R9 average be better?**

Held-out validation preferred it slightly (+0.005), but on EyePACS test it scored 0.714 vs the R9 ensemble's 0.725 (p = 0.001), so the R9 ensemble stays the reported model.

**Q233. Would stacking R8 and R9 with lesion features help?**

The best stacker reached 0.730 on EyePACS test (+0.005, p = 0.42) but lost on Messidor-2 and IDRiD, so it was not adopted.

**Q234. Is R9's gain worth the extra cost?**

Training cost rose about 5% (15.5 vs 14.7 GPU hours); inference cost doubles with the two-member ensemble. The in-domain gain is significant; external benefit is not shown.


## Uncertainty and calibration

**Q235. How is uncertainty estimated?**

From the predictive entropy of the calibrated probabilities and the spread of predictions over 6 TTA views (tta_std), plus the quality module's ungradable flag.

**Q236. Which images are referred to a human?**

Ungradable images, and images whose entropy or TTA spread exceeds thresholds set on validation for about 90% automatic coverage.

**Q237. How well does referral catch errors?**

On EyePACS test the R9 ensemble decides 84% automatically and misses 127 referable-DR images among them (of 297 missed in all), against 206 for R8 at the same coverage.

**Q238. How are probabilities calibrated?**

Per-class temperature and bias fitted on validation (5,267 images), then applied unchanged to test and external cohorts.

**Q239. How good is calibration?**

On EyePACS test the R9 ensemble has ECE 0.010, Brier 0.243 and NLL 0.485, against R8's 0.018 / 0.279 / 0.556 and the earlier seeds' 0.024–0.053 / 0.318–0.367 / 0.633–0.734.

**Q240. What is MCE and why is R8's high?**

Maximum calibration error is the worst single confidence bin; R8's 0.386 comes from a sparsely populated bin. R9's is 0.068.

**Q241. Does calibration hold on external cohorts?**

Not guaranteed: temperatures are fitted on EyePACS and Messidor-2 shows a systematic over-grading shift (+0.10), which is a calibration shift in grade, not only in confidence.

**Q242. Why not recalibrate on each external site?**

That would use the target labels; we report the transfer as it is and list site recalibration as a deployment step that needs local data.

**Q243. Is MC dropout used?**

The configuration supports 10 MC samples, but the reported referral uses calibrated entropy and TTA spread.

**Q244. What is the NPV screening mode?**

A threshold on the sight-threatening probability chosen on validation so that the cleared group has NPV ≥ 0.985; it clears about 95.7% of validation images.

**Q245. How is aleatoric versus epistemic uncertainty separated?**

It is not separated formally. TTA spread acts as a proxy for input (aleatoric) instability; ensemble disagreement between R9 members could serve as an epistemic proxy but is not yet used for referral.

**Q246. Does the uncertainty correlate with errors?**

Yes: referring 16% of images removes most of the referable-DR misses among confident decisions (127 of 297 remain among automatic ones), which shows uncertain images are enriched for errors.

**Q247. Is uncertainty reliable under domain shift?**

Partly. On Messidor-2 automatic coverage drops to 67% (from 84%), so the model does recognise more uncertainty there; on FDR26 it is 75% but the model still under-grades confidently, which is a known failure mode under label-scale shift.

**Q248. Are confidence intervals reported for calibration metrics?**

Not yet; point values are reported. Bootstrap intervals can be computed from the saved predictions.

**Q249. What is a reliability diagram for R9?**

Not drawn on the dashboard yet; ECE 0.010 implies the curve lies close to the diagonal on EyePACS test.

**Q250. Do ensemble members agree?**

Mostly; the ensemble's main effect is on grade 3, where best.pt and SWA disagree most.

**Q251. How is uncertainty communicated to a clinician?**

As a grade with a confidence, a referral flag and the lesion evidence map; the interface design is outside the study.

**Q252. Could temperature scaling hide over-confidence on rare grades?**

Per-class temperatures reduce that risk compared with one global temperature, but rare-grade calibration rests on about 100 validation images each.

**Q253. How are uncertain FDR26 images handled?**

Same rule as elsewhere; 25% are referred, but the main FDR26 error is systematic under-grading, which uncertainty does not fully flag.

**Q254. What is the coverage-risk trade-off?**

Lowering the referral threshold reduces missed referable DR but sends more images to graders; the dashboard reports the chosen point (84% coverage) and the missed counts.


## Decoding and thresholds

**Q255. How are probabilities turned into grades?**

The calibrated expected grade is blended with the fellow eye's, then four cut-offs map it to grades 0–4; cut-offs are fitted on validation to maximise the balanced score.

**Q256. Why not take the argmax?**

Argmax on imbalanced data under-predicts rare grades; validation-fitted cut-offs on the expected grade trade a little accuracy for much better rare-grade recall.

**Q257. Do the seeds in the parameter table use the same decoder?**

No. The three study seeds' full parameter set comes from their own evaluation (argmax on raw probabilities); R8 and R9 use the common calibrated decoder. The like-for-like comparison of all models is in section E (same decoder for every model).

**Q258. What happens if cut-offs are fitted for accuracy?**

R8's held-out accuracy rises from 0.785 to 0.830, but grade-1 recall falls to 0.005: accuracy rewards ignoring mild DR because 73% of images are grade 0.

**Q259. What happens if cut-offs are fitted for QWK?**

A boosting stacker tuned for QWK adds +0.006 held-out QWK and +0.019 on EyePACS test (p = 0.002), at the cost of grade-2 recall; balanced stays the primary target.

**Q260. Is the fellow-eye blend fitted?**

Yes, its weight is fitted on validation together with the cut-offs.

**Q261. What is the held-out decoder used for?**

To give R9 an honest validation bar: R8 re-decoded this way scored 0.682 on validation.

**Q262. Are cut-offs the same for every cohort?**

Yes; they are fitted once on EyePACS validation. This is the main reason IDRiD is over-graded and FDR26 under-graded.

**Q263. Is the decoder a source of optimism?**

On validation, yes, which is why test and external sets are scored once with fixed cut-offs and the held-out variant is used for the gate.

**Q264. How sensitive are results to the cut-offs?**

The E3 analysis shows ±0.01–0.02 balanced between reasonable decoders, much smaller than the R8 → R9 gain.

**Q265. Could per-site cut-offs fix IDRiD and FDR26?**

Probably, but they need labelled target data; we report this as a deployment option, not a result.

**Q266. Why report decoded predictions files?**

All 84 decoded prediction files are tracked in the repository, so every number can be recomputed on a CPU.


## Evaluation metrics

**Q267. Why is the balanced score 0.6·QWK + 0.4·F1?**

QWK rewards ordinal agreement but tolerates missing mild DR; macro F1 weights every grade equally. The mix was fixed before R8 so neither could be gamed alone.

**Q268. Why not report only QWK, like Kaggle?**

QWK is reported everywhere; it alone hides grade-level failures (a model can reach QWK 0.8 with mild-DR recall near zero).

**Q269. What is macro F1 on EyePACS test?**

R9 0.575, R8 0.536, earlier seeds about 0.51.

**Q270. What is accuracy on EyePACS test?**

R9 0.813, R8 0.788, earlier seeds 0.71–0.77.

**Q271. What is balanced accuracy (mean recall)?**

R9 0.575, R8 0.523, earlier seeds 0.51–0.53.

**Q272. What are the per-grade recalls for R9 on test?**

G0 0.94, G1 0.25, G2 0.51, G3 0.52, G4 0.65.

**Q273. What are R8's per-grade recalls on test?**

G0 0.92, G1 0.18, G2 0.50, G3 0.43, G4 0.58.

**Q274. What is the referable-DR AUC?**

EyePACS test: R9 0.949, R8 0.919. Messidor-2: 0.958 / 0.951. IDRiD 516: 0.979 / 0.974. FDR26: 0.878 / 0.873.

**Q275. What is the sight-threatening AUC?**

Grade 3–4 vs rest: EyePACS test R9 0.977, R8 0.968; Messidor-2 0.985 / 0.982.

**Q276. What is macro AUROC?**

Five-class one-vs-rest from raw TTA probabilities: R9 EyePACS 0.906, Messidor-2 0.902, IDRiD 516 0.868, IDRiD 103 0.826. R8: Messidor-2 0.880, IDRiD 103 0.838.

**Q277. What is grade MAE?**

Mean absolute grade error on EyePACS test: R9 0.230, R8 0.269, earlier seeds 0.32–0.39.

**Q278. What is within-one-grade accuracy?**

R9 0.959, R8 0.945, earlier seeds about 0.91.

**Q279. Why report specificity and NPV per class?**

For screening the negative predictive value matters: R9's macro NPV is 0.932 and macro specificity 0.921.

**Q280. What is the any-DR AUC?**

Messidor-2: R9 0.887, R8 0.858, against Gargeya's published 0.94; this shows the mild-DR weakness.

**Q281. What is sensitivity at 98.5% specificity?**

Messidor-2 referable DR: R9 0.702, R8 0.711, against Gulshan's 0.87. We do not claim parity at published operating points.

**Q282. How is QWK computed?**

Cohen's kappa with quadratic weights on the five-grade confusion matrix (scikit-learn implementation).

**Q283. Are metrics computed per eye or per patient?**

Per eye; patient-level views would need a rule to combine eyes and are not reported.

**Q284. Why report so many metrics?**

Different readers use different ones; we fix one primary metric and report the rest so no single number hides a failure.

**Q285. Is AUPRC reported?**

Macro AUPRC on EyePACS test: R9 0.607, R8 0.561, earlier seeds 0.49–0.51.

**Q286. What is the subgroup metric?**

Accuracy per camera domain: R9's worst domain reaches 0.797 and the largest gap between domains is 0.081 (R8 0.779 / 0.099; earlier seeds 0.70–0.76 / 0.086–0.151).


## Statistics

**Q287. How are confidence intervals computed?**

Patient-cluster bootstrap with 1,000 resamples and 95% percentile intervals, resampling patients so both eyes move together.

**Q288. How are two models compared?**

Paired: both scored on the same bootstrap resamples; the difference's interval and two-sided p-value are reported, Holm-corrected within each cohort.

**Q289. How are AUCs compared?**

DeLong's test for correlated ROC curves on the same images.

**Q290. Is R9's gain over R8 significant?**

On EyePACS test: +0.041 balanced [+0.028, +0.054], Holm p = 0.004; referable AUC +0.030, DeLong p < 10⁻¹⁴. External balanced differences are not significant.

**Q291. Why Holm correction within cohort and not across?**

Each cohort answers its own question (in-domain or a specific external site); correcting across all cohorts and metrics would be very conservative, so each cohort's family is corrected and reported separately.

**Q292. Was a power analysis done?**

No formal one. With 5,266 test images the balanced score's 95% interval is about ±0.02, enough to detect differences of 0.03 or more; external sets with 103–516 images have wider intervals.

**Q293. Is seed variance included in the intervals?**

No. The intervals cover test-sample variation only; training-seed variation needs more seeds.

**Q294. How large is seed-to-seed variation in earlier recipes?**

Test balanced 0.640–0.658 across the three earlier seeds (different recipes too), which is smaller than the R8 → R9 gain but not negligible.

**Q295. Are p-values for the earlier runs significant too?**

Yes: R8 FINAL beats R7, seed 2024 and seed 1337 on EyePACS test (+0.045, +0.026, +0.031), all significant after Holm correction.

**Q296. How is significance shown on the dashboard?**

Filled dots and asterisks mark Holm p < 0.05; hollow dots are not significant.

**Q297. Is the IDRiD 103 interval wide?**

Yes; R9's balanced is 0.675 [0.600–0.734], so differences on IDRiD 103 alone are rarely significant.

**Q298. How were multiple decoders handled statistically?**

The decoder was chosen on held-out validation before test; alternative decoders are reported as exploratory with their own paired p-values.

**Q299. Are effect sizes reported?**

Yes, as differences in balanced score, QWK and AUC with intervals, which are more informative than p-values alone.

**Q300. Is there a risk of p-hacking with many metrics?**

The primary metric and comparison were fixed in advance; secondary metrics are reported in full, including those where R9 loses.

**Q301. How many bootstrap resamples were used for the published comparisons?**

Published values have no intervals from us; our own values in those rows are point estimates on the same images, and their intervals are in E/E2.


## Results: in-domain (EyePACS)

**Q302. What is the headline in-domain result?**

R9 ensemble on EyePACS test: balanced 0.725 [0.704–0.746], QWK 0.826, macro F1 0.575, accuracy 0.813, referable AUC 0.949.

**Q303. How does R8 FINAL compare?**

Balanced 0.684 [0.662–0.706], QWK 0.783, F1 0.536, accuracy 0.788, referable AUC 0.919.

**Q304. How do the earlier recipes compare?**

With the same decoder: R7 0.640, seed 2024 0.658, seed 1337 0.653.

**Q305. Where did the R8 → R9 gain come from, by grade?**

Mild 0.18 → 0.25, severe 0.43 → 0.52, PDR 0.58 → 0.65, grade 0 0.92 → 0.94, moderate 0.50 → 0.51.

**Q306. Did validation predict test well?**

Yes: R9's best validation window 0.718 vs test 0.725; R8 0.680 vs 0.684.

**Q307. What are the most common errors?**

Mild DR called no DR, and moderate called mild or severe; over 95% of images are within one grade.

**Q308. How many referable cases are missed on EyePACS test?**

Grade alone: 297 referable images predicted non-referable by R9; with referral, 127 of them are among automatic decisions.

**Q309. Is R9 biased towards over- or under-grading on EyePACS?**

Slightly under: mean bias −0.06 grade.

**Q310. Is the in-domain result close to Kaggle-era results?**

R9's QWK 0.826 is near Zoom-in-Net's 0.849 and the Kaggle winner's 0.85, but on a different test split and as a single model, so it is context, not a head-to-head.

**Q311. How does the best validation epoch compare between runs?**

R9 0.721, R8 0.682, R7 about 0.63, seeds 2024 and 1337 about 0.63; R9 is above R8 at every epoch.

**Q312. What does accuracy look like at the R8 → R9 transition?**

0.788 → 0.813 on test, with grade-0 recall also rising, so the gain is not bought by over-calling disease.

**Q313. Is the result stable to TTA?**

TTA is part of the protocol for every model; it smooths predictions and its spread drives referral. A no-TTA ablation was not reported.

**Q314. Are there failure clusters by camera?**

Accuracy varies by camera domain by up to 0.081 for R9 (worst domain 0.797), smaller than earlier runs' gaps.

**Q315. How does R9 do on the validation decoder held-out half?**

The held-out decoder scoring was used as R9's bar; R8 scored 0.682 that way and R9's windows stayed above it.

**Q316. What remains the weakest in-domain point?**

Mild DR (G1 recall 0.25) and the 0/1 boundary.


## Results: external generalisation

**Q317. How does R9 do on Messidor-2?**

Balanced 0.727, QWK 0.799, referable AUC 0.958, macro AUROC 0.902; R8 0.733, 0.821, 0.951, 0.880. Balanced and AUC differences are not significant.

**Q318. Why does R9 over-grade Messidor-2?**

Its mean bias is +0.10 (R8 −0.03): grade-0 recall falls to 0.77 while G1 and G4 rise. The EyePACS-fitted cut-offs and lesion features shift on a different camera.

**Q319. Is over-grading on Messidor-2 bad?**

It trades specificity for sensitivity: more false referrals (G0 0.77) but fewer missed referable cases among automatic decisions (18 vs 47).

**Q320. How does R9 do on IDRiD?**

All 516: balanced 0.708 (R8 0.694), QWK 0.849 (R8 0.831; +0.018, p = 0.024), referable AUC 0.979. Official 103: balanced 0.675, QWK 0.818, accuracy 0.515.

**Q321. Why is IDRiD accuracy low when QWK is high?**

The model over-grades IDRiD by about 0.2 grade, so many images are one grade off; QWK forgives that, exact accuracy does not.

**Q322. How does R9 do on FDR26?**

Balanced 0.493 (R8 0.500), QWK 0.618, referable AUC 0.878; it under-grades by 0.87 of a grade and finds 2% of mild DR.

**Q323. Why is FDR26 so different?**

Every model from the earliest recipe to R9 fails the same way while still ranking images reasonably (AUC 0.87–0.88), which points to a different grading convention rather than unseen pathology.

**Q324. Does R9 generalise better than R8?**

No evidence of that: external balanced differences range from −0.007 to +0.013, none significant.

**Q325. Why does the in-domain gain not transfer?**

R9's additions lean on EyePACS (teacher, lesion-feature distributions, EyePACS-fitted decoder); they improve fit to EyePACS's label style more than camera-invariant features.

**Q326. How does external performance compare with earlier recipes?**

R8 and R9 beat the earlier recipes on Messidor-2 by +0.075 to +0.089 balanced, and halve IDRiD over-grading (bias +0.18 vs +0.31 to +0.45).

**Q327. Which external cohort is most trustworthy?**

Messidor-2: adjudicated labels, 1,744 images, and widely used in published work.

**Q328. Could external results be improved without target labels?**

Possibly by test-time adaptation of normalisation statistics or unsupervised domain alignment; not tried, and they must not use target labels.

**Q329. How many images per external cohort are referred?**

R9 automatic coverage: Messidor-2 67%, IDRiD 516 50%, IDRiD 103 39%, FDR26 75%.

**Q330. Is lower external coverage a problem?**

It is the expected behaviour under shift: the model refers more when inputs look unfamiliar, at the cost of more human grading.

**Q331. Is FDR26 a fair test?**

It is a fair test of transfer, but its labels likely use another convention; we report it as a weakness and recommend a label audit.


## Baselines and ablations

**Q332. Which baselines were trained?**

16 baselines (CNNs, transformers, a RETFound linear probe, RETFound full fine-tune and a uniform-LoRA control) plus component ablations, all under one short matched protocol (224 px, 6 epochs) on the same split.

**Q333. Why a short protocol for baselines?**

Training 20+ models at the full 48-epoch, 1024 px budget was not affordable; the short protocol ranks methods fairly against each other but is not comparable with full-budget R8/R9 numbers.

**Q334. What did the baselines score?**

On EyePACS test (baselines v2): best external baseline ConvNeXt-T 0.622, RETFound full fine-tune 0.569, RETFound linear probe 0.242; our complete pipeline 0.650 at the same budget.

**Q335. Why were the first baseline results replaced?**

The first run had collapsed models (ConvNeXt at QWK 0.000) because inputs were not normalised; this was fixed in scripts/07_compare_models.py on 3 Dec and all baselines were rerun (baselines v2).

**Q336. Why is the RETFound linear probe so low?**

A linear head on frozen generic features cannot learn the fine lesion cues and ordinal structure; it mostly predicts grade 0. It shows that adaptation, not the frozen backbone alone, carries the result.

**Q337. Why does plain RETFound fine-tuning underperform ConvNeXt-T at the short budget?**

Full fine-tuning of a 300 M-parameter ViT in 6 epochs at 224 px is under-trained and less sample-efficient than a small CNN; our adapter-based pipeline avoids that.

**Q338. What did the component ablations show?**

At the short budget: complete 0.650; without lesion-crop experts 0.681; without fusion 0.630; without the local branch 0.577.

**Q339. The model did better without the lesion-crop experts. Doesn't that undermine the design?**

At the short budget, yes: the crop experts did not pay off at 224 px and 6 epochs. Their value at full budget is unproven; a full-budget crop ablation is planned and we do not claim the crops help.

**Q340. Which component matters most?**

The local (high-resolution) branch: removing it costs 0.073 balanced at the short budget, the largest drop.

**Q341. Is fusion useful?**

Removing it costs 0.020 at the short budget, a modest but consistent drop.

**Q342. Were the R7-era ablations completed?**

No; they were dropped on 3 Dec to free the GPU for R8, and the collapsed baselines were rerun instead.

**Q343. Is there an ablation of each R9 change?**

Not yet. The planned P13 set removes one R9 change per run (distillation, paired eyes, lesion features, SWA, stage 5).

**Q344. Is there a uniform-LoRA control?**

Yes; it tests whether the gradient-guided rank allocation (GLA-LoRA) matters versus a fixed rank everywhere.

**Q345. Is there a no-pretraining baseline?**

The CNN and transformer baselines start from ImageNet weights; there is no from-scratch ViT-L, which would be very weak on 24,575 images.

**Q346. Are baselines evaluated with the same decoder and TTA?**

Baselines use the same split and metrics; the full R8/R9 decoder and 6-view TTA are only used for R8/R9 and the study seeds in section E.

**Q347. Why not compare against a published DR-specific model's code?**

Most strong published DR systems used private data or are not released; we compare against published numbers on the same public test sets instead and mark them as unverified.

**Q348. Are earlier recipes (R7, seeds 2024 and 1337) baselines?**

They are our own earlier recipes, reported separately; R8 beats all three on EyePACS test (+0.045, +0.026, +0.031, all significant).

**Q349. What would a fair full-budget baseline be?**

RETFound fine-tuned with the same 1024 px field, sampling, decoder and schedule but none of our modules; planned, not run.

**Q350. Were hyperparameters tuned more for our model than for baselines?**

Our model had more development iterations (R1–R9); baselines used standard settings. This favours our model and is listed as a limitation.

**Q351. How many parameters do baselines have versus ours?**

ConvNeXt-T has 27.8 M parameters; our full model about 320 M (mostly the frozen-or-adapted ViT-L backbone).


## Published comparisons

**Q352. How were published comparisons chosen?**

Studies that report a metric on a test set we also have (Messidor-2, IDRiD-103, EyePACS), marked ● same test set and metric, ◐ same metric on a different split, ○ context only.

**Q353. Are the published values verified?**

No. They come from abstracts or citing sources and must be checked against each full paper before being cited.

**Q354. Where does R9 beat published work?**

On same-set, same-metric rows: Voets 2019 Messidor-2 referable AUC (0.958 vs 0.853, +0.105) and RETFound fine-tuned on Messidor-2 macro AUROC (0.902 vs 0.884, +0.018); level with RETFound on IDRiD-103 (0.826 vs 0.822).

**Q355. Where does R9 match published work on a different split?**

EyePACS referable AUC 0.949 vs Voets 0.951 and Quellec 0.954; external QWK 0.80–0.85 vs DR|GRADUATE's 0.71–0.84 range.

**Q356. Where is R9 behind?**

On six of nine ● rows: Rakhlin (0.967), Gulshan (0.990; sensitivity 0.87 at 98.5% specificity vs our 0.70), Abràmoff/IDx-DR (0.980), Gargeya any-DR (0.94 vs 0.887) and the IDRiD winner's accuracy (0.748 vs 0.515).

**Q357. Why are Gulshan and Abràmoff ahead?**

They trained on large private datasets with multiple graders per image and, for IDx-DR, a lesion-based commercial system; we train on public single-grader EyePACS only.

**Q358. Is beating RETFound fair when RETFound was fine-tuned on the target?**

It is a harder setting for us: RETFound's published numbers were fine-tuned on Messidor-2 or IDRiD, while ours never saw either. Different splits and evaluation details may still differ.

**Q359. Is the IDRiD winner comparison fair?**

No, it favours the winner, who trained on IDRiD; our QWK on the same 103 images is 0.818.

**Q360. Do you claim parity at published operating points?**

No. At Gulshan's 98.5% specificity our sensitivity is 0.70, far below 0.87.

**Q361. Why is any-DR AUC low on Messidor-2?**

Any-DR depends on separating grade 0 from mild DR, our weakest boundary (G1 recall 0.25).

**Q362. How do you compare with the Kaggle winner?**

QWK 0.826 vs about 0.85 on the Kaggle private leaderboard, but on a different test split and without ensembling many models; context, not head-to-head.

**Q363. Is Krause's kappa comparable?**

Only as context: Krause used adjudicated labels; our QWK is against single-grader EyePACS labels.

**Q364. Why compare with studies that used private data at all?**

Reviewers expect them; we show them and state why they remain ahead rather than leave them out.

**Q365. How do you compare with Ting 2017?**

Ting reports referable AUC 0.889–0.983 across external sites; ours is 0.878–0.979 across Messidor-2, IDRiD and FDR26, a similar range on different cohorts.

**Q366. How do you compare with Li Z 2018?**

Li reports vision-threatening AUC 0.955; our sight-threatening AUC on Messidor-2 is 0.985, but definitions differ, so it is context.

**Q367. How do you compare with Ruamviboonsuk 2019?**

Their severe-or-worse AUC is 0.991; ours is 0.977 on EyePACS and 0.985 on Messidor-2, lower.

**Q368. Do the published comparisons use the same preprocessing?**

No; each study used its own. We compare final reported numbers only.

**Q369. Were R9 values computed the same way as R8's for the table?**

Yes: macro AUROC from raw 6-view TTA probabilities, everything else from decoded predictions.

**Q370. Which Messidor-2 labels did you use?**

The publicly available adjudicated grades for 1,744 gradable images; studies using other label sets may not be exactly comparable.

**Q371. What is the honest summary of the comparison?**

Among public-data, no-target-training systems R9 is at or near the top; systems with private multi-grader data or target training stay ahead.

**Q372. Is there a risk of cherry-picking published studies?**

We include every widely cited study with a matching test set that we found, including those that beat us; six of nine ● rows show us behind.

**Q373. How should a reader read the "R9 − published" column?**

As a rough gap; without per-study confidence intervals and identical splits, small differences (under ~0.01) are ties.

**Q374. Do you compare calibration with published work?**

Few DR papers report calibration, so no.

**Q375. Do you compare explainability with published work?**

Not numerically; most published DR XAI is qualitative. We score our maps against expert lesion masks instead.

**Q376. Will you add newer foundation models (e.g. VisionFM, RETFound-DINOv2)?**

That is planned as related work; their published numbers use other protocols, so direct comparison would again be context.


## Explainability

**Q377. What explanations does the model give?**

A lesion evidence map (from the lesion segmenter and the crop experts), gradient × input, token CAM from the ViT, and the grade with its confidence.

**Q378. How are explanations evaluated?**

On 306 images with expert lesion masks (DDR test and IDRiD segmentation sets): pointing game, AUPR and Dice at top-k pixels, plus a model-randomisation sanity check.

**Q379. What are the pointing scores?**

Lesion evidence 0.706 (R9) / 0.729 (R8), gradient × input 0.497 / 0.484, token CAM 0.275, random 0.105.

**Q380. What are the AUPR and Dice scores?**

Lesion evidence AUPR 0.323 / 0.308 and Dice@k 0.377 / 0.365 (R9 / R8); gradient × input 0.095 and 0.154; token CAM 0.090 and 0.109.

**Q381. What does the pointing game measure?**

Whether the most salient point in the map falls inside an expert-marked lesion.

**Q382. Why is the lesion evidence map better than gradient methods?**

It is built from a segmenter trained on lesion masks, so it localises lesions by design; gradient maps reflect whatever pixels change the output.

**Q383. Isn't the lesion map then just the segmenter, not the classifier?**

Largely, yes; it shows what lesion evidence the grader receives, not proof the grader relied on it. We call it plausible, not faithful.

**Q384. What is the randomisation sanity check?**

Re-compute maps with randomised model weights and measure rank correlation with the trained maps; high correlation means the map does not depend on learned weights.

**Q385. What did the sanity check show?**

Rank correlation 0.60 for lesion evidence, 0.86 for gradient × input and 0.44 for token CAM: all keep much of their structure after randomisation, so faithfulness is not shown.

**Q386. Why does gradient × input survive randomisation so well?**

It is dominated by the input image itself (bright lesions and vessels), a known weakness reported by Adebayo et al.

**Q387. Why was XAI mass loss added in stages 3–4?**

A small loss (weight 0.02) encourages the grader's attention to place mass on lesion regions, to align explanation with evidence without dominating the grading loss.

**Q388. Did the XAI loss hurt accuracy?**

Not measurably; R8's stage-4 rerun with λ_XAI 0.02 recovered from the first run's problems and R9 used the same setting.

**Q389. Did R9 explanations get worse than R8's?**

Pointing fell slightly (0.706 vs 0.729) while AUPR and Dice rose slightly; differences are small and not tested for significance.

**Q390. Do explanations work on external images?**

The expert-mask evaluation includes IDRiD (a different camera) as well as DDR; per-cohort split is in the XAI report.

**Q391. Which lesions are explained best?**

Haemorrhages and hard exudates; microaneurysms are tiny and the segmenter's MA Dice is 0.29, so MA evidence is weakest.

**Q392. Can a clinician trust the map?**

Only as a pointer to look at; it is not validated as the reason for the grade and was not tested in a reader study.

**Q393. Are deletion/insertion tests done?**

Not yet for R9; they are planned to test faithfulness.

**Q394. Do explanations cover neovascularisation and macular oedema?**

No; the NV and ME experts have no training masks, so they are empty, and DME is not graded.

**Q395. How are explanations shown on the dashboard?**

As metric tables; example overlays are in the XAI output folders and reports.

**Q396. Could explanations reveal shortcut learning?**

Gradient maps on rims or camera artefacts would suggest it; field extraction removes most of the black border, and no systematic artefact focus was seen in reviewed examples, but this was not quantified.

**Q397. Why use a ViT-specific method (token CAM)?**

To test whether the backbone's own token relevance localises lesions; it does poorly (0.275), which is why lesion evidence is the primary explanation.

**Q398. Is the randomisation check done for every layer?**

A full model randomisation is reported; cascading layer-by-layer randomisation is not.

**Q399. Why are only 306 images used for XAI?**

They are all the public images with pixel-level expert masks that were not used to train the segmenter.

**Q400. Is XAI evaluated for the three study seeds?**

Yes, lesion XAI was evaluated for the earlier seeds with their own protocol (in the parameter table); R8/R9 use the 306-image protocol, so the numbers are not mixed.

**Q401. Does explainability make the model safer?**

Not by itself; it helps a grader review a decision, but safety comes from referral rules and validation.


## Robustness to image noise and corruption

**Q402. Was robustness to blur, noise and compression tested?**

Corruption robustness was measured for the three earlier study seeds (in the parameter table); it has not been run for R8 or R9.

**Q403. Was robust augmentation used in R8 FINAL and R9?**

No. The logs show robust augmentation (colour, gamma, JPEG, noise, blur) was off in every stage of R8 FINAL and R9; it was only used in R8 v1. Standard geometric and light colour augmentation remained.

**Q404. Why was robust augmentation turned off?**

R8 v1, which used it from stage 2 with RMLN-LC preprocessing, reached 0.599 at epoch 14 against 0.654 for R8 FINAL; R8 FINAL dropped both.

**Q405. How does TTA relate to robustness?**

Six-view TTA averages over flips and small transforms, which stabilises predictions; its spread flags unstable images for referral.

**Q406. How does the model handle poor-quality images?**

The quality module flags ungradable images, which are referred; quality spread in accuracy is 0.009 for R9 vs 0.027 for R8.

**Q407. Is the model robust to different cameras?**

Partly: domain-adversarial training (2 camera domains) and native field extraction help, and worst-domain accuracy is 0.797, but external cohorts show grade-scale shifts.

**Q408. What about JPEG compression differences?**

The cache uses JPEG quality 95 for all cohorts; external source images differ in compression, and this is not separately tested.

**Q409. Could adversarial perturbations fool the model?**

Probably, like most deep models; adversarial robustness was not studied and is outside scope.

**Q410. What would you add to test robustness properly?**

Run the existing corruption benchmark on R8/R9 and report per-corruption balanced score drops.

**Q411. Does image size matter at inference?**

Yes; R9's stage-4 weights must be evaluated at 640 px, as the 512 px mistake on 5 Dec showed.


## Clinical relevance, deployment and safety

**Q412. Is the model ready for clinical use?**

No. Mild-DR recall is 0.25, DME is not graded, there is no prospective study and no regulatory work.

**Q413. What clinical task is it closest to?**

Referable-DR screening with human review of uncertain images: referable AUC 0.949 on EyePACS and 0.958 on Messidor-2.

**Q414. What is the safest operating mode?**

The referral mode: automatic decisions on about 84% of EyePACS images with 127 referable cases missed among them; everything uncertain goes to a grader.

**Q415. How many referable cases would be missed in screening?**

On EyePACS test, 127 of the referable cases fall among R9's automatic non-referable decisions (R8: 206). That is still too many for unsupervised use.

**Q416. How does the model compare to screening guidelines?**

Guidelines often expect ≥80% sensitivity and high specificity for referable DR; our high-specificity sensitivity on Messidor-2 (0.70 at 98.5% specificity) falls short, while at a looser threshold sensitivity is higher.

**Q417. What about DME?**

Not graded; there are no DME labels in EyePACS. This is a major clinical gap.

**Q418. How fast is inference?**

Latency and throughput were measured for the earlier seeds; R9 is a two-member ensemble with 6-view TTA, so it costs roughly 12 forward passes per image on a GPU.

**Q419. Could it run on edge devices?**

Not as is; 320 M parameters per member and 2.56 GB for the ensemble need a GPU. Distilling to a small student is future work.

**Q420. How would it be deployed at a new site?**

With local recalibration of cut-offs on a small labelled sample, monitoring of the referral rate and grade distribution, and human review of referred images.

**Q421. What failure should a site watch for?**

Systematic grade shifts, like FDR26's −0.87 under-grading or Messidor-2's +0.10 over-grading; a sudden change in referral rate is a warning sign.

**Q422. Does the model handle non-DR disease?**

No; other pathologies (AMD, glaucoma, occlusions) are not labelled and may be mis-graded.

**Q423. Is the quality gate clinically validated?**

No; it is trained on proxy quality labels and validated by quality-stratified accuracy, not against clinicians' gradability calls.

**Q424. Who is responsible for a wrong automatic decision?**

In any deployment a clinical service must own the decision; the system is decision support, not autonomous diagnosis.

**Q425. Does the model use patient data beyond the image?**

Only the fellow-eye image; no age, diabetes duration or HbA1c, which could improve risk prediction but are not in the public data.

**Q426. Could the fellow-eye input fail in clinic?**

If only one eye is captured the model runs single-eye (trained with 30% fellow dropout), so it degrades gracefully.

**Q427. How are false positives handled?**

They lead to unnecessary referrals; on Messidor-2 R9's grade-0 recall of 0.77 means more false referrals than R8 (0.89).

**Q428. Is there a human-AI comparison?**

No reader study was done; we do not claim performance relative to ophthalmologists.

**Q429. How does the system communicate uncertainty?**

A referral flag with confidence and lesion evidence; the user-interface study is outside scope.

**Q430. What regulatory pathway would apply?**

Software as a medical device (e.g. CE/MDR class IIa or FDA 510(k)/De Novo); none has been started.

**Q431. What is the minimum change before a pilot?**

Better mild-DR recall or a screening-only use case, DME handling, site recalibration and a prospective silent-mode trial.

**Q432. How often would the model need updating?**

When monitored performance drifts at a site; we do not propose continuous learning.

**Q433. What is the cost-benefit?**

Not modelled; with 84% automation the grader workload could drop substantially, but missed cases have clinical cost that needs a health-economic study.

**Q434. Could the model be used for prognosis?**

No; there is no longitudinal data, which is why "temporal prognosis" should be dropped from the project title.

**Q435. Is grade 4 (PDR) detection reliable enough?**

Recall 0.65 on EyePACS test; PDR is urgent, so any deployment must refer all uncertain or severe predictions, and sight-threatening AUC is 0.977.

**Q436. Does the model help graders or replace them?**

Help: it is designed to triage confident normal images and refer the rest.


## Reproducibility and compute

**Q437. Can the results be reproduced?**

Code, configurations, seeds, frozen splits, weights (Git LFS, ~3.7 GB) and all 84 decoded prediction files are in the repository; every table can be recomputed on a CPU from the predictions.

**Q438. Which hardware was used?**

One A100-SXM4-80GB with 2 × EPYC 7543 CPUs; PyTorch 2.11, CUDA 13.0, Python 3.10.

**Q439. How long does training take?**

R9: 15.5 GPU hours of training plus about 2.5 hours of evaluation; R8: 14.7 hours; about 71 GPU hours over all runs, plus 11.6 hours for the archived R8 stage-4 run.

**Q440. How long does the lesion segmenter take?**

About 8 epochs of pre-training at lr 3e-4, a small share of the total.

**Q441. How much storage is needed?**

About 157 GB in data/ including old caches; the R8/R9 caches alone are about 15 GB (EyePACS 13 GB plus external cohorts), and checkpoints 3.7 GB.

**Q442. Is the training deterministic?**

Seeds are fixed, but GPU kernels are not fully deterministic, so reruns can differ slightly.

**Q443. How many seeds were run?**

R8 and R9 use seed 101 only; earlier recipes used seeds 1337 (old), 2024 (new) and 7 (R7). R9 seeds 202/303 are planned.

**Q444. Are the earlier recipes reproducible?**

Their configurations and logs are kept; seed 1337 will not be retrained, as agreed.

**Q445. Where are the reports?**

outputs/r9/report/R9_report.pdf, outputs/r8/report/R8_report.pdf, outputs/epoch_ledger.pdf, outputs/objectives_fulfillment_report.pdf, outputs/session_report.pdf and docs/DR_Pipeline_Documentation.pdf.

**Q446. Is the data redistributed?**

No; all datasets are public but must be downloaded from their sources under their licences.

**Q447. What failures happened during the runs?**

R8 stage 3 was rerun once; the first R8 stage-4 run was archived and rerun with lr 5e-5 and λ_XAI 0.02; R9 lost Python packages after a GPU restart on 5 Dec and was resumed; the 640 px evaluation bug was fixed.

**Q448. Are logs kept?**

Yes; every run's logs, config.json, param_summary.json and per-epoch histories are kept and copied to results_collected/.

**Q449. Can someone without an A100 reproduce it?**

Inference and all metric recomputation run on smaller GPUs or CPU; full training needs about 80 GB of GPU memory at 640–1024 px or smaller batches with gradient accumulation.

**Q450. Is there an entry point script?**

r8/run_r8.py and r9/run_r9.py, with scripts/ for evaluation and report generators.

**Q451. How is the split frozen?**

Patient-level split files are saved and checked by the a7 integrity test (35,108 files, 0 failed, no patient in two splits).

**Q452. What software versions matter most?**

PyTorch, timm and OpenCV versions affect preprocessing and model loading; requirements.txt pins them.

**Q453. What is the carbon cost?**

Not measured; about 71 A100 GPU hours in total, a moderate footprint.

**Q454. Was code reviewed?**

Not externally; integrity tests and repeated re-evaluation from saved predictions were the main checks.

**Q455. Is the dashboard reproducible?**

It is built from exported CSVs generated by r9/scripts/r9_04_dashboard_export.py and earlier export scripts.

**Q456. Will code be released?**

That is the plan at publication, with weights where licences allow (RETFound weights have their own licence).


## Limitations and future work

**Q457. What is the biggest limitation?**

Mild DR: grade-1 recall is 0.25, so early disease is often missed.

**Q458. Second biggest?**

Single training seed for R8 and R9; training-seed variance is unmeasured.

**Q459. Third?**

No ablation of R9's five changes, so the source of the gain is unknown.

**Q460. Why does the in-domain gain not carry over externally?**

R9's additions are EyePACS-specific (teacher, lesion-feature distributions, decoder), and external cohorts have different grading styles.

**Q461. What about label noise?**

EyePACS has one grader per image, which caps achievable agreement; Messidor-2's adjudicated labels serve as the external anchor.

**Q462. What about the gate?**

The must-beat-R8 gate is score-only and never rejected an epoch, so "48/48 epochs above R8" is monitoring, not evidence.

**Q463. What about validation reuse?**

Validation drove the gate, model selection, calibration and decoding, so validation scores are optimistic; test (0.725) is not below validation (0.718), so there is no sign of overfitting.

**Q464. What is the plan for mild DR without new data?**

Method-side only: higher-resolution MA-specific crops, better MA segmentation (Dice 0.29 now), boundary-focused losses for 0/1, and decoder trade-offs.

**Q465. What is the plan for external generalisation?**

Ablate the EyePACS-specific parts, try label-free test-time adaptation, and audit FDR26 labels.

**Q466. Will DME be added?**

Not with current data; it would need DME labels, which the user has chosen not to add.

**Q467. What experiments are needed before submission?**

R9 seeds 202/303 and a 3-seed ensemble; P13 ablations and a full-budget crop ablation; verify published values; R9 faithfulness tests; FDR26 label audit.

**Q468. Is the model too large?**

For deployment, yes; knowledge distillation to a compact student is a future step.

**Q469. Is the 0.6/0.4 balanced score arbitrary?**

The weights are a design choice fixed before R8; all component metrics are reported so readers can use their own.

**Q470. Is the comparison with earlier recipes confounded?**

Yes: recipes differ in many settings at once, so we report each recipe separately and do not attribute gains to single changes.

**Q471. Why is the project title a limitation?**

It mentions temporal prognosis, which the study does not do; the title should drop it.

**Q472. Are there limitations in the external cohorts?**

IDRiD-103 is small (wide intervals), FDR26 lacks laterality and may use another convention, and Messidor-2 grades may differ from EyePACS's.

**Q473. Are patient demographics available?**

No; EyePACS and Messidor-2 public releases lack age, sex and ethnicity, so fairness by demographic group cannot be tested.

**Q474. What negative results do you report?**

Robust augmentation and RMLN-LC preprocessing (R8 v1) hurt; lesion-crop experts did not help at short budget; R8+R9 stacking did not hold on test; accuracy-tuned decoding kills mild DR; R9 does not improve external results.

**Q475. What would you do with unlimited compute?**

More seeds, full-budget ablations and baselines, and a corruption benchmark for R8/R9.

**Q476. What is the main lesson?**

Careful staging, lesion priors and self-distillation lift in-domain grading significantly, but cross-site transfer is limited by label conventions more than by the model.


## Ethics, fairness and privacy

**Q477. Was ethics approval needed?**

The study uses only public, de-identified datasets released for research; no new patient data were collected, so no new approval was sought. Check your institution's rules before publication.

**Q478. Are dataset licences respected?**

Each dataset is used under its research licence and is not redistributed; RETFound weights are used under their licence.

**Q479. Is the model fair across groups?**

Only camera-domain and quality subgroups can be tested: worst-domain accuracy 0.797, max gap 0.081 for R9. Demographic fairness cannot be assessed with the available labels.

**Q480. Could the model perform worse for some ethnic groups?**

Possibly; fundus pigmentation varies, and EyePACS is US-based. External cohorts from France (Messidor-2), India (IDRiD) and FDR26 give partial evidence of transfer, with grade shifts.

**Q481. What about privacy?**

Images are de-identified; the model sees only pixels. Fundus images can carry biometric information, so deployment must keep them protected.

**Q482. Could the model encode identity?**

Fundus images can reveal age and sex, and a deep model may encode them; we do not use or test this.

**Q483. What is the risk of automation bias?**

Graders may over-trust confident outputs; the referral design and lesion evidence are meant to keep humans engaged, but this was not studied.

**Q484. Who benefits from the work?**

Screening programmes with few graders, if a validated version can safely triage normal images.

**Q485. Could the work harm patients?**

If deployed without local validation, missed mild or referable DR could delay treatment; we state it is not ready for clinical use.

**Q486. Is the data imbalance an ethical issue?**

It leads to weaker detection of rare grades; we report per-grade recall to make that visible rather than hide it in accuracy.

**Q487. Are failures reported transparently?**

Yes: negative results, losses to published work and the robust-augmentation correction are all stated.

**Q488. Was any test data used for training or tuning?**

No; test and external cohorts are scored once, with all choices made on validation.

**Q489. Is there a conflict of interest?**

None known; state it in the paper according to the venue's rules.

**Q490. How is environmental cost justified?**

About 71 A100 GPU hours is modest for a foundation-model study; reusing a pretrained backbone avoids training from scratch.

**Q491. Could the dashboard expose sensitive data?**

It shows aggregate metrics only, no images or patient identifiers.

