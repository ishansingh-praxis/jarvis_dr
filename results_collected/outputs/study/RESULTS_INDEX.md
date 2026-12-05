# Run 'study' - COMPLETE

> **Later runs (5 Dec 2026):** this index covers the study seeds 1337 / 2024 / 7 only. R8 (seed 101) is in `outputs/r8/` (`report/R8_report.pdf`, `final_comparison_seed101/`), R9 in `outputs/r9/` (`report/R9_report.pdf`, `final_comparison/`). The best model is the R9 ensemble: EyePACS test balanced 0.725 vs R8 0.684 and R7 0.640. See the README and `docs/R9_methodology_and_results.md`.

written 2026-12-03 08:05:33

## Which file is THE result

- **Primary:** `final_ensemble/final_evaluation.md` (seed-averaged probabilities; decoders, cut-points and screening thresholds all fitted on the ensemble's own validation scores). With a single seed use `final/final_evaluation.md`.
- `seed<N>/evaluation.json` is the per-seed 38-parameter report on the test split (as-saved decoder, TTA).
- `seed<N>/screening.json` is a separate screening analysis WITHOUT test-time augmentation; it is not the headline.
- `parameters/parameters_master.csv` lists every parameter with its source and status (computed / derived / unavailable).

## Steps

| step | status | seconds | note |
|---|---|---|---|
| selftest | done | 15.5 |  |
| download_eyepacs | done | 1.5 |  |
| final_stats | done | 37.5 |  |
| paper_tables | done | 0.7 |  |
| parameters | done | 3.8 |  |
| report | done | 4.5 |  |
| download_retfound | done | 0.0 |  |
| download_lesions | done | 1.7 |  |
| download_fdr26 | done | 145.5 |  |
| preprocess | done | 2389.6 |  |
| preprocess_external | done | 374.3 |  |
| lesion_pretrain | done | 687.1 |  |
| train_seed1337 | done | 15618.7 |  |
| eval_val_seed1337 | done | 386.7 |  |
| eval_test_seed1337 | done | 890.1 |  |
| eval_external_seed1337 | done | 251.8 |  |
| train_predictions | done | 3340.7 |  |
| label_noise | done | 1.4 |  |
| train_seed2024 | done | 46689.0 |  |
| eval_val_seed2024 | done | 393.5 |  |
| eval_test_seed2024 | done | 924.4 |  |
| eval_external_seed2024 | done | 249.5 |  |
| train_seed7 | done | 36994.4 |  |
| eval_val_seed7 | done | 459.6 |  |
| eval_test_seed7 | done | 915.6 |  |
| eval_external_seed7 | done | 248.7 |  |
| screening | done | 4721.2 |  |
| xai_expert_masks | done | 909.0 |  |
| comparison | done | 140.1 |  |
| ensemble_val | done | 2.3 |  |
| ensemble_test | done | 2.1 |  |
| ensemble_external | done | 2.2 |  |
| final_ensemble | done | 37.4 |  |
| fellow_eye_decoder | done | 204.5 |  |
| matched_stats | done | 82.6 |  |

## Key outputs

- `report/run_report.pdf` (125 KB)
- `parameters/parameters_master.csv` (30 KB)
- `final/final_evaluation.md` (2 KB)
- `final_ensemble/final_evaluation.md` (2 KB)
- `final_matched/final_evaluation.md` (3 KB)
- `steps.csv` (3 KB)
- `run_meta.json` (2 KB)
- `logs/run_all.log` (27 KB)
- `logs/resources.csv` (152 KB)
- `noise_weights.csv` (856 KB)
- `seed7/`: best.pt, calibrator.pt, checkpoint.pt, config.json, dataset_summary.json, error_analysis.log, evaluation.csv, evaluation.json, evaluation_confusion_matrix.csv, evaluation_external.json, evaluation_idrid.json, evaluation_messidor2.json, evaluation_train.json, evaluation_val.json, fellow_eye_decoder.j
- `seed2024/`: best.pt, calibrator.pt, checkpoint.pt, config.json, dataset_summary.json, diagnostics.md, error_analysis.log, evaluation.csv, evaluation.json, evaluation_confusion_matrix.csv, evaluation_external.json, evaluation_idrid.json, evaluation_messidor2.json, evaluation_val.json, fellow_eye_decoder.json, gl
- `seed1337/`: best.pt, calibrator.pt, checkpoint.pt, config.json, dataset_summary.json, diagnostics.md, error_analysis.log, evaluation.csv, evaluation.json, evaluation_confusion_matrix.csv, evaluation_external.json, evaluation_idrid.json, evaluation_messidor2.json, evaluation_train.json, evaluation_val.json, fell
