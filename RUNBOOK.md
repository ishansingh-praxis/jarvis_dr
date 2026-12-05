# Runbook: one command on a cloud GPU

> Updated 4 Dec 2026. Two pipelines live in this repo: the **study** (`run_all.py`, seeds 1337 / 2024 / 7,
> outputs in `outputs/study/`) and **R8**, the new methodology (`r8/run_r8.py`, seeds 101 / 202 / 303,
> outputs in `outputs/r8/`). Both have been run on real data on a CUDA GPU. The 30 Nov version of this file is
> in `outputs/archive_2026-11-30/docs/`. R8 is described in [R8](#r8-the-new-methodology) at the end.

```bash
export KAGGLE_API_TOKEN=...                  # EyePACS + DDR: new-style Kaggle token (Kaggle -> Settings -> API)
# or the legacy pair:  export KAGGLE_USERNAME=...  KAGGLE_KEY=...   (or a ~/.kaggle/access_token / kaggle.json file)
export HF_TOKEN=...                          # RETFound weights (request access once on HuggingFace)
bash cloud_start.sh --smoke                  # ~30 min, synthetic data, CPU: proves every step works
bash cloud_start.sh                          # the real study
tail -f outputs/study/logs/run_all.log
```

`cloud_start.sh` creates a venv, installs `requirements.txt`, and starts `run_all.py` detached.
On any interruption or reboot, **run the same command again**: finished steps are skipped and
training resumes from its checkpoint. Run on the machine directly with `python run_all.py [options]`.

## What `run_all.py` does, in order

| step | what | critical |
|---|---|---|
| preflight | Python/packages (auto-installs), GPU, disk, credentials, network; writes `run_meta.json`; **stops before any long step** if something is missing | yes |
| selftest | all architecture blocks on synthetic tensors | yes |
| download_eyepacs / _retfound / _lesions / _fdr26 | EyePACS 1024 px mirror, RETFound CFP weights, DDR lesion masks, FDR26 external cohort (checksummed) | eyepacs, retfound |
| preprocess / preprocess_external | A1 quality gate, A2 field extraction, lesion priors, crop centres; **minority-first** subsample (every patient with any DR kept), frozen patient split | preprocess |
| lesion_pretrain | A3 lesion experts on real DDR masks | no |
| train_seed<N> (x3 seeds) | 5 stages: frozen -> LoRA -> partial unfreeze -> full -> **decoupled head** (class-balanced, from best checkpoint, kept only if the selection score improves). 512 px global view + 8 crops at 288 px | yes |
| eval_val / eval_test / eval_external | predictions (TTA), full 38-parameter evaluation, XAI, robustness, external cohort | test |
| screening | thresholds fitted on validation, applied to test | no |
| xai_expert_masks | attribution vs **held-out** expert masks (never used in lesion pretraining) | no |
| train_predictions / label_noise | flags probable label errors -> `noise_weights.csv` (+ review queue) | no |
| comparison / matched_stats | 16 baselines + 16 ablations (incl. plain RETFound) under one budget, paired + Holm | no |
| final_stats | patient-level bootstrap CIs, validation-fitted decoders (QWK cut-points, logit adjustment, eye-pair fusion), screening with exact NPV CIs, seed mean +/- SD | no |
| paper_tables / parameters / report | per-stage tables, **parameters_master.csv**, **run_report.pdf** | no |

Critical steps stop the run (with the fix printed); optional ones are recorded as failed and the run
continues. The reports are produced **even after a failure**, from whatever finished.

## Everything is logged (under `outputs/<run>/`)

| file | content |
|---|---|
| `RESULTS_INDEX.md` | step table + where every output is |
| `report/run_report.pdf`, `report/tables/*.csv` | summary, data/imbalance, training curves, per-stage, test CIs, screening, external, matched comparison, full parameter log |
| `parameters/parameters_master.csv` / `.json` | every requested parameter and more: section, value, **source**, status (`computed` / `derived` / `unavailable` + reason) |
| `final/final_evaluation.{md,json}`, `final_matched/` | statistics from saved predictions |
| `seed<N>/` | `history.csv`, `config.json`, `param_summary.json`, `dataset_summary.json`, `gla_lora.json`, `evaluation*.json`, `predictions_*.npz`, `best.pt` |
| `logs/<step>.log`, `logs/run_all.log`, `steps.csv`, `logs/resources.csv` | per-step logs, master log, step timings/status, CPU/RAM/GPU/disk every 60 s |
| `run_meta.json` | arguments, versions, GPU, git commit, seeds, batch/accum/AMP |

## Options

`--seeds 1337` (one seed), `--limit N` (cache size; 1024 px is ~3.2 MB/image, default 15,000 = ~47 GB),
`--bs/--accum` (default chosen from GPU memory), `--skip-comparison`, `--skip-fdr26`, `--skip-lesion`,
`--only a,b`, `--skip a,b`, `--force a,b|all`, `--preflight-only`, `--allow-cpu`, `--data-dir`.

## What is real and what is not

* **Status 4 Dec 2026:** the study has run end to end on real EyePACS / DDR / FDR26 / Messidor-2 / IDRiD on a
  CUDA GPU (ViT-Large at 512 px). The notes below were written before that run and are kept for context.
* **Fixed after the real run:** the matched baselines in `comparison` / `final_matched` collapsed (constant lr
  3e-4 for full fine-tuning, inputs not normalised); `scripts/07_compare_models.py` was fixed on 3 Dec and the
  18 baselines re-run with `outputs/study/tools/rerun_baselines_v2.sh` into `comparison_v2` / `final_matched_v2`.
* **Verified here (CPU, synthetic data):** the architecture self-test (25/25), the rebuilt `dr.data` package,
  preprocessing, lesion pretraining, the statistics and the reports. Run `--smoke` on the cloud machine first:
  it exercises every step in the order the real run uses.
* **Not verifiable here, so expect first-contact fixes:** behaviour on the real EyePACS/DDR/FDR26 files and
  a CUDA run of ViT-Large at 512 px. The lesion-annotation loader matches images to masks by folder/file name
  tokens (tested on fake IDRiD- and DDR-style trees, not on the real downloads): check the
  `lesion_pretrain` log's "annotated images ... masks_per_channel" line.
* **Replaced `dr.data`:** `src/dr/data/` was missing from the repository and has been rebuilt from how the
  scripts use it (manifest/split code from an older copy, new cached dataset and lesion loaders). If you have the
  original, diff it against this one before trusting results.
* **Not implemented:** feature-level two-eye fusion (prediction-level fusion is); A7 temporal / A8 clinical /
  A11 domain adaptation remain unevaluable on these datasets; the inactive loss terms are *flagged* in the loss
  audit (`parameters_master.csv`, section `loss_audit`) but not fixed - the `abl_*` runs show whether they matter.
* FDR26 is near-balanced and curated: its NPV / cleared-rate are deliberately not reported; patient ids there are
  inferred from file names.
* The old `outputs/retfound_plus_laft_xai` results predate all of this (32/45 epochs, 6,000-image subset, 224 px).

<a name="r8-the-new-methodology"></a>
## R8, the new methodology

```bash
python r8/run_r8.py --main --confirm-main --seeds 101 --until p11_baselines_v2   # seed 101 + fixed baselines
python r8/run_r8.py --main --confirm-main --seeds 101,202,303 [--p13]            # all seeds, ensemble, comparison, ablations
tail -f outputs/r8/logs/run_r8.log         # orchestrator; per-step logs in outputs/r8/logs/<step>.log
tail -f outputs/r8/logs/epoch_watch.log    # one line per epoch: score, QWK, F1, ref AUC, per-grade recall, vs R7
```

Per seed, in order: `p7_train_seed<N>` (48 epochs: 5 / 12 / 14 / 14 / 3, 8,000 images per epoch) →
`p9_eval_{val,test,messidor2,idrid,fdr26}_seed<N>` (6-view TTA) → `p8_decode_seed<N>` (validation-fitted
decoding) → `p10_xai_seed<N>` (XAI vs expert masks). After seed 101: `p11_baselines_v2`. After all seeds:
`p12_ensemble`, `p12_decode_ensemble`, `p14_*` (old seeds decoded identically, final comparison); with `--p13`,
the four ablation runs and `p13_final_comparison`.

| what | where |
|---|---|
| recipe (read by every seed) | `outputs/r8/sens/final_settings.json` |
| step status / timings | `outputs/r8/steps.csv` |
| per-seed run | `outputs/r8/seed<N>/` (`history.csv`, `best.pt`, `predictions_*_tta*.npz`, `decode/`, `xai/`) |
| final comparison (seed 101 only) | `outputs/r8/final_comparison_seed101/final_comparison.{md,json}` |
| R8 report | `outputs/r8/report/R8_report.pdf` (+ `.txt`, `tables/*.csv`), built by `r8/scripts/r8_18_report.py` |
| archived attempts | `outputs/r8/seed101_v1_rmlnlc_aug/` (v1, stopped), `outputs/r8/seed101_s4run1_lr1e-4_archive/` (stage-4 run 1), `outputs/r8/seed101_s3end_snapshot/` |

**Resuming:** re-run the same `run_r8.py` command. Finished steps are skipped (each step checks its output),
training resumes from its mid-epoch checkpoint. Chain scripts used on the GPU machine are in
`outputs/r8/logs/*.sh` (currently `seed101_report_chain.sh`: waits for seed-101 training, runs the command
above with `--until p11_baselines_v2`, then the final comparison, the R8 report and the repo-level reports).

**Gotchas:** `03_train --stage-epochs` is zipped with the stage list, so a short list silently drops later
stages; the ensemble / final-comparison steps are skipped if their output exists, so a single-seed comparison
is written to `final_comparison_seed101/` to keep `ensemble/` and `final_comparison/` free for the 3-seed run.

**Repo-level reports** (refresh any time): `python generate_epoch_ledger_pdf.py`,
`python generate_objectives_report.py`, `python generate_session_report.py` → `outputs/*.pdf`.

## R9, R8 plus five changes (finished 5 Dec 2026)

```bash
python r9/run_r9.py --list            # steps and their status (outputs/r9/steps.csv)
python r9/run_r9.py --no-wait         # teacher → smoke → 48-epoch gated training → 6-view TTA (3 snapshots × 5 cohorts)
                                      # → decode → snapshot ensemble → XAI → R9 vs R8 comparison → report
python r9/scripts/r9_03_stack.py --model R9=outputs/r9/ensemble --model R8=outputs/r8/seed101 --out outputs/r9/stack
tail -f outputs/r9/logs/run_r9.nohup.log outputs/r9/logs/p1_train.log
```

| what | where |
|---|---|
| R9 settings (five changes, gate) | `outputs/r9/run/r9_settings.json`, `config.json` |
| training history, gate decisions | `outputs/r9/run/history.csv` (rejected attempts would be in `rejected_epochs.csv`; none) |
| snapshot predictions / decoding | `outputs/r9/run/snap_best/`, `outputs/r9/ensemble/` (`predictions_*_tta*.npz`, `decode/decoded_*.npz`) |
| R9 vs R8 comparison | `outputs/r9/final_comparison/final_comparison.{md,json}` |
| R9 + R8 decision points / stacking | `outputs/r9/stack/stack_results.json` |
| report | `outputs/r9/report/R9_report.pdf` (+ `.txt`, `tables/*.csv`) |
| weights | `weights/` (Git LFS) |
| reviewer brief | `docs/R9_methodology_and_results.md` |

**Gotchas (R9):** after a container restart the pip packages are gone — reinstall `requirements.txt` and use
`.venv/bin/python` for report scripts. The stage-4 snapshot is trained at 640 px; evaluating it with the 512 px
default fails (fixed in `r9/scripts/04_evaluate.py`, 5 Dec).
