#!/usr/bin/env bash
# Post-training chain approved 2026-12-01:
#   1. after seed 2024 is fully evaluated: 7-item comparison 1337 vs 2024, then design A on seed 2024
#   2. after seed 7 is fully evaluated:    design A on seed 7
#   3. then the 7-item comparison 1337 vs 2024 vs 7 (model decoder, and with the design A head)
# Read-only with respect to training: it only reads checkpoints / predictions and writes new files.
set -u
cd /home/retfound-laft-xai-dr
ST=outputs/study
LOG=$ST/tools/final_chain.log
say() { echo "[$(date -u +%T) UTC] $*" | tee -a "$LOG"; }
status() { python3 -c "import json;d=json.load(open('$ST/run_state.json'))['steps'];print(d.get('$1',{}).get('status',''))"; }
ready() {  # seed fully evaluated: val + test done, external done/optional-failed/skipped
  [ "$(status eval_val_seed$1)" = done ] && [ "$(status eval_test_seed$1)" = done ] &&
  case "$(status eval_external_seed$1)" in done|failed_optional|skipped) true;; *) false;; esac
}
design_a() {
  local s=$1 D=$ST/seed$1 O=$ST/seed$1/fellow_head
  mkdir -p "$O"
  say "design A seed $s: extracting embeddings"
  python scripts/36_extract_embeddings.py --ckpt "$D/best.pt" --out "$D/embeddings" >> "$O/run.log" 2>&1 \
    && say "design A seed $s: training head" \
    && python scripts/37_fellow_eye_head.py --emb "$D/embeddings" --out "$O" >> "$O/run.log" 2>&1 \
    && say "design A seed $s: balanced decoder on the head" \
    && python scripts/33_fellow_eye_decoder.py --val "$O/predictions_val_fellowhead.npz" \
         --test "$O/predictions_test_fellowhead.npz" --out "$O/decoder_on_fellowhead.json" >> "$O/run.log" 2>&1 \
    && say "design A seed $s: done -> $O" || say "design A seed $s: FAILED (see $O/run.log)"
}

say "waiting for seed 2024 to be fully evaluated"
until ready 2024; do sleep 60; done
say "seed 2024 evaluated"
python scripts/35_seed_comparison.py --seeds $ST/seed1337 $ST/seed2024 --out $ST/seed_comparison_1337_2024 \
  > $ST/seed_comparison_1337_2024.log 2>&1 && say "comparison 1337 vs 2024 written" || say "comparison 1337 vs 2024 FAILED"
python scripts/38_error_analysis.py --seed-dir $ST/seed2024 --out $ST/seed2024/error_analysis > $ST/seed2024/error_analysis.log 2>&1 \
  && say "error analysis seed 2024 written" || say "error analysis seed 2024 FAILED"
design_a 2024

say "waiting for seed 7 to be fully evaluated"
until ready 7; do sleep 120; done
say "seed 7 evaluated"
python scripts/38_error_analysis.py --seed-dir $ST/seed7 --out $ST/seed7/error_analysis > $ST/seed7/error_analysis.log 2>&1 \
  && say "error analysis seed 7 written" || say "error analysis seed 7 FAILED"
design_a 7

python scripts/35_seed_comparison.py --seeds $ST/seed1337 $ST/seed2024 $ST/seed7 --out $ST/seed_comparison \
  > $ST/seed_comparison.log 2>&1 && say "comparison 1337 vs 2024 vs 7 (model decoder) written" || say "comparison FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337/fellow_head $ST/seed2024/fellow_head $ST/seed7/fellow_head \
  --out $ST/seed_comparison_fellowhead > $ST/seed_comparison_fellowhead.log 2>&1 \
  && say "comparison 1337 vs 2024 vs 7 (design A head) written" || say "comparison (design A) FAILED"

# 3-model ensemble of the design A heads (approved 2026-12-01): average probabilities, fit the
# balanced decoder on the ENSEMBLE's validation file, then compare it against each single seed.
E=$ST/ensemble_fellowhead
mkdir -p "$E"
for split in val test; do
  python scripts/31_ensemble.py --inputs $ST/seed1337/fellow_head/predictions_${split}_fellowhead.npz \
    $ST/seed2024/fellow_head/predictions_${split}_fellowhead.npz $ST/seed7/fellow_head/predictions_${split}_fellowhead.npz \
    --out "$E/predictions_${split}_fellowhead.npz" >> "$E/run.log" 2>&1 || say "ensemble ($split) FAILED"
done
python scripts/33_fellow_eye_decoder.py --val "$E/predictions_val_fellowhead.npz" --test "$E/predictions_test_fellowhead.npz" \
  --out "$E/decoder_on_fellowhead.json" >> "$E/run.log" 2>&1 \
  && say "design A ensemble: balanced decoder fitted" || say "design A ensemble decoder FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337/fellow_head $ST/seed2024/fellow_head $ST/seed7/fellow_head "$E" \
  --out $ST/seed_comparison_fellowhead_ensemble > $ST/seed_comparison_fellowhead_ensemble.log 2>&1 \
  && say "comparison incl. design A ensemble written" || say "comparison incl. design A ensemble FAILED"
say "chain finished"
