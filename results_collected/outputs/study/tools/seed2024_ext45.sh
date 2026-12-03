#!/usr/bin/env bash
# Seed 2024: run the two remaining planned stage-4 epochs (global 44, 45) - requested 2026-12-01.
# Seed 2024 early-stopped after epoch 43 (8 epochs without gain, patience 8). The epoch-43
# checkpoint.pt is resumed IN PLACE (outputs/study/seed2024, same logs) with --patience 10 so
# exactly epochs 44 and 45 run; the stage plan (5,12,14,14,0) is unchanged, so the run ends
# after S4 epoch 14. Everything else is the original 03:46 UTC command, byte for byte.
#
# Order (seed 7 keeps the GPU to itself):
#   1. wait until run_all (seed 7 train + eval) AND final_chain.sh (design A seed 7, 3-seed
#      comparisons, ensemble) have exited and no other process is computing on the GPU
#   2. back up the epoch-35 artefacts to seed2024/pre_ext45/ (the results already reported)
#   3. resume training -> logs/train_seed2024.log and run_all.nohup.seed2024.log (appended)
#   4. if the selected epoch changed: re-run val/test/external evaluation (original commands),
#      error analysis, design A, and every comparison that includes seed 2024
#      if it did not change: nothing downstream is stale; only history gains two rows
set -u
cd /home/retfound-laft-xai-dr
ST=outputs/study
D=$ST/seed2024
PY=/root/miniconda3/envs/py3.10/bin/python
LOG=$ST/tools/seed2024_ext45.log
TL=$ST/logs/train_seed2024.log
NOH=run_all.nohup.seed2024.log
say() { echo "[$(date -u +%T) UTC] $*" | tee -a "$LOG"; }
status() { python3 -c "import json;d=json.load(open('$ST/run_state.json'))['steps'];print(d.get('$1',{}).get('status',''))"; }
alive() { pgrep -f "$1" > /dev/null; }
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')" ]; }
best_epoch() { python3 -c "import json;h=json.load(open('$D/history.json'));print(max(h,key=lambda e:e['selection_score'])['epoch'])"; }
# run a step, appending to its own log with the same "===== <time>  <cmd>" header run_all uses
step() { local lf=$1; shift; echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  $*" >> "$lf"; "$@" >> "$lf" 2>&1; }

say "waiting for seed 7 (run_all) and final_chain.sh to finish"
seen_ra_exit=""
while alive '^python run_all\.py' || alive 'tools/final_chain\.sh'; do
  # if run_all is gone but final_chain is stuck waiting on a seed 7 that never got evaluated,
  # stop after 30 min instead of waiting forever (seed 7 must be complete before this runs)
  if ! alive '^python run_all\.py' && alive 'tools/final_chain\.sh' && [ "$(status eval_test_seed7)" != done ]; then
    [ -z "$seen_ra_exit" ] && seen_ra_exit=$(date +%s)
    if [ $(( $(date +%s) - seen_ra_exit )) -gt 1800 ]; then
      say "run_all exited but seed 7 is not evaluated (eval_test_seed7=$(status eval_test_seed7)) - NOT resuming seed 2024"
      exit 1
    fi
  fi
  sleep 60
done
say "run_all and final_chain.sh have exited; waiting for the GPU to be idle"
until ! gpu_busy; do sleep 60; done
[ "$(status eval_test_seed7)" = done ] || { say "seed 7 not evaluated - NOT resuming seed 2024"; exit 1; }
say "GPU idle, seed 7 complete"

OLD_BEST=$(best_epoch)
B=$D/pre_ext45
mkdir -p "$B"
cp -p "$D"/{best.pt,calibrator.pt,hardness.npy,config.json,history.csv,history.json,param_summary.json,gla_lora.csv,gla_lora.json} "$B"/ 2>/dev/null
cp -p "$D"/evaluation* "$D"/predictions_* "$B"/ 2>/dev/null
cp -rp "$D"/error_analysis "$D"/fellow_head "$B"/ 2>/dev/null
say "backed up epoch-$OLD_BEST artefacts to $B"

CMD=("$PY" /home/retfound-laft-xai-dr/scripts/03_train.py --cache /home/retfound-laft-xai-dr/data/cache
  --out /home/retfound-laft-xai-dr/outputs/study --tag seed2024 --seed 2024 --batch-size 16 --grad-accum 1
  --global-size 512 --crop-input 288 --n-crops 8 --device auto --workers 4
  --retfound-ckpt /home/retfound-laft-xai-dr/data/checkpoints/RETFound_MAE/pytorch_model.bin
  --stage-epochs 5,12,14,14,0 --samples-per-epoch 6000 --max-val 5000 --amp
  --lesion-encoder /home/retfound-laft-xai-dr/outputs/study/lesion_pretrain/lesion_encoder.pt
  --crop-size 320 --grad-checkpoint --sampling-power -0.25 --class-weight-power 0
  --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights.csv
  --patience 10)
say "resuming seed 2024 from the epoch-43 checkpoint (epochs 44-45)"
echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  ${CMD[*]}" >> "$TL"
echo "[$(date -u +%T)] == train_seed2024 (resume for epochs 44-45, patience 10)" >> "$NOH"
"${CMD[@]}" 2>&1 | tee -a "$TL" | sed -u 's/^/[train_seed2024] /' >> "$NOH"
rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { say "training FAILED (rc $rc) - see $TL"; exit 1; }
NEW_BEST=$(best_epoch)
say "training done: epochs now $(python3 -c "import json;print(len(json.load(open('$D/history.json'))))"), selected epoch $OLD_BEST -> $NEW_BEST"

if [ "$NEW_BEST" = "$OLD_BEST" ]; then
  say "selected checkpoint unchanged (epoch $OLD_BEST): evaluations, comparisons and design A stay valid"
  say "done"; exit 0
fi

say "selected checkpoint changed - re-running everything downstream of seed 2024's best.pt"
E=$PY; S=/home/retfound-laft-xai-dr/scripts; C=/home/retfound-laft-xai-dr/data; O=/home/retfound-laft-xai-dr/outputs/study/seed2024
step $ST/logs/eval_val_seed2024.log $E $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split val --predictions-only --tta --out $O/evaluation_val.json --device auto \
  && say "eval val done" || say "eval val FAILED"
step $ST/logs/eval_test_seed2024.log $E $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split test --tta --xai-samples 120 --corruption-samples 400 --mc-samples 8 --out $O/evaluation.json --device auto \
  && say "eval test done" || say "eval test FAILED"
step $ST/logs/eval_external_seed2024.log $E $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache_external --split test --predictions-only --tta --pred-tag external --out $O/evaluation_external.json --device auto \
  && say "eval external done" || say "eval external FAILED"
python scripts/38_error_analysis.py --seed-dir $D --out $D/error_analysis > $D/error_analysis.log 2>&1 \
  && say "error analysis written" || say "error analysis FAILED"
F=$D/fellow_head
python scripts/36_extract_embeddings.py --ckpt "$D/best.pt" --out "$D/embeddings" >> "$F/run.log" 2>&1 \
  && python scripts/37_fellow_eye_head.py --emb "$D/embeddings" --out "$F" >> "$F/run.log" 2>&1 \
  && python scripts/33_fellow_eye_decoder.py --val "$F/predictions_val_fellowhead.npz" --test "$F/predictions_test_fellowhead.npz" \
       --out "$F/decoder_on_fellowhead.json" >> "$F/run.log" 2>&1 \
  && say "design A seed 2024 redone" || say "design A seed 2024 FAILED"

for c in seed_comparison_1337_2024 seed_comparison seed_comparison_fellowhead seed_comparison_fellowhead_ensemble ensemble_fellowhead; do
  [ -d $ST/$c ] && cp -rp $ST/$c $ST/${c}_pre_ext45
done
python scripts/35_seed_comparison.py --seeds $ST/seed1337 $ST/seed2024 --out $ST/seed_comparison_1337_2024 \
  > $ST/seed_comparison_1337_2024.log 2>&1 && say "comparison 1337 vs 2024 rewritten" || say "comparison 1337 vs 2024 FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337 $ST/seed2024 $ST/seed7 --out $ST/seed_comparison \
  > $ST/seed_comparison.log 2>&1 && say "comparison 1337 vs 2024 vs 7 rewritten" || say "comparison 3 seeds FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337/fellow_head $ST/seed2024/fellow_head $ST/seed7/fellow_head \
  --out $ST/seed_comparison_fellowhead > $ST/seed_comparison_fellowhead.log 2>&1 \
  && say "comparison (design A heads) rewritten" || say "comparison (design A heads) FAILED"
EN=$ST/ensemble_fellowhead; mkdir -p $EN
for split in val test; do
  python scripts/31_ensemble.py --inputs $ST/seed1337/fellow_head/predictions_${split}_fellowhead.npz \
    $ST/seed2024/fellow_head/predictions_${split}_fellowhead.npz $ST/seed7/fellow_head/predictions_${split}_fellowhead.npz \
    --out "$EN/predictions_${split}_fellowhead.npz" >> "$EN/run.log" 2>&1 || say "ensemble ($split) FAILED"
done
python scripts/33_fellow_eye_decoder.py --val "$EN/predictions_val_fellowhead.npz" --test "$EN/predictions_test_fellowhead.npz" \
  --out "$EN/decoder_on_fellowhead.json" >> "$EN/run.log" 2>&1 || say "ensemble decoder FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337/fellow_head $ST/seed2024/fellow_head $ST/seed7/fellow_head "$EN" \
  --out $ST/seed_comparison_fellowhead_ensemble > $ST/seed_comparison_fellowhead_ensemble.log 2>&1 \
  && say "comparison incl. ensemble rewritten" || say "comparison incl. ensemble FAILED"
say "done"
