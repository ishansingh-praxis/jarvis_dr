#!/usr/bin/env bash
# Seed 7: run the remaining planned stage-4 epochs 9-14 (global 40-45) - approved 2026-12-02.
# Seed 7 early-stopped after S4 epoch 8 (global 39; 8 epochs without gain, patience 8; best epoch 30).
# checkpoint.pt (S4 e8) is resumed IN PLACE with --patience 14 so S4 epochs 9-14 all run; the stage
# plan (5,12,14,14,0) is unchanged. Everything else is the original 17:10:29 UTC command, byte for byte.
#
# Order:
#   1. stop run_all (screening on the epoch-30 best.pt), final_chain.sh (design A seed 7 on epoch 30)
#      and the seed 2024 ext45 waiter (relaunched at the end, so 2024 still runs after seed 7)
#   2. back up the epoch-30 artefacts to seed7/pre_ext914/
#   3. resume training -> logs/train_seed7.log and run_all.nohup.log (appended)
#   4. if the selected epoch changed: re-run val/test/external evaluation (original commands) + error analysis
#   5. relaunch run_all (same args; finished steps are skipped, screening onward runs on the final best.pt)
#      and, alongside it, the rest of final_chain: design A seed 7, 3-seed comparisons, design A ensemble
#   6. relaunch seed2024_ext45.sh (it waits for run_all to exit and the GPU to be idle)
set -u
cd /home/retfound-laft-xai-dr
ST=outputs/study
D=$ST/seed7
PY=/root/miniconda3/envs/py3.10/bin/python
LOG=$ST/tools/seed7_ext914.log
TL=$ST/logs/train_seed7.log
NOH=run_all.nohup.log
say() { echo "[$(date -u +%T) UTC] $*" | tee -a "$LOG"; }
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')" ]; }
best_epoch() { python3 -c "import json;h=json.load(open('$D/history.json'));print(max(h,key=lambda e:e['selection_score'])['epoch'])"; }
step() { local lf=$1; shift; echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  $*" >> "$lf"; "$@" >> "$lf" 2>&1; }
killtree() { local p; for p in $(pgrep -P "$1"); do killtree "$p"; done; kill "$1" 2>/dev/null; }

# ---- 1. stop what is running on the epoch-30 checkpoint -----------------------------------------
for pat in 'tools/seed2024_ext45\.sh' 'tools/final_chain\.sh' '^python run_all\.py'; do
  for p in $(pgrep -f "$pat"); do killtree "$p"; say "stopped $pat (pid $p)"; done
done
for p in $(pgrep -f 'scripts/(09_screening|36_extract_embeddings|37_fellow_eye_head|33_fellow_eye_decoder|35_seed_comparison|31_ensemble)\.py'); do
  killtree "$p"; say "stopped leftover pid $p"
done
echo "[$(date -u +%T)] == run_all stopped by seed7_ext914.sh (seed 7 resumes for S4 epochs 9-14)" >> "$NOH"
say "waiting for the GPU to be idle"
until ! gpu_busy; do sleep 20; done

# ---- 2. back up --------------------------------------------------------------------------------
OLD_BEST=$(best_epoch)
B=$D/pre_ext914
mkdir -p "$B"
cp -p "$D"/{best.pt,calibrator.pt,hardness.npy,config.json,history.csv,history.json,param_summary.json,gla_lora.csv,gla_lora.json} "$B"/ 2>/dev/null
cp -p "$D"/evaluation* "$D"/predictions_* "$B"/ 2>/dev/null
cp -rp "$D"/error_analysis "$B"/ 2>/dev/null
cp -p "$ST/run_state.json" "$B"/ 2>/dev/null
# partial epoch-30 design A output (killed mid-extraction) is stale either way
[ -d "$D/embeddings" ] && mv "$D/embeddings" "$B/embeddings_partial"
[ -d "$D/fellow_head" ] && mv "$D/fellow_head" "$B/fellow_head_partial"
say "backed up epoch-$OLD_BEST artefacts to $B"

# ---- 3. resume training ------------------------------------------------------------------------
CMD=("$PY" /home/retfound-laft-xai-dr/scripts/03_train.py --cache /home/retfound-laft-xai-dr/data/cache
  --out /home/retfound-laft-xai-dr/outputs/study --tag seed7 --seed 7 --batch-size 16 --grad-accum 1
  --global-size 512 --crop-input 288 --n-crops 8 --device auto --workers 4
  --retfound-ckpt /home/retfound-laft-xai-dr/data/checkpoints/RETFound_MAE/pytorch_model.bin
  --stage-epochs 5,12,14,14,0 --samples-per-epoch 6000 --max-val 5000 --amp
  --lesion-encoder /home/retfound-laft-xai-dr/outputs/study/lesion_pretrain/lesion_encoder.pt
  --crop-size 320 --grad-checkpoint --sampling-power -0.25 --class-weight-power 0
  --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights_g1soft.csv
  --drop-path 0.2 --layer-decay 0.65 --backbone-lr 2e-5 --xai-loss mass
  --patience 14)
say "resuming seed 7 from the S4 epoch-8 checkpoint (S4 epochs 9-14)"
echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  ${CMD[*]}" >> "$TL"
echo "[$(date -u +%T)] == train_seed7 (resume for S4 epochs 9-14, patience 14)" >> "$NOH"
"${CMD[@]}" 2>&1 | tee -a "$TL" | sed -u 's/^/[train_seed7] /' >> "$NOH"
rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { say "training FAILED (rc $rc) - see $TL; nothing else relaunched"; exit 1; }
NEW_BEST=$(best_epoch)
say "training done: epochs now $(python3 -c "import json;print(len(json.load(open('$D/history.json'))))"), selected epoch $OLD_BEST -> $NEW_BEST"

# ---- 4. re-evaluate if the selected checkpoint changed --------------------------------------------
if [ "$NEW_BEST" != "$OLD_BEST" ]; then
  say "selected checkpoint changed - re-running seed 7 evaluation"
  E=$PY; S=/home/retfound-laft-xai-dr/scripts; C=/home/retfound-laft-xai-dr/data; O=/home/retfound-laft-xai-dr/outputs/study/seed7
  step $ST/logs/eval_val_seed7.log $E $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split val --predictions-only --tta --out $O/evaluation_val.json --device auto \
    && say "eval val done" || say "eval val FAILED"
  step $ST/logs/eval_test_seed7.log $E $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split test --tta --xai-samples 120 --corruption-samples 400 --mc-samples 8 --out $O/evaluation.json --device auto \
    && say "eval test done" || say "eval test FAILED"
  step $ST/logs/eval_external_seed7.log $E $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache_external --split test --predictions-only --tta --pred-tag external --out $O/evaluation_external.json --device auto \
    && say "eval external done" || say "eval external FAILED"
  python scripts/38_error_analysis.py --seed-dir $D --out $D/error_analysis > $D/error_analysis.log 2>&1 \
    && say "error analysis seed 7 rewritten" || say "error analysis seed 7 FAILED"
else
  say "selected checkpoint unchanged (epoch $OLD_BEST): seed 7 evaluations stay valid"
fi

# ---- 5. relaunch run_all (remaining steps) + the rest of final_chain ------------------------------
echo "[$(date -u +%T)] == relaunching run_all after seed 7 S4 epochs 9-14" >> "$NOH"
nohup python run_all.py --seeds 7,2024,1337 --limit 35108 --grad-checkpoint --stage-epochs 5,12,14,14,0 \
  --train-extra "--sampling-power -0.25 --class-weight-power 0 --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights_g1soft.csv --drop-path 0.2 --layer-decay 0.65 --backbone-lr 2e-5 --xai-loss mass" \
  >> "$NOH" 2>&1 &
say "run_all relaunched (pid $!)"

O=$D/fellow_head; mkdir -p "$O"
say "design A seed 7: extracting embeddings"
python scripts/36_extract_embeddings.py --ckpt "$D/best.pt" --out "$D/embeddings" >> "$O/run.log" 2>&1 \
  && python scripts/37_fellow_eye_head.py --emb "$D/embeddings" --out "$O" >> "$O/run.log" 2>&1 \
  && python scripts/33_fellow_eye_decoder.py --val "$O/predictions_val_fellowhead.npz" \
       --test "$O/predictions_test_fellowhead.npz" --out "$O/decoder_on_fellowhead.json" >> "$O/run.log" 2>&1 \
  && say "design A seed 7: done -> $O" || say "design A seed 7: FAILED (see $O/run.log)"

python scripts/35_seed_comparison.py --seeds $ST/seed1337 $ST/seed2024 $ST/seed7 --out $ST/seed_comparison \
  > $ST/seed_comparison.log 2>&1 && say "comparison 1337 vs 2024 vs 7 (model decoder) written" || say "comparison FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337/fellow_head $ST/seed2024/fellow_head $ST/seed7/fellow_head \
  --out $ST/seed_comparison_fellowhead > $ST/seed_comparison_fellowhead.log 2>&1 \
  && say "comparison (design A heads) written" || say "comparison (design A) FAILED"
EN=$ST/ensemble_fellowhead; mkdir -p "$EN"
for split in val test; do
  python scripts/31_ensemble.py --inputs $ST/seed1337/fellow_head/predictions_${split}_fellowhead.npz \
    $ST/seed2024/fellow_head/predictions_${split}_fellowhead.npz $ST/seed7/fellow_head/predictions_${split}_fellowhead.npz \
    --out "$EN/predictions_${split}_fellowhead.npz" >> "$EN/run.log" 2>&1 || say "ensemble ($split) FAILED"
done
python scripts/33_fellow_eye_decoder.py --val "$EN/predictions_val_fellowhead.npz" --test "$EN/predictions_test_fellowhead.npz" \
  --out "$EN/decoder_on_fellowhead.json" >> "$EN/run.log" 2>&1 \
  && say "design A ensemble: balanced decoder fitted" || say "design A ensemble decoder FAILED"
python scripts/35_seed_comparison.py --seeds $ST/seed1337/fellow_head $ST/seed2024/fellow_head $ST/seed7/fellow_head "$EN" \
  --out $ST/seed_comparison_fellowhead_ensemble > $ST/seed_comparison_fellowhead_ensemble.log 2>&1 \
  && say "comparison incl. design A ensemble written" || say "comparison incl. design A ensemble FAILED"

# ---- 6. seed 2024 epochs 44-45 come next ---------------------------------------------------------
nohup bash $ST/tools/seed2024_ext45.sh >> $ST/tools/seed2024_ext45.nohup.log 2>&1 &
say "relaunched seed2024_ext45.sh (pid $!) - it waits for run_all to exit and the GPU to be idle"
say "done"
