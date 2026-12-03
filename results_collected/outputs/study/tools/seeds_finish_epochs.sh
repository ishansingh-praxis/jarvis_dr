#!/usr/bin/env bash
# Finish every planned epoch for seeds 7 and 2024, back to back, THEN redo downstream work - approved 2026-12-02.
# Replaces the tail of seed7_ext914.sh (its wrapper was stopped; the seed 7 training process it started keeps running).
#   1. wait for the running seed 7 resume (S4 e9-14, patience 14) to exit; check it completed
#   1b. seed 7 stage 5 correction stage (s5_correct, 14 epochs, early stopping off) on a copy in seed7_s5/  [added 2026-12-02]
#       then (3b) its best epoch and its weight average are evaluated and compared with R7
#   2. seed 2024: back up epoch-35 artefacts to seed2024/pre_ext45/, resume in place for S4 e13-14
#      (global 44-45) with --patience 10 - same command as seed2024_ext45.sh
#   3. for each seed whose selected epoch changed: re-run val/test/external evaluation + error analysis
#   4. relaunch run_all (remaining steps: screening onward) and, alongside it, design A seed 7 (+ seed 2024
#      if its checkpoint changed), the seed comparisons and the design A ensemble
#      (run_all gets --force paper_tables,parameters,report so those are rebuilt on the final results)
set -u
cd /home/retfound-laft-xai-dr
ST=outputs/study
PY=/root/miniconda3/envs/py3.10/bin/python
LOG=$ST/tools/seeds_finish_epochs.log
NOH=run_all.nohup.log
S=/home/retfound-laft-xai-dr/scripts; C=/home/retfound-laft-xai-dr/data
say() { echo "[$(date -u +%T) UTC] $*" | tee -a "$LOG"; }
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')" ]; }
best_epoch() { python3 -c "import json;h=json.load(open('$1'));print(max(h,key=lambda e:e['selection_score'])['epoch'])"; }
n_epochs() { python3 -c "import json;print(len(json.load(open('$1'))))"; }
step() { local lf=$1; shift; echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  $*" >> "$lf"; "$@" >> "$lf" 2>&1; }

# ---- 1. seed 7 ------------------------------------------------------------------------------------
S7='scripts/03_train\.py .*--tag seed7 '
say "waiting for seed 7 (S4 epochs 9-14) to finish"
while pgrep -f "$S7" > /dev/null; do sleep 30; done
sleep 5
N7=$(n_epochs $ST/seed7/history.json)
if [ "$N7" != 45 ] || ! tail -5 $ST/logs/train_seed7.log | grep -q '^\[done\]'; then
  say "seed 7 did not complete (history has $N7 epochs; see logs/train_seed7.log) - stopping, nothing else launched"; exit 1
fi
OLD7=$(best_epoch $ST/seed7/pre_ext914/history.json); NEW7=$(best_epoch $ST/seed7/history.json)
say "seed 7 done: 45 epochs, selected epoch $OLD7 -> $NEW7"

# ---- 1b. seed 7 stage 5 correction stage (approved 2026-12-02) ----------------------------------------
# Runs on a COPY (seed7_s5) so the R7 epoch-45 result in seed7/ stays the reference. The copied
# checkpoint.pt ends at S4 e14, so the resume skips S1-S4 and starts s5_correct from seed 7's best.pt.
S5=$ST/seed7_s5
until ! gpu_busy; do sleep 20; done
if [ -e "$S5/checkpoint.pt" ]; then
  say "seed7_s5 already exists - resuming it in place"
else
  mkdir -p "$S5"
  cp -p $ST/seed7/{checkpoint.pt,best.pt,history.json,history.csv,hardness.npy,gla_lora.csv,gla_lora.json,param_summary.json,dataset_summary.json} "$S5"/ \
    || { say "copy of seed 7 into seed7_s5 FAILED - stage 5 not run"; }
  say "copied seed 7 (S4 e14 checkpoint, best epoch $NEW7) into $S5"
fi
CMD5=("$PY" $S/03_train.py --cache $C/cache
  --out /home/retfound-laft-xai-dr/outputs/study --tag seed7_s5 --seed 7 --batch-size 16 --grad-accum 1
  --global-size 512 --crop-input 288 --n-crops 8 --device auto --workers 4
  --retfound-ckpt $C/checkpoints/RETFound_MAE/pytorch_model.bin
  --stage-epochs 5,12,14,14,14 --samples-per-epoch 6000 --max-val 5000 --amp
  --lesion-encoder /home/retfound-laft-xai-dr/outputs/study/lesion_pretrain/lesion_encoder.pt
  --crop-size 320 --grad-checkpoint --sampling-power -0.25 --class-weight-power 0
  --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights_g1soft.csv
  --drop-path 0.2 --layer-decay 0.65 --backbone-lr 2e-5 --xai-loss mass
  --patience 999 --s5-correct 14 --xai-weight 0,0,0.02,0.05,0.10)
# --patience 999: early stopping is OFF for stage 5 (user request 2026-12-02) - all 14 epochs run.
# Only stage 5 trains in this resume (S1-S4 are complete), so this changes nothing else.
TL5=$ST/logs/train_seed7_s5.log
S5_OK=0
if [ -e "$S5/checkpoint.pt" ]; then
  say "seed 7 stage 5 (s5_correct, 14 epochs, no early stopping) starting"
  echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  ${CMD5[*]}" >> "$TL5"
  "${CMD5[@]}" >> "$TL5" 2>&1
  rc=$?
  if [ "$rc" = 0 ]; then
    S5_OK=1
    say "seed 7 stage 5 done: run best epoch $(best_epoch $S5/history.json) ($(n_epochs $S5/history.json) history rows)"
  else
    say "seed 7 stage 5 FAILED (rc $rc) - see $TL5; continuing with seed 2024"
  fi
fi

# ---- 2. seed 2024 ---------------------------------------------------------------------------------
until ! gpu_busy; do sleep 20; done
D=$ST/seed2024
OLD24=$(best_epoch $D/history.json)
B=$D/pre_ext45; mkdir -p "$B"
cp -p "$D"/{best.pt,calibrator.pt,hardness.npy,config.json,history.csv,history.json,param_summary.json,gla_lora.csv,gla_lora.json} "$B"/ 2>/dev/null
cp -p "$D"/evaluation* "$D"/predictions_* "$B"/ 2>/dev/null
cp -rp "$D"/error_analysis "$D"/fellow_head "$B"/ 2>/dev/null
say "backed up seed 2024 epoch-$OLD24 artefacts to $B"
CMD=("$PY" $S/03_train.py --cache $C/cache
  --out /home/retfound-laft-xai-dr/outputs/study --tag seed2024 --seed 2024 --batch-size 16 --grad-accum 1
  --global-size 512 --crop-input 288 --n-crops 8 --device auto --workers 4
  --retfound-ckpt $C/checkpoints/RETFound_MAE/pytorch_model.bin
  --stage-epochs 5,12,14,14,0 --samples-per-epoch 6000 --max-val 5000 --amp
  --lesion-encoder /home/retfound-laft-xai-dr/outputs/study/lesion_pretrain/lesion_encoder.pt
  --crop-size 320 --grad-checkpoint --sampling-power -0.25 --class-weight-power 0
  --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights.csv
  --patience 10)
TL=$ST/logs/train_seed2024.log
say "resuming seed 2024 from the epoch-43 checkpoint (epochs 44-45)"
echo "===== $(date -u +%Y-%m-%dT%H:%M:%S)  ${CMD[*]}" >> "$TL"
echo "[$(date -u +%T)] == train_seed2024 (resume for epochs 44-45, patience 10)" >> run_all.nohup.seed2024.log
"${CMD[@]}" 2>&1 | tee -a "$TL" | sed -u 's/^/[train_seed2024] /' >> run_all.nohup.seed2024.log
rc=${PIPESTATUS[0]}
if [ "$rc" = 0 ]; then
  NEW24=$(best_epoch $D/history.json)
  say "seed 2024 done: $(n_epochs $D/history.json) epochs, selected epoch $OLD24 -> $NEW24"
else
  NEW24=$OLD24
  say "seed 2024 training FAILED (rc $rc) - see $TL; continuing with seed 7's downstream work"
fi

# ---- 3. re-evaluate seeds whose selected checkpoint changed ------------------------------------------
reeval() {  # seed
  local s=$1 O=/home/retfound-laft-xai-dr/outputs/study/seed$1
  say "seed $s: selected checkpoint changed - re-running evaluation"
  step $ST/logs/eval_val_seed$s.log $PY $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split val --predictions-only --tta --out $O/evaluation_val.json --device auto \
    && say "seed $s eval val done" || say "seed $s eval val FAILED"
  step $ST/logs/eval_test_seed$s.log $PY $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split test --tta --xai-samples 120 --corruption-samples 400 --mc-samples 8 --out $O/evaluation.json --device auto \
    && say "seed $s eval test done" || say "seed $s eval test FAILED"
  step $ST/logs/eval_external_seed$s.log $PY $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache_external --split test --predictions-only --tta --pred-tag external --out $O/evaluation_external.json --device auto \
    && say "seed $s eval external done" || say "seed $s eval external FAILED"
  python scripts/38_error_analysis.py --seed-dir $ST/seed$s --out $ST/seed$s/error_analysis > $ST/seed$s/error_analysis.log 2>&1 \
    && say "seed $s error analysis rewritten" || say "seed $s error analysis FAILED"
}
[ "$NEW7" != "$OLD7" ] && reeval 7 || say "seed 7 selected checkpoint unchanged (epoch $OLD7): evaluations stay valid"
[ "$NEW24" != "$OLD24" ] && reeval 2024 || say "seed 2024 selected checkpoint unchanged (epoch $OLD24): evaluations, design A stay valid"

# ---- 3b. evaluate the stage 5 models (its best epoch and its weight average) as separate models ----
# Each gets its own folder (checkpoint hard-linked as best.pt + its own calibrator), so 04/35/38 treat
# it like any seed directory; compared against seed 7 (R7) on identical images.
if [ "$S5_OK" = 1 ]; then
  for v in best avg; do
    src=$S5/best_s5_correct.pt; cal=$S5/calibrator_best_s5_correct.pt
    [ $v = avg ] && { src=$S5/swa_s5_correct.pt; cal=$S5/calibrator_swa_s5_correct.pt; }
    [ -e "$src" ] || { say "stage 5 $v checkpoint missing ($src) - skipped"; continue; }
    V=$S5/seed7_s5_$v; mkdir -p "$V"
    ln -f "$src" "$V/best.pt" 2>/dev/null || cp -p "$src" "$V/best.pt"
    cp -p "$cal" "$V/calibrator.pt" 2>/dev/null
    O=/home/retfound-laft-xai-dr/$V
    step $ST/logs/eval_val_seed7_s5_$v.log $PY $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split val --predictions-only --tta --out $O/evaluation_val.json --device auto \
      && say "stage 5 $v: eval val done" || say "stage 5 $v: eval val FAILED"
    step $ST/logs/eval_test_seed7_s5_$v.log $PY $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache --split test --tta --xai-samples 120 --corruption-samples 400 --mc-samples 8 --out $O/evaluation.json --device auto \
      && say "stage 5 $v: eval test done" || say "stage 5 $v: eval test FAILED"
    step $ST/logs/eval_external_seed7_s5_$v.log $PY $S/04_evaluate.py --ckpt $O/best.pt --cache $C/cache_external --split test --predictions-only --tta --pred-tag external --out $O/evaluation_external.json --device auto \
      && say "stage 5 $v: eval external done" || say "stage 5 $v: eval external FAILED"
    python scripts/38_error_analysis.py --seed-dir $V --out $V/error_analysis > $V/error_analysis.log 2>&1 \
      && say "stage 5 $v: error analysis written" || say "stage 5 $v: error analysis FAILED"
  done
  python scripts/35_seed_comparison.py --seeds $ST/seed7 $(ls -d $S5/seed7_s5_best $S5/seed7_s5_avg 2>/dev/null) \
    --out $ST/seed_comparison_seed7_s5 > $ST/seed_comparison_seed7_s5.log 2>&1 \
    && say "comparison seed 7 (R7) vs stage 5 best vs stage 5 average written -> $ST/seed_comparison_seed7_s5" \
    || say "comparison seed 7 vs stage 5 FAILED"
fi

# ---- 4. relaunch run_all + downstream analyses ------------------------------------------------------
echo "[$(date -u +%T)] == relaunching run_all after seeds 7 and 2024 finished all epochs" >> "$NOH"
# --force: paper tables, parameter log and report were marked done in an earlier pass; rebuild them at the
# end of this run (they run last, after comparison/final_stats) so they reflect the final checkpoints
nohup python run_all.py --seeds 7,2024,1337 --limit 35108 --grad-checkpoint --stage-epochs 5,12,14,14,0 \
  --force paper_tables,parameters,report \
  --train-extra "--sampling-power -0.25 --class-weight-power 0 --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights_g1soft.csv --drop-path 0.2 --layer-decay 0.65 --backbone-lr 2e-5 --xai-loss mass" \
  >> "$NOH" 2>&1 &
say "run_all relaunched (pid $!)"

design_a() {
  local s=$1 Dd=$ST/seed$1 O=$ST/seed$1/fellow_head
  [ -d "$O" ] && mv "$O" "$Dd/fellow_head_old_$(date -u +%H%M%S)"
  [ -d "$Dd/embeddings" ] && mv "$Dd/embeddings" "$Dd/embeddings_old_$(date -u +%H%M%S)"
  mkdir -p "$O"
  say "design A seed $s: extracting embeddings"
  python scripts/36_extract_embeddings.py --ckpt "$Dd/best.pt" --out "$Dd/embeddings" >> "$O/run.log" 2>&1 \
    && python scripts/37_fellow_eye_head.py --emb "$Dd/embeddings" --out "$O" >> "$O/run.log" 2>&1 \
    && python scripts/33_fellow_eye_decoder.py --val "$O/predictions_val_fellowhead.npz" \
         --test "$O/predictions_test_fellowhead.npz" --out "$O/decoder_on_fellowhead.json" >> "$O/run.log" 2>&1 \
    && say "design A seed $s: done -> $O" || say "design A seed $s: FAILED (see $O/run.log)"
}
design_a 7
[ "$NEW24" != "$OLD24" ] && design_a 2024

for c in seed_comparison_1337_2024 seed_comparison seed_comparison_fellowhead seed_comparison_fellowhead_ensemble ensemble_fellowhead; do
  [ -d $ST/$c ] && rm -rf $ST/${c}_prev && cp -rp $ST/$c $ST/${c}_prev
done
if [ "$NEW24" != "$OLD24" ]; then
  python scripts/35_seed_comparison.py --seeds $ST/seed1337 $ST/seed2024 --out $ST/seed_comparison_1337_2024 \
    > $ST/seed_comparison_1337_2024.log 2>&1 && say "comparison 1337 vs 2024 rewritten" || say "comparison 1337 vs 2024 FAILED"
fi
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
say "done"
