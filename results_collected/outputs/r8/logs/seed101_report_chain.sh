#!/bin/bash
# User decision 4 Dec 2026 ~12:15 PM IST: finish seed 101 + fixed baselines, then final comparison + PDF on
# seed 101 only. Seeds 202/303 and the P13 ablations are NOT run here (the user starts them later).
#  1. wait until seed-101 training is finished (steps.csv row p7_train_seed101 with rc 0)
#  2. stop the 3-seed orchestrator (final_chain.sh, run_r8.py --seeds 101,202,303 --p13) at that step boundary
#  3. run_r8.py --main --confirm-main --seeds 101 --until p11_baselines_v2
#     (seed101 6-view TTA val/test/messidor2/idrid/fdr26 -> decode -> XAI -> fixed baselines v2)
#  4. r8_13 final comparison, R8_seed101 as reference -> outputs/r8/final_comparison_seed101
#     (no 1-seed ensemble, so outputs/r8/ensemble + final_comparison stay free for the later 3-seed run)
#  5. r8_18 PDF report -> outputs/r8/report/R8_report.pdf (+ .md)
#  6. refresh the repo-level reports (epoch ledger, objectives, session report)
cd /home/retfound-laft-xai-dr
PY=/root/miniconda3/envs/py3.10/bin/python
R8=outputs/r8
say() { echo "[$(date -u +%H:%M:%S) UTC] $*"; }

say "waiting for seed-101 training to finish"
while true; do
  if grep -q "^p7_train_seed101,0," $R8/steps.csv 2>/dev/null; then break; fi
  if grep -q "p7_train_seed101: FAILED" $R8/logs/run_r8.log 2>/dev/null; then
    say "seed-101 training FAILED - not continuing; see $R8/logs/p7_train_seed101.log"; exit 1; fi
  sleep 30
done
say "seed-101 training finished - stopping the 3-seed orchestrator"
pkill -f "r8/run_r8.py --main --confirm-main --p13 --seeds 101,202,303"
sleep 3
pkill -f "r8/scripts/04_evaluate.py"           # p9_eval_val may have just started; it is redone below
pkill -f "r8/scripts/03_train.py.*seed202"      # safety: seed 202 must not start
sleep 20
if pgrep -f "r8/scripts/03_train.py" >/dev/null; then say "WARNING: an R8 training process is still running"; fi
rm -f $R8/seed101/predictions_val_tta.npz.tmp 2>/dev/null

say "run_r8: seed 101 post-training + fixed baselines (until p11_baselines_v2)"
$PY r8/run_r8.py --main --confirm-main --seeds 101 --until p11_baselines_v2
rc=$?; say "run_r8 finished rc=$rc"
[ $rc -eq 0 ] || { say "stopping: run_r8 failed"; exit 1; }

say "final comparison (R8 seed 101 vs seeds 7 / 2024 / 1337, identical decoding)"
O=$R8/old_seeds_decode
$PY r8/scripts/r8_13_final_comparison.py --ref R8_seed101=$R8/seed101/decode \
  --cmp R7_seed7=$O/seed7 seed2024=$O/seed2024 seed1337=$O/seed1337 \
  --xai $R8/seed101/xai/xai_eval.json --out $R8/final_comparison_seed101 > $R8/logs/final_comparison_seed101.log 2>&1
say "final comparison rc=$?"

say "PDF report"
$PY r8/scripts/r8_18_report.py --out $R8/report > $R8/logs/r8_18_report.log 2>&1
say "PDF report rc=$?"

say "refresh repo-level reports"
for g in generate_epoch_ledger_pdf.py generate_objectives_report.py generate_session_report.py; do
  $PY $g > $R8/logs/refresh_${g%.py}.log 2>&1; say "$g rc=$?"
done
say "seed-101 report chain done"
