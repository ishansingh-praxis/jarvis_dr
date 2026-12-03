#!/usr/bin/env bash
# Option C: give seed 7 the final recipe.
# Waits until seed 2024's last evaluation step finishes (or seed 7's training starts),
# stops run_all before seed 7 trains, sets aside any partial seed7 output, and relaunches
# run_all with the final-recipe training flags. Seeds 1337 and 2024 are done, so they are skipped.
set -u
RA='^python run_all\.py'
S7='^[^ ]*python[^ ]* [^ ]*scripts/03_train\.py .*--tag seed7( |$)'
cd /home/retfound-laft-xai-dr
LOG=run_all.nohup.log
ME=outputs/study/tools/seed7_switch.log
say() { echo "[$(date +%T)] $*" | tee -a "$ME"; }

FINAL_EXTRA="--sampling-power -0.25 --class-weight-power 0 --select-weights qwk=0.6,macro_f1=0.4 --noise-weights /home/retfound-laft-xai-dr/outputs/study/noise_weights_g1soft.csv --drop-path 0.2 --layer-decay 0.65 --backbone-lr 2e-5 --xai-loss mass"
BASE="--seeds 7,2024,1337 --limit 35108 --grad-checkpoint --stage-epochs 5,12,14,14,0"

say "waiting for eval_external_seed2024 to finish (or train_seed7 to start)"
until grep -qE "eval_external_seed2024: (OK|FAILED)|== train_seed7" "$LOG"; do
  if ! pgrep -f "$RA" >/dev/null; then
    say "run_all is not running and the switch point was never reached - stopping without changes"; exit 1
  fi
  sleep 5
done
say "switch point reached: $(grep -E 'eval_external_seed2024: (OK|FAILED)|== train_seed7' "$LOG" | tail -1)"

pkill -f "$RA"
for i in $(seq 1 60); do
  pgrep -f "$S7" >/dev/null && pkill -f "$S7"
  { pgrep -f "$RA" || pgrep -f "$S7"; } >/dev/null || break
  sleep 1
done
{ pgrep -f "$RA" || pgrep -f "$S7"; } >/dev/null && { say "processes did not stop - aborting"; exit 1; }
say "run_all stopped"

if [ -d outputs/study/seed7 ]; then
  mv outputs/study/seed7 "outputs/study/seed7_autostart_aborted_$(date +%H%M%S)"
  say "set aside a partial seed7 directory"
fi
mv "$LOG" run_all.nohup.seed2024.log
nohup python run_all.py $BASE --train-extra "$FINAL_EXTRA" > "$LOG" 2>&1 &
sleep 60
if grep -q -- "--xai-loss mass" <(pgrep -af "$S7"); then
  say "relaunched: seed 7 is training with the final recipe"
else
  say "relaunched run_all, but seed 7's command line could not be confirmed yet - check $LOG"
fi
