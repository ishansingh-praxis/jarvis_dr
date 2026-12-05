#!/bin/bash
# R9 post-hoc follow-up (approved 5 Dec 2026), CPU only, never touches the GPU or the R9 chain:
#  1. as soon as the R9 snapshot ensemble is decoded (step p3_decode_ensemble), run the R8+R9 ensemble / stacking
#     comparison r9/scripts/r9_03_stack.py -> outputs/r9/stack (8 threads, nice 10)
#  2. when the R9 watchdog has exited (pipeline complete or failed), run the stack if still missing, refresh
#     results_collected/ once, then commit everything (checkpoints/.npz stay git-ignored) and push to
#     jarvis study-run-fixes.
# Stop with: kill $(pgrep -f r9_post_stack.sh)
cd /home/retfound-laft-xai-dr || exit 1
L=outputs/r9/logs/r9_post_stack.log
PY=/root/miniconda3/envs/py3.10/bin/python
ist() { date -u -d '+5 hours 30 minutes' '+%d %b %I:%M %p IST'; }
log() { echo "[$(ist)] $*" >> $L; }

run_stack() {
  [ -f outputs/r9/stack/stack_results.json ] && return 0
  [ -f outputs/r9/ensemble/decode/decoded_results.json ] || return 1
  log "stack: start (R9 ensemble + R8 seed101)"
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice -n 10 $PY r9/scripts/r9_03_stack.py \
    --model R9=outputs/r9/ensemble --model R8=outputs/r8/seed101 --out outputs/r9/stack \
    > outputs/r9/logs/p7_stack.log 2>&1
  log "stack: rc=$? (outputs/r9/logs/p7_stack.log)"
}

log "waiter started"
while pgrep -f "outputs/r9/logs/r9_watchdog.sh" > /dev/null; do
  run_stack
  sleep 300
done
log "R9 watchdog exited: $(tail -1 outputs/r9/logs/r9_watchdog.log)"
run_stack || log "stack: R9 ensemble predictions missing - skipped"

nice -n 19 rsync -a --prune-empty-dirs --include='*/' \
  --include='*.'{log,csv,json,pdf,png,md,txt,npz,sh} --exclude='*' outputs/ results_collected/outputs/
log "results_collected refreshed rc=$?"

git add -A
big=$(git diff --cached --name-only -z | xargs -0 -r du -k 2>/dev/null | awk '$1 > 95000 {print $2}')
for f in $big; do git reset -q -- "$f"; log "not committed (>95 MB): $f"; done
git commit -q -m "R9 run results, R8+R9 ensemble/stacking comparison, collected results

R9 48-epoch run (seed 101) outputs, evaluations, decode, comparison and report;
r9/scripts/r9_03_stack.py (CPU post-hoc ensemble + stacking, 5-fold patient-grouped
held-out validation) and its results in outputs/r9/stack.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "commit $(git rev-parse --short HEAD)" || log "commit: nothing to commit"
timeout 600 git push jarvis study-run-fixes >> $L 2>&1; log "push rc=$?"
log "waiter done"
