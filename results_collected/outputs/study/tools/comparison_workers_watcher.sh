#!/usr/bin/env bash
# Waits until the running run_all.py starts its `comparison` step (all 3 seeds trained and
# evaluated, screening / XAI / label-noise done), stops it within ~20 s, and relaunches the SAME
# command (all seeds, nothing skipped). Finished steps are skipped on relaunch; the new process
# reads the current run_all.py, so the comparison runs with --workers 12 instead of 0.
set -u
ROOT=/home/retfound-laft-xai-dr
RUNLOG=$ROOT/outputs/study/logs/run_all.log
CMPLOG=$ROOT/outputs/study/logs/comparison.log
LOG=$ROOT/outputs/study/logs/comparison_workers_watcher.log
RUN_PID=17030
say() { echo "[$(date -u +%F' '%T) UTC] $*" | tee -a "$LOG"; }

say "watcher started; waiting for the comparison step (run_all pid $RUN_PID)"
start_n=$(grep -c "== comparison:" "$RUNLOG" || true)
while true; do
  if ! kill -0 "$RUN_PID" 2>/dev/null; then
    say "run_all pid $RUN_PID exited before reaching comparison - doing nothing"; exit 1
  fi
  n=$(grep -c "== comparison:" "$RUNLOG" || true)
  [ "$n" -gt "$start_n" ] && break
  sleep 20
done

say "comparison started with the old settings (0 workers) - stopping run_all"
tail -n 12 "$RUNLOG" >> "$LOG"
PGID=$(ps -o pgid= -p "$RUN_PID" | tr -d ' ')
kill -INT -- "-$PGID" 2>/dev/null || kill -INT "$RUN_PID"
for i in $(seq 1 180); do kill -0 "$RUN_PID" 2>/dev/null || break; sleep 5; done
if kill -0 "$RUN_PID" 2>/dev/null; then say "still alive after 15 min - SIGTERM"; kill -TERM -- "-$PGID"; sleep 30; fi
pkill -f "07_compare_models.py" 2>/dev/null; sleep 5

say "relaunching the same command: run_all.py --limit 35108 (all seeds)"
cd "$ROOT" || exit 1
source /home/.dr_secrets
setsid nohup python run_all.py --limit 35108 >> run_all.nohup.log 2>&1 < /dev/null &
NEW=$!
say "relaunched as pid $NEW; waiting for the comparison to restart"
for i in $(seq 1 90); do
  if grep -q -- "--workers 12" "$CMPLOG" 2>/dev/null; then
    say "OK: comparison restarted with --workers 12"; tail -n 20 "$RUNLOG" >> "$LOG"; exit 0
  fi
  kill -0 "$NEW" 2>/dev/null || { say "relaunched run_all exited early - check $RUNLOG"; tail -n 30 "$RUNLOG" >> "$LOG"; exit 1; }
  sleep 20
done
say "WARNING: no '--workers 12' in $CMPLOG after 30 min - check $RUNLOG"; tail -n 30 "$RUNLOG" >> "$LOG"
