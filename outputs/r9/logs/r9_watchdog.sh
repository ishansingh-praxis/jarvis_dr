#!/bin/bash
# R9 auto-resume watchdog: relaunches r9/run_r9.py if it is not running and the pipeline is not finished
# (training resumes from outputs/r9/run/checkpoint.pt). Max 6 relaunches; stops after a hard FAILED.
cd /home/retfound-laft-xai-dr
L=outputs/r9/logs; n=0
while true; do
  if [ -f outputs/r9/report/R9_report.pdf ] && grep -q "R9 pipeline complete" $L/run_r9.nohup.log 2>/dev/null; then
    echo "$(date -u) pipeline complete - watchdog exits" >> $L/r9_watchdog.log; exit 0; fi
  if grep -q "FAILED after" $L/run_r9.nohup.log 2>/dev/null; then
    echo "$(date -u) hard failure in run_r9 - watchdog exits, needs a look" >> $L/r9_watchdog.log; exit 1; fi
  if ! pgrep -f "r9/run_r9.py" >/dev/null; then
    n=$((n+1)); [ $n -gt 6 ] && { echo "$(date -u) relaunch limit reached" >> $L/r9_watchdog.log; exit 1; }
    echo "$(date -u) run_r9 not running - launch #$n" >> $L/r9_watchdog.log
    nohup /root/miniconda3/envs/py3.10/bin/python r9/run_r9.py >> $L/run_r9.nohup.log 2>&1 &
  fi
  sleep 600
done
