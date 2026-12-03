#!/bin/bash
# Copy logs/tables/reports/analyses (no .pt/.npy weights) from outputs/ into results_collected/ every 3 hours.
# Requested 2026-12-02. Stop with: kill $(pgrep -f 'bash outputs/study/tools/sync_results')
cd /home/retfound-laft-xai-dr || exit 1
D=results_collected; LOG=$D/sync.log
mkdir -p $D/outputs
while true; do
  nice -n 19 ionice -c3 rsync -a --prune-empty-dirs --include='*/' \
    --include='*.'{log,csv,json,pdf,png,md,txt,npz,sh} --exclude='*' outputs/ $D/outputs/
  rc=$?; cp -p run_all*.log $D/ 2>/dev/null
  echo "[$(date -u -d '+5 hours 30 minutes' '+%Y-%m-%d %I:%M %p IST')] sync rc=$rc, $(find $D -type f | wc -l) files, $(du -sh $D | cut -f1)" >> $LOG
  sleep 10800
done
