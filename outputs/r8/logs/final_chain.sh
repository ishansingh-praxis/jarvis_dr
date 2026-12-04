#!/bin/bash
# FINAL R8 run (recipe outputs/r8/sens/final_settings.json: raw, contrastive off, robust aug off in stages 1-4,
# stage 4 = real full fine-tune: backbone lr 1e-4, layer decay 0.75). Relaunched 3 Dec ~9:05 PM IST to pick up the
# stage-4 fix; seed 101 resumes from its checkpoint. Epoch-16 check (report-only) already running separately.
# 4 Dec ~8:10 AM IST: stage-4 rerun for seed 101 from the stage-3-end snapshot with the corrections in final_settings.json
# (s4 backbone lr 5e-5, lambda_XAI held at 0.02 in s4); run 1 (lr 1e-4) archived in outputs/r8/seed101_s4run1_lr1e-4_archive.
cd /home/retfound-laft-xai-dr
PY=/root/miniconda3/envs/py3.10/bin/python
say() { echo "[$(date -u +%H:%M:%S) UTC] $*"; }
say "FINAL R8 main chain (re)start"
$PY r8/run_r8.py --main --confirm-main --p13 --seeds 101,202,303
say "FINAL R8 chain finished (rc $?)"
