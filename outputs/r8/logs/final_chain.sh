#!/bin/bash
# FINAL R8 run (recipe outputs/r8/sens/final_settings.json: raw, contrastive off, robust aug off in stages 1-4,
# stage 4 = real full fine-tune: backbone lr 1e-4, layer decay 0.75). Relaunched 3 Dec ~9:05 PM IST to pick up the
# stage-4 fix; seed 101 resumes from its checkpoint. Epoch-16 check (report-only) already running separately.
cd /home/retfound-laft-xai-dr
PY=/root/miniconda3/envs/py3.10/bin/python
say() { echo "[$(date -u +%H:%M:%S) UTC] $*"; }
say "FINAL R8 main chain (re)start"
$PY r8/run_r8.py --main --confirm-main --p13 --seeds 101,202,303
say "FINAL R8 chain finished (rc $?)"
