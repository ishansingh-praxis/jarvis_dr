#!/usr/bin/env bash
# Save seed 7's end-of-stage-3 checkpoint (approved 2026-12-01) so post-seed-7 ablations can
# start stage 4 from it. 03_train.py overwrites checkpoint.pt every epoch (and mid-epoch every
# 25 steps), so the copy is taken the moment the "stage 3 epoch 14 saved" line appears.
# Copy only: it never stops, edits or restarts anything.
set -u
cd /home/retfound-laft-xai-dr
LOG=outputs/study/tools/seed7_stage3_snapshot.log
TL=outputs/study/logs/train_seed7.log
DST=outputs/study/seed7_stage3_end
say() { echo "[$(date -u +%T) UTC] $*" | tee -a "$LOG"; }

say "waiting for seed 7's end-of-stage-3 checkpoint line in $TL"
until [ -f "$TL" ] && grep -q "\[checkpoint\] stage 3 epoch 14 saved" "$TL"; do sleep 3; done
mkdir -p "$DST"
cp -p outputs/study/seed7/checkpoint.pt "$DST/checkpoint.pt" && cp -p outputs/study/seed7/best.pt "$DST/best.pt" 2>/dev/null
cp -p outputs/study/seed7/config.json "$DST/" 2>/dev/null
say "copied checkpoint.pt (+ best.pt, config.json) to $DST"
PYTHONPATH=src python3 - <<'E' >> "$LOG" 2>&1
import torch
c = torch.load("outputs/study/seed7_stage3_end/checkpoint.pt", map_location="cpu", weights_only=False)
ok = c.get("stage_idx") == 2 and c.get("epoch_in_stage") == 13 and c.get("resume_step") is None
print(f"verify: stage_idx={c.get('stage_idx')} epoch_in_stage={c.get('epoch_in_stage')} "
      f"resume_step={c.get('resume_step')} epoch_global={c.get('epoch_global')} -> {'OK end of stage 3' if ok else 'NOT the end-of-stage-3 state'}")
E
say "done"
