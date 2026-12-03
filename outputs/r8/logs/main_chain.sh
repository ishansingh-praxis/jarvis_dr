#!/bin/bash
# R8 main study chain v2 (user decisions 3 Dec 2026). Waits for the running seed-101 training (pid 31342),
# then runs the full plan: seed 101 evals/decode/XAI -> fixed study baselines rerun -> seeds 202, 303 (+ evals)
# -> ensemble -> final comparison -> P13 (plain RETFound + 3 ablations, + evals) -> comparison incl. P13.
cd /home/retfound-laft-xai-dr
while kill -0 31342 2>/dev/null; do sleep 60; done
if grep -qs '"passed": false' outputs/r8/seed101/epoch16_gate.json; then
  echo "[$(date -u +%H:%M:%S) UTC] seed 101 failed the epoch-16 check - chain not continuing"; exit 1; fi
/root/miniconda3/envs/py3.10/bin/python r8/run_r8.py --main --confirm-main --p13 --seeds 101,202,303
echo "[$(date -u +%H:%M:%S) UTC] main chain finished (rc $?)"
