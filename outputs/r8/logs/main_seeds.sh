#!/bin/bash
# R8 main study (user decision 3 Dec 2026): seeds 101 -> 202 -> 303, same recipe; screen/sensitivity/pilot skipped.
cd /home/retfound-laft-xai-dr
for sd in 101 202 303; do
  /root/miniconda3/envs/py3.10/bin/python r8/run_r8.py --seeds $sd --only p7_train_seed$sd --confirm-main || { echo "[$(date -u +%H:%M:%S) UTC] seed $sd failed - stopping"; exit 1; }
done
echo "[$(date -u +%H:%M:%S) UTC] all three main seeds finished"
