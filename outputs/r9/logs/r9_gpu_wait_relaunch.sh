#!/bin/bash
# 5 Dec: wait for CUDA to return, then relaunch the R9 watchdog + post-stack waiter (approved by user).
cd /home/retfound-laft-xai-dr
PY=/root/miniconda3/envs/py3.10/bin/python
until $PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; do sleep 60; done
echo "$(date -u) CUDA back - relaunching R9 watchdog + post-stack" >> outputs/r9/logs/r9_watchdog.log
nohup setsid bash outputs/r9/logs/r9_watchdog.sh >/dev/null 2>&1 &
sleep 30
nohup setsid bash outputs/r9/logs/r9_post_stack.sh >/dev/null 2>&1 &
