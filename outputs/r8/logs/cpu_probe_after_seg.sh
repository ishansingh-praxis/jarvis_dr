#!/bin/bash
cd /home/retfound-laft-xai-dr/r8
until [ "$(grep -c done ../outputs/r8/logs/cpu_xai_seg.status 2>/dev/null)" -ge 2 ]; do sleep 30; done
OMP_NUM_THREADS=10 nice -n 19 /root/miniconda3/envs/py3.10/bin/python scripts/r8_14_cpu_probe_screen.py --threads 10 > ../outputs/r8/logs/cpu_probe_screen.log 2>&1
echo "cpu probe done $(date -u +%T) rc=$?" >> ../outputs/r8/logs/cpu_xai_seg.status
