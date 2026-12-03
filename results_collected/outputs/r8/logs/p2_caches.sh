#!/bin/bash
# R8 P2: compressed raw-field caches (CPU only, low priority)
cd /home/retfound-laft-xai-dr/r8
PY=/root/miniconda3/envs/py3.10/bin/python
C=/home/retfound-laft-xai-dr/data/cache_r8
L=/home/retfound-laft-xai-dr/outputs/r8/logs
nice -n 15 $PY scripts/r8_02_build_cache.py --cohort eyepacs --out $C/eyepacs --workers 8 > $L/p2_cache_eyepacs.log 2>&1 || { echo "eyepacs FAILED" >> $L/p2_status.log; exit 1; }
echo "eyepacs done $(date -u +%T)" >> $L/p2_status.log
for c in messidor2 idrid fdr26; do
  nice -n 15 $PY scripts/r8_02_build_cache.py --cohort $c --out $C/$c --workers 8 \
    --quality-reference $C/eyepacs/quality_reference.json > $L/p2_cache_$c.log 2>&1 \
    && echo "$c done $(date -u +%T)" >> $L/p2_status.log || echo "$c FAILED" >> $L/p2_status.log
done
echo "P2 complete $(date -u +%T)" >> $L/p2_status.log
