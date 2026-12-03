#!/bin/bash
cd /home/retfound-laft-xai-dr/r8
for c in xai_idrid_seg xai_ddr_test; do
  OMP_NUM_THREADS=10 nice -n 19 /root/miniconda3/envs/py3.10/bin/python scripts/r8_04_lesion_segmenter.py predict --cache ../data/cache_r8/$c --device cpu --batch 2 >> ../outputs/r8/logs/p6_seg_predict_$c.log 2>&1 && echo "$c done $(date -u +%T)" >> ../outputs/r8/logs/cpu_xai_seg.status
done
