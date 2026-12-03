#!/bin/bash
# Re-run the 18 baselines with the fixed harness (per-model input normalisation, backbone lr 3e-5,
# head/LoRA 3e-4, 1-epoch warmup) into outputs/study/comparison_v2; same budget as the original
# comparison (6 epochs, batch 32, 224 px, seed 7). Proposed variants are carried over unchanged.
# Then paired statistics vs 'complete' into outputs/study/final_matched_v2.
cd /home/retfound-laft-xai-dr
PY=/root/miniconda3/envs/py3.10/bin/python
O=outputs/study/comparison_v2
$PY scripts/07_compare_models.py --cache data/cache --epochs 6 --max-train 0 --batch-size 32 --image-size 224 --seed 7 \
  --retfound-ckpt data/checkpoints/RETFound_MAE/pytorch_model.bin --backbone vit_small_patch16_224 --out $O --workers 20 \
  --device auto --only "$(cat outputs/study/tools/baselines_v2_names.txt)" || exit 1
B=""; for f in $O/predictions_*.npz; do n=$(basename $f .npz); n=${n#predictions_}; [ "$n" = complete ] || B="$B --baseline $n=$f"; done
$PY scripts/26_final_evaluation.py --test $O/predictions_complete.npz --out outputs/study/final_matched_v2 $B
echo "[$(date -u +%H:%M:%S) UTC] baselines v2 done"
