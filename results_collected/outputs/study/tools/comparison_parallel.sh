#!/bin/bash
# run_all's 'comparison' step in 4 parallel shards (user request 2 Dec), then merge and resume run_all.
# Same budget/args as run_all's step (6 epochs, all training images, 224 px, seed 7); only --only/--out/--workers differ.
cd /home/retfound-laft-xai-dr
PY=/root/miniconda3/envs/py3.10/bin/python
ST=outputs/study; SH=$ST/comparison_shards; LOG=$ST/tools/comparison_parallel.log
say(){ echo "[$(date -u +%T) UTC] $*" | tee -a $LOG; }
ARGS="--cache /home/retfound-laft-xai-dr/data/cache --epochs 6 --max-train 0 --batch-size 32 --image-size 224 --seed 7 --retfound-ckpt /home/retfound-laft-xai-dr/data/checkpoints/RETFound_MAE/pytorch_model.bin --backbone vit_small_patch16_224 --workers 6 --device auto"
declare -A G
G[1]="retfound_full,retfound_linear,vit_base"
G[2]="complete,abl_no_moe,abl_no_fusion,abl_no_ordinal,abl_no_hierarchical,abl_no_xai,abl_no_allora"
G[3]="abl_no_local,abl_no_alpp,abl_no_bidirectional,abl_no_crop_moe,abl_fixed_loss_weights,abl_no_ladder_fix,abl_no_lesion_gate"
G[4]="resnext50,efficientnet_b0,mobilenetv3_large,regnety_016,convnext_tiny,densenet121,vit_tiny,vit_small,deit_small,swin_tiny,dinov2_small,vit_small_linear,vit_small_lora"
mkdir -p $SH
for k in 1 2 3 4; do
  $PY /home/retfound-laft-xai-dr/scripts/07_compare_models.py $ARGS --only ${G[$k]} --out $SH/s$k > $SH/s$k.log 2>&1 &
  eval "P$k=$!"; say "shard $k started (pid $!): ${G[$k]}"; sleep 20
done
rc=0; for k in 1 2 3 4; do eval "wait \$P$k"; r=$?; say "shard $k finished rc=$r"; [ $r -ne 0 ] && rc=1; done
say "merging shards into $ST/comparison"
$PY - <<'PYEOF'
import json, shutil, numpy as np
from pathlib import Path
st=Path('outputs/study'); main=st/'comparison'; res=json.loads((main/'comparison.json').read_text())
preds=dict(np.load(main/'predictions.npz'))
for k in (1,2,3,4):
    d=st/'comparison_shards'/f's{k}'
    if not (d/'comparison.json').exists(): print('missing shard',k); continue
    r=json.loads((d/'comparison.json').read_text())
    for name,v in r.items():
        if name.startswith('_'): continue
        res[name]=v
        f=d/f'predictions_{name}.npz'
        if f.exists(): shutil.copy(f, main/f.name)
    if (d/'predictions.npz').exists():
        p=dict(np.load(d/'predictions.npz')); assert '_y' not in preds or (p.get('_y') is None or (p['_y']==preds['_y']).all())
        preds.update(p)
res.setdefault('_budget',{})['note']='comparison run in 4 parallel shards on one GPU (2 Dec); train_minutes are wall-clock under sharing'
(main/'comparison.json').write_text(json.dumps(res, indent=2, default=float)); np.savez(main/'predictions.npz', **preds)
print('merged models:', sorted(k for k in res if not k.startswith('_')))
PYEOF
say "rebuilding comparison tables + significance (every model already present -> no retraining)"
$PY /home/retfound-laft-xai-dr/scripts/07_compare_models.py $ARGS --out $ST/comparison >> $ST/logs/comparison.log 2>&1
say "comparison tables rc=$?; relaunching run_all with its original command (resumes after comparison)"
$PY - <<'PYEOF' >> run_all.nohup.log 2>&1
import subprocess
argv=[l for l in open('outputs/study/tools/run_all_cmdline.txt').read().split('\n') if l]
subprocess.Popen(argv, cwd='/home/retfound-laft-xai-dr', stdout=open('run_all.nohup.log','a'), stderr=subprocess.STDOUT, start_new_session=True)
PYEOF
say "run_all relaunched"
