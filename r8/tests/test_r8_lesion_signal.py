"""Do the R8 lesion maps carry grading signal on EyePACS (VALIDATION split only)? Old morphological priors: AUROC 0.48-0.55.
Also writes an overlay sheet for a visual check."""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
c = Path("/home/retfound-laft-xai-dr/data/cache_r8/eyepacs"); out_dir = Path("/home/retfound-laft-xai-dr/outputs/r8/tests")
m = pd.read_csv(c / "meta.csv"); v = m[m["split"] == "val"].copy()
cols = ["seg_burden_MA", "seg_burden_HE", "seg_burden_EX_H", "seg_burden_EX_S"]
v["seg_total"] = v[cols].sum(1)
res = {}
for col in cols + ["seg_total"]:
    res[col] = {"auroc_referable": round(roc_auc_score(v.grade >= 2, v[col]), 3),
                "auroc_any_dr": round(roc_auc_score(v.grade >= 1, v[col]), 3),
                "auroc_g1_vs_g0": round(roc_auc_score(v[v.grade <= 1].grade == 1, v[v.grade <= 1][col]), 3),
                "spearman_grade": round(spearmanr(v[col], v.grade).correlation, 3),
                "median_by_grade": [float(f"{x:.2e}") for x in v.groupby("grade")[col].median()]}
print(json.dumps(res, indent=1)); (out_dir / "lesion_signal_eyepacs_val.json").write_text(json.dumps(res, indent=1))
les = np.load(c / "lesions.npy", mmap_mode="r"); tiles = []
for g in (0, 1, 2, 4):
    r = v[v.grade == g].sort_values("seg_total").iloc[len(v[v.grade == g]) // 2]
    img = cv2.resize(cv2.imread(str(c / "images" / f"{int(r.row)}.jpg")), (448, 448))
    L = np.asarray(les[int(r.cache_idx)]).astype(np.float32) / 255
    col = np.zeros((112, 112, 3), np.float32); col[..., 2] = L[0] + L[1]; col[..., 0] = L[2]; col[..., 1] = L[3]   # red MA+HE, blue EX, green SE
    ov = cv2.addWeighted(img, 0.65, (cv2.resize(np.clip(col, 0, 1), (448, 448), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8), 0.6, 0)
    cv2.putText(ov, f"grade {g}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    tiles.append(np.hstack([img, ov]))
cv2.imwrite(str(out_dir / "lesion_overlay_eyepacs_val.jpg"), np.vstack(tiles))
