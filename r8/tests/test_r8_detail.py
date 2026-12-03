"""A8c: retinal DETAIL energy per image (std of the local high-pass inside the field, 256 px) - a direct
gradability measure that blank / washed-out / out-of-focus images cannot fool. Writes audit/detail_energy.csv
and a sheet of the lowest-detail TRAINING images for a visual threshold check."""
import json
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
C = Path("/home/retfound-laft-xai-dr/data/cache_r8/eyepacs"); A = Path("/home/retfound-laft-xai-dr/outputs/r8/audit")
def energy(r):
    b = cv2.resize(cv2.imread(str(C / "images" / f"{r}.jpg")), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    f = cv2.erode((cv2.resize(cv2.imread(str(C / "fov" / f"{r}.png"), 0), (256, 256)) > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    g = b[..., 1]                                     # green channel: vessels and lesions have most contrast
    m = f.astype(np.float32)
    mu = cv2.GaussianBlur(g * m, (0, 0), 6) / np.maximum(cv2.GaussianBlur(m, (0, 0), 6), 1e-3)
    hp = (g - mu)[f]
    return float(hp.std() / (g[f].mean() + 1.0)) if f.sum() > 500 else 0.0   # relative to brightness
m = pd.read_csv(C / "meta.csv")
with Pool(16) as p: e = p.map(energy, m["row"].tolist(), chunksize=64)
m["detail_energy"] = e
m[["image_id", "row", "split", "grade", "quality_decision", "quality_score", "q_gradability", "detail_energy"]].to_csv(A / "detail_energy.csv", index=False)
q = m["detail_energy"].quantile([0.005, 0.01, 0.02, 0.05, 0.5]).round(4).to_dict()
res = {"quantiles": q}
for p_ in (0.005, 0.01, 0.02):
    lo = m[m.detail_energy <= m.detail_energy.quantile(p_)]
    res[f"lowest_{p_}"] = {"n": len(lo), "a1_decision": lo.quality_decision.value_counts().to_dict(),
                          "grades": lo.grade.value_counts().sort_index().to_dict()}
print(json.dumps(res, indent=1, default=str))
tr = m[m.split == "train"].sort_values("detail_energy")
picks = [tr.iloc[int(i)] for i in np.linspace(0, int(0.03 * len(tr)), 12)]
tiles = []
for row in picks:
    t = cv2.resize(cv2.imread(str(C / "images" / f"{int(row.row)}.jpg")), (220, 220))
    cv2.putText(t, f"{row.detail_energy:.3f} g{row.grade} {row.quality_decision[:3]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(t)
cv2.imwrite(str(A / "lowest_detail_train.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]))
