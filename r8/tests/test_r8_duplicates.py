"""A8b: near-duplicates by retinal DETAIL (Graham-normalised 64x64 inside the field), cosine nearest neighbour."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
C = Path("/home/retfound-laft-xai-dr/data/cache_r8/eyepacs"); OUT = Path("/home/retfound-laft-xai-dr/outputs/r8/tests")
def sig(r):
    b = cv2.resize(cv2.imread(str(C / "images" / f"{r}.jpg")), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    f = cv2.resize(cv2.imread(str(C / "fov" / f"{r}.png"), 0), (256, 256)) > 0
    g = b.mean(2); y = g - cv2.GaussianBlur(g, (0, 0), 8); y[~f] = 0
    v = cv2.resize(y, (64, 64), interpolation=cv2.INTER_AREA).ravel()
    return v / (np.linalg.norm(v) + 1e-6)
m = pd.read_csv(C / "meta.csv")
with Pool(16) as p: X = np.stack(p.map(sig, m["row"].tolist(), chunksize=64))
Z = PCA(128, random_state=0).fit_transform(X); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
d, i = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
sim = 1 - d[:, 1] ** 2 / 2; nn = i[:, 1]
res = {"nn_similarity_percentiles": {p: round(float(np.percentile(sim, p)), 3) for p in (50, 90, 99, 99.9)}}
for thr in (0.95, 0.98, 0.99):
    k = sim >= thr
    a, b = np.where(k)[0], nn[k]
    same_pat = m.patient_id.to_numpy()[a] == m.patient_id.to_numpy()[b]
    cross = m.split.to_numpy()[a] != m.split.to_numpy()[b]
    res[f"pairs_sim>={thr}"] = {"images": int(k.sum()), "same_patient": int(same_pat.sum()),
                                "cross_split_other_patient": int((cross & ~same_pat).sum()),
                                "different_grade": int((m.grade.to_numpy()[a] != m.grade.to_numpy()[b]).sum())}
top = np.argsort(-sim)[:40:2]
pd.DataFrame({"a": m.image_id[top].values, "b": m.image_id.to_numpy()[nn[top]], "sim": sim[top],
              "split_a": m.split[top].values, "split_b": m.split.to_numpy()[nn[top]],
              "grade_a": m.grade[top].values, "grade_b": m.grade.to_numpy()[nn[top]]}).to_csv(OUT / "a8_top_similar_pairs.csv", index=False)
tiles = []
for t in top[:4]:
    tiles.append(np.hstack([cv2.resize(cv2.imread(str(C / "images" / f"{m.row[x]}.jpg")), (300, 300)) for x in (t, nn[t])]))
cv2.imwrite(str(OUT / "a8_top_pairs.jpg"), np.vstack(tiles))
(OUT / "a8_duplicates.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
