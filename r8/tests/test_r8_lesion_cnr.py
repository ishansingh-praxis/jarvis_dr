"""Lesion visibility per preprocessing on DDR-val (expert masks): CNR = |mean(lesion) - mean(ring)| / std(ring),
on the green-equivalent luminance (mean of channels), per lesion type. Higher = more visible."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import preprocess
L = Path("/home/retfound-laft-xai-dr/outputs/r8/lesion")
X = np.load(L / "ddr_val_x.npy", mmap_mode="r"); Y = np.load(L / "ddr_val_y.npy", mmap_mode="r"); Fm = np.load(L / "ddr_val_fov.npy", mmap_mode="r")
ref = json.loads(Path(sys.argv[1]).read_text())
modes = ("raw", "colornorm", "graham_original", "graham", "masked_local_norm"); les = ("MA", "HE", "EX", "SE")
cnr = {m: {l: [] for l in les} for m in modes}
rng = np.random.default_rng(0)
for i in rng.choice(len(X), min(60, len(X)), replace=False):
    if not Y[i].any(): continue
    b, f = np.asarray(X[i]), np.asarray(Fm[i])
    for m in modes:
        p = preprocess(b, f, m, ref).astype(np.float32).mean(2)
        for k, l in enumerate(les):
            msk = Y[i, k] > 0
            if msk.sum() < 3: continue
            ring = (cv2.dilate(msk.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~msk & (f > 0)
            if ring.sum() < 20: continue
            cnr[m][l].append(abs(p[msk].mean() - p[ring].mean()) / (p[ring].std() + 1e-3))
tab = {m: {l: round(float(np.median(v)), 3) for l, v in d.items()} for m, d in cnr.items()}
for m in modes: tab[m]["n_images_MA"] = len(cnr[m]["MA"])
print(json.dumps(tab, indent=1))
