"""Rim artefact: |mean(output in the outer band of the field) - mean(interior)| / std(interior). Lower = no halo."""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import preprocess
c = Path(sys.argv[1]); m = pd.read_csv(c / "meta.csv").sample(40, random_state=2)
modes = ("raw", "graham_original", "graham", "masked_local_norm"); out = {k: [] for k in modes}
for r in m["row"]:
    b = cv2.imread(str(c / "images" / f"{r}.jpg")); f = (cv2.imread(str(c / "fov" / f"{r}.png"), 0) > 0).astype(np.uint8)
    e1 = cv2.erode(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))      # inside the 3% trim
    e2 = cv2.erode(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121)))
    band = (e1 > 0) & (e2 == 0); inner = cv2.erode(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (301, 301))) > 0
    for k in modes:
        p = preprocess(b, f, k, None).astype(np.float32).mean(2)
        out[k].append(abs(p[band].mean() - p[inner].mean()) / (p[inner].std() + 1e-3))
print(json.dumps({k: round(float(np.median(v)), 3) for k, v in out.items()}, indent=1))
