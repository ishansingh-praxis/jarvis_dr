"""Relative colour/gamma sensitivity of each preprocessing (scale-free): mean|p(x)-p(shift(x))| / mean|p(x)-mean|.
Several realistic camera shifts; lower = more invariant."""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import preprocess, colour_reference
cache = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
meta = pd.read_csv(cache / "meta.csv")
ref = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else colour_reference(cache, n=200)
rows = meta.sample(min(n, len(meta)), random_state=1)["row"]
shifts = {"warm+gamma0.8": ([0.85, 1.0, 1.15], 0.8), "cool+gamma1.25": ([1.15, 1.0, 0.85], 1.25),
          "dark x0.7": ([0.7, 0.7, 0.7], 1.0), "green-cast": ([0.95, 1.1, 0.95], 1.0)}
modes = ("raw", "colornorm", "graham_original", "graham", "masked_local_norm")
out = {s: {m: [] for m in modes} for s in shifts}
for r in rows:
    b = cv2.imread(str(cache / "images" / f"{r}.jpg")); f = (cv2.imread(str(cache / "fov" / f"{r}.png"), 0) > 0).astype(np.uint8)
    inner = cv2.erode(f, np.ones((61, 61), np.uint8)) > 0
    for s, (g, gam) in shifts.items():
        b2 = (np.clip((b.astype(np.float32) / 255 * np.array(g)) ** gam, 0, 1) * 255).astype(np.uint8); b2[f == 0] = 0
        for m in modes:
            p1 = preprocess(b, f, m, ref).astype(np.float32); p2 = preprocess(b2, f, m, ref).astype(np.float32)
            v1 = p1[inner]; out[s][m].append(float(np.abs(v1 - p2[inner]).mean() / (np.abs(v1 - v1.mean(0)).mean() + 1e-6)))
tab = {s: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for s, d in out.items()}
tab["MEAN"] = {m: round(float(np.mean([tab[s][m] for s in shifts])), 3) for m in modes}
print(json.dumps(tab, indent=1))
