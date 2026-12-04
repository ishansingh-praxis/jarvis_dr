"""R8 cache integrity: same images, grades and split as the source labels + frozen split; every file readable."""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
R = Path("/home/retfound-laft-xai-dr")
c = R / "data/cache_r8/eyepacs"
m = pd.read_csv(c / "meta.csv")
lab = pd.read_csv(R / "data/raw/eyepacs-hi/trainLabels.csv").rename(columns={"image": "image_id", "level": "grade_src"})
split = json.loads((R / "data/split.json").read_text())
out = {"n_meta": len(m), "n_labels_csv": len(lab), "failed": len(json.loads((c / "failed.json").read_text()))}
j = m.merge(lab, on="image_id", how="left")
out["grade_mismatch"] = int((j["grade"] != j["grade_src"]).sum())
out["split_mismatch"] = int((m["patient_id"].astype(str).map(split) != m["split"]).sum())
out["split_counts"] = m["split"].value_counts().to_dict()
out["patients_in_two_splits"] = int((m.groupby("patient_id")["split"].nunique() > 1).sum())
out["cache_idx_is_position"] = bool((m["cache_idx"].to_numpy() == np.arange(len(m))).all())
miss, bad, fovfrac = 0, 0, []
for r in m["row"].sample(800, random_state=0):
    a = cv2.imread(str(c / "images" / f"{r}.jpg")); f = cv2.imread(str(c / "fov" / f"{r}.png"), 0)
    if a is None or f is None: miss += 1; continue
    if a.shape != (1024, 1024, 3): bad += 1
    fovfrac.append((f > 0).mean())
out["sample_unreadable"] = miss; out["sample_wrong_shape"] = bad
out["fov_fraction_p1_p50"] = [round(float(np.percentile(fovfrac, 1)), 3), round(float(np.median(fovfrac)), 3)]
out["n_image_files"] = sum(1 for _ in (c / "images").iterdir())
out["anatomy_shape"] = list(np.load(c / "anatomy.npy", mmap_mode="r").shape)
ok = (out["grade_mismatch"] == 0 and out["split_mismatch"] == 0 and out["patients_in_two_splits"] == 0
      and out["cache_idx_is_position"] and miss == 0 and bad == 0 and out["n_image_files"] == len(m))
out["PASSED"] = bool(ok)
print(json.dumps(out, indent=1))
