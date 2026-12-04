"""R8 core tests (CPU): label smoothing targets, augmentation geometry, colour invariance."""
import json, sys, tempfile
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.config import default_config
from dr.data.r8_cache import open_cache, preprocess, colour_reference
from dr.modules.a6_ordinal import coral_targets
res = {}

# 1. ordinal label smoothing ------------------------------------------------------------
def soft_targets(y, eps, K=5):
    oh = F.one_hot(y, K).float(); nb = torch.zeros_like(oh)
    nb[:, 1:] += oh[:, :-1]; nb[:, :-1] += oh[:, 1:]
    soft = (1 - eps) * oh + eps * nb / nb.sum(1, keepdim=True).clamp_min(1)
    return soft, 1 - soft.cumsum(1)[:, :-1]
y = torch.arange(5)
s0, t0 = soft_targets(y, 0.0)
assert torch.allclose(t0, coral_targets(y, 5).float()), "eps=0 must equal the hard CORAL targets"
s1, t1 = soft_targets(y, 0.1)
assert torch.allclose(s1.sum(1), torch.ones(5)), "soft labels must sum to 1"
assert (t1[:, 1:] <= t1[:, :-1] + 1e-6).all(), "cumulative targets must be non-increasing"
assert s1[0, 1] > 0.099 and s1[2, 1] > 0.049 and s1[2, 3] > 0.049 and s1[2, 0] == 0, "mass only on adjacent grades"
res["label_smoothing"] = {"grade2_soft": s1[2].tolist(), "grade2_cum_targets": t1[2].tolist()}

# 2. augmentation keeps image / lesion map / anatomy / crop centres aligned ----------------
tmp = Path(tempfile.mkdtemp())
for d in ("images", "fov"): (tmp / d).mkdir()
S, M = 1024, 112
img = np.full((S, S, 3), 90, np.uint8); fov = np.zeros((S, S), np.uint8)
cv2.circle(fov, (S // 2, S // 2), 500, 1, -1); img[fov == 0] = 0
px, py = 700, 300                                     # bright marker off-centre
cv2.circle(img, (px, py), 12, (255, 255, 255), -1)
cv2.imwrite(str(tmp / "images" / "0.jpg"), img); cv2.imwrite(str(tmp / "fov" / "0.png"), fov * 255)
les = np.zeros((1, 6, M, M), np.uint8); les[0, 0, int(py * M / S), int(px * M / S)] = 255
np.save(tmp / "lesions.npy", les); np.save(tmp / "anatomy.npy", np.zeros((1, 5, M, M), np.uint8))
np.save(tmp / "crops.npy", np.tile(np.array([[px, py]], np.float32), (1, 8, 1)))
pd.DataFrame({"row": [0], "cache_idx": [0], "image_id": ["m"], "patient_id": ["m"], "grade": [1], "split": ["train"],
              "q_quality": .8, "q_domain": .8, "q_lesion": .8, "q_blur": .8, "q_illumination": .8}).to_csv(tmp / "meta.csv", index=False)
cfg = default_config(); cfg.preproc.crop_input = 320; cfg.preproc.r8_preproc = "raw"
ds = open_cache(tmp, "train", augment=True, cfg=cfg, seed=0)
errs_map, errs_crop = [], []
for t in range(60):
    it = ds.item(0)
    g = it["image"].mean(0)                           # global 512
    gy, gx = np.unravel_index(np.argmax(cv2.GaussianBlur(g, (0, 0), 3)), g.shape)
    ly, lx = np.unravel_index(np.argmax(cv2.GaussianBlur(it["lesion_masks"][0], (0, 0), 1)), (M, M))
    errs_map.append(np.hypot(gx / 512 - lx / M, gy / 512 - ly / M) * S)       # in 1024-px units
    c = it["crops"][0].mean(0)
    cy, cx = np.unravel_index(np.argmax(cv2.GaussianBlur(c, (0, 0), 3)), c.shape)
    errs_crop.append(np.hypot(cx - 160, cy - 160))   # marker should sit near the crop centre (jitter allowed)
res["augmentation"] = {"marker_vs_lesion_map_px_median": float(np.median(errs_map)), "max": float(np.max(errs_map)),
                       "marker_vs_crop_centre_px_median": float(np.median(errs_crop)), "crop_max": float(np.max(errs_crop))}
assert np.median(errs_map) < 16 and np.max(errs_map) < 30, f"lesion map misaligned: {res['augmentation']}"
assert np.max(errs_crop) < 0.12 * 320 * 1.5 + 10, f"crop centre misaligned: {res['augmentation']}"

# 3. preprocessing invariance to camera colour / gamma ---------------------------------
cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if cache and (cache / "meta.csv").exists():
    ref = colour_reference(cache, n=200) if (pd.read_csv(cache / "meta.csv")["split"] == "train").any() else None
    meta = pd.read_csv(cache / "meta.csv"); meta = meta.sample(min(40, len(meta)), random_state=0)
    out = {m: [] for m in ("raw", "colornorm", "graham", "colornorm_graham")}
    for r in meta["row"]:
        b = cv2.imread(str(cache / "images" / f"{r}.jpg")); f = (cv2.imread(str(cache / "fov" / f"{r}.png"), 0) > 0).astype(np.uint8)
        x = b.astype(np.float32) / 255
        sh = np.clip((x * np.array([0.85, 1.0, 1.15])) ** 1.2, 0, 1)          # cooler/warmer camera + gamma (BGR)
        b2 = (sh * 255).astype(np.uint8); b2[f == 0] = 0
        inner = cv2.erode(f, np.ones((41, 41), np.uint8)) > 0
        for m in out:
            p1 = preprocess(b, f, m, ref).astype(np.float32); p2 = preprocess(b2, f, m, ref).astype(np.float32)
            out[m].append(float(np.abs(p1 - p2)[inner].mean()))
    res["colour_shift_sensitivity_mean_abs_diff"] = {m: round(float(np.mean(v)), 2) for m, v in out.items()}
print(json.dumps(res, indent=1))
print("ALL CORE TESTS PASSED")
