#!/usr/bin/env python3
"""R8 early preprocessing evidence on CPU (supporting only - the GPU screen decides).

Frozen RETFound (CFP) global CLS features at 224 px for a fixed subset (4,000 train / 2,000 validation images, the same
images for every preprocessing), one class-balanced logistic regression per preprocessing, scored on validation with
threshold-free measures (macro one-vs-rest AUC, referable AUC, G1-vs-G0 AUC) and QWK after train-fitted cut-offs.
Caveat: MAE features probe poorly by construction (He et al. 2022), so absolute numbers are low; only the ranking of the
preprocessings is of interest.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.config import default_config  # noqa: E402
from dr.data.r8_cache import open_cache  # noqa: E402
from dr.modules.a4_backbone_lora import RETFoundPlusBackbone  # noqa: E402

R = Path(__file__).resolve().parents[2]
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1); STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def subset(ds, n, rng):
    y = ds.labels(); idx = ds.idx
    pick = []
    for g in range(5):                       # stratified, keeps every grade represented
        gi = idx[y == g]; k = max(1, int(round(n * len(gi) / len(idx))))
        pick += list(rng.choice(gi, min(k, len(gi)), replace=False))
    return np.array(sorted(pick))


@torch.no_grad()
def feats(bb, ds, rows, bs=16):
    X, Y = [], []
    for s in range(0, len(rows), bs):
        its = [ds.item(int(j)) for j in rows[s:s + bs]]
        x = torch.tensor(np.stack([i["image"] for i in its]))
        _, cls, _ = bb._encode((x - MEAN) / STD)
        X.append(cls.float().numpy()); Y += [i["grade"] for i in its]
    return np.concatenate(X), np.array(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="raw,rmln_g,rmln_lc")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    out = R / "outputs/r8/screen_cpu"; out.mkdir(parents=True, exist_ok=True)
    cfg = default_config(); cfg.preproc.global_size = 224; cfg.preproc.n_crops = 1; cfg.preproc.crop_input = 64
    cfg.backbone.retfound_ckpt = str(R / "data/checkpoints/RETFound_MAE/pytorch_model.bin")
    bb = RETFoundPlusBackbone(cfg.backbone, 224).eval()
    for p in bb.parameters():
        p.requires_grad = False
    rng = np.random.default_rng(101); res = {}
    base_tr = open_cache(R / "data/cache_r8/eyepacs", "train", cfg=cfg); base_va = open_cache(R / "data/cache_r8/eyepacs", "val", cfg=cfg)
    rtr, rva = subset(base_tr, a.n_train, rng), subset(base_va, a.n_val, rng)
    for mode in a.modes.split(","):
        t0 = time.time(); cfg.preproc.r8_preproc = mode
        tr = open_cache(R / "data/cache_r8/eyepacs", "train", cfg=cfg); va = open_cache(R / "data/cache_r8/eyepacs", "val", cfg=cfg)
        Xtr, ytr = feats(bb, tr, rtr); Xva, yva = feats(bb, va, rva)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        P = np.zeros((len(yva), 5)); P[:, clf.classes_] = clf.predict_proba(Xva)
        Ptr = np.zeros((len(ytr), 5)); Ptr[:, clf.classes_] = clf.predict_proba(Xtr)
        e_tr, e_va = Ptr @ np.arange(5), P @ np.arange(5)
        cuts = np.quantile(e_tr, np.cumsum(np.bincount(ytr, minlength=5) / len(ytr))[:-1])   # match train grade mix
        res[mode] = {"macro_auc": float(np.mean([roc_auc_score(yva == g, P[:, g]) for g in range(5)])),
                     "auc_referable": float(roc_auc_score(yva >= 2, P[:, 2:].sum(1))),
                     "auc_g1_vs_g0": float(roc_auc_score(yva[yva <= 1] == 1, P[yva <= 1, 1])),
                     "qwk": float(cohen_kappa_score(yva, np.digitize(e_va, cuts), weights="quadratic")),
                     "minutes": round((time.time() - t0) / 60, 1)}
        print(mode, json.dumps(res[mode]), flush=True)
        (out / "cpu_probe_screen.json").write_text(json.dumps({"subset": {"train": len(rtr), "val": len(rva)}, "results": res,
                                                               "note": "supporting evidence only; GPU screen decides"}, indent=1))


if __name__ == "__main__":
    main()
