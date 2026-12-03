#!/usr/bin/env python3
"""R8 lesion-feature baseline (CPU): how much DR grade is explained by the segmenter's lesion maps + image quality alone?
Features per image (from lesions.npy at the segmenter's DDR-val thresholds, and meta.csv): for MA, HE, EX_H, EX_S:
burden (mean prob), peak prob, area above threshold, number of connected blobs; + 5 quality axes, gradability, detail energy.
Model: histogram gradient boosting (5 classes), class-balanced; fitted on TRAIN, decoded with expected-grade cut-offs fitted on
TRAIN out-of-fold predictions, scored on VALIDATION. Test/externals are scored once later with all models (--score-all).
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, roc_auc_score
R = Path("/home/retfound-laft-xai-dr"); THR = json.loads((R / "outputs/r8/lesion/segmenter_test.json").read_text())["classes"]
T = [THR[k]["threshold"] for k in ("MA", "HE", "EX", "SE")]

def feats_for(cache):
    m = pd.read_csv(cache / "meta.csv"); L = np.load(cache / "lesions.npy", mmap_mode="r")
    F = np.zeros((len(m), 16), np.float32)
    for i in range(len(m)):
        l = np.asarray(L[i, :4]).astype(np.float32) / 255
        for k in range(4):
            b = (l[k] >= T[k]).astype(np.uint8)
            F[i, 4 * k:4 * k + 4] = [l[k].mean(), l[k].max(), b.mean(), cv2.connectedComponents(b)[0] - 1]
    q = m[["q_quality", "q_domain", "q_lesion", "q_blur", "q_illumination", "q_gradability"]].to_numpy(np.float32)
    X = np.hstack([F, q]); names = [f"{l}_{s}" for l in ("MA", "HE", "EX_H", "EX_S") for s in ("burden", "peak", "area", "blobs")] + \
        ["q_quality", "q_domain", "q_lesion", "q_blur", "q_illumination", "q_gradability"]
    return m, X, names

def cuts_fit(e, y):
    c = np.array([0.5, 1.5, 2.5, 3.5]); sc = lambda c: 0.6 * cohen_kappa_score(y, np.digitize(e, c), weights="quadratic") + 0.4 * f1_score(y, np.digitize(e, c), average="macro")
    for _ in range(3):
        for i in range(4):
            lo = c[i - 1] + .02 if i else -0.5; hi = c[i + 1] - .02 if i < 3 else 4.5
            g = np.linspace(max(lo, c[i] - .6), min(hi, c[i] + .6), 49); c[i] = max(g, key=lambda v: sc(np.r_[c[:i], v, c[i + 1:]]))
    return c

def score(y, P, c):
    e = P @ np.arange(5); p = np.digitize(e, c); q = cohen_kappa_score(y, p, weights="quadratic"); f = f1_score(y, p, average="macro")
    return {"balanced": 0.6 * q + 0.4 * f, "qwk": q, "f1": f, "acc": float((p == y).mean()),
            "recall": recall_score(y, p, average=None, labels=range(5)).round(3).tolist(),
            "auc_referable": roc_auc_score(y >= 2, P[:, 2:].sum(1)), "auc_g1_vs_g0": roc_auc_score(y[y <= 1] == 1, P[y <= 1, 1])}

def extract_all():
    """Features for every R8 cohort, saved for the single final scoring (no model fitting, no scoring)."""
    out = R / "outputs/r8/baselines"; out.mkdir(parents=True, exist_ok=True)
    for c in ("eyepacs", "messidor2", "idrid", "fdr26"):
        m, X, names = feats_for(R / "data/cache_r8" / c)
        if c == "eyepacs":
            de = pd.read_csv(R / "outputs/r8/audit/detail_energy.csv").set_index("image_id")["detail_energy"]
        else:
            de = pd.read_csv(R / "outputs/r8/audit" / f"detail_energy_{c}.csv").set_index("image_id")["detail_energy"]
        X = np.hstack([X, m["image_id"].map(de).to_numpy(np.float32)[:, None]])
        np.savez_compressed(out / f"features_{c}.npz", X=X, y=m["grade"].to_numpy(), image_id=m["image_id"].astype(str).to_numpy(),
                            patient_id=m["patient_id"].astype(str).to_numpy(), split=m["split"].astype(str).to_numpy(),
                            names=np.array(names + ["detail_energy"]))
        print(f"[features] {c}: {X.shape}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-all", action="store_true")
    ap.add_argument("--extract-all", action="store_true"); a = ap.parse_args()
    if a.extract_all:
        return extract_all()
    out = R / "outputs/r8/baselines"; m, X, names = feats_for(R / "data/cache_r8/eyepacs")
    de = pd.read_csv(R / "outputs/r8/audit/detail_energy.csv").set_index("image_id")["detail_energy"]
    X = np.hstack([X, m["image_id"].map(de).to_numpy(np.float32)[:, None]]); names.append("detail_energy")
    y = m["grade"].to_numpy(); tr = (m.split == "train").to_numpy(); va = (m.split == "val").to_numpy()
    cw = 1 / np.bincount(y[tr]); sw = cw[y[tr]] ** 0.5                                   # sqrt-balanced, like R8's moderate sampling
    mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=101)
    oof = np.zeros((tr.sum(), 5))
    for k, (i, j) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=101).split(X[tr], y[tr], m.patient_id[tr])):
        clf = mk().fit(X[tr][i], y[tr][i], sample_weight=sw[i]); oof[j] = clf.predict_proba(X[tr][j])
    c = cuts_fit(oof @ np.arange(5), y[tr])
    clf = mk().fit(X[tr], y[tr], sample_weight=sw)
    res = {"features": names, "cutoffs_fitted_on": "train out-of-fold", "cutoffs": c.round(3).tolist(),
           "train_oof": score(y[tr], oof, c), "val": score(y[va], clf.predict_proba(X[va]), c)}
    import pickle; pickle.dump({"clf": clf, "cuts": c, "names": names}, open(out / "lesion_feature_gbm.pkl", "wb"))
    (out / "lesion_feature_baseline_val.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: res[k] for k in ("train_oof", "val")}, indent=1, default=float))


if __name__ == "__main__":
    main()
