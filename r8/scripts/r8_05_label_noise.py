#!/usr/bin/env python3
"""R8 P5 - R8's own label-noise weights (out-of-fold, no previous model involved).

Why: EyePACS has one grader per image; boundary labels (0/1/2) are noisy and drive both false
positives (0 called 2) and false negatives (2 called 0). Weights from a model's *in-sample*
predictions are biased (the model has memorised its own training labels). R8 therefore uses
out-of-fold (OOF) predictions: frozen RETFound features (global CLS + mean of the lesion-crop
CLS tokens) for every TRAINING image, a 5-fold patient-grouped classifier, and every image is
scored by a model that never saw it.

Weight of a training image (nothing is deleted; weights only scale its sampling):
  * suspect = its OOF probability for the GIVEN grade is in the bottom 10% of its grade AND the
    OOF prediction differs from the given grade by >= 1;
  * suspect and the fellow eye's given grade agrees with the OOF prediction (independent support)
        -> weight 0.4
  * suspect without fellow-eye support -> 0.7
  * A1 'retake' (ungradable) images: x 0.3
  * floor 0.3, everything else 1.0.
Validation and test images are never touched.

    python scripts/r8_05_label_noise.py --cache ../data/cache_r8/eyepacs --out ../outputs/r8/label_noise
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.config import default_config  # noqa: E402
from dr.modules.a4_backbone_lora import RETFoundPlusBackbone  # noqa: E402

_spec = importlib.util.spec_from_file_location("probe", Path(__file__).with_name("13_linear_probe.py"))
probe = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(probe)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--retfound", default=str(Path(__file__).resolve().parents[2] /
                                              "data/checkpoints/RETFound_MAE/pytorch_model.bin"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    cfg = default_config()
    cfg.preproc.global_size = 224
    cfg.preproc.n_crops = 6
    cfg.preproc.crop_input = 224
    cfg.preproc.r8_preproc = "raw"        # RETFound's own input statistics; independent of the P6 choice
    cfg.backbone.retfound_ckpt = a.retfound
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = RETFoundPlusBackbone(cfg.backbone, 224).to(dev).eval()
    for p in bb.parameters():
        p.requires_grad = False
    print(f"[noise] backbone: {bb.status}")

    fpath = a.out / "train_features.npz"
    if fpath.exists() and a.limit is None:
        z = np.load(fpath); X, y = z["X"], z["y"]
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            X, y = probe.extract(bb, a.cache, "train", cfg, dev, a.batch_size, a.limit)
        if a.limit is None:
            np.savez(fpath, X=X, y=y)
    meta = pd.read_csv(a.cache / "meta.csv")
    tr = meta[meta["split"] == "train"].reset_index(drop=True)
    if a.limit:
        tr = tr.iloc[: a.limit].reset_index(drop=True)
    assert len(tr) == len(X) and (tr["grade"].to_numpy() == y).all(), "feature/meta order mismatch"

    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    oof = np.zeros((len(y), 5))
    folds = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=101)
    for k, (i_tr, i_te) in enumerate(folds.split(Xs, y, groups=tr["patient_id"])):
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")
        clf.fit(Xs[i_tr], y[i_tr])
        P = np.zeros((len(i_te), 5)); P[:, clf.classes_] = clf.predict_proba(Xs[i_te])
        oof[i_te] = P
        print(f"[noise] fold {k + 1}/{a.folds} done", flush=True)

    p_given = oof[np.arange(len(y)), y]
    pred = (oof @ np.arange(5)).round().astype(int)
    low = np.zeros(len(y), bool)
    for g in range(5):
        m = y == g
        if m.any():
            low[m] = p_given[m] <= np.quantile(p_given[m], 0.10)
    suspect = low & (np.abs(pred - y) >= 1)
    # fellow eye (same patient, other image) given grade
    fel = tr.groupby("patient_id")["grade"].transform(lambda s: s[::-1].values if len(s) == 2 else s.values)
    has_fel = tr.groupby("patient_id")["grade"].transform("size") == 2
    support = has_fel.to_numpy() & (np.abs(fel.to_numpy() - pred) < np.abs(fel.to_numpy() - y))
    # test A13: the OOF classifier is weak (frozen MAE features, QWK ~0.44), so its disagreement alone is mostly
    # ITS error - down-weight only with strong, independent evidence: OOF confident in another grade
    # (p_pred >= 0.5, p_given <= 0.1) AND the fellow eye's given grade agrees with the OOF prediction
    p_pred = oof[np.arange(len(y)), np.clip(pred, 0, 4)]
    confident = (p_pred >= 0.5) & (p_given <= 0.1) & (np.abs(pred - y) >= 1)
    suspect = confident & support
    w = np.ones(len(y))
    w[suspect] = 0.5
    # ungradable (test A8c): A1 'retake' OR retinal detail energy <= the training split's 0.5% quantile
    # (A1 alone accepted 136 of the 176 lowest-detail images, including blank/blurred photos)
    de_path = Path(__file__).resolve().parents[2] / "outputs/r8/audit/detail_energy.csv"
    de = pd.read_csv(de_path).set_index("image_id")["detail_energy"]
    tr_all = pd.read_csv(de_path)
    thr = float(tr_all[tr_all.split == "train"].detail_energy.quantile(0.005))
    ungradable = (tr["quality_decision"].to_numpy() == "retake") | (tr["image_id"].map(de).to_numpy() <= thr)
    w[ungradable] *= 0.3
    (a.out / "ungradable_rule.json").write_text(json.dumps({"rule": "A1 retake OR detail_energy <= threshold",
        "detail_threshold": thr, "fitted_on": "train split, 0.5% quantile", "n_train_ungradable": int(ungradable.sum())}))
    w = np.maximum(w, 0.3)

    out = pd.DataFrame({"image_id": tr["image_id"], "given": y, "oof_pred": pred,
                        "oof_p_given": p_given.round(4), "suspect": suspect, "fellow_support": support,
                        "weight": w.round(3)})
    out.to_csv(a.out / "noise_weights_r8.csv", index=False)
    out[suspect].sort_values("oof_p_given").to_csv(a.out / "review_queue_r8.csv", index=False)
    from sklearn.metrics import cohen_kappa_score
    summ = {"n_train": int(len(y)), "oof_qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
            "confident_disagreement": int(confident.sum()), "suspect_downweighted_0.5": int(suspect.sum()),
            "ungradable_downweighted": int(ungradable.sum()),
            "weight_counts": {str(k): int(v) for k, v in pd.Series(w.round(2)).value_counts().items()},
            "suspect_by_grade": {int(g): int((suspect & (y == g)).sum()) for g in range(5)}}
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[noise] {json.dumps(summ)}")


if __name__ == "__main__":
    main()
