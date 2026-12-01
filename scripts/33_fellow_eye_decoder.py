"""Fellow-eye + threshold decoder, fitted on validation, scored on test.

Each image's expected grade E = sum_g g*p(g) is blended with the expected grade
of the same patient's other eye, F = (1-beta)*E + beta*E_fellow, and cut into
grades by four thresholds. beta and the thresholds are fitted on validation
only (coordinate descent) to maximise the objective - by default the balanced
0.6*QWK + 0.4*macro-F1, so no grade is sacrificed for QWK (a QWK-only fit
collapsed grade-2 recall from 0.51 to 0.28 on seed 1337); the QWK-only fit is
also reported. Test and external are scored with those fixed values. Splits are by patient, so the fellow eye is always in the same split.

    python scripts/33_fellow_eye_decoder.py --val V.npz --test T.npz \
        [--external X.npz] --out decoder.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

G = np.arange(5)


def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def metrics(y, p):
    return {"qwk": qwk(y, p), "accuracy": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "recall_per_grade": [float(np.mean(p[y == g] == g)) if np.any(y == g) else None for g in G],
            "n": int(len(y))}


OBJ = {"w": (0.6, 0.4)}


def objective(y, p):
    wq, wf = OBJ["w"]
    return wq * qwk(y, p) + wf * float(f1_score(y, p, average="macro", labels=G))


def cut(e, th):
    return np.searchsorted(np.sort(th), e)


def fit_thresholds(e, y, init=(0.5, 1.5, 2.5, 3.5)):
    th = np.array(init, float)
    best = objective(y, cut(e, th))
    for _ in range(6):
        for i in range(4):
            base = th[i]
            for d in np.linspace(-0.5, 0.5, 41):
                t = th.copy(); t[i] = base + d
                s = objective(y, cut(e, t))
                if s > best:
                    best, th = s, t
    return np.sort(th)


def fellow(E, pid):
    out = E.copy()
    idx: dict = {}
    for i, p in enumerate(pid):
        idx.setdefault(str(p), []).append(i)
    for ii in idx.values():
        if len(ii) == 2:
            out[ii[0]], out[ii[1]] = E[ii[1]], E[ii[0]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--external", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--w-qwk", type=float, default=0.6,
                    help="weight of QWK in the primary (balanced) objective; macro-F1 gets 1 - this")
    a = ap.parse_args()

    V, T = np.load(a.val, allow_pickle=True), np.load(a.test, allow_pickle=True)
    X = np.load(a.external, allow_pickle=True) if a.external and a.external.exists() else None
    yv, yt = V["y"], T["y"]
    Ev, Et = V["probs"] @ G, T["probs"] @ G
    res = {"fitted_on": str(a.val), "primary": "balanced",
           "test": {"model_decoder": metrics(yt, T["pred"])}}
    if X is not None:
        res["external"] = {"model_decoder": metrics(X["y"], X["pred"])}

    for name, w in (("balanced", (a.w_qwk, 1.0 - a.w_qwk)), ("qwk_only", (1.0, 0.0))):
        OBJ["w"] = w
        th_img = fit_thresholds(Ev, yv)
        best = (-1.0, 0.0, th_img)
        for b in np.linspace(0, 0.6, 13):
            Fv = (1 - b) * Ev + b * fellow(Ev, V["patient_id"])
            t = fit_thresholds(Fv, yv)
            s = objective(yv, cut(Fv, t))
            if s > best[0]:
                best = (s, float(b), t)
        _, beta, th_fe = best
        Ft = (1 - beta) * Et + beta * fellow(Et, T["patient_id"])
        res[name] = {"objective_weights": {"qwk": w[0], "macro_f1": w[1]}, "beta": beta,
                     "thresholds_image": th_img.tolist(), "thresholds_fellow_eye": th_fe.tolist()}
        res["test"][f"{name}_thresholds"] = metrics(yt, cut(Et, th_img))
        res["test"][f"{name}_fellow_eye"] = metrics(yt, cut(Ft, th_fe))
        if X is not None:
            res["external"][f"{name}_thresholds"] = metrics(X["y"], cut(X["probs"] @ G, th_img))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    for k, m in res["test"].items():
        print(f"[decoder] test {k:26s} QWK {m['qwk']:.4f} acc {m['accuracy']:.4f} F1 {m['f1_macro']:.4f} "
              f"recall {[round(r, 2) for r in m['recall_per_grade']]}")
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()
