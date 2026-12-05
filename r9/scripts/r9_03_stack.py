#!/usr/bin/env python3
"""R9 post-hoc: cross-run ensemble + stacking on saved predictions (CPU only, no retraining).

Approved 5 Dec 2026. Reads the 6-view-TTA prediction files written by 04_evaluate.py (one directory per model) and
the 23 lesion/quality features (outputs/r8/baselines/features_*.npz). Variants, all decoded to a grade the same way
(expected grade -> 4 cut-offs), once per OBJECTIVE (5 Dec: user asked for accuracy and QWK designs too):
  @bal  cut-offs (and fellow weight) maximise 0.6*QWK + 0.4*macro-F1 (the study's primary score)
  @qwk  ... maximise quadratic weighted kappa
  @acc  ... maximise accuracy (expect G1-G4 recall to drop: G0 is ~73 % of EyePACS)

  decode_<M>   model M alone: vector temperature + fellow-eye blend (the r8_09_decode recipe)
  avg          mean class probabilities of all models, then the same decode
  stack_lr     multinomial logistic regression on [log-probs of every model, the fellow eye's log-probs,
               23 lesion features, the fellow eye's lesion features, missing-fellow flag]
  stack_gbm    histogram gradient boosting on the same inputs

HONEST SCORE: 5-fold PATIENT-grouped cross-validation on EyePACS validation. In each outer fold everything
(temperature, fellow weight, stacker, cut-offs) is fitted on the 4 training folds only - the cut-offs on
inner out-of-fold scores - and scored on the held-out fold. The variant is SELECTED on this number only, separately for each objective.
Then every variant is refitted on all validation and applied unchanged to the internal test and the external
cohorts (never trained on); patient-bootstrap 95% CIs and a paired delta (in that objective's metric) vs the first model's decode @ the same
objective. Per-grade recall is always reported.

    python r9/scripts/r9_03_stack.py --model R9=outputs/r9/ensemble --model R8=outputs/r8/seed101 \
        --out outputs/r9/stack
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dr import stats as S  # noqa: E402
from r8_09_decode import fit_vector_temperature, apply_vt, bal  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "outputs" / "r8" / "baselines"
G = np.arange(5)
OBJ = {"bal": bal,
       "qwk": lambda y, p: cohen_kappa_score(y, p, weights="quadratic"),
       "acc": lambda y, p: float((np.asarray(y) == np.asarray(p)).mean())}
OBJ_W = {"bal": lambda y, p, w: 0.6 * S.qwk(y, p, w) + 0.4 * S.macro_f1(y, p, w), "qwk": S.qwk, "acc": S.accuracy}
METRIC_KEY = {"bal": "balanced", "qwk": "qwk", "acc": "acc"}


def fit_cuts(e, y, obj):
    """Coordinate search of the 4 cut-offs on the expected grade (same search as r8_09, any objective)."""
    f = OBJ[obj]
    c = np.array([0.5, 1.5, 2.5, 3.5])
    for _ in range(3):
        for i in range(4):
            lo = c[i - 1] + .02 if i else -0.5; hi = c[i + 1] - .02 if i < 3 else 4.5
            g = np.linspace(max(lo, c[i] - .6), min(hi, c[i] + .6), 49)
            c[i] = max(g, key=lambda v: f(y, np.digitize(e, np.r_[c[:i], v, c[i + 1:]])))
    return c
COHORTS = {"validation": ("predictions_val_tta.npz", "eyepacs"), "internal": ("predictions_test_tta.npz", "eyepacs"),
           "messidor2": ("predictions_test_tta_messidor2.npz", "messidor2"), "idrid": ("predictions_test_tta_idrid.npz", "idrid"),
           "fdr26": ("predictions_test_tta_external.npz", "fdr26")}


# ----------------------------------------------------------------------------------------------- data
def load_cohort(models: dict[str, Path], fn: str, feat_name: str):
    """Align every model's probabilities and the lesion features on the first model's image order."""
    zs = {m: np.load(d / fn, allow_pickle=True) for m, d in models.items()}
    ref = next(iter(zs.values()))
    ids = ref["image_id"].astype(str)
    P = {}
    for m, z in zs.items():
        pos = {x: i for i, x in enumerate(z["image_id"].astype(str))}
        if set(pos) != set(ids):
            raise SystemExit(f"{fn}: {m} was evaluated on different images")
        o = np.array([pos[x] for x in ids])
        if not np.array_equal(z["y"][o], ref["y"]):
            raise SystemExit(f"{fn}: labels disagree for {m}")
        P[m] = np.clip(z["probs"][o].astype(np.float64), 1e-8, 1)
    F = np.load(FEAT / f"features_{feat_name}.npz", allow_pickle=True)
    fpos = {x: i for i, x in enumerate(F["image_id"].astype(str))}
    have = np.array([x in fpos for x in ids])
    X = np.zeros((len(ids), F["X"].shape[1]))
    X[have] = F["X"][[fpos[x] for x in ids[have]]]
    pid = ref["patient_id"].astype(str)
    return {"y": ref["y"].astype(int), "ids": ids, "pid": pid, "P": P, "les": X, "les_ok": have,
            "fellow": fellow_index(pid)}


def fellow_index(pid: np.ndarray) -> np.ndarray:
    """Index of the other image of the same patient when the patient has exactly 2 images, else -1."""
    out = np.full(len(pid), -1)
    order = np.argsort(pid, kind="stable")
    sp = pid[order]
    starts = np.r_[0, np.flatnonzero(sp[1:] != sp[:-1]) + 1, len(sp)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a == 2:
            i, j = order[a], order[a + 1]
            out[i], out[j] = j, i
    return out


def subset(D, idx):
    """Rows idx of a cohort; fellow links that leave the subset become -1 (no leakage across folds)."""
    remap = np.full(len(D["y"]), -1); remap[idx] = np.arange(len(idx))
    fl = D["fellow"][idx]
    fl = np.where(fl >= 0, remap[np.maximum(fl, 0)], -1)
    return {"y": D["y"][idx], "ids": D["ids"][idx], "pid": D["pid"][idx], "P": {m: p[idx] for m, p in D["P"].items()},
            "les": D["les"][idx], "les_ok": D["les_ok"][idx], "fellow": fl}


def stack_X(D, models: list[str]) -> np.ndarray:
    fl = D["fellow"]; has = fl >= 0; j = np.maximum(fl, 0)
    cols = []
    for m in models:
        lp = np.log(D["P"][m])
        cols += [lp, np.where(has[:, None], lp[j], lp)]
    les = np.log1p(np.abs(D["les"])) * np.sign(D["les"])
    cols += [les, np.where(has[:, None], les[j], les), has[:, None].astype(float), D["les_ok"][:, None].astype(float)]
    return np.hstack(cols)


# ------------------------------------------------------------------------------------------- learners
class DecodeOne:
    """r8_09 recipe on one probability matrix: vector temperature, fellow blend weight, then cut-offs."""
    def __init__(self, key, obj="bal"):
        self.key, self.obj = key, obj

    def _probs(self, D):
        return np.mean([D["P"][m] for m in self.key], 0) if isinstance(self.key, tuple) else D["P"][self.key]

    def fit(self, D):
        p = self._probs(D)
        self.a, self.b = fit_vector_temperature(np.log(p), D["y"])
        e = apply_vt(p, self.a, self.b) @ G
        best = None
        for w in np.round(np.arange(0, 0.61, 0.05), 2):
            eb = self._blend(e, D["fellow"], w)
            c = fit_cuts(eb, D["y"], self.obj); s = OBJ[self.obj](D["y"], np.digitize(eb, c))
            if best is None or s > best[0] + 1e-9:
                best = (s, w, c)
        _, self.w, self.cuts = best
        return self

    @staticmethod
    def _blend(e, fl, w):
        return np.where(fl >= 0, (1 - w) * e + w * e[np.maximum(fl, 0)], e)

    def score(self, D):
        P = apply_vt(self._probs(D), self.a, self.b)
        return self._blend(P @ G, D["fellow"], self.w), P

    def predict(self, D):
        e, P = self.score(D)
        return np.digitize(e, self.cuts), e, P


class Stacker:
    def __init__(self, kind, models, obj="bal"):
        self.kind, self.models, self.obj = kind, models, obj

    def _new(self):
        if self.kind == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced"))
        return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=30,
                                              l2_regularization=1.0, class_weight="balanced", random_state=101)

    def fit(self, D):
        X, y = stack_X(D, self.models), D["y"]
        # cut-offs from INNER out-of-fold expected grades (no in-sample optimism)
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(4).split(X, y, D["pid"]):
            oof[te] = self._new().fit(X[tr], y[tr]).predict_proba(X[te]) @ G
        self.cuts = fit_cuts(oof, y, self.obj)
        self.clf = self._new().fit(X, y)
        return self

    def predict(self, D):
        P = self.clf.predict_proba(stack_X(D, self.models)); e = P @ G
        return np.digitize(e, self.cuts), e, P


# ------------------------------------------------------------------------------------------- scoring
def metrics(y, pred, P):
    out = {"balanced": float(bal(y, pred)), "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
           "f1": float(f1_score(y, pred, average="macro", labels=list(range(5)), zero_division=0)),
           "acc": float((pred == y).mean()),
           "recall": [float((pred[y == g] == g).mean()) if (y == g).any() else None for g in range(5)]}
    yb = (y >= 2).astype(int)
    out["auc_referable"] = float(roc_auc_score(yb, P[:, 2:].sum(1))) if 0 < yb.sum() < len(yb) else None
    return out


def honest_cv(D, make, folds=5, seed=101):
    """Outer patient-grouped CV on validation; returns held-out predictions for every image."""
    upid = np.unique(D["pid"]); rs = np.random.default_rng(seed); rs.shuffle(upid)
    fold_of = {p: i % folds for i, p in enumerate(upid)}
    f = np.array([fold_of[p] for p in D["pid"]])
    pred = np.zeros(len(D["y"]), int); P = np.zeros((len(D["y"]), 5))
    for k in range(folds):
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        mdl = make().fit(subset(D, tr))
        pk, _, Pk = mdl.predict(subset(D, te))
        pred[te], P[te] = pk, Pk
    return pred, P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=prediction_dir; the first is the reference")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--variants", default="decode,avg,stack_lr,stack_gbm")
    ap.add_argument("--objectives", default="bal,qwk,acc", help="bal = 0.6 QWK + 0.4 F1, qwk, acc")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    models = {k: ROOT / v if not Path(v).is_absolute() else Path(v) for k, v in (s.split("=", 1) for s in a.model)}
    names = list(models); ref = names[0]
    want = a.variants.split(",")

    objs = a.objectives.split(",")
    makers = {}   # name -> (factory, objective)
    for ob in objs:
        if "decode" in want:
            for m in names:
                makers[f"decode_{m}@{ob}"] = (lambda m=m, ob=ob: DecodeOne(m, ob), ob)
        if "avg" in want and len(names) > 1:
            makers["avg_" + "+".join(names) + f"@{ob}"] = (lambda ob=ob: DecodeOne(tuple(names), ob), ob)
        for kind in ("lr", "gbm"):
            if f"stack_{kind}" in want:
                makers[f"stack_{kind}_{ref}@{ob}"] = (lambda kind=kind, ob=ob: Stacker(kind, [ref], ob), ob)
                if len(names) > 1:
                    makers[f"stack_{kind}_" + "+".join(names) + f"@{ob}"] = (lambda kind=kind, ob=ob: Stacker(kind, names, ob), ob)

    V = load_cohort(models, *COHORTS["validation"])
    print(f"[val] n={len(V['y'])} fellow pairs {(V['fellow'] >= 0).sum()} lesion features {V['les_ok'].mean():.1%}", flush=True)
    res = {"models": {k: str(v) for k, v in models.items()}, "protocol": __doc__.split("HONEST SCORE:")[1].split("\n\n")[0].strip(),
           "validation_heldout_5fold": {}, "cohorts": {}}
    for nm, (mk, ob) in makers.items():
        pred, P = honest_cv(V, mk)
        r = metrics(V["y"], pred, P); r["objective"] = ob; res["validation_heldout_5fold"][nm] = r
        print(f"[val held-out] {nm:<34} balanced {r['balanced']:.4f} QWK {r['qwk']:.4f} F1 {r['f1']:.4f} acc {r['acc']:.4f} "
              f"recall {[round(x, 3) for x in r['recall']]}", flush=True)
    H = res["validation_heldout_5fold"]; res["selected_on_validation"] = {}
    for ob in objs:
        base = f"decode_{ref}@{ob}"; k = METRIC_KEY[ob]
        cands = [n for n in H if H[n]["objective"] == ob]
        best = max(cands, key=lambda n: H[n][k])
        res["selected_on_validation"][ob] = {"variant": best, "metric": k, "heldout_val": H[best][k],
                                             "baseline": base, "gain_vs_baseline": H[best][k] - H[base][k]}
        print(f"[select @{ob}] {best} (held-out val {k} {H[best][k]:.4f}, {H[best][k] - H[base][k]:+.4f} vs {base})", flush=True)

    fitted = {nm: mk().fit(V) for nm, (mk, ob) in makers.items()}
    for coh, (fn, feat) in COHORTS.items():
        if coh == "validation" or not all((d / fn).exists() for d in models.values()):
            continue
        D = load_cohort(models, fn, feat)
        out = {"n": int(len(D["y"])), "fellow_pairs": int((D["fellow"] >= 0).sum()), "lesion_features": float(D["les_ok"].mean())}
        preds = {nm: f.predict(D) for nm, f in fitted.items()}
        for nm, (p, e, P) in preds.items():
            ob = makers[nm][1]; base = f"decode_{ref}@{ob}"; mw = OBJ_W[ob]
            r = metrics(D["y"], p, P); r["objective"] = ob
            r["objective_ci"] = S.cluster_bootstrap(mw, D["pid"], D["y"], p, n_boot=a.n_boot)
            if nm != base:
                r["delta_vs_" + base] = S.paired_cluster_bootstrap_delta(mw, D["pid"], D["y"], p, preds[base][0], n_boot=a.n_boot)
            out[nm] = r
            np.savez_compressed(a.out / f"pred_{coh}_{nm.replace('@', '_')}.npz", y=D["y"], image_id=D["ids"], patient_id=D["pid"],
                                pred=p, e=e.astype(np.float32), probs=P.astype(np.float32))
            d = r.get("delta_vs_" + base, {}); ci = r["objective_ci"]
            print(f"[{coh}] {nm:<34} balanced {r['balanced']:.4f} QWK {r['qwk']:.4f} F1 {r['f1']:.4f} acc {r['acc']:.4f} "
                  f"| {METRIC_KEY[ob]} CI [{ci['lo']:.3f}-{ci['hi']:.3f}] recall {[round(x, 3) if x is not None else None for x in r['recall']]}"
                  + (f" | delta {d.get('delta', float('nan')):+.4f} p={d.get('p', float('nan')):.3f}" if d else ""), flush=True)
        res["cohorts"][coh] = out
    (a.out / "stack_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"[done] {a.out / 'stack_results.json'}")


if __name__ == "__main__":
    main()
