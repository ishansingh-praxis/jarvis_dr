#!/usr/bin/env python3
"""Step 39 - compare the external cohorts (FDR26, IDRiD grading, Messidor-2 when
present) with the internal EyePACS test, per seed and for the seed ensemble.

Reads only saved predictions (predictions_test_tta[_<tag>].npz from 04_evaluate.py);
no GPU, nothing is fitted. Grades are the pipeline's own CORAL decode of the TTA
probabilities. CIs are patient-level bootstraps (dr.stats.cluster_bootstrap).

    python scripts/39_external_comparison.py --seeds 1337 2024 7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr import stats as S  # noqa: E402
from dr.modules.a6_ordinal import coral_decode_numpy  # noqa: E402

ST = Path(__file__).resolve().parents[1] / "outputs" / "study"
COHORTS = {  # name -> npz suffix, description
    "EyePACS test (internal)": ("", "EyePACS, same domain, single grader"),
    "FDR26": ("_external", "France, ALFEDIAM grades, cropped, no laterality"),
    "IDRiD": ("_idrid", "India, expert ICDR grades, 516 images"),
    "Messidor-2": ("_messidor2", "France, adjudicated ICDR grades (Krause 2018)"),
}


def balanced(y, p, w=None):
    return 0.6 * S.qwk(y, p, w) + 0.4 * S.macro_f1(y, p, w)


def ece(y, probs, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs((pred[bins == b] == y[bins == b]).mean() - conf[bins == b].mean())
                     * (bins == b).mean() for b in range(n_bins) if (bins == b).any()))


def row(cohort, model, y, probs, groups, n_boot):
    pred = coral_decode_numpy(probs)
    ci = {k: S.cluster_bootstrap(f, groups, y, pred, n_boot=n_boot)
          for k, f in (("qwk", S.qwk), ("f1", S.macro_f1), ("balanced", balanced),
                       ("acc", S.accuracy))}
    eg = probs @ np.arange(5)
    r = {"cohort": cohort, "model": model, "n_images": len(y), "n_patients": len(set(groups))}
    for k, v in ci.items():
        r[k], r[f"{k}_lo"], r[f"{k}_hi"] = v["point"], v["lo"], v["hi"]
    for g in range(5):
        m = y == g
        r[f"n_g{g}"] = int(m.sum())
        r[f"recall_g{g}"] = float((pred[m] == g).mean()) if m.any() else np.nan
        r[f"exp_grade_g{g}"] = float(eg[m].mean()) if m.any() else np.nan
    r["min_recall"] = min(r[f"recall_g{g}"] for g in range(5) if r[f"n_g{g}"])
    for name, k in (("auc_referable", 2), ("auc_sight_threat", 3)):
        yb = (y >= k).astype(int)
        r[name] = float(roc_auc_score(yb, probs[:, k:].sum(1))) if 0 < yb.sum() < len(yb) else np.nan
    r["mean_grade_bias"] = float((pred - y).mean())   # <0 = model under-grades
    r["ece_uncalibrated"] = ece(y, probs)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["1337", "2024", "7"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=ST / "external_comparison")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort, (suf, _) in COHORTS.items():
        loaded = {}
        for s in args.seeds:
            f = ST / f"seed{s}" / f"predictions_test_tta{suf}.npz"
            if f.exists():
                z = np.load(f)
                loaded[s] = (z["y"], z["probs"].astype(np.float64), z["patient_id"], z["image_id"])
        if not loaded:
            print(f"[skip] {cohort}: no predictions")
            continue
        for s, (y, P, g, _) in loaded.items():
            rows.append(row(cohort, f"seed {s}", y, P, g, args.n_boot))
            print(f"[ok] {cohort} seed {s}")
        if len(loaded) == len(args.seeds) > 1:
            ids = [v[3] for v in loaded.values()]
            if all((i == ids[0]).all() for i in ids):
                y, _, g, _ = next(iter(loaded.values()))
                P = np.mean([v[1] for v in loaded.values()], 0)
                rows.append(row(cohort, f"{len(loaded)}-seed ensemble", y, P, g, args.n_boot))
                print(f"[ok] {cohort} ensemble")
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "external_comparison.csv", index=False)
    (args.out / "external_comparison.json").write_text(json.dumps(rows, indent=1))

    def ci(r, k):
        return f"{getattr(r, k):.3f} [{getattr(r, k + '_lo'):.3f}–{getattr(r, k + '_hi'):.3f}]"
    md = ["# External cohorts vs internal test", "",
          "Saved TTA predictions, pipeline CORAL decode, nothing refitted. "
          "95% CIs: patient-level bootstrap. Balanced = 0.6·QWK + 0.4·macro F1.", ""]
    for cohort, (_, desc) in COHORTS.items():
        sub = df[df.cohort == cohort]
        if sub.empty:
            md += [f"## {cohort}", "", "_not evaluated (no predictions)_", ""]
            continue
        r0 = sub.iloc[0]
        md += [f"## {cohort} — {desc}", "",
               f"n = {r0.n_images} images, {r0.n_patients} patients; grades G0–G4 = "
               + "/".join(str(int(r0[f'n_g{g}'])) for g in range(5)), "",
               "| model | balanced | QWK | macro F1 | accuracy | ref. AUC | STDR AUC | grade bias | ECE |",
               "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.model} | {ci(r,'balanced')} | {ci(r,'qwk')} | {ci(r,'f1')} | {r.acc:.3f} | "
               f"{r.auc_referable:.3f} | {r.auc_sight_threat:.3f} | {r.mean_grade_bias:+.2f} | "
               f"{r.ece_uncalibrated:.3f} |" for r in sub.itertuples()]
        md += ["", "| model | rec G0 | rec G1 | rec G2 | rec G3 | rec G4 | mean expected grade per true grade G0→G4 |",
               "|---|---|---|---|---|---|---|"]
        md += [f"| {r.model} | " + " | ".join(f"{getattr(r, f'recall_g{g}'):.2f}" for g in range(5))
               + " | " + " / ".join(f"{getattr(r, f'exp_grade_g{g}'):.2f}" for g in range(5)) + " |"
               for r in sub.itertuples()]
        md.append("")
    (args.out / "external_comparison.md").write_text("\n".join(md))
    print(f"[done] -> {args.out}/external_comparison.{{csv,json,md}}")


if __name__ == "__main__":
    main()
