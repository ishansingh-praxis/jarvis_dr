#!/usr/bin/env python3
"""R8 P6 - choose the preprocessing from the screening runs, on VALIDATION only.

Each screening run is the same short fine-tune (stages 2,3,3 epochs, 6,000 images/epoch) with a
different preprocessing. The score of a run is the mean balanced validation score
(0.6*QWK + 0.4*macro F1) of its last 3 epochs - a 3-epoch mean, not the single best epoch, so one
lucky epoch cannot decide. If two runs are within 0.003, the simpler preprocessing wins
(raw < rmln_g < rmln_lc): an extra step must earn its place.
"""
import argparse
import json
from pathlib import Path

ORDER = ["raw", "rmln_g", "rmln_lc"]
ap = argparse.ArgumentParser()
ap.add_argument("--screen", type=Path, required=True)
a = ap.parse_args()
res = {}
for m in ORDER:
    h = json.loads((a.screen / f"screen_{m}" / "history.json").read_text())
    last = [r["selection_score"] for r in h][-3:]
    res[m] = {"last3_mean": sum(last) / len(last), "best_epoch_score": max(r["selection_score"] for r in h),
              "last_recall": [round(h[-1][f"val_recall_grade_{g}"], 3) for g in range(5)],
              "last_qwk": h[-1]["val_quadratic_weighted_kappa"], "last_f1": h[-1]["val_f1_macro"]}
best = max(res, key=lambda m: res[m]["last3_mean"])
for m in ORDER:                                   # simplest option within 0.003 of the best
    if res[best]["last3_mean"] - res[m]["last3_mean"] <= 0.003:
        best = m
        break
out = {"r8_preproc": best, "rule": "max mean validation score of the last 3 screening epochs; "
       "ties within 0.003 go to the simpler preprocessing", "runs": res}
(a.screen / "choice.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
