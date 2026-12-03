#!/usr/bin/env python3
"""R8 P6 decision: final settings from the sensitivity runs (VALIDATION only, rules fixed in advance).

Each run is scored by the mean of its last 3 epochs on: balanced score (0.6*QWK + 0.4*F1), referable-DR AUC and
macro one-vs-rest AUC (threshold-free, so the operating point cannot decide). Baseline = the screening run of the
chosen preprocessing (seed 101). Noise floor = |S0 (same settings, seed 202) - baseline|, at least 0.005 (score) and
0.003 (AUCs).

Rules
  S2 ALPP off  : adopted unless it is worse than the baseline by more than the noise floor on the score
                 (simpler pipeline wins a tie: removes the double enhancement)
  S3 lesion 0.1: adopted only if it beats the baseline by more than the floor on the score and is not worse on AUCs
  S7 lesion off: lesion maps are kept unless switching them off is BETTER by more than the floor (they are also the
                 XAI target); the measured effect is reported either way
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "outputs" / "r8"
choice = json.loads((R / "screen" / "choice.json").read_text())["r8_preproc"]


def m(path: Path) -> dict:
    h = json.loads((path / "history.json").read_text())[-3:]
    return {"score": float(np.mean([r["selection_score"] for r in h])),
            "ref_auc": float(np.mean([r["val_auc_referable_dr"] for r in h])),
            "macro_auc": float(np.mean([r["val_auroc_macro_ovr"] for r in h])),
            "g1_recall": float(np.mean([r["val_recall_grade_1"] for r in h])),
            "g0_recall": float(np.mean([r["val_recall_grade_0"] for r in h]))}


base = m(R / "screen" / f"screen_{choice}")
runs = {k: m(R / "sens" / k) for k in ("s0_seed202", "s2_no_alpp", "s3_lesion0.1", "s7_no_lesion")}
floor = {"score": max(abs(runs["s0_seed202"]["score"] - base["score"]), 0.005),
         "ref_auc": max(abs(runs["s0_seed202"]["ref_auc"] - base["ref_auc"]), 0.003),
         "macro_auc": max(abs(runs["s0_seed202"]["macro_auc"] - base["macro_auc"]), 0.003)}
d = {k: {x: runs[k][x] - base[x] for x in base} for k in runs}

no_alpp = d["s2_no_alpp"]["score"] >= -floor["score"]
lesion_w = 0.1 if (d["s3_lesion0.1"]["score"] > floor["score"] and d["s3_lesion0.1"]["ref_auc"] >= -floor["ref_auc"]
                   and d["s3_lesion0.1"]["macro_auc"] >= -floor["macro_auc"]) else 0.3
lesion_on = not (d["s7_no_lesion"]["score"] > floor["score"])
out = {"r8_preproc": choice, "no_alpp": bool(no_alpp), "lesion_weight": lesion_w, "lesion_on": bool(lesion_on),
       "baseline": base, "noise_floor": floor, "runs": runs, "delta_vs_baseline": d,
       "lesion_maps_effect": ("helps" if d["s7_no_lesion"]["score"] < -floor["score"] else
                              "hurts" if d["s7_no_lesion"]["score"] > floor["score"] else "within noise")}
(R / "sens" / "final_settings.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
