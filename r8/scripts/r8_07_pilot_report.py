#!/usr/bin/env python3
"""R8 pilot go/no-go report (VALIDATION only; rules fixed before the pilot ran, docs/R8_test_plan.md).

GO requires all of:
  G1  best 3-epoch-mean balanced validation score >= 0.629 (R7 seed 7's best over its whole 45-epoch run)
  G2  at the epoch that achieves G1's score: grade-1 recall >= 0.25 AND grade-0 recall >= 0.85
  G3  R8 is ahead of R7 at the same epoch for the majority of epochs >= 8
Alarms (B checks), reported and must be explained if raised:
  B1  NaN / loss up > 20% over 3 epochs      B2  any grade recall = 0 for 3 epochs after stage 2
  B3  lesion term > 40% of the total loss after stage 2, or flat (< 2% change) over 10 epochs
  B4  screening NPV constraint not met after stage 3
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "outputs/r8/pilot/pilot/history.json"
R7 = ROOT / "outputs/study/seed7/history.json"
W = {"ord": 1.0, "hier": 0.5, "bnd": 0.2, "con": 0.1, "les": 0.3, "pa": 0.0, "cbf": 0.3, "dqk": 0.5}

h = json.loads(P.read_text()); r7 = {r["epoch"]: r for r in json.loads(R7.read_text())}
score = [r.get("selection_score_smoothed", float("nan")) for r in h]
raw = [r["selection_score"] for r in h]
best_i = int(np.nanargmax(score)) if np.isfinite(score).any() else int(np.argmax(raw))
b = h[best_i]
rep = {"pilot_epochs": len(h), "best_epoch": b["epoch"], "best_3epoch_mean": score[best_i],
       "best_single_epoch": max(raw), "recall_at_best": [round(b[f"val_recall_grade_{g}"], 3) for g in range(5)],
       "qwk_at_best": b["val_quadratic_weighted_kappa"], "f1_at_best": b["val_f1_macro"]}
rep["G1"] = bool(score[best_i] >= 0.629)
rep["G2"] = bool(b["val_recall_grade_1"] >= 0.25 and b["val_recall_grade_0"] >= 0.85)
ahead = [r["selection_score"] > r7[r["epoch"]]["selection_score"] for r in h if r["epoch"] >= 8 and r["epoch"] in r7]
rep["G3"] = bool(ahead and np.mean(ahead) > 0.5)
rep["vs_R7_same_epoch"] = [(r["epoch"], round(r["selection_score"], 4), round(r7[r["epoch"]]["selection_score"], 4))
                           for r in h if r["epoch"] in r7]
al = []
tl = [r["train_loss"] for r in h]
if any(not np.isfinite(x) for x in tl): al.append("B1 NaN loss")
if any(tl[i + 3] > 1.2 * tl[i] for i in range(len(tl) - 3)): al.append("B1 loss rose >20% over 3 epochs")
late = [r for r in h if r["stage"] not in ("s1_frozen", "s2_lora")]
for g in range(5):
    z = [r[f"val_recall_grade_{g}"] == 0 for r in late]
    if any(all(z[i:i + 3]) for i in range(max(0, len(z) - 2))): al.append(f"B2 grade {g} recall 0 for 3 epochs")
for r in late:
    tot = sum(W[k] * r.get(f"train_{k}", 0.0) for k in W)
    if tot > 0 and W["les"] * r.get("train_les", 0) / tot > 0.40:
        al.append(f"B3 lesion term {W['les'] * r['train_les'] / tot:.0%} of loss at epoch {r['epoch']}"); break
les = [r.get("train_les", 0) for r in h]
if len(les) >= 10 and abs(les[-1] - les[-10]) / max(les[-10], 1e-9) < 0.02: al.append("B3 lesion term flat over 10 epochs")
if any(r["stage"] == "s4_full" and not r.get("val_screen_constraint_met", True) for r in h): al.append("B4 NPV constraint not met in stage 4")
rep["alarms"] = al
rep["GO"] = rep["G1"] and rep["G2"] and rep["G3"]
out = ROOT / "outputs/r8/pilot/pilot_report.json"
out.write_text(json.dumps(rep, indent=1, default=float)); print(json.dumps(rep, indent=1, default=float))
