#!/usr/bin/env python3
"""R9 report: every epoch vs R8 (the must-beat gate), rejected attempts, decoded results on all cohorts.

Reads outputs/r9/run (history, rejected_epochs.csv, decode dirs) and outputs/r8/seed101. Writes
outputs/r9/report/R9_report.pdf + .txt + tables/*.csv. Safe to run while training (shows what exists).

    python r9/scripts/r9_02_report.py            # also usable as the epoch watcher: --text-only
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
R8 = ROOT / "outputs" / "r8" / "seed101"
R9 = ROOT / "outputs" / "r9"
COH = [("validation_heldout_2fold", "Validation (held-out half)"), ("validation", "Validation (in-sample decode)"),
       ("internal", "EyePACS test"), ("messidor2", "Messidor-2"), ("idrid_official", "IDRiD official test"),
       ("idrid", "IDRiD 516"), ("fdr26", "FDR26")]


def jl(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def epoch_table(run: Path) -> pd.DataFrame:
    r8 = pd.read_csv(R8 / "history.csv")
    r8 = r8[r8["stage_epoch"] > 0][["stage", "stage_epoch", "selection_score", "val_quadratic_weighted_kappa",
                                     "val_f1_macro"]].rename(columns={"selection_score": "R8", "val_quadratic_weighted_kappa": "R8_qwk",
                                                                      "val_f1_macro": "R8_f1"})
    hp = run / "history.csv"
    if not hp.exists():
        return r8.assign(epoch=np.nan, R9=np.nan, delta=np.nan)
    h = pd.read_csv(hp)
    keep = [c for c in ("epoch", "stage", "stage_epoch", "selection_score", "val_quadratic_weighted_kappa", "val_f1_macro",
                        "r9_gate", "epoch_sec") + tuple(f"val_recall_grade_{g}" for g in range(5)) if c in h.columns]
    h = h[keep].rename(columns={"selection_score": "R9", "val_quadratic_weighted_kappa": "R9_qwk", "val_f1_macro": "R9_f1"})
    t = h.merge(r8, on=["stage", "stage_epoch"], how="outer").sort_values(["epoch"], na_position="last")
    t["delta"] = t["R9"] - t["R8"]
    return t


def dec_row(d: dict | None, key: str):
    if not d or key not in d:
        return None
    x = d[key]
    if key == "validation_heldout_2fold":
        return x["balanced"], x["qwk"], x["f1_macro"], x["recall"], None
    b = x["balanced_point"]
    return b["balanced"]["point"], b["qwk"]["point"], b["f1"]["point"], b["recall"], b.get("auc_referable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=R9 / "run")
    ap.add_argument("--out", type=Path, default=R9 / "report")
    ap.add_argument("--text-only", action="store_true", help="print the epoch table only (epoch watcher)")
    a = ap.parse_args()
    t = epoch_table(a.run)
    rj = pd.read_csv(a.run / "rejected_epochs.csv") if (a.run / "rejected_epochs.csv").exists() else pd.DataFrame()
    fmt = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.4f}"
    lines = ["R9 vs R8 - every epoch (validation selection score 0.6*QWK + 0.4*F1, raw model output)", "",
             f"{'ep':>3} {'stage':<12} {'se':>3} {'R8':>7} {'R9':>7} {'delta':>8}  gate"]
    for r in t.itertuples():
        ep = "" if pd.isna(getattr(r, "epoch", np.nan)) else int(r.epoch)
        lines.append(f"{ep!s:>3} {r.stage:<12} {int(r.stage_epoch):>3} {fmt(r.R8):>7} {fmt(r.R9):>7} "
                     f"{'' if pd.isna(r.delta) else f'{r.delta:+.4f}':>8}  {getattr(r, 'r9_gate', '') if isinstance(getattr(r, 'r9_gate', ''), str) else ''}")
    done = t["R9"].notna().sum() if "R9" in t else 0
    beat = int((t["delta"] > 0).sum()) if "delta" in t else 0
    lines += ["", f"R9 epochs done {done}; beat R8 at the same epoch: {beat}/{done}; rejected attempts logged: {len(rj)}"]
    if a.text_only:
        print("\n".join(lines))
        return

    a.out.mkdir(parents=True, exist_ok=True); (a.out / "tables").mkdir(exist_ok=True)
    t.to_csv(a.out / "tables" / "epochs_r9_vs_r8.csv", index=False)
    decs = {"R9 ensemble (3 snapshots)": jl(R9 / "ensemble" / "decode" / "decoded_results.json"),
            "R9 best.pt": jl(a.run / "snap_best" / "decode" / "decoded_results.json"),
            "R8 seed 101": jl(R9 / "r8_decode_heldout" / "decoded_results.json") or jl(R8 / "decode" / "decoded_results.json")}
    res_rows = []
    for key, label in COH:
        for name, d in decs.items():
            r = dec_row(d, key)
            if r:
                res_rows.append([label, name, f"{r[0]:.3f}", f"{r[1]:.3f}", f"{r[2]:.3f}",
                                 " / ".join(f"{x:.2f}" for x in r[3]), "" if r[4] is None else f"{r[4]:.3f}"])
    hdr = ["Cohort", "Model", "Balanced", "QWK", "F1", "Recall G0/G1/G2/G3/G4", "Ref AUC"]
    with open(a.out / "tables" / "decoded_results.csv", "w", newline="") as f:
        csv.writer(f).writerows([hdr] + res_rows)
    txt = lines + ["", "Decoded results (validation-fitted decoding, same decoder recipe for R8 and R9)", ""]
    txt += [" | ".join(r) for r in [hdr] + res_rows]
    if len(rj):
        txt += ["", "Rejected epoch attempts (below R8 at the same epoch; rolled back and re-run)", rj.to_string(index=False)]
    (a.out / "R9_report.txt").write_text("\n".join(txt))

    import report_common as rc
    from report_common import Doc
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(a.out / "R9_report.pdf") as pdf:
        D = Doc(pdf, f"R9 report - generated {rc.now_ist()}", landscape=True)
        D.band("R9 - fresh 48-epoch run that must beat R8 at every epoch")
        D.new_page(D._band)
        D.title("R9 results vs R8 (seed 101)", "lesion-feature shortcut, both eyes, self-distillation, S4 640 px + weight "
                "averaging, S5 guarded re-balancing")
        D.h1("Every epoch vs R8")
        D.table(["Ep", "Stage", "Stage ep", "R8", "R9", "Delta", "Gate"],
                [[("" if pd.isna(getattr(r, "epoch", np.nan)) else str(int(r.epoch))), r.stage, str(int(r.stage_epoch)),
                  fmt(r.R8), fmt(r.R9), ("" if pd.isna(r.delta) else f"{r.delta:+.4f}"),
                  (getattr(r, "r9_gate", "") if isinstance(getattr(r, "r9_gate", ""), str) else "")] for r in t.itertuples()],
                [0.5, 1.4, 0.7, 0.8, 0.8, 0.8, 2.4], font=6.5)
        D.para(lines[-1], size=8.5)
        if res_rows:
            D.h1("Decoded results, all cohorts")
            D.table(hdr, res_rows, [2.0, 2.0, 0.8, 0.7, 0.7, 2.2, 0.8], font=7)
        if len(rj):
            D.h1("Rejected epoch attempts (kept on record)")
            cols = [c for c in ("stage", "stage_epoch", "attempt", "score", "r8_target", "qwk", "f1_macro") if c in rj.columns]
            D.table(cols, rj[cols].astype(str).values.tolist(), [1.4] + [0.9] * (len(cols) - 1), font=7)
        D.close()
    print("\n".join(lines[-1:]), f"\n[saved] {a.out / 'R9_report.pdf'}")


if __name__ == "__main__":
    main()
