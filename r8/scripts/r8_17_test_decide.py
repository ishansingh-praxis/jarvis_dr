#!/usr/bin/env python3
"""R8 diagnosis tests -> next R8 recipe (user OK 3 Dec 2026 ~8 PM IST). VALIDATION ONLY.

Runs (outputs/r8/tests/<tag>, all seed 101, seed 101's exact command except the listed changes, 17 epochs):
    testA_lc_noaug    RMLN-LC, robustness augmentation off in stages 1-4
    testB_raw_noaug   raw,     robustness augmentation off in stages 1-4
    testC_<w>_zoom    winner of A/B + 2x magnified crops (--crop-size 160 -> 320) + contrastive loss off
Reference: outputs/r8/seed101_v1_rmlnlc_aug (original R8, stopped at the epoch-16 check) and the old runs.

Metric m = mean over epochs 14-16 of the balanced score 0.6 QWK + 0.4 macro-F1 (the epoch-16 check's window).
Rules (fixed before any result was seen):
    ab     winner = higher m of A and B
    final  adopt C if m_C >= m_winner - 0.005 AND C's grade-1 recall (epochs 14-16 mean) > the winner's
           GO for the 3-seed main run only if the chosen recipe's m > R7 seed 7's m at the same epochs;
           on GO the recipe is written to outputs/r8/sens/final_settings.json (old file kept as a backup).
    python r8/scripts/r8_17_test_decide.py ab       -> prints the winner tag's preprocessing, writes ab_decision.json
    python r8/scripts/r8_17_test_decide.py final    -> exit 0 = GO, exit 3 = NO-GO
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "r8"
T = OUT / "tests"
EP = (14, 15, 16)
MARGIN = 0.005
RUNS = {"testA_lc_noaug": dict(r8_preproc="rmln_lc", robust_from_stage=0, contrastive_weight=0.1, crop_size=320),
        "testB_raw_noaug": dict(r8_preproc="raw", robust_from_stage=0, contrastive_weight=0.1, crop_size=320)}
REF = {"R8_v1_seed101": OUT / "seed101_v1_rmlnlc_aug" / "history.csv",
       "R7_seed7": ROOT / "outputs/study/seed7/history.csv",
       "seed2024": ROOT / "outputs/study/seed2024/history.csv",
       "seed1337": ROOT / "outputs/study/seed1337/history.csv"}


def summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    h = {int(r["epoch"]): r for r in csv.DictReader(path.open())}
    if not all(e in h for e in EP):
        return {"epochs": len(h), "complete": False}
    f = lambda r, k: float(r[k])
    bal = [0.6 * f(h[e], "val_quadratic_weighted_kappa") + 0.4 * f(h[e], "val_f1_macro") for e in EP]
    rec = {g: sum(f(h[e], f"val_recall_grade_{g}") for e in EP) / 3 for g in range(5)}
    return {"complete": True, "epochs": len(h), "m": round(sum(bal) / 3, 4), "per_epoch": [round(b, 4) for b in bal],
            "qwk": round(sum(f(h[e], "val_quadratic_weighted_kappa") for e in EP) / 3, 4),
            "f1": round(sum(f(h[e], "val_f1_macro") for e in EP) / 3, 4),
            "recall": {f"g{g}": round(v, 3) for g, v in rec.items()}}


def table(res: dict) -> None:
    print(f"{'run':22s} {'m(14-16)':>9s} {'QWK':>6s} {'F1':>6s}  recall G0-G4")
    for k, v in res.items():
        if v and v.get("complete"):
            print(f"{k:22s} {v['m']:9.4f} {v['qwk']:6.3f} {v['f1']:6.3f}  " + " ".join(f"{x:.2f}" for x in v["recall"].values()))
        else:
            print(f"{k:22s} {'(incomplete)' if v else '(missing)'}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    ref = {k: summary(p) for k, p in REF.items()}
    tests = {k: summary(T / k / "history.csv") for k in RUNS}
    ab = [k for k in RUNS if tests[k] and tests[k].get("complete")]
    if not ab:
        raise SystemExit("neither Test A nor Test B has epochs 14-16")
    win = max(ab, key=lambda k: tests[k]["m"])
    if mode == "ab":
        (T / "ab_decision.json").write_text(json.dumps({"winner": win, "settings": RUNS[win], "tests": tests,
                                                        "reference": ref, "utc": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
        table({**ref, **tests})
        print(f"A/B winner: {win}", file=sys.stderr)
        print(RUNS[win]["r8_preproc"])            # stdout's last line is read by the launcher
        return
    ctag = f"testC_{RUNS[win]['r8_preproc']}_zoom"
    c = summary(T / ctag / "history.csv")
    chosen, settings = win, dict(RUNS[win])
    if c and c.get("complete") and c["m"] >= tests[win]["m"] - MARGIN and c["recall"]["g1"] > tests[win]["recall"]["g1"]:
        chosen, settings = ctag, {**RUNS[win], "contrastive_weight": 0.0, "crop_size": 160}
    best = (c if chosen == ctag else tests[win])
    r7 = ref["R7_seed7"]["m"]
    go = best["m"] > r7
    table({**ref, **tests, ctag: c})
    dec = {"ab_winner": win, "chosen": chosen, "settings": settings, "chosen_m": best["m"], "r7_m": r7, "go": go,
           "rule": "adopt C if m_C >= m_winner - 0.005 and C grade-1 recall > winner's; GO if chosen m > R7 seed 7 m (epochs 14-16)",
           "tests": {**tests, ctag: c}, "reference": ref, "utc": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (T / "decision.json").write_text(json.dumps(dec, indent=1))
    print(f"chosen: {chosen} m={best['m']} vs R7 {r7} -> {'GO' if go else 'NO-GO'}")
    if not go:
        sys.exit(3)
    fs = OUT / "sens" / "final_settings.json"
    old = json.loads(fs.read_text())
    bak = OUT / "sens" / "final_settings_v1_3dec.json"
    if not bak.exists():
        shutil.copy(fs, bak)
    new = {**old, **settings,
           "source": f"r8_17_test_decide.py {dec['utc']} UTC: diagnosis tests after R8 v1 failed the epoch-16 check "
                     f"(user OK 3 Dec 2026 ~8 PM IST); chosen {chosen}; previous recipe in {bak.name}"}
    fs.write_text(json.dumps(new, indent=1))
    print(f"wrote {fs}")


if __name__ == "__main__":
    main()
