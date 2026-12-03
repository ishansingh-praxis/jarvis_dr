#!/usr/bin/env python3
"""Per-epoch watcher for the FINAL R8 run (user request 3 Dec 2026). Read-only: never touches training.

Polls outputs/r8/seed{101,202,303}/history.csv (and outputs/r8/p13/*/history.csv) and appends ONE line per new
epoch to outputs/r8/logs/epoch_watch.log: validation score (0.6 QWK + 0.4 F1), QWK, F1, referral AUC, per-grade
recall and R7 seed 7's score at the same epoch. Also logs a line when a step FAILS in run_r8.log.
Times in IST (12 h).
"""
import csv
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path("/home/retfound-laft-xai-dr")
OUT = ROOT / "outputs" / "r8"
LOG = OUT / "logs" / "epoch_watch.log"
RUNLOG = OUT / "logs" / "run_r8.log"
IST = timezone(timedelta(hours=5, minutes=30))


def score(r):
    return 0.6 * float(r["val_quadratic_weighted_kappa"]) + 0.4 * float(r["val_f1_macro"])


def rows(p):
    try:
        return list(csv.DictReader(p.open()))
    except Exception:
        return []


R7 = {int(r["epoch"]): score(r) for r in rows(ROOT / "outputs/study/seed7/history.csv")}


def emit(msg):
    t = datetime.now(IST).strftime("%-I:%M %p IST")
    with LOG.open("a") as fh:
        fh.write(f"[{t}] {msg}\n")


def runs():
    for s in (101, 202, 303):
        yield f"seed{s}", OUT / f"seed{s}" / "history.csv"
    for d in sorted((OUT / "p13").glob("*/")) if (OUT / "p13").exists() else []:
        yield d.name, d / "history.csv"


seen = {name: len(rows(p)) for name, p in runs()}          # start from what exists now; seed101 epochs done so far
for name, p in runs():                                      # report the epochs already finished for the active run
    if name == "seed101":
        seen[name] = 0
runlog_pos = RUNLOG.stat().st_size if RUNLOG.exists() else 0
emit("watcher started")
while True:
    for name, p in runs():
        h = rows(p)
        for r in h[seen.get(name, 0):]:
            e = int(r["epoch"])
            sc = score(r)
            rec = " ".join(f"{float(r[f'val_recall_grade_{g}']):.2f}" for g in range(5))
            ref = R7.get(e)
            cmp_ = f" | R7@e{e} {ref:.3f} ({sc - ref:+.3f})" if ref is not None and name.startswith("seed") else ""
            emit(f"{name} e{e} {r['stage']} ep{r['stage_epoch']}: score {sc:.3f} QWK {float(r['val_quadratic_weighted_kappa']):.3f} "
                 f"F1 {float(r['val_f1_macro']):.3f} refAUC {float(r['val_auc_referable_dr']):.3f} "
                 f"rec G0-4 {rec}{cmp_} ({float(r['epoch_sec']) / 60:.0f} min)")
        seen[name] = len(h)
    if RUNLOG.exists() and RUNLOG.stat().st_size > runlog_pos:
        with RUNLOG.open() as fh:
            fh.seek(runlog_pos)
            for line in fh:
                if "FAILED" in line or ": start (" in line or "complete" in line:
                    emit("run_r8: " + line.strip().split("] ", 1)[-1])
            runlog_pos = fh.tell()
    time.sleep(30)
