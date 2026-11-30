#!/usr/bin/env python3
"""live_study_report.py - a step-by-step record of a run_all.py study, as PDF + CSV.

Read-only: it only reads what the pipeline already writes (run_state.json, the step
log, data/cache/meta.csv, lesion_pretrain/history.csv, seed*/history.csv,
seed*/evaluation*.json) and never touches the running job. Safe to run at any time,
and meant to be re-run after every step / epoch (see --watch).

Outputs, in <run>/live_report/:
    study_progress.pdf        every step with its details, data summary, epoch tables, curves
    steps.csv                 one row per pipeline step (status, start, end, duration, note)
    data_split.csv            images / patients / grade counts per split
    data_quality.csv          A1 quality-gate decisions per split
    lesion_pretrain.csv       per-epoch lesion-expert pretraining metrics
    training_seed<N>.csv      per-epoch training + validation metrics for each seed
    evaluation_seed<N>.csv    flattened scalar test metrics, once a seed is evaluated
    events.csv                notes and issues recorded during the run

    python scripts/live_study_report.py                    # one refresh
    python scripts/live_study_report.py --watch 120        # refresh whenever anything changes
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IST = timedelta(hours=5, minutes=30)          # server clock and pipeline logs are UTC

# Notes recorded during this study that no pipeline file captures.
EVENTS = [
    ("2026-11-30T10:22:59", "download_eyepacs", "issue",
     "Kaggle mirror tanlikesmath/diabetic-retinopathy-resized returned 404; EyePACS was then supplied manually "
     "(35,108 images, trainLabels.csv with 35,108 rows)."),
    ("2026-11-30T11:57:00", "download_lesions", "fix",
     "DDR images were incomplete (38/383 train, 0/149 val); resumed from Hugging Face ctmedtech/DDR-dataset "
     "at the same commit -> 757/757 images, 757 x 4 masks."),
    ("2026-11-30T11:58:00", "download_retfound", "info",
     "RETFound CFP weights (YukunZhou/RETFound_mae_natureCFP) downloaded, 3.95 GB."),
    ("2026-11-30T12:00:34", "download_fdr26", "issue",
     "Zenodo returns 403 'unusual traffic from your network' to this server; FDR26 external cohort not available. "
     "Optional step, run continues without external validation."),
    ("2026-11-30T12:18:00", "preprocess", "change",
     "First run used the default --limit 15000; stopped during preprocessing (no training had started) and "
     "restarted with --limit 35108 to use every image. The 15,000-image split was moved to "
     "data/split_15000_unused.json and a new patient-level split was built over all images."),
    ("2026-11-30T13:13:39", "lesion_pretrain", "issue",
     "Lesion experts finished but are weak: mean Dice 0.043 (MA 0.003, HE 0.036, EX_H 0.132, EX_S 0.002). "
     "A3 still fine-tunes inside the full model; the A3 ablation shows whether it helps."),
    ("2026-11-30T13:43:59", "train_seed1337", "change",
     "Epoch 1 validation ran in strict FP32 (training uses bf16 autocast): 30.1 min for the epoch, ~25 min of it "
     "validation. 03_train.py validation and 04_evaluate.py inference (main, TTA, corruption) switched to bf16 "
     "autocast to match training; Grad-CAM XAI and the latency benchmark stay FP32. Epoch 1 metrics are FP32, "
     "epochs 2-48 bf16. Pipeline restarted; training resumed from the mid-epoch-2 checkpoint (13:44:42 UTC)."),
    ("2026-11-30T13:46:23", "preflight", "fix",
     "Restart was blocked by the disk preflight counting the already-built 115 GB cache as still needed "
     "(145 GB 'needed' vs 119 GB free). run_all.py now discounts an existing cache and dataset (need 18 GB)."),
    ("2026-11-30T13:53:00", "download_fdr26", "info",
     "FDR26 files (Fundus_FDR26.zip, metadata_classification_DR.xlsx) uploaded manually to data/raw/fdr26/; "
     "verified against the Zenodo MD5 checksums by the download step."),
    ("2026-11-30T16:11:47", "lesion data", "info",
     "IDRiD uploaded manually (data/raw/lesion/idrid/archive.zip, 428 MB) and extracted: 81 segmentation images "
     "(54 train / 27 test) with MA 81, HE 80, EX 81, SE 40 expert masks, paired correctly by the lesion loader. "
     "Lesion pretraining stays DDR-only, so IDRiD is fully external for the XAI expert-mask evaluation."),
    ("2026-11-30T15:56:04", "xai_expert_masks", "change",
     "run_all.py now passes --pretrain-sources to 21_xai_evaluation.py so XAI faithfulness is scored only on images "
     "the lesion encoder never trained on. The running pipeline was planned before this edit, so this step is "
     "re-run at the end with --force xai_expert_masks."),
]

TRAIN_COLS = [
    ("epoch", "ep"), ("stage", "stage"), ("epoch_sec", "min"), ("train_loss", "loss"),
    ("val_quadratic_weighted_kappa", "QWK"), ("val_balanced_accuracy", "bal.acc"),
    ("val_f1_macro", "F1"), ("val_auc_referable_dr", "AUC ref"),
    ("val_auc_sight_threatening", "AUC STDR"), ("val_recall_grade_0", "R0"),
    ("val_recall_grade_1", "R1"), ("val_recall_grade_2", "R2"), ("val_recall_grade_3", "R3"),
    ("val_recall_grade_4", "R4"), ("val_screen_npv", "scr NPV"), ("val_screen_cleared", "cleared"),
]


# ---------------------------------------------------------------------------------- helpers
def ist(ts: str | None) -> str:
    if not ts:
        return ""
    try:
        return (datetime.fromisoformat(ts) + IST).strftime("%d %b %H:%M")
    except ValueError:
        return ts


def dur(sec) -> str:
    try:
        s = float(sec)
    except (TypeError, ValueError):
        return ""
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.2f} h"


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:                                                     # noqa: BLE001
        return None


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, (int, float, str, bool)) or d is None:
        out[prefix[:-1]] = d
    return out


# ---------------------------------------------------------------------------------- collect
def step_rows(run: Path) -> list[dict]:
    state = read_json(run / "run_state.json") or {"steps": {}}
    desc, current = {}, None
    log = run / "logs" / "run_all.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            m = re.match(r"^\[[\d:]+\] == (\S+): (.+)$", line)
            if m and "already done" not in m.group(2):
                desc[m.group(1)] = m.group(2).replace("   [optional]", "").strip()
                current = m.group(1)
    rows = []
    for sid, rec in state["steps"].items():
        started = rec.get("started")
        end = ""
        if started and rec.get("seconds") is not None:
            end = (datetime.fromisoformat(started) + timedelta(seconds=float(rec["seconds"]))).isoformat()
        rows.append({
            "step": sid, "description": desc.get(sid, ""), "status": rec.get("status"),
            "critical": rec.get("critical"), "started_utc": started or "", "ended_utc": end,
            "started_ist": ist(started), "ended_ist": ist(end), "duration": dur(rec.get("seconds")),
            "seconds": rec.get("seconds"), "returncode": rec.get("returncode"),
            "log": rec.get("log", ""), "note": rec.get("note", ""),
        })
    run_start = (read_json(run / "run_meta.json") or {}).get("started", "")
    end_steps = {"final_ensemble", "final_stats", "matched_stats", "paper_tables", "parameters", "report"}
    for r in rows:
        if run_start and r["started_utc"] and r["started_utc"] < run_start:
            tag = ("earlier attempt; re-runs at the end" if r["step"] in end_steps
                   else "done before this restart; reused")
            r["note"] = tag + (" | " + r["note"] if r["note"] else "")
    rows.sort(key=lambda r: (r["step"] in end_steps and r["started_utc"] < run_start, r["started_utc"]))
    if current and current not in state["steps"]:
        m = None
        for line in log.read_text(errors="replace").splitlines():
            mm = re.match(rf"^\[([\d:]+)\] == {re.escape(current)}: ", line)
            if mm:
                m = mm
        started = ""
        if m:
            day = datetime.now().strftime("%Y-%m-%d")
            started = f"{day}T{m.group(1)}"
        rows.append({"step": current, "description": desc.get(current, ""), "status": "RUNNING",
                     "critical": "", "started_utc": started, "ended_utc": "", "started_ist": ist(started),
                     "ended_ist": "", "duration": dur((datetime.now() - datetime.fromisoformat(started))
                                                      .total_seconds()) + " so far" if started else "",
                     "seconds": "", "returncode": "", "log": f"logs/{current}.log", "note": ""})
    rows.sort(key=lambda r: (r["step"] in end_steps and r["started_utc"] < run_start, r["started_utc"]))
    return rows


def data_tables(cache: Path):
    meta = cache / "meta.csv"
    if not meta.exists():
        return [], []
    m = pd.read_csv(meta, usecols=["patient_id", "grade", "split", "quality_decision"])
    split_rows, q_rows = [], []
    for sp in ["train", "val", "test", "all"]:
        d = m if sp == "all" else m[m.split == sp]
        r = {"split": sp, "images": len(d), "patients": d.patient_id.nunique()}
        for g in range(5):
            n = int((d.grade == g).sum())
            r[f"grade_{g}"] = n
            r[f"grade_{g}_pct"] = round(100 * n / max(len(d), 1), 2)
        split_rows.append(r)
        q = {"split": sp}
        for dec in ["accept", "enhance", "retake"]:
            n = int((d.quality_decision == dec).sum())
            q[dec] = n
            q[f"{dec}_pct"] = round(100 * n / max(len(d), 1), 2)
        q_rows.append(q)
    return split_rows, q_rows


# ---------------------------------------------------------------------------------- PDF pages
def text_page(pdf, title, lines, size=9):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.95, title, fontsize=15, weight="bold", va="top")
    y = 0.89
    for ln in lines:
        bold = ln.startswith("## ")
        ln = ln[3:] if bold else ln
        fig.text(0.04, y, ln, fontsize=size + (1.5 if bold else 0), weight="bold" if bold else "normal",
                 va="top", family="DejaVu Sans")
        y -= 0.026 if bold else 0.022
        if y < 0.04:
            pdf.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.04, 0.95, title + " (cont.)", fontsize=15, weight="bold", va="top")
            y = 0.89
    pdf.savefig(fig)
    plt.close(fig)


def table_pages(pdf, title, header, rows, col_w=None, font=7.5, per_page=28, colour=None):
    if not rows:
        return
    for i in range(0, len(rows), per_page):
        chunk = rows[i:i + per_page]
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.03, 0.95, title + (f"  ({i // per_page + 1})" if len(rows) > per_page else ""),
                 fontsize=13, weight="bold", va="top")
        ax = fig.add_axes((0.03, 0.04, 0.94, 0.86))
        ax.axis("off")
        n = len(chunk) + 1
        h = min(0.032 * n, 1.0)
        t = ax.table(cellText=chunk, colLabels=header, cellLoc="left", colWidths=col_w,
                     bbox=(0, 1 - h, 1, h))
        t.auto_set_font_size(False)
        t.set_fontsize(font)
        for (r, c), cell in t.get_celld().items():
            if r == 0:
                cell.set_facecolor("#dfe6ee")
                cell.set_text_props(weight="bold")
            elif colour:
                fc = colour(chunk[r - 1], c)
                if fc:
                    cell.set_facecolor(fc)
        pdf.savefig(fig)
        plt.close(fig)


def status_colour(row, c):
    s = str(row[2])
    return {"done": "#e3f4e1", "RUNNING": "#fff4c2", "failed_optional": "#fde2c8",
            "failed": "#f8c9c9", "skipped": "#eeeeee"}.get(s)


def curves_page(pdf, tag, h: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle(f"Training curves - {tag}", fontsize=14, weight="bold", x=0.04, ha="left")
    series = [("train_loss", "train loss"), ("val_quadratic_weighted_kappa", "val QWK"),
              ("val_auc_referable_dr", "val AUC referable DR"),
              ("val_auc_sight_threatening", "val AUC sight-threatening")]
    bounds = h.groupby("stage", sort=False).epoch.min().tolist()[1:]
    for ax, (col, name) in zip(axes.flat, series):
        if col in h:
            ax.plot(h.epoch, h[col], marker="o", ms=3)
        for b in bounds:
            ax.axvline(b - 0.5, color="grey", ls=":", lw=0.8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------------- build
def build(run: Path) -> Path:
    out = run / "live_report"
    out.mkdir(exist_ok=True)
    cache = ROOT / "data" / "cache"
    meta = read_json(run / "run_meta.json") or {}
    args = meta.get("args", {})
    now = datetime.now()

    steps = step_rows(run)
    write_csv(out / "steps.csv", steps)
    split_rows, q_rows = data_tables(cache)
    write_csv(out / "data_split.csv", split_rows)
    write_csv(out / "data_quality.csv", q_rows)
    write_csv(out / "events.csv", [{"time_utc": t, "time_ist": ist(t), "step": s, "type": k, "detail": d}
                                   for t, s, k, d in EVENTS])

    les = run / "lesion_pretrain" / "history.csv"
    les_df = pd.read_csv(les) if les.exists() else None
    if les_df is not None:
        les_df.to_csv(out / "lesion_pretrain.csv", index=False)

    seeds = {}
    for sd in sorted(run.glob("seed*")):
        hp = sd / "history.csv"
        if hp.exists():
            h = pd.read_csv(hp)
            h.insert(3, "epoch_min", (h.epoch_sec / 60).round(2))
            h.to_csv(out / f"training_{sd.name}.csv", index=False)
            seeds[sd.name] = h
        for ev in sorted(sd.glob("evaluation*.json")):
            flat = flatten(read_json(ev) or {})
            rows = [{"metric": k, "value": v} for k, v in flat.items() if isinstance(v, (int, float))]
            write_csv(out / f"{ev.stem}_{sd.name}.csv", rows)

    with PdfPages(out / "study_progress.pdf") as pdf:
        # 1. cover / summary
        running = [s for s in steps if s["status"] == "RUNNING"]
        live = [s for s in steps if "earlier attempt" not in s["note"]]
        done = sum(s["status"] == "done" for s in live)
        lines = [
            f"Generated {(now + IST):%d %b %Y %H:%M} IST  ({now:%H:%M} UTC on the server)",
            f"Run: {run}   started {ist(meta.get('started'))} IST",
            "",
            "## Configuration",
            f"Images: --limit {args.get('limit')} (all EyePACS images)   cache {args.get('cache_px')} px",
            f"Seeds: {args.get('seeds') if args.get('seeds') not in (None, 'None') else '1337, 2024, 7 (1337 = primary)'}",
            f"Stage epochs (S1 frozen, S2 LoRA, S3 unfreeze, S4 full, S5 cRT): {args.get('stage_epochs')}"
            f"   samples/epoch {args.get('samples_per_epoch')}",
            f"Comparison epochs: {args.get('comparison_epochs')}   comparison backbone {args.get('comparison_backbone')}",
            "",
            "## Progress",
            f"Steps finished: {done}   failed (optional): "
            f"{sum(s['status'] == 'failed_optional' for s in live)}   failed (critical): "
            f"{sum(s['status'] == 'failed' for s in live)}",
            f"Currently running: {running[0]['step'] + ' - ' + running[0]['description'] if running else 'nothing'}",
        ]
        for tag, h in seeds.items():
            r = h.iloc[-1]
            best = h.loc[h.val_quadratic_weighted_kappa.idxmax()] if "val_quadratic_weighted_kappa" in h else r
            lines.append(f"{tag}: {len(h)}/48 epochs, last = epoch {int(r.epoch)} ({r.stage}, "
                         f"{r.epoch_sec / 60:.1f} min); best val QWK {best.val_quadratic_weighted_kappa:.3f} "
                         f"at epoch {int(best.epoch)}")
        lines += ["", "## Files in this folder",
                  "steps.csv, data_split.csv, data_quality.csv, lesion_pretrain.csv, training_seed<N>.csv,",
                  "evaluation_seed<N>.csv (after evaluation), events.csv - the same numbers as this PDF."]
        text_page(pdf, "RETFound Plus-LAFT-XAI - study progress record", lines, size=10)

        # 2. steps table
        table_pages(pdf, "Pipeline steps (times in IST)",
                    ["step", "description", "status", "start", "end", "duration", "note"],
                    [[s["step"], s["description"][:62], s["status"], s["started_ist"], s["ended_ist"],
                      s["duration"], s["note"][:45]] for s in steps],
                    col_w=[0.12, 0.33, 0.09, 0.085, 0.085, 0.09, 0.20], font=7, colour=status_colour)

        # 3. events
        text_page(pdf, "Issues, fixes and changes during the run",
                  sum([[f"## {ist(t)} IST - {s} [{k}]"] +
                       [f"    {ln}" for ln in _wrap(d, 130)] + [""] for t, s, k, d in EVENTS], []))

        # 4. data
        if split_rows:
            table_pages(pdf, "Dataset - patient-level split and grade distribution",
                        ["split", "images", "patients", "G0", "G1", "G2", "G3", "G4"],
                        [[r["split"], r["images"], r["patients"]] +
                         [f"{r[f'grade_{g}']} ({r[f'grade_{g}_pct']}%)" for g in range(5)] for r in split_rows])
            table_pages(pdf, "A1 quality gate decisions",
                        ["split", "accept", "enhance", "retake"],
                        [[r["split"]] + [f"{r[d]} ({r[d + '_pct']}%)" for d in ("accept", "enhance", "retake")]
                         for r in q_rows])

        # 5. lesion pretraining
        if les_df is not None:
            cols = [c for c in les_df.columns if c not in ("_annotated_per_channel",)]
            table_pages(pdf, "A3 lesion-expert pretraining on DDR expert masks (per epoch)",
                        cols, [[_fmt(v) for v in row] for row in les_df[cols].itertuples(index=False)])

        # 6. training per seed
        for tag, h in seeds.items():
            cols = [(c, n) for c, n in TRAIN_COLS if c in h]
            rows = []
            for _, r in h.iterrows():
                rows.append([_fmt(r[c] / 60 if c == "epoch_sec" else r[c]) for c, _ in cols])
            table_pages(pdf, f"Training {tag} - per-epoch validation metrics", [n for _, n in cols], rows,
                        font=7, per_page=26)
            curves_page(pdf, tag, h)

        # 7. evaluations
        for ev_csv in sorted(out.glob("evaluation*_seed*.csv")):
            ev = pd.read_csv(ev_csv)
            table_pages(pdf, f"Test evaluation - {ev_csv.stem}", ["metric", "value"],
                        [[m, _fmt(v)] for m, v in ev.itertuples(index=False)], col_w=[0.7, 0.3], per_page=32)
    return out


def _fmt(v):
    if isinstance(v, float):
        return "" if pd.isna(v) else (f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}")
    return str(v)


def _wrap(s, n):
    import textwrap
    return textwrap.wrap(s, n)


def signature(run: Path) -> str:
    files = [run / "run_state.json", run / "lesion_pretrain" / "history.csv", *run.glob("seed*/history.csv"),
             *run.glob("seed*/evaluation*.json")]
    return "|".join(f"{p}:{p.stat().st_mtime_ns}" for p in files if p.exists())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=ROOT / "outputs" / "study")
    ap.add_argument("--watch", type=int, default=0, help="poll every N seconds; rebuild when anything changes")
    a = ap.parse_args()
    last = None
    while True:
        sig = signature(a.run)
        if sig != last:
            out = build(a.run)
            print(f"[{datetime.now():%H:%M:%S}] report refreshed -> {out}/study_progress.pdf", flush=True)
            last = sig
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
