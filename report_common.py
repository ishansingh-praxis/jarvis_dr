#!/usr/bin/env python3
"""report_common.py - shared data loaders and colourful drawing helpers for the
three archive reports (epoch ledger, objectives report, session report).

Everything is read from files the pipelines wrote:
  outputs/study/...   (run_all study: seeds 1337 / 2024 / 7, stage-5 copy)
  outputs/r8/...      (R8 methodology, in progress)
Nothing here is projected or invented; a missing file shows as "n/a".
All times are shown in 12-hour IST (UTC+5:30); the logs are in UTC.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
STUDY = OUT / "study"
R8 = OUT / "r8"
R9 = OUT / "r9"

IST = timezone(timedelta(hours=5, minutes=30))

# ---------------------------------------------------------------- palette ---
INK = "#16232c"
INK_DIM = "#5c6b74"
ACCENT = "#0e7c86"
PAPER = "#ffffff"
BAND = "#f3f6f8"
GOOD = "#1a9850"
MID = "#f0a202"
BAD = "#d73027"
GRADE_COLORS = ["#1f9d5c", "#93b52a", "#e0ab1e", "#e07a26", "#d13a2e"]
GRADE_NAMES = ["G0 No DR", "G1 Mild", "G2 Moderate", "G3 Severe", "G4 PDR"]

SEEDS = ["1337", "2024", "7"]
SEED_COLOR = {"1337": "#7b5cc4", "2024": "#2a7fd4", "7": "#e8590c",
              "7_s5": "#2f9e44", "ensemble": "#495057", "r8": "#c2255c",
              "r9": "#0b7285"}
SEED_LABEL = {"1337": "Seed 1337 (old recipe)",
              "2024": "Seed 2024 (new recipe)",
              "7": "Seed 7 = R7 (final recipe, primary)",
              "7_s5": "Seed 7 + stage 5 corrections",
              "ensemble": "3-seed ensemble"}
SHORT = {"1337": "1337 old", "2024": "2024 new", "7": "7 (R7)", "7_s5": "7 + S5"}
STAGE_COLOR = {"s1_frozen": "#e7f5ff", "s2_lora": "#fff4e6", "s3_unfreeze": "#ebfbee",
               "s4_full": "#f8f0fc", "s5_crt": "#fff9db", "s5_correct": "#e6fcf5",
               "s5_correct_avg": "#c3fae8", "s4_full_avg": "#eebefa"}
STAGE_NAME = {"s1_frozen": "S1 frozen backbone", "s2_lora": "S2 LoRA",
              "s3_unfreeze": "S3 top third unfrozen", "s4_full": "S4 full fine-tune",
              "s5_crt": "S5 cRT head re-balance", "s5_correct": "S5 corrections",
              "s5_correct_avg": "S5 weight average",
              "s4_full_avg": "S4 weight average (SWA)"}

RYG = LinearSegmentedColormap.from_list("ryg", ["#f4a6a0", "#fde9a8", "#a8e0b4"])
GYR = LinearSegmentedColormap.from_list("gyr", ["#a8e0b4", "#fde9a8", "#f4a6a0"])

# What each seed's recipe is (from config/run_meta and the decision record).
RECIPES = {
    "1337": [
        ("Checkpoint selection", "0.5 QWK + 0.3 macro-F1 + 0.2 min recall"),
        ("Class sampling power", "-0.5 (strong re-balancing)"),
        ("Class-weight power", "-0.25"),
        ("Label-noise weights", "none"),
        ("Stage 5", "cRT head re-balance (3 epochs)"),
        ("Drop-path / layer decay", "off / off"),
        ("XAI loss", "Dice version (attribution + Grad-CAM bugs, metrics re-measured after fix)"),
        ("Epochs", "48 (5/12/14/14 + 3 cRT)"),
    ],
    "2024": [
        ("Checkpoint selection", "0.6 QWK + 0.4 macro-F1 (balanced)"),
        ("Class sampling power", "-0.25"),
        ("Class-weight power", "0 (none)"),
        ("Label-noise weights", "flagged images x0.3"),
        ("Stage 5", "none"),
        ("Drop-path / layer decay", "off / off"),
        ("XAI loss", "Dice version (non-functional)"),
        ("Epochs", "45 (5/12/14/14)"),
    ],
    "7": [
        ("Checkpoint selection", "0.6 QWK + 0.4 macro-F1 (balanced)"),
        ("Class sampling power", "-0.25"),
        ("Class-weight power", "0 (none)"),
        ("Label-noise weights", "g1-soft: flagged grade-1 x0.6, others x0.3"),
        ("Stage 5", "none (stage-5 corrections run separately on a copy)"),
        ("Drop-path / layer decay", "0.2 on trained blocks / 0.65, top backbone LR 2e-5"),
        ("XAI loss", "mass (attribution-mass inside lesions)"),
        ("Epochs", "45 (5/12/14/14)"),
    ],
}


# ------------------------------------------------------------------ times ---
def parse_utc(s: str):
    s = (s or "").strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def ist(dt) -> str:
    """'3 Dec, 1:35 PM IST' from an aware UTC datetime or ISO string."""
    if isinstance(dt, str):
        dt = parse_utc(dt)
    if dt is None:
        return "n/a"
    d = dt.astimezone(IST)
    return f"{d.day} {d.strftime('%b')}, {d.strftime('%I:%M %p').lstrip('0')} IST"


def now_ist() -> str:
    return ist(datetime.now(timezone.utc))


def hours(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return "n/a"
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 3600:
        return f"{sec / 60:.0f} min"
    return f"{sec / 3600:.1f} h"


# ---------------------------------------------------------------- loaders ---
def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def read_csv(p: Path) -> list[dict]:
    try:
        with open(p, newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def fnum(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return default


def load_history(seed: str) -> list[dict]:
    """Per-epoch rows with floats; adds val balanced = 0.6 QWK + 0.4 F1."""
    rows = read_csv(STUDY / f"seed{seed}" / "history.csv")
    out = []
    for r in rows:
        d = {"epoch": int(fnum(r["epoch"], 0)), "stage": r.get("stage", ""),
             "stage_epoch": int(fnum(r.get("stage_epoch"), 0))}
        for k, v in r.items():
            if k not in d:
                d[k] = fnum(v)
        d["val_balanced"] = 0.6 * d.get("val_quadratic_weighted_kappa", np.nan) + \
            0.4 * d.get("val_f1_macro", np.nan)
        out.append(d)
    return out


def selected_epoch(seed: str, hist: list[dict]) -> int | None:
    """The epoch each run actually saved as best.pt (its own selection score)."""
    log = STUDY / "tools" / "seeds_finish_epochs.log"
    txt = log.read_text(errors="ignore") if log.exists() else ""
    m = re.findall(rf"seed {seed} .*?selected (?:checkpoint unchanged \(epoch (\d+)\)|epoch \d+ -> (\d+))", txt)
    for a, b in reversed(m):
        if a or b:
            return int(a or b)
    rows = [h for h in hist if not np.isnan(h.get("selection_score", np.nan))]
    return max(rows, key=lambda h: h["selection_score"])["epoch"] if rows else None


def seed_comparison(name: str = "seed_comparison") -> dict:
    return read_json(STUDY / name / "seed_comparison.json") or {}


def external_rows() -> list[dict]:
    return read_json(STUDY / "external_comparison" / "external_comparison.json") or []


def confusion(seed: str, split: str = "test") -> np.ndarray | None:
    p = STUDY / f"seed{seed}" / "evaluation_confusion_matrix.csv"
    rows = read_csv(p)
    if not rows:
        return None
    return np.array([[fnum(v) for k, v in r.items() if k.startswith("pred_")] for r in rows])


def steps() -> list[dict]:
    return read_csv(STUDY / "steps.csv")


def comparison_rows() -> list[dict]:
    return read_csv(STUDY / "comparison" / "comparison.csv")


def r8_steps() -> list[dict]:
    return read_csv(R8 / "steps.csv")


def r8_log_tail(n: int = 400) -> list[str]:
    p = R8 / "logs" / "run_r8.log"
    if not p.exists():
        return []
    return p.read_text(errors="ignore").splitlines()[-n:]


def r8_run_history(path: Path) -> list[dict]:
    rows = read_csv(path / "history.csv")
    out = []
    for r in rows:
        d = {"epoch": int(fnum(r.get("epoch"), 0)), "stage": r.get("stage", ""),
             "stage_epoch": int(fnum(r.get("stage_epoch"), 0))}
        for k, v in r.items():
            if k not in d:
                d[k] = fnum(v)
        d["val_balanced"] = 0.6 * d.get("val_quadratic_weighted_kappa", np.nan) + \
            0.4 * d.get("val_f1_macro", np.nan)
        out.append(d)
    return out


def r8_live_progress() -> dict:
    """Current R8 step + the last training progress line of its log."""
    info = {"current": None, "started": None, "last_line": None, "runs": {}}
    tail = r8_log_tail()
    for line in reversed(tail):
        m = re.match(r"\[(\d\d:\d\d:\d\d) UTC\] (\S+): start \((.*)\)", line)
        if m:
            info["current"], info["what"] = m.group(2), m.group(3)
            info["started_utc"] = m.group(1)
            now = datetime.now(timezone.utc)
            t = datetime.strptime(m.group(1), "%H:%M:%S").replace(year=now.year, month=now.month,
                                                                   day=now.day, tzinfo=timezone.utc)
            if t > now:
                t -= timedelta(days=1)
            info["started_ist"] = ist(t)
            break
    # main seeds first (seed101, seed202, seed303) plus archived attempts, then the side studies
    for run in sorted(R8.glob("seed[0-9]*")) if R8.exists() else []:
        if run.is_dir() and (run / "history.csv").exists() and "snapshot" not in run.name:
            info["runs"][run.name] = {"history": r8_run_history(run), "has_best": (run / "best.pt").exists()}
    for sub in ("screen", "sens", "pilot", "p13"):
        d = R8 / sub
        if not d.exists():
            continue
        for run in sorted(d.iterdir()):
            if run.is_dir():
                h = r8_run_history(run)
                info["runs"][f"{sub}/{run.name}"] = {"history": h,
                                                     "has_best": (run / "best.pt").exists()}
    if info["current"]:
        lp = R8 / "logs" / f"{info['current']}.log"
        if lp.exists():
            lines = [l for l in lp.read_text(errors="ignore").splitlines() if " step " in l]
            info["last_line"] = lines[-1].strip() if lines else None
    return info


# ------------------------------------------------------------------- R9 ---
R9_COHORTS = [("internal", "EyePACS internal test"), ("messidor2", "Messidor-2"),
              ("idrid", "IDRiD (all 516)"), ("idrid_official", "IDRiD official test (103)"), ("fdr26", "FDR26")]
R9_MODELS = [("R9_ensemble", "R9 ensemble"), ("R9_best", "R9 best.pt"), ("R8_seed101", "R8 seed 101")]


def r9_history() -> list[dict]:
    """R9 per-epoch rows (outputs/r9/run/history.csv) with val balanced."""
    return r8_run_history(R9 / "run")


def r9_steps() -> list[dict]:
    return read_csv(R9 / "steps.csv")


def r9_epochs_vs_r8() -> list[dict]:
    return read_csv(R9 / "report" / "tables" / "epochs_r9_vs_r8.csv")


def r9_decoded_rows() -> list[dict]:
    return read_csv(R9 / "report" / "tables" / "decoded_results.csv")


def r9_final_comparison() -> dict:
    return read_json(R9 / "final_comparison" / "final_comparison.json") or {}


def r9_stack() -> dict:
    return read_json(R9 / "stack" / "stack_results.json") or {}


def r9_xai() -> dict:
    """Pooled IDRiD + DDR-test XAI metrics for R9 best.pt and R8 seed 101 (from final_comparison.md)."""
    out = {}
    for tag, p in (("R9", R9 / "final_comparison" / "final_comparison.md"),
                   ("R8", R8 / "final_comparison_seed101" / "final_comparison.md")):
        if not p.exists():
            continue
        txt = p.read_text(errors="ignore").split("## XAI vs expert masks", 1)
        if len(txt) < 2:
            continue
        for line in txt[1].splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) == 4 and c[0] not in ("method", "") and not c[0].startswith("-"):
                out.setdefault(tag, {})[c[0]] = tuple(fnum(v) for v in c[1:])
    return out


def r9_pipeline_status() -> dict:
    """Last line of the R9 orchestrator log and whether the pipeline finished."""
    p = R9 / "logs" / "run_r9.nohup.log"
    lines = p.read_text(errors="ignore").splitlines() if p.exists() else []
    return {"last": lines[-1] if lines else "", "complete": any("R9 pipeline complete" in l for l in lines)}


def gpu_now() -> str:
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return o.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def disk_free() -> str:
    try:
        u = shutil.disk_usage(ROOT)
        return f"{u.free / 1e9:.0f} GB free of {u.total / 1e9:.0f} GB"
    except Exception:
        return "n/a"


def fmt(v, nd=3, dash="n/a") -> str:
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return dash
        return f"{v:.{nd}f}"
    except Exception:
        return str(v)


# ------------------------------------------------------------ PDF builder ---
class Doc:
    """Flowing text document on fixed pages, with room for figures/tables."""

    def __init__(self, pdf, footer: str, landscape: bool = False):
        self.pdf = pdf
        self.footer = footer
        self.W, self.H = (11.69, 8.27) if landscape else (8.27, 11.69)
        self.fig = None
        self.y = 0.0
        self.page = 0
        self.top = 0.93
        self.bottom = 0.06
        self.left = 0.07
        self.width = 0.86
        self.chars = int(self.W * 13.5)
        self.text: list[str] = []

    # page handling
    def new_page(self, band: str | None = None):
        self.flush()
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.fig.patch.set_facecolor(PAPER)
        self.page += 1
        self.y = self.top
        if band:
            self.fig.patches.append(FancyBboxPatch((0, 0.965), 1, 0.035, boxstyle="square,pad=0",
                                                   transform=self.fig.transFigure, color=ACCENT,
                                                   zorder=-1))
            self.fig.text(self.left, 0.982, band, color="white", fontsize=9, va="center",
                          fontweight="bold")

    def flush(self):
        if self.fig is not None:
            self.fig.text(0.5, 0.025, f"{self.footer}  -  page {self.page}", ha="center",
                          fontsize=7, color=INK_DIM)
            self.pdf.savefig(self.fig)
            prev = os.environ.get("REPORT_PREVIEW")
            if prev:
                Path(prev).mkdir(parents=True, exist_ok=True)
                self.fig.savefig(Path(prev) / f"{Path(self.pdf._file.fh.name).stem}_p{self.page:02d}.png", dpi=70)
            plt.close(self.fig)
            self.fig = None

    def ensure(self, need: float):
        if self.fig is None or self.y - need < self.bottom:
            self.new_page(self._band)

    _band = None

    def band(self, text: str):
        self._band = text

    # text blocks
    def title(self, text: str, sub: str = ""):
        self.text += ["=" * 78, text, sub, "=" * 78, ""]
        self.ensure(0.12)
        self.fig.text(self.left, self.y, text, fontsize=20, fontweight="bold", color=INK, va="top")
        self.y -= 0.05
        if sub:
            for line in textwrap.wrap(sub, self.chars - 10):
                self.fig.text(self.left, self.y, line, fontsize=10, color=INK_DIM, va="top")
                self.y -= 0.022
        self.y -= 0.01

    def h1(self, text: str, color: str = ACCENT):
        self.text += ["", text.upper(), "-" * min(78, len(text))]
        self.ensure(0.09)
        self.y -= 0.012
        self.fig.patches.append(FancyBboxPatch((self.left - 0.01, self.y - 0.028), self.width + 0.02, 0.034,
                                               boxstyle="round,pad=0.003,rounding_size=0.006",
                                               transform=self.fig.transFigure, color=color,
                                               alpha=0.12, zorder=-1))
        self.fig.text(self.left, self.y - 0.011, text, fontsize=13.5, fontweight="bold", color=color,
                      va="center")
        self.y -= 0.045

    def h2(self, text: str, color: str = INK):
        self.text += ["", "## " + text]
        self.ensure(0.06)
        self.y -= 0.004
        self.fig.text(self.left, self.y, text, fontsize=11, fontweight="bold", color=color, va="top")
        self.y -= 0.028

    def para(self, text: str, size: float = 9, color: str = INK, mono: bool = False,
             indent: float = 0.0, bold: bool = False):
        self.text += textwrap.wrap(str(text), 100) + [""]
        width = int(self.chars * 9 / size * (0.86 if mono else 1.0)) - int(indent * 100)
        lines = []
        for chunk in str(text).split("\n"):
            lines += textwrap.wrap(chunk, width) or [""]
        lh = size / 72 / self.H * 1.45
        for line in lines:
            self.ensure(lh + 0.002)
            self.fig.text(self.left + indent, self.y, line, fontsize=size, color=color, va="top",
                          family="monospace" if mono else None,
                          fontweight="bold" if bold else None)
            self.y -= lh
        self.y -= 0.006

    def bullet(self, text: str, size: float = 9, color: str = INK, mark: str = "\u2022",
               mark_color: str = ACCENT):
        self.text += textwrap.wrap("  - " + str(text), 100, subsequent_indent="    ")
        width = int(self.chars * 9 / size) - 6
        lines = textwrap.wrap(str(text), width) or [""]
        lh = size / 72 / self.H * 1.45
        self.ensure(lh * len(lines) + 0.004)
        self.fig.text(self.left + 0.005, self.y, mark, fontsize=size, color=mark_color, va="top",
                      fontweight="bold")
        for line in lines:
            self.fig.text(self.left + 0.03, self.y, line, fontsize=size, color=color, va="top")
            self.y -= lh
        self.y -= 0.003

    def status(self, label: str, state: str, text: str, size: float = 9):
        self.text += textwrap.wrap(f"  [{state.upper()}] {label}: {text}", 100, subsequent_indent="      ")
        col = {"done": GOOD, "met": GOOD, "partial": MID, "running": "#1c7ed6", "queued": INK_DIM,
               "not met": BAD, "failed": BAD, "waiting": "#868e96", "dropped": "#868e96"}.get(state, INK_DIM)
        width = int(self.chars * 9 / size) - 28
        lines = textwrap.wrap(text, width) or [""]
        lh = size / 72 / self.H * 1.45
        self.ensure(lh * len(lines) + 0.01)
        self.fig.patches.append(FancyBboxPatch((self.left, self.y - lh * 0.95), 0.12, lh * 1.05,
                                               boxstyle="round,pad=0.002,rounding_size=0.004",
                                               transform=self.fig.transFigure, color=col, zorder=0))
        self.fig.text(self.left + 0.06, self.y - lh * 0.42, state.upper(), fontsize=size - 1.5,
                      color="white", ha="center", va="center", fontweight="bold")
        self.fig.text(self.left + 0.13, self.y, label, fontsize=size, color=INK, va="top",
                      fontweight="bold")
        y = self.y
        for i, line in enumerate(lines):
            self.fig.text(self.left + 0.13 + (0.0 if i else 0.0), y - lh * (i + 1), line,
                          fontsize=size - 0.5, color=INK_DIM, va="top")
        self.y = y - lh * (len(lines) + 1) - 0.004

    def spacer(self, h: float = 0.012):
        self.y -= h

    # axes / figures embedded in the flow
    def axes(self, height: float, left: float | None = None, width: float | None = None):
        self.ensure(height + 0.04)
        self.y -= 0.025
        ax = self.fig.add_axes([left if left is not None else self.left, self.y - height,
                                width if width is not None else self.width, height])
        self.y -= height + 0.015
        return ax

    def row_axes(self, height: float, n: int, gap: float = 0.05):
        self.ensure(height + 0.04)
        self.y -= 0.025
        w = (self.width - gap * (n - 1)) / n
        axs = [self.fig.add_axes([self.left + i * (w + gap), self.y - height, w, height]) for i in range(n)]
        self.y -= height + 0.07
        return axs

    def kpis(self, items: list[tuple[str, str, str, str]], height: float = 0.075):
        self.text += [f"  * {a}: {b}  ({c})" for a, b, c, _ in items] + [""]
        """Coloured KPI tiles: (label, value, sub, colour)."""
        self.ensure(height + 0.02)
        n = len(items)
        gap = 0.012
        w = (self.width - gap * (n - 1)) / n
        for i, (lab, val, sub, col) in enumerate(items):
            x = self.left + i * (w + gap)
            self.fig.patches.append(FancyBboxPatch((x, self.y - height), w, height,
                                                   boxstyle="round,pad=0.002,rounding_size=0.008",
                                                   transform=self.fig.transFigure, color=col, alpha=0.14))
            self.fig.patches.append(FancyBboxPatch((x, self.y - height), 0.006, height,
                                                   boxstyle="square,pad=0", transform=self.fig.transFigure,
                                                   color=col))
            self.fig.text(x + 0.015, self.y - 0.012, lab, fontsize=7.5, color=INK_DIM, va="top")
            self.fig.text(x + 0.015, self.y - 0.032, val, fontsize=15, color=col, va="top",
                          fontweight="bold")
            if sub:
                self.fig.text(x + 0.015, self.y - height + 0.008, sub, fontsize=6.8, color=INK_DIM,
                              va="bottom")
        self.y -= height + 0.02

    def table(self, header: list[str], rows: list[list], col_widths: list[float] | None = None,
              cell_colors: list[list] | None = None, font: float = 7.5, row_h: float | None = None,
              header_color: str = ACCENT, max_rows_page: int | None = None, bold_first_col=True):
        """Colour-filled table that splits across pages when needed."""
        self.text += ["  | " + " | ".join(map(str, header)) + " |"] + \
            ["  | " + " | ".join(map(str, r)) + " |" for r in rows] + [""]
        rh = row_h or (font / 72 / self.H * 2.1)
        i = 0
        while i < len(rows):
            room = int((self.y - self.bottom - rh - 0.01) / rh)
            if room < 3:
                self.new_page(self._band)
                continue
            if max_rows_page:
                room = min(room, max_rows_page)
            chunk = rows[i:i + room]
            colours = cell_colors[i:i + room] if cell_colors else None
            self._draw_table(header, chunk, col_widths, colours, font, rh, header_color, bold_first_col)
            i += len(chunk)
            if i < len(rows):
                self.new_page(self._band)

    def _draw_table(self, header, rows, col_widths, colours, font, rh, header_color, bold_first_col):
        n = len(header)
        cw = col_widths or [1.0 / n] * n
        tot = sum(cw)
        cw = [c / tot * self.width for c in cw]
        h = rh * (len(rows) + 1)
        ax = self.fig.add_axes([self.left, self.y - h, self.width, h])
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, h)
        ax.axis("off")
        y = h
        x = 0
        for j, t in enumerate(header):
            ax.add_patch(plt.Rectangle((x, y - rh), cw[j], rh, color=header_color, lw=0))
            ax.text(x + cw[j] / 2, y - rh / 2, str(t), ha="center", va="center", fontsize=font,
                    color="white", fontweight="bold")
            x += cw[j]
        y -= rh
        for i, r in enumerate(rows):
            x = 0
            for j, t in enumerate(r):
                fc = colours[i][j] if colours and colours[i][j] is not None else (BAND if i % 2 else PAPER)
                ax.add_patch(plt.Rectangle((x, y - rh), cw[j], rh, color=fc, lw=0))
                ax.add_patch(plt.Rectangle((x, y - rh), cw[j], rh, fill=False, ec="#dee2e6", lw=0.4))
                s = str(t)
                maxc = max(4, int(cw[j] / self.width * self.chars * 9 / font))
                if len(s) > maxc:
                    s = s[:maxc - 1] + "\u2026"
                ax.text(x + (0.004 if j == 0 else cw[j] / 2), y - rh / 2, s,
                        ha="left" if j == 0 else "center", va="center", fontsize=font, color=INK,
                        fontweight="bold" if (j == 0 and bold_first_col) else None)
                x += cw[j]
            y -= rh
        self.y -= h + 0.015

    def close(self, txt_path: Path | None = None):
        self.flush()
        if txt_path:
            Path(txt_path).write_text("\n".join(self.text) + "\n")


# ------------------------------------------------------------ colouring ---
def col_scale(values, higher_better: bool = True, lo=None, hi=None):
    """Map a list of numbers to pastel red-yellow-green colours."""
    arr = np.array([fnum(v) for v in values], dtype=float)
    ok = ~np.isnan(arr)
    if not ok.any():
        return [None] * len(arr)
    a = np.nanmin(arr) if lo is None else lo
    b = np.nanmax(arr) if hi is None else hi
    if b - a < 1e-12:
        return ["#e6f4ea" if ok[i] else None for i in range(len(arr))]
    cmap = RYG if higher_better else GYR
    return [cmap(float(np.clip((v - a) / (b - a), 0, 1))) if ok[i] else None for i, v in enumerate(arr)]


def diff_colour(d: float, lo: float, hi: float, higher_better: bool = True):
    """Green when a paired difference is significantly good, red when bad."""
    if np.isnan(d):
        return None
    sig = lo > 0 or hi < 0
    good = (d > 0) == higher_better
    if not sig:
        return "#f1f3f5"
    return "#b2f2bb" if good else "#ffc9c9"


def style_axes(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=9.5, fontweight="bold", color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=INK_DIM)
    ax.set_ylabel(ylabel, fontsize=8, color=INK_DIM)
    ax.tick_params(labelsize=7, colors=INK_DIM)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#ced4da")
    ax.grid(alpha=0.25, lw=0.5)


def shade_stages(ax, hist: list[dict], alpha: float = 0.55, label: bool = True):
    if not hist:
        return
    cur, start = hist[0]["stage"], hist[0]["epoch"]
    spans = []
    for h in hist[1:] + [None]:
        if h is None or h["stage"] != cur:
            end = (h["epoch"] if h else hist[-1]["epoch"] + 1)
            spans.append((cur, start, end))
            if h:
                cur, start = h["stage"], h["epoch"]
    for st, a, b in spans:
        ax.axvspan(a - 0.5, b - 0.5, color=STAGE_COLOR.get(st, "#f8f9fa"), alpha=alpha, lw=0, zorder=0)
        if label:
            ax.text((a + b - 1) / 2, 1.0, st.split("_")[0].upper(), transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=6, color=INK_DIM)


def confusion_heatmap(ax, cm: np.ndarray, title: str, color: str):
    if cm is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "n/a", ha="center")
        return
    norm = cm / cm.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("c", ["#ffffff", color])
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=6,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels([f"G{i}" for i in range(5)], fontsize=7)
    ax.set_yticklabels([f"G{i}" for i in range(5)], fontsize=7)
    ax.set_xlabel("predicted", fontsize=7, color=INK_DIM)
    ax.set_ylabel("true", fontsize=7, color=INK_DIM)
    ax.set_title(title, fontsize=8.5, fontweight="bold", color=color, loc="left")


def text_only(lines: list[str]) -> str:
    return "\n".join(lines)


def rgb_hex(c) -> str:
    r, g, b = to_rgb(c)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


# ------------------------------------------------------------- run_all view ---
PHASE = [("selftest", "Setup", "#868e96"), ("download", "Data download", "#4dabf7"),
         ("preprocess", "Preprocessing", "#15aabf"), ("lesion_pretrain", "Lesion pre-training", "#20c997"),
         ("train_predictions", "Analysis", "#fab005"), ("label_noise", "Label noise", "#fab005"),
         ("train_seed", "Training", "#e8590c"), ("eval_", "Evaluation", "#7950f2"),
         ("screening", "Screening", "#d6336c"), ("xai", "XAI vs expert masks", "#c2255c"),
         ("comparison", "Baselines comparison", "#2f9e44"), ("ensemble", "Ensemble", "#495057"),
         ("final", "Final statistics", "#495057"), ("fellow", "Fellow-eye decoder", "#495057"),
         ("matched", "Final statistics", "#495057"), ("paper", "Report / tables", "#adb5bd"),
         ("parameters", "Report / tables", "#adb5bd"), ("report", "Report / tables", "#adb5bd")]


def phase_of(step: str):
    for key, name, col in PHASE:
        if step.startswith(key):
            return name, col
    return "Other", "#adb5bd"


def gantt(ax, rows: list[dict]):
    """Timeline of run_all steps (IST on the axis), coloured by phase."""
    items = []
    for r in rows:
        t0 = parse_utc(r.get("started", ""))
        sec = fnum(r.get("seconds"), 0)
        if t0 is None:
            continue
        items.append((t0, sec, r["step"]))
    items.sort(key=lambda x: x[0])
    if not items:
        ax.axis("off")
        return
    base = items[0][0]
    seen = {}
    for i, (t0, sec, name) in enumerate(items):
        ph, col = phase_of(name)
        x0 = (t0 - base).total_seconds() / 3600
        ax.barh(i, max(sec / 3600, 0.05), left=x0, color=col, height=0.7,
                label=ph if ph not in seen else None)
        seen[ph] = 1
        ax.text(x0 + max(sec / 3600, 0.05) + 0.3, i, f"{name}  ({hours(sec)})", va="center", fontsize=5.6,
                color=INK)
    ax.set_yticks([])
    ax.invert_yaxis()
    end = max((t0 - base).total_seconds() / 3600 + s / 3600 for t0, s, _ in items)
    ax.set_xlim(0, end * 1.25)
    ticks = np.arange(0, end + 1, 6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([ist(base + timedelta(hours=float(t))).replace(" IST", "") for t in ticks],
                       fontsize=5.5, rotation=30, ha="right")
    style_axes(ax, "")
    ax.legend(fontsize=6, loc="upper right", ncol=2, frameon=True)


def eval_json(seed: str, name: str = "evaluation.json") -> dict:
    return read_json(STUDY / f"seed{seed}" / name) or {}
