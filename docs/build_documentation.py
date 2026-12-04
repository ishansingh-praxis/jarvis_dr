#!/usr/bin/env python3
"""Render docs/DR_Pipeline_Documentation.md to docs/DR_Pipeline_Documentation.pdf.

The Markdown file is the source of truth (edit it, then re-run this script). Uses the repo's report style
(report_common.Doc, matplotlib only - no extra dependency). Supported Markdown: '#', '##', '###' headings,
paragraphs, '- ' bullets, pipe tables, ``` code blocks; '**' and '`' markers are stripped.

    python docs/build_documentation.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import report_common as rc  # noqa: E402
from report_common import Doc  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

SRC = ROOT / "docs" / "DR_Pipeline_Documentation.md"
OUT = ROOT / "docs" / "DR_Pipeline_Documentation.pdf"


def clean(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    return s.strip()


def table_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for ln in lines:
        cells = [clean(c) for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
            continue
        rows.append(cells)
    return rows


def wtable(D, hdr: list[str], rows: list[list[str]], font: float = 6.4):
    """Pipe table with word-wrapped cells and variable row heights (splits across pages)."""
    import textwrap
    import matplotlib.pyplot as plt
    n = len(hdr)
    lens = [max([len(hdr[k])] + [len(r[k]) for r in rows]) for k in range(n)]
    weights = [min(max(l, 8), 70) ** 0.8 for l in lens]
    tot = sum(weights)
    cw = [w / tot * D.width for w in weights]
    cap = [max(6, int(c / D.width * D.chars * 9 / font * 0.95)) for c in cw]
    lh = font / 72 / D.H * 1.35
    pad = lh * 0.35

    def wrap_row(r):
        return [textwrap.wrap(str(c), cap[k]) or [""] for k, c in enumerate(r)]

    def draw(cells, y, header):
        h = max(len(c) for c in cells) * lh + 2 * pad
        x = D.left
        for k, c in enumerate(cells):
            D.fig.patches.append(plt.Rectangle((x, y - h), cw[k], h, transform=D.fig.transFigure,
                                               color=rc.ACCENT if header else (rc.BAND if draw.i % 2 else rc.PAPER),
                                               lw=0, zorder=-1))
            D.fig.patches.append(plt.Rectangle((x, y - h), cw[k], h, transform=D.fig.transFigure, fill=False,
                                               ec="#dee2e6", lw=0.4, zorder=0))
            for li, t in enumerate(c):
                D.fig.text(x + 0.004, y - pad - li * lh, t, fontsize=font, va="top",
                           color="white" if header else rc.INK,
                           fontweight="bold" if (header or k == 0) else None)
            x += cw[k]
        return h
    draw.i = 0
    D.text += ["  | " + " | ".join(hdr) + " |"] + ["  | " + " | ".join(r) + " |" for r in rows] + [""]
    hcells = wrap_row(hdr)
    hh = max(len(c) for c in hcells) * lh + 2 * pad
    D.ensure(hh * 3)
    D.y -= draw(hcells, D.y, True)
    for r in rows:
        cells = wrap_row(r)
        h = max(len(c) for c in cells) * lh + 2 * pad
        if D.y - h < D.bottom:
            D.new_page(D._band)
            D.y -= draw(hcells, D.y, True)
        draw.i += 1
        D.y -= draw(cells, D.y, False)
    D.y -= 0.015


def main() -> None:
    lines = SRC.read_text().split("\n")
    with PdfPages(OUT) as pdf:
        D = Doc(pdf, "RETFound Plus-LAFT-XAI - Technical Documentation v2 - research prototype, not a medical device")
        D.band("RETFound Plus-LAFT-XAI | Technical Documentation v2 (4 Dec 2026)")
        D.new_page(D._band)
        i, para, first_h1 = 0, [], True

        def flush_para():
            if para:
                D.para(clean(" ".join(para)), size=8.8)
                para.clear()

        while i < len(lines):
            ln = lines[i]
            if ln.startswith("```"):
                flush_para()
                j = i + 1
                code = []
                while j < len(lines) and not lines[j].startswith("```"):
                    code.append(lines[j])
                    j += 1
                D.para("\n".join(code), size=7.2, mono=True, color=rc.INK)
                i = j + 1
                continue
            if ln.startswith("|"):
                flush_para()
                j = i
                while j < len(lines) and lines[j].startswith("|"):
                    j += 1
                rows = table_rows(lines[i:j])
                if rows:
                    hdr, body = rows[0], rows[1:]
                    wtable(D, hdr, [r + [""] * (len(hdr) - len(r)) for r in body])
                i = j
                continue
            if ln.startswith("# "):
                flush_para()
                t = clean(ln[2:])
                main_t, _, sub = t.partition(" — ")
                D.title(main_t, sub)
            elif ln.startswith("## "):
                flush_para()
                if not first_h1 and re.match(r"## (\d+\.|Appendix)", ln) and D.y < 0.55:
                    D.new_page(D._band)
                first_h1 = False
                D.h1(clean(ln[3:]))
            elif ln.startswith("### "):
                flush_para()
                D.h2(clean(ln[4:]))
            elif ln.startswith("- "):
                flush_para()
                D.bullet(clean(ln[2:]), size=8.5)
            elif not ln.strip():
                flush_para()
            else:
                para.append(ln)
            i += 1
        flush_para()
        D.close()
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
