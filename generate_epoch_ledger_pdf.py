#!/usr/bin/env python3
"""generate_epoch_ledger_pdf.py - colour-coded, epoch-by-epoch ledger of every
training run of the 'study' pipeline (run_all.py: seeds 1337, 2024, 7 and the
seed-7 stage-5 copy), every R8 run and the R9 run (with its per-epoch
must-beat-R8 gate).

Reads: outputs/study/seed*/history.csv, outputs/study/tools/seeds_finish_epochs.log,
       outputs/r8/{seed*,screen,sens,pilot,p13}/*/history.csv,
       outputs/r9/run/history.csv, outputs/r9/report/tables/epochs_r9_vs_r8.csv
Output: outputs/epoch_ledger.pdf   (previous version archived in outputs/archive_2026-11-30/)

Re-run any time:  python generate_epoch_ledger_pdf.py
"""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import report_common as rc
from report_common import Doc, fmt, SEED_COLOR, SHORT, STAGE_NAME, STAGE_COLOR

OUT_PDF = rc.OUT / "epoch_ledger.pdf"
GRADES = [f"val_recall_grade_{g}" for g in range(5)]


def ledger_rows(hist, sel):
    header = ["Ep", "Stage", "min", "Train loss", "Val QWK", "Macro-F1", "Balanced", "Acc", "Ref AUC",
              "G0", "G1", "G2", "G3", "G4", "Sel. score"]
    rows, cols = [], []
    keys = ["val_quadratic_weighted_kappa", "val_f1_macro", "val_balanced", "val_accuracy",
            "val_auc_referable_dr"] + GRADES
    scales = {k: rc.col_scale([h.get(k) for h in hist]) for k in keys}
    loss_sc = rc.col_scale([h.get("train_loss") for h in hist], higher_better=False)
    for i, h in enumerate(hist):
        star = " ★" if h["epoch"] == sel else ""
        rows.append([f"{h['epoch']}{star}", f"{h['stage'].split('_', 1)[0].upper()} e{h['stage_epoch']}",
                     fmt(h.get("epoch_sec", np.nan) / 60, 0), fmt(h.get("train_loss"), 3)] +
                    [fmt(h.get(k)) for k in keys] + [fmt(h.get("selection_score"), 4)])
        sc = STAGE_COLOR.get(h["stage"])
        row_c = ["#ffe066" if h["epoch"] == sel else None, sc, None, loss_sc[i]] + \
                [scales[k][i] for k in keys] + ["#ffe066" if h["epoch"] == sel else None]
        cols.append(row_c)
    return header, rows, cols


def main():
    seeds = ["1337", "2024", "7"]
    H = {s: rc.load_history(s) for s in seeds}
    H5 = rc.load_history("7_s5")
    SEL = {s: rc.selected_epoch(s, H[s]) for s in seeds}

    with PdfPages(OUT_PDF) as pdf:
        D = Doc(pdf, f"Epoch ledger - generated {rc.now_ist()}", landscape=True)
        D.band("EPOCH LEDGER  |  study run (run_all.py) + R8 + R9")
        D.new_page(D._band)
        D.title("Epoch Ledger - every training epoch, every run",
                f"Study pipeline (run_all.py, seeds 1337 / 2024 / 7, plus the seed-7 stage-5 copy), every R8 "
                f"run and the R9 run (last section). Generated {rc.now_ist()}. Validation metrics are on the full validation "
                f"split (5,267 images, 2,634 patients). Balanced = 0.6 QWK + 0.4 macro-F1. ★ = the epoch "
                f"saved as best.pt and used for every test/external result.")
        # KPI tiles: selected epoch per seed
        tiles = []
        for s in seeds:
            h = next((x for x in H[s] if x["epoch"] == SEL[s]), None)
            tiles.append((rc.SEED_LABEL[s], f"epoch {SEL[s]}",
                          f"val QWK {fmt(h and h['val_quadratic_weighted_kappa'])}  |  balanced "
                          f"{fmt(h and h['val_balanced'])}  |  {len(H[s])} epochs, "
                          f"{sum(x.get('epoch_sec', 0) for x in H[s]) / 3600:.1f} h", SEED_COLOR[s]))
        D.kpis(tiles, height=0.085)

        D.h2("Run overview")
        hdr = ["Run", "Recipe", "Epochs", "Stages (epochs)", "Hours", "Selected",
               "Best balanced", "Best QWK", "G1 rec. @sel"]
        rows, colours = [], []
        for s, hist in [("1337", H["1337"]), ("2024", H["2024"]), ("7", H["7"]), ("7_s5", H5)]:
            if not hist:
                continue
            stages = {}
            for x in hist:
                stages[x["stage"]] = stages.get(x["stage"], 0) + 1
            sel = SEL.get(s, SEL["7"]) if s != "7_s5" else None
            bb = max(hist, key=lambda x: x["val_balanced"] if not np.isnan(x["val_balanced"]) else -1)
            bq = max(hist, key=lambda x: x.get("val_quadratic_weighted_kappa", -1)
                     if not np.isnan(x.get("val_quadratic_weighted_kappa", np.nan)) else -1)
            hs = next((x for x in hist if x["epoch"] == sel), None)
            rows.append([SHORT[s], {"1337": "old", "2024": "new", "7": "R7 final", "7_s5": "R7 + S5 fixes"}[s],
                         len(hist), " / ".join(f"{k.split('_')[0].upper()}:{v}" for k, v in stages.items()),
                         f"{sum(x.get('epoch_sec', 0) for x in hist) / 3600:.1f}",
                         sel if sel else "best + avg",
                         f"{bb['val_balanced']:.3f} (e{bb['epoch']})",
                         f"{bq['val_quadratic_weighted_kappa']:.3f} (e{bq['epoch']})",
                         fmt(hs and hs.get('val_recall_grade_1'))])
            c = rc.SEED_COLOR[s]
            colours.append([rc.rgb_hex(c) + "33"] + [None] * 8)
        D.table(hdr, rows, [1.1, 1.0, 0.8, 2.6, 0.8, 1.2, 1.5, 1.5, 1.2], colours, font=7.5)

        D.h2("Stage key")
        D.table(["Stage", "Meaning"], [[k.split("_")[0].upper() + " " + k, v] for k, v in STAGE_NAME.items()],
                [1.2, 3], [[STAGE_COLOR[k], STAGE_COLOR[k]] for k in STAGE_NAME], font=7.5)
        D.para("Colour key in the ledgers: each metric column is shaded red (worst) -> yellow -> green (best) "
               "within that run. The selected epoch row is highlighted in gold. Training loss is shaded green "
               "when low. 'min' = wall-clock minutes for that epoch (6,000 sampled images per epoch).",
               size=8, color=rc.INK_DIM)

        # ------------------------------------------------ trend charts
        D.new_page("TRENDS  |  validation metrics per epoch, all study seeds")
        axs = D.row_axes(0.33, 2, gap=0.06)
        for ax, key, ttl in [(axs[0], "val_quadratic_weighted_kappa", "Validation QWK"),
                             (axs[1], "val_balanced", "Validation balanced (0.6 QWK + 0.4 F1)")]:
            rc.shade_stages(ax, H["7"])
            for s in seeds:
                ep = [x["epoch"] for x in H[s]]
                ax.plot(ep, [x.get(key) for x in H[s]], "-o", ms=2.5, lw=1.4, color=SEED_COLOR[s],
                        label=SHORT[s])
                sh = next((x for x in H[s] if x["epoch"] == SEL[s]), None)
                if sh:
                    ax.plot(SEL[s], sh.get(key), "*", ms=13, color=SEED_COLOR[s], mec="black", mew=0.6)
            if H5:
                s5 = [x for x in H5 if x["stage"].startswith("s5")]
                ax.plot([x["epoch"] for x in s5], [x.get(key) for x in s5], "-s", ms=2.5, lw=1.4,
                        color=SEED_COLOR["7_s5"], label=SHORT["7_s5"])
            rc.style_axes(ax, ttl, "epoch", "")
            ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
            ax.legend(fontsize=7, loc="lower right")
        axs = D.row_axes(0.31, 2, gap=0.06)
        for ax, key, ttl in [(axs[0], "val_f1_macro", "Validation macro-F1"),
                             (axs[1], "train_loss", "Training loss (log scale)")]:
            rc.shade_stages(ax, H["7"], label=False)
            for s in seeds:
                ax.plot([x["epoch"] for x in H[s]], [x.get(key) for x in H[s]], "-o", ms=2, lw=1.3,
                        color=SEED_COLOR[s], label=SHORT[s])
            if H5:
                s5 = [x for x in H5 if x["stage"].startswith("s5")]
                ax.plot([x["epoch"] for x in s5], [x.get(key) for x in s5], "-s", ms=2, lw=1.3,
                        color=SEED_COLOR["7_s5"], label=SHORT["7_s5"])
            if key == "train_loss":
                ax.set_yscale("log")
            rc.style_axes(ax, ttl, "epoch", "")
            ax.legend(fontsize=7)

        D.new_page("TRENDS  |  per-grade validation recall")
        axs = D.row_axes(0.33, 3, gap=0.04)
        axs += D.row_axes(0.33, 3, gap=0.04)
        for g in range(5):
            ax = axs[g]
            rc.shade_stages(ax, H["7"], label=False)
            for s in seeds:
                ax.plot([x["epoch"] for x in H[s]], [x.get(GRADES[g]) for x in H[s]], "-", lw=1.3,
                        color=SEED_COLOR[s], label=SHORT[s])
                sh = next((x for x in H[s] if x["epoch"] == SEL[s]), None)
                if sh:
                    ax.plot(SEL[s], sh.get(GRADES[g]), "*", ms=11, color=SEED_COLOR[s], mec="black", mew=0.5)
            if H5:
                s5 = [x for x in H5 if x["stage"].startswith("s5")]
                ax.plot([x["epoch"] for x in s5], [x.get(GRADES[g]) for x in s5], "-", lw=1.3,
                        color=SEED_COLOR["7_s5"], label=SHORT["7_s5"])
            ax.set_ylim(0, 1)
            rc.style_axes(ax, f"Recall {rc.GRADE_NAMES[g]}", "epoch", "")
            ax.title.set_color(rc.GRADE_COLORS[g])
            if g == 0:
                ax.legend(fontsize=6.5)
        ax = axs[5]
        for s in seeds:
            ax.bar([x["epoch"] for x in H[s]], [x.get("epoch_sec", 0) / 60 for x in H[s]], color=SEED_COLOR[s],
                   alpha=0.45, label=SHORT[s])
        rc.style_axes(ax, "Epoch wall-clock (minutes)", "epoch", "")
        ax.legend(fontsize=6.5)

        # ------------------------------------------------ heatmaps
        D.new_page("HEATMAP  |  per-grade validation recall, epoch x grade")
        axs = D.row_axes(0.8, 4, gap=0.035)
        for ax, (s, hist) in zip(axs, [("1337", H["1337"]), ("2024", H["2024"]), ("7", H["7"]),
                                       ("7_s5", [x for x in H5 if x["stage"].startswith("s5")])]):
            if not hist:
                ax.axis("off")
                continue
            M = np.array([[x.get(k, np.nan) for k in GRADES] for x in hist])
            ax.imshow(M, aspect="auto", cmap=rc.RYG, vmin=0, vmax=1)
            for i in range(M.shape[0]):
                for j in range(5):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.6, color=rc.INK)
            ax.set_yticks(range(len(hist)))
            sel = SEL.get(s)
            ax.set_yticklabels([("★" if x["epoch"] == sel else "") + str(x["epoch"]) for x in hist],
                               fontsize=4.8)
            ax.set_xticks(range(5))
            ax.set_xticklabels([f"G{g}" for g in range(5)], fontsize=7)
            ax.set_title(rc.SEED_LABEL[s], fontsize=8, color=SEED_COLOR[s], fontweight="bold", loc="left")

        # ------------------------------------------------ full ledgers
        for s in seeds:
            D.band(f"LEDGER  |  {rc.SEED_LABEL[s]}  -  {len(H[s])} epochs, selected epoch {SEL[s]}")
            D.new_page(D._band)
            D.h2(f"{rc.SEED_LABEL[s]} - recipe", color=SEED_COLOR[s])
            D.para("  |  ".join(f"{k}: {v}" for k, v in rc.RECIPES[s]), size=7.5, color=rc.INK_DIM)
            hdr, rows, cols = ledger_rows(H[s], SEL[s])
            D.table(hdr, rows, [0.55, 0.9, 0.45, 0.75] + [0.7] * 10 + [0.75], cols, font=6.8)
        if H5:
            D.band("LEDGER  |  Seed 7 stage 5 corrections (copy of seed 7 in outputs/study/seed7_s5)")
            D.new_page(D._band)
            D.h2("Stage 5 'corrections' on a copy of seed 7 (14 epochs, no early stopping)",
                 color=SEED_COLOR["7_s5"])
            D.para("Colour-temperature / gamma / JPEG / noise / blur augmentation, under-grading penalty (w 0.5), "
                   "lambda-XAI ramp 0.05 -> 0.10, sampling power -0.5, 50% backbone + LoRA trainable (head 2e-5, "
                   "LoRA 1e-5, backbone 5e-6); 'avg' row = uniform weight average of stage epochs >= 3. "
                   "Epochs 1-45 are identical to seed 7 and are not repeated here.", size=8, color=rc.INK_DIM)
            s5 = [x for x in H5 if x["stage"].startswith("s5") or x["epoch"] == SEL["7"]]
            hdr, rows, cols = ledger_rows(s5, SEL["7"])
            D.table(hdr, rows, [0.55, 0.9, 0.45, 0.75] + [0.7] * 10 + [0.75], cols, font=7)
            D.para("★ row = R7's selected epoch 30, shown as the reference. Test-set outcome of these "
                   "variants: see the objectives report (stage 5 lowered test balanced 0.624 -> 0.602/0.588 while "
                   "raising G1 recall 0.13 -> 0.25/0.26).", size=8, color=rc.INK_DIM)

        # ------------------------------------------------ R8
        live = rc.r8_live_progress()
        D.band("R8  |  epochs of every R8 run")
        D.new_page(D._band)
        D.h2("R8 runs - status at generation time", color=SEED_COLOR["r8"])
        cur = live.get("current")
        D.para(f"Currently running: {cur or 'nothing'}"
               + (f" ({live.get('what')}), started {live.get('started_ist')}" if cur else "")
               + (f"\nLast progress line: {live['last_line']}" if live.get("last_line") else ""),
               size=8.5, mono=False)
        hdr = ["Run", "Epochs logged", "best.pt", "Last val QWK", "Last balanced", "Last G0", "Last G1",
               "Best balanced (epoch)"]
        rows, cols = [], []
        for name, r in live["runs"].items():
            h = r["history"]
            last = h[-1] if h else {}
            best = max(h, key=lambda x: x["val_balanced"] if not np.isnan(x["val_balanced"]) else -1) if h else None
            rows.append([name, len(h), "yes" if r["has_best"] else "no",
                         fmt(last.get("val_quadratic_weighted_kappa")), fmt(last.get("val_balanced")),
                         fmt(last.get("val_recall_grade_0")), fmt(last.get("val_recall_grade_1")),
                         f"{best['val_balanced']:.3f} (e{best['epoch']})" if best else ("gated (needs --p13)" if name.startswith("p13") else "queued")])
            cols.append([None, "#d3f9d8" if h else "#f1f3f5"] + [None] * 6)
        D.table(hdr, rows, [2, 1, 0.7, 1, 1, 0.8, 0.8, 1.4], cols, font=7.5)
        for name, r in live["runs"].items():
            h = r["history"]
            if not h:
                continue
            D.h2(f"R8 {name} - epoch ledger", color=SEED_COLOR["r8"])
            for x in h:
                x.setdefault("stage_epoch", 0)
            hdr, rows, cols = ledger_rows(h, None)
            D.table(hdr, rows, [0.55, 0.9, 0.45, 0.75] + [0.7] * 10 + [0.75], cols, font=7)
        D.para("R8 main runs: seed101 = final recipe (raw input, ALPP off, lesion weight 0.3, contrastive off); "
               "seed101_s4run1_lr1e-4_archive = the first stage-4 attempt (backbone lr 1e-4, overfit), replaced by "
               "the rerun at 5e-5 from the stage-3-end snapshot; seed101_v1_rmlnlc_aug = recipe v1 (RMLN-LC + "
               "robustness augmentation), stopped at epoch 14. Seeds 202 / 303 and the P13 ablations start only "
               "when the user launches them. The screen / pilot / sensitivity steps were skipped on 3 Dec.",
               size=8, color=rc.INK_DIM)
        # ------------------------------------------------ R9
        h9 = rc.r9_history()
        if h9:
            vs = {int(rc.fnum(r["epoch"], 0)): r for r in rc.r9_epochs_vs_r8()}
            gated = [r for r in vs.values() if r.get("r9_gate")]
            beat = [r for r in gated if rc.fnum(r.get("delta"), -1) > 0]
            rej = rc.read_csv(rc.R9 / "run" / "rejected_epochs.csv")
            best9 = max(h9, key=lambda x: x["val_balanced"] if not np.isnan(x["val_balanced"]) else -1)
            D.band(f"R9  |  {len(h9)} epoch rows, per-epoch must-beat-R8 gate")
            D.new_page(D._band)
            D.h2("R9 - one fresh 48-epoch run (seed 101), outputs/r9/run", color=SEED_COLOR["r9"])
            D.kpis([("best.pt", "0.7181", "avg of S5 epochs 47-49 (mean score)", SEED_COLOR["r9"]),
                    ("Best single epoch, val balanced", fmt(best9["val_balanced"]),
                     f"epoch {best9['epoch']} ({best9['stage']})", SEED_COLOR["r9"]),
                    ("Beat R8 at the same epoch", f"{len(beat)}/{len(gated)}", "selection score, raw model output",
                     rc.GOOD),
                    ("Rejected attempts", str(len(rej)), "rolled-back epochs (rejected_epochs.csv)", rc.ACCENT)],
                   height=0.085)
            D.para("Recipe: R8 final recipe plus five changes - 23 lesion/quality features fed to the heads (feature "
                   "dropout 0.3); both eyes of a patient per batch with zero-init cross-eye fusion (fellow hidden 30 %); "
                   "self-distillation from R8 seed 101 on TRAIN images (w 0.3, T 2, S1-S4; off in S5); S4 = 640 px global view, "
                   "backbone lr 2e-5, layer decay 0.75, weight average (SWA) of the S4 epochs; S5 = backbone frozen, "
                   "fusion/heads only, sampling power -0.5. 5/12/14/14/3 epochs at 8,000 images per epoch.",
                   size=7.8, color=rc.INK_DIM)
            ax = D.axes(0.3)
            rc.shade_stages(ax, [x for x in h9 if x["stage"] != "s4_full_avg"])
            ep = [int(rc.fnum(r["epoch"], 0)) for r in vs.values()]
            ax.plot(ep, [rc.fnum(r["R9"]) for r in vs.values()], "-o", ms=2.5, lw=1.5, color=SEED_COLOR["r9"],
                    label="R9 selection score")
            ax.plot(ep, [rc.fnum(r["R8"]) for r in vs.values()], "-s", ms=2.2, lw=1.2, color=SEED_COLOR["r8"],
                    label="R8 seed 101, same epoch (gate target)")
            ax.plot(ep, [rc.fnum(r["val_recall_grade_1"]) for r in vs.values()], ":", lw=1.2,
                    color=rc.GRADE_COLORS[1], label="R9 G1 recall")
            rc.style_axes(ax, "R9 vs R8 per epoch (validation, 0.6 QWK + 0.4 F1)", "epoch", "")
            ax.legend(fontsize=7, loc="lower right")
            D.spacer(0.04)
            D.para("Gate as implemented: an epoch is kept only if its selection score beats R8 seed 101 at the same "
                   "epoch (up to 3 retries). The plan's recall rules (no grade recall drop > 0.10, G0 >= 0.85 from S2) "
                   "are NOT enforced by the code; they were flagged per epoch for the user instead (e.g. epoch 7: "
                   "G0 0.845, G4 0.308 - user chose to let the run continue). Epoch 46 is the S4 weight average "
                   "(no R8 counterpart). The S4 weight average was also the best S4 result, so best_s4_full.pt = SWA "
                   "weights and the '3-snapshot ensemble' is effectively 1/3 best.pt + 2/3 S4 average.",
                   size=7.8, color=rc.INK_DIM)
            D.band("LEDGER  |  R9 - every epoch, with R8 seed 101 at the same epoch")
            D.new_page(D._band)
            hdr, rows, cols = ledger_rows(h9, None)
            hdr = hdr + ["R8 same ep", "Delta"]
            for i, h in enumerate(h9):
                r = vs.get(h["epoch"]) or {}
                d = rc.fnum(r.get("delta"))
                rows[i] += [fmt(rc.fnum(r.get("R8")), 4), f"{d:+.4f}" if not np.isnan(d) else "-"]
                cols[i] += [None, None if np.isnan(d) else ("#d3f9d8" if d > 0 else "#ffc9c9")]
                if h["stage"] == "s4_full_avg":
                    rows[i][1] = "S4 avg"
                if h["epoch"] in (47, 48, 49):
                    rows[i][0] += " ★"
                    cols[i][0] = "#ffe066"
            D.table(hdr, rows, [0.55, 0.9, 0.45, 0.75] + [0.66] * 10 + [0.72, 0.72, 0.66], cols, font=6.3)
            D.para("★ = the three S5 epochs whose weight average is best.pt (mean score 0.7181). Decoded test and "
                   "external results: outputs/r9/report/R9_report.pdf and the objectives report.",
                   size=8, color=rc.INK_DIM)
        D.close()
    print(f"wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
