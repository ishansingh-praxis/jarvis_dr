#!/usr/bin/env python3
"""generate_session_report.py - session / implementation record of the work on
this machine: how the study pipeline (run_all.py) was run, the job queue and
extensions around it, incidents and fixes, where every log is, a compact
comparison of the results, and the live status of R8.

Reads outputs/study (steps.csv, logs/resources.csv, tools/*.log, comparison
files) and outputs/r8 (steps.csv, logs/run_r8.log, run histories).
Output: outputs/session_report.pdf (+ .txt); previous version archived in
outputs/archive_2026-11-30/.   Re-run any time:  python generate_session_report.py
"""
from __future__ import annotations

import subprocess
from datetime import timedelta

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import report_common as rc
from report_common import Doc, fmt, SEED_COLOR, SHORT

OUT_PDF = rc.OUT / "session_report.pdf"
OUT_TXT = rc.OUT / "session_report.txt"

# Decisions and events of the session (IST). Times marked ~ come from the
# decision record rather than a log line.
TIMELINE = [
    ("30 Nov, 3:52 PM", "run_all.py launched for the study run; self-tests pass", "run"),
    ("30 Nov, 5:29-7:24 PM", "EyePACS / RETFound / lesion / FDR26 downloads; preprocessing of 35,108 images (40 min) and externals; lesion pre-training (11 min)", "run"),
    ("30 Nov - 1 Dec", "Seed 1337 trained with the old recipe; two earlier attempts aborted (balanced-only and QWK-only selection)", "run"),
    ("1 Dec", "Commits: XAI attribution/Grad-CAM fixes, training-recipe flags, fellow-eye decoder, seed diagnostics", "fix"),
    ("1 Dec, 9:16 AM", "Seed 2024 started with the new recipe (balanced selection, sampler -0.25, label-noise weights); first attempt abandoned", "run"),
    ("1 Dec, ~3:30 PM", "User approved R7 = final recipe for seed 7 (g1-soft noise weights, drop-path 0.2, layer decay 0.65, mass XAI loss)", "decision"),
    ("1 Dec, 10:41 PM", "seed7_switch.sh relaunched run_all: seed 7 training with R7", "run"),
    ("2 Dec, 8:57 AM", "Seed 7 evaluated on val / test / FDR26; screening and XAI expert-mask steps", "run"),
    ("2 Dec, 10:46 AM", "Seed 7 resumed for its remaining S4 epochs 9-14 (user: never shorten epochs or early stopping)", "decision"),
    ("2 Dec, 12:28 PM", "Seed 7 complete (45 epochs, best epoch 30 unchanged); copied to seed7_s5 for stage 5", "run"),
    ("2 Dec, ~2:20 PM", "IDRiD grading (516 images) evaluated on all seeds as an external test", "run"),
    ("2 Dec, ~3:30 PM", "Messidor-2 images added; 1,744 gradable images, 874 exams evaluated on all seeds", "run"),
    ("2 Dec, 4:25 PM", "Stage 5 corrections finished (14 epochs + weight average)", "run"),
    ("2 Dec, 5:04 PM", "Seed 2024 epochs 44-45 finished; selected epoch 35 unchanged, evaluations stay valid", "run"),
    ("2 Dec, 5:49-7:12 PM", "R8 data steps: caches + colour audit, DDR segmenter test, lesion maps for 4 cohorts, out-of-fold label noise", "r8"),
    ("2 Dec, ~7:40 PM", "R8 group-A tests: 21 tests, 5 problems found and fixed; RMLN preprocessing named", "r8"),
    ("2 Dec, 7:50 PM", "Seed comparison incl. design-A ensemble written (final_chain.sh)", "run"),
    ("2 Dec, ~9:45 PM", "R8 post-training chain built and tested on CPU (decoding, referral, 6-view TTA, XAI, final comparison)", "r8"),
    ("3 Dec, ~12:45 AM", "User: R8 is final; seeds 101/202/303 use the same recipe; pilot gate kept", "decision"),
    ("3 Dec, ~12:58 PM", "Container restart killed all jobs (comparison v3 mid-run)", "incident"),
    ("3 Dec, ~1:25 PM", "Option 3: 10 unfinished R7 ablations dropped; run_all + R8 orchestrator relaunched", "decision"),
    ("3 Dec, 1:35 PM", "run_all.py complete: comparison, ensembles, final stats, matched stats, report", "run"),
    ("3 Dec, 1:37 PM", "R8 preprocessing screen (raw) started on the GPU", "r8"),
]
KIND_COL = {"run": "#2a7fd4", "fix": "#7b5cc4", "decision": "#f59f00", "incident": "#d73027", "r8": "#c2255c"}

LOGS = [
    ("outputs/study/logs/run_all.log", "master log of the study pipeline"),
    ("outputs/study/logs/train_seed{1337,2024,7}.log", "training, one per seed; train_seed7_s5.log = stage 5"),
    ("outputs/study/logs/train_seed1337.aborted_appended.log", "aborted earlier seed-1337 attempts"),
    ("outputs/study/logs/eval_{val,test,external,idrid,messidor2}_seed<N>.log", "evaluation per split / cohort / seed"),
    ("outputs/study/logs/eval_*_seed7_s5_{best,avg}.log", "stage-5 variant evaluations"),
    ("outputs/study/logs/{screening,xai_expert_masks,comparison,ensemble_*,final_*,matched_stats}.log", "downstream steps"),
    ("outputs/study/logs/resources.csv", "CPU / RAM / GPU / disk sampled every minute"),
    ("outputs/study/seed<N>/history.csv|json", "per-epoch metrics (seed1337, seed2024, seed7, seed7_s5)"),
    ("outputs/study/seed<N>/error_analysis.log", "error analysis per seed"),
    ("outputs/study/tools/*.log", "queue scripts: seed7_switch, seed7_ext914, seeds_finish_epochs, final_chain, comparison_parallel"),
    ("outputs/study/steps.csv, run_state.json", "step status, durations, start times"),
    ("outputs/r8/logs/run_r8.log (+ .nohup.log)", "R8 orchestrator"),
    ("outputs/r8/logs/p*.log", "R8 steps: audit, caches, segmenter, label noise, screens"),
    ("outputs/r8/steps.csv", "R8 finished steps with minutes and finish time"),
    ("run_all.nohup*.log (repo root)", "console output of each run_all launch"),
    ("results_collected/", "copies of all of the above, refreshed every 3 h (sync.log)"),
]


def main():
    SC = rc.seed_comparison()
    st = rc.steps()
    live = rc.r8_live_progress()
    H = {s: rc.load_history(s) for s in rc.SEEDS}
    SEL = {s: rc.selected_epoch(s, H[s]) for s in rc.SEEDS}

    with PdfPages(OUT_PDF) as pdf:
        D = Doc(pdf, f"Session report - generated {rc.now_ist()}")
        D.band("SESSION REPORT  |  study run + R8, 30 Nov - 3 Dec 2026")
        D.new_page(D._band)
        D.title("Session report - runs, methods, status",
                f"Generated {rc.now_ist()}. All times are 12-hour IST (logs are UTC). Covers the study pipeline "
                f"(run_all.py, seeds 1337 / 2024 / 7), the jobs queued around it, incidents, logs and R8.")
        cur = live.get("current")
        sr = live["runs"].get("screen/screen_raw", {}).get("history", [])
        D.kpis([("Study pipeline", "COMPLETE", "run_all finished 3 Dec, 1:35 PM IST", rc.GOOD),
                ("Steps done", f"{sum(r['status'] == 'done' for r in st)}/{len(st)}", "steps.csv", rc.ACCENT),
                ("R8 now", (cur or "idle").replace("p6_", ""), f"{len(sr)} epochs logged", SEED_COLOR["r8"]),
                ("Disk", rc.disk_free().split(" free")[0], "free on /home", rc.MID)], height=0.08)
        D.para(f"GPU now: {rc.gpu_now()}", size=8, color=rc.INK_DIM)

        D.h1("1. Timeline")
        rows = [[t, e, k] for t, e, k in TIMELINE]
        cols = [[rc.rgb_hex(KIND_COL[k]) + "30", None, rc.rgb_hex(KIND_COL[k]) + "60"] for _, _, k in TIMELINE]
        D.table(["When (IST)", "What happened", "Kind"], rows, [1.2, 5.2, 0.7], cols, font=6.7, row_h=0.0185)

        D.band("HOW IT WAS RUN  |  run_all.py")
        D.new_page(D._band)
        D.h1("2. How the study pipeline works - run_all.py")
        for b in [
            "One command runs the whole study in a fixed order: self-test -> downloads -> preprocessing -> lesion "
            "pre-training -> for each seed: train -> evaluate val / test / external -> screening -> XAI vs expert masks "
            "-> baselines comparison -> ensembles -> final statistics -> tables, parameter registry, report.",
            "State is kept in outputs/study/steps.csv and run_state.json; finished steps are skipped on relaunch, so a "
            "crash or container restart resumes where it stopped. Training saves a checkpoint every 25 steps "
            "(mid-epoch resumable).",
            "Every step writes its own log in outputs/study/logs/; resources.csv samples CPU, RAM, GPU and disk every minute.",
            "Training per seed: 4 stages - S1 frozen backbone (5 epochs), S2 LoRA (12), S3 top third unfrozen (14), S4 "
            "full fine-tune (14) - 6,000 class-rebalanced images per epoch, full-validation selection every epoch, "
            "best.pt = best selection score, then a temperature calibrator.",
            "Evaluation: test-time augmentation on test, patient-level bootstrap CIs, 38-parameter report per seed "
            "(evaluation.json), external cohorts with the EyePACS decoder and calibrator unchanged.",
            "--force paper_tables,parameters,report rebuilds the write-up on every launch; --train-extra carries the "
            "R7 recipe flags to 03_train.py.",
        ]:
            D.bullet(b, size=8.5)
        D.para("Final command (outputs/study/tools/run_all_cmdline.txt):", size=8.5, bold=True)
        D.para("python run_all.py --seeds 7,2024,1337 --limit 35108 --grad-checkpoint --stage-epochs 5,12,14,14,0 "
               "--force paper_tables,parameters,report --train-extra \"--sampling-power -0.25 --class-weight-power 0 "
               "--select-weights qwk=0.6,macro_f1=0.4 --noise-weights outputs/study/noise_weights_g1soft.csv "
               "--drop-path 0.2 --layer-decay 0.65 --backbone-lr 2e-5 --xai-loss mass\"", size=7.2, mono=True,
               color="#364fc7")
        ax = D.axes(0.42)
        rc.gantt(ax, st)
        ax.set_title("Step timeline (IST)", fontsize=9, fontweight="bold", loc="left")

        D.new_page(D._band)
        D.h2("Time spent per phase")
        ph = {}
        for r in st:
            name, col = rc.phase_of(r["step"])
            ph.setdefault(name, [0, col])
            ph[name][0] += rc.fnum(r["seconds"], 0)
        items = sorted(ph.items(), key=lambda x: -x[1][0])
        ax = D.axes(0.2, left=0.25, width=0.68)
        ax.barh(range(len(items)), [v[0] / 3600 for _, v in items], color=[v[1] for _, v in items])
        for i, (_, v) in enumerate(items):
            ax.text(v[0] / 3600 + 0.2, i, rc.hours(v[0]), va="center", fontsize=6.5)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([k for k, _ in items], fontsize=7)
        ax.invert_yaxis()
        rc.style_axes(ax, "", "hours")
        D.h2("Machine load over the run (resources.csv)")
        res = rc.read_csv(rc.STUDY / "logs" / "resources.csv")
        if res:
            t = [rc.parse_utc(r["time"]) for r in res]
            t0 = t[0]
            x = [(a - t0).total_seconds() / 3600 for a in t]
            axs = D.row_axes(0.14, 1)
            ax = axs[0]
            ax.fill_between(x, [rc.fnum(r["gpu_util_pct"], 0) for r in res], color="#e8590c", alpha=0.35, lw=0)
            ax2 = ax.twinx()
            ax2.plot(x, [rc.fnum(r["gpu_mem_used_mb"], 0) / 1024 for r in res], color="#2a7fd4", lw=0.8)
            ax2.set_ylabel("GPU memory GB", fontsize=7, color="#2a7fd4")
            ax2.tick_params(labelsize=6)
            rc.style_axes(ax, "GPU utilisation % (orange) and memory (blue)", "", "%")
            ticks = np.arange(0, x[-1] + 1, 12)
            ax.set_xticks(ticks)
            ax.set_xticklabels([rc.ist(t0 + timedelta(hours=float(h))).replace(" IST", "") for h in ticks], fontsize=6)
            axs = D.row_axes(0.11, 1)
            ax = axs[0]
            ax.plot(x, [rc.fnum(r["disk_free_gb"]) for r in res], color="#2f9e44", lw=1)
            ax.plot(x, [rc.fnum(r["ram_used_gb"]) for r in res], color="#7b5cc4", lw=0.8)
            rc.style_axes(ax, "Disk free GB (green) and RAM used GB (purple)")
            ax.set_xticks(ticks)
            ax.set_xticklabels([rc.ist(t0 + timedelta(hours=float(h))).replace(" IST", "") for h in ticks], fontsize=6)

        D.h1("3. Jobs queued around run_all (outputs/study/tools/)")
        jobs = [
            ("seed7_switch.sh", "done", "Waited for seed 2024's evaluation, stopped run_all and relaunched it so seed 7 trains with R7."),
            ("seed7_ext914.sh", "done", "Stopped downstream jobs and resumed seed 7 from its S4 epoch-8 checkpoint for epochs 9-14."),
            ("seeds_finish_epochs.sh", "done", "Seed 7 e9-14 -> copy to seed7_s5 -> stage 5 (14 epochs) -> seed 2024 e44-45 -> re-evaluate only if the selected epoch changed (it did not)."),
            ("final_chain.sh", "done", "Error analysis, design-A embeddings and ensemble, seed comparison (scripts/35) after seeds 2024 and 7."),
            ("comparison_parallel.sh (v2/v3)", "partial", "Baselines in parallel, proposed variants alone (~72 GB each). v3 died in the 3 Dec restart; 10 R7 ablations dropped by decision."),
            ("sync_results_collected.sh", "running", "Copies logs, tables and reports into results_collected/ every 3 hours."),
        ]
        for name, s, txt in jobs:
            D.status(name, s, txt, size=8.3)

        D.band("INCIDENTS AND FIXES")
        D.h1("4. Incidents, fixes and decisions")
        inc = [
            ("Seed 1337 attempts aborted", "fix", "Balanced-only and QWK-only selection runs stopped; final 1337 uses 0.5 QWK + 0.3 F1 + 0.2 min recall. QWK-only tuning had raised QWK 0.054 but cut G2 recall 0.51 -> 0.28, so the balanced objective was adopted."),
            ("XAI attribution / Grad-CAM bugs", "fix", "Fixed (commit cd91df5); seed 1337's XAI metrics re-measured after the fix; lesion-evidence maps scored against expert masks."),
            ("Seed 2024 first run", "fix", "Abandoned after 7 epochs (seed2024_run1_abandoned); rerun with the full new recipe."),
            ("Seed 7 S4 ended at epoch 8 of 14", "fix", "Resumed for S4 epochs 9-14 so every seed has the planned epochs; best epoch stayed 30."),
            ("abl_no_moe out of memory", "dropped", "OOM even at batch 16; dropped with the other unfinished R7 ablations."),
            ("Container restart (3 Dec ~12:58 PM)", "failed", "All nohup jobs died; nothing lost thanks to resumable checkpoints; run_all and R8 relaunched ~1:25 PM."),
            ("Collapsed baselines", "partial", "vit_base, convnext_tiny, deit_small, swin_tiny, dinov2_small predict only grade 0 (QWK 0); under CPU investigation."),
            ("R8 tests found 5 problems", "fix", "Ungradable rule, label-noise rule, lesion-loss balance (322 -> 6.8), selection window lost on resume, dry-run bug - all fixed and re-tested."),
            ("Disk at 92%", "partial", f"{rc.disk_free()}; ~23 GB of obsolete .pt files identified for deletion (needs the user to run it)."),
        ]
        for lab, s, txt in inc:
            D.status(lab, {"fix": "done"}.get(s, s), txt, size=8.3)

        D.band("RESULTS  |  comparative summary")
        D.new_page(D._band)
        D.h1("5. Comparative results (test set, EyePACS, 5,266 images)")
        tb = SC.get("test", {}).get("bootstrap", {})
        keys = [("balanced", "Balanced"), ("qwk", "QWK"), ("macro_f1", "Macro-F1"), ("accuracy", "Acc"),
                ("ref_auc", "Ref AUC")] + [(f"recall_g{g}", f"G{g} rec") for g in range(5)]
        rows, cols = [], []
        vals = {k: [tb.get(f"seed{s}", {}).get(k, [np.nan])[0] for s in rc.SEEDS] for k, _ in keys}
        for i, s in enumerate(rc.SEEDS):
            rows.append([f"{SHORT[s]} (epoch {SEL[s]})"] + [fmt(vals[k][i]) for k, _ in keys])
            cols.append([rc.rgb_hex(SEED_COLOR[s]) + "33"] + [rc.col_scale(vals[k])[i] for k, _ in keys])
        D.table(["Seed"] + [l for _, l in keys], rows, [1.5] + [0.7] * 10, cols, font=7)
        axs = D.row_axes(0.22, 2, gap=0.08)
        x = np.arange(5)
        for i, s in enumerate(rc.SEEDS):
            axs[0].bar(x + (i - 1) * 0.26, [vals[f"recall_g{g}"][i] for g in range(5)], 0.26, color=SEED_COLOR[s],
                       label=SHORT[s])
        axs[0].set_xticks(x)
        axs[0].set_xticklabels([f"G{g}" for g in range(5)], fontsize=7)
        rc.style_axes(axs[0], "Per-grade recall, test")
        axs[0].legend(fontsize=6.5)
        EXT = rc.external_rows()
        E = {(r["cohort"], r["model"]): r for r in EXT}
        cohorts = ["EyePACS test (internal)", "Messidor-2", "IDRiD", "FDR26"]
        for i, m in enumerate(["seed 1337", "seed 2024", "seed 7", "3-seed ensemble"]):
            col = [SEED_COLOR["1337"], SEED_COLOR["2024"], SEED_COLOR["7"], SEED_COLOR["ensemble"]][i]
            axs[1].bar(np.arange(4) + (i - 1.5) * 0.2, [E.get((c, m), {}).get("balanced", np.nan) for c in cohorts],
                       0.2, color=col, label=m)
        axs[1].set_xticks(range(4))
        axs[1].set_xticklabels(["EyePACS", "Messidor-2", "IDRiD", "FDR26"], fontsize=7)
        axs[1].set_ylim(0.4, 0.7)
        rc.style_axes(axs[1], "Balanced score by cohort")
        axs[1].legend(fontsize=6, ncol=2)
        D.bullet("Seed 2024 is best on the internal test, Messidor-2 and IDRiD; R7 (seed 7) is best on FDR26 and "
                 "grade-3 recall; 1337 has the highest G1/G2 recall but the lowest G0 recall and worst calibration.")
        D.bullet("R7 vs 2024 on test: QWK -0.012 (significant), balanced -0.008 (n.s.), G2 recall -0.043 (significant), "
                 "G3 recall +0.048 (n.s.).")
        D.bullet("Stage 5 on seed 7: balanced 0.602 (best) / 0.588 (avg) vs R7 0.624; G1 recall 0.25 / 0.26 vs 0.13.")
        D.bullet("Matched-budget baselines: proposed 'complete' QWK 0.741 vs best valid CNN 0.650 (regnety_016); "
                 "5 transformer baselines collapsed (invalid).")
        D.para("Full detail with CIs, paired tests, confusion matrices, calibration, screening and XAI: "
               "outputs/objectives_fulfillment_report.pdf; per-epoch detail: outputs/epoch_ledger.pdf.",
               size=8, color=rc.INK_DIM)

        D.band("R8  |  live status")
        D.new_page(D._band)
        D.h1("6. R8 - current status", color=SEED_COLOR["r8"])
        D.para(f"Orchestrator: r8/run_r8.py (log outputs/r8/logs/run_r8.log). Running now: {cur or 'nothing'}"
               + (f" - {live.get('what')}, started {live.get('started_ist')}." if cur else ".")
               + (f"\nLast progress line: {live['last_line']}" if live.get("last_line") else ""), size=8.3)
        rows, cols = [], []
        for r in rc.r8_steps():
            rows.append([r["step"], "done" if r["rc"] == "0" else f"rc {r['rc']}", f"{rc.fnum(r['minutes']):.1f} min",
                         rc.ist(r["finished_utc"])])
            cols.append([None, "#d3f9d8" if r["rc"] == "0" else "#ffc9c9", None, None])
        D.h2("Finished R8 steps (outputs/r8/steps.csv)")
        D.table(["Step", "Result", "Time", "Finished"], rows, [2, 0.8, 0.8, 1.4], cols, font=7.4)
        D.h2("Queue from here (validation-only decisions)")
        queue = [
            ("S1 screen raw", "running" if cur == "p6_screen_raw" else "queued", f"{len(sr)} of 8 epochs logged; ~2.5 h per screen"),
            ("S1 screen RMLN-G, RMLN-LC", "queued", "then p6_choose: best mean of last 3 val epochs, ties to the simpler"),
            ("S0 seed 202 / S2 ALPP off / S3 lesion 0.1 / S7 lesion off", "queued", "r8_08_decide.py adopts changes only beyond the seed-noise floor"),
            ("Pilot, 16 epochs, + report", "queued", "GO if val balanced >= 0.629, G1 >= 0.25 with G0 >= 0.85, lesion loss falling"),
            ("Pilot val eval, decoding, XAI", "queued", "validation + expert-mask sets only; test and externals kept for final models"),
            ("User decision", "waiting", "main run starts only with run_r8.py --confirm-main"),
            ("Main seeds 101, 202, 303", "waiting", "same recipe for all three, ~20 h per seed; P13 baselines/ablations gated by --p13"),
        ]
        for a, s, t in queue:
            D.status(a, s, t, size=8.3)
        if sr:
            D.h2("R8 screen (raw) - validation so far")
            ax = D.axes(0.16)
            ep = list(range(1, len(sr) + 1))
            ax.plot(ep, [h["val_balanced"] for h in sr], "-o", color=SEED_COLOR["r8"], label="balanced")
            ax.plot(ep, [h.get("val_quadratic_weighted_kappa") for h in sr], "-s", color="#495057", label="QWK")
            ax.plot(ep, [h.get("val_recall_grade_1") for h in sr], "-^", color=rc.GRADE_COLORS[1], label="G1 recall")
            ax.axhline(0.629, color=rc.GOOD, ls="--", lw=0.8)
            ax.text(len(sr), 0.635, "pilot GO bar 0.629", fontsize=6, color=rc.GOOD, ha="right")
            rc.style_axes(ax, "", "screen epoch")
            ax.legend(fontsize=6.5)

        D.band("REFERENCE  |  logs and environment")
        D.new_page(D._band)
        D.h1("7. Where every log is")
        D.table(["Path", "Contents"], [list(x) for x in LOGS], [3.2, 3.2],
                [["#e7f5ff", None] for _ in LOGS], font=6.8, row_h=0.02)
        D.h1("8. Environment")
        try:
            py = subprocess.run(["python", "--version"], capture_output=True, text=True).stdout.strip()
        except Exception:
            py = "n/a"
        D.table(["Item", "Value"], [["GPU", rc.gpu_now()], ["Disk", rc.disk_free()], ["Python", py],
                                    ["Branch", "study-run-fixes"], ["Previous reports", "outputs/archive_2026-11-30/"]],
                [1, 4], None, font=7.4)
        D.close(OUT_TXT)
    print(f"wrote {OUT_PDF} and {OUT_TXT}")


if __name__ == "__main__":
    main()
