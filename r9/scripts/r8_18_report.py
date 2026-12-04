#!/usr/bin/env python3
"""R8 report (PDF + text twin) - seed 101 results next to every earlier run.

User decision 4 Dec 2026: final comparison + PDF on R8 seed 101 as soon as seed 101 and the fixed baselines are done;
seeds 202 / 303 and the P13 ablations follow later (the report says so and fills them in when present).

Reads (every source optional - a missing one prints a note, never a crash):
  outputs/r8/seed101/{history.csv, decode/decoded_results.json, xai/xai_eval.json}
  outputs/r8/seed101_s4run1_lr1e-4_archive/history.csv, outputs/r8/seed101_v1_rmlnlc_aug/history.csv
  outputs/r8/final_comparison_seed101/final_comparison.json   (r8_13: identical decoding + paired tests)
  outputs/r8/old_seeds_decode/seed{7,2024,1337}/decoded_results.json
  outputs/study/seed{7,2024,1337,7_s5}/history.csv
  outputs/study/comparison_v2/comparison.json                (fixed baselines, matched 224 px / 6-epoch protocol)
  outputs/r8/sens/final_settings.json, outputs/r8/baselines/lesion_feature_baseline_val.json
Output: <out>/R8_report.pdf, <out>/R8_report.txt, <out>/tables/*.csv

    python r8/scripts/r8_18_report.py --out outputs/r8/report
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_common as rc  # noqa: E402
from report_common import Doc, fmt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

try:
    from r8_13_final_comparison import PUBLISHED, NAMES as COHORT_NAMES  # noqa: E402
except Exception:                                                        # noqa: BLE001
    PUBLISHED, COHORT_NAMES = [], {}

R8 = ROOT / "outputs" / "r8"
STUDY = ROOT / "outputs" / "study"
COHORTS = ("internal", "messidor2", "idrid", "idrid_official", "fdr26")
CNAME = {"internal": "EyePACS internal test", "messidor2": "Messidor-2", "idrid": "IDRiD (all 516)",
         "idrid_official": "IDRiD official test (103)", "fdr26": "FDR26", **COHORT_NAMES}
RUNS = [  # (label, history path, colour)
    ("R8 seed 101", R8 / "seed101" / "history.csv", "#0e7c86"),
    ("R8 s4 run 1 (lr 1e-4)", R8 / "seed101_s4run1_lr1e-4_archive" / "history.csv", "#74c0fc"),
    ("R8 v1 (RMLN-LC + aug, stopped)", R8 / "seed101_v1_rmlnlc_aug" / "history.csv", "#adb5bd"),
    ("R7 seed 7", STUDY / "seed7" / "history.csv", "#e8590c"),
    ("R7 seed 7 + S5 corrections", STUDY / "seed7_s5" / "history.csv", "#f59f00"),
    ("seed 2024 (newer recipe)", STUDY / "seed2024" / "history.csv", "#2a7fd4"),
    ("seed 1337 (old recipe)", STUDY / "seed1337" / "history.csv", "#7b5cc4"),
]
OLD = [("R7_seed7", "7"), ("seed2024", "2024"), ("seed1337", "1337")]


def jl(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                                    # noqa: BLE001
        return None


def hist(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for r in csv.DictReader(p.open()):
        try:
            q, f = float(r["val_quadratic_weighted_kappa"]), float(r["val_f1_macro"])
        except (KeyError, ValueError):
            continue
        r = dict(r)
        r["bal"] = 0.6 * q + 0.4 * f
        r["ep"] = int(float(r["epoch"]))
        out.append(r)
    return out


def summarise(h: list[dict]) -> dict | None:
    if not h:
        return None
    b = np.array([r["bal"] for r in h])
    i = int(b.argmax())
    w = np.convolve(b, np.ones(3) / 3, "valid") if len(b) >= 3 else b
    j = int(w.argmax())
    r = h[i]
    e16 = [x["bal"] for x in h if x["ep"] == 16]
    first = [x["ep"] for x in h if x["bal"] >= 0.63]
    return {"epochs": h[-1]["ep"], "best_ep": r["ep"], "stage": r.get("stage", ""), "best": b[i],
            "win3": float(w[j]), "win3_eps": f"{h[j]['ep']}-{h[min(j + 2, len(h) - 1)]['ep']}",
            "qwk": float(r["val_quadratic_weighted_kappa"]), "f1": float(r["val_f1_macro"]),
            "ref": float(r.get("val_auc_referable_dr", "nan") or "nan"),
            "rec": [float(r.get(f"val_recall_grade_{g}", "nan") or "nan") for g in range(5)],
            "e16": e16[0] if e16 else np.nan, "first063": first[0] if first else None}


def ci_str(d: dict | None) -> str:
    if not isinstance(d, dict):
        return fmt(d)
    return f"{d['point']:.3f} [{d['lo']:.3f}-{d['hi']:.3f}]"


def write_csv(path: Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=R8 / "report")
    ap.add_argument("--seed-dir", type=Path, default=R8 / "seed101")
    ap.add_argument("--comparison", type=Path, default=R8 / "final_comparison_seed101")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tables = a.out / "tables"

    fs = jl(R8 / "sens" / "final_settings.json") or {}
    dec = jl(a.seed_dir / "decode" / "decoded_results.json")
    cmpj = jl(a.comparison / "final_comparison.json")
    xai = jl(a.seed_dir / "xai" / "xai_eval.json")
    old_dec = {n: jl(R8 / "old_seeds_decode" / f"seed{o}" / "decoded_results.json") for n, o in OLD}
    lesion_gbm = jl(R8 / "baselines" / "lesion_feature_baseline_val.json")
    base = jl(STUDY / "comparison_v2" / "comparison.json")
    base_done = (STUDY / "comparison_v2" / "ATTEMPTED").exists()
    H = {lab: hist(p) for lab, p, _ in RUNS}
    S = {lab: summarise(h) for lab, h in H.items()}
    r8s = S["R8 seed 101"]

    with PdfPages(a.out / "R8_report.pdf") as pdf:
        D = Doc(pdf, f"R8 report - generated {rc.now_ist()}", landscape=True)
        D.band("R8 - seed 101 results and comparison with all earlier runs")
        D.new_page(D._band)
        D.title("R8 results: seed 101 vs every earlier run",
                "RETFound Plus-LAFT-XAI diabetic-retinopathy grading. Balanced = 0.6 x QWK + 0.4 x macro-F1 "
                "(the study's selection objective). R8 is reported as its own recipe; seeds 1337 / 2024 / 7 keep "
                "their own recipes.")
        kp = []
        if r8s:
            kp.append(("Validation balanced (best epoch, raw)", fmt(r8s["best"]), f"epoch {r8s['best_ep']} ({r8s['stage']})", rc.ACCENT))
        if dec and "internal" in dec:
            bp = dec["internal"]["balanced_point"]
            kp.append(("Internal test balanced (decoded)", fmt(bp["balanced"]["point"]), f"QWK {fmt(bp['qwk']['point'])}", rc.GOOD))
            kp.append(("Internal test referable AUC", fmt(bp["auc_referable"]), f"STDR AUC {fmt(bp['auc_sight_threatening'])}", rc.GOOD))
        if dec and "messidor2" in dec:
            bp = dec["messidor2"]["balanced_point"]
            kp.append(("Messidor-2 referable AUC", fmt(bp["auc_referable"]), f"balanced {fmt(bp['balanced']['point'])}", "#2a7fd4"))
        if kp:
            D.kpis(kp[:4])
        D.h1("Status")
        D.status("R8 seed 101", "done" if dec else "running",
                 "48 epochs (5/12/14/14/3 at 8,000 images/epoch); 6-view TTA predictions, validation-fitted decoding, "
                 "XAI vs expert masks." + ("" if dec else " Test / external results not yet available."))
        D.status("Fixed baselines (18 models)", "done" if base_done else "queued",
                 "Re-run with per-model input normalisation, backbone lr 3e-5, 1-epoch warmup (matched 224 px / 6-epoch protocol).")
        D.status("Seeds 202 / 303 + 3-seed ensemble", "queued",
                 "Same recipe, only --seed differs. Not started: the user launches them after this report.")
        D.status("P13 ablations", "queued", "Plain RETFound with the R8 recipe; no lesion maps (runs 3-4 under review). "
                 "Not started: the user decides after this report.")
        D.h1("The R8 recipe (final, 3-4 Dec 2026)")
        for t in [
            f"Input: {fs.get('r8_preproc', 'raw')} fundus (RMLN-LC tested in v1 and dropped); ALPP {'off' if fs.get('no_alpp', True) else 'on'}; "
            f"crop window {fs.get('crop_size', 320)} px.",
            f"Lesion pathway: own DDR-trained segmenter -> lesion maps (MA / HE / EX / SE), lesion loss weight "
            f"{fs.get('lesion_weight', 0.3)}; contrastive loss {fs.get('contrastive_weight', 0.0)}; XAI weight per stage "
            f"{fs.get('xai_weight', 'n/a')}.",
            "Labels: out-of-fold label-noise weights (confident + fellow-eye-supported flags only).",
            "Schedule: S1 frozen 5 / S2 LoRA 12 / S3 unfreeze 14 / S4 full fine-tune 14 / S5 cRT 3 epochs, 8,000 images "
            "per epoch, patience 14, 3-epoch averaged selection.",
            f"Stage-4 corrections: {', '.join(fs.get('stage_overrides', [])) or 'none'} (run 1 at lr 1e-4 overfit; "
            "rerun from the stage-3-end snapshot).",
            "Evaluation: 6-view TTA; calibration, fellow-eye blend, cut-offs and referral threshold all fitted on "
            "validation only, applied unchanged to test and the external cohorts.",
        ]:
            D.bullet(t, size=8.5)

        # ---------------- validation ----------------
        D.band("Validation - every run, same patient split")
        D.new_page(D._band)
        D.h1("Best validation epoch per run (raw model output, before decoding)")
        hdr = ["Run", "Epochs", "Best ep (stage)", "Balanced", "Best 3-ep avg", "QWK", "F1", "Ref AUC",
               "Recall G0/G1/G2/G3/G4", "At epoch 16"]
        rows = []
        for lab, _, _ in RUNS:
            s = S[lab]
            if not s:
                continue
            rows.append([lab, s["epochs"], f"{s['best_ep']} ({s['stage'].split('_')[0]})", fmt(s["best"]),
                         f"{fmt(s['win3'])} ({s['win3_eps']})", fmt(s["qwk"]), fmt(s["f1"]), fmt(s["ref"]),
                         " / ".join(f"{x:.2f}" for x in s["rec"]), fmt(s["e16"])])
        if lesion_gbm and "val" in lesion_gbm:
            v = lesion_gbm["val"]
            rows.append(["Lesion-feature GBM baseline", "-", "-", fmt(v["balanced"]), "-", fmt(v["qwk"]), fmt(v["f1"]),
                         fmt(v["auc_referable"]), " / ".join(f"{x:.2f}" for x in v["recall"]), "-"])
        cols = rc.col_scale([r[3] for r in rows])
        D.table(hdr, rows, [2.6, 0.7, 1.1, 0.8, 1.2, 0.7, 0.7, 0.7, 2.0, 0.8],
                cell_colors=[[None, None, None, c] + [None] * 6 for c in cols], font=6.6)
        write_csv(tables / "validation_runs.csv", hdr, rows)
        D.para("Caution: R8 uses its own image cache and pipeline; the patient split is identical. The decoded "
               "comparison on the following pages puts every model through the same decoder.", size=8, color=rc.INK_DIM)

        ax = D.axes(0.42)
        for lab, _, col in RUNS:
            h = H[lab]
            if h:
                ax.plot([r["ep"] for r in h], [r["bal"] for r in h], color=col, lw=2.2 if lab == "R8 seed 101" else 1.1,
                        label=lab, alpha=1 if lab == "R8 seed 101" else 0.8)
        ax.axhline(0.63, color=rc.INK_DIM, lw=0.7, ls="--")
        ax.set_xlabel("epoch"); ax.set_ylabel("validation balanced")
        ax.set_ylim(0.35, 0.72); ax.grid(alpha=0.25); ax.legend(fontsize=6.5, ncol=2, loc="lower right")
        ax.set_title("Validation balanced score per epoch (dashed: 0.63, the plateau of every earlier recipe)", fontsize=8.5)
        D.spacer(0.035)

        a1, a2 = H["R8 s4 run 1 (lr 1e-4)"], H["R8 seed 101"]
        if a1 and a2:
            D.ensure(0.16)
            D.h2("Stage 4: run 1 (backbone lr 1e-4) vs rerun (lr 5e-5, XAI weight held at 0.02)")
            m1 = {r["ep"]: r["bal"] for r in a1 if r["ep"] >= 32}
            m2 = {r["ep"]: r["bal"] for r in a2 if r["ep"] >= 32}
            eps = sorted(set(m1) | set(m2))
            D.table(["Epoch"] + [str(e) for e in eps],
                    [["Run 1"] + [fmt(m1.get(e)) for e in eps], ["Rerun"] + [fmt(m2.get(e)) for e in eps]], font=6.6)

        # ---------------- test / external ----------------
        D.band("Test and external cohorts - R8 seed 101, validation-fitted decoding")
        D.new_page(D._band)
        D.h1("R8 seed 101 on the held-out test set and the external cohorts")
        if dec:
            hdr = ["Cohort", "n", "Balanced [95% CI]", "QWK [95% CI]", "F1", "Acc", "Ref AUC", "STDR AUC",
                   "Recall G0-G4", "ECE", "Bias"]
            rows = []
            for c in COHORTS:
                if c not in dec:
                    continue
                bp = dec[c]["balanced_point"]
                rows.append([CNAME.get(c, c), bp.get("n", ""), ci_str(bp["balanced"]), ci_str(bp["qwk"]),
                             ci_str(bp["f1"]).split(" ")[0], ci_str(bp["acc"]).split(" ")[0], fmt(bp["auc_referable"]),
                             fmt(bp["auc_sight_threatening"]), " / ".join(f"{x:.2f}" for x in bp["recall"]),
                             fmt(bp.get("ece")), f"{bp.get('grade_bias', np.nan):+.2f}"])
            D.table(hdr, rows, [1.9, 0.5, 1.6, 1.6, 0.6, 0.6, 0.7, 0.7, 1.9, 0.6, 0.5], font=6.3)
            write_csv(tables / "r8_seed101_cohorts.csv", hdr, rows)
            D.h2("Referral: automatic decisions (uncertain / ungradable images go to a grader)")
            hdr = ["Cohort", "Auto coverage", "Ungradable", "Missed referable (auto / all)",
                   "False referable (auto / all)", "Balanced on auto"]
            rows = []
            for c in COHORTS:
                r = (dec.get(c) or {}).get("referral")
                if r:
                    rows.append([CNAME.get(c, c), fmt(r["coverage_auto"], 2), r["ungradable"],
                                 f"{r['auto_FN_referable']} / {r['all_FN_referable']}",
                                 f"{r['auto_FP_referable']} / {r['all_FP_referable']}", fmt(r["auto_balanced"])])
            D.table(hdr, rows, font=6.8)
            dd = dec.get("decoders", {})
            D.para(f"Decoder fitted on {dd.get('fitted_on', 'validation')}: fellow-eye weight {dd.get('fellow_weight')}, "
                   f"balanced cut-offs {dd.get('cuts_balanced')}, referral entropy threshold "
                   f"{fmt(dd.get('referral_entropy_tau'))}.", size=7.5, color=rc.INK_DIM)
        else:
            D.para("Not available yet: outputs/r8/seed101/decode/decoded_results.json (written after the 6-view TTA "
                   "predictions and decoding).", color=rc.BAD)

        # ---------------- paired comparison ----------------
        D.band("R8 seed 101 vs seeds 7 / 2024 / 1337 - identical decoding, paired tests")
        D.new_page(D._band)
        D.h1("Paired comparison on identical images")
        if cmpj:
            D.para("Every model was decoded by the same validation-fitted procedure. Delta = R8 seed 101 minus "
                   "comparator; 95% CI from a paired patient-level bootstrap; p Holm-corrected within each cohort; "
                   "referable-AUC difference tested with DeLong.", size=8)
            for c in COHORTS:
                cj = cmpj.get(c)
                if not cj:
                    continue
                D.h2(CNAME.get(c, c))
                models = [k for k in cj if "_vs_" not in k]
                rows = [[m, fmt(cj[m]["balanced"]), fmt(cj[m]["qwk"]), fmt(cj[m]["auc_referable"]), fmt(cj[m]["auc_stdr"])]
                        for m in models]
                cols = rc.col_scale([r[1] for r in rows])
                D.table(["Model", "Balanced", "QWK", "Ref AUC", "STDR AUC"], rows,
                        cell_colors=[[None, cc, None, None, None] for cc in cols], font=7)
                prs = []
                for k, v in cj.items():
                    if "_vs_" not in k:
                        continue
                    db, dq, dl, hp = v["d_balanced"], v["d_qwk"], v["delong"], v["holm_p"]
                    prs.append([k.split("_vs_")[1], f"{db['delta']:+.3f} [{db['lo']:+.3f}, {db['hi']:+.3f}]", f"{hp[0]:.3g}",
                                f"{dq['delta']:+.3f} [{dq['lo']:+.3f}, {dq['hi']:+.3f}]", f"{hp[1]:.3g}",
                                f"{dl['auc_a'] - dl['auc_b']:+.3f}", f"{hp[2]:.3g}"])
                if prs:
                    D.table(["vs", "Delta balanced [CI]", "p", "Delta QWK [CI]", "p", "Delta ref AUC", "DeLong p"], prs,
                            [1.2, 1.9, 0.6, 1.9, 0.6, 0.9, 0.8], font=6.8)
                    write_csv(tables / f"paired_{c}.csv", ["vs", "d_balanced", "p", "d_qwk", "p", "d_refauc", "p"], prs)
        else:
            D.para("Not available yet: outputs/r8/final_comparison_seed101/final_comparison.json (r8_13, runs after "
                   "the fixed baselines).", color=rc.BAD)
            rows = []
            for n, d in old_dec.items():
                if d and "internal" in d:
                    bp = d["internal"]["balanced_point"]
                    rows.append([n, fmt(bp["balanced"]["point"]), fmt(bp["qwk"]["point"]), fmt(bp["f1"]["point"]),
                                 fmt(bp["auc_referable"])])
            if rows:
                D.h2("Earlier seeds, same decoder (internal test) - the bar R8 has to clear")
                D.table(["Model", "Balanced", "QWK", "F1", "Ref AUC"], rows, font=7)

        # ---------------- XAI ----------------
        D.band("Explainability vs expert lesion masks")
        D.new_page(D._band)
        D.h1("XAI vs expert masks (IDRiD segmentation + DDR test)")
        if xai and "ALL" in xai:
            x = xai["ALL"]
            rows = []
            for mth, lab in (("hires_gxi", "High-res gradient x input"), ("token_cam", "Last-block token CAM"),
                             ("lesion_ev", "Lesion-expert evidence"), ("random", "Random baseline")):
                if f"{mth}_pointing" in x:
                    rows.append([lab, fmt(x[f"{mth}_pointing"]), fmt(x[f"{mth}_aupr"]), fmt(x.get(f"{mth}_dice_topk"))])
            D.table(["Method", "Pointing game", "AUPR", "Dice@k"], rows, font=7.5)
            write_csv(tables / "xai.csv", ["method", "pointing", "aupr", "dice_topk"], rows)
            if "sanity_randomised_rank_corr" in xai:
                D.para(f"Model-randomisation sanity check (rank correlation with randomised weights; low = maps depend on "
                       f"the trained model): {xai['sanity_randomised_rank_corr']}", size=8)
        else:
            D.para("Not available yet: outputs/r8/seed101/xai/xai_eval.json.", color=rc.BAD)

        # ---------------- baselines ----------------
        D.band("Baselines")
        D.new_page(D._band)
        D.h1("Fixed baselines (matched 224 px, 6-epoch protocol)")
        D.para("These 18 baselines were re-run after the 3 Dec fix (per-model input normalisation, backbone lr 3e-5, "
               "head 3e-4, 1-epoch warmup; the first run collapsed every LayerNorm network to QWK 0). They follow a "
               "short matched protocol and have no validation predictions, so they cannot be decoded like R8: compare "
               "them with each other and with 'complete' (the R7 architecture under the same protocol), not "
               "directly with R8's full-length numbers.", size=8)
        if base and base_done:
            rows = []
            for k, v in base.items():
                q = v.get("quadratic_weighted_kappa", v.get("qwk"))
                f = v.get("f1_macro")
                b = 0.6 * q + 0.4 * f if q is not None and f is not None else np.nan
                rows.append([k, v.get("family", ""), f"{(v.get('trainable_params') or 0) / 1e6:.1f}M", fmt(q), fmt(f), fmt(b),
                             fmt(v.get("auc_referable_dr")), fmt(v.get("train_minutes"), 0)])
            rows.sort(key=lambda r: -rc.fnum(r[5]))
            cols = rc.col_scale([r[5] for r in rows])
            hdr = ["Model", "Family", "Trainable", "QWK", "F1", "Balanced", "Ref AUC", "Train min"]
            D.table(hdr, rows, [1.8, 1.0, 0.8, 0.7, 0.7, 0.8, 0.7, 0.7],
                    cell_colors=[[None] * 5 + [c, None, None] for c in cols], font=6.8)
            write_csv(tables / "baselines_v2.csv", hdr, rows)
        else:
            D.para("Not available yet: the fixed-baseline rerun (outputs/study/comparison_v2) has not finished.", color=rc.BAD)

        # ---------------- published ----------------
        if PUBLISHED:
            D.h1("Published results (context only)")
            D.para("Values are from memory and must be verified against each paper before citing. Most use different "
                   "training data, label sets or test sets, so they are context, not head-to-head comparisons.",
                   size=8, color=rc.BAD)
            D.table(["Study", "Training data", "Test set", "Metric", "Reported"], [list(p) for p in PUBLISHED],
                    [2.0, 2.4, 1.6, 1.0, 0.8], font=6.5)

        # ---------------- limitations ----------------
        D.h1("Limitations and what is still to come")
        for t in [
            "Single seed: seed-to-seed spread of earlier recipes was 0.003-0.006 balanced; differences below ~0.01 "
            "need seeds 202 / 303 before they can be claimed.",
            "No component attribution yet: R8 changed preprocessing, lesion pathway, label-noise weights, stage 4, "
            "selection and decoding together. The P13 ablations (plain RETFound with the R8 recipe; no lesion maps) "
            "are needed to say which change produced the gain.",
            "Grade 1 (mild DR) recall stays low in every run, R8 included.",
            "Old seeds and R8 use different image caches; the decoded comparison removes decoder differences but not "
            "cache differences.",
            "Kaggle's official test labels are not used; claims are internal test, Messidor-2, IDRiD official split "
            "and FDR26, all with validation-fitted decoding.",
        ]:
            D.bullet(t, size=8.5)
        D.close(a.out / "R8_report.txt")
    print(f"[saved] {a.out / 'R8_report.pdf'}")


if __name__ == "__main__":
    main()
