#!/usr/bin/env python3
"""R8 P14 - final comparison and paper tables (CPU).

Every model is first decoded by the SAME validation-fitted procedure (r8_09_decode.py), so differences come from the
model, not the decoder. Earlier runs are additionally listed "as reported" (their own decoder) for transparency.
  Table 1  per cohort x model: balanced, QWK (95% patient-level CI), F1, accuracy, referable / STDR AUC, per-grade
           recall, grade bias, ECE after calibration
  Table 2  paired tests of the REFERENCE model (R8) vs every comparator on identical images: delta balanced, delta QWK
           (paired patient-level bootstrap, two-sided p), referable-AUC DeLong p; Holm-corrected within each cohort
  Table 3  referral: automatic coverage, missed / false referable DR among automatic decisions
  Table 4  published results (values to verify against the papers before citing) next to ours
  Table 5  XAI vs expert masks (if an xai_eval.json is given)

    python scripts/r8_13_final_comparison.py --ref R8=<decode dir> --cmp "seed 7 (R7)=<decode dir>" ... --out <dir>
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr import stats as S  # noqa: E402

COHORTS = ("internal", "messidor2", "idrid", "idrid_official", "fdr26")
NAMES = {"internal": "EyePACS internal test", "messidor2": "Messidor-2", "idrid": "IDRiD (all 516)",
         "idrid_official": "IDRiD official test split (103)", "fdr26": "FDR26"}
PUBLISHED = [  # (study, training data, test set, metric, value) - from memory: VERIFY before citing
    ("Kaggle 2015 winner (Graham)", "Kaggle EyePACS, full resolution, ensemble", "official Kaggle test (53k)", "QWK", "~0.85"),
    ("Gulshan et al. 2016, JAMA", "~128k images, 3-7 graders each (private)", "Messidor-2", "referable AUC", "~0.99"),
    ("Gargeya & Leng 2017, Ophthalmology", "EyePACS", "Messidor-2", "AUC", "~0.94"),
    ("Voets et al. 2019, PLoS One", "public Kaggle EyePACS only", "Messidor-2", "referable AUC", "~0.85"),
    ("Zhou et al. 2023 (RETFound), Nature", "fine-tuned on each target set (in-domain)", "IDRiD / Messidor-2", "macro AUROC", "~0.82 / ~0.88"),
]


def bal(y, p, w=None):
    return 0.6 * S.qwk(y, p, w) + 0.4 * S.macro_f1(y, p, w)


def holm(ps):
    order = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out


def load(d, cohort):
    f = Path(d) / f"decoded_{cohort}.npz"
    return {k: v for k, v in np.load(f, allow_pickle=True).items()} if f.exists() else None


def align(a, b):
    """Restrict two decoded sets to their common images, same order."""
    ib = {x: i for i, x in enumerate(b["image_id"])}
    ia = [i for i, x in enumerate(a["image_id"]) if x in ib]
    jb = [ib[a["image_id"][i]] for i in ia]
    return ({k: (v[ia] if isinstance(v, np.ndarray) and len(v) == len(a["image_id"]) else v) for k, v in a.items()},
            {k: (v[jb] if isinstance(v, np.ndarray) and len(v) == len(b["image_id"]) else v) for k, v in b.items()})


def ci(f, z, pred, n):
    r = S.cluster_bootstrap(f, z["patient_id"], z["y"], pred, n_boot=n)
    return f"{r['point']:.3f} [{r['lo']:.3f}–{r['hi']:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="NAME=decode_dir of the reference model (R8)")
    ap.add_argument("--cmp", nargs="+", default=[], help="NAME=decode_dir of comparators")
    ap.add_argument("--xai", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    models = dict(x.split("=", 1) for x in [a.ref] + a.cmp); ref = a.ref.split("=", 1)[0]
    md, js = ["# R8 final comparison", "",
              "All models decoded by the same validation-fitted procedure (calibration, fellow-eye blend, cut-offs). "
              "95% CIs: patient-level bootstrap. Balanced = 0.6·QWK + 0.4·macro F1.", ""], {}
    for c in COHORTS:
        sets = {n: load(d, c) for n, d in models.items()}
        sets = {n: z for n, z in sets.items() if z is not None}
        if ref not in sets:
            continue
        md += [f"## {NAMES[c]}", "", "| model | n | balanced | QWK | F1 | acc | ref. AUC | STDR AUC | recall G0–G4 | bias |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        js[c] = {}
        for n, z in sets.items():
            p = z["pred_balanced"]; y = z["y"]
            rec = [f"{(p[y == g] == g).mean():.2f}" if (y == g).any() else "–" for g in range(5)]
            ra = S.auc((y >= 2).astype(int), z["p_referable"]) if 0 < (y >= 2).sum() < len(y) else float("nan")
            sa = S.auc((y >= 3).astype(int), z["p_stdr"]) if 0 < (y >= 3).sum() < len(y) else float("nan")
            md.append(f"| {n} | {len(y)} | {ci(bal, z, p, a.n_boot)} | {ci(S.qwk, z, p, a.n_boot)} | {S.macro_f1(y, p):.3f} | "
                      f"{S.accuracy(y, p):.3f} | {ra:.3f} | {sa:.3f} | {' / '.join(rec)} | {(p - y).mean():+.2f} |")
            js[c][n] = {"balanced": bal(y, p), "qwk": S.qwk(y, p), "auc_referable": ra, "auc_stdr": sa}
        md += ["", f"Paired tests, {ref} vs comparator (same images; p Holm-corrected within this cohort):", "",
               "| comparator | Δ balanced [95% CI] | p | Δ QWK [95% CI] | p | Δ ref. AUC | DeLong p |", "|---|---|---|---|---|---|---|"]
        rows, ps = [], []
        for n, z in sets.items():
            if n == ref:
                continue
            A, B = align(sets[ref], z)
            db = S.paired_cluster_bootstrap_delta(bal, A["patient_id"], A["y"], A["pred_balanced"], B["pred_balanced"], n_boot=a.n_boot)
            dq = S.paired_cluster_bootstrap_delta(S.qwk, A["patient_id"], A["y"], A["pred_balanced"], B["pred_balanced"], n_boot=a.n_boot)
            dl = S.delong_test((A["y"] >= 2).astype(int), A["p_referable"], B["p_referable"])
            rows.append((n, db, dq, dl)); ps += [db["p"], dq["p"], dl["p"]]
        if rows:
            hp = holm(np.nan_to_num(np.array(ps), nan=1.0)).reshape(-1, 3)
            for (n, db, dq, dl), h in zip(rows, hp):
                md.append(f"| {n} | {db['delta']:+.3f} [{db['lo']:+.3f}, {db['hi']:+.3f}] | {h[0]:.3g} | "
                          f"{dq['delta']:+.3f} [{dq['lo']:+.3f}, {dq['hi']:+.3f}] | {h[1]:.3g} | {dl['auc_a'] - dl['auc_b']:+.3f} | {h[2]:.3g} |")
                js[c][f"{ref}_vs_{n}"] = {"d_balanced": db, "d_qwk": dq, "delong": dl, "holm_p": h.tolist()}
        md += ["", "Referral (automatic decisions only):", "", "| model | auto coverage | missed referable (auto / all) | false referable (auto / all) |",
               "|---|---|---|---|"]
        for n, z in sets.items():
            y, p, au = z["y"], z["pred_balanced"], ~z["refer"].astype(bool)
            yr, pr = y >= 2, p >= 2
            md.append(f"| {n} | {au.mean():.2f} | {(yr & ~pr & au).sum()} / {(yr & ~pr).sum()} | {(~yr & pr & au).sum()} / {(~yr & pr).sum()} |")
        md.append("")
    md += ["## Published results (values from memory — verify against each paper before citing)", "",
           "| study | training data | test set | metric | reported |", "|---|---|---|---|---|"]
    md += [f"| {s} | {t} | {te} | {m} | {v} |" for s, t, te, m, v in PUBLISHED]
    if a.xai and a.xai.exists():
        x = json.loads(a.xai.read_text())["ALL"]
        md += ["", "## XAI vs expert masks (IDRiD + DDR test)", "", "| method | pointing | AUPR | Dice@k |", "|---|---|---|---|"]
        for mth in ("hires_gxi", "token_cam", "lesion_ev", "random"):
            md.append(f"| {mth} | {x[f'{mth}_pointing']:.3f} | {x[f'{mth}_aupr']:.3f} | {x[f'{mth}_dice_topk']:.3f} |")
    (a.out / "final_comparison.md").write_text("\n".join(md)); (a.out / "final_comparison.json").write_text(json.dumps(js, indent=1, default=float))
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
