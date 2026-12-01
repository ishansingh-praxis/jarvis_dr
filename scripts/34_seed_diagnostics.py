#!/usr/bin/env python3
"""Measure a seed's drawbacks against a reference seed and map each to a fix.

Works on a partial run (whatever epochs exist) and adds test-set checks once
the seed's evaluation files exist.

    python scripts/34_seed_diagnostics.py \
        --run outputs/study/seed2024 --ref outputs/study/seed1337 \
        --out outputs/study/seed2024/diagnostics.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

G = range(5)
SEL = (0.6, 0.4)      # the balanced objective used to compare checkpoints fairly


def load_hist(d: Path):
    p = d / "history.json"
    return json.loads(p.read_text()) if p.exists() else []


def bal(e):
    return SEL[0] * e["val_quadratic_weighted_kappa"] + SEL[1] * e["val_f1_macro"]


def by_stage(h):
    out = {}
    for e in h:
        out.setdefault(e["stage"], []).append(e)
    return out


def best(eps, key=bal):
    return max(eps, key=key) if eps else None


def f(x, n=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def test_block(d: Path):
    """per-grade precision/recall/FP-per-TP on test, from saved predictions."""
    p = next((q for q in sorted(d.glob("predictions_test*.npz")) if "external" not in q.name), None)
    if p is None:
        return None
    z = np.load(p, allow_pickle=True)
    y, pr = z["y"], z["pred"]
    cm = np.zeros((5, 5), int)
    for a, b in zip(y, pr):
        cm[a, b] += 1
    rows = []
    for g in G:
        tp = cm[g, g]; npred = cm[:, g].sum(); ntrue = cm[g].sum()
        rows.append({"grade": g, "n_true": int(ntrue), "n_pred": int(npred),
                     "precision": tp / npred if npred else np.nan, "recall": tp / ntrue if ntrue else np.nan,
                     "fp_per_tp": (npred - tp) / tp if tp else np.inf})
    from sklearn.metrics import cohen_kappa_score, f1_score
    res = {"qwk": cohen_kappa_score(y, pr, weights="quadratic"), "acc": float(np.mean(y == pr)),
           "f1": f1_score(y, pr, average="macro"), "rows": rows, "cm": cm.tolist()}
    ev = d / "evaluation.json"
    if ev.exists():
        j = json.loads(ev.read_text())
        res["ece"] = j.get("calibration", {}).get("ece")
        res["xai"] = j.get("lesion_xai")
    ex = d / "evaluation_external.json"
    if ex.exists():
        jx = json.loads(ex.read_text())
        res["ext_qwk"] = jx.get("ordinal", {}).get("quadratic_weighted_kappa")
    fe = d / "fellow_eye_decoder.json"
    if fe.exists():
        res["decoder"] = json.loads(fe.read_text()).get("test")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    H, R = load_hist(a.run), load_hist(a.ref)
    if not H:
        raise SystemExit(f"no history in {a.run} yet")
    SH, SR = by_stage(H), by_stage(R)
    rn, fn = a.run.name, a.ref.name
    L, issues = [], []
    L.append(f"# Diagnostics: {rn} vs {fn}\n")
    L.append(f"{len(H)} epochs of {rn} so far (last: {H[-1]['stage']} e{H[-1]['stage_epoch']}). "
             f"Checkpoints are compared on the balanced objective {SEL[0]}·QWK + {SEL[1]}·F1, so the two seeds' "
             f"different selection rules don't bias the comparison.\n")

    # 1. stage bests ------------------------------------------------------------------------
    L.append("## 1. Best epoch per stage (validation)\n")
    L.append(f"| Stage | {rn} best (epoch) | QWK | F1 | Acc | refAUC | {fn} best (epoch) | QWK | F1 | Δ balanced |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for st, eps in SH.items():
        b, r = best(eps), best(SR.get(st, []))
        L.append(f"| {st} | {f(bal(b))} (e{b['stage_epoch']}/{len(eps)}) | {f(b['val_quadratic_weighted_kappa'])} | "
                 f"{f(b['val_f1_macro'])} | {f(b['val_accuracy'])} | {f(b['val_auc_referable_dr'])} | "
                 + (f"{f(bal(r))} (e{r['stage_epoch']}) | {f(r['val_quadratic_weighted_kappa'])} | {f(r['val_f1_macro'])} | "
                    f"{bal(b) - bal(r):+.3f} |" if r else "— | — | — | — |"))
        # same number of epochs into the stage, for a fair in-progress comparison
        n = len(eps)
        rr = SR.get(st, [])[:n]
        if r and n < len(SR.get(st, [])):
            L.append(f"|  ↳ matched to first {n} epochs of {fn} | | | | | | {f(bal(best(rr)))} | "
                     f"{f(best(rr)['val_quadratic_weighted_kappa'])} | {f(best(rr)['val_f1_macro'])} | "
                     f"{bal(b) - bal(best(rr)):+.3f} |")
    L.append("")

    # 2. per-grade recall at matched points ---------------------------------------------------
    cur = H[-1]; st = cur["stage"]; k = cur["stage_epoch"]
    refm = next((e for e in R if e["stage"] == st and e["stage_epoch"] == k), None)
    bH = best(H)
    # compare against the reference at the SAME point in training (same global epoch count),
    # otherwise an early-stage run is judged against the reference's final stage
    bR = best([e for e in R if e["epoch"] <= H[-1]["epoch"]]) or best(R)
    L.append("## 2. Per-grade recall (validation)\n")
    L.append("| | G0 | G1 | G2 | G3 | G4 |")
    L.append("|---|---|---|---|---|---|")
    for name, e in ((f"{rn} latest ({st} e{k})", cur), (f"{fn} same point", refm),
                    (f"{rn} best so far (e{bH['epoch']})", bH), (f"{fn} best up to the same epoch (e{bR['epoch']})", bR)):
        if e:
            L.append(f"| {name} | " + " | ".join(f(e[f'val_recall_grade_{g}'], 2) for g in G) + " |")
    L.append("")
    for g in G:
        d = bH[f"val_recall_grade_{g}"] - bR[f"val_recall_grade_{g}"]
        if d < -0.05:
            issues.append((f"Grade {g} recall regressed ({f(bR[f'val_recall_grade_{g}'],2)} → "
                           f"{f(bH[f'val_recall_grade_{g}'],2)}, validation, best epochs)",
                           "raise this grade's sampling share for seed 7 (soften noise weights if g=1, "
                           "or move the sampler power from −0.25 toward −0.35)"))
    if bH["val_recall_grade_1"] < 0.12:
        issues.append(("Grade-1 recall below 0.12: the model almost never calls mild DR",
                       "soften the label-noise weight for grade-1 images (0.3 → 0.6) or exclude grade 1 from down-weighting"))

    # 3. sampling --------------------------------------------------------------------------
    L.append("## 3. What the model actually saw (realised class mix, latest epoch)\n")
    L.append("| | G0 | G1 | G2 | G3 | G4 |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| {rn} | " + " | ".join(f(cur.get(f'mine_sampled_frac_grade_{g}'), 3) for g in G) + " |")
    if refm:
        L.append(f"| {fn} same point | " + " | ".join(f(refm.get(f'mine_sampled_frac_grade_{g}'), 3) for g in G) + " |")
    L.append("| natural train mix | 0.734 | 0.069 | 0.151 | 0.025 | 0.020 |\n")
    L.append("Hardness by grade (mining weight drivers): "
             + ", ".join(f"G{g} {f(cur.get(f'mine_hardness_grade_{g}'), 2)}" for g in G) + "\n")

    # 4. loss-term health ----------------------------------------------------------------------
    L.append("## 4. Loss-term health (per stage: first → last epoch)\n")
    terms = ["train_ord", "train_hier", "train_bnd", "train_con", "train_les", "train_cbf", "train_xai", "train_dqk"]
    L.append("| Stage | " + " | ".join(t[6:] for t in terms) + " |")
    L.append("|---|" + "---|" * len(terms))
    for st_, eps in SH.items():
        L.append(f"| {st_} | " + " | ".join(f"{eps[0].get(t, 0):.3f}→{eps[-1].get(t, 0):.3f}" for t in terms) + " |")
    L.append("")
    for st_, eps in SH.items():
        if len(eps) >= 3:
            for t in ("train_les", "train_xai"):
                v = np.array([e.get(t, 0.0) for e in eps])
                if v.mean() > 0.1 and np.ptp(v) / v.mean() < 0.01:
                    issues.append((f"`{t[6:]}` loss flat in {st_} ({v.mean():.3f} ± {np.ptp(v) / 2:.3f}): that branch is not learning",
                                   "check the term's gradient path / weight before seed 7"))

    # 5. overfitting & stability ---------------------------------------------------------------
    L.append("## 5. Overfitting and stability\n")
    for st_, eps in SH.items():
        if len(eps) >= 5:
            x = np.arange(len(eps[-6:]))
            tl = np.polyfit(x, [e["train_loss"] for e in eps[-6:]], 1)[0]
            vs = np.polyfit(x, [bal(e) for e in eps[-6:]], 1)[0]
            # spread AROUND the stage's trend: steady learning is not instability
            q = np.array([e["val_quadratic_weighted_kappa"] for e in eps])
            xx = np.arange(len(q))
            sd = float(np.std(q - np.polyval(np.polyfit(xx, q, 1), xx)))
            L.append(f"- **{st_}**: last-6-epoch slopes: train loss {tl:+.4f}/epoch, balanced val score {vs:+.4f}/epoch; "
                     f"val-QWK SD around the trend {sd:.4f}; best at e{best(eps)['stage_epoch']} of {len(eps)}")
            if tl < -0.005 and vs <= 0.0005 and len(eps) >= 8:
                issues.append((f"Overfitting in {st_}: train loss still falling ({tl:+.3f}/epoch) while validation is flat/down",
                               f"cut {st_} epochs (best came at e{best(eps)['stage_epoch']}), or raise drop-path / lower the backbone LR"))
            if sd > 0.01 and abs(vs) < 0.002:   # only once the stage has plateaued
                issues.append((f"Unstable validation in {st_} (QWK SD {sd:.3f} around the trend)",
                               "selection may be picking noise; consider averaging the last checkpoints or a larger --max-val"))
            if best(eps)["stage_epoch"] <= max(2, len(eps) // 3) and len(eps) >= 6:
                issues.append((f"{st_} peaked early (e{best(eps)['stage_epoch']} of {len(eps)})",
                               f"shorten {st_} for seed 7 and give the time to the next stage"))
    L.append("")

    # 6. selection -------------------------------------------------------------------------
    mx = max(H, key=lambda e: e["val_quadratic_weighted_kappa"])
    sel = max(H, key=lambda e: e["selection_score"])
    L.append("## 6. Checkpoint selection\n")
    L.append(f"- selected so far (by the run's own rule): epoch {sel['epoch']} ({sel['stage']} e{sel['stage_epoch']}): "
             f"QWK {f(sel['val_quadratic_weighted_kappa'])}, F1 {f(sel['val_f1_macro'])}")
    L.append(f"- highest val QWK: epoch {mx['epoch']} ({mx['stage']} e{mx['stage_epoch']}): QWK {f(mx['val_quadratic_weighted_kappa'])}\n")
    if mx["val_quadratic_weighted_kappa"] - sel["val_quadratic_weighted_kappa"] > 0.02:
        issues.append(("Selected checkpoint gives up >0.02 val QWK vs the best-QWK epoch",
                       "re-weight the selection objective for seed 7"))

    # 7. test -------------------------------------------------------------------------------
    T, TR = test_block(a.run), test_block(a.ref)
    if T:
        L.append("## 7. Test set (model's own decoder)\n")
        L.append(f"| | QWK | Acc | Macro-F1 | ECE | External QWK |")
        L.append("|---|---|---|---|---|---|")
        for name, t in ((rn, T), (fn, TR)):
            if t:
                L.append(f"| {name} | {f(t['qwk'])} | {f(t['acc'])} | {f(t['f1'])} | {f(t.get('ece'))} | {f(t.get('ext_qwk'))} |")
        L.append("\n| Grade | n true | n predicted | precision | recall | false positives per TP | ref precision | ref recall |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r, rr in zip(T["rows"], (TR["rows"] if TR else [None] * 5)):
            L.append(f"| {r['grade']} | {r['n_true']} | {r['n_pred']} | {f(r['precision'])} | {f(r['recall'])} | "
                     f"{f(r['fp_per_tp'], 2)} | {f(rr['precision']) if rr else '—'} | {f(rr['recall']) if rr else '—'} |")
            if r["precision"] < 0.2 and r["grade"] > 0:
                issues.append((f"Grade {r['grade']} over-predicted on test (precision {f(r['precision'])}, "
                               f"{f(r['fp_per_tp'], 1)} false alarms per correct call)",
                               "reduce that grade's sampling share, or let the decoder thresholds absorb it"))
        if T.get("ece") is not None and T["ece"] > 0.05:
            issues.append((f"Calibration error {f(T['ece'])} on test", "check the temperature calibrator fit"))
        if T.get("ext_qwk") is not None and T["qwk"] - T["ext_qwk"] > 0.10:
            issues.append((f"External drop {T['qwk'] - T['ext_qwk']:.3f} QWK (domain shift)",
                           "stronger colour/contrast augmentation or domain-aware calibration"))
        if T.get("xai"):
            L.append("\nXAI (test): " + ", ".join(f"{k} {f(v)}" for k, v in T["xai"].items()))
        if T.get("decoder"):
            L.append("\nDecoders (test): " + "; ".join(f"{k} QWK {f(v['qwk'])} F1 {f(v['f1_macro'])}"
                                                      for k, v in T["decoder"].items()))
        L.append("")

    # summary -------------------------------------------------------------------------------
    L.insert(2, "## Drawbacks found → proposed change for seed 7\n")
    if issues:
        tbl = ["| # | Drawback (measured) | Proposed fix for seed 7 |", "|---|---|---|"]
        tbl += [f"| {i} | {d} | {fx} |" for i, (d, fx) in enumerate(issues, 1)]
    else:
        tbl = ["No drawback crossed a threshold so far."]
    for line in reversed(tbl + [""]):
        L.insert(3, line)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
