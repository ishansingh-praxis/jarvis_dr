#!/usr/bin/env python3
"""Error analysis of one seed's selected checkpoint (read-only: saved predictions + cache metadata).

  1. Grade 0 / grade 1 boundary  - G0<->G1 confusion, G1 recall, the G1 recall/precision trade-off
                                  along the expected-grade cut-off, and what separates missed G1s
                                  (lesion burden, image quality)
  2. Grade 3 / 4 audit           - every missed severe/PDR case: what it was called, how sure the
                                  model was, its quality and lesion burden (CSV for manual review)
  3. Boundary confusion          - all adjacent-grade confusions, and each confusion cell's share of
                                  the QWK disagreement, so the costliest boundaries are explicit
  4. Image quality vs recall     - accuracy, QWK, per-grade and referable recall by quality decision
                                  (accept / enhance / retake) and by quality-score tertile
  5. Calibration                 - reliability diagrams (top-label and per grade), ECE and Brier
  6. Grade 0 <-> 2 audit           - fellow-eye grade, confidence and quality of 0->2 / 2->0 errors (label-noise signal)
  7. Review list                   - review_0_2_<split>.csv, most suspicious first, for an ophthalmologist
  8. Lesion-burden priors          - per-grade means, Spearman rho and referable AUROC of each cached prior
  9. Severe under-grading          - 3->2 / 4->2: fellow eye, and rescue by the fellow-eye decoder / design A
 10. Quality and confusion         - which confusion cells grow on 'enhance'-quality images
 11. Confusion CIs                 - patient-level bootstrap CIs for the major confusion rates

    python scripts/38_error_analysis.py --seed-dir outputs/study/seed1337 --out outputs/study/seed1337/error_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, confusion_matrix

G = np.arange(5)
NAMES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 PDR"]
BURDEN = ["burden_MA", "burden_HE", "burden_EX_H", "burden_EX_S", "burden_NV", "burden_ME"]
QAX = ["quality_score", "q_blur", "q_illumination", "q_gradability", "q_artifact", "q_fov"]


def load(d: Path, split: str):
    pat = "predictions_val*.npz" if split == "val" else "predictions_test*.npz"
    c = [p for p in sorted(d.glob(pat)) if "external" not in p.name]
    if not c:
        return None
    z = np.load(c[0], allow_pickle=True)
    return pd.DataFrame({"image_id": z["image_id"].astype(str), "patient_id": z["patient_id"].astype(str),
                         "y": z["y"], "pred": z["pred"], **{f"p{g}": z["probs"][:, g] for g in G}})


def qwk_cells(y, p):
    """Each confusion cell's share of the QWK disagreement sum(w*O)."""
    O = confusion_matrix(y, p, labels=G).astype(float)
    W = np.array([[(i - j) ** 2 for j in G] for i in G], float) / 16.0
    num = (W * O)
    return O, num / max(num.sum(), 1e-12)


def md_table(df: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def recall(df, g):
    s = df[df.y == g]
    return float((s.pred == g).mean()) if len(s) else np.nan


def analyse(df: pd.DataFrame, split: str, out: Path, L: list):
    y, p = df.y.to_numpy(), df.pred.to_numpy()
    P = df[[f"p{g}" for g in G]].to_numpy()
    E = P @ G
    df = df.assign(exp_grade=E, conf=P.max(1))
    L.append(f"\n# {split.upper()} (n = {len(df)} images)\n")
    L.append(f"QWK {cohen_kappa_score(y, p, weights='quadratic'):.4f} · accuracy {np.mean(y == p):.4f} · "
             f"per-grade recall {[round(recall(df, g), 3) for g in G]}\n")

    # ---- 1. G0/G1 boundary ------------------------------------------------------------
    L.append("## 1. Grade 0 / grade 1 boundary\n")
    g01 = df[df.y.isin([0, 1])]
    c = pd.crosstab(g01.y, g01.pred).reindex(index=[0, 1], columns=G, fill_value=0)
    L.append("Rows: true grade 0 / 1. Columns: predicted grade.\n\n" + md_table(c.reset_index().rename(columns={"y": "true"}), "{}") + "\n")
    g1 = df[df.y == 1]
    L.append(f"Grade-1 recall {recall(df, 1):.3f} ({(g1.pred == 1).sum()}/{len(g1)}); "
             f"grade-1 precision {((df.pred == 1) & (df.y == 1)).sum() / max((df.pred == 1).sum(), 1):.3f} "
             f"({(df.pred == 1).sum()} predicted). Grade-1 called grade 0: {(g1.pred == 0).sum()}; "
             f"grade 0 called grade 1: {((df.y == 0) & (df.pred == 1)).sum()}.\n")
    rows = []
    for t in np.round(np.arange(0.5, 1.51, 0.1), 2):           # cut between grade 0 and grade 1
        pr = (E >= t)
        tp = int((pr & (y == 1)).sum()); called = int((pr & (y <= 1)).sum())
        rows.append({"cut-off (expected grade)": t, "G1 recall (vs G0)": tp / max((y == 1).sum(), 1),
                     "G0 kept as G0": float((~pr[y == 0]).mean()),
                     "precision of 'DR' among G0+G1": tp / max(called, 1)})
    L.append("Trade-off along the expected-grade cut-off between grade 0 and grade 1:\n\n" + md_table(pd.DataFrame(rows)) + "\n")
    caught = g1[g1.pred >= 1]; missed = g1[g1.pred == 0]
    feats = [f for f in BURDEN + QAX if f in df.columns]
    comp = pd.DataFrame({"feature": feats,
                         "G1 caught (mean)": [caught[f].mean() for f in feats],
                         "G1 missed as G0 (mean)": [missed[f].mean() for f in feats],
                         "true G0 (mean)": [df[df.y == 0][f].mean() for f in feats],
                         "G1 caught (p90)": [caught[f].quantile(.9) for f in feats],
                         "G1 missed (p90)": [missed[f].quantile(.9) for f in feats],
                         "true G0 (p90)": [df[df.y == 0][f].quantile(.9) for f in feats]})
    L.append("What separates caught from missed grade-1 images (lesion burden from the cached priors, image quality):\n\n"
             + md_table(comp) + "\n")

    # ---- 2. G3/G4 audit -----------------------------------------------------------------
    L.append("## 2. Grade 3 / grade 4 audit\n")
    sev = df[df.y >= 3]
    for g in (3, 4):
        s = df[df.y == g]; prd = df[df.pred == g]
        L.append(f"- **Grade {g}**: n={len(s)}, recall {recall(df, g):.3f}, precision "
                 f"{((prd.y == g).mean() if len(prd) else float('nan')):.3f} ({len(prd)} predicted); called as "
                 f"{s.pred.value_counts().sort_index().to_dict()}")
    miss = sev[sev.pred < 3].copy()
    miss["P(grade>=3)"] = miss[["p3", "p4"]].sum(1)
    L.append(f"\nSevere/PDR (grade ≥ 3) called below grade 3: **{len(miss)} of {len(sev)}** "
             f"({len(miss) / max(len(sev), 1):.1%}); called grade 2: {(miss.pred == 2).sum()}, grade 1: "
             f"{(miss.pred == 1).sum()}, grade 0: {(miss.pred == 0).sum()}. "
             f"Median P(grade ≥ 3) for these: {miss['P(grade>=3)'].median():.3f}.\n")
    hit = sev[sev.pred >= 3]
    comp = pd.DataFrame({"feature": feats, "severe caught (mean)": [hit[f].mean() for f in feats],
                         "severe missed (mean)": [miss[f].mean() for f in feats],
                         "severe caught (p90)": [hit[f].quantile(.9) for f in feats],
                         "severe missed (p90)": [miss[f].quantile(.9) for f in feats]})
    L.append(md_table(comp) + "\n")
    keep = ["image_id", "patient_id", "y", "pred", "P(grade>=3)", "exp_grade"] + \
           [c for c in ["quality_decision"] + QAX + BURDEN if c in miss.columns]
    miss.sort_values("P(grade>=3)")[keep].to_csv(out / f"missed_severe_{split}.csv", index=False)
    L.append(f"Review list for an ophthalmologist: `missed_severe_{split}.csv` ({len(miss)} images, least confident first).\n")

    # ---- 3. boundary confusion and QWK cost ----------------------------------------------
    L.append("## 3. Adjacent-grade confusion and QWK cost\n")
    O, share = qwk_cells(y, p)
    rows = []
    for a in range(4):
        b = a + 1
        rows.append({"boundary": f"{a}↔{b}", "true lower → upper": int(O[a, b]), "true upper → lower": int(O[b, a]),
                     "share of QWK disagreement": share[a, b] + share[b, a]})
    L.append(md_table(pd.DataFrame(rows)) + "\n")
    far = sum(share[i, j] for i in G for j in G if abs(i - j) >= 2)
    L.append(f"Errors of two or more grades account for **{far:.1%}** of the QWK disagreement.\n")
    cells = sorted(((share[i, j], i, j, int(O[i, j])) for i in G for j in G if i != j), reverse=True)[:8]
    L.append("Costliest confusion cells (QWK weights the squared grade distance, so 2-step errors cost 4× a 1-step error):\n")
    for s_, i, j, n in cells:
        L.append(f"- true {i} → predicted {j}: {n} images, **{s_:.1%}** of the QWK disagreement")
    L.append("")

    # ---- 4. quality vs recall ---------------------------------------------------------------
    L.append("## 4. Image quality vs performance\n")
    def block(gdf, label):
        yy, pp = gdf.y.to_numpy(), gdf.pred.to_numpy()
        ref = yy >= 2
        return {"group": label, "n": len(gdf),
                "QWK": cohen_kappa_score(yy, pp, weights="quadratic") if len(np.unique(yy)) > 1 else np.nan,
                "accuracy": float(np.mean(yy == pp)),
                **{f"rec G{g}": recall(gdf, g) for g in G},
                "referable sens": float((pp[ref] >= 2).mean()) if ref.any() else np.nan,
                "referable spec": float((pp[~ref] < 2).mean()) if (~ref).any() else np.nan}
    rows = []
    if "quality_decision" in df.columns:
        for q in ("accept", "enhance", "retake"):
            s = df[df.quality_decision == q]
            if len(s) >= 10:
                rows.append(block(s, f"decision: {q}"))
    if "quality_score" in df.columns:
        t = df.quality_score.quantile([1 / 3, 2 / 3]).to_numpy()
        for lab, s in (("score: low third", df[df.quality_score <= t[0]]),
                       ("score: middle third", df[(df.quality_score > t[0]) & (df.quality_score <= t[1])]),
                       ("score: top third", df[df.quality_score > t[1]])):
            rows.append(block(s, lab))
    L.append(md_table(pd.DataFrame(rows)) + "\n")

    # ---- 5. calibration --------------------------------------------------------------------
    L.append("## 5. Calibration (saved probabilities are before the temperature calibrator)\n")
    fig, axes = plt.subplots(1, 6, figsize=(21, 3.6))
    bins = np.linspace(0, 1, 11)
    def rel(ax, conf, correct, title):
        idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
        acc = [correct[idx == k].mean() if (idx == k).any() else np.nan for k in range(10)]
        cnt = [(idx == k).sum() for k in range(10)]
        mid = (bins[:-1] + bins[1:]) / 2
        ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.bar(mid, acc, width=.09, alpha=.7, edgecolor="k")
        ax.set_title(title, fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ece = sum(c / len(conf) * abs(a - m) for a, m, c in zip(acc, mid, cnt) if c)
        return ece
    eces = {"top-label": rel(axes[0], P.max(1), (P.argmax(1) == y).astype(float), "top label")}
    for g in G:
        eces[f"grade {g}"] = rel(axes[g + 1], P[:, g], (y == g).astype(float), NAMES[g])
    for ax in axes:
        ax.set_xlabel("predicted probability"); axes[0].set_ylabel("observed frequency")
    fig.tight_layout(); fig.savefig(out / f"reliability_{split}.png", dpi=120); plt.close(fig)
    brier = float(np.mean(np.sum((P - np.eye(5)[y]) ** 2, 1)))
    L.append("| " + " | ".join(eces) + " | Brier (multiclass) |\n|" + "---|" * (len(eces) + 1) + "\n| "
             + " | ".join(f"{v:.4f}" for v in eces.values()) + f" | {brier:.4f} |\n")
    L.append(f"Reliability diagrams: `reliability_{split}.png`.\n")


# ======================================================================================
#  extensions (items 6, 7, 10, 12, 15, 18)
# ======================================================================================
def add_fellow(df: pd.DataFrame) -> pd.DataFrame:
    """fellow eye's true grade and predicted grade (NaN when the patient has one eye in the split)."""
    g = df.groupby("patient_id")
    fy, fp = {}, {}
    for _, d in g:
        if len(d) == 2:
            i, j = d.index
            fy[i], fy[j] = d.y[j], d.y[i]
            fp[i], fp[j] = d.pred[j], d.pred[i]
    return df.assign(fellow_y=pd.Series(fy), fellow_pred=pd.Series(fp))


def audit_0_2(df: pd.DataFrame, split: str, out: Path, L: list):
    """item 6 + 7: suspected grade 0 / grade 2 label noise and a ranked review list."""
    L.append("## 6. Grade 0 ↔ grade 2 audit (suspected label noise)\n")
    P = df[[f"p{g}" for g in G]].to_numpy()
    df = df.assign(p_pred=P[np.arange(len(df)), df.pred.to_numpy()], p_label=P[np.arange(len(df)), df.y.to_numpy()])
    rows = []
    for name, m in (("true 0 → predicted 2", (df.y == 0) & (df.pred == 2)),
                    ("true 2 → predicted 0", (df.y == 2) & (df.pred == 0)),
                    ("true 0, correct", (df.y == 0) & (df.pred == 0)),
                    ("true 2, correct", (df.y == 2) & (df.pred == 2))):
        d = df[m]
        has = d.fellow_y.notna()
        rows.append({"group": name, "n": int(m.sum()),
                     "fellow eye TRUE grade ≥2": float((d.fellow_y[has] >= 2).mean()) if has.any() else np.nan,
                     "fellow eye TRUE grade 0": float((d.fellow_y[has] == 0).mean()) if has.any() else np.nan,
                     "fellow eyes' true grades differ by ≥2": float((abs(d.fellow_y[has] - d.y[has]) >= 2).mean()) if has.any() else np.nan,
                     "median P(predicted class)": float(d.p_pred.median()) if len(d) else np.nan,
                     "median P(given label)": float(d.p_label.median()) if len(d) else np.nan,
                     "share 'enhance' quality": float((d.quality_decision == "enhance").mean()) if "quality_decision" in d else np.nan})
    L.append(md_table(pd.DataFrame(rows)) + "\n")
    pairs = df[df.fellow_y.notna()]
    L.append(f"For reference: across all paired test images, the two eyes' TRUE grades differ by ≥2 in "
             f"{(abs(pairs.fellow_y - pairs.y) >= 2).mean():.1%} of cases.\n")
    rev = df[((df.y == 0) & (df.pred == 2)) | ((df.y == 2) & (df.pred == 0))].copy()
    rev["suspicion"] = rev.p_pred * (1 - rev.p_label)          # confident in the other class, low on the label
    keep = ["image_id", "patient_id", "y", "pred", "p_pred", "p_label", "suspicion", "fellow_y", "fellow_pred"] + \
           [c for c in ["quality_decision", "quality_score"] if c in rev.columns]
    rev.sort_values("suspicion", ascending=False)[keep].to_csv(out / f"review_0_2_{split}.csv", index=False)
    L.append(f"Ranked ophthalmologist review list (most suspicious first): `review_0_2_{split}.csv` ({len(rev)} images).\n")


def lesion_priors(df: pd.DataFrame, L: list):
    """item 10: do the cached lesion-burden priors carry grade information?"""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    L.append("## 7. Cached lesion-burden priors vs grade\n")
    feats = [f for f in BURDEN if f in df.columns]
    rows = []
    for f in feats:
        v = df[f].to_numpy()
        rho = spearmanr(v, df.y).correlation
        auc = roc_auc_score(df.y >= 2, v) if (df.y >= 2).any() else np.nan
        rows.append({"prior": f, **{f"mean G{g}": float(df[df.y == g][f].mean()) for g in G},
                     "Spearman ρ with grade": float(rho), "AUROC for referable": float(auc)})
    L.append(md_table(pd.DataFrame(rows), "{:.4f}") + "\n")
    L.append("AUROC 0.5 and ρ ≈ 0 mean the prior carries no grade information.\n")


def undergrading(df: pd.DataFrame, seed_dir: Path, split: str, L: list):
    """item 12: grade 3 -> 2 and grade 4 -> 2, and whether the fellow-eye decoder / design A rescue them."""
    L.append("## 8. Severe under-grading (true 3 → 2, true 4 → 2)\n")
    G_ = np.arange(5)
    rescue = {}
    fe = seed_dir / "fellow_eye_decoder.json"
    if fe.exists():
        j = json.loads(fe.read_text()).get("balanced")
        if j:
            E = df[[f"p{g}" for g in G_]].to_numpy() @ G_
            Ef = df.assign(E=E).set_index("image_id")["E"]
            fellowE = df.patient_id.map(df.assign(E=E).groupby("patient_id")["E"].sum()) - E
            n_eye = df.patient_id.map(df.groupby("patient_id").size())
            fellowE = np.where(n_eye == 2, fellowE, E)
            F = (1 - j["beta"]) * E + j["beta"] * fellowE
            rescue["balanced fellow-eye decoder"] = np.searchsorted(np.sort(j["thresholds_fellow_eye"]), F)
    fh = seed_dir / "fellow_head" / f"predictions_{split}_fellowhead.npz"
    if fh.exists():
        z = np.load(fh, allow_pickle=True)
        m = dict(zip(z["image_id"].astype(str), z["pred"]))
        rescue["design A head"] = df.image_id.map(m).to_numpy()
    rows = []
    for g in (3, 4):
        d = df[(df.y == g) & (df.pred == 2)]
        r = {"case": f"true {g} → predicted 2", "n": len(d),
             "median P(grade≥3)": float(d[["p3", "p4"]].sum(1).median()) if len(d) else np.nan,
             "fellow eye true ≥3": float((d.fellow_y >= 3).mean()) if len(d) else np.nan,
             "fellow eye predicted ≥3": float((d.fellow_pred >= 3).mean()) if len(d) else np.nan}
        for k, v in rescue.items():
            vv = pd.Series(v, index=df.index)[d.index]
            r[f"rescued to ≥3 by {k}"] = float((vv >= 3).mean()) if len(d) else np.nan
        rows.append(r)
    L.append(md_table(pd.DataFrame(rows)) + "\n")
    if not rescue:
        L.append("(Decoder / design A outputs not found for this seed yet.)\n")


def quality_confusion(df: pd.DataFrame, L: list):
    """item 15: which confusion cells grow on 'enhance'-quality images."""
    if "quality_decision" not in df.columns:
        return
    L.append("## 9. Where 'enhance'-quality images lose accuracy\n")
    def rates(d):
        cm = confusion_matrix(d.y, d.pred, labels=G).astype(float)
        return cm / cm.sum(1, keepdims=True).clip(1)
    a, e = rates(df[df.quality_decision == "accept"]), rates(df[df.quality_decision == "enhance"])
    rows = sorted(((e[i, j] - a[i, j], i, j) for i in G for j in G if i != j), key=lambda t: -abs(t[0]))[:8]
    L.append("Change in P(predicted j | true i) from accept to enhance (positive = more of that error on enhance):\n")
    for dlt, i, j in rows:
        L.append(f"- true {i} → predicted {j}: accept {a[i, j]:.3f} → enhance {e[i, j]:.3f} ({dlt:+.3f})")
    L.append("")


def confusion_cis(df: pd.DataFrame, L: list, B: int = 1000):
    """item 18: patient-level bootstrap CIs for the major confusion rates."""
    L.append("## 10. Patient-level 95% CIs for the major confusion rates\n")
    cats = [("P(pred 2 | true 0)", 0, lambda p: p == 2), ("P(pred 1 | true 0)", 0, lambda p: p == 1),
            ("P(pred 0 | true 1)", 1, lambda p: p == 0), ("P(pred 0 | true 2)", 2, lambda p: p == 0),
            ("P(pred 2 | true 3)", 3, lambda p: p == 2), ("P(pred 2 | true 4)", 4, lambda p: p == 2),
            ("P(pred <3 | true ≥3)", None, lambda p: p < 3)]
    y, p, pid = df.y.to_numpy(), df.pred.to_numpy(), df.patient_id.to_numpy()
    up = np.unique(pid); rows_of = {q: np.where(pid == q)[0] for q in up}
    rng = np.random.default_rng(0)
    def rate(yy, pp, g, f):
        m = (yy >= 3) if g is None else (yy == g)
        return float(f(pp[m]).mean()) if m.any() else np.nan
    boots = []
    for _ in range(B):
        i = np.concatenate([rows_of[q] for q in rng.choice(up, len(up))])
        boots.append([rate(y[i], p[i], g, f) for _, g, f in cats])
    boots = np.array(boots)
    rows = []
    for k, (n, g, f) in enumerate(cats):
        rows.append({"confusion rate": n, "estimate": rate(y, p, g, f),
                     "95% CI low": float(np.nanpercentile(boots[:, k], 2.5)),
                     "95% CI high": float(np.nanpercentile(boots[:, k], 97.5))})
    L.append(md_table(pd.DataFrame(rows)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(a.cache / "meta.csv")
    meta["image_id"] = meta["image_id"].astype(str)
    cols = ["image_id"] + [c for c in ["quality_decision"] + QAX + BURDEN if c in meta.columns]
    L = [f"# Error analysis: {a.seed_dir.name}\n",
         "Selected checkpoint, model decoder, on saved predictions. Lesion burden comes from the cached "
         "morphological lesion priors (not expert annotation); quality from the A1 quality gate.\n"]
    for split in ("test", "val"):
        df = load(a.seed_dir, split)
        if df is None:
            continue
        df = df.merge(meta[cols], on="image_id", how="left")
        analyse(df, split, a.out, L)
        df = add_fellow(df)
        audit_0_2(df, split, a.out, L)
        lesion_priors(df, L)
        undergrading(df, a.seed_dir, split, L)
        quality_confusion(df, L)
        confusion_cis(df, L)
    (a.out / "error_analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
