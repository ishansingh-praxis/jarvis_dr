#!/usr/bin/env python3
"""Side-by-side analysis of two or more seeds' selected checkpoints.

For every seed, on validation, internal test and (when present) external:
  1. five-grade confusion matrices
  2. per-grade precision / recall / F1 with support
  3. calibration: top-label ECE, per-grade one-vs-rest ECE and their macro mean
  4. referable-DR (grade >= 2) recall-vs-specificity curves with operating points
  5. cumulative training exposure per grade (from the epoch history)
  6. patient-level bootstrap 95% CIs (both eyes resampled together) for every
     headline metric, and PAIRED differences between seeds on the same patients

    python scripts/35_seed_comparison.py --seeds outputs/study/seed1337 outputs/study/seed2024 \
        --out outputs/study/seed_comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

G = np.arange(5)
NAMES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 PDR"]


def load(d: Path, split: str):
    pats = {"val": "predictions_val*.npz", "test": "predictions_test*.npz",
            "external": "predictions_*external*.npz"}
    cands = sorted(d.glob(pats[split]))
    if split == "test":
        cands = [c for c in cands if "external" not in c.name]
    if not cands:
        return None
    z = np.load(cands[0], allow_pickle=True)
    return {"y": z["y"], "pred": z["pred"], "probs": z["probs"].astype(np.float64),
            "pid": z["patient_id"].astype(str), "iid": z["image_id"].astype(str)}


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def headline(y, pred, probs):
    ref_y = (y >= 2).astype(int)
    ref_s = probs[:, 2:].sum(1)
    out = {"qwk": cohen_kappa_score(y, pred, weights="quadratic"),
           "accuracy": float(np.mean(y == pred)),
           "macro_f1": f1_score(y, pred, average="macro", labels=G, zero_division=0),
           "balanced": 0.0,
           "balanced_accuracy": float(np.mean([np.mean(pred[y == g] == g) for g in G if (y == g).any()])),
           "ref_auc": roc_auc_score(ref_y, ref_s) if len(np.unique(ref_y)) > 1 else np.nan}
    out["balanced"] = 0.6 * out["qwk"] + 0.4 * out["macro_f1"]
    for g in G:
        out[f"recall_g{g}"] = float(np.mean(pred[y == g] == g)) if (y == g).any() else np.nan
    return out


def per_grade(y, pred):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=G, zero_division=0)
    return [{"grade": int(g), "support": int(s[g]), "n_pred": int((pred == g).sum()),
             "precision": float(p[g]), "recall": float(r[g]), "f1": float(f[g])} for g in G]


def calibration(y, probs):
    top = probs.max(1)
    res = {"ece_top_label": ece(top, (probs.argmax(1) == y).astype(float))}
    per = [ece(probs[:, g], (y == g).astype(float)) for g in G]
    res.update({f"ece_g{g}": per[g] for g in G})
    res["ece_macro_ovr"] = float(np.mean(per))
    return res


def bootstrap(data: dict, B: int, seed: int = 0):
    """data: name -> (y, pred, probs, pid) on the SAME images. Returns CIs and paired diffs."""
    names = list(data)
    pid = data[names[0]][3]
    up = np.unique(pid)
    rows = {p: np.where(pid == p)[0] for p in up}
    rng = np.random.default_rng(seed)
    draws = {n: [] for n in names}
    for _ in range(B):
        idx = np.concatenate([rows[q] for q in rng.choice(up, len(up))])
        for n in names:
            y, pr, pb, _ = data[n]
            draws[n].append(headline(y[idx], pr[idx], pb[idx]))
    out = {}
    for n in names:
        y, pr, pb, _ = data[n]
        base = headline(y, pr, pb)
        out[n] = {k: (base[k], np.nanpercentile([d[k] for d in draws[n]], 2.5),
                      np.nanpercentile([d[k] for d in draws[n]], 97.5)) for k in base}
    diffs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            dd = {}
            for k in out[a]:
                v = np.array([db[k] - da[k] for da, db in zip(draws[a], draws[b])], float)
                dd[k] = (out[b][k][0] - out[a][k][0], np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5),
                         float(np.nanmean(v > 0)))
            diffs[f"{b} - {a}"] = dd
    return out, diffs


def exposure(d: Path, spe: int):
    h = json.loads((d / "history.json").read_text()) if (d / "history.json").exists() else []
    cum = np.zeros(5)
    for e in h:
        cum += np.array([e.get(f"mine_sampled_frac_grade_{g}", 0.0) for g in G]) * spe
    return cum, len(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--samples-per-epoch", type=int, default=6000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = [d.name for d in a.seeds]
    if len(set(names)) < len(names):   # e.g. several seed*/fellow_head dirs: include the parent
        names = [f"{d.parent.name}/{d.name}" for d in a.seeds]
    assert len(set(names)) == len(names), f"run labels are not unique: {names}"
    L = [f"# Seed comparison: {' vs '.join(names)}\n",
         "Each seed's SELECTED checkpoint, scored with its own (model) decoder on identical images. "
         "Per-epoch checkpoints are not saved, so these are final-model comparisons. "
         "Bootstrap CIs resample patients (both eyes together); paired differences use the same "
         f"resamples for every seed ({a.bootstrap} draws). Balanced = 0.6·QWK + 0.4·macro-F1.\n"]
    summary = {}

    for split in ("val", "test", "external"):
        D = {n: load(d, split) for n, d in zip(names, a.seeds)}
        if any(v is None for v in D.values()):
            continue
        ref = D[names[0]]
        for n in names[1:]:                       # align to identical images
            assert np.array_equal(np.sort(D[n]["iid"]), np.sort(ref["iid"])), f"{split}: image sets differ"
            o = np.argsort(D[n]["iid"]); r = np.argsort(ref["iid"])
            inv = np.empty_like(r); inv[r] = np.arange(len(r))
            D[n] = {k: v[o][inv] for k, v in D[n].items()}
        L.append(f"\n## {split.upper()}  (n = {len(ref['y'])} images, {len(np.unique(ref['pid']))} patients)\n")

        # 1. confusion matrices
        fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6))
        axes = np.atleast_1d(axes)
        L.append("### 1. Confusion matrices (rows = true grade, columns = predicted)\n")
        for ax, n in zip(axes, names):
            cm = confusion_matrix(D[n]["y"], D[n]["pred"], labels=G)
            L.append(f"**{n}**\n\n| true \\ pred | " + " | ".join(str(g) for g in G) + " | support |")
            L.append("|---|" + "---|" * 6)
            for g in G:
                L.append(f"| {g} | " + " | ".join(str(int(x)) for x in cm[g]) + f" | {int(cm[g].sum())} |")
            L.append("")
            cmn = cm / cm.sum(1, keepdims=True).clip(1)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in G:
                for j in G:
                    ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
            ax.set_xticks(G); ax.set_yticks(G); ax.set_xlabel("predicted"); ax.set_ylabel("true")
            ax.set_title(f"{n} ({split})")
        fig.tight_layout(); fig.savefig(a.out / f"confusion_{split}.png", dpi=130); plt.close(fig)

        # 2. per-grade P/R/F1
        L.append("### 2. Per-grade precision / recall / F1 (support = true count)\n")
        L.append("| Grade | Support | " + " | ".join(f"{n} predicted | {n} P | {n} R | {n} F1" for n in names) + " |")
        L.append("|---|---|" + "---|---|---|---|" * len(names))
        pg = {n: per_grade(D[n]["y"], D[n]["pred"]) for n in names}
        for g in G:
            L.append(f"| {NAMES[g]} | {pg[names[0]][g]['support']} | " + " | ".join(
                f"{pg[n][g]['n_pred']} | {pg[n][g]['precision']:.3f} | {pg[n][g]['recall']:.3f} | {pg[n][g]['f1']:.3f}"
                for n in names) + " |")
        L.append("")

        # 3. calibration
        L.append("### 3. Calibration error (15-bin ECE; lower is better)\n")
        L.append("Per-grade and macro ECE are computed from the saved probabilities, which are taken "
                 "BEFORE the temperature calibrator. The last two columns are the model's reported "
                 "calibrated top-label ECE and Brier score from its evaluation file.\n")
        cal = {n: calibration(D[n]["y"], D[n]["probs"]) for n in names}
        evf = {"val": "evaluation_val.json", "test": "evaluation.json", "external": "evaluation_external.json"}[split]
        keys = ["ece_top_label", "ece_macro_ovr"] + [f"ece_g{g}" for g in G]
        L.append("| | " + " | ".join(k + " (uncal.)" for k in keys) + " | ECE calibrated (reported) | Brier calibrated (reported) |")
        L.append("|---|" + "---|" * (len(keys) + 2))
        for n, d in zip(names, a.seeds):
            rep = {}
            if (d / evf).exists():
                rep = json.loads((d / evf).read_text()).get("calibration") or {}
            cal[n]["ece_calibrated_reported"] = rep.get("ece")
            L.append(f"| {n} | " + " | ".join(f"{cal[n][k]:.4f}" for k in keys)
                     + f" | {rep.get('ece', float('nan')):.4f} | {rep.get('brier', float('nan')):.4f} |")
        L.append("")

        # 4. referable-DR recall vs specificity
        fig, ax = plt.subplots(figsize=(5.4, 4.8))
        L.append("### 4. Referable DR (grade ≥ 2): recall vs specificity\n")
        L.append("| | AUC | Spec @ 90% recall | Spec @ 95% recall | Recall @ 90% spec | Model decoder: recall / spec |")
        L.append("|---|---|---|---|---|---|")
        for n in names:
            yb = (D[n]["y"] >= 2).astype(int); s = D[n]["probs"][:, 2:].sum(1)
            fpr, tpr, _ = roc_curve(yb, s); spec = 1 - fpr
            def spec_at(r): return float(spec[np.argmax(tpr >= r)])
            def rec_at(sp): return float(tpr[np.where(spec >= sp)[0][-1]])
            pd_ = (D[n]["pred"] >= 2).astype(int)
            rr = float(pd_[yb == 1].mean()); ss = float(1 - pd_[yb == 0].mean())
            L.append(f"| {n} | {roc_auc_score(yb, s):.4f} | {spec_at(0.90):.3f} | {spec_at(0.95):.3f} | "
                     f"{rec_at(0.90):.3f} | {rr:.3f} / {ss:.3f} |")
            ax.plot(spec, tpr, label=f"{n} (AUC {roc_auc_score(yb, s):.3f})")
            ax.scatter([ss], [rr], s=25)
        ax.set_xlabel("specificity"); ax.set_ylabel("recall (sensitivity)"); ax.invert_xaxis()
        ax.set_title(f"Referable DR, {split}"); ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(a.out / f"referable_roc_{split}.png", dpi=130); plt.close(fig)
        L.append("")

        # 6. bootstrap
        bs, diffs = bootstrap({n: (D[n]["y"], D[n]["pred"], D[n]["probs"], D[n]["pid"]) for n in names},
                              a.bootstrap)
        keys = ["qwk", "macro_f1", "balanced", "accuracy", "balanced_accuracy", "ref_auc"] + [f"recall_g{g}" for g in G]
        L.append("### 6. Patient-level bootstrap 95% CIs\n")
        L.append("| Metric | " + " | ".join(names) + " |")
        L.append("|---|" + "---|" * len(names))
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{bs[n][k][0]:.3f} [{bs[n][k][1]:.3f}, {bs[n][k][2]:.3f}]"
                                             for n in names) + " |")
        for pair, dd in diffs.items():
            L.append(f"\n**Paired difference {pair}** (same patients; P(diff > 0) across resamples)\n")
            L.append("| Metric | Difference | 95% CI | P(>0) |")
            L.append("|---|---|---|---|")
            for k in keys:
                d0, lo, hi, p = dd[k]
                flag = " ✱" if (lo > 0 or hi < 0) else ""
                L.append(f"| {k} | {d0:+.3f}{flag} | [{lo:+.3f}, {hi:+.3f}] | {p:.2f} |")
        L.append("\n✱ = 95% CI excludes zero.\n")
        summary[split] = {"bootstrap": {n: {k: list(v) for k, v in bs[n].items()} for n in names},
                          "paired": {p: {k: list(v) for k, v in dd.items()} for p, dd in diffs.items()},
                          "per_grade": pg, "calibration": cal}

    # 5. exposure
    L.append("\n## 5. Cumulative training exposure per grade (sampled images over all epochs)\n")
    L.append("| Seed | Epochs | " + " | ".join(NAMES) + " | Total |")
    L.append("|---|---|" + "---|" * 6)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    w = 0.8 / len(names)
    for i, (n, d) in enumerate(zip(names, a.seeds)):
        cum, ne = exposure(d, a.samples_per_epoch)
        L.append(f"| {n} | {ne} | " + " | ".join(f"{int(c):,} ({c / max(cum.sum(), 1):.1%})" for c in cum)
                 + f" | {int(cum.sum()):,} |")
        ax.bar(G + i * w, cum, w, label=n)
        summary.setdefault("exposure", {})[n] = cum.tolist()
    ax.set_xticks(G + w * (len(names) - 1) / 2); ax.set_xticklabels([s.split()[0] for s in NAMES])
    ax.set_ylabel("images sampled"); ax.set_xlabel("grade"); ax.legend(); ax.set_title("Training exposure")
    fig.tight_layout(); fig.savefig(a.out / "exposure.png", dpi=130); plt.close(fig)
    L.append("\nFigures: confusion_<split>.png, referable_roc_<split>.png, exposure.png\n")

    (a.out / "seed_comparison.md").write_text("\n".join(L) + "\n")
    (a.out / "seed_comparison.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
