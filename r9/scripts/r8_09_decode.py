#!/usr/bin/env python3
"""R8 P8 - calibration, fellow-eye decoding, operating points, referral and patient-level CIs (CPU).

Everything is FITTED ON VALIDATION and then applied unchanged to the internal test and every external cohort.
  1. per-class temperature + bias on log class-probabilities (vector scaling), minimising validation NLL
  2. fellow-eye blend of the expected grade: e' = (1-w) e + w e_fellow (pairs = same patient, the two eyes); w on val
  3. cut-offs on e': 'balanced' (0.6 QWK + 0.4 macro-F1, primary) and 'qwk' (secondary)
  4. referral: ungradable (A1 retake or retinal detail <= the training threshold) OR normalised entropy > tau,
     tau chosen on validation for 90% automatic coverage; FN / FP of referable DR among auto-decided cases reported
  5. metrics with patient-level bootstrap 95% CIs (1,000 resamples)

    python scripts/r8_09_decode.py --pred-dir <dir with predictions_val_tta.npz ...> --out <dir>
"""
import argparse, json, sys
from pathlib import Path

import cv2, numpy as np, pandas as pd, torch
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr import stats as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
C8 = ROOT / "data" / "cache_r8"
COHORTS = {"internal": ("predictions_test_tta.npz", "eyepacs"), "messidor2": ("predictions_test_tta_messidor2.npz", "messidor2"),
           "idrid": ("predictions_test_tta_idrid.npz", "idrid"), "fdr26": ("predictions_test_tta_external.npz", "fdr26"),
           # IDRiD official grading test split = the 103 images of its 'Testing Set' (image ids prefixed te_)
           "idrid_official": ("predictions_test_tta_idrid.npz", "idrid")}


def load(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def detail_energy(cohort):
    """Retinal detail per image (same measure as test A8c); cached per cohort."""
    f = ROOT / "outputs/r8/audit" / f"detail_energy_{cohort}.csv"
    if cohort == "eyepacs":
        return pd.read_csv(ROOT / "outputs/r8/audit/detail_energy.csv").set_index("image_id")["detail_energy"]
    if f.exists():
        return pd.read_csv(f).set_index("image_id")["detail_energy"]
    m = pd.read_csv(C8 / cohort / "meta.csv"); out = []
    for r in m["row"]:
        b = cv2.resize(cv2.imread(str(C8 / cohort / "images" / f"{r}.jpg")), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        fv = cv2.erode((cv2.resize(cv2.imread(str(C8 / cohort / "fov" / f"{r}.png"), 0), (256, 256)) > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        g = b[..., 1]; mm = fv.astype(np.float32)
        mu = cv2.GaussianBlur(g * mm, (0, 0), 6) / np.maximum(cv2.GaussianBlur(mm, (0, 0), 6), 1e-3)
        out.append(float((g - mu)[fv].std() / (g[fv].mean() + 1.0)) if fv.sum() > 500 else 0.0)
    m["detail_energy"] = out; m[["image_id", "detail_energy"]].to_csv(f, index=False)
    return m.set_index("image_id")["detail_energy"]


def meta_for(cohort):
    m = pd.read_csv(C8 / cohort / "meta.csv").drop_duplicates("image_id").set_index("image_id")
    return m


def fit_vector_temperature(logp, y):
    lp = torch.tensor(logp, dtype=torch.float64); yt = torch.tensor(y)
    a = torch.ones(lp.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(lp.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200)
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(lp * a + b, yt); l.backward(); return l
    opt.step(closure)
    return a.detach().numpy(), b.detach().numpy()


def apply_vt(probs, a, b):
    z = np.log(np.clip(probs, 1e-8, 1)) * a + b
    z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def fellow(e, ids, meta):
    """Expected grade of the other eye of the same patient (NaN when unpaired)."""
    pid = meta.reindex(ids)["patient_id"].astype(str).to_numpy(); eye = meta.reindex(ids)["eye"].astype(str).to_numpy()
    df = pd.DataFrame({"e": e, "pid": pid, "eye": eye})
    out = np.full(len(e), np.nan)
    for _, g in df.groupby("pid"):
        if len(g) == 2 and set(g["eye"]) >= {"left", "right"} or (len(g) == 2 and g["eye"].nunique() == 2):
            i, j = g.index
            out[i], out[j] = df.e[j], df.e[i]
    return out


def bal(y, p):
    return 0.6 * cohen_kappa_score(y, p, weights="quadratic") + 0.4 * f1_score(y, p, average="macro")


def fit_cuts(e, y, obj):
    f = (lambda p: bal(y, p)) if obj == "balanced" else (lambda p: cohen_kappa_score(y, p, weights="quadratic"))
    c = np.array([0.5, 1.5, 2.5, 3.5])
    for _ in range(3):
        for i in range(4):
            lo = c[i - 1] + .02 if i else -0.5; hi = c[i + 1] - .02 if i < 3 else 4.5
            g = np.linspace(max(lo, c[i] - .6), min(hi, c[i] + .6), 49)
            c[i] = max(g, key=lambda v: f(np.digitize(e, np.r_[c[:i], v, c[i + 1:]])))
    return c


def ece(y, p, n=15):
    conf, pr = p.max(1), p.argmax(1); bins = np.minimum((conf * n).astype(int), n - 1)
    return float(sum(abs((pr[bins == k] == y[bins == k]).mean() - conf[bins == k].mean()) * (bins == k).mean() for k in range(n) if (bins == k).any()))


def report(y, probs, e, cuts, groups, n_boot):
    pred = np.digitize(e, cuts)
    ci = lambda f: S.cluster_bootstrap(f, groups, y, pred, n_boot=n_boot)
    out = {k: ci(f) for k, f in (("balanced", lambda a, b, w: 0.6 * S.qwk(a, b, w) + 0.4 * S.macro_f1(a, b, w)),
                                 ("qwk", S.qwk), ("f1", S.macro_f1), ("acc", S.accuracy))}
    out["recall"] = [float((pred[y == g] == g).mean()) if (y == g).any() else None for g in range(5)]
    for nm, k in (("auc_referable", 2), ("auc_sight_threatening", 3)):
        yb = (y >= k).astype(int); out[nm] = float(roc_auc_score(yb, probs[:, k:].sum(1))) if 0 < yb.sum() < len(yb) else None
    out["ece"] = ece(y, probs); out["grade_bias"] = float((pred - y).mean()); out["n"] = int(len(y))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--coverage", type=float, default=0.90)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    thr = json.loads((ROOT / "outputs/r8/label_noise/ungradable_rule.json").read_text())["detail_threshold"]

    V = load(a.pred_dir / "predictions_val_tta.npz"); mv = meta_for("eyepacs")
    av, bv = fit_vector_temperature(np.log(np.clip(V["probs"], 1e-8, 1)), V["y"])
    Pv = apply_vt(V["probs"], av, bv); ev = Pv @ np.arange(5); fv = fellow(ev, V["image_id"], mv)
    best = None
    for w in np.round(np.arange(0, 0.61, 0.05), 2):
        eb = np.where(np.isnan(fv), ev, (1 - w) * ev + w * np.nan_to_num(fv))
        c = fit_cuts(eb, V["y"], "balanced"); s = bal(V["y"], np.digitize(eb, c))
        if best is None or s > best[0] + 1e-9:
            best = (s, w, c)
    _, w, cuts_bal = best
    ebv = np.where(np.isnan(fv), ev, (1 - w) * ev + w * np.nan_to_num(fv))
    cuts_qwk = fit_cuts(ebv, V["y"], "qwk")
    ent = lambda P: -(P * np.log(np.clip(P, 1e-9, 1))).sum(1) / np.log(5)
    de_v = V["image_id"].astype(str); ung_v = (mv.reindex(de_v)["quality_decision"].to_numpy() == "retake") | \
        (detail_energy("eyepacs").reindex(de_v).to_numpy() <= thr)
    tstd_v = V.get("tta_std", np.zeros(len(V["y"])))
    tau_tta = float(np.quantile(tstd_v, 0.95)) if np.any(tstd_v > 0) else float("inf")   # 6-view disagreement
    pre = ung_v | (tstd_v > tau_tta)
    tau = float(np.quantile(ent(Pv)[~pre], max(1e-3, (a.coverage - pre.mean()) / max(1e-9, 1 - pre.mean())))) \
        if a.coverage > pre.mean() else 0.0
    dec = {"fitted_on": "EyePACS validation", "vector_temperature": {"a": av.tolist(), "b": bv.tolist()}, "fellow_weight": float(w),
           "cuts_balanced": cuts_bal.round(4).tolist(), "cuts_qwk": cuts_qwk.round(4).tolist(), "referral_entropy_tau": tau, "referral_tta_std_tau": tau_tta,
           "ungradable_detail_threshold": thr, "target_coverage": a.coverage}
    (a.out / "decoders.json").write_text(json.dumps(dec, indent=1))

    res = {"decoders": dec}
    # R9: honest validation number - 2-fold PATIENT split of val, decoder fitted on one half and scored on the
    # other (the "validation" row below is in-sample, because the decoder is fitted on all of val)
    pid_v = mv.reindex(V["image_id"].astype(str))["patient_id"].astype(str).to_numpy()
    upid = np.unique(pid_v); rs = np.random.default_rng(101); rs.shuffle(upid)
    fold = np.isin(pid_v, upid[: len(upid) // 2])
    yh, ph = np.zeros(len(V["y"]), int), {}
    for A in (fold, ~fold):
        B = ~A
        aA, bA = fit_vector_temperature(np.log(np.clip(V["probs"][A], 1e-8, 1)), V["y"][A])
        eAll = apply_vt(V["probs"], aA, bA) @ np.arange(5)
        fAll = fellow(eAll, V["image_id"], mv)
        bestA = None
        for ww in np.round(np.arange(0, 0.61, 0.05), 2):
            e2 = np.where(np.isnan(fAll), eAll, (1 - ww) * eAll + ww * np.nan_to_num(fAll))
            cc = fit_cuts(e2[A], V["y"][A], "balanced"); sc = bal(V["y"][A], np.digitize(e2[A], cc))
            if bestA is None or sc > bestA[0] + 1e-9:
                bestA = (sc, ww, cc, e2)
        yh[B] = np.digitize(bestA[3][B], bestA[2])
    from sklearn.metrics import cohen_kappa_score, f1_score
    res["validation_heldout_2fold"] = {
        "balanced": float(bal(V["y"], yh)), "qwk": float(cohen_kappa_score(V["y"], yh, weights="quadratic")),
        "f1_macro": float(f1_score(V["y"], yh, average="macro")),
        "recall": [float((yh[V["y"] == g] == g).mean()) for g in range(5)],
        "note": "decoder fitted on one half of the validation patients, scored on the other half, both ways"}
    print(f"[decode] held-out val (2-fold patient split): balanced {res['validation_heldout_2fold']['balanced']:.3f}")
    for cohort, (fn, cache) in {"validation": ("predictions_val_tta.npz", "eyepacs"), **COHORTS}.items():
        f = a.pred_dir / fn
        if not f.exists():
            continue
        Z = load(f)
        if cohort == "idrid_official":
            keep = np.char.startswith(Z["image_id"].astype(str), "te_")
            Z = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == keep.shape else v) for k, v in Z.items()}
        y = Z["y"]; ids = Z["image_id"].astype(str); meta = meta_for(cache)
        P = apply_vt(Z["probs"], av, bv); e = P @ np.arange(5); fe = fellow(e, ids, meta)
        eb = np.where(np.isnan(fe), e, (1 - w) * e + w * np.nan_to_num(fe))
        groups = Z["patient_id"].astype(str)
        r = {"calibration": {"ece_raw": ece(y, Z["probs"]), "ece_calibrated": ece(y, P)},
             "fellow_pairs": int((~np.isnan(fe)).sum()),
             "balanced_point": report(y, P, eb, cuts_bal, groups, a.n_boot),
             "qwk_point": report(y, P, eb, cuts_qwk, groups, a.n_boot)}
        ung = (meta.reindex(ids)["quality_decision"].to_numpy() == "retake") | (detail_energy(cache).reindex(ids).to_numpy() <= thr)
        tstd = Z.get("tta_std", np.zeros(len(y)))
        refer = ung | (ent(P) > tau) | (tstd > tau_tta); auto = ~refer; pred = np.digitize(eb, cuts_bal)
        yr, pr = (y >= 2), (pred >= 2)
        r["referral"] = {"coverage_auto": float(auto.mean()), "ungradable": int(ung.sum()),
                         "auto_FN_referable": int((yr & ~pr & auto).sum()), "auto_FP_referable": int((~yr & pr & auto).sum()),
                         "all_FN_referable": int((yr & ~pr).sum()), "all_FP_referable": int((~yr & pr).sum()),
                         "auto_balanced": bal(y[auto], pred[auto]) if auto.sum() > 50 else None}
        res[cohort] = r
        # per-image decoded outputs: input to the final paired comparison (r8_13_final_comparison.py)
        np.savez_compressed(a.out / f"decoded_{cohort}.npz", y=y, image_id=ids, patient_id=groups, probs_cal=P.astype(np.float32),
                            e_blend=eb.astype(np.float32), pred_balanced=np.digitize(eb, cuts_bal), pred_qwk=np.digitize(eb, cuts_qwk),
                            refer=refer, p_referable=P[:, 2:].sum(1).astype(np.float32), p_stdr=P[:, 3:].sum(1).astype(np.float32))
        bp = r["balanced_point"]
        print(f"[{cohort}] n={bp['n']} balanced {bp['balanced']['point']:.3f} [{bp['balanced']['lo']:.3f}-{bp['balanced']['hi']:.3f}] "
              f"QWK {bp['qwk']['point']:.3f} | QWK-point QWK {r['qwk_point']['qwk']['point']:.3f} | ECE {r['calibration']['ece_raw']:.3f}"
              f"->{r['calibration']['ece_calibrated']:.3f} | pairs {r['fellow_pairs']} | auto {r['referral']['coverage_auto']:.2f} "
              f"FN {r['referral']['all_FN_referable']}->{r['referral']['auto_FN_referable']} FP {r['referral']['all_FP_referable']}->{r['referral']['auto_FP_referable']}")
    (a.out / "decoded_results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
