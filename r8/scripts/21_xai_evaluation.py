#!/usr/bin/env python3
"""Step 21 - Objective 4: attribution faithfulness, measured properly.

The XAI numbers in evaluation.json are scored as Dice at a fixed 0.5 threshold
between a min-max-normalised Grad-CAM and the union of the cached lesion
priors.  That comparison is mis-specified, and the reason is arithmetic rather
than empirical.

Dice = 2|A n B| / (|A| + |B|).  The lesion union B covers a median of well
under one percent of the pixels; a normalised saliency map A covers tens of
percent.  Even a PERFECT explanation - one whose above-threshold region
contains every annotated lesion pixel - is then capped at

    Dice_max = 2 min(|A|,|B|) / (|A| + |B|)

which for |A| = 0.30 and |B| = 0.009 is 0.059.  A reported Dice of 0.037 is
not "the explanation is worthless"; it is 63% of everything the metric can
express.  The metric is measuring the sparsity mismatch, not the explanation.

This script therefore reports, per image:

  * Dice at 0.5                    the existing number, reproduced exactly
  * Dice_max                       the analytic ceiling given the two areas
  * normalised Dice                Dice / Dice_max, in [0,1]
  * attribution AUROC              threshold-free: saliency as a per-pixel score
  * attribution AUPRC and lift     AUPRC / prevalence, the sparse-target metric
  * energy pointing game           saliency mass inside the mask (Wang 2020)
  * concentration ratio            energy / |B|, i.e. mass relative to chance
  * pointing game                  is the saliency argmax inside a lesion

The threshold-free metrics are the standard ones for saliency evaluation
against sparse targets and none of them were being computed.

    python scripts/21_xai_evaluation.py --ckpt outputs/vits_objectives/best.pt

Writes  outputs/xai_evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import open_cache  # noqa: E402
from dr.config import CACHE_DIR, OUT_DIR, RAW_DIR, default_config  # noqa: E402
from dr.csv_export import save_csv_alongside  # noqa: E402
from dr.data.eyepacs import CachedEyePACS, batch_from_rows  # noqa: E402
from dr.data.lesion_datasets import discover_all, split_records  # noqa: E402
from dr.data.lesion_priors import LesionPriorExtractor  # noqa: E402
from dr.model import build_model, prepare_for_inference  # noqa: E402
from dr.modules import a1_quality, a2_preprocess  # noqa: E402
from dr.modules.a9_xai import GradCAM, counterfactual_image, pointing_game  # noqa: E402
from dr.modules.external_lesion_batches import (  # noqa: E402
    LESION_NAMES, build_idrid_ddr_sample, build_input_from_preprocessed)


# ---------------------------------------------------------------------------
# Objective 4 fix: score attribution against real ophthalmologist masks
# ---------------------------------------------------------------------------
# The original evaluation scores Grad-CAM against `ds.lesions` - the
# morphological lesion PRIORS cached at preprocessing time, not human
# annotation (EyePACS carries no pixel labels at all). Objective 2 already
# established the stronger reference: 838 IDRiD + DDR images with real
# ophthalmologist masks. Reusing that reference here removes the "maybe it's
# a weak reference, not a weak explanation" caveat entirely - the one thing
# the evidence pack names as the single change that would make this evidence
# hard to attack. `build_idrid_ddr_sample` (shared with the training-time
# auxiliary loss in scripts/03_train.py) returns per-channel masks + a
# validity vector; this script only needs the union across annotated
# channels for the localisation metrics below.

def build_idrid_ddr_union_sample(rec, cfg, device, mask_size: int):
    sample = build_idrid_ddr_sample(rec, cfg, device, mask_size)
    if sample is None:
        return None
    batch, target_masks, valid = sample
    annotated = valid.bool()
    if not bool(annotated.any()):
        return None
    union = target_masks[0][annotated.cpu()].amax(0).cpu().numpy()
    return batch, union, annotated.cpu().numpy().reshape(-1)


def to_device(b, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}


def model_inputs(b: dict) -> dict:
    return {k: b[k] for k in ("image", "crops", "anatomy", "quality_axes",
                              "hardness") if k in b}


# --------------------------------------------------------------------------
def dice_at(sal: np.ndarray, mask: np.ndarray, thr: float = 0.5) -> float:
    a = (sal >= thr).astype(np.float32)
    b = (mask >= 0.5).astype(np.float32)
    s = a.sum() + b.sum()
    return float(2.0 * (a * b).sum() / s) if s > 0 else float("nan")


def dice_ceiling(area_a: float, area_b: float) -> float:
    """Largest Dice attainable at these two areas, i.e. maximal overlap."""
    s = area_a + area_b
    return float(2.0 * min(area_a, area_b) / s) if s > 0 else float("nan")


def energy_pointing(sal: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of total saliency mass falling inside the mask (Wang et al. 2020)."""
    m = (mask >= 0.5).astype(np.float32)
    tot = float(sal.sum())
    return float((sal * m).sum() / tot) if tot > 0 else float("nan")


def pointing_game_tolerant(sal: np.ndarray, union: np.ndarray, tol_px: int) -> float:
    """Pointing game with the standard tolerance (Zhang et al. 2016: 15 px at the
    input resolution): a hit if the saliency peak lies within `tol_px` of a lesion."""
    m = (union >= 0.5).astype(np.uint8)
    if m.sum() == 0:
        return float("nan")
    if tol_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
        m = cv2.dilate(m, k)
    y, x = divmod(int(np.argmax(sal)), sal.shape[1])
    return float(m[y, x] > 0)


METHODS = ("gradcam", "lesion_evidence", "attention")


def explanation_maps(model, cam, batch: dict, size: int, chans) -> dict:
    """All explanation maps for one image, each min-max scaled to [0,1] at `size`.

    gradcam          Grad-CAM on the global view's ViT tokens (32x32 grid)
    lesion_evidence  the A3 lesion experts' own evidence maps (mask_size, 112x112),
                     max over the lesion channels the reference annotates
    attention        A9 differentiable attribution from the A5 global<-lesion attention
    """
    import torch.nn.functional as F
    out_maps = {"gradcam": cam(batch, out_size=size)[0, 0].detach().cpu().numpy()}
    with torch.no_grad():
        o = model(batch)
    ev = torch.sigmoid(o["moe"].evidence.float())[0]                 # (n_lesion, M, M)
    if chans is not None:
        keep = torch.as_tensor(np.asarray(chans, bool)[:ev.shape[0]])
        if keep.any():
            ev = ev[keep]
    ev = ev.amax(0, keepdim=True)[None]
    att = o["attribution"].float()
    for name, t in (("lesion_evidence", ev), ("attention", att)):
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
        lo, hi = float(t.min()), float(t.max())
        out_maps[name] = ((t - lo) / (hi - lo + 1e-8)).cpu().numpy()
    return out_maps


def per_image_metrics(sal: np.ndarray, union: np.ndarray, tol_px: int = 0) -> dict | None:
    m = (union >= 0.5)
    if m.sum() == 0 or m.all():
        return None
    y = m.ravel().astype(np.int8)
    s = sal.ravel().astype(np.float64)
    area_b = float(m.mean())
    area_a = float((sal >= 0.5).mean())
    d = dice_at(sal, union)
    dmax = dice_ceiling(area_a, area_b)
    e = energy_pointing(sal, union)
    ap = float(average_precision_score(y, s))
    return {
        "area_saliency_ge_0.5": area_a,
        "area_lesion_union": area_b,
        "dice_at_0.5": d,
        "dice_ceiling": dmax,
        "dice_normalised": float(d / dmax) if dmax and dmax > 0 else float("nan"),
        "attribution_auroc": float(roc_auc_score(y, s)),
        "attribution_auprc": ap,
        "auprc_prevalence_baseline": area_b,
        "auprc_lift": float(ap / area_b) if area_b > 0 else float("nan"),
        "energy_pointing_game": e,
        "concentration_ratio": float(e / area_b) if area_b > 0 else float("nan"),
        "pointing_game": float(pointing_game(sal, union)),
        "pointing_game_tol": pointing_game_tolerant(sal, union, tol_px),
    }


def summarise(rows: list) -> dict:
    keys = [k for k, v in rows[0].items() if not isinstance(v, str)]   # skip source/role tags
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            out[k] = {"mean": float("nan"), "median": float("nan"), "n": 0}
            continue
        out[k] = {"mean": float(v.mean()), "median": float(np.median(v)),
                  "p25": float(np.quantile(v, .25)), "p75": float(np.quantile(v, .75)),
                  "n": int(v.size)}
    return out


def pretrain_sources(path: Path | None) -> set[str] | None:
    """Lesion sources the lesion encoder was pretrained on, read from the `sources.json`
    that 10_lesion_pretrain.py writes next to lesion_encoder.pt. None if unknown."""
    if path is None or not Path(path).exists():
        return None
    return {str(k).lower() for k in json.load(open(path))}


def select_reference_records(records: list, seen: set[str] | None, n: int) -> list[tuple]:
    """-> [(record, role)], role 'held_out' or 'external'.

    Sources the lesion encoder was pretrained on contribute only the held-out part of the
    deterministic split 10_lesion_pretrain.py used (same function, same seed, computed over
    the same set of sources, so it reproduces that split exactly). Sources it never saw
    (e.g. IDRiD when pretraining was DDR-only) are fully external and are scored in full.
    `n` caps each source separately (0 = no cap), so a small external set is never crowded
    out by a large in-distribution one.
    """
    by_src: dict[str, list] = {}
    for r in records:
        by_src.setdefault(r.source.lower(), []).append(r)
    if seen is None:                       # unknown provenance: treat every source as seen
        seen = set(by_src)
        print("[data] WARNING: lesion-pretraining sources unknown; treating every source "
              "as seen and scoring only its held-out split")
    seen_recs = [r for s, rs in by_src.items() if s in seen for r in rs]
    _tr, held = split_records(seen_recs, seed=1337) if seen_recs else ([], [])
    pools = {s: [(r, "held_out") for r in held if r.source.lower() == s]
             for s in sorted(by_src) if s in seen}
    pools.update({s: [(r, "external") for r in by_src[s]] for s in sorted(by_src) if s not in seen})

    rng = np.random.default_rng(1337)
    chosen = []
    for s in sorted(pools):
        pool = pools[s]
        if n and n < len(pool):
            pool = [pool[i] for i in sorted(rng.choice(len(pool), n, replace=False))]
        role = pool[0][1] if pool else "-"
        print(f"[data]   {s:6s}: {len(pool):4d} images scored ({role}"
              + (", never seen by lesion pretraining" if role == "external"
                 else ", held-out split of lesion pretraining") + ")")
        chosen += pool
    return chosen


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=OUT_DIR / "vits_objectives" / "best.pt")
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=120,
                    help="images to score; with --ref-masks idrid_ddr this caps EACH "
                         "lesion source separately (0 = all)")
    ap.add_argument("--device", default="cpu",
                    help="cpu by default so this can run beside a training job")
    ap.add_argument("--counterfactual", action="store_true",
                    help="also run the lesion-erasure counterfactual (2x slower)")
    ap.add_argument("--ref-masks", choices=("eyepacs", "idrid_ddr"), default="eyepacs",
                    help="'eyepacs' (default) scores against the cached "
                         "morphological lesion PRIORS, the weak reference the "
                         "evidence pack flags as a caveat. 'idrid_ddr' scores "
                         "against the 838 real ophthalmologist-annotated "
                         "images already used for Objective 2 - removes that "
                         "caveat entirely (Objective 4 fix).")
    ap.add_argument("--lesion-root", type=Path, default=RAW_DIR / "lesion",
                    help="root of the downloaded IDRiD/DDR annotations, used "
                         "only when --ref-masks idrid_ddr")
    ap.add_argument("--pretrain-sources", type=Path,
                    default=OUT_DIR / "study" / "lesion_pretrain" / "sources.json",
                    help="sources.json written by 10_lesion_pretrain.py. Sources listed "
                         "there are scored on their held-out split only; any other "
                         "source is scored in full as an external reference. If the "
                         "file is missing, every source is treated as seen.")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "xai_evaluation.json")
    args = ap.parse_args()

    cfg = default_config()
    cfg.device = args.device
    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved = ck.get("config", {})
    for field in ("backbone", "fusion", "moe", "preproc", "head", "loss"):
        if isinstance(saved, dict) and field in saved:
            setattr(cfg, field, saved[field])

    prepare_for_inference(cfg)           # weights come from the checkpoint, not from RETFound
    model = build_model(cfg)
    ranks = (ck.get("gla_lora") or ck.get("allora"))["ranks"]
    from dr.modules.a4_backbone_lora import inject_lora
    inject_lora(model.backbone.vit, ranks, cfg.backbone)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    print(f"[setup] device={device}  ckpt epoch={ck.get('epoch')} stage={ck.get('stage')}")

    cam = GradCAM(model)
    by_method = {m: [] for m in METHODS}
    rows = by_method["gradcam"]          # the original Grad-CAM rows, unchanged downstream
    cf_deltas = []
    # 15 px at the global input resolution, rescaled to the mask grid
    _g = lambda sec, k, d: (sec.get(k, d) if isinstance(sec, dict) else getattr(sec, k, d))
    tol_px = max(1, int(round(15 * _g(cfg.moe, "mask_size", 112) / float(_g(cfg.preproc, "global_size", 512)))))
    t0 = time.time()

    if args.ref_masks == "idrid_ddr":
        records, found = discover_all(args.lesion_root)
        if not records:
            raise SystemExit(f"no annotated records under {args.lesion_root}; "
                             f"run scripts/11_download_lesions.py first")
        # score only images the lesion encoder never trained on (see select_reference_records)
        seen = pretrain_sources(args.pretrain_sources)
        print(f"[data] lesion sources found: {list(found)}; lesion pretraining used: "
              f"{sorted(seen) if seen is not None else 'unknown'} ({args.pretrain_sources})")
        chosen = select_reference_records(records, seen, args.n)
        print(f"[data] idrid_ddr: scoring attribution on {len(chosen)} "
              f"ophthalmologist-annotated images")
        records = [r for r, _ in chosen]

        for i, (rec, role) in enumerate(chosen):
            sample = build_idrid_ddr_union_sample(rec, cfg, device, cfg.moe.mask_size)
            if sample is None:
                continue
            b1, union, chans = sample
            if union is None or union.max() < 0.5:
                continue
            maps = explanation_maps(model, cam, model_inputs(b1), union.shape[-1], chans)
            for meth, sal in maps.items():
                mm = per_image_metrics(sal, union, tol_px)
                if mm:
                    by_method[meth].append({"source": rec.source.lower(), "role": role,
                                            "image": rec.image.stem, **mm})

            if args.counterfactual:
                with torch.no_grad():
                    p0 = float(model(model_inputs(b1))["referable"])
                bgr = cv2.imread(str(rec.image), cv2.IMREAD_COLOR)
                cf = cv2.cvtColor(counterfactual_image(bgr, union), cv2.COLOR_BGR2RGB)
                # re-run A1/A2 on the counterfactual pixels so the model sees
                # a properly field-extracted image, exactly as for the original
                qrep = a1_quality.assess(cv2.cvtColor(cf, cv2.COLOR_RGB2BGR), cfg.quality)
                pre_cf = a2_preprocess.run(cv2.cvtColor(cf, cv2.COLOR_RGB2BGR),
                                          qrep, cfg.preproc)
                priors_cf = LesionPriorExtractor(out_size=cfg.moe.mask_size)(
                    pre_cf.image, pre_cf.fov_mask)
                b2 = build_input_from_preprocessed(pre_cf, priors_cf, cfg, device)
                with torch.no_grad():
                    p1 = float(model(model_inputs(b2))["referable"])
                cf_deltas.append(p0 - p1)

            if i % 20 == 0:
                print(f"    {i+1}/{len(records)}  "
                      f"{(i+1)/max(time.time()-t0,1e-6):.2f} img/s", flush=True)
    else:
        ds = open_cache(args.cache, args.split, augment=False, cfg=cfg)
        sub = list(ds.idx[:args.n])
        print(f"[data] {args.split}: scoring attribution on {len(sub)} images "
              f"(reference: cached morphological lesion priors, NOT "
              f"ophthalmologist annotation - see --ref-masks idrid_ddr)")

        for i, j in enumerate(sub):
            r = ds.row_of(j)
            les = np.asarray(ds.lesions[r]).astype(np.float32) / 255.0
            union = les.max(0)
            b1 = batch_from_rows(ds, [j], device)
            maps = explanation_maps(model, cam, model_inputs(b1), union.shape[-1], None)
            for meth, sal in maps.items():
                mm = per_image_metrics(sal, union, tol_px)
                if mm:
                    by_method[meth].append(mm)

            if args.counterfactual and union.max() >= 0.5:
                with torch.no_grad():
                    p0 = float(model(model_inputs(b1))["referable"])
                bgr = cv2.cvtColor(np.asarray(ds.images[r]), cv2.COLOR_RGB2BGR)
                cf = cv2.cvtColor(counterfactual_image(bgr, union), cv2.COLOR_BGR2RGB)
                b2 = batch_from_rows(ds, [j], device, pixel_override=cf[None])
                with torch.no_grad():
                    p1 = float(model(model_inputs(b2))["referable"])
                cf_deltas.append(p0 - p1)

            if i % 20 == 0:
                print(f"    {i+1}/{len(sub)}  {(i+1)/max(time.time()-t0,1e-6):.2f} img/s",
                      flush=True)
    cam.remove()

    if not rows:
        raise SystemExit("no image had a usable lesion mask")
    summ = summarise(rows)
    # per source (and per role) so an external set is never hidden inside a pooled number
    by_source = {}
    for key in sorted({(r["source"], r["role"]) for r in rows if "source" in r}):
        sub = [r for r in rows if (r.get("source"), r.get("role")) == key]
        by_source[key[0]] = {"role": key[1], "n_images_scored": len(sub),
                             "metrics": summarise(sub)}
    ext = [r for r in rows if r.get("role") == "external"]
    held = [r for r in rows if r.get("role") == "held_out"]

    doc = {
        "document": {
            "title": "Objective 4 - attribution faithfulness, threshold-free",
            "generated": time.strftime("%Y-%m-%d"),
            "generator": "scripts/21_xai_evaluation.py",
            "checkpoint": str(args.ckpt),
            "split": args.split if args.ref_masks == "eyepacs" else "idrid_ddr (external)",
            "ref_masks": args.ref_masks,
            "n_images_scored": len(rows),
            "device": str(device),
        },
        "why": {
            "problem": "Dice at a fixed threshold between a dense saliency map and a "
                       "sparse lesion mask is bounded by the sparsity mismatch, not by "
                       "explanation quality.",
            "bound": "Dice_max = 2*min(|A|,|B|) / (|A| + |B|)",
            "measured_areas": {
                "saliency_ge_0.5_median": summ["area_saliency_ge_0.5"]["median"],
                "lesion_union_median": summ["area_lesion_union"]["median"],
            },
        },
        "reference_mask": (
            {
                "what": "union over the six cached lesion-prior channels "
                        "(data/cache/lesions.npy), thresholded at 0.5",
                "channels": LESION_NAMES,
                "caveat": "these are the MORPHOLOGICAL priors from lesion_priors.py, "
                          "not ophthalmologist annotations. EyePACS carries no pixel "
                          "labels, so any attribution score computed on it is scored "
                          "against a weak reference. Re-run with --ref-masks idrid_ddr "
                          "to score against the 838 real ophthalmologist-annotated "
                          "images already used for Objective 2.",
            } if args.ref_masks == "eyepacs" else {
                "what": "union over per-image ophthalmologist annotation masks, "
                        "aligned into the same field-extraction geometry as the "
                        "model input",
                "source": str(args.lesion_root),
                "pretrain_sources_file": str(args.pretrain_sources),
                "roles": {s: v["role"] for s, v in by_source.items()},
                "caveat": "'held_out' sources were used for lesion pretraining; only "
                          "the held-out split is scored, but that split was also the "
                          "pretraining validation set (checkpoint selection), so it is "
                          "in-distribution. 'external' sources were never seen by any "
                          "training step and are the independent reference.",
            }
        ),
        "metrics": summ,
        "metrics_note": "'metrics' is Grad-CAM (the original method). 'metrics_by_method' "
                        "adds the A3 lesion-evidence maps (112x112) and the A9 attention "
                        "attribution on the same images. pointing_game_tol uses the "
                        f"standard 15 px tolerance ({tol_px} px on the mask grid).",
        "metrics_by_method": {
            m: {"metrics": summarise(r) if r else None,
                "metrics_by_source": ({src: summarise([x for x in r if x.get("source") == src])
                                       for src in sorted({x["source"] for x in r if "source" in x})}
                                      or None) if r else None}
            for m, r in by_method.items()},
        "metrics_by_source": by_source or None,
        "metrics_external": summarise(ext) if ext else None,
        "metrics_held_out": summarise(held) if held else None,
        "counterfactual": {
            "n": len(cf_deltas),
            "mean_delta_referable": float(np.mean(cf_deltas)) if cf_deltas else None,
            "median_delta_referable": float(np.median(cf_deltas)) if cf_deltas else None,
            "definition": "P(referable | original) - P(referable | lesions inpainted). "
                          "Positive means erasing the cited lesions lowers predicted "
                          "severity, i.e. the model is using them.",
        } if args.counterfactual else None,
        "per_image": rows,
    }
    json.dump(doc, open(args.out, "w"), indent=2)
    save_csv_alongside(rows, args.out,
                       csv_path=Path(args.out).with_name(Path(args.out).stem + "_per_image.csv"))
    save_csv_alongside(summ, args.out,
                       csv_path=Path(args.out).with_name(Path(args.out).stem + "_metrics.csv"))
    print(f"\n[write] {args.out}")

    print("\n%-28s %8s %8s" % ("metric", "mean", "median"))
    for k in ("area_saliency_ge_0.5", "area_lesion_union", "dice_at_0.5",
              "dice_ceiling", "dice_normalised", "attribution_auroc",
              "attribution_auprc", "auprc_lift", "energy_pointing_game",
              "concentration_ratio", "pointing_game"):
        print("%-28s %8.4f %8.4f" % (k, summ[k]["mean"], summ[k]["median"]))
    if by_source:
        cols = list(by_source)
        print("\n%-28s " % "mean by source" + " ".join("%14s" % f"{s} ({by_source[s]['role'][:4]})"
                                                       for s in cols))
        for k in ("dice_normalised", "attribution_auroc", "auprc_lift",
                  "energy_pointing_game", "pointing_game"):
            print("%-28s " % k + " ".join("%14.4f" % by_source[s]["metrics"][k]["mean"]
                                          for s in cols))
        print("%-28s " % "n" + " ".join("%14d" % by_source[s]["n_images_scored"] for s in cols))
    print("\nmean by explanation method " + " ".join("%16s" % m for m in METHODS))
    for k in ("attribution_auroc", "auprc_lift", "concentration_ratio", "energy_pointing_game",
              "dice_normalised", "pointing_game", "pointing_game_tol"):
        vals = []
        for m in METHODS:
            r = by_method[m]
            v = np.array([x[k] for x in r], float) if r else np.array([np.nan])
            vals.append(np.nanmean(v))
        print("%-27s " % k + " ".join("%16.4f" % v for v in vals))
    if cf_deltas:
        print("%-28s %8.4f %8.4f" % ("counterfactual delta P",
                                     float(np.mean(cf_deltas)),
                                     float(np.median(cf_deltas))))


if __name__ == "__main__":
    main()
