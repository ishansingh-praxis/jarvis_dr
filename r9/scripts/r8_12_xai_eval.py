#!/usr/bin/env python3
"""R8 P10 - XAI: attribution maps + faithfulness against EXPERT lesion masks (IDRiD seg 81, DDR test 225).

Target explained: the model's probability of referable DR, P(grade >= 2) = sum of class_probs[2:].
Methods
  M1 hires_gxi   gradient x input on the global view AND each of the 8 native-resolution crops, mapped back into the
                 1024 px field (crops placed at their centres, max-fused with the upsampled global map)
  M2 token_cam   gradient-weighted token attribution on RETFound's last block (relu(sum_d grad*token)), 32x32 grid
                 (a last-block gradient-weighted attribution, NOT Chefer et al.'s full layer-wise relevance propagation)
  M3 lesion_ev   the model's own lesion-expert evidence maps (max over MA, HE, EX, SE) - intrinsic explanation
  R  random      smoothed noise inside the field - the chance baseline every method must beat
Metrics (at 256 px; expert masks max-pooled, so 1-3 px microaneurysms are not lost)
  pointing game (top attribution pixel inside a lesion, 3 px tolerance) . AUPR vs the lesion mask . Dice at top-k
  (k = lesion area) . per-lesion-type AUPR . deletion curve: P(referable) as the top 2/5/10/20% attributed pixels are
  replaced by a local blur (faster drop = more faithful), vs random deletion . sanity check: maps after randomising the
  last 6 ViT blocks + heads must change (low rank correlation with the trained model's maps)

    python scripts/r8_12_xai_eval.py --ckpt <best.pt> --caches ../data/cache_r8/xai_idrid_seg ../data/cache_r8/xai_ddr_test --out <dir>
"""
import argparse, json, sys, time
from pathlib import Path

import cv2, numpy as np, torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.config import default_config  # noqa: E402
from dr.data.r8_cache import open_cache  # noqa: E402
from dr.model import build_model, prepare_for_inference  # noqa: E402
from dr.modules.a4_backbone_lora import inject_lora  # noqa: E402

LES = ("MA", "HE", "EX", "SE"); RES = 256; FRACS = (0.0, 0.02, 0.05, 0.10, 0.20)


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = default_config()
    for f in ("backbone", "fusion", "moe", "preproc", "head", "loss"):
        if f in ck.get("config", {}):
            setattr(cfg, f, ck["config"][f])
    cfg.r9 = ck.get("config", {}).get("r9")          # R9 head (None for R8 checkpoints)
    prepare_for_inference(cfg)
    m = build_model(cfg)
    inject_lora(m.backbone.vit, (ck.get("gla_lora") or ck.get("allora"))["ranks"], cfg.backbone)
    m.load_state_dict(ck["model"]); return m.to(device).eval(), cfg


def _r9_attach(ds, cfg):
    r9 = getattr(cfg, "r9", None)
    if r9:
        from dr.r9_extras import attach_r9, load_lesion_features
        feats = load_lesion_features(Path(r9["lesfeat_dir"]))[0] if r9.get("lesfeat_dir") else None
        print(f"[r9] {attach_r9(ds, feats, None)}")


def batch_of(it, device, grad):
    b = {}
    for k, v in it.items():
        if isinstance(v, np.ndarray):
            t = torch.as_tensor(v).unsqueeze(0).to(device)
            if grad and k in ("image", "crops"):
                t.requires_grad_(True)
            b[k] = t
        elif isinstance(v, (int, float, np.floating)):
            b[k] = torch.as_tensor([v]).to(device)
    return b


def p_ref(out):
    return out["ordinal"].class_probs.float()[:, 2:].sum(1)


def norm01(m, fov):
    v = m[fov > 0]; hi = np.percentile(v, 99.5) if v.size else 1.0
    return np.clip(m / (hi + 1e-12), 0, 1) * (fov > 0)


def attributions(model, it, centres, fov, device):
    store = {}
    def hook(_m, _i, o):
        if getattr(o, "tokens", None) is not None and "tokens" not in store:
            o.tokens.retain_grad(); store["tokens"] = o.tokens
    h = model.backbone.register_forward_hook(hook)
    b = batch_of(it, device, grad=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(b)
    p = p_ref(out); p.sum().backward(); h.remove()
    S = 1024
    gx = (b["image"].grad * b["image"]).detach().abs().sum(1)[0].float().cpu().numpy()
    glob = cv2.resize(gx, (S, S), interpolation=cv2.INTER_LINEAR)
    placed = np.zeros((S, S), np.float32)
    cg = (b["crops"].grad * b["crops"]).detach().abs().sum(2)[0].float().cpu().numpy()          # (C, h, w)
    cs = 320
    for k, (cx, cy) in enumerate(centres[: cg.shape[0]]):
        x0 = int(np.clip(round(cx) - cs // 2, 0, S - cs)); y0 = int(np.clip(round(cy) - cs // 2, 0, S - cs))
        placed[y0:y0 + cs, x0:x0 + cs] = np.maximum(placed[y0:y0 + cs, x0:x0 + cs], cv2.resize(cg[k], (cs, cs)))
    m1 = np.maximum(norm01(cv2.GaussianBlur(glob, (0, 0), 3), fov), norm01(cv2.GaussianBlur(placed, (0, 0), 3), fov))
    t, g = store["tokens"], store["tokens"].grad
    cam = F.relu((t * g).sum(-1))[0].float().detach().cpu().numpy()
    n = int(round(np.sqrt(cam.shape[0]))); cam = cam[-n * n:].reshape(n, n)
    m2 = norm01(cv2.resize(cam, (S, S), interpolation=cv2.INTER_CUBIC).clip(0), fov)
    ev = torch.sigmoid(out["moe"].evidence.float())[0, :4].amax(0).detach().cpu().numpy()
    m3 = norm01(cv2.resize(ev, (S, S), interpolation=cv2.INTER_LINEAR), fov)
    return {"hires_gxi": m1, "token_cam": m2, "lesion_ev": m3}, float(p.detach()[0])


def down(m):
    return cv2.resize(m.astype(np.float32), (RES, RES), interpolation=cv2.INTER_AREA)


def mask_down(mk):
    return (cv2.resize(mk.astype(np.uint8), (RES, RES), interpolation=cv2.INTER_AREA) > 0) | \
           (F.adaptive_max_pool2d(torch.tensor(mk[None, None], dtype=torch.float32), RES)[0, 0].numpy() > 0)


def loc_metrics(m, any_mask, fov):
    a, mk, fv = down(m), any_mask, down(fov) > 0.5
    r = {}
    yy, xx = np.unravel_index(np.argmax(a * fv), a.shape)
    r["pointing"] = float(cv2.dilate(mk.astype(np.uint8), np.ones((7, 7), np.uint8))[yy, xx] > 0)
    yt, sc = mk[fv].astype(int), a[fv]
    r["aupr"] = float(average_precision_score(yt, sc)) if yt.any() else np.nan
    k = int(mk.sum()); top = np.zeros_like(mk)
    if k:
        thr = np.sort(sc)[-k]; top = (a >= thr) & fv
    r["dice_topk"] = float(2 * (top & mk).sum() / (top.sum() + mk.sum() + 1e-9))
    r["base_rate"] = float(yt.mean())
    return r


@torch.no_grad()
def deletion(model, ds, j, m, device, rng, random=False):
    base = ds.preprocessed_rgb(j).astype(np.float32); fov = (base.sum(2) > 0)
    blur = cv2.GaussianBlur(base, (0, 0), 8)
    order_map = rng.random(m.shape) if random else m
    v = order_map[fov]; idx = np.argsort(-v); ys, xs = np.nonzero(fov)
    curve = []
    for f in FRACS:
        img = base.copy(); n = int(f * len(idx))
        if n:
            sel = idx[:n]; img[ys[sel], xs[sel]] = blur[ys[sel], xs[sel]]
        it = ds.item(j, pixel_override=np.clip(img, 0, 255).astype(np.uint8))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            curve.append(float(p_ref(model(batch_of(it, device, grad=False)))[0]))
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--caches", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sanity-n", type=int, default=30)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    model, cfg = load_model(a.ckpt, dev); rng = np.random.default_rng(101)
    rows, sheets, kept = [], [], []
    t0 = time.time()
    for cache in a.caches:
        ds = open_cache(cache, None, augment=False, cfg=cfg)
        _r9_attach(ds, cfg)
        n = len(ds.idx) if a.limit is None else min(a.limit, len(ds.idx))
        for j in ds.idx[:n]:
            r = int(ds.meta["row"].iat[j])
            masks = [cv2.imread(str(cache / "masks" / f"{r}_{k}.png"), 0) > 0 for k in range(4)]
            if not any(mk.any() for mk in masks):
                continue
            fov = (cv2.imread(str(cache / "fov" / f"{r}.png"), 0) > 0).astype(np.uint8)
            it = ds.item(int(j)); cen = ds._centres(ds.row_of(int(j)), 1024, cfg.preproc.n_crops)
            maps, p0 = attributions(model, it, cen, fov, dev)
            maps["random"] = norm01(cv2.GaussianBlur(rng.random((1024, 1024)).astype(np.float32), (0, 0), 6), fov)
            md = [mask_down(mk) for mk in masks]; anym = np.logical_or.reduce(md)
            rec = {"cohort": cache.name, "image": str(ds.meta["image_id"].iat[j]), "p_referable": p0}
            for name, mp in maps.items():
                for k, v in loc_metrics(mp, anym, fov).items():
                    rec[f"{name}_{k}"] = v
                for k, l in enumerate(LES):
                    if md[k].any():
                        fv = down(fov) > 0.5
                        rec[f"{name}_aupr_{l}"] = float(average_precision_score(md[k][fv].astype(int), down(mp)[fv]))
            rec["del_hires_gxi"] = deletion(model, ds, int(j), maps["hires_gxi"], dev, rng)
            rec["del_random"] = deletion(model, ds, int(j), maps["hires_gxi"], dev, rng, random=True)
            rows.append(rec); kept.append((cache, int(j), {k: v for k, v in maps.items() if k != "random"}))
            if len(sheets) < 4:
                im = cv2.resize(cv2.cvtColor(ds.preprocessed_rgb(int(j)), cv2.COLOR_RGB2BGR), (300, 300))
                hm = lambda m: cv2.applyColorMap((cv2.resize(m, (300, 300)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
                gt = np.zeros((300, 300, 3), np.uint8); gt[cv2.resize(anym.astype(np.uint8), (300, 300)) > 0] = (255, 255, 255)
                sheets.append(np.hstack([im, cv2.addWeighted(im, .5, hm(maps["hires_gxi"]), .5, 0),
                                         cv2.addWeighted(im, .5, hm(maps["lesion_ev"]), .5, 0), gt]))
            if len(rows) % 20 == 0:
                print(f"  {len(rows)} images ({time.time() - t0:.0f}s)", flush=True)
    # sanity: randomise the last 6 ViT blocks + heads, maps must change
    sane = {k: [] for k in ("hires_gxi", "token_cam", "lesion_ev")}
    rnd, _ = load_model(a.ckpt, dev)
    with torch.no_grad():
        nb = len(rnd.backbone.vit.blocks)
        keep = tuple(f"backbone.vit.blocks.{i}." for i in range(nb - 6)) + ("backbone.vit.patch_embed", "backbone.vit.cls_token",
                                                                           "backbone.vit.pos_embed")
        n_rand = 0
        for name, p_ in rnd.named_parameters():      # cascading randomisation: everything above the early ViT blocks
            if name.startswith(keep):
                continue
            (p_.normal_(0, 0.02) if p_.dim() > 1 else (p_.fill_(1.0) if name.endswith("weight") else p_.zero_())); n_rand += p_.numel()
        print(f"[sanity] randomised {n_rand:,} parameters (last 6 ViT blocks, lesion experts, fusion, heads)")
    for cache, j, m_orig in kept[: a.sanity_n]:
        ds = open_cache(cache, None, augment=False, cfg=cfg)
        _r9_attach(ds, cfg)
        fov = (cv2.imread(str(cache / "fov" / f"{int(ds.meta['row'].iat[j])}.png"), 0) > 0).astype(np.uint8)
        mr, _ = attributions(rnd, ds.item(j), ds._centres(ds.row_of(j), 1024, cfg.preproc.n_crops), fov, dev)
        for k in sane:
            a_, b_ = cv2.resize(m_orig[k], (64, 64)).ravel(), cv2.resize(mr[k], (64, 64)).ravel()
            sane[k].append(float(spearmanr(a_, b_).correlation))
    keys = [k for k in rows[0] if k not in ("cohort", "image") and not k.startswith("del_")]
    summ = {}
    for coh in sorted({r["cohort"] for r in rows}) + ["ALL"]:
        rr = [r for r in rows if coh == "ALL" or r["cohort"] == coh]
        summ[coh] = {"n_images": len(rr), **{k: float(np.nanmean([r.get(k, np.nan) for r in rr])) for k in keys}}
        for d in ("del_hires_gxi", "del_random"):
            c = np.mean([r[d] for r in rr], 0); summ[coh][f"{d}_curve"] = c.round(4).tolist()
            summ[coh][f"{d}_auc"] = float(np.trapz(c, FRACS) / max(c[0], 1e-6) / FRACS[-1])
    # sanity (Adebayo et al. 2018): a method whose map barely changes when the model is randomised is not explaining
    # the model; only methods with low correlation here are claimed
    summ["sanity_randomised_rank_corr"] = {k: (float(np.nanmean(v)) if v else None) for k, v in sane.items()}
    (a.out / "xai_eval.json").write_text(json.dumps(summ, indent=1, default=float))
    (a.out / "xai_eval_per_image.json").write_text(json.dumps(rows, default=float))
    if sheets:
        cv2.imwrite(str(a.out / "xai_examples.jpg"), np.vstack(sheets))
    print(json.dumps(summ["ALL"], indent=1, default=float)); print("sanity rank corr:", summ["sanity_randomised_rank_corr"])


if __name__ == "__main__":
    main()
