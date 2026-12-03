#!/usr/bin/env python3
"""R8 P4 - lesion segmenter (DDR) and lesion maps for every R8 cache.

Why: EyePACS has no lesion annotations and the morphological priors used before carried no
signal (AUROC ~0.5); the old DDR lesion encoder reached Dice 0.05. R8 trains a dedicated
segmenter on DDR's expert masks (microaneurysms MA, haemorrhages HE, hard exudates EX, soft
exudates SE) and uses its predictions to place the lesion crops, supervise the lesion experts
and target the XAI loss. IDRiD masks are never used here (they stay held out for XAI scoring);
DDR's own test split is held out from training and model selection.

Design
  * input: the retinal field exactly as in the R8 cache (circle crop, 1024 px), then the
    segmenter's own fixed normalisation (Graham: 4*I - 4*Gauss(I) + 128) so it is robust to
    camera colour; independent of whichever preprocessing the grader later uses.
  * model: U-Net, timm ResNet-34 encoder (ImageNet weights), 4 sigmoid outputs.
  * loss: focal BCE + soft Dice per class (lesions cover ~0.01-1% of the image).
  * training: random 512 px crops from the 1024 field (lesion-centred with p=0.6), flips,
    rotations, colour jitter; AMP; best epoch by mean Dice on DDR-val.
  * thresholds: per class, chosen on DDR-val; reported once on DDR-test (Dice, AUPR).
  * predict: full 1024 field -> per-class probability, max-pooled to 112 px (keeps 1-3 px
    microaneurysms visible), stored as lesions.npy (n, 6, 112, 112) uint8 in the order
    MA, HE, EX_H, EX_S, NV, ME (NV and ME are all-zero: DDR has no masks for them; R8 does
    not supervise or claim them); plus crop centres from the predicted lesion heat.

    python scripts/r8_04_lesion_segmenter.py prepare
    python scripts/r8_04_lesion_segmenter.py train
    python scripts/r8_04_lesion_segmenter.py test
    python scripts/r8_04_lesion_segmenter.py predict --cache ../data/cache_r8/eyepacs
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.config import OUT_DIR, RAW_DIR  # noqa: E402
from dr.data.lesion_priors import generate_lesion_crops  # noqa: E402
from dr.modules import a2_preprocess  # noqa: E402

LES = ("MA", "HE", "EX", "SE")             # DDR folder names; EX -> EX_H, SE -> EX_S downstream
DDR = RAW_DIR / "lesion" / "ddr" / "lesion_segmentation"
ANN_SPLIT = {"train": "train", "val": "val", "test": "tet"}   # DDR ships the test masks as 'tet'
OUT = OUT_DIR / "r8" / "lesion"
FIELD, MSZ = 1024, 112


# ----------------------------------------------------------------------------- data
def fov_of(bgr: np.ndarray) -> np.ndarray:
    m = (bgr[..., 2] > 12).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return m


def field_with_masks(bgr, masks):
    """Same crop/pad/resize as the R8 cache, applied to the image and its lesion masks."""
    fov = fov_of(bgr)
    img, fm = a2_preprocess.extract_retinal_field(bgr, fov, FIELD)
    img[fm == 0] = 0
    out = []
    for m in masks:
        stacked = np.dstack([m, m, m])
        mm, _ = a2_preprocess.extract_retinal_field(stacked, fov, FIELD)
        out.append((mm[..., 0] > 0).astype(np.uint8))   # area-resize then >0: tiny lesions survive
    return img, fm, np.stack(out)


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split, ann in ANN_SPLIT.items():
        names = sorted(p.stem for p in (DDR / "images" / split).glob("*.jpg"))
        X = np.zeros((len(names), FIELD, FIELD, 3), np.uint8)
        Y = np.zeros((len(names), 4, FIELD, FIELD), np.uint8)
        Fm = np.zeros((len(names), FIELD, FIELD), np.uint8)
        for i, n in enumerate(names):
            bgr = cv2.imread(str(DDR / "images" / split / f"{n}.jpg"))
            ms = []
            for l in LES:
                p = DDR / "annotations" / ann / l / f"{n}.tif"
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
                ms.append((m > 0).astype(np.uint8) if m is not None else np.zeros(bgr.shape[:2], np.uint8))
            X[i], Fm[i], Y[i] = field_with_masks(bgr, ms)
        np.save(OUT / f"ddr_{split}_x.npy", X); np.save(OUT / f"ddr_{split}_y.npy", Y)
        np.save(OUT / f"ddr_{split}_fov.npy", Fm)
        (OUT / f"ddr_{split}_names.json").write_text(json.dumps(names))
        print(f"[prepare] {split}: {len(names)} images; lesion pixel fraction "
              + ", ".join(f"{l} {Y[:, k].mean():.5f}" for k, l in enumerate(LES)))


def graham(x: torch.Tensor, fov: torch.Tensor) -> torch.Tensor:
    """x (B,3,H,W) in [0,1]; Graham local-mean subtraction inside the field, out ~[0,1]."""
    H = x.shape[-1]
    sigma = H / 30.0
    k = int(2 * round(3 * sigma) + 1)
    g = torch.exp(-0.5 * (torch.arange(k, device=x.device, dtype=x.dtype) - k // 2) ** 2 / sigma ** 2)
    g = (g / g.sum()).view(1, 1, 1, k)
    def sep(t):
        c = t.shape[1]
        t = F.conv2d(F.pad(t, (k // 2, k // 2, 0, 0)), g.expand(c, 1, 1, k), groups=c)
        return F.conv2d(F.pad(t, (0, 0, k // 2, k // 2)), g.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)
    x = x * fov
    blur = sep(x) / sep(fov).clamp_min(1e-3)      # mask-normalised: no bright rim at the field edge
    y = (4 * x - 4 * blur + 0.5).clamp(0, 1)
    return y * fov + 0.5 * (1 - fov)


# ----------------------------------------------------------------------------- model
class UNet(nn.Module):
    def __init__(self, n_out=4, encoder="resnet34", pretrained=True):
        super().__init__()
        import timm
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()          # e.g. [64, 64, 128, 256, 512]
        dec = [256, 128, 64, 32]
        self.up = nn.ModuleList()
        prev = ch[-1]
        for i, d in enumerate(dec):
            skip = ch[-2 - i]
            self.up.append(nn.Sequential(nn.Conv2d(prev + skip, d, 3, padding=1), nn.BatchNorm2d(d), nn.ReLU(True),
                                         nn.Conv2d(d, d, 3, padding=1), nn.BatchNorm2d(d), nn.ReLU(True)))
            prev = d
        self.final = nn.Sequential(nn.Conv2d(prev + 3, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, n_out, 1))

    def forward(self, x):
        f = self.enc(x)
        y = f[-1]
        for i, blk in enumerate(self.up):
            s = f[-2 - i]
            y = blk(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.final(torch.cat([y, x], 1))


def seg_loss(logit, y, gamma=2.0):
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    focal = ((1 - pt) ** gamma * bce).mean()
    inter = (p * y).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + y.sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return 10 * focal + dice.mean()


# ----------------------------------------------------------------------------- train
def load(split):
    return (np.load(OUT / f"ddr_{split}_x.npy", mmap_mode="r"), np.load(OUT / f"ddr_{split}_y.npy", mmap_mode="r"),
            np.load(OUT / f"ddr_{split}_fov.npy", mmap_mode="r"))


def batch_crops(X, Y, Fm, idx, size, rng, p_lesion=0.6):
    xs, ys, fs = [], [], []
    for i in idx:
        y = Y[i]
        if rng.random() < p_lesion and y.any():
            pts = np.argwhere(y.max(0) > 0)
            cy, cx = pts[rng.integers(len(pts))]
            cy = int(np.clip(cy + rng.integers(-size // 3, size // 3), size // 2, FIELD - size // 2))
            cx = int(np.clip(cx + rng.integers(-size // 3, size // 3), size // 2, FIELD - size // 2))
        else:
            cy, cx = rng.integers(size // 2, FIELD - size // 2, 2)
        sl = (slice(cy - size // 2, cy + size // 2), slice(cx - size // 2, cx + size // 2))
        x, yy, f = X[i][sl].copy(), y[:, sl[0], sl[1]].copy(), Fm[i][sl].copy()
        if rng.random() < 0.5:
            x, yy, f = x[:, ::-1], yy[:, :, ::-1], f[:, ::-1]
        if rng.random() < 0.5:
            x, yy, f = x[::-1], yy[:, ::-1], f[::-1]
        k = rng.integers(4)
        x, yy, f = np.rot90(x, k), np.rot90(yy, k, axes=(1, 2)), np.rot90(f, k)
        xs.append(np.ascontiguousarray(x)); ys.append(np.ascontiguousarray(yy)); fs.append(np.ascontiguousarray(f))
    return np.stack(xs), np.stack(ys), np.stack(fs)


def to_input(x_bgr_u8, fov_u8, dev, jitter=None):
    x = torch.as_tensor(x_bgr_u8[..., ::-1].copy(), device=dev).permute(0, 3, 1, 2).float() / 255
    f = torch.as_tensor(fov_u8, device=dev).float().unsqueeze(1).clamp(0, 1)
    if jitter is not None:
        g = 1 + (torch.rand(x.shape[0], 3, 1, 1, device=dev) - 0.5) * 2 * jitter
        x = (x * g).clamp(0, 1) ** (1 + (torch.rand(x.shape[0], 1, 1, 1, device=dev) - 0.5) * 0.4)
    return graham(x, f), f


@torch.no_grad()
def predict_full(model, X, Fm, dev, bs=4):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xi, fi = to_input(np.asarray(X[i:i + bs]), np.asarray(Fm[i:i + bs]), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(xi).float()) * fi
            p = (p + torch.sigmoid(model(xi.flip(-1)).float()).flip(-1) * fi) / 2
        out.append(p.cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def dice_at(p, y, t):
    pr = p >= t
    inter = (pr & (y > 0)).sum(); den = pr.sum() + (y > 0).sum()
    return float(2 * inter / den) if den else float("nan")


def aupr(p, y, n=200000, seed=0):
    from sklearn.metrics import average_precision_score
    yy, pp = (y > 0).ravel(), p.ravel().astype(np.float32)
    pos = np.flatnonzero(yy); neg = np.flatnonzero(~yy)
    rng = np.random.default_rng(seed)
    neg = rng.choice(neg, min(len(neg), n), replace=False)
    idx = np.concatenate([pos, neg])
    w = np.ones(len(idx)); w[len(pos):] = (~yy).sum() / len(neg)      # re-weight the subsampled negatives
    return float(average_precision_score(yy[idx], pp[idx], sample_weight=w))


def train(a) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(101); rng = np.random.default_rng(101)
    Xtr, Ytr, Ftr = load("train"); Xva, Yva, Fva = load("val")
    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tl = 0.0
        for _ in range(a.steps_per_epoch):
            idx = rng.integers(0, len(Xtr), a.batch)
            x, y, f = batch_crops(Xtr, Ytr, Ftr, idx, a.crop, rng)
            xi, fi = to_input(x, f, dev, jitter=0.15)
            yt = torch.as_tensor(y, device=dev).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = seg_loss(model(xi).float(), yt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item()
        P = predict_full(model, Xva, Fva, dev)
        d = {l: max(dice_at(P[:, k], Yva[:, k], t) for t in (0.3, 0.4, 0.5, 0.6)) for k, l in enumerate(LES)}
        md = float(np.nanmean(list(d.values())))
        hist.append({"epoch": ep, "loss": tl / a.steps_per_epoch, **{f"val_dice_{k}": v for k, v in d.items()},
                     "val_dice_mean": md, "sec": round(time.time() - t0, 1)})
        print(f"[seg e{ep}] loss {tl / a.steps_per_epoch:.4f} | val Dice " +
              " ".join(f"{k} {v:.3f}" for k, v in d.items()) + f" | mean {md:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if md > best:
            best = md; torch.save(model.state_dict(), OUT / "segmenter.pt")
        (OUT / "train_history.json").write_text(json.dumps(hist, indent=1))
    print(f"[seg] best val mean Dice {best:.3f} -> {OUT / 'segmenter.pt'}")


def test(a) -> None:
    dev = torch.device("cuda")
    model = UNet(pretrained=False).to(dev); model.load_state_dict(torch.load(OUT / "segmenter.pt", map_location=dev))
    Xva, Yva, Fva = load("val"); Xte, Yte, Fte = load("test")
    Pv = predict_full(model, Xva, Fva, dev); Pt = predict_full(model, Xte, Fte, dev)
    grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
    res = {"thresholds_fitted_on": "DDR val", "classes": {}}
    gate = {"MA": 0.15, "HE": 0.30, "EX": 0.40, "SE": None}
    for k, l in enumerate(LES):
        t = float(max(grid, key=lambda g: np.nan_to_num(dice_at(Pv[:, k], Yva[:, k], g))))
        res["classes"][l] = {"threshold": t, "val_dice": dice_at(Pv[:, k], Yva[:, k], t),
                             "test_dice": dice_at(Pt[:, k], Yte[:, k], t), "test_aupr": aupr(Pt[:, k], Yte[:, k]),
                             "gate": gate[l]}
    res["gate_passed"] = all(v["gate"] is None or v["test_dice"] >= v["gate"] for v in res["classes"].values())
    (OUT / "segmenter_test.json").write_text(json.dumps(res, indent=1))
    for l, v in res["classes"].items():
        print(f"[seg test] {l}: thr {v['threshold']:.2f} | val Dice {v['val_dice']:.3f} | "
              f"DDR-test Dice {v['test_dice']:.3f} AUPR {v['test_aupr']:.3f} (target {v['gate']})")
    print(f"[seg test] quality gate {'PASSED' if res['gate_passed'] else 'NOT passed'}")


@torch.no_grad()
def predict(a) -> None:
    import pandas as pd
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = UNet(pretrained=False).to(dev); model.load_state_dict(torch.load(OUT / "segmenter.pt", map_location=dev))
    model.eval()
    meta = pd.read_csv(a.cache / "meta.csv")
    anat = np.load(a.cache / "anatomy.npy", mmap_mode="r")
    n = len(meta)
    les = np.lib.format.open_memmap(a.cache / "lesions.npy", mode="w+", dtype=np.uint8, shape=(n, 6, MSZ, MSZ))
    crops = np.zeros((n, 8, 2), np.float32)
    burden = np.zeros((n, 4), np.float32)
    t0 = time.time()
    for s in range(0, n, a.batch):
        rows = meta.iloc[s:s + a.batch]
        X = np.stack([cv2.imread(str(a.cache / "images" / f"{r}.jpg")) for r in rows["row"]])
        Fm = np.stack([(cv2.imread(str(a.cache / "fov" / f"{r}.png"), 0) > 0).astype(np.uint8) for r in rows["row"]])
        xi, fi = to_input(X, Fm, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(xi).float()) * fi
            p = (p + torch.sigmoid(model(xi.flip(-1)).float()).flip(-1) * fi) / 2
        burden[s:s + len(rows)] = p.mean((2, 3)).cpu().numpy()
        small = F.adaptive_max_pool2d(p, MSZ).cpu().numpy()            # (b,4,112,112)
        for j in range(len(rows)):
            i = s + j
            les[i, :4] = (np.clip(small[j], 0, 1) * 255).astype(np.uint8)   # MA, HE, EX(_H), SE(=EX_S)
            r = rows.iloc[j]
            crops[i] = generate_lesion_crops(small[j], anat[i].astype(np.float32) / 255, Fm[j], n_crops=8,
                                             crop_frac=320 / FIELD,
                                             disc_center=(r.disc_x, r.disc_y), macula_center=(r.macula_x, r.macula_y))
        if (s // a.batch) % 200 == 0:
            print(f"  {s + len(rows)}/{n} ({(s + len(rows)) / (time.time() - t0):.1f} img/s)", flush=True)
    les.flush(); np.save(a.cache / "crops.npy", crops)
    for k, l in enumerate(("MA", "HE", "EX_H", "EX_S")):
        meta[f"seg_burden_{l}"] = burden[:, k]
    meta.to_csv(a.cache / "meta.csv", index=False)
    print(f"[seg predict] {n} images -> {a.cache}/lesions.npy, crops.npy ({(time.time() - t0) / 60:.1f} min)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train", "test", "predict"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"prepare": lambda: prepare(), "train": lambda: train(a), "test": lambda: test(a),
     "predict": lambda: predict(a)}[a.mode]()


if __name__ == "__main__":
    main()
