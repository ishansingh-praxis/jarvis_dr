#!/usr/bin/env python3
"""Extract each image's pre-head representation (z_mc) and class probabilities.

Input to the frozen-backbone fellow-eye head (37_fellow_eye_head.py).

  val / test   one TTA embedding per image: mean of the original and
               horizontally-flipped views, the same TTA as 04_evaluate.
  train        two views per image: the same TTA mean, plus one view from the
               training augmentation (flip / photometric jitter / crop jitter).
               Embeddings of images the backbone trained on are cleaner than
               val/test ones; the augmented view gives the head a less
               optimistic picture of them.

    python scripts/36_extract_embeddings.py --ckpt outputs/study/seed1337/best.pt \
        --out outputs/study/seed1337/embeddings
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import open_cache  # noqa: E402
from dr.config import CACHE_DIR, default_config  # noqa: E402
from dr.data.eyepacs import CachedEyePACS, seed_worker  # noqa: E402
from dr.model import build_model, prepare_for_inference  # noqa: E402

KEYS = ("image", "crops", "anatomy", "quality_axes", "hardness")


def load_model(ckpt: Path, device):
    cfg = default_config()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved = ck.get("config", {})
    for field in ("backbone", "fusion", "moe", "preproc", "head", "loss"):
        if isinstance(saved, dict) and field in saved:
            setattr(cfg, field, saved[field])
    prepare_for_inference(cfg)
    model = build_model(cfg)
    from dr.modules.a4_backbone_lora import inject_lora
    inject_lora(model.backbone.vit, (ck.get("gla_lora") or ck.get("allora"))["ranks"], cfg.backbone)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck


def flipped(b):
    v = dict(b)
    for k in ("image", "crops", "anatomy"):
        if k in b:
            v[k] = torch.flip(b[k], dims=[-1])
    return v


@torch.no_grad()
def run(model, loader, device, amp, tta: bool):
    Z, P, Y, I = [], [], [], []
    for batch in loader:
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        views = [b, flipped(b)] if tta else [b]
        zs, ps = [], []
        for vb in views:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                o = model({k: vb[k] for k in KEYS if k in vb})
            zs.append(o["z_mc"].float()); ps.append(o["ordinal"].class_probs.float())
        Z.append(torch.stack(zs).mean(0).cpu().numpy()); P.append(torch.stack(ps).mean(0).cpu().numpy())
        Y.append(b["grade"].cpu().numpy()); I.append(b["index"].cpu().numpy())
    return np.concatenate(Z), np.concatenate(P), np.concatenate(Y), np.concatenate(I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model, cfg, ck = load_model(a.ckpt, device)
    print(f"[setup] {a.ckpt} (epoch {ck.get('epoch')}, {ck.get('stage')}) on {device}, amp={amp}")
    a.out.mkdir(parents=True, exist_ok=True)

    for split in a.splits.split(","):
        t0 = time.time()
        plan = [("tta", False, True)] + ([("aug", True, False)] if split == "train" else [])
        res = {}
        for name, augment, tta in plan:
            ds = open_cache(a.cache, split, augment=augment, cfg=cfg)
            ld = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                            worker_init_fn=seed_worker if augment else None)
            z, p, y, idx = run(model, ld, device, amp, tta)
            meta = ds.meta.iloc[np.asarray(idx, dtype=int)]
            res[name] = (z, p, y, meta)
            print(f"[{split}] view '{name}': {len(y)} images, z dim {z.shape[1]}, {time.time() - t0:.0f}s")
        z0, p0, y0, meta = res["tta"]
        out = {"z": z0.astype(np.float32), "probs": p0.astype(np.float32), "y": y0.astype(np.int64),
               "patient_id": meta["patient_id"].astype(str).to_numpy(),
               "image_id": meta["image_id"].astype(str).to_numpy(),
               "eye": meta["eye"].astype(str).to_numpy()}
        if "aug" in res:
            za, pa, ya, ma = res["aug"]
            assert np.array_equal(ma["image_id"].astype(str).to_numpy(), out["image_id"]), "view order differs"
            out["z_aug"] = za.astype(np.float32); out["probs_aug"] = pa.astype(np.float32)
        np.savez_compressed(a.out / f"embeddings_{split}.npz", **out)
        print(f"[saved] {a.out / f'embeddings_{split}.npz'}")


if __name__ == "__main__":
    main()
