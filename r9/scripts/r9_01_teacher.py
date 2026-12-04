#!/usr/bin/env python3
"""R9 step 0: teacher targets for self-distillation.

R8 seed-101 best.pt -> class probabilities (orig + hflip averaged) for every EyePACS TRAIN image.
Train split only: validation/test never see the teacher, so selection and reporting stay clean.

    python r9/scripts/r9_01_teacher.py --ckpt outputs/r8/seed101/best.pt --cache data/cache_r8/eyepacs \
        --out outputs/r9/teacher/teacher_train.npz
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
from dr.config import default_config  # noqa: E402
from dr.data.r8_cache import open_cache  # noqa: E402
from dr.model import build_model, prepare_for_inference  # noqa: E402
from dr.modules.a4_backbone_lora import inject_lora  # noqa: E402

KEYS = ("image", "crops", "anatomy", "quality_axes", "hardness")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images only")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = default_config()
    for f in ("backbone", "fusion", "moe", "preproc", "head", "loss"):
        if f in ck.get("config", {}):
            setattr(cfg, f, ck["config"][f])
    prepare_for_inference(cfg)
    m = build_model(cfg)
    inject_lora(m.backbone.vit, (ck.get("gla_lora") or ck.get("allora"))["ranks"], cfg.backbone)
    m.load_state_dict(ck["model"])
    m.to(dev).eval()
    print(f"[teacher] {a.ckpt} epoch {ck.get('epoch')} stage {ck.get('stage')} | global {cfg.preproc.global_size}px",
          flush=True)

    ds = open_cache(a.cache, a.split, augment=False, cfg=cfg)
    if a.limit:
        ds.idx = ds.idx[: a.limit]
    ld = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    P, I, Y = [], [], []
    t0 = time.time()
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    for n, batch in enumerate(ld):
        b = {k: batch[k].to(dev) for k in KEYS if k in batch}
        views = []
        for flip in (False, True):
            vb = dict(b)
            if flip:
                for k in ("image", "crops", "anatomy"):
                    if k in vb:
                        vb[k] = torch.flip(vb[k], dims=[-1])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                views.append(m(vb)["ordinal"].class_probs.float())
        p = torch.stack(views).mean(0).clamp_min(0)
        P.append((p / p.sum(1, keepdim=True).clamp_min(1e-8)).cpu().numpy())
        I.append(batch["index"].numpy()); Y.append(batch["grade"].numpy())
        if n % 50 == 0:
            print(f"  {n * a.batch_size}/{len(ds)} images ({time.time() - t0:.0f}s)", flush=True)
    probs, idx, y = np.concatenate(P), np.concatenate(I), np.concatenate(Y)
    ids = ds.meta["image_id"].astype(str).to_numpy()[idx]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, image_id=ids, probs=probs.astype(np.float32), y=y)
    acc = float((probs.argmax(1) == y).mean())
    print(f"[teacher] saved {len(ids)} targets -> {a.out} | train argmax acc {acc:.3f} | "
          f"mean max-prob {probs.max(1).mean():.3f} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
