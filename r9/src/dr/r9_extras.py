"""R9 additions (docs/R9 plan, approved 4 Dec 2026). Everything here is OFF unless cfg.r9 is set.

1. Lesion-evidence shortcut: 23 image-level lesion/quality features (outputs/r8/baselines/features_*.npz,
   from the IDRiD/DDR-trained segmenter - no EyePACS labels involved) -> small MLP -> residual on z_mc.
   Zero-initialised last layer, so at step 0 the model is exactly the R8 model.
2. Fellow-eye fusion: the other eye of the same patient (found inside the batch by pair_key) enters as a
   gated, zero-initialised residual; dropped 30% of the time in training; a learned "missing" token when the
   fellow eye is absent (single-eye patients, IDRiD, dropped).
3. Self-distillation (born-again) from R8 seed-101 teacher probabilities on the TRAIN split only.
4. Paired sampling (both eyes of a patient in the same batch) and pair-preserving evaluation batches.
5. Must-beat-R8 reference: per (stage, stage_epoch) selection score of outputs/r8/seed101/history.csv.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler

N_LESFEAT = 23


# ----------------------------------------------------------------------------- model
class R9Head(nn.Module):
    def __init__(self, d: int, n_feat: int = N_LESFEAT, feat_drop: float = 0.3,
                 fellow: bool = True, fellow_drop: float = 0.3, use_lesfeat: bool = True):
        super().__init__()
        self.use_lesfeat, self.fellow = bool(use_lesfeat), bool(fellow)
        self.feat_drop, self.fellow_drop = float(feat_drop), float(fellow_drop)
        if self.use_lesfeat:
            self.les = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, 128), nn.GELU(),
                                     nn.Dropout(0.1), nn.Linear(128, d))
            nn.init.zeros_(self.les[-1].weight); nn.init.zeros_(self.les[-1].bias)
        if self.fellow:
            self.missing = nn.Parameter(torch.zeros(d))
            self.fel = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.fel[-1].weight); nn.init.zeros_(self.fel[-1].bias)
            self.fel_gate = nn.Linear(3 * d, 1)
            nn.init.zeros_(self.fel_gate.weight); nn.init.constant_(self.fel_gate.bias, -2.0)

    def forward(self, z: torch.Tensor, lesfeat=None, lesfeat_ok=None, pair_key=None) -> torch.Tensor:
        B = z.shape[0]
        if self.use_lesfeat and lesfeat is not None:
            f = lesfeat.to(z.dtype)
            keep = (lesfeat_ok.to(z.dtype).view(B, 1) if lesfeat_ok is not None
                    else torch.ones(B, 1, device=z.device, dtype=z.dtype))
            if self.training and self.feat_drop > 0:
                keep = keep * (torch.rand(B, 1, device=z.device) > self.feat_drop).to(z.dtype)
            z = z + keep * self.les(f * keep).to(z.dtype)
        if self.fellow:
            has = torch.zeros(B, dtype=torch.bool, device=z.device)
            idx = torch.arange(B, device=z.device)
            if pair_key is not None and B > 1:
                pk = pair_key.view(-1)
                eq = pk.view(B, 1) == pk.view(1, B)
                eq.fill_diagonal_(False)
                has = eq.any(1)
                idx = torch.where(has, eq.float().argmax(1), idx)
            if self.training and self.fellow_drop > 0:
                has = has & (torch.rand(B, device=z.device) > self.fellow_drop)
            zf = torch.where(has.view(B, 1), z[idx].detach(), self.missing.to(z.dtype).expand(B, -1))
            h = torch.cat([z, zf, z * zf], 1)
            z = z + torch.sigmoid(self.fel_gate(h)).to(z.dtype) * self.fel(h).to(z.dtype)
        return z


# ----------------------------------------------------------------------------- data
def _key(pid) -> int:
    return int(zlib.crc32(str(pid).encode()) & 0x7FFFFFFF)


def load_lesion_features(root: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """All features_*.npz in `root` merged by image_id; standardised with EyePACS TRAIN statistics."""
    root = Path(root)
    ep = np.load(root / "features_eyepacs.npz", allow_pickle=True)
    tr = ep["X"][np.asarray(ep["split"]).astype(str) == "train"].astype(np.float64)
    mu = np.nanmean(tr, 0); sd = np.nanstd(tr, 0); sd[sd < 1e-8] = 1.0
    table: dict = {}
    for f in sorted(root.glob("features_*.npz")):
        z = np.load(f, allow_pickle=True)
        X = np.clip((np.nan_to_num(z["X"].astype(np.float64), nan=0.0) - mu) / sd, -6, 6).astype(np.float32)
        for i, iid in enumerate(np.asarray(z["image_id"]).astype(str)):
            table.setdefault(iid, X[i])
    return table, mu, sd


def load_teacher(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {str(i): p.astype(np.float32) for i, p in zip(z["image_id"], z["probs"])}


def attach_r9(ds, feats: dict | None, teacher: dict | None = None) -> dict:
    """Wrap ds.item so every sample also carries lesfeat/lesfeat_ok/pair_key (+kd_probs/kd_ok)."""
    meta = ds.meta
    ids = meta["image_id"].astype(str).to_numpy()
    pids = meta["patient_id"].astype(str).to_numpy() if "patient_id" in meta.columns else ids
    keys = np.array([_key(p) for p in pids], np.int64)
    zero = np.zeros(N_LESFEAT, np.float32)
    orig = ds.item
    hit = 0 if feats is None else int(sum(i in feats for i in ids[ds.idx]))
    khit = 0 if teacher is None else int(sum(i in teacher for i in ids[ds.idx]))

    def item(j, pixel_override=None, augment=None):
        out = orig(j, pixel_override, augment)
        j = int(j)
        v = None if feats is None else feats.get(ids[j])
        out["lesfeat"] = v if v is not None else zero
        out["lesfeat_ok"] = np.float32(v is not None)
        out["pair_key"] = int(keys[j])
        if teacher is not None:
            t = teacher.get(ids[j])
            out["kd_probs"] = t if t is not None else np.full(5, 0.2, np.float32)
            out["kd_ok"] = np.float32(t is not None)
        return out

    ds.item = item
    ds._r9_pair_key = keys
    return {"n": len(ds), "lesfeat_hits": hit, "teacher_hits": khit}


def eye_units(ds) -> list[list[int]]:
    """Dataset POSITIONS (0..len-1) grouped by patient."""
    pids = ds.meta["patient_id"].astype(str).to_numpy()[ds.idx]
    groups: dict = {}
    for pos, p in enumerate(pids):
        groups.setdefault(p, []).append(pos)
    return list(groups.values())


class PairedSampler(Sampler):
    """Weighted draw of PATIENTS (weight = max of the eyes' sampling weights), both eyes emitted together.

    Keeps the minority-grade exposure of the eye-level sampler (a patient with any minority eye is drawn
    at that eye's rate) while putting fellow eyes in the same batch. Reproducible from `seed`.
    """

    def __init__(self, units: list[list[int]], eye_w: np.ndarray, num_samples: int, seed: int | None):
        self.units = units
        self.uw = torch.as_tensor([float(np.max(eye_w[u])) for u in units], dtype=torch.double)
        self.n = int(num_samples)
        self.seed = seed

    def __len__(self):
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        draws = torch.multinomial(self.uw, self.n, replacement=True, generator=g).tolist()
        out = []
        for u in draws:
            out.extend(self.units[u])
            if len(out) >= self.n:
                break
        return iter(out[: self.n])


def pair_batches(ds, batch_size: int) -> list[list[int]]:
    """Evaluation batches that never split a patient's eyes."""
    batches, cur = [], []
    for u in eye_units(ds):
        if cur and len(cur) + len(u) > batch_size:
            batches.append(cur); cur = []
        cur.extend(u)
    if cur:
        batches.append(cur)
    return batches


# ----------------------------------------------------------------------------- loss
def kd_loss(class_probs: torch.Tensor, kd_probs: torch.Tensor, kd_ok: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) on the CORAL class probabilities, only where a teacher target exists."""
    s = class_probs.float().clamp_min(1e-6); s = s / s.sum(1, keepdim=True)
    t = kd_probs.float().clamp_min(1e-6); t = t / t.sum(1, keepdim=True)
    kl = (t * (t.log() - s.log())).sum(1)
    ok = kd_ok.float()
    return (kl * ok).sum() / ok.sum().clamp_min(1.0)


# ----------------------------------------------------------------------------- gate
class R8Reference:
    def __init__(self, history_csv: Path):
        import pandas as pd
        h = pd.read_csv(history_csv)
        h = h[h["stage_epoch"] > 0]
        self.t = {(str(r.stage), int(r.stage_epoch)): float(r.selection_score) for r in h.itertuples()}

    def target(self, stage: str, stage_epoch: int) -> float | None:
        return self.t.get((stage, int(stage_epoch)))
