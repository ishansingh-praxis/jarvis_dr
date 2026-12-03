"""R8 dataset: the compressed raw-field cache + one preprocessing for every image.

Cache layout (scripts/r8_02_build_cache.py, scripts/r8_04_lesion_segmenter.py predict):
    images/<row>.jpg      retinal field, 1024 px BGR, black outside the circle
    fov/<row>.png         field-of-view mask
    lesions.npy           (n, 6, 112, 112) uint8 segmenter maps, MA HE EX_H EX_S NV ME (NV, ME zero)
    anatomy.npy           (n, 5, 112, 112) uint8 region maps
    crops.npy             (n, 8, 2) float32 crop centres (x, y) in the 1024 grid
    meta.csv              labels, split, quality axes, ..., `cache_idx` = array position

Preprocessing (cfg.preproc.r8_preproc), applied identically to every image of every cohort:
    raw               field only (what RETFound saw in pretraining)
    graham            4*I - 4*Gauss(I, sigma = S/30) + 128 inside the field, outside = 0
    colornorm_graham  Reinhard LAB mean/std matching to the training reference, then Graham
The output keeps the black surround at 0 so the crops, masks and attribution geometry are
unchanged.

Training-time augmentation (augment=True): horizontal flip, rotation +-15 deg, scale 0.9-1.1
(image, fov, lesion maps, anatomy and crop centres move together), photometric jitter, and,
when `robust_aug` is on, colour temperature / gamma / JPEG / noise / blur (robust_corrupt).
Augmentation runs BEFORE preprocessing, so the normalisation sees realistic camera variation.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .eyepacs import CachedEyePACS, _Q_COLS, photometric_jitter, robust_corrupt


def is_r8_cache(path) -> bool:
    return (Path(path) / "images").is_dir() and (Path(path) / "meta.csv").exists()


def open_cache(path, split="train", augment=False, cfg=None, seed: int = 1337):
    """The right dataset class for a cache directory (R8 JPEG cache or the old memmap cache)."""
    if is_r8_cache(path):
        return CachedR8(path, split, augment=augment, cfg=cfg, seed=seed)
    return CachedEyePACS(path, split, augment=augment, cfg=cfg, seed=seed)


def colour_reference(cache_dir, n: int = 2000, seed: int = 101) -> dict:
    """Mean/std of L, a, b inside the field over `n` TRAINING images (the Reinhard target)."""
    d = Path(cache_dir)
    meta = pd.read_csv(d / "meta.csv")
    tr = meta[meta["split"] == "train"]
    rows = tr.sample(min(n, len(tr)), random_state=seed)["row"].tolist()
    mu, sd = [], []
    for r in rows:
        bgr = cv2.imread(str(d / "images" / f"{r}.jpg"))
        fov = cv2.imread(str(d / "fov" / f"{r}.png"), 0) > 0
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[fov]
        mu.append(lab.mean(0)); sd.append(lab.std(0))
    return {"lab_mean": np.mean(mu, 0).tolist(), "lab_std": np.mean(sd, 0).tolist(),
            "n_images": len(rows), "source": "R8 EyePACS training split"}


def reinhard(bgr: np.ndarray, fov: np.ndarray, ref: dict) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = fov > 0
    if m.sum() < 100:
        return bgr
    px = lab[m]
    mu, sd = px.mean(0), px.std(0) + 1e-3
    lab[m] = (px - mu) / sd * np.asarray(ref["lab_std"], np.float32) + np.asarray(ref["lab_mean"], np.float32)
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out[~m] = 0
    return out


def graham(bgr: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Graham local-mean subtraction with a MASK-NORMALISED blur: the local mean is taken over
    retina pixels only, so the black surround does not create the usual bright rim at the field
    edge; the outer 3% of the circle is then trimmed."""
    S = bgr.shape[0]
    m = (fov > 0).astype(np.float32)
    x = bgr.astype(np.float32) * m[..., None]
    sig = S / 30.0
    num = cv2.GaussianBlur(x, (0, 0), sig)
    den = cv2.GaussianBlur(m, (0, 0), sig)[..., None]
    blur = num / np.maximum(den, 1e-3)
    y = np.clip(4 * x - 4 * blur + 128, 0, 255).astype(np.uint8)
    inner = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.03 * S) | 1,) * 2))
    y[inner == 0] = 0
    return y


def graham_original(bgr: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Graham (2015) exactly as published: 4*I - 4*Gauss(I, S/30) + 128, outside the field set to 0.
    Kept only as the reference the R8 variant is tested against."""
    S = bgr.shape[0]
    x = bgr.astype(np.float32)
    y = np.clip(4 * x - 4 * cv2.GaussianBlur(x, (0, 0), S / 30.0) + 128, 0, 255).astype(np.uint8)
    y[fov == 0] = 0
    return y


def masked_local_norm(bgr: np.ndarray, fov: np.ndarray, gain: float = 48.0) -> np.ndarray:
    """Candidate upgrade: retina-masked local MEAN and local STD normalisation,
    y = 128 + gain * (I - mu_local) / sigma_local, with mu and sigma taken over retina pixels only
    (normalised convolution), so the output is invariant to brightness/contrast scaling as well as
    illumination and colour cast; outer 3% of the field trimmed."""
    S = bgr.shape[0]
    m = (fov > 0).astype(np.float32)
    x = bgr.astype(np.float32) * m[..., None]
    sig = S / 30.0
    den = np.maximum(cv2.GaussianBlur(m, (0, 0), sig)[..., None], 1e-3)
    mu = cv2.GaussianBlur(x, (0, 0), sig) / den
    var = cv2.GaussianBlur(x * x, (0, 0), sig) / den - mu * mu
    sd = np.sqrt(np.maximum(var, 1.0))
    y = np.clip(128 + gain * (x - mu) / sd, 0, 255).astype(np.uint8)
    inner = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.03 * S) | 1,) * 2))
    y[inner == 0] = 0
    return y


def preprocess(bgr: np.ndarray, fov: np.ndarray, mode: str, ref: dict | None) -> np.ndarray:
    if mode == "raw":
        return bgr
    # RMLN = Retina-Masked Local Normalisation (R8). RMLN-G extends Graham (2015) local-mean subtraction with a
    # retina-masked normalised blur + rim trim; RMLN-LC also divides by the retina-masked local std.
    # 'graham' and 'masked_local_norm' are kept as aliases of RMLN-G / RMLN-LC (tests and earlier logs use them).
    if mode in ("rmln_g", "graham"):
        return graham(bgr, fov)
    if mode == "graham_original":
        return graham_original(bgr, fov)
    if mode in ("rmln_lc", "masked_local_norm"):
        return masked_local_norm(bgr, fov)
    if mode == "colornorm_graham":
        return graham(reinhard(bgr, fov, ref), fov)
    if mode == "colornorm":
        return reinhard(bgr, fov, ref)
    raise ValueError(f"unknown r8 preprocessing '{mode}'")


class CachedR8(CachedEyePACS):
    """Same item() contract as CachedEyePACS; pixels come from the JPEG cache."""

    def __init__(self, cache_dir, split="train", augment=False, cfg=None, seed: int = 1337):
        from ..config import default_config
        self.cfg = cfg if cfg is not None else default_config()
        self.dir = Path(cache_dir)
        self.meta = pd.read_csv(self.dir / "meta.csv").reset_index(drop=True)
        # the row index every array is addressed by; the hard-example miner and noise weights use it
        self.meta["cache_row"] = self.meta["cache_idx"].astype(int)
        self.meta_full = self.meta
        self.split = split
        self.augment = bool(augment)
        self.robust_aug = False
        self.rng = np.random.default_rng(seed)
        self.lesions = np.load(self.dir / "lesions.npy", mmap_mode="r")
        self.anatomy = np.load(self.dir / "anatomy.npy", mmap_mode="r")
        cp = self.dir / "crops.npy"
        self.crop_centres = np.load(cp, mmap_mode="r") if cp.exists() else None
        self.images = _ImagesView(self, len(self.meta), 1024)
        sel = (np.arange(len(self.meta)) if split is None or "split" not in self.meta.columns
               else np.where(self.meta["split"].to_numpy() == split)[0])
        self.idx = sel.astype(np.int64)
        self._hardness = np.zeros(len(self.meta), np.float32)
        have_q = all(c in self.meta.columns for c in _Q_COLS)
        self._qaxes = (self.meta[list(_Q_COLS)].to_numpy(np.float32) if have_q
                       else np.zeros((len(self.meta), 5), np.float32))
        self._domain = None
        pc = self.cfg.preproc
        self.mode = getattr(pc, "r8_preproc", "raw")
        ref_path = getattr(pc, "colour_ref", None)
        self.ref = json.loads(Path(ref_path).read_text()) if ref_path else None
        if "colornorm" in self.mode and self.ref is None:
            raise ValueError("colour normalisation needs cfg.preproc.colour_ref")

    def _load(self, j: int):
        r = int(self.meta["row"].iat[j])
        bgr = cv2.imread(str(self.dir / "images" / f"{r}.jpg"), cv2.IMREAD_COLOR)
        fov = (cv2.imread(str(self.dir / "fov" / f"{r}.png"), 0) > 0).astype(np.uint8)
        return bgr, fov

    def item(self, j: int, pixel_override=None, augment=None) -> dict:
        pc = self.cfg.preproc
        aug = self.augment if augment is None else augment
        j = int(j)
        r = self.row_of(j)
        bgr, fov = self._load(j)
        if pixel_override is not None:                       # (S,S,3) uint8 RGB, already-preprocessed space
            bgr = cv2.cvtColor(np.asarray(pixel_override), cv2.COLOR_RGB2BGR)
        les = np.asarray(self.lesions[r]).astype(np.float32) / 255.0
        ana = np.asarray(self.anatomy[r]).astype(np.float32) / 255.0
        S = bgr.shape[0]
        k = int(pc.n_crops)
        centres = self._centres(r, S, k).copy()

        if aug:
            if self.rng.random() < 0.5:
                bgr, fov = bgr[:, ::-1], fov[:, ::-1]
                les, ana = les[:, :, ::-1], ana[:, :, ::-1]
                centres[:, 0] = (S - 1) - centres[:, 0]
            if self.rng.random() < 0.7:                      # rotation / scale, everything together
                ang = self.rng.uniform(-15, 15); sc = self.rng.uniform(0.9, 1.1)
                Mt = cv2.getRotationMatrix2D((S / 2, S / 2), ang, sc)
                bgr = cv2.warpAffine(np.ascontiguousarray(bgr), Mt, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
                fov = cv2.warpAffine(np.ascontiguousarray(fov), Mt, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
                Ms = Mt.copy(); Ms[:, 2] *= les.shape[-1] / S
                m = les.shape[-1]
                les = np.stack([cv2.warpAffine(np.ascontiguousarray(c), Ms, (m, m), borderValue=0) for c in les])
                ana = np.stack([cv2.warpAffine(np.ascontiguousarray(c), Ms, (m, m), borderValue=0) for c in ana])
                centres = (np.c_[centres, np.ones(len(centres))] @ Mt.T).astype(np.float32)
                centres = np.clip(centres, 0, S - 1)
            bgr = np.ascontiguousarray(bgr)
            rgbf = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if self.rng.random() < 0.5:
                rgbf = photometric_jitter(rgbf, self.rng.uniform(0.9, 1.1), self.rng.uniform(-0.05, 0.05))
            cc = getattr(self.cfg, "correct", None)
            if self.robust_aug and cc is not None:
                rgbf = robust_corrupt(np.ascontiguousarray(rgbf), self.rng, cc)
            bgr = cv2.cvtColor((np.clip(rgbf, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            bgr[fov == 0] = 0

        thr = getattr(pc, "lesion_thresholds", None)
        if thr:
            les = les.copy()
            for k, t in enumerate(thr):
                les[k] = (les[k] >= float(t)).astype(np.float32)     # binary pseudo-mask (after any warp)
        if pixel_override is None:
            bgr = preprocess(np.ascontiguousarray(bgr), fov, self.mode, self.ref)
        img = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crops = self._cut(img, centres, jitter=aug)
        g = pc.global_size
        glob = img if S == g else cv2.resize(img, (g, g), interpolation=cv2.INTER_AREA)
        return {
            "image": np.ascontiguousarray(glob.transpose(2, 0, 1), np.float32),
            "crops": np.ascontiguousarray(crops.transpose(0, 3, 1, 2), np.float32),
            "lesion_masks": np.ascontiguousarray(les, np.float32),
            "anatomy": np.ascontiguousarray(ana, np.float32),
            "quality_axes": self._qaxes[j].copy(),
            "hardness": np.float32(self._hardness[r]),
            "grade": int(self.meta["grade"].iat[j]),
            "index": j,
            "cache_row": r,
        }

    def preprocessed_rgb(self, j: int) -> np.ndarray:
        """The model's view of image j as (S,S,3) uint8 RGB (for XAI overlays / pixel overrides)."""
        bgr, fov = self._load(int(j))
        return cv2.cvtColor(preprocess(bgr, fov, self.mode, self.ref), cv2.COLOR_BGR2RGB)


class _ImagesView:
    """Stands in for the old `images` memmap: `.shape`, and `[row]` -> the preprocessed (S,S,3)
    uint8 RGB image (in an R8 cache the row index equals the meta position)."""

    def __init__(self, ds: "CachedR8", n: int, s: int):
        self._ds = ds
        self.shape = (n, s, s, 3)

    def __getitem__(self, r):
        return self._ds.preprocessed_rgb(int(r))
