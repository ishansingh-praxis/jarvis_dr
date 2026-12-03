#!/usr/bin/env python3
"""R8 P2 - compressed raw-field cache (one per cohort).

Why: R8 applies ONE preprocessing to every image of every dataset, on the GPU at load
time (Graham / colour normalisation / raw are chosen later on validation). So the cache
stores only the extracted retinal field, untouched, at 1024 px - as JPEG q95 (~8-12 GB for
EyePACS instead of 110 GB for an uncompressed memmap, which would not fit on disk).

Per image it writes:
    <out>/images/<row>.jpg   retinal field, 1024 px, black outside the circle
    <out>/fov/<row>.png      field-of-view mask
and, at the end, <out>/meta.csv (labels, split, A1 quality axes + decision, camera/colour
fingerprint, optic-disc / macula centres, 64-bit difference hash for the duplicate audit)
and <out>/anatomy.npy (n, 5, 112, 112) uint8 region maps (disc, macula, arcades, periphery).

The quality references are calibrated on R8's own EyePACS TRAINING images (written to
<out>/quality_reference.json) and reused unchanged for the external cohorts, so Q_domain is
always measured against the training domain. Resumable: rows already written are skipped.

    python scripts/r8_02_build_cache.py --cohort eyepacs   --out ../data/cache_r8/eyepacs
    python scripts/r8_02_build_cache.py --cohort messidor2 --out ../data/cache_r8/messidor2 \
        --quality-reference ../data/cache_r8/eyepacs/quality_reference.json
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.config import DATA_DIR, RAW_DIR, default_config  # noqa: E402
from dr.cohort import (load_fdr26_manifest, load_idrid_grading_manifest,  # noqa: E402
                       load_messidor2_manifest, load_split)
from dr.data.eyepacs import build_manifest  # noqa: E402
from dr.data.lesion_priors import LesionPriorExtractor  # noqa: E402
from dr.modules import a1_quality, a2_preprocess  # noqa: E402

cv2.setNumThreads(1)
FIELD, MASK = 1024, 112
_CFG = None
_EXT = None
_OUT: Path | None = None
_MASKS: dict = {}


def dhash64(gray: np.ndarray) -> str:
    """64-bit difference hash of the field (duplicate / near-duplicate audit)."""
    s = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def _init(qref: dict, out: str, masks: dict | None = None) -> None:
    global _CFG, _EXT, _OUT, _MASKS
    _MASKS = masks or {}
    _CFG = default_config()
    for k in ("lesion_floor_cnr", "lesion_ref_cnr", "blur_ref"):
        if k in qref:
            setattr(_CFG.quality, k, qref[k])
    if "domain_ref" in qref:
        _CFG.quality.domain_ref = qref["domain_ref"]
    _EXT = LesionPriorExtractor(out_size=MASK)
    _OUT = Path(out)


def _one(args):
    row, path = args
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return ("unreadable", row, path)
    try:
        rep = a1_quality.assess(bgr, _CFG.quality)
        fov = rep.fov_mask if rep.fov_mask is not None else np.ones(bgr.shape[:2], np.uint8)
        field, fmask = a2_preprocess.extract_retinal_field(bgr, fov, FIELD)
        field[fmask == 0] = 0
        pri = _EXT(field, fmask)          # only the anatomy maps + disc/macula centres are kept
        if _MASKS.get(row):                # XAI cohorts: expert lesion masks, same crop/pad/resize as the image
            (_OUT / "masks").mkdir(exist_ok=True)
            for k, mp in enumerate(_MASKS[row]):
                mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if mp else None
                mk = (mk > 0).astype(np.uint8) if mk is not None else np.zeros(bgr.shape[:2], np.uint8)
                mm, _ = a2_preprocess.extract_retinal_field(np.dstack([mk] * 3) * 255, fov, FIELD)
                cv2.imwrite(str(_OUT / "masks" / f"{row}_{k}.png"), ((mm[..., 0] > 0) & (fmask > 0)).astype(np.uint8) * 255)
        ok1 = cv2.imwrite(str(_OUT / "images" / f"{row}.jpg"), field, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ok2 = cv2.imwrite(str(_OUT / "fov" / f"{row}.png"), (fmask > 0).astype(np.uint8) * 255)
        if not (ok1 and ok2):
            return ("error", row, "write failed")
        anat = (np.clip(pri.anatomy, 0, 1) * 255).astype(np.uint8)
        np.save(_OUT / "anatomy_parts" / f"{row}.npy", anat)
    except Exception as e:                                   # noqa: BLE001
        return ("error", row, f"{type(e).__name__}: {e}")
    meta = {"row": row, "quality_score": round(rep.score, 4), "q_quality": round(rep.q_quality, 4),
            "q_domain": round(rep.q_domain, 4), "q_lesion": round(rep.q_lesion, 4),
            "q_blur": round(rep.q_blur, 4), "q_illumination": round(rep.q_illumination, 4),
            "q_gradability": round(rep.gradability, 4), "q_artifact": round(rep.artifact, 4),
            "q_fov": round(rep.fov, 4), "quality_decision": rep.decision, "domain": rep.domain,
            "disc_x": pri.disc_center[0], "disc_y": pri.disc_center[1],
            "macula_x": pri.macula_center[0], "macula_y": pri.macula_center[1],
            "dhash": dhash64(cv2.cvtColor(field, cv2.COLOR_BGR2GRAY))}
    return ("ok", row, meta)


def manifest(cohort: str) -> pd.DataFrame:
    if cohort == "eyepacs":
        df = build_manifest(RAW_DIR / "eyepacs-hi")
        df = load_split(df, DATA_DIR / "split.json")          # the frozen patient split, unchanged
    elif cohort == "messidor2":
        df = load_messidor2_manifest(RAW_DIR / "messidor2"); df["split"] = "test"
    elif cohort == "idrid":
        df = load_idrid_grading_manifest(RAW_DIR / "lesion" / "idrid" / "B. Disease Grading"); df["split"] = "test"
    elif cohort == "fdr26":
        df = load_fdr26_manifest(RAW_DIR / "fdr26"); df["split"] = "test"
    elif cohort == "xai_idrid_seg":
        base = RAW_DIR / "lesion" / "idrid" / "A. Segmentation"
        sub = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates", "SE": "4. Soft Exudates"}
        rows = []
        for st, tag in (("a. Training Set", "tr"), ("b. Testing Set", "te")):
            for p in sorted((base / "1. Original Images" / st).glob("*.jpg")):
                mps = [(base / "2. All Segmentation Groundtruths" / st / sub[l] / f"{p.stem}_{l}.tif") for l in sub]
                rows.append({"path": str(p), "image_id": f"idseg_{tag}_{p.stem}", "patient_id": f"idseg_{tag}_{p.stem}",
                             "eye": "unknown", "grade": 0, "mask_paths": ";".join(str(m) if m.exists() else "" for m in mps)})
        df = pd.DataFrame(rows); df["split"] = "test"
    elif cohort == "xai_ddr_test":
        base = RAW_DIR / "lesion" / "ddr" / "lesion_segmentation"
        rows = []
        for p in sorted((base / "images" / "test").glob("*.jpg")):
            mps = [base / "annotations" / "tet" / l / f"{p.stem}.tif" for l in ("MA", "HE", "EX", "SE")]
            rows.append({"path": str(p), "image_id": f"ddrt_{p.stem}", "patient_id": f"ddrt_{p.stem}", "eye": "unknown",
                         "grade": 0, "mask_paths": ";".join(str(m) if m.exists() else "" for m in mps)})
        df = pd.DataFrame(rows); df["split"] = "test"
    else:
        raise SystemExit(f"unknown cohort {cohort}")
    return df.sort_values("image_id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["eyepacs", "messidor2", "idrid", "fdr26", "xai_idrid_seg", "xai_ddr_test"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quality-reference", type=Path, default=None,
                    help="reuse a reference (external cohorts: the R8 EyePACS one)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    a = ap.parse_args()

    df = manifest(a.cohort)
    if a.limit:
        df = df.iloc[: a.limit].copy()
    for d in ("images", "fov", "anatomy_parts"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    print(f"[r8 cache] {a.cohort}: {len(df)} images, {df.patient_id.nunique()} patients, "
          f"split {df.split.value_counts().to_dict()}")

    if a.quality_reference:
        qref = json.loads(a.quality_reference.read_text())
        print(f"[A1] reusing quality reference {a.quality_reference}")
    else:
        tr = df[df.split == "train"] if (df.split == "train").any() else df
        qref = a1_quality.calibrate_quality_reference(tr["path"].tolist(), sample=400, seed=101)
        print("[A1] quality reference calibrated on R8 training images")
    (a.out / "quality_reference.json").write_text(json.dumps(qref, indent=2))

    prog = a.out / "progress.csv"
    done: dict[int, dict] = {}
    if prog.exists():
        for r in csv.DictReader(prog.open()):
            done[int(r["row"])] = r
    todo = [(i, p) for i, p in enumerate(df["path"]) if i not in done]
    print(f"[r8 cache] {len(done)} rows already done, {len(todo)} to process with {a.workers} workers")
    failed = []
    t0 = time.time()
    fields = ["row", "quality_score", "q_quality", "q_domain", "q_lesion", "q_blur", "q_illumination",
              "q_gradability", "q_artifact", "q_fov", "quality_decision", "domain",
              "disc_x", "disc_y", "macula_x", "macula_y", "dhash"]
    new_file = not prog.exists()
    masks = ({i: r.split(";") for i, r in enumerate(df["mask_paths"])} if "mask_paths" in df.columns else {})
    with prog.open("a", newline="") as fh, mp.Pool(a.workers, initializer=_init,
                                                   initargs=(qref, str(a.out), masks)) as pool:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            w.writeheader()
        for k, res in enumerate(pool.imap_unordered(_one, todo, chunksize=8), 1):
            if res[0] == "ok":
                w.writerow(res[2]); done[res[1]] = res[2]
            else:
                failed.append({"row": res[1], "why": res[0], "detail": res[2]})
            if k % 500 == 0:
                fh.flush()
                rate = k / (time.time() - t0)
                print(f"  {k}/{len(todo)}  {rate:.1f} img/s  eta {(len(todo) - k) / max(rate, 1e-6) / 60:.1f} min",
                      flush=True)
    (a.out / "failed.json").write_text(json.dumps(failed, indent=1))

    ok_rows = sorted(done)
    meta = pd.DataFrame([done[r] for r in ok_rows]).astype({"row": int}).set_index("row")
    full = df.join(meta, how="inner")
    full.index.name = "row"
    full = full.reset_index()
    anat = np.lib.format.open_memmap(a.out / "anatomy.npy", mode="w+", dtype=np.uint8,
                                     shape=(len(full), 5, MASK, MASK))
    for j, r in enumerate(full["row"]):
        anat[j] = np.load(a.out / "anatomy_parts" / f"{r}.npy")
    anat.flush()
    full["cache_idx"] = np.arange(len(full))
    full.to_csv(a.out / "meta.csv", index=False)
    print(f"[r8 cache] done: {len(full)} ok, {len(failed)} failed, "
          f"{(time.time() - t0) / 60:.1f} min -> {a.out}")
    print("[r8 cache] quality decisions: " + str(full.quality_decision.value_counts().to_dict()))


if __name__ == "__main__":
    main()
