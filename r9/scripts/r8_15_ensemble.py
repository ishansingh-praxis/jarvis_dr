#!/usr/bin/env python3
"""R8 P12 - seed ensemble (CPU).

Averages the 6-view-TTA class probabilities of the R8 seeds image by image (aligned on image_id) for every
prediction file the decoder reads (validation, internal test, Messidor-2, IDRiD, FDR26), and writes them in the
same format, so r8_09_decode.py can fit and apply its validation-fitted decoders to the ensemble exactly as to a
single model. tta_std is averaged too (used by the referral rule).

    python scripts/r8_15_ensemble.py --seed-dirs outputs/r8/seed101 outputs/r8/seed202 outputs/r8/seed303 \
        --out outputs/r8/ensemble
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FILES = ("predictions_val_tta.npz", "predictions_test_tta.npz", "predictions_test_tta_messidor2.npz",
         "predictions_test_tta_idrid.npz", "predictions_test_tta_external.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for fn in FILES:
        zs = [np.load(d / fn, allow_pickle=True) for d in a.seed_dirs if (d / fn).exists()]
        if len(zs) < len(a.seed_dirs):
            print(f"[skip] {fn}: present for {len(zs)} of {len(a.seed_dirs)} seeds")
            continue
        ref = zs[0]
        ids = ref["image_id"].astype(str)
        P, T = [], []
        for z in zs:
            pos = {x: i for i, x in enumerate(z["image_id"].astype(str))}
            if set(pos) != set(ids):
                raise SystemExit(f"{fn}: seeds were evaluated on different images")
            order = np.array([pos[x] for x in ids])
            if not np.array_equal(z["y"][order], ref["y"]):
                raise SystemExit(f"{fn}: labels disagree between seeds")
            P.append(z["probs"][order].astype(np.float64))
            T.append(z["tta_std"][order] if "tta_std" in z.files else np.zeros(len(ids)))
        probs = np.mean(P, 0).astype(np.float32)
        np.savez_compressed(a.out / fn, y=ref["y"], pred=probs.argmax(1).astype(np.int64), probs=probs,
                            patient_id=ref["patient_id"], image_id=ref["image_id"],
                            tta_std=np.mean(T, 0).astype(np.float32), n_seeds=np.int64(len(zs)))
        print(f"[ok] {fn}: {len(zs)} seeds, {len(ids)} images")


if __name__ == "__main__":
    main()
