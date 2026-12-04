#!/usr/bin/env python3
"""R8 P1 + P3 - data audit and the colour-normalisation reference (CPU only).

Audit (why: duplicates across splits inflate test results; inverted photos break the
disc/macula geometry; ungradable images carry grades nobody could assign):
  * near-duplicates: 64-bit difference hash, Hamming distance <= 3, reported within and ACROSS
    splits (a cross-split pair is a potential leak);
  * orientation: for each eye the side the optic disc usually sits on is learnt from the
    training split; images with the disc on the other side are listed as possible inversions;
  * quality: A1 decisions per split ('retake' images are down-weighted in P5).
Colour reference (P3): Reinhard LAB mean/std from 2,000 TRAINING images.

    python scripts/r8_01_audit.py --cache ../data/cache_r8/eyepacs --out ../outputs/r8/audit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.data.r8_cache import colour_reference  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hamming", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.cache / "meta.csv")
    rep = {"n_images": int(len(m)), "split": m["split"].value_counts().to_dict()}

    # near-duplicates (bucket on the first 16 bits, then exact Hamming inside buckets + neighbours)
    h = np.array([int(x, 16) for x in m["dhash"]], dtype=np.uint64)
    order = np.argsort(h)
    pairs = []
    hs, idx = h[order], order
    win = 64
    for i in range(len(hs)):
        for j in range(i + 1, min(i + win, len(hs))):
            d = bin(int(hs[i] ^ hs[j])).count("1")
            if d <= a.hamming:
                pairs.append((int(idx[i]), int(idx[j]), d))
    dup = pd.DataFrame(pairs, columns=["a", "b", "hamming"])
    if len(dup):
        dup["image_a"] = m["image_id"].to_numpy()[dup.a]; dup["image_b"] = m["image_id"].to_numpy()[dup.b]
        dup["split_a"] = m["split"].to_numpy()[dup.a]; dup["split_b"] = m["split"].to_numpy()[dup.b]
        dup["same_patient"] = m["patient_id"].to_numpy()[dup.a] == m["patient_id"].to_numpy()[dup.b]
        dup["grade_a"] = m["grade"].to_numpy()[dup.a]; dup["grade_b"] = m["grade"].to_numpy()[dup.b]
    dup.to_csv(a.out / "near_duplicates.csv", index=False)
    cross = dup[(dup.split_a != dup.split_b) & ~dup.same_patient] if len(dup) else dup
    rep["near_duplicate_pairs"] = int(len(dup))
    rep["cross_split_pairs_different_patient"] = int(len(cross))
    rep["duplicate_pairs_with_different_grade"] = int((dup.grade_a != dup.grade_b).sum()) if len(dup) else 0
    if len(cross):
        cross.to_csv(a.out / "cross_split_duplicates.csv", index=False)

    # orientation
    tr = m[m["split"] == "train"]
    side = {}
    for eye in ("left", "right"):
        e = tr[tr["eye"] == eye]
        if len(e):
            side[eye] = "right" if (e["disc_x"] > 512).mean() >= 0.5 else "left"
    m["disc_side"] = np.where(m["disc_x"] > 512, "right", "left")
    m["possibly_inverted"] = [(eye in side and s != side[eye]) for eye, s in zip(m["eye"], m["disc_side"])]
    m.loc[m["possibly_inverted"], ["image_id", "eye", "disc_x", "split", "grade"]].to_csv(
        a.out / "possibly_inverted.csv", index=False)
    rep["usual_disc_side"] = side
    rep["possibly_inverted"] = {s: int(v) for s, v in m.groupby("split")["possibly_inverted"].sum().items()}
    rep["quality_decision"] = {s: g["quality_decision"].value_counts().to_dict() for s, g in m.groupby("split")}
    (a.out / "audit.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps(rep, indent=1, default=int))

    ref = colour_reference(a.cache)
    (a.out / "colour_reference.json").write_text(json.dumps(ref, indent=1))
    print(f"[colour ref] LAB mean {np.round(ref['lab_mean'], 1).tolist()} std {np.round(ref['lab_std'], 1).tolist()}")


if __name__ == "__main__":
    main()
