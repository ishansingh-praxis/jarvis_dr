"""Cohort helpers added for the revised methodology.

  minority_first_subsample   keep EVERY patient with any DR (worst eye >= 1) and
                             subsample only the No-DR-only patients. The old
                             stratified subsample kept the 36:1 imbalance and left
                             ~120 grade-4 images in a 6,000-image cache.
  load_fdr26_manifest        manifest for the external FDR26 cohort (Zenodo
                             record 23101200), same columns as build_manifest.
  load_messidor2_manifest    manifest for the external Messidor-2 cohort with the
                             adjudicated ICDR grades of Krause et al. 2018.
  save_split / load_split    freeze the patient -> split assignment once so every
                             later run, seed and baseline uses identical splits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def minority_first_subsample(df: pd.DataFrame, n_total: int, seed: int = 1337) -> pd.DataFrame:
    """Keep all DR patients; fill the remaining budget with No-DR-only patients.

    If the DR images alone already exceed `n_total`, they are all kept anyway:
    the point is never to throw minority-class images away.
    """
    rng = np.random.default_rng(seed)
    worst = df.groupby("patient_id")["grade"].max()
    dr_patients = set(worst[worst >= 1].index)
    keep_df = df[df.patient_id.isin(dr_patients)]
    budget = n_total - len(keep_df)
    nodr = worst[worst == 0].index.to_numpy().copy()
    rng.shuffle(nodr)
    chosen: list[str] = []
    used = 0
    per_patient = df.groupby("patient_id").size()
    for pid in nodr:
        if used >= budget:
            break
        chosen.append(pid)
        used += int(per_patient[pid])
    out = pd.concat([keep_df, df[df.patient_id.isin(set(chosen))]])
    return out.sort_values("image_id").reset_index(drop=True)


def load_fdr26_manifest(root: str | Path,
                        metadata_xlsx: str | Path | None = None) -> pd.DataFrame:
    """Manifest for FDR26: <root>/images/<image_id>.jpg + metadata_classification_DR.xlsx.

    `patient_id` is the first 8 characters of `image_id`. That is an INFERENCE from
    the naming pattern (up to 8 images share a prefix), not something the dataset
    documents - FDR26 is used as an external test cohort only, so a wrong guess
    cannot leak into training, but do not rely on it for patient-level claims.
    Metadata rows with no matching file (one known case) are dropped and reported.
    """
    root = Path(root)
    meta_path = Path(metadata_xlsx) if metadata_xlsx else root / "metadata_classification_DR.xlsx"
    if not meta_path.exists():
        raise FileNotFoundError(f"FDR26 metadata not found: {meta_path}")
    meta = pd.read_excel(meta_path)
    img_dir = root / "images"
    index: dict[str, Path] | None = None       # built lazily: only if the expected folder layout is not there
    rows, dropped = [], []
    for image_id, grade in zip(meta["image_id"].astype(str), meta["classe"]):
        p = img_dir / f"{image_id}.jpg"
        if not p.exists():
            if index is None:
                index = {q.stem: q for q in root.rglob("*")
                         if q.is_file() and q.suffix.lower() in (".jpg", ".jpeg", ".png")}
            p = index.get(image_id)
        if p is None or not Path(p).exists():
            dropped.append(image_id)
            continue
        rows.append({"path": str(p), "image_id": image_id,
                     "patient_id": image_id[:8], "eye": "unknown", "grade": int(grade)})
    if dropped:
        print(f"[fdr26] {len(dropped)} metadata row(s) have no image file and were "
              f"dropped: {dropped[:5]}")
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


_M2_IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _messidor2_pairs(root: Path, labelled: set[str]) -> dict[str, tuple[str, str]]:
    """Exam pairing from the ADCIS exam list, if it is somewhere under `root`.

    The official download ships a table (csv/xls/xlsx) with one row per exam and
    the two image file names of that exam. Any such table is accepted: a row counts
    as an exam when exactly two of its cells are labelled image ids. Eye side is
    read from the column header when it says left/right (or gauche/droite);
    otherwise it is 'unknown'. Returns {image_id: (exam_id, eye)}.
    """
    out: dict[str, tuple[str, str]] = {}
    canon = {s.lower(): s for s in labelled}   # exam list says .JPG where the grades say .jpg
    tables = [p for p in root.rglob("*") if p.is_file()
              and p.suffix.lower() in (".csv", ".xls", ".xlsx")
              and p.name != "messidor_data.csv"]
    for t in sorted(tables):
        try:
            tab = (pd.read_csv(t, sep=None, engine="python") if t.suffix.lower() == ".csv"
                   else pd.read_excel(t))
        except Exception:                                   # noqa: BLE001
            continue
        side = {}
        for c in tab.columns:
            h = str(c).lower()
            side[c] = ("left" if ("left" in h or "gauche" in h) else
                       "right" if ("right" in h or "droit" in h) else "unknown")
        found = {}
        for _, row in tab.iterrows():
            hits = [(canon[str(v).strip().lower()], side[c]) for c, v in row.items()
                    if str(v).strip().lower() in canon]
            if len(hits) == 2:
                exam = "m2_" + Path(hits[0][0]).stem
                for img, eye in hits:
                    found[img] = (exam, eye)
        if len(found) > len(out):
            out = found
    return out


def load_messidor2_manifest(root: str | Path,
                            labels_csv: str | Path | None = None) -> pd.DataFrame:
    """Manifest for Messidor-2 (external test cohort only) with adjudicated grades.

    Labels: `messidor_data.csv` (Kaggle google-brain/messidor2-dr-grades, CC0) with
    columns image_id, adjudicated_dr_grade, adjudicated_dme, adjudicated_gradable.
    Ungradable images (gradable == 0, no grade given) are dropped and counted.
    Images: the official Messidor-2 files anywhere under `root`, matched on the
    exact file name, falling back to the stem (case-insensitive).

    Patient grouping: from the ADCIS exam list if present (two eyes of one exam ->
    one patient, so fellow-eye methods and patient-level CIs are valid). Without it
    every image is its own patient and a warning is printed - CIs are then slightly
    too narrow because the two eyes of an exam are not resampled together.
    The `dme` column is kept for reporting; it is never used as a label here.
    """
    root = Path(root)
    lab_path = Path(labels_csv) if labels_csv else root / "messidor_data.csv"
    if not lab_path.exists():
        raise FileNotFoundError(f"Messidor-2 labels not found: {lab_path}")
    lab = pd.read_csv(lab_path)
    need = {"image_id", "adjudicated_dr_grade", "adjudicated_gradable"}
    if not need <= set(lab.columns):
        raise ValueError(f"{lab_path}: expected columns {sorted(need)}, got {list(lab.columns)}")
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in _M2_IMG_EXT:
            by_name.setdefault(p.name.lower(), p)
            by_stem.setdefault(p.stem.lower(), p)
    ungradable = int((lab["adjudicated_gradable"] != 1).sum())
    lab = lab[(lab["adjudicated_gradable"] == 1) & lab["adjudicated_dr_grade"].notna()]
    pairs = _messidor2_pairs(root, set(lab["image_id"].astype(str)))
    rows, missing = [], []
    for image_id, grade, dme in zip(lab["image_id"].astype(str), lab["adjudicated_dr_grade"],
                                    lab.get("adjudicated_dme", pd.Series([np.nan] * len(lab)))):
        p = by_name.get(image_id.lower()) or by_stem.get(Path(image_id).stem.lower())
        if p is None:
            missing.append(image_id)
            continue
        stem = Path(image_id).stem
        exam, eye = pairs.get(image_id, (stem, "unknown"))
        rows.append({"path": str(p), "image_id": stem, "patient_id": exam, "eye": eye,
                     "grade": int(grade), "dme": None if pd.isna(dme) else int(dme)})
    print(f"[messidor2] {len(rows)} gradable images found, {ungradable} ungradable dropped, "
          f"{len(missing)} labelled images with no file under {root}")
    if missing:
        print(f"[messidor2] e.g. missing: {missing[:5]}")
    if not rows:
        raise FileNotFoundError(f"no Messidor-2 images found under {root} - the Kaggle "
                                "grades dataset holds labels only; images come from ADCIS")
    if pairs:
        n_paired = sum(r["patient_id"].startswith("m2_") for r in rows)
        print(f"[messidor2] exam pairing applied to {n_paired} of {len(rows)} images")
    else:
        print("[messidor2] WARNING: no exam list found - each image is its own patient; "
              "fellow-eye methods unavailable and CIs ignore within-exam correlation")
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


def load_idrid_grading_manifest(root: str | Path) -> pd.DataFrame:
    """Manifest for IDRiD 'B. Disease Grading' (external test cohort only).

    `root` is the 'B. Disease Grading' folder: '1. Original Images/{a. Training Set,
    b. Testing Set}/IDRiD_NNN.jpg' and '2. Groundtruths/*.csv' (columns 'Image name',
    'Retinopathy grade', 'Risk of macular edema'). Both official subsets are used -
    nothing here is trained on, so IDRiD's own train/test split has no meaning.
    IDRiD documents neither patient nor eye, so each image is its own patient and
    the eye is 'unknown'. Image ids are prefixed with the subset ('tr_'/'te_')
    because the two subsets reuse file names. Risk of macular edema is kept as `dme`.
    """
    root = Path(root)
    rows, missing = [], []
    for csv_path in sorted((root / "2. Groundtruths").glob("*.csv")):
        sub = "te" if "test" in csv_path.name.lower() else "tr"
        img_dir = next(d for d in (root / "1. Original Images").iterdir()
                       if d.is_dir() and (("test" in d.name.lower()) == (sub == "te")))
        lab = pd.read_csv(csv_path)
        lab.columns = [c.strip() for c in lab.columns]
        for name, grade, dme in zip(lab["Image name"].astype(str), lab["Retinopathy grade"],
                                    lab["Risk of macular edema"]):
            name = name.strip()
            if not name or pd.isna(grade):
                continue
            p = next((img_dir / f"{name}{e}" for e in (".jpg", ".JPG", ".png")
                      if (img_dir / f"{name}{e}").exists()), None)
            if p is None:
                missing.append(f"{sub}/{name}")
                continue
            iid = f"{sub}_{name}"
            rows.append({"path": str(p), "image_id": iid, "patient_id": iid, "eye": "unknown",
                         "grade": int(grade), "dme": int(dme)})
    print(f"[idrid] {len(rows)} graded images, {len(missing)} labelled images with no file")
    if not rows:
        raise FileNotFoundError(f"no IDRiD grading images found under {root}")
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


def save_split(df: pd.DataFrame, path: str | Path) -> None:
    """Write {patient_id: split} so the split can be reused verbatim."""
    m = df.drop_duplicates("patient_id").set_index("patient_id")["split"].to_dict()
    Path(path).write_text(json.dumps(m, indent=0))


def load_split(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Apply a frozen split. Patients absent from the file are an error, not a guess."""
    m = json.loads(Path(path).read_text())
    missing = sorted(set(df.patient_id) - set(m))
    if missing:
        raise ValueError(f"{len(missing)} patients are not in the frozen split "
                         f"{path} (e.g. {missing[:3]}); rebuild the split deliberately.")
    out = df.copy()
    out["split"] = out.patient_id.map(m)
    return out


def load_kaggle_test_manifest(root: str | Path, labels_csv: str | Path) -> pd.DataFrame:
    """Official labelled Kaggle DR test set (the split the published QWK ~0.85 uses).

    `labels_csv` is the competition's `retinopathy_solution.csv` (columns `image`,
    `level`, optional `Usage`). Image stems look like `1234_left`. Rows whose image
    file cannot be found under `root` are dropped and counted. NOTE: this is ~53k
    images; cached at 1024 px that is ~170 GB, so use `--limit` (a stratified
    subsample) unless you have the disk - and say which you did in the paper.
    """
    root = Path(root)
    lab = pd.read_csv(labels_csv)
    cols = {c.lower().strip(): c for c in lab.columns}
    id_col, y_col = cols.get("image"), cols.get("level")
    if not id_col or not y_col:
        raise ValueError(f"{labels_csv}: expected columns 'image' and 'level', got {list(lab.columns)}")
    index: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpeg", ".jpg", ".png", ".tif", ".tiff"):
            index.setdefault(p.stem, p)
    rows, dropped = [], 0
    for stem, grade in zip(lab[id_col].astype(str), lab[y_col]):
        p = index.get(stem)
        if p is None or pd.isna(grade) or not 0 <= int(grade) <= 4:
            dropped += 1
            continue
        pid, eye = stem, "unknown"
        for e in ("left", "right"):
            if stem.lower().endswith("_" + e):
                pid, eye = stem[: -(len(e) + 1)], e
        rows.append({"path": str(p), "image_id": stem, "patient_id": pid,
                     "eye": eye, "grade": int(grade)})
    if dropped:
        print(f"[kaggle-test] {dropped} label rows had no image file / invalid grade")
    if not rows:
        raise FileNotFoundError(f"no labelled test images found under {root}")
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
