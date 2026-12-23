"""Synthetic multi-collection world with images for the pooled image models (task P5): cohort files, NIfTI series in
one image root per source, phase_records.csv, unified mask manifest and frozen-feature files. CPU, tiny volumes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from mribreast.config import schema
from mribreast.contracts import COLLECTION, PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.data.pooled import PooledCohortSource
from mribreast.synthetic.duke import write_duke_tables
from tests.unit.test_data_pooled import _row, _write

# in-plane first two axes for axial volumes (Duke, ISPY2, TCGA: LPS), sagittal ones (UCSF): j -> posterior, i -> superior
AXIAL = np.array([[-2.0, 0, 0], [0, -2.0, 0], [0, 0, 3.0]])
SAGITTAL = np.array([[0, 0, -3.0], [0, -2.0, 0], [2.0, 0, 0]])
SHAPE = (20, 18, 12)
LESION_RAS = {"axial": np.array([-12.0, 8.0, 5.0]), "sagittal": np.array([20.0, -4.0, -6.0])}


def _affine(matrix: np.ndarray, centre: np.ndarray) -> np.ndarray:
    affine = np.eye(4)
    affine[:3, :3] = matrix
    affine[:3, 3] = centre - matrix @ ((np.array(SHAPE) - 1) / 2)
    return affine


def _save(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _external_rows(n: int, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    mama, tcga = [], []
    for collection, first in (("ISPY1", 1001), ("NACT", 1), ("ISPY2", 100001)):
        for i in range(n // 2 if collection == "NACT" else n):
            hr, her2 = i % 2, int(rng.random() < 0.4)
            name = f"NACT_{first + i:02d}" if collection == "NACT" else f"{collection}_{first + i}"
            pcr = "" if i == n - 1 else int(i % 4 in (0, 3))   # the last patient has no pCR label
            mama.append(_row(name, collection, er=hr, pr=hr, her2=her2, hr=hr, pcr=pcr, age=35 + i,
                             phases=6 if collection == "ISPY2" else 3))
    for i in range(n // 2):
        tcga.append(_row(f"TCGA-A1-A0{i:02d}", "TCGA-BRCA", er=i % 2, pr=0, her2=0, hr=i % 2, age=50 + i))
    return mama, tcga


def write_world(root: Path, n_duke: int = 24, n_external: int = 12, seed: int = 0, images: bool = True) -> dict[str, Any]:
    root = Path(root)
    rng = np.random.default_rng(seed)
    duke = write_duke_tables(root / "duke", n_patients=n_duke, seed=seed)
    mama, tcga = _external_rows(n_external, rng)
    world: dict[str, Any] = {"root": root, "duke": duke, "mama_mia_cohort_file": _write(root, "mama_mia", mama),
                             "tcga_cohort_file": _write(root, "tcga_breast", tcga)}
    base = {"profile": "general", "phase_order": "explicit", "phase_count": "3", "cohort_profile": "pooled",
            "clinical_features_file": str(duke["clinical_features_file"]), "metadata_file": str(duke["metadata_file"]),
            "mama_mia_cohort_file": world["mama_mia_cohort_file"], "tcga_cohort_file": world["tcga_cohort_file"]}
    world["base"] = base
    frames = []
    for target in ("hr_pos", "her2_pos", "pcr_pooled"):
        cfg = schema.resolve("train", {**base, "target": target, "branches": "image", "image_arch": "feature_lr",
                                       "image_feature_groups": "radiomics_pooled",
                                       "pooled_radiomics_file": "x.csv"})
        frames.append(PooledCohortSource({**cfg, "image_feature_groups": ()}).load(cfg | {"image_feature_groups": ()}).frame)
    studies = pd.concat(frames, ignore_index=True).drop_duplicates(STUDY_ID).reset_index(drop=True)
    hr = frames[0].set_index(STUDY_ID)["label"]
    world["studies"], world["hr"] = studies, hr

    records, masks, mricore, radiomics = [], [], [], []
    for i, row in enumerate(studies.to_dict("records")):
        collection, study = row[COLLECTION], row[STUDY_ID]
        sagittal = collection in ("ISPY1", "NACT")
        folder = {"duke": "duke_images", "mama_mia": "mama_mia/nifti", "tcga_breast": "tcga_breast/nifti"}[row["source"]]
        image_root = root / folder
        uids = list(row[SERIES_UIDS])
        available = 6 if collection == "ISPY2" else 3
        if collection == "ISPY2":
            uids = [f"{row['source_patient_id']}-ph{k}" for k in range(6)]
        if collection == "NACT":
            series, index_series = (uids[0], uids[1], uids[1]), uids[:3]       # early == late
        elif collection == "ISPY2":
            series, index_series = (uids[0], uids[2], uids[5]), uids[:3]       # time selection != index selection
        else:
            series, index_series = tuple(uids[:3]), uids[:3]
        records.append({PATIENT_ID: row["source_patient_id"], STUDY_ID: study, COLLECTION: collection,
                        "image_root": str(image_root), "n_phases": available, "pre_series": series[0],
                        "early_series": series[1], "late_series": series[2], "index_series": "|".join(index_series)})
        predicted = collection in ("ISPY2", "DUKE") and i % 2 == 1
        mask_path = root / "masks" / f"{study}.nii.gz"
        masks.append({PATIENT_ID: row["source_patient_id"], STUDY_ID: study, "series_id": series[0], "slice_id": "",
                      "path": str(mask_path), "class_codes": '{"0": "background", "1": "lesion"}',
                      "source": "predicted" if predicted else "manual",
                      "mask_origin": "predicted_mri_core" if predicted else
                      ("tcga_lesion" if collection == "TCGA" else "expert_mama_mia"),
                      "qc_flag": str(int(i % 6 == 1)) if predicted else ""})
        positive = int(hr.get(study, 0))
        values = rng.normal(size=4) + np.array([2.0 * positive, 0, 0, 0])
        ids = {PATIENT_ID: row[PATIENT_ID], STUDY_ID: study, COLLECTION: collection}
        if i != 3:      # one study without frozen features
            mricore.append({**ids, **{f"mricore_early_{k:03d}": v for k, v in enumerate(values)}})
        radiomics.append({**ids, "radiomics_shape_MeshVolume": values[0], "radiomics_early_glcm_Contrast": values[1],
                          "radiomics_late_firstorder_Mean": values[2] if i % 5 else np.nan})
        if not images:
            continue
        kind = "sagittal" if sagittal else "axial"
        affine = _affine(SAGITTAL if sagittal else AXIAL, LESION_RAS[kind])
        grid = np.stack(np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij"), -1) @ affine[:3, :3].T + affine[:3, 3]
        lesion = np.linalg.norm(grid - LESION_RAS[kind] - np.array([4.0, 0, 0]), axis=-1) < 7.0
        _save(mask_path, lesion.astype(np.uint8), affine)
        pre = rng.normal(100, 4, size=SHAPE).astype(np.float32) * (3.0 if collection == "DUKE" else 1.0)
        for k, uid in enumerate(dict.fromkeys([*series, *index_series])):
            order = [*uids].index(uid)
            gain = 1.0 + lesion * (1.2 if positive else 0.3) * min(order, 2)
            _save(image_root / f"{uid}.nii.gz", pre if order == 0 else (pre * gain).astype(np.float32), affine)
    world["phase_records_file"] = _csv(root / "phase_records.csv", records)
    world["mask_manifest_file"] = _csv(root / "mask_manifest.csv", masks)
    world["pooled_mricore_file"] = _csv(root / "mricore.csv", mricore)
    world["pooled_radiomics_file"] = _csv(root / "radiomics.csv", radiomics)
    return world


def _csv(path: Path, rows: list[dict]) -> str:
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def world_cfg(world: dict[str, Any], stage: str = "train", **overrides: Any) -> dict[str, Any]:
    """dce4 fcn configuration on the world (``None`` removes a key)."""
    root = world["root"]
    values = {**world["base"], "target": "hr_pos", "branches": "image", "channel_set": "dce4",
              "phase_records_file": world["phase_records_file"], "mask_manifest_file": world["mask_manifest_file"],
              "mask_provider": "local_files", "mask_kind": "mixed", "mask_mode": "roi_crop",
              "mask_empty_policy": "error", "mri_model": "fcn", "target_size": "16 16 16", "crop_spacing": "2.0",
              "loss": "ce", "batch_sampling": "balanced_collection", "batch_size": "8", "epoch": "2", "lr": "0.01",
              "num_workers": "0", "ensemble_seeds": "1", "threshold_calibration_folds": "3",
              "split_scheme": "leave_collection_out", "prepared_root": str(root / "prepared"),
              "checkpoint_root": str(root / "ckpt"), "logs_root": str(root / "logs"),
              "trainer_extra_json": '{"enable_progress_bar": false, "accelerator": "cpu"}', **overrides}
    if stage == "validate":
        values.setdefault("validation_root", str(root / "validation"))
    return schema.resolve(stage, {k: v for k, v in values.items() if v is not None})


def feature_overrides(world: dict[str, Any], arch: str, groups: str = "mricore") -> dict[str, Any]:
    """Overrides turning :func:`world_cfg` into a frozen-feature model."""
    files = {"mricore": "pooled_mricore_file", "radiomics_pooled": "pooled_radiomics_file"}
    out = {k: None for k in ("channel_set", "phase_records_file", "mask_manifest_file", "mask_provider", "mask_kind",
                             "mask_mode", "mask_empty_policy", "target_size", "crop_spacing")}
    out.update({"image_arch": arch, "image_feature_groups": groups},
               **{files[g]: world[files[g]] for g in groups.split(",")})
    if arch == "feature_lr":
        out.update(batch_sampling=None, loss=None, ensemble_seeds=None)
    return out
