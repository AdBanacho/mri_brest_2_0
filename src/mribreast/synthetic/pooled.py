"""Synthetic multi-collection cohort of the pooled study (no real patient data; docs/research/pooled-design.md).

Two generators, both deterministic for a seed:

* :func:`write_world` writes the *prepared* inputs of the pooled models directly (cohort files, phase records, mask
  manifest, frozen-feature tables and, with ``images=True``, tiny NIfTI series). It is fast enough for hundreds of
  patients when only the feature tables are needed.
* :func:`write_release` writes a tiny copy of the *raw* releases (Duke workbooks + converted NIfTI with sidecars, the
  MAMA-MIA table, images and expert masks, the TCGA tables, images and lesion masks) and :func:`prepare_release` runs
  the real preparation commands on it (``mama-mia-convert``, ``external-cohort``, ``pooled-phases``,
  ``pooled-seg-items/predict/unify``, ``mricore-embed --roi mask``, ``radiomics``). Only the three components that need
  external weights or packages are replaced by stand-ins: :class:`BoxSegmenter`, :func:`toy_encoder` and
  :class:`ToyExtractor`. ``python -m mribreast make-synthetic --pooled`` does both steps.

Planted effects (:class:`Signals`): a receptor signal in every collection, a pCR signal inside **one** HR x HER2 stratum,
and a site effect that is confounded with the pCR prevalence of the collections.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import nibabel as nib
import numpy as np
import pandas as pd

from mribreast.contracts import COLLECTION, PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.synthetic.duke import DCE_DESCRIPTIONS, write_duke_tables
from mribreast.synthetic.imaging import _boxes_map, synthetic_descending, write_slice_order_sidecar

EXT_COLUMNS = ["patient_id", "study_id", "collection", "series_uids", "phase_count", "manufacturer", "field_strength",
               "age", "er", "pr", "her2", "hr_pos", "pcr"]
# in-plane first two axes for axial volumes (Duke, ISPY2, TCGA: LPS), sagittal ones (UCSF): j -> posterior, i -> superior
AXIAL = np.array([[-2.0, 0, 0], [0, -2.0, 0], [0, 0, 3.0]])
SAGITTAL = np.array([[0, 0, -3.0], [0, -2.0, 0], [2.0, 0, 0]])
SHAPE = (20, 18, 12)
LESION_RAS = {"axial": np.array([-12.0, 8.0, 5.0]), "sagittal": np.array([20.0, -4.0, -6.0])}
SITE = {"DUKE": 0, "ISPY1": 1, "NACT": 1, "ISPY2": 2, "TCGA": 3}          # order = order of the pCR prevalences below
PREVALENCE = {"DUKE": 0.3, "ISPY1": 0.5, "NACT": 0.5, "ISPY2": 0.7}       # DUKE: what the synthetic workbook has
VENDORS = {"DUKE": "SIEMENS", "ISPY1": "GE MEDICAL SYSTEMS", "NACT": "GE MEDICAL SYSTEMS",
           "ISPY2": "Philips Medical Systems", "TCGA": "GE MEDICAL SYSTEMS"}
CLASS_CODES = '{"0": "background", "1": "lesion"}'


@dataclass(frozen=True)
class Signals:
    """Planted effects in standard deviations of the noise."""

    receptor: float = 0.0                       # HR-positive vs HR-negative, every collection
    stratum: float = 0.0                        # pCR vs no pCR, only inside stratum_key
    site: float = 0.0                           # shift per step of SITE; pCR prevalence rises with SITE as well
    stratum_key: tuple[int, int] = (0, 0)       # (HR, HER2) = HR-/HER2-


SIGNALS = {"all": Signals(2.0, 2.0, 2.0), "receptor": Signals(receptor=2.0), "stratum": Signals(stratum=2.5),
           "site": Signals(site=4.0), "none": Signals()}


def cohort_row(pid, collection, *, age=50, er="", pr="", her2="", hr="", pcr="", phases=3, study=None) -> dict[str, Any]:
    """One row of an external ``cohort.csv`` (docs/datasets/external-contract.md section 3)."""
    return {"patient_id": pid, "study_id": study or f"st-{pid}", "collection": collection,
            "series_uids": "|".join(f"{pid}-ph{k}" for k in range(phases)), "phase_count": phases,
            "manufacturer": "GE MEDICAL SYSTEMS", "field_strength": 1.5, "age": age, "er": er, "pr": pr,
            "her2": her2, "hr_pos": hr, "pcr": pcr}


def write_cohort(root: Path, name: str, rows: list[dict]) -> str:
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=EXT_COLUMNS).to_csv(folder / "cohort.csv", index=False)
    return str(folder / "cohort.csv")


def _affine(matrix: np.ndarray, centre: np.ndarray) -> np.ndarray:
    affine = np.eye(4)
    affine[:3, :3] = matrix
    affine[:3, 3] = centre - matrix @ ((np.array(SHAPE) - 1) / 2)
    return affine


def _save(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _csv(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


# =========================================================================== prepared inputs
def _external_rows(n: int, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    mama, tcga = [], []
    for collection, first in (("ISPY1", 1001), ("NACT", 1), ("ISPY2", 100001)):
        for i in range(n // 2 if collection == "NACT" else n):
            hr, her2 = i % 2, int(rng.random() < 0.4)
            name = f"NACT_{first + i:02d}" if collection == "NACT" else f"{collection}_{first + i}"
            pcr = "" if i == n - 1 else int(i % 4 in (0, 3))   # the last patient has no pCR label
            mama.append(cohort_row(name, collection, er=hr, pr=hr, her2=her2, hr=hr, pcr=pcr, age=35 + i,
                                   phases=6 if collection == "ISPY2" else 3))
    for i in range(n // 2):
        tcga.append(cohort_row(f"TCGA-A1-A{i:03d}", "TCGA-BRCA", er=i % 2, pr=0, her2=0, hr=i % 2, age=50 + i))
    return mama, tcga


def _randomise(rows: list[dict], seed: int) -> None:
    """Labels and age drawn independently of each other; the pCR prevalence differs between the collections."""
    rng = np.random.default_rng([seed, 41])
    for row in rows:
        hr, her2 = int(rng.random() < 0.5), int(rng.random() < 0.4)
        row.update(er=hr, pr=hr, hr_pos=hr, her2=her2, age=int(rng.integers(30, 75)))
        if row["collection"] in PREVALENCE:
            row["pcr"] = int(rng.random() < PREVALENCE[row["collection"]])


def write_world(root: Path, n_duke: int = 24, n_external: int = 12, seed: int = 0, images: bool = True,
                signals: Signals | None = None) -> dict[str, Any]:
    """Prepared inputs of the pooled models under ``root``; returns the paths and the label tables.

    ``signals=None``: a strong receptor signal and fixed label patterns (the small smoke-test cohort). Otherwise the
    labels of the external collections are random and the given effects are planted in the feature tables."""
    from mribreast.config import schema
    from mribreast.data.pooled import PooledCohortSource

    root = Path(root)
    rng = np.random.default_rng(seed)
    duke = write_duke_tables(root / "duke", n_patients=n_duke, seed=seed)
    mama, tcga = _external_rows(n_external, rng)
    if signals is not None:
        _randomise(mama + tcga, seed)
    world: dict[str, Any] = {"root": root, "duke": duke, "mama_mia_cohort_file": write_cohort(root, "mama_mia", mama),
                             "tcga_cohort_file": write_cohort(root, "tcga_breast", tcga)}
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
    hr, her2, pcr = (f.set_index(STUDY_ID)["label"] for f in frames)
    world["studies"], world["hr"], world["her2"], world["pcr"] = studies, hr, her2, pcr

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
                      "path": str(mask_path), "class_codes": CLASS_CODES,
                      "source": "predicted" if predicted else "manual",
                      "mask_origin": "predicted_mri_core" if predicted else
                      ("tcga_lesion" if collection == "TCGA" else "expert_mama_mia"),
                      "qc_flag": str(int(i % 6 == 1)) if predicted else ""})
        positive = int(hr.get(study, 0))
        if signals is None:
            effect = [2.0 * positive, 0, 0, 0]
        else:
            inside = (hr.get(study), her2.get(study)) == signals.stratum_key
            effect = [signals.receptor * positive, signals.site * SITE[collection],
                      signals.stratum * float(inside and pcr.get(study) == 1), 0]
        values = rng.normal(size=4) + np.array(effect)
        ids = {PATIENT_ID: row[PATIENT_ID], STUDY_ID: study, COLLECTION: collection}
        if i != 3:      # one study without frozen features
            mricore.append({**ids, **{f"mricore_early_{k:03d}": v for k, v in enumerate(values)}})
        radiomics.append({**ids, "radiomics_shape_MeshVolume": values[0], "radiomics_early_glcm_Contrast": values[1],
                          "radiomics_late_firstorder_Mean": values[2] if i % 5 or signals is not None else np.nan})
        if not images:
            continue
        kind = "sagittal" if sagittal else "axial"
        affine = _affine(SAGITTAL if sagittal else AXIAL, LESION_RAS[kind])
        grid = np.stack(np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij"), -1) @ affine[:3, :3].T + affine[:3, 3]
        lesion = np.linalg.norm(grid - LESION_RAS[kind] - np.array([4.0, 0, 0]), axis=-1) < 7.0
        _save(mask_path, lesion.astype(np.uint8), affine)
        pre = rng.normal(100, 4, size=SHAPE).astype(np.float32) * (3.0 if collection == "DUKE" else 1.0)
        for uid in dict.fromkeys([*series, *index_series]):
            order = [*uids].index(uid)
            gain = 1.0 + lesion * (1.2 if positive else 0.3) * min(order, 2)
            _save(image_root / f"{uid}.nii.gz", pre if order == 0 else (pre * gain).astype(np.float32), affine)
    world["phase_records_file"] = _csv(root / "phase_records.csv", records)
    world["mask_manifest_file"] = _csv(root / "mask_manifest.csv", masks)
    world["pooled_mricore_file"] = _csv(root / "mricore.csv", mricore)
    world["pooled_radiomics_file"] = _csv(root / "radiomics.csv", radiomics)
    return world


# =========================================================================== raw releases
TIMES = {"DUKE": (0, 130, 260, 390, 520), "ISPY1": (0, 150, 480), "NACT": (0, 140), "ISPY2": (0, 80, 160, 240, 400, 560),
         "TCGA": (0, 90, 470)}
RELEASE_AXIAL = np.array([[-2.0, 0, 0, 40], [0, -2.0, 0, 30], [0, 0, 3.0, -20], [0, 0, 0, 1]])
RELEASE_SAGITTAL = np.array([[-3.0, 0, 0, 60], [0, -2.0, 0, 30], [0, 0, 2.0, -20], [0, 0, 0, 1]])


def _phases(collection: str, shape: Sequence[int], lesion: np.ndarray, patient: Mapping[str, Any], signals: Signals,
            rng: np.random.Generator) -> list[np.ndarray]:
    """Tiny DCE series: receptors change the uptake, pCR (one stratum only) the washout, the site the brightness."""
    base = rng.normal(100, 4, size=shape) * (1.0 + 0.1 * signals.site * SITE[collection])
    inside = (patient["hr"], patient["her2"]) == signals.stratum_key and patient["pcr"] == 1
    uptake = 1.0 + 0.25 * signals.receptor * (patient["hr"] == 1) + 0.03 * rng.normal()
    out = []
    for time in TIMES[collection]:
        washout = 0.25 * signals.stratum * inside * (time >= 450)
        out.append((base * (1.0 + lesion * (time > 0) * (uptake - washout))).astype(np.float32))
    return out


def _publish(path: Path, data: np.ndarray, affine: np.ndarray, axcodes: str) -> None:
    """Save an LPS array with other axis codes (MAMA-MIA: axial LAS, sagittal PSR), as the releases do."""
    move = nib.orientations.ornt_transform(nib.io_orientation(affine), nib.orientations.axcodes2ornt(axcodes))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine).as_reoriented(move), str(path))


def _blob(shape: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    half = [max(2, n // 6) for n in shape]
    centre = [int(rng.integers(h + 1, n - h - 1)) for n, h in zip(shape, half)]
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / h) ** 2 for g, c, h in zip(grid, centre, half)) <= 1.0


def _duke_release(duke: Mapping[str, Any], image_root: Path, masks_root: Path, signals: Signals,
                  rng: np.random.Generator) -> list[dict]:
    """Converted Duke NIfTI + sidecars, the MAMA-MIA expert masks of the patients with neoadjuvant therapy, and their
    rows of the MAMA-MIA table."""
    boxes = _boxes_map(duke["boxes"], SHAPE)
    info = duke["patients"].set_index(PATIENT_ID)
    order = {d: k for k, d in enumerate(DCE_DESCRIPTIONS)}
    table: dict[str, dict] = {}
    for (pid, _), group in duke["series"].groupby(["Patient ID", "Study Instance UID"], sort=True):
        er, pr, her2, code = (info.loc[pid, c] for c in ("er", "pr", "her2", "pcr_code"))
        patient = {"hr": int(er == 1 or pr == 1), "her2": int(her2 == 1), "pcr": int(code in (1, 3, 4))}
        lesion = np.zeros(SHAPE, dtype=bool)
        lesion[tuple(slice(a, b) for a, b in zip(*boxes[pid]))] = True
        volumes = _phases("DUKE", SHAPE, lesion, patient, signals, rng)
        for row in group.to_dict("records"):
            phase = order.get(row["Series Description"])
            if phase is None:                                       # not a DCE series
                continue
            uid = row["Series Instance UID"]
            _save(image_root / f"{uid}.nii.gz", volumes[phase], RELEASE_AXIAL)
            write_slice_order_sidecar(image_root, uid, SHAPE[2], synthetic_descending(pid))
            sidecar = image_root / "_conversion" / f"{uid}.json"
            content = {**json.loads(sidecar.read_text(encoding="utf-8")), "acquisition_time_s": 36000.0 + TIMES["DUKE"][phase]}
            sidecar.write_text(json.dumps(content), encoding="utf-8")
        case = f"DUKE_{pid[-3:]}"
        if np.isnan(code) or case in table:
            continue
        _publish(masks_root / f"{case}.nii.gz", lesion.astype(np.uint8), RELEASE_AXIAL, "LAS")
        pre = group.loc[group["Series Description"] == DCE_DESCRIPTIONS[0], "Series Instance UID"].tolist()
        table[case] = {"patient_id": case, "dataset": "DUKE", "pcr": {1: 1, 2: 0, 3: 0, 4: 0}.get(int(code)),
                       "hr": patient["hr"], "er": er, "pr": pr, "her2": patient["her2"], "age": 50, "view": "axial",
                       "manufacturer": VENDORS["DUKE"], "field_strength": 1.5, "acquisition_times": str(list(TIMES["DUKE"])),
                       "tcia_series_uid": pre[0] if pre else ""}
    return list(table.values())


def _mama_release(root: Path, n: int, signals: Signals, rng: np.random.Generator) -> list[dict]:
    table = []
    for collection, first in (("ISPY1", 1001), ("NACT", 1), ("ISPY2", 100001)):
        axial = collection == "ISPY2"
        shape = SHAPE if axial else (SHAPE[2], SHAPE[1], SHAPE[0])          # sagittal: left, posterior, superior
        affine, codes = (RELEASE_AXIAL, "LAS") if axial else (RELEASE_SAGITTAL, "PSR")
        for i in range(n // 2 if collection == "NACT" else n):
            case = f"NACT_{first + i:02d}" if collection == "NACT" else f"{collection}_{first + i}"
            pcr = int(rng.random() < PREVALENCE[collection])
            patient = {"hr": i % 2, "her2": int(i % 4 >= 2), "pcr": i if i < 2 else pcr}   # both classes everywhere
            lesion = _blob(shape, rng)
            for k, volume in enumerate(_phases(collection, shape, lesion, patient, signals, rng)):
                _publish(root / "images" / case / f"{case}_{k:04d}.nii.gz", volume, affine, codes)
            _publish(root / "segmentations" / "expert" / f"{case}.nii.gz", lesion.astype(np.uint8), affine, codes)
            known = None if axial else patient["hr"]                        # I-SPY2 publishes HR only
            table.append({"patient_id": case, "dataset": collection, **patient, "er": known, "pr": known,
                          "age": int(rng.integers(30, 75)), "view": "axial" if axial else "sagittal",
                          "manufacturer": VENDORS[collection], "field_strength": 3.0 if i % 3 == 0 else 1.5,
                          # one study without times: the index rule is its primary rule
                          "acquisition_times": None if case == "ISPY1_1003" else str(list(TIMES[collection])),
                          "tcia_series_uid": f"2.25.9{first + i}"})
    return table


def _tcga_release(root: Path, n: int, signals: Signals, rng: np.random.Generator) -> str:
    """What ``tcga-breast-convert``/``-tables`` leave behind, plus lesion masks (no importer writes those yet)."""
    studies, labels, masks = [], [], []
    for i in range(n):
        pid, study, hr = f"TCGA-A1-A{100 + i}", f"2.25.77{i:03d}", i % 2
        series = [f"{study}.1.p{k}" for k in range(3)]
        lesion = _blob(SHAPE, rng)
        for uid, volume in zip(series, _phases("TCGA", SHAPE, lesion, {"hr": hr, "her2": 0, "pcr": 0}, signals, rng)):
            _save(root / "nifti" / f"{uid}.nii.gz", volume, RELEASE_AXIAL)
        _save(root / "lesion_masks" / f"{study}.nii.gz", lesion.astype(np.uint8), RELEASE_AXIAL)
        studies.append({"patient_id": pid, "study_id": study, "series_uids": "|".join(series), "n_phases": 3,
                        "phase_times_s": "|".join(str(t) for t in TIMES["TCGA"]), "plane": "axial", "study_status": "ok",
                        "manufacturer": VENDORS["TCGA"]})
        labels.append({"patient_id": pid, "er_pos": hr, "pr_pos": hr, "hr_pos": hr, "her2_pos": int(i % 4 >= 2),
                       "age_at_diagnosis": 45 + i})
        masks.append({PATIENT_ID: pid, STUDY_ID: study, "series_id": series[0], "slice_id": "",
                      "path": f"lesion_masks/{study}.nii.gz", "class_codes": CLASS_CODES, "source": "manual",
                      "model_id": "synthetic", "training_provenance": "frozen_external", "known_overlap": "none"})
    listed = [{"patient_id": s["patient_id"], "study_id": s["study_id"], "series_uid": uid}
              for s in studies for uid in s["series_uids"].split("|")]
    _csv(root / "tcga_dce_manifest.csv", listed)
    _csv(root / "nifti" / "_phases" / "tcga_phases.csv", [{**r, "status": "converted"} for r in listed])
    _csv(root / "tables" / "tcga_study_table.csv", studies)
    _csv(root / "tables" / "tcga_labels.csv", labels)
    return _csv(root / "lesion_mask_manifest.csv", masks)


def write_release(root: str | Path, n_duke: int = 16, n_external: int = 8, seed: int = 0,
                  signals: Signals = SIGNALS["all"]) -> dict[str, Any]:
    """Raw-release copy under ``root`` (see the module docstring); returns its paths."""
    root = Path(root).resolve()
    rng = np.random.default_rng([seed, 97])
    mama, tcga = root / "mama_mia", root / "external" / "tcga_breast"
    duke = write_duke_tables(root / "duke" / "meta", n_patients=n_duke, seed=seed, shape=SHAPE)
    table = _duke_release(duke, root / "duke" / "nifti", mama / "raw" / "segmentations" / "expert", signals, rng)
    table += _mama_release(mama / "raw", n_external, signals, rng)
    mama_table = mama / "raw" / "clinical_and_imaging_info.xlsx"
    with pd.ExcelWriter(mama_table, engine="openpyxl") as writer:
        pd.DataFrame(table).to_excel(writer, sheet_name="dataset_info", index=False)
    return {"root": root, "duke": duke, "duke_image_root": root / "duke" / "nifti", "mama_root": mama,
            "mama_table": mama_table, "external_root": root / "external", "tcga_root": tcga,
            "tcga_mask_manifest": _tcga_release(tcga, n_external, signals, rng), "pooled_root": root / "pooled"}


# =========================================================================== preparation with stand-ins
class BoxSegmenter:
    """Stand-in of the fine-tuned MRI-CORE segmenter: bright pixels inside the prompt box."""

    model_id, model_version = "synthetic-box", "v1"
    training = {"fold": "final", "train_collections": ["DUKE", "ISPY1", "ISPY2", "NACT"],
                "known_overlap": "synthetic stand-in trained on DUKE, ISPY1, ISPY2, NACT"}

    def describe(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "model_version": self.model_version, "training": self.training}

    def segment(self, windows, boxes):
        from mribreast.prepare.segmentation.mri_core import SliceResult

        out = []
        for window, (x0, y0, x1, y1) in zip(windows, boxes):
            inside = np.zeros(window.shape, dtype=bool)
            inside[int(np.floor(y0)):int(np.ceil(y1)), int(np.floor(x0)):int(np.ceil(x1))] = True
            out.append(SliceResult(np.where(inside, (window - 0.5) * 20.0, -20.0).astype(np.float32), 0.9))
        return out


def toy_encoder(seed: int = 0):
    """Stand-in of the MRI-CORE ViT: a fixed random map of each token's mean and spread to 768 channels."""
    import torch

    weights = torch.randn(2, 768, generator=torch.Generator().manual_seed(seed))

    class Encoder(torch.nn.Module):
        pos_embed, blocks = None, ()

        def patch_embed(self, x):
            pool = torch.nn.functional.avg_pool2d
            mean = pool(x[:, :1], 16)
            spread = (pool(x[:, :1] ** 2, 16) - mean ** 2).clamp_min(0).sqrt()
            return torch.cat([mean, spread], 1).permute(0, 2, 3, 1) @ weights.to(x.device)

    return Encoder()


class ToyExtractor:
    """Stand-in of the PyRadiomics extractor (same result keys, four features)."""

    version = "synthetic-1"

    def extract(self, image, mask, spacing, shape) -> dict[str, Any]:
        roi = np.asarray(image, dtype=float)[mask]
        out = {"original_shape_VoxelVolume": float(mask.sum() * np.prod(spacing))} if shape else {}
        return {**out, "original_firstorder_Mean": float(roi.mean()), "original_firstorder_Entropy": float(np.log1p(roi.std())),
                "original_glcm_Contrast": float(np.abs(np.diff(roi)).mean()) if roi.size > 1 else 0.0}


@contextlib.contextmanager
def stand_ins() -> Iterator[None]:
    """Replace the segmenter, encoder and extractor factories of the preparation commands for the duration."""
    from unittest import mock

    from mribreast.prepare import mricore_embed, radiomics
    from mribreast.prepare.segmentation import predict

    with mock.patch.object(predict, "make_predict_segmenter", lambda args: BoxSegmenter()), \
            mock.patch.object(mricore_embed, "load_encoder", lambda *a, **k: (toy_encoder(), None, {"synthetic": True})), \
            mock.patch.object(radiomics, "make_extractor", lambda params: ToyExtractor()):
        yield


def preparation_commands(release: Mapping[str, Any]) -> list[list[str]]:
    """The preparation commands in the order of ``pipeline.sh`` (stages pooled_data, pooled_seg, pooled_features)."""
    mama, tcga, out = Path(release["mama_root"]), Path(release["tcga_root"]), Path(release["pooled_root"])
    duke, table = release["duke"], str(release["mama_table"])
    converted, seg, records = mama / "converted", out / "segmentation", str(out / "phase_records.csv")
    raw_masks, mama_masks = str(mama / "raw" / "segmentations" / "expert"), str(converted / "mask_manifest.csv")
    expert, unified = str(seg / "items" / "duke_expert" / "mask_manifest.csv"), str(seg / "unified" / "mask_manifest.csv")
    checkpoint = str(out / "stand_in.pth")
    return [
        ["mama-mia-convert", "--table", table, "--images_root", str(mama / "raw" / "images"), "--masks_root", raw_masks,
         "--out_root", str(converted)],
        ["external-cohort", "--dataset", "tcga_breast", "--external_root", str(release["external_root"])],
        ["pooled-phases", "--out_dir", str(out), "--mama_study_table", str(converted / "study_table.csv"),
         "--mama_table", table, "--mama_image_root", str(converted / "nifti"), "--mama_mask_manifest", mama_masks,
         "--mama_cohort", str(converted / "cohort.csv"), "--tcga_cohort", str(tcga / "cohort.csv"),
         "--tcga_study_table", str(tcga / "tables" / "tcga_study_table.csv"), "--tcga_image_root", str(tcga / "nifti"),
         "--duke_metadata_file", str(duke["metadata_file"]), "--duke_image_root", str(release["duke_image_root"])],
        ["pooled-seg-items", "--phase_records", records, "--mama_mask_manifest", mama_masks, "--duke_masks_root", raw_masks,
         "--annotation_boxes_file", str(duke["annotation_boxes_file"]), "--mama_table", table, "--out_dir", str(seg / "items")],
        ["pooled-seg-predict", "--phase_records", records, "--checkpoint", checkpoint, "--annotation_boxes_file",
         str(duke["annotation_boxes_file"]), "--exclude_mask_manifest", expert, "--out_dir", str(seg / "predict"),
         "--mri_foundation_repo", str(out), "--no_qc_previews"],
        ["pooled-seg-unify", "--out_dir", str(seg / "unified"), "--phase_records", records, "--mama_mask_manifest", mama_masks,
         "--duke_expert_manifest", expert, "--predicted_manifest", str(seg / "predict" / "mask_manifest.csv"),
         "--qc_flags", str(seg / "predict" / "qc_flags.csv"), "--tcga_mask_manifest", str(release["tcga_mask_manifest"]),
         "--completeness_dir", str(seg / "completeness")],
        ["mricore-embed", "--roi", "mask", "--phase_records", records, "--mask_manifest", unified, "--mricore_repo", str(out),
         "--checkpoint", checkpoint, "--output", str(out / "features" / "mricore" / "mricore_pooled.csv"),
         "--image_size", "224", "--device", "cpu"],
        ["radiomics", "--phase_records", records, "--mask_manifest", unified, "--output",
         str(out / "features" / "radiomics" / "radiomics_pooled.csv")],
    ]


def prepare_release(release: Mapping[str, Any]) -> dict[str, str]:
    """Run :func:`preparation_commands` in this process; returns the path fields of a pooled configuration."""
    from mribreast.prepare.cli import main

    out = Path(release["pooled_root"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "stand_in.pth").write_bytes(b"synthetic stand-in, no weights")
    with stand_ins():
        for command in preparation_commands(release):
            if main(command) != 0:
                raise RuntimeError(f"synthetic preparation failed: {command[0]}")
    duke = release["duke"]
    return {"clinical_features_file": str(duke["clinical_features_file"]), "metadata_file": str(duke["metadata_file"]),
            "image_root": str(release["duke_image_root"]), "annotation_boxes_file": str(duke["annotation_boxes_file"]),
            "mama_mia_cohort_file": str(Path(release["mama_root"]) / "converted" / "cohort.csv"),
            "tcga_cohort_file": str(Path(release["tcga_root"]) / "cohort.csv"),
            "phase_records_file": str(out / "phase_records.csv"),
            "mask_manifest_file": str(out / "segmentation" / "unified" / "mask_manifest.csv"),
            "pooled_mricore_file": str(out / "features" / "mricore" / "mricore_pooled.csv"),
            "pooled_radiomics_file": str(out / "features" / "radiomics" / "radiomics_pooled.csv")}


__all__ = ["BoxSegmenter", "SIGNALS", "Signals", "ToyExtractor", "cohort_row", "prepare_release", "preparation_commands",
           "stand_ins", "toy_encoder", "write_cohort", "write_release", "write_world"]
