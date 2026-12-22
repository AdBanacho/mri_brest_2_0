"""Synthetic external cohort in the external-contract layout (docs/datasets/external-contract.md). No real data.

``<out>/<dataset>/cohort.csv`` + ``nifti/<uid>.nii.gz`` (+ ``masks/`` and ``masks_manifest.csv``). The lesion
enhancement follows a latent risk that also drives ``rs_research`` (and, inversely, ``hr_pos``), so a Duke-trained
synthetic model gives a positive association, as the external check expects to measure. Options create the
situations the external check must handle: studies with too few phases, studies with other NIfTI axis codes
(e.g. a sagittal-like permutation), a patient that also exists in the Duke training cohort.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
import pandas as pd

from mribreast.contracts import LABEL, PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.synthetic import imaging as synth_imaging

SUBTYPES = ("luminal_a", "luminal_b", "her2_enriched", "triple_negative")


def _reorient(path: Path) -> None:
    """Swap array axes 0 and 2 (header and data): other ``aff2axcodes`` than the Duke-like volumes."""
    image = nib.load(str(path))
    data = np.swapaxes(np.asanyarray(image.dataobj), 0, 2)
    affine = np.asarray(image.affine)[:, [2, 1, 0, 3]]
    nib.save(nib.Nifti1Image(np.ascontiguousarray(data), affine), str(path))


def write_external_cohort(out: str | os.PathLike, *, dataset: str = "synthetic_ext", collection: str = "SYNTH",
                          n_patients: int = 12, seed: int = 0, shape: Sequence[int] = (16, 16, 8), phases: int = 4,
                          short_phase_patients: Sequence[int] = (), reoriented_patients: Sequence[int] = (),
                          duke_patient_ids: Sequence[str] = (), masks: bool = False, mask_source: str = "manual",
                          columns: Sequence[str] | None = None) -> dict[str, Any]:
    """Write one synthetic external dataset; returns ``{root, cohort_file, image_root, masks_manifest, studies}``.

    ``short_phase_patients`` get 2 phases (``insufficient_phases`` for phase_count > 2), ``reoriented_patients``
    get axis-swapped volumes, and ``duke_patient_ids`` are reused as patient ids of the last patients (overlap
    with a Duke training). ``mask_source`` (manual|predicted) must match the Duke model's ``mask_kind``.
    ``columns`` restricts the optional columns written (default: all surrogates).
    """
    root = Path(out) / dataset
    image_root = root / "nifti"
    image_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, 4711])
    rows, studies = [], []
    reused = list(duke_patient_ids)
    for p in range(n_patients):
        patient = f"{collection}-{p:03d}"
        if reused and p >= n_patients - len(reused):
            patient = reused[p - (n_patients - len(reused))]
        study = f"2.25.{seed}.{p}.1"
        n = 2 if p in set(short_phase_patients) else phases
        uids = tuple(f"{study}.{k + 1}" for k in range(n))
        risk = int(p % 2)                    # latent class: drives enhancement and the surrogates
        rs = float(np.clip(rng.normal(14 + 16 * risk, 5), 0, 60))
        studies.append({PATIENT_ID: patient, STUDY_ID: study, LABEL: risk, SERIES_UIDS: uids})
        rows.append({PATIENT_ID: patient, STUDY_ID: study, "collection": collection, "series_uids": "|".join(uids),
                     "phase_count": n, "timepoint": "T0", "manufacturer": ("GE", "SIEMENS")[p % 3 == 0],
                     "field_strength": (1.5, 3.0)[p % 4 == 0], "age": int(40 + (p * 7) % 35),
                     "er": 1 - risk if p % 5 else "", "pr": 1 - risk, "her2": int(p % 6 == 0),
                     "hr_pos": 1 - risk, "subtype": SUBTYPES[(p + risk) % 4], "grade": 1 + (p + risk) % 3,
                     "pcr": "", "rs_research": round(rs, 1), "mask_available": int(masks)})
    frame = pd.DataFrame(studies)
    synth_imaging.write_nifti_series(image_root, frame, shape=tuple(shape), seed=seed)
    for p in reoriented_patients:
        for uid in frame.loc[p, SERIES_UIDS]:
            _reorient(image_root / f"{uid}.nii.gz")
    cohort = pd.DataFrame(rows)
    if columns is not None:
        keep = ["patient_id", "study_id", "collection", "series_uids", "phase_count", *columns]
        cohort = cohort[[c for c in cohort.columns if c in keep]]
    cohort_file = root / "cohort.csv"
    cohort.to_csv(cohort_file, index=False)
    masks_manifest = root / "masks_manifest.csv"
    if masks:
        manifest = synth_imaging.write_masks(root / "masks", frame, seed=seed, n_missing=0, n_empty=0,
                                             image_root=image_root, source=mask_source, provenance="frozen_external")
        table = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        table["path"] = "masks/" + table["path"]
        table.to_csv(masks_manifest, index=False)
        manifest.unlink()
    return {"root": root, "cohort_file": cohort_file, "image_root": image_root,
            "masks_manifest": masks_manifest if masks else None, "studies": frame}


__all__ = ["write_external_cohort"]
