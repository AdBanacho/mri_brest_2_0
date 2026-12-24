"""Synthetic inputs and checks of pack_test.slurm (no patient data): Duke-size DICOM series and pooled radiomics studies."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHAPE, SERIES, STUDIES = (512, 512, 170), 128, 40


def volume(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (64, 64, 34)).astype(np.float32).repeat(8, 0).repeat(8, 1).repeat(5, 2)
    return np.clip(300 + 120 * base + rng.normal(0, 25, SHAPE).astype(np.float32), 0, 4000).astype(np.uint16)


def dicom(job: tuple[str, int]) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    from mribreast.prepare.nbia import COMPLETE_MARKER

    root, seed = job
    uid, study, data = generate_uid(), generate_uid(), volume(seed)
    folder = Path(root) / uid
    folder.mkdir(parents=True)
    for k in range(SHAPE[2]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = MRImageStorage, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.PatientID, ds.Modality = uid, study, "synthetic", "MR"
        ds.Rows, ds.Columns, ds.PixelSpacing, ds.SliceThickness = SHAPE[1], SHAPE[0], [0.7, 0.7], 1.0
        ds.ImageOrientationPatient, ds.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [-180, -180, float(k)]
        ds.InstanceNumber, ds.SamplesPerPixel, ds.PhotometricInterpretation = k + 1, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.PixelData = data[:, :, k].T.tobytes()
        ds.save_as(folder / f"{k:04d}.dcm", enforce_file_format=True)
    (folder / COMPLETE_MARKER).write_text(json.dumps({"series_uid": uid, "files": SHAPE[2]}))


def study(job: tuple[str, int]) -> tuple[dict, dict]:
    import nibabel as nib

    from mribreast.prepare.phases import phase_record

    root, n = Path(job[0]), job[1]
    patient, affine = f"Breast_MRI_{n + 1:03d}", np.diag([-0.7, -0.7, 1.0, 1.0])
    x, y, z = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    diameter = (20, 40, 60, 80)[n % 4]
    lesion = ((x - 200) * 0.7) ** 2 + ((y - 200) * 0.7) ** 2 + (z - 85.0) ** 2 <= (diameter / 2) ** 2
    series = []
    for k, gain in enumerate((0, 250, 180)):
        data = volume(1000 * k + n)
        data[lesion] += np.uint16(gain)
        series.append(f"{patient}.{k}")
        nib.save(nib.Nifti1Image(data, affine), root / "nifti" / f"{series[-1]}.nii.gz")
    nib.save(nib.Nifti1Image(lesion.astype(np.uint8), affine), root / "masks" / f"{patient}.nii.gz")
    record = phase_record(patient_id=patient, study_id=f"study-{patient}", collection="DUKE", source="synthetic",
                          series=series, times=[0, 150, 500], time_source="synthetic", plane="axial",
                          image_root=str(root / "nifti"))
    return record, {"patient_id": patient, "study_id": f"study-{patient}", "series_id": series[0], "slice_id": "",
                    "path": f"masks/{patient}.nii.gz", "collection": "DUKE", "mask_origin": "expert_mama_mia"}


def main() -> int:
    import pandas as pd

    command, root = sys.argv[1], Path(sys.argv[2])
    if command == "make":
        for name in ("pooled/nifti", "pooled/masks", "external/duke/download"):
            (root / name).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(48) as pool:
            list(pool.map(dicom, [(str(root / "external/duke/download"), k) for k in range(SERIES)]))
            rows = list(pool.map(study, [(str(root / "pooled"), k) for k in range(STUDIES)]))
        (root / "external/duke/download_list.csv").write_text("series_uid\n")
        pd.DataFrame([r for r, _ in rows]).to_csv(root / "pooled/phase_records.csv", index=False)
        pd.DataFrame([m for _, m in rows]).to_csv(root / "pooled/mask_manifest.csv", index=False)
        return 0
    report = pd.read_csv(root / "external/duke/nifti/_conversion/conversion_report.csv")
    left = [p for p in (root / "external/duke/download").iterdir()]
    table = pd.read_csv(root / "pooled/features/radiomics/radiomics_pooled.csv")
    audit = pd.read_csv(root / "pooled/features/radiomics/radiomics_pooled_audit.csv")
    values = table.filter(like="radiomics_")
    print(f"conversion: {report['status'].value_counts().to_dict()}, DICOM folders left {len(left)}")
    print(f"radiomics: {len(table)} studies, {values.shape[1]} features, {int(values.isna().sum().sum())} empty values, "
          f"audit {audit['status'].value_counts().to_dict()}")
    ok = (len(report) == SERIES and set(report["status"]) == {"converted"} and not left and len(table) == STUDIES
          and values.shape[1] > 300 and set(audit["status"]) == {"ok"})
    print("PACK TEST PASSED" if ok else "PACK TEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
