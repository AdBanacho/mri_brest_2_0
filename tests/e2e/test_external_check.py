"""External check through the real CLI and the real image branch on tiny synthetic data.

train (Duke, image branch) -> validate (Duke) -> validate --external_cohort_file (synthetic external cohort with a
short study, an axis-swapped study and a Duke patient) -> summarize -> paper. Tiny volumes and one epoch keep it to
seconds on a CPU; the mask variant (``mask_provider=local_files`` with the cohort's masks_manifest.csv) is slow.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mribreast.artifacts import read_json
from mribreast.cli import main
from mribreast.synthetic.dataset import make_synthetic_dataset
from mribreast.synthetic.external import write_external_cohort

COMMON = ["--branches", "image", "--mri_model", "fcn", "--num_folds", "2", "--threshold_calibration_folds", "2",
          "--epoch", "1", "--batch_size", "4", "--num_workers", "0", "--target_size", "16", "16", "8",
          "--phase_count", "3", "--use_annotation_boxes", "false"]


def _paths(root: Path, info) -> list[str]:
    args = []
    for key in ("clinical_features_file", "metadata_file", "image_root", "mask_manifest_file"):
        args += [f"--{key}", str(info[key])]
    for key in ("prepared_root", "logs_root", "checkpoint_root", "validation_root", "summary_root"):
        args += [f"--{key}", str(root / key)]
    return args


def _run(tmp_path: Path, extra: list[str], masks: bool, mask_source: str = "manual") -> tuple[Path, Path]:
    info = make_synthetic_dataset(tmp_path / "data", n_patients=20, seed=5, shape=(10, 10, 6), size_2d=(8, 8),
                                  images_per_study=1)
    argv = _paths(tmp_path, info) + COMMON + extra
    assert main(["train", *argv]) == 0
    train_dir = next((tmp_path / "checkpoint_root").glob("tr-*"))
    duke_patient = pd.read_csv(train_dir / "cohort.csv", dtype=str)["patient_id"].iloc[0]
    ext = write_external_cohort(tmp_path / "external", dataset="tcga_breast", n_patients=10, phases=4,
                                shape=(10, 10, 6), short_phase_patients=(1,), reoriented_patients=(2,),
                                duke_patient_ids=[duke_patient], masks=masks, mask_source=mask_source)
    # the Duke evaluation must exist first (its thresholds are applied); then the external check
    assert main(["validate", *argv, "--validate_num_workers", "0"]) == 0
    assert main(["validate", *argv, "--validate_num_workers", "0",
                 "--external_cohort_file", str(ext["cohort_file"])]) == 0
    out = next(train_dir.parent.parent.joinpath("validation_root", train_dir.name).glob("ext-tcga_breast-*"))
    return train_dir, out


def _check(tmp_path: Path, out: Path) -> None:
    manifest = read_json(out / "evaluation_manifest.json")
    assert manifest["evaluation_kind"] == "external" and manifest["branches_evaluated"] == ["image"]
    assert manifest["excluded_by_reason"] == {"insufficient_phases": 1, "orientation_mismatch": 1,
                                              "overlaps_duke_training": 1}
    assert manifest["evaluated_studies"] == 7
    geometry = pd.read_csv(out / "external_geometry_audit.csv")
    assert set(geometry["reason"]) <= {"ok", "orientation_mismatch"}
    pred = pd.read_csv(out / "external_predictions.csv")
    assert set(pred["model"]) == {"fold_1", "fold_2", "ensemble"} and len(pred) == 3 * 7
    assert pred[["prob_0", "prob_1"]].notna().all().all()
    assert (out / "COMPLETE").is_file()
    # summarize: the external check is reported apart, never ranked
    assert main(["summarize", "--validation_root", str(tmp_path / "validation_root"),
                 "--summary_root", str(tmp_path / "summary_root"), "--expected_folds", "2"]) == 0
    ranked = pd.read_csv(tmp_path / "summary_root" / "ranked_configurations.csv")
    assert len(ranked) == 1 and not ranked["run_id"].str.contains("ext-").any()
    assert (tmp_path / "summary_root" / "external_evaluations.csv").is_file()
    ev = next(out.parent.glob("ev-*"))
    assert main(["paper", "--validation_root", str(tmp_path / "validation_root"), "--out", str(tmp_path / "paper"),
                 "--reference", f"{out.parent.name}/{ev.name}", "--n_boot", "100", "--formats", "png"]) == 0
    assert (tmp_path / "paper" / "tables" / "tableS_external_check.csv").is_file()


def test_external_check_end_to_end(tmp_path):
    _, out = _run(tmp_path, [], masks=False)
    _check(tmp_path, out)
    # a mask-based model cannot be applied when the external cohort has no masks: clean configuration error
    assert main(["validate", *_paths(tmp_path, {k: str(tmp_path / "data" / v) for k, v in {
        "clinical_features_file": "Clinical_and_Other_Features.xlsx", "metadata_file": "nbia_metadata.xlsx",
        "image_root": "nifti", "mask_manifest_file": "masks/manifest.csv"}.items()}), *COMMON,
        "--profile", "general", "--mask_provider", "local_files", "--mask_mode", "roi_crop",
        "--external_cohort_file", str(tmp_path / "external" / "tcga_breast" / "cohort.csv")]) == 2


@pytest.mark.slow
def test_external_check_with_cohort_masks(tmp_path):
    _, out = _run(tmp_path, ["--profile", "general", "--phase_order", "explicit", "--mask_provider", "local_files",
                             "--mask_mode", "roi_crop", "--mask_kind", "predicted", "--mask_missing_policy", "full_image"],
                    masks=True, mask_source="predicted")   # external masks must be of the kind the model used
    manifest = read_json(out / "evaluation_manifest.json")
    assert "masks_manifest" in manifest["external_fingerprints"]
    _check(tmp_path, out)
