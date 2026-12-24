"""TCIA ``.les`` masks (prepare/tcga_lesions.py): the check finds a planted convention on images, the conversion needs an
explicit choice that agrees with the check, and the manifest is what the mask provider and the unifier read."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("PIL")
from mribreast.imaging.masks.local import read_mask_manifest  # noqa: E402
from mribreast.prepare import tcga_lesions as les  # noqa: E402
from mribreast.prepare.cli import main  # noqa: E402

SHAPE = (48, 40, 16)
AFFINE = np.diag([0.8, 0.8, 2.0, 1.0])


def _les(volume: np.ndarray, base: int, order: str, direction: str) -> bytes:
    """The inverse of ``place``: our array (column, row, slice) -> file bytes under a convention."""
    v = volume[:, :, ::-1] if direction == "down" else volume
    v = v.transpose(1, 0, 2) if order == "yx" else v
    lo, hi = np.argwhere(v).min(0), np.argwhere(v).max(0)
    block = v[tuple(slice(a, b + 1) for a, b in zip(lo, hi))].astype(np.int8)
    return np.array([*(lo + base), *(hi + base)], "<u2").tobytes() + block.tobytes(order="F")


def _world(root, convention, n=12, blank=False, affine=AFFINE):
    _, order, direction = convention.split("-")
    rng, records, lesions = np.random.default_rng(3), [], {}
    (root / "nifti").mkdir(parents=True)
    for i in range(n):
        pid, lesion = f"TCGA-A1-A{100 + i}", np.zeros(SHAPE, bool)
        c = [rng.integers(8, s - 8) if s > 16 else rng.integers(3, 6) for s in SHAPE]
        grid = np.indices(SHAPE)
        lesion[((grid[0] - c[0]) / 5) ** 2 + ((grid[1] - c[1]) / 3) ** 2 + ((grid[2] - c[2]) / 2) ** 2 <= 1] = True
        pre = rng.normal(100, 5, SHAPE)
        early = pre + 10 + rng.normal(0, 5, SHAPE) + (0 if blank else 60) * lesion
        for k, v in enumerate((pre, early)):
            nib.save(nib.Nifti1Image(v.astype(np.float32), affine), root / "nifti" / f"s{i}.{k}.nii.gz")
        records.append({"patient_id": pid, "study_id": f"st{i}", "source": "tcga_breast", "image_root": str(root / "nifti"),
                        "pre_series": f"s{i}.0", "early_series": f"s{i}.1"})
        lesions[pid] = lesion
    pd.DataFrame(records).to_csv(root / "records.csv", index=False)
    with zipfile.ZipFile(root / "les.zip", "w") as z:
        for pid, lesion in lesions.items():
            z.writestr(f"x/{pid}-1.les", _les(lesion, int(convention[4]), order, direction))
        z.writestr("x/TCGA-A1-A100-2.les", _les(lesions["TCGA-A1-A100"], 1, "yx", "up"))
        z.writestr("x/TCGA-A1-A999-S2-1.les", _les(lesions["TCGA-A1-A100"], 1, "yx", "up"))
        z.writestr("x/TCGA-A1-A998-1.les", _les(lesions["TCGA-A1-A100"], 1, "yx", "up"))
    return lesions


def _args(root, command, *extra):
    return [command, "--lesions_zip", str(root / "les.zip"), "--phase_records", str(root / "records.csv"), *map(str, extra)]


@pytest.mark.parametrize("convention", ["base1-yx-up", "base0-yx-down", "base1-xy-up"])
def test_the_check_finds_the_planted_convention_and_the_conversion_restores_the_masks(tmp_path, convention):
    truth = _world(tmp_path, convention)
    assert main(_args(tmp_path, "tcga-les-check", "--out_dir", tmp_path / "check", "--overlays", 2)) == 0
    report = json.loads((tmp_path / "check" / "report.json").read_text(encoding="utf-8"))
    assert report["result"] == convention and report["cases"] == 12
    assert report["left_out"] == {"additional_lesion": 1, "other_dce_sequence": 1, "not_checked": 1}
    assert len(list((tmp_path / "check" / "overlays").glob("*.png"))) > 2 and not (tmp_path / "masks").exists()

    out = tmp_path / "masks"
    assert main(_args(tmp_path, "tcga-les-convert", "--out_dir", out, "--convention", convention, "--check_report",
                      tmp_path / "check" / "report.json")) == 0
    frame = read_mask_manifest(out / "mask_manifest.csv")
    assert len(frame) == 12 and frame["patient_id"].is_unique
    for row in frame.to_dict("records"):
        image = nib.load(row["path"])
        assert np.array_equal(np.asarray(image.dataobj) > 0, truth[row["patient_id"]]) and np.allclose(image.affine, AFFINE)
        assert row["series_id"].endswith(".0")
    audit = pd.read_csv(out / "conversion_audit.csv")
    assert audit["status"].value_counts().to_dict() == {"ok": 12, "additional_lesion": 1, "other_dce_sequence": 1, "not_converted": 1}


def test_a_choice_against_the_check_needs_a_reason(tmp_path):
    _world(tmp_path, "base1-yx-up")
    main(_args(tmp_path, "tcga-les-check", "--out_dir", tmp_path / "check", "--overlays", 0))
    call = _args(tmp_path, "tcga-les-convert", "--out_dir", tmp_path / "out", "--convention", "base0-yx-up", "--check_report",
                 tmp_path / "check" / "report.json")
    with pytest.raises((les.LesionError, SystemExit)):
        main(call)
    assert not (tmp_path / "out" / "mask_manifest.csv").exists()
    assert main([*call, "--accept_unsupported", "seen on ten overlays"]) == 0
    saved = json.loads((tmp_path / "out" / "conversion.json").read_text(encoding="utf-8"))
    assert saved["accepted_unsupported"] == "seen on ten overlays" and saved["check_result"] == "base1-yx-up"
    with pytest.raises(SystemExit):                                   # there is no default convention
        main(_args(tmp_path, "tcga-les-convert", "--out_dir", tmp_path / "o2", "--check_report", tmp_path / "check" / "report.json"))


def test_images_without_a_visible_lesion_or_few_cases_stay_unresolved(tmp_path):
    for name, n, blank in (("blank", 12, True), ("few", 5, False)):
        root = tmp_path / name
        _world(root, "base1-yx-up", n=n, blank=blank)
        main(_args(root, "tcga-les-check", "--out_dir", root / "check", "--overlays", 0))
        assert json.loads((root / "check" / "report.json").read_text(encoding="utf-8"))["result"] == "unresolved", name


def test_a_box_outside_the_image_is_an_error_not_a_clip():
    mask = np.ones((4, 4, 2), np.int8)
    with pytest.raises(les.LesionError, match="outside the image"):
        les.place((0, 0, 0, 3, 3, 1), mask, SHAPE, "base1-yx-up")
    with pytest.raises(les.LesionError, match="outside the image"):
        les.place((38, 1, 1, 41, 4, 2), mask, SHAPE, "base0-yx-up")


#: voxel -> RAS of images as the scanner stored them: RAS axial, sagittal (axes P, I, R) and coronal (axes L, I, P)
ORIGINALS = {"RAS": AFFINE,
             "PIR": np.array([[0, 0, 2.0, 0], [-0.8, 0, 0, 0], [0, -0.8, 0, 0], [0, 0, 0, 1]]),
             "LIP": np.array([[-0.8, 0, 0, 0], [0, 0, -2.0, 0], [0, -0.8, 0, 0], [0, 0, 0, 1]])}


@pytest.mark.parametrize("codes", ORIGINALS)
def test_lesions_are_placed_on_the_original_grid_of_reoriented_images(tmp_path, codes):
    """The .les files count voxels of the series as published; ``external-reorient`` has turned our images to LPS."""
    from mribreast.prepare.external import reorient_tree

    affine, convention = ORIGINALS[codes], "base1-yx-up"
    assert "".join(nib.aff2axcodes(affine)) == codes
    truth = _world(tmp_path, convention, affine=affine)
    for _ in range(2):                                     # a rerun adds "unchanged" rows to the report
        reorient_tree(tmp_path, "LPS")
    assert main(_args(tmp_path, "tcga-les-check", "--out_dir", tmp_path / "check", "--overlays", 1)) == 0
    report = json.loads((tmp_path / "check" / "report.json").read_text(encoding="utf-8"))
    assert report["result"] == convention and report["original_axes"] == {codes: 12}
    out = tmp_path / "out"
    assert main(_args(tmp_path, "tcga-les-convert", "--out_dir", out, "--convention", convention, "--check_report",
                      tmp_path / "check" / "report.json")) == 0
    for row in read_mask_manifest(out / "mask_manifest.csv").to_dict("records"):
        mask, image = nib.load(row["path"]), nib.load(str(tmp_path / "nifti" / f"{row['series_id']}.nii.gz"))
        assert "".join(nib.aff2axcodes(mask.affine)) == "LPS" and mask.shape == image.shape
        want = nib.affines.apply_affine(affine, np.argwhere(truth[row["patient_id"]])).round(3)
        got = nib.affines.apply_affine(mask.affine, np.argwhere(np.asarray(mask.dataobj))).round(3) + 0.0
        assert sorted(map(tuple, got)) == sorted(map(tuple, want + 0.0))
