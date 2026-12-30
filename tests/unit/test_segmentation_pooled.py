"""Pooled lesion segmentation S0-S3 without torch (docs/segmentation-mri-core.md section 9).

A tiny synthetic pooled cohort on disk: Duke studies (our NIfTI + converter sidecars + Duke-format boxes, two with
MAMA-MIA expert masks stored on a flipped/permuted grid), MAMA-MIA ISPY1 (sagittal), ISPY2 and NACT studies with
converted expert masks, and the phase records that tie them together. The segmenter is the box-limited threshold
fake of ``tests/fakes.py``; the real model is exercised in ``test_segmentation_train.py``.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mribreast.artifacts.core import is_complete, mark_complete, write_json_atomic
from mribreast.imaging.annotations import load_annotation_boxes
from mribreast.imaging.masks.local import LocalFileMaskProvider, read_mask_manifest
from mribreast.prepare.segmentation import evaluate, pooled, predict
from mribreast.prepare.phases import RECORD_COLUMNS
from tests.fakes import FakeSliceSegmenter

SHAPE = (24, 20, 12)
AFFINE = np.diag([0.8, 0.8, 2.0, 1.0])
LESIONS = {   # patient -> half-open lesion box (array indices)
    "Breast_MRI_001": ((5, 6, 3), (11, 10, 7)), "Breast_MRI_002": ((12, 4, 2), (17, 12, 6)),
    "Breast_MRI_003": ((4, 4, 4), (9, 11, 8)), "Breast_MRI_004": ((14, 9, 5), (19, 15, 9)),
    "ISPY1_1001": ((8, 5, 3), (14, 9, 8)), "ISPY1_1002": ((6, 8, 2), (12, 13, 6)),
    "ISPY2_100001": ((10, 6, 4), (15, 12, 7)), "ISPY2_100002": ((3, 3, 3), (8, 9, 6)),
    "NACT_01": ((9, 9, 4), (15, 16, 9)),
}
EXPERT_DUKE = ("Breast_MRI_001", "Breast_MRI_002")       # NAC patients with MAMA-MIA expert masks
PREDICT_DUKE = ("Breast_MRI_003", "Breast_MRI_004")      # non-NAC: boxes only


def _volumes(box, seed):
    rng = np.random.default_rng(seed)
    pre = rng.normal(100.0, 5.0, SHAPE).astype(np.float32)
    early = pre + rng.normal(0.0, 3.0, SHAPE).astype(np.float32)
    (a0, b0, c0), (a1, b1, c1) = box
    early[a0:a1, b0:b1, c0:c1] += 300.0
    mask = np.zeros(SHAPE, np.uint8)
    mask[a0:a1, b0:b1, c0:c1] = 1
    return pre, early, mask


def _save(array, affine, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(path))


def _record(patient, study, collection, source, plane, root, pre, early):
    row = {c: "" for c in RECORD_COLUMNS}
    row.update(patient_id=patient, study_id=study, collection=collection, source=source, plane=plane,
               image_root=str(root), series_uids=f"{pre}|{early}", n_phases="2", pre_series=pre, early_series=early,
               late_series=early, primary_rule="time", rule_version="pooled-phases-v1")
    return row


def build_dataset(root: Path) -> dict[str, Path]:
    duke_root, mama_nifti = root / "duke" / "nifti", root / "mama" / "converted" / "nifti"
    mama_raw_masks = root / "mama" / "raw" / "segmentations" / "expert"
    records, mama_rows, boxes = [], [], []
    for n, (patient, box) in enumerate(LESIONS.items()):
        pre, early, mask = _volumes(box, n)
        if patient.startswith("Breast_MRI"):
            uid_pre, uid_early = f"1.2.840.{n}.0", f"1.2.840.{n}.1"
            for uid, vol in ((uid_pre, pre), (uid_early, early)):
                _save(vol, AFFINE, duke_root / f"{uid}.nii.gz")
                sidecar = duke_root / "_conversion" / f"{uid}.json"
                sidecar.parent.mkdir(parents=True, exist_ok=True)
                sidecar.write_text(json.dumps({"files": [f"d/1-{k + 1:03d}.dcm" for k in range(SHAPE[2])]}))
            records.append(_record(patient, f"2.25.{n}", "DUKE", "duke", "axial", duke_root, uid_pre, uid_early))
            (c0, r0, s0), (c1, r1, s1) = box          # tcia workbook: 1-based inclusive, Row = axis 1, Column = axis 0
            boxes.append({"Patient ID": patient, "Start Row": r0 + 1, "End Row": r1, "Start Column": c0 + 1,
                          "End Column": c1, "Start Slice": s0 + 1, "End Slice": s1})
            if patient in EXPERT_DUKE:   # MAMA-MIA grid: axis 0 flipped and axes 1/2 swapped (same physical volume)
                flip = np.array([[-1, 0, 0, SHAPE[0] - 1], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
                case = f"DUKE_{int(patient[-3:]):03d}"
                _save(np.transpose(mask[::-1], (0, 2, 1)).copy(), AFFINE @ flip, mama_raw_masks / f"{case}.nii.gz")
        else:
            collection = patient.split("_")[0]
            sagittal = collection == "ISPY1"
            pre_id, early_id = f"mamamia-{patient}-0000", f"mamamia-{patient}-0001"
            _save(pre, AFFINE, mama_nifti / f"{pre_id}.nii.gz")
            _save(early, AFFINE, mama_nifti / f"{early_id}.nii.gz")
            _save(mask, AFFINE, root / "mama" / "converted" / "masks" / f"{patient}.nii.gz")
            records.append(_record(patient, f"mamamia-{patient}", collection, "mama_mia",
                                   "sagittal" if sagittal else "axial", mama_nifti, pre_id, early_id))
            mama_rows.append({"patient_id": patient, "study_id": f"mamamia-{patient}", "series_id": pre_id,
                              "slice_id": "", "path": f"masks/{patient}.nii.gz", "source": "manual",
                              "training_provenance": "frozen_external"})
    paths = {"records": root / "pooled" / "phase_records.csv", "mama_manifest": root / "mama" / "converted" /
             "mask_manifest.csv", "boxes": root / "duke" / "Annotation_Boxes.csv", "duke_masks": mama_raw_masks,
             "duke_root": duke_root}
    paths["records"].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=list(RECORD_COLUMNS)).to_csv(paths["records"], index=False)
    pd.DataFrame(mama_rows).to_csv(paths["mama_manifest"], index=False)
    pd.DataFrame(boxes).to_csv(paths["boxes"], index=False)
    return paths


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("pooled_seg")
    paths = build_dataset(root)
    from mribreast.prepare.cli import main

    items_dir = root / "seg" / "items"
    assert main(["pooled-seg-items", "--phase_records", str(paths["records"]), "--mama_mask_manifest",
                 str(paths["mama_manifest"]), "--duke_masks_root", str(paths["duke_masks"]),
                 "--annotation_boxes_file", str(paths["boxes"]), "--out_dir", str(items_dir)]) == 0
    return {**paths, "items_dir": items_dir, "root": root}


# ------------------------------------------------------------------------------------------------ pure helpers
def test_jitter_box_stays_within_ten_percent_plus_margin_and_inside_the_slice():
    rng = np.random.default_rng(0)
    box, shape = (40, 60, 100, 120), (128, 160)
    for _ in range(500):
        h0, h1, w0, w1 = pooled.jitter_box(box, shape, rng, jitter=0.1, margin=(0.0, 0.2))
        assert 0 <= h0 < h1 <= 128 and 0 <= w0 < w1 <= 160
        assert 40 - 2 - 4 - 1 <= h0 <= 40 + 2 and 60 - 2 <= h1 <= 60 + 2 + 4 + 1   # 10 % jitter + 20 % margin
        assert 100 - 2 - 4 - 1 <= w0 <= 100 + 2 and 120 - 2 <= w1 <= 120 + 2 + 4 + 1
    no_noise = pooled.jitter_box(box, shape, rng, jitter=0.0, margin=(0.0, 0.0))
    assert no_noise == box
    edge = pooled.jitter_box((0, 2, 0, 2), (4, 4), np.random.default_rng(1), jitter=0.5, margin=(1.0, 2.0))
    assert edge[0] == 0 and edge[1] <= 4 and edge[2] == 0 and edge[3] <= 4
    a = [pooled.jitter_box(box, shape, np.random.default_rng(7)) for _ in range(2)]
    assert a[0] == a[1]                                         # deterministic for a seed
    with pytest.raises(ValueError):
        pooled.jitter_box(box, shape, rng, margin=(0.3, 0.1))


def test_loco_folds_train_on_three_test_on_the_fourth_plus_final():
    folds = pooled.loco_folds()
    assert list(folds) == ["loco-DUKE", "loco-ISPY1", "loco-ISPY2", "loco-NACT", "final"]
    for name, fold in folds.items():
        if name == "final":
            assert fold == {"train": list(pooled.SEG_COLLECTIONS), "test": []}
            continue
        assert len(fold["train"]) == 3 and len(fold["test"]) == 1 and fold["test"][0] not in fold["train"]
    merged = pooled.loco_folds(groups={"DUKE": ["DUKE"], "ISPY2": ["ISPY2"], "UCSF": ["ISPY1", "NACT"]})
    assert merged["loco-UCSF"] == {"train": ["DUKE", "ISPY2"], "test": ["ISPY1", "NACT"]}
    with pytest.raises(ValueError):
        pooled.loco_folds(groups={"A": ["DUKE"]})


def test_split_items_refuses_a_patient_on_both_sides():
    items = pd.DataFrame({"patient_id": ["p1", "p2", "p1"], "collection": ["DUKE", "ISPY1", "ISPY2"]})
    with pytest.raises(pooled.SegDataError):
        pooled.split_items(items, {"train": ["DUKE", "ISPY1"], "test": ["ISPY2"]})
    train, test = pooled.split_items(items.iloc[:2], {"train": ["DUKE"], "test": ["ISPY1"]})
    assert list(train["patient_id"]) == ["p1"] and list(test["patient_id"]) == ["p2"]


def test_dice_and_size_bins():
    a = np.zeros((4, 4), bool)
    b = a.copy()
    assert pooled.dice(a, b) == 1.0
    a[0, :2] = True
    b[0, 1:3] = True
    assert pooled.dice(a, b) == pytest.approx(0.5)
    assert [pooled.size_bin(v) for v in (3, 10, 10.5, 20, 49, 50, 51)] == \
        ["<=10mm", "<=10mm", "10-20mm", "10-20mm", "20-50mm", "20-50mm", ">50mm"]


def test_mask_mapping_is_lossless_for_permutations_and_refuses_resampling():
    rng = np.random.default_rng(0)
    mask = (rng.random(SHAPE) > 0.9).astype(np.uint8)
    flip = np.array([[0, -1, 0, SHAPE[0] - 1], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    stored = np.transpose(mask[::-1], (1, 0, 2))             # axis 0 flipped, axes 0/1 swapped
    mapped, residual = pooled.map_mask_to_grid(stored, AFFINE @ flip, AFFINE, SHAPE)
    assert residual < 1e-9 and np.array_equal(mapped, mask)
    with pytest.raises(pooled.SegDataError, match="permutation"):
        pooled.map_mask_to_grid(stored, AFFINE @ flip @ np.diag([1.5, 1, 1, 1]), AFFINE, SHAPE)
    shifted = AFFINE @ np.array([[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    with pytest.raises(pooled.SegDataError, match="outside"):
        pooled.map_mask_to_grid(mask, shifted, AFFINE, SHAPE)


def test_through_plane_axis():
    assert pooled.through_plane_axis("axial", (1, 1, 3)) == 2
    assert pooled.through_plane_axis("sagittal", (3, 1, 1)) == 0
    assert pooled.through_plane_axis("", (0.7, 0.7, 2.5)) == 2


# ------------------------------------------------------------------------------------------------ items
def test_items_join_records_and_both_expert_sources(dataset):
    items = pooled.read_items(dataset["items_dir"])
    assert set(items["patient_id"]) == set(LESIONS) - set(PREDICT_DUKE)
    assert items.groupby("collection").size().to_dict() == {"DUKE": 2, "ISPY1": 2, "ISPY2": 2, "NACT": 1}
    assert list(items.columns) == list(pooled.ITEM_COLUMNS)
    duke = items[items["collection"] == "DUKE"].set_index("patient_id")
    for patient in EXPERT_DUKE:   # the flipped/permuted MAMA-MIA mask lands exactly on our lesion
        lo, hi = pooled.item_box3d(duke.loc[patient])
        assert (lo, hi) == LESIONS[patient]
        assert duke.loc[patient, "mask_origin"] == "duke_expert_mapped"
        assert duke.loc[patient, "series_uids"].split("|")[0] == duke.loc[patient, "mask_series_id"]
    assert set(items.loc[items["collection"] == "ISPY1", "slice_axis"]) == {0}         # sagittal
    assert set(items.loc[items["collection"] != "ISPY1", "slice_axis"]) == {2}
    audit = pd.read_csv(dataset["items_dir"] / "duke_expert" / "mapping_audit.csv")
    assert set(audit["status"]) == {"ok"}
    expert = read_mask_manifest(dataset["items_dir"] / "expert_mask_manifest.csv")
    assert len(expert) == len(items) and all(Path(p).is_absolute() for p in expert["path"])


def test_slice_cache_holds_the_lesion_slices_scaled_to_unit_range(dataset):
    items = pooled.read_items(dataset["items_dir"])
    item = items[items["patient_id"] == "ISPY1_1001"].iloc[0].to_dict()
    cached = pooled.load_cached(dataset["items_dir"] / "cache", item)
    (a0, _, _), (a1, _, _) = LESIONS["ISPY1_1001"]
    assert list(cached["slices"]) == list(range(a0, a1))       # sagittal: slices along axis 0
    assert cached["planes"].dtype == np.float16 and 0.0 <= float(cached["planes"].min())
    assert float(cached["planes"].max()) <= 1.0
    assert cached["masks"].any(axis=(1, 2)).all()
    status = pd.read_csv(dataset["items_dir"] / "cache_status.csv")
    assert set(status["status"]) == {"cached"}
    assert pooled.cache_item(item, dataset["items_dir"] / "cache")["status"] == "reused"


@pytest.mark.parametrize("damage", ["empty", "truncated", "middle"])
def test_a_damaged_slice_cache_file_is_built_again(dataset, tmp_path, damage):
    item = pooled.read_items(dataset["items_dir"]).iloc[0].to_dict()
    assert pooled.cache_item(item, tmp_path)["status"] == "cached"
    path, good = pooled.cache_path(tmp_path, item), pooled.load_cached(tmp_path, item)
    raw = bytearray(path.read_bytes())
    if damage == "middle":                                  # a scratch block of zeros inside the pixel data
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("planes.npy")
        start = info.header_offset + 60 + info.compress_size // 2
        raw[start:start + 64] = bytes(64)
    path.write_bytes({"empty": b"", "truncated": bytes(raw[:len(raw) // 2]), "middle": bytes(raw)}[damage])
    assert pooled.cache_item(item, tmp_path)["status"] == "cached"
    again = pooled.load_cached(tmp_path, item)
    assert all(np.array_equal(good[k], again[k]) for k in good)


def test_the_slice_cache_follows_a_changed_image(dataset, tmp_path):
    """The same UID with other pixels (a repeated conversion) must not give the old slices."""
    from mribreast.prepare.segmentation.pipeline import series_path

    item = pooled.read_items(dataset["items_dir"]).iloc[0].to_dict()
    root = tmp_path / "images"
    for uid in str(item["series_uids"]).split("|"):
        source = Path(series_path(item["image_root"], uid))
        target = root / source.relative_to(item["image_root"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    item["image_root"] = str(root)
    cache = tmp_path / "cache"
    assert [pooled.cache_item(item, cache)["status"] for _ in range(2)] == ["cached", "reused"]
    before = pooled.load_cached(cache, item)["planes"]
    path = Path(series_path(root, str(item["series_uids"]).split("|")[1]))
    image = nib.load(str(path))
    nib.save(nib.Nifti1Image(np.asanyarray(image.dataobj)[:, ::-1].copy(), image.affine), str(path))
    assert pooled.cache_item(item, cache)["status"] == "cached"
    assert not np.array_equal(before, pooled.load_cached(cache, item)["planes"])


# ------------------------------------------------------------------------------------------------ evaluation
def _fake_train_dir(root: Path) -> Path:
    train = root / "train"
    for name in ("loco-DUKE", "loco-ISPY1", "loco-ISPY2", "loco-NACT", "final"):
        out = train / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "segmenter_state_dict.pt").write_bytes(b"fake")
        write_json_atomic(out / "train_manifest.json", {"fold": name})
        mark_complete(out, {"fold": name})
    return train


def test_eval_runs_every_method_on_its_held_out_collection_and_writes_esm_s4(dataset, monkeypatch, tmp_path):
    from mribreast.prepare.cli import main

    seen = []

    def fake(args, spec):
        seen.append((spec.method, spec.fold, spec.collections))
        return FakeSliceSegmenter()

    monkeypatch.setattr(evaluate, "make_eval_segmenter", fake)
    out = tmp_path / "eval"
    train = _fake_train_dir(tmp_path)
    nnunet = dataset["items_dir"] / "expert_mask_manifest.csv"     # a perfect "nnU-Net" for the harness
    assert main(["pooled-seg-eval", "--items_dir", str(dataset["items_dir"]), "--train_dir", str(train),
                 "--out_dir", str(out), "--mri_foundation_repo", str(tmp_path), "--annotation_boxes_file",
                 str(dataset["boxes"]), "--nnunet_mask_manifest", str(nnunet)]) == 0
    assert ("mri_core_finetuned", "loco-DUKE", ("DUKE",)) in seen
    assert not any(fold == "final" for _, fold, _ in seen)        # the final model saw every collection
    assert ("mri_core_zero_shot", "", ("DUKE", "ISPY1", "ISPY2", "NACT")) in seen
    cases = pd.read_csv(out / "dice_per_case.csv")
    assert list(cases.columns) == list(evaluate.CASE_COLUMNS)
    tuned = cases[cases["method"] == "mri_core_finetuned"]
    assert sorted(tuned["collection"].unique()) == ["DUKE", "ISPY1", "ISPY2", "NACT"]
    assert set(tuned.loc[tuned["collection"] == "DUKE", "prompt"]) == {"annotation_box"}
    assert set(tuned.loc[tuned["collection"] != "DUKE", "prompt"]) == {"mask_bbox"}
    assert (tuned["dice"] > 0.95).all()                         # the fake recovers the bright lesion in the box
    assert (cases.loc[cases["method"] == "nnunet", "dice"] == 1.0).all()
    table = pd.read_csv(out / "esm_s4_segmentation.csv")
    assert list(table.columns) == list(evaluate.SUMMARY_COLUMNS)
    assert {"ALL", "DUKE"} <= set(table["collection"]) and "all" in set(table["size_bin"])
    gate = json.loads((out / "gate_g_s.json").read_text())
    assert gate["status"] == "pass" and gate["n_heldout_cases"] == 2
    assert is_complete(out)


def _cases(rows):
    return pd.DataFrame([{"method": m, "collection": c, "study_id": s, "dice": d, "status": "segmented"}
                         for m, c, s, d in rows])


def test_gate_g_s_logic():
    tuned = [("mri_core_finetuned", "DUKE", f"s{i}", d) for i, d in enumerate((0.70, 0.80, 0.90))]
    nn_good = [("nnunet", "DUKE", f"s{i}", d) for i, d in enumerate((0.80, 0.84, 0.86))]
    nn_better = [("nnunet", "DUKE", f"s{i}", d) for i, d in enumerate((0.88, 0.90, 0.92))]
    assert evaluate.gate_g_s(_cases(tuned + nn_good))["status"] == "pass"          # 0.80 >= 0.75, >= 0.84 - 0.05
    result = evaluate.gate_g_s(_cases(tuned + nn_better))                          # 0.80 < 0.90 - 0.05
    assert result["status"] == "pass" and result["checks"][1]["passed"] is False   # reported, does not decide
    assert result["original_rule_status"] == "fail" and [c["decides"] for c in result["checks"]] == [True, False]
    low = [("mri_core_finetuned", "DUKE", f"s{i}", d) for i, d in enumerate((0.6, 0.7, 0.74))]
    assert evaluate.gate_g_s(_cases(low + nn_good))["status"] == "fail"
    alone = evaluate.gate_g_s(_cases(tuned))                                        # no nnU-Net
    assert alone["status"] == "pass" and alone["original_rule_status"] == "incomplete"
    assert evaluate.gate_g_s(_cases(nn_good))["status"] == "incomplete"            # our model not evaluated
    other = [("mri_core_finetuned", "ISPY2", f"s{i}", 0.9) for i in range(3)]
    assert evaluate.gate_g_s(_cases(other + nn_good))["checks"][0]["passed"] is None   # Duke only
    zero = [("mri_core_zero_shot", "DUKE", "s0", 0.5)]
    assert evaluate.gate_g_s(_cases(tuned + nn_good + zero))["s1_needed_by_design"] is True


def test_regate_keeps_the_replaced_gate_file(tmp_path):
    tuned = [("mri_core_finetuned", "DUKE", f"s{i}", d) for i, d in enumerate((0.70, 0.80, 0.90))]
    better = [("nnunet", "DUKE", f"s{i}", d) for i, d in enumerate((0.88, 0.90, 0.92))]
    _cases(tuned + better).assign(patient_id="p").to_csv(tmp_path / "dice_per_case.csv", index=False)
    (tmp_path / "gate_g_s.json").write_text('{"status": "fail"}')
    assert evaluate.regate(tmp_path)["status"] == "pass"
    evaluate.regate(tmp_path)                                                      # unchanged: nothing more is kept
    assert json.loads((tmp_path / "gate_g_s.json").read_text())["original_rule_status"] == "fail"
    assert [p.name for p in tmp_path.glob("*superseded*")] == ["gate_g_s.superseded-1.json"]
    assert json.loads((tmp_path / "gate_g_s.superseded-1.json").read_text()) == {"status": "fail"}


def test_previews_of_dotted_study_ids_get_their_own_files(tmp_path, monkeypatch):
    import nibabel as nib

    volume = np.random.default_rng(0).random((8, 8, 4)).astype(np.float32)
    mask = np.zeros((8, 8, 4), np.uint8)
    mask[2:4, 2:4, 1] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / "m.nii.gz")
    monkeypatch.setattr("mribreast.prepare.segmentation.pipeline.load_input_volume", lambda *a, **k: (volume, None, None))
    names = [predict.write_preview({"series_uids": "a|b", "image_root": "."}, tmp_path / "m.nii.gz",
                                   tmp_path / "qc" / f"1.3.6.1.{i}") for i in (111, 222)]
    assert names == ["1.3.6.1.111.png", "1.3.6.1.222.png"]
    assert all((tmp_path / "qc" / n).is_file() for n in names)


def test_summary_by_lesion_size():
    cases = pd.DataFrame({"method": "m", "collection": ["A", "A", "B"], "study_id": ["1", "2", "3"],
                          "status": "segmented", "dice": [0.5, 0.7, 0.9], "empty_mask": [False, False, True],
                          "size_bin": ["<=10mm", "20-50mm", "<=10mm"]})
    table = evaluate.summarize_cases(cases).set_index(["collection", "size_bin"])
    assert table.loc[("ALL", "all"), "n_evaluated"] == 3 and table.loc[("ALL", "all"), "dice_median"] == 0.7
    assert table.loc[("ALL", "<=10mm"), "dice_median"] == pytest.approx(0.7)
    assert table.loc[("B", "all"), "empty_rate"] == 1.0


# ------------------------------------------------------------------------------------------------ S3 + unified
def test_qc_flags_and_fixed_seed_sheet(tmp_path):
    qc = pd.DataFrame({"study_id": [f"s{i}" for i in range(8)], "patient_id": [f"p{i}" for i in range(8)],
                       "status": ["segmented"] * 7 + ["missing_box"],
                       "mask_voxels": [1000, 1100, 900, 1050, 0, 980, 200000, 0],
                       "frac_removed_by_clip": [0.0, 0.02, 0.3, 0.05, 0.0, 0.1, 0.0, 0.0]})
    paths = []
    for i in range(8):
        path = tmp_path / f"s{i}.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), np.diag([1.0, 1.0, 1.0, 1.0])), str(path))
        paths.append(str(path))
    manifest = pd.DataFrame({"study_id": qc["study_id"], "path": paths})
    flags = predict.qc_flags(qc, manifest).set_index("study_id")
    assert list(flags.columns) == list(predict.FLAG_COLUMNS[:1]) + list(predict.FLAG_COLUMNS[2:])
    assert "s7" not in flags.index                               # not segmented
    assert flags.loc["s4", "flag_empty"] and not flags.loc["s0", "flag_empty"]
    assert flags.loc["s2", "flag_outside_box"] and not flags.loc["s5", "flag_outside_box"]   # > 10 %, not >=
    assert flags.loc["s6", "flag_volume_outlier"] and not flags.loc["s1", "flag_volume_outlier"]
    assert flags["any_flag"].sum() == 3
    a, b = predict.qc_sample(flags.reset_index(), 5, 1), predict.qc_sample(flags.reset_index(), 5, 1)
    assert list(a["study_id"]) == list(b["study_id"]) and list(a["sample_rank"]) == [1, 2, 3, 4, 5]
    assert len(predict.qc_sample(flags.reset_index(), 30)) == len(flags)


def test_predict_segments_only_duke_patients_without_expert_masks_and_unifies(dataset, monkeypatch, tmp_path):
    from mribreast.prepare.cli import main

    monkeypatch.setattr(predict, "make_predict_segmenter", lambda args: FakeSliceSegmenter())
    out = tmp_path / "predict"
    duke_expert = dataset["items_dir"] / "duke_expert" / "mask_manifest.csv"
    assert main(["pooled-seg-predict", "--phase_records", str(dataset["records"]), "--checkpoint", "x.pt",
                 "--annotation_boxes_file", str(dataset["boxes"]), "--exclude_mask_manifest", str(duke_expert),
                 "--out_dir", str(out), "--mri_foundation_repo", str(tmp_path), "--qc_sample", "1"]) == 0
    manifest = read_mask_manifest(out / "mask_manifest.csv")
    assert sorted(manifest["patient_id"]) == sorted(PREDICT_DUKE)
    assert set(manifest["source"]) == {"predicted"} and set(manifest["prompt_source"]) == {"annotation_box"}
    assert set(manifest["training_provenance"]) == {"frozen_external"}
    provider = LocalFileMaskProvider(out / "mask_manifest.csv")
    for row in manifest.to_dict("records"):
        from mribreast.contracts import ImageKey

        record = provider.get(ImageKey(row["patient_id"], row["study_id"], row["series_id"], ""))
        lo, hi = np.argwhere(np.asarray(record.array) > 0).min(0), np.argwhere(np.asarray(record.array) > 0).max(0)
        assert (tuple(lo), tuple(hi + 1)) == LESIONS[row["patient_id"]]   # box -> lesion on our Duke grid
    sheet = pd.read_csv(out / "qc_sheet.csv", keep_default_na=False)
    assert list(sheet.columns) == list(predict.SHEET_COLUMNS) and len(sheet) == 1
    assert (out / sheet.loc[0, "preview"]).is_file() and sheet.loc[0, "reviewer_verdict"] == ""
    summary = json.loads((out / "qc_summary.json").read_text())
    assert summary["n_segmented"] == 2 and summary["any_flag"] == 0

    unified = tmp_path / "unified"
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"status": "pass"}))
    assert main(["pooled-seg-unify", "--out_dir", str(unified), "--phase_records", str(dataset["records"]),
                 "--mama_mask_manifest", str(dataset["mama_manifest"]), "--duke_expert_manifest", str(duke_expert),
                 "--predicted_manifest", str(out / "mask_manifest.csv"), "--qc_flags", str(out / "qc_flags.csv"),
                 "--gate", str(gate), "--completeness_dir", str(tmp_path / "check")]) == 0
    frame = pd.read_csv(unified / "mask_manifest.csv", dtype=str, keep_default_na=False)
    assert list(frame.columns[-4:]) == list(predict.UNIFIED_EXTRA)
    assert {"patient_id", "study_id", "series_id", "slice_id", "path", "source", "training_provenance",
            "known_overlap", "fold", "prompt_source"} <= set(frame.columns)
    assert sorted(frame["patient_id"]) == sorted(LESIONS)       # every collection, every patient once
    origin = frame.set_index("patient_id")["mask_origin"]
    assert origin["Breast_MRI_001"] == "expert_duke_mapped" and origin["Breast_MRI_003"] == "predicted_mri_core"
    assert origin["ISPY1_1001"] == "expert_mama_mia"
    assert set(frame.loc[frame["mask_origin"] == "predicted_mri_core", "qc_flag"]) == {"0"}
    assert all(Path(p).is_absolute() and Path(p).is_file() for p in frame["path"])
    assert set(frame["collection"]) == {"DUKE", "ISPY1", "ISPY2", "NACT"}
    LocalFileMaskProvider(unified / "mask_manifest.csv")             # readable by the image branch's provider
    summary = json.loads((unified / "unified_summary.json").read_text())
    assert summary["gate_g_s"] == "pass" and any("TCGA" in x for x in summary["limitations"])
    assert any("mask_kind" in x for x in summary["limitations"])
    checked = {n: json.loads((tmp_path / "check" / f"{n}.json").read_text()) for n in ("masks", "masks_tcga")}
    assert checked["masks"]["status"] == "complete" and checked["masks_tcga"]["status"] == "incomplete"


def test_unified_manifest_prefers_expert_over_predicted():
    base = {"series_id": "s", "slice_id": "", "class_codes": "", "model_id": "", "model_version": "",
            "grid_source": "", "training_provenance": "frozen_external", "known_overlap": "", "fold": "",
            "prompt_source": ""}
    expert = pd.DataFrame([{**base, "patient_id": "p", "study_id": "x", "path": "/e.nii.gz", "source": "manual"}])
    pred = pd.DataFrame([{**base, "patient_id": "p", "study_id": "x", "path": "/p.nii.gz", "source": "predicted"},
                         {**base, "patient_id": "q", "study_id": "y", "path": "/q.nii.gz", "source": "predicted"}])
    frame, counts = predict.unified_manifest([(pred, "predicted_mri_core"), (expert, "expert_duke_mapped")])
    assert dict(zip(frame["patient_id"], frame["path"])) == {"p": "/e.nii.gz", "q": "/q.nii.gz"}
    assert counts["predicted_dropped_for_expert"] == 1
    with pytest.raises(ValueError):
        predict.unified_manifest([(pred, "made_up")])


def test_duke_masks_upside_down_in_the_release_are_turned_over(tmp_path):
    """A release mirrored along the slices has a valid affine: only the annotation box shows it. Unclear = left out."""
    paths = build_dataset(tmp_path)
    records = pd.read_csv(paths["records"], dtype=str, keep_default_na=False)
    boxes = load_annotation_boxes(paths["boxes"])
    run = lambda name, b=boxes: pooled.map_duke_masks(records, paths["duke_masks"], tmp_path / name, boxes=b)   # noqa: E731
    rows, audit = run("good")
    assert set(audit["status"]) == {"ok"} and set(audit["slices"]) == {"as_placed"}
    good = {r["patient_id"]: np.asarray(nib.load(r["path"]).dataobj) for r in rows.to_dict("records")}
    for path in paths["duke_masks"].glob("DUKE_*.nii.gz"):         # release axis 1 = our slice axis
        image = nib.load(str(path))
        array = np.asarray(image.dataobj)[:, ::-1].copy()
        nib.save(nib.Nifti1Image(array, image.affine), str(path))
    rows, audit = run("good")                                       # a rerun over older files corrects them too
    assert set(audit["slices"]) == {"mirrored"} and (audit["iou_mirrored"] > audit["iou_as_placed"]).all()
    for r in rows.to_dict("records"):
        assert np.array_equal(np.asarray(nib.load(r["path"]).dataobj), good[r["patient_id"]])
    first = sorted(EXPERT_DUKE)[0]
    without = type(boxes)({p: b for p, b in boxes.items() if p != first}, convention=boxes.convention)
    rows, audit = run("nobox", without)
    assert first not in set(rows["patient_id"]) and audit.set_index("patient_id").loc[first, "status"] == "no_box"


def test_orient_by_box_refuses_unclear_masks():
    mask = np.zeros((20, 20, 11), np.uint8)
    mask[4:8, 4:8, 4:7] = 1                                         # centred: both directions fit
    assert pooled.orient_by_box(mask, ((4, 4, 4), (8, 8, 7)))[:2] == (None, "unclear")
    mask[:] = 0
    mask[4:8, 4:8, 1:4] = 1
    assert pooled.orient_by_box(mask, ((14, 14, 1), (18, 18, 4)))[:2] == (None, "unclear")     # fits neither
    assert pooled.orient_by_box(mask, ((4, 4, 1), (8, 8, 4)))[1] == "as_placed"
    turned, direction, placed, mirrored = pooled.orient_by_box(mask, ((4, 4, 7), (8, 8, 10)))
    assert direction == "mirrored" and (placed, mirrored) == (0.0, 1.0) and turned[4:8, 4:8, 7:10].all()


def test_mask_grid_accepts_rounded_spacing_but_not_half_a_voxel():
    mask = np.zeros((20, 20, 11), np.uint8)
    mask[4:8, 4:8, 1:4] = 1
    near, far = np.diag([1 + 0.4 / 20, 1, 1, 1.0]), np.diag([1 + 0.6 / 20, 1, 1, 1.0])
    mapped, residual = pooled.map_mask_to_grid(mask, near, np.eye(4), mask.shape)
    assert np.array_equal(mapped, mask) and 0.35 < residual < 0.45
    with pytest.raises(pooled.SegDataError):
        pooled.map_mask_to_grid(mask, far, np.eye(4), mask.shape)


def test_duke_masks_go_to_the_study_their_series_belongs_to(tmp_path):
    """Patients with two Duke studies: the MAMA-MIA table decides, never the order of the records."""
    paths = build_dataset(tmp_path)
    records = pd.read_csv(paths["records"], dtype=str, keep_default_na=False)
    patient = sorted(EXPERT_DUKE)[0]
    case = f"DUKE_{int(patient[-3:]):03d}"
    right = records[records["patient_id"] == patient].iloc[0].to_dict()
    # a second study of the same patient, listed last, on readable images of another series
    other = {**right, "study_id": "2.25.second", "pre_series": "other.0", "early_series": "other.1", "series_uids": "other.0|other.1"}
    for k in (0, 1):
        source = paths["duke_root"] / f"{right['series_uids'].split('|')[k]}.nii.gz"
        (paths["duke_root"] / f"other.{k}.nii.gz").write_bytes(source.read_bytes())
        side = paths["duke_root"] / "_conversion"                 # slice order of the copied images
        (side / f"other.{k}.json").write_bytes((side / f"{right['series_uids'].split('|')[k]}.json").read_bytes())
    both = pd.concat([records, pd.DataFrame([other])], ignore_index=True)
    others = {f"DUKE_{int(p[-3:]):03d}" for p in EXPERT_DUKE} - {case}

    def run(name, table):
        rows, audit = pooled.map_duke_masks(both, paths["duke_masks"], tmp_path / name, case_series=table,
                                            boxes=load_annotation_boxes(paths["boxes"]))
        return {r["patient_id"]: r["study_id"] for r in rows.to_dict("records")}, audit.set_index("case_id")["status"].to_dict(), audit
    known = {f"DUKE_{int(p[-3:]):03d}": records.loc[records["patient_id"] == p, "pre_series"].iloc[0] for p in EXPERT_DUKE}
    assert run("a", known)[0][patient] == right["study_id"]
    assert run("b", {**known, case: "other.0"})[0][patient] == "2.25.second"
    for name, table, status in (("c", {**known, case: "9.9"}, "series_not_in_phase_records"),
                                ("d", {k: v for k, v in known.items() if k != case}, "no_series_uid"), ("e", None, "several_studies")):
        studies, statuses, audit = run(name, table)
        assert patient not in studies and statuses[case] == status, name
        assert all(statuses[c] == "ok" for c in others)
    assert (audit.loc[audit["status"] == "ok", "detail"] == "series uid not checked").all()


def test_duke_case_series_reads_the_mama_mia_table(tmp_path):
    path = tmp_path / "table.csv"
    pd.DataFrame({"patient_id": ["DUKE_001", "ISPY1_1001", "DUKE_002"], "tcia_series_uid": [" 1.2 ", "1.3", ""]}).to_csv(path, index=False)
    assert pooled.duke_case_series(path) == {"DUKE_001": "1.2"}
