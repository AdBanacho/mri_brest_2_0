"""Native slice/crop cache: bit-identical to the uncached path, keyed by every input, one decode per study."""

from __future__ import annotations

import multiprocessing
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from mribreast.config import schema
from mribreast.imaging import loader as loader_module
from mribreast.imaging import volume as volume_module
from mribreast.imaging.annotations import AnnotationBoxes
from mribreast.imaging.boxes import BoxDecision
from mribreast.imaging.datasets import MASK_IDENTITY, ImageDataset, ItemBuilder, NativeWarmup
from mribreast.imaging.masks import LocalFileMaskProvider
from mribreast.imaging.masks import local as local_module
from mribreast.imaging.settings import ImagingSettings
from mribreast.models.image_branch import build_image_branch
from mribreast.synthetic.imaging import make_annotation_boxes, synthetic_studies, write_nifti_series

SHAPE = (20, 18, 10)
AFFINE = np.array([[-0.7, 0.01, 0, 31.3], [0.02, -0.8, 0, 17.7], [0, 0.03, 2.1, -40.9], [0, 0, 0, 1]])
N, PHASES = 3, 3

MODES = {
    "2d_center": dict(image_dim="2d", slices_per_study=3),
    "2d_axis0_post_minus_pre": dict(image_dim="2d", slices_per_study=2, slice_axis=0, subtraction_mode="post_minus_pre"),
    "2d_mask_channel": dict(image_dim="2d", slice_selection="mask_all", mask_mode="mask_channel"),
    "2d_roi_crop": dict(image_dim="2d", slice_selection="mask_max_area", mask_mode="roi_crop"),
    "2d_center_with_empty_slices": dict(image_dim="2d", slices_per_study=9, mask_mode="mask_channel"),
    "3d_box_roi_crop": dict(box_mode="roi_crop"),
    "3d_box_roi_crop_consecutive": dict(box_mode="roi_crop", subtraction_mode="consecutive"),
    "3d_dual_stream": dict(box_mode="dual_stream"),
    "3d_mask_roi_crop": dict(mask_mode="roi_crop"),
}


def _write_series(path: Path, seed: int, shape=SHAPE) -> None:
    data = np.random.default_rng(seed).gamma(2.0, 150.0, shape).astype(np.int16)
    nib.save(nib.Nifti1Image(data, AFFINE), str(path))


def _write_mask(path: Path, lo=(5, 4, 3), hi=(12, 11, 7)) -> None:
    mask = np.zeros(SHAPE, np.uint8)
    mask[tuple(slice(a, b) for a, b in zip(lo, hi))] = 1
    mask[lo[0], lo[1], lo[2]] = 0
    nib.save(nib.Nifti1Image(mask, AFFINE), str(path))


@pytest.fixture()
def data(tmp_path):
    rows, masks = [], []
    for i in range(N):
        uids = [f"u{i}_{p}" for p in range(PHASES)]
        for p, uid in enumerate(uids):
            _write_series(tmp_path / f"{uid}.nii.gz", 10 * i + p)
        _write_mask(tmp_path / f"m{i}.nii.gz", lo=(5 + i, 4, 3))
        rows.append({"patient_id": f"p{i}", "study_id": f"s{i}", "label": i % 2, "series_uids": "|".join(uids)})
        masks.append({"patient_id": f"p{i}", "study_id": f"s{i}", "series_id": uids[0], "slice_id": "",
                      "path": f"m{i}.nii.gz"})
    pd.DataFrame(masks).to_csv(tmp_path / "masks.csv", index=False)
    return tmp_path, pd.DataFrame(rows)


def _settings(root: Path, cached: bool, **options) -> ImagingSettings:
    roots = dict(prepared_root=str(root / "prep"), subtraction_root=str(root / "sub")) if cached else {}
    return ImagingSettings(**{**dict(image_root=str(root), phase_count=PHASES, target_size=(9, 8, 6),
                                     target_size_2d=(11, 13), box_local_size=(6, 5, 4), roi_margin=0.2, box_margin=0.2),
                              **roots, **options})


def _dataset(root: Path, frame: pd.DataFrame, s: ImagingSettings, monkeypatch) -> ImageDataset:
    from mribreast.imaging import datasets

    provider = LocalFileMaskProvider(root / "masks.csv") if s.uses_masks else None
    if s.uses_boxes:       # box decisions are tested elsewhere: a fixed native box per study
        monkeypatch.setattr(datasets, "decide_boxes", lambda f, *_a, **_k: ({
            str(study): BoxDecision(patient_id="", study_id=str(study), status="eligible", action="use",
                                    box=((4 + i, 3, 2), (11 + i, 9, 6)), source_shape=SHAPE)
            for i, study in enumerate(f["study_id"])}, None))
    table = ItemBuilder(s, provider, None, annotation_boxes=AnnotationBoxes({}, "tcia") if s.uses_boxes else None
                        ).build(frame, None)
    channels = s.base_channels() + (s.mask_mode == "mask_channel")
    return ImageDataset(table.items, s, channels=channels, provider=provider)


def _arrays(dataset: ImageDataset) -> list[np.ndarray]:
    out = []
    for index in range(len(dataset)):
        item = dataset.load_item(index)
        out.extend(item if isinstance(item, tuple) else (item,))
    return out


def _same(a: list[np.ndarray], b: list[np.ndarray]) -> None:
    assert len(a) == len(b) and len(a)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype == np.float32 and x.shape == y.shape and x.tobytes() == y.tobytes()


def _native_entries(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.npz") if p.parent.parent.name.startswith("native_"))


# ----------------------------------------------------------------------------- identical values
@pytest.mark.parametrize("mode", MODES)
def test_cached_items_are_bit_identical_and_a_hit_decodes_nothing(data, monkeypatch, mode):
    root, frame = data
    plain = _dataset(root, frame, _settings(root, False, **MODES[mode]), monkeypatch)
    expected = _arrays(plain)
    assert not _native_entries(root)                                  # no cache root: nothing is written
    s = _settings(root, True, **MODES[mode])
    _same(_arrays(_dataset(root, frame, s, monkeypatch)), expected)    # first pass (builds)
    entries = _native_entries(root)
    assert entries and all(p.is_relative_to(root / ("sub" if s.subtraction_mode != "none" else "prep")) for p in entries)

    warm = _dataset(root, frame, s, monkeypatch)
    warm.provider = LocalFileMaskProvider(root / "masks.csv") if s.uses_masks else None    # empty mask memory
    forbidden = lambda *a, **k: pytest.fail("a cached item decoded a source volume")       # noqa: E731
    monkeypatch.setattr(volume_module, "load_series", forbidden)
    monkeypatch.setattr(local_module, "load_mask_array", forbidden)
    _same(_arrays(warm), expected)                                    # second pass (reads)
    assert _native_entries(root) == entries


@pytest.mark.parametrize("mode", [m for m in MODES if m.startswith("2d")])
def test_transform_log_is_the_same_with_the_cache(data, monkeypatch, mode):
    root, frame = data
    logs = []
    for cached in (False, True, True):
        dataset = _dataset(root, frame, _settings(root, cached, **MODES[mode]), monkeypatch)
        logs.append([])
        for index in range(len(dataset)):
            dataset.load_item(index, logs[-1])
    assert logs[0] == logs[1] == logs[2]


def test_random_erasing_stays_outside_the_cache(data, monkeypatch):
    """dual_stream + training-only erasing: the global stream changes with the epoch, cached or not, identically."""
    root, frame = data
    results = {}
    for cached in (False, True):
        dataset = _dataset(root, frame, _settings(root, cached, **MODES["3d_dual_stream"], use_annotation_boxes=True),
                           monkeypatch)
        train = ImageDataset(dataset.items, dataset.s, channels=PHASES, training=True, seed=3,
                             annotation_boxes={f"s{i}": (((4, 3, 2), (8, 6, 4)), SHAPE) for i in range(N)})
        per_epoch = []
        for epoch in (0, 1, 2):
            train.epoch = epoch
            per_epoch.append(_arrays(train))
        results[cached] = per_epoch
    for a, b in zip(results[False], results[True]):
        _same(a, b)
    assert any(x.tobytes() != y.tobytes() for x, y in zip(results[True][0], results[True][1]))


def test_entries_are_built_with_one_torch_thread(data, monkeypatch):
    """The float32 mean of a large volume changes in its last bits with the thread count; DataLoader workers use one."""
    root, frame = data
    seen: list[int] = []
    original = loader_module.prepare_phase
    monkeypatch.setattr(loader_module, "prepare_phase",
                        lambda path, target: seen.append(torch.get_num_threads()) or original(path, target))
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        for mode in ("2d_mask_channel", "3d_box_roi_crop", "3d_mask_roi_crop"):
            _dataset(root, frame, _settings(root, True, **MODES[mode]), monkeypatch).warm_native(0)
            assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)
    assert len(seen) == 3 * PHASES and set(seen) == {1}


# ----------------------------------------------------------------------------- keys
CHANGES = {
    "2d_mask_channel": [dict(subtraction_mode="post_minus_pre"), dict(phase_count=4), dict(slice_axis=1)],
    "3d_box_roi_crop": [dict(box_margin=0.6), dict(subtraction_mode="consecutive"), dict(phase_count=4)],
    "3d_dual_stream": [dict(box_margin=0.6)],
    "3d_mask_roi_crop": [dict(roi_margin=0.7), dict(phase_count=4)],
}


@pytest.mark.parametrize("mode", CHANGES)
def test_changed_settings_sources_and_masks_never_reuse_an_entry(data, monkeypatch, mode):
    root, frame = data

    def check(**options) -> int:
        """Cached values equal the uncached ones; returns the number of entries afterwards."""
        plain = _arrays(_dataset(root, frame, _settings(root, False, **options), monkeypatch))
        _same(_arrays(_dataset(root, frame, _settings(root, True, **options), monkeypatch)), plain)
        return len(_native_entries(root))

    base = MODES[mode]
    count = check(**base)
    assert check(**base) == count
    for change in CHANGES[mode]:
        new = check(**{**base, **change})
        assert new > count, change
        count = new
    _write_series(root / "u0_1.nii.gz", 999)                          # other voxels in a non-reference phase
    new = check(**base)
    assert new > count
    if "mask" in mode:
        _write_mask(root / "m0.nii.gz", lo=(6, 5, 3), hi=(12, 11, 7))
        assert check(**base) > new


def test_same_crop_is_shared_by_roi_crop_and_dual_stream_and_by_output_sizes(data, monkeypatch):
    root, frame = data
    _arrays(_dataset(root, frame, _settings(root, True, box_mode="roi_crop"), monkeypatch))
    entries = _native_entries(root)
    assert len(entries) == N
    _arrays(_dataset(root, frame, _settings(root, True, box_mode="dual_stream", box_local_size=(3, 3, 3)), monkeypatch))
    _arrays(_dataset(root, frame, _settings(root, True, box_mode="roi_crop", target_size=(5, 5, 5)), monkeypatch))
    assert _native_entries(root) == entries


def test_mask_without_fingerprint_is_not_cached(data, monkeypatch):
    root, frame = data
    s = _settings(root, True, **MODES["2d_mask_channel"])
    dataset = _dataset(root, frame, s, monkeypatch)
    expected = _arrays(_dataset(root, frame, replace(s, prepared_root=""), monkeypatch))
    dataset.items[MASK_IDENTITY] = ""
    _same(_arrays(dataset), expected)
    assert not _native_entries(root) and not dataset.native_missing(0)


def test_corrupt_native_entry_is_rebuilt(data, monkeypatch):
    root, frame = data
    s = _settings(root, True, **MODES["2d_mask_channel"])
    expected = _arrays(_dataset(root, frame, s, monkeypatch))
    path = _native_entries(root)[0]
    path.write_bytes(path.read_bytes()[:200])
    with pytest.warns(RuntimeWarning, match="Rebuilding corrupt MRI cache"):
        _same(_arrays(_dataset(root, frame, s, monkeypatch)), expected)


# ----------------------------------------------------------------------------- cost and concurrency
def test_a_2d_study_is_decoded_once_whatever_the_item_order(data, monkeypatch):
    root, frame = data
    calls: list[str] = []
    original = loader_module.prepare_phase
    monkeypatch.setattr(loader_module, "prepare_phase", lambda path, target: calls.append(path) or original(path, target))
    dataset = _dataset(root, frame, _settings(root, True, **MODES["2d_mask_channel"]), monkeypatch)
    for index in np.random.default_rng(0).permutation(len(dataset)):
        dataset.load_item(int(index))
    assert len(calls) == N * PHASES and len(_native_entries(root)) == len(dataset) > N


def _worker(items, settings, manifest, start) -> None:
    dataset = ImageDataset(items, settings, channels=PHASES + 1, provider=LocalFileMaskProvider(manifest))
    start.wait()
    _arrays(dataset)


def test_concurrent_jobs_and_dataloader_workers_share_the_cache(data, monkeypatch):
    root, frame = data
    options = MODES["2d_mask_channel"]
    expected = _arrays(_dataset(root, frame, _settings(root, False, **options), monkeypatch))
    dataset = _dataset(root, frame, _settings(root, True, **options), monkeypatch)
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    jobs = [context.Process(target=_worker, args=(dataset.items, dataset.s, root / "masks.csv", start))
            for _ in range(2)]
    for job in jobs:
        job.start()
    start.set()
    for job in jobs:
        job.join(120)
    assert [job.exitcode for job in jobs] == [0, 0]
    assert len(_native_entries(root)) == len(dataset)
    assert not [p for p in root.rglob(".*") if p.is_file()]           # no temp files left
    batches = [x for x, _, _ in DataLoader(dataset, batch_size=2, num_workers=2)]
    _same([x.numpy() for x in torch.cat(batches)], expected)


@pytest.mark.parametrize("options, per_study", [
    (dict(image_dim="2d", profile="general", slices_per_study=3), 3), (dict(box_mode="roi_crop"), 1),
    (dict(box_mode="dual_stream", box_local_size="8 8 4"), 1), (dict(box_mode="box_channel"), None)])
def test_prepare_warms_the_native_entries_once(tmp_path, options, per_study):
    studies = synthetic_studies(3, phases=2)
    boxes = make_annotation_boxes(studies, (16, 16, 8), seed=0)
    boxes.to_csv(tmp_path / "boxes.csv", index=False)
    write_nifti_series(tmp_path / "nifti", studies, (16, 16, 8), boxes=boxes, seed=0)
    base = {"image_root": tmp_path / "nifti", "prepared_root": tmp_path / "prep", "subtraction_root": tmp_path / "sub",
            "mri_model": "fcn", "target_size": "16 16 8", "phase_count": 2, "num_workers": 1}
    if "box_mode" in options:
        base["annotation_boxes_file"] = tmp_path / "boxes.csv"
    branch = build_image_branch(schema.resolve("train", {}, {k: str(v) for k, v in {**base, **options}.items()}),
                                num_classes=2)
    first = branch.warm_cache(studies)
    if per_study is None:                                             # box_channel never reads the native grid
        assert "native_entries_built" not in first and not _native_entries(tmp_path)
        return
    assert first["native_entries_built"] == 3 * per_study == len(_native_entries(tmp_path))
    assert branch.warm_cache(studies)["native_entries_built"] == 0


def test_warm_up_reports_a_failing_study(data, monkeypatch):
    root, frame = data
    dataset = _dataset(root, frame, _settings(root, True, image_dim="2d"), monkeypatch)
    (root / "u1_2.nii.gz").unlink()
    results = [NativeWarmup(dataset)[i] for i in range(N)]
    assert [bool(error) for _, error in results] == [False, True, False] and "s1" in results[1][1]
