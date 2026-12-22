"""RAM of the MRI-CORE paths (docs/segmentation-mri-core.md §7): mask records do not own voxels, the item audit
keeps summaries, the segmentation rerun checks the box, and the embedding job resumes from a per-study cache.

Small synthetic arrays only; no MRI-CORE weights needed.
"""

from __future__ import annotations

import gc
import json
import os
import pickle
import tracemalloc
import types

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mribreast.contracts import ImageKey
from mribreast.imaging.datasets import ImageDataset, ItemBuilder
from mribreast.imaging.masks import audit_frame
from mribreast.imaging.masks.local import LazyMaskRecord, LocalFileMaskProvider, load_mask_array, narrow_codes
from mribreast.imaging.settings import ImagingSettings
from mribreast.synthetic.imaging import synthetic_studies, write_masks, write_nifti_series

SHAPE = (48, 40, 24)          # 46 080 voxels: int64 masks would be 369 kB each


@pytest.fixture()
def cohort(tmp_path):
    def make(n: int):
        root = tmp_path / f"n{n}"
        studies = synthetic_studies(n, phases=1)
        write_nifti_series(root / "nifti", studies, SHAPE, seed=0)
        manifest = write_masks(root / "masks", studies, image_root=root / "nifti", seed=0, n_missing=0, n_empty=0)
        return root, studies, manifest
    return make


def _settings(root, mode: str, selection: str) -> ImagingSettings:
    return ImagingSettings(image_dim="2d", image_root=str(root / "nifti"), phase_count=1, target_size_2d=(16, 16),
                           slice_axis=2, slice_selection=selection, slices_per_study=2, mask_mode=mode,
                           mask_kind="predicted", mask_missing_policy="drop", mask_empty_policy="full_image")


# ------------------------------------------------------------------------------------------- provider
def test_records_do_not_own_voxels_and_cache_is_bounded(cohort):
    root, studies, manifest = cohort(6)
    provider = LocalFileMaskProvider(manifest, slice_axis=2, cache_size=2)
    records = [provider.get(ImageKey(r.patient_id, r.study_id, r.series_uids[0], "")) for r in studies.itertuples()]
    assert all(isinstance(r, LazyMaskRecord) and "array" not in vars(r) for r in records)
    assert len(provider._cache) == 2 and provider._cache.loads == 6
    first = records[0].array                            # evicted -> decoded again, same voxels
    reference = np.asanyarray(nib.load(provider.frame.loc[0, "path"]).dataobj)
    np.testing.assert_array_equal(first, reference)
    assert first.dtype == np.uint8 and not first.flags.writeable
    assert records[0].present_codes() == (0, 1)
    assert provider._cache.nbytes() <= 2 * first.nbytes
    # repeated access of the same study (item checks in the dataset) hits the cache
    loads = provider._cache.loads
    for _ in range(5):
        assert records[0].array is records[0].array
    assert provider._cache.loads == loads
    # DataLoader workers get the manifest, not decoded volumes
    clone = pickle.loads(pickle.dumps(provider))
    assert len(clone._cache) == 0 and len(pickle.dumps(provider)) < first.nbytes
    np.testing.assert_array_equal(clone.get(records[1].key).array, records[1].array)


def test_narrow_codes_and_float_nifti(tmp_path):
    assert narrow_codes(np.array([0, 1, 2], np.int64)).dtype == np.uint8
    assert narrow_codes(np.array([0, 300])).dtype == np.int16
    assert narrow_codes(np.array([-1, 1])).dtype == np.int16
    assert narrow_codes(np.array([0.0, 0.9999, 2.0001], np.float32)).tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        narrow_codes(np.array([0.0, np.nan]))
    mask = np.zeros((4, 5, 3), np.float32)
    mask[1:3, 2:4, 1] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), str(tmp_path / "m.nii.gz"))
    out = load_mask_array(str(tmp_path / "m.nii.gz"))
    assert out.dtype == np.uint8 and out.sum() == 4


def test_fingerprint_is_cached_and_follows_file_changes(cohort):
    root, studies, manifest = cohort(1)
    provider = LocalFileMaskProvider(manifest)
    row = studies.iloc[0]
    key = ImageKey(row.patient_id, row.study_id, row.series_uids[0], "")
    first = provider.get(key).fingerprint
    assert provider.get(key).fingerprint == first and len(provider._fingerprints) == 1
    path = provider.frame.loc[0, "path"]
    image = nib.load(path)
    data = np.asanyarray(image.dataobj).copy()
    data[0, 0, 0] = 1
    nib.save(nib.Nifti1Image(data, image.affine), path)
    os.utime(path, ns=(os.stat(path).st_atime_ns, os.stat(path).st_mtime_ns + 10_000_000))
    changed = provider.get(key)
    assert changed.fingerprint != first and changed.array[0, 0, 0] == 1


# --------------------------------------------------------------------------- item tables and audit (C02/C03)
@pytest.mark.parametrize("mode, selection", [("roi_crop", "mask_max_area"), ("mask_channel", "mask_all")])
def test_item_table_memory_does_not_grow_with_cohort(cohort, mode, selection):
    def retained(n: int) -> tuple[int, object]:
        root, studies, manifest = cohort(n)
        provider = LocalFileMaskProvider(manifest, slice_axis=2)
        builder = ItemBuilder(_settings(root, mode, selection), provider, None)
        gc.collect()
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        table = builder.build(studies, fold=None)
        gc.collect()
        after = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        return after - before, (table, provider, root)

    small, _ = retained(3)
    large, (table, provider, root) = retained(15)
    int64_mask = int(np.prod(SHAPE)) * 8
    # Before the fix every decision held its study's int64 volume: +12 studies = +4.4 MB retained.
    assert large - small < int64_mask, f"retained grew by {large - small} bytes for 12 more studies"
    records = {id(d.record): d.record for d in table.decisions if d.record is not None}
    assert records and all("array" not in vars(r) for r in records.values())
    audit = audit_frame(table.decisions)
    volume_rows = audit[audit["purpose"] == "slice_selection"]
    assert (volume_rows["roi_voxels"].astype(int) > 0).all()
    assert volume_rows["roi_bbox"].str.count(":").eq(3).all()
    # items still load from the (read-only) cached voxels
    settings = _settings(root, mode, selection)
    dataset = ImageDataset(table.items, settings, channels=2 if mode == "mask_channel" else 1, provider=provider)
    for index in range(min(4, len(dataset))):
        assert dataset.load_item(index).shape[1:] == (16, 16)


# ------------------------------------------------------------------------------------------ segmentation
def test_segmentation_rerun_resegments_a_study_whose_box_changed(tmp_path):
    from mribreast.imaging.annotations import AnnotationBoxes, load_annotation_boxes
    from mribreast.prepare.segmentation import pipeline
    from mribreast.synthetic.dataset import make_synthetic_dataset
    from tests.fakes import FakeSliceSegmenter

    info = make_synthetic_dataset(tmp_path / "data", n_patients=12, seed=5, shape=(20, 18, 8), size_2d=(24, 24),
                                  images_per_study=1)
    studies = info["studies"]
    boxes = load_annotation_boxes(info["annotation_boxes_file"])
    out = tmp_path / "seg"
    pipeline.run_nifti(studies, boxes, info["image_root"], FakeSliceSegmenter(), out, log=lambda _m: None)
    qc = pd.read_csv(out / "segmentation_qc.csv")
    done = qc[qc.status == "segmented"]
    target = done.iloc[0]
    patient = str(target.patient_id)
    (a0, a1, a2), (b0, b1, b2) = boxes[patient]
    moved = AnnotationBoxes(boxes, boxes.convention)
    moved[patient] = ((a0, a1, a2), (b0, b1, max(a2 + 1, b2 - 1)))
    sidecar = out / "masks" / f"{pipeline.safe_name(target.study_id)}.json"
    stored = json.loads(sidecar.read_text())
    stored.pop("series_uids")                         # sidecars from before this change: still reusable
    sidecar.write_text(json.dumps(stored))
    second = FakeSliceSegmenter()
    pipeline.run_nifti(studies, moved, info["image_root"], second, out, log=lambda _m: None)
    qc2 = pd.read_csv(out / "segmentation_qc.csv").set_index("study_id")
    assert not bool(qc2.loc[target.study_id, "reused"])
    others = [s for s in done.study_id if s != target.study_id]
    assert qc2.loc[others, "reused"].astype(bool).all()


# ------------------------------------------------------------------------------------------- embeddings
def test_embedding_cache_resumes_and_detects_changed_inputs(tmp_path):
    torch = pytest.importorskip("torch")
    from mribreast.prepare import mricore_embed as me

    class Pool(torch.nn.Module):
        calls = 0

        def forward(self, x):
            Pool.calls += 1
            return torch.nn.functional.avg_pool2d(x[:, :1], 16)

    studies = synthetic_studies(3, phases=2)
    write_nifti_series(tmp_path / "nifti", studies, (32, 32, 6), seed=0)
    frame = studies.assign(series_uids=studies["series_uids"].map("|".join))[["patient_id", "study_id", "series_uids"]]
    args = types.SimpleNamespace(phase=1, subtract_phase=0, pool="global", layer="neck", image_size=32,
                                 max_slices=4, roi_margin=0.1, batch_size=2)
    columns = me.feature_columns("global", 1)

    def run(cache):
        return me.embed_studies(frame, {}, {}, tmp_path / "nifti", args, encoder=Pool(), final_norm=None,
                                columns=columns, device="cpu", cache=cache)

    key = me.cache_key("sha256:x", vars(args))
    assert key != me.cache_key("sha256:x", {**vars(args), "max_slices": 8})
    assert key == me.cache_key("sha256:x", {**vars(args), "batch_size": 64})
    first, audit = run(me.EmbeddingCache(tmp_path / "cache", key))
    assert len(first) == 3 and all(a["status"] == "ok" for a in audit) and Pool.calls > 0
    Pool.calls = 0
    cache = me.EmbeddingCache(tmp_path / "cache", key)
    again, audit = run(cache)
    assert Pool.calls == 0 and cache.hits == 3 and all("(cached)" in a["detail"] for a in audit)
    pd.testing.assert_frame_equal(first, again)
    uid = studies.iloc[0]["series_uids"][1]
    path = tmp_path / "nifti" / f"{uid}.nii.gz"
    os.utime(path, ns=(os.stat(path).st_atime_ns, os.stat(path).st_mtime_ns + 10_000_000))
    cache = me.EmbeddingCache(tmp_path / "cache", key)
    run(cache)
    assert cache.hits == 2 and cache.writes == 1


def test_lazy_record_supports_dataclasses_replace(cohort):
    import dataclasses

    root, studies, manifest = cohort(1)
    row = studies.iloc[0]
    record = LocalFileMaskProvider(manifest).get(ImageKey(row.patient_id, row.study_id, row.series_uids[0], ""))
    empty = dataclasses.replace(record, array=np.zeros((0,), np.uint8))
    assert empty.array.size == 0 and empty.key == record.key and empty.fingerprint == record.fingerprint
    assert record.array.shape == SHAPE
