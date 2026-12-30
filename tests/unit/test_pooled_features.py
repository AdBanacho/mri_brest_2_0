"""Pooled per-study image features (task P5b): mask-ROI MRI-CORE embeddings and PyRadiomics features.

Synthetic volumes, a fake encoder and a fake extractor; no weights and no PyRadiomics needed.
"""

from __future__ import annotations

import json
import os
import types

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mribreast.data.mricore import MriCoreFeaturesError, load_pooled_mricore
from mribreast.data.predictor_policy import load_policy
from mribreast.data.radiomics import RadiomicsFeaturesError, load_pooled_radiomics
from mribreast.prepare import mricore_embed as me
from mribreast.prepare import mricore_pooled as mp
from mribreast.prepare import pooled_studies as ps
from mribreast.prepare import radiomics as rad
from mribreast.prepare.cli import main as prepare_main
from mribreast.prepare.phases import phase_record

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
SHAPE = (32, 32, 16)
LEVEL = {"pre": 100.0, "p1": 200.0, "p2": 150.0}       # lesion signal: early enhancement 1.0
LESION = {2: (slice(8, 16), slice(16, 24), slice(4, 8)), 0: (slice(4, 8), slice(8, 16), slice(8, 12))}


def _save(array, path, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(path))


@pytest.fixture()
def cohort(tmp_path):
    """Duke (axial, three phases), ISPY1 (sagittal, two phases: early == late), NACT without a mask, ISPY2 on a
    different mask grid."""
    records, masks = [], []
    rng = np.random.default_rng(0)
    spec = [("DUKE", "Breast_MRI_001", "axial", 3, (0.8, 0.8, 1.5)), ("ISPY1", "ISPY1_1001", "sagittal", 2, (2.4, 1.0, 1.0)),
            ("NACT", "NACT_01", "sagittal", 2, (2.0, 1.0, 1.0)), ("ISPY2", "ISPY2_100899", "axial", 3, (1.0, 1.0, 2.0))]
    for collection, patient, plane, phases, spacing in spec:
        affine = LPS @ np.diag([*spacing, 1.0])
        lesion = LESION[0 if plane == "sagittal" else 2]
        series = []
        for name in ("pre", "p1", "p2")[:phases]:
            volume = rng.uniform(0, 120, SHAPE).astype(np.float32)
            volume[:2] = 0.0                                   # air: division safety
            volume[lesion] = LEVEL[name]
            series.append(f"{patient}.{name}")
            _save(volume, tmp_path / "nifti" / f"{series[-1]}.nii.gz", affine)
        study = f"study-{patient}"
        records.append(phase_record(patient_id=patient, study_id=study, collection=collection, source="x", series=series,
                                    times=[0, 150, 500][:phases], time_source="t", plane=plane,
                                    image_root=str(tmp_path / "nifti")))
        if collection != "NACT":
            mask = np.zeros(SHAPE, np.uint8)
            mask[lesion] = 1
            _save(mask, tmp_path / "masks" / f"{study}.nii.gz", affine if collection != "ISPY2" else LPS)
            masks.append({"patient_id": patient, "study_id": study, "series_id": series[0], "slice_id": "",
                          "path": f"masks/{study}.nii.gz", "collection": collection, "mask_origin": "expert_mama_mia"})
    masks.append({**masks[0], "patient_id": "Breast_MRI_999", "study_id": "no-record"})
    pd.DataFrame(records).to_csv(tmp_path / "phase_records.csv", index=False)
    pd.DataFrame(masks).to_csv(tmp_path / "mask_manifest.csv", index=False)
    return tmp_path


def _inputs(root):
    return ["--phase_records", str(root / "phase_records.csv"), "--mask_manifest", str(root / "mask_manifest.csv")]


# --------------------------------------------------------------------------------------------- fakes
@pytest.fixture()
def fake_encoder(monkeypatch):
    torch = pytest.importorskip("torch")

    class Encoder(torch.nn.Module):
        """256 identical channels = mean input intensity of each token (before ImageNet normalisation)."""
        calls = 0

        def forward(self, x):
            Encoder.calls += 1
            value = x[:, :1] * me.IMAGENET_STD[0] + me.IMAGENET_MEAN[0]
            return torch.nn.functional.avg_pool2d(value, me.PATCH_SIZE).repeat(1, 256, 1, 1)

    monkeypatch.setattr(me, "load_encoder", lambda *a, **k: (Encoder(), None, {"fake": True}))
    return Encoder


def _embed(root, *extra, output="feat/mricore_pooled.csv"):
    (root / "ckpt.pth").write_bytes(b"weights")
    return prepare_main(["mricore-embed", "--roi", "mask", *_inputs(root), "--mricore_repo", str(root),
                         "--checkpoint", str(root / "ckpt.pth"), "--output", str(root / output), "--layer", "neck",
                         "--image_size", "512", "--device", "cpu", *extra])


class FakeExtractor:
    version = "fake-1"

    def __init__(self):
        self.calls = []
        self.fail = set()

    def extract(self, image, mask, spacing, shape):
        self.calls.append(shape)
        if tuple(np.round(spacing, 3)) in self.fail:
            raise ValueError("too few voxels")
        roi = image[mask]
        out = {"diagnostics_Versions_Numpy": "1", "diagnostics_Image-original_Spacing": tuple(spacing)}
        if shape:
            out["original_shape_VoxelVolume"] = float(mask.sum() * np.prod(spacing))
        return {**out, "original_firstorder_Mean": np.array(roi.mean()), "original_glcm_Correlation": float("nan"),
                "original_gldm_LargeDependenceEmphasis": float(roi.max())}


@pytest.fixture()
def extractor(monkeypatch):
    fake = FakeExtractor()
    monkeypatch.setattr(rad, "make_extractor", lambda params: fake)
    return fake


def _radiomics(root, *extra, output="feat/radiomics_pooled.csv"):
    return prepare_main(["radiomics", *_inputs(root), "--output", str(root / output), *extra])


# --------------------------------------------------------------------------------------------- inputs
def test_load_studies_phase_rules_and_audit(cohort):
    studies, audit = ps.load_studies(cohort / "phase_records.csv", cohort / "mask_manifest.csv")
    assert [s.collection for s in studies] == ["DUKE", "ISPY1", "ISPY2"]
    assert {a["study_id"]: a["status"] for a in audit} == {"study-NACT_01": "no_mask", "no-record": "no_phase_record"}
    assert list(studies[0].series.values()) == ["Breast_MRI_001.pre", "Breast_MRI_001.p1", "Breast_MRI_001.p2"]
    assert studies[1].series["early"] == studies[1].series["late"]
    records = pd.read_csv(cohort / "phase_records.csv", dtype=str)
    records.loc[0, ["early_series", "late_series"]] = ["Breast_MRI_001.p2", "Breast_MRI_001.p2"]
    records.to_csv(cohort / "swapped.csv", index=False)
    assert ps.load_studies(cohort / "swapped.csv", cohort / "mask_manifest.csv")[0][0].series["early"].endswith("p2")
    by_index = ps.load_studies(cohort / "swapped.csv", cohort / "mask_manifest.csv", "index")[0][0]
    assert by_index.series["early"].endswith("p1") and by_index.phase_rule == "index"


def test_duplicate_studies_and_fold_masks_are_refused(cohort):
    records = pd.read_csv(cohort / "phase_records.csv", dtype=str)
    pd.concat([records, records.iloc[:1]]).to_csv(cohort / "dup.csv", index=False)
    with pytest.raises(ps.PooledInputError, match="duplicate studies"):
        ps.load_studies(cohort / "dup.csv", cohort / "mask_manifest.csv")
    masks = pd.read_csv(cohort / "mask_manifest.csv", dtype=str)
    pd.concat([masks, masks.iloc[:1].assign(series_id="other")]).to_csv(cohort / "m2.csv", index=False)
    with pytest.raises(ps.PooledInputError, match="several masks"):
        ps.load_studies(cohort / "phase_records.csv", cohort / "m2.csv")
    masks.assign(fold="1").to_csv(cohort / "m3.csv", index=False)
    with pytest.raises(ps.PooledInputError, match="fold-agnostic"):
        ps.load_studies(cohort / "phase_records.csv", cohort / "m3.csv")


def test_enhancement_never_divides_by_zero():
    pre = np.array([0.0, -5.0, 1e-9, 100.0, 50.0])
    post = np.array([10.0, 0.0, 1e6, 200.0, 25.0])
    out = ps.enhancement(pre, post, 200.0, clip=(-1.0, 5.0))      # floor = 10
    assert np.isfinite(out).all()
    assert out.tolist() == pytest.approx([1.0, 0.5, 5.0, 1.0, -0.5])
    with pytest.raises(ValueError, match="no usable intensity range"):
        ps.pre_scale(np.zeros((4, 4, 4)))


# --------------------------------------------------------------------------------------------- embeddings
def test_mask_roi_slices_and_orientation():
    mask = np.zeros((4, 6, 8), bool)
    mask[1, 2, 5] = mask[3, 2, 5] = True
    assert mp.lesion_slices(mask, 0, 16) == [1, 3]                 # a gap is not filled
    assert mp.lesion_slices(mask, 2, 16) == [5]
    assert mp.lesion_slices(np.ones((40, 2, 2), bool), 0, 4) == [0, 13, 26, 39]
    volume = np.arange(4 * 6 * 8).reshape(4, 6, 8)
    np.testing.assert_array_equal(mp.plane_image(volume, 2, 5, False), volume[:, :, 5].T)   # as in the box mode
    sagittal = mp.plane_image(volume, 0, 1, True)
    assert sagittal.shape == (8, 6) and sagittal[0, 0] == volume[1, 0, 7]                   # head at the top


def test_pooled_embeddings_pool_the_mask_per_phase(cohort, fake_encoder):
    assert _embed(cohort, "--intensity", "pre_contrast") == 0
    frame = load_pooled_mricore(cohort / "feat/mricore_pooled.csv")
    assert frame["study_id"].tolist() == ["study-Breast_MRI_001", "study-ISPY1_1001"]
    assert list(frame.columns[:3]) == ["patient_id", "study_id", "collection"] and frame.shape[1] == 3 + 4 * 256
    features = [c for c in frame.columns if c.startswith("mricore_")]
    assert features[0] == "mricore_pre_000" and [f.split("_")[1] for f in features[::256]] == ["pre", "early", "late", "enh"]
    assert set(load_policy().check(features).values()) == {"mricore"}
    for row, collection in zip(frame.to_dict("records"), ("DUKE", "ISPY1")):
        assert row["collection"] == collection
        uid = row["patient_id"]
        low, high = np.percentile(nib.load(str(cohort / f"nifti/{uid}.pre.nii.gz")).get_fdata(), [0.5, 99.5])
        assert row["mricore_pre_000"] == pytest.approx((100 - low) / (high - low), abs=0.06)   # lesion only (edges are blurred by the resize)
        assert row["mricore_early_000"] == pytest.approx(1.0, abs=0.06)                        # clipped to the pre range
        assert row["mricore_enh_000"] == pytest.approx(1 / 3, abs=0.06)                        # 100 % of the 0-300 % window
    audit = pd.read_csv(cohort / "feat/mricore_pooled_audit.csv").set_index("study_id")
    assert audit["status"].to_dict() == {"study-Breast_MRI_001": "ok", "study-ISPY1_1001": "ok", "study-ISPY2_100899": "failed",
                                         "study-NACT_01": "no_mask", "no-record": "no_phase_record"}
    assert "grid" in audit.loc["study-ISPY2_100899", "detail"]
    assert audit.loc["study-Breast_MRI_001", ["slice_axis", "n_slices"]].tolist() == [2, 4]
    assert audit.loc["study-ISPY1_1001", ["slice_axis", "n_slices"]].tolist() == [0, 4]
    assert audit.loc["study-Breast_MRI_001", "early_clipped_fraction"] == 1.0
    manifest = json.loads((cohort / "feat/mricore_pooled_provenance.json").read_text())
    assert manifest["counts"]["DUKE:ok"] == 1 and manifest["settings"]["intensity"] == "pre_contrast"
    assert _embed(cohort) == 0                                      # the study setting is the default
    assert json.loads((cohort / "feat/mricore_pooled_provenance.json").read_text())["settings"]["intensity"] == "per_slice"


def test_per_slice_scaling_is_the_min_max_of_each_slice(cohort, fake_encoder):
    """The lesion is the brightest part of the early slice: 1 without clipping; pre and enhancement stay below it."""
    assert _embed(cohort) == 0
    frame = load_pooled_mricore(cohort / "feat/mricore_pooled.csv").set_index("patient_id")
    audit = pd.read_csv(cohort / "feat/mricore_pooled_audit.csv").set_index("study_id")
    assert audit.loc["study-Breast_MRI_001", "early_clipped_fraction"] == 0.0
    uid = "Breast_MRI_001"
    mask = np.asarray(nib.load(str(cohort / f"masks/study-{uid}.nii.gz")).dataobj) > 0
    for phase, series in (("pre", "pre"), ("early", "p1"), ("late", "p2")):
        volume = nib.load(str(cohort / f"nifti/{uid}.{series}.nii.gz")).get_fdata()
        expected = [((volume[:, :, k][mask[:, :, k]] - volume[:, :, k].min()) / np.ptp(volume[:, :, k])).mean()
                    for k in np.flatnonzero(mask.any(axis=(0, 1)))]
        assert frame.loc[uid, f"mricore_{phase}_000"] == pytest.approx(np.mean(expected), abs=0.06)


def test_segmenter_training_sets_are_recorded_and_reach_the_cohort_notes(cohort, fake_encoder):
    from mribreast.data.pooled import _feature_mask_note

    masks = pd.read_csv(cohort / "mask_manifest.csv", dtype=str, keep_default_na=False)
    masks["known_overlap"], masks["model_id"] = "trained on ISPY1", "seg-x"
    masks.to_csv(cohort / "mask_manifest.csv", index=False)
    assert _embed(cohort) == 0
    manifest = json.loads((cohort / "feat/mricore_pooled_provenance.json").read_text())
    assert manifest["mask_origins"] == {"expert_mama_mia": {"studies": len(masks), "model_id": ["seg-x"],
                                                            "known_overlap": ["trained on ISPY1"]}}
    assert "trained on ISPY1" in _feature_mask_note(str(cohort / "feat/mricore_pooled.csv"))
    assert "not recorded" in _feature_mask_note(str(cohort / "elsewhere.csv"))


def test_embeddings_early_equals_late_and_resume(cohort, fake_encoder):
    fake_encoder.calls = 0
    assert _embed(cohort) == 0
    assert fake_encoder.calls == 4 + 3                              # one batch per phase; early == late encoded once
    first = (cohort / "feat/mricore_pooled.csv").read_bytes()
    frame = load_pooled_mricore(cohort / "feat/mricore_pooled.csv").set_index("study_id")
    assert frame.loc["study-ISPY1_1001", "mricore_late_000"] == frame.loc["study-ISPY1_1001", "mricore_early_000"]
    assert frame.loc["study-Breast_MRI_001", "mricore_enh_000"] != frame.loc["study-Breast_MRI_001", "mricore_late_000"]
    assert _embed(cohort) == 0 and fake_encoder.calls == 7           # everything from the cache
    assert (cohort / "feat/mricore_pooled.csv").read_bytes() == first
    mask = cohort / "masks/study-ISPY1_1001.nii.gz"                 # a new mask recomputes that study only
    os.utime(mask, ns=(os.stat(mask).st_atime_ns, os.stat(mask).st_mtime_ns + 10**9))
    assert _embed(cohort) == 0 and fake_encoder.calls == 10
    assert _embed(cohort, "--intensity", "pre_contrast") == 0 and fake_encoder.calls == 17      # other settings key


def test_embedding_options_and_limit(cohort, fake_encoder):
    with pytest.raises(SystemExit, match="--pool"):
        _embed(cohort, "--pool", "both")
    with pytest.raises(SystemExit, match="image root"):
        _embed(cohort, output="nifti/x.csv")
    with pytest.raises(SystemExit, match="--phase_records, --mask_manifest"):
        prepare_main(["mricore-embed", "--roi", "mask", "--mricore_repo", "r", "--checkpoint", "c", "--output", "o"])
    assert _embed(cohort, "--limit", "1") == 0
    assert (cohort / "feat/mricore_pooled_limit1.csv").is_file() and not (cohort / "feat/mricore_pooled.csv").exists()


def test_duke_box_mode_is_unchanged(tmp_path):
    parser = __import__("argparse").ArgumentParser()
    me.add_parser(parser.add_subparsers())
    argv = ("mricore-embed --clinical_features_file c --metadata_file m --image_root i --annotation_boxes_file b "
            "--output o.csv --mricore_repo r --checkpoint k").split()
    args = parser.parse_args(argv)
    assert args.roi == "box"
    assert me.cache_key("sha256:abc", vars(args)) == "59350088571e9c48"      # pinned before --roi mask existed
    recorded = {k for k in vars(args) if k != "func" and k not in me.MASK_ARGS}
    assert recorded == {"annotation_boxes_file", "batch_size", "box_convention", "cache_dir", "checkpoint",
                        "clinical_features_file", "device", "image_root", "image_size", "layer", "limit", "max_slices",
                        "metadata_file", "mricore_repo", "output", "phase", "phase_count", "pool", "profile",
                        "roi_margin", "subtract_phase"}
    with pytest.raises(SystemExit, match="--clinical_features_file"):
        me.run(types.SimpleNamespace(**{**vars(args), "clinical_features_file": None}))
    with pytest.raises(SystemExit, match="need --roi mask"):
        me.run(types.SimpleNamespace(**{**vars(args), "shard": "0/2"}))


# --------------------------------------------------------------------------------------------- radiomics
def test_radiomics_columns_values_and_manifest(cohort, extractor):
    assert _radiomics(cohort) == 0
    text = (cohort / "feat/radiomics_pooled.csv").read_text()
    assert "diagnostics" not in text
    frame = load_pooled_radiomics(cohort / "feat/radiomics_pooled.csv")
    features = [c for c in frame.columns if c.startswith("radiomics_")]
    assert features == ["radiomics_shape_VoxelVolume"] + [
        f"radiomics_{p}_{f}" for p in ("pre", "early", "late", "enh")
        for f in ("firstorder_Mean", "glcm_Correlation", "gldm_LargeDependenceEmphasis")]
    assert set(load_policy(packaged="allowed_predictors_v2.json").check(features).values()) == {"radiomics_pooled"}
    duke, ispy1 = frame.to_dict("records")
    assert duke["radiomics_shape_VoxelVolume"] == pytest.approx(8 * 8 * 4 * 0.8 * 0.8 * 1.5)
    low, high = np.percentile(nib.load(str(cohort / "nifti/Breast_MRI_001.pre.nii.gz")).get_fdata(), [0.5, 99.5])
    for phase, level in (("pre", 100), ("early", 200), ("late", 150)):       # one scale (pre-contrast), not clipped
        assert duke[f"radiomics_{phase}_firstorder_Mean"] == pytest.approx(100 * (level - low) / (high - low), rel=1e-4)
    assert duke["radiomics_enh_firstorder_Mean"] == pytest.approx(100.0, rel=1e-5)      # percent enhancement
    assert ispy1["radiomics_late_firstorder_Mean"] == ispy1["radiomics_early_firstorder_Mean"]
    assert np.isnan(duke["radiomics_pre_glcm_Correlation"])
    assert extractor.calls == [True, False, False, False, True, False, False]            # shape once; late reused
    params, digest = rad.load_params()
    manifest = json.loads((cohort / "feat/radiomics_pooled_manifest.json").read_text())
    assert manifest["params"]["sha256"] == digest and manifest["params"]["version"] == params["version"]
    assert manifest["params"]["content"]["pyradiomics"]["setting"]["binWidth"] == 5
    assert manifest["same_early_late"] == 1


def test_radiomics_shards_fill_the_cache_then_assemble(cohort, extractor):
    assert _radiomics(cohort, "--shard", "0/2") == 0                 # Duke + the ISPY2 grid failure
    assert not (cohort / "feat/radiomics_pooled.csv").exists()
    assert _radiomics(cohort, "--shard", "1/2") == 0
    calls = len(extractor.calls)
    shards = sorted((cohort / "feat/radiomics_pooled_shards").glob("*.csv"))
    assert [p.name for p in shards] == ["shard_000_of_002_audit.csv", "shard_001_of_002_audit.csv"]
    assert [s for p in shards for s in pd.read_csv(p)["study_id"]] == ["study-Breast_MRI_001", "study-ISPY2_100899",
                                                                       "study-ISPY1_1001"]
    assert _radiomics(cohort) == 0 and len(extractor.calls) == calls   # assembled from the cache
    sharded = (cohort / "feat/radiomics_pooled.csv").read_bytes()
    assert _radiomics(cohort, output="single/radiomics_pooled.csv") == 0
    assert (cohort / "single/radiomics_pooled.csv").read_bytes() == sharded
    for bad in ("2/2", "x", "-1/2"):
        with pytest.raises(SystemExit):
            ps.parse_shard(bad)


def test_radiomics_failure_is_audited_and_retried(cohort, extractor):
    extractor.fail = {(2.4, 1.0, 1.0)}
    assert _radiomics(cohort) == 0
    audit = pd.read_csv(cohort / "feat/radiomics_pooled_audit.csv").set_index("study_id")
    assert audit.loc["study-ISPY1_1001", "status"] == "failed" and "too few voxels" in audit.loc["study-ISPY1_1001", "detail"]
    assert len(load_pooled_radiomics(cohort / "feat/radiomics_pooled.csv")) == 1
    extractor.fail = set()
    assert _radiomics(cohort) == 0
    assert len(load_pooled_radiomics(cohort / "feat/radiomics_pooled.csv")) == 2


@pytest.mark.parametrize("percentile", ["10Percentile", "90Percentile"])
def test_radiomics_percentile_features_are_accepted(percentile):
    """PyRadiomics names these two first-order features with a leading digit."""
    assert rad.rename_features({f"original_firstorder_{percentile}": 1.5}, "early") == {
        f"radiomics_early_firstorder_{percentile}": 1.5}


def test_radiomics_unexpected_output_and_params(tmp_path):
    assert rad.rename_features({"diagnostics_x": 1, "original_glcm_Contrast": 2}, "enh") == {"radiomics_enh_glcm_Contrast": 2.0}
    for name in ("wavelet-LLL_glcm_Contrast", "original_spacing_X", "collection"):
        with pytest.raises(RuntimeError, match="unexpected PyRadiomics output"):
            rad.rename_features({name: 1.0}, "pre")
    params, digest = rad.load_params()
    setting = params["pyradiomics"]["setting"]
    assert setting["binWidth"] == 5 and setting["resampledPixelSpacing"] == [1, 1, 1] and setting["normalize"] is False
    assert digest == "sha256:75eb9aaa40ff925c02e8ed03aa7b334e8bde8f20ce208abab0f7d8afa59aa8ef"  # a change needs a new version file
    (tmp_path / "crlf.json").write_bytes(rad.PARAMS_FILE.read_bytes().replace(b"\n", b"\r\n"))
    assert rad.load_params(tmp_path / "crlf.json")[1] == digest
    params["pyradiomics"]["setting"]["binCount"] = 32
    (tmp_path / "bad.json").write_text(json.dumps(params))
    with pytest.raises(ValueError, match="binWidth"):
        rad.load_params(tmp_path / "bad.json")


def test_real_pyradiomics_accepts_the_parameter_file():
    pytest.importorskip("radiomics")
    params, _ = rad.load_params()
    mask = np.zeros((24, 24, 12), bool)
    mask[8:16, 8:16, 4:8] = True
    volume = np.random.default_rng(0).uniform(0, 100, mask.shape).astype(np.float32)
    names = rad.rename_features(rad.make_extractor(params).extract(volume, mask, (0.8, 0.8, 2.0), True), "pre")
    assert "radiomics_shape_MeshVolume" in names and "radiomics_pre_glcm_Contrast" in names and len(names) > 100


# --------------------------------------------------------------------------------------------- loaders
@pytest.mark.parametrize("load, error, good, provenance", [
    (load_pooled_mricore, MriCoreFeaturesError, "mricore_pre_000", ["mricore_roi_000", "mricore_pre_spacing", "n_slices"]),
    (load_pooled_radiomics, RadiomicsFeaturesError, "radiomics_enh_glcm_Contrast",
     ["radiomics_collection", "radiomics_early_time_s", "radiomics_plane", "diagnostics_Versions_Numpy", "scanner"])])
def test_loaders_accept_only_ids_and_whitelisted_features(tmp_path, load, error, good, provenance):
    base = pd.DataFrame({"patient_id": ["ISPY1_1", "ISPY1_2"], "study_id": ["001", "002"], "collection": "ISPY1", good: [0.5, 1.5]})
    path = tmp_path / "f.csv"

    def write(frame):
        frame.to_csv(path, index=False)
        return path

    frame = load(write(base))
    assert list(frame.columns) == ["patient_id", "study_id", "collection", good] and frame["study_id"].tolist() == ["001", "002"]
    with pytest.raises(error, match="duplicate studies"):
        load(write(base.assign(study_id="001")))
    for column in provenance:
        with pytest.raises(error, match="unexpected columns"):
            load(write(base.assign(**{column: 1.0})))
    for value in (np.inf, "high"):
        with pytest.raises(error, match="non-numeric or non-finite"):
            load(write(base.assign(**{good: [0.5, value]})))
    with pytest.raises(error, match="lacks columns"):
        load(write(base.drop(columns="collection")))
    with pytest.raises(error, match="no feature columns"):
        load(write(base.drop(columns=good)))
