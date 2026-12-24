"""MAMA-MIA import/mapping job with a fake Synapse client (no network, no credentials)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from mribreast.prepare import cli, mama_mia


class FakeSynapse:
    def __init__(self, table: pd.DataFrame):
        self.table, self.calls = table, []

    def get(self, entity, downloadLocation=None):  # noqa: N803
        self.calls.append((entity, downloadLocation))
        path = f"{downloadLocation}/mama_mia_dataset_info.csv"
        self.table.to_csv(path, index=False)
        return SimpleNamespace(path=path)


@pytest.fixture()
def inputs(tmp_path):
    duke = pd.DataFrame({"Patient ID": ["P1", "P1", "P2", "P3", "P3"],
                         "Study Instance UID": ["S1", "S1", "S2", "S3", "S3"],
                         "Series Instance UID": ["u1", "u2", "u3", "u4", "u5"]})
    duke.to_csv(tmp_path / "meta.csv", index=False)
    pd.DataFrame({"patient_id": ["P1", "P2", "P3"], "oncotype_score": [10, None, 40]}).to_csv(
        tmp_path / "clinical.csv", index=False)
    mama = pd.DataFrame({"patient_id": ["DUKE_001", "DUKE_002", "ISPY_1"], "tcia_series_uid": [" u2", "u3", "zz"],
                         "dataset": ["DUKE", "DUKE", "ISPY1"]})
    return tmp_path, mama


def test_download_uses_injected_client(tmp_path, inputs):
    _, mama = inputs
    client = FakeSynapse(mama)
    path = mama_mia.download_resource(client, tmp_path / "res")
    assert client.calls == [(mama_mia.LEGACY_ENTITY_ID, str(tmp_path / "res"))]
    table = mama_mia.read_mama_mia_table(path)
    assert table["series_uid"].tolist() == ["u2", "u3", "zz"]


@pytest.fixture()
def synapse_module(monkeypatch):
    """A fake ``synapseclient`` whose client lets ``[cache] location`` of ~/.synapseConfig win, like 4.15.0."""
    made = []

    class Synapse:
        def __init__(self, cache_root_dir="~/.synapseCache"):
            self.cache = SimpleNamespace(cache_root_dir="~/from-config")
            self.asked, self.token = cache_root_dir, None
            made.append(self)

        def login(self, authToken, silent):  # noqa: N803
            self.token = authToken

    monkeypatch.setitem(sys.modules, "synapseclient", SimpleNamespace(Synapse=Synapse))
    return made


def test_synapse_cache_is_beside_the_destination_not_in_home(tmp_path, synapse_module, monkeypatch, capsys):
    monkeypatch.setenv("SYNAPSE", "tok-SECRET")
    expected = str(tmp_path / ".synapseCache")
    assert str(mama_mia.synapse_cache_dir(tmp_path / "raw")) == expected
    mama_mia.make_synapse_client(cache_dir=mama_mia.synapse_cache_dir(tmp_path / "raw"))
    (client,) = synapse_module
    assert client.asked == client.cache.cache_root_dir == expected and client.token == "tok-SECRET"
    with pytest.raises(TypeError):
        mama_mia.make_synapse_client()                  # no silent fallback to ~/.synapseCache
    # both commands that build the real client use it
    monkeypatch.setattr(mama_mia, "synapse_plan", lambda *a, **k: pd.DataFrame({"syn_id": ["s"], "path": ["t.csv"]}))
    monkeypatch.setattr(mama_mia, "fetch_synapse", lambda client, dest, plan, log: plan.assign(status="downloaded"))
    assert mama_mia.main(["mama-mia-fetch", "--source", "synapse", "--dest", str(tmp_path / "raw")]) == 0
    monkeypatch.setattr(mama_mia, "download_resource", lambda client, dest, entity: dest)
    assert cli.main(["mama-mia-download", "--dest", str(tmp_path / "raw")]) == 0
    assert [c.cache.cache_root_dir for c in synapse_module] == [expected] * 3
    assert "tok-SECRET" not in capsys.readouterr().out
    assert not any(b"tok-SECRET" in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_mapping_reproduces_legacy_intersection(inputs):
    tmp_path, mama = inputs
    mama_path = tmp_path / "mama.csv"
    mama.to_csv(mama_path, index=False)
    from mribreast.prepare.nbia import read_nbia_metadata, read_outcome_patients

    duke = read_nbia_metadata(tmp_path / "meta.csv")
    outcome = read_outcome_patients(tmp_path / "clinical.csv")
    table = mama_mia.read_mama_mia_table(mama_path)
    mapping, summary = mama_mia.map_to_duke(table, duke, outcome, keep_columns=["dataset"])
    # legacy: len(set(duke series of patients with numeric score) & set(mama uids))
    legacy = len(set(duke.loc[duke.patient_id.isin(outcome), "series_uid"]) & set(table["series_uid"]))
    assert summary["legacy_intersection"] == legacy == 1
    assert summary == {"duke_series": 5, "mama_mia_series": 3, "mama_mia_series_in_duke": 2,
                       "mama_mia_series_not_in_duke": 1, "duke_patients_with_mama_mia": 2,
                       "legacy_intersection": 1, "outcome_patients_with_mama_mia": 1}
    assert mapping.loc[mapping.series_uid == "u2", "dataset"].item() == "DUKE"
    assert list(mapping.columns[:5]) == list(mama_mia.MAPPING_COLUMNS)


def test_duplicates_and_missing_column_rejected(tmp_path):
    pd.DataFrame({"tcia_series_uid": ["a", "a"]}).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        mama_mia.read_mama_mia_table(tmp_path / "dup.csv")
    pd.DataFrame({"uid": ["a"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="tcia_series_uid"):
        mama_mia.read_mama_mia_table(tmp_path / "bad.csv")


def test_cli_map(inputs):
    tmp_path, mama = inputs
    mama.to_csv(tmp_path / "mama.csv", index=False)
    rc = cli.main(["mama-mia-map", "--table", str(tmp_path / "mama.csv"), "--metadata_file", str(tmp_path / "meta.csv"),
                   "--clinical_features_file", str(tmp_path / "clinical.csv"), "--output_dir", str(tmp_path / "out")])
    assert rc == 0
    summary = json.loads((tmp_path / "out" / "mama_mia_summary.json").read_text(encoding="utf-8"))
    assert summary["legacy_intersection"] == 1
    assert len(pd.read_csv(tmp_path / "out" / "mama_mia_duke_mapping.csv")) == 5


def test_cli_nbia_dry_run(inputs, capsys):
    tmp_path, _ = inputs
    rc = cli.main(["nbia-download", "--metadata_file", str(tmp_path / "meta.csv"), "--clinical_features_file",
                   str(tmp_path / "clinical.csv"), "--cohort", "outcome", "--dest", str(tmp_path / "dl"), "--dry_run"])
    assert rc == 0 and "2 studies (cohort=outcome)" in capsys.readouterr().out
    assert not (tmp_path / "dl").exists()
    assert cli.main(["nbia-download", "--metadata_file", str(tmp_path / "meta.csv"), "--dest", "x"]) == 2


# =====================================================================================================
# Current layout: fetch / convert / box check (TC-D-MAMA-xx).  Offline: fake HTTP, fake Synapse,
# synthetic NIfTI.  No network, no credentials, no real images.
# =====================================================================================================
import gzip  # noqa: E402
import io  # noqa: E402
import urllib.error  # noqa: E402
import zipfile  # noqa: E402

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402


class FakeResponse:
    def __init__(self, data: bytes, status: int = 200, headers=None, url: str = ""):
        self._buffer, self.status, self.headers, self._url = io.BytesIO(data), status, headers or {}, url

    def read(self, n=-1):
        return self._buffer.read(n)

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeServer:
    """Serves byte blobs by URL with HTTP Range support and records every request."""

    def __init__(self, blobs, *, honour_range=True, fail_after=None):
        self.blobs, self.honour_range, self.fail_after, self.requests = blobs, honour_range, fail_after, []

    def __call__(self, url, headers):
        self.requests.append((url, dict(headers)))
        data = self.blobs[url]
        rng = headers.get("Range")
        if rng and self.honour_range:
            start, _, end = rng.removeprefix("bytes=").partition("-")
            start = int(start)
            if start >= len(data):
                raise urllib.error.HTTPError(url, 416, "range", {}, None)
            end = int(end) if end else len(data) - 1
            return FakeResponse(data[start:end + 1], 206, {"Content-Range": f"bytes {start}-{end}/{len(data)}"}, url)
        body = data if self.fail_after is None else data[:self.fail_after]
        return FakeResponse(body, 200, {}, url)


def test_mama01_http_download_resumes_and_publishes_atomically(tmp_path):
    payload = bytes(range(256)) * 40
    server = FakeServer({"u": payload})
    dest = tmp_path / "f.bin"
    (tmp_path / "f.bin.part").write_bytes(payload[:1000])      # interrupted earlier run
    mama_mia.http_download("u", dest, opener=server, chunk=97)
    assert dest.read_bytes() == payload and not (tmp_path / "f.bin.part").exists()
    assert server.requests[-1][1] == {"Range": "bytes=1000-"}
    mama_mia.http_download("u", dest, opener=server)            # complete file: no new request
    assert len(server.requests) == 1
    # server without Range support: restart from zero instead of appending garbage
    dest2 = tmp_path / "g.bin"
    (tmp_path / "g.bin.part").write_bytes(b"junk")
    mama_mia.http_download("u", dest2, opener=FakeServer({"u": payload}, honour_range=False))
    assert dest2.read_bytes() == payload
    # partial file already complete: 416 -> published as is
    dest3 = tmp_path / "h.bin"
    (tmp_path / "h.bin.part").write_bytes(payload)
    mama_mia.http_download("u", dest3, opener=server)
    assert dest3.read_bytes() == payload


def test_mama02_fetch_public_writes_manifest(tmp_path):
    files = (mama_mia.PublicFile("a.xlsx", "https://x/a", "CC BY-NC 4.0"),
             mama_mia.PublicFile("b.md", "https://x/b", "CC BY-NC 4.0"))
    server = FakeServer({"https://x/a": b"AAA", "https://x/b": b"BBBB"})
    manifest = mama_mia.fetch_public(tmp_path, files=files, opener=server)
    assert list(manifest.columns) == list(mama_mia.MANIFEST_COLUMNS)
    on_disk = pd.read_csv(tmp_path / "MANIFEST.csv", dtype=str)
    row = on_disk.set_index("file").loc["b.md"]
    assert row["bytes"] == "4" and row["source_url"] == "https://x/b" and row["licence"] == "CC BY-NC 4.0"
    assert row["sha256"] == mama_mia.sha256_file(tmp_path / "b.md") and len(row["sha256"]) == 64
    mama_mia.update_manifest(tmp_path, [{"file": "a.xlsx", "source_url": "s", "licence": "l", "date": "2026-12-22"}])
    again = pd.read_csv(tmp_path / "MANIFEST.csv", dtype=str)
    assert len(again) == 2 and again.set_index("file").loc["a.xlsx", "date"] == "2026-12-22"
    with pytest.raises(FileNotFoundError):
        mama_mia.update_manifest(tmp_path, [{"file": "missing.csv"}])


def _zip_bytes(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_mama03_remote_zip_fetches_masks_only(tmp_path):
    blob = _zip_bytes({"Images/DUKE_001.nii.gz": b"I" * 5000, "Masks/DUKE_001.nii.gz": b"m1",
                       "Masks/ISPY1_1001.nii.gz": b"m2", "README.md": b"r"})
    server = FakeServer({"z": blob})
    written = mama_mia.fetch_zip_members("z", tmp_path, mama_mia.lite_mask_selector(["DUKE"]), opener=server,
                                         strip_prefix="Masks/")
    assert [p.name for p in written] == ["DUKE_001.nii.gz"] and (tmp_path / "DUKE_001.nii.gz").read_bytes() == b"m1"
    fetched = sum(len(server.blobs["z"][int(h["Range"][6:].split("-")[0]):int(h["Range"].split("-")[1]) + 1])
                  for _, h in server.requests)
    assert fetched < len(blob) - 4000, "the image member must not be transferred"
    n_requests = len(server.requests)
    mama_mia.fetch_zip_members("z", tmp_path, mama_mia.lite_mask_selector(["DUKE"]), opener=server,
                               strip_prefix="Masks/")
    assert all("Range" in h for _, h in server.requests[n_requests:])          # resumable: only directory reads
    with pytest.raises(PermissionError, match="image member"):
        mama_mia.fetch_zip_members("z", tmp_path / "x", lambda n: n.startswith("Images/"), opener=server)
    assert mama_mia.is_image_member("images/DUKE_001/DUKE_001_0000.nii.gz")
    assert not mama_mia.is_image_member("segmentations/expert/DUKE_001.nii.gz")


class FakeSynapseTree:
    """getChildren/get over an in-memory Synapse tree; get() writes the file like synapseclient."""

    def __init__(self):
        L = mama_mia.SYNAPSE_LAYOUT
        self.children = {
            L["segmentations_expert"][0]: [{"id": f"m{i}", "name": f"{c}.nii.gz", "type": "org.sagebionetworks.repo.model.FileEntity"}
                                           for i, c in enumerate(["DUKE_001", "DUKE_002", "ISPY1_1001", "NACT_01"])],
            L["images"][0]: [{"id": f"f{c}", "name": c, "type": "org.sagebionetworks.repo.model.Folder"}
                             for c in ["DUKE_001", "ISPY2_1"]],
            "fDUKE_001": [{"id": f"i{k}", "name": f"DUKE_001_000{k}.nii.gz", "type": "file"} for k in range(2)],
            "fISPY2_1": [{"id": "j0", "name": "ISPY2_1_0000.nii.gz", "type": "file"}],
        }
        self.gets = []

    def getChildren(self, parent, includeTypes=("file", "folder")):  # noqa: N802,N803
        return iter(self.children.get(parent, []))

    def get(self, entity, downloadLocation=None):  # noqa: N803
        self.gets.append(entity)
        path = Path(downloadLocation) / f"{entity}.bin"
        path.write_bytes(entity.encode())
        return SimpleNamespace(path=str(path))


from pathlib import Path  # noqa: E402


def test_mama04_synapse_plan_filters_and_fetch_is_resumable(tmp_path):
    tree = FakeSynapseTree()
    plan = mama_mia.synapse_plan(tree, ["tables", "masks", "images"], collections=["DUKE"], limit=1)
    paths = plan["path"].tolist()
    assert "clinical_and_imaging_info.xlsx" in paths and "train_test_splits.csv" in paths
    assert "segmentations/expert/DUKE_001.nii.gz" in paths and "segmentations/expert/DUKE_002.nii.gz" not in paths
    assert "images/DUKE_001/DUKE_001_0001.nii.gz" in paths and not any("ISPY" in p for p in paths)
    status = mama_mia.fetch_synapse(tree, tmp_path, plan)
    assert set(status["status"]) == {"downloaded"} and not (tmp_path / ".partial").exists()
    assert (tmp_path / "segmentations/expert/DUKE_001.nii.gz").read_bytes() == b"m0"
    n = len(tree.gets)
    again = mama_mia.fetch_synapse(tree, tmp_path, plan)
    assert set(again["status"]) == {"present"} and len(tree.gets) == n
    with pytest.raises(ValueError, match="unknown part"):
        mama_mia.synapse_plan(tree, ["everything"])


def test_mama05_anonymous_rest_pages_and_refuses_download():
    pages = [{"page": [{"id": "a", "name": "A"}], "nextPageToken": "t"}, {"page": [{"id": "b", "name": "B"}]}]
    bodies = []

    def post(path, body):
        bodies.append(body)
        return pages[len(bodies) - 1]
    rest = mama_mia.AnonymousSynapseREST(post)
    assert [e["id"] for e in rest.getChildren("syn1")] == ["a", "b"]
    assert bodies[1]["nextPageToken"] == "t"
    with pytest.raises(PermissionError, match=mama_mia.TOKEN_ENV):
        rest.get("syn64854989", downloadLocation=".")


def _info_frame():
    return pd.DataFrame({
        "patient_id": ["DUKE_001", "DUKE_002", "ISPY1_1001", "ISPY2_100", "NACT_01"],
        "dataset": ["DUKE", "DUKE", "ISPY1", "ISPY2", "NACT"],
        "pcr": [0, 1, 1, None, 0], "hr": [1, 0, 0, 1, None], "er": [1, 0, 0, 1, None], "pr": [1, 0, 0, 0, None],
        "her2": [0, 1, 0, 0, 1], "tumor_subtype": ["luminal", "her2_enriched", "triple_negative", "luminal", None],
        "age": [41, 55, 60, 38, None], "manufacturer": ["SIEMENS", "GE", "GE", "SIEMENS", "GE"],
        "field_strength": [1.5, 3.0, 1.5, 3.0, 1.5], "oncotype_score": [18, None, None, None, None],
        "tcia_series_uid": ["u-pre-1", "u-pre-2", "x", "y", "z"],
    })


def test_mama06_summary_aggregates_and_duke_overlap():
    info = _info_frame()
    summary = mama_mia.summarize_dataset(info)
    assert summary["n_cases"] == 5 and summary["collections"]["DUKE"]["n"] == 2
    assert summary["pcr_overall"] == {"n": 5, "known": 4, "positive": 2, "rate": 0.5}
    assert summary["pcr_by_subtype"]["luminal"]["known"] == 1
    assert summary["collections"]["DUKE"]["manufacturer"] == {"GE": 1, "SIEMENS": 1}
    assert "patient_id" not in json.dumps(summary) and "DUKE_001" not in json.dumps(summary)
    meta = pd.DataFrame({"patient_id": ["Breast_MRI_001", "Breast_MRI_002", "Breast_MRI_003"],
                         "study_id": ["S1", "S2", "S3"], "series_uid": ["u-pre-1", "other", "u3"],
                         "series_description": ["ax dyn pre", "ax dyn pre", "ax dyn pre"]})
    overlap = mama_mia.duke_overlap(info, meta, outcome_patients={"Breast_MRI_001", "Breast_MRI_003"},
                                    annotation_patients={"Breast_MRI_001": None, "Breast_MRI_002": None})
    assert overlap == {"mama_mia_duke_cases": 2, "series_uid_in_digest": 1, "series_uid_patient_consistent": 1,
                       "series_description_counts": {"ax dyn pre": 1, "missing": 1}, "duke_patients_in_digest": 2,
                       "oncotype_patients": 2, "mama_mia_duke_with_oncotype": 1, "mama_mia_duke_with_annotation_box": 2,
                       "mama_mia_duke_with_oncotype_and_box": 1}
    assert mama_mia.duke_patient_id("DUKE_7") == "Breast_MRI_007"
    assert mama_mia.patient_id_for_case("ISPY1_1001") == "ISPY1_1001"
    with pytest.raises(ValueError):
        mama_mia.duke_patient_id("ISPY1_1001")


# ---- synthetic geometry: our converter grid (axis0 = DICOM column -> L, axis1 = row -> P, axis2 = +S)
LPS_AFFINE = np.array([[-0.8, 0, 0, 180.0], [0, -0.8, 0, 150.0], [0, 0, 1.1, -80.0], [0, 0, 0, 1]])
SHAPE = (40, 36, 30)


def _published(array: np.ndarray, affine: np.ndarray, axcodes: str) -> nib.Nifti1Image:
    """Volume on our grid -> as MAMA-MIA publishes it (reoriented to ``axcodes``, affine updated)."""
    image = nib.Nifti1Image(array, affine)
    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(affine),
                                                nib.orientations.axcodes2ornt(tuple(axcodes)))
    return image.as_reoriented(transform)


def _write_case(root, case, phases, mask=None, axcodes="LAS", affine=LPS_AFFINE):
    folder = root / "images" / case
    folder.mkdir(parents=True, exist_ok=True)
    for k, volume in enumerate(phases):
        nib.save(_published(volume, affine, axcodes), folder / f"{case}_{k:04d}.nii.gz")
    if mask is not None:
        (root / "masks").mkdir(exist_ok=True)
        nib.save(_published(mask.astype(np.uint8), affine, axcodes), root / "masks" / f"{case}.nii.gz")


def test_mama07_convert_restores_converter_grid_and_writes_manifest(tmp_path):
    rng = np.random.default_rng(0)
    phases = [rng.normal(size=SHAPE).astype(np.float32) for _ in range(3)]
    mask = np.zeros(SHAPE, np.uint8)
    mask[5:9, 10:14, 20:25] = 2
    _write_case(tmp_path, "DUKE_001", phases, mask)
    _write_case(tmp_path, "ISPY1_1001", phases[:2], mask, axcodes="PSR")
    _write_case(tmp_path, "NACT_01", phases[:2], None)
    bad = nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4))
    _write_case(tmp_path, "ISPY2_100", phases[:2], None)
    nib.save(bad, tmp_path / "masks" / "ISPY2_100.nii.gz")
    info = _info_frame()
    meta = pd.DataFrame({"patient_id": ["Breast_MRI_001"], "study_id": ["1.2.3"], "series_uid": ["u-pre-1"]})
    out = tmp_path / "out"
    studies, masks, audit = mama_mia.convert_cases(info, tmp_path / "images", tmp_path / "masks", out,
                                                   duke_metadata=meta)
    status = dict(zip(audit["case_id"], audit["status"]))
    assert status == {"DUKE_001": "ok", "DUKE_002": "missing_images", "ISPY1_1001": "ok", "ISPY2_100": "mask_geometry_mismatch",
                      "NACT_01": "missing_mask"}
    duke = studies.set_index("case_id").loc["DUKE_001"]
    assert duke["patient_id"] == "Breast_MRI_001" and duke["study_id"] == "1.2.3"
    assert duke["series_uids"] == "mamamia-DUKE_001-0000|mamamia-DUKE_001-0001|mamamia-DUKE_001-0002"
    assert duke["source_axcodes"] == "LAS" and duke["axcodes"] == "LPS"
    assert studies.set_index("case_id").loc["ISPY1_1001", "source_axcodes"] == "PSR"
    # converted phase 0 = our converter's array and affine, voxel for voxel (lossless reorientation)
    restored = nib.load(out / "nifti" / "mamamia-DUKE_001-0000.nii.gz")
    np.testing.assert_allclose(restored.affine, LPS_AFFINE, atol=1e-5)
    np.testing.assert_array_equal(np.asanyarray(restored.dataobj), phases[0])
    # mask manifest is valid for mask_provider=local_files and on the same grid as the image
    from mribreast.contracts import ImageKey
    from mribreast.imaging.masks.local import LocalFileMaskProvider, read_mask_manifest

    manifest = read_mask_manifest(out / "mask_manifest.csv")
    assert set(manifest["patient_id"]) == {"Breast_MRI_001", "ISPY1_1001"}
    row = manifest.set_index("patient_id").loc["Breast_MRI_001"]
    assert row["series_id"] == "mamamia-DUKE_001-0000" and row["grid_source"] == "mamamia-DUKE_001-0001"
    assert row["training_provenance"] == "frozen_external" and row["source"] == "manual"
    converted_mask = nib.load(out / "masks" / "DUKE_001.nii.gz")
    np.testing.assert_array_equal(np.asanyarray(converted_mask.dataobj), (mask > 0).astype(np.uint8))
    np.testing.assert_allclose(converted_mask.affine, restored.affine, atol=1e-5)
    record = LocalFileMaskProvider(out / "mask_manifest.csv").get(
        ImageKey("Breast_MRI_001", "1.2.3", "mamamia-DUKE_001-0000", ""))
    assert record is not None
    # resumable + pinned settings
    before = (out / "nifti" / "mamamia-DUKE_001-0000.nii.gz").stat().st_mtime_ns
    mama_mia.convert_cases(info, tmp_path / "images", tmp_path / "masks", out, duke_metadata=meta)
    assert (out / "nifti" / "mamamia-DUKE_001-0000.nii.gz").stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="converted with"):
        mama_mia.convert_cases(info, tmp_path / "images", tmp_path / "masks", out, axcodes="keep")


def test_mama07b_workers_give_the_same_tables_and_images(tmp_path):
    phases = [np.full(SHAPE, k, np.float32) for k in range(2)]
    mask = np.zeros(SHAPE, np.uint8)
    mask[5:9, 10:14, 20:25] = 1
    _write_case(tmp_path, "DUKE_001", phases, mask)
    _write_case(tmp_path, "ISPY1_1001", phases, mask, axcodes="PSR")
    _write_case(tmp_path, "NACT_01", phases, None)
    args = (_info_frame(), tmp_path / "images", tmp_path / "masks")
    one = mama_mia.convert_cases(*args, tmp_path / "a")
    many = mama_mia.convert_cases(*args, tmp_path / "b", workers=3)
    for a, b in zip(one, many):
        pd.testing.assert_frame_equal(a, b)
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.nii.gz"))
    assert files == sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*.nii.gz")) and len(files) == 8
    for f in files:
        np.testing.assert_array_equal(np.asanyarray(nib.load(tmp_path / "a" / f).dataobj),
                                      np.asanyarray(nib.load(tmp_path / "b" / f).dataobj))


def test_mama08_phase_geometry_mismatch_is_audited(tmp_path):
    folder = tmp_path / "images" / "DUKE_001"
    folder.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.float32), LPS_AFFINE), folder / "DUKE_001_0000.nii.gz")
    nib.save(nib.Nifti1Image(np.zeros((10, 10, 10), np.float32), LPS_AFFINE), folder / "DUKE_001_0001.nii.gz")
    _, _, audit = mama_mia.convert_cases(_info_frame().head(1), tmp_path / "images", tmp_path / "masks", tmp_path / "o")
    assert audit["status"].tolist() == ["phase_geometry_mismatch"]


def test_mama09_box_conventions_are_exact():
    box = ((10, 20, 5), (15, 31, 9))            # workbook: cols 10-14, rows 20-30, slices 5-8
    lo, hi = mama_mia.box_under_convention(box, 30, "current")
    assert lo.tolist() == [10, 20, 5] and hi.tolist() == [14, 30, 8]
    lo, hi = mama_mia.box_under_convention(box, 30, "slice_1based")
    assert lo.tolist() == [10, 20, 4] and hi.tolist() == [14, 30, 7]
    lo, hi = mama_mia.box_under_convention(box, 30, "all_1based")
    assert lo.tolist() == [9, 19, 4] and hi.tolist() == [13, 29, 7]
    lo, hi = mama_mia.box_under_convention(box, 30, "all_1based_flip")   # TCIA: start = M - B + 1 (1-based)
    assert (lo[2], hi[2]) == (30 - 8, 30 - 5)
    assert mama_mia.box_under_convention(box, 30, "tcia_rule", None) is None
    assert mama_mia.box_under_convention(box, 30, "tcia_rule", True)[0][2] == 22
    assert mama_mia.box_under_convention(box, 30, "tcia_rule", False)[0][2] == 4
    metrics = mama_mia.box_metrics([0, 0, 0], [1, 1, 1], [0, 0, 1], [1, 1, 2])
    assert metrics["iou3d"] == pytest.approx(4 / 12) and metrics["mask_in_box"] == 0.5
    assert metrics["slice_centre_offset"] == -1.0


def _planted(convention, n_slices=SHAPE[2], reversed_series=None):
    """Annotation box + mask whose bbox sits where ``convention`` maps the box on our grid."""
    from mribreast.imaging.annotations import boxes_from_frame

    frame = pd.DataFrame([["Breast_MRI_001", 12, 18, 6, 11, 10, 16]], columns=[
        "Patient ID", "Start Row", "End Row", "Start Column", "End Column", "Start Slice", "End Slice"])
    boxes = boxes_from_frame(frame)
    lo, hi = mama_mia.box_under_convention(boxes["Breast_MRI_001"], n_slices, convention, reversed_series)
    mask = np.zeros(SHAPE, np.uint8)
    mask[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = 1
    return boxes, mask


@pytest.mark.parametrize("convention", ["current", "all_1based", "all_1based_flip"])
def test_mama10_box_check_reference_grid_recovers_planted_convention(tmp_path, convention):
    boxes, mask = _planted(convention)
    published = _published(mask, LPS_AFFINE, "LAS")          # MAMA-MIA mask: LAS-reoriented
    mbox = mama_mia.bbox_from_array("DUKE_001", np.asanyarray(published.dataobj), published.affine)
    frame, summary = mama_mia.box_check({"DUKE_001": mbox}, boxes, grid="reference",
                                        references={"DUKE_001": (LPS_AFFINE, SHAPE)},
                                        reversed_series={"DUKE_001": convention == "all_1based_flip"})
    row = frame.iloc[0]
    assert row["best_convention"] == convention and row[f"{convention}__iou3d"] == pytest.approx(1.0)
    assert row["tcia_rule__iou3d"] == pytest.approx(1.0 if convention != "current" else row["all_1based__iou3d"])
    assert summary["best_convention"] == {convention: 1} and summary["n_compared"] == 1
    assert "Breast_MRI_001" not in json.dumps(summary)


def test_mama11_box_check_fit_grid_handles_vendor_in_plane_flip():
    boxes, mask = _planted("all_1based")
    flipped_affine = LPS_AFFINE @ np.array([[-1, 0, 0, SHAPE[0] - 1], [0, -1, 0, SHAPE[1] - 1], [0, 0, 1, 0], [0, 0, 0, 1]])
    for affine, expected in ((LPS_AFFINE, "as_is"), (flipped_affine, "flip_both")):
        published = _published(mask, affine, "RAS")              # like MAMA-MIA-Lite (RAS+)
        mbox = mama_mia.bbox_from_array("DUKE_001", np.asanyarray(published.dataobj), published.affine)
        frame, _ = mama_mia.box_check({"DUKE_001": mbox}, boxes, grid="fit")
        assert frame.iloc[0]["in_plane"] == expected and frame.iloc[0]["best_convention"] == "all_1based"


def test_mama12_box_check_reports_missing_inputs_and_bad_grids():
    boxes, mask = _planted("current")
    mbox = mama_mia.bbox_from_array("DUKE_001", mask, LPS_AFFINE)
    other = mama_mia.bbox_from_array("DUKE_002", mask, LPS_AFFINE)
    frame, summary = mama_mia.box_check({"DUKE_001": mbox, "DUKE_002": other}, boxes, grid="reference", references={})
    assert summary["status"] == {"no_annotation_box": 1, "no_reference_nifti": 1}
    shifted = LPS_AFFINE.copy()
    shifted[0, 3] += 0.4                                    # half-voxel shift: not the same grid
    frame, summary = mama_mia.box_check({"DUKE_001": mbox}, boxes, grid="reference",
                                        references={"DUKE_001": (shifted, SHAPE)})
    assert summary["status"] == {"grid_error": 1}
    with pytest.raises(ValueError, match="unknown grid"):
        mama_mia.box_check({"DUKE_001": mbox}, boxes, grid="magic")


def test_mama13_medvision_plan_boxes_and_sidecar_order(tmp_path):
    affine = np.diag([0.8, 0.8, 1.1, 1.0])
    case = {"case_ID": "DUKE_001", "mask_file_info": {"affine": affine.tolist(), "array_size": [40, 36, 30]},
            "slice_profiles_x": [
                {"slice_idx": 7, "slice_profile": [{"label": 1.0, "bboxes": [{"min_coords": [10, 20], "max_coords": [12, 22]}]}]},
                {"slice_idx": 9, "slice_profile": [{"label": 1.0, "bboxes": [{"min_coords": [11, 18], "max_coords": [15, 21]}]}]}]}
    plan = {"tasks": [{"train_cases": [case], "test_cases": [{**case, "case_ID": "ISPY1_1", "slice_profiles_x": []}]}]}
    path = tmp_path / "plan.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(plan, handle)
    boxes = mama_mia.bboxes_from_medvision_plan(path, prefix="DUKE_")
    assert list(boxes) == ["DUKE_001"]
    assert boxes["DUKE_001"].lo == (7, 10, 18) and boxes["DUKE_001"].hi == (9, 15, 22)
    lo, hi, shape = mama_mia.bbox_to_axcodes(boxes["DUKE_001"], "LPS")   # RAS+ -> LPS flips axes 0 and 1
    assert lo.tolist() == [40 - 1 - 9, 36 - 1 - 15, 18] and shape == (40, 36, 30)
    side = tmp_path / "s.json"
    side.write_text(json.dumps({"files": ["a/1-003.dcm", "a/1-002.dcm", "a/1-001.dcm"]}), encoding="utf-8")
    assert mama_mia.series_reversed_from_sidecar(side) is True
    side.write_text(json.dumps({"files": ["1-001.dcm", "1-002.dcm"]}), encoding="utf-8")
    assert mama_mia.series_reversed_from_sidecar(side) is False
    side.write_text(json.dumps({"files": ["x.dcm", "y.dcm"]}), encoding="utf-8")
    assert mama_mia.series_reversed_from_sidecar(side) is None


def test_mama14_filename_numbering_check():
    mapping = pd.DataFrame({
        "original_path_and_filename": ["D/B1/post_1/B1_post_1_001.dcm", "D/B1/post_1/B1_post_1_002.dcm", "D/B2/pre/B2_pre_005.dcm"],
        "classic_path": ["C/B1/st/se1/1-001.dcm", "C/B1/st/se1/1-002.dcm", "C/B2/st/se2/1-004.dcm"]})
    assert mama_mia.filename_numbering_check(mapping) == {"rows": 3, "parsed": 3, "same_number": 2, "series": 2,
                                                          "series_numbered_1_to_n": 1}


def test_mama15_cli_box_check_and_summary_end_to_end(tmp_path):
    boxes, mask = _planted("all_1based")
    pd.DataFrame([["Breast_MRI_001", 12, 18, 6, 11, 10, 16]], columns=[
        "Patient ID", "Start Row", "End Row", "Start Column", "End Column", "Start Slice", "End Slice"]
    ).to_csv(tmp_path / "boxes.csv", index=False)
    info = _info_frame()
    info.to_csv(tmp_path / "info.csv", index=False)
    (tmp_path / "masks").mkdir()
    nib.save(_published(mask, LPS_AFFINE, "LAS"), tmp_path / "masks" / "DUKE_001.nii.gz")
    nifti = tmp_path / "nifti"
    (nifti / "_conversion").mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.int16), LPS_AFFINE), nifti / "u-pre-1.nii.gz")
    (nifti / "_conversion" / "u-pre-1.json").write_text(json.dumps({"files": ["1-001.dcm", "1-030.dcm"]}), encoding="utf-8")
    rc = mama_mia.main(["mama-mia-box-check", "--table", str(tmp_path / "info.csv"), "--annotation_boxes_file",
                        str(tmp_path / "boxes.csv"), "--masks_root", str(tmp_path / "masks"), "--image_root", str(nifti),
                        "--output_dir", str(tmp_path / "out")])
    assert rc == 0
    summary = json.loads((tmp_path / "out" / "box_check_summary.json").read_text(encoding="utf-8"))
    assert summary["grid"] == "reference" and summary["best_convention"] == {"all_1based": 1}
    assert summary["conventions"]["tcia_rule"]["iou3d_median"] == 1.0
    assert summary["best_convention_by_group"] == {"SIEMENS|all_1based": 1}
    rc = mama_mia.main(["mama-mia-summary", "--table", str(tmp_path / "info.csv"), "--output", str(tmp_path / "s.json")])
    assert rc == 0 and json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["n_cases"] == 5


def test_mama16_add_parser_registers_subcommands():
    import argparse

    parser = argparse.ArgumentParser()
    mama_mia.add_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["mama-mia-fetch", "--source", "synapse", "--dest", "d", "--parts", "tables", "masks",
                              "--collections", "duke", "--dry_run"])
    assert args.collections == ["DUKE"] and args.parts == ["tables", "masks"] and args.token_env == "SYNAPSE"
    with pytest.raises(SystemExit):
        parser.parse_args(["mama-mia-box-check", "--table", "t", "--annotation_boxes_file", "b", "--output_dir", "o"])
