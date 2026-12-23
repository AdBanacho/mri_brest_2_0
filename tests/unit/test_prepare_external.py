"""External cohorts: committed lists, fetcher, selection -> download list, check, download, cohort tables.

Everything is synthetic: no network, no real data (docs/datasets/external-contract.md).
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast.prepare import external as ext

ROOT = Path(__file__).resolve().parents[2]
FILES_HEADER = "file,source_url,auth,sha256,bytes,licence,verify,note\n"


# ----------------------------------------------------------------------------- committed inputs
@pytest.mark.parametrize("dataset", ext.DATASETS)
def test_committed_lists_and_selections_are_valid(dataset):
    files = ext.read_files_list(dataset)
    assert len(files) >= 3
    for row in files.itertuples(index=False):
        assert row.licence.strip(), row.file
        assert row.note.strip(), row.file           # every file says why the pipeline needs it
        assert not row.file.lower().endswith((".pdf", ".html")), "articles are not pipeline inputs"
        if ext.parse_verify(row.verify, row.sha256)[0][0] != "sha256":
            assert "NOT byte-stable" in row.note or row.verify.startswith("files>="), row.file
    selection = ext.read_selection(dataset)
    assert selection.get("source") in ("nbia", "synapse")
    raw = (ROOT / "configs" / "datasets" / f"{dataset}.files.csv").read_bytes()
    assert b"\r\n" not in raw and b"/net/" not in raw


def test_no_image_volumes_in_lists_except_masks():
    for dataset in ext.DATASETS:
        for row in ext.read_files_list(dataset).itertuples(index=False):
            assert not row.file.endswith((".dcm", ".nii", ".nii.gz")), row.file
            if row.file.endswith("/"):
                assert "mask" in row.note.lower(), "folders are allowed for lesion masks only"


def test_launcher_and_configs_are_lf_and_package_has_no_cluster_paths():
    for path in [ROOT / "prepare_external.slurm", *(ROOT / "configs" / "datasets").glob("*")]:
        assert b"\r\n" not in path.read_bytes(), path
    assert "/net/" not in (ROOT / "src" / "mribreast" / "prepare" / "external.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("row, message", [
    ("../x.csv,https://a.org/x,none,,,L,table_rows>=1,n", "unsafe"),
    ("x.csv,https://a.org/x,token,,,L,table_rows>=1,n", "auth"),
    ("x.csv,ftp://a.org/x,none,,,L,table_rows>=1,n", "unsupported"),
    ("x.csv,synapse:syn1,none,,,L,table_rows>=1,n", "auth=synapse"),
    ("x.csv,https://a.org/x,none,abc,,L,sha256,n", "64-hex"),
    ("x.csv,https://a.org/x,none,,,L,rows>=3,n", "unknown verify"),
])
def test_file_list_validation(tmp_path, row, message):
    path = tmp_path / "f.csv"
    path.write_text(FILES_HEADER + row + "\n", encoding="utf-8")
    with pytest.raises(ext.ExternalError, match=message):
        ext.read_files_list("ispy2", path)


def test_verify_rules(tmp_path):
    data = tmp_path / "a.bin"
    data.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    assert ext.verify_path(data, "sha256", digest)[0]
    assert not ext.verify_path(data, "", "0" * 64)[0]
    listing = tmp_path / "s.json"
    listing.write_text(json.dumps([{"A": 1, "B": 2}] * 3), encoding="utf-8")
    assert ext.verify_path(listing, "json_rows>=3;columns=A|B")[0]
    assert ext.verify_path(listing, "json_rows>=4")[1].startswith("3 rows")
    assert "missing columns" in ext.verify_path(listing, "json_rows>=1;columns=C")[1]
    table = tmp_path / "t.txt"
    table.write_text("x\ty\n1\t2\n", encoding="utf-8")
    assert ext.verify_path(table, "table_rows>=1;columns=x|y")[0]
    folder = tmp_path / "masks"
    folder.mkdir()
    (folder / "a.nii.gz").write_bytes(b"0")
    assert ext.verify_path(folder, "files>=1")[0] and not ext.verify_path(folder, "files>=2")[0]


# ----------------------------------------------------------------------------- fetch
class FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes, status: int = 200):
        super().__init__(payload)
        self.status = status


class FakeOpener:
    def __init__(self, payloads):
        self.payloads, self.calls = payloads, []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        payload = self.payloads[url]
        start = int(headers["Range"].split("=")[1].rstrip("-")) if "Range" in headers else 0
        return FakeResponse(payload[start:], 206 if start else 200)


def _files_csv(tmp_path, rows):
    path = tmp_path / "list.csv"
    path.write_text(FILES_HEADER + "".join(r + "\n" for r in rows), encoding="utf-8")
    return path


def test_fetch_verifies_resumes_and_is_atomic(tmp_path):
    good, listing = b"clinical table bytes", json.dumps([{"SeriesInstanceUID": "1"}] * 2).encode()
    sha = hashlib.sha256(good).hexdigest()
    csv = _files_csv(tmp_path, [
        f"table.xlsx,https://x.org/table.xlsx,none,{sha},{len(good)},L,sha256,n",
        "series.json,https://x.org/api?Collection=A,none,,,L,json_rows>=2;columns=SeriesInstanceUID,n NOT byte-stable",
        f"bad.xlsx,https://x.org/bad.xlsx,none,{'0' * 64},3,L,sha256,n",
        f"gdc.txt,https://api.x.org/data/uuid,gdc,{sha},{len(good)},L,sha256,n"])
    root = tmp_path / "ext"
    part = root / "ispy2" / "meta" / ".partial" / "table.xlsx.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(good[:5])                                   # interrupted earlier run
    opener = FakeOpener({"https://x.org/table.xlsx": good, "https://x.org/api?Collection=A": listing,
                         "https://x.org/bad.xlsx": b"bad", "https://api.x.org/data/uuid": good})
    frame = ext.fetch("ispy2", root, files_csv=csv, opener=opener, log=lambda _: None)
    status = dict(zip(frame["file"], frame["status"]))
    assert status == {"table.xlsx": "fetched", "series.json": "fetched", "bad.xlsx": "failed", "gdc.txt": "fetched"}
    assert opener.calls[0][1]["Range"] == "bytes=5-"              # resumed
    meta = root / "ispy2" / "meta"
    assert (meta / "table.xlsx").read_bytes() == good
    assert not (meta / "bad.xlsx").exists() and not (meta / ".partial").exists()
    assert "sha256" in frame.set_index("file").at["bad.xlsx", "detail"]
    assert pd.read_csv(meta / "FETCHED.csv")["status"].tolist() == frame["status"].tolist()
    # second run: verified files are kept, only the failure is retried
    opener.calls.clear()
    frame = ext.fetch("ispy2", root, files_csv=csv, opener=opener, log=lambda _: None)
    assert [c[0] for c in opener.calls] == ["https://x.org/bad.xlsx"]
    assert (frame["status"] == "present").sum() == 3
    assert ext.main(["external-fetch", "--dataset", "ispy2", "--external_root", str(root), "--files_csv", str(csv),
                     "--dry_run"]) == 0   # planned only: nothing fetched, nothing failed


def test_fetch_dry_run_writes_nothing(tmp_path):
    csv = _files_csv(tmp_path, ["a.csv,https://x.org/a,none,,,L,table_rows>=1,n"])
    opener = FakeOpener({})
    frame = ext.fetch("duke", tmp_path / "r", files_csv=csv, dry_run=True, opener=opener, log=lambda _: None)
    assert frame["status"].tolist() == ["planned"] and not opener.calls and not (tmp_path / "r").exists()


class FakeSynapse:
    def __init__(self, files):
        self.files, self.gets = files, []

    def getChildren(self, parent, includeTypes=()):  # noqa: N802,N803
        return [{"id": i, "name": n} for i, (n, _) in self.files.items()]

    def get(self, entity, downloadLocation=None):  # noqa: N803
        self.gets.append(entity)
        name, payload = self.files[entity]
        path = Path(downloadLocation) / name
        path.write_bytes(payload)
        return {"path": str(path)}


def test_fetch_synapse_token_only_from_environment(tmp_path, monkeypatch):
    csv = _files_csv(tmp_path, ["masks/,synapse:syn9/,synapse,,,L,files>=2,expert masks"])
    monkeypatch.delenv("SYNAPSE", raising=False)
    calls = []
    frame = ext.fetch("mama_mia", tmp_path / "r", files_csv=csv, synapse_factory=lambda: calls.append(1),
                      log=lambda _: None)
    assert frame.at[0, "status"] == "failed" and "$SYNAPSE" in frame.at[0, "detail"] and not calls
    secret = "tok-SECRET-123"
    monkeypatch.setenv("SYNAPSE", secret)
    client = FakeSynapse({"syn1": ("A.nii.gz", b"1"), "syn2": ("B.nii.gz", b"2")})
    frame = ext.fetch("mama_mia", tmp_path / "r", files_csv=csv, synapse_factory=lambda: client, log=lambda _: None)
    assert frame.at[0, "status"] == "fetched"
    meta = tmp_path / "r" / "mama_mia" / "meta"
    assert sorted(p.name for p in (meta / "masks").iterdir()) == ["A.nii.gz", "B.nii.gz"]
    for path in meta.rglob("*"):
        assert not path.is_file() or secret.encode() not in path.read_bytes()
    client.gets.clear()
    ext.fetch("mama_mia", tmp_path / "r", files_csv=csv, synapse_factory=lambda: client, log=lambda _: None)
    assert client.gets == []                                     # resumable: nothing fetched twice


def test_default_synapse_client_caches_beside_the_data(tmp_path, monkeypatch):
    from mribreast.prepare import mama_mia

    monkeypatch.setenv("SYNAPSE", "t")
    caches = []

    def make(token_env, *, cache_dir):
        caches.append((token_env, cache_dir))
        return client

    monkeypatch.setattr(mama_mia, "make_synapse_client", make)
    client = FakeSynapse({"syn1": ("A.nii.gz", b"1"), "syn2": ("B.nii.gz", b"2")})
    csv = _files_csv(tmp_path, ["masks/,synapse:syn9/,synapse,,,L,files>=2,expert masks"])
    root = tmp_path / "ext"
    assert ext.fetch("mama_mia", tmp_path / "fetched", files_csv=csv, log=lambda _: None).at[0, "status"] == "fetched"
    _mama_meta(root)
    ext.select("mama_mia", root)
    listing = pd.read_csv(root / "mama_mia" / "download_list.csv", dtype=str)
    client = FakeSynapse({s: (Path(p).name, b"img") for s, p in zip(listing["series_uid"], listing["path"])})
    assert ext.download("mama_mia", root, log=lambda _: None)[0] == 0
    assert caches == [("SYNAPSE", r / "mama_mia" / ".synapseCache") for r in (tmp_path / "fetched", root)]


def test_fetch_synapse_listing_is_anonymous_metadata(tmp_path):
    class Lister:
        def getChildren(self, parent, includeTypes=()):  # noqa: N802,N803
            if parent == "syn64871114":
                return [{"id": "f1", "name": "ISPY1_1001", "type": "org.sagebionetworks.repo.model.Folder"}]
            return [{"id": "x1", "name": "ISPY1_1001_0000.nii.gz"}, {"id": "x2", "name": "ISPY1_1001_0001.nii.gz"}]

    csv = _files_csv(tmp_path, ["listing.csv,synapse-list:syn64871114,none,,,L,table_rows>=2;columns=syn_id|path,n"])
    frame = ext.fetch("mama_mia", tmp_path / "r", files_csv=csv, lister_factory=Lister, log=lambda _: None)
    assert frame.at[0, "status"] == "fetched"
    listing = pd.read_csv(tmp_path / "r" / "mama_mia" / "meta" / "listing.csv")
    assert listing["path"].tolist() == ["images/ISPY1_1001/ISPY1_1001_0000.nii.gz",
                                        "images/ISPY1_1001/ISPY1_1001_0001.nii.gz"]


# ----------------------------------------------------------------------------- selection fixtures
def _ispy2_meta(root: Path) -> Path:
    meta = root / "ispy2" / "meta"
    meta.mkdir(parents=True)
    records = {"ISPY2": [], "ACRIN-6698": []}
    for i, pid in enumerate(["100001", "100002", "100003", "100004"]):
        coll = "ISPY2" if i < 3 else "ACRIN-6698"
        prefix = "ISPY2-" if coll == "ISPY2" else "ACRIN-6698-"
        for tp in ("T0", "T1"):
            study = f"st.{pid}.{tp}"
            for desc, uid in (("ISPY2: VOLSER: uni-lateral cropped: original DCE", f"dce.{pid}.{tp}"),
                              ("ISPY2: VOLSER: uni-lateral cropped: Analysis Mask", f"seg.{pid}.{tp}"),
                              ("ISPY2: VOLSER: uni-lateral cropped: PE2", f"pe2.{pid}.{tp}"),
                              ("ISPY2: T2W SPAIR", f"t2.{pid}.{tp}")):
                records[coll].append({"PatientID": prefix + pid, "Collection": coll, "StudyDesc": f"ISPY2_MRI_{tp}",
                                      "SeriesDescription": desc, "SeriesInstanceUID": uid, "StudyInstanceUID": study,
                                      "Modality": "MR", "ImageCount": 10, "FileSize": 1_000_000_000})
    for coll, rows in records.items():
        (meta / f"getSeries_{coll}.json").write_text(json.dumps(rows), encoding="utf-8")
    pd.DataFrame({"Patient_ID": ["100001", "100002", "100003", "100004"], "Arm": ["A"] * 4, "HR": [1, 0, 1, 0],
                  "HER2": [0, 1, 1, 0], "MP": [1, 1, 0, 1], "pCR": [0, 1, 0, None]}
                 ).to_excel(meta / ext.ISPY2_CLINICAL, index=False)
    return meta


def _selection(tmp_path, dataset, **overrides):
    sel = ext.read_selection(dataset)
    sel.update({k: str(v) for k, v in overrides.items()})
    path = tmp_path / f"{dataset}.selection.csv"
    pd.DataFrame({"key": list(sel), "value": list(sel.values()), "reason": "test"}).to_csv(path, index=False)
    return path


def test_ispy2_selection_is_t0_dce_seg_with_labels(tmp_path):
    root = tmp_path / "ext"
    _ispy2_meta(root)
    summary = ext.select("ispy2", root, subset="full")
    listing = pd.read_csv(root / "ispy2" / "download_list.csv", dtype=str)
    assert sorted(listing["series_uid"]) == sorted(f"{k}.{p}.T0" for k in ("dce", "seg")
                                                   for p in ("100001", "100002", "100003"))   # 100004: no pCR
    assert set(listing["role"]) == {"dce", "seg"} and summary["series"] == 6 and summary["gb"] == 6.0
    assert (root / "ispy2" / "selected_series.csv").is_file()
    pilot_sel = _selection(tmp_path, "ispy2", pilot_size=2)
    pilot, _, info = ext.derive_download_list("ispy2", root, selection=pilot_sel)          # selection default: pilot
    assert info["subset"] == "pilot" and pilot["patient_id"].nunique() == 2
    with pytest.raises(ext.ExternalError, match="pilot or full"):
        ext.derive_download_list("ispy2", root, subset="all")


def _tcga_meta(root: Path) -> Path:
    meta = root / "tcga_breast" / "meta"
    meta.mkdir(parents=True)
    rows = []
    for pid in ("TCGA-BH-0001", "TCGA-E2-0002"):
        for n, desc in enumerate(("Ax Vibrant MULTIPHASE", "Sag Vibrant Pre", "(1/2/3)-(4/5/6)", "CAD~SUB", "T2 FSE")):
            rows.append({"Patient ID": pid, "Study Instance UID": f"st.{pid}", "Series Instance UID": f"{pid}.{n}",
                         "Series Description": desc, "Series Number": n, "Image Count": 100, "File Size": 2e8,
                         "Manufacturer": "GE", "Study Date": "2001-01-01", "Modality": "MR"})
    with pd.ExcelWriter(meta / ext.TCGA_DIGEST) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="Metadata", index=False)
    return meta


def test_tcga_selection_dce_only(tmp_path):
    root = tmp_path / "ext"
    _tcga_meta(root)
    ext.select("tcga_breast", root)
    listing = pd.read_csv(root / "tcga_breast" / "download_list.csv", dtype=str)
    assert sorted(listing["series_uid"]) == ["TCGA-BH-0001.0", "TCGA-BH-0001.1", "TCGA-E2-0002.0", "TCGA-E2-0002.1"]
    assert (root / "tcga_breast" / "tcga_dce_manifest.csv").is_file()
    limited, _, _ = ext.derive_download_list("tcga_breast", root, limit=1)
    assert set(limited["patient_id"]) == {"TCGA-BH-0001"}


def _mama_meta(root: Path) -> Path:
    meta = root / "mama_mia" / "meta"
    meta.mkdir(parents=True)
    rows = [{"syn_id": f"syn{case}{k}", "path": f"images/{case}/{case}_000{k}.nii.gz", "part": "images",
             "case_id": case} for case in ("DUKE_001", "ISPY1_1001", "ISPY2_100001", "NACT_01") for k in range(3)]
    pd.DataFrame(rows).to_csv(meta / ext.MAMA_LISTING, index=False)
    return meta


def test_mama_selection_downloads_only_collections_without_another_source(tmp_path):
    root = tmp_path / "ext"
    _mama_meta(root)
    ext.select("mama_mia", root)
    listing = pd.read_csv(root / "mama_mia" / "download_list.csv", dtype=str)
    assert {p.split("/")[1] for p in listing["path"]} == {"ISPY1_1001", "NACT_01"}   # no DUKE / ISPY2 images
    assert listing["source"].unique().tolist() == ["synapse"]


def test_duke_selection_is_the_union_of_the_profiles(tmp_path, monkeypatch):
    root = tmp_path / "ext"
    meta = root / "duke" / "meta"
    meta.mkdir(parents=True)
    pd.DataFrame({"Patient ID": ["P1"] * 4, "Study Instance UID": ["S1"] * 4,
                  "Series Instance UID": ["pre", "p1", "p4", "t1"],
                  "Series Description": ["ax dyn pre", "ax dyn 1st pass", "ax dyn 4th pass", "ax t1"],
                  "Image Count": [10] * 4, "File Size": [1e8] * 4}).to_csv(meta / "digest.csv", index=False)
    monkeypatch.setattr(ext, "DUKE_DIGEST", "digest.csv")
    profiles = {("general", "explicit", 4): {"pre", "p1"}, ("duke_legacy_3d", "metadata", 5): {"pre", "t1"}}
    listing, _, info = ext.derive_download_list("duke", root, profile_series=lambda m, p, o, c: profiles[(p, o, c)])
    assert sorted(listing["series_uid"]) == ["p1", "pre", "t1"]   # the 4th pass is used by no experiment
    assert info["series_per_profile"] == {"general:explicit:4": 2, "duke_legacy_3d:metadata:5": 2}
    assert listing.set_index("series_uid").at["t1", "role"] == "ax t1"


# ----------------------------------------------------------------------------- check + download
def test_check_fails_outside_selection_and_lists_unused(tmp_path):
    root = tmp_path / "ext"
    _tcga_meta(root)
    ext.select("tcga_breast", root)
    code, report, _ = ext.check("tcga_breast", root)
    assert code == 0 and report.empty
    ds = root / "tcga_breast"
    (ds / "download" / "TCGA-BH-0001.4").mkdir(parents=True)          # T2 series nobody uses
    (ds / "nifti").mkdir()
    (ds / "nifti" / "TCGA-BH-0001.0.p1.nii.gz").write_bytes(b"")      # phase key of a selected series: used
    (ds / "nifti" / "other.nii.gz").write_bytes(b"")
    code, report, summary = ext.check("tcga_breast", root)
    assert code == 0 and summary["n_unused"] == 2
    assert set(report["key"]) == {"TCGA-BH-0001.4", "other.nii.gz"}
    assert ext.check("tcga_breast", root, strict=True)[0] == 1
    listing = pd.read_csv(ds / "download_list.csv", dtype=str)
    extra = listing.iloc[[0]].assign(series_uid="TCGA-BH-0001.3")       # hand-added CAD series
    ext.write_csv_atomic(pd.concat([listing, extra]), ds / "download_list.csv")
    code, report, _ = ext.check("tcga_breast", root)
    assert code == 1 and report.loc[report["status"] == "outside_selection", "key"].tolist() == ["TCGA-BH-0001.3"]
    assert ext.main(["external-check", "--dataset", "tcga_breast", "--external_root", str(root)]) == 1
    with pytest.raises(ext.ExternalError, match="outside the selection"):
        ext.download("tcga_breast", root, nbia_client=object(), log=lambda _: None)


def _zip(n: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(n):
            archive.writestr(f"{i}.dcm", b"x")
        archive.writestr("LICENSE", b"l")
    return buffer.getvalue()


def test_download_shards_the_checked_list(tmp_path):
    root = tmp_path / "ext"
    _tcga_meta(root)
    ext.select("tcga_breast", root)

    class Client:
        def __init__(self):
            self.asked = []

        def get_series_zip(self, uid):
            self.asked.append(uid)
            return _zip(100)

    client = Client()
    code, frame = ext.download("tcga_breast", root, shard=1, num_shards=2, nbia_client=client, log=lambda _: None)
    listing = pd.read_csv(root / "tcga_breast" / "download_list.csv", dtype=str)
    assert code == 0 and client.asked == listing["series_uid"].iloc[1::2].tolist()
    assert (root / "tcga_breast" / "download_manifests" / "download_shard0001.csv").is_file()
    assert not (root / "tcga_breast" / "download" / "_manifests").exists()   # dicom-to-nifti sees series dirs only
    with pytest.raises(ext.ExternalError, match="max_gb"):
        ext.download("tcga_breast", root, max_gb=0.1, nbia_client=client, log=lambda _: None)


def test_mama_download_needs_token(tmp_path, monkeypatch):
    root = tmp_path / "ext"
    _mama_meta(root)
    ext.select("mama_mia", root)
    monkeypatch.delenv("SYNAPSE", raising=False)
    with pytest.raises(ext.ExternalError, match="SYNAPSE"):
        ext.download("mama_mia", root, log=lambda _: None)
    monkeypatch.setenv("SYNAPSE", "t")
    listing = pd.read_csv(root / "mama_mia" / "download_list.csv", dtype=str)
    client = FakeSynapse({s: (Path(p).name, b"img") for s, p in zip(listing["series_uid"], listing["path"])})
    code, _ = ext.download("mama_mia", root, synapse_factory=lambda: client, log=lambda _: None)
    assert code == 0 and sorted(client.gets) == sorted(listing["series_uid"])
    assert (root / "mama_mia" / "download" / "images" / "NACT_01" / "NACT_01_0002.nii.gz").is_file()
    assert ext.check("mama_mia", root)[2]["n_unused"] == 0


# ----------------------------------------------------------------------------- cohort tables
def test_ispy2_cohort(tmp_path):
    selected = pd.DataFrame({"collection": ["ISPY2"] * 4 + ["ACRIN-6698"] * 2,
                             "patient_id": ["100001", "100001", "100002", "100002", "100003", "100003"],
                             "study_uid": ["s1", "s1", "s2", "s2", "s3", "s3"], "timepoint": ["T0"] * 6,
                             "series_uid": ["d1", "g1", "d2", "g2", "d3", "g3"],
                             "series_type": ["dce", "seg"] * 3})
    labels = pd.DataFrame({"patient_id": ["100001", "100002", "100003"], "hr": [1, 0, 1], "her2": [0, 1, 1],
                           "pcr": [0, 1, 0], "age": [44.0, 51.5, 60], "sbr_grade": ["", "III", ""]})
    dce = pd.DataFrame({"study_uid": ["s1", "s2", "s3"], "status": ["converted", "skipped_existing", "failed"],
                        "phase_series": ["d1_ph0|d1_ph1|d1_ph2", "d2_ph0|d2_ph1", ""], "n_phases": [3, 2, 0],
                        "manufacturer": ["GE", "SIEMENS", ""], "field_strength": [1.5, 3, ""], "error": ["", "", "boom"]})
    masks = pd.DataFrame({"patient_id": ["100001"], "study_id": ["s1"], "series_id": ["d1_ph0"], "slice_id": [""],
                          "path": ["../masks/d1_ftv.nii.gz"]})
    cohort, audit, manifest = ext.build_ispy2_cohort(selected, labels, dce, masks)
    assert cohort["patient_id"].tolist() == ["ISPY2_100001", "ISPY2_100002"]
    first = cohort.iloc[0]
    assert (first["series_uids"], first["phase_count"], first["subtype"], first["mask_available"]) == \
        ("d1_ph0|d1_ph1|d1_ph2", "3", "luminal_a", "1")
    assert cohort.iloc[1][["subtype", "grade", "pcr", "field_strength", "er"]].tolist() == \
        ["her2_enriched", "3", "1", "3", ""]
    assert audit.set_index("study_id").at["s3", "reason"] == "failed"
    assert manifest["path"].tolist() == ["masks/d1_ftv.nii.gz"] and manifest["patient_id"].tolist() == ["ISPY2_100001"]


def test_tcga_cohort():
    manifest = pd.DataFrame({"patient_id": ["TCGA-A", "TCGA-B", "TCGA-C"], "study_id": ["s1", "s2", "s3"]})
    study_table = pd.DataFrame({"patient_id": ["TCGA-A", "TCGA-B"], "study_id": ["s1", "s2"],
                                "series_uids": ["u1|u2.p0|u2.p1", "u3"], "study_status": ["ok", "missing_pre_contrast"],
                                "manufacturer": ["GE MEDICAL SYSTEMS", "GE"]})
    labels = pd.DataFrame({"patient_id": ["TCGA-A"], "er_pos": [1.0], "pr_pos": [0.0], "hr_pos": [1.0],
                           "her2_pos": [float("nan")], "age_at_diagnosis": [55], "research_rs": [100.0]})
    cohort, audit, masks = ext.build_tcga_cohort(manifest, study_table, labels)
    assert masks is None and len(cohort) == 1
    row = cohort.iloc[0]
    assert row[["phase_count", "er", "pr", "her2", "hr_pos", "subtype", "rs_research", "pcr", "oncotype_score"]].tolist() \
        == ["3", "1", "0", "", "1", "", "100", "", ""]
    assert dict(zip(audit["study_id"], audit["reason"])) == {"s1": "", "s2": "missing_pre_contrast", "s3": "not_converted"}


def test_mama_cohort_ignores_tumor_subtype():
    info = pd.DataFrame({"patient_id": ["ISPY1_1001", "NACT_01", "DUKE_001"], "dataset": ["ISPY1", "NACT", "DUKE"],
                         "hr": [0, 1, 1], "her2": [1, None, 0], "er": [0, 1, 1], "pr": [0, 0, 1], "pcr": [1, 0, 0],
                         "age": [40, 50, 60], "tumor_subtype": ["luminal_a", "x", "y"],
                         "nottingham_grade": ["high", None, "low"], "field_strength": [1.5, 1.5, 3.0],
                         "manufacturer": ["GE", "GE", "SIEMENS"], "oncotype_score": [None, None, 12]})
    study = pd.DataFrame({"patient_id": ["ISPY1_1001"], "study_id": ["mamamia-ISPY1_1001"], "case_id": ["ISPY1_1001"],
                          "series_uids": ["mamamia-ISPY1_1001-0000|mamamia-ISPY1_1001-0001"]})
    audit_in = pd.DataFrame({"case_id": ["ISPY1_1001", "NACT_01"], "status": ["ok", "missing_images"]})
    masks = pd.DataFrame({"patient_id": ["ISPY1_1001"], "study_id": ["mamamia-ISPY1_1001"], "path": ["masks/x.nii.gz"]})
    cohort, audit, manifest = ext.build_mama_cohort(info, study, audit_in, masks, ["ISPY1", "NACT"])
    row = cohort.iloc[0]
    assert row[["subtype", "grade", "hr_pos", "her2", "pcr", "mask_available", "collection"]].tolist() == \
        ["her2_enriched", "3", "0", "1", "1", "1", "ISPY1"]
    assert audit.set_index("patient_id").at["NACT_01", "reason"] == "missing_images"
    assert "DUKE_001" not in set(audit["patient_id"]) and len(manifest) == 1


def test_cohort_command_writes_contract_files(tmp_path):
    root = tmp_path / "ext"
    ds = root / "tcga_breast"
    (ds / "tables").mkdir(parents=True)
    pd.DataFrame({"patient_id": ["TCGA-A"], "study_id": ["s1"]}).to_csv(ds / "tcga_dce_manifest.csv", index=False)
    pd.DataFrame({"patient_id": ["TCGA-A"], "study_id": ["s1"], "series_uids": ["a|b"], "study_status": ["ok"]}
                 ).to_csv(ds / "tables" / "tcga_study_table.csv", index=False)
    pd.DataFrame({"patient_id": ["TCGA-A"], "er_pos": [1.0]}).to_csv(ds / "tables" / "tcga_labels.csv", index=False)
    assert ext.main(["external-cohort", "--dataset", "tcga_breast", "--external_root", str(root)]) == 0
    cohort = pd.read_csv(ds / "cohort.csv", dtype=str, keep_default_na=False)
    assert tuple(cohort.columns) == ext.COHORT_COLUMNS and cohort.at[0, "series_uids"] == "a|b"
    assert tuple(pd.read_csv(ds / "cohort_audit.csv").columns) == ext.AUDIT_COLUMNS
    assert not (ds / "masks_manifest.csv").exists()
    with pytest.raises(ext.ExternalError, match="own loader"):
        ext.cohort("duke", root)


@pytest.mark.parametrize("change, message", [
    ({"series_uids": "a"}, "phase_count"), ({"subtype": "luminal"}, "subtype"), ({"pcr": "2"}, "pcr"),
    ({"grade": "4"}, "grade"), ({"collection": ""}, "empty collection")])
def test_validate_cohort(change, message):
    row = {c: "" for c in ext.COHORT_COLUMNS}
    row.update(patient_id="p", study_id="s", collection="C", series_uids="a|b", phase_count="2")
    ext.validate_cohort(pd.DataFrame([row]))
    row.update(change)
    if "series_uids" in change:
        row["phase_count"] = "1"
    with pytest.raises(ext.ExternalError, match=message):
        ext.validate_cohort(pd.DataFrame([row]))


def test_subtype_codes():
    assert [ext.subtype_from(h, e) for h, e in ((1, 0), (1, 1), (0, 1), (0, 0), ("", 1))] == \
        ["luminal_a", "luminal_b", "her2_enriched", "triple_negative", ""]


def test_http_resume_handles_416(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(b"done")

    def opener(url, headers):
        raise urllib.error.HTTPError(url, 416, "range", {}, None)

    ext._http_to_part("https://x", part, headers={}, resume=True, opener=opener)
    assert part.read_bytes() == b"done"


def test_reorient_is_lossless_and_keeps_world_positions(tmp_path):
    """Sagittal volume (and its mask) -> LPS by axis permutation/flip: same voxel values, each voxel keeps its
    scanner position, idempotent, reported."""
    import nibabel as nib

    root = tmp_path / "ispy2"
    (root / "nifti").mkdir(parents=True)
    (root / "masks").mkdir()
    # sagittal-like: i -> A (anterior), j -> I (inferior), k -> R (right)
    affine = np.array([[0.0, 0.0, 1.5, -40.0], [0.8, 0.0, 0.0, -90.0], [0.0, -0.8, 0.0, 60.0], [0, 0, 0, 1.0]])
    data = np.arange(5 * 6 * 4, dtype=np.int16).reshape(5, 6, 4)
    nib.save(nib.Nifti1Image(data, affine), str(root / "nifti" / "u1.nii.gz"))
    mask = np.zeros((5, 6, 4), np.uint8)
    mask[1, 2, 3] = 1
    nib.save(nib.Nifti1Image(mask, affine), str(root / "masks" / "m1.nii.gz"))
    assert "".join(nib.aff2axcodes(affine)) == "AIR"
    frame = ext.reorient_tree(root, "LPS")
    assert sorted(frame["action"]) == ["reoriented", "reoriented"]
    out = nib.load(str(root / "nifti" / "u1.nii.gz"))
    assert "".join(nib.aff2axcodes(out.affine)) == "LPS" and out.get_data_dtype() == np.int16
    values = np.asanyarray(out.dataobj)
    assert sorted(values.ravel().tolist()) == sorted(data.ravel().tolist())
    for index in [(0, 0, 0), (4, 5, 3), (2, 1, 3)]:                        # same value at the same scanner point
        world = affine @ np.array([*index, 1.0])
        new_index = np.rint(np.linalg.inv(out.affine) @ world)[:3].astype(int)
        assert values[tuple(new_index)] == data[index]
    m = nib.load(str(root / "masks" / "m1.nii.gz"))
    world = affine @ np.array([1, 2, 3, 1.0])
    assert np.asanyarray(m.dataobj)[tuple(np.rint(np.linalg.inv(m.affine) @ world)[:3].astype(int))] == 1
    again = ext.reorient_tree(root, "LPS")
    assert (again["action"].tail(2) == "unchanged").all() and len(again) == 4      # report appended, no-op
    with pytest.raises(ext.ExternalError):
        ext.reorient_tree(root, "LLS")
