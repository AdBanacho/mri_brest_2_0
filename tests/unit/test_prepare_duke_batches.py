"""Duke in batches: DICOM is deleted only after its NIfTI was read back and equals it; converted series are not
downloaded again; downloads stop before the storage or file limit."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pydicom", reason="pydicom not installed (pip install .[prepare])")
nib = pytest.importorskip("nibabel")

from pydicom.uid import generate_uid  # noqa: E402

from mribreast.prepare import cli  # noqa: E402
from mribreast.prepare import dicom_to_nifti as d2n  # noqa: E402
from mribreast.prepare import external as ext  # noqa: E402
from mribreast.prepare.nbia import COMPLETE_MARKER  # noqa: E402
from tests.unit.test_prepare_dicom_to_nifti import SLICES, _write_series  # noqa: E402
from tests.unit.test_prepare_external import _zip  # noqa: E402


def _series(download, files=SLICES):
    uid = generate_uid()
    path = _write_series(download / uid, uid, generate_uid())
    (path / COMPLETE_MARKER).write_text(json.dumps({"series_uid": uid, "files": files}))
    return uid


def _convert(download, nifti, **kwargs):
    return {r["series_uid"]: r["status"] for r in d2n.convert_tree(download, nifti, purge_verified=True, **kwargs)}


def test_verified_dicom_is_deleted_and_the_rest_is_kept(tmp_path):
    dl, out = tmp_path / "dl", tmp_path / "nifti"
    good, short = _series(dl), _series(dl, files=SLICES + 1)      # short: a slice went missing after the download
    unmarked = generate_uid()
    _write_series(dl / unmarked, unmarked, generate_uid())        # not downloaded by us: no marker
    assert _convert(dl, out) == {good: "converted", short: "verify_failed", unmarked: "verify_failed"}
    assert not (dl / good).exists() and (dl / short).is_dir() and (dl / unmarked).is_dir()
    assert d2n.is_verified(out, good) and not d2n.is_verified(out, short)
    info = json.loads((out / "_conversion" / f"{good}.json").read_text())
    assert info["instance_numbers"] == list(range(1, SLICES + 1)) and len(info["files"]) == SLICES
    with open(out / f"{good}.nii.gz", "ab") as handle:            # the file changed later: no longer trusted
        handle.write(b"x")
    assert not d2n.is_verified(out, good)


def test_verified_deletion_with_reorientation(tmp_path):
    dl, out = tmp_path / "dl", tmp_path / "nifti"
    uid = generate_uid()
    path = _write_series(dl / uid, uid, generate_uid(), iop=(-1, 0, 0, 0, -1, 0))
    (path / COMPLETE_MARKER).write_text(json.dumps({"series_uid": uid, "files": SLICES}))
    assert _convert(dl, out, orientation="LPS") == {uid: "converted"}
    assert not (dl / uid).exists() and d2n.is_verified(out, uid)
    assert "".join(nib.aff2axcodes(nib.load(str(out / f"{uid}.nii.gz")).affine)) == "LPS"


@pytest.mark.parametrize("damage", ["reversed", "voxel", "affine", "truncated", "sidecar"])
def test_existing_nifti_that_differs_keeps_its_dicom(tmp_path, damage):
    dl, out = tmp_path / "dl", tmp_path / "nifti"
    uid = _series(dl)
    d2n.convert_tree(dl, out)
    path = out / f"{uid}.nii.gz"
    image = nib.load(str(path))
    data, affine = np.asarray(image.dataobj).copy(), image.affine.copy()
    if damage == "reversed":
        data = data[:, :, ::-1]
    elif damage == "voxel":
        data[0, 0, 0] += 1
    elif damage == "affine":
        affine[2, 3] += 1.0
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:-12])
    elif damage == "sidecar":
        side = out / "_conversion" / f"{uid}.json"
        info = json.loads(side.read_text())
        side.write_text(json.dumps({**info, "files": info["files"][::-1]}))
    else:
        nib.save(nib.Nifti1Image(data, affine), str(path))
    assert _convert(dl, out) == {uid: "verify_failed"}
    assert len(list((dl / uid).glob("*.dcm"))) == SLICES


def test_links_are_never_followed(tmp_path):
    dl, elsewhere = tmp_path / "dl", tmp_path / "elsewhere"
    dl.mkdir()
    uid = _series(elsewhere)
    (dl / uid).symlink_to(elsewhere / uid, target_is_directory=True)
    assert _convert(dl, tmp_path / "nifti") == {uid: "verify_failed"}
    assert len(list((elsewhere / uid).glob("*.dcm"))) == SLICES


def test_interrupted_removal_and_unreadable_series(tmp_path):
    dl, out = tmp_path / "dl", tmp_path / "nifti"
    uid, unknown = _series(dl), generate_uid()
    _convert(dl, out)
    (dl / f"{d2n.REMOVING}{uid}").mkdir()
    (dl / f"{d2n.REMOVING}{unknown}").mkdir()
    bad, good = _series(dl), _series(dl)
    file = next((dl / bad).glob("*.dcm"))
    file.write_bytes(file.read_bytes()[:-4])                      # truncated pixels
    status = _convert(dl, out)
    assert status[good] == "converted" and status[bad] == "failed" and (dl / bad).is_dir()
    assert not (dl / f"{d2n.REMOVING}{uid}").exists() and (dl / f"{d2n.REMOVING}{unknown}").exists()


def test_report_covers_all_batches(tmp_path, monkeypatch):
    dl, out = tmp_path / "dl", tmp_path / "nifti"
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    argv = ["dicom-to-nifti", "--download_root", str(dl), "--image_root", str(out), "--purge_verified"]
    first = _series(dl)
    assert cli.main(argv) == 0
    killed = _series(dl)
    _convert(dl, out)                                             # job killed before it wrote its report
    second = _series(dl)
    assert cli.main(argv) == 0
    report = pd.read_csv(out / "_conversion" / "conversion_report.csv", dtype=str)
    assert dict(zip(report["series_uid"], report["status"])) == dict.fromkeys((first, killed, second), "converted")
    assert (out / "_conversion" / "conversion_run.txt").read_text() == "77\n"
    assert cli.main(argv) == 0                                    # nothing left to convert: the report stays
    assert len(pd.read_csv(out / "_conversion" / "conversion_report.csv")) == 3


class _Client:
    def __init__(self, failures=0):
        self.asked, self.failures = [], failures

    def get_series_zip(self, uid):
        self.asked.append(uid)
        if self.failures:
            self.failures -= 1
            raise OSError("connection reset")
        return _zip(10)


@pytest.fixture
def duke(tmp_path, monkeypatch):
    listing = pd.DataFrame({"series_uid": [f"1.{i}" for i in range(8)], "patient_id": "P", "study_id": "S",
                            "source": "nbia", "image_count": "10", "bytes": "1000", "role": "dce", "path": ""})
    monkeypatch.setitem(ext.DERIVERS, "duke", lambda *a, **k: (listing.copy(), {}, {}))
    ext.select("duke", tmp_path)
    return tmp_path


def _state(files=0, used=0.0):
    return {"root": "/s", "source": "hpc-fs", "bytes": used, "bytes_limit": 1e6, "files": files, "files_limit": 1000}


def _get(root, client, **kwargs):
    return ext.download("duke", root, nbia_client=client, log=lambda _: None, retry_wait=0,
                        **{"storage": _state(), **kwargs})


def test_batches_cover_the_list_and_skip_converted(duke, monkeypatch):
    monkeypatch.setattr(d2n, "is_verified", lambda root, uid: uid == "1.4")
    client, seen = _Client(), []
    for k in range(4):
        code, frame = _get(duke, client, shard=k, num_shards=4)
        assert code == 0
        seen += frame["series_uid"].tolist()
    assert sorted(seen) == [f"1.{i}" for i in range(8)]
    assert sorted(client.asked) == [f"1.{i}" for i in range(8) if i != 4]


def test_rerun_of_a_fully_converted_batch(duke, monkeypatch):
    monkeypatch.setattr(d2n, "is_verified", lambda root, uid: True)
    client = _Client()
    code, frame = _get(duke, client, num_shards=4)
    assert code == 0 and client.asked == []
    assert frame["status"].tolist() == ["skipped_converted"] * 2


def test_download_retries_then_reports(duke):
    assert _get(duke, _Client(failures=2), num_shards=8)[0] == 0
    code, frame = _get(duke, _Client(failures=3), shard=1, num_shards=8)
    assert code == 1 and frame["status"].tolist() == ["failed"]


def test_storage_limits_stop_before_the_first_request(duke):
    for state in (_state(files=900), _state(used=940_000.0)):
        client = _Client()
        with pytest.raises(ext.ExternalError, match="not enough storage"):
            _get(duke, client, storage=state)
        assert client.asked == []


HPC_FS = """Name           Used space      Limit   %QuotaUsage   |     Files     Limit   %QuotaUsage
----           ----------      -----   -----------   |     -----     -----   -----------
$HOME             5.90GiB   10.00GiB         59.0%   |     75526    100000         75.5%
$SCRATCH        148.73GiB   10.00TiB          1.5%   |    126416   1000000         12.6%
$PLG_GROUPS_STORAGE(grp)    1.13TiB    1.95TiB         57.8%   |   1741328         0          0.0%
"""


def test_quota_of_the_right_file_system(tmp_path, monkeypatch):
    for name in ("HOME", "SCRATCH", "PLG_GROUPS_STORAGE"):
        monkeypatch.setenv(name, str(tmp_path / name))
    state = ext.storage_state(tmp_path / "SCRATCH" / "a" / "b", lambda: HPC_FS)
    assert (state["files"], state["files_limit"], state["bytes_limit"]) == (126416, 1000000, 10 * 2**40)
    assert ext.storage_state(tmp_path / "PLG_GROUPS_STORAGE" / "grp" / "x", lambda: HPC_FS)["files_limit"] == 0
    assert ext.storage_state(tmp_path / "other", lambda: HPC_FS)["source"] == "disk"

    def missing():
        raise FileNotFoundError("hpc-fs")

    assert ext.storage_state(tmp_path / "SCRATCH", missing)["source"] == "disk"


def test_workers_give_the_same_report_files_and_deletions(tmp_path):
    dl, good = tmp_path / "dl", []
    for _ in range(4):
        good.append(_series(dl))
    short = _series(dl, files=SLICES + 1)
    (dl / "not-a-series").mkdir()
    shutil.copytree(dl, tmp_path / "dl2")
    one = d2n.convert_tree(dl, tmp_path / "a", purge_verified=True, orientation="LPS")
    many = d2n.convert_tree(tmp_path / "dl2", tmp_path / "b", purge_verified=True, orientation="LPS", workers=3)
    assert [(r["series_uid"], r["status"]) for r in one] == [(r["series_uid"], r["status"]) for r in many]
    assert {r["status"] for r in many} == {"converted", "verify_failed", "failed"}
    assert sorted(p.name for p in (tmp_path / "dl2").iterdir()) == sorted([short, "not-a-series"])
    for uid in good:
        a, b = (nib.load(str(tmp_path / x / f"{uid}.nii.gz")) for x in "ab")
        assert np.array_equal(np.asanyarray(a.dataobj), np.asanyarray(b.dataobj)) and np.array_equal(a.affine, b.affine)
