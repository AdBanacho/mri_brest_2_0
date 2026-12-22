"""Archived (frozen) results are copied with checksums and never written into again (Task 0, 2026-12-22)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mribreast import cli
from mribreast.artifacts import (FROZEN_FLAG, FrozenArtifactError, archive_tree, assert_writable, frozen_marker,
                                 verify_archive)
from mribreast.config import schema


def _results(root: Path) -> Path:
    (root / "validation" / "tr-abc" / "ev-a0.5-1234").mkdir(parents=True)
    (root / "validation" / "tr-abc" / "ev-a0.5-1234" / "metrics.json").write_text('{"auc": 0.52}')
    (root / "summary").mkdir()
    (root / "summary" / "summary.csv").write_text("run,auc\nB01,0.52\n")
    return root


def test_archive_copies_hashes_and_freezes(tmp_path):
    src = _results(tmp_path / "campaign")
    dest = tmp_path / "archive" / "oncotype_v1"
    info = archive_tree(src, dest, label="oncotype_v1", freeze_source=True)
    assert info["files"] == 2
    assert (dest / FROZEN_FLAG).is_file() and (src / FROZEN_FLAG).is_file()
    assert (dest / "summary" / "summary.csv").read_text() == "run,auc\nB01,0.52\n"
    assert verify_archive(dest) == []


def test_archive_is_written_once(tmp_path):
    src = _results(tmp_path / "campaign")
    dest = tmp_path / "a"
    archive_tree(src, dest)
    with pytest.raises(FileExistsError):
        archive_tree(src, dest)
    with pytest.raises(ValueError):
        archive_tree(src, src / "inside")


def test_verify_detects_changed_missing_and_extra_files(tmp_path):
    dest = tmp_path / "a"
    archive_tree(_results(tmp_path / "campaign"), dest)
    (dest / "summary" / "summary.csv").write_text("run,auc\nB01,0.99\n")
    (dest / "validation" / "tr-abc" / "ev-a0.5-1234" / "metrics.json").unlink()
    (dest / "new.txt").write_text("x")
    problems = verify_archive(dest)
    assert "changed summary/summary.csv" in problems
    assert "missing validation/tr-abc/ev-a0.5-1234/metrics.json" in problems
    assert "unlisted new.txt" in problems


def test_frozen_marker_applies_to_descendants(tmp_path):
    (tmp_path / "runs" / "campaign").mkdir(parents=True)
    assert frozen_marker(tmp_path / "runs" / "campaign" / "summary") is None
    (tmp_path / "runs" / "campaign" / FROZEN_FLAG).write_text("frozen")
    assert frozen_marker(tmp_path / "runs" / "campaign" / "summary" / "paper") == tmp_path / "runs" / "campaign" / FROZEN_FLAG
    with pytest.raises(FrozenArtifactError, match="frozen results tree"):
        assert_writable(tmp_path / "runs" / "campaign" / "validation", "validate")
    assert_writable(tmp_path / "runs" / "campaign_v2", "validate")  # sibling root stays writable


def test_stages_refuse_frozen_roots(tmp_path):
    src = _results(tmp_path / "campaign")
    (src / FROZEN_FLAG).write_text("frozen")
    with pytest.raises(schema.ConfigError, match="frozen"):
        cli.cmd_summarize(["--validation_root", str(src / "validation"), "--summary_root", str(src / "summary")])
    with pytest.raises(schema.ConfigError, match="frozen"):
        cli._run_paper(src / "validation", src / "summary" / "paper", reference=None, runs=[], label_items=[],
                       checkpoint_root=None, cohort_dir=None, n_boot=10, seed=0, targets=[0.9], formats=["png"],
                       include_incomplete=False, primary_comparison=None)


def test_archive_command(tmp_path, capsys):
    src = _results(tmp_path / "campaign")
    dest = tmp_path / "archive"
    assert cli.main(["archive", "--source", str(src), "--dest", str(dest), "--label", "v1"]) == 0
    assert cli.main(["archive", "--verify", str(dest)]) == 0
    assert "intact" in capsys.readouterr().out


def test_image_root_fingerprint_ignores_converter_sidecars(tmp_path):
    """Restoring _conversion/ sidecars (box_convention=tcia) must not change train_ids of existing runs."""
    from mribreast.artifacts import paths_fingerprint

    root = tmp_path / "nifti"
    root.mkdir()
    (root / "1.2.3.nii.gz").write_bytes(b"x" * 10)
    before = paths_fingerprint({"image_root": root})
    (root / "_conversion").mkdir()
    (root / "_conversion" / "1.2.3.json").write_text('{"files": []}')
    assert paths_fingerprint({"image_root": root}) == before
    (root / "1.2.4.nii.gz").write_bytes(b"y")
    assert paths_fingerprint({"image_root": root}) != before          # real image changes still count
