"""Small, dependency-free helpers for audited, atomic artifacts."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from mribreast import MANIFEST_SCHEMA_VERSION, __version__

COMPLETE_FLAG = "COMPLETE"
FINGERPRINT_SKIP_DIRS = frozenset({"_conversion"})   # dicom_to_nifti.SIDE_CAR_DIR: metadata, not image content
TRACKED_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch", "monai",
                    "pytorch-lightning", "torchmetrics", "nibabel", "openpyxl", "joblib", "pillow", "tifffile")


class ArtifactMismatch(RuntimeError):
    """Saved artifacts do not belong to the requested configuration/data."""


# ----------------------------------------------------------------------------- frozen (archived) results
FROZEN_FLAG = "FROZEN"
ARCHIVE_MANIFEST = "ARCHIVE_MANIFEST.csv"
ARCHIVE_INFO = "ARCHIVE.json"


class FrozenArtifactError(RuntimeError):
    """A stage tried to write into (or delete) a results tree that was frozen with ``python -m mribreast archive``."""


def frozen_marker(path: str | os.PathLike) -> Path | None:
    """The ``FROZEN`` file guarding ``path`` (in ``path`` itself or any ancestor), or ``None``."""
    current = Path(path).resolve()
    for candidate in (current, *current.parents):
        marker = candidate / FROZEN_FLAG
        if marker.is_file():
            return marker
    return None


def assert_writable(path: str | os.PathLike, purpose: str) -> None:
    """Refuse to write ``purpose`` output below a frozen tree (archived results are never overwritten)."""
    marker = frozen_marker(path)
    if marker is not None:
        raise FrozenArtifactError(f"{purpose}: {path} is inside the frozen results tree {marker.parent} "
                                  f"({marker}); write to a new root instead (e.g. runs/campaign_v2)")


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_tree(source: str | os.PathLike, dest: str | os.PathLike, *, label: str = "",
                 freeze_source: bool = False) -> dict[str, Any]:
    """Copy ``source`` to a new ``dest``, write a SHA-256 manifest + provenance, and freeze ``dest``.

    ``dest`` must not exist (an archive is written once). The copy is checked against the manifest before
    ``FROZEN`` is written. ``freeze_source`` also freezes the original tree so no later run overwrites it.
    """
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"archive source {source} is not a directory")
    if dest.exists():
        raise FileExistsError(f"archive destination {dest} already exists (archives are written once)")
    if dest == source or source in dest.parents:
        raise ValueError("archive destination must be outside the source tree")
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
    shutil.copytree(source, tmp, ignore=shutil.ignore_patterns(FROZEN_FLAG, ARCHIVE_MANIFEST, ARCHIVE_INFO))
    rows = []
    for file in sorted(p for p in tmp.rglob("*") if p.is_file()):
        rel = file.relative_to(tmp).as_posix()
        original = source / rel
        digest = _sha256(file)
        if digest != _sha256(original):
            shutil.rmtree(tmp, ignore_errors=True)
            raise RuntimeError(f"archive copy of {rel} differs from the source")
        rows.append((rel, file.stat().st_size, digest))
    manifest = "relative_path,bytes,sha256\n" + "".join(f"{r},{b},{h}\n" for r, b, h in rows)
    (tmp / ARCHIVE_MANIFEST).write_text(manifest, encoding="utf-8")
    info = {"label": label, "source": str(source), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": len(rows), "bytes": sum(b for _, b, _ in rows),
            "manifest_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest(), "code_version": code_version()}
    (tmp / ARCHIVE_INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (tmp / FROZEN_FLAG).write_text(f"frozen archive {label or dest.name}; see {ARCHIVE_INFO}\n", encoding="utf-8")
    os.replace(tmp, dest)
    if freeze_source:
        (source / FROZEN_FLAG).write_text(f"frozen: archived to {dest} ({info['created_utc']})\n", encoding="utf-8")
    return info


def verify_archive(dest: str | os.PathLike) -> list[str]:
    """Problems found when re-hashing an archive against its manifest (empty list = intact)."""
    dest = Path(dest)
    problems = []
    listed = set()
    for line in (dest / ARCHIVE_MANIFEST).read_text(encoding="utf-8").splitlines()[1:]:
        rel, size, digest = line.rsplit(",", 2)
        listed.add(rel)
        file = dest / rel
        if not file.is_file():
            problems.append(f"missing {rel}")
        elif file.stat().st_size != int(size) or _sha256(file) != digest:
            problems.append(f"changed {rel}")
    extra = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} - listed
    problems += [f"unlisted {rel}" for rel in sorted(extra - {ARCHIVE_MANIFEST, ARCHIVE_INFO, FROZEN_FLAG})]
    return problems


def file_fingerprint(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def paths_fingerprint(paths: Mapping[str, str | os.PathLike | None], *, directory_mode: str = "listing") -> dict[str, str]:
    """Fingerprint each configured input.

    Files -> content hash. Directories -> hash of sorted (relative name, size) listing
    (contents of large imaging trees are not hashed; caches are keyed separately).
    Missing/empty -> "absent". Converter sidecars (``_conversion/``, metadata written next to the NIfTI and
    restorable later) are left out, so adding them never changes a ``train_id``; a tree without them hashes
    exactly as before. What the sidecars change (the box reading) enters the identity via ``box_convention``.
    """
    out: dict[str, str] = {}
    for key, value in paths.items():
        if not value:
            out[key] = "absent"
            continue
        path = Path(value)
        if path.is_file():
            out[key] = file_fingerprint(path)
        elif path.is_dir():
            digest = hashlib.sha256()
            for child in sorted(p for p in path.rglob("*")
                                if p.is_file() and p.relative_to(path).parts[0] not in FINGERPRINT_SKIP_DIRS):
                digest.update(f"{child.relative_to(path).as_posix()}\0{child.stat().st_size}\0".encode())
            out[key] = "dir-listing:" + digest.hexdigest()
        else:
            out[key] = "absent"
    return out


def code_version(repo_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """Package version + git SHA/dirty flag when available (never fails)."""
    info: dict[str, Any] = {"package": "mribreast", "version": __version__, "git_sha": None, "git_dirty": None}
    repo = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[3]
    with contextlib.suppress(Exception):
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if sha.returncode == 0:
            info["git_sha"] = sha.stdout.strip()
            dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=10)
            info["git_dirty"] = bool(dirty.stdout.strip())
    return info


def environment_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_text_atomic(path: str | os.PathLike, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def write_json_atomic(path: str | os.PathLike, payload: Any) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def read_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def is_complete(directory: str | os.PathLike) -> bool:
    return (Path(directory) / COMPLETE_FLAG).is_file()


def mark_complete(directory: str | os.PathLike, payload: Mapping[str, Any] | None = None) -> None:
    body = {"schema_version": MANIFEST_SCHEMA_VERSION, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    body.update(payload or {})
    write_json_atomic(Path(directory) / COMPLETE_FLAG, body)


@contextlib.contextmanager
def atomic_dir(final: str | os.PathLike, *, replace_incomplete: bool = True) -> Iterator[Path]:
    """Build a directory in a sibling temp dir and publish it with one rename.

    * If ``final`` exists and is complete -> FileExistsError (callers check first).
    * If ``final`` exists but is incomplete (interrupted run) -> it is removed
      before publishing when ``replace_incomplete``.
    The caller must call :func:`mark_complete` on the yielded directory before
    the block ends for the result to count as finished.
    """
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists() and is_complete(final):
        raise FileExistsError(f"already complete: {final}")
    staging = Path(tempfile.mkdtemp(prefix=f".{final.name}.staging-", dir=final.parent))
    try:
        yield staging
        if final.exists():
            if not replace_incomplete:
                raise FileExistsError(f"incomplete artifact exists: {final}")
            trash = final.with_name(f".{final.name}.trash-{os.getpid()}-{time.time_ns()}")
            os.replace(final, trash)
            shutil.rmtree(trash, ignore_errors=True)
        os.replace(staging, final)
        _fsync_dir(final.parent)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
