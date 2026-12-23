"""Deterministic volume cache for prepared phases and subtraction images (target grid only).

Key (``cache_key``) = sha256 of canonical JSON::

    {cache_schema_version, kind, sources: [{uid, size, head_sha256, tail_sha256 (+ mtime_ns)}],
     target_size, normalisation, resize_backend, align_corners, dtype}

so entries built with different preparation options, backends or source files never share a
filename, while everything that does not change the array (``image_root`` path, ``box_mode``,
margins, model, ``phase_count``, ...) is left out, so every run/config with the same preparation
reuses the same entries.

Source fingerprint (``source_fingerprint``): size + sha256 of the first and of the last 64 KiB.
For gzip files (``.nii.gz``) the last 8 bytes are the CRC32 and length of the whole uncompressed
stream, so the fingerprint follows the content and survives copies/``touch``/rsync (no mtime).
Uncompressed files additionally carry ``mtime_ns`` (a change in the middle would otherwise go
unnoticed).

Entry layout: ``<root>/<kind>/<key[:2]>/<key>.npz`` (uncompressed zip: ``data`` float32
``[*S]``, ``affine`` float64 4x4, ``version``) + ``<key>.json`` (key payload, for audits) +
``<key>.lock``.  Uncompressed because z-scored float32 hardly compresses (gzip saves ~10 %) while
inflating it was ~10x slower than reading the npz (0.30 s vs 0.03 s per 256x256x64 phase).
Integrity: zip stores a CRC32 per member and ``np.load`` verifies it, so a truncated or damaged
entry raises and is rebuilt from the read-only sources.

Concurrency: readers hold a shared lock while reading; a builder takes the exclusive lock,
re-checks, removes stale temp files of the same key left by killed jobs, writes a temp file in the
entry directory (same filesystem), fsyncs it and publishes it with ``os.replace``.  Even without
coherent locks (Lustre ``localflock``/``noflock``, see :mod:`.locking`) readers only ever see
complete entries; at worst an entry is built twice.  Augmentations are never cached.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
import warnings
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mribreast.imaging.locking import ReadWriteFileLock

CACHE_SCHEMA_VERSION = 2
ENTRY_SUFFIX = ".npz"
_HEAD_BYTES = 1 << 16
_GZIP_MAGIC = b"\x1f\x8b"
STALE_TEMP_SECONDS = 3600.0     # temp files of a key older than this are leftovers of a killed builder


class CorruptCacheError(RuntimeError):
    """A cache entry exists but cannot be read or fails its integrity check."""


def source_fingerprint(path: str | os.PathLike) -> dict[str, Any]:
    """Content fingerprint: size + sha256 of the first and last 64 KiB (+ mtime_ns unless gzip)."""
    path = Path(path)
    stat = path.stat()
    size = int(stat.st_size)
    with open(path, "rb") as handle:
        head = handle.read(_HEAD_BYTES)
        handle.seek(max(0, size - _HEAD_BYTES))
        tail = handle.read(_HEAD_BYTES)
    out: dict[str, Any] = {"size": size, "head_sha256": hashlib.sha256(head).hexdigest(),
                           "tail_sha256": hashlib.sha256(tail).hexdigest()}
    if not head.startswith(_GZIP_MAGIC):
        out["mtime_ns"] = int(stat.st_mtime_ns)
    return out


def cache_key_payload(kind: str, sources: Sequence[tuple[str, str | os.PathLike]],
                      params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "kind": kind,
        "sources": [{"uid": uid, **source_fingerprint(path)} for uid, path in sources],
        **{k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(params.items())},
    }


def cache_key(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def array_checksum(data: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(data, dtype=np.float32).tobytes()).hexdigest()


def _is_corruption(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (CorruptCacheError, EOFError, zipfile.BadZipFile, zlib.error, KeyError)):
            return True
        if isinstance(current, OSError) and not isinstance(current, PermissionError):
            message = str(current).lower()
            if "bytes" in message and ("expected" in message or "got" in message):
                return True
        if isinstance(current, ValueError):
            message = str(current).lower()
            if any(word in message for word in ("buffer", "reshape", "header", "pickle", "npy", "array")):
                return True
        current = current.__cause__ or current.__context__
    return False


def _remove_stale_temps(path: Path, older_than: float = STALE_TEMP_SECONDS) -> None:
    """Delete temp files of this entry left by a killed builder (called under the exclusive lock)."""
    now = time.time()
    with contextlib.suppress(FileNotFoundError):
        for candidate in path.parent.glob(f".{path.stem}*"):
            with contextlib.suppress(OSError):
                if now - candidate.stat().st_mtime > older_than:
                    candidate.unlink()


def _publish_bytes(path: Path, write: Callable[[Any], None], suffix: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=suffix, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def save_entry(path: Path, data: np.ndarray, affine: np.ndarray, payload: Mapping[str, Any] | None = None) -> None:
    """Write an uncompressed npz to a temp file beside ``path`` and publish it atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(data, dtype=np.float32)
    affine = np.asarray(affine, dtype=np.float64)
    _publish_bytes(path, lambda h: np.savez(h, data=data, affine=affine,
                                            version=np.asarray(CACHE_SCHEMA_VERSION)), ENTRY_SUFFIX)
    if payload is not None:
        meta = path.with_suffix(".json")
        record = {**dict(payload), "shape": list(data.shape), "dtype": "float32",
                  "voxel_sha256": array_checksum(data)}
        text = json.dumps(record, indent=2, sort_keys=True, default=str).encode("utf-8")
        _publish_bytes(meta, lambda h: h.write(text), ".tmp")


def load_entry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an entry (``np.load`` verifies each member's zip CRC32; ``CorruptCacheError`` otherwise)."""
    # own file handle: closed even when the zip is unreadable (Windows cannot replace an open file)
    with open(path, "rb") as handle, np.load(handle, allow_pickle=False) as archive:
        if int(archive["version"]) != CACHE_SCHEMA_VERSION:
            raise CorruptCacheError(f"{path}: cache schema {int(archive['version'])} != {CACHE_SCHEMA_VERSION}")
        data = archive["data"]
        affine = archive["affine"]
    if data.dtype != np.float32 or affine.shape != (4, 4):
        raise CorruptCacheError(f"{path}: unexpected dtype {data.dtype} / affine shape {affine.shape}")
    return np.ascontiguousarray(data), np.asarray(affine, dtype=np.float64)


@dataclass(frozen=True)
class CacheResult:
    data: np.ndarray
    affine: np.ndarray
    key: str
    path: Path | None
    built: bool


class VolumeCache:
    """Get-or-build cache rooted at ``root`` (``None`` -> compute without caching)."""

    def __init__(self, root: str | os.PathLike | None):
        self.root = Path(root) if root else None

    def entry_path(self, kind: str, key: str) -> Path:
        if self.root is None:
            raise ValueError("cache root not configured")
        return self.root / kind / key[:2] / f"{key}{ENTRY_SUFFIX}"

    def _try_load(self, path: Path) -> tuple[tuple[np.ndarray, np.ndarray] | None, BaseException | None]:
        if not path.exists():
            return None, None
        try:
            return load_entry(path), None
        except Exception as error:  # noqa: BLE001 - classified below
            if not _is_corruption(error):
                raise RuntimeError(f"cannot read MRI cache {path}") from error
            return None, error

    def get(self, kind: str, payload: Mapping[str, Any]) -> CacheResult | None:
        """The entry if it is there and readable, else ``None`` (:meth:`get_or_build` then repairs it)."""
        key = cache_key(payload)
        path = self.entry_path(kind, key)
        if not path.exists():
            return None
        with ReadWriteFileLock(path.with_name(f"{key}.lock")).shared():
            loaded, _ = self._try_load(path)
        return None if loaded is None else CacheResult(loaded[0], loaded[1], key, path, False)

    def get_or_build(self, kind: str, payload: Mapping[str, Any],
                     build: Callable[[], tuple[np.ndarray, np.ndarray]], *, source: str = "") -> CacheResult:
        key = cache_key(payload)
        if self.root is None:
            data, affine = build()
            return CacheResult(np.asarray(data, np.float32), np.asarray(affine), key, None, True)
        path = self.entry_path(kind, key)
        lock = ReadWriteFileLock(path.with_name(f"{key}.lock"))
        with lock.shared():
            loaded, corrupt = self._try_load(path)
        if loaded is not None:
            return CacheResult(loaded[0], loaded[1], key, path, False)
        with lock.exclusive():
            loaded, again = self._try_load(path)
            if loaded is not None:
                return CacheResult(loaded[0], loaded[1], key, path, False)
            corrupt = again or corrupt
            if corrupt is not None:
                warnings.warn(f"Rebuilding corrupt MRI cache {path} from {source}: {corrupt}", RuntimeWarning,
                              stacklevel=2)
            _remove_stale_temps(path)
            try:
                data, affine = build()
            except Exception as error:
                raise RuntimeError(f"cannot create MRI cache {path} from source {source}") from error
            data = np.ascontiguousarray(data, dtype=np.float32)
            save_entry(path, data, affine, payload)
            return CacheResult(data, np.asarray(affine, dtype=np.float64), key, path, True)
