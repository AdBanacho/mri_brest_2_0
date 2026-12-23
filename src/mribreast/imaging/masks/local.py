"""Local-file mask provider: 2D PNG/TIFF masks and NIfTI masks (whole volume or extracted slices)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import Counter, OrderedDict
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import nibabel as nib
import numpy as np
import pandas as pd

from mribreast.contracts import IMAGE_KEY_COLUMNS, SERIES_ID, ImageKey, MaskRecord
from mribreast.imaging.geometry import geometry_from_affine, slice_affine
from mribreast.imaging.manifest import read_image_file
from mribreast.imaging.slices import extract_slice

MASK_MANIFEST_REQUIRED = (*IMAGE_KEY_COLUMNS, "path")
MASK_MANIFEST_OPTIONAL = {
    "class_codes": "", "source": "manual", "model_id": "", "model_version": "", "grid_source": "",
    "training_provenance": "unknown", "known_overlap": "", "fold": "",
}
# Read-time optional columns that writers emit only when they use them (keeps older manifests byte-identical,
# and with them the mask_manifest_file fingerprint in train_id).
MASK_MANIFEST_EXTRA = {"prompt_source": ""}
# prompt_source values meaning the mask exists only where a Duke annotation box was given.
BOX_PROMPT_SOURCES = ("annotation_box",)
DEFAULT_CLASS_CODES = {0: "background", 1: "lesion"}
NIFTI_MASK_SUFFIXES = (".nii", ".nii.gz")


def _is_nifti(path: str) -> bool:
    return str(path).lower().endswith(NIFTI_MASK_SUFFIXES)


def parse_class_codes(text: str) -> dict[int, str]:
    if not str(text).strip():
        return dict(DEFAULT_CLASS_CODES)
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"class_codes must be a JSON object, got {text!r}")
    return {int(k): str(v) for k, v in raw.items()}


def read_mask_manifest(path: str | os.PathLike) -> pd.DataFrame:
    """Mask manifest: key columns + ``path`` (+ optional provenance columns, see module constants).

    ``slice_id`` empty = whole-volume (NIfTI) mask; ``fold`` empty = fold-agnostic
    (frozen/manual) mask, otherwise a fold-trained segmenter output for that outer fold.
    """
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in MASK_MANIFEST_REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: mask manifest lacks columns {missing}")
    for column, default in {**MASK_MANIFEST_OPTIONAL, **MASK_MANIFEST_EXTRA}.items():
        if column not in frame.columns:
            frame[column] = default
        frame[column] = frame[column].map(lambda v: str(v).strip())
    for column in IMAGE_KEY_COLUMNS:
        frame[column] = frame[column].map(lambda v: str(v).strip())
    frame.loc[frame["source"] == "", "source"] = "manual"
    frame.loc[frame["training_provenance"] == "", "training_provenance"] = "unknown"
    dup = frame.duplicated(list(IMAGE_KEY_COLUMNS) + ["fold"])
    if dup.any():
        raise ValueError(f"{path}: duplicate mask keys (per fold): {frame.loc[dup, list(IMAGE_KEY_COLUMNS)].values[:3]}")
    base = path.parent
    frame["path"] = [str(p if Path(p).is_absolute() else (base / p)) for p in frame["path"]]
    for text in frame["class_codes"].unique():
        parse_class_codes(text)
    return frame.reset_index(drop=True)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def narrow_codes(array: np.ndarray) -> np.ndarray:
    """Integer class codes in the narrowest of uint8/int16/int32/int64 that holds them (floats are rounded).

    Masks used to be returned as int64: 8 bytes per voxel, ~360 MB for one Duke volume.
    """
    array = np.asarray(array)
    if not np.issubdtype(array.dtype, np.integer):
        if array.size and not np.isfinite(array).all():
            raise ValueError("mask contains non-finite values")
        array = np.rint(array)
    lo, hi = (int(array.min()), int(array.max())) if array.size else (0, 0)
    for dtype in (np.uint8, np.int16, np.int32, np.int64):
        info = np.iinfo(dtype)
        if info.min <= lo and hi <= info.max:
            return array.astype(dtype, copy=False)
    raise ValueError(f"mask class codes [{lo}, {hi}] do not fit int64")


def present_codes(array: np.ndarray) -> tuple[int, ...]:
    """Sorted distinct class codes of ``array`` (bincount for uint8: no sort of the whole volume)."""
    array = np.asarray(array)
    if array.dtype == np.uint8:
        return tuple(int(v) for v in np.flatnonzero(np.bincount(array.ravel(), minlength=1)))
    return tuple(int(v) for v in np.unique(array))


def load_mask_array(path: str) -> np.ndarray:
    """Decode a mask file to narrow integer codes (NIfTI via ``dataobj``: no float64/float32 copy for int files)."""
    if _is_nifti(path):
        image = nib.load(path)
        array = np.asanyarray(image.dataobj)
        while array.ndim > 3 and array.shape[-1] == 1:
            array = array[..., 0]
        return narrow_codes(array)
    array = read_image_file(path)
    if array.shape[0] != 1:
        raise ValueError(f"{path}: mask must be single-channel, got {array.shape[0]} channels")
    return narrow_codes(array[0])


class _CacheEntry:
    __slots__ = ("array", "codes")

    def __init__(self, array: np.ndarray):
        array = np.ascontiguousarray(array)
        array.setflags(write=False)       # shared by every record of this file: consumers must not edit it
        self.array = array
        self.codes: tuple[int, ...] | None = None


class MaskArrayCache:
    """Bounded LRU of decoded mask files (the only place mask voxels are held by the provider).

    Thread-safe (``warm_cache`` loads studies in threads). Files are decoded outside the lock, so different files load
    in parallel; threads that ask for a file which is being decoded wait for that one result. Held at most:
    ``capacity`` entries plus one file per loading thread. A failed load is not stored: every waiting thread tries itself.
    """

    def __init__(self, capacity: int = 2):
        self.capacity = max(1, int(capacity))
        self._entries: OrderedDict[tuple[Any, ...], _CacheEntry] = OrderedDict()
        self._loading: dict[tuple[Any, ...], Future[_CacheEntry | None]] = {}
        self._lock = threading.Lock()       # guards _entries, _loading and loads; never held while a file is read
        self.loads = 0

    def __getstate__(self) -> dict[str, Any]:       # locks cannot be pickled, voxels should not be: a copy starts empty
        return {"capacity": self.capacity}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["capacity"])  # type: ignore[misc]

    def entry(self, key: tuple[Any, ...], load: Callable[[], np.ndarray]) -> _CacheEntry:
        while True:
            with self._lock:
                found = self._entries.get(key)
                if found is not None:
                    self._entries.move_to_end(key)
                    return found
                pending = self._loading.get(key)
                if pending is None:
                    mine = self._loading[key] = Future()
                    break
            found = pending.result()
            if found is not None:
                return found
        found = None
        try:
            found = _CacheEntry(load())
            return found
        finally:                                    # also after an error: nobody may wait for ever
            with self._lock:
                del self._loading[key]
                if found is not None:
                    self.loads += 1
                    self._entries[key] = found
                    while len(self._entries) > self.capacity:
                        self._entries.popitem(last=False)
            mine.set_result(found)

    def __len__(self) -> int:
        return len(self._entries)

    def nbytes(self) -> int:
        with self._lock:
            return int(sum(e.array.nbytes for e in self._entries.values()))


class LazyMaskRecord(MaskRecord):
    """``MaskRecord`` that does not own its voxels: ``array`` is decoded on access through the provider's
    bounded cache. Audits and item tables keep these records for every study of the cohort, so an owned
    array made RAM grow with cohort size (int64 full volumes: ~90 GB for 257 Duke studies)."""

    def __init__(self, _load: Callable[[], np.ndarray] | None = None,
                 _codes: Callable[[], tuple[int, ...]] | None = None, /, **fields: Any):
        array = fields.pop("array", None)
        if _load is None:              # dataclasses.replace(record, array=...) -> a record over that array
            if array is None:
                raise TypeError("LazyMaskRecord needs a loader or an array")
            fixed = np.asarray(array)
            _load, _codes = (lambda: fixed), (lambda: present_codes(fixed))
        elif _codes is None:
            load = _load
            _codes = lambda: present_codes(load())  # noqa: E731
        object.__setattr__(self, "_load", _load)
        object.__setattr__(self, "_codes", _codes)
        super().__init__(array=None, **fields)  # type: ignore[arg-type]

    def _get_array(self) -> np.ndarray:
        return self._load()

    def _set_array(self, value: Any) -> None:
        if value is not None:
            raise AttributeError("LazyMaskRecord.array is read from the mask file")

    array = property(_get_array, _set_array)  # type: ignore[assignment]

    def present_codes(self) -> tuple[int, ...]:
        """Distinct class codes (cached with the decoded file)."""
        return self._codes()

    def __repr__(self) -> str:
        return f"LazyMaskRecord(key={self.key!r}, geometry={self.geometry!r}, source={self.source!r})"


class LocalFileMaskProvider:
    """``MaskProvider`` over a CSV manifest of local mask files (no network access).

    Records are :class:`LazyMaskRecord`: voxels live only in a small LRU (``cache_size`` decoded files,
    per process / DataLoader worker), so RAM does not scale with the number of masks.
    """

    name = "local_files"

    def __init__(self, manifest_path: str | os.PathLike, *, slice_axis: int = 2, source: str | None = None,
                 cache_size: int = 2, origins: Sequence[str] = (), drop_qc_flagged: bool = False):
        """``origins`` / ``drop_qc_flagged``: sensitivity filters of the unified pooled manifest (columns
        ``mask_origin``, ``qc_flag``). A filtered mask is absent, so ``mask_missing_policy`` decides the study."""
        self.manifest_path = Path(manifest_path)
        self.slice_axis = int(slice_axis)
        self.cache_size = int(cache_size)
        frame = read_mask_manifest(self.manifest_path)
        if source is not None:
            frame = frame[frame["source"] == source].reset_index(drop=True)
        self.filters: dict[str, Any] = {}
        n_all = len(frame)
        if origins:
            if "mask_origin" not in frame.columns:
                raise ValueError(f"{self.manifest_path}: mask_origin_filter needs the column mask_origin")
            frame = frame[frame["mask_origin"].isin(list(origins))].reset_index(drop=True)
            self.filters["mask_origin"] = sorted(origins)
        if drop_qc_flagged:
            if "qc_flag" not in frame.columns:
                raise ValueError(f"{self.manifest_path}: mask_qc_filter=unflagged needs the column qc_flag")
            frame = frame[frame["qc_flag"] != "1"].reset_index(drop=True)
            self.filters["qc_flag"] = "unflagged"
        if self.filters:
            self.filters["n_masks_removed"] = n_all - len(frame)
            if frame.empty:
                raise ValueError(f"{self.manifest_path}: no mask left after {self.filters}")
        self.frame = frame
        self._index: dict[tuple[str, str, str, str], list[int]] = {}
        for position, key in enumerate(frame[list(IMAGE_KEY_COLUMNS)].itertuples(index=False, name=None)):
            self._index.setdefault(tuple(key), []).append(position)
        self._cache = MaskArrayCache(self.cache_size)
        self._fingerprints: dict[str, tuple[int, int, str]] = {}

    def __getstate__(self) -> dict[str, Any]:     # DataLoader workers: ship the manifest, not decoded voxels
        state = dict(self.__dict__)
        state["_cache"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache = MaskArrayCache(self.cache_size)

    # ------------------------------------------------------------------ lookup
    def _row_for(self, key_tuple: tuple[str, str, str, str], fold: int | None) -> pd.Series | None:
        positions = self._index.get(key_tuple, [])
        if not positions:
            return None
        rows = self.frame.iloc[positions]
        if fold is not None:
            fold_rows = rows[rows["fold"] == str(fold)]
            if len(fold_rows):
                return fold_rows.iloc[0]
        agnostic = rows[rows["fold"] == ""]
        return agnostic.iloc[0] if len(agnostic) else None

    def get(self, key: ImageKey, fold: int | None = None) -> MaskRecord | None:
        key_tuple = tuple(str(v) for v in key.as_tuple())
        row = self._row_for(key_tuple, fold)  # type: ignore[arg-type]
        extract_index: int | None = None
        if row is None and key.slice_id != "":
            row = self._row_for((key.patient_id, key.study_id, key.series_id, ""), fold)
            if row is None or not _is_nifti(row["path"]):
                return None
            extract_index = int(key.slice_id)
        if row is None or not Path(row["path"]).is_file():
            return None
        return self._record(key, row, extract_index)

    # ------------------------------------------------------------------ voxels (bounded cache)
    def _fingerprint(self, path: str) -> str:
        stat = os.stat(path)
        known = self._fingerprints.get(path)
        if known is not None and known[:2] == (stat.st_size, stat.st_mtime_ns):
            return known[2]
        digest = _file_sha256(path)
        self._fingerprints[path] = (stat.st_size, stat.st_mtime_ns, digest)
        return digest

    def _entry(self, path: str) -> _CacheEntry:
        stat = os.stat(path)
        return self._cache.entry((path, stat.st_size, stat.st_mtime_ns), lambda: load_mask_array(path))

    def _array(self, path: str, extract_index: int | None) -> np.ndarray:
        array = self._entry(path).array
        if extract_index is not None:
            array = extract_slice(array, self.slice_axis, extract_index, channel_first=False)
        return array

    def _present_codes(self, path: str, extract_index: int | None) -> tuple[int, ...]:
        if extract_index is not None:
            return present_codes(self._array(path, extract_index))
        entry = self._entry(path)
        if entry.codes is None:
            entry.codes = present_codes(entry.array)
        return entry.codes

    def _record(self, key: ImageKey, row: pd.Series, extract_index: int | None) -> MaskRecord:
        path = row["path"]
        array = self._array(path, extract_index)
        if _is_nifti(path):
            affine = np.asarray(nib.load(path).affine, dtype=np.float64)
            if extract_index is not None:
                affine = slice_affine(affine, self.slice_axis, extract_index)
            geometry = geometry_from_affine(array.shape, affine)
        else:
            geometry = geometry_from_affine(array.shape, None)
        provenance = row["training_provenance"]
        if row["fold"] and provenance == "unknown":
            provenance = f"fold_trained:{row['fold']}"
        return LazyMaskRecord(
            partial(self._array, path, extract_index), partial(self._present_codes, path, extract_index),
            key=key, geometry=geometry,
            class_codes=parse_class_codes(row["class_codes"]), source=row["source"],
            model_id=row["model_id"], model_version=row["model_version"], fingerprint=self._fingerprint(path),
            grid_source=row["grid_source"] or row[SERIES_ID], training_provenance=provenance,
            known_overlap=row["known_overlap"], prompt_source=row["prompt_source"])

    def describe(self) -> dict[str, Any]:
        frame = self.frame
        unknown = int((frame["training_provenance"] == "unknown").sum() - ((frame["training_provenance"] == "unknown")
                                                                          & (frame["fold"] != "")).sum())
        limitations = []
        if unknown:
            limitations.append(f"{unknown} masks have unknown segmenter training provenance; results using them "
                               "carry an unquantified leakage risk")
        if (frame["class_codes"] == "").any():
            limitations.append("some masks declare no class_codes; default {0: background, 1: lesion} assumed")
        box_prompted = int(frame["prompt_source"].isin(BOX_PROMPT_SOURCES).sum())
        if box_prompted:
            limitations.append(f"{box_prompted} masks were produced by a segmenter prompted with Duke annotation boxes: "
                               "a box is needed for every study at inference (research setting, as box_mode)")
        return {
            "provider": self.name, "manifest": str(self.manifest_path),
            "manifest_fingerprint": _file_sha256(str(self.manifest_path)), "n_masks": int(len(frame)),
            "sources": dict(Counter(frame["source"])), "model_ids": sorted(set(frame["model_id"]) - {""}),
            "model_versions": sorted(set(frame["model_version"]) - {""}),
            "training_provenance": dict(Counter(frame["training_provenance"])),
            "known_overlap": sorted(set(frame["known_overlap"]) - {""}),
            "folds": sorted(set(frame["fold"]) - {""}), "slice_axis": self.slice_axis,
            "prompt_sources": dict(Counter(frame["prompt_source"])),
            "requires_box_at_inference": bool(box_prompted),
            "unknown_provenance": bool(unknown), "limitations": limitations,
            **({"filters": self.filters} if self.filters else {}),
        }


def mask_manifest_frame(rows: list[Mapping[str, Any]]) -> pd.DataFrame:
    """Helper for writers: complete rows with the optional columns in canonical order."""
    columns = list(MASK_MANIFEST_REQUIRED) + list(MASK_MANIFEST_OPTIONAL)
    frame = pd.DataFrame(rows)
    for column, default in MASK_MANIFEST_OPTIONAL.items():
        if column not in frame.columns:
            frame[column] = default
    return frame.loc[:, columns + [c for c in frame.columns if c not in columns]]


__all__ = ["LazyMaskRecord", "LocalFileMaskProvider", "MaskArrayCache", "load_mask_array", "narrow_codes",
           "present_codes", "read_mask_manifest", "parse_class_codes", "mask_manifest_frame",
           "DEFAULT_CLASS_CODES", "BOX_PROMPT_SOURCES"]
