"""Study-level volume assembly: series UIDs -> channel-first array ``[C, *target]``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from mribreast.imaging.cache import CACHE_SCHEMA_VERSION, VolumeCache, cache_key_payload
from mribreast.imaging.geometry import read_header_geometry, resized_affine, series_path
from mribreast.imaging.volume import (NORMALISATION_DIFFERENCE, NORMALISATION_PHASE, RESIZE_BACKEND,
                                      prepare_difference, prepare_phase, subtraction_pairs)


@dataclass(frozen=True)
class StudyVolume:
    data: np.ndarray                    # float32 [C, *S]
    affine: np.ndarray                  # grid of the study's first series (reference/mask grid)
    reference_uid: str                  # series whose grid ``affine`` describes
    channel_sources: tuple[str, ...]    # e.g. ("uid0", "uid1") or ("uid1-uid0", ...)
    cache_keys: tuple[str, ...] = field(default=())


Crop = tuple[Sequence[int], Sequence[int]]


def _crop_affine(affine: np.ndarray, starts: Sequence[int]) -> np.ndarray:
    """Affine of ``array[starts[0]:, starts[1]:, ...]`` (origin moved to the first kept voxel)."""
    out = np.array(affine, dtype=np.float64, copy=True)
    out[:3, 3] = out[:3, 3] + out[:3, :3] @ np.asarray(starts, dtype=np.float64)
    return out


class StudyVolumeLoader:
    """Loads one study's phases (or subtraction images) through the deterministic cache.

    ``target_size=None`` keeps the original grid of the first series (2D slicing, native-grid
    crops of ``roi_crop`` / ``dual_stream``); phases with another grid are then resized to it
    (after their z-score). Native-grid volumes are NOT cached by default (``cache_native``):
    a native float32 entry is ~2x the int16 source (~180 MB per Duke phase, ~1.8 TB for 2000
    studies x 5 phases) and reading it was slower than recomputing the z-score from the source.
    The slice or crop an item uses is cached instead (:mod:`.native_cache`).

    Memory: channels are prepared one at a time and written into one preallocated array; with
    ``crop`` each channel is cropped right after preparation, so a native-grid crop never holds
    more than one full native phase plus the crop (instead of all phases twice).
    """

    def __init__(self, image_root: str | os.PathLike, *, subtraction_mode: str, channels: int,
                 target_size: Sequence[int] | None, prepared_root: str | os.PathLike | None = None,
                 subtraction_root: str | os.PathLike | None = None, cache_native: bool = False):
        self.image_root = Path(image_root)
        self.subtraction_mode = subtraction_mode
        self.channels = int(channels)
        self.target_size = tuple(int(s) for s in target_size) if target_size is not None else None
        cached = self.target_size is not None or bool(cache_native)
        self.phase_cache = VolumeCache(prepared_root if cached else None)
        self.difference_cache = VolumeCache(subtraction_root if cached else None)

    def describe(self) -> dict[str, Any]:
        return {"cache_schema_version": CACHE_SCHEMA_VERSION, "subtraction_mode": self.subtraction_mode,
                "target_size": list(self.target_size) if self.target_size else None,
                "normalisation": NORMALISATION_PHASE if self.subtraction_mode == "none" else NORMALISATION_DIFFERENCE,
                "resize_backend": RESIZE_BACKEND, "align_corners": False, "channels": self.channels,
                "cached": self.phase_cache.root is not None or self.difference_cache.root is not None,
                "channel_padding": "zeros appended (legacy pad_collate)",
                "axis_order": "nibabel voxel axes (i, j, k), no reorientation"}

    def _target_for(self, series_uids: Sequence[str]) -> tuple[int, ...]:
        if self.target_size is not None:
            return self.target_size
        return tuple(read_header_geometry(series_path(self.image_root, series_uids[0])).shape)

    def spatial_shape(self, series_uids: Sequence[str]) -> tuple[int, ...]:
        """Spatial grid of :meth:`load` (target size, or the first series' header shape) without reading voxels."""
        return self._target_for([str(u) for u in series_uids])

    def _sources(self, uids: list[str], target: tuple[int, ...]
                 ) -> tuple[tuple[str, ...], list[Callable[[], Any]]]:
        params = {"target_size": target, "resize_backend": RESIZE_BACKEND, "align_corners": False,
                  "dtype": "float32"}
        getters: list[Callable[[], Any]] = []
        if self.subtraction_mode == "none":
            for uid in uids:
                path = series_path(self.image_root, uid)

                def get(uid: str = uid, path: Path = path) -> Any:
                    payload = cache_key_payload("phase", [(uid, path)],
                                                {**params, "normalisation": NORMALISATION_PHASE})

                    def build() -> tuple[np.ndarray, np.ndarray]:
                        prepared = prepare_phase(str(path), target)
                        return prepared.data, prepared.affine

                    return self.phase_cache.get_or_build("phase", payload, build, source=str(path))
                getters.append(get)
            return tuple(uids), getters
        pairs = subtraction_pairs(uids, self.subtraction_mode)
        for minuend, subtrahend in pairs:
            path_a = series_path(self.image_root, minuend)
            path_b = series_path(self.image_root, subtrahend)

            def get(a: Path = path_a, b: Path = path_b, ua: str = minuend, ub: str = subtrahend) -> Any:
                payload = cache_key_payload("difference", [(ua, a), (ub, b)],
                                            {**params, "normalisation": NORMALISATION_DIFFERENCE,
                                             "subtraction": "minuend_minus_subtrahend"})

                def build() -> tuple[np.ndarray, np.ndarray]:
                    prepared = prepare_difference(str(a), str(b), target, minuend_uid=ua, subtrahend_uid=ub)
                    return prepared.data, prepared.affine

                return self.difference_cache.get_or_build("difference", payload, build, source=f"{a} - {b}")
            getters.append(get)
        return tuple(f"{a}-{b}" for a, b in pairs), getters

    def warm(self, series_uids: Sequence[str]) -> int:
        """Build the study's missing cache entries (one channel in memory at a time); returns how many were built."""
        uids = [str(u) for u in series_uids]
        if not uids:
            raise ValueError("study has no series UIDs")
        _, getters = self._sources(uids, self._target_for(uids))
        return sum(1 for get in getters if get().built)

    def load(self, series_uids: Sequence[str], crop: Crop | None = None) -> StudyVolume:
        """``[channels, *S]`` float32; ``crop=(starts, ends)`` (half-open, on the loaded grid) returns only that region."""
        uids = [str(u) for u in series_uids]
        if not uids:
            raise ValueError("study has no series UIDs")
        target = self._target_for(uids)
        sources, getters = self._sources(uids, target)
        if len(getters) > self.channels:
            raise ValueError(f"volume contains {len(getters)} channels, more than {self.channels}")
        region: tuple[slice, ...] = tuple(slice(None) for _ in target)
        out_shape = target
        if crop is not None:
            starts, ends = [int(v) for v in crop[0]], [int(v) for v in crop[1]]
            if not (len(starts) == len(ends) == len(target)) or not all(
                    0 <= lo < hi <= n for lo, hi, n in zip(starts, ends, target)):
                raise ValueError(f"crop {crop} is empty or outside grid {target}")
            region = tuple(slice(lo, hi) for lo, hi in zip(starts, ends))
            out_shape = tuple(hi - lo for lo, hi in zip(starts, ends))
        data = np.zeros((self.channels,) + tuple(out_shape), dtype=np.float32)   # zero channels = legacy padding
        keys: list[str] = []
        affine = None
        for channel, get in enumerate(getters):
            result = get()
            if tuple(result.data.shape) != tuple(target):
                raise ValueError(f"prepared channel {sources[channel]} has grid {result.data.shape}, expected {target}")
            data[channel] = result.data[region]
            keys.append(result.key)
            affine = result.affine if affine is None else affine
            del result
        if self.subtraction_mode != "none":
            # Reference grid of a study = its FIRST series (the mask grid). Subtraction phases equal it within the
            # legacy same_grid tolerance; report the first series' grid, not the minuend's, for consistency.
            reference = read_header_geometry(series_path(self.image_root, uids[0]))
            affine = resized_affine(np.asarray(reference.affine), reference.shape, target)
        affine = np.asarray(affine)
        if crop is not None:
            affine = _crop_affine(affine, crop[0])
        return StudyVolume(data, affine, uids[0], sources, tuple(keys))
