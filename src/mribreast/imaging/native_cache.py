"""Cache of native-grid slices and crops (2D slicing, ``roi_crop``, ``dual_stream`` local stream).

A whole native volume is too large to cache (~180 MB per phase), but an item uses only one slice or a small crop of
it. This module stores exactly that region, BEFORE any resize or augmentation, through :class:`.cache.VolumeCache`
(same key rules, locks, atomic publication and corruption handling; ``CACHE_SCHEMA_VERSION`` and the existing
``phase`` / ``difference`` / ``dce4`` entries are untouched).

Entries (float32 ``[C, *region]``; one more plane with the mask class codes when a mask is used):

* ``native_slice``: one per (study, slice). Key: sources, channel preparation, slice axis and index, mask identity.
* ``native_crop``:  one per (study, crop). Key: sources, channel preparation, then either the crop coordinates
  (annotation boxes: they contain box, margin and convention) or mask identity + ROI classes + margin.

The source fingerprints fix the grid too (the header is in the first bytes of the file). The mask identity is the
provider's fingerprint (sha256 of the mask) plus its geometry and class codes; a mask without fingerprint is never
cached. Bump :data:`RULE_VERSION` when the preparation code changes the values.

Builds run with ONE torch thread, as DataLoader workers do: the float32 mean of a volume depends on the thread count
in its last bits, so an entry built by a multi-threaded process would differ from the uncached worker path.
"""

from __future__ import annotations

import contextlib
import json
import os
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from mribreast.contracts import MaskRecord
from mribreast.imaging.cache import CacheResult, VolumeCache, cache_key, cache_key_payload
from mribreast.imaging.geometry import read_header_geometry, resized_affine, series_path, slice_affine
from mribreast.imaging.loader import StudyVolumeLoader
from mribreast.imaging.slices import extract_slice
from mribreast.imaging.transforms import roi_bbox
from mribreast.imaging.volume import NORMALISATION_DIFFERENCE, NORMALISATION_PHASE, RESIZE_BACKEND

KIND_SLICE = "native_slice"
KIND_CROP = "native_crop"
RULE_VERSION = "native-v1"

Payload = dict[str, Any]


def mask_identity(record: MaskRecord) -> str:
    """Canonical text of everything in ``record`` that decides its voxels and validity; ``""`` = not cacheable."""
    if not record.fingerprint:
        return ""
    return json.dumps({"fingerprint": record.fingerprint, "shape": [int(n) for n in record.geometry.shape],
                       "affine": record.geometry.affine, "class_codes": sorted(int(c) for c in record.class_codes)},
                      sort_keys=True)


@contextlib.contextmanager
def _one_torch_thread() -> Iterator[None]:
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _with_mask(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return image
    plane = np.asarray(mask, dtype=np.float32)
    if not np.array_equal(plane, np.asarray(mask)):
        raise ValueError("mask class codes are not exact in float32")
    return np.concatenate([image, plane[None]])


class NativeCache:
    """Get-or-build native slices/crops of one :class:`StudyVolumeLoader` (which must use ``target_size=None``)."""

    def __init__(self, loader: StudyVolumeLoader, root: str | os.PathLike):
        if loader.target_size is not None:
            raise ValueError("NativeCache needs a native-grid loader (target_size=None)")
        self.loader = loader
        self.cache = VolumeCache(root)

    def payload(self, kind: str, uids: Sequence[str], mask_id: str = "", **region: Any) -> Payload:
        subtraction = self.loader.subtraction_mode
        return cache_key_payload(kind, [(str(u), series_path(self.loader.image_root, u)) for u in uids], {
            "rule": RULE_VERSION, "grid": "native_first_series", "channels": self.loader.channels,
            "subtraction": subtraction,
            "normalisation": NORMALISATION_PHASE if subtraction == "none" else NORMALISATION_DIFFERENCE,
            "resize_backend": RESIZE_BACKEND, "align_corners": False, "dtype": "float32", "mask": mask_id, **region})

    def exists(self, payload: Mapping[str, Any]) -> bool:
        return self.cache.entry_path(payload["kind"], cache_key(payload)).exists()

    def get(self, payload: Mapping[str, Any]) -> CacheResult | None:
        return self.cache.get(payload["kind"], payload)

    def _build(self, payload: Payload, build: Callable[[], tuple[np.ndarray, np.ndarray]],
               uids: Sequence[str]) -> CacheResult:
        def one_thread() -> tuple[np.ndarray, np.ndarray]:
            with _one_torch_thread():
                return build()

        return self.cache.get_or_build(payload["kind"], payload, one_thread, source="|".join(uids))

    # ------------------------------------------------------------------ 2D
    def slice_payload(self, uids: Sequence[str], axis: int, index: int, mask_id: str = "") -> Payload:
        return self.payload(KIND_SLICE, uids, mask_id, slice_axis=int(axis), slice_index=int(index))

    def build_slices(self, uids: Sequence[str], axis: int, index: int, siblings: Sequence[int],
                     record: MaskRecord | None = None) -> CacheResult:
        """Entry of slice ``index``; a miss decodes the study once and also stores its other slices ``siblings``."""
        base = self.slice_payload(uids, axis, index, mask_identity(record) if record is not None else "")
        block: list[tuple[np.ndarray, int, np.ndarray, np.ndarray | None]] = []

        def build(i: int) -> tuple[np.ndarray, np.ndarray]:
            if not block:
                reference = read_header_geometry(series_path(self.loader.image_root, uids[0]))
                starts, ends = [0, 0, 0], list(reference.shape)
                starts[axis], ends[axis] = min(wanted), max(wanted) + 1
                data = self.loader.load(uids, crop=(starts, ends)).data
                affine = resized_affine(np.asarray(reference.affine), reference.shape, reference.shape)
                block.append((data, starts[axis], affine, None if record is None else np.asarray(record.array)))
            data, first, affine, mask = block[0]
            plane = None if mask is None else extract_slice(mask, axis, i, channel_first=False)
            return _with_mask(extract_slice(data, axis, i - first), plane), slice_affine(affine, axis, i)

        wanted = sorted({int(index), *(int(i) for i in siblings)})
        result = self._build(base, lambda: build(int(index)), uids)
        if result.built:       # else another process holds the decoded study and stores the rest
            for i in wanted:
                if i != int(index):
                    self._build({**base, "slice_index": i}, lambda i=i: build(i), uids)
        return result

    # ------------------------------------------------------------------ 3D crops
    def box_payload(self, uids: Sequence[str], starts: Sequence[int], ends: Sequence[int]) -> Payload:
        return self.payload(KIND_CROP, uids, crop=[[int(v) for v in starts], [int(v) for v in ends]])

    def box_crop(self, uids: Sequence[str], starts: Sequence[int], ends: Sequence[int]) -> CacheResult:
        """``[C, *crop]`` of a half-open native region."""
        def build() -> tuple[np.ndarray, np.ndarray]:
            volume = self.loader.load(uids, crop=(starts, ends))
            return volume.data, volume.affine

        return self._build(self.box_payload(uids, starts, ends), build, uids)

    def mask_payload(self, uids: Sequence[str], mask_id: str, roi_classes: Sequence[int], margin: float) -> Payload:
        return self.payload(KIND_CROP, uids, mask_id, roi_classes=[int(c) for c in roi_classes], margin=float(margin))

    def mask_crop(self, uids: Sequence[str], record: MaskRecord, roi_classes: Sequence[int],
                  margin: float) -> CacheResult:
        """``[C + 1, *crop]``: ROI bounding box + margin, mask codes in the last plane (whole grid without ROI)."""
        def build() -> tuple[np.ndarray, np.ndarray]:
            mask = np.asarray(record.array)
            bbox = roi_bbox(mask, roi_classes, margin) or ([0] * mask.ndim, list(mask.shape))
            volume = self.loader.load(uids, crop=bbox)
            return _with_mask(volume.data, mask[tuple(slice(a, b) for a, b in zip(*bbox))]), volume.affine

        return self._build(self.mask_payload(uids, mask_identity(record), roi_classes, margin), build, uids)


__all__ = ["KIND_CROP", "KIND_SLICE", "NativeCache", "RULE_VERSION", "mask_identity"]
