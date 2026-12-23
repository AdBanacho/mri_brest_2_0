"""Mask modes, missing/empty/invalid policies and the mask audit.

Modes (``mask_mode``):

* ``none``          image only; masks may still drive slice selection.
* ``roi_crop``      crop the ROI bbox (+``roi_margin`` x extent per side) from image
                    and mask with shared params, then resize both to the target grid.
* ``mask_channel``  append the binary ROI mask (resized nearest) as an extra channel.
* ``foreground_only`` zero image voxels outside the ROI (after the joint resize).

``full_image`` fallback (missing/empty mask with policy ``full_image``): the whole
image is treated as ROI -> no crop, no zeroing, and for ``mask_channel`` an all-ones
channel, so the expected channel count is preserved.

Invalid masks (key/geometry mismatch, undeclared class codes, wrong source kind)
always follow ``invalid_policy`` (default ``error``; there is no config field yet).

Memory: decisions are kept for every study of a cohort (item tables, audits), so they must not own
voxels. The audit keeps summary numbers (``roi_voxels``, ``roi_bbox``); ``LocalFileMaskProvider`` returns
records whose ``array`` is decoded on access through a bounded cache (docs/segmentation-mri-core.md §7.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mribreast.contracts import Geometry, ImageKey, MaskProvider, MaskRecord
from mribreast.imaging.transforms import TransformLog, joint_crop, joint_resize, roi_bbox
from mribreast.imaging.volume import resize

MASK_MODES = ("none", "roi_crop", "mask_channel", "foreground_only")
MIXED_KIND = "mixed"      # mask_kind: expert and predicted masks in one manifest (unified pooled mask manifest)
MASK_POLICIES = ("error", "full_image", "drop")
AUDIT_COLUMNS = ("patient_id", "study_id", "series_id", "slice_id", "purpose", "status", "action", "source",
                 "model_id", "model_version", "training_provenance", "fingerprint", "detail", "prompt_source",
                 "roi_voxels", "roi_bbox")


class MaskPolicyError(ValueError):
    """A mask is missing/empty/invalid and the configured policy is ``error``."""


@dataclass
class MaskDecision:
    key: ImageKey
    status: str          # ok | missing | empty | invalid_key | invalid_geometry | invalid_codes | source_mismatch
    action: str          # use | full_image | drop
    record: MaskRecord | None = None
    detail: str = ""
    purpose: str = "mask_mode"
    roi_voxels: int | None = None   # summary of the native ROI (set by resolve_mask), never the voxels
    roi_bbox: str = ""              # half-open "a0:b0,a1:b1[,a2:b2]" on the native mask grid

    def audit_row(self) -> dict[str, Any]:
        rec = self.record
        return {"patient_id": self.key.patient_id, "study_id": self.key.study_id, "series_id": self.key.series_id,
                "slice_id": self.key.slice_id, "purpose": self.purpose, "status": self.status, "action": self.action,
                "source": rec.source if rec else "", "model_id": rec.model_id if rec else "",
                "model_version": rec.model_version if rec else "",
                "training_provenance": rec.training_provenance if rec else "",
                "fingerprint": rec.fingerprint if rec else "", "detail": self.detail,
                "prompt_source": rec.prompt_source if rec else "",
                "roi_voxels": "" if self.roi_voxels is None else int(self.roi_voxels), "roi_bbox": self.roi_bbox}


def _apply_policy(decision: MaskDecision, policy: str, raise_errors: bool = True) -> MaskDecision:
    if policy not in MASK_POLICIES:
        raise ValueError(f"unknown mask policy {policy!r}")
    if policy == "error" and not raise_errors:
        decision.action = "error"          # audit-only mode: report, do not raise
        return decision
    if policy == "error":
        raise MaskPolicyError(f"mask {decision.status} for {decision.key.as_tuple()}: {decision.detail}")
    decision.action = policy
    return decision


def check_mask(record: MaskRecord, key: ImageKey, expected: Geometry | None,
               mask_kind: str | None = None) -> tuple[str, str]:
    """Return ``(status, detail)`` for a fetched record (``ok`` or an ``invalid_*`` status)."""
    if record.key.as_tuple() != key.as_tuple():
        return "invalid_key", f"mask key {record.key.as_tuple()} != image key {key.as_tuple()}"
    if expected is not None and not record.geometry.matches(expected):
        return "invalid_geometry", f"mask grid {record.geometry.shape} / affine differ from image grid {expected.shape}"
    if tuple(np.asarray(record.array).shape) != tuple(record.geometry.shape):
        return "invalid_geometry", "mask array shape differs from its declared geometry"
    codes = set(record_codes(record))
    undeclared = codes.difference(int(c) for c in record.class_codes)
    if undeclared:
        return "invalid_codes", f"undeclared class codes {sorted(undeclared)}"
    allowed = ("manual", "predicted") if mask_kind == MIXED_KIND else (mask_kind,)
    if mask_kind is not None and record.source not in (*allowed, "synthetic"):
        return "source_mismatch", f"mask source {record.source!r} but mask_kind={mask_kind!r}"
    return "ok", ""


def record_codes(record: MaskRecord) -> tuple[int, ...]:
    """Distinct class codes of a record (cached by lazy records, so a check per item does not re-scan)."""
    cached = getattr(record, "present_codes", None)
    if callable(cached):
        return tuple(int(c) for c in cached())
    return tuple(int(c) for c in np.unique(np.asarray(record.array)))


def roi_summary(mask: np.ndarray, roi_classes: Sequence[int]) -> tuple[int, str]:
    """``(ROI voxel count, half-open bbox text)`` of the native mask; bbox ``""`` when empty."""
    roi = np.isin(np.asarray(mask), np.asarray(list(roi_classes)))
    count = int(np.count_nonzero(roi))
    if not count:
        return 0, ""
    spans = []
    for axis in range(roi.ndim):
        present = np.flatnonzero(roi.any(axis=tuple(a for a in range(roi.ndim) if a != axis)))
        spans.append(f"{int(present[0])}:{int(present[-1]) + 1}")
    return count, ",".join(spans)


def resolve_mask(provider: MaskProvider, key: ImageKey, *, fold: int | None, expected: Geometry | None,
                 roi_classes: Sequence[int], missing_policy: str, empty_policy: str,
                 invalid_policy: str = "error", mask_kind: str | None = None,
                 purpose: str = "mask_mode", raise_errors: bool = True) -> MaskDecision:
    """Fetch, validate and apply the configured policy (raises ``MaskPolicyError`` for ``error``)."""
    record = provider.get(key, fold)
    if record is None:
        return _apply_policy(MaskDecision(key, "missing", "", None, "no mask for key", purpose), missing_policy,
                             raise_errors)
    status, detail = check_mask(record, key, expected, mask_kind)
    if status != "ok":
        return _apply_policy(MaskDecision(key, status, "", record, detail, purpose), invalid_policy, raise_errors)
    if not set(record_codes(record)).intersection(int(c) for c in roi_classes):
        return _apply_policy(MaskDecision(key, "empty", "", record, f"no voxels of ROI classes {list(roi_classes)}",
                                          purpose, roi_voxels=0), empty_policy, raise_errors)
    voxels, bbox = roi_summary(record.array, roi_classes)
    return MaskDecision(key, "ok", "use", record, "", purpose, roi_voxels=voxels, roi_bbox=bbox)


def roi_array(mask: np.ndarray, roi_classes: Sequence[int]) -> np.ndarray:
    return np.isin(np.asarray(mask), np.asarray(list(roi_classes))).astype(np.float32)


def apply_mask_mode(image: np.ndarray, mask: np.ndarray | None, mode: str, *, roi_classes: Sequence[int],
                    margin: float, out_size: Sequence[int], log: TransformLog | None = None) -> np.ndarray:
    """Apply ``mode`` to ``image [C, *S]`` with ``mask [*S]`` (``None`` = full-image fallback).

    Output is ``[C (+1 for mask_channel), *out_size]``.
    """
    if mode not in MASK_MODES:
        raise ValueError(f"unknown mask_mode {mode!r}")
    log = log if log is not None else []
    if mode == "none" or mask is None:
        image, _ = joint_resize(image, None, out_size, log)
        if mode == "mask_channel":
            image = np.concatenate([image, np.ones((1,) + image.shape[1:], dtype=np.float32)], axis=0)
            log.append({"op": "mask_channel", "fallback": "full_image_ones"})
        elif mode != "none":
            log.append({"op": mode, "fallback": "full_image"})
        return image
    if mode == "roi_crop":
        bbox = roi_bbox(mask, roi_classes, margin)
        if bbox is not None:
            image, mask = joint_crop(image, mask, bbox[0], bbox[1], log)
        image, mask = joint_resize(image, mask, out_size, log)
        return image
    roi, rule = resample_roi(roi_array(mask, roi_classes), out_size)
    image, _ = joint_resize(image, None, out_size, log)
    log.append({"op": "roi_resample", "rule": rule, "to": [int(v) for v in out_size]})
    if not roi.any():  # cannot happen for a non-empty native ROI (any-overlap keeps every ROI voxel)
        raise MaskPolicyError("ROI became empty after resampling")
    if mode == "mask_channel":
        log.append({"op": "mask_channel", "roi_classes": [int(c) for c in roi_classes]})
        return np.concatenate([image, roi[None]], axis=0).astype(np.float32)
    log.append({"op": "foreground_only", "roi_classes": [int(c) for c in roi_classes]})
    return (image * roi[None]).astype(np.float32)


def resample_roi(roi: np.ndarray, out_size: Sequence[int]) -> tuple[np.ndarray, str]:
    """ROI on the target grid for ``mask_channel`` / ``foreground_only``.

    Primary rule ``linear>0``: the binary ROI is resampled with the SAME interpolation as the image
    (bilinear/trilinear, ``align_corners=False``) and thresholded at > 0, i.e. a target voxel is ROI iff the
    lesion contributes to its interpolated image value (ROI and image content stay aligned). If that is
    empty although the native ROI is not (lesion between sampling points when downsampling), the
    ``any_overlap`` rule (:func:`resample_roi_any`) is used so a lesion never silently vanishes.
    """
    roi = (np.asarray(roi) > 0).astype(np.float32)
    if tuple(roi.shape) == tuple(int(v) for v in out_size):
        return roi, "identity"
    linear = (resize(roi, out_size) > 1e-6).astype(np.float32)
    if linear.any() or not roi.any():
        return linear, "linear>0"
    return resample_roi_any(roi, out_size), "any_overlap"


def resample_roi_any(roi: np.ndarray, out_size: Sequence[int]) -> np.ndarray:
    """Resample a binary ROI so that an output voxel is ROI iff its footprint overlaps any ROI voxel.

    Output voxel ``o`` on an axis of length ``n -> m`` covers input voxels
    ``[floor(o*n/m), max(floor(o*n/m)+1, ceil((o+1)*n/m)))`` (the same floor/ceil rule as
    ``resize_box``). Downsampling therefore never deletes a lesion (max/any pooling);
    upsampling equals nearest replication. Used for ``mask_channel`` / ``foreground_only``.
    """
    out = np.asarray(roi) > 0
    for axis, m in enumerate(int(v) for v in out_size):
        n = out.shape[axis]
        if n == m:
            continue
        starts = np.floor(np.arange(m) * n / m).astype(int)
        ends = np.maximum(starts + 1, np.ceil((np.arange(m) + 1) * n / m).astype(int))
        out = np.stack([np.take(out, np.arange(a, b), axis=axis).any(axis=axis) for a, b in zip(starts, ends)],
                       axis=axis)
    return out.astype(np.float32)


def audit_frame(decisions: Sequence[MaskDecision]) -> pd.DataFrame:
    return pd.DataFrame([d.audit_row() for d in decisions], columns=list(AUDIT_COLUMNS))


def summarize_mask_audit(audit: pd.DataFrame, n_studies_in: int, n_studies_out: int, n_images_in: int,
                         n_images_out: int) -> pd.DataFrame:
    """One-row cohort-change summary (denominators for metrics when ``drop`` removes samples)."""
    row: dict[str, Any] = {"n_studies_in": n_studies_in, "n_studies_out": n_studies_out,
                           "n_studies_dropped": n_studies_in - n_studies_out, "n_images_in": n_images_in,
                           "n_images_out": n_images_out, "n_images_dropped": n_images_in - n_images_out}
    for status, count in audit["status"].value_counts().items() if len(audit) else []:
        row[f"status_{status}"] = int(count)
    for action, count in audit["action"].value_counts().items() if len(audit) else []:
        row[f"action_{action}"] = int(count)
    return pd.DataFrame([row])

