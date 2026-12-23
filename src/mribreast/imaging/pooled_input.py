"""Pooled 4-channel lesion crop (``channel_set=dce4``; docs/imaging.md section 9c).

One study = the series ``(pre, early, late)`` of its phase record (early and late may be the same series), read from
the study's own ``image_root``, plus one lesion mask of the unified manifest on the pre-contrast grid.

Output grid: patient axes, isotropic ``crop_spacing`` mm, ``target_size`` voxels, centred on the lesion. Array axis 0
runs towards the patient's left, axis 1 posterior and axis 2 superior (LPS), whatever the acquisition plane (sagittal
ISPY1/NACT, axial Duke/ISPY2). Each phase is sampled from its NATIVE grid (trilinear, one interpolation only) at the
output positions, so the crop happens before any resampling and phases with different grids stay aligned; positions
outside the acquired volume are 0. The window has a fixed physical size: lesion size stays visible to the network.

Channels: ``pre, early, late`` scaled with p1/p99 of the study's own PRE-contrast volume (uptake stays comparable
between phases), clipped to :data:`PHASE_CLIP`; ``enhancement = (early - pre) / max(pre, 5 % of pre p99)``, clipped to
:data:`ENHANCEMENT_CLIP`. The nearest-neighbour lesion mask is stored as a fifth plane for the segmentation decoder
and is never a network input.

2D (``image_dim=2d``): axial slices of the same grid, ``[C, H=posterior, W=left]``: ``mask_max_area`` = the slice with
the largest lesion area and its neighbours, ``mask_all`` = ``slices_per_study`` positions spread evenly over the lesion.

``duke_lesion_source=annotation_box`` (sensitivity analysis, docs/imaging.md section 9e): DUKE rows take the lesion
location from their annotation box (:func:`.annotations.annotation_coverage`, convention ``tcia``) instead of a mask.
Only the source of the centre changes; window, sampling and channels are the same.

Entries are cached under ``<prepared_root>/dce4`` with the content keys of :mod:`.cache` (sources, mask fingerprint,
every parameter, :data:`RULE_VERSION`). Augmentation is applied after the cache and never stored.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.contracts import (COLLECTION, COLLECTION_GROUP, IMAGE_ROOT, PATIENT_ID, SERIES_UIDS, STUDY_ID, ImageKey,
                                 MaskProvider)
from mribreast.imaging.annotations import AnnotationBoxes, Box, annotation_coverage, load_annotation_boxes
from mribreast.imaging.boxes.policies import BoxPolicyError
from mribreast.imaging.cache import VolumeCache, cache_key_payload
from mribreast.imaging.geometry import load_series, parse_series_uids, read_header_geometry, series_path
from mribreast.imaging.masks.policies import MaskDecision, resolve_mask, roi_summary

CHANNELS = ("pre", "early", "late", "enhancement")
N_CHANNELS = len(CHANNELS)
CACHE_KIND = "dce4"
RULE_VERSION = "dce4-v1"
PERCENTILES = (1.0, 99.0)
PHASE_CLIP = (0.0, 4.0)
ENHANCEMENT_CLIP = (-1.0, 4.0)
ENHANCEMENT_FLOOR = 0.05       # the denominator is at least this fraction of the pre-contrast p99
BOX_SOURCE = "annotation_box"
BOX_COLLECTION = "DUKE"        # the only collection with annotation boxes
AUDIT_EXTRA = ("collection", "lesion_extent_mm", "window_mm", "lesion_truncated", "early_is_late")


@dataclass(frozen=True)
class PooledInputSettings:
    image_dim: str = "3d"
    size: tuple[int, ...] = (96, 96, 96)     # 3D: left, posterior, superior; 2D: H (posterior), W (left)
    spacing: float = 1.0
    slice_selection: str = "center"
    slices: int = 1
    roi_classes: tuple[int, ...] = (1,)
    mask_kind: str = "mixed"
    missing_policy: str = "error"
    empty_policy: str = "error"
    invalid_policy: str = "error"
    prepared_root: str = ""
    annotation_boxes_file: str = ""      # set only with duke_lesion_source=annotation_box
    box_convention: str = "tcia"
    box_missing_policy: str = "error"

    @property
    def window_mm(self) -> tuple[float, ...]:
        return tuple(float(n) * self.spacing for n in self.size)

    def geometry_params(self) -> dict[str, Any]:
        """Everything (besides files) that changes the array: cache key and saved-model check."""
        out: dict[str, Any] = {"rule": RULE_VERSION, "image_dim": self.image_dim, "size": list(self.size),
                               "spacing": float(self.spacing), "roi_classes": list(self.roi_classes)}
        if self.image_dim == "2d":
            out.update(slice_selection=self.slice_selection, slices=int(self.slices))
        return out


def pooled_settings_from_cfg(cfg: Mapping[str, Any]) -> PooledInputSettings:
    two_d = cfg["image_dim"] == "2d"
    boxes = cfg.get("duke_lesion_source", "mask") == BOX_SOURCE
    if boxes and not cfg.get("annotation_boxes_file"):
        raise ValueError("duke_lesion_source=annotation_box needs annotation_boxes_file")
    return PooledInputSettings(
        image_dim=str(cfg["image_dim"]), size=tuple(int(v) for v in cfg["target_size_2d" if two_d else "target_size"]),
        spacing=float(cfg["crop_spacing"]), slice_selection=str(cfg["slice_selection"]),
        slices=int(cfg["slices_per_study"]), roi_classes=tuple(int(c) for c in cfg["mask_roi_classes"]),
        mask_kind=str(cfg["mask_kind"]), missing_policy=str(cfg["mask_missing_policy"]),
        empty_policy=str(cfg["mask_empty_policy"]), invalid_policy=str(cfg["mask_invalid_policy"]),
        prepared_root=str(cfg.get("prepared_root") or ""),
        annotation_boxes_file=str(cfg["annotation_boxes_file"]) if boxes else "",
        box_convention=str(cfg.get("box_convention", "tcia")),
        box_missing_policy=str(cfg.get("box_missing_policy", "error")))


# ------------------------------------------------------------------------------------------------- geometry
def lesion_window(roi: np.ndarray, affine: np.ndarray, window_mm: Sequence[float]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(centre, low, high)`` in RAS mm. ``low/high`` bound the voxel centres of the whole ROI.

    Centre = middle of that box; if the ROI is larger than the window in any direction (multifocal disease) the
    middle of the largest connected component, so the window never lands between two lesions."""
    from scipy import ndimage

    def box(voxels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        world = voxels @ affine[:3, :3].T + affine[:3, 3]
        return world.min(axis=0), world.max(axis=0)

    low, high = box(np.argwhere(roi))
    centre = (low + high) / 2
    if len(window_mm) == 3 and np.any(high - low > np.asarray(window_mm)) or (
            len(window_mm) == 2 and np.any((high - low)[:2] > np.asarray(window_mm)[::-1])):
        parts, n = ndimage.label(roi, structure=np.ones((3, 3, 3)))
        if n > 1:
            sizes = np.bincount(parts.ravel())
            sizes[0] = 0
            a, b = box(np.argwhere(parts == int(sizes.argmax())))
            centre = (a + b) / 2
    return centre, low, high


def axis_positions(n: int, spacing: float) -> np.ndarray:
    return (np.arange(int(n)) - (int(n) - 1) / 2.0) * float(spacing)


def sample_grid(volume: np.ndarray, affine: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray,
                *, order: int = 1) -> np.ndarray:
    """Values of ``volume`` at the RAS positions ``x × y × z`` (``[len(x), len(y), len(z)]``); 0 outside the volume.

    Only the native sub-volume that the grid covers is interpolated. Positions within half a voxel of the border
    count as inside (they belong to the border voxel)."""
    from scipy import ndimage

    inverse = np.linalg.inv(np.asarray(affine, dtype=np.float64))
    grid = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=0).reshape(3, -1)
    coords = inverse[:3, :3] @ grid + inverse[:3, 3:4]
    shape = np.asarray(volume.shape)[:, None]
    inside = np.all((coords >= -0.5) & (coords <= shape - 0.5), axis=0)
    out = np.zeros(grid.shape[1], dtype=np.float32)
    if inside.any():
        kept = np.clip(coords[:, inside], 0, shape - 1)
        starts = np.floor(kept.min(axis=1)).astype(int)
        stops = np.ceil(kept.max(axis=1)).astype(int) + 1
        crop = np.asarray(volume[tuple(slice(a, b) for a, b in zip(starts, stops))], dtype=np.float32)
        out[inside] = ndimage.map_coordinates(crop, kept - starts[:, None], order=order, mode="nearest",
                                              prefilter=False)
    return out.reshape(len(x), len(y), len(z))


def pre_contrast_scale(pre: np.ndarray) -> tuple[float, float]:
    """p1 and p99 of the pre-contrast volume (every second voxel per axis)."""
    sample = pre[tuple(slice(None, None, 2 if n >= 32 else 1) for n in pre.shape)]
    low, high = (float(v) for v in np.percentile(sample[np.isfinite(sample)], PERCENTILES))
    if not high > low:
        raise ValueError(f"pre-contrast volume has no intensity range (p1={low}, p99={high})")
    return low, high


def dce4_channels(pre: np.ndarray, early: np.ndarray, late: np.ndarray, scale: tuple[float, float]) -> np.ndarray:
    """``[4, *S]`` from the three sampled phases (raw intensities) and the pre-contrast percentiles."""
    low, high = scale
    phases = [np.clip((p - low) / (high - low), *PHASE_CLIP) for p in (pre, early, late)]
    floor = max(ENHANCEMENT_FLOOR * high, np.finfo(np.float32).tiny)
    enhancement = np.clip((early - pre) / np.maximum(pre, floor), *ENHANCEMENT_CLIP)
    return np.stack([*phases, enhancement]).astype(np.float32)


def slice_positions(roi: np.ndarray, affine: np.ndarray, x: np.ndarray, y: np.ndarray, low: float, high: float,
                    selection: str, count: int, spacing: float) -> np.ndarray:
    """Superior (z) positions of the 2D slices, ascending."""
    if selection == "mask_all":
        return low + (np.arange(count) + 0.5) / count * (high - low)
    n = max(1, int(round((high - low) / spacing)) + 1)
    candidates = (low + high) / 2 + axis_positions(n, spacing)
    area = sample_grid(roi, affine, x, y, candidates, order=0).sum(axis=(0, 1))
    return candidates[int(np.argmax(area))] + axis_positions(count, spacing)


def build_crop(volumes: Sequence[tuple[np.ndarray, np.ndarray]], roi: np.ndarray, mask_affine: np.ndarray,
               settings: PooledInputSettings, *, roi_is_box: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``([5, *S], affine)``: 3D ``S`` = ``size``; 2D ``S`` = ``(H, W, slices)``. Plane 4 is the lesion mask.

    ``roi_is_box``: every slice of a box has the same area, so ``mask_max_area`` means its middle slice."""
    centre, low, high = lesion_window(roi, mask_affine, settings.window_mm)
    three_d = settings.image_dim == "3d"
    n_left, n_post = settings.size[:2] if three_d else (settings.size[1], settings.size[0])
    s = settings.spacing
    x = centre[0] - axis_positions(n_left, s)       # RAS: smaller x = patient left, smaller y = posterior
    y = centre[1] - axis_positions(n_post, s)
    roi = np.asarray(roi, dtype=np.float32)
    middle = roi_is_box and settings.slice_selection == "mask_max_area"
    z = (centre[2] + axis_positions(settings.size[2], s) if three_d else
         centre[2] + axis_positions(settings.slices, s) if middle else
         slice_positions(roi, mask_affine, x, y, low[2], high[2], settings.slice_selection, settings.slices, s))
    sampled = [sample_grid(v, a, x, y, z) for v, a in volumes]
    channels = dce4_channels(*sampled, pre_contrast_scale(volumes[0][0]))
    mask = sample_grid(roi, mask_affine, x, y, z, order=0)
    if not mask.any():   # lesion smaller than the output voxel: keep every voxel it touches
        mask = (sample_grid(roi, mask_affine, x, y, z) > 0).astype(np.float32)
    data = np.concatenate([channels, mask[None]])
    affine = np.eye(4)
    affine[0, 0], affine[1, 1] = x[1] - x[0] if len(x) > 1 else -s, y[1] - y[0] if len(y) > 1 else -s
    affine[2, 2] = z[1] - z[0] if len(z) > 1 and z[1] > z[0] else s
    affine[:3, 3] = x[0], y[0], z[0]
    if not three_d:
        data = data.transpose(0, 2, 1, 3)           # H = posterior, W = left
        affine = affine[:, [1, 0, 2, 3]]
    return data, affine


# ------------------------------------------------------------------------------------------------- studies
@dataclass
class StudyInput:
    """Everything needed to load one study (no voxels): safe to keep for the whole cohort and to pickle."""
    study_id: str
    paths: tuple[str, str, str]
    mask_key: ImageKey
    fold: int | None
    payload: dict[str, Any]
    mask_source: str          # manual | predicted | synthetic | annotation_box
    box: Box | None = None    # half-open array box on the pre-contrast grid (mask_source=annotation_box)


@dataclass
class PooledItems:
    items: list[StudyInput] = field(default_factory=list)
    study_index: list[int] = field(default_factory=list)      # row of the input frame of every item
    audit: pd.DataFrame = field(default_factory=pd.DataFrame)


class PooledStudyInput:
    """Resolves cohort rows to :class:`StudyInput` (mask policies, audit) and loads their arrays."""

    def __init__(self, settings: PooledInputSettings, provider: MaskProvider):
        if provider is None:
            raise ValueError("channel_set=dce4 needs a mask provider (mask_provider=local_files)")
        self.settings = settings
        self.provider = provider
        self.cache = VolumeCache(settings.prepared_root or None)
        self.mask_folds = {str(f) for f in provider.describe().get("folds") or []}   # empty: one mask per study
        self._memo: dict[tuple[str, int | None], tuple[StudyInput | None, dict[str, Any]]] = {}
        self._boxes: AnnotationBoxes | None = None
        self._manifest_patient: dict[tuple[str, str], str] = {}
        manifest = getattr(provider, "frame", None)
        if isinstance(manifest, pd.DataFrame) and {STUDY_ID, "series_id", PATIENT_ID} <= set(manifest.columns):
            self._manifest_patient = {(s, u): p for p, s, u in
                                      manifest[[PATIENT_ID, STUDY_ID, "series_id"]].itertuples(index=False, name=None)}

    def __getstate__(self) -> dict[str, Any]:     # DataLoader workers load by StudyInput; they never resolve rows
        return {**self.__dict__, "_memo": {}, "_manifest_patient": {}, "_boxes": None}

    def _mask_key(self, row: Mapping[str, Any], pre: str) -> ImageKey:
        """Manifest key of the study. The manifest may spell the patient id as the source does; it is accepted only
        when it is the same canonical patient."""
        patient, study = str(row[PATIENT_ID]), str(row[STUDY_ID])
        listed = self._manifest_patient.get((study, pre))
        if listed is not None and listed != patient:
            from mribreast.data.pooled import canonical_patient_key

            if canonical_patient_key(str(row[COLLECTION]), listed) != patient:
                raise ValueError(f"mask manifest lists study {study} for patient {listed}, the cohort for {patient}")
            patient = listed
        return ImageKey(patient, study, pre, "")

    # ------------------------------------------------------------------ Duke annotation boxes
    def uses_box(self, row: Mapping[str, Any]) -> bool:
        return bool(self.settings.annotation_boxes_file) and row.get(COLLECTION) == BOX_COLLECTION

    def _annotation_boxes(self) -> AnnotationBoxes:
        """Workbook boxes keyed by the canonical patient key, with their convention."""
        if self._boxes is None:
            from mribreast.data.pooled import canonical_patient_key

            boxes = load_annotation_boxes(self.settings.annotation_boxes_file, self.settings.box_convention)
            keyed = AnnotationBoxes({canonical_patient_key(BOX_COLLECTION, p): b for p, b in boxes.items()},
                                    boxes.convention)
            if len(keyed) != len(boxes):
                raise ValueError(f"{self.settings.annotation_boxes_file}: two rows for one canonical patient")
            self._boxes = keyed
        return self._boxes

    def _resolve_box(self, row: Mapping[str, Any], fold: int | None, raise_errors: bool, studies_of_patient: int
                     ) -> tuple[StudyInput | None, dict[str, Any]]:
        """As :meth:`_resolve` with the annotation box as lesion location. The box counts only when the pre, early and
        late series share one grid and one slice order (``annotation_coverage``), as for ``box_mode``."""
        s = self.settings
        uids, paths = self._series(row)
        key = ImageKey(str(row[PATIENT_ID]), str(row[STUDY_ID]), uids[0], "")
        boxes = self._annotation_boxes()
        one = AnnotationBoxes({k: boxes[k] for k in (key.patient_id,) if k in boxes}, boxes.convention)
        matched, report = annotation_coverage(
            pd.DataFrame({PATIENT_ID: [key.patient_id], STUDY_ID: [key.study_id], SERIES_UIDS: [uids]}), one,
            row[IMAGE_ROOT])
        status, detail = str(report.loc[0, "status"]), str(report.loc[0, "detail"])
        if studies_of_patient > 1:
            status, detail = "ambiguous_patient_studies", f"{studies_of_patient} studies, one box per patient"
        decision = MaskDecision(key, status, "use", None, detail, BOX_SOURCE)
        if status != "eligible":
            if s.box_missing_policy == "error" and raise_errors:
                raise BoxPolicyError(f"no eligible annotation box for study {key.study_id} (patient {key.patient_id}): "
                                     f"{status} {detail}".rstrip())
            decision.action = s.box_missing_policy
            return None, self._audit_row(row, decision, uids)
        box, shape = matched[key.study_id]
        geometry = read_header_geometry(paths[0])
        affine = np.asarray(geometry.affine, dtype=np.float64)
        roi = box_roi(box, shape)
        decision.roi_voxels, decision.roi_bbox = roi_summary(roi, (1,))
        payload = cache_key_payload(CACHE_KIND, list(zip(uids, paths)),
                                    {**s.geometry_params(), "lesion_source": BOX_SOURCE,
                                     "box": [[int(v) for v in side] for side in box]})
        return (StudyInput(key.study_id, paths, key, fold, payload, BOX_SOURCE, box),
                {**self._audit_row(row, decision, uids, roi, affine), "source": BOX_SOURCE})

    # ------------------------------------------------------------------ one study
    @staticmethod
    def _series(row: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, str, str]]:
        uids = parse_series_uids(row[SERIES_UIDS])
        if len(uids) != 3:
            raise ValueError(f"study {row[STUDY_ID]}: channel_set=dce4 needs (pre, early, late), got {len(uids)} series")
        root = row.get(IMAGE_ROOT)
        if not isinstance(root, str) or not root:
            raise ValueError(f"study {row[STUDY_ID]} has no {IMAGE_ROOT}")
        return uids, tuple(str(series_path(root, u)) for u in uids)  # type: ignore[return-value]

    def _audit_row(self, row: Mapping[str, Any], decision: MaskDecision, uids: Sequence[str],
                   roi: np.ndarray | None = None, affine: np.ndarray | None = None) -> dict[str, Any]:
        s = self.settings
        audit = {**decision.audit_row(), "collection": row.get(COLLECTION, ""), "lesion_extent_mm": "",
                 "window_mm": "x".join(f"{v:g}" for v in s.window_mm), "lesion_truncated": "",
                 "early_is_late": uids[1] == uids[2]}
        if roi is not None and affine is not None:
            centre, low, high = lesion_window(roi, affine, s.window_mm)
            half = np.asarray(s.window_mm if s.image_dim == "3d" else (s.window_mm[1], s.window_mm[0], np.inf)) / 2
            audit["lesion_extent_mm"] = "x".join(f"{v:.1f}" for v in high - low)
            audit["lesion_truncated"] = bool(np.any(low < centre - half) or np.any(high > centre + half))
        return audit

    def _resolve(self, row: Mapping[str, Any], fold: int | None, raise_errors: bool
                 ) -> tuple[StudyInput | None, dict[str, Any]]:
        s = self.settings
        uids, paths = self._series(row)
        key = self._mask_key(row, uids[0])
        decision: MaskDecision = resolve_mask(
            self.provider, key, fold=fold, expected=read_header_geometry(paths[0]), roi_classes=s.roi_classes,
            missing_policy=s.missing_policy, empty_policy=s.empty_policy, invalid_policy=s.invalid_policy,
            mask_kind=s.mask_kind, raise_errors=raise_errors)
        if decision.action != "use":
            return None, self._audit_row(row, decision, uids)
        record = decision.record
        assert record is not None
        roi = np.isin(np.asarray(record.array), s.roi_classes)
        audit = self._audit_row(row, decision, uids, roi, np.asarray(record.geometry.affine, dtype=np.float64))
        payload = cache_key_payload(CACHE_KIND, list(zip(uids, paths)),
                                    {**s.geometry_params(), "mask_fingerprint": record.fingerprint,
                                     "mask_affine": [round(float(v), 6) for r in record.geometry.affine for v in r]})
        return StudyInput(str(row[STUDY_ID]), paths, key, fold, payload, str(record.source)), audit

    def resolve(self, frame: pd.DataFrame, fold: int | None, *, raise_errors: bool = True) -> PooledItems:
        """Items of every usable row. Fold-agnostic manifests are resolved once per study and reused."""
        out = PooledItems()
        audits = []
        rows = frame.to_dict("records")
        box_studies = Counter(str(r[PATIENT_ID]) for r in rows if self.uses_box(r))
        for i, row in enumerate(rows):
            boxed = self.uses_box(row)
            wanted = None if boxed else fold if fold is not None and str(fold) in self.mask_folds else None
            memo = (str(row[STUDY_ID]), wanted)
            if memo not in self._memo or not raise_errors:
                item, audit = (self._resolve_box(row, wanted, raise_errors, box_studies[str(row[PATIENT_ID])]) if boxed
                               else self._resolve(row, wanted, raise_errors))
                if raise_errors:
                    self._memo[memo] = (item, audit)
            else:
                item, audit = self._memo[memo]
            audits.append(audit)
            if item is not None:
                out.items.append(item)
                out.study_index.append(i)
        out.audit = pd.DataFrame(audits)
        return out

    def load(self, item: StudyInput) -> np.ndarray:
        """``[5, *S]`` float32 (cached): :data:`CHANNELS` then the lesion mask."""
        def build() -> tuple[np.ndarray, np.ndarray]:
            if item.box is not None:
                loaded = {p: load_series(p) for p in dict.fromkeys(item.paths)}
                pre, affine = loaded[item.paths[0]]
                return build_crop([loaded[p] for p in item.paths], box_roi(item.box, pre.shape), affine, self.settings,
                                  roi_is_box=True)
            record = self.provider.get(item.mask_key, item.fold)
            if record is None:
                raise ValueError(f"mask of study {item.study_id} disappeared")
            loaded = {p: load_series(p) for p in dict.fromkeys(item.paths)}
            return build_crop([loaded[p] for p in item.paths], np.isin(np.asarray(record.array), self.settings.roi_classes),
                              np.asarray(record.geometry.affine, dtype=np.float64), self.settings)

        return self.cache.get_or_build(CACHE_KIND, item.payload, build, source=item.study_id).data


def box_roi(box: Box, shape: Sequence[int]) -> np.ndarray:
    """Boolean volume of a half-open array box; a box outside the grid is an error."""
    starts, ends = box
    if len(starts) != len(shape) or any(not 0 <= a < b <= n for a, b, n in zip(starts, ends, shape)):
        raise ValueError(f"annotation box {box} does not fit the grid {tuple(shape)}")
    roi = np.zeros(tuple(int(n) for n in shape), dtype=bool)
    roi[tuple(slice(int(a), int(b)) for a, b in zip(starts, ends))] = True
    return roi


def augment_light(data: np.ndarray, rng: np.random.Generator, spatial_axes: Sequence[int]) -> np.ndarray:
    """``augmentation=light``: each spatial axis flipped with p = 0.5 (image and mask together); one +-10 % factor on
    the three phase channels (the enhancement ratio and the mask are left alone)."""
    flips = [a for a in spatial_axes if rng.random() < 0.5]
    out = np.flip(data, axis=flips).copy() if flips else data.copy()
    out[:3] *= float(rng.uniform(0.9, 1.1))
    return out


def group_values(frame: pd.DataFrame, by: str) -> np.ndarray:
    """Sampling group per row: ``collection`` or ``collection_group``."""
    return frame[COLLECTION if by == "collection" else COLLECTION_GROUP].astype(str).to_numpy()


__all__ = ["AUDIT_EXTRA", "BOX_SOURCE", "CHANNELS", "N_CHANNELS", "PooledInputSettings", "PooledItems",
           "PooledStudyInput", "RULE_VERSION", "StudyInput", "augment_light", "box_roi", "build_crop", "dce4_channels",
           "group_values", "lesion_window", "pooled_settings_from_cfg", "pre_contrast_scale", "sample_grid"]
