"""``mricore-embed --roi mask``: frozen MRI-CORE embeddings of the lesion mask for every pooled collection (model R1).

Per study (docs/segmentation-mri-core.md section 10):

1. pre, early and late post-contrast volumes from ``phase_records.csv`` (time or index rule) and the lesion mask from
   the unified mask manifest, all on one native grid;
2. the slices of the acquisition plane that contain the lesion (at most ``--max_slices``, evenly spaced);
3. four encoder inputs per slice: pre, early and late scaled to [0, 1], and the enhancement map (early - pre) / pre
   with the fixed window :data:`ENHANCEMENT_WINDOW`; the whole slice is resized to ``--image_size``;
4. the frozen encoder's patch tokens (768-d, as in the Duke box mode), averaged with the share of lesion pixels in each
   token as the weight, then averaged over the slices.

Output columns: ``patient_id, study_id, collection, mricore_{pre,early,late,enh}_<k>``. When early and late are the
same phase the early vector is copied, not computed twice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mribreast.data.mricore import POOLED_MRICORE_COLUMN
from mribreast.data.pooled_features import PHASE_KEYS
from mribreast.prepare import mricore_embed as me
from mribreast.prepare import pooled_studies as ps

CACHE_VERSION = "mricore-pooled-v1"
INTENSITIES = ("per_slice", "per_volume", "pre_contrast")
SCALE_PERCENTILES = (0.5, 99.5)
ENHANCEMENT_WINDOW = (0.0, 3.0)      # 0-300 % enhancement -> [0, 1], the same for every study
BOX_ONLY = {"phase": 1, "subtract_phase": None, "pool": "roi", "roi_margin": 0.1, "annotation_boxes_file": None}


def pooled_columns(dim: int) -> list[str]:
    return [f"mricore_{phase}_{k:03d}" for phase in PHASE_KEYS for k in range(dim)]


def plane_image(volume: np.ndarray, axis: int, index: int, flip_rows: bool) -> np.ndarray:
    """Slice ``index`` as an image (rows, columns). Axial: rows = array axis 1 (as in the box mode); sagittal and
    coronal: rows = array axis 2, reversed when that axis points up, so the head is always at the top."""
    plane = np.take(volume, index, axis=axis).T
    return plane[::-1] if flip_rows else plane


def lesion_slices(mask: np.ndarray, axis: int, max_slices: int) -> list[int]:
    """Slices that contain the lesion, evenly thinned to ``max_slices`` (0 = all)."""
    hits = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
    return [int(hits[k]) for k in me.select_slices(0, len(hits), max_slices)]


def pooled_embedding(volumes: ps.StudyVolumes, axis: int, *, encoder: Any, layer: str, image_size: int, max_slices: int,
                     batch_size: int, device: str, intensity: str, final_norm: Mapping[str, Any] | None = None
                     ) -> tuple[np.ndarray, dict[str, Any]]:
    """Concatenated ``pre, early, late, enh`` vectors + audit values of one study."""
    import nibabel as nib
    import torch
    import torch.nn.functional as F

    images, mask = volumes.images, volumes.mask
    low, high = ps.pre_scale(images["pre"], SCALE_PERCENTILES)
    same = images["late"] is images["early"]
    slices = lesion_slices(mask, axis, max_slices)
    flip = axis != 2 and nib.aff2axcodes(volumes.affine)[2] == "S"
    grid = image_size // me.PATCH_SIZE
    mean = torch.tensor(me.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(me.IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def plane(phase: str, index: int) -> np.ndarray:
        if phase == "enh":
            value = ps.enhancement(plane_image(images["pre"], axis, index, flip),
                                   plane_image(images["early"], axis, index, flip), high, clip=ENHANCEMENT_WINDOW)
            return (value - ENHANCEMENT_WINDOW[0]) / (ENHANCEMENT_WINDOW[1] - ENHANCEMENT_WINDOW[0])
        image = plane_image(images[phase], axis, index, flip)
        if intensity == "per_slice":     # min-max of the slice, as MRI-CORE's own dataset code: nothing is clipped
            lo, hi = float(image.min()), float(image.max())
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                raise ValueError(f"{phase} slice {index} has no usable intensity range ({lo:g}, {hi:g})")
        else:
            lo, hi = ranges[phase]
        return np.clip((image - lo) / (hi - lo), 0.0, 1.0)

    ranges = dict.fromkeys(ps.SERIES_PHASES, (low, high))
    if intensity == "per_volume":
        ranges.update({p: ps.pre_scale(images[p], SCALE_PERCENTILES) for p in ("early", "late")})
    vectors: dict[str, np.ndarray] = {}
    for phase in PHASE_KEYS:
        if phase == "late" and same:
            vectors["late"] = vectors["early"]
            continue
        total: Any = 0
        for i in range(0, len(slices), batch_size):
            chunk = slices[i:i + batch_size]
            batch = torch.from_numpy(np.stack([plane(phase, s) for s in chunk]).astype(np.float32)).unsqueeze(1)
            batch = F.interpolate(batch.to(device), size=(image_size, image_size), mode="bilinear", align_corners=False)
            roi = np.stack([plane_image(mask, axis, s, flip) for s in chunk]).astype(np.float32)
            weights = F.adaptive_avg_pool2d(torch.from_numpy(roi).unsqueeze(1), (grid, grid)).to(device)
            with torch.no_grad():
                fmap = me.encode(encoder, (batch.repeat(1, 3, 1, 1) - mean) / std, layer, final_norm).float()
            total = total + ((fmap * weights).sum(dim=(2, 3)) / weights.sum(dim=(2, 3))).sum(dim=0)
        vectors[phase] = (total / len(slices)).cpu().numpy().astype(np.float64)
    vector = np.concatenate([vectors[p] for p in PHASE_KEYS])
    if not np.isfinite(vector).all():
        raise ValueError("encoder returned non-finite features")
    n_lesion = int(mask.any(axis=tuple(a for a in range(3) if a != axis)).sum())
    info = {"slice_axis": axis, "n_lesion_slices": n_lesion, "n_slices": len(slices), "lesion_voxels": int(mask.sum()),
            # share of lesion voxels above the upper end of the early image's range (clipped to 1 for the encoder)
            "early_clipped_fraction": 0.0 if intensity == "per_slice" else round(float((images["early"][mask] > ranges["early"][1]).mean()), 4)}
    return vector, info


def check_box_options(args: Any) -> None:
    changed = [k for k, default in BOX_ONLY.items() if getattr(args, k) != default]
    if changed:
        raise SystemExit(f"--roi mask does not use {['--' + k for k in changed]} (options of the Duke box mode)")


def run(args: Any) -> int:
    import torch

    from mribreast.prepare.segmentation.pooled import through_plane_axis

    check_box_options(args)
    shard = ps.parse_shard(args.shard)
    studies, audit = ps.load_studies(args.phase_records, args.mask_manifest, args.phase_rule)
    ps.check_output(args.output, studies)
    if args.limit:
        studies = studies[:args.limit]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder, final_norm, weight_check = me.load_encoder(args.mricore_repo, args.checkpoint, args.image_size, device,
                                                        args.layer)
    columns = pooled_columns(256 if args.layer == "neck" else 768)
    settings = {"version": CACHE_VERSION, "checkpoint_sha256": me._sha256(Path(args.checkpoint).resolve()),
                "phase_rule": args.phase_rule, "layer": args.layer, "image_size": args.image_size,
                "max_slices": args.max_slices, "intensity": args.intensity,
                "scale_percentiles": list(SCALE_PERCENTILES), "enhancement_window": list(ENHANCEMENT_WINDOW),
                "enhancement_floor_fraction": ps.FLOOR_FRACTION, "enhancement_post_phase": "early"}
    paths = ps.output_paths(args.output, shard, args.limit, "provenance")
    if args.cache_dir:
        paths["cache"] = Path(args.cache_dir)
    cache = me.EmbeddingCache(paths["cache"], ps.settings_key(settings))

    def compute(study: ps.PooledStudy) -> tuple[Sequence[str], np.ndarray, dict[str, Any]]:
        volumes = ps.load_volumes(study)
        vector, info = pooled_embedding(
            volumes, through_plane_axis(study.plane, volumes.spacing), encoder=encoder, layer=args.layer,
            image_size=args.image_size, max_slices=args.max_slices, batch_size=args.batch_size, device=device,
            intensity=args.intensity, final_norm=final_norm)
        if len(vector) != len(columns):
            raise RuntimeError(f"encoder gave {len(vector)} features, expected {len(columns)}")
        return columns, vector, info

    table, rows = ps.run_studies(studies, compute, cache, shard=shard)
    return ps.publish(paths, table, rows if shard[1] > 1 else [*rows, *audit], POOLED_MRICORE_COLUMN, {
        "command": "mricore-embed --roi mask", "settings": settings, "settings_key": cache.key,
        **ps.input_manifest(args), "mricore_repo": str(Path(args.mricore_repo).resolve()),
        "mricore_commit": me._git_commit(Path(args.mricore_repo)), "checkpoint": str(Path(args.checkpoint).resolve()),
        "weight_check": weight_check, "device": device, "torch": torch.__version__}, cache)


__all__ = ["ENHANCEMENT_WINDOW", "INTENSITIES", "lesion_slices", "plane_image", "pooled_columns", "pooled_embedding",
           "run"]
