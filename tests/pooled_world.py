"""The synthetic pooled world of ``mribreast.synthetic.pooled`` and the small CPU configurations the tests run on it."""

from __future__ import annotations

from typing import Any

from mribreast.config import schema
from mribreast.synthetic.pooled import AXIAL, SAGITTAL, _affine, write_world  # noqa: F401 - re-exported for the tests


def world_cfg(world: dict[str, Any], stage: str = "train", **overrides: Any) -> dict[str, Any]:
    """dce4 fcn configuration on the world (``None`` removes a key)."""
    root = world["root"]
    values = {**world["base"], "target": "hr_pos", "branches": "image", "channel_set": "dce4",
              "phase_records_file": world["phase_records_file"], "mask_manifest_file": world["mask_manifest_file"],
              "mask_provider": "local_files", "mask_kind": "mixed", "mask_mode": "roi_crop",
              "mask_empty_policy": "error", "mri_model": "fcn", "target_size": "16 16 16", "crop_spacing": "2.0",
              "loss": "ce", "batch_sampling": "balanced_collection", "batch_size": "8", "epoch": "2", "lr": "0.01",
              "num_workers": "0", "ensemble_seeds": "1", "threshold_calibration_folds": "3",
              "split_scheme": "leave_collection_out", "prepared_root": str(root / "prepared"),
              "checkpoint_root": str(root / "ckpt"), "logs_root": str(root / "logs"),
              "trainer_extra_json": '{"enable_progress_bar": false, "accelerator": "cpu"}', **overrides}
    if stage == "validate":
        values.setdefault("validation_root", str(root / "validation"))
    return schema.resolve(stage, {k: v for k, v in values.items() if v is not None})


def feature_overrides(world: dict[str, Any], arch: str, groups: str = "mricore") -> dict[str, Any]:
    """Overrides turning :func:`world_cfg` into a frozen-feature model."""
    files = {"mricore": "pooled_mricore_file", "radiomics_pooled": "pooled_radiomics_file"}
    out = {k: None for k in ("channel_set", "phase_records_file", "mask_manifest_file", "mask_provider", "mask_kind",
                             "mask_mode", "mask_empty_policy", "target_size", "crop_spacing")}
    out.update({"image_arch": arch, "image_feature_groups": groups},
               **{files[g]: world[files[g]] for g in groups.split(",")})
    if arch == "feature_lr":
        out.update(batch_sampling=None, loss=None, ensemble_seeds=None)
    return out
