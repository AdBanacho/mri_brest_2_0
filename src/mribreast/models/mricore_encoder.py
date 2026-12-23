"""MRI-CORE ViT-B slice encoder with adapters (model R3; docs/research/pooled-design.md section 4).

The model classes come from a local, read-only ``mri_foundation`` checkout (``mri_foundation_repo`` or the environment
variable ``MRI_FOUNDATION_REPO``); weights come from local files only. The checkout is imported under a private name
and without writing bytecode. ``prepare/segmentation/mri_core.py`` loads the same encoder for segmentation; the train
and validate stages must not import ``prepare/``, so the few lines both need are repeated here.

Weights: SAM ViT-B image encoder (position embedding, neck), then the MRI-CORE teacher backbone over ``patch_embed``
and every block (the segmentation loader does the same). The absolute position embedding is interpolated to the input
size (multiple of 16; SAM's own is 64 x 64 for 1024 px).

Trainable: the adapters of :data:`ADAPTER_BLOCKS` and the 4 -> 3 channel projection in front of the patch embedding.
Every pretrained tensor is frozen; frozen tensors are not written into the fold checkpoints, their files are recorded
by content hash and read again at load time.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

ADAPTER_BLOCKS = (0, 1, 10, 11)
PATCH = 16
VIT_B = {"embed_dim": 768, "depth": 12, "num_heads": 12, "global_attn_indexes": [2, 5, 8, 11], "window_size": 14}
NECK_CHANNELS = 256
REPO_ENV = "MRI_FOUNDATION_REPO"
_PACKAGE = "_mribreast_mri_foundation_encoder"


def resolve_repo(configured: str | None) -> Path:
    repo = configured or os.environ.get(REPO_ENV, "")
    if not repo:
        raise FileNotFoundError(f"image_arch=mricore_adapter needs mri_foundation_repo (or {REPO_ENV}): a local "
                                "mri_foundation checkout")
    path = Path(repo)
    if not (path / "models" / "sam" / "__init__.py").is_file():
        raise FileNotFoundError(f"{path} is not an mri_foundation checkout (models/sam missing)")
    return path


def _encoder_class(repo: Path):
    """``ImageEncoderViT`` of the checkout, imported under a private package name, no bytecode written."""
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        if _PACKAGE in sys.modules:
            loaded = Path(sys.modules[_PACKAGE].__file__).resolve().parents[2]
            if loaded != repo.resolve():
                raise RuntimeError(f"MRI-CORE model code already imported from {loaded}, not {repo}")
        else:
            init = repo / "models" / "sam" / "__init__.py"
            spec = importlib.util.spec_from_file_location(_PACKAGE, init, submodule_search_locations=[str(init.parent)])
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[_PACKAGE] = module
            try:
                spec.loader.exec_module(module)
            except ImportError as error:
                del sys.modules[_PACKAGE]
                raise ImportError(f"{error}. Install the extras of the MRI-CORE model code: pip install -e "
                                  "'.[segment]'") from error
        return importlib.import_module(f"{_PACKAGE}.modeling.image_encoder").ImageEncoderViT
    finally:
        sys.dont_write_bytecode = previous


def dino_backbone_to_encoder(state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """MRI-CORE DINOv2 teacher backbone -> ``ImageEncoderViT`` keys (blocks and patch_embed only)."""
    out: dict[str, torch.Tensor] = {}
    for key, value in state.get("teacher", state).items():
        block = re.fullmatch(r"backbone\.blocks\.(?:\d+\.)?(\d+)\.(.+)", key)
        if block:
            out[f"blocks.{block.group(1)}.{block.group(2).replace('fc', 'lin')}"] = value
        elif key.startswith("backbone.patch_embed."):
            out[key[len("backbone."):]] = value
    return out


def interpolate_pos_embed(pos: torch.Tensor, grid: tuple[int, ...]) -> torch.Tensor:
    """``[1, H, W, C]`` to another patch grid (bicubic)."""
    if tuple(pos.shape[1:3]) == tuple(grid):
        return pos
    return F.interpolate(pos.permute(0, 3, 1, 2), size=tuple(grid), mode="bicubic",
                         align_corners=False).permute(0, 2, 3, 1)


class MriCoreEncoder(nn.Module):
    """``[N, in_channels, H, W]`` -> ``[N, 256, H/16, W/16]``."""

    def __init__(self, repo: str | Path, *, in_channels: int, image_size: int,
                 architecture: Mapping[str, Any] | None = None):
        super().__init__()
        if image_size % PATCH:
            raise ValueError(f"image_arch=mricore_adapter: target_size_2d must be a multiple of {PATCH}, got {image_size}")
        arch = {**VIT_B, **dict(architecture or {})}
        depths = sorted(d for d in ADAPTER_BLOCKS if d < arch["depth"])
        args = argparse.Namespace(if_encoder_adapter=True, encoder_adapter_depths=depths)
        self.encoder = _encoder_class(Path(repo))(args, img_size=image_size, patch_size=PATCH, in_chans=3,
                                                  out_chans=NECK_CHANNELS, use_rel_pos=False, **arch)
        self.project = nn.Conv2d(in_channels, 3, kernel_size=1)
        with torch.no_grad():      # start from pre, early, late on the three pretrained input channels
            self.project.weight.zero_()
            self.project.bias.zero_()
            for i in range(min(3, in_channels)):
                self.project.weight[i, i] = 1.0
        for name, parameter in self.encoder.named_parameters():
            parameter.requires_grad = "Adapter" in name

    def frozen_keys(self) -> set[str]:
        return {f"encoder.{k}" for k in self.encoder.state_dict() if "Adapter" not in k}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.project(x))

    def load_pretrained(self, sam_checkpoint: str | Path, mricore_checkpoint: str | Path) -> dict[str, Any]:
        """SAM image encoder, then the MRI-CORE blocks and patch embedding; every frozen tensor must be covered."""
        sam = torch.load(str(sam_checkpoint), map_location="cpu", weights_only=True)
        prefix = "image_encoder."
        state = {k[len(prefix):]: v for k, v in sam.items() if k.startswith(prefix) and "rel_pos" not in k}
        core = dino_backbone_to_encoder(torch.load(str(mricore_checkpoint), map_location="cpu", weights_only=True))
        target = self.encoder.state_dict()
        needed = {k for k in target if "Adapter" not in k}
        backbone = {k for k in needed if k.startswith(("blocks.", "patch_embed."))}
        if "pos_embed" in state:
            state["pos_embed"] = interpolate_pos_embed(state["pos_embed"], tuple(target["pos_embed"].shape[1:3]))
        merged = {**state, **core}
        missing = sorted((needed - set(merged)) | (backbone - set(core)))
        wrong = sorted(k for k in merged if k not in target or tuple(merged[k].shape) != tuple(target[k].shape))
        if missing or wrong:
            raise ValueError(f"{sam_checkpoint} / {mricore_checkpoint} do not cover the ViT-B encoder: missing "
                             f"{missing[:4]}, unexpected or mismatched {wrong[:4]}")
        self.encoder.load_state_dict(merged, strict=False)
        return {"blocks_and_patch_embed": "mri_core", "pos_embed": "sam (bicubic to the input grid)", "neck": "sam",
                "adapters": "trained", "channel_projection": "trained, initialised to pre/early/late"}


__all__ = ["ADAPTER_BLOCKS", "MriCoreEncoder", "NECK_CHANNELS", "dino_backbone_to_encoder", "interpolate_pos_embed",
           "resolve_repo"]
