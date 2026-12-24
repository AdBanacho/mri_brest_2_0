"""Grad-CAM and penultimate features of the pooled image networks (paper Fig. 6 and the site probe, ESM S5).

Grad-CAM (Selvaraju 2017) on the last feature map of the shared backbone: the channel weights are the spatial means of
the gradient of the class evidence, the map is the rectified weighted sum, upsampled to the input grid and scaled to
0-1. The evidence is ``logit[c] - logsumexp(other logits)``, the log-odds of class ``c`` against the rest: in a
two-class softmax head either logit alone carries only half of the decision.

The map is as coarse as the last feature map (DenseNet121 on 96 voxels: 3 cells per axis), so it shows which part of
the crop mattered, not a contour. An ensemble's map is the mean of the members' scaled maps. Only networks with a
convolutional ``backbone`` are supported (R2 family), 3D or 2D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def class_evidence(logits: torch.Tensor, target_class: int) -> torch.Tensor:
    """Log-odds of ``target_class`` against all other classes, per row of ``[B, K]``."""
    others = [k for k in range(logits.shape[1]) if k != int(target_class)]
    return logits[:, int(target_class)] - torch.logsumexp(logits[:, others], dim=1)


def grad_cam(network: torch.nn.Module, x: torch.Tensor, head: str, target_class: int = 1) -> np.ndarray:
    """``[B, *S]`` maps in 0-1 for inputs ``[B, C, *S]``; a map without positive evidence is all zero."""
    if not hasattr(network, "backbone"):
        raise TypeError(f"{type(network).__name__} has no convolutional backbone: Grad-CAM is not defined for it")
    training = network.training
    network.eval()
    try:
        with torch.enable_grad():
            # the input requires grad, so the graph exists even if every parameter is frozen
            maps = network.backbone(x.detach().clone().requires_grad_(True))[-1]
            evidence = class_evidence(network.heads(maps.flatten(2).mean(dim=2))[head], target_class)
            gradient, = torch.autograd.grad(evidence.sum(), maps)
        weights = gradient.flatten(2).mean(dim=2)
        cam = F.relu((weights.reshape(*weights.shape, *(1,) * (maps.dim() - 2)) * maps).sum(dim=1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=tuple(x.shape[2:]), mode="trilinear" if maps.dim() == 5 else "bilinear",
                            align_corners=False)[:, 0]
        peak = cam.flatten(1).amax(dim=1).reshape(-1, *(1,) * (cam.dim() - 1))
        return torch.where(peak > 0, cam / peak.clamp_min(torch.finfo(cam.dtype).tiny), torch.zeros_like(cam)).cpu().numpy()
    finally:
        network.train(training)


@dataclass
class CaseImage:
    """One case for the figure: the axial slice (rows = posterior, columns = patient left) with the largest lesion area."""
    image: np.ndarray        # early post-contrast channel
    mask: np.ndarray
    cam: np.ndarray
    spacing_mm: float


def _members(predictor: Any) -> list[Any]:
    return list(getattr(predictor, "members", [predictor]))


def to_best_device(predictor: Any) -> Any:
    """Move every member's network to the GPU when there is one (checkpoints are loaded on the CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for member in _members(predictor):
        member.network.to(device)
    return predictor


def _items(member: Any, frame: pd.DataFrame) -> list[tuple[int, Any]]:
    source = getattr(member.owner, "source", None)
    if source is None or not hasattr(member.network, "backbone"):
        raise TypeError("saliency needs a pooled CNN on lesion crops (channel_set=dce4)")
    resolved = source.resolve(frame.reset_index(drop=True), member.fold)
    return list(zip(resolved.study_index, resolved.items))


def case_images(predictor: Any, frame: pd.DataFrame, target_class: int = 1) -> dict[int, CaseImage]:
    """Row position in ``frame`` -> figure material of every case with a usable mask (ensemble: mean map)."""
    from mribreast.imaging.pooled_input import CHANNELS, N_CHANNELS

    members, out = _members(predictor), {}
    owner = members[0].owner
    three_d = owner.settings.image_dim == "3d"
    for position, item in _items(members[0], frame):
        data = owner.source.load(item)
        x = torch.from_numpy(np.ascontiguousarray(data[:N_CHANNELS]))
        batch = x[None] if three_d else x.permute(3, 0, 1, 2)          # 2D CNN: one slice = one item
        maps = [grad_cam(m.network, batch.to(next(m.network.parameters()).device), m.owner.main, target_class)
                for m in members]
        cam = np.mean(maps, axis=0)
        cam = cam[0] if three_d else cam.transpose(1, 2, 0)
        mask = data[N_CHANNELS] > 0
        k = int(mask.sum(axis=(0, 1)).argmax())
        planes = [data[CHANNELS.index("early")][..., k], mask[..., k], cam[..., k]]
        if three_d:                                                     # [left, posterior] -> rows posterior
            planes = [p.T for p in planes]
        out[position] = CaseImage(*(np.asarray(p) for p in planes), spacing_mm=owner.settings.spacing)
    return out


def penultimate_features(predictor: Any, frame: pd.DataFrame,
                         columns: Sequence[str] = ("patient_id", "study_id", "collection")) -> pd.DataFrame:
    """Global-average-pooled last feature map (the input of the heads) of the FIRST ensemble member, one row per study.
    Members have unrelated feature axes, so they are not averaged. 2D: mean over the slices."""
    from mribreast.imaging.pooled_input import N_CHANNELS

    member = _members(predictor)[0]
    three_d = member.owner.settings.image_dim == "3d"
    frame = frame.reset_index(drop=True)
    positions, rows = [], []
    member.network.eval()
    device = next(member.network.parameters()).device
    with torch.no_grad():
        for position, item in _items(member, frame):
            x = torch.from_numpy(np.ascontiguousarray(member.owner.source.load(item)[:N_CHANNELS]))
            batch = (x[None] if three_d else x.permute(3, 0, 1, 2)).to(device)
            rows.append(member.network.backbone(batch)[-1].flatten(2).mean(dim=2).mean(dim=0).cpu().numpy())
            positions.append(position)
    values = np.stack(rows)
    out = frame.loc[positions, list(columns)].reset_index(drop=True)
    return pd.concat([out, pd.DataFrame(values, columns=[f"r2_{k:04d}" for k in range(values.shape[1])])], axis=1)


__all__ = ["CaseImage", "case_images", "class_evidence", "grad_cam", "penultimate_features", "to_best_device"]
