"""Shared-backbone multi-head networks of the pooled image models (pooled design section 4).

* :class:`MultiTaskCNN`      R2 / R2-2D / R2-seg: fcn, resnet10/18 or densenet121, optional segmentation decoder
* :class:`MultiTaskMLP`      R1-mt: heads on frozen features
* :class:`SliceAttentionNet` R3: slice encoder (MRI-CORE with adapters) + attention pooling over the slices

Every ``forward`` returns ``{"logits": {target: [B, K]}, "segmentation": [B, 1, *S] | None}``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

DECODER_WIDTH = 32
MLP_DROPOUT = 0.2
ATTENTION_WIDTH = 128


class Backbone(nn.Module):
    """Feature pyramid of an existing image network: ``forward`` returns feature maps from fine to coarse."""

    def __init__(self, name: str, *, spatial_dims: int, in_channels: int, extra: Mapping[str, Any] | None = None):
        super().__init__()
        self.name = name
        extra = dict(extra or {})
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        if name == "fcn":
            if extra:
                raise ValueError("mri_extra_json is not used by mri_model=fcn")
            self.convs = nn.ModuleList([conv(a, b, 3, padding=1) for a, b in ((in_channels, 8), (8, 16), (16, 32))])
            self.pool = nn.MaxPool3d(2) if spatial_dims == 3 else nn.MaxPool2d(2)
            self.channels = [8, 16, 32]
        elif name == "densenet121":
            from monai.networks.nets import DenseNet121

            net = DenseNet121(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=2, **extra)
            self.features = net.features
            self.channels = []        # filled by a dry run below
        elif name in ("resnet10", "resnet18"):
            from monai.networks import nets
            from monai.networks.nets.resnet import get_medicalnet_pretrained_resnet_args

            bias_downsample, shortcut = get_medicalnet_pretrained_resnet_args(int(name[len("resnet"):]))
            options: dict[str, Any] = {"conv1_t_stride": 2, "shortcut_type": shortcut,
                                       "bias_downsample": bool(bias_downsample), **extra}   # MedicalNet architecture
            net = getattr(nets, name)(spatial_dims=spatial_dims, n_input_channels=in_channels, num_classes=2, **options)
            del net.fc
            self.net = net
            self.channels = []
        else:
            raise ValueError(f"unknown mri_model {name!r}")
        if not self.channels:
            training = self.training
            self.eval()
            with torch.no_grad():
                self.channels = [int(f.shape[1]) for f in self(torch.zeros((1, in_channels) + (32,) * spatial_dims))]
            self.train(training)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        maps: list[torch.Tensor] = []
        if self.name == "fcn":
            for layer in self.convs:
                x = self.pool(F.relu(layer(x)))
                maps.append(x)
        elif self.name == "densenet121":
            for name, layer in self.features.named_children():
                if name == "pool0" or name.startswith("transition"):
                    maps.append(x)
                x = layer(x)
            maps.append(F.relu(x))
        else:
            net = self.net
            x = net.act(net.bn1(net.conv1(x)))
            maps.append(x)
            if not net.no_max_pool:
                x = net.maxpool(x)
            for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
                x = layer(x)
                maps.append(x)
        return maps


class Heads(nn.Module):
    """One linear head per target."""

    def __init__(self, features: int, heads: Mapping[str, int]):
        super().__init__()
        self.layers = nn.ModuleDict({name: nn.Linear(features, int(k)) for name, k in heads.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: layer(x) for name, layer in self.layers.items()}


class SegmentationDecoder(nn.Module):
    """Light top-down pyramid (1x1 laterals, add, 3x3 conv), upsampled to the input grid: one lesion logit."""

    def __init__(self, channels: Sequence[int], spatial_dims: int, width: int = DECODER_WIDTH):
        super().__init__()
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.mode = "trilinear" if spatial_dims == 3 else "bilinear"
        self.lateral = nn.ModuleList([conv(c, width, 1) for c in channels])
        self.smooth = nn.ModuleList([conv(width, width, 3, padding=1) for _ in channels[:-1]])
        self.out = conv(width, 1, 1)

    def forward(self, maps: Sequence[torch.Tensor], size: Sequence[int]) -> torch.Tensor:
        x = self.lateral[-1](maps[-1])
        for i in range(len(maps) - 2, -1, -1):
            x = F.interpolate(x, size=maps[i].shape[2:], mode=self.mode, align_corners=False)
            x = F.relu(self.smooth[i](x + self.lateral[i](maps[i])))
        return F.interpolate(self.out(x), size=tuple(size), mode=self.mode, align_corners=False)


class MultiTaskCNN(nn.Module):
    def __init__(self, name: str, *, spatial_dims: int, in_channels: int, heads: Mapping[str, int],
                 segmentation: bool = False, extra: Mapping[str, Any] | None = None):
        super().__init__()
        self.backbone = Backbone(name, spatial_dims=spatial_dims, in_channels=in_channels, extra=extra)
        self.heads = Heads(self.backbone.channels[-1], heads)
        self.decoder = SegmentationDecoder(self.backbone.channels, spatial_dims) if segmentation else None

    def forward(self, x: torch.Tensor, segment: bool = True) -> dict[str, Any]:
        maps = self.backbone(x)
        pooled = maps[-1].flatten(2).mean(dim=2)
        seg = self.decoder(maps, x.shape[2:]) if self.decoder is not None and segment else None
        return {"logits": self.heads(pooled), "segmentation": seg}


class MultiTaskMLP(nn.Module):
    def __init__(self, in_features: int, heads: Mapping[str, int], hidden: Sequence[int], dropout: float = MLP_DROPOUT):
        super().__init__()
        layers: list[nn.Module] = []
        width = int(in_features)
        for h in hidden:
            layers += [nn.Linear(width, int(h)), nn.ReLU(), nn.Dropout(dropout)]
            width = int(h)
        self.trunk = nn.Sequential(*layers)
        self.heads = Heads(width, heads)

    def forward(self, x: torch.Tensor, segment: bool = True) -> dict[str, Any]:
        return {"logits": self.heads(self.trunk(x)), "segmentation": None}


class AttentionPool(nn.Module):
    """Attention pooling over the slices of a study: ``softmax(w(tanh(V h)))``."""

    def __init__(self, features: int, width: int = ATTENTION_WIDTH):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(x), dim=1)
        return (weights * x).sum(dim=1), weights[..., 0]


class SliceAttentionNet(nn.Module):
    """``x`` = ``[B, C, H, W, S]``: every slice through ``encoder`` (``[N, C, H, W] -> [N, F, h, w]``), mean over the
    patches, attention over the slices, one head per target."""

    def __init__(self, encoder: nn.Module, features: int, heads: Mapping[str, int]):
        super().__init__()
        self.encoder = encoder
        self.pool = AttentionPool(features)
        self.heads = Heads(features, heads)

    def forward(self, x: torch.Tensor, segment: bool = True) -> dict[str, Any]:
        b, c, h, w, s = x.shape
        flat = x.permute(0, 4, 1, 2, 3).reshape(b * s, c, h, w)
        z = self.encoder(flat).flatten(2).mean(dim=2).reshape(b, s, -1)
        pooled, weights = self.pool(z)
        return {"logits": self.heads(pooled), "segmentation": None, "slice_weights": weights}


# ------------------------------------------------------------------------------------------------- MedicalNet weights
def load_medicalnet(backbone: Backbone, path: str) -> dict[str, Any]:
    """Initialise a 3D resnet backbone from a local MedicalNet checkpoint; returns a provenance record.

    The one-channel ``conv1`` is replicated over the input channels and divided by their number (the response to equal
    channels is unchanged). Every backbone tensor must be covered with the right shape, otherwise the file belongs to
    another architecture and loading fails."""
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    state = loaded.get("state_dict", loaded) if isinstance(loaded, Mapping) else loaded
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    target = backbone.net.state_dict()
    conv1 = target["conv1.weight"]
    if "conv1.weight" in state and state["conv1.weight"].shape[1] == 1 and conv1.shape[1] > 1:
        n = conv1.shape[1]
        state["conv1.weight"] = state["conv1.weight"].repeat(1, n, *(1,) * (conv1.dim() - 2)) / n
    counters = [k for k in target if k.endswith("num_batches_tracked")]
    missing = sorted(set(target) - set(state) - set(counters))
    wrong = sorted(k for k in set(target) & set(state) if tuple(target[k].shape) != tuple(state[k].shape))
    if missing or wrong:
        raise ValueError(f"{path} does not hold MedicalNet weights of {backbone.name}: missing {missing[:4]}, "
                         f"shape mismatch {wrong[:4]}")
    backbone.net.load_state_dict({k: state[k] for k in target if k in state}, strict=False)
    return {"file": str(path), "tensors_loaded": len(set(target) & set(state)),
            "unused_tensors": sorted(set(state) - set(target))[:10], "conv1": f"1 -> {conv1.shape[1]} channels, mean"}


__all__ = ["AttentionPool", "Backbone", "Heads", "MultiTaskCNN", "MultiTaskMLP", "SegmentationDecoder",
           "SliceAttentionNet", "load_medicalnet"]
