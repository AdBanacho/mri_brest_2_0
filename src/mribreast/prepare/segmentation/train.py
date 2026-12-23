"""S1: fine-tune MRI-CORE/SAM for box-prompted lesion segmentation (docs/research/pooled-design.md section 3).

* Model: the MRI-CORE encoder (DINOv2 ViT-B, our loader in :mod:`.mri_core`) with the repository's adapters in
  encoder blocks 0, 1, 10 and 11, plus SAM's prompt encoder and 3-output mask decoder (``num_cls=3``; the repo's
  ``num_cls=1`` set-up is never used: its mask tokens would be random). Trainable: the adapters of those four
  blocks, the whole prompt encoder and the whole mask decoder. Everything else stays frozen.
* Data: 2D slices through the lesion (every slice of the expert mask along the study's through-plane axis) from
  the slice cache of ``pooled-seg-items``. Input = early post minus pre, percentile-clipped, then exactly the
  inference preprocessing (square context window around the box, window min-max, uint8 quantisation, 1024 px,
  ImageNet normalisation; :func:`.mri_core.preprocess_windows`).
* Prompts: the lesion's 3D bounding box projected on the slice (as a Duke annotation box is at inference), every
  edge jittered by up to +-10 % of the extent and grown by a random margin of 0-20 % per side; the context
  window side is ``U(2.5, 3.5)`` x the longest box side (inference uses 3).
* Loss: Dice + binary cross-entropy on the decoder's low-resolution logits, minimum over the 3 outputs (SAM's
  ambiguity-aware loss), plus MSE of the predicted IoU against the realised IoU, so ``best_iou`` picking at
  inference stays meaningful.
* Folds: ``loco-<collection>`` (train on the other three) and ``final`` (all four). A fixed number of steps, no
  early stopping and no look at held-out masks.
* Determinism: one seed for the adapter initialisation, the slice/prompt sampler and torch; CUDA kernels and bf16
  autocast may still differ in the last bits.
* Output ``<out_dir>/<fold>/``: ``segmenter_state_dict.pt`` (``{"state_dict", "mribreast_segmenter"}``, loadable
  with ``segment-mri-core --weights state_dict --checkpoint``), ``train_manifest.json`` (collections and patient
  digest that trained the segmenter = ``known_overlap``), ``train_patients.csv``, ``loss.csv``, ``COMPLETE``.
  ``last.pt`` (model + optimiser + RNG states every ``checkpoint_every`` steps) lets a job killed at its time
  limit resume; it is removed when the fold completes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.prepare.segmentation import geometry as g
from mribreast.prepare.segmentation import pooled

TRAIN_VERSION = "pooled-seg-train-v1"
ADAPTER_BLOCKS = (0, 1, 10, 11)
CHECKPOINT_NAME = "segmenter_state_dict.pt"
RESUME_NAME = "last.pt"
MRI_CORE_OVERLAP = "MRI-CORE self-supervised pretraining may include Duke breast MRI (no labels)"


@dataclass(frozen=True)
class TrainSettings:
    steps: int = 6000
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 250
    seed: int = 20261223
    jitter: float = 0.10
    margin: tuple[float, float] = (0.0, 0.20)
    context: tuple[float, float] = (2.5, 3.5)
    min_window: int = 64
    adapter_blocks: tuple[int, ...] = ADAPTER_BLOCKS
    base_weights: str = "mri_core"
    iou_loss_weight: float = 1.0
    checkpoint_every: int = 500
    amp: bool = True                     # bf16 autocast on CUDA only

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch_size < 1 or self.lr <= 0 or self.checkpoint_every < 1:
            raise ValueError("steps, batch_size, checkpoint_every >= 1 and lr > 0 required")
        if not 1.0 <= self.context[0] <= self.context[1]:
            raise ValueError("context range must satisfy 1 <= low <= high")
        if self.base_weights not in ("mri_core", "sam"):
            raise ValueError("base_weights must be mri_core or sam")


# =========================================================================== trainable parameters
_ADAPTER = re.compile(r"image_encoder\.blocks\.(\d+)\..*Adapter")


def is_trainable(name: str, blocks: Sequence[int] = ADAPTER_BLOCKS) -> bool:
    """Adapters of ``blocks``, the prompt encoder and the mask decoder."""
    if name.startswith(("prompt_encoder.", "mask_decoder.")):
        return True
    match = _ADAPTER.match(name)
    return bool(match) and int(match.group(1)) in set(blocks)


def configure_trainable(model, blocks: Sequence[int] = ADAPTER_BLOCKS) -> list[str]:
    """Freeze everything except :func:`is_trainable`; returns the trainable parameter names."""
    names = []
    for name, param in model.named_parameters():
        param.requires_grad_(is_trainable(name, blocks))
        if param.requires_grad:
            names.append(name)
    present = {int(m.group(1)) for n in names if (m := _ADAPTER.match(n))}
    if present != set(blocks):
        raise ValueError(f"adapters expected in encoder blocks {sorted(blocks)}, found {sorted(present)} "
                         "(build the model with encoder_adapter_depths)")
    return names


# =========================================================================== sampling
def extract_from_crop(crop: np.ndarray, crop_origin: tuple[int, int], window: g.Window, fill: float = 0.0) -> np.ndarray:
    """Window (slice coordinates) from a cached crop whose top-left pixel is ``crop_origin``; outside -> ``fill``."""
    shifted = g.Window(window.h0 - int(crop_origin[0]), window.w0 - int(crop_origin[1]), window.side)
    return g.extract_window(np.asarray(crop, dtype=np.float32), shifted, fill)


@dataclass
class Batch:
    windows: list[np.ndarray]           # float32 [side, side] in [0, 1]
    boxes: list[tuple[float, float, float, float]]   # window pixels (x0, y0, x1, y1)
    targets: list[np.ndarray]           # bool [side, side]


class SliceSampler:
    """Random lesion slices of the training items with jittered box prompts (items drawn uniformly)."""

    def __init__(self, items: pd.DataFrame, cache_dir: str | os.PathLike, settings: TrainSettings, seed: int):
        from mribreast.prepare.segmentation.pipeline import window_unit

        self._unit = window_unit
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        self.data = []
        for item in items.to_dict("records"):
            cached = pooled.load_cached(cache_dir, item)
            if len(cached["slices"]):
                self.data.append(cached)
        if not self.data:
            raise ValueError("no cached lesion slices for the training items")

    def sample(self, n: int) -> Batch:
        s, rng = self.settings, self.rng
        batch = Batch([], [], [])
        for _ in range(n):
            cached = self.data[int(rng.integers(len(self.data)))]
            k = int(rng.integers(len(cached["slices"])))
            shape = tuple(int(v) for v in cached["plane_shape"])
            a0, _, b0, _ = (int(v) for v in cached["crop"])
            box = pooled.jitter_box(tuple(int(v) for v in cached["box2d"]), shape, rng, jitter=s.jitter,
                                    margin=s.margin)
            window = g.context_window(box, shape, float(rng.uniform(*s.context)), s.min_window)
            image = extract_from_crop(cached["planes"][k], (a0, b0), window, 0.0)
            target = extract_from_crop(cached["masks"][k], (a0, b0), window, 0.0) > 0
            batch.windows.append(self._unit(image))
            batch.boxes.append(g.box_xyxy(window.box_in_window(box)))
            batch.targets.append(target)
        return batch

    def state(self) -> dict[str, Any]:
        return self.rng.bit_generator.state

    def restore(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = dict(state)


# =========================================================================== loss / step
def segmentation_loss(logits, iou_pred, target, iou_weight: float = 1.0):
    """``logits``/``iou_pred``: ``[B, K, h, w]``/``[B, K]``; ``target``: ``[B, h, w]`` in [0, 1].

    Dice + BCE per output, minimum over outputs, plus ``iou_weight`` x MSE(predicted IoU, realised IoU)."""
    import torch
    import torch.nn.functional as F

    logits = logits.float()
    t = target[:, None].float().expand_as(logits)
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean(dim=(2, 3))
    p = torch.sigmoid(logits)
    inter = (p * t).sum(dim=(2, 3))
    soft_dice = 1.0 - (2.0 * inter + 1.0) / (p.sum(dim=(2, 3)) + t.sum(dim=(2, 3)) + 1.0)
    per_output = bce + soft_dice
    seg = per_output.min(dim=1).values.mean()
    with torch.no_grad():
        hard, ref = (logits > 0).float(), (t >= 0.5).float()
        union = ((hard + ref) > 0).float().sum(dim=(2, 3))
        realised = torch.where(union > 0, (hard * ref).sum(dim=(2, 3)) / union.clamp(min=1.0), torch.ones_like(union))
    iou = F.mse_loss(iou_pred.float(), realised)
    return seg + iou_weight * iou, {"seg": float(seg.detach()), "iou": float(iou.detach())}


def forward_batch(model, batch: Batch, frame: int, device):
    """Model logits ``[B, 3, h, w]``, predicted IoU ``[B, 3]`` and the target downsampled to ``h x w``."""
    import torch
    import torch.nn.functional as F

    from mribreast.prepare.segmentation.mri_core import preprocess_windows

    images = preprocess_windows(batch.windows, frame, device)
    prompt = torch.tensor([[c * frame / w.shape[0] for c in box] for box, w in zip(batch.boxes, batch.windows)],
                          dtype=torch.float32, device=device)
    embeddings = model.image_encoder(images)
    sparse, dense = model.prompt_encoder(points=None, boxes=prompt, masks=None)
    logits, iou = model.mask_decoder(image_embeddings=embeddings, image_pe=model.prompt_encoder.get_dense_pe(),
                                     sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                     multimask_output=True)
    target = torch.stack([F.interpolate(torch.as_tensor(t, dtype=torch.float32, device=device)[None, None],
                                        size=tuple(logits.shape[-2:]), mode="area")[0, 0] for t in batch.targets])
    return logits, iou, target


def lr_factor(step: int, settings: TrainSettings) -> float:
    """Linear warm-up, then cosine decay to 10 % of ``lr``."""
    if step < settings.warmup_steps:
        return (step + 1) / settings.warmup_steps
    span = max(1, settings.steps - settings.warmup_steps)
    progress = min(1.0, (step - settings.warmup_steps) / span)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


# =========================================================================== fold training
def architecture_from_model(model) -> dict[str, Any]:
    encoder = model.image_encoder
    embed = int(encoder.patch_embed.proj.weight.shape[0])
    heads = int(encoder.blocks[0].attn.num_heads)
    global_idx = [i for i, b in enumerate(encoder.blocks) if int(b.window_size) == 0]
    return {"encoder_embed_dim": embed, "encoder_depth": len(encoder.blocks), "encoder_num_heads": heads,
            "encoder_global_attn_indexes": global_idx, "image_size": int(encoder.img_size)}


def known_overlap(train_collections: Sequence[str]) -> str:
    return (f"segmenter fine-tuned ({TRAIN_VERSION}) on expert lesion masks of "
            f"{', '.join(sorted(train_collections))} (MAMA-MIA; images and masks only, no target labels); "
            f"{MRI_CORE_OVERLAP}")


def fold_fingerprint(settings: TrainSettings, fold: str, train_items: pd.DataFrame, base_info: Mapping[str, Any],
                     architecture: Mapping[str, Any]) -> str:
    base = {k: v for k, v in base_info.items() if k.endswith("sha256") or k in ("weights", "encoder_adapter_depths")}
    payload = {"version": TRAIN_VERSION, "settings": asdict(settings), "fold": fold,
               "items": pooled.items_fingerprint(train_items), "base": base, "architecture": dict(architecture)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _atomic_torch_save(obj: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_fold(train_items: pd.DataFrame, cache_dir: str | os.PathLike, out_dir: str | os.PathLike, model,
               base_info: Mapping[str, Any], settings: TrainSettings = TrainSettings(), *, fold: str,
               test_collections: Sequence[str] = (), device: str = "cpu", log: Callable[[str], None] = print
               ) -> dict[str, Any]:
    """Fine-tune ``model`` (built with adapters in ``settings.adapter_blocks``) on ``train_items``; resumable."""
    import torch

    from mribreast.artifacts.core import (code_version, environment_versions, is_complete, mark_complete, read_json,
                                          write_json_atomic, write_text_atomic)

    out = Path(out_dir)
    dev = torch.device(device)
    architecture = architecture_from_model(model)
    fingerprint = fold_fingerprint(settings, fold, train_items, base_info, architecture)
    manifest_path = out / "train_manifest.json"
    if is_complete(out) and manifest_path.is_file() and read_json(manifest_path).get("settings_fingerprint") == fingerprint:
        log(f"[reuse] {fold}: complete with the same settings")
        return read_json(manifest_path)
    (out / "COMPLETE").unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    trainable = configure_trainable(model, settings.adapter_blocks)
    model.to(dev).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings.lr, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, settings))
    sampler = SliceSampler(train_items, cache_dir, settings, seed=settings.seed)
    torch.manual_seed(settings.seed)
    losses: list[dict[str, Any]] = []
    start = 0
    resume = out / RESUME_NAME
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=False)   # our own file (RNG states)
        if state.get("settings_fingerprint") == fingerprint:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            sampler.restore(state["sampler"])
            torch.set_rng_state(state["torch_rng"])
            start, losses = int(state["step"]), list(state["losses"])
            log(f"[resume] {fold}: from step {start}")
        else:
            resume.unlink()
    use_amp = settings.amp and dev.type == "cuda"
    frame = int(architecture["image_size"])
    started = time.time()
    for step in range(start, settings.steps):
        batch = sampler.sample(settings.batch_size)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, iou, target = forward_batch(model, batch, frame, dev)
        loss, parts = segmentation_loss(logits, iou, target, settings.iou_loss_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append({"step": step + 1, "loss": float(loss.detach()), **parts, "lr": scheduler.get_last_lr()[0]})
        if (step + 1) % settings.checkpoint_every == 0 and step + 1 < settings.steps:
            _atomic_torch_save({"settings_fingerprint": fingerprint, "step": step + 1, "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                "sampler": sampler.state(), "torch_rng": torch.get_rng_state(), "losses": losses},
                               resume)
            log(f"[{fold}] step {step + 1}/{settings.steps} loss {np.mean([r['loss'] for r in losses[-50:]]):.4f}")
    model.eval()
    collections = sorted(train_items["collection"].unique())
    patients = sorted(train_items["patient_id"].astype(str))
    meta = {"version": TRAIN_VERSION, "fold": fold, "train_collections": collections,
            "test_collections": list(test_collections), "n_items": int(len(train_items)),
            "n_patients": len(set(patients)),
            "patients_sha256": hashlib.sha256("\n".join(patients).encode()).hexdigest(),
            "known_overlap": known_overlap(collections), "settings": asdict(settings),
            "settings_fingerprint": fingerprint, "base_weights": settings.base_weights,
            "base": {k: v for k, v in base_info.items() if k not in ("sources",)}, "architecture": architecture,
            "trainable_parameters": int(sum(p.numel() for p in params)), "trainable_tensors": len(trainable)}
    checkpoint = out / CHECKPOINT_NAME
    _atomic_torch_save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "mribreast_segmenter": json.loads(json.dumps(meta, default=str))}, checkpoint)
    write_text_atomic(out / "train_patients.csv", train_items.loc[:, ["collection", "patient_id", "study_id"]]
                      .to_csv(index=False, lineterminator="\n"))
    write_text_atomic(out / "loss.csv", pd.DataFrame(losses).to_csv(index=False, lineterminator="\n"))
    from mribreast.prepare.segmentation.mri_core import sha256_file

    manifest = {**meta, "schema_version": 1, "checkpoint": CHECKPOINT_NAME, "checkpoint_sha256": sha256_file(checkpoint),
                "seconds": round(time.time() - started, 1), "device": str(dev), "amp": use_amp,
                "code_version": code_version(), "environment": environment_versions(),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json_atomic(manifest_path, manifest)
    resume.unlink(missing_ok=True)
    mark_complete(out, {"settings_fingerprint": fingerprint, "fold": fold})
    log(f"[done] {fold}: {checkpoint}")
    return manifest


# =========================================================================== command: pooled-seg-train
def resolve_folds(spec: str, folds: Mapping[str, Any]) -> list[str]:
    """``all``, a fold name (``loco-DUKE``, ``final``) or its 0-based index (Slurm array task id)."""
    names = list(folds)
    if spec == "all":
        return names
    if spec.isdigit():
        index = int(spec)
        if index >= len(names):
            raise ValueError(f"fold index {index} out of range: {names}")
        return [names[index]]
    if spec not in folds:
        raise ValueError(f"unknown fold {spec!r}; choose from {names} or an index")
    return [spec]


def parse_groups(values: Sequence[str]) -> dict[str, list[str]] | None:
    if not values:
        return None
    groups = {}
    for value in values:
        name, sep, members = value.partition("=")
        if not sep or not members:
            raise ValueError(f"--group expects NAME=COLL1,COLL2, got {value!r}")
        groups[name] = [m.strip().upper() for m in members.split(",") if m.strip()]
    return groups


def build_base_model(args: argparse.Namespace, settings: TrainSettings):
    """MRI-CORE (or SAM) ViT-B with adapters in ``settings.adapter_blocks`` (seeded init). Tests replace this."""
    import torch

    from mribreast.prepare.segmentation.mri_core import build_model

    repo = Path(args.mri_foundation_repo)
    weights = repo / "pretrained_weights"
    torch.manual_seed(settings.seed)
    return build_model(repo, settings.base_weights,
                       sam_checkpoint=args.sam_checkpoint or weights / "sam_vit_b_01ec64.pth",
                       mri_core_checkpoint=args.mri_core_checkpoint or weights / "mri_foundation.pth",
                       encoder_adapter_depths=settings.adapter_blocks)


def _device(spec: str) -> str:
    if spec != "auto":
        return spec
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _cmd_train(args: argparse.Namespace) -> int:
    from mribreast.artifacts.core import mark_complete, write_json_atomic

    settings = TrainSettings(steps=args.steps, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                             warmup_steps=args.warmup_steps, seed=args.seed, jitter=args.jitter,
                             margin=tuple(args.margin), context=tuple(args.context), base_weights=args.weights,
                             checkpoint_every=args.checkpoint_every, amp=not args.no_amp)
    items = pooled.read_items(args.items_dir)
    collections = [c for c in args.collections if c in set(items["collection"])]
    missing = sorted(set(args.collections) - set(collections))
    folds = pooled.loco_folds(args.collections, parse_groups(args.group))
    device = _device(args.device)
    code = 0
    for name in resolve_folds(str(args.fold), folds):
        fold = folds[name]
        out = Path(args.out_dir) / name
        train, test = pooled.split_items(items, fold)
        if name != "final" and (test.empty or train.empty):
            print(f"[skip] {name}: no held-out or no training items (collections without items: {missing})")
            out.mkdir(parents=True, exist_ok=True)
            write_json_atomic(out / "train_manifest.json", {"fold": name, "skipped": "no items", "missing": missing})
            mark_complete(out, {"fold": name, "skipped": True})
            continue
        model, info = build_base_model(args, settings)
        train_fold(train, Path(args.items_dir) / "cache", out, model, info, settings, fold=name,
                   test_collections=fold["test"], device=device)
    return code


def add_parser(sub) -> None:
    """Subcommand ``pooled-seg-train`` (registered in ``mribreast.prepare.cli``)."""
    d = TrainSettings()
    p = sub.add_parser("pooled-seg-train", help="S1: fine-tune MRI-CORE/SAM (adapters) on expert masks, LOCO + final",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items_dir", required=True, help="pooled-seg-items output (items.csv, cache/, COMPLETE)")
    p.add_argument("--out_dir", required=True, help="writes <out_dir>/<fold>/")
    p.add_argument("--fold", default="all", help="all | loco-<collection> | final | 0-based index (array task id)")
    p.add_argument("--collections", nargs="+", type=str.upper, default=list(pooled.SEG_COLLECTIONS))
    p.add_argument("--group", action="append", default=[], metavar="NAME=C1,C2",
                   help="hold out several collections together (default: one fold per collection)")
    p.add_argument("--mri_foundation_repo", required=True, help="read-only mri_foundation checkout")
    p.add_argument("--weights", choices=("mri_core", "sam"), default=d.base_weights, help="initial encoder weights")
    p.add_argument("--sam_checkpoint", default=None)
    p.add_argument("--mri_core_checkpoint", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--batch_size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight_decay", type=float, default=d.weight_decay)
    p.add_argument("--warmup_steps", type=int, default=d.warmup_steps)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--jitter", type=float, default=d.jitter, help="box edge jitter (fraction of the extent)")
    p.add_argument("--margin", type=float, nargs=2, default=list(d.margin), help="random box margin range")
    p.add_argument("--context", type=float, nargs=2, default=list(d.context), help="window side / box side range")
    p.add_argument("--checkpoint_every", type=int, default=d.checkpoint_every)
    p.add_argument("--no_amp", action="store_true", help="no bf16 autocast on CUDA")
    p.set_defaults(func=_cmd_train)


__all__ = ["ADAPTER_BLOCKS", "CHECKPOINT_NAME", "SliceSampler", "TrainSettings", "configure_trainable",
           "extract_from_crop", "forward_batch", "is_trainable", "known_overlap", "loco_folds", "lr_factor",
           "resolve_folds", "segmentation_loss", "train_fold", "add_parser"]
loco_folds = pooled.loco_folds
