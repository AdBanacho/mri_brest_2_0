"""Pooled image branches: multi-task networks and frozen-feature models (``contracts.BranchTrainer``).

:class:`MultiTaskImageBranch` trains one network with a head per target (``target`` first, then
``multitask_targets``). Label masking: the loss of a head uses only the rows labelled for it,

    ``L_t = sum_i w_t[y_i] CE_i / n_labelled_t``        ``L = mean over heads with labelled rows (+ seg_loss_weight * Dice)``

with balanced class weights per head from the fit rows. The labels of the extra heads arrive only through
``FoldData.auxiliary``, which the protocol restricts to fit patients (``protocol/auxiliary.py``); selection rows carry
the main label alone, and the checkpoint is chosen by the study-level AUC of the main head. ``predict_proba`` returns
the main head.

:class:`FeatureLogisticBranch` (``image_arch=feature_lr``) puts the penalised logistic regression of the tabular
package into the image slot, so frozen image features can be late-fused with the tabular branch.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset
from torchmetrics.functional.classification import multiclass_auroc

from mribreast import MANIFEST_SCHEMA_VERSION
from mribreast.artifacts import file_fingerprint
from mribreast.artifacts.core import read_json, write_json_atomic
from mribreast.config import schema
from mribreast.contracts import AUX_ONLY, COLLECTION, LABEL, PATIENT_ID, STUDY_ID, FoldData, MaskProvider, target_column
from mribreast.data import targets as target_registry
from mribreast.data.pooled import feature_columns
from mribreast.imaging.datasets import aggregate_study_probs
from mribreast.imaging.masks.policies import summarize_mask_audit
from mribreast.imaging.pooled_input import (BOX_SOURCE, CHANNELS, N_CHANNELS, PooledStudyInput, StudyInput,
                                            augment_light, group_values, pooled_settings_from_cfg)
from mribreast.models.classifier import compute_balanced_class_weights, trainer_options
from mribreast.models.multitask_networks import MultiTaskCNN, MultiTaskMLP, SliceAttentionNet, load_medicalnet
from mribreast.models.samplers import BalancedGroupBatchSampler, EpochBatchSampler
from mribreast.tabular.models import parse_hidden_layers

BRANCH_FILE = "image_branch.json"
CHECKPOINT = "best.ckpt"
SCALER_FILE = "feature_scaler.csv"
MISSING = -1            # label of a head a row is not labelled for


# ------------------------------------------------------------------------------------------------- losses
def masked_head_losses(logits: Mapping[str, torch.Tensor], labels: torch.Tensor, heads: Sequence[str],
                       weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Weighted cross-entropy per head, averaged over its labelled rows; heads without a labelled row are absent.

    ``labels`` is ``[B, len(heads)]`` with :data:`MISSING` where a row has no label for the head."""
    out = {}
    for j, name in enumerate(heads):
        y = labels[:, j]
        known = y != MISSING
        if bool(known.any()):
            loss = F.cross_entropy(logits[name][known].float(), y[known], reduction="none")
            out[name] = (loss * weights[name][y[known]]).sum() / known.sum()
    return out


def soft_dice_loss(logits: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor, eps: float = 1.0) -> torch.Tensor | None:
    """1 - soft Dice averaged over the rows with an expert mask (``valid``); ``None`` without one."""
    if not bool(valid.any()):
        return None
    p = torch.sigmoid(logits[valid].float()).flatten(1)
    m = mask[valid].float().flatten(1)
    return (1 - (2 * (p * m).sum(1) + eps) / (p.sum(1) + m.sum(1) + eps)).mean()


# ------------------------------------------------------------------------------------------------- checkpoint selection
class TieBreakCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` of the best ``monitor`` whose ties go to the lower ``tie_metric`` instead of the earliest
    epoch (``checkpoint_tie_break=val_loss``). An untrained first epoch cannot win on an equal AUC then."""

    def __init__(self, *args: Any, tie_metric: str = "val_loss", **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.tie_metric, self.best_tie, self.best_epoch = tie_metric, float("inf"), None

    def _save_monitor_checkpoint(self, trainer: pl.Trainer, monitor_candidates: dict[str, torch.Tensor]) -> None:
        current, loss = monitor_candidates.get(self.monitor), monitor_candidates.get(self.tie_metric)
        value = float("inf") if loss is None or not torch.isfinite(loss) else float(loss)
        tied = (current is not None and self.best_model_score is not None
                and bool(torch.isfinite(current)) and float(current) == float(self.best_model_score))
        if (tied and value < self.best_tie) or (not tied and self.check_monitor_top_k(trainer, current)):
            self._update_best_and_save(current, trainer, monitor_candidates)
            self.best_tie, self.best_epoch = value, int(monitor_candidates["epoch"])


# ------------------------------------------------------------------------------------------------- lightning module
class MultiTaskModule(pl.LightningModule):
    def __init__(self, network: torch.nn.Module, heads: Mapping[str, int], class_weights: Mapping[str, torch.Tensor],
                 *, lr: float, optimizer: str, weight_decay: float, scheduler: str, seg_weight: float = 0.0,
                 aggregation: str = "mean_prob", positive_class: int = 1, frozen: Sequence[str] = (),
                 selection_loss: bool = False):
        super().__init__()
        self.network = network
        self.heads = list(heads)
        self.num_classes = {k: int(v) for k, v in heads.items()}
        self.lr, self.optimizer_name, self.weight_decay = float(lr), optimizer, float(weight_decay)
        self.scheduler_name, self.seg_weight = scheduler, float(seg_weight)
        self.aggregation, self.positive_class = aggregation, int(positive_class)
        self.frozen = {f"network.{k}" for k in frozen}
        self.selection_loss = bool(selection_loss)
        for name in self.heads:
            self.register_buffer(f"weight_{name}", torch.as_tensor(class_weights[name], dtype=torch.float32),
                                 persistent=False)
        self.history: dict[int, dict[str, float]] = {}
        self._sums: dict[str, list[float]] = {}
        self._val: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if k not in self.frozen}

    def _weights(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, f"weight_{name}") for name in self.heads}

    def training_step(self, batch: Mapping[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        out = self.network(batch["x"], segment=self.seg_weight > 0)
        losses = masked_head_losses(out["logits"], batch["y"], self.heads, self._weights())
        # rows are never unlabelled for every head, but the mean must stay defined and differentiable
        total = (torch.stack(list(losses.values())).mean() if losses
                 else sum(v.sum() for v in out["logits"].values()) * 0.0)
        if self.seg_weight > 0:
            dice = soft_dice_loss(out["segmentation"], batch["mask"], batch["mask_valid"])
            if dice is not None:
                losses["segmentation"] = dice
                total = total + self.seg_weight * dice
        for name, value in {"loss": total, **losses}.items():
            self._sums.setdefault(f"train_{name}", []).append(float(value.detach()))
        self.log("train_loss", total, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(batch["y"]))
        return total

    def validation_step(self, batch: Mapping[str, torch.Tensor], batch_idx: int) -> None:
        logits = self.network(batch["x"], segment=False)["logits"][self.heads[0]]
        self._val.append((torch.softmax(logits.double(), dim=1).cpu().numpy(), batch["y"][:, 0].cpu().numpy(),
                          batch["study"].cpu().numpy()))

    def on_validation_epoch_end(self) -> None:
        if not self._val:
            return
        probs, labels, studies = (np.concatenate(v) for v in zip(*self._val))
        self._val.clear()
        unique, first, inverse = np.unique(studies, return_index=True, return_inverse=True)
        k = self.num_classes[self.heads[0]]
        study = aggregate_study_probs(probs, inverse, len(unique), self.aggregation, self.positive_class)
        auc = float(multiclass_auroc(torch.as_tensor(study), torch.as_tensor(labels[first]), num_classes=k,
                                     average="macro"))
        self.log("val_auc_roc", auc, prog_bar=True, on_step=False, on_epoch=True)
        values = {"val_auc_roc": auc}
        if self.selection_loss:   # class-weighted cross-entropy of the study probabilities, weights of the fit rows
            y = labels[first].astype(int)
            weight = self._weights()[self.heads[0]].cpu().numpy()[y]
            nll = -np.log(np.clip(study[np.arange(len(y)), y], 1e-12, None))
            values["val_loss"] = float((weight * nll).mean())
            self.log("val_loss", values["val_loss"], on_step=False, on_epoch=True)
        if not self.trainer.sanity_checking:
            self.history.setdefault(int(self.current_epoch), {"epoch": int(self.current_epoch)}).update(values)

    def on_train_epoch_end(self) -> None:
        row = self.history.setdefault(int(self.current_epoch), {"epoch": int(self.current_epoch)})
        row.update({name: float(np.mean(v)) for name, v in self._sums.items()})
        self._sums.clear()

    def configure_optimizers(self) -> Any:
        parameters = [p for p in self.parameters() if p.requires_grad]
        cls = torch.optim.Adam if self.optimizer_name == "adam" else torch.optim.AdamW
        optimizer = cls(parameters, lr=self.lr, weight_decay=self.weight_decay)
        if self.scheduler_name == "none":
            return optimizer
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(self.trainer.max_epochs or 1)))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": cosine, "interval": "epoch"}}


# ------------------------------------------------------------------------------------------------- datasets
class CropDataset(Dataset):
    """Items of the pooled crop: whole studies, or (2D CNN) single slices of a study."""

    def __init__(self, source: PooledStudyInput, items: Sequence[StudyInput], studies: Sequence[int],
                 labels: np.ndarray, *, per_slice: int = 0, augment: bool = False, seed: int = 0):
        self.source, self.items, self.studies = source, list(items), list(studies)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.per_slice = int(per_slice)
        self.augment, self.seed = bool(augment), int(seed)

    def __len__(self) -> int:
        return len(self.items) * max(1, self.per_slice)

    def __getitem__(self, index: Any) -> dict[str, Any]:
        index, epoch, draw = index if isinstance(index, tuple) else (index, 0, 0)
        position, which = divmod(int(index), max(1, self.per_slice))
        item = self.items[position]
        data = self.source.load(item)
        two_d = self.source.settings.image_dim == "2d"
        if self.per_slice:
            data = data[..., which]
        if self.augment:
            # a balanced batch sampler repeats items of small groups within an epoch: later draws get their own seed
            repeat = [int(draw)] if draw else []
            rng = np.random.default_rng([self.seed & 0xFFFFFFFF, int(epoch), int(index), *repeat])
            data = augment_light(data, rng, (1, 2) if two_d else (1, 2, 3))
        data = np.ascontiguousarray(data)
        return {"x": torch.from_numpy(data[:N_CHANNELS]), "y": torch.from_numpy(self.labels[position]),
                "study": self.studies[position], "mask": torch.from_numpy(data[N_CHANNELS:]),
                # only expert contours supervise the decoder: predicted masks would teach it the segmenter
                "mask_valid": item.mask_source in ("manual", "synthetic")}


class FeatureDataset(Dataset):
    def __init__(self, features: np.ndarray, studies: Sequence[int], labels: np.ndarray):
        self.features = np.asarray(features, dtype=np.float32)
        self.studies, self.labels = list(studies), np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: Any) -> dict[str, Any]:
        index = index[0] if isinstance(index, tuple) else index
        return {"x": torch.from_numpy(self.features[index]), "y": torch.from_numpy(self.labels[index]),
                "study": self.studies[index]}


class FeatureScaler:
    """Fold-local median imputation and standardisation of frozen features; columns without a value or without
    variance on the fit rows are dropped."""

    def __init__(self, table: pd.DataFrame):
        self.table = table        # feature, median, mean, std

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: Sequence[str]) -> "FeatureScaler":
        values = frame[list(columns)].astype(float)
        median = values.median()
        filled = values.fillna(median)
        table = pd.DataFrame({"feature": list(columns), "median": median.to_numpy(), "mean": filled.mean().to_numpy(),
                              "std": filled.std(ddof=0).to_numpy()})
        keep = table["median"].notna() & (table["std"] > 1e-12)
        if not keep.any():
            raise ValueError("no frozen feature varies on the fit rows")
        return cls(table[keep].reset_index(drop=True))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        t = self.table.set_index("feature")
        missing = [c for c in t.index if c not in frame.columns]
        if missing:
            raise ValueError(f"frame lacks frozen features the model was fitted on: {missing[:3]}")
        x = frame[list(t.index)].astype(float).fillna(t["median"])
        return ((x - t["mean"]) / t["std"]).to_numpy(dtype=np.float32)

    def save(self, path: Path) -> None:
        self.table.to_csv(path, index=False, float_format="%.17g")

    @classmethod
    def load(cls, path: Path) -> "FeatureScaler":
        return cls(pd.read_csv(path, float_precision="round_trip"))


# ------------------------------------------------------------------------------------------------- labels
def training_rows(data: FoldData, heads: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows and label matrix ``[n, len(heads)]`` (:data:`MISSING` = not labelled) of one fold's fit.

    Fit rows carry the main label; extra labels come from ``data.auxiliary``. Its rows must be fit studies or rows
    marked ``aux_only`` whose patient is in neither ``fit`` nor ``selection``: a second line of defence behind
    ``protocol.auxiliary``, whatever the caller passes."""
    fit = data.fit.reset_index(drop=True)
    main = fit[LABEL].to_numpy(dtype=np.int64)
    extra = list(heads[1:])
    if not extra:
        return fit, main[:, None]
    aux = data.auxiliary
    if aux is None:
        raise ValueError("a multi-task fit needs FoldData.auxiliary (labels of the extra heads for the fit patients)")
    only = aux[AUX_ONLY].to_numpy(dtype=bool)
    inside, outside = aux[~only], aux[only].reset_index(drop=True)
    stray = sorted(set(inside[STUDY_ID]) - set(fit[STUDY_ID]))
    selection = set(data.selection[PATIENT_ID].astype(str))
    crossing = sorted(set(outside[PATIENT_ID].astype(str)) & set(fit[PATIENT_ID].astype(str)))
    held = sorted(selection & set(aux[PATIENT_ID].astype(str)))
    if stray or crossing or held:
        raise ValueError(f"auxiliary labels of non-fit patients: studies {stray[:3]}, patients {(crossing + held)[:3]}")
    columns = [target_column(t) for t in extra]
    by_study = inside.set_index(STUDY_ID)[columns].reindex(fit[STUDY_ID])
    rows = fit if outside.empty else pd.concat([fit, outside.drop(columns=[AUX_ONLY, *columns])], ignore_index=True)
    values = np.concatenate([by_study.to_numpy(dtype=float), outside[columns].to_numpy(dtype=float)])
    labels = np.where(np.isnan(values), MISSING, np.nan_to_num(values)).astype(np.int64)
    main = np.concatenate([main, np.full(len(outside), MISSING, dtype=np.int64)])
    out = np.concatenate([main[:, None], labels], axis=1)
    keep = (out != MISSING).any(axis=1)
    return rows[keep].reset_index(drop=True), out[keep]


def _single_head_labels(frame: pd.DataFrame, n_heads: int) -> np.ndarray:
    labels = np.full((len(frame), n_heads), MISSING, dtype=np.int64)
    if LABEL in frame.columns:
        labels[:, 0] = frame[LABEL].to_numpy(dtype=np.int64)
    return labels


# ------------------------------------------------------------------------------------------------- predictor
class MultiTaskPredictor:
    """``FittedPredictor`` of the main head (``predict_all_heads`` for every head)."""

    branch = "image"

    def __init__(self, owner: "MultiTaskImageBranch", network: torch.nn.Module, *, directory: Path, fold: int,
                 scaler: FeatureScaler | None):
        self.owner, self.network, self.directory = owner, network.eval(), Path(directory)
        self.fold, self.scaler = int(fold), scaler
        self.checkpoint_path = self.directory / CHECKPOINT
        self.last_audit = pd.DataFrame()

    def predict_all_heads(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        frame = frame.reset_index(drop=True)
        dataset, audit = self.owner._dataset(frame, _single_head_labels(frame, len(self.owner.heads)), self.fold,
                                             self.scaler)
        self.last_audit = audit
        out = {t: np.full((len(frame), k), np.nan) for t, k in self.owner.heads.items()}
        if not len(dataset):
            return out
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network.to(device)
        chunks: dict[str, list[np.ndarray]] = {t: [] for t in out}
        studies = []
        with torch.no_grad():
            for batch in self.owner._loader(dataset):
                logits = self.network(batch["x"].to(device), segment=False)["logits"]
                studies.append(batch["study"].numpy())
                for t in out:     # float64 softmax, as in the single-task branch
                    chunks[t].append(torch.softmax(logits[t].double(), dim=1).cpu().numpy())
        index = np.concatenate(studies)
        return {t: aggregate_study_probs(np.concatenate(chunks[t]), index, len(frame), self.owner.aggregation,
                                         self.owner.positive_class if j == 0 else 1)[:, :k]
                for j, (t, k) in enumerate(self.owner.heads.items())}

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_all_heads(frame)[self.owner.main]

    def for_head(self, head: str) -> "HeadPredictor":
        """The same network as a predictor of one of its extra heads."""
        if head not in self.owner.heads:
            raise ValueError(f"no head {head!r}; this network has {list(self.owner.heads)}")
        return HeadPredictor(self, head)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        if directory.resolve() == self.directory.resolve():
            return
        directory.mkdir(parents=True, exist_ok=True)
        for name in (CHECKPOINT, BRANCH_FILE, SCALER_FILE, "history.csv", "input_audit_fit.csv"):
            if (self.directory / name).exists():
                shutil.copyfile(self.directory / name, directory / name)


class HeadPredictor:
    """``FittedPredictor`` view of an extra head (``eval_head``); the checkpoint stays the one of the main target."""

    branch = "image"

    def __init__(self, inner: MultiTaskPredictor, head: str):
        self.inner, self.head, self.checkpoint_path = inner, head, inner.checkpoint_path

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.inner.predict_all_heads(frame)[self.head]

    def save(self, directory: Path) -> None:
        self.inner.save(directory)


# ------------------------------------------------------------------------------------------------- trainer
class MultiTaskImageBranch:
    """``BranchTrainer`` of the pooled networks: ``image_arch`` cnn (dce4), mricore_adapter, feature_mlp."""

    branch = "image"

    def __init__(self, cfg: Mapping[str, Any], *, num_classes: int, mask_provider: MaskProvider | None = None,
                 logs_dir: Path | None = None, encoder_architecture: Mapping[str, Any] | None = None):
        self.cfg = dict(cfg)
        self.arch = str(cfg["image_arch"])
        self.main = str(cfg["target"])
        self.heads: dict[str, int] = {self.main: int(num_classes)}
        for t in sorted(cfg["multitask_targets"]):
            self.heads[t] = target_registry.get_target(t).num_classes
        self.positive_class = int(cfg["positive_class"])
        self.aggregation = str(cfg["aggregation"])
        self.logs_dir = Path(logs_dir) if logs_dir else None
        self.encoder_architecture = dict(encoder_architecture or {})      # tests: a small encoder
        self.settings = None if self.arch == "feature_mlp" else pooled_settings_from_cfg(cfg)
        self.source = None if self.settings is None else PooledStudyInput(self.settings, mask_provider)
        self.per_slice = (int(cfg["slices_per_study"]) if self.arch == "cnn" and cfg["image_dim"] == "2d" else 0)
        self._weight_files: dict[str, str] | None = None

    # ------------------------------------------------------------------ cohort-level steps
    def _mask_folds(self) -> list[int | None]:
        return sorted(int(f) for f in self.source.mask_folds) or [None]

    def audit(self, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if self.source is None:
            return {}
        frame = frame.reset_index(drop=True)
        audits, summaries = [], []
        for fold in self._mask_folds():
            items = self.source.resolve(frame, fold, raise_errors=False)
            name = "" if fold is None else fold
            audits.append(items.audit.assign(fold=name))
            summaries.append(summarize_mask_audit(items.audit, len(frame), len(items.items), len(frame),
                                                  len(items.items)).assign(fold=name))
        return {"mask_audit": pd.concat(audits, ignore_index=True),
                "mask_audit_summary": pd.concat(summaries, ignore_index=True)}

    def warm_cache(self, frame: pd.DataFrame, *, threads: int | None = None) -> dict[str, int]:
        """Build every missing crop once (``prepare`` stage); studies the mask policy drops are skipped."""
        if self.source is None or not self.settings.prepared_root:
            return {"studies": 0, "failed": 0}
        from concurrent.futures import ThreadPoolExecutor

        frame = frame.reset_index(drop=True)
        items: dict[str, StudyInput] = {}
        for fold in self._mask_folds():
            for item in self.source.resolve(frame, fold).items:
                items[repr(item.payload)] = item
        errors: list[str] = []

        def warm(item: StudyInput) -> None:
            try:
                self.source.load(item)
            except Exception as error:  # noqa: BLE001 - reported together below
                errors.append(f"{item.study_id}: {error}")

        workers = max(1, int(threads if threads is not None else self.cfg.get("num_workers", 0) or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(warm, items.values()))
        print(f"prepare: pooled crops ready for {len(items) - len(errors)} of {len(items)} studies")
        if errors:
            raise RuntimeError(f"pooled crop cache failed for {len(errors)} studies, e.g. {errors[:3]}")
        return {"studies": len(items), "failed": 0}

    # ------------------------------------------------------------------ data
    def _feature_names(self, frame: pd.DataFrame) -> list[str]:
        return feature_columns(frame, tuple(self.cfg["image_feature_groups"]))

    def _dataset(self, frame: pd.DataFrame, labels: np.ndarray, fold: int, scaler: FeatureScaler | None, *,
                 training: bool = False, seed: int = 0) -> tuple[Any, pd.DataFrame]:
        if self.source is None:
            assert scaler is not None
            usable = frame[self._feature_names(frame)].notna().any(axis=1).to_numpy()
            audit = pd.DataFrame({PATIENT_ID: frame[PATIENT_ID], STUDY_ID: frame[STUDY_ID],
                                  "status": np.where(usable, "ok", "no_features")})
            rows = np.flatnonzero(usable)
            return FeatureDataset(scaler.transform(frame.iloc[rows]), rows.tolist(), labels[rows]), audit
        items = self.source.resolve(frame, fold)
        dataset = CropDataset(self.source, items.items, items.study_index,
                              labels[np.asarray(items.study_index, dtype=int)], per_slice=self.per_slice,
                              augment=training and self.cfg["augmentation"] == "light", seed=seed)
        return dataset, items.audit

    def _loader(self, dataset: Dataset, sampler: EpochBatchSampler | None = None) -> DataLoader:
        options: dict[str, Any] = dict(num_workers=int(self.cfg.get("num_workers", 0) or 0),
                                       pin_memory=torch.cuda.is_available())
        if sampler is not None:
            return DataLoader(dataset, batch_sampler=sampler, **options)
        return DataLoader(dataset, batch_size=int(self.cfg["batch_size"]), shuffle=False, **options)

    def _sampler(self, rows: pd.DataFrame, dataset: Any, seed: int) -> EpochBatchSampler:
        mode, size = str(self.cfg["batch_sampling"]), int(self.cfg["batch_size"])
        if not mode.startswith("balanced_"):
            return EpochBatchSampler(len(dataset), size, seed)
        groups = group_values(rows, mode[len("balanced_"):])[np.asarray(dataset.studies, dtype=int)]
        return BalancedGroupBatchSampler(np.repeat(groups, max(1, getattr(dataset, "per_slice", 0))), size, seed)

    # ------------------------------------------------------------------ network
    def _network(self, in_features: int, *, initialise: bool) -> tuple[torch.nn.Module, dict[str, Any]]:
        """``(network, weight provenance)``. Frozen MRI-CORE tensors are read from their files in both cases."""
        cfg = self.cfg
        if self.arch == "feature_mlp":
            return MultiTaskMLP(in_features, self.heads, parse_hidden_layers(cfg["mlp_hidden_layers"])), {}
        if self.arch == "mricore_adapter":
            from mribreast.models.mricore_encoder import NECK_CHANNELS, MriCoreEncoder, resolve_repo

            if len(set(self.settings.size)) != 1:
                raise ValueError("image_arch=mricore_adapter needs a square target_size_2d")
            encoder = MriCoreEncoder(resolve_repo(cfg.get("mri_foundation_repo")), in_channels=N_CHANNELS,
                                     image_size=self.settings.size[0], architecture=self.encoder_architecture)
            info = encoder.load_pretrained(cfg["sam_checkpoint_file"], cfg["mricore_checkpoint_file"])
            if self._weight_files is None:
                self._weight_files = {"sam_checkpoint": file_fingerprint(Path(cfg["sam_checkpoint_file"])),
                                      "mricore_checkpoint": file_fingerprint(Path(cfg["mricore_checkpoint_file"]))}
            return SliceAttentionNet(encoder, NECK_CHANNELS, self.heads), {**info, **self._weight_files}
        network = MultiTaskCNN(str(cfg["mri_model"]), spatial_dims=3 if cfg["image_dim"] == "3d" else 2,
                               in_channels=N_CHANNELS, heads=self.heads, segmentation=float(cfg["seg_loss_weight"]) > 0,
                               extra=cfg.get("mri_extra_json"))
        info = {}
        if initialise and cfg.get("pretrained_weights_file"):
            info = load_medicalnet(network.backbone, str(cfg["pretrained_weights_file"]))
        return network, info

    @staticmethod
    def _frozen(network: torch.nn.Module) -> set[str]:
        encoder = getattr(network, "encoder", None)
        return {f"encoder.{k}" for k in encoder.frozen_keys()} if hasattr(encoder, "frozen_keys") else set()

    def _input_meta(self) -> dict[str, Any]:
        if self.settings is not None:
            boxes = {"duke_lesion_source": BOX_SOURCE, "box_convention": self.settings.box_convention,
                     "requires_box_at_inference": "DUKE rows"} if self.settings.annotation_boxes_file else {}
            return {"channel_set": "dce4", "channels": list(CHANNELS), **self.settings.geometry_params(), **boxes}
        return {"feature_groups": sorted(self.cfg["image_feature_groups"])}

    # ------------------------------------------------------------------ fit
    def fit(self, data: FoldData) -> MultiTaskPredictor:
        from pytorch_lightning.loggers import CSVLogger

        cfg, seed = self.cfg, int(data.seed)
        pl.seed_everything(seed, workers=True)
        out = Path(data.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows, labels = training_rows(data, list(self.heads))
        selection = data.selection.reset_index(drop=True)
        scaler = None
        if self.source is None:
            names = self._feature_names(rows)
            scaler = FeatureScaler.fit(rows[rows[names].notna().any(axis=1)], names)
            scaler.save(out / SCALER_FILE)
        train_ds, fit_audit = self._dataset(rows, labels, data.fold, scaler, training=True, seed=seed)
        val_ds, val_audit = self._dataset(selection, _single_head_labels(selection, len(self.heads)), data.fold, scaler)
        if not len(train_ds) or not len(val_ds):
            raise ValueError(f"fold {data.fold}: no usable study for fit ({len(train_ds)}) or selection ({len(val_ds)})")
        pd.concat([fit_audit.assign(split="fit"), val_audit.assign(split="selection")], ignore_index=True).to_csv(
            out / "input_audit_fit.csv", index=False)

        used = labels[np.asarray(train_ds.studies, dtype=int)]
        weights, counts = {}, {}
        for j, (name, k) in enumerate(self.heads.items()):
            y = used[used[:, j] != MISSING, j]
            present = np.unique(y)
            if len(present) < 2 or (j == 0 and len(present) < k):
                raise ValueError(f"fold {data.fold}: head {name} has only classes {present.tolist()} on the fit rows")
            weights[name] = compute_balanced_class_weights(y, k)
            counts[name] = {"labelled_studies": int(len(y)), "classes": np.bincount(y, minlength=k).tolist(),
                            "class_weights": [round(float(w), 6) for w in weights[name]]}
        sampler = self._sampler(rows, train_ds, seed)
        in_features = len(scaler.table) if scaler is not None else N_CHANNELS
        network, weight_info = self._network(in_features, initialise=True)
        if self.arch == "cnn" and cfg.get("pretrained_weights_file") and not weight_info.get("tensors_loaded"):
            raise RuntimeError(f"no pretrained tensor was loaded from {cfg['pretrained_weights_file']}")
        by_loss = str(cfg.get("checkpoint_tie_break", "earliest")) == "val_loss"
        module = MultiTaskModule(network, self.heads, weights, lr=float(cfg["lr"]), optimizer=str(cfg["optimizer"]),
                                 weight_decay=float(cfg["weight_decay"]), scheduler=str(cfg["scheduler"]),
                                 seg_weight=float(cfg["seg_loss_weight"]), aggregation=self.aggregation,
                                 positive_class=self.positive_class, frozen=sorted(self._frozen(network)),
                                 selection_loss=by_loss)
        checkpoint = (TieBreakCheckpoint if by_loss else ModelCheckpoint)(
            dirpath=str(out), filename="best", monitor="val_auc_roc", mode="max", save_top_k=1, save_weights_only=True,
            auto_insert_metric_name=False, enable_version_counter=False)
        callbacks: list[Any] = [checkpoint]
        if cfg["early_stopping"]:
            callbacks.append(EarlyStopping(monitor="val_auc_roc", mode="max", patience=int(cfg["early_stopping_patience"]),
                                           min_delta=float(cfg["early_stopping_min_delta"])))
        logs = self.logs_dir or (out / "logs")
        run = next((part for part in out.parts if part.startswith("tr-")), "image")     # logs_root is shared by runs
        logger = CSVLogger(save_dir=str(logs), name=run, version=f"fold_{data.fold}_seed_{seed}")
        trainer = pl.Trainer(**trainer_options(cfg, logger=logger, callbacks=callbacks, default_root_dir=str(logs)))
        trainer.fit(module, train_dataloaders=self._loader(train_ds, sampler), val_dataloaders=self._loader(val_ds))
        if not (out / CHECKPOINT).is_file():
            raise RuntimeError(f"fold {data.fold}, seed {seed}: no checkpoint (val_auc_roc never finite?)")
        history = pd.DataFrame([module.history[k] for k in sorted(module.history)])
        history.to_csv(out / "history.csv", index=False)
        finite = history.dropna(subset=["val_auc_roc"]) if "val_auc_roc" in history else history.iloc[:0]
        best = checkpoint.best_model_score
        best_epoch = (checkpoint.best_epoch if by_loss else
                      int(finite.loc[finite["val_auc_roc"].idxmax(), "epoch"]) if len(finite) else None)
        write_json_atomic(out / BRANCH_FILE, {
            "schema_version": MANIFEST_SCHEMA_VERSION, "branch": "image", "kind": "multitask", "fold": int(data.fold),
            "seed": seed, "image_arch": self.arch, "main_target": self.main, "heads": self.heads,
            "input": self._input_meta(),
            "network": {"name": str(cfg["mri_model"]) if self.arch == "cnn" else self.arch,
                        "in_features": int(in_features), "segmentation_decoder": float(cfg["seg_loss_weight"]) > 0,
                        "parameters": int(sum(p.numel() for p in network.parameters())),
                        "trainable_parameters": int(sum(p.numel() for p in network.parameters() if p.requires_grad)),
                        "initial_weights": weight_info},
            "label_masking": {"rule": "loss per head averaged over its labelled rows, equal head weights; labels of "
                                      "fit patients only", "heads": counts,
                              "auxiliary_only_studies": int((~rows[STUDY_ID].isin(set(data.fit[STUDY_ID]))).sum())},
            "segmentation_loss": {"weight": float(cfg["seg_loss_weight"]), "masks": "expert only"},
            "sampling": sampler.describe(),
            "training": {"epochs": int(cfg["epoch"]), "epochs_run": int(trainer.current_epoch),
                         "batch_size": int(cfg["batch_size"]), "lr": float(cfg["lr"]), "optimizer": str(cfg["optimizer"]),
                         "weight_decay": float(cfg["weight_decay"]), "scheduler": str(cfg["scheduler"]),
                         "augmentation": str(cfg["augmentation"])},
            "selection": {"monitor": "val_auc_roc (main head only)", "unit": "study",
                          "best_score": float(best) if best is not None else None,
                          **({"tie_break": "lower val_loss (class-weighted cross-entropy of the selection studies)"}
                             if by_loss else {}), "best_epoch": best_epoch},
            "counts": {"fit_studies": int(len(data.fit)), "training_rows": int(len(rows)),
                       "training_items": len(train_ds), "selection_studies": int(len(selection)),
                       "training_rows_per_collection": {str(k): int(v) for k, v in
                                                        rows[COLLECTION].value_counts().sort_index().items()}},
            "mask": {"provider": self.source.provider.describe(), "kind": self.settings.mask_kind} if self.source else None,
            "files": {"best": CHECKPOINT, "history": "history.csv"},
        })
        return self.load(out, data.fold)

    # ------------------------------------------------------------------ load
    def load(self, directory: Path, fold: int) -> MultiTaskPredictor:
        directory = Path(directory)
        meta = read_json(directory / BRANCH_FILE)
        if int(meta.get("schema_version", 0)) != MANIFEST_SCHEMA_VERSION or meta.get("kind") != "multitask":
            raise ValueError(f"{directory / BRANCH_FILE} is not a multi-task branch of this schema version")
        expected = {"image_arch": self.arch, "main_target": self.main, "heads": self.heads, "input": self._input_meta(),
                    "fold": int(fold)}
        wrong = {k: (meta.get(k), v) for k, v in expected.items() if meta.get(k) != v}
        if wrong:
            raise ValueError(f"{directory}: saved branch differs from the configuration: {wrong}")
        scaler = FeatureScaler.load(directory / SCALER_FILE) if self.source is None else None
        network, info = self._network(int(meta["network"]["in_features"]), initialise=False)
        for key in ("sam_checkpoint", "mricore_checkpoint"):
            if key in info and info[key] != meta["network"]["initial_weights"].get(key):
                raise ValueError(f"{directory}: the frozen encoder was trained with another {key} file")
        state = torch.load(directory / CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
        state = {k[len("network."):]: v for k, v in state.items() if k.startswith("network.")}
        frozen = self._frozen(network)
        result = network.load_state_dict(state, strict=False)
        if set(result.missing_keys) != frozen or result.unexpected_keys:
            raise ValueError(f"{directory / CHECKPOINT}: tensors do not match the network (missing "
                             f"{sorted(set(result.missing_keys) ^ frozen)[:3]}, unexpected {result.unexpected_keys[:3]})")
        return MultiTaskPredictor(self, network, directory=directory, fold=fold, scaler=scaler)


# ------------------------------------------------------------------------------------------------- feature_lr
class _FeatureLogisticPredictor:
    branch = "image"

    def __init__(self, inner: Any, columns: Sequence[str]):
        self.inner, self.columns = inner, list(columns)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Studies without any frozen feature get NaN rows (excluded from every branch by the protocol)."""
        out = np.full((len(frame), self.inner.num_classes), np.nan)
        usable = frame[self.columns].notna().any(axis=1).to_numpy()
        if usable.any():
            out[usable] = self.inner.predict_proba(frame.loc[usable].reset_index(drop=True))
        return out

    def save(self, directory: Path) -> None:
        self.inner.save(directory)


class FeatureLogisticBranch:
    """``image_arch=feature_lr``: the tabular package's logistic regression on frozen image features."""

    branch = "image"

    def __init__(self, cfg: Mapping[str, Any], *, num_classes: int, columns: Sequence[str]):
        from mribreast.tabular.branch import TabularBranch

        if not columns:
            raise ValueError(f"no frozen feature column of {cfg['image_feature_groups']} in the cohort")
        self.columns = list(columns)
        inner_cfg = {**cfg, "feature_model": "logreg", "feature_selector": "none",
                     "feature_groups": tuple(cfg["image_feature_groups"])}
        self.inner = TabularBranch(inner_cfg, self.columns, [], num_classes)

    def fit(self, data: FoldData) -> _FeatureLogisticPredictor:
        usable = data.fit[self.columns].notna().any(axis=1)
        inner = self.inner.fit(FoldData(fold=data.fold, fit=data.fit[usable].reset_index(drop=True),
                                        selection=data.selection, seed=data.seed, output_dir=data.output_dir))
        return _FeatureLogisticPredictor(inner, self.columns)

    def load(self, directory: Path, fold: int) -> _FeatureLogisticPredictor:
        return _FeatureLogisticPredictor(self.inner.load(directory, fold), self.columns)


def build_pooled_image_branch(cfg: Mapping[str, Any], *, num_classes: int, mask_provider: MaskProvider | None,
                              frame: pd.DataFrame, logs_dir: Path | None = None) -> Any:
    """Composition helper: the pooled image branch of ``cfg`` (``frame`` = cohort rows, for the feature columns)."""
    if schema.uses_multitask(cfg):
        return MultiTaskImageBranch(cfg, num_classes=num_classes, mask_provider=mask_provider, logs_dir=logs_dir)
    return FeatureLogisticBranch(cfg, num_classes=num_classes,
                                 columns=feature_columns(frame, tuple(cfg["image_feature_groups"])))


__all__ = ["CropDataset", "FeatureLogisticBranch", "FeatureScaler", "MISSING", "MultiTaskImageBranch",
           "MultiTaskModule", "MultiTaskPredictor", "build_pooled_image_branch", "masked_head_losses",
           "soft_dice_loss", "training_rows"]
