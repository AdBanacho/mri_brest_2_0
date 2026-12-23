"""Evaluations of the pooled study, identified by model id (docs/research/pooled-design.md section 4).

:func:`load_book` reads every finished evaluation of ``cohort_profile=pooled`` below a validation root and files each
prediction vector under ``(model, target, scheme, variant)``. The model id follows from the configuration
(:func:`image_model`, :func:`tabular_model`); ``experiment_id`` only decides what the configuration cannot say, namely
which 3D CNN initialisation is the primary one (``R2``) and which the comparator (``R2-pre`` / ``R2-scratch``), and a
name that contradicts the configuration is refused. Nothing is guessed: two different prediction vectors for one key
make the key ambiguous, which the report shows as a pending slot.

Rows are cut by held-out collection when they are read. The held-out group of a row comes from the fold and is checked
against the collection that the canonical patient id belongs to, so no result can mix held-out collections."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.artifacts import is_complete
from mribreast.reporting.paper import _config_matches, _read_json, content_key, is_selector
from mribreast.reporting.summarize import discover_runs

GROUPS = ("ISPY2", "DUKE", "UCSF_SAGITTAL")      # primary held-out collection first
EXTERNAL = "TCGA"
GROUP_NAMES = {"ISPY2": "I-SPY2", "DUKE": "Duke", "UCSF_SAGITTAL": "UCSF (I-SPY1 + NACT)", "TCGA": "TCGA"}
COLLECTIONS = ("ISPY2", "DUKE", "ISPY1", "NACT", "TCGA")
COLLECTION_NAMES = {"ISPY2": "I-SPY2", "DUKE": "Duke", "ISPY1": "I-SPY1", "NACT": "NACT", "TCGA": "TCGA"}
COLLECTION_GROUP = {"ISPY2": "ISPY2", "DUKE": "DUKE", "ISPY1": "UCSF_SAGITTAL", "NACT": "UCSF_SAGITTAL", "TCGA": "TCGA"}
_ID_COLLECTION = (("Breast_MRI_", "DUKE"), ("ISPY2_", "ISPY2"), ("ISPY1_", "ISPY1"), ("NACT_", "NACT"), ("TCGA-", "TCGA"))
PRIMARY_SEED = 42

#: spelling in ``experiment_id`` (one ``_``-separated token, any case) -> image model id
IMAGE_IDS = {m.lower(): m for m in ("R1", "R1-mt", "R2", "R2-pre", "R2-scratch", "R2-seg", "R2-2D", "R3",
                                    "RAD")}
MODEL_NAMES = {
    "T0": "Receptor baseline", "AGE": "Age baseline", "R2": "Image model", "F": "Fused (image + receptors)",
    "R1": "Frozen MRI-CORE features + LR", "R1-mt": "Frozen MRI-CORE features, multi-task MLP",
    "R2-pre": "3D CNN, pretrained initialisation", "R2-scratch": "3D CNN, trained from scratch",
    "R2-seg": "3D CNN + segmentation decoder", "R2-2D": "2D CNN", "R3": "MRI-CORE fine-tuned with adapters",
    "RAD": "Radiomics + LR", "RAD+T0": "Radiomics + receptors",
    "AGE+R2": "Fused (image + age)", "T0+arm": "Receptors + treatment arm",
}


def collection_of(patient_id: str) -> str:
    for prefix, name in _ID_COLLECTION:
        if str(patient_id).startswith(prefix):
            return name
    raise ValueError(f"patient id {patient_id!r} is not a canonical pooled key")


# ------------------------------------------------------------------------------------------------- model ids
def _items(value: Any) -> set[str]:
    values = value.split(",") if isinstance(value, str) else (value or [])
    return {str(v).strip() for v in values if str(v).strip()}


def named_image_model(experiment_id: str) -> str | None:
    """Image model id written in ``experiment_id`` (``P02_R2-seg__pcr`` -> ``R2-seg``); ``F`` and ``AGE+R2`` = R2,
    ``RAD+T0`` = RAD. ``None`` when no token names one, ``ValueError`` when two do."""
    tokens = [t for t in re.split(r"_+", str(experiment_id or "").strip().lower()) if t]
    alias = {"f": "R2", "age+r2": "R2", "r2+age": "R2", "r2+t0": "R2", "rad+t0": "RAD"}
    found = {IMAGE_IDS.get(t) or alias.get(t) for t in tokens} - {None}
    if len(found) > 1:
        raise ValueError(f"experiment_id {experiment_id!r} names several models {sorted(found)}")
    return found.pop() if found else None


def image_model(cfg: Mapping[str, Any], override: str | None = None) -> str:
    """Model id of the image branch; ``ValueError`` when the configuration is no model of the design."""
    name = override or named_image_model(cfg.get("experiment_id", ""))
    arch, groups = str(cfg.get("image_arch", "cnn")), _items(cfg.get("image_feature_groups"))
    if arch in ("feature_lr", "feature_mlp"):
        derived = {("feature_lr", "mricore"): "R1", ("feature_mlp", "mricore"): "R1-mt",
                   ("feature_lr", "radiomics_pooled"): "RAD"}.get((arch, "+".join(sorted(groups))))
        if derived is None:
            raise ValueError(f"image_arch={arch} with {sorted(groups)} is not a model of the pooled design")
    elif arch == "mricore_adapter":
        derived = "R3"
    elif arch == "cnn" and cfg.get("channel_set") == "dce4":
        pretrained = bool(cfg.get("pretrained_weights_file"))
        if str(cfg.get("image_dim")) == "2d":
            derived = "R2-2D"
        elif float(cfg.get("seg_loss_weight") or 0) > 0:
            derived = "R2-seg"
        elif name == "R2":
            derived = "R2"
        elif name in ("R2-pre", "R2-scratch"):
            derived = "R2-pre" if pretrained else "R2-scratch"
        else:
            raise ValueError("a 3D CNN run must say in experiment_id whether it is R2 (the initialisation chosen by gate "
                             "G-init) or the comparator R2-pre / R2-scratch")
    else:
        raise ValueError(f"image_arch={arch}, channel_set={cfg.get('channel_set')} is not a pooled image model")
    if name is not None and name != derived:
        raise ValueError(f"named {name} but the configuration is {derived}")
    return derived


def tabular_model(cfg: Mapping[str, Any]) -> str:
    groups = _items(cfg.get("feature_groups"))
    if cfg.get("feature_model") == "logreg":
        if groups == {"clinical", "pathology"}:
            return "T0"
        if groups == {"clinical"}:
            return "AGE"
    raise ValueError(f"tabular branch {cfg.get('feature_model')} on {sorted(groups)} is neither T0 nor AGE")


def fused_model(image: str, tabular: str) -> str:
    return {("R2", "T0"): "F", ("R2", "AGE"): "AGE+R2", ("RAD", "T0"): "RAD+T0"}.get((image, tabular), f"{image}+{tabular}")


def variant_of(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """What a run changes against the main analysis (sorted): index phases, Duke boxes, restricted training
    collections, another seed."""
    out = []
    image = "image" in _items(cfg.get("branches"))
    if image and cfg.get("phase_records_file") and str(cfg.get("phase_selection", "time")) == "index":
        out.append("phase-index")
    if str(cfg.get("duke_lesion_source", "mask")) == "annotation_box":
        out.append("duke-box")
    if _items(cfg.get("loco_train_groups")):
        out.append("train:" + "+".join(sorted(_items(cfg["loco_train_groups"]))))
    if int(cfg.get("seed", PRIMARY_SEED)) != PRIMARY_SEED:
        out.append(f"seed:{int(cfg['seed'])}")
    for key, default in (("mask_origin_filter", ""), ("mask_qc_filter", "none")):
        value = "+".join(sorted(_items(cfg.get(key)))) or default
        if image and value != default:
            out.append(f"{key}:{value}")
    return tuple(sorted(out))


def scheme_of(cfg: Mapping[str, Any]) -> str:
    """``loco``, ``final`` or ``internal:<group>`` (patient-grouped CV inside one collection group)."""
    scheme, chosen = str(cfg.get("split_scheme", "per_run")), sorted(_items(cfg.get("collection_filter")))
    if scheme == "leave_collection_out" and not chosen:
        return "loco"
    if scheme == "final" and not chosen:
        return "final"
    if scheme in ("per_run", "master") and len(chosen) == 1:
        return f"internal:{chosen[0]}"
    raise ValueError(f"split_scheme={scheme} with collection_filter={chosen or 'all'} fills no slot")


# ------------------------------------------------------------------------------------------------- predictions
@dataclass
class PooledRun:
    run_id: str
    path: Path
    config: dict[str, Any]
    manifest: dict[str, Any]
    scheme: str
    variant: tuple[str, ...]
    models: dict[str, str]                      # branch -> model id
    table: pd.DataFrame                         # every branch, column ``held_out``
    recalibrated: bool = False

    @property
    def train_id(self) -> str:
        return str(self.manifest.get("train_id") or self.path.parent.name)

    @property
    def target(self) -> str:
        return str(self.config["target"])

    @property
    def trained_target(self) -> str:
        """Main target of the training: checkpoints were selected on it. Differs from ``target`` for ``eval_head``."""
        return str(self.config.get("trained_target") or self.target)

    @property
    def inner_alpha(self) -> bool:
        return str(self.config.get("fusion_alpha_selection", "fixed")) == "inner"


@dataclass
class Cell:
    """One model on one held-out collection: the only unit a metric is computed on."""
    model: str
    target: str
    held_out: str
    run: PooledRun
    branch: str
    frame: pd.DataFrame          # patient_id, y, prob (as trained), prob_cal, decision (+ p_<k> for multiclass)

    @property
    def source(self) -> dict[str, str]:
        return {"run_id": self.run.run_id, "train_id": self.run.train_id, "eval_id": self.run.path.name,
                "branch": self.branch, "model": self.model, "target": self.target, "held_out": self.held_out,
                "scheme": self.run.scheme,
                **({"head_of": self.run.trained_target} if self.run.trained_target != self.target else {})}


class Missing(LookupError):
    """A pre-specified input is not there (or is ambiguous); the message is the reason shown in the slot."""


def _table(path: Path, manifest: Mapping[str, Any], config: Mapping[str, Any], scheme: str, n_classes: int
           ) -> pd.DataFrame:
    raw = pd.read_csv(path / "predictions_validation.csv", dtype={"patient_id": str, "study_id": str},
                      float_precision="round_trip")
    if scheme == "loco":
        groups = {int(k): str(v) for k, v in (manifest.get("held_out_groups") or {}).items()}
        if set(raw["fold"].astype(int)) - set(groups):
            raise ValueError("held_out_groups of the manifest does not name every fold")
        held = raw["fold"].astype(int).map(groups)
    elif scheme == "final":
        held = pd.Series(EXTERNAL, index=raw.index)
    else:
        held = pd.Series(scheme.split(":", 1)[1], index=raw.index)
    actual = raw["patient_id"].map(lambda p: COLLECTION_GROUP[collection_of(p)])
    if (actual != held).any():
        bad = pd.DataFrame({"fold says": held, "patient belongs to": actual})[actual != held].drop_duplicates()
        raise ValueError(f"rows evaluated under another held-out collection than their patient's: {bad.to_dict('records')}")
    if raw.duplicated(["branch", "patient_id"]).any():
        raise ValueError("several rows per patient: DeLong needs independent units, validate with report_unit=patient")
    out = pd.DataFrame({"branch": raw["branch"], "patient_id": raw["patient_id"], "held_out": held,
                        "fold": raw["fold"].astype(int), "label": raw["label"].astype(int),
                        "decision": raw["decision"].astype(int)})
    if n_classes == 2:
        positive = int(manifest.get("label_definition", {}).get("positive_class", 1))
        prob = raw[f"prob_{positive}"].astype(float)
        out["y"] = (out["label"] == positive).astype(int)
        out["decision"] = (out["decision"] == positive).astype(int)
        out["prob"] = raw["probability_raw"].astype(float) if "probability_raw" in raw else prob
        out["prob_cal"] = (raw["probability_recalibrated"].astype(float) if "probability_recalibrated" in raw else prob)
    else:
        for k in range(n_classes):
            out[f"p_{k}"] = raw[f"prob_{k}"].astype(float)
    return out


@dataclass
class Book:
    runs: list[PooledRun]
    warnings: list[str]
    used: dict[str, set[str]] = field(default_factory=dict)      # run_id -> model ids read by the paper

    def candidates(self, model: str, target: str, scheme: str = "loco", variant: Iterable[str] = ()
                   ) -> list[tuple[PooledRun, str]]:
        """Matching (run, branch), best first: recalibrated before not, then the run that also holds the fusion with
        the inner-chosen weight (its three models share their patients). A fused model needs that inner weight."""
        wanted = tuple(sorted(variant))
        hits = [(r, b) for r in self.runs for b, m in r.models.items()
                if m == model and r.target == target and r.scheme == scheme and r.variant == wanted
                and (b != "fusion" or r.inner_alpha)]
        rank = {"R2": ("F", "AGE+R2"), "T0": ("F",), "AGE": ("AGE+R2",)}.get(model, ())
        return sorted(hits, key=lambda h: (not h[0].recalibrated,
                                           not (h[0].inner_alpha and h[0].models.get("fusion") in rank), h[0].run_id))

    def find(self, model: str, target: str, scheme: str = "loco", variant: Iterable[str] = ()) -> tuple[PooledRun, str]:
        hits = self.candidates(model, target, scheme, variant)
        what = f"{model} on {target} ({scheme}{', ' + ', '.join(variant) if variant else ''})"
        if not hits:
            raise Missing(f"no finished evaluation of {what}")
        rank = {"R2": ("F", "AGE+R2"), "T0": ("F",), "AGE": ("AGE+R2",)}.get(model, ())
        def quality(run: PooledRun) -> tuple[bool, bool]:
            return run.recalibrated, run.inner_alpha and run.models.get("fusion") in rank
        best = [h for h in hits if quality(h[0]) == quality(hits[0][0])]
        # a dedicated run and a head of another training (or heads of two trainings) never rank against each other
        origins = {r.trained_target for r, _ in hits}
        if len(origins) > 1:
            best = hits
        distinct = {}
        for run, branch in best:
            rows = run.table[run.table["branch"] == branch].sort_values("patient_id")
            column = "prob" if "prob" in rows else "p_0"
            frame = pd.DataFrame({"patient_id": rows["patient_id"], "study_id": "", "prob": rows[column]})
            distinct.setdefault(content_key(branch, frame), run.run_id)
        if len(distinct) > 1:
            raise Missing(f"{what} is ambiguous: {sorted(distinct.values())} hold different predictions"
                          + (f" (trainings selected on {', '.join(sorted(origins))})" if len(origins) > 1 else "")
                          + "; keep one or name the runs apart (experiment_id)")
        self.used.setdefault(best[0][0].run_id, set()).add(model)
        return best[0]

    def cell(self, model: str, target: str, held_out: str, scheme: str = "loco", variant: Iterable[str] = ()) -> Cell:
        run, branch = self.find(model, target, scheme, variant)
        rows = run.table[(run.table["branch"] == branch) & (run.table["held_out"] == held_out)]
        if rows.empty:
            raise Missing(f"{model} on {target}: evaluation {run.run_id} has no {held_out} patients")
        return Cell(model, target, held_out, run, branch,
                    rows.sort_values("patient_id").drop(columns=["branch", "held_out"]).reset_index(drop=True))


def load_book(validation_root: Path, overrides: Mapping[str, str] | None = None) -> Book:
    """Every usable pooled evaluation. ``overrides``: ``{RUN: image model id}``, RUN = run id, unique prefix or selector
    ``k=v,k=v`` (may match several evaluations of one training)."""
    root, runs, warnings = Path(validation_root), [], []
    unmatched = set(overrides or {})
    for path in discover_runs(root) if root.is_dir() else []:
        run_id = path.relative_to(root).as_posix()
        config, manifest = _read_json(path / "validation_config.json"), _read_json(path / "evaluation_manifest.json")
        if config.get("cohort_profile") != "pooled":
            continue
        if not is_complete(path):
            warnings.append(f"{run_id}: no COMPLETE flag, ignored")
            continue
        named = None
        for key, model in (overrides or {}).items():
            if (all(k in config and _config_matches(config[k], v) for k, _, v in (p.partition("=") for p in key.split(",")))
                    if is_selector(key) else run_id.startswith(key)):
                named = model
                unmatched.discard(key)
        try:
            if manifest.get("selection_uses_outer_eval") or manifest.get("threshold_uses_outer_eval"):
                raise ValueError("checkpoint or threshold chosen on the evaluated collection (selection_split=outer)")
            scheme = scheme_of(config)
            branches = [b for b in ("image", "tabular") if b in _items(config.get("branches"))]
            models = {b: image_model(config, named) if b == "image" else tabular_model(config) for b in branches}
            if len(branches) == 2:
                models["fusion"] = fused_model(models["image"], models["tabular"])
            n_classes = int(manifest.get("num_classes", config.get("num_classes", 2)))
            table = _table(path, manifest, config, scheme, n_classes)
            recalibration = manifest.get("recalibration") or config.get("recalibration") or "none"
            recalibrated = str(recalibration) != "none"
            runs.append(PooledRun(run_id, path, config, manifest, scheme, variant_of(config), models, table, recalibrated))
        except (ValueError, KeyError) as error:
            warnings.append(f"{run_id} ({config.get('experiment_id') or 'no experiment_id'}): ignored, {error}")
    if unmatched:
        raise ValueError(f"--model: no pooled evaluation matches {sorted(unmatched)}")
    return Book(runs, warnings)


def parse_overrides(items: Sequence[str]) -> dict[str, str]:
    """``MODEL=RUN`` items -> ``{RUN: MODEL}``."""
    out = {}
    for item in items:
        model, _, run = item.partition("=")
        if model.lower() not in IMAGE_IDS or not run:
            raise ValueError(f"--model takes MODEL=RUN with MODEL one of {sorted(IMAGE_IDS.values())}, got {item!r}")
        out[run] = IMAGE_IDS[model.lower()]
    return out
