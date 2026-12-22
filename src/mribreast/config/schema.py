"""Single source of truth for experiment fields.

``fields.tsv`` (next to this module) is read by BOTH this module and the Bash
Slurm controller (``run_experiment.slurm``), so the controller never needs
Python on the login node.  Columns:

    key  section  type  default  choices  identity  legacy  help

* ``section``: ``path`` | ``train`` | ``validate`` | ``summarize``.
* ``type``: ``int`` ``float`` ``bool`` ``str`` ``choice`` ``csv`` (comma list,
  each item validated against ``choices`` when given) ``ints`` (space-separated
  ints) ``json`` (JSON object) ``path``.
* ``identity``: ``1`` when the value is part of the training identity
  (``train_id``; path + train sections) or evaluation identity (``eval_id``;
  validate section).

CLI flags are always ``--<key> <value>``; booleans are passed explicitly as
``--<key> true|false`` (the controller emits exactly this form).  Legacy
``store_true`` style (bare ``--flag``) is accepted as ``true``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

from mribreast import CONFIG_SCHEMA_VERSION
from mribreast.data import targets as target_registry

SECTIONS = ("path", "train", "validate", "summarize")
STAGE_SECTIONS = {
    "prepare": ("path", "train"),
    "train": ("path", "train"),
    "validate": ("path", "train", "validate"),
    "summarize": ("path", "summarize"),
}


@dataclass(frozen=True)
class Field:
    key: str
    section: str
    type: str
    default: str
    choices: tuple[str, ...]
    identity: bool
    legacy: str
    help: str


def fields_tsv_path() -> Path:
    return Path(str(resources.files("mribreast.config").joinpath("fields.tsv")))


def load_fields() -> dict[str, Field]:
    out: dict[str, Field] = {}
    with open(fields_tsv_path(), encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            field = Field(
                key=row["key"],
                section=row["section"],
                type=row["type"],
                default=row["default"],
                choices=tuple(c for c in row["choices"].split("|") if c),
                identity=row["identity"] == "1",
                legacy=row["legacy"],
                help=row["help"],
            )
            if field.section not in SECTIONS:
                raise ValueError(f"fields.tsv: bad section for {field.key}")
            if field.key in out:
                raise ValueError(f"fields.tsv: duplicate key {field.key}")
            out[field.key] = field
    return out


FIELDS = load_fields()


class ConfigError(ValueError):
    """Invalid configuration value or forbidden combination."""


def _parse_bool(text: str) -> bool:
    # Strict, identical to the Bash controller (and legacy): only true/false.
    lowered = str(text).strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ConfigError(f"expected true/false, got {text!r}")


def parse_value(field: Field, raw: Any) -> Any:
    """Parse a raw (string) value into its typed form."""
    if not isinstance(raw, str):
        raw = format_value(field, raw)
    t = field.type
    try:
        if t == "int":
            return int(raw)
        if t == "float":
            value = float(raw)
            if not math.isfinite(value):
                raise ConfigError(f"{field.key} must be finite")
            return value
        if t == "bool":
            return _parse_bool(raw)
        if t in ("str", "path"):
            return raw
        if t == "choice":
            if raw not in field.choices:
                raise ConfigError(f"{field.key}={raw!r} not in {field.choices}")
            return raw
        if t == "csv":
            items = [s.strip() for s in raw.split(",") if s.strip()]
            if not items and field.default:
                raise ConfigError(f"{field.key} needs at least one item")
            if field.choices:
                bad = [i for i in items if i not in field.choices]
                if bad:
                    raise ConfigError(f"{field.key}: unknown items {bad}; allowed {field.choices}")
            # order-preserving de-duplication (legacy dict.fromkeys)
            return tuple(dict.fromkeys(items))
        if t == "ints":
            parts = raw.replace(",", " ").split()
            values = tuple(int(p) for p in parts)
            if any(v <= 0 for v in values):
                raise ConfigError(f"{field.key} needs positive integers")
            return values
        if t == "json":
            obj = json.loads(raw) if raw.strip() else {}
            if not isinstance(obj, dict):
                raise ConfigError(f"{field.key} must be a JSON object")
            return obj
    except ConfigError:
        raise
    except (ValueError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{field.key}: cannot parse {raw!r}: {exc}") from exc
    raise ConfigError(f"unknown field type {t}")


def format_value(field: Field, value: Any) -> str:
    """Inverse of :func:`parse_value` (canonical CLI/string form)."""
    t = field.type
    if t == "bool":
        return "true" if value else "false"
    if t == "csv":
        return ",".join(value) if not isinstance(value, str) else value
    if t == "ints":
        return " ".join(str(v) for v in value) if not isinstance(value, str) else value
    if t == "json":
        return json.dumps(value, sort_keys=True, separators=(",", ":")) if not isinstance(value, str) else value
    if t == "float":
        return repr(float(value))
    return str(value)


def fields_for_stage(stage: str) -> list[Field]:
    sections = STAGE_SECTIONS[stage]
    return [f for f in FIELDS.values() if f.section in sections]


def build_parser(stage: str, parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    parser = parser or argparse.ArgumentParser(prog=f"mribreast {stage}")
    for field in fields_for_stage(stage):
        kwargs: dict[str, Any] = dict(dest=field.key, default=None, help=f"{field.help} [default: {field.default!r}]")
        if field.type == "bool":
            kwargs["nargs"] = "?"
            kwargs["const"] = "true"
        elif field.type == "ints":
            kwargs["nargs"] = "+"
        elif field.type == "csv":
            kwargs["nargs"] = "+"  # accepts legacy "--feature_groups a b" and "a,b"
        aliases = [f"--{field.key}"]
        if "-" not in field.key and "_" in field.key:
            aliases.append(f"--{field.key.replace('_', '-')}")
        parser.add_argument(*aliases, **kwargs)
    parser.add_argument("--config_json", default=None, help="Optional JSON file with field values (CLI wins).")
    return parser


def resolve(stage: str, cli_values: Mapping[str, Any] | None = None, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the fully resolved, typed configuration for ``stage``.

    Precedence: CLI values > ``base`` mapping > fields.tsv defaults.  Raw CLI
    lists (nargs='+') are joined appropriately before parsing.
    """
    resolved: dict[str, Any] = {}
    cli_values = dict(cli_values or {})
    base = dict(base or {})
    unknown = set(base).difference(FIELDS)
    if unknown:
        raise ConfigError(f"unknown configuration keys: {sorted(unknown)}")
    for field in fields_for_stage(stage):
        raw = cli_values.get(field.key)
        if raw is None:
            raw = base.get(field.key)
        if raw is None:
            raw = field.default
        if isinstance(raw, list):
            raw = ",".join(raw) if field.type == "csv" else " ".join(raw)
        resolved[field.key] = parse_value(field, raw)
    validate_combinations(resolved, stage)
    return resolved


def validate_combinations(cfg: Mapping[str, Any], stage: str) -> None:
    """Reject unsupported or meaningless field combinations with clear errors."""
    if stage == "summarize":
        if cfg["expected_folds"] < 1 or cfg["top_n"] < 1:
            raise ConfigError("expected_folds and top_n must be >= 1")
        if cfg["paper_n_boot"] < 100:
            raise ConfigError("paper_n_boot must be >= 100 (2000 recommended for the manuscript)")
        if (cfg["paper_primary_comparison"] or cfg["paper_labels"]) and not cfg["paper_reference"]:
            raise ConfigError("paper_primary_comparison / paper_labels need paper_reference")
        return

    def bad(msg: str) -> None:
        raise ConfigError(msg)

    branches = set(cfg["branches"])
    if not branches or not branches <= {"image", "tabular"}:
        bad("branches must be a non-empty subset of image,tabular")
    if cfg["num_folds"] < 2:
        bad("num_folds must be >= 2")
    if cfg["threshold_calibration_folds"] < 2:
        bad("threshold_calibration_folds must be >= 2")
    if cfg["phase_count"] < 1:
        bad("phase_count must be >= 1")
    target = cfg.get("target", target_registry.DEFAULT_TARGET)
    try:
        spec = target_registry.require_active(target)
    except target_registry.TargetError as exc:
        raise ConfigError(str(exc)) from None
    n_classes = num_classes(cfg)
    multiclass = n_classes > 2
    if not 0 <= cfg["positive_class"] < n_classes:
        bad("positive_class outside label range")
    if not spec.is_default:
        # label_scheme only defines the Oncotype label; a second label knob would be silently ignored
        if cfg["label_scheme"] != FIELDS["label_scheme"].default:
            bad(f"label_scheme selects the Oncotype label (target=oncotype); leave it at "
                f"{FIELDS['label_scheme'].default} for target={target}")
        if cfg["profile"] == "duke_legacy_3d":
            bad(f"profile duke_legacy_3d reproduces the legacy Oncotype cohort; use profile=general for target={target}")
        if spec.profile == "size_control" and "image" in cfg["branches"] and (
                cfg["box_mode"] == "roi_crop" or cfg["mask_mode"] == "roi_crop"):
            bad(f"target={target} is a size target: roi_crop resizes the lesion crop and removes absolute size; use "
                "box_mode=box_channel/dual_stream or the full image")
    if cfg["prediction_time"] == "post_biopsy" and not (spec.profile == "post_biopsy" or spec.family == "oncotype"):
        bad(f"prediction_time=post_biopsy (receptors and grade known) is for targets with policy profile post_biopsy "
            f"and the Oncotype comparators; target={target} has profile {spec.profile}")
    if "pathology" in cfg["feature_groups"] and "tabular" in cfg["branches"] and cfg["prediction_time"] != "post_biopsy":
        bad("feature group pathology (ER/PR/HER2/grade) is known only after biopsy: it needs prediction_time=post_biopsy")
    _validate_pooled(cfg, spec, bad)
    if cfg["profile"] == "duke_legacy_3d":
        if cfg["image_dim"] != "3d" or cfg["image_source"] != "nifti":
            bad("profile duke_legacy_3d requires image_dim=3d and image_source=nifti (use profile=general for 2D)")
        if cfg["mask_provider"] != "none":
            bad("profile duke_legacy_3d does not use external masks (use profile=general)")
    if "tabular" in branches and not cfg["feature_groups"]:
        bad("tabular branch needs feature_groups")
    if "tabular" not in branches and cfg["feature_selector"] != "none":
        bad("feature_selector requires the tabular branch")
    if "image" in branches:
        if cfg["image_dim"] == "3d":
            if len(cfg["target_size"]) != 3:
                bad("target_size needs three integers for 3D")
            if cfg["image_source"] != "nifti":
                bad("image_dim=3d requires image_source=nifti")
        else:
            if len(cfg["target_size_2d"]) != 2:
                bad("target_size_2d needs two integers for 2D")
            if cfg["slices_per_study"] < 1:
                bad("slices_per_study must be >= 1")
            if cfg["slice_axis"] not in (0, 1, 2):
                bad("slice_axis must be 0, 1 or 2")
            if cfg["image_source"] == "manifest_2d" and cfg["subtraction_mode"] != "none":
                bad("subtraction_mode applies to NIfTI phases only; ready 2D images need subtraction_mode=none")
            if cfg["image_source"] == "manifest_2d" and cfg["slice_selection"] != "center":
                bad("slice_selection is for slicing NIfTI volumes; leave it at center for manifest_2d")
            if cfg["use_annotation_boxes"]:
                bad("use_annotation_boxes is a 3D training augmentation; use masks for 2D")
        if cfg["slice_selection"] in ("mask_max_area", "mask_all") and cfg["mask_provider"] == "none":
            bad("mask-based slice selection requires a mask_provider (masks must also exist at inference)")
        if cfg["mask_mode"] != "none" and cfg["mask_provider"] == "none":
            bad("mask_mode requires a mask_provider")
        if cfg["mask_provider"] != "none":
            if not cfg["mask_roi_classes"]:
                bad("mask_provider needs explicit mask_roi_classes")
            try:
                [int(c) for c in cfg["mask_roi_classes"]]
            except ValueError:
                bad("mask_roi_classes must be integer class codes")
            if cfg["mask_provenance"] == "fold_trained" and cfg["mask_kind"] != "predicted":
                bad("mask_provenance=fold_trained only applies to mask_kind=predicted")
        if not 0.0 <= cfg["roi_margin"] <= 2.0:
            bad("roi_margin must be in [0, 2]")
        if not 0.0 <= cfg["box_margin"] <= 2.0:
            bad("box_margin must be in [0, 2]")
        if len(cfg["box_local_size"]) != 3:
            bad("box_local_size needs three positive integers")
        if cfg["dual_stream_embed_dim"] < 1:
            bad("dual_stream_embed_dim must be >= 1")
        if cfg["box_mode"] != "none":
            # boxes are a research input: a radiologist box (or a future detector) is needed at inference too
            if cfg["image_dim"] != "3d" or cfg["image_source"] != "nifti":
                bad("box_mode requires image_dim=3d and image_source=nifti")
            if not cfg.get("annotation_boxes_file"):
                bad("box_mode requires annotation_boxes_file (boxes are used at training AND inference)")
            if cfg["mask_mode"] != "none" or cfg["slice_selection"] in ("mask_max_area", "mask_all"):
                bad("box_mode and mask_mode / mask-based slice selection are mutually exclusive "
                    "(one source of lesion location)")
            if cfg["box_mode"] == "roi_crop" and cfg["use_annotation_boxes"]:
                bad("use_annotation_boxes cannot be combined with box_mode=roi_crop "
                    "(the erased cuboid is defined on the full target grid)")
    else:
        if cfg["use_annotation_boxes"] or cfg["mask_mode"] != "none" or cfg["box_mode"] != "none":
            bad("annotation boxes / masks need the image branch")
    if cfg["selection_split"] == "outer" and "tabular" in branches and cfg["profile"] != "duke_legacy_3d":
        bad("selection_split=outer (historical image-only) is only available in the legacy profile")
    if cfg["selection_split"] == "outer" and branches != {"image"}:
        bad("selection_split=outer reproduces the historical image-only protocol; use branches=image")
    for key in ("trainer_extra_json",):
        protected = {"callbacks", "logger", "default_root_dir", "enable_checkpointing"}
        if protected.intersection(cfg[key]):
            bad(f"{key} cannot override {sorted(protected)}")
    if stage == "validate":
        if not 0.0 <= cfg["fusion_alpha"] <= 1.0:
            bad("fusion_alpha must be within [0, 1]")
        if cfg["primary_branch"] == "fusion" and branches != {"image", "tabular"}:
            bad("primary_branch=fusion needs both branches")
        if cfg["primary_branch"] in ("image", "tabular") and cfg["primary_branch"] not in branches:
            bad(f"primary_branch={cfg['primary_branch']} was not trained")
        if multiclass and cfg["threshold_strategy"] != "fixed_0.5":
            # multiclass predictions use argmax; a binary threshold is meaningless
            raise ConfigError(f"threshold_strategy=balanced_accuracy is binary-only; use fixed_0.5 (argmax) for "
                              f"{n_classes} classes")
        external_cutoff(cfg)
        if cfg["external_cohort_file"]:
            # external check: only the image branch transfers (docs/protocol.md section 9)
            if "image" not in branches:
                bad("external_cohort_file applies the image branch of a Duke training; a tabular-only training cannot "
                    "be applied (Duke clinical features do not exist in external cohorts)")
            if cfg["image_source"] != "nifti":
                bad("external_cohort_file needs image_source=nifti (external cohorts are NIfTI series)")
            if cfg["box_mode"] != "none":
                bad("box_mode models need a Duke annotation box at inference and external cohorts have none; apply a "
                    "box_mode=none model (mask_mode models use the cohort's masks_manifest.csv)")


def _validate_pooled(cfg: Mapping[str, Any], spec: "target_registry.TargetSpec", bad) -> None:
    """cohort_profile=pooled rules (data/pooled.py, docs/research/pooled-design.md sections 2 and 4)."""
    pooled = cfg.get("cohort_profile", "duke") == "pooled"
    given = [k for k in POOLED_PATH_FIELDS if cfg.get(k)]
    loco = cfg.get("split_scheme", "per_run") == LEAVE_COLLECTION_OUT
    chosen = tuple(cfg.get("collection_filter") or ())
    if not pooled:
        if given:
            bad(f"{', '.join(given)} only apply to cohort_profile=pooled (they would be ignored)")
        if loco:
            bad("split_scheme=leave_collection_out holds out collections of a pooled cohort: it needs "
                "cohort_profile=pooled")
        if chosen:
            bad("collection_filter selects collection groups of a pooled cohort: it needs cohort_profile=pooled")
        return
    if spec.is_default:
        bad("cohort_profile=pooled needs a registry target (Oncotype exists in Duke only), e.g. target=pcr_pooled or "
            "tn_hr")
    if not spec.external:
        bad(f"target={spec.key} has no harmonised definition outside Duke (targets.tsv column external); it cannot be "
            "labelled in a pooled cohort")
    if not (cfg.get("mama_mia_cohort_file") or cfg.get("ispy2_cohort_file")):
        bad("cohort_profile=pooled needs mama_mia_cohort_file and/or ispy2_cohort_file (otherwise it is the Duke "
            "cohort)")
    if cfg["split_scheme"] == "master":
        bad("split_scheme=master is the Duke master table; it does not cover the pooled collections")
    if cfg["box_mode"] != "none" or cfg["use_annotation_boxes"]:
        bad("Duke annotation boxes exist for Duke only: cohort_profile=pooled needs box_mode=none and "
            "use_annotation_boxes=false (use masks for every collection)")
    if "tabular" in cfg["branches"]:
        other = [g for g in cfg["feature_groups"] if g not in POOLED_FEATURE_GROUPS]
        if other:
            bad(f"cohort_profile=pooled builds only the feature groups {POOLED_FEATURE_GROUPS} for every collection "
                f"(age; HR and HER2); not {other}")
    if cfg.get("external_cohort_file"):
        bad("external_cohort_file applies a Duke training; pooled runs keep TCGA as cohort_role=external_test "
            "(tcga_cohort_file)")
    # collection groups the configured inputs can provide (data/pooled.py: Duke from the Duke source, ISPY1/ISPY2/NACT
    # from MAMA-MIA, ISPY2 from TCIA I-SPY2)
    available = set()
    if cfg.get("clinical_features_file"):
        available.add("DUKE")
    if cfg.get("mama_mia_cohort_file"):
        available.update(("ISPY2", "UCSF_SAGITTAL"))
    if cfg.get("ispy2_cohort_file"):
        available.add("ISPY2")
    missing = sorted(set(chosen) - available)
    if missing:
        bad(f"collection_filter names {missing}, which no configured input provides (DUKE needs "
            "clinical_features_file; ISPY2/UCSF_SAGITTAL need mama_mia_cohort_file or ispy2_cohort_file)")
    if loco:
        groups = set(chosen) if chosen else available
        if len(groups) < 2:
            bad(f"split_scheme=leave_collection_out needs >= 2 collection groups, got {sorted(groups)} "
                "(collection_filter / configured inputs)")
        if cfg["selection_split"] == "outer":
            bad("selection_split=outer would select checkpoints and tune thresholds on the held-out collection; "
                "leave_collection_out needs selection_split=shared or separate")


def num_classes(cfg: Mapping[str, Any]) -> int:
    target = cfg.get("target", target_registry.DEFAULT_TARGET)
    if target != target_registry.DEFAULT_TARGET:
        return target_registry.get_target(target).num_classes
    return 3 if cfg["label_scheme"] == "oncotype_3class_18_31" else 2


def label_scheme_name(cfg: Mapping[str, Any]) -> str:
    """``LabelDefinition.scheme`` of the cohort this configuration builds: label_scheme, or the target key."""
    target = cfg.get("target", target_registry.DEFAULT_TARGET)
    return cfg["label_scheme"] if target == target_registry.DEFAULT_TARGET else target


def primary_branch(cfg: Mapping[str, Any]) -> str:
    if cfg.get("primary_branch", "auto") != "auto":
        return cfg["primary_branch"]
    branches = set(cfg["branches"])
    return "fusion" if branches == {"image", "tabular"} else next(iter(branches))


def to_jsonable(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}


def _digest(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


BOX_IDENTITY_FIELDS = ("box_mode", "box_margin", "box_local_size", "dual_stream_embed_dim", "box_missing_policy")
#: multi-target fields: part of train_id only when they differ from their default, so every train_id from before
#: them (target=oncotype, split_scheme=per_run) is unchanged (docs/architecture.md section 3)
DEFAULT_OMITTED_IDENTITY_FIELDS = ("target", "split_scheme", "cohort_profile", "collection_filter")
#: split scheme that holds out whole collection groups (protocol/splits.py, docs/protocol.md section 1.2)
LEAVE_COLLECTION_OUT = "leave_collection_out"
#: identity fields whose (csv) value is order-free: sorted in the identity so "A,B" and "B,A" give one train_id
SORTED_IDENTITY_FIELDS = ("collection_filter",)
#: pooled cohort inputs (data/pooled.py): part of train_id only when cohort_profile=pooled, so every Duke train_id
#: (where these paths are empty) is unchanged
POOLED_PATH_FIELDS = ("mama_mia_cohort_file", "ispy2_cohort_file", "tcga_cohort_file")
#: tabular feature groups a pooled cohort can build for every collection (age; HR and HER2)
POOLED_FEATURE_GROUPS = ("clinical", "pathology")


def train_identity(cfg: Mapping[str, Any], input_fingerprints: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Values that define a training run.  Paths enter via content fingerprints when given."""
    ident: dict[str, Any] = {"config_schema_version": CONFIG_SCHEMA_VERSION}
    for f in FIELDS.values():
        if f.key in BOX_IDENTITY_FIELDS and cfg.get("box_mode", "none") == "none":
            continue   # box fields only enter the identity when used, so train_ids from before them are unchanged
        if f.key == "box_convention" and (cfg.get("box_convention", "legacy") == "legacy" or not (
                cfg.get("use_annotation_boxes") or cfg.get("box_mode", "none") != "none")):
            continue   # boxes read the corrected way get new train_ids; legacy reading reproduces v1 ids exactly
        if f.key in POOLED_PATH_FIELDS and cfg.get("cohort_profile", "duke") != "pooled":
            continue   # pooled inputs only enter the identity of pooled runs
        if f.key in DEFAULT_OMITTED_IDENTITY_FIELDS and format_value(f, cfg.get(f.key, f.default)) == f.default:
            continue   # default target / split: the identity is exactly the one from before these fields
        if f.section == "train" and f.identity and f.key in SORTED_IDENTITY_FIELDS:
            ident[f.key] = format_value(f, tuple(sorted(cfg[f.key])))
        elif f.section == "train" and f.identity:
            ident[f.key] = format_value(f, cfg[f.key])
        elif f.section == "path" and f.identity:
            ident[f.key] = (input_fingerprints or {}).get(f.key, str(cfg.get(f.key, "")))
    return ident


def train_id(cfg: Mapping[str, Any], input_fingerprints: Mapping[str, str] | None = None) -> str:
    return "tr-" + _digest(train_identity(cfg, input_fingerprints))[:12]


#: validate fields of the external check: never part of the Duke ``eval_id`` (existing ids stay unchanged), only of
#: the external evaluation id (:func:`external_eval_id`).
EXTERNAL_IDENTITY_FIELDS = ("external_cohort_file", "external_rs_cutoff", "external_orientation_policy")


def external_cutoff(cfg: Mapping[str, Any]) -> float | None:
    """``external_rs_cutoff`` as a number, ``None`` for ``median``."""
    text = str(cfg.get("external_rs_cutoff", "median")).strip().lower()
    if text == "median":
        return None
    try:
        value = float(text)
    except ValueError:
        raise ConfigError(f"external_rs_cutoff must be 'median' or a number, got {text!r}") from None
    if not math.isfinite(value):
        raise ConfigError("external_rs_cutoff must be finite")
    return value


def eval_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        f.key: format_value(f, cfg[f.key])
        for f in FIELDS.values()
        if f.section == "validate" and f.identity and f.key not in EXTERNAL_IDENTITY_FIELDS
    }


def external_eval_identity(cfg: Mapping[str, Any], external_fingerprints: Mapping[str, str]) -> dict[str, Any]:
    """Identity of an external check: the external data (cohort.csv, the used image files, masks manifest) by content,
    the external settings, and the Duke evaluation settings whose thresholds it applies. ``fusion_alpha`` and
    ``primary_branch`` are excluded: the external check evaluates the image branch only."""
    ident: dict[str, Any] = {"config_schema_version": CONFIG_SCHEMA_VERSION, "evaluation_kind": "external",
                             "external_data": dict(sorted(external_fingerprints.items()))}
    for key in ("external_rs_cutoff", "external_orientation_policy", "threshold_strategy", "report_unit"):
        ident[key] = format_value(FIELDS[key], cfg[key])
    return ident


def external_eval_id(cfg: Mapping[str, Any], external_fingerprints: Mapping[str, str], dataset: str) -> str:
    """``ext-<dataset>-<hash8>``, e.g. ``ext-tcga_breast-1a2b3c4d`` (Python is authoritative for ids)."""
    return f"ext-{dataset}-" + _digest(external_eval_identity(cfg, external_fingerprints))[:8]


def eval_id(cfg: Mapping[str, Any]) -> str:
    """Readable + hashed evaluation id, e.g. ``ev-a0.5-1a2b3c4d``."""
    return f"ev-a{cfg['fusion_alpha']:g}-" + _digest(eval_identity(cfg))[:8]
