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
    _validate_image_arch(cfg, spec, bad)
    if cfg["ensemble_seeds"] < 0:
        bad("ensemble_seeds must be >= 1 (or 0 = automatic)")
    if cfg["ensemble_seeds"] > 1 and ("image" not in branches or cfg["image_arch"] == "feature_lr"):
        bad("ensemble_seeds averages image networks over training seeds; tabular models and feature_lr have none")
    if cfg["logreg_cs"] < 1 or cfg["logreg_cv_folds"] < 2:
        bad("logreg_cs must be >= 1 and logreg_cv_folds >= 2")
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
        if (cfg["mask_origin_filter"] or cfg["mask_qc_filter"] != "none") and cfg["mask_provider"] != "local_files":
            bad("mask_origin_filter / mask_qc_filter filter the mask manifest: they need mask_provider=local_files")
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
        if evaluates_head(cfg):
            _validate_eval_head(cfg, bad)
        elif multiclass and cfg["threshold_strategy"] != "fixed_0.5":
            # multiclass predictions use argmax; a binary threshold is meaningless
            raise ConfigError(f"threshold_strategy=balanced_accuracy is binary-only; use fixed_0.5 (argmax) for "
                              f"{n_classes} classes")
        if cfg["fusion_alpha_selection"] == "inner":
            if branches != {"image", "tabular"}:
                bad("fusion_alpha_selection=inner chooses the fusion weight: it needs both branches")
            if cfg["selection_split"] == "outer":
                bad("fusion_alpha_selection=inner needs inner threshold rows; selection_split=outer has none")
            if format_value(FIELDS["fusion_alpha"], cfg["fusion_alpha"]) != FIELDS["fusion_alpha"].default:
                bad("fusion_alpha is not used with fusion_alpha_selection=inner; leave it at its default")
            alpha_grid(cfg)
        elif cfg["fusion_alpha_grid"] != FIELDS["fusion_alpha_grid"].default:
            bad("fusion_alpha_grid needs fusion_alpha_selection=inner")
        if recalibrates(cfg):
            if eval_num_classes(cfg) > 2:
                bad(f"recalibration=platt is a binary logistic recalibration; target={target} has {n_classes} classes "
                    "(leave recalibration=none)")
            if cfg["selection_split"] == "outer":
                bad("recalibration=platt is fitted on inner rows; selection_split=outer has none")
            if cfg["external_cohort_file"]:
                bad("the external check applies uncalibrated probabilities and the thresholds of an uncalibrated "
                    "evaluation: leave recalibration=none")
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


def _validate_eval_head(cfg: Mapping[str, Any], bad) -> None:
    """eval_head != main (docs/protocol.md section 1.8)."""
    head = cfg["eval_head"]
    if not uses_multitask(cfg) or head not in cfg["multitask_targets"]:
        bad(f"eval_head={head} is not an extra head of this training (multitask_targets="
            f"{','.join(cfg['multitask_targets']) or 'none'}); eval_head=main evaluates target={cfg['target']}")
    if cfg["selection_split"] == "outer":
        bad("eval_head needs inner rows for its thresholds; selection_split=outer has none")
    if cfg["positive_class"] != 1:
        bad("eval_head evaluates class 1 of the head; positive_class must be 1")
    if cfg["external_cohort_file"]:
        bad("the external check evaluates the main target only: leave eval_head=main")
    spec = target_registry.get_target(head)
    if "tabular" in cfg["branches"] and cfg["prediction_time"] == "post_biopsy" and spec.profile != "post_biopsy":
        bad(f"eval_head={head}: the tabular partner of this training uses receptors (prediction_time=post_biopsy), which "
            "are the source of the head's label; evaluate the head from a training with prediction_time=mri")


def _validate_pooled(cfg: Mapping[str, Any], spec: "target_registry.TargetSpec", bad) -> None:
    """cohort_profile=pooled rules (data/pooled.py, docs/research/pooled-design.md sections 2 and 4)."""
    pooled = cfg.get("cohort_profile", "duke") == "pooled"
    given = [k for k in POOLED_PATH_FIELDS if cfg.get(k)]
    loco = cfg.get("split_scheme", "per_run") == LEAVE_COLLECTION_OUT
    final = cfg.get("split_scheme", "per_run") == FINAL_SPLIT
    chosen = tuple(cfg.get("collection_filter") or ())
    train_groups = tuple(cfg.get("loco_train_groups") or ())
    if train_groups and not loco:
        bad("loco_train_groups restricts the training part of split_scheme=leave_collection_out")
    if not pooled:
        if given:
            bad(f"{', '.join(given)} only apply to cohort_profile=pooled (they would be ignored)")
        if loco:
            bad("split_scheme=leave_collection_out holds out collections of a pooled cohort: it needs "
                "cohort_profile=pooled")
        if chosen:
            bad("collection_filter selects collection groups of a pooled cohort: it needs cohort_profile=pooled")
        if final:
            bad("split_scheme=final trains on every pooled development collection: it needs cohort_profile=pooled")
        used = [k for k in POOLED_OPTIONAL_PATH_FIELDS if cfg.get(k)]
        if used:
            bad(f"{', '.join(used)} only apply to cohort_profile=pooled (they would be ignored)")
        if "radiomics_pooled" in cfg["feature_groups"]:
            bad("feature group radiomics_pooled exists for pooled cohorts only (cohort_profile=pooled)")
        if cfg["phase_selection"] != "time":
            bad("phase_selection chooses series from phase_records_file: it needs cohort_profile=pooled")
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
            "use_annotation_boxes=false (use masks for every collection, or duke_lesion_source=annotation_box)")
    if "tabular" in cfg["branches"]:
        other = [g for g in cfg["feature_groups"] if g not in POOLED_FEATURE_GROUPS]
        if other:
            bad(f"cohort_profile=pooled builds only the feature groups {POOLED_FEATURE_GROUPS} for every collection "
                f"(age; HR and HER2; frozen image features); not {other}")
    if cfg["phase_selection"] != "time" and not cfg.get("phase_records_file"):
        bad("phase_selection=index reads the index-based series of phase_records.csv: it needs phase_records_file")
    wanted = pooled_feature_groups_used(cfg)
    for group, key in POOLED_FEATURE_FILES.items():
        if group in wanted and not cfg.get(key):
            bad(f"feature group {group} of a pooled cohort needs {key}")
        if cfg.get(key) and group not in wanted:
            bad(f"{key} is given but feature group {group} is not used (feature_groups / image_feature_groups)")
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
    if boxes_for_duke(cfg):
        if "DUKE" not in (set(chosen) if chosen else available):
            bad("duke_lesion_source=annotation_box concerns DUKE rows, and this cohort has none")
        if not cfg.get("annotation_boxes_file"):
            bad("duke_lesion_source=annotation_box needs annotation_boxes_file (at training AND inference)")
        if cfg["box_convention"] != "tcia":
            bad("duke_lesion_source=annotation_box needs box_convention=tcia (legacy misreads the slice "
                "order of every series that starts at its highest slice)")
        if cfg["box_missing_policy"] == "full_image":
            bad("channel_set=dce4 has no full-image fallback: set box_missing_policy to error or drop")
    if final:
        if not cfg.get("tcga_cohort_file"):
            bad("split_scheme=final evaluates on TCGA once: it needs tcga_cohort_file")
        if spec.family == "nat":
            bad(f"split_scheme=final evaluates on TCGA, which has no pCR: target={spec.key} is not possible (receptor "
                "targets only)")
        if chosen:
            bad("split_scheme=final trains on all development collections; collection_filter must be empty")
        if cfg["selection_split"] == "outer":
            bad("selection_split=outer would select checkpoints and thresholds on TCGA; split_scheme=final needs "
                "shared or separate")
    if loco:
        groups = set(chosen) if chosen else available
        if len(groups) < 2:
            bad(f"split_scheme=leave_collection_out needs >= 2 collection groups, got {sorted(groups)} "
                "(collection_filter / configured inputs)")
        if set(train_groups) - groups:
            bad(f"loco_train_groups names {sorted(set(train_groups) - groups)}, which are not in the cohort "
                f"{sorted(groups)} (collection_filter / configured inputs)")
        if set(train_groups) == groups:
            bad("loco_train_groups names every collection group: that is the pooled run, leave it empty")
        if cfg["selection_split"] == "outer":
            bad("selection_split=outer would select checkpoints and tune thresholds on the held-out collection; "
                "leave_collection_out needs selection_split=shared or separate")


def pooled_feature_groups_used(cfg: Mapping[str, Any]) -> set[str]:
    """Frozen image feature groups a pooled run reads, for the tabular and/or the image branch."""
    out: set[str] = set()
    if "tabular" in cfg["branches"]:
        out |= set(cfg["feature_groups"]) & set(POOLED_FEATURE_FILES)
    if "image" in cfg["branches"]:
        out |= set(cfg.get("image_feature_groups") or ())
    return out


def _validate_image_arch(cfg: Mapping[str, Any], spec: "target_registry.TargetSpec", bad) -> None:
    """Pooled image branches (models/multitask.py; docs/research/pooled-design.md section 4)."""
    image = "image" in cfg["branches"]
    arch, dce4 = cfg["image_arch"], cfg["channel_set"] == "dce4"
    aux, seg = tuple(cfg["multitask_targets"]), cfg["seg_loss_weight"]
    settings = {"image_arch": arch != "cnn", "channel_set": dce4, "multitask_targets": bool(aux),
                "seg_loss_weight": seg != 0, "image_feature_groups": bool(cfg["image_feature_groups"]),
                "augmentation": cfg["augmentation"] != "none", "crop_spacing": cfg["crop_spacing"] != 1.0,
                "batch_sampling": cfg["batch_sampling"] != "legacy",
                "checkpoint_tie_break": cfg["checkpoint_tie_break"] != "earliest",
                "duke_lesion_source": boxes_for_duke(cfg),
                "pretrained_weights_file": bool(cfg.get("pretrained_weights_file")),
                "sam_checkpoint_file": bool(cfg.get("sam_checkpoint_file")),
                "mricore_checkpoint_file": bool(cfg.get("mricore_checkpoint_file"))}
    used = [k for k, v in settings.items() if v]
    if not image:
        if used:
            bad(f"{', '.join(used)} need the image branch")
        return
    if not uses_multitask(cfg) and arch != "feature_lr":
        if used:
            bad(f"{', '.join(used)} belong to the pooled image models: they need channel_set=dce4, "
                "image_arch=mricore_adapter or image_arch=feature_mlp")
        return
    if cfg.get("cohort_profile", "duke") != "pooled":
        bad(f"image_arch={arch} / channel_set={cfg['channel_set']} is a pooled image model: it needs "
            "cohort_profile=pooled")
    for key in aux:
        other = target_registry.get_target(key)
        if key == spec.key:
            bad(f"multitask_targets lists {key}, which is already the main head (target)")
        if other.family == "control":
            bad(f"multitask_targets={key} is a control/site probe, not an auxiliary head")
    features = arch in ("feature_mlp", "feature_lr")
    if features:
        if not cfg["image_feature_groups"]:
            bad(f"image_arch={arch} needs image_feature_groups")
        wrong = [k for k in ("channel_set", "seg_loss_weight", "augmentation", "crop_spacing", "duke_lesion_source",
                             "pretrained_weights_file", "sam_checkpoint_file", "mricore_checkpoint_file")
                 if settings[k]]
        if wrong:
            bad(f"{', '.join(wrong)} apply to images; image_arch={arch} reads frozen features")
        if cfg["mask_mode"] != "none" or cfg["mask_provider"] != "none":
            bad(f"image_arch={arch} reads frozen features: masks were used at extraction, leave mask_provider=none")
        overlap = set(cfg["image_feature_groups"]) & (set(cfg["feature_groups"]) if "tabular" in cfg["branches"]
                                                        else set())
        if overlap:
            bad(f"feature group(s) {sorted(overlap)} would feed both the image and the tabular branch")
        if arch == "feature_lr":
            if aux or cfg["batch_sampling"] != "legacy" or settings["checkpoint_tie_break"]:
                bad("image_arch=feature_lr is a single-task logistic regression: no multitask_targets / batch_sampling / "
                    "checkpoint_tie_break")
            return
    else:
        if cfg["image_feature_groups"]:
            bad("image_feature_groups need image_arch=feature_mlp or feature_lr")
        if not dce4:
            bad(f"image_arch={arch} needs channel_set=dce4")
        if cfg["image_source"] != "nifti" or cfg["subtraction_mode"] != "none" or cfg["phase_count"] != 3:
            bad("channel_set=dce4 reads pre, early and late from NIfTI: it needs image_source=nifti, "
                "subtraction_mode=none and phase_count=3")
        if not cfg.get("phase_records_file"):
            bad("channel_set=dce4 needs phase_records_file (pre, early, late series and image root of every study)")
        if cfg["mask_mode"] != "roi_crop" or cfg["mask_provider"] != "local_files":
            bad("channel_set=dce4 is a lesion-centred crop: it needs mask_mode=roi_crop and mask_provider=local_files")
        if "full_image" in (cfg["mask_missing_policy"], cfg["mask_empty_policy"], cfg["mask_invalid_policy"]):
            bad("channel_set=dce4 has no full-image fallback: set mask_missing_policy, mask_empty_policy and "
                "mask_invalid_policy to error or drop")
        if format_value(FIELDS["roi_margin"], cfg["roi_margin"]) != FIELDS["roi_margin"].default:
            bad("roi_margin is not used by channel_set=dce4 (the window is target size x crop_spacing mm)")
        if boxes_for_duke(cfg) and seg:
            bad("seg_loss_weight learns lesion contours from expert masks; duke_lesion_source=annotation_box replaces "
                "the Duke masks by boxes. Run the box sensitivity analysis without the decoder")
        if not 0.1 <= cfg["crop_spacing"] <= 10:
            bad("crop_spacing must be within 0.1..10 mm")
        if cfg["image_dim"] == "2d":
            if cfg["slice_selection"] not in ("mask_max_area", "mask_all") or cfg["slice_axis"] != 2:
                bad("channel_set=dce4 in 2D takes axial slices of the LPS crop: slice_selection=mask_max_area (largest "
                    "lesion slice and its neighbours) or mask_all (spread over the lesion), slice_axis=2")
            if cfg["slice_selection"] == "mask_max_area" and cfg["slices_per_study"] % 2 == 0:
                bad("slices_per_study must be odd for channel_set=dce4 (the largest slice and its neighbours)")
        if arch == "mricore_adapter":
            if cfg["image_dim"] != "2d":
                bad("image_arch=mricore_adapter encodes 2D slices: it needs image_dim=2d")
            if not (cfg.get("sam_checkpoint_file") and cfg.get("mricore_checkpoint_file")):
                bad("image_arch=mricore_adapter needs sam_checkpoint_file and mricore_checkpoint_file (local files)")
            if settings["pretrained_weights_file"] or seg:
                bad("image_arch=mricore_adapter takes neither pretrained_weights_file nor seg_loss_weight")
        else:
            if settings["sam_checkpoint_file"] or settings["mricore_checkpoint_file"]:
                bad("sam_checkpoint_file / mricore_checkpoint_file need image_arch=mricore_adapter")
            if settings["pretrained_weights_file"] and (cfg["mri_model"] not in ("resnet10", "resnet18")
                                                        or cfg["image_dim"] != "3d"):
                bad("pretrained_weights_file holds MedicalNet weights: it needs mri_model=resnet10/resnet18 and "
                    "image_dim=3d")
            if seg < 0:
                bad("seg_loss_weight must be >= 0")
    if cfg["loss"] != "ce" or cfg["positive_boost"] != 1.0:
        bad("the multi-task image models use the per-head weighted cross-entropy: set loss=ce and positive_boost=1.0")
    if cfg["batch_sampling"] == "legacy":
        bad("the pooled image models need batch_sampling=balanced_collection, balanced_group or shuffle (cohort order "
            "would give single-collection batches)")
    if cfg["batch_sampling"].startswith("balanced") and cfg["batch_size"] < 2:
        bad("balanced batches need batch_size >= 2")


def boxes_for_duke(cfg: Mapping[str, Any]) -> bool:
    """Pooled crops of DUKE rows are centred on the annotation box instead of the mask."""
    return cfg.get("duke_lesion_source", "mask") == "annotation_box"


def uses_multitask(cfg: Mapping[str, Any]) -> bool:
    """The image branch is a pooled (multi-head) network of models/multitask.py."""
    return "image" in cfg["branches"] and (cfg.get("channel_set", "phases") == "dce4"
                                           or cfg.get("image_arch", "cnn") in ("mricore_adapter", "feature_mlp"))


def ensemble_size(cfg: Mapping[str, Any]) -> int:
    """Resolved number of image training seeds (``ensemble_seeds``; 0 = 5 for pooled networks, else 1)."""
    value = int(cfg.get("ensemble_seeds", 0) or 0)
    return value if value > 0 else (POOLED_ENSEMBLE_SEEDS if uses_multitask(cfg) else 1)


def alpha_grid(cfg: Mapping[str, Any]) -> tuple[float, ...]:
    """Sorted, unique candidate fusion weights of ``fusion_alpha_grid``."""
    try:
        values = sorted({float(v) for v in str(cfg["fusion_alpha_grid"]).split(",") if v.strip()})
    except ValueError:
        raise ConfigError(f"fusion_alpha_grid must be comma-separated numbers, got {cfg['fusion_alpha_grid']!r}") from None
    if not values or not all(0.0 <= v <= 1.0 for v in values):
        raise ConfigError("fusion_alpha_grid needs values within [0, 1]")
    return tuple(values)


def num_classes(cfg: Mapping[str, Any]) -> int:
    target = cfg.get("target", target_registry.DEFAULT_TARGET)
    if target != target_registry.DEFAULT_TARGET:
        return target_registry.get_target(target).num_classes
    return 3 if cfg["label_scheme"] == "oncotype_3class_18_31" else 2


def label_scheme_name(cfg: Mapping[str, Any]) -> str:
    """``LabelDefinition.scheme`` of the cohort this configuration builds: label_scheme, or the target key."""
    target = cfg.get("target", target_registry.DEFAULT_TARGET)
    return cfg["label_scheme"] if target == target_registry.DEFAULT_TARGET else target


MAIN_HEAD = "main"


def evaluates_head(cfg: Mapping[str, Any]) -> bool:
    """``validate`` evaluates an extra head of a multi-task training instead of its main target."""
    return cfg.get("eval_head", MAIN_HEAD) != MAIN_HEAD


def eval_target(cfg: Mapping[str, Any]) -> str:
    """Target whose labels the evaluation uses: the evaluated head, else the training target."""
    return cfg["eval_head"] if evaluates_head(cfg) else cfg.get("target", target_registry.DEFAULT_TARGET)


def eval_num_classes(cfg: Mapping[str, Any]) -> int:
    return target_registry.get_target(cfg["eval_head"]).num_classes if evaluates_head(cfg) else num_classes(cfg)


def head_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The configuration as if the evaluated head were the target: labels, eligibility and predictor policy of its
    cohort and of its tabular partner. Never used for ``train_id`` or for the image model."""
    return {**cfg, "target": eval_target(cfg), "multitask_targets": (), "eval_head": MAIN_HEAD}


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
DEFAULT_OMITTED_IDENTITY_FIELDS = ("target", "split_scheme", "cohort_profile", "collection_filter",
                                   # pooled image models (task P5)
                                   "phase_selection", "channel_set", "crop_spacing", "mask_origin_filter",
                                   "mask_qc_filter", "image_arch", "image_feature_groups", "multitask_targets",
                                   "seg_loss_weight", "batch_sampling", "augmentation",
                                   # task P5c
                                   "loco_train_groups", "duke_lesion_source",
                                   # task P7b
                                   "checkpoint_tie_break")
#: split scheme that holds out whole collection groups (protocol/splits.py, docs/protocol.md section 1.2)
LEAVE_COLLECTION_OUT = "leave_collection_out"
#: split scheme of the final model: every development collection trains, external_test (TCGA) is evaluated once
FINAL_SPLIT = "final"
#: seeds of ``ensemble_seeds=0`` (automatic) for the pooled image networks (pooled design section 4)
POOLED_ENSEMBLE_SEEDS = 5
#: identity fields whose (csv) value is order-free: sorted in the identity so "A,B" and "B,A" give one train_id
SORTED_IDENTITY_FIELDS = ("collection_filter", "mask_origin_filter", "image_feature_groups", "multitask_targets",
                          "loco_train_groups")
#: pooled cohort inputs (data/pooled.py): part of train_id only when cohort_profile=pooled, so every Duke train_id
#: (where these paths are empty) is unchanged
POOLED_PATH_FIELDS = ("mama_mia_cohort_file", "ispy2_cohort_file", "tcga_cohort_file")
#: optional inputs of pooled runs (task P5): part of train_id only when given, so earlier pooled ids are unchanged
POOLED_OPTIONAL_PATH_FIELDS = ("phase_records_file", "pooled_mricore_file", "pooled_radiomics_file")
#: optional initialisation weights: part of train_id only when given
WEIGHT_PATH_FIELDS = ("pretrained_weights_file", "sam_checkpoint_file", "mricore_checkpoint_file")
#: frozen image feature groups of a pooled cohort and the file each one is read from
POOLED_FEATURE_FILES = {"mricore": "pooled_mricore_file", "radiomics_pooled": "pooled_radiomics_file"}
#: tabular feature groups a pooled cohort can build for every collection (age; HR and HER2; frozen image features)
POOLED_FEATURE_GROUPS = ("clinical", "pathology", "mricore", "radiomics_pooled")
LOGREG_FIELDS = ("logreg_cs", "logreg_cv_folds")


def train_identity(cfg: Mapping[str, Any], input_fingerprints: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Values that define a training run.  Paths enter via content fingerprints when given."""
    ident: dict[str, Any] = {"config_schema_version": CONFIG_SCHEMA_VERSION}
    for f in FIELDS.values():
        if f.key in BOX_IDENTITY_FIELDS and cfg.get("box_mode", "none") == "none" and not (
                f.key == "box_missing_policy" and boxes_for_duke(cfg)):
            continue   # box fields only enter the identity when used, so train_ids from before them are unchanged
        if f.key == "box_convention" and (cfg.get("box_convention", "legacy") == "legacy" or not (
                cfg.get("use_annotation_boxes") or cfg.get("box_mode", "none") != "none" or boxes_for_duke(cfg))):
            continue   # boxes read the corrected way get new train_ids; legacy reading reproduces v1 ids exactly
        if f.key in POOLED_PATH_FIELDS and cfg.get("cohort_profile", "duke") != "pooled":
            continue   # pooled inputs only enter the identity of pooled runs
        if f.key in (*POOLED_OPTIONAL_PATH_FIELDS, *WEIGHT_PATH_FIELDS) and not cfg.get(f.key):
            continue   # optional inputs only enter the identity when given
        if f.key in LOGREG_FIELDS and not uses_logreg(cfg):
            continue
        if f.key == "ensemble_seeds":
            if ensemble_size(cfg) > 1:   # the resolved number, so "automatic" and an explicit value agree
                ident[f.key] = str(ensemble_size(cfg))
            continue
        if f.key in DEFAULT_OMITTED_IDENTITY_FIELDS and format_value(f, cfg.get(f.key, f.default)) == f.default:
            continue   # default target / split: the identity is exactly the one from before these fields
        if f.section == "train" and f.identity and f.key in SORTED_IDENTITY_FIELDS:
            ident[f.key] = format_value(f, tuple(sorted(cfg[f.key])))
        elif f.section == "train" and f.identity:
            ident[f.key] = format_value(f, cfg[f.key])
        elif f.section == "path" and f.identity:
            ident[f.key] = (input_fingerprints or {}).get(f.key, str(cfg.get(f.key, "")))
    return ident


def uses_logreg(cfg: Mapping[str, Any]) -> bool:
    branches = cfg.get("branches", ())
    return ("tabular" in branches and cfg.get("feature_model") == "logreg") or (
        "image" in branches and cfg.get("image_arch", "cnn") == "feature_lr")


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


ALPHA_SELECTION_FIELDS = ("fusion_alpha_selection", "fusion_alpha_grid")


def selects_alpha(cfg: Mapping[str, Any]) -> bool:
    return cfg.get("fusion_alpha_selection", "fixed") == "inner"


def recalibrates(cfg: Mapping[str, Any]) -> bool:
    """Platt recalibration is binary: a multiclass head next to binary ones (one validate grid) is evaluated without."""
    if evaluates_head(cfg) and eval_num_classes(cfg) > 2:
        return False
    return cfg.get("recalibration", "none") != "none"


def eval_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate fields of ``eval_id``. The alpha-selection fields enter only with ``fusion_alpha_selection=inner``
    (then instead of the unused ``fusion_alpha``) ``recalibration`` only when it is not ``none`` and ``eval_head`` only when a
    head other than the main target is evaluated, so every earlier ``eval_id`` is unchanged."""
    inner = selects_alpha(cfg)
    skip = (*EXTERNAL_IDENTITY_FIELDS, *(("fusion_alpha",) if inner else ALPHA_SELECTION_FIELDS),
            *(() if recalibrates(cfg) else ("recalibration",)), *(() if evaluates_head(cfg) else ("eval_head",)))
    ident = {
        f.key: format_value(f, cfg[f.key])
        for f in FIELDS.values()
        if f.section == "validate" and f.identity and f.key not in skip
    }
    if inner:
        ident["fusion_alpha_grid"] = ",".join(f"{a:g}" for a in alpha_grid(cfg))
    return ident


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
    """Readable + hashed evaluation id, e.g. ``ev-a0.5-1a2b3c4d`` (``ev-ainner-...`` when alpha is chosen inside)."""
    if selects_alpha(cfg):
        return "ev-ainner-" + _digest(eval_identity(cfg))[:8]
    return f"ev-a{cfg['fusion_alpha']:g}-" + _digest(eval_identity(cfg))[:8]
