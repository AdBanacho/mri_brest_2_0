"""Composition root: ``python -m mribreast <command> --<key> <value> ...``.

This is the only place where concrete infrastructure (cohort source, mask
provider, branch trainers, filesystem roots) is assembled.  Protocol code only
sees the contracts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from mribreast.config import schema

log = logging.getLogger("mribreast")

STAGES = ("prepare", "train", "validate", "summarize")
INPUT_PATH_KEYS = tuple(f.key for f in schema.FIELDS.values() if f.section == "path" and f.identity)


# ----------------------------------------------------------------------------- config
def _resolve_cfg(stage: str, argv: Sequence[str]) -> dict[str, Any]:
    parser = schema.build_parser(stage)
    ns = parser.parse_args(list(argv))
    values = {k: v for k, v in vars(ns).items() if k != "config_json"}
    base: dict[str, Any] = {}
    if ns.config_json:
        base = json.loads(Path(ns.config_json).read_text(encoding="utf-8"))
        base = {k: v for k, v in base.items() if k in schema.FIELDS}
    cfg = schema.resolve(stage, values, base)
    for key, field in schema.FIELDS.items():
        if key in cfg and field.type == "path" and cfg[key]:
            cfg[key] = str(Path(cfg[key]).expanduser().resolve())
    return cfg


def _require_paths(cfg: Mapping[str, Any], keys: Sequence[str], stage: str) -> None:
    missing = [k for k in keys if not cfg.get(k)]
    if missing:
        raise schema.ConfigError(f"{stage}: missing required path(s): {', '.join('--' + k for k in missing)}")
    absent = [f"{k}={cfg[k]}" for k in keys if not Path(cfg[k]).exists()]
    if absent:
        raise schema.ConfigError(f"{stage}: input not found: {'; '.join(absent)}")


def _assert_writable(path: str | Path, purpose: str) -> None:
    """Archived (frozen) results are never written into; FrozenArtifactError becomes a clean config error."""
    from mribreast.artifacts import FrozenArtifactError, assert_writable

    try:
        assert_writable(path, purpose)
    except FrozenArtifactError as exc:
        raise schema.ConfigError(str(exc)) from exc


def required_inputs(cfg: Mapping[str, Any]) -> list[str]:
    """Inputs needed for this configuration (diagnostics per mode)."""
    keys: list[str] = []
    branches = set(cfg["branches"])
    if cfg["image_source"] == "nifti" or "tabular" in branches or cfg["profile"] == "duke_legacy_3d":
        keys += ["clinical_features_file", "metadata_file"]
    if "image" in branches:
        if cfg.get("image_arch", "cnn") in ("feature_mlp", "feature_lr") or cfg.get("phase_records_file"):
            pass          # frozen features, or per-study image roots from phase_records.csv
        else:
            keys.append("image_root" if cfg["image_source"] == "nifti" else "image_manifest_file")
        keys += [k for k in schema.WEIGHT_PATH_FIELDS if cfg.get(k)]
        if cfg["use_annotation_boxes"] or cfg.get("box_mode", "none") != "none" or schema.boxes_for_duke(cfg):
            keys.append("annotation_boxes_file")
        if cfg["mask_provider"] == "local_files":
            keys.append("mask_manifest_file")
    if cfg.get("cohort_profile", "duke") == "pooled":
        keys += [k for k in (*schema.POOLED_PATH_FIELDS, *schema.POOLED_OPTIONAL_PATH_FIELDS) if cfg.get(k)]
    if "tabular" in branches:
        groups = set(cfg["feature_groups"])
        if groups & {"kinetic", "morphology", "heterogeneity"}:
            keys.append("imaging_features_file")
        if "density" in groups:
            keys.append("density_file")
        if "mricore" in groups and cfg.get("cohort_profile", "duke") != "pooled":
            keys.append("mricore_features_file")
    return list(dict.fromkeys(keys))


def _input_fingerprints(cfg: Mapping[str, Any]) -> dict[str, str]:
    from mribreast.artifacts import paths_fingerprint

    used = set(required_inputs(cfg))
    # Large image trees: fingerprint by listing (names + sizes); caches keyed separately.
    # Optional inputs added later are listed only when given: the recorded dict of earlier runs stays comparable.
    optional = {*schema.POOLED_OPTIONAL_PATH_FIELDS, *schema.WEIGHT_PATH_FIELDS}
    return paths_fingerprint({k: (cfg.get(k) if k in used else None) for k in INPUT_PATH_KEYS
                              if k in used or k not in optional})


def _study_image_fingerprint(cohort) -> dict[str, str]:
    """Pooled runs read several image roots: name and size of every used image file (one hash, not in ``train_id``)."""
    from mribreast.imaging.geometry import series_path
    from mribreast.protocol.manifests import text_fingerprint

    listing = []
    for root, uids in zip(cohort.frame["image_root"], cohort.frame["series_uids"]):
        for uid in dict.fromkeys(uids):
            try:
                listing.append(f"{uid}:{series_path(root, uid).stat().st_size}")
            except (ValueError, FileNotFoundError):
                listing.append(f"{uid}:absent")
    return {"study_images": text_fingerprint(";".join(sorted(listing)))}


def run_fingerprints(cfg: Mapping[str, Any], cohort) -> dict[str, str]:
    """Input fingerprints of a train/validate run (the study images only for the pooled crop input)."""
    out = _input_fingerprints(cfg)
    if "image" in cfg["branches"] and cfg.get("channel_set", "phases") == "dce4":
        out.update(_study_image_fingerprint(cohort))
    return out


def build_auxiliary(cfg: Mapping[str, Any]):
    """Labels of the extra heads (``multitask_targets``) or ``None``; only ``protocol.train`` receives them."""
    if "image" not in cfg["branches"] or not cfg.get("multitask_targets"):
        return None
    from mribreast.data.pooled import PooledCohortError, load_auxiliary

    try:
        return load_auxiliary(cfg)
    except PooledCohortError as exc:
        raise schema.ConfigError(str(exc)) from exc


# ----------------------------------------------------------------------------- assembly
def build_cohort(cfg: Mapping[str, Any]):
    if cfg.get("cohort_profile", "duke") == "pooled":
        # docs/research/pooled-design.md section 2: Duke + MAMA-MIA collections (+ TCIA I-SPY2) + TCGA external test
        from mribreast.data.pooled import (PooledCohortError, PooledCohortSource, drop_external_test,
                                           filter_collection_groups)

        try:   # collection_filter first (internal CV within some collections), then TCGA unless the split honours it
            return drop_external_test(filter_collection_groups(PooledCohortSource(cfg).load(cfg), cfg), cfg)
        except PooledCohortError as exc:
            raise schema.ConfigError(str(exc)) from exc
    from mribreast.data.duke import DukeCohortSource

    return DukeCohortSource(cfg).load(cfg)


def build_mask_provider(cfg: Mapping[str, Any]):
    if cfg["mask_provider"] == "none":
        return None
    if cfg["mask_provider"] == "local_files":
        from mribreast.imaging.masks.local import LocalFileMaskProvider

        return LocalFileMaskProvider(cfg["mask_manifest_file"], slice_axis=cfg["slice_axis"],
                                     origins=cfg.get("mask_origin_filter") or (),
                                     drop_qc_flagged=cfg.get("mask_qc_filter", "none") == "unflagged")
    from mribreast.imaging.masks.synthetic import SyntheticMaskProvider

    return SyntheticMaskProvider(seed=cfg["seed"])


def build_trainers(cfg: Mapping[str, Any], cohort) -> dict[str, Any]:
    n_classes = schema.num_classes(cfg)
    trainers: dict[str, Any] = {}
    if "tabular" in cfg["branches"]:
        from mribreast.tabular.branch import build_tabular_branch

        trainers["tabular"] = build_tabular_branch(
            cfg, continuous_columns=cohort.continuous_columns,
            categorical_columns=cohort.categorical_columns, num_classes=n_classes)
    if "image" in cfg["branches"]:
        logs_dir = Path(cfg["logs_root"]) if cfg.get("logs_root") else None
        if schema.uses_multitask(cfg) or cfg.get("image_arch", "cnn") == "feature_lr":
            from mribreast.models.multitask import build_pooled_image_branch

            trainers["image"] = build_pooled_image_branch(cfg, num_classes=n_classes, frame=cohort.frame,
                                                          mask_provider=build_mask_provider(cfg), logs_dir=logs_dir)
        else:
            if cfg.get("cohort_profile", "duke") == "pooled":
                raise schema.ConfigError(
                    "a pooled image branch reads several image roots and needs phase_records_file with channel_set=dce4 "
                    "(or frozen features: image_arch=feature_mlp / feature_lr); for tabular baselines set "
                    "branches=tabular")
            from mribreast.models.image_branch import build_image_branch

            trainers["image"] = build_image_branch(cfg, num_classes=n_classes,
                                                   mask_provider=build_mask_provider(cfg), logs_dir=logs_dir)
        if schema.ensemble_size(cfg) > 1:
            from mribreast.protocol.ensemble import EnsembleTrainer

            trainers["image"] = EnsembleTrainer(trainers["image"], schema.ensemble_size(cfg))
    return trainers


def build_head(cfg: Mapping[str, Any]):
    """Inputs of ``eval_head`` (``protocol/heads.py``) or ``None``: the head's labelled cohort, the labels the training
    used, and the tabular partner configured for the head's target."""
    if not schema.evaluates_head(cfg):
        return None
    from mribreast.protocol.heads import HeadInputs

    head_cfg = schema.head_config(cfg)
    cohort = build_cohort(head_cfg)
    tabular = (build_trainers({**head_cfg, "branches": ("tabular",)}, cohort)["tabular"]
               if "tabular" in cfg["branches"] else None)
    return HeadInputs(target=schema.eval_target(cfg), cohort=cohort, auxiliary=build_auxiliary(cfg), tabular=tabular)


def _image_audits(trainers: Mapping[str, Any], cohort) -> dict[str, Any]:
    image = trainers.get("image")
    if image is None or not hasattr(image, "audit"):
        return {}
    return dict(image.audit(cohort.frame) or {})


# ----------------------------------------------------------------------------- commands
def cmd_prepare(argv: Sequence[str]) -> int:
    """Validate inputs, build the cohort + audits, warm deterministic caches. No training."""
    from mribreast.artifacts import write_json_atomic

    cfg = _resolve_cfg("prepare", argv)
    _require_paths(cfg, required_inputs(cfg), "prepare")
    cohort = build_cohort(cfg)
    fingerprints = run_fingerprints(cfg, cohort)
    tid = schema.train_id(cfg, fingerprints)
    out = Path(cfg["checkpoint_root"]) / "_prepare" / tid
    _assert_writable(out, "prepare")
    out.mkdir(parents=True, exist_ok=True)
    cohort.frame.drop(columns=["oncotype_score"], errors="ignore").to_csv(out / "cohort.csv", index=False)
    cohort.audit.to_csv(out / "cohort_audit.csv", index=False)
    trainers = build_trainers(cfg, cohort)
    for name, frame in _image_audits(trainers, cohort).items():
        frame.to_csv(out / f"{name}.csv", index=False)
    image = trainers.get("image")
    if image is not None and hasattr(image, "warm_cache"):
        auxiliary = build_auxiliary(cfg)
        image.warm_cache(cohort.frame)
        if auxiliary is not None:      # patients that only the extra heads train on
            extra = ~auxiliary.frame["study_id"].isin(set(cohort.frame["study_id"]))
            image.warm_cache(auxiliary.frame[extra])
    write_json_atomic(out / "prepare_manifest.json", {"train_id": tid, "input_fingerprints": fingerprints,
                                                     "studies": len(cohort.frame), "config": schema.to_jsonable(cfg)})
    print(f"prepare: {len(cohort.frame)} studies, train_id={tid}, outputs in {out}")
    return 0


def cmd_train(argv: Sequence[str]) -> int:
    from mribreast.protocol.train import run_training

    cfg = _resolve_cfg("train", argv)
    _require_paths(cfg, required_inputs(cfg), "train")
    _assert_writable(cfg["checkpoint_root"], "train (checkpoint_root)")
    if cfg.get("logs_root"):
        _assert_writable(cfg["logs_root"], "train (logs_root)")
    import pytorch_lightning as pl

    pl.seed_everything(cfg["seed"], workers=True)
    cohort = build_cohort(cfg)
    trainers = build_trainers(cfg, cohort)
    train_dir = run_training(cfg, cohort, trainers, checkpoint_root=Path(cfg["checkpoint_root"]),
                             input_fingerprints=run_fingerprints(cfg, cohort),
                             extra_audits=_image_audits(trainers, cohort), auxiliary=build_auxiliary(cfg))
    print(f"train: complete -> {train_dir}")
    return 0


def build_external(cfg: Mapping[str, Any], duke_cohort) -> dict[str, Any]:
    """External check inputs (docs/protocol.md section 9): cohort, image trainer bound to the external images and
    masks, header geometry audit and content fingerprints. Only cohort.csv, nifti/ and masks_manifest.csv are read."""
    from mribreast.artifacts import file_fingerprint
    from mribreast.data.external import ExternalCohortError, ExternalCohortSource, external_layout
    from mribreast.imaging.external_audit import geometry_audit, reference_orientations
    from mribreast.imaging.geometry import series_path
    from mribreast.models.image_branch import build_image_branch
    from mribreast.protocol.manifests import text_fingerprint

    layout = external_layout(cfg["external_cohort_file"])
    try:
        external = ExternalCohortSource(layout.cohort_file).load(cfg)
    except ExternalCohortError as exc:
        raise schema.ConfigError(str(exc)) from exc
    if not layout.image_root.is_dir():
        raise schema.ConfigError(f"external cohort has no image directory {layout.image_root} (contract: nifti/)")
    uses_masks = cfg["mask_provider"] == "local_files"
    if uses_masks and not layout.masks_manifest.is_file():
        raise schema.ConfigError(f"mask_provider=local_files: the external cohort has no {layout.masks_manifest}; "
                                 "a mask-based model cannot be applied without masks")
    ext_cfg = {**cfg, "image_root": str(layout.image_root), "annotation_boxes_file": "",
               "mask_manifest_file": str(layout.masks_manifest) if uses_masks else ""}
    trainer = build_image_branch(ext_cfg, num_classes=schema.num_classes(cfg), mask_provider=build_mask_provider(ext_cfg))
    reference = reference_orientations((str(u).split("|")[0] if isinstance(u, str) else str(u[0])
                                        for u in duke_cohort.frame["series_uids"]), cfg["image_root"])
    geometry = geometry_audit(external.frame, layout.image_root, reference, subtraction_mode=cfg["subtraction_mode"],
                              orientation_policy=cfg["external_orientation_policy"])
    listing = []   # the used image files by name + size (the cache keys on content separately)
    for value in external.frame["series_uids"]:
        for uid in value:
            try:
                listing.append(f"{uid}:{series_path(layout.image_root, uid).stat().st_size}")
            except (ValueError, FileNotFoundError):
                listing.append(f"{uid}:absent")
    fingerprints = {"cohort_file": file_fingerprint(layout.cohort_file),
                    "images": text_fingerprint(";".join(sorted(listing)))}
    if uses_masks:
        fingerprints["masks_manifest"] = file_fingerprint(layout.masks_manifest)
    log.info("external cohort %s: %d studies, Duke reference orientations %s", layout.dataset, len(external.frame),
             dict(reference))
    return {"layout": layout, "cohort": external, "trainer": trainer, "geometry": geometry,
            "fingerprints": fingerprints}


def cmd_validate(argv: Sequence[str]) -> int:
    from mribreast.protocol.validate import run_validation

    cfg = _resolve_cfg("validate", argv)
    _require_paths(cfg, required_inputs(cfg), "validate")
    if cfg["external_cohort_file"]:
        return _cmd_external(cfg)
    _assert_writable(cfg["validation_root"], "validate (validation_root)")
    cohort = build_cohort(cfg)
    trainers = build_trainers(cfg, cohort)
    out = run_validation(cfg, cohort, trainers, checkpoint_root=Path(cfg["checkpoint_root"]),
                         validation_root=Path(cfg["validation_root"]),
                         input_fingerprints=run_fingerprints(cfg, cohort), head=build_head(cfg))
    print(f"validate: complete -> {out}")
    return 0


def _cmd_external(cfg: Mapping[str, Any]) -> int:
    """``validate`` with ``external_cohort_file``: apply the complete Duke training to an external cohort."""
    from mribreast.protocol.external import run_external_evaluation

    _require_paths(cfg, ["external_cohort_file"], "validate (external check)")
    _assert_writable(cfg["validation_root"], "validate (validation_root)")
    cohort = build_cohort(cfg)   # the Duke cohort: recomputes and verifies the training identity
    parts = build_external(cfg, cohort)
    out = run_external_evaluation(cfg, cohort, parts["cohort"], parts["trainer"],
                                  checkpoint_root=Path(cfg["checkpoint_root"]),
                                  validation_root=Path(cfg["validation_root"]),
                                  input_fingerprints=_input_fingerprints(cfg),
                                  external_fingerprints=parts["fingerprints"], dataset=parts["layout"].dataset,
                                  geometry=parts["geometry"])
    print(f"validate (external check): complete -> {out}")
    return 0


def cmd_summarize(argv: Sequence[str]) -> int:
    from mribreast.reporting.summarize import summarize

    cfg = _resolve_cfg("summarize", argv)
    if not cfg.get("validation_root") or not cfg.get("summary_root"):
        raise schema.ConfigError("summarize needs --validation_root and --summary_root")
    _assert_writable(cfg["summary_root"], "summarize (summary_root)")
    result = summarize(Path(cfg["validation_root"]), Path(cfg["summary_root"]), expected_folds=cfg["expected_folds"],
                       top_n=cfg["top_n"], include_incomplete=cfg["include_incomplete"])
    print(f"summarize: {json.dumps(result, default=str)[:2000]}")
    if cfg.get("paper_reference"):
        # Manuscript tables/figures in the same job (docs/article/figures-and-tables.md), written after the summary
        # so a selector that matches nothing (e.g. a failed run) still leaves the summary in place.
        from mribreast.reporting.paper import DEFAULT_TARGETS

        comparison = [s.strip() for s in cfg["paper_primary_comparison"].split(";") if s.strip()]
        if comparison and len(comparison) != 2:
            raise schema.ConfigError("paper_primary_comparison takes two RUN[:BRANCH] selectors separated by ';'")
        labels = [s.strip() for s in cfg["paper_labels"].split(";") if s.strip()]
        _run_paper(Path(cfg["validation_root"]), Path(cfg["summary_root"]) / "paper", reference=cfg["paper_reference"],
                   runs=[], label_items=labels, checkpoint_root=cfg.get("checkpoint_root") or None, cohort_dir=None,
                   n_boot=cfg["paper_n_boot"], seed=20261201, targets=list(DEFAULT_TARGETS), formats=["pdf", "png"],
                   include_incomplete=cfg["include_incomplete"], primary_comparison=comparison or None)
    return 0


def _run_paper(validation_root: Path, out: Path, *, reference: str | None, runs: Sequence[str],
               label_items: Sequence[str], checkpoint_root: str | None, cohort_dir: str | None, n_boot: int,
               seed: int, targets: Sequence[float], formats: Sequence[str], include_incomplete: bool,
               primary_comparison: Sequence[str] | None) -> None:
    from mribreast.reporting.paper import load_runs, match_run, model_spec, paper, split_label

    if any(not 0 < t <= 1 for t in targets):
        raise schema.ConfigError("--targets must be within (0, 1]")
    _assert_writable(out, "paper (out)")
    try:  # input errors (no runs, ambiguous run prefix or selector) -> clean message, not a traceback
        labels = dict(split_label(item) for item in label_items)
        loaded, _ = load_runs(validation_root, include_incomplete)
        for key in ([reference] if reference else []) + list(runs) + list(labels):
            match_run(loaded, key)
        for spec in primary_comparison or []:
            model_spec(loaded, spec)
    except (ValueError, FileNotFoundError) as exc:
        raise schema.ConfigError(f"paper: {exc}") from exc
    result = paper(validation_root, out, reference=reference, runs=runs, labels=labels or None,
                   checkpoint_root=Path(checkpoint_root) if checkpoint_root else None,
                   cohort_dir=Path(cohort_dir) if cohort_dir else None, n_boot=n_boot, seed=seed,
                   targets=targets, formats=formats, include_incomplete=include_incomplete,
                   primary_comparison=primary_comparison)
    print(f"paper: {json.dumps(result, default=str)[:2000]}")


def cmd_paper(argv: Sequence[str]) -> int:
    """Manuscript tables/figures from finished evaluations (offline; the summarize stage runs it when
    ``paper_reference`` is set)."""
    if any(a == "--study" or a.startswith("--study=") for a in argv):
        from mribreast.reporting.paper import study_main

        return study_main(argv)
    from mribreast.reporting.paper import DEFAULT_TARGETS

    p = argparse.ArgumentParser(prog="mribreast paper",
                                description="Tables, figures and numbers for the manuscript (docs/article/).")
    p.add_argument("--validation_root", required=True)
    p.add_argument("--out", required=True, help="output directory (tables/, figures/, paper_report.md)")
    p.add_argument("--reference", help="pre-specified reference evaluation: run id, unique prefix (tr-x/ev-a0.5) or "
                        "config selector (experiment_id=B01_models,mri_model=densenet121,fusion_alpha=0.5)")
    p.add_argument("--runs", nargs="*", default=[], help="evaluations for the main tables/figures (default: reference)")
    p.add_argument("--label", nargs="*", default=[], metavar="RUN=TEXT",
                   help="display labels; RUN as in --reference (a selector label must not contain '=')")
    p.add_argument("--checkpoint_root", help="training root holding <train_id>/cohort.csv (Table 1, Figure 1)")
    p.add_argument("--cohort_dir", help="directory with cohort.csv and cohort_audit.csv (overrides checkpoint_root)")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--targets", type=float, nargs="+", default=list(DEFAULT_TARGETS),
                   help="target sensitivities for rule-out operating points")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "tiff", "eps", "svg"])
    p.add_argument("--include_incomplete", action="store_true")
    p.add_argument("--primary_comparison", nargs=2, metavar=("A", "B"),
                   help="pre-specified primary hypothesis, model A vs model B as RUN[:BRANCH] "
                        "(e.g. tr-<B1>/ev-a0.5:fusion tr-<A1>/ev-a0.5:tabular); heads Table 4 unadjusted")
    a = p.parse_args(list(argv))
    _run_paper(Path(a.validation_root), Path(a.out), reference=a.reference, runs=a.runs, label_items=a.label,
               checkpoint_root=a.checkpoint_root, cohort_dir=a.cohort_dir, n_boot=a.n_boot, seed=a.seed,
               targets=a.targets, formats=a.formats, include_incomplete=a.include_incomplete,
               primary_comparison=a.primary_comparison)
    return 0


def cmd_make_synthetic(argv: Sequence[str]) -> int:
    from mribreast.synthetic.dataset import make_synthetic_dataset

    p = argparse.ArgumentParser(prog="mribreast make-synthetic")
    p.add_argument("--out", required=True)
    p.add_argument("--n_patients", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shape", type=int, nargs=3, default=(24, 24, 12))
    p.add_argument("--size_2d", type=int, nargs=2, default=(32, 32))
    p.add_argument("--images_per_study", type=int, default=3)
    p.add_argument("--pooled", choices=("all", "receptor", "stratum", "site", "none"), default=None,
                   help="write a tiny multi-collection release with this planted signal instead and run the pooled "
                        "preparation commands on it (stand-ins for the segmenter, the encoder and PyRadiomics)")
    a = p.parse_args(list(argv))
    if a.pooled:
        from mribreast.synthetic.pooled import SIGNALS, prepare_release, write_release

        release = write_release(a.out, n_duke=a.n_patients, n_external=max(8, a.n_patients // 2), seed=a.seed,
                                signals=SIGNALS[a.pooled])
        print(json.dumps(prepare_release(release), indent=2))
        return 0
    info = make_synthetic_dataset(Path(a.out), n_patients=a.n_patients, seed=a.seed, shape=tuple(a.shape),
                                  size_2d=tuple(a.size_2d), images_per_study=a.images_per_study)
    print(json.dumps({k: str(v) for k, v in info.items() if k != "studies"}, indent=2))
    return 0


def cmd_import_legacy(argv: Sequence[str]) -> int:
    from mribreast.legacy import importer

    return importer.main(list(argv))


def cmd_prepare_data(argv: Sequence[str]) -> int:
    """Explicit data-preparation tools (NBIA download, DICOM->NIfTI, MAMA-MIA); own optional deps."""
    from mribreast.prepare import cli as prepare_cli

    return int(prepare_cli.main(list(argv)) or 0)


def cmd_fields(argv: Sequence[str]) -> int:
    """Print the field registry (for docs / controller debugging)."""
    p = argparse.ArgumentParser(prog="mribreast fields")
    p.add_argument("--stage", choices=STAGES)
    a = p.parse_args(list(argv))
    fields = schema.fields_for_stage(a.stage) if a.stage else list(schema.FIELDS.values())
    for f in fields:
        print(f"{f.key}\t{f.section}\t{f.type}\t{f.default}\t{'|'.join(f.choices)}")
    return 0


def cmd_archive(argv: Sequence[str]) -> int:
    """Copy a results tree (validation/summary/paper or checkpoints) to a checksummed, frozen archive."""
    from mribreast.artifacts import archive_tree, verify_archive

    p = argparse.ArgumentParser(prog="python -m mribreast archive", description=cmd_archive.__doc__)
    p.add_argument("--source", help="results tree to archive, e.g. runs/campaign")
    p.add_argument("--dest", help="new archive directory (must not exist)")
    p.add_argument("--label", default="", help="short label stored in ARCHIVE.json")
    p.add_argument("--freeze_source", action="store_true",
                   help="also write FROZEN into the source tree so no later run writes there")
    p.add_argument("--verify", metavar="ARCHIVE", help="only re-hash an existing archive against its manifest")
    a = p.parse_args(list(argv))
    if a.verify:
        problems = verify_archive(a.verify)
        print("archive: intact" if not problems else "archive: " + "; ".join(problems[:50]))
        return 1 if problems else 0
    if not a.source or not a.dest:
        p.error("--source and --dest are required (or --verify ARCHIVE)")
    info = archive_tree(a.source, a.dest, label=a.label, freeze_source=a.freeze_source)
    print(f"archive: {info['files']} files, {info['bytes']} bytes -> {a.dest} (manifest sha256 {info['manifest_sha256']})")
    return 0


COMMANDS = {
    "archive": cmd_archive,
    "prepare": cmd_prepare,
    "train": cmd_train,
    "validate": cmd_validate,
    "summarize": cmd_summarize,
    "paper": cmd_paper,
    "make-synthetic": cmd_make_synthetic,
    "import-legacy": cmd_import_legacy,
    "prepare-data": cmd_prepare_data,
    "fields": cmd_fields,
}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m mribreast {" + ",".join(COMMANDS) + "} [--key value ...]\n"
              "       python -m mribreast <command> --help")
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"unknown command {command!r}; choose from {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return COMMANDS[command](rest)
    except schema.ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
