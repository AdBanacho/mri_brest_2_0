# Architecture — `mribreast` 2.0

Status: **contract document**. Modules, column names, ids and artifact formats
defined here are binding for every implementation area. Changes go through the
coordinator (owner of `config/`, `contracts.py`, `artifacts/`, `reporting/metrics.py`, `cli.py`).

## 1. Module boundaries

| Package | Responsibility | Depends on |
| --- | --- | --- |
| `mribreast.config` | `fields.tsv` (single field registry shared with Bash), typed parsing, combination rules, `train_id`/`eval_id` | — |
| `mribreast.contracts` | Typed columns, `LabelDefinition`, `Geometry`, `ImageKey`, `MaskRecord`, Protocols: `CohortSource`, `MaskProvider`, `BranchTrainer`, `FittedPredictor` | numpy, pandas |
| `mribreast.artifacts` | Fingerprints, code/env versions, atomic files/directories, `COMPLETE` flags | stdlib |
| `mribreast.data` | Duke sources (clinical workbook, NBIA metadata digest, imaging features, density), cohort building (`duke_legacy_3d`, `general`), label encoding, allowed-predictor policy, 2D image manifest reader; `ExternalCohortSource` for harmonised external `cohort.csv` files (`data/external.py`); `PooledCohortSource` for `cohort_profile=pooled` (Duke + MAMA-MIA ISPY1/ISPY2/NACT + TCIA I-SPY2 + TCGA external test, `data/pooled.py`), pooled feature tables (`data/{pooled_features,mricore,radiomics}.py`) | contracts |
| `mribreast.tabular` | Preprocessor (median+standardise / mode+one-hot ignore-unknown), LASSO selector, XGBoost / sklearn MLP factories, `TabularBranch` (`BranchTrainer`) | data, contracts |
| `mribreast.imaging` | Geometry, NIfTI loading, resize/pad, intensity normalisation, subtraction, deterministic cache (locks + atomic publish), annotation boxes, 2D slicing, joint image–mask transforms, datasets, header geometry/orientation audit of external cohorts (`imaging/external_audit.py`) | contracts, artifacts |
| `mribreast.imaging.masks` | `MaskProvider` implementations (local files 2D/NIfTI, synthetic), mask policies (`none/roi_crop/mask_channel/foreground_only`), audits, preview | contracts |
| `mribreast.models` | 3D/2D networks (`fcn`, `densenet121`, `resnet10`, `resnet18`), Lightning classifier (Adam/AdamW, weighted CE + soft sensitivity), `ImageBranch` (`BranchTrainer`) with study-level aggregation; pooled multi-task models, samplers and Grad-CAM (`multitask.py`, `multitask_networks.py`, `samplers.py`, `mricore_encoder.py`, `saliency.py`; docs/imaging.md §9d) | imaging, contracts |
| `mribreast.protocol` | Split plan (outer `StratifiedGroupKFold`, inner calibration split, roles), threshold tuning, fusion, training loop over folds (resume), validation (load artifacts, verify, predict, thresholds, metrics), external check of a complete training on an external cohort (`protocol/external.py`); labels of extra heads (`auxiliary.py`), seed ensemble (`ensemble.py`), Platt recalibration (`recalibration.py`) | contracts, artifacts, reporting — **never** imports a concrete model |
| `mribreast.reporting` | Metric definitions, validation tables/plots, summarize + ranking, `validation_report.md`; external-check surrogate analyses and their summary/paper tables (`reporting/external.py`); manuscript statistics (`stats.py`: cluster bootstrap, DeLong, calibration, decision curves) and tables/figures (`paper.py`, `paper_figures.py`). `paper --study pcr\|receptor` (`pooled*.py`, `meta.py`, `journals.py`) reads finished pooled evaluations only: metrics are computed on one held-out collection at a time, collections are combined only by the random-effects summary, and an absent input gives a pending slot, never a number. Only `--render_images` builds trainers, through `cli.py`, for `models/saliency.py` | contracts, artifacts |
| `mribreast.legacy` | Importer/exporter for historical CSV/JSON, legacy checkpoint filename parsing, run-id mapping | reporting |
| `mribreast.prepare` | Explicit data-preparation stage: NBIA/TCIA download, DICOM→NIfTI (UID + geometry verified), MAMA-MIA mapping import, box-prompted lesion segmentation with MRI-CORE/SAM → mask manifest (`prepare/segmentation`, `docs/segmentation-mri-core.md`; imports the read-only external `mri_foundation` checkout). Pooled study: phase records (`phases.py`), segmenter fine-tuning, evaluation and unified masks (`segmentation/{pooled,train,evaluate,predict}.py`), features (`pooled_studies.py`, `mricore_pooled.py`, `radiomics.py`). Own optional deps (`.[prepare]`, `.[segment]`), local fakes in tests | contracts, imaging (geometry, annotations, masks) |
| `mribreast.cli` | Composition root: builds sources, providers, branch trainers from the resolved config and calls protocol functions. `python -m mribreast {prepare,train,validate,summarize,paper,import-legacy,make-synthetic,prepare-data,archive,fields}` | everything |
| `run_experiment.sh/.slurm` | Bash-only controller: reads `experiment.conf` + `fields.tsv`, expands grid, submits arrays, frozen snapshots, compute-node env | `fields.tsv` |
| `pipeline.sh` | Login-node entry point: runs or submits every pending stage, records job ids (docs/slurm.md) | the root `*.slurm` scripts, `configs/*/submit.sh` |
| `configs/pooled/` | Pooled study: run files, `guard.sh` (gates and fixed plan, also checked by the controller), `budget.sh` (400 GPU-h limit and job ledger), `gates.py` (`decision.json`; standard library only) (`configs/pooled/README.md`, `docs/pooled-runbook.md`) | controller, finished gate evaluations |

No module performs network access or reads data at import time. Infrastructure
(paths, providers, models) is constructed only in `cli.py`.

## 2. Experiment lifecycle

```
experiment.conf ──(controller: grid row i)──► python -m mribreast <stage> --key value ...
                                               │
 prepare : cohort audit, cache warm-up (deterministic), mask audit  → <checkpoint_root>/_prepare/<train_id>/
 train   : resolve cfg → train_id → cohort → split plan (frozen) → per fold: fit branches → publish fold_k/COMPLETE
 validate: same train args + validate args → load train_manifest & verify → per fold: predict selection/threshold/
           outer_eval, thresholds per branch on threshold split, fusion(alpha) → metrics → publish eval dir
           [external_cohort_file set → external check: same verification, image branch of every fold + fold
            ensemble on the external cohort, Duke thresholds, surrogate analyses → publish ext-* dir (protocol.md §9)]
 summarize: scan <validation_root>/*/*/COMPLETE → aggregate, rank, report
           [+ paper → <summary_root>/paper when SUMMARIZE[paper_reference] is set]
```

`paper` is not a separate controller stage. It runs by hand (`python -m mribreast paper`, own argparse) or at the
end of `summarize` when the `summarize` field `paper_reference` is set (`paper_primary_comparison`,
`paper_labels`, `paper_n_boot` complete it; none is part of any identity). Either way it only reads finished
evaluation directories plus the training directory's `cohort.csv`/`cohort_audit.csv`, and writes manuscript
tables, figures, their source data and numbers; see `docs/article/figures-and-tables.md`. Runs are named by id,
unique prefix, or a config selector `k=v,k=v` matched against `validation_config.json` (e.g.
`experiment_id=B01_models,mri_model=densenet121,fusion_alpha=0.5`). `experiment_id` (train field, identity 0)
is the human run label; the campaign sets it to the run file name.

* **Resume:** `train` skips folds whose `fold_k/COMPLETE` exists *and* whose
  `fold_manifest.json` matches the current `train_id` and split hash; an
  incomplete `fold_k` is rebuilt (atomic directory publish).
* **Rejection:** `validate` raises `ArtifactMismatch` when `train_manifest.json`
  differs from the recomputed `train_id`, split hash, label definition or data
  fingerprint.

## 3. Identity rules

* `train_id = "tr-" + sha256(canonical JSON(train_identity))[:12]` where
  `train_identity` = config schema version + every `train` field with
  `identity=1` (canonical string form) + content fingerprints of every `path`
  field with `identity=1`. Parallelism (`num_workers`, `*_n_jobs`), output
  roots, cache roots and `experiment_id` are **excluded**.
* `eval_id = "ev-a<alpha>-" + sha256(validate identity fields)[:8]`; one training
  run has many evaluations (e.g. per `fusion_alpha`) without retraining.
* `run_id` used in summaries = `<train_id>/<eval_id>` (legacy:
  `<experiment_name>/fusion_alpha_<a>`; mapping in `docs/migration.md`).
* The Slurm controller does **not** compute ids; Python is authoritative.

**External check (2026-12-22).** The validate fields `external_cohort_file`, `external_rs_cutoff` and
`external_orientation_policy` (`schema.EXTERNAL_IDENTITY_FIELDS`) never enter `eval_identity`, so every existing
`eval_id` (and every `train_id`; they are validate fields) is unchanged (`tests/unit/test_external_config.py` pins
ids computed before the change). An external check is named `ext-<dataset>-` + sha256(external identity)[:8]:
config schema version, `evaluation_kind=external`, content fingerprints of the external `cohort.csv`, of the used
image files (uid + size) and of `masks_manifest.csv` when masks are used, the two external settings, and
`threshold_strategy` + `report_unit` (they select the Duke thresholds). `fusion_alpha`/`primary_branch` are not in
it (image branch only). `<dataset>` = the cohort directory name, lower-case `[a-z0-9_]`.

**Image-root fingerprint (2026-12-22).** Directory inputs are fingerprinted by their (name, size) listing;
the converter's `_conversion/` sidecars are left out, so restoring them never moves a `train_id` (a tree
without them hashes as before). Note that a fresh Duke conversion on scratch can differ in file sizes from the
legacy NIfTI store, so image runs on the new store get new ids regardless; v1 ids are reproduced only on the
v1 image store (configs/campaign/README.md, v1 recipe).

**Box convention (2026-12-22).** `box_convention` (default `tcia`) enters the train identity only when boxes are
used (`use_annotation_boxes` or `box_mode != none`) and the value is not `legacy`, so runs without boxes keep their
ids and `legacy` reproduces v1 ids (`docs/imaging.md` §4).

**Targets and master split (2026-12-22, multi-target stage 1).** Two train fields, `target` (default `oncotype`)
and `split_scheme` (default `per_run`), enter the train identity only when they differ from their default
(`schema.DEFAULT_OMITTED_IDENTITY_FIELDS`), so every shipped Oncotype configuration keeps its `train_id`/`eval_id`:
`tests/unit/test_identity_stability.py` re-derives the ids of all 214 validate tasks of `experiment.conf`,
`configs/*.conf`, `configs/campaign/*.conf` and `configs/smoke/*.conf` through the controller and compares them with
`tests/fixtures/shipped_ids_pre_targets.json`, generated before the change. `LabelDefinition` gained a `rule` text
(default = the Oncotype cutoff rule, so its JSON in every manifest is byte-identical); a target's label definition
has scheme = target key, no cutoffs, the registry's class names and its rule. `label_scheme` stays the Oncotype
selector and must be left at its default for any other target (`schema.validate_combinations`);
`schema.label_scheme_name(cfg)` is the scheme the cohort must carry. The registry is
`src/mribreast/data/targets.tsv` + `mribreast.data.targets` (docs/data-and-tabular.md §9); `fields.tsv` lists every
registered key as a choice of `target`, planned targets are rejected with their reason.

**Pooled cohort (2026-12-22, task P1).** `cohort_profile` (default `duke`) is in `DEFAULT_OMITTED_IDENTITY_FIELDS`,
and the pooled inputs `mama_mia_cohort_file`, `ispy2_cohort_file`, `tcga_cohort_file` (`schema.POOLED_PATH_FIELDS`)
enter the train identity only when `cohort_profile=pooled` (then by content fingerprint, like every input path).
Every existing `train_id`/`eval_id` is unchanged (`test_identity_stability.py`, `test_targets.py::test_pinned_target_ids`
re-run). `validate_combinations` rejects pooled paths without `cohort_profile=pooled`, a pooled run without a
registry target that has an `external` rule, without `mama_mia_cohort_file`/`ispy2_cohort_file`, with
`split_scheme=master`, `box_mode`/`use_annotation_boxes`, feature groups other than
`schema.POOLED_FEATURE_GROUPS` (`clinical, pathology, mricore, radiomics_pooled`; the last two since P5), or
`external_cohort_file`. Duke boxes are possible only through `duke_lesion_source=annotation_box` (P5c, below).
`cli.build_cohort` builds `PooledCohortSource` for `cohort_profile=pooled` and removes `cohort_role=external_test`
rows unless the split scheme honours that column (`pooled.SPLITS_HONOURING_COHORT_ROLE`).

**Leave-collection-out and collection filter (2026-12-23, task P4).** `split_scheme` gains `leave_collection_out`
(pooled only; one outer fold per development collection group, inner split stratified by collection × label,
`selection_split=outer` rejected, >= 2 groups required; docs/protocol.md §1.2) and is (with `final`, task P5) a member of
`SPLITS_HONOURING_COHORT_ROLE`: the cohort keeps TCGA rows, the split never uses them. New train field
`collection_filter` (csv of collection groups, default empty; pooled only) is in `DEFAULT_OMITTED_IDENTITY_FIELDS`
and in `schema.SORTED_IDENTITY_FIELDS` (sorted in the identity, so the order of groups does not change the id).
`split_scheme` stays default-omitted. Every existing `train_id`/`eval_id` is unchanged (`test_identity_stability.py`
re-run). LOCO split manifests carry three extra columns (`collection, collection_group, held_out_group`), so the
collection assignment is part of `split_hash`; other plans are byte-identical. `cli.build_cohort` applies
`pooled.filter_collection_groups` before `drop_external_test`. `protocol.train` checks the fold count against
`splits.expected_fold_numbers` (num_folds, or the number of collection groups).

**Pooled image models (2026-12-23, task P5).** All new fields leave every earlier `train_id`/`eval_id` unchanged
(`test_identity_stability.py`; `test_pooled_protocol.py::test_default_runs_carry_none_of_the_new_fields_or_inputs`):

| Fields | Enter the identity |
| --- | --- |
| `phase_records_file, pooled_mricore_file, pooled_radiomics_file` (`POOLED_OPTIONAL_PATH_FIELDS`), `pretrained_weights_file, sam_checkpoint_file, mricore_checkpoint_file` (`WEIGHT_PATH_FIELDS`) | only when given (content fingerprint); also listed in `input_fingerprints` only when used |
| `phase_selection, channel_set, crop_spacing, mask_origin_filter, mask_qc_filter, image_arch, image_feature_groups, multitask_targets, seg_loss_weight, batch_sampling, augmentation` | only when not at their default; csv lists sorted |
| `ensemble_seeds` | the **resolved** number of seeds, only when > 1 (so `0` = automatic and an explicit `5` share one id) |
| `logreg_cs, logreg_cv_folds` | only when a logistic regression is fitted (`feature_model=logreg`, `image_arch=feature_lr`) |
| `fusion_alpha_selection, fusion_alpha_grid` | `eval_id`, only with `inner`; then instead of `fusion_alpha` (`ev-ainner-<hash8>`) |
| `mri_foundation_repo` | never (location of the model code) |
| `checkpoint_tie_break` | `train_id`, only when not `earliest` (P7b, `docs/protocol.md` §1.9) |
| `eval_head` | `eval_id`, only when not `main` (P7b, `docs/protocol.md` §1.8); the training is the same |

`mask_kind=mixed`, `feature_model=logreg`, feature group `radiomics_pooled` and `split_scheme=final` are new choices of
existing fields. Runs with `channel_set=dce4` record `input_fingerprints.study_images`: one hash over name and size of
every image file they use (several image roots; not part of `train_id`).

Evaluating a head (P7b): `cli.build_head` builds `protocol.heads.HeadInputs` (cohort of the head's target, the auxiliary
label table, the tabular partner) and hands it to `run_validation(head=…)`. Image predictors of multi-task networks offer
`for_head(target)`. The I-SPY2 treatment arm is read by `reporting/treatment_arm.py` only and is in no cohort table.

Contract changes: `FoldData.auxiliary` (rows and labels of the extra heads a fit may use; `None` for single-task
models) and `FoldData.resume_dir` (persistent directory for resumable parts of a fit); `contracts.AuxiliaryTable` (labels of
every development patient). The composition root builds the table (`cli.build_auxiliary`), hands it to
`run_training(auxiliary=…)` only, and `protocol/auxiliary.py` cuts it to the fit patients per fold: no trainer ever
holds a label of a held-out patient. `protocol/ensemble.py` wraps any `BranchTrainer`. New modules:
`imaging/pooled_input.py`, `models/{multitask,multitask_networks,samplers,mricore_encoder}.py`.

**Task P5c (2026-12-23).** Three opt-in fields; earlier ids are pinned in
`test_loco_transfer.py::test_ids_from_before_p5c_are_unchanged`:

| Field | Enters the identity |
| --- | --- |
| `recalibration` (validate) | `eval_id`, only when not `none` (docs/protocol.md §4.1; module `protocol/recalibration.py`) |
| `loco_train_groups` (train) | `train_id`, only when set, sorted (docs/protocol.md §1.5); restricted plans carry the extra column `loco_train_groups` |
| `duke_lesion_source` (train) | `train_id`, only when `annotation_box`; then also `box_convention`, `box_missing_policy` and the content of `annotation_boxes_file` (docs/imaging.md §9e) |

## 4. Data schemas

Cohort (`cohort.csv`, one row per study): `patient_id, study_id, label,
series_uids` (`|`-joined, ordered phases) + tabular columns. `oncotype_score`
is used only for label and eligibility and is never written as a predictor.

Multi-collection cohorts (contracts `COLLECTION`, `COLLECTION_GROUP`, `COHORT_ROLE`; optional columns). A pooled
cohort adds `collection` (`DUKE|ISPY1|ISPY2|NACT|TCGA`), `collection_group` (leave-collection-out unit: ISPY1 and
NACT are `UCSF_SAGITTAL`), `cohort_role` (`development|external_test`; TCGA = `external_test`: never fit, selection,
threshold, calibration or outer_eval), and bookkeeping `source, source_patient_id, image_root, mask_manifest,
phases_available`. `patient_id` is the canonical TCIA key (`Breast_MRI_<nnn>`, `ISPY2_<research id>`,
`ISPY1_<id>`, `NACT_<id>`, 12-character TCGA barcode), unique to one collection (TC-P-01). None of these columns is
ever a predictor. `CohortTable.collections()` / `cohort_roles()` return the column, or `default_collection`
(`DUKE`; `EXTERNAL` for `ExternalCohortSource`) / `development` for frames without it, so the Duke frame, its
`cohort.csv` and all ids are unchanged.

Split manifest (`split_manifest.csv`): `fold, patient_id, study_id, label,
role` with `role ∈ {fit, calibration, selection, threshold, outer_eval}` and
metadata columns `requested_inner_folds, effective_inner_folds, outer_seed,
inner_seed`. Its sha256 (`split_hash`) is stored in manifests.

* `selection_split=shared` (legacy fusion): `fit` + `calibration`; calibration
  selects the checkpoint (ROC-AUC) and tunes thresholds.
* `separate`: calibration patients are split once more (grouped, stratified,
  `seed+fold+1000`) into `selection` and `threshold`.
* `outer` (historical image-only): `fit` = whole outer-train, the outer fold
  selects the checkpoint **and** is evaluated (optimistic; documented in
  migration).

Image key: `(patient_id, study_id, series_id, slice_id)`.

Predictions (`predictions_<split>.csv`): `fold, patient_id, study_id, label,
branch, split, prob_0..prob_{C-1}, decision`; with `recalibration=platt` also
`probability_raw, probability_recalibrated` (positive class; `prob_*` are then the
recalibrated values).

## 5. Artifact layout and versioning

```
<checkpoint_root>/<train_id>/
  train_manifest.json   {schema_version, train_id, code_version, environment, resolved_config,
                         label_definition, input_fingerprints, cohort_fingerprint, split_hash,
                         branches, num_classes, created_at}
  cohort.csv  cohort_audit.csv  split_manifest.csv  annotation_coverage.csv (if boxes)  mask_audit.csv (if masks)
  fold_<k>/fold_manifest.json   {schema_version, train_id, fold, split_hash, roles counts, branch artifacts}
  fold_<k>/image/{best.ckpt, last.ckpt, image_branch.json, history.csv}
  fold_<k>/tabular/{preprocessor.joblib, selector.joblib, model.joblib, feature_names.txt,
                    selected_feature_names.txt, coefficients.csv, lasso_feature_selection.csv, *.png}
  fold_<k>/image/{ensemble.json, seed_<s>/{best.ckpt, image_branch.json, history.csv, input_audit_fit.csv,
                  feature_scaler.csv}}    (pooled image models; without an ensemble the files are directly in image/)
  fold_<k>/COMPLETE
  _partial/fold_<k>-<split hash8>/image/seed_<s>/   (finished ensemble seeds of an unfinished fold; deleted afterwards)
  lasso_feature_stability.csv / .png
  COMPLETE
<validation_root>/<train_id>/<eval_id>/
  evaluation_manifest.json  validation_config.json  validation_metrics.csv  validation_summary.csv
  decision_thresholds.json  threshold_calibration_metrics.csv
  predictions_calibration.csv  predictions_validation.csv  [predictions_members.csv]  branch_comparison.csv
  confusion_matrices.json  roc_<branch>.png  confusion_<branch>.png  validation_report.md  COMPLETE
  recalibration_parameters.csv (only recalibration=platt)
<validation_root>/<train_id>/ext-<dataset>-<hash8>/          (external check, docs/protocol.md §9)
  evaluation_manifest.json (evaluation_kind=external)  validation_config.json  external_predictions.csv
  external_metrics.csv  external_cohort_audit.csv  external_geometry_audit.csv  external_report.md  COMPLETE
<summary_root>/ all_validation_metrics.csv configuration_summary.csv ranked_configurations.csv
                best_configuration.json validation_report.md
                [external_evaluations.csv]   (external checks: listed apart, never ranked)
                [paper/ tables/ figures/ source_data/ paper_report.md numbers.json]   (paper_reference set;
                 tables/tableS_external_check.{csv,md} when external checks exist)
```

Every manifest carries `schema_version` (`MANIFEST_SCHEMA_VERSION`) and
`config_schema_version`. Readers reject unknown major versions.

**Frozen results (2026-12-22).** `python -m mribreast archive --source DIR --dest NEW [--freeze_source]` copies a
results tree, writes `ARCHIVE_MANIFEST.csv` (path, bytes, SHA-256) and `ARCHIVE.json` (label, source, code
version), checks the copy and writes `FROZEN`; `--verify NEW` re-hashes it. A `FROZEN` file in a directory or
any ancestor makes `prepare/train/validate/summarize/paper` refuse to write there (`FrozenArtifactError` →
config error) and the controller refuse `CLEAN_BEFORE_*` on it. Reading frozen trees is unaffected.

Metric column names keep the legacy pattern `<branch>_<metric>` with branch ∈
`image, tabular, fusion` and metric ∈ `accuracy, balanced_accuracy,
sensitivity, specificity, auc_roc, decision_threshold` (legacy additionally
duplicated the tabular branch under `xgboost_*`/`mlp_*`; the exporter restores
this).

## 6. Caches

Key = sha256 of `{cache_schema_version (2), source series UIDs + file fingerprints, target_size,
subtraction_mode, normalisation, resize backend}`. Fingerprint of a `.nii.gz` source = size + sha256 of its first
and last 64 KiB (the gzip trailer carries the CRC32 of the whole stream), without mtime, so copying or restoring
scratch keeps the cache valid; uncompressed sources also use mtime. Settings that do not change the array
(`image_root`, `box_mode`, margins, model, `phase_count`) are not in the key: all configurations share one entry
per series and target size. Whole native-grid volumes are never cached; the native slice (2D) or box/mask crop an
item uses is (kinds `native_slice`, `native_crop`; the key adds the region, mask identity, channels and a rule
version; docs/imaging.md section 3). Entries are
uncompressed `.npz` (schema 2; the v1 `.nii.gz` entries are ignored and can be deleted), fsynced, written to a temp
file on the same filesystem and published with `os.replace` under a shared/exclusive file lock; where `flock` is
unsupported (some Lustre/NFS mounts) the build runs unlocked with one warning, publication stays atomic. Temp
files older than 1 h for the same key are removed. A corrupt entry (zip CRC/load failure) is rebuilt from the
read-only sources. Augmentations are never cached.

**Memory (2026-12-22).** No item table, audit or decision keeps voxel arrays: mask records are lazy (decoded on
access, uint8, LRU of 2 files per process) and decisions are stored through `audit_copy()`. RAM per job is
therefore independent of cohort size (estimate 10-15 GB for the 3D baseline and the 2D MRI-CORE mask runs;
measure with `sacct -j <id> -o MaxRSS` before lowering the 48G default). MRI-CORE embeddings are cached per study
(`<output>_cache/<settings key>/<study>.json`) and resume after a killed job.
