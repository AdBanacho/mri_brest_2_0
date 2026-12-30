# Acceptance record

This file records what was **actually run**, on which data, and what remains unverified. All runs
used **synthetic data** on a Windows 11 laptop CPU: Python 3.11.5, torch 2.9.1 (CPU), monai 1.5.1,
pytorch-lightning 2.5.6, scikit-learn 1.7.2, numpy 1.26.0, pandas 2.2.3. The metrics below only
show that the pipeline works mechanically. They say nothing about the research question.
Reference repository: `C:\code\mri_brest` at `127a26046db20e5e506f44ce6d4c1946d34c6416`.

## 1. Test suite (executed 2026-11-18)

```bash
MRI_BREAST_LEGACY_REPO=C:/code/mri_brest python -m pytest tests -q -p no:cacheprovider
```

Result: **342 passed, 0 failed, 0 skipped** (6 min 04 s). After the run, `git status --ignored` in
the reference repository was empty: it was not modified.

| Area | Files |
| --- | --- |
| Config schema, ids, artifacts | `tests/unit/test_config_schema.py`, `test_artifacts_core.py` |
| Cohort, labels, tabular, LASSO, MLP | `tests/unit/test_data_*.py`, `test_tabular_branch.py` |
| Imaging 3D/2D, cache concurrency, boxes, masks, models | `tests/unit/test_imaging_*.py`, `test_masks_providers.py`, `test_models_*.py` |
| Splits, thresholds, fusion, train/validate (resume, rejection, frozen split, exclusions), summary | `tests/unit/test_protocol_*.py`, `test_reporting_summarize.py` |
| Legacy importer/exporter/checkpoints, prepare stage (fake NBIA/Synapse, synthetic DICOM) | `tests/unit/test_legacy_*.py`, `test_prepare_*.py` |
| Bash controller (fake `sbatch`/`python`/`module`) and controller↔CLI parity | `tests/unit/test_controller_*.py` → `tests/slurm/*.sh` |
| Parity with the reference repo | `tests/parity/*.py`, `tests/unit/test_data_legacy_parity.py` |
| Independent review (splits/leakage, mask geometry) | `tests/review/*.py` |
| Remaining modes, end to end through the CLI | `tests/e2e/test_modes_smoke.py` |

## 2. End-to-end acceptance runs (Bash controller, `--local`, CPU)

```bash
python -m mribreast make-synthetic --out runs/synthetic/data     # 48 patients, 50 studies
bash run_experiment.sh --local --train     --config configs/synthetic_cpu_3d.conf
bash run_experiment.sh --local --validate  --config configs/synthetic_cpu_3d.conf
bash run_experiment.sh --local --summarize --config configs/synthetic_cpu_3d.conf
bash run_experiment.sh --local --train     --config configs/synthetic_cpu_2d.conf
bash run_experiment.sh --local --validate  --config configs/synthetic_cpu_2d.conf
bash run_experiment.sh --local --summarize --config configs/synthetic_cpu_2d.conf
```

All six commands exited with code 0. The cohort audit included 44 studies and excluded 6: 4
`missing_oncotype_score` and 2 `fewer_than_2_unique_series`.

**3D run: image + tabular + late fusion.** Profile `duke_legacy_3d`, `resnet10`, 5 phases, training-only
annotation-box erasing, clinical + kinetic + morphology + heterogeneity features, LASSO, a
`xgboost|mlp` grid × α ∈ {0, 0.5, 1}. This gives 2 trainings × 3 folds and 6 evaluations.
Annotation coverage: 40 studies eligible, 6 unmatched, 4 ambiguous.

| rank | feature model | α | image AUC | tabular AUC | fusion AUC |
| --- | --- | --- | --- | --- | --- |
| 1 | xgboost | 0.5 | 0.715 | 0.750 | 0.796 |
| 2 | xgboost | 0 | 0.715 | 0.750 | 0.750 |
| 3 | mlp | 1 | 0.715 | 0.519 | 0.715 |

At α=1 fusion equals the image branch exactly, and at α=0 it equals the tabular branch
(checked per fold, tolerance 1e-12). The image branch is identical across the two trainings, as
expected: same seed, same data, and the image branch does not depend on the tabular model.

**2D run: mask-selected slices + external masks + tabular + fusion.** Profile `general`, `resnet18` 2D,
`slice_selection=mask_max_area`, `mask_mode` grid `roi_crop|mask_channel`, predicted masks from a
frozen external (synthetic) segmenter, `selector_preprocessing=fold_local`,
`mlp_early_stopping=grouped`, α ∈ {0.5, 1}.

The masks were really used. `mask_audit_summary.csv` shows 78 `ok`, 2 `missing` and 2 `empty`
masks; all four missing or empty ones fell back to the full image (`action_full_image`); 0 studies
were dropped. Results: image AUC 0.933 (`mask_channel`) and 0.846 (`roi_crop`).

**Other modes** (`tests/e2e/test_modes_smoke.py`, through `python -m mribreast`):
- historical image-only 3-class run with outer-fold checkpoint selection, flagged in the manifest;
- tabular-only baseline (MLP + LASSO);
- `post_minus_pre` subtraction + `fcn` + `selection_split=separate`;
- ready PNG/TIFF images with 3 images per study, `max_prob` aggregation, `foreground_only`, and
  `mask_missing_policy=drop`, with exclusions audited in `excluded_studies.csv`.

**Controller.** The 24 / 24 / 72 task counts of the legacy profile, the index mapping (identical to
the legacy controller on all 24 rows), frozen snapshots, the dry run having no side effects, and
`PYTHONNOUSERSITE` handling are covered by `tests/slurm/*.sh`, using fakes.

## 3. Comparison with the reference repository (same synthetic data or probabilities)

| Item | Result | Tolerance |
| --- | --- | --- |
| Cohort, row order, series tuples, binary and 3-class labels | identical | exact |
| Tabular preprocessing output, LASSO coefficients and report | identical | exact |
| Outer fold plan + inner calibration split (Duke-style ids) | identical | exact |
| Threshold selection, including ties | identical | exact |
| Fusion at 0 < α < 1 | identical | 1e-15 |
| Fusion at α ∈ {0, 1} | ≤ 1.1e-16 difference | 1e-15 (decision 14 in `migration.md`) |
| Binary metrics | identical | 1e-12 |
| MRI network inputs (`none`, `post_minus_pre`, `consecutive`) vs legacy `NiftiDataset` | match | atol 1e-4, rtol 1e-4 (float32) |
| Class weights / tabular sample weights | match | 1e-6 / 1e-12 |
| Checkpoint ranking, summary tables, ranking order, best JSON | identical | rtol 1e-12 |
| New evaluations exported to the legacy layout (`mribreast.legacy.exporter`) and summarised by the ported legacy summarizer | every historical column present (extras: `mlp_*` duplicates, paths); same ranking order as the new summarizer | — |
| DICOM→NIfTI vs the legacy SimpleITK path (synthetic oblique series) | voxels exact | affine 1e-4 mm |

Every intended difference is listed in `docs/migration.md` §7, each with its test.

## 4. Independent review (`tests/review/`)

The reviewer confirmed 5 findings:

1. **3D mask modes lost small lesions** (mask downsampled before ROI). Fixed: ROI on the native
   grid; `roi_crop` crops at native resolution.
2. **Pre-training audit ignored fold-trained masks.** Fixed: the audit runs per fold.
3. **Split validation checked patient ids in fold 1 only.** Fixed: every fold is checked.
4. **2D subtraction used two reference grids and two tolerances.** Fixed: one grid, one tolerance.
5. **Data-based label-leak check catches only exact copies.** Documented limitation; the
   name-based policy remains the primary control (`docs/data-and-tabular.md`).

All review tests pass now.

## 4b. Lesion segmentation with MRI-CORE (executed 2026-11-24/25)

`docs/segmentation-mri-core.md`. External repository `C:\code\mri_foundation` at
`0f4f452614013873f8bb58a1fd613dbe36b58aba`, weights `mri_foundation.pth` (sha256 prefix `0ca90aeba095`) and
`sam_vit_b_01ec64.pth`. Runs used a scratch venv = the environment above + `einops 0.8.2` +
`torchvision 0.24.1` (CPU), because the main environment has no `torchvision`. The checkout was unchanged
after every run (`git status --porcelain --untracked-files=all` empty, no `__pycache__`).

* Weight analysis: MRI-CORE = DINOv2 ViT-B/16 backbone only. Building it as the repo does takes the neck,
  prompt encoder, decoder and `pos_embed` from SAM. With the repo's forced `num_cls=1`, the decoder's mask
  tokens are random. Our loader reproduces the repo's `num_cls=3` build tensor for tensor
  (`test_loader_matches_the_repos_own_builder`).
* Zero-shot box prompts on **toy** 2D lesions (not MRI): MRI-CORE with SAM's decoder reached Dice 0.92–0.97
  (large lesions) and 0.69–0.86 (8–24 px lesions on 512²). SAM ViT-B scored similarly. MRI-CORE with
  `num_cls=1` scored 0.00–0.52.
* `tests/unit/test_segmentation_mri_core.py` in the scratch venv: **3 passed** (29 s). In the main
  environment these tests skip (no `torchvision`).
* Real-model CLI smoke: `prepare-data segment-mri-core --weights mri_core --device cpu --limit 2` on
  synthetic NIfTI (48×40×10, cohort built from the tables with `profile=general`). 2/2 segmented, exit 0.
  Masks cover 82–99% of each box (synthetic lesion = box) and 0% lies outside the clip region.
* Pipeline, CLI and manifest/audit integration with a fake segmenter: `tests/unit/test_segmentation.py`.
  End to end (segment → train → validate → summarize, 3D `roi_crop` and 2D `mask_max_area` +
  `mask_channel`): `tests/e2e/test_segmentation_e2e.py`.
* Full suite after these changes (2026-11-25, main environment,
  `MRI_BREAST_LEGACY_REPO=C:/code/mri_brest python -m pytest tests -q -p no:cacheprovider`):
  **428 passed, 0 failed, 3 skipped** (12 min 50 s). The 3 skips are the real-weight tests (no `torchvision`
  in the main environment), which passed in the scratch venv as listed above. The reference repository was
  unchanged afterwards (`git status --porcelain --ignored` empty).

Not verified: any real Duke slice (quality, axis convention of the prompts), GPU/Helios runs, Dice
against expert masks (MAMA-MIA masks are not imported yet), and MRI-CORE's pretraining overlap with Duke.

Helios job script (2026-11-25): `segment_mri_core.slurm` replaces the earlier `sbatch --wrap` recipe. That
recipe called `.venvs/<arch>/bin/python`, which does not exist when `AUTO_INSTALL_PYTHON_PACKAGES=true`
(the controller's env is `runtime-<hash>/`), and its `-o` directory was never created. Checked:
`tests/slurm/test_segment.sh` with fake sbatch/module/python (preflight, submission, env built once with
the module constraints, argv), and `bash segment_mri_core.slurm --local --config
configs/synthetic_cpu_3d.conf --output-dir <scratch> -- --device cpu --limit 2` with the real weights on
CPU (2/2 segmented). The real-weight tests also passed in the main environment after installing
`einops 0.8.2` + `torchvision 0.24.1` (3 passed). Not run on Helios: sbatch, `module load ML-bundle`, a
torchvision wheel that matches the module torch on aarch64, CUDA.

## 4c. Manuscript tables and figures (`python -m mribreast paper`, executed 2026-12-01)

`docs/article/figures-and-tables.md`. Same laptop environment as §1, plus matplotlib 3.10.7.

* `tests/unit/test_reporting_paper.py`: **17 passed** (15 on 2026-12-01, 2 added 2026-12-07). It covers AUC and DeLong against scikit-learn
  (with ties), paired DeLong symmetry, Benjamini–Hochberg, the cluster bootstrap keeping a patient's
  studies together, rule-out thresholds reaching their target, calibration slope (1 for a calibrated
  model, 1/3 for tripled logits), net benefit, *p*/CI formatting, flowchart counts, and Table 1. It
  also runs end to end on a real `train` → `validate` (α 0/0.5/1, patient unit), where the pooled
  Table 2 AUC equals `pooled_metrics` in `evaluation_manifest.json` to 1e-9. Other checks: identical
  output for the same seed, CLI errors, and deduplication of α variants.
* `paper` on the synthetic 3D acceptance evaluations (§2, 6 evaluations, reference
  `tr-887ae1982218/ev-a0.5`, 500 bootstrap resamples, about 10 s) and the synthetic 2D evaluations
  (4 evaluations, no reference): all tables and figures were written and inspected by eye.
* 2026-12-07: `--primary_comparison` across trainings and tabular names derived from `feature_groups`.
  The test trains a B1-like model (image + clinical/kinetic tabular, fused) and an A1-like
  clinical-only tabular model, each with 60 synthetic patients. Table 4 leads with the unadjusted
  primary row (n_common = 60), q is computed over the 3 secondary rows only, and Table 2 holds 4
  models with the right names. A missing branch is a CLI error. Figures 3–4 with the comparator
  curve were rendered and inspected; the Figure 4 legend was moved to one centred row block,
  because with 4 models the old panel-b legend covered the curves.
* Full non-slow suite (`pytest -m "not slow"`): 2026-12-01 **444 passed**, 12 deselected (8 min 26 s); 2026-12-07 after these changes **444 passed, 2 skipped**, 12 deselected (5 min 50 s). The 2 skips are `test_data_legacy_parity.py` asking for `MRI_BREAST_LEGACY_REPO`; they are unrelated to `paper`.
* 2026-12-07 (Helios login node): `paper` inside the summarize stage (`paper_*` summarize fields), run
  selectors (`k=v,k=v`), `experiment_id` labels set by `configs/campaign/base.conf`, and `source_data/`
  (Figure 3–4 numbers, cohort copies). Verified: `submit.sh --dry-run` and `run_experiment.sh --summarize
  --dry-run` on the campaign (argv carries the selectors; `experiment_id` reaches train/validate argv) and a
  Python syntax parse; all 6 `tests/slurm/test_*.sh` suites pass (run with a clean `env -i` environment:
  on Helios the login shell's Lmod `module` function shadows the test fake). **Not run:** the 3 new tests in `test_reporting_paper.py` and the rest of the suite.
  The login node only has Python 3.6, so they still need a run in a Python ≥ 3.10 environment.
* **Not verified:** any real Duke result, and the per-fold rule-out thresholds with realistic
  threshold-set sizes. The 3-class evaluations are skipped by design. The numbers above come from
  synthetic data and say nothing about the research question.

## 4d. Helios GH200 smoke run (real Duke data, executed 2026-12-08)

`configs/smoke/` (campaign B1 = 3D DenseNet121 and A1 = clinical xgboost, 1 epoch, 2 folds, alpha 0.5; separate
output roots under scratch, shared image cache). Jobs 27542513-27542518 and 27552612.

* Runtime environment: built on GH200 with ML-bundle (Python 3.11). The first attempt failed `pip check` on gaps
  in the module itself (botocore needs urllib3, torchvision needs requests) and on python-dateutil 4.0 pulled
  in by pandas. Fixed by adding `python-dateutil<3`, `urllib3`, `requests` to `PYTHON_PACKAGES` in every config.
* Cohort: 922 patients in the source, 661 without an Oncotype score, 2 with too few phases, 2 without a
  post-contrast phase; **257 included (159 RS ≤ 18, 98 RS > 18)**, all 257 with out-of-fold predictions.
* Train: A1 27 min (mostly environment build), B1 32 min incl. image cache (3.6 GB); B1 is ~2 min per epoch
  per fold.
* Validate: B1 first took 55 min because image inference ran on the CPU (`FittedImagePredictor` never moved
  the network to the GPU). Fixed in `models/image_branch.py`; re-validation (27552612) took 1 min 12 s. GPU
  and CPU predictions agree: max |Δp| 9.1e-5 (image), 4.6e-5 (fused), 0 (tabular); no decision changed;
  thresholds differ by ~1e-5.
* Summarize + `paper` (selectors, 200 bootstrap draws): 13 s; Tables 1-4, S1, S3, Figures 1, 3, 4, S3 and
  `source_data/` written, no warnings.
* pytest `-m "not slow"` in the runtime environment on a GH200 node: 383 passed, 54 skipped (legacy repo not
  set), 5 failed, all `test_controller_bash.py` suites: inside a Slurm job the real Lmod `module` and Slurm
  variables replace the test fakes. The same suites pass on the login node in a clean `env -i` shell.
* The smoke metrics were deliberately not read (2-fold, 1-epoch numbers say nothing, and the analysis plan
  is fixed before results).

## 4e. Frozen v1 Oncotype results (executed 2026-12-22, local PC)
`runs/campaign` (2,064 files, 56.6 MB: validation, summary, paper) archived to `runs/archive/oncotype_v1` and
`E:/mribreast_archive/oncotype_v1`; both verify intact (manifest SHA-256 `0fba1297…`); `runs/campaign/FROZEN`
written. Tests: `tests/unit/test_archive_frozen.py` (6), `tests/slurm/test_submit.sh` check 8. Campaign write roots
moved to `campaign_v2`. **Not done:** the same freeze on Helios and an archive of the v1 checkpoints on scratch
(`configs/campaign/README.md`, "Freezing v1 on Helios").

## 4f. Cache and memory review (executed 2026-12-22, local PC, synthetic data only)
Mask records no longer hold voxels (the cause of the C02/C03 200G requirement: every study's int64 mask stayed
in the item tables), native-grid crops load one phase at a time, cache schema 2 (uncompressed `.npz`, gzip
sources keyed by content, native grid not cached, lock fallback), MRI-CORE embeddings cached per study and
resumable, segmentation reuse requires the same box. Tests: `test_imaging_cache_memory.py` (14),
`test_mricore_memory.py` (8); full suite incl. slow e2e: 637 passed, 2 skipped, 2 xfailed, 1 failed (pre-existing
`test_probabilities_are_float64_and_do_not_saturate`). **Not verified:** RAM on Helios (C02/C03 now 48G, segmentation
and embedding 16G are estimates; check `sacct MaxRSS`); the existing `$SCRATCH/duke/prepared` cache is rebuilt
once under schema 2 (run `--prepare` before the campaign).

## 4g. Duke box convention fixed (executed 2026-12-22, local PC, synthetic DICOM only)
`box_convention=tcia` (default): 1-based on every axis, slice flip from the converter sidecar; `legacy` keeps the
v1 reading. Tests: `test_box_axis_convention.py` (14; the former strict xfails X02/X04 now pass, X02b/X04b show the
v1 error), `test_box_convention_identity.py` (2); synthetic data now follows the Duke convention with ~1/4 flipped
patients, so every box test and e2e run exercises the flip. **Not verified:** real Duke NIfTI on Helios (sidecar
presence; re-run the conversion to restore missing ones) and the box check against our own NIfTI.

## 4h. External cohorts: acquisition flow (executed 2026-12-22, local PC, no image downloaded)

`prepare_external.slurm` + `python -m mribreast.prepare.external` (`docs/slurm.md` "External cohorts",
contract `docs/datasets/external-contract.md`). **Verified locally:**

* `tests/unit/test_prepare_external.py` (synthetic tables, fake HTTP/Synapse/NBIA clients): file-list
  validation, sha256 / row-count verification, resumable atomic fetch, `$SYNAPSE` only from the environment,
  selection -> download list per dataset, `external-check` failing on a hand-added series, sharded download,
  cohort tables and their contract validation.
* `tests/slurm/test_prepare_external.sh` (fake Slurm/Python): stage chain, `FROM_STAGE`, CPU account, token
  stripped from `sbatch`, exact Python argv of every stage.
* The committed sha256 of all 17 sha-verified entries in `configs/datasets/*.files.csv` match the local copies
  (`external-fetch --dry_run` over copies in a scratch folder: all `present`); TCIA URLs answered HEAD with the
  same `Content-Length` (2026-12-22).
* `external-select` on the real non-image metadata (scratch copy, aggregates only): I-SPY2 full 982 patients /
  1,964 series / 134.9 GB, pilot 100 / 200 / 14.9 GB; TCGA 91 / 287 / 16.1 GB; Duke 261 patients / 1,380 series /
  101.5 GB (profile general:4 = 1,028 series, D01 legacy:5 = 1,303). Same numbers as the dataset docs.

**Not verified:** any run on Helios (login-node fetch, compute-node internet, Synapse download of masks and
images, real conversion, real `cohort.csv`); the MAMA-MIA anonymous image listing (`synapse-list`, not fetched
here); `external-cohort` on real converter outputs.

## 4i. External cohorts, use side (executed 2026-12-22, local PC, synthetic data only)

`validate --external_cohort_file` (docs/protocol.md §9), `ExternalCohortSource` (docs/data-and-tabular.md §8) and the
header geometry audit (docs/imaging.md §9). Verified on synthetic data only:

* `tests/unit/test_external_cohort.py` (18): contract validation (every listed violation), phase keys as NIfTI names, phase rule and audit,
  `oncotype_score` dropped, orientation/missing-file/phase-grid audit.
* `tests/unit/test_external_eval.py` (9, fake branches): artifact layout and ids, Duke thresholds reused, no refit,
  exclusions (Duke patient overlap, orientation, short study) audited, fold ensemble = mean of folds, surrogate
  metrics, idempotent rerun, Duke evaluation required first, summarize keeps `ext-*` out of the ranking, `paper`
  writes `tableS_external_check`.
* `tests/unit/test_external_config.py` (9): `train_id`/`eval_id` of the default, a box and an α=1/patient
  configuration equal the values computed with the code before the change (git `22279a9`); combination rules.
* `tests/e2e/test_external_check.py`: real CLI and real image branch (fcn, 1 epoch, 16x16x8) train → validate →
  external check → summarize → paper, ~25 s on CPU (not marked slow); the mask variant
  (`mask_provider=local_files` with the cohort's `masks_manifest.csv`) is marked slow and passed once (~24 s).
* Controller: `test_controller_cli_parity.py` + `test_controller_bash.py` (46) pass with the new fields; a dry run
  of `synthetic_cpu_3d.conf` with `VALIDATE_GRID[external_cohort_file]` over two cohorts emits the new keys.

* Full suite `pytest -m "not slow"`: 707 passed, 2 skipped, 1 failed (the known, pre-existing `test_models_image_branch.py::test_probabilities_are_float64_and_do_not_saturate`).

**Not verified:** any real external cohort (no `cohort.csv` from the acquisition side exists yet), Helios, the
real axis codes of converted TCGA/I-SPY2 series against Duke (how many studies `orientation_mismatch` excludes),
and the runtime of reading every Duke training header for the orientation reference.

## 4j. External cohorts: integration (executed 2026-12-22, local PC, synthetic data only)
`test_external_contract_roundtrip.py`: cohorts written by the I-SPY2, TCGA and MAMA-MIA builders pass the use
side's `validate_cohort_frame` unchanged. Orientation: the external check excludes studies whose axis codes differ
from the Duke training series, and I-SPY2/TCGA DCE are mostly sagittal, so the cohort stage now runs
`external-reorient` (default `LPS`, our converter's output for an axial series) on `nifti/` and `masks/`:
axis permutation/flip only, voxel values and scanner positions unchanged (test with a sagittal volume and mask).
**Not verified:** that the real Duke series are `LPS` (the geometry audit of the external check reports it on
Helios), real external data, and phase timing across cohorts.

## 4k. One entry point `pipeline.sh` (executed 2026-12-22, local PC, fake Slurm only)
`tests/slurm/test_pipeline.sh` (10 checks) runs `pipeline.sh` in a mirror of the project whose Helios scratch path is
replaced by a temporary directory, so the real campaign configs, `configs/campaign/submit.sh`,
`prepare_external.slurm`, `segment_mri_core.slurm` and the controller run unmodified against fake
`sbatch`/`squeue`/`sacct`/`python`/`module`. Checked: plan stage order with nothing submitted, run or written; a missing
MRI-CORE checkpoint blocks `submit` before anything starts; the dependency of every job (Duke convert -> MRI-CORE,
warm-up; warm-up (+ embeddings / masks) -> each campaign train; B01 validation + cohort jobs -> external check ->
final summarize); resume with queued jobs (nothing submitted twice) and with finished outputs (every stage skipped);
`--from`/`--only`/`--runs`; read-only `status` with a failed job from `sacct`; `data/duke/nifti` not managed by the
pipeline refused; login-node Python limited to `external-fetch` (+ select/check/download with `COMPUTE_INTERNET=0`
or MAMA-MIA); MAMA-MIA skipped without `$SYNAPSE`, and with it the token never in an argument, a job environment,
the job record or a generated config. `bash pipeline.sh plan` also ran against the real checkout (dry run only).
**Not verified:** anything on Helios: the login-node downloads, compute-node package installs, the real job chain,
`squeue`/`sacct` output formats beyond the fakes, and the `git clone`/SAM download.

## 4l. Manuscript figures and tables after the box fix (executed 2026-12-22, local PC, synthetic data only)
`docs/article/figures-and-tables.md` (map with main/ESM slot and status per item). **Regenerated:** Figure 2
(`docs/article/figures/make_fig2.py`, schematic; panel b still the synthetic phantom): Duke + external cohorts,
preparation with the tcia box reading and reorientation, nested CV, external check. `--workbook_box` converts a
workbook row with the pipeline's own `to_array_box`. **New:** ESM Table S5 datasets (`docs/article/tables/
tableS5_datasets.*`, numbers from `docs/datasets/*.md`), ESM Fig. S4 `figS4_external_check` (forest of the
external-check AUCs). **Changed in `paper`:** Table S4 (`tableS_external_check`, file name kept) now lists every
external check with a `Role` column (before: only the main runs' trainings, which dropped B11), and integer
`Positive`. Table S1 names fused rows `Fused (α = …)` and has a `box_convention` column. Runs that read boxes with
the old convention, directly or through MRI-CORE embeddings/masks, get a warning and a Table S1 footnote (checked
read-only on the v1 archive: 22 of 28 α = 0.5 evaluations flagged; not flagged: A01, A03 without MRI-CORE, B06 box_mode=none, C01). Table 5's "This study" row was emptied, because the v1
numbers are superseded. No other numeric output or file name changed. Tests: `pytest tests/unit -k "paper or
report or summar"` and `tests/unit/test_external_eval.py` (new: box-reading warning, α names, roles, Fig. S4
rows, Figure 2 workbook-box conversion incl. a descending series). **Not verified:** any v2 or real external
output. Every Duke number in the manuscript must come from `runs/campaign_v2`.

## 4m. Campaign v2 configurations reviewed (executed 2026-12-22, local PC, controller dry runs only)
`configs/campaign/README.md` "v2 review": all 30 v1 configurations kept, 8 phase-2 seed runs added
(`A09_seeds_clinical`, `B18_seeds_reference`, `B20_seeds_resnet10`, `B22_seeds_lambda`); `base.conf` sets
`box_convention=tcia` explicitly, `SUMMARIZE[paper_labels]`, `EXTCHECK_RUNS` (default of `pipeline.sh --runs`: B1 +
B11) and new MRI-CORE output paths (`data/duke/mricore_v2/`, `$SCRATCH/segmentation/mri_core_v2/`), which
`submit.sh` now reads from `base.conf` (it hard-coded the v1 paths, so v1's pre-fix embeddings/masks would have
been reused for A03/C02/C03, and a re-run would have overwritten v1's inputs). Checked: `run_experiment.sh --train
--dry-run --show-config` passes for all 23 run files (38 training rows, `box_convention tcia` everywhere);
`--validate --dry-run` for B18; `submit.sh --dry-run` on the new files (submits the embeddings to the v2 path although
the v1 file exists); `pipeline.sh plan --only extcheck` lists B01 and B11; a v1 wrapper (`TRAIN[box_convention]=legacy`,
roots renamed) passes the dry run; eval ids of the current code equal v1's (`ev-a0.5-c3524c12`);
`tests/slurm/test_pipeline.sh` 10/10 (updated for the v2 MRI-CORE paths and the two default external checks);
`tests/unit/test_controller_cli_parity.py` + `tests/unit/test_controller_bash.py`: 48 passed (7 min).
**Not verified:** that v1 train ids are reproduced from real data (the `image_root` listing now includes the
converter sidecars), anything on Helios, and the GPU-hour estimate (from the smoke run only).

## 4n. Multi-target stage 1 (executed 2026-12-22, local PC, synthetic data only)
Target registry (`data/targets.tsv`, `data/targets.py`), `target`/`split_scheme` fields, predictor policy v2,
master split, per-target summaries / Table S6, external validation per target, `configs/targets/` (W1) and the
`pipeline.sh` stage `targets` (docs/research/multi-target-design.md "Implementation status"). Passed, run one file at
a time: `tests/unit/test_targets.py` 35, `test_predictor_policy_v2.py` 31, `test_master_split.py` 3,
`test_external_target.py` 2, `test_identity_stability.py` 34 (all 214 shipped Oncotype tasks keep the train/eval ids
pinned before the change), `test_controller_cli_parity.py -k T0` 20 (the five targets run files),
`test_external_eval.py` + `test_external_config.py` 19, `test_reporting_paper.py` + `test_reporting_summarize.py` +
`test_external_eval.py` 39, `tests/e2e/test_targets_e2e.py` 4 (er_pos and grade3, tabular, CLI train -> validate ->
summarize -> paper, master split shared by both targets), `bash tests/slurm/test_pipeline.sh` 10/10 (9 stages, 30
jobs). The synthetic workbook was compared with the previous generator for two seeds: only the planted target
columns differ; every other table and the returned studies/patients are identical. Controller dry runs pass for all
`configs/targets/T*.conf`. **Not completed:** the full `pytest -m "not slow"` run was stopped by the session at about
20 % because the PC ran low on memory (no failure up to then), and `tests/unit/test_controller_bash.py` was not run
as a whole; both must be re-run. **Not verified:** the header patterns and codings on the real workbook (G0
inventory), any count of the real cohort, anything on Helios, the GPU-hour estimate (scaled from B1, not measured).

## 4o. Pooled cohort source, P1 (executed 2026-12-23, local PC, synthetic tables only)

`data/pooled.py` (`PooledCohortSource`, `cohort_profile=pooled`) builds one table from our Duke source, the MAMA-MIA
collections ISPY1, ISPY2 and NACT (MAMA-MIA DUKE rows are never used) and TCIA I-SPY2/ACRIN-6698, deduplicated by
canonical patient key. TCGA rows are flagged `cohort_role=external_test`. `cli.build_cohort` drops them until a split
that honours roles exists (P4). The contracts gain the optional `collection`, `collection_group` and `cohort_role`
(`CohortTable.default_collection`). New registry targets: `pcr_pooled`, `pcr_pooled_strict`, `tn_hr`, `subtype4_hr`.
New v2 policy profile: `pooled`.

Verified:

* `tests/unit/test_data_pooled.py` (39 tests) and `tests/review/test_review_pooled_leakage.py` (22 tests) pass. They
  cover unique canonical keys (TC-P-01), deduplication, label harmonisation per collection, the Duke ypT0/is vs ypT0
  flip on a synthetic workbook, TCGA never appearing in a split plan, and no collection or site column in any
  predictor matrix.
* All identity pins are unchanged: `test_identity_stability`, `test_targets::test_pinned_target_ids`,
  `test_controller_cli_parity` and `test_argv.sh`.
* A regression set of 253 targeted tests passes.

Open limits:

* Nothing has run on real Duke, MAMA-MIA, I-SPY2 or TCGA tables. The canonical-key patterns for real ISPY1/NACT ids,
  the Duke pCR coding text and the 12-case flip count are checked only against the design docs and synthetic data.
* The image branch still reads a single `image_root` and mask manifest (P5).
* The pooled predictors are age, HR and HER2 only. ER and PR are left out because ISPY2 lacks them, so their
  missingness would encode the collection.

## 4p. Pooled image preparation, P2 (executed 2026-12-23, local PC, unit tests and fake Slurm only)

Time-based phase selection with an index fallback: `prepare/phases.py`, command `pooled-phases`, rule
`pooled-phases-v1`.

Verified:

* 26 unit tests pass. They cover axial ISPY2/Duke and sagittal ISPY1/NACT timings, ties, the midnight wrap and
  missing, mismatched or non-increasing times. They also check the records, audit and summary written from
  synthetic MAMA-MIA, TCGA and Duke inputs.
* Tested on synthetic data and tiny synthetic DICOM:
  * MAMA-MIA filtering: DUKE images are never fetched or converted.
  * The Duke full-cohort selection (`configs/datasets/duke_full.selection.csv`, `cohort=all`).
  * The converter's sidecar acquisition time, including backfill on a re-run.
* `pipeline.sh` stage `pooled_data` and `prepare_mama_mia.slurm STAGE=phases`, checked with fake Slurm:
  * results: `test_pipeline.sh` 12/12, `test_prepare_mama_mia.sh` 7/7, `test_prepare_external.sh` 9/9,
    `test_controller_bash.py` 13 passed;
  * covered: stage order, dependencies, resume, the Synapse token never in a job or argv, and `POOLED_DUKE_FULL=0`.
* The rule was applied to the local MAMA-MIA clinical table (aggregate counts only, no image read). The counts are in
  `docs/imaging.md` §9b.

Open limits:

* Nothing ran on Helios, and no image was downloaded or converted.
* Unverified: the Duke full-cohort download (about 350 GB of DICOM), DICOM acquisition times on real Duke and TCGA
  series, and the CPU partition and account.

## 4q. Leave-one-collection-out splits, P4 (executed 2026-12-23, local PC, synthetic data only)

`split_scheme=leave_collection_out` (pooled only) makes one outer fold per development collection group: DUKE, ISPY2
and UCSF_SAGITTAL. The held-out group is used for outer_eval only. Inside the training groups, the fit, calibration,
selection and threshold roles come from a patient-level StratifiedKFold stratified by collection × label. Plain
sklearn StratifiedGroupKFold balanced small strata badly here.

Rules:

* `selection_split=outer` is rejected.
* At least 2 collection groups are required.
* TCGA (`external_test`) is never in a fold or role.

LOCO plans carry `collection`, `collection_group` and `held_out_group`, so `split_hash` covers the collection
assignment. A new train field, `collection_filter`, runs internal CV on a subset of collection groups (gates G-init
and G-HR). It enters identity only when set.

Verified:

* `tests/unit/test_protocol_loco.py`: 20 tests, including a fake train/validate/resume/ArtifactMismatch cycle.
* LOCO leakage tests in `tests/review/test_review_pooled_leakage.py` pass.
* Pre-existing split, identity and controller tests pass (303 targeted tests plus `test_argv.sh`). Existing ids are
  unchanged.

Open limits:

* Nothing has run on real data or on Helios.
* There is no "final model on all development collections" split yet, which the single TCGA application needs
  (P6/P7).
* `per_run` combined with `collection_filter` stratifies its outer folds by label only.

## 4r. Pooled lesion segmentation S0–S3, P3 (executed 2026-12-23, local PC, synthetic data and fake Slurm only)

New `prepare-data` commands in `prepare/segmentation/`:

* `pooled-seg-items` collects the expert masks, maps the MAMA-MIA Duke masks onto our grid and builds a slice cache.
* `pooled-seg-train` fine-tunes MRI-CORE. Adapters in blocks 0, 1, 10 and 11, the SAM prompt encoder and the decoder
  are trained. It runs 4 leave-one-collection-out folds plus a `final` model.
* `pooled-seg-eval` compares zero-shot MRI-CORE, plain SAM, the fine-tuned models and nnU-Net files, and writes
  ESM S4 and gate G-S.
* `pooled-seg-predict` runs the final model on Duke studies without an expert mask, with QC flags and a 30-case sheet.
* `pooled-seg-unify` writes one mask manifest over all collections.

`segment_mri_core.slurm` gets `STAGE=train|eval|predict`; without it, the default job is unchanged. `pipeline.sh`
gets a `pooled_seg` stage between `pooled_data` and `extcheck`.

Verified:

* Segmentation unit tests: 39 passed.
* One real-weight adapter-loading test passed. It found and fixed a bug in the MRI-CORE coverage check, which
  rejected adapter tensors.
* `test_segmentation_mri_core` and `test_mricore_memory` pass.
* `test_segment.sh` 9/9 and `test_pipeline.sh` 14/14.
* The `test_controller_bash` LF and cluster-path checks pass.

Open limits:

* Nothing has run on Helios or on any real image.
* Not verified: the Duke world-coordinate mapping on real data, the TCGA `.les` lesion convention, training
  convergence, runtimes and memory (the Slurm resources are estimates).
* Gate G-S was evaluated on 2026-12-30: median Dice 0.830 on held-out Duke. The original rule failed on its nnU-Net
  comparison; the user then made that comparison report-only (analysis plan, *Amendments*).
* The MAMA-MIA nnU-Net was trained on MAMA-MIA cases, so as a comparator it is in-sample and optimistic.
* P5 still needs a `mask_kind` choice that accepts mixed expert and predicted masks in one manifest.

## 4s. Pooled feature extraction, P5b (executed 2026-12-23, local PC, synthetic data and fake Slurm only)

`mricore-embed --roi mask` computes frozen MRI-CORE embeddings of the lesion mask, and `prepare-data radiomics`
computes PyRadiomics features (`docs/radiomics.md`). Both cover the pre, early and late phases and the enhancement
map in every collection. `pooled_features.slurm` and the `pipeline.sh` stage `pooled_features` run them after
`pooled_seg`.

Verified:

* Targeted unit tests: 78 passed, 1 skipped (PyRadiomics is not installed on this PC). A fake encoder and a fake
  extractor were used. The Duke box mode of `mricore-embed` keeps its cache key.
* `test_pooled_features.sh` 3/3 and `test_pipeline.sh` 17/17.

Open limits:

* Not verified: real PyRadiomics (whether it accepts the parameter file, and its build on Helios), pooled extraction
  with real MRI-CORE weights, real images, Slurm resources and run times.
* MRI-CORE inputs are scaled per phase since 2026-12-30 (user): with the pre-contrast percentiles, 9 %, 99 % and 70 % of
  the lesion voxels of three Duke studies saturated in the early phase. Both papers report this.
* TCGA studies get no features until their lesion masks are supplied (`TCGA_MASK_MANIFEST`).
* Nothing here stops training on predicted Duke masks before gate G-S passes.
* R1-juno is not implemented. It was dropped from the plan on 2026-12-23.

## 4t. Pooled training and models, P5a (executed 2026-12-23, local PC, CPU, synthetic data only)

Adds the pooled 4-channel lesion-crop input, the multi-task models (3D, 2D, segmentation head, MRI-CORE adapter, MLP,
logistic) with label masking, balanced sampling, the 5-seed ensemble with per-seed resume, alpha chosen on inner
rows (`fusion_alpha_selection=inner`), the T0 and AGE baselines, and `split_scheme=final` for the single TCGA test.

Verified:

* Identity, controller parity, schema, protocol, pooled data and review tests: 334 passed. Existing ids are unchanged.
* Masks, tabular and reporting: 91 passed.
* Imaging, external and network tests: 67 passed, 1 failed. The failure is the known
  `test_probabilities_are_float64_and_do_not_saturate`.
* Pooled input, model, protocol, review and feature tests: 89 passed, 1 skipped (PyRadiomics not installed).
* 3 slow end-to-end CLI runs passed.
* The leakage tests confirm that no label of a held-out, selection, threshold or TCGA patient reaches any head, and
  that alpha does not depend on the outer fold.
* A column-name bug from P5b was fixed: `10Percentile` and `90Percentile` were rejected, which would have failed every
  real radiomics extraction. Two regression tests cover it.

Open limits:

* Not verified: real images, published MedicalNet, SAM or MRI-CORE weights in training, GPU memory and run time,
  Slurm runs, and the full test suite.
* Inner alpha uses one inner holdout (the threshold rows), not a full inner CV. With `selection_split=shared` those
  rows also chose the checkpoint, so pooled runs should use `separate`.
* Missing: probability recalibration, training on one collection and testing on the others (R1-single), the Duke
  box-crop sensitivity analysis for pooled runs, and R1-juno.

## 4u. Pooled protocol options, P5c (executed 2026-12-23, local PC, CPU, synthetic data only)

Three opt-in options:

* `recalibration=platt`: logistic recalibration per fold, fitted on inner rows only. Order: seed mean, alpha and
  fusion on raw probabilities, recalibration, thresholds.
* `loco_train_groups`: trains on a subset of the collections and tests on the same held-out patients as the pooled
  runs (R1-single).
* `duke_lesion_source=annotation_box`: centres the Duke crops on the annotation box (sensitivity analysis).

Verified:

* 624 targeted tests passed, 1 skipped (PyRadiomics not installed), including leakage, tampered-plan, resume and
  end-to-end CLI tests.
* Ten earlier id pairs and all shipped-config ids are unchanged.

Open limits:

* Not verified: real images, the real Duke box workbook with this option, GPU or Helios runs, and the full test suite.
* Recalibration carries the prevalence of the training collections, so calibration in a held-out collection is not
  guaranteed. It is rejected for the multiclass target `subtype4_hr`.
* A single-collection model also has fewer training patients, so that comparison shows the effect of adding
  collections, not of diversity at equal sample size.
* `split_scheme=final` is evaluated once, so `recalibration` must be decided before that run.

## 4v. Pooled reporting, P6 (executed 2026-12-23, local PC, CPU, synthetic data only)

`paper --study pcr|receptor --journal radiology-ai|eur-radiol` covers every slot of `docs/research/pooled-design.md`
§6b. A slot without its input is reported as incomplete, pending or manual, with the reason.

Verified:

* Slots and source data, the primary test against the plan text and a recomputed DeLong, no merging of held-out
  collections, a hand-computed DerSimonian–Laird example, refusal of v1 Oncotype results, no patient ids in public
  outputs, and Grad-CAM on tiny trained networks.
* The Oncotype `paper` text output is byte-identical (figures are compared by file name only).

Open limits:

* Not verified: real data, real checkpoints, Helios, and the real Duke workbook's acquisition columns.
* Pending even with all runs: the I-SPY2 treatment arm in the baseline, slice thickness outside Duke,
  training hardware, and the nnU-Net rows of ESM S4. Every q value is marked provisional while any pre-specified test is
  pending. (R1-juno was one of them until it was dropped from the plan on 2026-12-23.)
* By hand: Table 5, graphical abstract, final case choice, and checklist page numbers.
* `private/case_key_DO_NOT_PUBLISH.csv` maps case codes to patient ids. It is git-ignored and must not be submitted.

## 4w. Pooled campaign and submission guard, P7 (executed 2026-12-23, local PC, synthetic data and fake Slurm only)

`configs/pooled/` holds 48 run files in four tiers (gates, primary, secondary, optional), the gate tool `gates.py`,
the guard `guard.sh` and `submit.sh`. `pipeline.sh` gets a `pooled` stage. Except for the gate runs, nothing is
submitted while the analysis plan is a draft or a required gate is missing or failed. TCGA runs also need
`POOLED_FINAL=1`.

Verified:

* 272 targeted Python tests passed, 1 skipped: run files, gates, reporting, protocol, phases, identities and
  controller parity.
* Bash with fake Slurm: `test_pipeline.sh` 19, `test_pooled_campaign.sh` 6, `test_prepare_mama_mia.sh` 7.
* Synthetic CPU runs of P01, P03, S03 and G01 at reduced size.

Two bugs in earlier tasks were fixed:

* Nothing wrote a MAMA-MIA `cohort.csv` containing ISPY2, so the pooled runs could not have loaded it.
  `pooled-phases` now writes it.
* ER+ and PR+ were listed as tests on ISPY2, which records neither. They are now left out (45 secondary tests in
  paper B, 52 in paper A).

Open limits:

* Not verified: any Helios job, real images, published MedicalNet, SAM or MRI-CORE weights, GPU memory, run time, and
  the MedicalNet licence page.
* The GPU hours are estimates: 166 for gates, primary and secondary, plus 35–70 for segmentation and embeddings, and
  about 1,196 more for the optional tier. The full pre-specified list does not fit the approved budget.
* Undecided: the budget cut, the G-R3 rule, the five outer seeds, and the I-SPY2 treatment-arm baseline (not
  implemented).

## 4x. Pooled documentation, P9 (executed 2026-12-23, local PC)

`docs/pooled-runbook.md` is the step-by-step guide for Helios. The pooled docs were checked against the code by
reading, plus `pipeline.sh plan` and `status` and `submit.sh --list` run locally, and a script check of links and
paths. The runbook's cluster commands have not been run.

Known code gaps found by this review, still open:

* No command turns the TCGA `.les` files into a mask manifest, so the TCGA runs cannot finish yet.
* `submit.sh` matches finished runs by `experiment_id` only, so it does not notice changed inputs.
* The 400 GPU-h limit is not enforced yet.
* The R3 study runs are estimated at 52.5 h each, over the 48 h job limit.
* A validation job can stay pending after a failed training.

## 4y. Pooled tests across the tasks, P8 (executed 2026-12-23, local PC, CPU, synthetic data only)

`make-synthetic --pooled {all,receptor,stratum,site,none}` writes a tiny multi-collection release and prepares it with
the real pooled commands. The segmenter, the MRI-CORE encoder and PyRadiomics are stand-ins.

Verified:

* Eleven run kinds were trained and validated from those files, and `paper --study` read them for both papers.
* With a site effect only, held-out AUC stayed near 0.5 while the collection probe exceeded 0.98. Planted stratum and
  receptor signals were recovered. No-signal data gave no significant primary result.
* Corrupting all held-out labels changed no fitted artifact in any tested model family.
* The pooled run ids are pinned; the Oncotype and target pins are unchanged.
* The known failing test `test_probabilities_are_float64_and_do_not_saturate` passes. Its fake network lacked `.to()`;
  the product code was correct.

Bugs fixed: paper B lost the TCGA patient characteristics; frozen-feature runs did not record which cohorts trained the
segmenter; ESM S8 listed image-network settings for R1-mt.

The network recovery test failed with its first settings (held-out AUC 1.00, 0.63, 0.44) and passed after its cohort
size, learning rate and batch size were changed. One fold had collapsed, and one had kept its epoch 0 checkpoint because
the selection AUC was tied.

Open limits:

* Not verified: real data, real segmentation and encoder weights in this chain, GPU, Helios, and the full suite in one
  run.
* Checkpoint selection keeps the earliest epoch when the selection AUC ties.
* For a Duke patient with two studies, the expert mask is mapped to the last study without checking its series id.
* Real `train_id`s depend on absolute data paths, through `phase_records.csv` and the mask manifest. Moving the data on
  Helios would change them.

## 4z. One model for all targets, budget limit and gap fixes, P7b (executed 2026-12-23, local PC, synthetic data only)

* `eval_head` evaluates every head of one multi-task training. The TN run (P02) also supplies HR, HER2, ER, PR and
  subtype, so 19 separate run files were deleted.
* `configs/pooled/budget.sh` keeps a ledger of GPU hours and refuses to pass 400. The planned runs, segmentation,
  embeddings and a 40 h reserve come to 374.4 GPU-h (estimates). Another 677 GPU-h of runs are deferred.
* The I-SPY2 treatment-arm side analysis (`paper --ispy2_clinical_file`), and `tcga-les-check` and `tcga-les-convert`
  for the TCGA lesion masks.
* Changed inputs and stuck validation jobs are reported, long trainings are chained over the 48 h limit, smoke
  segmentation folds do not count as finished, and Duke expert masks are matched by series uid.
* `checkpoint_tie_break=val_loss` for the pooled runs. The default is unchanged.

Verified:

* The targeted unit, review and Bash suites and the pooled end-to-end tests pass, in batches. Afterwards, 133 identity,
  target, head, config and external tests and the 45 legacy parity tests were run separately and pass.
* Flipping every held-out label of a head changes no probability or calibration prediction in all three split schemes.
* Ids outside the pooled study are unchanged. The pooled image ids changed because of the tie rule; no pooled run exists
  yet.

Open limits:

* Not verified: Helios, real images, real `.les` files (their coordinate convention is still unknown), the real I-SPY2
  clinical table, and measured GPU time. The full suite was not run in one go.
* Heads other than the main target use checkpoints selected on the main target, which may cost them performance.
* Until the deferred runs exist or leave the plan, their rows stay pending and the q values provisional.

## 4aa. Workflow viewer, P10 (executed 2026-12-23, local PC)

The viewer shows the pooled pipeline (12 stages, four gates, plan guard, TCGA last), the use of each collection, the 29
pooled run files with estimated GPU hours, models, open decisions and task status. It shows no pooled result.

Verified: `sync_data.py --check` and `node --check` pass. Headless Edge loaded 19 views in light and dark at 1440 and
420 px without console errors. After the last CSS fix only 4 of the 19 views were loaded again. One label in the
Results tab is 15 px too wide.

Papers, tasks and models in `workflow-viewer/pooled.js` are written by hand and must be kept in step with the docs.

## 4ab. Helios preflight fixes (executed 2026-12-23, Helios login node, synthetic data and fake Slurm only)

* Login-node environments of `prepare_external.slurm` and `prepare_mama_mia.slurm` were built for real with
  `Python/3.11.5` on x86_64, and their download commands start. No image was downloaded.
* Duke in batches: `test_prepare_duke_batches.py` 13 passed (DICOM kept for reversed, changed, truncated or unmarked
  series; links never followed; storage limits), `test_pipeline.sh` 21/21, `test_prepare_external.sh` 9/9. The storage
  check read the real `hpc-fs` quota.
* `test_runtime.sh` failed on Helios in most runs (`both tasks ran: 1 != 2`): a race in the fake Python's call counter, not
  in the runtime. Fixed; 12 consecutive runs passed.
* Segmentation memory: job 27552666 (257 studies) peaked at MaxRSS 17,275,840K, so `segment` and `predict` ask for 32G.
  The cause of the peak is not identified and `predict` has not run on Helios. This replaces the 16G estimate in §4f.
* The Synapse client's cache lies beside the download destination on scratch, not in home. No real download was run.
* Completeness (`prepare/completeness.py`, `configs/pooled/guard.sh`, `pipeline.sh approve`): every selected study is
  included, listed with a reason, or missing. Synthetic data and fake Slurm only: `test_prepare_completeness.py`,
  `test_pipeline.sh`, `test_pooled_campaign.sh`. The real Duke digest holds 922 patients, 20 without usable phases.
  The published MAMA-MIA phase count is read from `acquisition_times`; it was not compared with real files.
* x86_64: `imaging/volume.py` imports PyTorch only where it computes; the MAMA-MIA conversion tests pass in the real
  `mama-mia-v1` environment, which has no PyTorch. PyRadiomics 3.0.1 was built and imported on the login node.
* Repeated draws in balanced batches: the `light` augmentation is seeded with (seed, epoch, item, draw), so repeats of a
  study within an epoch differ. First draws, patient choice and train_ids are unchanged; only the git sha in
  `train_manifest.json` records the rule. CPU and synthetic data only (`test_pooled_draw_augmentation.py`).
* Pooled crop warm-up (`configs/pooled/submit.sh`) and thread-safe mask cache: unit tests, synthetic CPU data and fake Slurm
  only (`test_mask_cache_threads.py`, `test_pooled_warmup.py`, `test_pooled_campaign.sh`). Planned total 381.9 GPU-h.
* `test_mricore_memory.py::test_item_table_memory_does_not_grow_with_cohort[mask_channel-mask_all]` fails when the whole file
  runs on the login node, also before these changes, and passes alone; cause not examined.
* Native slices/crops cached for 2D, `roi_crop` and `dual_stream` (`imaging/native_cache.py`): bit-identical to the uncached
  path in unit tests and on one real Duke study (2D, 2 phases). Not run on the cluster: C03 epoch time and disk use
  (estimate ~24 GB, ~16,000 files for the campaign) are to be measured.
* MedicalNet ResNet18 weights (source and SHA-256: `configs/pooled/README.md`): `load_medicalnet` filled all 102 tensors, none
  unused, and a random 4-channel 96³ volume gives finite outputs. CPU only; no training.
* Duke box slice order from `InstanceNumber`: six real TCIA series downloaded, converted, verified and read by
  `annotation_coverage` on the login node; 40 random patients checked from single DICOM headers (`docs/imaging.md` §4).
  Agreement with the Duke expert masks in 22 patients, after mirroring the masks' slice axis. Open: the full cohort after
  the new conversion, and whether the Synapse copy of the expert masks is mirrored as the Lite copy is.
* Slice direction of Duke expert masks from the annotation box (`orient_by_box`): synthetic masks, plus the lesion boxes of
  22 real masks on our NIfTI. No real mask file has been mapped yet.
* Limits: starting `segment_mri_core.slurm` or `pooled_features.slurm` by hand skips the completeness check; study runs
  never do. The full Python suite (unit, parity, review, e2e)
  ran on the login node in chunks (2 CPUs, 6 GB per user), CPU only: 1,321 passed, 69 skipped, 10 not passing (8 from
  synthetic TCGA data without `series_uid`, 2 from an int8 overflow in a test under NumPy 2). All 10 were fixed and pass.
* Open: no real batch was downloaded, converted or deleted, and no job ran on an x86_64 CPU node.

### Fixes of the final validation (2026-12-24, branch `fix/final-validation`)

* Full suite on commit `ee21955`, Helios login node, CPU only, in 16 chunks: 1,428 passed, 11 skipped, 1 failed
  (`test_class_weights_match_legacy`: no `tensorboard` in the test environment). The 16 Bash suites in `tests/slurm/` pass
  against fake Slurm.
* On the real Duke workbook: pCR labels (281, 76 pCR, 19 patients left out) and scanner columns (628 GE, 294 Siemens).
* On synthetic data only: Duke conversion to LPS, TCGA masks on the original grid, slice cache, training from a MedicalNet-type
  file, images of the papers.
* `bash pipeline.sh plan` was run on Helios; no `submit`, no job, no download. `pooled_paper.slurm` and
  `configs/oncotype_two/submit.sh` have not started a real job.
* Planned total 388.1 GPU-h (estimate; replaces 381.9 above). `predict` now asks for 64G; its memory is not measured.

## 5. Not verified: requires data or the cluster

* **Real Duke data.** No training or evaluation has been run on real Duke images. The NBIA
  digest (`Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx`) is not in either repository. Its
  column names are inferred from legacy code, and its row order defines legacy phase selection.
* **Annotation-box convention vs overlays.** The 0-based inclusive convention and the
  (column, row, slice) → array-axis mapping are reproduced from legacy code and tests only. They
  have not been checked against DICOM overlays. **2026-12-22, synthetic DICOM only**
  (`tests/unit/test_box_axis_convention.py`, 4 passed, 2 strict xfail): the row/column mapping
  agrees with DICOM pixel rows/columns; against the TCIA-documented slice convention the pipeline
  is one slice off (absorbed by the default margin) and does not flip series whose first file is
  the highest slice (lesion missed). **Same day, real Duke masks (geometry only, local PC):** the
  MAMA-MIA box check on 291 expert masks shows the boxes are 1-based on every axis and 28/291 series need the
  slice flip (corrected later: that count belongs to a mirrored grid; `docs/imaging.md` §4). The check against our own Duke NIfTI on Helios and the fix are pending.
* **Helios GH200.** Smoke-tested 2026-12-08 (§4d). Not yet run: a full-length training (30 epochs, 5 folds)
  and the MRI-CORE embedding and segmentation jobs.
* **DICOM→NIfTI on real series.** Tested only on synthetic series. Enhanced or multi-frame MR,
  if present in Duke, has not been tried.
* **TCIA / Synapse downloads.** Exercised only against local fakes (external cohorts: §4h).
* **Generalisation claims.** Ranking reuses the outer folds. Choosing a configuration and claiming
  it generalises requires an independent test set or an extra nesting level (stated in every
  `validation_report.md`).
* **Legacy controller test on Windows.** `tests/slurm_controller_test.slurm` passes up to the
  auto-venv block on Git Bash, then needs `flock`/`rg`. It passes on WSL bash with an `rg` shim
  (`docs/reference-test-results.md`).

### CPU work packed on one GPU, `CPU_ON_GPU=1` (2026-12-24, branch `feat/pack-cpu-on-gpu`)

* Unit tests: `--workers` gives the same reports, images and DICOM deletions as one process (synthetic Duke and MAMA-MIA data).
* Bash suites with fake Slurm: `pooled_features`, `prepare_external`, `prepare_mama_mia`, `prepare_modules`,
  `pooled_campaign`, `pipeline`. The full Python suite was not repeated.
* Timed on the login node (x86_64, one core, synthetic 512x512x170 volumes): Duke conversion with read-back check 20 s per
  series; real PyRadiomics 7, 11 and 24 s for lesions of 20, 40 and 80 mm, without loading the images; peak memory 1.1 and 1.6 GB.
* GH200 job 28631071 (`configs/smoke/pack_test.slurm`, commit `5dc08c7`, synthetic data only): passed in 12.5 min, peak
  memory 43.8 GB. 128 Duke-size series converted, read back and their DICOM deleted in 22 s (64 processes); 40 radiomics
  studies with 386 features and no empty value in under 10 s (40 processes). PyRadiomics compiles on aarch64 (about 8 min, once).
* Limits: the input files had just been written, so reading real data from scratch may be slower. The packed MAMA-MIA and
  TCGA conversions have not run on a node, and no real patient image was processed.
* Open: whether the grant's terms allow jobs that leave the GPU idle.
