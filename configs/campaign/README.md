# Screening campaign: 30 training configurations

Design: one baseline (B0) + one-factor-at-a-time variations + a few targeted interactions,
because the full configuration space (~10^11 variants) cannot be searched with 257 studies.
Tabular-only runs (cheap) get a near-full factorial. Every run is validated at
`fusion_alpha` 0, 0.25, 0.5, 0.75, 1 without retraining (1 = image only, 0 = tabular only).

```bash
bash configs/campaign/submit.sh --dry-run    # what would be submitted
bash configs/campaign/submit.sh              # everything, with dependencies
bash configs/campaign/submit.sh B01 A01      # a subset (prefix match)
```

`submit.sh` first submits the MRI-CORE embedding job (needed by A03) and the MRI-CORE
segmentation (needed by C02/C03) unless their outputs exist, then train → validate per run file,
then one `summarize` over the whole campaign (`runs/campaign_v2/summary`).
On Helios the whole chain (data, MRI-CORE, cache warm-up, this campaign, external checks) is driven by
`bash pipeline.sh submit` (docs/slurm.md "One entry point"), which calls `submit.sh` with its hooks `--after=`,
`--embed-dep=`, `--seg-dep=` and `--prereqs-only`; without them `submit.sh` behaves as before.

**v1 results are frozen (2026-12-22).** The first screening campaign (Oncotype, 257 Duke patients, before the
annotation-box fix) is archived read-only in `runs/archive/oncotype_v1/` (+ a copy on the external disk), with a
SHA-256 manifest; `runs/campaign/` carries a `FROZEN` file. Every stage refuses to write below a `FROZEN` file and
the controller refuses to clean one, so new runs write to `runs/campaign_v2/` and `$SCRATCH/campaign_v2/`.
On Helios do the same once (see "Freezing v1 on Helios" below).

**Annotation boxes are read the corrected way from v2 on** (`box_convention=tcia`, the default; docs/imaging.md
section 4): 1-based, and the ~10 % of Duke series numbered from the top slice are flipped. Every run that uses
boxes (B01 baseline with background erasing, B06-B17, and the MRI-CORE masks/embeddings) therefore gets a new
`train_id`; runs without boxes keep theirs. Before the first v2 submission, re-run the Duke conversion once so
every NIfTI has its `_conversion/<uid>.json` sidecar (existing NIfTI are skipped, only missing sidecars are
written). `TRAIN[box_convention]=legacy` reproduces a v1 run exactly.

## Baseline B0 (`base.conf`)
Cohort `general` / `explicit` / `phase_count=4` (257 studies, 159/98). 3D `densenet121`,
`256 256 64`, no subtraction, background erasing outside the Duke box (`use_annotation_boxes`),
`ce_soft_sensitivity` λ=0.05, adam, lr 1e-4, batch 4, 30 epochs, 5 outer folds,
`selection_split=shared`. Tabular: clinical + kinetic + morphology + heterogeneity, xgboost, lasso.

## Runs
| ID | File | Change from B0 | Question |
|---|---|---|---|
| A1–A2 | `A01_tabular_clinical` | tabular only; clinical; no selector; xgboost / mlp | clinical-only reference |
| A3–A4 | `A03_tabular_rich` | tabular only; + imaging features; xgboost / mlp | value of radiomic features |
| A5–A6 | `A03_tabular_rich` | tabular only; clinical + mricore; xgboost / mlp | value of MRI-CORE embeddings |
| A7–A8 | `A03_tabular_rich` | tabular only; imaging + mricore; xgboost / mlp | complementary? |
| B1 | `B01_models` | — (baseline) | reference |
| B2–B3 | `B01_models` | resnet10 / resnet18 | architecture |
| B4–B5 | `B04_subtraction` | post_minus_pre / consecutive | enhancement information |
| B6 | `B06_no_erasing` | no erasing, full volume | does erasing help |
| B7 | `B06_no_erasing` | box_mode=roi_crop (no erasing) | lesion-centred crop |
| B8–B9 | `B08_box_inputs` | box_mode=box_channel / dual_stream | box as model input |
| B10 | `B10_loss_ce` | loss=ce | sensitivity loss |
| B11 | `B11_lambda` | sensitivity_lambda=0.2 | its strength |
| B12 | `B12_recipe` | adamw + cosine + early stopping | training recipe |
| B13 | `B13_selection_separate` | selection_split=separate | threshold honesty |
| B14 | `B14_roi_crop_subtraction` | roi_crop + post_minus_pre | best-guess combination |
| B15 | `B15_dual_stream_subtraction` | dual_stream + post_minus_pre | combination |
| B16 | `B16_box_channel_resnet18` | box_channel + resnet18 | interaction |
| B17 | `B17_roi_crop_resnet10` | roi_crop + resnet10 | small crop × small model |
| C1 | `C01_2d_center` | 2D, centre slice, no masks | 2D reference |
| C2 | `C02_2d_mricore_roi_crop` | 2D, MRI-CORE masks, roi_crop, largest-lesion slice | predicted masks |
| C3 | `C03_2d_mricore_channel` | 2D, MRI-CORE masks as channel, all lesion slices | mask as channel |
| D1 | `D01_legacy_order` | legacy cohort (row order, 5 series; 261 studies) | size of the phase-order bug |
| D2 | `D02_three_class` | 3 classes (159/76/22), argmax | exploratory |

## Reading the results
* 98 positives: an AUC has a standard error of about 0.035, so single-run differences below
  ~0.05 are noise. **Phase 2:** rerun the 3 best B/C runs with `TRAIN[seed]=1` and `=2`
  (copy the run file, change only the seed; a new seed is a new `train_id`).
* Compare a variation with B1 at the same `fusion_alpha`; alpha 1 isolates the image model.
* Do not judge D2 by AUC alone: class 2 has 22 studies.
* Manuscript tables and figures are written by the summarize job to `runs/campaign_v2/summary/paper`
  (`tables/`, `figures/`, `source_data/`, `paper_report.md`, `numbers.json`;
  `docs/article/figures-and-tables.md`). `base.conf` `SUMMARIZE[paper_*]` selects B1 and A1 by
  `experiment_id` (= run file name, set in `base.conf`) and settings, so no train ids are copied by hand.
  Reference, α, primary comparison and unit are fixed in `docs/article/analysis-plan.md` (2026-12-07).
  Regenerate: `bash run_experiment.sh --summarize --config configs/campaign/B01_models.conf`.
  `source_data/cohort*.csv` are copies of B1's cohort files (checkpoints on scratch get purged).
* `report_unit=patient` is set in `base.conf` `VALIDATE`: it changes eval ids only, not train ids.

## Rules
* Adding a run: new file, `source` the base, override keys. A key moved into `TRAIN_GRID`
  must be `unset` from `TRAIN` first. Never define the same row in two files.
* `CLEAN_BEFORE_*` stays `false` (all runs share the roots).
* Checkpoints and logs are on scratch (purged periodically); validation/summary in `runs/campaign_v2/`
  (v1: `runs/archive/oncotype_v1/`, frozen).
* GH200 smoke run 2026-12-08 (`configs/smoke/`, 1 epoch, 2 folds): B1 trains at ~2 min per epoch per fold, so a
  full 3D run (30 epochs x 5 folds) is an estimated 8-10 h, inside the 24 h limit. Validation with GPU inference
  takes about 1 min for 2 folds. Not yet measured: the full 30-epoch, 5-fold runs.

## Freezing v1 on Helios
Run once on the login node, before submitting anything new (reading frozen trees stays allowed):

```bash
python -m mribreast archive --source runs/campaign --dest runs/archive/oncotype_v1   --label "oncotype_v1 (Duke, 257 patients, pre box-fix)" --freeze_source
python -m mribreast archive --verify runs/archive/oncotype_v1
# checkpoints are on scratch (purged): keep the ones the paper needs, e.g. in group storage
python -m mribreast archive --source "$SCRATCH/campaign/checkpoints" --dest <group storage>/oncotype_v1_checkpoints   --freeze_source
```

