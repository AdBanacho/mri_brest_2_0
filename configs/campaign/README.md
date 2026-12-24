# Screening campaign v2: 38 training configurations (Oncotype, Duke)

Design: one baseline (B0) + one-factor-at-a-time variations + a few targeted interactions,
because the full configuration space (~10^11 variants) cannot be searched with 257 studies.
Tabular-only runs (cheap) get a near-full factorial. Every image run is validated at
`fusion_alpha` 0, 0.25, 0.5, 0.75, 1 without retraining (1 = image only, 0 = tabular only).
v2 (2026-12-22) = the 30 v1 configurations, all kept, + 8 phase-2 seed runs (A09, B18, B20, B22).

**Not to be run (user, 2026-12-24).** `pipeline.sh` leaves this campaign out unless `--only` names its stages
(`mricore,campaign,extcheck`). `submit.sh` itself has no such guard.

```bash
bash configs/campaign/submit.sh --dry-run    # what would be submitted
# The full campaign was decided against (2026-12-24): a real submit needs ONCOTYPE_V2=1. The two runs of the paper's
# appendix (B1 and A1) have their own script: bash configs/oncotype_two/submit.sh [--dry-run]
bash configs/campaign/submit.sh              # everything, with dependencies
bash configs/campaign/submit.sh B01 A01      # a subset (prefix match)
```

`submit.sh` first submits the MRI-CORE embedding job (needed by A03) and the MRI-CORE
segmentation (needed by C02/C03) unless their outputs exist, then train → validate per run file,
then one `summarize` over the whole campaign (`runs/campaign_v2/summary`).
On Helios the whole chain (data, MRI-CORE, cache warm-up, this campaign, external checks) is driven by
`ONCOTYPE_V2=1 bash pipeline.sh submit --only mricore,warmup,campaign,extcheck` (docs/slurm.md "One entry point"), which calls `submit.sh` with its hooks `--after=`,
`--embed-dep=`, `--seg-dep=` and `--prereqs-only`; without them `submit.sh` behaves as before.

**v1 results are frozen (2026-12-22).** The first screening campaign (Oncotype, 257 Duke patients, before the
annotation-box fix) is archived read-only in `runs/archive/oncotype_v1/` (+ a copy on the external disk), with a
SHA-256 manifest; `runs/campaign/` carries a `FROZEN` file. Every stage refuses to write below a `FROZEN` file and
the controller refuses to clean one, so new runs write to `runs/campaign_v2/` and `$SCRATCH/campaign_v2/`.
On Helios do the same once (see "Freezing v1 on Helios" below). How to re-run v1: "Reproducing v1" below.

**Annotation boxes are read the corrected way from v2 on** (`box_convention=tcia`, set explicitly in `base.conf`;
docs/imaging.md section 4): 1-based, and Duke series numbered from the top slice (32 of 40 in a sample) are flipped. Every run
that uses boxes (B0's background erasing: B1-B5, B8-B13, B15, B16, D1, D2, B18-B23; box_mode roi_crop: B7, B14,
B17; and, through the MRI-CORE masks/embeddings, A5-A8, C2, C3) gets a new `train_id`. Before the first v2 submission, re-run the
Duke conversion once so every NIfTI has its `_conversion/<uid>.json` sidecar (existing NIfTI are skipped, only
missing sidecars are written). Note: `image_root` enters `train_id` as a listing of file names and sizes, so the new
sidecars change the ids of the image runs without boxes too (B6 row `none`, C1); only the tabular runs (A1-A2,
A3-A4) keep their v1 ids. v2 retrains everything in its own roots anyway.

**MRI-CORE outputs of v2 have their own paths** (`base.conf` `MRICORE_EMBEDDINGS` =
`data/duke/mricore_v2/mricore_embeddings.csv`, `MRICORE_MASKS` = `$SCRATCH/segmentation/mri_core_v2/mask_manifest.csv`;
`submit.sh` reads both and passes them to the jobs). The v1 files (`data/duke/mricore/`,
`$SCRATCH/segmentation/mri_core_zeroshot/`) were computed with the v1 box reading: with the old paths `submit.sh`
would have found them, skipped the jobs and trained A03/C02/C03 on them, and a re-run would have overwritten the
inputs of v1's A03. Keep the v1 files; do not move them.

## v2 review (2026-12-22)
Grounds: the paper questions (`docs/article/analysis-plan.md`), the v1 results (AUC SE ≈ 0.035 at 98 positives,
so differences < 0.05 are noise; v1 B1 image/fused/A1 = 0.49/0.53/0.58, every configuration 0.46-0.62), what changed
since v1 (box reading, MRI-CORE outputs, memory, external checks) and Helios cost. No pre-specified comparison is
dropped because it lost in v1.

| File | v2 | Reason |
|---|---|---|
| A01_tabular_clinical | keep (same ids) | A1 = pre-specified primary comparator; no boxes, no images |
| A03_tabular_rich | keep, mricore rows new | value of radiomics / MRI-CORE embeddings; embeddings recomputed with corrected boxes (v2 path) |
| A09_seeds_clinical | **new** | phase 2: A1 at seeds 1, 2 (pairs with B18: primary comparison per seed) |
| B01_models | keep, re-run | B1 = pre-specified reference (definition unchanged, boxes read correctly); B2-B3 architecture |
| B04_subtraction | keep, re-run | enhancement information (erasing uses boxes) |
| B06_no_erasing | keep, re-run | does erasing help / lesion crop; roi_crop row depends on the box fix |
| B08_box_inputs | keep, re-run | box as model input: the main reason for v2 (v1 boxes off by one, and mirrored in every series numbered from the top) |
| B10-B13 | keep, re-run | loss, λ, recipe, threshold honesty (B13); erasing uses boxes |
| B14-B17 | keep, re-run | box-input interactions: v1 results invalid for these (misread boxes as input) |
| B18_seeds_reference | **new** | phase 2: B1 at seeds 1, 2 (seed spread of the headline model) |
| B20_seeds_resnet10 | **new** | phase 2: B2 resnet10 (v1 rank 2) at seeds 1, 2; exploratory |
| B22_seeds_lambda | **new** | phase 2: B11 λ=0.2 (v1 rank 1) at seeds 1, 2; exploratory |
| C01_2d_center | keep | 2D reference; no boxes |
| C02/C03 (MRI-CORE masks) | keep | never finished in v1 (OOM at 48/64/200G); mask memory fixed, back to base 48G (no override left); masks recomputed with corrected boxes (v2 path) |
| D01_legacy_order | keep, re-run | pre-specified sensitivity (phase order, analysis plan §5); one 3D run |
| D02_three_class | keep, re-run | pre-specified exploratory (3 classes) |

Nothing is dropped: every file answers a question listed in analysis plan §5, and the 3D cost of the whole list is
inside one week of 4 concurrent GPUs (below).

**Phase-2 seeds.** `seed` also draws the outer folds, so a seed run varies split + initialisation. Seeded: B1 and A1
(pre-specified; the primary comparison is repeated per seed as a sensitivity analysis, the primary result stays seed
42), and the two best transferable 3D runs of the v1 ranking, B11 (λ=0.2) and B2 (resnet10). B16 (v1 rank 3) is not
seeded: its v1 rank came from misread boxes as model input. Seed runs have their own `experiment_id`, so the paper
selectors (`B01_models`, `A01_tabular_clinical`) still hit exactly one evaluation each.

**External check** (`pipeline.sh` stage `extcheck`; docs/protocol.md section 9). `base.conf` `EXTCHECK_RUNS` =
`B01_models:mri_model=densenet121,B11_lambda` is the default of `pipeline.sh --runs`: B1 (pre-specified reference;
its fold ensemble goes into the paper's `tableS_external_check`) and B11 (best transferable v1 run, exploratory,
`external_evaluations.csv`), on every prepared external cohort (I-SPY2, TCGA, MAMA-MIA when `$SYNAPSE` is set).
Image branch only: A1 and every tabular branch need Duke features; `box_mode` runs (B7-B9, B14-B17) need a Duke box
at inference and are rejected; C02/C03 need external masks of the same kind (`predicted`), which the cohorts do not
have. External results are surrogate checks (receptors, grade, TCGA research RS), never Oncotype validation.

**Expected Helios cost (GH200 GPU-hours, estimates).** 3D training ≈ 9 h per run (too high: the v1 job 27552671_0, B1 with 5 folds of 30 epochs, took 0.91 h) (smoke run: 2 min per epoch per
fold): 25 runs (19 + 6 seeds) ≈ 200-250 h. 2D (C1-C3): not measured; ≤ 30 h. Tabular (10 runs): minutes each.
Validation: 120 tasks of 1-3 min (+ start-up) ≈ 5-10 h. MRI-CORE: embeddings ≤ 2 h + segmentation ≤ 12 h. External
checks: 2 jobs ≈ 2 h. Total ≈ 250-310 GPU-h; with 4 trainings at a time ≈ 3 days of wall time, without queueing.
The seed runs alone are ≈ 55 h: submit them last (`submit.sh A09 B18 B20 B22`) if the allocation runs short.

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
| A9–A10 | `A09_seeds_clinical` | A1 (xgboost) with seed 1 / 2 | phase 2: seed spread of the comparator |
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
| B18–B19 | `B18_seeds_reference` | B1 with seed 1 / 2 | phase 2: seed spread of the reference |
| B20–B21 | `B20_seeds_resnet10` | B2 (resnet10) with seed 1 / 2 | phase 2 (v1 rank 2) |
| B22–B23 | `B22_seeds_lambda` | B11 (λ=0.2) with seed 1 / 2 | phase 2 (v1 rank 1) |
| C1 | `C01_2d_center` | 2D, centre slice, no masks | 2D reference |
| C2 | `C02_2d_mricore_roi_crop` | 2D, MRI-CORE masks, roi_crop, largest-lesion slice | predicted masks |
| C3 | `C03_2d_mricore_channel` | 2D, MRI-CORE masks as channel, all lesion slices | mask as channel |
| D1 | `D01_legacy_order` | legacy cohort (row order, 5 series; 261 studies) | size of the phase-order bug |
| D2 | `D02_three_class` | 3 classes (159/76/22), argmax | exploratory |

## Reading the results
* 98 positives: an AUC has a standard error of about 0.035, so single-run differences below
  ~0.05 are noise. **Phase 2** is part of v2 (A09, B18, B20, B22; see "v2 review"). More seeds: copy a run file,
  `unset 'TRAIN[seed]'; TRAIN_GRID[seed]='3|4'` (a new seed is a new `train_id`; never repeat a row of another file).
* A seed run is the same configuration on other outer folds: report its spread (e.g. mean and range of the pooled
  AUC over seeds 42, 1, 2) next to the seed-42 result, never the best seed.
* Compare a variation with B1 at the same `fusion_alpha`; alpha 1 isolates the image model.
* Do not judge D2 by AUC alone: class 2 has 22 studies.
* Manuscript tables and figures are written by the summarize job to `runs/campaign_v2/summary/paper`
  (`tables/`, `figures/`, `source_data/`, `paper_report.md`, `numbers.json`;
  `docs/article/figures-and-tables.md`). `base.conf` `SUMMARIZE[paper_*]` selects B1 and A1 by
  `experiment_id` (= run file name, set in `base.conf`) and settings, so no train ids are copied by hand.
  Reference, α, primary comparison and unit are fixed in `docs/article/analysis-plan.md` (2026-12-07; v2
  amendments 2026-12-22). `SUMMARIZE[paper_labels]` names them "B1 reference" and "A1 clinical".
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

## Reproducing v1
v1 = `runs/archive/oncotype_v1` (108 evaluations of 28 trainings; C02/C03 never finished). Code: commit
`2189ed7` (submitted 2026-12-08, `SUBMITTED.txt` in the archive; `src/` unchanged up to `daf5285`,
the C02/C03 resubmission); the archive's summary was written at `cf59456`. Inputs: the same Duke workbooks and NIfTI,
the v1 MRI-CORE outputs (`data/duke/mricore/mricore_embeddings.csv`,
`$SCRATCH/segmentation/mri_core_zeroshot/mask_manifest.csv`) and the box reading `legacy`. Never write to
`runs/archive/oncotype_v1`, `runs/campaign` or `$SCRATCH/campaign` (frozen); give a reproduction its own roots.

1. **Exact code (preferred).** A separate worktree; the v1 code has no `FROZEN` guard, so move its roots first:
   ```bash
   git worktree add ../mri_brest_v1 2189ed7 && cd ../mri_brest_v1
   ln -s "$OLDPWD/data" data                    # same inputs (v1 MRI-CORE files included)
   sed -i 's#\(SCRATCH\|runs\)/campaign/#\1/campaign_v1_repro/#' configs/campaign/base.conf
   bash configs/campaign/submit.sh --dry-run B01   # check the roots, then submit the runs to reproduce
   ```
   C02/C03 need `JOB_TRAIN[memory]=200G` with that code (v1 OOM).
2. **Current code, v1 settings.** A wrapper next to the run files (not committed; its name does not match
   `[A-D][0-9][0-9]_*`, so `submit.sh` ignores it), e.g. `configs/campaign/v1_B01.conf`:
   ```bash
   source "$(dirname -- "${BASH_SOURCE[0]}")/B01_models.conf"
   TRAIN[box_convention]=legacy
   for k in logs_root checkpoint_root validation_root summary_root slurm_logs; do PATHS[$k]=${PATHS[$k]/campaign_v2/campaign_v1_repro}; done
   # A03: PATHS[mricore_features_file]=../../data/duke/mricore/mricore_embeddings.csv
   # C02/C03: PATHS[mask_manifest_file]=$SCRATCH/segmentation/mri_core_zeroshot/mask_manifest.csv
   ```
   then `bash run_experiment.sh --train --config configs/campaign/v1_B01.conf` (and `--validate`). `legacy` leaves
   `box_convention` out of `train_id` and eval ids are unchanged, so the ids equal v1's as long as the inputs are
   v1's, including the `image_root` listing: the converter sidecars added for v2 change it, so point `image_root`
   at a v1-era tree (without `_conversion/*.json`) for identical image-run ids. Numbers can differ from v1 within
   GPU non-determinism.
