# Multi-target campaign W1 (`targets_v1`)

Design: `docs/research/multi-target-design.md` (wave W1). Secondary and exploratory analyses
(`docs/article/analysis-plan.md`, amendment 2026-12-22): they never change the Oncotype manuscript and targets are
never ranked against each other or against Oncotype.

* `base.conf` sources `configs/campaign/base.conf` (same data, cluster, venv, models, B0 settings) and changes only:
  roots `$SCRATCH/targets_v1/{checkpoints,lightning_logs,slurm}` and `runs/targets_v1/{validation,summary}` (never
  `campaign_v2`, never the frozen `runs/campaign` / `runs/archive`), `split_scheme=master` (one outer fold per
  patient for every target), the run label (`experiment_id` = run file name), no Oncotype paper selectors.
* Submit: `bash configs/targets/submit.sh` (`--dry-run`, run-file prefixes, `--after=SPEC`), or from the one entry
  point: `ONCOTYPE_V2=1 bash pipeline.sh submit --only targets` (not planned: user, 2026-12-24; stage `targets`, after `warmup`; `TARGETS_RUNS="T01 T02"` filters).
* Output: `runs/targets_v1/summary/targets/<target>/` (per-target `configuration_summary.csv`,
  `ranked_configurations.csv`), `targets/target_summary.csv`, `targets/target_report.md` and
  `targets/tableS6_multi_target.{csv,md}` (Table S6: pooled out-of-fold AUC with DeLong 95% CI per branch, controls
  flagged).

## Run files

| File | Branches | Targets | Predictors | Tasks | Compute |
|---|---|---|---|---|---|
| `T01_tabular_clinical` | tabular | grade3, er_pos, pr_pos, her2_pos, triple_negative, node_pos, rs25_erpos, age_ge50, scanner_ge, pcr_duke | clinical (MRI time) | 10 | CPU, minutes each |
| `T02_tabular_radiomics` | tabular | same 10 | clinical + 529 Saha features, LASSO | 10 | CPU, < 1 h each |
| `T03_image_reference` | image + tabular (B1: densenet121, box_mode none, fusion α 0-1) | grade3, er_pos, her2_pos, triple_negative, age_ge50 | as B1 | 5 | **GPU, ~31 h each** |
| `T04_post_biopsy` | tabular | rs25_erpos, pcr_duke | clinical + pathology (`prediction_time=post_biopsy`) | 2 | CPU |
| `T05_subtype4` | tabular | subtype4 (4 classes, argmax) | clinical + Saha, LASSO | 1 | CPU |

Each target leaves out its own sources and its policy profile (`src/mribreast/data/targets.tsv`,
`allowed_predictors_v2.json`): e.g. node_pos without `suspicious_lymph_nodes`, age_ge50 without age and menopause,
rs25_erpos at post_biopsy without `pathology_er`/`pathology_her2`.

## GPU-hours (estimate, not measured)

Only T03 uses the GPU for training. The estimate assumes 9 h for 5 folds of B1 at 257 patients; the v1 job 27552671_0 really took 0.91 h, so the hours below are
probably about ten times too high;
training time scales roughly with the number of patients, so about **31 h per target** at ~900 patients, i.e.
**~155 GPU-h** for the 5 targets, plus validation (~5 targets x 5 α x 5 folds x 2-3 min ≈ 5 GPU-h). `JOB_TRAIN[time]`
is 48 h in T03; an interrupted task resumes from its complete folds. The tabular files run on the same GPU partition
as the campaign's tabular runs (no GPU work; about 25 short tasks).

**T03 needs the full-cohort images (design stage W0.2).** The Duke download is the 261-patient Oncotype selection
(`configs/datasets/duke.selection.csv`, ~101.5 GB); the other targets label up to ~900 patients, whose images are not
on disk (~350 GB in total). `submit.sh` skips T03 unless `FULL_COHORT_IMAGES=1`; enlarging the download is a user
decision (open question in the design, section 8).

## Before reading any result

* The target columns are found by header text in the workbook (`mribreast.data.targets.SOURCE_COLUMNS`); a missing
  or ambiguous header stops the run and names the column. The patterns were checked on the synthetic workbook only:
  run the G0 inventory (`docs/research/alternative-targets-proposal.md` §1) on the real workbook first and compare
  the counts in each cohort's notes (`target=... labelled, classes ...`) with the design's expected numbers.
* `er_pos` is the positive control (image AUC lower CI must clear 0.55) and `her2_pos` the negative control (image
  AUC > 0.60 is flagged); Table S6 flags both. `scanner_ge` shows how much acquisition the input carries.
