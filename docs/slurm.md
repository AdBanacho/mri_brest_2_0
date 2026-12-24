# Running experiments: `run_experiment.sh` / `run_experiment.slurm`

`run_experiment.sh` is a one-line launcher. `run_experiment.slurm` is both the
**controller** (login node: Bash only, no Python, no TOML) and the **Slurm batch
task** (compute node: prepares Python and runs `python -m mribreast <stage>`).
Requirements on the submitting host: Bash >= 4.3 (4.4+ recommended), GNU coreutils
(`realpath`, `sha256sum`, `mktemp`, `sort`), `awk`, `sed`; `sbatch` for submission.

## One entry point: `pipeline.sh` (added 2026-12-22; fake-Slurm tested only, not yet run on Helios)

On the Helios **login node**, in the project checkout, inside `tmux`:

```bash
bash pipeline.sh plan       # every stage: done / queued / what it would run. Changes nothing
bash pipeline.sh submit     # runs or submits every default stage that is not done. Re-run it to resume
bash pipeline.sh status     # read-only: outputs, recorded jobs, sacct states (failed jobs listed)
bash pipeline.sh approve images   # patients left out (images|masks|masks_tcga): show the list, approve with its code
```

MAMA-MIA needs a Synapse token (its stages are skipped without it). Set it before `submit`, in the same shell:
`read -rs SYNAPSE && export SYNAPSE`, then paste the token at the silent prompt. It then never appears on a command line or in the
shell history. Never write it into a file; `unset SYNAPSE` when the download is done.

**Pooled study (pCR paper, virtual biopsy):** follow `docs/pooled-runbook.md`. It has the inputs to supply, the order,
the gates and the open decisions. The sections below hold the details of each stage.

**On request only:** `mricore`, `warmup`, `campaign`, `targets` and `extcheck` belong to the full Oncotype campaigns, which
are not to be run (user, 2026-12-24). `plan` and `submit` leave them out and say so. They run only when `--only` lists them
(or `--from` names that very stage) **and** `ONCOTYPE_V2=1` is set; `configs/campaign/submit.sh` and
`configs/targets/submit.sh` ask for the same switch, and book their GPU hours in the ledger of the 400 GPU-h limit.
The pooled stages fetch their own MRI-CORE inputs and do not need `mricore`.

**The two Oncotype runs of the paper's appendix** (B1: DenseNet-121 + clinical, A1: XGBoost clinical; about 1.7 GPU-h by
estimate) have their own script: `bash configs/oncotype_two/submit.sh [--dry-run]`. It needs the new Duke conversion, writes
to `runs/campaign_v2`, and never touches the first campaign.

| Stage | What | Where | After | Skipped when |
|---|---|---|---|---|
| `env` | Bash/sbatch, checkout state, `run_experiment.sh --dry-run` on the campaign base | login node (no Python) | | never (read-only) |
| `fetch` | `prepare_external.slurm fetch` for Duke + datasets; links `data/duke/*.xlsx` to `<EXTERNAL_ROOT>/duke/meta` | login node | | `meta/FETCHED.csv` lists every file as present |
| `duke` | Duke select/check/download, then `convert` (writes the `_conversion` sidecars `box_convention=tcia` needs); links `data/duke/nifti` to `<EXTERNAL_ROOT>/duke/nifti` | download: login node (`COMPUTE_INTERNET=0`, default) or CPU jobs (`=1`); convert: CPU job | fetch | `data/duke/nifti/_conversion/conversion_report.csv` exists |
| `mricore` | `configs/campaign/submit.sh --prereqs-only`: MRI-CORE embeddings + segmentation. Clones the `mri_foundation` repo and fetches the SAM weights if missing | GPU jobs | duke convert (`afterany`) | embeddings CSV / mask manifest exist (paths: `MRICORE_EMBEDDINGS`/`MRICORE_MASKS` in `base.conf`; v2 uses new paths so v1's outputs are neither reused nor overwritten), or not used by the selected runs |
| `warmup` | `run_experiment.sh --prepare` for the first B01 row: builds the compute venv and the image cache once | CPU job (GH200 partition, as `JOB_PREPARE`) | duke convert (`afterany`) | a `_prepare/*/prepare_manifest.json` exists |
| `campaign` | `configs/campaign/submit.sh`: train -> validate per run file -> one summarize (+ `paper`) | GPU jobs | warmup (`afterok`), MRI-CORE (`afterok`, runs that use it) | `runs/campaign_v2/summary/ranked_configurations.csv` exists |
| `targets` | `configs/targets/submit.sh`: multi-target campaign W1 (train -> validate per run file -> one summarize; roots `targets_v1`); the image run T03 only with `FULL_COHORT_IMAGES=1` (`configs/targets/README.md`) | GPU partition (T01/T02/T04/T05 are CPU work) | warmup (`afterok`) | `runs/targets_v1/summary/targets/target_summary.csv` exists, or no `configs/targets` |
| `external` | `prepare_external.slurm` per dataset -> `cohort.csv` | download as `duke`; MAMA-MIA download always on the login node | fetch | `<EXTERNAL_ROOT>/<ds>/cohort.csv` exists |
| `pooled_data` | pooled cohort images (P2, section "Pooled cohort images" below): MAMA-MIA ISPY1/ISPY2/NACT fetch -> `prepare_mama_mia.slurm STAGE=convert`; Duke full cohort (`SELECTION=configs/datasets/duke_full.selection.csv` through `prepare_external.slurm`); then `prepare_mama_mia.slurm STAGE=phases` -> `<POOLED_ROOT>/phase_records.csv` | MAMA-MIA fetch: login node (`$SYNAPSE`); Duke download as `duke`; convert + phases: CPU jobs | TCGA cohort job, Oncotype Duke convert (`afterany`) | `<POOLED_ROOT>/phase_records.csv` exists. Waits (starts nothing) without a TCGA cohort, or without `$SYNAPSE` while MAMA-MIA is not converted |
| `pooled_seg` | pooled lesion segmentation S0-S3 (P3, section "Pooled lesion segmentation" below): `segment_mri_core.slurm STAGE=train` (items job + 5-task fold array) -> `STAGE=eval` -> `STAGE=predict` (+ unified manifest) | GPU jobs (items: 16 CPUs) | finished phase records whose completeness check is closed (no job is chained behind them); eval after train (`afterok`); predict after train (`afterok`) and eval (`afterany`) | `<POOLED_SEG_ROOT>/unified/COMPLETE` exists. Waits without phase records, while their job is queued, while patients are missing or left out without approval, or without the MAMA-MIA mask manifest + expert masks; blocked without the MRI-CORE checkpoint |
| `pooled_features` | per-study features from the unified masks (P5, section "Pooled features" below): `pooled_features.slurm STAGE=mricore` (embeddings) and `STAGE=radiomics` (array + assembly) | GPU job; CPU array + CPU job | finished phase records and unified masks whose completeness checks are closed (never chained behind their jobs) | each table on its own: `<POOLED_FEATURES_ROOT>/mricore/mricore_pooled.csv`, `<POOLED_FEATURES_ROOT>/radiomics/radiomics_pooled.csv`. Waits without the unified mask manifest or phase records unless their job is queued; a missing MRI-CORE checkpoint blocks only the embeddings |
| `pooled` | the pooled pCR + receptor study (P7, `configs/pooled/README.md`; section "Pooled study" below): `configs/pooled/submit.sh`, tiers `POOLED_TIERS` (default `gates,primary`): train -> validate per run file, no ranking summary | GPU jobs; CPU work for the frozen-feature and radiomics models | nothing is chained: inputs and gates must exist when it is submitted, so re-run `submit` | per run: a complete evaluation for every training row. Per run WAITING/BLOCKED with the reason while a gate, an input or the analysis plan is open |
| `extcheck` | `validate --external_cohort_file` for `--runs` (default: `EXTCHECK_RUNS` in the campaign `base.conf`, the paper's B1 + B11; without it `B01_models:mri_model=densenet121`), then a final summarize with the external table | GPU jobs | that run's Duke validation + cohort jobs (`afterany`) | a `COMPLETE` `ext-<ds>-*` evaluation of that run exists |

* **Resume.** Every stage is skipped from its outputs. Job ids are recorded in `$STATE_DIR/jobs.tsv` (default
  `<SCRATCH>/pipeline`); a recorded job still in `squeue` is reused as the dependency, never submitted twice.
  `--force` ignores finished outputs (queued jobs are still reused). `--from STAGE` / `--only a,b` select stages;
  dependencies on stages left out come from their still-queued jobs.
* **Options:** `--datasets duke,ispy2,tcga_breast,mama_mia` (Duke is always prepared), `--runs B01:mri_model=densenet121,...`
  (run-file prefix + `key=value` fixes), `--campaign DIR`, `--dry-run` (= `plan`). Settings (environment):
  `EXTERNAL_ROOT`, `STATE_DIR`, `COMPUTE_INTERNET`, `ACCOUNT`/`PARTITION` (CPU jobs of `prepare_external.slurm`),
  `SUBSET` (I-SPY2), `MRI_FOUNDATION_REPO`, `CAMPAIGN_RUNS` (run-file filter), `TARGETS_RUNS` (targets run-file filter), `FULL_COHORT_IMAGES` (targets image runs), `EXTCHECK_ALPHA`, `POOLED_ROOT` (default `<SCRATCH>/pooled`), `MAMA_ROOT` (default `<SCRATCH>/mama_mia`), `POOLED_DUKE_FULL=0|1` (default 1), `DUKE_BATCHES` (default 4), `PIPELINE_POLL` (default 60 s), `POOLED_SEG_ROOT` (default `<POOLED_ROOT>/segmentation`), `NNUNET_MANIFESTS`, `NNUNET_DUKE_MASKS`, `TCGA_MASK_MANIFEST` (optional inputs of `pooled_seg`), `POOLED_FEATURES_ROOT` (default `<POOLED_ROOT>/features`), `RADIOMICS_SHARDS` (default 20), `POOLED_TIERS`, `POOLED_RUNS`, `POOLED_FINAL`, `POOLED_ACCEPT_GS_INCOMPLETE`, `MEDICALNET_WEIGHTS` (stage `pooled`). Paths, GPU accounts
  and resources come from `configs/campaign/base.conf` and the existing scripts.
* **Order.** `external` runs after `campaign` so that, with login-node downloads, the GPU work is queued before the
  external downloads start.
* **Must exist on Helios beforehand:** the checkout, Slurm, `module load ML-bundle`, and the MRI-CORE checkpoint
  `<MRI_FOUNDATION_REPO>/pretrained_weights/mri_foundation.pth` (Google Drive only, linked in the `mri_foundation`
  README: copy it with `scp`; `submit` stops before starting anything when it is missing and a selected run needs it).
  Everything else is fetched: non-image files (`external-fetch`), images (NBIA/Synapse), the `mri_foundation` repo
  (git clone), the SAM ViT-B weights (from the URL in that repo's README). The compute venv is built by the first
  job and needs package-index access from the compute node.
* **Durations (from the docs above, not measured end to end):** Duke images ~85-104 GB, I-SPY2 pilot 14.9 GB, TCGA
  16.1 GB, MAMA-MIA 2.7 GB (download time on Helios unmeasured); `pooled_data` adds MAMA-MIA ISPY1+ISPY2+NACT images
  (~50 GB) and the Duke full cohort (335 GB DICOM in four batches of ~84 GB, each deleted after verified conversion; ~150 GB NIfTI); one full 3D training ~8-10 h (GH200 smoke run
  estimate); validation 1-3 min per task.
* **`data/duke/nifti`** must be missing (the pipeline links it) or already link to `<EXTERNAL_ROOT>/duke/nifti`. An
  existing link to the legacy `tciaNifti` store without sidecars is refused with instructions (remove the link).
  Scratch is purged periodically: copy what you keep.

## Usage

```bash
bash run_experiment.sh --show-config [--validate] [--config FILE]   # readable preview + grid table
bash run_experiment.sh --train --dry-run                            # plan + example task; changes nothing
bash run_experiment.sh --train                                      # submit array (prints Slurm ID)
bash run_experiment.sh --validate --dependency afterok:<train id>
bash run_experiment.sh --summarize --dependency afterok:<validate id>
bash run_experiment.sh --prepare                                    # optional: cohort/cache/mask audit per training row
bash run_experiment.sh --validate --task-index 23 --dry-run         # print the command of one task
bash run_experiment.sh --local --train --config configs/synthetic_cpu_3d.conf   # run here, sequentially
```

| Option | Meaning |
| --- | --- |
| `--prepare` / `--train` (`--training`) / `--validate` (`--validation`) / `--summarize` | Stage (exactly one) |
| `--config FILE` | Configuration (default `<project>/experiment.conf`) |
| `--dry-run` | Prints array size, sbatch command, cleanup targets, packages and task command(s). Creates no files or directories, calls no sbatch/module/Python |
| `--show-config` | Resolved paths (with "does not exist" markers), resources, fixed values (`*` = fields.tsv default), grid axes and the full row table |
| `--local` | Writes the same frozen snapshot as a submission, then runs every task (or `--task-index N`) sequentially through the **frozen controller's task path**: identical argv to Slurm. Logs: `<slurm_logs>/run-*/local-<stage>-<i>.log`. Stops at the first failing task |
| `--dependency SPEC` | Passed as `--dependency=SPEC` (not allowed with `--local`) |
| `--task-index N` | With `--dry-run`: print task N. Without: run task N directly from the (unfrozen) config (debugging) |
| `--snapshot`, `--project-root` | Internal, used by queued tasks |

## Configuration file

Trusted Bash (sourced). Scalars: `PYTHON_BIN`, `PYTHON_VENV_ROOT`,
`AUTO_INSTALL_PYTHON_PACKAGES`, `MAX_JOBS`, `MAX_CONCURRENT`,
`CLEAN_BEFORE_TRAIN`, `CLEAN_BEFORE_VALIDATE`. Arrays: `PYTHON_PACKAGES`,
`MODULES`, `EXTRA_SBATCH_{TRAIN,VALIDATE,SUMMARIZE,PREPARE}`. Associative arrays
(`declare -A`): `PATHS`, `TRAIN`, `TRAIN_GRID`, `VALIDATE`, `VALIDATE_GRID`,
`SUMMARIZE`, `JOB_TRAIN`, `JOB_VALIDATE`, `JOB_SUMMARIZE`, optional `JOB_PREPARE`
(defaults to a copy of `JOB_TRAIN` named `mri_prepare`).

**Field registry.** Keys, sections, types, defaults and allowed choices are read
by Bash (awk) from `src/mribreast/config/fields.tsv`, the same file
`mribreast.config.schema` uses. `PATHS` takes `path` fields, `TRAIN`/`TRAIN_GRID`
`train` fields, `VALIDATE`/`VALIDATE_GRID` `validate` fields, `SUMMARIZE`
`summarize` fields. Unknown keys fail, with a hint when the key belongs to another
section. Legacy alias: `VALIDATE[num_workers]` → `validate_num_workers` (from the
`renamed:` entry of the legacy column). Unset keys take the fields.tsv default,
so the snapshot and the argv are fully explicit.

**Checks done in Bash before anything is submitted**: types (`int`, `float`,
`bool` = `true|false` only, `choice`, `csv` items against choices, `ints` positive
words, `json` must be `{...}`), numeric ranges (a small table in the controller,
e.g. `num_folds>=2`, `fusion_alpha` in [0,1], `xgb_subsample` in (0,1]), resources
(`cpus>0`, `gpus>=0`, memory like `48G`, time like `24:00:00`), `EXTRA_SBATCH_*`
whitelist (`--qos --constraint --reservation --nice --mail-type --mail-user`,
`--name=value` form), and cheap combination rules per row (legacy profile needs
3D NIfTI without masks; masks need a provider and a manifest; `density` needs
`PATHS[density_file]`; 2D/3D target sizes; `selection_split=outer` is image-only;
3-class labels need `threshold_strategy=fixed_0.5`; protected
`trainer_extra_json` keys). Grid axes that cannot affect a row (e.g. `xgb_*` when
`feature_model=mlp`, `mri_model` without the image branch) fail when inert in
every row and warn when inert in some. **Python is authoritative**: on the
compute node `schema.resolve` re-validates everything and the task fails within
seconds of starting; the controller never runs Python on the login node (the `prepare_*.slurm`
fetch/download stages do, in their own venv).

**Paths.** Relative `PATHS` resolve against the configuration file's directory.
The 12 legacy keys are required; `density_file`, `allowed_predictors_file`,
`image_manifest_file`, `mask_manifest_file` may be empty (passed as `''`).
Which inputs a mode actually needs is checked by Python (`cli.required_inputs`).

## CLI contract (controller → Python)

```
$PYTHON_BIN -m mribreast <stage> --<key> <value> ...
```

* every field of the stage's sections, in fields.tsv order:
  prepare/train = path+train, validate = path+train+validate, summarize = path+summarize;
* booleans explicit (`--use_annotation_boxes true`), csv as one comma-joined
  argument (`--feature_groups clinical,kinetic`), `ints` as words
  (`--target_size 256 256 64`), json/str/paths as one argument (`--imaging_patient_id_column 'Patient ID'`);
* the controller computes no ids; Python derives `train_id`/`eval_id`.

`tests/unit/test_controller_cli_parity.py` parses every task argv of every
shipped configuration with `schema.build_parser(stage)` + `schema.resolve` and
checks exact key coverage and value round-trips.

## Grid semantics

* `|` separates choices; commas stay inside a choice (csv keys); spaces stay inside
  a choice (`TRAIN_GRID[target_size]='256 256 64|128 128 32'`, `'Patient ID|Subject Id'`).
* Empty choices (`a|`, `|a`, `a||b`), duplicates and >1,000,000 rows are rejected.
* A key is either fixed (`TRAIN`) or an axis (`TRAIN_GRID`), never both.
* Keys are sorted (C locale); **the last sorted key varies fastest** (legacy
  `select_grid`). For the legacy profile the varying axes are
  `feature_groups(2) feature_model(2) mri_model(3) sensitivity_lambda(2)`:
  row 1 = lambda 0.2, row 2 = resnet10, row 6 = mlp, row 12 = all feature groups,
  row 23 = all last choices. Verified identical to the reference controller for
  all 24 rows (`MRI_BREAST_LEGACY_REPO=... bash tests/slurm/test_grid.sh`).
* `MAX_JOBS>0` keeps the first N training rows **before** validation expansion.
* Validation task `i` = training row `i / |VALIDATE_GRID|`, validation row
  `i % |VALIDATE_GRID|`. Legacy profile: 24 train, 24 validate (1 alpha), 72 (3 alphas).
* `MAX_CONCURRENT` is the array throttle (`--array=0-N%MAX_CONCURRENT`).

## Snapshot model

On submission (and `--local`) the controller creates
`<slurm_logs>/run-<stage>-<timestamp>.XXXXXX/` containing, all read-only:

| File | Content |
| --- | --- |
| `experiment-<sha256>.conf` | `declare -p` of the fully resolved configuration (absolute paths, defaults filled). Verified by its file name before it is sourced |
| `run_experiment.slurm` | frozen controller copy; this is what `sbatch` runs |
| `fields.tsv` | frozen field registry; its sha256 is stored in the snapshot and verified |
| `code_version.txt` | `git:<sha>[-dirty]` (or `package:<version>` without git), package version, controller/fields/snapshot sha256, user, host, time |
| `slurm_job_id` / `local-*.log` | job id, or local logs |

Editing `experiment.conf` (or fields.tsv) after submission does not change queued
tasks; a modified snapshot or registry stops the task before anything runs. The
Python code itself is **not** frozen: tasks run `src/` of `--project-root` as it
is when the task starts (`code_version.txt` records the submit-time version and
Python records its own version in every manifest). Do not edit the checkout while
jobs are queued, or use a separate worktree per campaign.

## Compute-node runtime (Helios GH200)

Per task: `cd <project root>`; `export PYTHONNOUSERSITE=1`; `module load` each
`MODULES` entry; `export PYTHONNOUSERSITE=1` again (modules may reset it);
`PYTHONPATH=<project>/src:$PYTHONPATH` (the package is **not installed**; it runs
from the checkout, so no build step and no stale installed copy). Then:

* `AUTO_INSTALL_PYTHON_PACKAGES=true`: environment
  `$PYTHON_VENV_ROOT/$(uname -m)/runtime-<hash>/` (`venv --system-site-packages`)
  where the hash covers the base interpreter, its version, module NumPy/PyTorch
  versions, `MODULES` and `PYTHON_PACKAGES`. The module's `numpy==`/`torch==` are
  pip constraints; after installation `pip check`, the NumPy/PyTorch versions,
  `import numpy, torch` and `python -m mribreast --help` are verified, then
  `.ready` is written. The install is serialised with `flock`, or with an atomic
  `mkdir` lock when `flock` is missing (timeout `ENV_LOCK_TIMEOUT`, default 7200 s;
  a lock left by a killed job is the directory `runtime-<hash>.lock.d`, remove it).
  Failed setups leave no `.ready` and are retried by the next task. Requires
  package-index access from compute nodes on first use.
* `AUTO_INSTALL_PYTHON_PACKAGES=false` with `PYTHON_VENV_ROOT` set: use a prepared
  venv — either `PYTHON_VENV_ROOT` itself (if it contains `pyvenv.cfg`) or
  `PYTHON_VENV_ROOT/$(uname -m)`. Missing → clear error.
* `PYTHON_VENV_ROOT=''`: `PYTHON_BIN` as is (module or local Python).

Prepare a venv by hand on a GH200 node (interactive job):

```bash
srun -A <account> -p plgrid-gpu-gh200 --gres=gpu:1 -c 4 --mem=16G -t 1:00:00 --pty bash -l
export PYTHONNOUSERSITE=1; module load ML-bundle; export PYTHONNOUSERSITE=1
python3 -m venv --system-site-packages .venvs/$(uname -m)
python3 -m pip show numpy torch | awk '$1=="Name:"{n=tolower($2)} $1=="Version:"{print n"=="$2}' > /tmp/c.txt
.venvs/$(uname -m)/bin/python -m pip install -c /tmp/c.txt pandas scikit-learn xgboost monai==1.5.1 \
  pytorch-lightning==2.5.6 torchmetrics==1.8.2 nibabel openpyxl joblib matplotlib pillow tifffile filelock scipy
# experiment.conf: AUTO_INSTALL_PYTHON_PACKAGES=false, PYTHON_VENV_ROOT=.venvs
```

No `/net/...` path appears in package code; Helios locations appear only as
comments in `experiment.conf`.

## Running several configurations at once

* Queued tasks run the live `src/` checkout: do not switch branches or edit code while
  jobs are queued; use one `git worktree` per campaign.
* Different settings never share a `train_id`, so configs may share `checkpoint_root`;
  but do not submit the **same** row twice concurrently (both runs would train every
  fold and the later one replaces the earlier result and log folder).
* Chain stages: `--validate --dependency afterok:<train job id>`.
* Keep `CLEAN_BEFORE_*=false` while another config writes to the same roots.
* `--prepare` submits one task per training row that mostly warm the same cache;
  training fills the cache itself (locked per entry), so a separate prepare is optional.
* Home quota is 10 GB: the shipped Duke configs put environments, caches, checkpoints,
  Lightning and Slurm logs on scratch (purged periodically; copy what you keep) and
  only `validation_root` / `summary_root` in `runs/`.

## Cleanup

`CLEAN_BEFORE_TRAIN=true` removes `checkpoint_root` and `logs_root`;
`CLEAN_BEFORE_VALIDATE=true` removes `validation_root` (and `summary_root` unless
nested in it) — once, in the submitting controller (or `--local` run), after the
snapshot is written, never in array tasks. Refused when a target is `/`, `$HOME`,
an ancestor of `$HOME` or of the project, has fewer than three path components,
is not a directory, or overlaps any input/cache path, `slurm_logs` (snapshots) or
another output root. Checks use POSIX paths (also on Git Bash). `--dry-run` prints
`Would remove:` lines. Do not clean while older jobs still write there.

## Short Helios run (smoke test; marked: not executed by the author)

```bash
git clone <repo> mri_brest_2_0 && cd mri_brest_2_0
mkdir -p data/duke && ln -s /path/to/Clinical_and_Other_Features.xlsx /path/to/Imaging_Features.xlsx \
  /path/to/Annotation_Boxes.xlsx /path/to/Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx data/duke/
# image_root already points at the legacy tciaNifti (<SeriesInstanceUID>.nii.gz files)
cp experiment.conf smoke.conf
cat >> smoke.conf <<'EOF'
MAX_JOBS=1
TRAIN[epoch]=1
TRAIN[num_folds]=2
TRAIN[threshold_calibration_folds]=2
JOB_TRAIN[time]=02:00:00
JOB_VALIDATE[time]=01:00:00
PATHS[slurm_logs]=runs/smoke/slurm
PATHS[checkpoint_root]=runs/smoke/checkpoints
PATHS[logs_root]=runs/smoke/lightning_logs
PATHS[validation_root]=runs/smoke/validation
PATHS[summary_root]=runs/smoke/validation/summary
EOF
bash run_experiment.sh --show-config --config smoke.conf
bash run_experiment.sh --train --config smoke.conf --dry-run
T=$(bash run_experiment.sh --train --config smoke.conf | sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p')
V=$(bash run_experiment.sh --validate --config smoke.conf --dependency afterok:$T | sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p')
bash run_experiment.sh --summarize --config smoke.conf --dependency afterok:$V
```

## Duke run (full legacy profile)

Inputs (paths in `PATHS`): `Clinical_and_Other_Features.xlsx` (Oncotype score,
patient id), the NBIA digest `Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx`
(series metadata; **row order defines the phase order** in `duke_legacy_3d`, which is
wrong for most real Duke studies — `experiment.conf` therefore uses profile `general`,
see docs/data-and-tabular.md 3.1; not
tracked in the reference repository — download it from TCIA), `Imaging_Features.xlsx`
(`Patient ID` column), `Annotation_Boxes.xlsx`, and `image_root` with one
`<SeriesInstanceUID>.nii.gz` per series (produced by `python -m mribreast prepare`
download/convert commands or the historical `tciaNifti` tree). Caches
(`prepared_root`, `subtraction_root`) and `checkpoint_root` belong on scratch.

```bash
bash run_experiment.sh --show-config                 # expect 24 training rows
T=$(bash run_experiment.sh --train | sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p')
V=$(bash run_experiment.sh --validate --dependency afterok:$T | sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p')
bash run_experiment.sh --summarize --dependency afterok:$V
```

`summarize` also writes the manuscript tables and figures (`<summary_root>/paper`) when
`SUMMARIZE[paper_reference]` is set, as the campaign does (`configs/campaign/base.conf`). It runs in the same
job and Python environment as the summary, so `paper` needs no login-node Python. To regenerate them later
(another selector, more bootstrap draws) resubmit only `--summarize`.

Use `afterany` instead of `afterok` if a single failed array task should not
block validation of the others. Three alphas: `VALIDATE_GRID[fusion_alpha]='0.25|0.5|0.75'`
→ 72 validation tasks, no retraining.

## Lesion segmentation (MRI-CORE, box-prompted; job script checked with fake Slurm and a local CPU run, not yet on Helios)

A one-off preparation job, not a controller stage (`docs/segmentation-mri-core.md`). Its output is the
`PATHS[mask_manifest_file]` of `configs/duke_2d_mri_core_mask.conf`. `segment_mri_core.slurm` reads
that config (paths, `MODULES`, `PYTHON_*`, `JOB_TRAIN` account/partition, cohort keys from `TRAIN`),
checks every input on the login node, and submits itself as one GPU job. On the GH200 node it builds or
reuses `$PYTHON_VENV_ROOT/<arch>/segment-<hash>/`: the config's `PYTHON_PACKAGES` plus `einops` and
`torchvision`, with the module's NumPy/PyTorch as pip constraints, so pip picks the `torchvision` release
that matches the module torch. If no wheel matches (a non-PyPI torch build), add the cluster's
torchvision module to `MODULES`. Compute nodes must be able to read the `mri_foundation` checkout and
its git-ignored `pretrained_weights/{mri_foundation,sam_vit_b_01ec64}.pth` (copy them, about 0.8 GB).

```bash
git clone https://github.com/mazurowski-lab/mri_foundation.git ../mri_foundation   # default location
scp mri_foundation.pth sam_vit_b_01ec64.pth helios:<project>/../mri_foundation/pretrained_weights/
bash segment_mri_core.slurm --dry-run                       # checks inputs, prints sbatch + command
bash segment_mri_core.slurm -- --limit 5 --previews 5       # smoke run
bash segment_mri_core.slurm                                 # full cohort (default --previews 50)
```

Options: `--config FILE`, `--mri-foundation DIR` (or `MRI_FOUNDATION_REPO`), `--output-dir DIR`,
`--time`, `--dependency SPEC` (Slurm dependency; used by `pipeline.sh`), `--local`. Arguments after `--` go to `segment-mri-core` and override the defaults
(`--weights mri_core --device cuda --batch_size 16 --previews 50`). The log is
`<output_dir>/slurm-<jobid>.out`. Inspect `previews/*.png` after the smoke run (this also checks the box
axis convention). The job is resumable: resubmitting it skips finished studies with the same settings.
Exit code 1 = some studies failed (listed in `segmentation_qc.csv`).

## Local CPU runs (synthetic data)

```bash
python -m mribreast make-synthetic --out runs/synthetic/data
for s in train validate summarize; do bash run_experiment.sh --local --$s --config configs/synthetic_cpu_3d.conf; done
for s in train validate summarize; do bash run_experiment.sh --local --$s --config configs/synthetic_cpu_2d.conf; done
```

`synthetic_cpu_3d.conf`: legacy profile, ResNet10 at 32×32×16, image+tabular with
LASSO, `feature_model` xgboost|mlp (2 rows), alpha 0|0.5|1 (6 validations).
`synthetic_cpu_2d.conf`: general profile, 2D slices with the largest mask area,
`mask_mode` roi_crop|mask_channel (2 rows), alpha 0.5|1. On Windows use Git Bash;
paths are handed to native Python as `C:/...` (via `cygpath -m`).

## Tests

```bash
for t in tests/slurm/test_*.sh; do bash "$t"; done      # fake sbatch/python/module
MRI_BREAST_LEGACY_REPO=/path/to/mri_brest bash tests/slurm/test_grid.sh
python -m pytest tests/unit/test_controller_bash.py tests/unit/test_controller_cli_parity.py
```

## External cohorts: one acquisition flow (updated 2026-12-22; fake-Slurm tested, not yet run on Helios)

Images of the external cohorts are fetched and converted **only on Helios**; the local PC holds code, docs and
the committed lists. Contract: `docs/datasets/external-contract.md` (layout `<EXTERNAL_ROOT>/<dataset>/{meta,
download,nifti,masks}`, `cohort.csv`). One CPU job script for every dataset, `prepare_external.slurm`
(`DATASET=ispy2|tcga_breast|mama_mia|duke`; default `EXTERNAL_ROOT=$SCRATCH/external`):

| Stage | Command (`python -m mribreast.prepare.external …` unless noted) | Where |
|---|---|---|
| `fetch` | `external-fetch`: every file of `configs/datasets/<ds>.files.csv` -> `meta/` (resumable `.part` + `os.replace`, sha256 or row-count check, failures listed, exit 1) | login node (internet) |
| `select` | `external-select`: `configs/datasets/<ds>.selection.csv` + `meta/` -> `download_list.csv` (+ `selected_series.csv` / `tcga_dce_manifest.csv`), `selection_summary.json` | job (`afterok`) |
| `check` | `external-check`: fails if `download_list.csv` holds anything outside the selection; lists downloaded series / NIfTI no selection uses (`CHECK_ARGS=--strict` fails on them) | job (`afterok`) |
| `download` | `external-download`: array over the checked list (`DOWNLOAD_TASKS`, `%DOWNLOAD_CONCURRENT`), NBIA per series or Synapse per file -> `download/` | job array (`afterok:check`) |
| `convert` | `ispy2-convert` / `tcga-breast-convert` (arrays) / `mama-mia-convert` / `prepare dicom-to-nifti` (one task) -> `nifti/`, `masks/` | job (`afterany`) |
| `cohort` | `ispy2-tables` / `tcga-breast-tables`, then `external-cohort` -> `cohort.csv`, `cohort_audit.csv`, `masks_manifest.csv` (not for Duke) | job (`afterany`) |

```bash
DATASET=ispy2 bash prepare_external.slurm fetch                 # login node
DATASET=ispy2 bash prepare_external.slurm submit --dry-run      # print the 5 sbatch commands
DATASET=ispy2 bash prepare_external.slurm submit                # pilot (100 patients, 14.9 GB); SUBSET=full: 134.9 GB
DATASET=tcga_breast bash prepare_external.slurm submit          # 91 patients, 287 series, 16.1 GB
# MAMA-MIA: the Synapse token never goes into a job (submit strips $SYNAPSE from sbatch's environment)
read -rs SYNAPSE && export SYNAPSE                              # paste the token at the silent prompt
DATASET=mama_mia bash prepare_external.slurm fetch              # table, image listing, 1,506 expert masks (79.5 MB)
for s in select check download; do DATASET=mama_mia STAGE=$s bash prepare_external.slurm run; done  # ISPY1+NACT, 2.7 GB
DATASET=mama_mia FROM_STAGE=convert bash prepare_external.slurm submit
# Duke audit: which existing downloads / NIfTI no experiment uses
DATASET=duke bash prepare_external.slurm fetch
DATASET=duke STAGE=check CHECK_ARGS="--audit_only --download_root <dicom dir> --image_root <nifti dir>"   bash prepare_external.slurm run
```

* **Settings** (environment or `--export`): `DATASET EXTERNAL_ROOT SUBSET LIMIT FROM_STAGE ACCOUNT PARTITION LOG_DIR
  VENV_ROOT MODULES BASE_PYTHON DOWNLOAD_TASKS DOWNLOAD_CONCURRENT CONVERT_TASKS MAX_GB_PER_TASK CHECK_ARGS SELECTION
  AFTER BATCH PURGE_DICOM` (`BATCH=k/n`: part of the list for `STAGE=download … run`; `PURGE_DICOM=1`: Duke convert deletes
  verified DICOM, off by default; `SELECTION`: another selection file for select/check/download, e.g. the Duke full cohort; `AFTER`: Slurm
  dependency of the first submitted stage). Venv
  `$VENV_ROOT/<arch>/prepare-external-v1` (pandas, openpyxl, xlrd, pydicom, nibabel, filelock, scipy,
  scikit-learn, synapseclient), built once under `flock`.
* **Module:** chosen by architecture unless `MODULES` is set. On GH200 nodes (aarch64) `ML-bundle`, whose NumPy/Torch
  are pip constraints. On the x86_64 login node `Python/3.11.5`, because `ML-bundle` does not load there; that module
  has no NumPy, so pip installs it into the venv. The same holds for the other `prepare_*.slurm` scripts.
* **Account/partition:** optional `ACCOUNT`/`PARTITION`; empty = Slurm's default. Only the GH200 grant is
  verified and these jobs need no GPU, so pass the CPU grant Helios accepts.
* **Internet:** `fetch` runs on the login node. Outbound HTTPS from compute nodes is unverified; if the download
  array fails with connection errors, run `STAGE=download … run` on the login node (tmux, resumable), then
  `FROM_STAGE=convert … submit`.
* **What is downloaded** is derived from the committed selection only (`docs/datasets/*.md`): I-SPY2 T0 VOLSER DCE
  + FTV SEG; TCGA the 91 radiogenomics patients' DCE series; MAMA-MIA images of ISPY1 and NACT only (DUKE and
  ISPY2 images duplicate our own sources); Duke the series of the 261 Oncotype studies that the campaign profiles
  use.
* **Duke audit (2026-12-22, local digest):** `nbia-download --cohort outcome` fetches whole studies: 1,458 series,
  103.9 GB. The campaign profile (`general`, `phase_order=explicit`, `phase_count=4`) uses 1,028 series (85.0 GB);
  D01 (`duke_legacy_3d`, metadata order, 5 series) uses 1,303, including 196 non-fat-sat `ax t1` series. Union:
  1,380 series, 101.5 GB, so 78 series (2.4 GB) are downloaded and never used; without D01, 430 series (18.9 GB).
  `--cohort all` (368 GB) is used by no experiment. Subtraction (B04/B14/B15) is computed from the selected phases.
* The older per-dataset scripts `prepare_ispy2.slurm` and `prepare_tcga_breast.slurm` (layout `dicom/`, `tables/`;
  non-image inputs copied by hand) are superseded by this flow; their Python commands are reused unchanged.
  `prepare_mama_mia.slurm` is kept for the pooled cohort (next section) and the Duke box check.

## Pooled cohort images (`pipeline.sh` stage `pooled_data`, P2; added 2026-12-23; fake-Slurm and unit tested only, not run on Helios)

Prepares the images of the pooled pCR/receptor study (`docs/research/pooled-design.md` sections 2.1, 2.3, task P2)
and writes one phase record per study. Nothing here downloads on the local PC.

| Part | What | Where | Output |
|---|---|---|---|
| MAMA-MIA | `STAGE=fetch bash prepare_mama_mia.slurm` (tables + expert masks of all four collections, **images of ISPY1, ISPY2 and NACT only**: `IMAGE_COLLECTIONS`, DUKE refused), then `STAGE=convert` (lossless reorientation to LPS) | fetch: login node, `$SYNAPSE` in the environment only; convert: CPU job | `<MAMA_ROOT>/converted/{nifti/,masks/,study_table.csv,mask_manifest.csv,convert_audit.csv}` |
| Duke full cohort (W0.2) | `prepare_external.slurm` with `SELECTION=configs/datasets/duke_full.selection.csv` (`cohort=all`: every DCE phase of all 922 patients, plus the Oncotype profiles' series) into the same `<EXTERNAL_ROOT>/duke` tree; conversion skips existing NIfTI and backfills the series time into old sidecars. `DUKE_BATCHES` parts: download -> convert -> DICOM of verified series deleted (`PURGE_DICOM=1`, `dicom-to-nifti --purge_verified`) -> next part | select/check/download: always the login node, which waits for each conversion; convert: one CPU job per batch, the first after the Oncotype Duke conversion (`AFTER`) | `<EXTERNAL_ROOT>/duke/nifti/<uid>.nii.gz` + `_conversion/<uid>.json` (`acquisition_time_s`, `time_source`) |
| TCGA | the `external` stage (`tcga_breast`, reoriented to LPS) | as `external` | `<EXTERNAL_ROOT>/tcga_breast/{cohort.csv,tables/tcga_study_table.csv,nifti/}` |
| Phase records | `STAGE=phases bash prepare_mama_mia.slurm` -> `python -m mribreast.prepare.phases pooled-phases` (also `python -m mribreast.prepare pooled-phases`) | CPU job, `afterany` on the three parts; exits 3 without records when a selected study was never processed (`prepare/completeness.py`) | `<POOLED_ROOT>/{phase_records.csv,phase_audit.csv,phase_summary.json}` |

`CPU_ON_GPU=1` (no CPU grant; default 0) sends the CPU jobs of the stages `duke`, `external`, `pooled_data` and
`pooled_features` to the GPU account, one GPU per job:

| Job | Request | Parallel processes |
|---|---|---|
| Duke conversion (each batch) | 1 GPU, 72 cores, 119 GB, 6 h | `PACK_WORKERS=64` (`dicom-to-nifti --workers`) |
| TCGA / I-SPY2 conversion | the same, one job instead of the array | `CONVERT_TASKS=16` shards; logs in `<dataset>/logs/` |
| MAMA-MIA conversion | the same | `WORKERS=40` (`mama-mia-convert --workers`) |
| Radiomics | 1 GPU, 72 cores, 119 GB, 12 h; parts and assembly in one job | `PACK_WORKERS=40` shards; logs in `radiomics/logs/` |
| Cohort tables, phase records | 1 GPU, 4 cores | 1 |

`COMPUTE_INTERNET=1` is refused with it. Hours are booked as ledger kind `pack` (`PACK_HOURS` in `configs/pooled/budget.sh`).

```bash
read -rs SYNAPSE && export SYNAPSE             # paste the token at the silent prompt
bash pipeline.sh plan --only pooled_data       # what would run
bash pipeline.sh submit --only pooled_data     # needs the TCGA cohort (stage external) or its queued job
POOLED_DUKE_FULL=0 bash pipeline.sh submit --only pooled_data   # Duke: only the series already converted
```

* `phase_records.csv` (one row per usable study; P3/P5 read it): `patient_id, study_id, collection, source
  (mama_mia|tcga_breast|duke), plane, image_root, series_uids` (all phases, pre first, `|`), `n_phases, phase_times_s`
  (relative to the pre phase), `time_source` (`mama_mia_table|dicom_headers|dicom_acquisition_time`), `time_status`
  (`ok|missing|length_mismatch|not_increasing`), `primary_rule` (`time|index`), `pre_series, early_series, late_series`
  (the primary selection: NIfTI stems under `image_root`), `time_phases, time_series, time_early_s, time_late_s,
  early_rule, late_rule` (time rule), `index_phases, index_series` (index fallback, the pre-specified sensitivity
  analysis), `rules_agree, rule_version`. `phase_audit.csv` lists every candidate study (`included|excluded` + reason);
  `phase_summary.json` holds aggregates only (rule use, time status, agreement and median times per collection) and
  the input paths (incl. the MAMA-MIA mask manifest). The same job writes `<MAMA_ROOT>/converted/cohort.csv` (ISPY1, ISPY2
  and NACT with the study ids of the records): the `mama_mia_cohort_file` of the pooled runs. The external stage's own
  `mama_mia/cohort.csv` holds no I-SPY2 patients and is not used for them. A patient key may occur in one image source only (the job fails
  otherwise). The rule itself: `docs/imaging.md` section 9b.
* Overridable in `prepare_mama_mia.slurm`: `IMAGE_COLLECTIONS POOLED_ROOT TCGA_ROOT PHASE_SOURCES` (besides the
  existing settings); `pipeline.sh` passes absolute paths derived from `base.conf` `SCRATCH` and `EXTERNAL_ROOT`.

## Pooled lesion segmentation (`pipeline.sh` stage `pooled_seg`, P3; added 2026-12-23; fake-Slurm and unit tested only, not run on Helios)

`segment_mri_core.slurm` with `STAGE=train|eval|predict` (or `--stage`; unset = the Duke zero-shot job above, unchanged)
runs the pooled segmentation commands of `docs/segmentation-mri-core.md` section 9 in the same segmentation venv.
Inputs come from the environment and are passed to the jobs with `--export=ALL,...`: `POOLED_ROOT`
(`phase_records.csv`), `MAMA_ROOT` (`converted/mask_manifest.csv`, `raw/segmentations/expert`), `SEG_ROOT` (default
`$POOLED_ROOT/segmentation`), `BOXES` (default the config's `PATHS[annotation_boxes_file]`), optional `SEG_ARRAY`
(default `0-4`), `NNUNET_MANIFESTS` (space-separated), `NNUNET_DUKE_MASKS`, `TCGA_MASK_MANIFEST`.

| Stage | Jobs | Output |
|---|---|---|
| `train` | `pooled_seg_items` (16 CPUs, 48 GB, 6 h; skipped when `items/COMPLETE` exists), then the array `pooled_seg_train` (`--array=0-4`, 64 GB, 24 h per task; task id = `--fold`) | `items/`, `train/<fold>/` |
| `eval` | one GPU job: zero-shot MRI-CORE/SAM, the four LOCO models, nnU-Net files | `evaluation/{dice_per_case.csv,esm_s4_segmentation.csv,gate_g_s.json}` |
| `predict` | one GPU job: `pooled-seg-predict` then `pooled-seg-unify` (unify also runs after exit 1 = some studies failed) | `predict/`, `unified/mask_manifest.csv` |

```bash
bash pipeline.sh submit --only pooled_seg                         # all three, chained by dependencies
STAGE=train bash segment_mri_core.slurm --dry-run                 # by hand: prints the sbatch lines
STAGE=train SEG_ARRAY=4 bash segment_mri_core.slurm -- --steps 200   # smoke: only the final fold, short
```

`pipeline.sh` skips complete folds/evaluation, reuses queued jobs (`pooled.seg.{items,train,eval,predict}` in
`jobs.tsv`) and shows items, folds, the gate status and the unified manifest in `status`. Resource numbers are
estimates, not measurements. Logs: `<SEG_ROOT>/pooled_seg_<stage>-<jobid>.out` (`-%A_%a` for the array).

## Pooled features (`pipeline.sh` stage `pooled_features`, P5; added 2026-12-23; fake-Slurm and unit tested only, not run on Helios)

`pooled_features.slurm` computes the per-study image features of all collections from the unified masks. What is computed:
`docs/segmentation-mri-core.md` section 10 (embeddings) and `docs/radiomics.md`.

| `STAGE` | Jobs | Output under `FEATURES_ROOT` |
|---|---|---|
| `mricore` | one GPU job (24 GB, 12 h) | `mricore/mricore_pooled.csv` + audit, provenance, cache |
| `radiomics` | CPU array of `RADIOMICS_SHARDS` tasks (2 CPUs, 8 GB, 12 h each) that fill the cache, then the job `merge` (`afterany`), which computes what is missing and writes the table | `radiomics/radiomics_pooled.csv` + audit, manifest, cache |
| `merge` | only that last job | as above |

```bash
bash pipeline.sh submit --only pooled_features
STAGE=mricore bash pooled_features.slurm submit --dry-run          # by hand: prints the sbatch line
STAGE=mricore bash pooled_features.slurm submit -- --limit 3       # smoke run: writes mricore_pooled_limit3.csv
STAGE=radiomics PHASE_RULE=index bash pooled_features.slurm submit # sensitivity: writes radiomics_pooled_index.csv
```

* Both jobs resume from per-study caches: a job killed at its time limit is submitted again and continues.
* A finished table is skipped even when the masks changed later; the stage then prints a note. `--force` runs the jobs
  again, and only the studies whose files changed are recomputed.
* `status` shows the number of studies and of failed studies per table. Failures are in `*_audit.csv`.
* Environment: `POOLED_ROOT`, `FEATURES_ROOT`, `PHASE_RECORDS`, `MASKS`, `MRICORE_REPO`, `CHECKPOINT`, `VENV_ROOT`,
  `LOG_DIR`, `GPU_ACCOUNT`, `GPU_PARTITION`, and `ACCOUNT`/`PARTITION` for the CPU jobs.
* The first radiomics task builds its venv and compiles PyRadiomics 3.0.1 (no wheel for Python >= 3.10). This needs a C
  compiler and package-index access on the node and is **not verified on Helios**. Try it first with
  `STAGE=radiomics RADIOMICS_SHARDS=1 bash pooled_features.slurm submit -- --limit 3`.
* Resources are estimates. Logs: `<SCRATCH>/slurm/pooled_features_<stage>-<jobid>.out`.

## Pooled study (`pipeline.sh` stage `pooled`, P7; added 2026-12-23; fake-Slurm and synthetic CPU runs only, not run on Helios)

Runs, fixed settings, naming, gates and budget: `configs/pooled/README.md`.

```bash
bash configs/pooled/submit.sh --list                         # every run: tier, trainings, estimated GPU hours
bash pipeline.sh plan --only pooled                          # what would start, and why the rest waits
bash pipeline.sh submit --only pooled                        # tiers gates + primary
POOLED_TIERS=secondary bash pipeline.sh submit --only pooled # explicit: another tier (also optional, deferred)
POOLED_RUNS=F01 POOLED_FINAL=1 bash pipeline.sh submit --only pooled   # last step: final model on TCGA
bash pipeline.sh status                                      # gate decision, plan state, unfinished runs, GPU budget
bash configs/pooled/submit.sh --status                       # every run: done, changed inputs, queued, failed
bash configs/pooled/submit.sh --set-hours-3d=1.4             # measured hours of one 3D training (after G01)
```

Order on Helios: `pooled_seg` (gate G-S) -> submit (G01, G02) -> submit again: `gates.py` writes
`runs/pooled/gates/decision.json` on the login node (standard library Python, seconds) -> fill in, fix and commit the
analysis plan -> submit again (primary) -> `POOLED_TIERS=secondary` -> final models. Tables and figures:
`python -m mribreast paper --study pcr|receptor` (`docs/article/figures-and-tables.md`, "Pooled papers"). No Slurm script or
pipeline stage runs it; see step 10 of `docs/pooled-runbook.md`.

* The guard (`configs/pooled/guard.sh`) is checked by `submit.sh` and again when the controller reads the run file, so
  `run_experiment.sh --train --config configs/pooled/P01_R2__pcr.conf` by hand is refused too. It is checked at
  submission: a job already queued is not stopped by a later change of the plan.
* Roots: `$SCRATCH/pooled_v1/...` and `runs/pooled/{validation,summary}`; gate runs `$SCRATCH/pooled_v1/gates/...` and
  `runs/pooled/gates/`.
* Must be put on Helios by hand: the MedicalNet weights (README) at `MEDICALNET_WEIGHTS`.
* **Ledger** (`runs/pooled/ledger.tsv`, `POOLED_LEDGER`; `configs/pooled/budget.sh`): `submit.sh` writes every job with its
  Slurm id, estimated GPU-h and, from `sacct`, measured GPU-h; `pipeline.sh` adds the segmentation and embedding jobs. A run
  with a live job in the ledger is `queued`, whoever submitted it. Starting a study run with `run_experiment.sh` by hand is
  refused.
* **Budget**: a job that would take the committed hours above 400 is refused. Segmentation and embeddings count with their
  full 70 GPU-h allowance from the start. Tier `deferred` also has to leave room for all planned runs and a 40 GPU-h reserve.
* **Crop warm-up**: before the first training of every distinct crop cache, `submit.sh` queues one `--prepare` job
  (`pool_prepare`, 1 GPU, 16 CPUs, 64 GB, 6 h limit, estimated 1.5 h; ledger kind `warm`); trainings that read these crops
  depend on it (`afterok`). Rules, `POOLED_WARMUP=gpu|cpu|0`: `configs/pooled/README.md`, "Crop warm-up".
* **Changed inputs**: `submit.sh` compares the SHA-256 of the cohort, phase, mask, box, feature and weight files with
  `input_fingerprints` in the `train_manifest.json` of every finished run and reports `CHANGED INPUTS` instead of `done`. It
  needs the checkpoint directory; if scratch was purged, the run counts as done unchecked. Images are not compared here.
* **Failed training**: its validation (`afterok`) can stay pending for ever. `submit.sh` reports this, cancels that job of its
  own (`scancel`) and submits the run again. When the training finished and only the evaluation failed, only the evaluation
  is submitted.
* **Long runs**: when one array task is estimated above 38 h (48 h limit with a 25 % margin), the training is queued twice or
  more in a row (`afterany`); finished ensemble members are kept, and the validation waits for the last job.
* `pooled_seg`: a fold counts as complete only with at least `SEG_MIN_STEPS` (6000) steps in its `train_manifest.json`.
* The `F*` runs need TCGA lesion masks in the unified manifest (`tcga-les-check`, `tcga-les-convert`;
  `docs/datasets/tcga-breast-radiogenomics.md` §5.3). Neither the guard nor `submit.sh` checks for them.

## Differences from the reference controller

* Python entry point `python -m mribreast <stage>` with **all** stage fields and
  explicit booleans (legacy: per-module CLIs, presence flags, `--feature_groups a b`,
  hyphenated summary flags, `--experiment_id cfg<hash>` computed in Bash).
* `--prepare`, `--local`, `--show-config`; `JOB_PREPARE`.
* Keys/types/choices from fields.tsv instead of hard-coded key lists; type,
  range and combination checks before submission (legacy checked only booleans,
  `target_size` and resources).
* A key in both `TRAIN` and `TRAIN_GRID` is an error (legacy: grid silently won).
* Snapshot also freezes `fields.tsv` and records the code version; run dirs are
  `run-<stage>-<time>.*` (legacy `run.*`).
* `flock` fallback (mkdir lock); environment check also verifies NumPy/PyTorch
  versions and `python -m mribreast --help`; `PYTHON_VENV_ROOT` may be a venv.
* Summary log names use `%x-%j` (no array).
