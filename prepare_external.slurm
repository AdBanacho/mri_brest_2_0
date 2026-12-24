#!/bin/bash -l
# prepare_external.slurm -- external cohorts on Helios, one flow for every dataset (CPU only):
#   fetch (login node) -> select -> check -> download (array) -> convert (array) -> cohort
# Contract: docs/datasets/external-contract.md; usage: docs/slurm.md "External cohorts".
#
# Login node (has internet), from the project root:
#   DATASET=ispy2 bash prepare_external.slurm fetch [--dry-run]    # configs/datasets/ispy2.files.csv -> meta/
#   DATASET=ispy2 bash prepare_external.slurm submit [--dry-run]   # queue select -> ... -> cohort
#   DATASET=ispy2 SUBSET=full bash prepare_external.slurm submit   # I-SPY2: pilot (default) or full
#   DATASET=tcga_breast STAGE=download bash prepare_external.slurm run   # one stage here (resumable)
# MAMA-MIA images need the Synapse token, which never goes into a job: run the download on the login node,
# then queue the rest:
#   read -rs SYNAPSE && export SYNAPSE   # interactive shell only; paste the token at the silent prompt
#   DATASET=mama_mia bash prepare_external.slurm fetch
#   for s in select check download; do DATASET=mama_mia STAGE=$s bash prepare_external.slurm run; done
#   DATASET=mama_mia FROM_STAGE=convert bash prepare_external.slurm submit
# Duke: selection/check/download use the same commands (no cohort stage: Duke has its own loader). Audit an
# existing Duke download against the experiments' selection:
#   DATASET=duke STAGE=check CHECK_ARGS="--audit_only --download_root <dicom dir> --image_root <nifti dir>" \
#     bash prepare_external.slurm run
#
# Settings (environment or sbatch --export): DATASET (ispy2|tcga_breast|mama_mia|duke, required) EXTERNAL_ROOT
#   SUBSET LIMIT FROM_STAGE ACCOUNT PARTITION LOG_DIR VENV_ROOT MODULES BASE_PYTHON DOWNLOAD_TASKS
#   DOWNLOAD_CONCURRENT CONVERT_TASKS MAX_GB_PER_TASK CHECK_ARGS SELECTION AFTER BATCH PURGE_DICOM
# SELECTION: another selection file for select/check/download (default configs/datasets/<dataset>.selection.csv),
#   e.g. configs/datasets/duke_full.selection.csv (Duke full cohort, pipeline.sh stage pooled_data).
# AFTER: Slurm dependency of the first submitted stage (e.g. afterany:<job>), so two chains never write one tree.
# ACCOUNT/PARTITION: optional; empty = Slurm's default. Only the GH200 GPU grant is verified (docs/slurm.md);
# these jobs need no GPU, so pass the CPU grant Helios accepts.
# Internet: fetch must run on the login node. Outbound HTTPS from compute nodes is UNVERIFIED; if the download
# array fails with connection errors, run STAGE=download with `run` on the login node (tmux; resumable), then
# FROM_STAGE=convert submit.
#SBATCH --job-name=prepare_external
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/prepare_external-%A_%a.out
#SBATCH --error=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/prepare_external-%A_%a.err
set -euo pipefail
set +x   # never trace: the environment may hold $SYNAPSE
export LC_ALL=C
fail() { printf 'prepare_external: %s\n' "$*" >&2; exit 2; }

SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
DATASET=${DATASET:-}
EXTERNAL_ROOT=${EXTERNAL_ROOT:-$SCRATCH/external}
SUBSET=${SUBSET:-}
LIMIT=${LIMIT:-0}
FROM_STAGE=${FROM_STAGE:-select}
ACCOUNT=${ACCOUNT:-}
PARTITION=${PARTITION:-}
LOG_DIR=${LOG_DIR:-$SCRATCH/slurm}
VENV_ROOT=${VENV_ROOT:-$SCRATCH/.venvs}
# ML-bundle exists only for aarch64 (GH200 nodes). The x86_64 login node, where fetch/download run, gets plain Python.
if [[ "$(uname -m)" == x86_64 ]]; then DEFAULT_MODULE=Python/3.11.5; else DEFAULT_MODULE=ML-bundle; fi
MODULES=${MODULES-$DEFAULT_MODULE}
REORIENT_TO=${REORIENT_TO-LPS}   # common axes of all collections: cohort stage, Duke while converting; empty = skip
BASE_PYTHON=${BASE_PYTHON:-python3}
DOWNLOAD_TASKS=${DOWNLOAD_TASKS:-8}
DOWNLOAD_CONCURRENT=${DOWNLOAD_CONCURRENT:-4}
CONVERT_TASKS=${CONVERT_TASKS:-16}
MAX_GB_PER_TASK=${MAX_GB_PER_TASK:-200}
CHECK_ARGS=${CHECK_ARGS:-}
SELECTION=${SELECTION:-}
BATCH=${BATCH:-}                 # k/n: STAGE=download fetches only part k (0-based) of n (login node; jobs use the array)
PURGE_DICOM=${PURGE_DICOM:-0}   # 1: Duke convert deletes the DICOM of each series whose NIfTI was read back and equals it
AFTER=${AFTER:-}
# 1: no CPU grant. convert and cohort run as jobs with one GPU on the GPU account; convert fills the 72 cores that come
# with the card (Slurm bills one GPU = 72 cores = 119 GB), so the array becomes one job with parallel processes.
CPU_ON_GPU=${CPU_ON_GPU:-0}
PACK_WORKERS=${PACK_WORKERS:-64}
if [[ "$CPU_ON_GPU" == 1 ]]; then
  ACCOUNT=${GPU_ACCOUNT:-plgvirtudrel2026-gpu-gh200} PARTITION=${GPU_PARTITION:-plgrid-gpu-gh200}
fi
STAGES=(select check download convert cohort)

case "$DATASET" in ispy2|tcga_breast|mama_mia|duke) ;; *) fail "DATASET must be ispy2, tcga_breast, mama_mia or duke (got '$DATASET')";; esac
[[ -z "$BATCH" || "$BATCH" =~ ^[0-9]+/[1-9][0-9]*$ ]] || fail "BATCH must be k/n (got '$BATCH')"
[[ "$PURGE_DICOM" == 0 || "$PURGE_DICOM" == 1 ]] || fail "PURGE_DICOM must be 0 or 1"
[[ "$CPU_ON_GPU" == 0 || "$CPU_ON_GPU" == 1 ]] || fail "CPU_ON_GPU must be 0 or 1"
[[ "$PACK_WORKERS" =~ ^[1-9][0-9]*$ ]] || fail "PACK_WORKERS must be a positive integer"
case "$SUBSET" in ""|pilot|full) ;; *) fail "SUBSET must be pilot or full";; esac
[[ "$LIMIT" =~ ^[0-9]+$ ]] || fail "LIMIT must be a non-negative integer"
[[ " ${STAGES[*]} " == *" $FROM_STAGE "* ]] || fail "FROM_STAGE must be one of: ${STAGES[*]}"

if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT=$SLURM_SUBMIT_DIR
else PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); fi
SELF=$PROJECT_ROOT/prepare_external.slurm
ROOT=$EXTERNAL_ROOT/$DATASET
META=$ROOT/meta

# Convert stage of each dataset runs as one task where the converter writes whole-dataset tables.
convert_tasks() { [[ "$CPU_ON_GPU" == 0 ]] || { printf 1; return; }; case "$DATASET" in ispy2|tcga_breast) printf '%s' "$CONVERT_TASKS" ;; *) printf 1 ;; esac; }
selection_value() { # key -> value of configs/datasets/<dataset>.selection.csv ('|' -> ' ')
  awk -F, -v key="$1" '$1 == key {print $2; exit}' "$PROJECT_ROOT/configs/datasets/$DATASET.selection.csv" | tr '|' ' '
}

# ----------------------------------------------------------------------------- Python environment
python_env() {
  export PYTHONNOUSERSITE=1
  local m
  for m in $MODULES; do module load "$m"; done
  export PYTHONNOUSERSITE=1
  # Own small venv on scratch (home quota 10 GB), built once under an exclusive lock.
  ENV_DIR=$VENV_ROOT/$(uname -m)/prepare-external-v1
  mkdir -p "$(dirname "$ENV_DIR")"
  local lock_dir="" waited=0
  if command -v flock >/dev/null 2>&1; then
    exec {LOCK_FD}>"$ENV_DIR.lock"
    flock -x "$LOCK_FD"
  else   # atomic mkdir lock (no flock); remove $ENV_DIR.lock.d if a killed job left it
    lock_dir=$ENV_DIR.lock.d
    until mkdir -- "$lock_dir" 2>/dev/null; do
      ((waited++ < ${ENV_LOCK_TIMEOUT:-7200})) || fail "timed out waiting for $lock_dir"
      sleep 1
    done
  fi
  if [[ ! -f "$ENV_DIR/.ready" ]]; then
    "$BASE_PYTHON" -m venv --system-site-packages --clear "$ENV_DIR"
    # Plain x86_64 Python has neither package (pip show exits 1): no constraints, pip installs numpy itself.
    { "$BASE_PYTHON" -m pip show numpy torch || [[ "$(uname -m)" == x86_64 ]]; } | awk '$1 == "Name:" {n = tolower($2)} $1 == "Version:" {print n "==" $2}' > "$ENV_DIR/constraints.txt"
    PIP_CONFIG_FILE=/dev/null PIP_USER=false PIP_NO_CACHE_DIR=1 "$ENV_DIR/bin/python" -m pip install --constraint "$ENV_DIR/constraints.txt" \
      'pandas>=2.0,<2.3' 'openpyxl>=3.1' 'xlrd>=2.0' 'pydicom>=2.4' 'nibabel>=5.0' 'filelock>=3.12' \
      'scipy>=1.10' 'scikit-learn>=1.3,<1.8' 'synapseclient>=4.4'
    touch "$ENV_DIR/.ready"
  fi
  if [[ -n "$lock_dir" ]]; then rm -rf -- "$lock_dir"; else exec {LOCK_FD}>&-; fi
  export PYTHONPATH=$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
}
py() { "$ENV_DIR/bin/python" -m "$@"; }

# ----------------------------------------------------------------------------- login node: fetch
fetch() {
  local dry=$1
  [[ "$DATASET" != mama_mia || "$dry" == true || -n "${SYNAPSE:-}" ]] ||
    fail "mama_mia lists auth=synapse files: run  read -rs SYNAPSE && export SYNAPSE  in this shell first and paste the token (never on a command line or in a file)"
  cd "$PROJECT_ROOT"
  python_env
  local -a extra=()
  [[ "$dry" != true ]] || extra=(--dry_run)
  py mribreast.prepare.external external-fetch --dataset "$DATASET" --external_root "$EXTERNAL_ROOT" "${extra[@]}"
}

# ----------------------------------------------------------------------------- login node: submit the chain
submit() {
  local dry=$1 id deps=$AFTER stage started=false tasks
  [[ "$CPU_ON_GPU" == 0 || "$FROM_STAGE" == convert || "$FROM_STAGE" == cohort ]] ||
    fail "CPU_ON_GPU=1: downloads never hold a GPU; run select, check and download with 'run' on the login node, then FROM_STAGE=convert submit"
  if [[ "$FROM_STAGE" == select || "$FROM_STAGE" == check || "$FROM_STAGE" == download ]]; then
    [[ "$DATASET" != mama_mia ]] || fail "mama_mia: the Synapse token never goes into a job; run select, check and download with 'run' on the login node, then FROM_STAGE=convert submit"
    [[ "$dry" == true || -d "$META" ]] || fail "$META missing: run 'DATASET=$DATASET bash prepare_external.slurm fetch' first"
  fi
  local -a common=(--chdir="$PROJECT_ROOT"
                   --output="$LOG_DIR/prepare_external-%x-%A_%a.out" --error="$LOG_DIR/prepare_external-%x-%A_%a.err")
  [[ -z "$ACCOUNT" ]] || common+=(--account="$ACCOUNT")
  [[ -z "$PARTITION" ]] || common+=(--partition="$PARTITION")
  [[ "$dry" == true ]] || mkdir -p "$LOG_DIR"   # Slurm cannot create the --output directory
  for stage in "${STAGES[@]}"; do
    [[ "$stage" == "$FROM_STAGE" ]] && started=true
    [[ "$started" == true ]] || continue
    [[ "$stage" != cohort || "$DATASET" != duke ]] || continue
    local -a args=("${common[@]}" --job-name="ext_${DATASET}_$stage"
                   --export="ALL,STAGE=$stage,DATASET=$DATASET,EXTERNAL_ROOT=$EXTERNAL_ROOT,SUBSET=$SUBSET,LIMIT=$LIMIT,VENV_ROOT=$VENV_ROOT,MAX_GB_PER_TASK=$MAX_GB_PER_TASK,SELECTION=$SELECTION,PURGE_DICOM=$PURGE_DICOM,CPU_ON_GPU=$CPU_ON_GPU,PACK_WORKERS=$PACK_WORKERS,CONVERT_TASKS=$CONVERT_TASKS,BATCH=,AFTER=")
    case "$stage" in
      select|check) args+=(--time=00:30:00 --mem=8G) ;;
      download) args+=(--array="0-$((DOWNLOAD_TASKS - 1))%$DOWNLOAD_CONCURRENT" --time=24:00:00 --mem=8G) ;;
      convert) tasks=$(convert_tasks); args+=(--array="0-$((tasks - 1))" --time=12:00:00 --mem=32G) ;;
      cohort) args+=(--time=01:00:00 --mem=8G) ;;
    esac
    if [[ "$CPU_ON_GPU" == 1 ]]; then
      args+=(--gres=gpu:1)
      [[ "$stage" != convert ]] || args+=(--cpus-per-task=72 --mem=119G --time=06:00:00)   # the last value counts
    fi
    [[ -z "$deps" ]] || args+=(--dependency="$deps")
    if [[ "$dry" == true ]]; then
      printf 'sbatch'; printf ' %q' "${args[@]}" "$SELF"; printf '\n'
      id="<$stage>"
    else
      id=$(env -u SYNAPSE sbatch --parsable "${args[@]}" "$SELF")   # the token never reaches a job
      id=${id%%;*}
      printf '%s: Slurm ID %s\n' "$stage" "$id"
    fi
    # select and check must succeed; convert/cohort run on whatever was downloaded (stages are resumable)
    case "$stage" in select|check) deps="afterok:$id" ;; *) deps="afterany:$id" ;; esac
  done
}

# ----------------------------------------------------------------------------- one stage (job or login node)
run_stage() {
  local stage=${STAGE:-} shard=${SLURM_ARRAY_TASK_ID:-0} shards=${SLURM_ARRAY_TASK_COUNT:-1}
  case "$stage" in
    select|check) [[ -d "$META" ]] || fail "$META missing: run 'DATASET=$DATASET bash prepare_external.slurm fetch' on the login node" ;;
    download|convert) [[ -f "$ROOT/download_list.csv" ]] || fail "$ROOT/download_list.csv missing: run STAGE=select first" ;;
    cohort) [[ "$DATASET" != duke ]] || fail "Duke has no cohort stage (its own loader reads the NBIA digest)" ;;
    *) fail "STAGE must be one of: ${STAGES[*]} (got '$stage')" ;;
  esac
  [[ "$stage" != download || "$DATASET" != mama_mia || -n "${SYNAPSE:-}" ]] ||
    fail "mama_mia download needs \$SYNAPSE: run it with 'run' on the login node"
  cd "$PROJECT_ROOT"
  python_env
  local -a sel=(--dataset "$DATASET" --external_root "$EXTERNAL_ROOT" --limit "$LIMIT")
  [[ -z "$SUBSET" ]] || sel+=(--subset "$SUBSET")
  [[ -z "$SELECTION" ]] || sel+=(--selection "$SELECTION")
  case "$stage" in
    select) py mribreast.prepare.external external-select "${sel[@]}" ;;
    check)
      local -a extra=()
      [[ -z "$CHECK_ARGS" ]] || read -r -a extra <<< "$CHECK_ARGS"
      py mribreast.prepare.external external-check "${sel[@]}" "${extra[@]}" ;;
    download)
      [[ -z "$BATCH" ]] || { shard=${BATCH%/*}; shards=${BATCH#*/}; }
      py mribreast.prepare.external external-download "${sel[@]}" --shard "$shard" --num_shards "$shards" \
        --max_gb "$MAX_GB_PER_TASK" ;;
    convert) convert_stage "$shard" "$shards" ;;
    cohort) cohort_stage ;;
  esac
}

convert_packed() { # the shards of the array as processes of this job; fails when one of them fails
  local k failed=0 log; local -a pids=()
  mkdir -p -- "$ROOT/logs"
  for ((k = 0; k < CONVERT_TASKS; k++)); do
    log=$ROOT/logs/convert-${SLURM_JOB_ID:-local}-$k.log
    ( CPU_ON_GPU=0; convert_stage "$k" "$CONVERT_TASKS" ) > "$log" 2>&1 & pids+=($!)
  done
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}" || { failed=$((failed + 1)); printf 'part %s of %s failed: %s\n' "$k" "$CONVERT_TASKS" "$ROOT/logs/convert-${SLURM_JOB_ID:-local}-$k.log" >&2; }
  done
  printf 'convert: %s parts, %s failed (logs: %s)\n' "$CONVERT_TASKS" "$failed" "$ROOT/logs"
  ((failed == 0))
}
convert_stage() {
  local shard=$1 shards=$2
  local -a workers=()
  if [[ "$CPU_ON_GPU" == 1 ]]; then
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
    case "$DATASET" in ispy2|tcga_breast) convert_packed; return ;; *) workers=(--workers "$PACK_WORKERS") ;; esac
  fi
  case "$DATASET" in
    ispy2)
      py mribreast.prepare.ispy2 ispy2-convert --selected "$ROOT/selected_series.csv" --download_root "$ROOT/download" \
        --image_root "$ROOT/nifti" --mask_root "$ROOT/masks" --report_dir "$ROOT/reports" \
        --shard "$shard" --num_shards "$shards" ;;
    tcga_breast)
      local -a part=()
      [[ "$shards" -le 1 ]] || part=(--shard "$shard/$shards")
      py mribreast.prepare.tcga_breast tcga-breast-convert --manifest "$ROOT/tcga_dce_manifest.csv" \
        --download_root "$ROOT/download" --output_root "$ROOT/nifti" "${part[@]}" ;;
    mama_mia)
      local -a collections
      read -r -a collections <<< "$(selection_value image_collections)"
      py mribreast.prepare.mama_mia mama-mia-convert --table "$META/41597_2025_4707_MOESM2_ESM.xlsx" \
        --images_root "$ROOT/download/images" --masks_root "$META/segmentations/expert" --out_root "$ROOT" \
        --collections "${collections[@]}" ${workers[@]+"${workers[@]}"} ;;
    duke)
      local -a purge=()
      [[ "$PURGE_DICOM" == 0 ]] || purge=(--purge_verified)
      # Duke has no cohort stage: its images get the common axes here, before the verified DICOM is deleted.
      [[ -z "$REORIENT_TO" ]] || purge+=(--orientation "$REORIENT_TO")
      py mribreast.prepare dicom-to-nifti --download_root "$ROOT/download" --image_root "$ROOT/nifti" "${purge[@]}" ${workers[@]+"${workers[@]}"} ;;
  esac
}

cohort_stage() {
  case "$DATASET" in
    ispy2)
      py mribreast.prepare.ispy2 ispy2-tables --clinical_file "$META/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx" \
        --selected "$ROOT/selected_series.csv" --report_dir "$ROOT/reports" \
        --ancillary_file "$META/Full-Collection-Ancillary-Patient-Information-file.xlsx" --output_dir "$ROOT/tables" ;;
    tcga_breast)
      local -a phases=() extra=() f
      if [[ -d "$ROOT/nifti/_phases" ]]; then
        while IFS= read -r -d '' f; do phases+=("$f"); done < <(find "$ROOT/nifti/_phases" -name 'tcga_phases*.csv' -print0 | sort -z)
      fi
      [[ ${#phases[@]} -eq 0 ]] || extra=(--phases "${phases[@]}")
      py mribreast.prepare.tcga_breast tcga-breast-tables --raw_dir "$META" --output_dir "$ROOT/tables" \
        --gdc_patient "$META/nationwidechildrens.org_clinical_patient_brca.txt" "${extra[@]}" ;;
  esac
  # Lossless axis permutation/flip to the Duke codes (sagittal I-SPY2/TCGA would otherwise fail the orientation
  # audit of the external check); REORIENT_TO= (empty) skips it.
  [[ -z "$REORIENT_TO" ]] || py mribreast.prepare.external external-reorient --dataset "$DATASET"     --external_root "$EXTERNAL_ROOT" --to "$REORIENT_TO"
  py mribreast.prepare.external external-cohort --dataset "$DATASET" --external_root "$EXTERNAL_ROOT"
}

mode=${1:-}
dry=false
[[ "${2:-}" != --dry-run ]] || dry=true
case "$mode" in
  fetch) fetch "$dry" ;;
  submit) submit "$dry" ;;
  run) run_stage ;;
  "") [[ -n "${SLURM_JOB_ID:-}" ]] || fail "usage: DATASET=<ds> bash prepare_external.slurm fetch|submit [--dry-run] | run (with STAGE=...)"
      run_stage ;;
  *) fail "unknown mode '$mode' (fetch|submit|run)" ;;
esac
