#!/bin/bash -l
# prepare_ispy2.slurm -- I-SPY2 baseline (T0) DCE + FTV masks on Helios: select, download, convert, tables.
# Documentation: docs/datasets/ispy2.md ("Helios").
#
# Login node (has internet; no Python needed):
#   bash prepare_ispy2.slurm fetch [--dry-run]    # NBIA series listings + clinical/ancillary tables -> $OUT_ROOT/meta
#   bash prepare_ispy2.slurm submit [--dry-run]   # queues select -> download array -> convert array -> tables
#   SUBSET=full bash prepare_ispy2.slurm submit   # all 982 patients (default SUBSET=pilot: 100 balanced patients)
# One stage by hand (e.g. after fixing a failure; stages are resumable):
#   sbatch -A <account> -p <partition> --array=0-7%4 --export=ALL,STAGE=download,SUBSET=pilot prepare_ispy2.slurm
#
# Stages (STAGE=select|download|convert|tables) run `python -m mribreast.prepare.ispy2 ispy2-<stage>`:
#   select   offline, from $OUT_ROOT/meta (written by `fetch`) -> $OUT_ROOT/selected_series.csv (+ _pilot.csv)
#   download NBIA getImage per series -> $OUT_ROOT/dicom/<SeriesUID>/ (array; needs OUTBOUND INTERNET on the
#            compute node, which is UNVERIFIED on Helios; fallback: run `STAGE=download bash prepare_ispy2.slurm run`
#            on the login node inside tmux - it is resumable)
#   convert  phase split + DICOM->NIfTI + SEG->mask -> $OUT_ROOT/nifti, $OUT_ROOT/masks, $OUT_ROOT/reports (array)
#   tables   labels, Duke-like study tables, mask_manifest.csv, summary -> $OUT_ROOT/tables
#
# Overridable via the environment / --export: OUT_ROOT SUBSET(pilot|full) LIMIT ACCOUNT PARTITION LOG_DIR
#   DOWNLOAD_TASKS DOWNLOAD_CONCURRENT CONVERT_TASKS MAX_GB_PER_TASK VENV_ROOT MODULES BASE_PYTHON PILOT_SIZE
# ACCOUNT/PARTITION: optional; empty = Slurm's default account/partition. No CPU grant is verified in
# docs/slurm.md, so set them (or sbatch -A/-p) to the grant Helios accepts for CPU jobs.
#SBATCH --job-name=prepare_ispy2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/prepare_ispy2-%A_%a.out
#SBATCH --error=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/prepare_ispy2-%A_%a.err
set -euo pipefail
export LC_ALL=C
fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }

SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
OUT_ROOT=${OUT_ROOT:-$SCRATCH/data/ispy2}
SUBSET=${SUBSET:-pilot}
LIMIT=${LIMIT:-0}
ACCOUNT=${ACCOUNT:-}
PARTITION=${PARTITION:-}
LOG_DIR=${LOG_DIR:-$SCRATCH/slurm}
DOWNLOAD_TASKS=${DOWNLOAD_TASKS:-8}
DOWNLOAD_CONCURRENT=${DOWNLOAD_CONCURRENT:-4}
CONVERT_TASKS=${CONVERT_TASKS:-16}
MAX_GB_PER_TASK=${MAX_GB_PER_TASK:-200}
PILOT_SIZE=${PILOT_SIZE:-100}
VENV_ROOT=${VENV_ROOT:-$SCRATCH/.venvs}
# ML-bundle exists only for aarch64 (GH200 nodes). The x86_64 login node, where fetch/download run, gets plain Python.
if [[ "$(uname -m)" == x86_64 ]]; then DEFAULT_MODULE=Python/3.11.5; else DEFAULT_MODULE=ML-bundle; fi
MODULES=${MODULES:-$DEFAULT_MODULE}
BASE_PYTHON=${BASE_PYTHON:-python3}
NBIA=${NBIA:-https://services.cancerimagingarchive.net/nbia-api/services/v1}
TCIA_FILES=${TCIA_FILES:-https://www.cancerimagingarchive.net/wp-content/uploads}
META=$OUT_ROOT/meta
case "$SUBSET" in pilot|full) ;; *) fail "SUBSET must be pilot or full, got '$SUBSET'";; esac
[[ "$LIMIT" =~ ^[0-9]+$ ]] || fail "LIMIT must be a non-negative integer"

SELF=$(realpath -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=$(dirname -- "$SELF")

# ----------------------------------------------------------------------------- login node: fetch (curl only)
fetch() {
  local dry=$1 item name url
  local -a items=(
    "getSeries_ISPY2.json $NBIA/getSeries?Collection=ISPY2&format=json"
    "getSeries_ACRIN-6698.json $NBIA/getSeries?Collection=ACRIN-6698&format=json"
    "ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx $TCIA_FILES/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx"
    "Full-Collection-Ancillary-Patient-Information-file.xlsx $TCIA_FILES/Full-Collection-Ancillary-Patient-Information-file.xlsx")
  for item in "${items[@]}"; do
    name=${item%% *} url=${item#* }
    if [[ "$dry" == true ]]; then printf 'curl -> %s/%s  %s\n' "$META" "$name" "$url"; continue; fi
    mkdir -p "$META"
    curl -sSf -A mribreast-prepare -o "$META/.$name.part" "$url"
    mv -f -- "$META/.$name.part" "$META/$name"
    printf 'fetched %s\n' "$META/$name"
  done
}

# ----------------------------------------------------------------------------- login node: submit the chain
submit() {
  local dry=$1 id deps="" stage tasks
  local -a common=(--chdir="$PROJECT_ROOT"
                   --output="$LOG_DIR/prepare_ispy2-%x-%A_%a.out" --error="$LOG_DIR/prepare_ispy2-%x-%A_%a.err")
  [[ -z "$ACCOUNT" ]] || common+=(--account="$ACCOUNT")
  [[ -z "$PARTITION" ]] || common+=(--partition="$PARTITION")
  [[ "$dry" == true || -f "$META/getSeries_ISPY2.json" ]] || fail "$META/getSeries_ISPY2.json missing: run 'bash prepare_ispy2.slurm fetch' first"
  [[ "$dry" == true ]] || mkdir -p "$LOG_DIR"   # Slurm cannot create the --output directory
  for stage in select download convert tables; do
    local -a args=("${common[@]}" --job-name="ispy2_$stage"
                   --export="ALL,STAGE=$stage,OUT_ROOT=$OUT_ROOT,SUBSET=$SUBSET,LIMIT=$LIMIT,VENV_ROOT=$VENV_ROOT")
    case "$stage" in
      select) args+=(--time=00:30:00 --mem=8G) ;;
      download) tasks=$DOWNLOAD_TASKS; args+=(--array="0-$((tasks - 1))%$DOWNLOAD_CONCURRENT" --time=24:00:00 --mem=8G) ;;
      convert) tasks=$CONVERT_TASKS; args+=(--array="0-$((tasks - 1))" --time=12:00:00 --mem=32G) ;;
      tables) args+=(--time=01:00:00 --mem=8G) ;;
    esac
    # select must succeed; conversion and tables run on whatever was downloaded/converted (stages are resumable)
    [[ -z "$deps" ]] || args+=(--dependency="$deps")
    if [[ "$dry" == true ]]; then
      printf 'sbatch'; printf ' %q' "${args[@]}" "$SELF"; printf '\n'
      id="<$stage>"
    else
      id=$(sbatch "${args[@]}" "$SELF")
      id=${id##* }
      printf '%s: Slurm ID %s\n' "$stage" "$id"
    fi
    case "$stage" in select) deps="afterok:$id" ;; *) deps="afterany:$id" ;; esac
  done
}

# ----------------------------------------------------------------------------- compute node: one stage
python_env() {
  export PYTHONNOUSERSITE=1
  local m
  for m in $MODULES; do module load "$m"; done
  export PYTHONNOUSERSITE=1
  # Own small venv on scratch (home quota 10 GB), built once under an exclusive lock.
  ENV_DIR=$VENV_ROOT/$(uname -m)/prepare-ispy2-v1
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
      'pandas>=2.0,<2.3' 'nibabel>=5.0' 'pydicom>=2.4' 'openpyxl>=3.1'
    touch "$ENV_DIR/.ready"
  fi
  if [[ -n "$lock_dir" ]]; then rm -rf -- "$lock_dir"; else exec {LOCK_FD}>&-; fi
}

run_stage() {
  local stage=${STAGE:-} shard=${SLURM_ARRAY_TASK_ID:-0} shards=${SLURM_ARRAY_TASK_COUNT:-1}
  local selected=$OUT_ROOT/selected_series.csv
  local -a subset=()
  [[ "$SUBSET" == full ]] || subset=(--patients_file "$OUT_ROOT/selected_series_pilot.csv")
  case "$stage" in
    select) [[ -f "$META/getSeries_ISPY2.json" && -f "$META/getSeries_ACRIN-6698.json" ]] ||
              fail "listings missing in $META: run 'bash prepare_ispy2.slurm fetch' on the login node" ;;
    download|convert|tables) [[ -f "$selected" ]] || fail "$selected missing: run STAGE=select first" ;;
    *) fail "STAGE must be select, download, convert or tables (got '${STAGE:-}')" ;;
  esac
  cd "$PROJECT_ROOT"
  python_env
  local -a py=(env PYTHONPATH=src "$ENV_DIR/bin/python" -m mribreast.prepare.ispy2)
  case "$stage" in
    select)
      "${py[@]}" ispy2-select --clinical_file "$META/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx" \
        --series_json "$META/getSeries_ISPY2.json" "$META/getSeries_ACRIN-6698.json" \
        --pilot "$PILOT_SIZE" --output "$selected" ;;
    download)
      "${py[@]}" ispy2-download --selected "$selected" --dest "$OUT_ROOT/dicom" "${subset[@]}" --limit "$LIMIT" \
        --shard "$shard" --num_shards "$shards" --max_gb "$MAX_GB_PER_TASK" ;;
    convert)
      "${py[@]}" ispy2-convert --selected "$selected" --download_root "$OUT_ROOT/dicom" --image_root "$OUT_ROOT/nifti" \
        --mask_root "$OUT_ROOT/masks" --report_dir "$OUT_ROOT/reports" "${subset[@]}" --limit "$LIMIT" \
        --shard "$shard" --num_shards "$shards" ;;
    tables)
      "${py[@]}" ispy2-tables --clinical_file "$META/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx" --selected "$selected" \
        --report_dir "$OUT_ROOT/reports" --ancillary_file "$META/Full-Collection-Ancillary-Patient-Information-file.xlsx" \
        --output_dir "$OUT_ROOT/tables" ;;
  esac
}

mode=${1:-}
dry=false
[[ "${2:-}" != --dry-run ]] || dry=true
case "$mode" in
  fetch) fetch "$dry" ;;
  submit) submit "$dry" ;;
  run) run_stage ;;
  "") [[ -n "${SLURM_JOB_ID:-}" ]] || fail "usage: bash prepare_ispy2.slurm fetch|submit [--dry-run] | run (with STAGE=...)"
      run_stage ;;
  *) fail "unknown mode '$mode' (fetch|submit|run)" ;;
esac
