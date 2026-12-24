#!/bin/bash -l
# pooled_features.slurm -- per-study image features of the pooled cohort (docs/research/pooled-design.md P5: R1, RAD).
#
# Login node (pipeline.sh stage pooled_features calls it like this):
#   STAGE=mricore   bash pooled_features.slurm submit [--dependency SPEC] [--dry-run]
#   STAGE=radiomics bash pooled_features.slurm submit [--dependency SPEC] [--dry-run]
#   STAGE=merge     bash pooled_features.slurm submit ...      # only the assembly job of the radiomics
#   STAGE=mricore   bash pooled_features.slurm submit -- --limit 3       # smoke run (own output names *_limit3*)
# On a node (what the jobs run):  STAGE=... bash pooled_features.slurm run [-- extra prepare-data arguments]
#
# Stages:
#   mricore    one GPU job: mricore-embed --roi mask (frozen MRI-CORE; pre/early/late/enhancement; lesion mask)
#              -> $FEATURES_ROOT/mricore/mricore_pooled.csv
#   radiomics  a CPU array (RADIOMICS_SHARDS tasks, --shard i/n) that fills the per-study cache, then one CPU job
#              (stage merge, afterany) that computes what is missing and writes the table
#              -> $FEATURES_ROOT/radiomics/radiomics_pooled.csv
# Both resume from their per-study caches. The CSV is written last; failures are listed in *_audit.csv.
# Inputs: PHASE_RECORDS (default $POOLED_ROOT/phase_records.csv), MASKS (default
# $POOLED_ROOT/segmentation/unified/mask_manifest.csv). Paths must not contain commas (--export).
# Settings (environment): POOLED_ROOT FEATURES_ROOT (default $POOLED_ROOT/features) PHASE_RULE (time|index;
#   index writes *_pooled_index.csv)
#   MRICORE_REPO CHECKPOINT RADIOMICS_SHARDS (default 20) VENV_ROOT PYTHON_BIN MODULE_NAME LOG_DIR
#   GPU_ACCOUNT GPU_PARTITION (GPU job)  ACCOUNT PARTITION (CPU jobs; empty = Slurm default, name on Helios unverified)
# Resources are estimates, not measurements. PyRadiomics 3.0.1 has no wheel for Python >= 3.10, so the first radiomics
# job compiles it (needs a C compiler and package-index access on the node; not verified on Helios).
set -euo pipefail
set +x
fail() { printf 'pooled_features: %s\n' "$*" >&2; exit 2; }

ROOT=${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
cd -- "$ROOT"
SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
STAGE=${STAGE:-}
POOLED_ROOT=${POOLED_ROOT:-$SCRATCH/pooled}
FEATURES_ROOT=${FEATURES_ROOT:-$POOLED_ROOT/features}
PHASE_RECORDS=${PHASE_RECORDS:-$POOLED_ROOT/phase_records.csv}
MASKS=${MASKS:-$POOLED_ROOT/segmentation/unified/mask_manifest.csv}
PHASE_RULE=${PHASE_RULE:-time}
MRICORE_REPO=${MRICORE_REPO:-$ROOT/../mri_foundation}
CHECKPOINT=${CHECKPOINT:-$MRICORE_REPO/pretrained_weights/mri_foundation.pth}
RADIOMICS_SHARDS=${RADIOMICS_SHARDS:-20}
VENV_ROOT=${VENV_ROOT:-$SCRATCH/.venvs}
LOG_DIR=${LOG_DIR:-$SCRATCH/slurm}
GPU_ACCOUNT=${GPU_ACCOUNT:-plgvirtudrel2026-gpu-gh200}
GPU_PARTITION=${GPU_PARTITION:-plgrid-gpu-gh200}
PYTHON_BIN=${PYTHON_BIN:-python3}
# 1: no CPU grant. The radiomics become one job with one GPU (72 cores, 119 GB): stage merge first runs PACK_WORKERS
# shards side by side, then assembles the table. The GPU itself is not used.
CPU_ON_GPU=${CPU_ON_GPU:-0}
PACK_WORKERS=${PACK_WORKERS:-40}
# ML-bundle exists only for aarch64 (GH200); x86_64 CPU nodes have plain Python, and radiomics needs no PyTorch.
if [[ "$(uname -m)" == x86_64 ]]; then DEFAULT_MODULE=Python/3.11.5; else DEFAULT_MODULE=ML-bundle; fi
MODULE_NAME=${MODULE_NAME:-$DEFAULT_MODULE}

mode=${1:-}; [[ $# -eq 0 ]] || shift
dependency= dry_run=false extra=()
while (($#)); do
  case "$1" in
    --dependency) (($# >= 2)) || fail '--dependency needs a value'; dependency=$2; shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    --) shift; extra=("$@"); break ;;
    *) fail "unknown argument $1" ;;
  esac
done
case "$mode" in submit|run) ;; *) fail 'usage: STAGE=mricore|radiomics|merge bash pooled_features.slurm submit|run [--dependency SPEC] [--dry-run] [-- extra arguments]' ;; esac
case "$STAGE" in mricore|radiomics|merge) ;; *) fail "unknown STAGE='$STAGE' (mricore|radiomics|merge)" ;; esac
[[ "$PHASE_RULE" == time || "$PHASE_RULE" == index ]] || fail 'PHASE_RULE must be time or index'
[[ "$RADIOMICS_SHARDS" =~ ^[1-9][0-9]*$ ]] || fail "RADIOMICS_SHARDS must be a positive integer, got '$RADIOMICS_SHARDS'"

[[ "$CPU_ON_GPU" == 0 || "$CPU_ON_GPU" == 1 ]] || fail 'CPU_ON_GPU must be 0 or 1'
[[ "$PACK_WORKERS" =~ ^[1-9][0-9]*$ ]] || fail "PACK_WORKERS must be a positive integer, got '$PACK_WORKERS'"

# Inputs; behind --dependency an upstream job may still have to write the phase records and masks.
preflight() {
  local missing=()
  if [[ "$mode" == run || -z "$dependency" ]]; then
    [[ -f "$PHASE_RECORDS" ]] || missing+=("phase records: $PHASE_RECORDS (pipeline.sh stage pooled_data)")
    [[ -f "$MASKS" ]] || missing+=("unified mask manifest: $MASKS (pipeline.sh stage pooled_seg)")
  fi
  if [[ "$STAGE" == mricore ]]; then
    [[ -f "$MRICORE_REPO/models/sam/build_sam.py" ]] || missing+=("mri_foundation checkout: $MRICORE_REPO/models/sam/build_sam.py")
    [[ -f "$CHECKPOINT" ]] || missing+=("MRI-CORE checkpoint: $CHECKPOINT")
  fi
  ((${#missing[@]} == 0)) || fail "missing inputs:"$'\n'"$(printf '  %s\n' "${missing[@]}")"
}
preflight

suffix=; [[ "$PHASE_RULE" == time ]] || suffix=_$PHASE_RULE   # the sensitivity run never replaces the primary table
if [[ "$STAGE" == mricore ]]; then
  COMMAND=(mricore-embed --roi mask --phase_records "$PHASE_RECORDS" --mask_manifest "$MASKS" --phase_rule "$PHASE_RULE"
    --mricore_repo "$MRICORE_REPO" --checkpoint "$CHECKPOINT" --output "$FEATURES_ROOT/mricore/mricore_pooled$suffix.csv")
else
  COMMAND=(radiomics --phase_records "$PHASE_RECORDS" --mask_manifest "$MASKS" --phase_rule "$PHASE_RULE"
    --output "$FEATURES_ROOT/radiomics/radiomics_pooled$suffix.csv")
  if [[ "$STAGE" == radiomics ]]; then
    [[ "$mode" == submit || -n "${SLURM_ARRAY_TASK_ID:-}" ]] || fail 'STAGE=radiomics runs as an array task (STAGE=merge computes everything in one process)'
    COMMAND+=(--shard "${SLURM_ARRAY_TASK_ID:-<task>}/$RADIOMICS_SHARDS")
  fi
fi
COMMAND+=(${extra[@]+"${extra[@]}"})

# ---------------------------------------------------------------- compute node
if [[ "$mode" == run ]]; then
  if [[ "$dry_run" == true ]]; then printf '%q ' python -m mribreast.prepare "${COMMAND[@]}"; printf '\n'; exit 0; fi
  export PYTHONNOUSERSITE=1
  module load "$MODULE_NAME"
  export PYTHONNOUSERSITE=1
  # Small venv per kind on top of the module (its numpy/torch are pip constraints), built once under a lock.
  packages=('requests>=2.31' 'urllib3>=1.25.4,<3' 'python-dateutil>=2.8.2,<3' 'pandas>=2.0,<2.3' 'scikit-learn>=1.3,<1.8'
            'nibabel>=5.0' 'openpyxl>=3.1' 'filelock>=3.12' 'pillow>=10.0')
  if [[ "$STAGE" == mricore ]]; then kind=mricore; packages+=(einops)
  else kind=radiomics; packages+=('SimpleITK>=2.3' PyWavelets pykwalify six setuptools wheel); fi
  ENV_DIR=$VENV_ROOT/$(uname -m)/pooled-$kind-v1
  mkdir -p -- "$(dirname -- "$ENV_DIR")"
  exec {LOCK_FD}>"$ENV_DIR.lock"
  if command -v flock >/dev/null 2>&1; then flock -x "$LOCK_FD"; fi   # always present on Helios
  if [[ ! -f "$ENV_DIR/.ready" ]]; then
    "$PYTHON_BIN" -m venv --system-site-packages --clear "$ENV_DIR"
    { "$PYTHON_BIN" -m pip show numpy torch || [[ "$(uname -m)" == x86_64 && "$kind" == radiomics ]]; } | awk '$1 == "Name:" {n = tolower($2)} $1 == "Version:" {print n "==" $2}' > "$ENV_DIR/constraints.txt"
    pip_install() { PIP_CONFIG_FILE=/dev/null PIP_USER=false PIP_NO_CACHE_DIR=1 "$ENV_DIR/bin/python" -m pip install --constraint "$ENV_DIR/constraints.txt" "$@"; }
    pip_install "${packages[@]}"
    if [[ $kind == radiomics ]]; then   # source build against the module's numpy
      pip_install --no-build-isolation 'pyradiomics==3.0.1' || fail 'PyRadiomics could not be built (docs/radiomics.md "Installation")'
      "$ENV_DIR/bin/python" -c 'from radiomics import featureextractor' || fail 'PyRadiomics was installed but cannot be imported'
    fi
    touch -- "$ENV_DIR/.ready"
  fi
  exec {LOCK_FD}>&-
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=${SLURM_CPUS_PER_TASK:-1}
  if [[ "$CPU_ON_GPU" == 1 && "$STAGE" == merge ]]; then
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
    logs=$FEATURES_ROOT/radiomics/logs; mkdir -p -- "$logs"
    pids=() failed=0
    for ((k = 0; k < PACK_WORKERS; k++)); do
      PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" "$ENV_DIR/bin/python" -m mribreast.prepare "${COMMAND[@]}" \
        --shard "$k/$PACK_WORKERS" > "$logs/part-${SLURM_JOB_ID:-local}-$k.log" 2>&1 & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
    # the assembly below computes what a failed part left, one study at a time
    printf 'radiomics: %s parts, %s failed (logs: %s)\n' "$PACK_WORKERS" "$failed" "$logs"
    ((failed * 4 <= PACK_WORKERS)) || fail 'more than a quarter of the parts failed: fix the cause and submit again (finished studies are kept)'
  fi
  printf '%q ' python -m mribreast.prepare "${COMMAND[@]}"; printf '\n'
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" "$ENV_DIR/bin/python" -m mribreast.prepare "${COMMAND[@]}"
  exit 0
fi

# ---------------------------------------------------------------- submit (login node)
JOB_ID=
submit() { # stage dependency
  local stage=$1 dep=$2 log="$LOG_DIR/pooled_features_$1-%j"
  [[ "$stage" != radiomics ]] || log="$LOG_DIR/pooled_features_$stage-%A_%a"
  # job shape first: pipeline.sh plan shows only the start of long lines
  local -a args=(--parsable)
  [[ -z "$dep" ]] || args+=(--dependency="$dep")
  if [[ "$stage" == mricore ]]; then
    args+=(--gres=gpu:1 --cpus-per-task=8 --mem=24G --time=12:00:00 --account="$GPU_ACCOUNT" --partition="$GPU_PARTITION")
  elif [[ "$CPU_ON_GPU" == 1 ]]; then
    args+=(--gres=gpu:1 --cpus-per-task=72 --mem=119G --time=12:00:00 --account="$GPU_ACCOUNT" --partition="$GPU_PARTITION")
  else
    [[ "$stage" != radiomics ]] || args+=(--array="0-$((RADIOMICS_SHARDS - 1))")
    args+=(--cpus-per-task=2 --mem=8G --time=12:00:00)
    [[ -z "${ACCOUNT:-}" ]] || args+=(--account="$ACCOUNT")
    [[ -z "${PARTITION:-}" ]] || args+=(--partition="$PARTITION")
  fi
  args+=(--job-name="pooled_feat_$stage" --chdir="$ROOT" --output="$log.out" --error="$log.err"
    --export="ALL,PROJECT_ROOT=$ROOT,STAGE=$stage,POOLED_ROOT=$POOLED_ROOT,FEATURES_ROOT=$FEATURES_ROOT,PHASE_RECORDS=$PHASE_RECORDS,MASKS=$MASKS,PHASE_RULE=$PHASE_RULE,MRICORE_REPO=$MRICORE_REPO,CHECKPOINT=$CHECKPOINT,RADIOMICS_SHARDS=$RADIOMICS_SHARDS,CPU_ON_GPU=$CPU_ON_GPU,PACK_WORKERS=$PACK_WORKERS,VENV_ROOT=$VENV_ROOT")
  args+=("$ROOT/pooled_features.slurm" run)
  ((${#extra[@]} == 0)) || args+=(-- "${extra[@]}")
  if [[ "$dry_run" == true ]]; then
    printf '%q ' sbatch "${args[@]}"; printf '\n'; JOB_ID="@$stage"; return 0
  fi
  mkdir -p -- "$LOG_DIR"      # Slurm does not create the --output directory
  JOB_ID=$(sbatch "${args[@]}") || fail "submission failed: $stage"
  JOB_ID=${JOB_ID%%;*}
  printf 'pooled-features %s: Slurm ID %s\n' "$stage" "$JOB_ID"
}
[[ "$dry_run" == true ]] || command -v sbatch >/dev/null 2>&1 || fail 'sbatch is unavailable (use --dry-run to inspect)'
if [[ "$STAGE" == radiomics && "$CPU_ON_GPU" == 1 ]]; then
  submit merge "$dependency"       # one job does both steps
elif [[ "$STAGE" == radiomics ]]; then
  submit radiomics "$dependency"
  # afterany: the assembly computes what a failed or timed-out task left, so one bad task does not block the table
  submit merge "afterany:$JOB_ID"
else
  submit "$STAGE" "$dependency"
fi
