#!/bin/bash -l
# TCGA-BRCA DCE-MRI of the TCIA "TCGA Breast Radiogenomics" patients on Helios:
# manifest -> download (NBIA, resumable) -> DICOM->NIfTI per contrast phase (array) -> tables.
# Design and inventory: docs/datasets/tcga-breast-radiogenomics.md.
#
#   cd <project root>
#   bash prepare_tcga_breast.slurm submit                       # login node: queue the 4 stages as a chain
#   DRY_RUN=1 bash prepare_tcga_breast.slurm submit             # print the sbatch commands only
#   LIMIT=2 bash prepare_tcga_breast.slurm submit               # smoke run: first 2 patients
#   STAGE=download bash prepare_tcga_breast.slurm               # run one stage here, outside Slurm
#   sbatch --export=ALL,STAGE=tables prepare_tcga_breast.slurm  # one stage as a job
#
# Stages (STAGE env or first argument): submit | manifest | download | convert | tables.
# * manifest: offline by default (reads the analysis-result NBIA digest in RAW_DIR); FULL_COLLECTION=1
#   lists all TCGA-BRCA series through the NBIA REST API instead (needs internet).
# * download: needs outbound HTTPS to services.cancerimagingarchive.net. Whether Helios compute nodes have
#   it is NOT verified; if the download job fails with connection errors, run it on the login node
#   (STAGE=download bash prepare_tcga_breast.slurm inside tmux); it resumes per series. convert runs
#   afterany download, so a few failed series never block it (they are listed as not_downloaded).
# * convert / download: Slurm arrays (CONVERT_TASKS / DOWNLOAD_TASKS), task k handles manifest rows i % n == k.
# Inputs to copy from the workstation first (non-image, ~1 MB): RAW_DIR (analysis-result files) and
# GDC_PATIENT (GDC open-access clinical_patient_brca.txt).
# Overridable via --export / environment: STAGE OUT_ROOT RAW_DIR GDC_PATIENT LOG_DIR VENV_ROOT MODULES
#   BASE_PYTHON LIMIT FULL_COLLECTION DOWNLOAD_TASKS CONVERT_TASKS ACCOUNT PARTITION DRY_RUN
# ACCOUNT/PARTITION: optional; empty = Slurm's default account/partition. This job needs no GPU and
# docs/slurm.md verifies only the GH200 grant, so set them (or sbatch -A/-p) to the grant Helios accepts
# for CPU jobs. LOG_DIR must exist before a direct sbatch (the submit stage creates it).
#SBATCH --job-name=tcga_breast
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/tcga_breast-%A_%a.out
#SBATCH --error=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/tcga_breast-%A_%a.err
set -euo pipefail

SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0   # fixed, as in the other scripts: Helios itself exports $SCRATCH (the user root)
if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then ROOT=$SLURM_SUBMIT_DIR; else ROOT=$(cd "$(dirname "$0")" && pwd); fi
cd "$ROOT"
STAGE=${1:-${STAGE:-submit}}
OUT_ROOT=${OUT_ROOT:-$SCRATCH/external/tcga_breast_radiogenomics}
RAW_DIR=${RAW_DIR:-data/external/tcga_breast_radiogenomics/raw}
GDC_PATIENT=${GDC_PATIENT:-data/external/tcga_breast_radiogenomics/gdc/nationwidechildrens.org_clinical_patient_brca.txt}
LOG_DIR=${LOG_DIR:-$SCRATCH/slurm}
VENV_ROOT=${VENV_ROOT:-$SCRATCH/.venvs}
# ML-bundle exists only for aarch64 (GH200 nodes). The x86_64 login node, where fetch/download run, gets plain Python.
if [[ "$(uname -m)" == x86_64 ]]; then DEFAULT_MODULE=Python/3.11.5; else DEFAULT_MODULE=ML-bundle; fi
MODULES=${MODULES-$DEFAULT_MODULE}
BASE_PYTHON=${BASE_PYTHON:-python3}
LIMIT=${LIMIT:-0}
FULL_COLLECTION=${FULL_COLLECTION:-0}
DOWNLOAD_TASKS=${DOWNLOAD_TASKS:-4}
CONVERT_TASKS=${CONVERT_TASKS:-16}
MANIFEST=$OUT_ROOT/tcga_dce_manifest.csv
DICOM_ROOT=$OUT_ROOT/dicom
NIFTI_ROOT=$OUT_ROOT/nifti
TABLES=$OUT_ROOT/tables
SCRIPT=$ROOT/prepare_tcga_breast.slurm

fail() { printf 'prepare_tcga_breast: %s\n' "$*" >&2; exit 2; }

# ----------------------------------------------------------------------------- submit (login node, Bash only)
if [[ "$STAGE" == submit ]]; then
  [[ -f "$RAW_DIR/doiJNLP-I50pw3G-nbia-digest.xlsx" || "$FULL_COLLECTION" == 1 ]] \
    || fail "missing $RAW_DIR/doiJNLP-I50pw3G-nbia-digest.xlsx (copy the analysis-result files first)"
  common=(--parsable --output="$LOG_DIR/tcga_breast-%A_%a.out" --error="$LOG_DIR/tcga_breast-%A_%a.err")
  [[ -z "${ACCOUNT:-}" ]] || common+=(--account="$ACCOUNT")
  [[ -z "${PARTITION:-}" ]] || common+=(--partition="$PARTITION")
  submit_stage() { # stage dependency [extra sbatch args...]
    local stage=$1 dep=$2; shift 2
    local args=("${common[@]}" "$@" --export="ALL,STAGE=$stage")
    [[ -z "$dep" ]] || args+=(--dependency="$dep")
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      printf 'sbatch %s %s\n' "${args[*]}" "$SCRIPT" >&2
      printf 'DRY_%s\n' "$stage"
    else
      sbatch "${args[@]}" "$SCRIPT" | cut -d';' -f1
    fi
  }
  [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "$LOG_DIR"
  m=$(submit_stage manifest "" --time=00:30:00)
  d=$(submit_stage download "afterok:$m" --array="0-$((DOWNLOAD_TASKS - 1))" --time=12:00:00)
  c=$(submit_stage convert "afterany:$d" --array="0-$((CONVERT_TASKS - 1))" --time=04:00:00)
  t=$(submit_stage tables "afterany:$c" --time=00:30:00)
  printf 'TCGA breast chain: manifest %s -> download %s -> convert %s -> tables %s\n' "$m" "$d" "$c" "$t"
  printf 'Outputs under %s; logs in %s\n' "$OUT_ROOT" "$LOG_DIR"
  exit 0
fi
case "$STAGE" in manifest|download|convert|tables) ;; *) fail "unknown stage '$STAGE'";; esac

# ----------------------------------------------------------------------------- Python environment
export PYTHONNOUSERSITE=1
for m in $MODULES; do module load "$m"; done
export PYTHONNOUSERSITE=1
# Own small venv on top of the module (module NumPy/PyTorch are pip constraints). On scratch: the home
# quota is 10 GB. Built once under an exclusive lock so concurrent array tasks never race.
ENV_DIR=$VENV_ROOT/$(uname -m)/tcga-breast-v1
mkdir -p "$(dirname "$ENV_DIR")"
exec {LOCK_FD}>"$ENV_DIR.lock"
if command -v flock >/dev/null 2>&1; then flock -x "$LOCK_FD"; fi
if [[ ! -f "$ENV_DIR/.ready" ]]; then
  "$BASE_PYTHON" -m venv --system-site-packages --clear "$ENV_DIR"
  # Plain x86_64 Python has neither package (pip show exits 1): no constraints, pip installs numpy itself.
  { "$BASE_PYTHON" -m pip show numpy torch || [[ "$(uname -m)" == x86_64 ]]; } | awk '$1 == "Name:" {n = tolower($2)} $1 == "Version:" {print n "==" $2}' > "$ENV_DIR/constraints.txt"
  PIP_CONFIG_FILE=/dev/null PIP_USER=false PIP_NO_CACHE_DIR=1 "$ENV_DIR/bin/python" -m pip install --constraint "$ENV_DIR/constraints.txt" \
    'pandas>=2.0,<2.3' 'openpyxl>=3.1' 'xlrd>=2.0' 'pydicom>=2.4' 'nibabel>=5.0'
  touch "$ENV_DIR/.ready"
fi
exec {LOCK_FD}>&-
PY=("$ENV_DIR/bin/python" -m mribreast.prepare.tcga_breast)
export PYTHONPATH=$ROOT/src${PYTHONPATH:+:$PYTHONPATH}

shard=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && "${SLURM_ARRAY_TASK_COUNT:-1}" -gt 1 ]]; then
  shard=(--shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT")
fi
mkdir -p "$OUT_ROOT"

# ----------------------------------------------------------------------------- stages
case "$STAGE" in
  manifest)
    src=(--digest "$RAW_DIR/doiJNLP-I50pw3G-nbia-digest.xlsx")
    [[ "$FULL_COLLECTION" != 1 ]] || src=()
    "${PY[@]}" tcga-breast-manifest "${src[@]}" --reads "$RAW_DIR/tcga-breast-radiologist-reads.xls" \
      --limit "$LIMIT" --output "$MANIFEST"
    ;;
  download)
    [[ -f "$MANIFEST" ]] || fail "missing $MANIFEST (run STAGE=manifest first)"
    "${PY[@]}" tcga-breast-download --manifest "$MANIFEST" --dest "$DICOM_ROOT" "${shard[@]}"
    ;;
  convert)
    [[ -f "$MANIFEST" ]] || fail "missing $MANIFEST (run STAGE=manifest first)"
    "${PY[@]}" tcga-breast-convert --manifest "$MANIFEST" --download_root "$DICOM_ROOT" --output_root "$NIFTI_ROOT" \
      "${shard[@]}"
    ;;
  tables)
    phases=()
    if [[ -d "$NIFTI_ROOT/_phases" ]]; then
      while IFS= read -r -d '' f; do phases+=("$f"); done < <(find "$NIFTI_ROOT/_phases" -name 'tcga_phases*.csv' -print0 | sort -z)
    fi
    gdc=()
    [[ ! -f "$GDC_PATIENT" ]] || gdc=(--gdc_patient "$GDC_PATIENT")
    extra=()
    [[ ${#phases[@]} -eq 0 ]] || extra=(--phases "${phases[@]}")
    "${PY[@]}" tcga-breast-tables --raw_dir "$RAW_DIR" --output_dir "$TABLES" "${gdc[@]}" "${extra[@]}"
    ;;
esac
