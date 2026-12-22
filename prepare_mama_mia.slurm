#!/bin/bash -l
# MAMA-MIA (Synapse syn60868042) on Helios: fetch -> convert into our layout -> box check against Duke.
#
#   cd <project root>
#   STAGE=fetch    bash prepare_mama_mia.slurm        # login node (has internet); see "Internet" below
#   sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=convert   prepare_mama_mia.slurm
#   sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=box-check prepare_mama_mia.slurm
#   sbatch ... --export=ALL,STAGE=convert,COLLECTIONS=DUKE,LIMIT=3 prepare_mama_mia.slurm   # smoke run
#
# Account/partition: docs/slurm.md names only the GPU partition (plgrid-gpu-gh200), so this CPU job sets
# neither; pass -A/-p on the sbatch command line (CPU partition name on Helios unverified).
# Slurm logs: /net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/ (must exist before sbatch).
#
# Stages (STAGE=fetch|convert|box-check|all, default all):
#   fetch      Synapse download of PARTS (default: tables masks images) for COLLECTIONS into $OUT_ROOT/raw.
#              Needs a Synapse personal access token in the environment variable named by TOKEN_ENV
#              (default SYNAPSE). The token is read by Python from the environment only: it is never
#              written to disk, put on a command line or logged (xtrace stays off). Resumable.
#   convert    $OUT_ROOT/raw -> $OUT_ROOT/converted/{nifti/,masks/,study_table.csv,mask_manifest.csv,
#              convert_audit.csv}; lossless reorientation to AXCODES (default LPS = our Duke converter).
#   box-check  expert-mask boxes of the Duke cases vs data/duke/Annotation_Boxes.xlsx on the grid of our
#              Duke NIfTI (data/duke/nifti/<uid>.nii.gz + _conversion/ sidecars): $OUT_ROOT/box_check/.
# Internet: login nodes reach synapse.org; compute-node internet access is UNVERIFIED, so run STAGE=fetch
# with `bash` on a login node (downloads are I/O bound; ~94 GB for all images) unless a test job shows
# that compute nodes can reach repo-prod.prod.sagebase.org.
#
# Overridable via the environment / --export: STAGE OUT_ROOT COLLECTIONS PARTS LIMIT AXCODES TOKEN_ENV
#   IMAGE_ROOT BOXES METADATA VENV_ROOT PYTHON_BIN MODULE_NAME
#SBATCH --job-name=prepare_mama_mia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/prepare_mama_mia-%j.out
#SBATCH --error=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/prepare_mama_mia-%j.err
set -euo pipefail
set +x

ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$ROOT"
STAGE=${STAGE:-all}
OUT_ROOT=${OUT_ROOT:-/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/mama_mia}
COLLECTIONS=${COLLECTIONS:-DUKE ISPY1 ISPY2 NACT}
PARTS=${PARTS:-tables masks images}
LIMIT=${LIMIT:-0}
AXCODES=${AXCODES:-LPS}
TOKEN_ENV=${TOKEN_ENV:-SYNAPSE}
IMAGE_ROOT=${IMAGE_ROOT:-data/duke/nifti}
BOXES=${BOXES:-data/duke/Annotation_Boxes.xlsx}
METADATA=${METADATA:-data/duke/Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx}
PYTHON_BIN=${PYTHON_BIN:-python3}
MODULE_NAME=${MODULE_NAME:-ML-bundle}

case "$STAGE" in
  fetch|convert|box-check|all) ;;
  *) echo "prepare_mama_mia: unknown STAGE=$STAGE (fetch|convert|box-check|all)" >&2; exit 2;;
esac
if [[ "$STAGE" == fetch || "$STAGE" == all ]] && [[ -z "${!TOKEN_ENV:-}" ]]; then
  echo "prepare_mama_mia: set the Synapse personal access token in \$$TOKEN_ENV (export, not on the command line)" >&2
  exit 2
fi
if [[ "$STAGE" == box-check || "$STAGE" == all ]]; then
  for input in "$IMAGE_ROOT" "$BOXES"; do
    [[ -e "$input" ]] || { echo "prepare_mama_mia: missing $input" >&2; exit 2; }
  done
fi
read -r -a collections <<< "$COLLECTIONS"
read -r -a parts <<< "$PARTS"

export PYTHONNOUSERSITE=1
module load "$MODULE_NAME"
export PYTHONNOUSERSITE=1

# Own small venv on top of the module (numpy/torch from the module are pip constraints). On scratch:
# the home quota is 10 GB. Built once under an exclusive lock so concurrent jobs never race.
VENV_ROOT=${VENV_ROOT:-/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/.venvs}
ENV_DIR=$VENV_ROOT/$(uname -m)/mama-mia-v1
mkdir -p "$(dirname "$ENV_DIR")"
exec {LOCK_FD}>"$ENV_DIR.lock"
if command -v flock >/dev/null 2>&1; then flock -x "$LOCK_FD"; fi   # always present on Helios
if [[ ! -f "$ENV_DIR/.ready" ]]; then
  "$PYTHON_BIN" -m venv --system-site-packages --clear "$ENV_DIR"
  "$PYTHON_BIN" -m pip show numpy torch | awk '$1 == "Name:" {n = tolower($2)} $1 == "Version:" {print n "==" $2}' > "$ENV_DIR/constraints.txt"
  PIP_CONFIG_FILE=/dev/null PIP_USER=false PIP_NO_CACHE_DIR=1 "$ENV_DIR/bin/python" -m pip install --constraint "$ENV_DIR/constraints.txt" \
    'pandas>=2.0,<2.3' 'nibabel>=5.0' 'openpyxl>=3.1' 'filelock>=3.12' 'synapseclient>=4.4'
  touch "$ENV_DIR/.ready"
fi
exec {LOCK_FD}>&-

run() { PYTHONPATH=src "$ENV_DIR/bin/python" -m mribreast.prepare.mama_mia "$@"; }
TABLE=$OUT_ROOT/raw/clinical_and_imaging_info.xlsx
extra=()
[[ "$LIMIT" == 0 ]] || extra+=(--limit "$LIMIT")

if [[ "$STAGE" == fetch || "$STAGE" == all ]]; then
  run mama-mia-fetch --source synapse --dest "$OUT_ROOT/raw" --parts "${parts[@]}" \
    --collections "${collections[@]}" --token_env "$TOKEN_ENV" "${extra[@]}"
fi
if [[ "$STAGE" == convert || "$STAGE" == all ]]; then
  meta=()
  [[ ! -e "$METADATA" ]] || meta=(--metadata_file "$METADATA")
  run mama-mia-convert --table "$TABLE" --images_root "$OUT_ROOT/raw/images" \
    --masks_root "$OUT_ROOT/raw/segmentations/expert" --out_root "$OUT_ROOT/converted" \
    --collections "${collections[@]}" --axcodes "$AXCODES" "${meta[@]}" "${extra[@]}"
fi
if [[ "$STAGE" == box-check || "$STAGE" == all ]]; then
  run mama-mia-box-check --table "$TABLE" --annotation_boxes_file "$BOXES" \
    --masks_root "$OUT_ROOT/raw/segmentations/expert" --image_root "$IMAGE_ROOT" \
    --output_dir "$OUT_ROOT/box_check" "${extra[@]}"
fi
