#!/bin/bash -l
# MAMA-MIA (Synapse syn60868042) on Helios: fetch -> convert into our layout -> box check against Duke, and the
# pooled cohort's per-study phase records (STAGE=phases; pipeline.sh stage pooled_data queues it).
#
#   cd <project root>
#   STAGE=fetch    bash prepare_mama_mia.slurm        # login node (has internet); see "Internet" below
#   sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=convert   prepare_mama_mia.slurm
#   sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=box-check prepare_mama_mia.slurm
#   sbatch ... --export=ALL,STAGE=convert,IMAGE_COLLECTIONS=NACT,LIMIT=3 prepare_mama_mia.slurm   # smoke run
#   sbatch ... --export=ALL,STAGE=phases prepare_mama_mia.slurm                      # after convert + Duke + TCGA
#
# Account/partition: docs/slurm.md names only the GPU partition (plgrid-gpu-gh200), so this CPU job sets
# neither; pass -A/-p on the sbatch command line (CPU partition name on Helios unverified).
# Slurm logs: /net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/ (must exist before sbatch).
#
# Stages (STAGE=fetch|convert|box-check|all|phases, default all = fetch convert box-check):
#   fetch      Synapse download of PARTS (default: tables masks images) into $OUT_ROOT/raw: tables and masks for
#              COLLECTIONS (default all four), images for IMAGE_COLLECTIONS only (default ISPY1 ISPY2 NACT: MAMA-MIA
#              DUKE images are never used, our own Duke NIfTI is the only Duke image source).
#              Needs a Synapse personal access token in the environment variable named by TOKEN_ENV
#              (default SYNAPSE). The token is read by Python from the environment only: it is never
#              written to disk, put on a command line or logged (xtrace stays off). Resumable.
#   convert    $OUT_ROOT/raw -> $OUT_ROOT/converted/{nifti/,masks/,study_table.csv,mask_manifest.csv,
#              convert_audit.csv} for IMAGE_COLLECTIONS; lossless reorientation to AXCODES (default LPS = our Duke
#              converter's codes, the same permutation/flip as external-reorient).
#   box-check  expert-mask boxes of the Duke cases vs data/duke/Annotation_Boxes.xlsx on the grid of our
#              Duke NIfTI (data/duke/nifti/<uid>.nii.gz + _conversion/ sidecars): $OUT_ROOT/box_check/.
#   phases     pooled-phases -> $POOLED_ROOT/{phase_records.csv,phase_audit.csv,phase_summary.json}: time-based
#              pre/early/late selection (index fallback recorded) for PHASE_SOURCES (default mama_mia tcga_breast
#              duke): MAMA-MIA converted studies, TCGA cohort ($TCGA_ROOT), Duke full cohort (METADATA + IMAGE_ROOT
#              sidecars). No token needed. Also writes $OUT_ROOT/converted/cohort.csv (ISPY1/ISPY2/NACT).
# Internet: login nodes reach synapse.org; compute-node internet access is UNVERIFIED, so run STAGE=fetch
# with `bash` on a login node (downloads are I/O bound; ~94 GB for all images) unless a test job shows
# that compute nodes can reach repo-prod.prod.sagebase.org.
#
# Overridable via the environment / --export: STAGE OUT_ROOT COLLECTIONS IMAGE_COLLECTIONS PARTS LIMIT AXCODES
#   TOKEN_ENV IMAGE_ROOT BOXES METADATA POOLED_ROOT TCGA_ROOT PHASE_SOURCES VENV_ROOT PYTHON_BIN MODULE_NAME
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
IMAGE_COLLECTIONS=${IMAGE_COLLECTIONS:-ISPY1 ISPY2 NACT}
PARTS=${PARTS:-tables masks images}
LIMIT=${LIMIT:-0}
AXCODES=${AXCODES:-LPS}
TOKEN_ENV=${TOKEN_ENV:-SYNAPSE}
IMAGE_ROOT=${IMAGE_ROOT:-data/duke/nifti}
BOXES=${BOXES:-data/duke/Annotation_Boxes.xlsx}
METADATA=${METADATA:-data/duke/Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx}
PYTHON_BIN=${PYTHON_BIN:-python3}
# ML-bundle exists only for aarch64 (GH200 nodes). The x86_64 login node, where fetch/download run, gets plain Python.
if [[ "$(uname -m)" == x86_64 ]]; then DEFAULT_MODULE=Python/3.11.5; else DEFAULT_MODULE=ML-bundle; fi
MODULE_NAME=${MODULE_NAME:-$DEFAULT_MODULE}
POOLED_ROOT=${POOLED_ROOT:-/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/pooled}
TCGA_ROOT=${TCGA_ROOT:-/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/external/tcga_breast}
PHASE_SOURCES=${PHASE_SOURCES:-mama_mia tcga_breast duke}
# Published patient counts (docs/datasets/): another number selected goes to the list the user approves.
EXPECTED_PATIENTS=${EXPECTED_PATIENTS:-DUKE=922 ISPY1=171 ISPY2=980 NACT=64 TCGA-BRCA=91}
# Processes of the conversion. pipeline.sh CPU_ON_GPU=1 sets 40 and asks for one GPU with its 72 cores and 119 GB; memory
# sets the number (all phases of one study at a time in each process).
WORKERS=${WORKERS:-1}
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "prepare_mama_mia: WORKERS must be a positive integer" >&2; exit 2; }
((WORKERS == 1)) || export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
ALLOW_INCOMPLETE=${ALLOW_INCOMPLETE:-0}   # 1: write phase records although studies were never processed (tests)

case "$STAGE" in
  fetch|convert|box-check|all|phases) ;;
  *) echo "prepare_mama_mia: unknown STAGE=$STAGE (fetch|convert|box-check|all|phases)" >&2; exit 2;;
esac
for c in $IMAGE_COLLECTIONS; do
  [[ "$c" != DUKE ]] || { echo "prepare_mama_mia: MAMA-MIA DUKE images are not used (our own Duke NIfTI is the Duke image source); drop DUKE from IMAGE_COLLECTIONS" >&2; exit 2; }
done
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
read -r -a image_collections <<< "$IMAGE_COLLECTIONS"
read -r -a phase_sources <<< "$PHASE_SOURCES"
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
  # Plain x86_64 Python has neither package (pip show exits 1): no constraints, pip installs numpy itself.
  { "$PYTHON_BIN" -m pip show numpy torch || [[ "$(uname -m)" == x86_64 ]]; } | awk '$1 == "Name:" {n = tolower($2)} $1 == "Version:" {print n "==" $2}' > "$ENV_DIR/constraints.txt"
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
    --collections "${collections[@]}" --image_collections "${image_collections[@]}" --token_env "$TOKEN_ENV" "${extra[@]}"
fi
if [[ "$STAGE" == convert || "$STAGE" == all ]]; then
  meta=()
  [[ ! -e "$METADATA" ]] || meta=(--metadata_file "$METADATA")
  run mama-mia-convert --table "$TABLE" --images_root "$OUT_ROOT/raw/images" \
    --masks_root "$OUT_ROOT/raw/segmentations/expert" --out_root "$OUT_ROOT/converted" \
    --collections "${image_collections[@]}" --axcodes "$AXCODES" --workers "$WORKERS" "${meta[@]}" "${extra[@]}"
fi
if [[ "$STAGE" == box-check || "$STAGE" == all ]]; then
  run mama-mia-box-check --table "$TABLE" --annotation_boxes_file "$BOXES" \
    --masks_root "$OUT_ROOT/raw/segmentations/expert" --image_root "$IMAGE_ROOT" \
    --output_dir "$OUT_ROOT/box_check" "${extra[@]}"
fi
if [[ "$STAGE" == phases ]]; then
  inputs=()
  for source in "${phase_sources[@]}"; do
    case "$source" in
      mama_mia) inputs+=(--mama_study_table "$OUT_ROOT/converted/study_table.csv" --mama_image_root "$OUT_ROOT/converted/nifti"
                         --mama_mask_manifest "$OUT_ROOT/converted/mask_manifest.csv"
                         --mama_cohort "$OUT_ROOT/converted/cohort.csv") ;;
      tcga_breast) inputs+=(--tcga_cohort "$TCGA_ROOT/cohort.csv" --tcga_study_table "$TCGA_ROOT/tables/tcga_study_table.csv"
                            --tcga_image_root "$TCGA_ROOT/nifti") ;;
      duke) inputs+=(--duke_metadata_file "$METADATA" --duke_image_root "$IMAGE_ROOT") ;;
      *) echo "prepare_mama_mia: unknown phase source $source (mama_mia tcga_breast duke)" >&2; exit 2 ;;
    esac
  done
  # the MAMA-MIA table also gives the acquisition times of the 291 Duke NAC patients (Duke fallback source)
  [[ ! -e "$TABLE" ]] || inputs+=(--mama_table "$TABLE")
  [[ "$ALLOW_INCOMPLETE" != 1 ]] || inputs+=(--allow_incomplete)
  PYTHONPATH=src "$ENV_DIR/bin/python" -m mribreast.prepare.phases pooled-phases --out_dir "$POOLED_ROOT" \
    --sources "${phase_sources[@]}" "${inputs[@]}" --expected $EXPECTED_PATIENTS
fi
