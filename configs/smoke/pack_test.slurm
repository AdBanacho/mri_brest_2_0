#!/bin/bash -l
# CPU_ON_GPU=1 on one GH200 with synthetic data: Duke conversion (64 processes) and radiomics (40 processes) through the
# real job scripts. Builds the two aarch64 environments the real jobs use. Submit from the project root (or a copy).
#SBATCH --job-name=pack_test
#SBATCH --account=plgvirtudrel2026-gpu-gh200
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=72
#SBATCH --mem=119G
#SBATCH --time=00:30:00
#SBATCH --output=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm/pack_test-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the project root}"
SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
WORK=$SCRATCH/smoke/pack-${SLURM_JOB_ID:?}
trap 'rm -rf -- "$WORK/external/duke/download" "$WORK/external/duke/nifti" "$WORK/pooled/nifti"' EXIT
export CPU_ON_GPU=1 EXTERNAL_ROOT=$WORK/external POOLED_ROOT=$WORK/pooled MASKS=$WORK/pooled/mask_manifest.csv PROJECT_ROOT=$PWD
unset VENV_ROOT STAGE DATASET || true
mkdir -p "$WORK"
took() { printf '### %s: %s s\n' "$1" "$((SECONDS - t))"; t=$SECONDS; }
t=$SECONDS
DATASET=duke bash -l prepare_external.slurm fetch --dry-run > "$WORK/env.log" 2>&1 || { tail -n 40 "$WORK/env.log"; exit 1; }
took 'conversion environment'
( module load ML-bundle; PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONPATH=src "$SCRATCH/.venvs/$(uname -m)/prepare-external-v1/bin/python" configs/smoke/pack_test.py make "$WORK" )
took 'synthetic inputs'
DATASET=duke STAGE=convert PURGE_DICOM=1 bash -l prepare_external.slurm run
took 'Duke conversion, 128 series'
STAGE=merge bash -l pooled_features.slurm run
took 'radiomics environment and 40 studies'
grep -h '^\[' "$POOLED_ROOT"/features/radiomics/logs/*.log | tail -n 3
( module load ML-bundle; PYTHONNOUSERSITE=1 PYTHONPATH=src "$SCRATCH/.venvs/$(uname -m)/prepare-external-v1/bin/python" configs/smoke/pack_test.py check "$WORK" )
