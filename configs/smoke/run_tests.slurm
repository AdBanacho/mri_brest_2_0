#!/bin/bash -l
# Run the non-slow pytest suite on a GH200 node, inside the campaign runtime env built by the first training job
# (submit with --dependency after it). pytest goes into its own --target dir; the managed env is not modified.
#SBATCH --job-name=smoke_pytest
#SBATCH --account=plgvirtudrel2026-gpu-gh200
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/smoke/slurm/pytest-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the project root}"
export PYTHONNOUSERSITE=1
module load ML-bundle
export PYTHONNOUSERSITE=1
ROOT=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
env_dir=$(ls -dt "$ROOT"/.venvs/"$(uname -m)"/runtime-*/ 2>/dev/null | while read -r d; do [[ -f $d/.ready ]] && { echo "$d"; break; }; done)
[[ -n $env_dir ]] || { echo "no ready runtime env under $ROOT/.venvs" >&2; exit 1; }
py=$env_dir/bin/python
tools=$ROOT/smoke/pytest-target
[[ -d $tools/pytest ]] || PIP_CONFIG_FILE=/dev/null PIP_USER=false PIP_NO_CACHE_DIR=1 "$py" -m pip install -q --target "$tools" pytest
echo "env: $env_dir"
PYTHONPATH="$tools:$PWD/src:$PWD" "$py" -m pytest -q -m "not slow" -p no:cacheprovider
