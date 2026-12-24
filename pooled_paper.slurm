#!/bin/bash -l
# pooled_paper.slurm -- tables, figures and numbers of the two pooled papers (docs/pooled-runbook.md, step 10).
#
# Login node:  bash pooled_paper.slurm submit pcr|receptor [--dry-run]     one GH200 job per paper, booked in the GPU ledger
# On a node:   bash pooled_paper.slurm run pcr|receptor
#
# The job writes everything that needs no images first, then runs again with --render_images (Grad-CAM cases of Fig 6, site
# probe of S5) into the same folder. If the second step fails, the tables of the first are kept and the job ends with 1.
# It uses the runtime environment that the training jobs built (the newest one with .ready); it builds none.
# Output: runs/pooled/paper_a (pcr), runs/pooled/paper_b (receptor). Paths come from configs/pooled/base.conf.
set -euo pipefail
fail() { printf 'pooled_paper: %s\n' "$*" >&2; exit 2; }
ROOT=${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
cd -- "$ROOT"
mode=${1:-} study=${2:-} dry=false
[[ ${3:-} != --dry-run ]] || dry=true
[[ $mode == submit || $mode == run ]] && [[ $study == pcr || $study == receptor ]] || fail 'usage: bash pooled_paper.slurm submit|run pcr|receptor [--dry-run]'
HOURS_ESTIMATE=1.5        # a guess, never measured

set +u
# shellcheck disable=SC1091
source "$ROOT/configs/pooled/base.conf" > /dev/null
set -u
validation=$ROOT/runs/pooled/validation
runtime_env() { # newest finished environment of the compute nodes
  local f
  f=$(ls -t "$PYTHON_VENV_ROOT/${ENV_ARCH:-aarch64}"/runtime-*/.ready 2> /dev/null | head -n 1) || true
  [[ -n $f ]] || fail "no finished runtime environment (.ready) in $PYTHON_VENV_ROOT/${ENV_ARCH:-aarch64}: the first training job builds it"
  dirname -- "$f"
}
compgen -G "$validation/tr-*/ev-*/COMPLETE" > /dev/null || fail "no finished evaluation in $validation"
env_dir=$(runtime_env)

if [[ $mode == run ]]; then
  export PYTHONNOUSERSITE=1
  if ((${#MODULES[@]})) && type module > /dev/null 2>&1; then for m in "${MODULES[@]}"; do module load "$m"; done; fi
  export PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  printf 'environment: %s\n' "$env_dir"
  args=(-m mribreast paper --study "$study" --validation_root "$validation" --checkpoint_root "${PATHS[checkpoint_root]}"
        --segmentation_dir "$POOLED_SEG_ROOT/evaluation")
  if [[ $study == pcr ]]; then
    args+=(--journal radiology-ai --out "$ROOT/runs/pooled/paper_a")
    clinical=$EXTERNAL_ROOT/ispy2/meta/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx
    if [[ -f $clinical ]]; then args+=(--ispy2_clinical_file "$clinical")
    else echo "NOTE: no I-SPY2 clinical table ($clinical): the treatment-arm table stays pending"; fi
  else
    args+=(--journal eur-radiol --out "$ROOT/runs/pooled/paper_b")
    if [[ -d $ROOT/runs/campaign_v2/validation ]]; then args+=(--oncotype_root "$ROOT/runs/campaign_v2/validation")
    else echo 'NOTE: no runs/campaign_v2/validation: the Oncotype table (S9) stays pending'; fi
  fi
  "$env_dir/bin/python" "${args[@]}" || { echo 'pooled_paper: the tables failed' >&2; exit 1; }
  "$env_dir/bin/python" "${args[@]}" --render_images ||
    { echo 'pooled_paper: the image step failed; the tables of the first step are kept (see slots.csv)' >&2; exit 1; }
  exit 0
fi

# ---------------------------------------------------------------- submit (login node)
source "$ROOT/configs/pooled/budget.sh"
logs=${PATHS[slurm_logs]}
cmd=(sbatch --parsable --job-name="pool_paper_$study" --account="${JOB_VALIDATE[account]}" --partition="${JOB_VALIDATE[partition]}"
     --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 --chdir="$ROOT" --output="$logs/pool_paper_$study-%j.out"
     --error="$logs/pool_paper_$study-%j.err" --export="ALL,PROJECT_ROOT=$ROOT" "$ROOT/pooled_paper.slurm" run "$study")
if [[ $dry == true ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
submit_lock
old=$(ledger_job manual "paper_$study"); ! job_live "$old" || fail "paper $study is already queued: job $old"
why=$(gpu_room "$HOURS_ESTIMATE" "paper $study"); [[ -z $why ]] || fail "$why"
mkdir -p -- "$logs"
id=$("${cmd[@]}") || fail 'sbatch failed'
id=${id%%;*}
ledger_add manual "paper_$study" "$id" 1 "$HOURS_ESTIMATE"
echo "paper $study: Slurm ID $id ($HOURS_ESTIMATE GPU-h booked)"
