#!/usr/bin/env bash
# The two Oncotype runs of paper B's appendix (user decision 2026-12-24): B1 and A1 of the screening campaign, with the
# corrected reading of the Duke boxes. v1 (runs/campaign, runs/archive) is neither read nor changed; the rest of the
# campaign stays off (configs/campaign/submit.sh needs ONCOTYPE_V2=1).
#
#   bash configs/oncotype_two/submit.sh --dry-run   # what would be submitted
#   bash configs/oncotype_two/submit.sh             # train -> validate for both; about 1.7 GPU-h, in the 400 GPU-h ledger
#
# Needs the new Duke conversion with its sidecars behind data/duke/nifti (docs/pooled-runbook.md).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
cd -- "$ROOT"
dry=false
case ${1:-} in --dry-run) dry=true ;; '') ;; *) sed -n '2,10p' "$0" >&2; exit 2 ;; esac
source "$ROOT/configs/pooled/budget.sh"

images=$ROOT/data/duke/nifti
if [[ -z $(find -L "$images/_conversion" -maxdepth 1 -name '*.json' -print -quit 2> /dev/null) ]]; then
  reason="$images has no converter sidecars: these are not the images of the new Duke conversion"
  [[ $dry == true ]] || { echo "BLOCKED: $reason. Nothing was started." >&2; exit 2; }
  echo "a submit would be BLOCKED: $reason"
fi
[[ $dry == true ]] || submit_lock
slurm_id() { sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p' | tail -n 1; }
for run in B01_models:1.5 A01_tabular_clinical:0.2; do
  name=${run%%:*} hours=${run##*:} cfg=$HERE/${run%%:*}.conf
  old=$(ledger_job oncotype "$name")
  if [[ -n $old && ! $(job_states "$old") =~ FAIL|CANCEL|TIMEOUT|OUT_OF ]]; then
    printf '%-24s already submitted (job %s)\n' "$name" "$old"; continue; fi
  why=$(gpu_room "$hours" "$name"); [[ -z $why ]] || { echo "$why" >&2; [[ $dry == true ]] || exit 2; }
  if [[ $dry == true ]]; then
    printf '%-24s %s; %s GPU-h\n' "$name" "$(bash run_experiment.sh --train --config "$cfg" --dry-run | sed -n 's/^train: //p')" "$hours"; continue; fi
  t=$(bash run_experiment.sh --train --config "$cfg" | slurm_id); [[ -n $t ]] || { echo "$name: train submit failed" >&2; exit 1; }
  ledger_add oncotype "$name" "$t" 1 "$hours"
  v=$(bash run_experiment.sh --validate --config "$cfg" --dependency "afterok:$t" | slurm_id)
  [[ -n $v ]] || { echo "$name: validate submit failed" >&2; exit 1; }
  ledger_add oncotype-validate "$name" "$v" 1 0.05
  printf '%-24s train %s -> validate %s\n' "$name" "$t" "$v"
done
