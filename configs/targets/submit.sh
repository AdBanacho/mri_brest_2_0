#!/usr/bin/env bash
# Submit the multi-target campaign W1 (configs/targets/README.md): every run file trains -> validates
# (afterok), then one summarize after all validations (afterany) writes runs/targets_v1/summary (per-target
# tables, targets/target_summary.csv, Table S6).
#
# Usage (from anywhere; runs from the project root):
#   bash configs/targets/submit.sh             # submit everything (T03 only with FULL_COHORT_IMAGES=1)
#   bash configs/targets/submit.sh --dry-run   # print what would be submitted, submit nothing
#   bash configs/targets/submit.sh T01 T04     # only these run files (prefix match)
# Options: --after=SPEC  Slurm dependency added to every train job (pipeline.sh: the warm-up job)
# Environment: FULL_COHORT_IMAGES=1  the Duke images of the whole cohort (~900 patients, design W0.2) are under
#   data/duke/nifti; without it T03 (image models) is skipped: the current download holds the 261 Oncotype patients.
#
# A real submit needs ONCOTYPE_V2=1 (switched off with the Oncotype campaign v2, 2026-12-24); its hours count against the
# limit of the pooled study (configs/pooled/budget.sh).
#
# Do not edit or switch the checkout while jobs are queued (tasks run src/ as it is when they start).
set -euo pipefail
TARGETS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$TARGETS/../.." && pwd)
cd -- "$ROOT"

dry=false after=; filters=()
for arg in "$@"; do
  case $arg in
    --dry-run) dry=true;;
    --after=*) after=${arg#*=};;
    -h|--help) sed -n '2,18p' "$0"; exit 0;;
    -*) echo "Unknown option: $arg (see --help)" >&2; exit 2;;
    *) filters+=("$arg");;
  esac
done

runs=()
for f in "$TARGETS"/T[0-9][0-9]_*.conf; do
  name=$(basename "$f" .conf)
  if ((${#filters[@]})); then
    keep=false; for p in "${filters[@]}"; do [[ $name == "$p"* ]] && keep=true; done
    [[ $keep == true ]] || continue
  fi
  if grep -q '^NEEDS_FULL_COHORT_IMAGES=true' "$f" && [[ ${FULL_COHORT_IMAGES:-0} != 1 ]]; then
    echo "$name: skipped (needs the full-cohort Duke images; set FULL_COHORT_IMAGES=1 once they are converted)"
    continue
  fi
  runs+=("$f")
done
((${#runs[@]})) || { echo "No run files to submit${filters[*]:+ for: ${filters[*]}}" >&2; exit 1; }

source "$ROOT/configs/pooled/budget.sh"   # one GPU ledger and one limit for every study
if [[ $dry == false ]]; then
  oncotype_switch "the multi-target campaign W1" || exit 2
  submit_lock
  total=0; for f in "${runs[@]}"; do total=$(calc "$total + $(oncotype_hours "$f")"); done
  why=$(gpu_room "$total" "these runs"); [[ -z $why ]] || { echo "$why" >&2; exit 2; }
fi

slurm_id() { sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p' | tail -1; }

validations=()
for f in "${runs[@]}"; do
  name=$(basename "$f" .conf)
  train=(bash run_experiment.sh --train --config "$f"); [[ -z $after ]] || train+=(--dependency "$after")
  if [[ $dry == true ]]; then
    printf '%-26s %s\n' "$name" "$("${train[@]}" --dry-run | sed -n 's/^train: //p')${after:+ after $after}"
    continue
  fi
  t=$("${train[@]}" | slurm_id); [[ -n $t ]] || { echo "$name: train submit failed" >&2; exit 1; }
  ledger_add oncotype "$name" "$t" 1 "$(oncotype_hours "$f")"
  v=$(bash run_experiment.sh --validate --config "$f" --dependency "afterok:$t" | slurm_id)
  [[ -n $v ]] || { echo "$name: validate submit failed" >&2; exit 1; }
  ledger_add oncotype-validate "$name" "$v" 1 0.05
  validations+=("$v"); printf '%-26s train %s -> validate %s\n' "$name" "$t" "$v"
done

if [[ $dry == true ]]; then echo "would submit: summarize after all validations"; exit 0; fi
s=$(bash run_experiment.sh --summarize --config "${runs[0]}" \
      --dependency "afterany:$(IFS=:; echo "${validations[*]}")" | slurm_id)
echo "summarize (multi-target, runs/targets_v1/summary): Slurm ID $s"
