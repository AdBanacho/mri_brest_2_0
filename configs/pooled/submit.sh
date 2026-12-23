#!/usr/bin/env bash
# Submit the pooled study (configs/pooled/README.md): every run file trains -> validates (afterok), one evaluation per
# run. No ranking summary: the pre-specified tables come from `python -m mribreast paper --study pcr|receptor`.
#
# Usage (from anywhere; runs from the project root):
#   bash configs/pooled/submit.sh                       # tiers gates + primary; each run only once its gates allow it
#   bash configs/pooled/submit.sh --tier=secondary      # another tier (gates,primary,secondary,optional or all)
#   bash configs/pooled/submit.sh --dry-run [...]       # print what would be submitted and why the rest waits
#   bash configs/pooled/submit.sh --list                # every run: tier, trainings, estimated GPU hours; totals
#   bash configs/pooled/submit.sh P01 S                 # only these run files (prefix match, any tier)
# Options: --skip=NAME[,NAME]  runs whose jobs are still queued (pipeline.sh passes them)
#          --force             submit runs that already have a complete evaluation
# Environment: POOLED_FINAL=1  allow the final models on TCGA (F*): the last step, after every other choice is final
#   POOLED_ACCEPT_GS_INCOMPLETE=1  gate G-S without its nnU-Net comparison counts as passed (never a failed one)
#   MEDICALNET_WEIGHTS=FILE  GATES_PYTHON=python3 (gates.py: standard library only)
#
# A run waits while its gates or the analysis plan are open (guard.sh). Re-run this script when they are settled.
# Do not edit or switch the checkout while jobs are queued (tasks run src/ as it is when they start).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
cd -- "$ROOT"

dry=false list=false force=false tiers= skip=; filters=()
for arg in "$@"; do
  case $arg in
    --dry-run) dry=true;;
    --list) list=true;;
    --force) force=true;;
    --tier=*) tiers=${arg#*=};;
    --skip=*) skip=${arg#*=};;
    -h|--help) sed -n '2,22p' "$0"; exit 0;;
    -*) echo "Unknown option: $arg (see --help)" >&2; exit 2;;
    *) filters+=("$arg");;
  esac
done
[[ $list == true && -z $tiers ]] && tiers=all
if [[ -z $tiers ]]; then ((${#filters[@]})) && tiers=all || tiers=gates,primary; fi
[[ $tiers != all ]] || tiers=gates,primary,secondary,optional
for t in ${tiers//,/ }; do
  case $t in gates|primary|secondary|optional) ;; *) echo "Unknown tier: $t (gates primary secondary optional all)" >&2; exit 2;; esac
done

# Hours per training (one fold, one seed) on a GH200: README "Budget". Estimates, not measurements.
declare -A HOURS=([3d]=2.0 [seg]=2.6 [2d]=0.5 [r3]=3.5 [mlp]=0.02 [cpu]=0)

declare -A R=()   # the run file as the controller will see it
describe() { # file -> R
  local key value
  R=()
  while IFS='=' read -r key value; do R[$key]=$value; done < <(
    set +u; unset stage dry_run
    # shellcheck disable=SC1090
    source "$1" >/dev/null
    rows=1; for k in "${!TRAIN_GRID[@]}"; do IFS='|' read -r -a v <<< "${TRAIN_GRID[$k]}"; rows=$((rows * ${#v[@]})); done   # P06: ER/PR rows have 2 folds, counted as 3
    case ${TRAIN[split_scheme]:-per_run} in
      leave_collection_out) folds=3
        [[ ${TRAIN[target]:-} != er_pos && ${TRAIN[target]:-} != pr_pos ]] || folds=2      # no ER/PR in ISPY2
        [[ -z ${TRAIN_GRID[loco_train_groups]:-} ]] || folds=2 ;;                          # one collection only trains
      final) folds=1 ;;
      *) folds=${TRAIN[num_folds]} ;;
    esac
    case ${TRAIN[image_arch]} in
      feature_lr) kind=cpu ;; feature_mlp) kind=mlp ;; mricore_adapter) kind=r3 ;;
      *) kind=${TRAIN[image_dim]}; [[ -z ${TRAIN[seg_loss_weight]:-} ]] || kind=seg ;;
    esac
    printf '%s\n' "tier=$TIER" "id=${TRAIN[experiment_id]}" "rows=$rows" "kind=$kind" "trainings=$((rows * folds * TRAIN[ensemble_seeds]))"
    v=${PATHS[validation_root]}; [[ $v == /* ]] || v=$POOLED_DIR/$v
    printf '%s\n' "validation=$v"
    for k in "${!PATHS[@]}"; do   # inputs that must exist before a job starts (the other paths belong to the Duke setup)
      case $k in
        mama_mia_cohort_file|tcga_cohort_file|phase_records_file|mask_manifest_file|pretrained_weights_file|pooled_*_file|*_checkpoint_file)
          [[ -z ${PATHS[$k]} || -f ${PATHS[$k]} ]] || printf 'missing=%s\n' "${PATHS[$k]}" ;;
      esac
    done | sort | head -n 1
  )
  [[ -n ${R[id]:-} && -n ${R[validation]:-} ]] || { echo "cannot read $1" >&2; exit 2; }
}
evaluated() { # complete evaluations of the described run (one per training row)
  local d n=0
  for d in "${R[validation]}"/tr-*/ev-*/; do
    [[ -f $d/COMPLETE ]] && grep -q "\"experiment_id\": \"${R[id]}\"" "$d/validation_config.json" && n=$((n + 1))
  done
  echo "$n"
}

files=()
for f in "$HERE"/G[0-9][0-9]_*.conf "$HERE"/P[0-9][0-9]_*.conf "$HERE"/S[0-9][0-9]_*.conf \
         "$HERE"/F[0-9][0-9]_*.conf "$HERE"/O[0-9][0-9]_*.conf; do
  name=$(basename "$f" .conf)
  if ((${#filters[@]})); then
    keep=false; for p in "${filters[@]}"; do [[ $name == "$p"* ]] && keep=true; done
    [[ $keep == true ]] || continue
  fi
  tier=$(sed -n 's/^TIER=//p' "$f"); [[ ,$tiers, == *",$tier,"* ]] || continue
  files+=("$f")
done
((${#files[@]})) || { echo "No run files to submit${filters[*]:+ for: ${filters[*]}} in tiers $tiers" >&2; exit 1; }

if [[ $list == true ]]; then
  for f in "${files[@]}"; do describe "$f"; echo "${R[tier]} $(basename "$f" .conf) ${R[rows]} ${R[trainings]} ${R[kind]} ${HOURS[${R[kind]}]}"; done |
    awk 'BEGIN {printf "%-10s %-28s %5s %10s %-5s %7s\n", "tier", "run", "rows", "trainings", "kind", "GPU-h"; split("gates primary secondary optional", T, " ")}
         {printf "%-10s %-28s %5d %10d %-5s %7.1f\n", $1, $2, $3, $4, $5, $4 * $6; n[$1] += ($5 == "cpu" ? 0 : $4); c[$1] += ($5 == "cpu" ? $4 : 0); h[$1] += $4 * $6}
         END {for (i = 1; i <= 4; i++) if (T[i] in h) {printf "total %-10s %4d GPU trainings, %3d CPU fits, %7.1f GPU-h\n", T[i], n[T[i]], c[T[i]], h[T[i]]; s += h[T[i]]}
              printf "total %-10s %44.1f GPU-h (estimates; approved 100-200, up to 350 with R3)\n", "all", s}'
  exit 0
fi

set +u; source "$HERE/base.conf" >/dev/null; set -u    # guard functions and the paths they need
complete() { describe "$HERE/$1.conf"; (($(evaluated) >= R[rows])); }
decide() { # write the gate decision once the gate runs it needs are evaluated
  local gates
  if [[ -z $(pooled_decision r2_init) ]]; then complete G01_R2-scratch__init && complete G02_R2-pre__init || return 0
  else [[ $(pooled_decision g_r3) == pending ]] && complete G03_R3__pilot || return 0; fi
  describe "$HERE/G01_R2-scratch__init.conf"; gates=${R[validation]}
  local -a cmd=("${GATES_PYTHON:-python3}" "$HERE/gates.py" --validation_root "$gates" --out "$POOLED_GATE_DECISION"
    --checkpoint_root "$SCRATCH/pooled_v1/gates/checkpoints" --segmentation "$POOLED_SEG_ROOT/evaluation/gate_g_s.json")
  if [[ $dry == true ]]; then echo "would run: ${cmd[*]}"; return 0; fi
  "${cmd[@]}" || { echo "gate decision failed: nothing that depends on it is submitted" >&2; return 0; }
}
decide

slurm_id() { sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p' | tail -1; }
for f in "${files[@]}"; do
  name=$(basename "$f" .conf); describe "$f"
  if [[ ,$skip, == *",$name,"* ]]; then printf '%-26s queued\n' "$name"; continue; fi
  if [[ $force == false ]] && (($(evaluated) >= R[rows])); then printf '%-26s done\n' "$name"; continue; fi
  reason=$(pooled_guard "$name") || true
  if [[ -z $reason && -n ${R[missing]:-} ]]; then
    reason="WAITING: missing ${R[missing]}"
    [[ ${R[missing]} != "$MEDICALNET_WEIGHTS" ]] || reason+=' (MedicalNet weights: README.md; set MEDICALNET_WEIGHTS)'
  fi
  if [[ -n $reason ]]; then printf '%-26s %s\n' "$name" "$reason"; continue; fi
  if [[ $dry == true ]]; then
    plan=$(bash run_experiment.sh --train --config "$f" --dry-run | sed -n 's/^train: //p')
    printf '%-26s would submit train (%s; %s trainings) -> validate\n' "$name" "$plan" "${R[trainings]}"; continue
  fi
  t=$(bash run_experiment.sh --train --config "$f" | slurm_id); [[ -n $t ]] || { echo "$name: train submit failed" >&2; exit 1; }
  v=$(bash run_experiment.sh --validate --config "$f" --dependency "afterok:$t" | slurm_id)
  [[ -n $v ]] || { echo "$name: validate submit failed" >&2; exit 1; }
  printf '%-26s train %s -> validate %s\n' "$name" "$t" "$v"
done
