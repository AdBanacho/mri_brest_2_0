#!/usr/bin/env bash
# Submit the pooled study (configs/pooled/README.md): every run file trains -> validates (afterok), one evaluation per
# run. No ranking summary: the pre-specified tables come from `python -m mribreast paper --study pcr|receptor`.
#
# Usage (from anywhere; runs from the project root):
#   bash configs/pooled/submit.sh                       # tiers gates + primary; each run only once its gates allow it
#   bash configs/pooled/submit.sh --tier=secondary      # another tier (gates,primary,secondary,optional,deferred or all)
#   bash configs/pooled/submit.sh --dry-run [...]       # print what would be submitted and why the rest waits
#   bash configs/pooled/submit.sh --status              # every run: done, changed inputs, queued, failed; the budget
#   bash configs/pooled/submit.sh --list                # every run: tier, trainings, estimated GPU hours; totals
#   bash configs/pooled/submit.sh --set-hours-3d=1.4    # measured hours of one 3D training (G01), scales every estimate
#   bash configs/pooled/submit.sh P01 S                 # only these run files (prefix match, any tier)
# Options: --skip=NAME[,NAME]  leave these runs out
#          --force             train again although the run is finished, or its inputs changed since it finished
# Environment: POOLED_FINAL=1  allow the final model on TCGA (F01): the last step, after every other choice is final
#   POOLED_ACCEPT_GS_INCOMPLETE=1  gate G-S without its nnU-Net comparison counts as passed (never a failed one)
#   MEDICALNET_WEIGHTS=FILE  GATES_PYTHON=python3 (gates.py: standard library only)
#
# Budget (budget.sh): at most 400 GPU-h for the whole study; nothing raises it. Every submitted job goes into the ledger
# runs/pooled/ledger.tsv with its Slurm id and estimated hours, which sacct replaces by measured ones. Deferred runs also
# have to leave room for every other run that is still to come and for the rerun reserve.
# A run waits while its gates or the analysis plan are open (guard.sh). Re-run this script when they are settled.
# Do not edit or switch the checkout while jobs are queued (tasks run src/ as it is when they start).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
cd -- "$ROOT"

dry=false list=false status=false force=false tiers= skip= set_hours=; filters=()
for arg in "$@"; do
  case $arg in
    --dry-run) dry=true;;
    --list) list=true;;
    --status) status=true dry=true;;
    --set-hours-3d=*) set_hours=${arg#*=};;
    --force) force=true;;
    --tier=*) tiers=${arg#*=};;
    --skip=*) skip=${arg#*=};;
    -h|--help) sed -n '2,31p' "$0"; exit 0;;
    -*) echo "Unknown option: $arg (see --help)" >&2; exit 2;;
    *) filters+=("$arg");;
  esac
done
[[ $list$status == *true* && -z $tiers ]] && tiers=all
if [[ -z $tiers ]]; then ((${#filters[@]})) && tiers=all || tiers=gates,primary; fi
[[ $tiers != all ]] || tiers=gates,primary,secondary,optional,deferred
for t in ${tiers//,/ }; do
  case $t in gates|primary|secondary|optional|deferred) ;; *) echo "Unknown tier: $t (gates primary secondary optional deferred all)" >&2; exit 2;; esac
done

source "$HERE/budget.sh"
if [[ -n $set_hours ]]; then
  [[ $set_hours =~ ^[0-9]+(\.[0-9]+)?$ ]] && calc_true "$set_hours > 0 && $set_hours < 24" || { echo "--set-hours-3d needs hours, got '$set_hours'" >&2; exit 2; }
  mkdir -p -- "$(dirname -- "$POOLED_HOURS_FILE")"; printf '%s\n' "$set_hours" > "$POOLED_HOURS_FILE"
  echo "hours of one 3D training: $set_hours ($POOLED_HOURS_FILE); every estimate now scales with it"; exit 0
fi

declare -A R=()   # the run file as the controller will see it
describe() { # file -> R
  local key value
  R=()
  while IFS='=' read -r key value; do [[ -z $key ]] || R[$key]=$value; done < <(
    set +u; unset stage dry_run
    # shellcheck disable=SC1090
    source "$1" >/dev/null
    rows=1 evals=1
    for k in "${!TRAIN_GRID[@]}"; do IFS='|' read -r -a v <<< "${TRAIN_GRID[$k]}"; rows=$((rows * ${#v[@]})); done
    for k in "${!VALIDATE_GRID[@]}"; do IFS='|' read -r -a v <<< "${VALIDATE_GRID[$k]}"; evals=$((evals * ${#v[@]})); done
    case ${TRAIN[split_scheme]:-per_run} in
      leave_collection_out) folds=3
        [[ -z ${TRAIN_GRID[loco_train_groups]:-} ]] || folds=2 ;;                          # one collection only trains
      final) folds=1 ;;
      *) folds=${TRAIN[num_folds]} ;;
    esac
    case ${TRAIN[image_arch]} in
      feature_lr) kind=cpu ;; feature_mlp) kind=mlp ;; mricore_adapter) kind=r3 ;;
      *) kind=${TRAIN[image_dim]}; [[ -z ${TRAIN[seg_loss_weight]:-} ]] || kind=seg ;;
    esac
    # A main target without labels in I-SPY2 (ER, PR) has no fold that holds I-SPY2 out: 2 folds, also as a grid row.
    fitted=0
    IFS='|' read -r -a v <<< "${TRAIN_GRID[target]:-${TRAIN[target]:-}}"
    for k in "${v[@]}"; do
      if [[ ${TRAIN[split_scheme]:-} == leave_collection_out && $k == @(er_pos|pr_pos) ]]; then fitted=$((fitted + 2)); else fitted=$((fitted + folds)); fi
    done
    fitted=$((fitted * rows / ${#v[@]} * TRAIN[ensemble_seeds]))
    printf '%s\n' "tier=$TIER" "id=${TRAIN[experiment_id]}" "rows=$rows" "evals=$((rows * evals))" "kind=$kind" "trainings=$fitted" \
      "members=$((fitted * evals))" "limit_h=${JOB_TRAIN[time]%%:*}"
    v=${PATHS[validation_root]}; [[ $v == /* ]] || v=$POOLED_DIR/$v
    printf '%s\n' "validation=$v" "checkpoints=${PATHS[checkpoint_root]}"
    for k in "${!PATHS[@]}"; do   # files whose content is part of the training's identity (cli._input_fingerprints)
      case $k in
        clinical_features_file|mama_mia_cohort_file|tcga_cohort_file|phase_records_file|mask_manifest_file|annotation_boxes_file|pretrained_weights_file|pooled_*_file|*_checkpoint_file)
          v=${PATHS[$k]}; [[ -z $v || $v == /* || $v =~ ^[A-Za-z]:[/\\] ]] || v=$POOLED_DIR/$v
          [[ -z $v ]] || printf 'input:%s=%s\n' "$k" "$v" ;;
      esac
    done
    for k in "${!PATHS[@]}"; do   # inputs that must exist before a job starts (the other paths belong to the Duke setup)
      case $k in
        mama_mia_cohort_file|tcga_cohort_file|phase_records_file|mask_manifest_file|pretrained_weights_file|pooled_*_file|*_checkpoint_file)
          [[ -z ${PATHS[$k]} || -f ${PATHS[$k]} ]] || printf 'missing=%s\n' "${PATHS[$k]}" ;;
      esac
    done | sort | head -n 1
  )
  [[ -n ${R[id]:-} && -n ${R[validation]:-} ]] || { echo "cannot read $1" >&2; exit 2; }
}
declare -A SHA=()
sha_of() { # file -> SHA[file] (each file is hashed once)
  [[ -n ${SHA[$1]:-} ]] || { local s; s=$(sha256sum < "$1"); SHA[$1]=sha256:${s%% *}; }
}
FRESH=0 CHANGED=
evaluated() { # of the described run -> FRESH: complete evaluations whose training read the files that are there now;
              # CHANGED: input keys whose content differs from what a finished training recorded
  local d manifest key file was
  FRESH=0 CHANGED=
  for d in "${R[validation]}"/tr-*/ev-*/; do
    [[ -f $d/COMPLETE ]] && grep -q "\"experiment_id\": \"${R[id]}\"" "$d/validation_config.json" || continue
    manifest=$(basename "$(dirname "$d")"); manifest=${R[checkpoints]}/$manifest/train_manifest.json
    local ok=true
    if [[ -f $manifest ]]; then
      for key in "${!R[@]}"; do
        [[ $key == input:* ]] || continue
        file=${R[$key]} key=${key#input:}
        was=$(sed -n 's/^ *"'"$key"'": "\(sha256:[0-9a-f]*\)",*\r*$/\1/p' "$manifest" | head -n 1)
        [[ -n $was ]] || continue
        if [[ -f $file ]]; then sha_of "$file"; [[ ${SHA[$file]} != "$was" ]] || continue; fi
        ok=false; [[ " $CHANGED " == *" $key "* ]] || CHANGED=${CHANGED:+$CHANGED }$key
      done
    fi
    [[ $ok == false ]] || FRESH=$((FRESH + 1))
  done
}
hours_of() { run_hours "${R[kind]}" "${R[trainings]}" "${R[members]}"; }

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
  for f in "${files[@]}"; do describe "$f"; echo "${R[tier]} $(basename "$f" .conf) ${R[rows]} ${R[evals]} ${R[trainings]} ${R[kind]} $(hours_of)"; done |
    awk -v prep="$POOLED_PREP_HOURS" -v reserve="$POOLED_RERUN_RESERVE" -v limit="$POOLED_GPU_LIMIT" -v h3="$(hours_3d)" '
         BEGIN {printf "%-10s %-28s %5s %6s %10s %-5s %7s\n", "tier", "run", "rows", "evals", "trainings", "kind", "GPU-h"; split("gates primary secondary optional deferred", T, " ")}
         {printf "%-10s %-28s %5d %6d %10d %-5s %7.1f\n", $1, $2, $3, $4, $5, $6, $7; n[$1] += ($6 == "cpu" ? 0 : $5); c[$1] += ($6 == "cpu" ? $5 : 0); h[$1] += $7}
         END {for (i = 1; i <= 5; i++) if (T[i] in h) {printf "total %-10s %4d GPU trainings, %3d CPU fits, %7.1f GPU-h\n", T[i], n[T[i]], c[T[i]], h[T[i]]; if (T[i] != "deferred") s += h[T[i]]}
              printf "total %-10s %7.1f GPU-h = %.1f runs above without deferred + %.1f segmentation and embeddings + %.1f rerun reserve; limit %.1f\n", "planned", s + prep + reserve, s, prep, reserve, limit
              printf "(estimates: %s h per 3D training)\n", h3}'
  exit 0
fi

set +u; source "$HERE/base.conf" >/dev/null; set -u    # guard functions and the paths they need
complete() { describe "$HERE/$1.conf"; evaluated; ((FRESH >= R[evals])); }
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

# ---------------------------------------------------------------- ledger, budget
if [[ $dry == true ]]; then   # a preview reads sacct too, but leaves the ledger alone
  copy=$(mktemp); trap 'rm -f -- "$copy"' EXIT
  [[ ! -f $POOLED_LEDGER ]] || { ledger_refresh "$copy"; }
  POOLED_LEDGER=$copy
else ledger_refresh; fi
planned= # GPU-h of runs outside the deferred tier that were never submitted; computed when a deferred run asks for it
PLANNED() {
  local f name; planned=0
  for f in "$HERE"/[GPSFO][0-9][0-9]_*.conf; do
    name=$(basename "$f" .conf); grep -q '^TIER=deferred' "$f" && continue
    [[ -z $(ledger_job train "$name") ]] || continue
    describe "$f"; evaluated; ((FRESH >= R[evals])) || planned=$(calc "$planned + $(hours_of)")
  done
}
budget_open() { # tier hours -> prints why the run does not fit; nothing when it does
  local spent; spent=$(budget_spent)
  if calc_true "$spent + $2 > $POOLED_GPU_LIMIT"; then
    echo "BLOCKED: GPU budget: $spent GPU-h committed + $2 for this run > limit $POOLED_GPU_LIMIT"; return; fi
  [[ $1 == deferred ]] || return 0
  if calc_true "$spent + $planned + $POOLED_RERUN_RESERVE + $2 > $POOLED_GPU_LIMIT"; then
    echo "DEFERRED: GPU budget: $spent GPU-h committed + $planned for planned runs + $POOLED_RERUN_RESERVE rerun reserve + $2 for this run > limit $POOLED_GPU_LIMIT"; fi
}

# ---------------------------------------------------------------- one run
QUEUE= NOTE= TRAINED=false
job_check() { # name -> QUEUE (live jobs), NOTE (what went wrong before), TRAINED (training finished, evaluation missing)
  local t v s; QUEUE= NOTE= TRAINED=false
  t=$(ledger_job train "$1") v=$(ledger_job validate "$1")
  if job_live "$t"; then QUEUE="train $t${v:+, validate $v}"; return; fi
  s=$(job_states "$t")
  if job_live "$v"; then
    if job_never "$v" || [[ -n $s && $s != COMPLETED ]]; then
      NOTE="training job $t ended as ${s:-unknown}; validation job $v can never start"
      # scancel only touches this script's own job, which waits for a training that is gone
      if [[ $dry == false ]] && command -v scancel > /dev/null 2>&1; then
        if scancel "$v" 2> /dev/null; then NOTE+=' (cancelled)'; else NOTE+=" (cancel it: scancel $v)"; fi; fi
    else QUEUE="validate $v"; fi
    return
  fi
  [[ -n $t ]] || return 0
  if [[ $s == COMPLETED ]]; then
    TRAINED=true; NOTE="training job $t finished, evaluation incomplete (validation job ${v:--}: $(job_states "$v"))"
  else NOTE="training job $t ended as ${s:-unknown}"; fi
}
for f in "${files[@]}"; do
  name=$(basename "$f" .conf); describe "$f"
  row() { printf '%-26s %s\n' "$name" "$1"; }
  if [[ ,$skip, == *",$name,"* ]]; then row queued; continue; fi
  job_check "$name"
  if [[ -n $QUEUE ]]; then row "queued ($QUEUE)"; continue; fi
  evaluated
  if [[ $force == false ]] && ((FRESH >= R[evals])); then row done; continue; fi
  if [[ $force == false && -n $CHANGED ]]; then
    row "CHANGED INPUTS: a finished training read another version of: $CHANGED. Its results do not belong to the current files. Restore the files, or move the old results away and train again with --force"; continue
  fi
  [[ $force == false ]] || TRAINED=false
  [[ -z $NOTE ]] || row "NOTE: $NOTE"
  reason=$(pooled_guard "$name") || true
  if [[ -z $reason && -n ${R[missing]:-} ]]; then
    reason="WAITING: missing ${R[missing]}"
    [[ ${R[missing]} != "$MEDICALNET_WEIGHTS" ]] || reason+=' (MedicalNet weights: README.md; set MEDICALNET_WEIGHTS)'
  fi
  if [[ $TRAINED == true ]]; then t_h=0; else t_h=$(run_hours "${R[kind]}" "${R[trainings]}" 0); fi
  v_h=$(run_hours "${R[kind]}" 0 "${R[members]}"); gpus=1; [[ ${R[kind]} != cpu ]] || gpus=0
  if [[ -z $reason && $gpus == 1 ]]; then
    if [[ ${R[tier]} == deferred && -z $planned ]]; then PLANNED; describe "$f"; fi
    reason=$(budget_open "${R[tier]}" "$(calc "$t_h + $v_h")")
  fi
  if [[ -n $reason ]]; then row "$reason"; continue; fi
  # One array task trains one row. If a row may need longer than the job limit, the same job is queued again behind it:
  # every finished ensemble member is kept, so the next job continues and a finished training returns at once.
  links=$(awk -v h="$(calc "$(run_hours "${R[kind]}" "${R[trainings]}" 0) / ${R[rows]}")" -v l="${R[limit_h]}" 'BEGIN {n = int(1.25 * h / l); print n + 1}')
  if [[ $dry == true ]]; then
    if [[ $status == true ]]; then row "not submitted (may start: $(calc "$t_h + $v_h") GPU-h)"; continue; fi
    plan=$(bash run_experiment.sh --train --config "$f" --dry-run | sed -n 's/^train: //p')
    row "would submit train ($plan; ${R[trainings]} trainings, $(calc "$t_h + $v_h") GPU-h$( ((links == 1)) || echo ", $links jobs in a row")) -> validate (${R[evals]} evaluations)"; continue
  fi
  export POOLED_VIA_SUBMIT=$name   # guard in base.conf
  if [[ $TRAINED == true ]]; then dep=()
  else
    t= all=
    for ((k = 1; k <= links; k++)); do
      dep=(); [[ -z $t ]] || dep=(--dependency "afterany:$t")
      t=$(bash run_experiment.sh --train --config "$f" "${dep[@]+"${dep[@]}"}" | slurm_id); [[ -n $t ]] || { echo "$name: train submit failed" >&2; exit 1; }
      ledger_add train "$name" "$t" "$gpus" "$(calc "$t_h / $links")"; all=${all:+$all }$t
    done
    dep=(--dependency "afterok:$t")
  fi
  v=$(bash run_experiment.sh --validate --config "$f" "${dep[@]+"${dep[@]}"}" | slurm_id)
  [[ -n $v ]] || { echo "$name: validate submit failed" >&2; exit 1; }
  ledger_add validate "$name" "$v" "$gpus" "$v_h"
  if [[ $TRAINED == true ]]; then row "validate $v (training finished earlier)"
  else row "train $t -> validate $v$( ((links == 1)) || echo " (training jobs in a row: $all)")"; fi
done
measured=$(ledger_job train G01_R2-scratch__init)
if [[ ! -f $POOLED_HOURS_FILE && -n $measured && $(job_states "$measured") == COMPLETED ]]; then
  s=$(sacct -n -X -P -j "$measured" -o ElapsedRaw 2> /dev/null | awk '{s += $1} END {if (s > 0) printf "%.2f", s / 3600 / 5}')
  [[ -z $s ]] || echo "G01 measured $s h per 3D training (estimate ${HOURS[3d]}): bash configs/pooled/submit.sh --set-hours-3d=$s"
fi
spent=$(budget_spent)
echo "GPU budget: $spent of $POOLED_GPU_LIMIT GPU-h committed ($(ledger_sum runs) runs; segmentation and embeddings $(calc "$spent - $(ledger_sum runs)")), $(calc "$POOLED_GPU_LIMIT - $spent") left"
