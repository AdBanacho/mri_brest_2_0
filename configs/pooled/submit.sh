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
#   bash configs/pooled/submit.sh --book=JOBID:HOURS:NAME   # put a GPU job started by hand into the ledger
#   bash configs/pooled/submit.sh P01 S                 # only these run files (prefix match, any tier)
# Options: --skip=NAME[,NAME]  leave these runs out
#          --force             train again although the run is finished, or its inputs changed since it finished
# Environment: POOLED_FINAL=1  allow the final model on TCGA (F01): the last step, after every other choice is final
#   POOLED_ACCEPT_GS_INCOMPLETE=1  gate G-S without its nnU-Net comparison counts as passed (never a failed one)
#   POOLED_WARMUP=gpu|cpu|0  crop warm-up as a GPU job (default) | as a CPU job on ACCOUNT / PARTITION (a CPU grant) | none
#   MEDICALNET_WEIGHTS=FILE  GATES_PYTHON=python3 (gates.py: standard library only)
#
# Budget (budget.sh): at most 400 GPU-h for the whole study; nothing raises it. Every submitted job goes into the ledger
# runs/pooled/ledger.tsv with its Slurm id and estimated hours, which sacct replaces by measured ones. Deferred runs also
# have to leave room for every other run that is still to come and for the rerun reserve.
# Warm-up: the image crops of a run are built once per distinct cache by one job (run_experiment.sh --prepare) before its
# trainings start (afterok); runs with the same crops share it. Submitted only together with a run that may start.
# A run waits while its gates or the analysis plan are open (guard.sh). Re-run this script when they are settled.
# Do not edit or switch the checkout while jobs are queued (tasks run src/ as it is when they start).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
cd -- "$ROOT"

dry=false list=false status=false force=false tiers= skip= set_hours= book=; filters=()
for arg in "$@"; do
  case $arg in
    --dry-run) dry=true;;
    --list) list=true;;
    --status) status=true dry=true;;
    --set-hours-3d=*) set_hours=${arg#*=};;
    --book=*) book=${arg#*=} status=false;;
    --force) force=true;;
    --tier=*) tiers=${arg#*=};;
    --skip=*) skip=${arg#*=};;
    -h|--help) sed -n '2,35p' "$0"; exit 0;;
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

WARMUP=${POOLED_WARMUP:-gpu}
case $WARMUP in gpu|cpu|0) ;; *) echo "POOLED_WARMUP must be gpu, cpu or 0, got '$WARMUP'" >&2; exit 2;; esac
if [[ $WARMUP == cpu && ( -z ${ACCOUNT:-} || $ACCOUNT == *-gpu-* ) ]]; then
  echo "POOLED_WARMUP=cpu needs a CPU grant in ACCOUNT, got '${ACCOUNT:-}': no CPU-only jobs on the GPU account" >&2; exit 2; fi

source "$HERE/budget.sh"
if [[ -n $set_hours ]]; then
  [[ $set_hours =~ ^[0-9]+(\.[0-9]+)?$ ]] && calc_true "$set_hours > 0 && $set_hours < 24" || { echo "--set-hours-3d needs hours, got '$set_hours'" >&2; exit 2; }
  mkdir -p -- "$(dirname -- "$POOLED_HOURS_FILE")"; printf '%s\n' "$set_hours" > "$POOLED_HOURS_FILE"
  echo "hours of one 3D training: $set_hours ($POOLED_HOURS_FILE); every estimate now scales with it"; exit 0
fi

if [[ -n $book ]]; then
  [[ $book =~ ^([0-9]+(_[0-9]+)?):([0-9]+(\.[0-9]+)?):([A-Za-z0-9_.-]+)$ ]] || { echo "--book needs JOBID:HOURS:NAME, got '$book'" >&2; exit 2; }
  id=${BASH_REMATCH[1]} hours=${BASH_REMATCH[3]} name=${BASH_REMATCH[5]}
  submit_lock
  [[ ! -f $POOLED_LEDGER ]] || ! awk -F'\t' -v id="$id" '$4 == id {f = 1} END {exit !f}' "$POOLED_LEDGER" ||
    { echo "job $id is already in the ledger ($POOLED_LEDGER)" >&2; exit 2; }
  ledger_add manual "$name" "$id" 1 "$hours"; echo "booked: $name, job $id, one GPU, $hours GPU-h (sacct replaces the estimate)"; exit 0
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
    size=receptor; [[ ${TRAIN[target]:-} != pcr* && ${TRAIN_GRID[target]:-} != pcr* ]] || size=pcr
    case ${TRAIN[split_scheme]:-per_run} in final) size=final ;; leave_collection_out) ;; *) size=internal ;; esac
    [[ $TIER != gates && ${TRAIN[experiment_id]} != G03* ]] || size=gate
    printf '%s\n' "size=$size" "tier=$TIER" "id=${TRAIN[experiment_id]}" "rows=$rows" "evals=$((rows * evals))" "kind=$kind" "trainings=$fitted" \
      "members=$((fitted * evals))" "limit_h=${JOB_TRAIN[time]%%:*}"
    case $kind in 3d|seg|2d|r3)   # everything that selects or shapes the cached crops, except the files (warm_keys)
      v="${TRAIN[image_dim]} mm=${TRAIN[crop_spacing]} phases=${TRAIN[phase_selection]} duke=${TRAIN[duke_lesion_source]:-mask}"
      if [[ ${TRAIN[image_dim]} == 2d ]]; then v+=" size=${TRAIN[target_size_2d]} slices=${TRAIN[slice_selection]}:${TRAIN[slices_per_study]}"
      else v+=" size=${TRAIN[target_size]}"; fi
      for k in mask_kind mask_roi_classes mask_origin_filter mask_qc_filter; do [[ -z ${TRAIN[$k]:-} ]] || v+=" $k=${TRAIN[$k]}"; done
      printf 'crops=%s\n' "$v"
      if [[ ${TRAIN[split_scheme]} == final ]]; then echo scope=final; else echo "scope=${TRAIN[collection_filter]:-all}"; fi ;;
    esac
    printf '%s\n' "prepared=${PATHS[prepared_root]}" "warm_gpus=${JOB_PREPARE[gpus]}"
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
# ---------------------------------------------------------------- crop warm-up
declare -A WARM_ID=()   # warm-ups submitted (or planned) by this call
warm_keys() { # of the described run -> WARM: its warm-up; WARM_ALL: the one with the same crops of every collection
  local k v files=
  WARM= WARM_ALL=
  [[ -n ${R[crops]:-} && $WARMUP != 0 ]] || return 0
  for k in clinical_features_file mama_mia_cohort_file tcga_cohort_file phase_records_file mask_manifest_file annotation_boxes_file; do
    v=${R[input:$k]:-}
    [[ -n $v && ( $k != annotation_boxes_file || ${R[crops]} == *duke=annotation_box* ) ]] || continue
    if [[ -f $v ]]; then sha_of "$v"; files+="$k=${SHA[$v]} "; else files+="$k=absent "; fi
  done
  WARM=$(printf '%s|%s|%s' "${R[crops]}" "${R[scope]}" "$files" | sha256sum); WARM=warm_${WARM:0:12}
  [[ ${R[scope]} == all || ${R[scope]} == final ]] && return 0
  WARM_ALL=$(printf '%s|%s|%s' "${R[crops]}" all "$files" | sha256sum); WARM_ALL=warm_${WARM_ALL:0:12}
}
warm_done() { # warm-up -> finished for the current files (they are part of its name), and the cache is still there
  [[ -d ${R[prepared]}/dce4 ]] && grep -qs "\"experiment_id\": \"$1\"" "${R[prepared]%/*}"/warmup/_prepare/*/prepare_manifest.json
}
warm_check() { # of the described run -> WARM_JOB: unfinished warm-up to wait for; WARM_TODO: one must be submitted
  local k id
  WARM_JOB= WARM_TODO=false WARM_NOTE=
  warm_keys; [[ -n $WARM ]] || return 0
  for k in $WARM $WARM_ALL; do if warm_done "$k"; then return 0; fi; done
  for k in $WARM $WARM_ALL; do
    id=${WARM_ID[$k]:-$(ledger_job warm "$k")}
    if [[ -n ${WARM_ID[$k]:-} ]] || job_live "$id"; then WARM_JOB=$id; return 0; fi
  done
  WARM_TODO=true; id=$(ledger_job warm "$WARM")
  [[ -z $id ]] || WARM_NOTE="warm-up job $id ended as $(job_states "$id") without a finished cache; it runs again and keeps the crops that exist"
}
warm_config() { # run file -> its configuration as one warm-up task: first grid row, every collection of the grid
  local file=$POOLED_PROJECT/runs/pooled/warmup/$WARM.conf
  mkdir -p -- "$(dirname -- "$file")"
  {
    printf '# Generated by configs/pooled/submit.sh. Source of truth: %s\nsource %q\n' "$1" "$1"
    printf 'for _k in "${!PATHS[@]}"; do\n  _v=${PATHS[$_k]}\n  [[ -z $_v || $_v == /* || $_v =~ ^[A-Za-z]:[/\\] ]] || PATHS[$_k]=%q/$_v\ndone\n' "$HERE"
    printf 'for _k in "${!TRAIN_GRID[@]}"; do [[ $_k == collection_filter ]] || TRAIN[$_k]=${TRAIN_GRID[$_k]%%%%|*}; done\n'
    printf 'unset _k _v; TRAIN_GRID=()\nTRAIN[experiment_id]=%s TRAIN[num_workers]=${JOB_PREPARE[cpus]}\n' "$WARM"
    printf 'PATHS[checkpoint_root]=%q   # only for the manifest of the warm-up\n' "${R[prepared]%/*}/warmup"
  } > "$file"
  printf '%s' "$file"
}

hours_of() { run_hours "${R[kind]}" "${R[trainings]}" "${R[members]}" "${R[size]}"; }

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
  for f in "${files[@]}"; do
    describe "$f"; warm_keys; [[ ${R[warm_gpus]} != 0 ]] || WARM= WARM_ALL=
    echo "${R[tier]} $(basename "$f" .conf) ${R[rows]} ${R[evals]} ${R[trainings]} ${R[kind]} $(hours_of) $([[ ${R[tier]} == gates ]] && echo "$WARM" || echo "${WARM_ALL:-$WARM}")"; done |
    awk -v warm="$WARM_HOURS" -v prep="$POOLED_PREP_HOURS" -v reserve="$POOLED_RERUN_RESERVE" -v onco="$POOLED_ONCOTYPE_HOURS" -v limit="$POOLED_GPU_LIMIT" -v h3="$(hours_3d)" '
         BEGIN {printf "%-10s %-28s %5s %6s %10s %-5s %7s\n", "tier", "run", "rows", "evals", "trainings", "kind", "GPU-h"; split("gates primary secondary optional deferred", T, " ")}
         {printf "%-10s %-28s %5d %6d %10d %-5s %7.1f\n", $1, $2, $3, $4, $5, $6, $7; n[$1] += ($6 == "cpu" ? 0 : $5); c[$1] += ($6 == "cpu" ? $5 : 0); h[$1] += $7
          if (NF > 7 && $1 != "deferred" && !($8 in crops)) {crops[$8]; w += warm}}
         END {for (i = 1; i <= 5; i++) if (T[i] in h) {printf "total %-10s %4d GPU trainings, %3d CPU fits, %7.1f GPU-h\n", T[i], n[T[i]], c[T[i]], h[T[i]]; if (T[i] != "deferred") s += h[T[i]]}
              printf "total %-10s %7.1f GPU-h = %.1f runs above without deferred + %.1f crop warm-ups + %.1f segmentation and embeddings + %.1f Oncotype appendix + %.1f rerun reserve; limit %.1f\n", "planned", s + w + prep + onco + reserve, s, w, prep, onco, reserve, limit
              printf "(estimates: %s h per 3D training)\n", h3}'
  exit 0
fi

set +u; source "$HERE/base.conf" >/dev/null; set -u    # guard functions and the paths they need
[[ $dry == true ]] || submit_lock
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
  local f name; local -A seen=(); planned=0
  [[ -n $(ledger_job oncotype B01_models) ]] || planned=$POOLED_ONCOTYPE_HOURS
  for f in "$HERE"/[GPSFO][0-9][0-9]_*.conf; do
    name=$(basename "$f" .conf); grep -q '^TIER=deferred' "$f" && continue
    [[ -z $(ledger_job train "$name") ]] || continue
    describe "$f"; evaluated; ((FRESH >= R[evals])) || planned=$(calc "$planned + $(hours_of)")
    warm_check; [[ $WARM_TODO == false || -n ${seen[$WARM]:-} || ${R[warm_gpus]} == 0 ]] || { seen[$WARM]=1; planned=$(calc "$planned + $WARM_HOURS"); }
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
  local t v s id; QUEUE= NOTE= TRAINED=false
  t=$(ledger_job train "$1") v=$(ledger_job validate "$1")
  if job_live "$t" && job_never "$t"; then   # every training job of the run waits for the warm-up itself
    NOTE="training job $t can never start: its crop warm-up failed (log: slurm/pool_prepare-*)"
    if [[ $dry == false ]] && command -v scancel > /dev/null 2>&1; then   # only this run's own waiting jobs
      for id in $(awk -F'\t' -v n="$1" '$3 == n && ($2 == "train" || $2 == "validate") {print $4}' "$POOLED_LEDGER"); do
        [[ $(squeue -h -j "$id" -o %T 2> /dev/null) != PENDING ]] || scancel "$id" 2> /dev/null || NOTE+=" (cancel it: scancel $id)"
      done
      ledger_refresh
    fi
    return
  fi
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
  if [[ $TRAINED == true ]]; then t_h=0; else t_h=$(run_hours "${R[kind]}" "${R[trainings]}" 0 "${R[size]}"); fi
  v_h=$(run_hours "${R[kind]}" 0 "${R[members]}" "${R[size]}"); gpus=1
  w_h=0 WARM= WARM_JOB= WARM_TODO=false WARM_NOTE=
  if [[ -z $reason && $gpus == 1 ]]; then
    if [[ ${R[tier]} == deferred && -z $planned ]]; then PLANNED; describe "$f"; fi
    if [[ $TRAINED == false ]]; then warm_check; [[ $WARM_TODO == false || ${R[warm_gpus]} == 0 ]] || w_h=$WARM_HOURS; fi
    reason=$(budget_open "${R[tier]}" "$(calc "$t_h + $v_h + $w_h")")
  fi
  if [[ -n $reason ]]; then row "$reason"; continue; fi
  [[ -z $WARM_NOTE ]] || row "NOTE: $WARM_NOTE"
  # One array task trains one row. If a row may need longer than the job limit, the same job is queued again behind it:
  # every finished ensemble member is kept, so the next job continues and a finished training returns at once.
  links=$(awk -v h="$(calc "$(run_hours "${R[kind]}" "${R[trainings]}" 0 "${R[size]}") / ${R[rows]}")" -v l="${R[limit_h]}" 'BEGIN {n = int(1.25 * h / l); print n + 1}')
  if [[ $dry == true ]]; then
    if [[ $status == true ]]; then row "not submitted (may start: $(calc "$t_h + $v_h + $w_h") GPU-h)"; continue; fi
    if [[ $WARM_TODO == true ]]; then
      WARM_ID[$WARM]=$WARM WARM_JOB=$WARM
      row "would submit warm-up $WARM (crops ${R[crops]}, collections ${R[scope]}; $w_h GPU-h)"; fi
    plan=$(bash run_experiment.sh --train --config "$f" --dry-run | sed -n 's/^train: //p')
    row "would submit train ($plan; ${R[trainings]} trainings, $(calc "$t_h + $v_h") GPU-h$( ((links == 1)) || echo ", $links jobs in a row")) -> validate (${R[evals]} evaluations)${WARM_JOB:+ (after warm-up $WARM_JOB)}"; continue
  fi
  export POOLED_VIA_SUBMIT=$name   # guard in base.conf
  if [[ $WARM_TODO == true ]]; then
    cfg=$(warm_config "$f")
    WARM_JOB=$(bash run_experiment.sh --prepare --config "$cfg" | slurm_id); [[ -n $WARM_JOB ]] || { echo "$name: warm-up submit failed" >&2; exit 1; }
    WARM_ID[$WARM]=$WARM_JOB; ledger_add warm "$WARM" "$WARM_JOB" "${R[warm_gpus]}" "$w_h"
    row "warm-up $WARM_JOB ($WARM: crops ${R[crops]}, collections ${R[scope]})"
  fi
  if [[ $TRAINED == true ]]; then dep=()
  else
    t= all=
    for ((k = 1; k <= links; k++)); do
      after=${WARM_JOB:+afterok:$WARM_JOB}; [[ -z $t ]] || after=${after:+$after,}afterany:$t
      dep=(); [[ -z $after ]] || dep=(--dependency "$after")
      t=$(bash run_experiment.sh --train --config "$f" "${dep[@]+"${dep[@]}"}" | slurm_id); [[ -n $t ]] || { echo "$name: train submit failed" >&2; exit 1; }
      ledger_add train "$name" "$t" "$gpus" "$(calc "$t_h / $links")"; all=${all:+$all }$t
    done
    dep=(--dependency "afterok:$t")
  fi
  v=$(bash run_experiment.sh --validate --config "$f" "${dep[@]+"${dep[@]}"}" | slurm_id)
  [[ -n $v ]] || { echo "$name: validate submit failed" >&2; exit 1; }
  ledger_add validate "$name" "$v" "$gpus" "$v_h"
  if [[ $TRAINED == true ]]; then row "validate $v (training finished earlier)"
  else row "train $t -> validate $v$( ((links == 1)) || echo " (training jobs in a row: $all)")${WARM_JOB:+ (after warm-up $WARM_JOB)}"; fi
done
if [[ $status == true && -s $POOLED_LEDGER ]]; then
  awk -F'\t' '$2 == "warm" {printf "%-26s job %s, %s\n", $3, $4, $7 == "open" ? "queued or running" : $7}' "$POOLED_LEDGER"
fi
measured=$(ledger_job train G01_R2-scratch__init)
if [[ ! -f $POOLED_HOURS_FILE && -n $measured && $(job_states "$measured") == COMPLETED ]]; then
  s=$(sacct -n -X -P -j "$measured" -o ElapsedRaw 2> /dev/null | awk '{s += $1} END {if (s > 0) printf "%.2f", s / 3600 / 5}')
  [[ -z $s ]] || echo "G01 measured $s h per 3D training (estimate ${HOURS[3d]}): bash configs/pooled/submit.sh --set-hours-3d=$s"
fi
spent=$(budget_spent)
echo "GPU budget: $spent of $POOLED_GPU_LIMIT GPU-h committed ($(ledger_sum runs) runs; segmentation and embeddings $(calc "$spent - $(ledger_sum runs)")), $(calc "$POOLED_GPU_LIMIT - $spent") left"
