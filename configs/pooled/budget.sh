# GPU budget and job ledger of the pooled study (sourced by submit.sh and pipeline.sh). The limit covers everything:
# segmentation, embeddings, gates, trainings, evaluations and reruns. There is no switch that raises it.
#
# Ledger (tab separated, git-ignored below runs/): time, kind (train|validate|warm|prep|pack|oncotype|oncotype-validate|manual), name, Slurm id, GPUs, estimated
# GPU-h, state, GPU-h so far (sacct). A job counts with its estimate, or with what it already used if that is more;
# once Slurm says that all its tasks ended it counts with the measured hours. Without sacct the estimates stay.
POOLED_PROJECT=${POOLED_PROJECT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
POOLED_LEDGER=${POOLED_LEDGER:-$POOLED_PROJECT/runs/pooled/ledger.tsv}
POOLED_HOURS_FILE=${POOLED_HOURS_FILE:-$POOLED_PROJECT/runs/pooled/hours_3d}      # written by submit.sh --set-hours-3d=X
POOLED_GPU_LIMIT=400      # user, 2026-12-23
POOLED_RERUN_RESERVE=40   # kept free for reruns: deferred runs may not use it
POOLED_ONCOTYPE_HOURS=1.7 # the two appendix runs (configs/oncotype_two), kept free until they are submitted
POOLED_PREP_HOURS=70      # upper estimate of segmentation + embeddings; counted even before those jobs exist, until all have ended

# Estimated hours of the GPU preparation jobs (pipeline.sh); they add up to POOLED_PREP_HOURS.
declare -A PREP_HOURS=([items]=1 [train]=50 [eval]=5 [predict]=7 [mricore]=7)
# CPU work in jobs with one GPU (pipeline.sh CPU_ON_GPU=1, without a CPU grant); upper guesses: one synthetic Duke-size series took
# 20 s and one radiomics study 7-24 s per core on the login node (2026-12-24); no real job yet. They count on top of
# POOLED_PREP_HOURS (ledger kind pack).
declare -A PACK_HOURS=([duke]=1.5 [external]=1 [mama]=1.5 [phases]=1 [radiomics]=2)
# Hours of one training (one fold, one seed) on a GH200 if a 3D training takes 2 h; and of one evaluated fold member.
declare -A HOURS=([3d]=2.0 [seg]=2.6 [2d]=0.5 [r3]=3.5 [mlp]=0.02 [cpu]=0.1)   # cpu: a guess, never measured; it holds one GPU
WARM_HOURS=1.5            # one crop warm-up (submit.sh); an estimate like the others, does not scale with the 3D time
declare -A VALIDATE_HOURS=([3d]=0.05 [seg]=0.05 [2d]=0.02 [r3]=0.1 [mlp]=0 [cpu]=0.05)

# Steps per epoch of the average training fold, relative to G01 (Duke + UCSF only, no I-SPY2): from the splits and the
# expected cohort sizes, not measured (docs/validation, finding A4-02). Used once G01 is measured; the 2 h before that is an
# upper estimate for every fold.
declare -A FOLD_SIZE=([gate]=1 [pcr]=1.77 [receptor]=1.62 [final]=2.42 [internal]=1)
hours_3d() { # measured hours of one 3D training (gate G01), else the estimate
  local v=
  [[ ! -f $POOLED_HOURS_FILE ]] || v=$(tr -d ' \r\n' < "$POOLED_HOURS_FILE")
  if [[ $v =~ ^[0-9]+(\.[0-9]+)?$ ]] && calc_true "$v > 0"; then printf '%s' "$v"; else printf '%s' "${HOURS[3d]}"; fi
}
calc() { awk "BEGIN {printf \"%.2f\", $1}"; }
calc_true() { awk "BEGIN {exit !($1)}"; }
run_hours() { # kind trainings evaluated_members fold_size -> GPU-h; every kind but cpu scales with the measured 3D time
  local size=1; [[ ! -f $POOLED_HOURS_FILE ]] || size=${FOLD_SIZE[${4:-pcr}]}
  [[ $1 != cpu ]] || { calc "$2 * ${HOURS[cpu]} + $3 * ${VALIDATE_HOURS[cpu]}"; return; }
  calc "$(hours_3d) * $size / ${HOURS[3d]} * ($2 * ${HOURS[$1]} + $3 * ${VALIDATE_HOURS[$1]})"
}

# ---------------------------------------------------------------- Slurm
JOB_LIVE='PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUE|RESIZING'
job_live() { # still in squeue (which also lists jobs that ended a moment ago)
  [[ -n ${1:-} ]] && command -v squeue > /dev/null 2>&1 || return 1
  grep -Eq "$JOB_LIVE" <<< "$(squeue -h -j "$1" -o %T 2> /dev/null)"
}
job_never() { grep -q 'DependencyNeverSatisfied' <<< "$(squeue -h -j "$1" -o %r 2> /dev/null)"; }
job_states() { # comma list from sacct, or nothing
  [[ -n ${1:-} ]] && command -v sacct > /dev/null 2>&1 || return 0
  sacct -n -X -P -j "$1" -o State 2> /dev/null | awk '{print $1}' | sort -u | paste -sd, -
}

# ---------------------------------------------------------------- one submit at a time
submit_lock() { # taken by pipeline.sh submit and submit.sh, released at exit; a second submit stops instead of waiting
  local lock owner host pid
  lock=$(dirname -- "$POOLED_LEDGER")/submit.lock host=$(hostname)
  [[ ${POOLED_LOCK_HELD:-} != "$lock" ]] || return 0          # pipeline.sh holds it and calls submit.sh
  mkdir -p -- "$(dirname -- "$lock")"
  if ! mkdir -- "$lock" 2> /dev/null; then                     # mkdir is atomic on NFS too, also between login nodes
    owner=$(cat -- "$lock/owner" 2> /dev/null || true); pid=${owner##* }
    if [[ ${owner% *} == "$host" && $pid =~ ^[0-9]+$ ]] && ! kill -0 "$pid" 2> /dev/null &&
       mv -- "$lock" "$lock.stale.$$" 2> /dev/null; then       # its process is gone: only one submit wins this mv
      rm -rf -- "$lock.stale.$$"; mkdir -- "$lock" 2> /dev/null || { echo "another submit is running (lock $lock)" >&2; exit 1; }
    else
      echo "another submit is running: host and process ${owner:-unknown} (lock $lock). Nothing was started." >&2
      echo "If that process no longer exists on that host: rm -r '$lock'" >&2; exit 1
    fi
  fi
  printf '%s %s\n' "$host" "$$" > "$lock/owner"
  export POOLED_LOCK_HELD=$lock
  trap 'rm -rf -- "$POOLED_LOCK_HELD"' EXIT
}

# ---------------------------------------------------------------- ledger
ledger_add() { # kind name job gpus hours
  mkdir -p -- "$(dirname -- "$POOLED_LEDGER")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\topen\t0\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" "$3" "$4" "$5" >> "$POOLED_LEDGER"
}
ledger_job() { [[ ! -f $POOLED_LEDGER ]] || awk -F'\t' -v k="$1" -v n="$2" '$2 == k && $3 == n {id = $4} END {print id}' "$POOLED_LEDGER"; }
ledger_refresh() { # [target file]: asks sacct about the open jobs; writes the ledger, or a copy for a dry run
  local out=${1:-$POOLED_LEDGER} t kind name id gpus est state used rows new
  [[ -f $POOLED_LEDGER ]] || return 0
  new=$(while IFS=$'\t' read -r t kind name id gpus est state used; do
    if [[ $state == open ]] && command -v sacct > /dev/null 2>&1; then
      rows=$(sacct -n -X -P -j "$id" -o ElapsedRaw,State 2> /dev/null || true)
      if [[ -n $rows ]]; then
        used=$(awk -F'|' -v g="$gpus" '{s += $1} END {printf "%.2f", g * s / 3600}' <<< "$rows")
        grep -Eq "$JOB_LIVE" <<< "$rows" || state=$(awk -F'|' '{split($2, w, " "); print w[1]}' <<< "$rows" | sort -u | paste -sd, -)
      fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$kind" "$name" "$id" "$gpus" "$est" "$state" "$used"
  done < "$POOLED_LEDGER")
  printf '%s\n' "$new" > "$out.tmp.$$" && mv -- "$out.tmp.$$" "$out"
}
ledger_sum() { # prep | runs -> GPU-h counted
  [[ -f $POOLED_LEDGER ]] || { echo 0.00; return; }
  awk -F'\t' -v w="$1" '($2 == "prep") == (w == "prep") && $5 > 0 {s += ($7 != "open") ? $8 : ($8 > $6 ? $8 : $6)} END {printf "%.2f", s}' "$POOLED_LEDGER"
}
prep_finished() { # every segmentation and embedding job has ended (sacct said so) and the outputs exist
  [[ -f $POOLED_LEDGER && -f ${POOLED_SEG_ROOT:-/none}/unified/COMPLETE && -f ${POOLED_FEATURES_ROOT:-/none}/mricore/mricore_pooled.csv ]] || return 1
  awk -F'\t' '$2 == "prep" {if ($7 == "open") open = 1; seen[$3] = 1}
    END {exit open || !(("seg.train" in seen) && ("seg.eval" in seen) && ("seg.predict" in seen) && ("feat.mricore" in seen))}' "$POOLED_LEDGER"
}
budget_spent() { # [extra prep hours]: committed GPU-h; preparation counts with its full allowance until it is finished
  local prep keep=$POOLED_PREP_HOURS; prep=$(calc "$(ledger_sum prep) + ${1:-0}")
  ! prep_finished || keep=0
  calc "($prep > $keep ? $prep : $keep) + $(ledger_sum runs)"
}
gpu_room() { # hours name -> prints why a run outside the pooled tiers does not fit; nothing when it does
  local total; total=$(calc "$(budget_spent) + $1")
  calc_true "$total <= $POOLED_GPU_LIMIT" || echo "BLOCKED: GPU budget: $total GPU-h with $2, limit $POOLED_GPU_LIMIT"
}

# ---------------------------------------------------------------- Oncotype campaigns (configs/campaign, configs/targets)
oncotype_switch() { # what: the full campaigns were decided against (user, 2026-12-24); a real submit needs the switch
  [[ ${ONCOTYPE_V2:-0} == 1 ]] && return 0
  echo "BLOCKED: $1 was decided against (2026-12-24). The two runs of the appendix: configs/oncotype_two/submit.sh." >&2
  echo "If the decision changed: ONCOTYPE_V2=1 (its hours then count against the $POOLED_GPU_LIMIT GPU-h)." >&2
  return 1
}
oncotype_hours() ( # run file -> estimated GPU-h: 1.5 per trained row (v1 measured 0.91 h for one row of B01), 0.2 without images
  set +u; unset stage dry_run; rows=1
  # shellcheck disable=SC1090
  source "$1" > /dev/null
  for k in "${!TRAIN_GRID[@]}"; do IFS='|' read -r -a v <<< "${TRAIN_GRID[$k]}"; rows=$((rows * ${#v[@]})); done
  if [[ ${TRAIN[branches]} == *image* ]]; then calc "$rows * 1.5"; else calc "$rows * 0.2"; fi
)

prep_budget_open() { # hours -> prints why a preparation job may not start; nothing when it may
  local total; total=$(budget_spent "$1")
  calc_true "$total <= $POOLED_GPU_LIMIT" || echo "BLOCKED: GPU budget: $total GPU-h with this job, limit $POOLED_GPU_LIMIT"
}
