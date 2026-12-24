#!/usr/bin/env bash
# pipeline.sh -- the whole mribreast 2.0 pipeline on Helios (PLGrid, Slurm) from ONE entry point.
# Run on the LOGIN node from the project checkout (inside tmux: downloads may run here for hours):
#
#   bash pipeline.sh plan                 # what would run, per stage; changes nothing (= submit --dry-run)
#   bash pipeline.sh submit               # run/submit every default stage that is not done yet; re-run to resume
#   bash pipeline.sh status               # read-only: done / queued / failed per stage
#   bash pipeline.sh approve PART [CODE]  # patients left out (images|masks|masks_tcga): shows the list; CODE approves it
#
# Options: --dry-run  --from STAGE  --only STAGE[,STAGE]  --datasets duke,ispy2,tcga_breast,mama_mia
#          --campaign DIR (default configs/campaign)  --runs SPEC[,SPEC] (default: base.conf EXTCHECK_RUNS)  --force
# Stages, in order (docs/slurm.md "One entry point"):
#   env       login node: Bash, sbatch, campaign config check; reports the compute environment
#   fetch     login node: external-fetch of the non-image files (Duke + selected datasets); links data/duke/*.xlsx
#   duke      Duke images: select/check/download (login node, or jobs with COMPUTE_INTERNET=1) -> convert (CPU job);
#             links data/duke/nifti -> $EXTERNAL_ROOT/duke/nifti
#   mricore   MRI-CORE embeddings + segmentation (GPU jobs, after duke); fetches the mri_foundation repo + SAM weights
#   warmup    run_experiment.sh --prepare for the first B01 row: builds the compute venv and the image cache once
#   campaign  configs/campaign/submit.sh: train -> validate per run file -> summarize (+ paper), after warmup/mricore
#   targets   configs/targets/submit.sh: multi-target campaign W1 (runs/targets_v1), after warmup; image runs only
#             with FULL_COHORT_IMAGES=1 (configs/targets/README.md)
#   external  external cohorts (prepare_external.slurm): select/check/download -> convert -> cohort.csv
#   pooled_data  pooled cohort images (docs/research/pooled-design.md P2): MAMA-MIA ISPY1/ISPY2/NACT fetch (login
#             node, $SYNAPSE) -> convert (CPU job); Duke full cohort (W0.2, configs/datasets/duke_full.selection.csv);
#             TCGA from the external stage; then one CPU job writes the per-study phase records (time-based phases)
#   pooled_seg  lesion segmentation S0-S3 (P3, GPU jobs via segment_mri_core.slurm, after pooled_data): STAGE=train
#             (items job + fold array: 4 leave-collection-out + final) -> STAGE=eval (Dice, gate G-S) -> STAGE=predict
#             (Duke patients without expert masks + QC sheet, then the unified mask manifest of all collections)
#   pooled_features  per-study features from the unified masks (P5, pooled_features.slurm, after pooled_seg): MRI-CORE
#             mask-ROI embeddings (GPU job) and PyRadiomics (CPU array + assembly job) for all collections
#   pooled    the pooled pCR + receptor study (P7, configs/pooled/submit.sh): gate runs and primary runs; each run waits
#             while a gate or the analysis plan is open (WAITING/BLOCKED with the reason; re-run submit afterwards)
#   extcheck  validate --external_cohort_file for the --runs trainings, then a final summarize (external table)
# On request only: mricore, warmup, campaign, targets, extcheck (the Oncotype campaigns, not to be run: user, 2026-12-24).
# They need --only (or --from that stage) and ONCOTYPE_V2=1; every other call leaves them out and says so.
# A stage is skipped when its outputs exist; a job recorded in $STATE_DIR/jobs.tsv that is still in squeue is
# reused as the dependency instead of being submitted again. --force ignores the outputs (never a queued job).
#
# Settings (environment): EXTERNAL_ROOT (default <base.conf SCRATCH>/external)  STATE_DIR (<SCRATCH>/pipeline)
#   COMPUTE_INTERNET=0|1 (default 0: downloads run on the login node; 1: as Slurm jobs, compute-node HTTPS unverified)
#   ACCOUNT PARTITION (CPU jobs: a CPU grant, on Helios *-cpu; without one nothing that needs a CPU job is downloaded)
#   CPU_ON_GPU=1 (default 0; without a CPU grant): conversion, phase records and radiomics run as jobs with one GPU on
#             the GPU account, many processes side by side on its 72 cores; booked in the GPU ledger (kind pack)
#   SUBSET=pilot|full (I-SPY2)  SYNAPSE (MAMA-MIA token: interactive shell only; never reaches a job or a command line)
#   MRI_FOUNDATION_REPO (default <project>/../mri_foundation)  CAMPAIGN_RUNS="B01 A01" (campaign run-file filter)
#   TARGETS_RUNS="T01 T02" (targets run-file filter)  FULL_COHORT_IMAGES=0|1 (targets image runs, default 0)
#   EXTCHECK_ALPHA (fusion_alpha of the external check, default 0.5; image branch only, so it labels the eval only)
#   POOLED_ROOT (default <SCRATCH>/pooled: phase records)  MAMA_ROOT (default <SCRATCH>/mama_mia: prepare_mama_mia.slurm)
#   POOLED_DUKE_FULL=0|1 (default 1: download + convert every Duke DCE phase of all 922 patients, ~335 GB DICOM)
#   DUKE_BATCHES (default 4: parts of that download; the DICOM of a series is deleted once its NIfTI was read back and
#             equals it, and the next part starts after the conversion job)  PIPELINE_POLL (default 60 s between checks)
#   POOLED_SEG_ROOT (default <POOLED_ROOT>/segmentation)  NNUNET_MANIFESTS NNUNET_DUKE_MASKS TCGA_MASK_MANIFEST (optional
#             pooled_seg inputs, passed to segment_mri_core.slurm)
#   POOLED_FEATURES_ROOT (default <POOLED_ROOT>/features)  RADIOMICS_SHARDS (default 20: array tasks of the radiomics)
#   POOLED_TIERS (default gates,primary; also secondary, optional, deferred)  POOLED_RUNS="P01 S03" (run-file filter, any tier)
#   MEDICALNET_WEIGHTS (ResNet18 file, configs/pooled/README.md)  POOLED_FINAL=1 (final models on TCGA: last step)
# Everything else (paths, accounts, GPU resources) comes from configs/campaign/base.conf and the existing scripts.
set -euo pipefail
set +x   # never trace: the environment may hold $SYNAPSE
export LC_ALL=C
fail() { printf 'pipeline: %s\n' "$*" >&2; exit 2; }
((BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3))) || fail 'Bash >= 4.3 is required'
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$ROOT"

# The token stays in this shell only; it is handed to the MAMA-MIA login-node steps, never exported further.
SYNAPSE_TOKEN=${SYNAPSE:-}
unset SYNAPSE STAGE FROM_STAGE DATASET

STAGES=(env fetch duke mricore warmup campaign targets external pooled_data pooled_seg pooled_features pooled extcheck)
ON_REQUEST=(mricore warmup campaign targets extcheck)   # Oncotype campaigns and what only they need: only by name, with ONCOTYPE_V2=1
KNOWN_DATASETS=(duke ispy2 tcga_breast mama_mia)
MRI_FOUNDATION_GIT=https://github.com/mazurowski-lab/mri_foundation.git                  # docs/slurm.md
SAM_URL=https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth             # mri_foundation README
MRICORE_DRIVE='https://drive.google.com/file/d/1nPkTI3H0vsujlzwY8jxjKwAbOCTJv4yW/view'  # mri_foundation README

usage() { sed -n '2,57p' "$ROOT/pipeline.sh" | sed 's/^# \{0,1\}//'; }

# ------------------------------------------------------------------------------------------------ arguments
command=${1:-}
case "$command" in
  plan|submit|status) shift ;;
  approve) part=${2:-} code=${3:-}; set --
    case "$part" in images|masks|masks_tcga) ;; *) fail 'usage: bash pipeline.sh approve images|masks|masks_tcga [CODE]' ;; esac ;;
  -h|--help|help) usage; exit 0 ;;
  "") usage >&2; exit 2 ;;
  *) fail "unknown command '$command' (plan|submit|status|approve)" ;;
esac
DRY=false FORCE=false from= only= datasets=duke,ispy2,tcga_breast,mama_mia campaign=configs/campaign
runs=   # --runs; default: base.conf EXTCHECK_RUNS, else B1 (B01_models:mri_model=densenet121)
while (($#)); do
  opt=$1 val=
  case "$opt" in
    --*=*) val=${opt#*=}; opt=${opt%%=*} ;;
    --from|--only|--datasets|--campaign|--runs) (($# >= 2)) || fail "$opt needs a value"; val=$2; shift ;;
  esac
  case "$opt" in
    --dry-run) DRY=true ;;
    --force) FORCE=true ;;
    --from) from=$val ;;
    --only) only=$val ;;
    --datasets) datasets=$val ;;
    --campaign) campaign=$val ;;
    --runs) runs=$val ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option $1 (see --help)" ;;
  esac
  shift
done
[[ "$command" != plan ]] || DRY=true
[[ -z "$from" || -z "$only" ]] || fail '--from and --only cannot be combined'

SELECTED=() LEFT_OUT=()
add_default() { # stage: selected, unless it runs on request only and --from does not name it
  if [[ " ${ON_REQUEST[*]} " == *" $1 "* && "$1" != "$from" ]]; then LEFT_OUT+=("$1"); else SELECTED+=("$1"); fi
}
if [[ -n "$only" ]]; then
  IFS=, read -r -a SELECTED <<< "$only"
  for s in "${SELECTED[@]}"; do [[ " ${STAGES[*]} " == *" $s "* ]] || fail "unknown stage '$s' (${STAGES[*]})"; done
elif [[ -n "$from" ]]; then
  [[ " ${STAGES[*]} " == *" $from "* ]] || fail "unknown stage '$from' (${STAGES[*]})"
  started=false
  for s in "${STAGES[@]}"; do [[ "$s" == "$from" ]] && started=true; [[ $started == false ]] || add_default "$s"; done
else
  for s in "${STAGES[@]}"; do add_default "$s"; done
fi
selected() { [[ " ${SELECTED[*]} " == *" $1 "* ]]; }

IFS=, read -r -a DS_ARGS <<< "$datasets"
EXT=()   # external datasets (Duke is always prepared: the campaign trains on it)
for ds in "${DS_ARGS[@]}"; do
  [[ " ${KNOWN_DATASETS[*]} " == *" $ds "* ]] || fail "unknown dataset '$ds' (${KNOWN_DATASETS[*]})"
  [[ "$ds" == duke || " ${EXT[*]-} " == *" $ds "* ]] || EXT+=("$ds")
done
MAMA_SKIPPED=false
if [[ " ${EXT[*]-} " == *" mama_mia "* && -z "$SYNAPSE_TOKEN" ]]; then
  MAMA_SKIPPED=true
  kept=(); for ds in "${EXT[@]}"; do [[ "$ds" == mama_mia ]] || kept+=("$ds"); done; EXT=(${kept[@]+"${kept[@]}"})
fi

# ------------------------------------------------------------------------------------------------ campaign values
[[ -f "$campaign/base.conf" && -f "$campaign/submit.sh" ]] || fail "--campaign $campaign lacks base.conf/submit.sh"
CAMPAIGN_DIR=$(cd -- "$campaign" && pwd)
# -s: never resolve links. data/duke/* are links, and the duke stage must see (and name) the link, not its target.
abs_from() { if [[ -z "$2" || "$2" == /* || "$2" =~ ^[A-Za-z]:[/\\] ]]; then printf '%s' "$2"; else realpath -ms -- "$1/$2"; fi; }
# base.conf is the single source of the campaign's paths (sourced in a subshell, as the controller does).
mapfile -t CV < <(
  set +u; cd -- "$CAMPAIGN_DIR"
  # shellcheck disable=SC1091
  source ./base.conf >/dev/null
  printf '%s\n' "$SCRATCH" "$PYTHON_VENV_ROOT" "${PATHS[clinical_features_file]}" "${PATHS[metadata_file]}" \
    "${PATHS[imaging_features_file]}" "${PATHS[annotation_boxes_file]}" "${PATHS[image_root]}" \
    "${PATHS[checkpoint_root]}" "${PATHS[validation_root]}" "${PATHS[summary_root]}" "$MRICORE_EMBEDDINGS" "$MRICORE_MASKS" "${EXTCHECK_RUNS:-}"
)
((${#CV[@]} == 13)) || fail "could not read $CAMPAIGN_DIR/base.conf"
C_SCRATCH=${CV[0]}
C_VENV=$(abs_from "$CAMPAIGN_DIR" "${CV[1]}")
declare -A DUKE_INPUT=(
  [clinical_features_file]=$(abs_from "$CAMPAIGN_DIR" "${CV[2]}") [metadata_file]=$(abs_from "$CAMPAIGN_DIR" "${CV[3]}")
  [imaging_features_file]=$(abs_from "$CAMPAIGN_DIR" "${CV[4]}") [annotation_boxes_file]=$(abs_from "$CAMPAIGN_DIR" "${CV[5]}")
)
C_IMAGE_ROOT=$(abs_from "$CAMPAIGN_DIR" "${CV[6]}")
C_CHECKPOINTS=$(abs_from "$CAMPAIGN_DIR" "${CV[7]}")
C_VALIDATION=$(abs_from "$CAMPAIGN_DIR" "${CV[8]}")
C_SUMMARY=$(abs_from "$CAMPAIGN_DIR" "${CV[9]}")
C_EMBEDDINGS=$(abs_from "$CAMPAIGN_DIR" "${CV[10]}")
C_MASKS=$(abs_from "$CAMPAIGN_DIR" "${CV[11]}")
RUNS_GIVEN=${runs:+1}
runs=${runs:-${CV[12]:-B01_models:mri_model=densenet121}}   # trainings of the external check

EXTERNAL_ROOT=${EXTERNAL_ROOT:-$C_SCRATCH/external}
STATE_DIR=${STATE_DIR:-$C_SCRATCH/pipeline}
JOBS=$STATE_DIR/jobs.tsv
COMPUTE_INTERNET=${COMPUTE_INTERNET:-0}
[[ "$COMPUTE_INTERNET" == 0 || "$COMPUTE_INTERNET" == 1 ]] || fail 'COMPUTE_INTERNET must be 0 or 1'
export CPU_ON_GPU=${CPU_ON_GPU:-0}
[[ "$CPU_ON_GPU" == 0 || "$CPU_ON_GPU" == 1 ]] || fail 'CPU_ON_GPU must be 0 or 1'
[[ "$CPU_ON_GPU" == 0 || "$COMPUTE_INTERNET" == 0 ]] || fail 'CPU_ON_GPU=1 needs COMPUTE_INTERNET=0: a download never holds a GPU'
EXTCHECK_ALPHA=${EXTCHECK_ALPHA:-0.5}
POOLED_ROOT=${POOLED_ROOT:-$C_SCRATCH/pooled}
MAMA_ROOT=${MAMA_ROOT:-$C_SCRATCH/mama_mia}
POOLED_DUKE_FULL=${POOLED_DUKE_FULL:-1}
[[ "$POOLED_DUKE_FULL" == 0 || "$POOLED_DUKE_FULL" == 1 ]] || fail 'POOLED_DUKE_FULL must be 0 or 1'
DUKE_BATCHES=${DUKE_BATCHES:-4} PIPELINE_POLL=${PIPELINE_POLL:-60}
[[ "$DUKE_BATCHES" =~ ^[1-9][0-9]*$ ]] || fail 'DUKE_BATCHES must be a positive integer'
[[ "$PIPELINE_POLL" =~ ^[0-9]+$ ]] || fail 'PIPELINE_POLL must be whole seconds'
DUKE_FULL_SELECTION=$ROOT/configs/datasets/duke_full.selection.csv
POOLED_SEG_ROOT=${POOLED_SEG_ROOT:-$POOLED_ROOT/segmentation}
POOLED_FEATURES_ROOT=${POOLED_FEATURES_ROOT:-$POOLED_ROOT/features}
F_MRICORE=$POOLED_FEATURES_ROOT/mricore/mricore_pooled.csv F_RADIOMICS=$POOLED_FEATURES_ROOT/radiomics/radiomics_pooled.csv
POOLED_DIR=$ROOT/configs/pooled
[[ ! -f "$POOLED_DIR/guard.sh" ]] || source "$POOLED_DIR/guard.sh"   # completeness of the cohort, gates
POOLED_TIERS=${POOLED_TIERS:-gates,primary}
read -r -a POOLED_FILTERS <<< "${POOLED_RUNS:-}"
SEG_FOLDS=(loco-DUKE loco-ISPY1 loco-ISPY2 loco-NACT final)   # segment_mri_core.slurm SEG_ARRAY 0-4, in this order
SEG_MIN_STEPS=${SEG_MIN_STEPS:-6000}   # steps of a real segmentation fold (prepare/segmentation/train.py default)
if [[ -f "$POOLED_DIR/budget.sh" ]]; then source "$POOLED_DIR/budget.sh"
else prep_budget_open() { :; }; ledger_add() { :; }; submit_lock() { :; }; job_never() { false; }; gpu_room() { :; }; declare -A PREP_HOURS=() PACK_HOURS=(); fi
DUKE_DIGEST_NAME=$(basename -- "${CV[3]}")
MRI_FOUNDATION_REPO=$(realpath -m -- "${MRI_FOUNDATION_REPO:-$ROOT/../mri_foundation}")
DUKE_NIFTI=$EXTERNAL_ROOT/duke/nifti
read -r -a CAMPAIGN_FILTERS <<< "${CAMPAIGN_RUNS:-}"
read -r -a TARGETS_FILTERS <<< "${TARGETS_RUNS:-}"
# Multi-target campaign (stage targets): its summary root comes from configs/targets/base.conf.
TARGETS_DIR=$ROOT/configs/targets T_SUMMARY= T_VALIDATION= T_EXTCHECK=
if [[ -f "$TARGETS_DIR/base.conf" && -f "$TARGETS_DIR/submit.sh" ]]; then
  mapfile -t TV < <(set +u; cd -- "$TARGETS_DIR"; source ./base.conf >/dev/null
    printf '%s
' "${PATHS[summary_root]}" "${PATHS[validation_root]}" "${EXTCHECK_RUNS:-}")
  T_SUMMARY=$(abs_from "$TARGETS_DIR" "${TV[0]}") T_VALIDATION=$(abs_from "$TARGETS_DIR" "${TV[1]}") T_EXTCHECK=${TV[2]:-}
fi
# External checks of the target campaign (real external validation on harmonised columns) need its image runs,
# which only exist with FULL_COHORT_IMAGES=1; added to the default --runs then.
if [[ -z "$RUNS_GIVEN" && "${FULL_COHORT_IMAGES:-0}" == 1 && -n "$T_EXTCHECK" ]]; then runs=$runs,$T_EXTCHECK; fi

# Run files the campaign submits (same selection rule as submit.sh).
CAMPAIGN_FILES=()
for f in "$CAMPAIGN_DIR"/[A-D][0-9][0-9]_*.conf; do
  [[ -f "$f" ]] || continue
  name=$(basename "$f" .conf) keep=true
  if ((${#CAMPAIGN_FILTERS[@]})); then
    keep=false; for p in "${CAMPAIGN_FILTERS[@]}"; do [[ $name == "$p"* ]] && keep=true; done
  fi
  [[ $keep == false ]] || CAMPAIGN_FILES+=("$f")
done
((${#CAMPAIGN_FILES[@]})) || fail "no campaign run files match CAMPAIGN_RUNS='${CAMPAIGN_RUNS:-}'"
campaign_needs() { grep -l "$1" "${CAMPAIGN_FILES[@]}" >/dev/null 2>&1; }

# ------------------------------------------------------------------------------------------------ helpers
is_dry() { [[ "$DRY" == true ]]; }
say() { printf '  %s\n' "$*"; }
cmdline() { local s; printf -v s ' %q' "$@"; printf '%s' "${s# }"; }
header() { printf '\n== %s ==\n' "$*"; }
act() { # a login-node step with side effects: printed, executed unless dry run
  if is_dry; then say "would run: $(cmdline "$@")"; return 0; fi
  say "run: $(cmdline "$@")"
  "$@" || fail "step failed: $(cmdline "$@") -- fix it and re-run pipeline.sh (finished steps are skipped)"
}
OUT=
capture() { # a submission (or its own --dry-run, which submits nothing): output in OUT, shown indented
  say "$(is_dry && echo 'dry run' || echo 'submit'): $(cmdline "$@")"
  if ! OUT=$("$@" 2>&1); then
    [[ -z "$OUT" ]] || printf '%s\n' "$OUT" | sed 's/^/    | /' >&2
    fail "submission failed: $(cmdline "$@") -- nothing after it was submitted; re-run pipeline.sh to resume"
  fi
  [[ -z "$OUT" ]] || printf '%s\n' "$OUT" | cut -c1-230 | sed 's/^/    | /'   # long task argv lines shortened
}
slurm_id() { sed -n "s/^${1:-.*}Slurm ID \([0-9_]*\).*/\1/p" <<< "$OUT" | tail -n 1; }
join_dep() { local out= d; for d in "$@"; do [[ -z "$d" ]] || out=${out:+$out,}$d; done; printf '%s' "$out"; }

record() { # unit id
  is_dry && return 0
  mkdir -p -- "$STATE_DIR"
  printf '%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$1" "$2" >> "$JOBS"
}
last_job() { [[ -f "$JOBS" ]] || return 0; awk -F'\t' -v u="$1" '$2 == u {id = $3} END {if (id != "") print id}' "$JOBS"; }
units_like() { [[ -f "$JOBS" ]] || return 0; awk -F'\t' -v p="$1" 'index($2, p) == 1 {print $2}' "$JOBS" | sort -u; }
job_active() { # id still known to squeue (pending/running)?
  local out
  [[ -n "${1:-}" ]] && command -v squeue >/dev/null 2>&1 || return 1
  out=$(squeue -h -j "$1" -o %T 2>/dev/null) || return 1
  grep -Eq 'PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUE|RESIZING' <<< "$out"   # -j also lists recently ended jobs
}
queued() { # unit -> id when its recorded job is still queued/running
  # Slurm keeps a job in the queue when a job it waits for (afterok) failed. Such a job is named and, in a real submit,
  # cancelled (it is this pipeline's own, from jobs.tsv); it does not count as queued, so the stage submits it again.
  local id note=; id=$(last_job "$1")
  job_active "$id" || return 0
  if ! job_never "$id"; then printf '%s' "$id"; return 0; fi
  if is_dry; then note='submit cancels it and starts the step again'
  elif [[ "$(squeue -h -j "$id" -o %T 2>/dev/null | sort -u)" == PENDING ]] && scancel "$id" 2>/dev/null; then note='cancelled; the step starts again'
  else note="cancel it: scancel $id"; fi
  say "NOTE: job $id ($1) can never start: a job it waits for failed ($note)" >&2
}
job_state() { # id -> comma list of Slurm states (sacct, else squeue), or 'unknown'
  local id=$1 s=
  [[ -n "$id" ]] || { printf -- '-'; return; }
  if command -v sacct >/dev/null 2>&1; then
    s=$(sacct -n -X -P -j "$id" -o State 2>/dev/null | awk '{print $1}' | sort -u | paste -sd, -)
  fi
  if [[ -z "$s" ]] && command -v squeue >/dev/null 2>&1; then
    s=$(squeue -h -j "$id" -o %T 2>/dev/null | sort -u | paste -sd, -)
  fi
  if [[ "$s" == *PENDING* ]] && job_never "$id"; then s="$s, can never start: a job it waits for failed"; fi
  printf '%s' "${s:-unknown}"
}
placeholder() { if is_dry; then printf '@%s' "${1//[^A-Za-z0-9_.-]/_}"; fi; }   # dry-run stand-in for a job id

with_token() { SYNAPSE=$SYNAPSE_TOKEN "$@"; }   # exported to this one login-node command only (not an argument)

fetch_complete() { # dataset: meta/FETCHED.csv marks every file of configs/datasets/<ds>.files.csv present/fetched
  local fetched=$EXTERNAL_ROOT/$1/meta/FETCHED.csv
  [[ -f "$fetched" ]] || return 1
  awk -F, 'NR == FNR {if (FNR > 1) need[$1] = 1; next}
           FNR > 1 && ($4 == "present" || $4 == "fetched") {delete need[$1]}
           END {for (k in need) exit 1}' "$ROOT/configs/datasets/$1.files.csv" "$fetched"
}
login_downloads() { [[ "$COMPUTE_INTERNET" == 0 || "$1" == mama_mia ]]; }

# Generated controller configs (warm-up, external check) source a campaign run file and fix single values.
# Relative PATHS are made absolute against the campaign directory, so the file may live in $STATE_DIR.
GEN_DIR=
init_gen_dir() { # called in the main shell (not in a $(...) subshell), before warmup/extcheck
  [[ -z "$GEN_DIR" ]] || return 0
  if is_dry; then GEN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/pipeline-plan.XXXXXXXX"); trap 'rm -rf -- "$GEN_DIR"' EXIT
  else GEN_DIR=$STATE_DIR/configs; mkdir -p -- "$GEN_DIR"; fi
}
gen_config() { # name run_file [bash lines...] -> path
  local file=$GEN_DIR/$1.conf
  {
    printf '# Generated by pipeline.sh (%s); re-generated on every run. Source of truth: %s\n' "$(date +%F)" "$2"
    printf 'source %q\n' "$2"
    printf 'for _k in "${!PATHS[@]}"; do\n  _v=${PATHS[$_k]}\n'
    printf '  [[ -z $_v || $_v == /* || $_v =~ ^[A-Za-z]:[/\\\\] ]] || PATHS[$_k]=%q/$_v\ndone\nunset _k _v\n' "$CAMPAIGN_DIR"
    shift 2
    printf '%s\n' "$@"
  } > "$file"
  printf '%s' "$file"
}

# ------------------------------------------------------------------------------------------------ MRI-CORE inputs
EMBED_NEEDED=false SEG_NEEDED=false
campaign_needs MRICORE_EMBEDDINGS && EMBED_NEEDED=true
campaign_needs MRICORE_MASKS && SEG_NEEDED=true
mricore_checkpoint() { # the MRI-CORE ViT-B checkpoint under either published name
  local w=$MRI_FOUNDATION_REPO/pretrained_weights
  if [[ -f "$w/mri_foundation.pth" ]]; then printf '%s' "$w/mri_foundation.pth"
  elif [[ -f "$w/MRI_CORE_vitb.pth" ]]; then printf '%s' "$w/MRI_CORE_vitb.pth"; fi
}
mricore_todo() { # anything of the mricore stage left to submit?
  { [[ $EMBED_NEEDED == true && ! -f "$C_EMBEDDINGS" ]] || [[ $SEG_NEEDED == true && ! -f "$C_MASKS" ]]; }
}
clone_mri_foundation() { # dir: public repo (docs/slurm.md); works when dir already holds pretrained_weights/
  local tmp=$1.clone.$$
  git clone --depth 1 "$MRI_FOUNDATION_GIT" "$tmp" && mkdir -p -- "$1" && cp -a -- "$tmp/." "$1/" && rm -rf -- "$tmp"
}
fetch_sam() { # file: SAM ViT-B (URL from the mri_foundation README), size-checked before it is used
  mkdir -p -- "$(dirname -- "$1")"
  curl -fL --retry 3 -o "$1.part" "$SAM_URL" || return 1
  [[ "$(wc -c < "$1.part" | tr -d ' ')" == 375042383 ]] || { echo "unexpected size of $1.part (expected 375042383 bytes)" >&2; return 1; }
  mv -- "$1.part" "$1"
}
BLOCKERS=()
preflight() {
  local s; local -a off=()
  for s in "${ON_REQUEST[@]}"; do ! selected "$s" || off+=("$s"); done
  if ((${#off[@]})) && [[ ${ONCOTYPE_V2:-0} != 1 ]]; then
    BLOCKERS+=("${off[*]}: the full Oncotype campaigns were decided against (user, 2026-12-24).
    The two runs of the appendix: bash configs/oncotype_two/submit.sh. If the decision changed: ONCOTYPE_V2=1 bash pipeline.sh ...")
  fi
  selected mricore && mricore_todo || return 0
  [[ -n "$(mricore_checkpoint)" ]] && return 0
  BLOCKERS+=("MRI-CORE checkpoint missing: $MRI_FOUNDATION_REPO/pretrained_weights/mri_foundation.pth (435,830,190 bytes).
    It has no direct-download URL (Google Drive, linked in the mri_foundation README: $MRICORE_DRIVE).
    Download it on your PC, then:  ssh <helios> mkdir -p $MRI_FOUNDATION_REPO/pretrained_weights
                                   scp MRI_CORE_vitb.pth <helios>:$MRI_FOUNDATION_REPO/pretrained_weights/mri_foundation.pth
    (the pipeline clones the repo and fetches the SAM weights around it), or leave out the MRI-CORE runs:
    CAMPAIGN_RUNS='A01 B C01 D' bash pipeline.sh submit")
}

# ------------------------------------------------------------------------------------------------ stages
DEP_DUKE= E_DEP= S_DEP= DEP_WARM= CAMPAIGN_SUMMARY= P_DEP= M_DEP=
declare -A CAMPAIGN_VALIDATE=() TARGETS_VALIDATE=() EXT_COHORT=()

stage_env() {
  header "env: login-node checks (no Python)"
  say "bash $BASH_VERSION; project $ROOT; campaign $CAMPAIGN_DIR (${#CAMPAIGN_FILES[@]} run files)"
  say "EXTERNAL_ROOT=$EXTERNAL_ROOT  STATE_DIR=$STATE_DIR  COMPUTE_INTERNET=$COMPUTE_INTERNET"
  if command -v sbatch >/dev/null 2>&1; then say 'sbatch: found'
  elif is_dry; then say 'sbatch: NOT found (needed by submit)'
  else fail 'sbatch is unavailable: run pipeline.sh on the Helios login node'; fi
  command -v squeue >/dev/null 2>&1 || say 'squeue: not found (queued jobs cannot be detected: a re-run may submit them again)'
  if git -C "$ROOT" rev-parse HEAD >/dev/null 2>&1; then
    say "git $(git -C "$ROOT" rev-parse --short HEAD)"
    [[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ]] ||
      say 'WARNING: uncommitted changes: queued jobs run src/ as it is when they START; do not edit while jobs are queued'
  fi
  [[ ! -d "$ROOT/runs/campaign" || -e "$ROOT/runs/campaign/FROZEN" ]] ||
    say 'WARNING: runs/campaign has no FROZEN file: freeze v1 first (configs/campaign/README.md "Freezing v1 on Helios")'
  bash "$ROOT/run_experiment.sh" --train --dry-run --config "$CAMPAIGN_DIR/B01_models.conf" > /dev/null ||
    fail "campaign configuration check failed: bash run_experiment.sh --train --dry-run --config $CAMPAIGN_DIR/B01_models.conf"
  say 'campaign base configuration passes the controller checks'
  if compgen -G "$C_VENV/aarch64/runtime-*/.ready" > /dev/null; then say "compute environment ready: $C_VENV/aarch64/runtime-*"
  else say "compute environment: built by the first compute job (warmup) under a lock in $C_VENV (needs package-index access from the node)"; fi
}

link_input() { # source dest: create dest -> source unless dest exists
  local src=$1 dest=$2
  if [[ -e "$dest" || -L "$dest" ]]; then
    if [[ -L "$dest" && "$(readlink -f -- "$dest")" != "$(readlink -f -- "$src")" ]]; then
      say "kept existing link $dest -> $(readlink -- "$dest") (the pipeline would link $src)"
    fi
    return 0
  fi
  if is_dry; then say "would link $dest -> $src"; return 0; fi
  [[ -e "$src" ]] || fail "$src is missing (did the Duke fetch fail?)"
  mkdir -p -- "$(dirname -- "$dest")"
  ln -s -- "$src" "$dest"
  say "linked $dest -> $src"
}

stage_fetch() {
  header "fetch: non-image files (external-fetch, login node with internet)"
  local ds
  local -a sets=(duke ${EXT[@]+"${EXT[@]}"})
  # paper A's treatment-arm table reads the I-SPY2 clinical workbook (tables only, about 45 MB; no images)
  ! selected pooled_data || [[ " ${sets[*]} " == *' ispy2 '* ]] || sets+=(ispy2)
  for ds in "${sets[@]}"; do
    if fetch_complete "$ds" && [[ $FORCE == false ]]; then say "$ds: done ($EXTERNAL_ROOT/$ds/meta/FETCHED.csv)"; continue; fi
    if [[ "$ds" == mama_mia ]]; then with_token act env DATASET=mama_mia EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" fetch
    else act env DATASET="$ds" EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" fetch; fi
  done
  local key
  for key in clinical_features_file metadata_file imaging_features_file annotation_boxes_file; do
    link_input "$EXTERNAL_ROOT/duke/meta/$(basename -- "${DUKE_INPUT[$key]}")" "${DUKE_INPUT[$key]}"
  done
}

pack_ledger() { # name job kind-of-work: a CPU job that holds one GPU counts against the 400 GPU-h
  [[ $CPU_ON_GPU == 0 || -z "$2" ]] || is_dry || ledger_add pack "$1" "$2" 1 "${PACK_HOURS[$3]:-1}"
}
cpu_account() { # what -> status 1 (submit) when its CPU jobs have no CPU grant; asked before any download
  if [[ $CPU_ON_GPU == 1 ]]; then
    local why; why=$(gpu_room 10 "$1 on a GPU node")      # more than any one stage is booked with
    [[ -z "$why" ]] || { say "$why"; is_dry || return 1; }
    say "$1: no CPU grant, one GPU per job on the GPU account (CPU_ON_GPU=1)"; return 0
  fi
  [[ -z "${ACCOUNT:-}" || "$ACCOUNT" == *-gpu-* ]] || return 0
  say "BLOCKED: $1 needs a CPU grant in ACCOUNT (now '${ACCOUNT:-}'): the CPU partition does not accept the GPU account"
  is_dry || { say 'nothing downloaded or started'; return 1; }
}

stage_duke() {
  header "duke: Duke images (select -> check -> download -> convert; restores _conversion sidecars)"
  local report=$C_IMAGE_ROOT/_conversion/conversion_report.csv id advice
  if [[ -f "$report" && $FORCE == false ]]; then say "done: $report"; return 0; fi
  id=$(queued duke.convert)
  if [[ -n "$id" ]]; then say "queued: convert job $id"; DEP_DUKE=afterany:$id; return 0; fi
  cpu_account 'the Duke conversion' || return 0
  if [[ -e "$C_IMAGE_ROOT" || -L "$C_IMAGE_ROOT" ]]; then
    [[ -L "$C_IMAGE_ROOT" && "$(realpath -m -- "$C_IMAGE_ROOT")" == "$(realpath -m -- "$DUKE_NIFTI")" ]] || {
      if [[ -L "$C_IMAGE_ROOT" ]]; then advice="It is a link to $(readlink -- "$C_IMAGE_ROOT"). Remove only the link, never its target:
    rm '$C_IMAGE_ROOT'      (no -r, no trailing slash)"
      else advice="It is a real directory: move it aside (mv), do not delete it."; fi
      fail "$C_IMAGE_ROOT exists but is not a link to $DUKE_NIFTI and has no $report.
  The campaign needs converter sidecars (box_convention=tcia, docs/imaging.md section 4).
  $advice
  Then re-run pipeline.sh: it converts Duke into $DUKE_NIFTI and links it here.
  Do not add sidecars to the old images: their slice order is not verified against the DICOM headers."
    }
  elif is_dry; then say "would link $C_IMAGE_ROOT -> $DUKE_NIFTI"
  else mkdir -p -- "$DUKE_NIFTI" "$(dirname -- "$C_IMAGE_ROOT")"; ln -s -- "$DUKE_NIFTI" "$C_IMAGE_ROOT"; say "linked $C_IMAGE_ROOT -> $DUKE_NIFTI"; fi
  local from=select s
  if login_downloads duke; then
    for s in select check download; do act env DATASET=duke STAGE=$s EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" run; done
    from=convert
  fi
  local -a dry=(); is_dry && dry=(--dry-run)
  capture env DATASET=duke FROM_STAGE=$from PURGE_DICOM=1 EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" submit "${dry[@]+"${dry[@]}"}"
  id=$(slurm_id 'convert: '); id=${id:-$(placeholder duke.convert)}
  [[ -n "$id" ]] || fail 'no convert job id in the prepare_external.slurm output'
  record duke.convert "$id"; pack_ledger duke "$id" duke; DEP_DUKE=afterany:$id
}

stage_mricore() {
  header "mricore: MRI-CORE embeddings + segmentation (GPU jobs)"
  if [[ $EMBED_NEEDED == false && $SEG_NEEDED == false ]]; then say 'not used by the selected campaign runs'; return 0; fi
  local id args=() repo=$MRI_FOUNDATION_REPO ckpt
  if [[ $EMBED_NEEDED == true && -f "$C_EMBEDDINGS" ]]; then say "embeddings done: $C_EMBEDDINGS"; fi
  if [[ $SEG_NEEDED == true && -f "$C_MASKS" ]]; then say "masks done: $C_MASKS"; fi
  id=$(queued mricore.embed); [[ -z "$id" ]] || { say "queued: embeddings job $id"; E_DEP=afterok:$id; args+=("--embed-dep=$E_DEP"); }
  id=$(queued mricore.seg); [[ -z "$id" ]] || { say "queued: segmentation job $id"; S_DEP=afterok:$id; args+=("--seg-dep=$S_DEP"); }
  # anything left that is neither present nor queued?
  if ! { [[ $EMBED_NEEDED == true && ! -f "$C_EMBEDDINGS" && -z "$E_DEP" ]] ||
         [[ $SEG_NEEDED == true && ! -f "$C_MASKS" && -z "$S_DEP" ]]; }; then return 0; fi
  # External, git-ignored inputs: the public repo and SAM weights are fetched here; the MRI-CORE checkpoint is not
  # (Google Drive only; preflight stops before anything is submitted when it is missing).
  if [[ ! -f "$repo/models/sam/__init__.py" ]]; then
    say "mri_foundation checkout missing: git clone --depth 1 $MRI_FOUNDATION_GIT"; act clone_mri_foundation "$repo"
  fi
  if [[ ! -f "$repo/pretrained_weights/sam_vit_b_01ec64.pth" ]]; then
    say "SAM ViT-B weights missing (375 MB): $SAM_URL"; act fetch_sam "$repo/pretrained_weights/sam_vit_b_01ec64.pth"
  fi
  ckpt=$(mricore_checkpoint)
  if [[ -z "$ckpt" ]]; then is_dry || fail 'MRI-CORE checkpoint missing (see the preflight message)'; ckpt=$repo/pretrained_weights/mri_foundation.pth; fi
  if [[ "$ckpt" == */MRI_CORE_vitb.pth && $SEG_NEEDED == true ]]; then   # segment_mri_core.slurm expects this name
    act ln -s MRI_CORE_vitb.pth "$repo/pretrained_weights/mri_foundation.pth"
  fi
  [[ -z "$DEP_DUKE" ]] || args+=("--after=$DEP_DUKE")
  is_dry && args+=(--dry-run)
  OUT=
  if is_dry && [[ ! -f "$repo/models/sam/__init__.py" || ! -f "$repo/pretrained_weights/sam_vit_b_01ec64.pth" ||
                 ! -f "$repo/pretrained_weights/mri_foundation.pth" ]]; then
    say "would run: $(cmdline env MRICORE_REPO="$repo" CHECKPOINT="$ckpt" MRI_FOUNDATION_REPO="$repo" bash "$CAMPAIGN_DIR/submit.sh" --prereqs-only "${args[@]}" ${CAMPAIGN_FILTERS[@]+"${CAMPAIGN_FILTERS[@]}"})"
  else
    capture env MRICORE_REPO="$repo" CHECKPOINT="$ckpt" MRI_FOUNDATION_REPO="$repo" \
      bash "$CAMPAIGN_DIR/submit.sh" --prereqs-only "${args[@]}" ${CAMPAIGN_FILTERS[@]+"${CAMPAIGN_FILTERS[@]}"}
  fi
  id=$(slurm_id 'MRI-CORE embeddings: ')
  if [[ -n "$id" ]]; then record mricore.embed "$id"; E_DEP=afterok:$id
  elif is_dry && [[ $EMBED_NEEDED == true && ! -f "$C_EMBEDDINGS" && -z "$E_DEP" ]]; then E_DEP=afterok:$(placeholder mricore.embed); fi
  id=$(slurm_id 'MRI-CORE segmentation: ')
  if [[ -n "$id" ]]; then record mricore.seg "$id"; S_DEP=afterok:$id
  elif is_dry && [[ $SEG_NEEDED == true && ! -f "$C_MASKS" && -z "$S_DEP" ]]; then S_DEP=afterok:$(placeholder mricore.seg); fi
}

stage_warmup() {
  header "warmup: compute environment + image cache, once (run_experiment.sh --prepare, first B01 row)"
  local id cfg
  if compgen -G "$C_CHECKPOINTS/_prepare/*/prepare_manifest.json" > /dev/null && [[ $FORCE == false ]]; then
    say "done: $C_CHECKPOINTS/_prepare/*/prepare_manifest.json"; return 0
  fi
  id=$(queued warmup); if [[ -n "$id" ]]; then say "queued: job $id"; DEP_WARM=afterok:$id; return 0; fi
  cfg=$(gen_config warmup "$CAMPAIGN_DIR/B01_models.conf" 'MAX_JOBS=1   # first training row only: one cache warm-up')
  local -a cmd=(bash "$ROOT/run_experiment.sh" --prepare --config "$cfg")
  [[ -z "$DEP_DUKE" ]] || cmd+=(--dependency "$DEP_DUKE")
  is_dry && cmd+=(--dry-run)
  capture "${cmd[@]}"
  id=$(slurm_id); id=${id:-$(placeholder warmup)}
  [[ -n "$id" ]] || fail 'no job id from run_experiment.sh --prepare'
  record warmup "$id"; DEP_WARM=afterok:$id
}

stage_campaign() {
  header "campaign: train -> validate per run file -> summarize + paper (configs/campaign/submit.sh)"
  local id unit name t v
  if [[ -f "$C_SUMMARY/ranked_configurations.csv" && $FORCE == false ]]; then
    say "done: $C_SUMMARY/ranked_configurations.csv (status shows per-run results; --only campaign --force resubmits)"
    return 0
  fi
  id=$(queued campaign.summarize)
  if [[ -n "$id" ]]; then
    say "queued: summarize job $id (train/validate jobs of that submission reused)"
    CAMPAIGN_SUMMARY=$id
    while IFS= read -r unit; do   # only validations still queued: a dependency on a purged job id is rejected
      id=$(queued "$unit"); [[ -z "$id" ]] || CAMPAIGN_VALIDATE[${unit#campaign.validate.}]=$id
    done < <(units_like campaign.validate.)
    return 0
  fi
  local -a cmd=(bash "$CAMPAIGN_DIR/submit.sh")
  if is_dry; then   # MRI-CORE outputs neither present nor queued: submit.sh submits them itself (and checks inputs then)
    if [[ $EMBED_NEEDED == true && ! -f "$C_EMBEDDINGS" && -z "$E_DEP" ]]; then
      E_DEP=afterok:$(placeholder submit.sh.embed); say 'note: MRI-CORE embeddings missing and not queued: submit.sh would submit them'
    fi
    if [[ $SEG_NEEDED == true && ! -f "$C_MASKS" && -z "$S_DEP" ]]; then
      S_DEP=afterok:$(placeholder submit.sh.seg); say 'note: MRI-CORE masks missing and not queued: submit.sh would submit the segmentation'
    fi
  fi
  [[ -z "$DEP_WARM" ]] || cmd+=("--after=$DEP_WARM")
  [[ -z "$E_DEP" ]] || cmd+=("--embed-dep=$E_DEP")
  [[ -z "$S_DEP" ]] || cmd+=("--seg-dep=$S_DEP")
  is_dry && cmd+=(--dry-run)
  capture env MRICORE_REPO="$MRI_FOUNDATION_REPO" MRI_FOUNDATION_REPO="$MRI_FOUNDATION_REPO" \
    CHECKPOINT="$(mricore_checkpoint)" "${cmd[@]}" ${CAMPAIGN_FILTERS[@]+"${CAMPAIGN_FILTERS[@]}"}
  if is_dry; then
    for f in "${CAMPAIGN_FILES[@]}"; do name=$(basename "$f" .conf); CAMPAIGN_VALIDATE[$name]=$(placeholder "campaign.validate.$name"); done
    CAMPAIGN_SUMMARY=$(placeholder campaign.summarize); return 0
  fi
  while read -r name t v; do
    record "campaign.train.$name" "$t"; record "campaign.validate.$name" "$v"; CAMPAIGN_VALIDATE[$name]=$v
  done < <(awk '$2 == "train" && $4 == "->" && $5 == "validate" {print $1, $3, $6}' <<< "$OUT")
  id=$(slurm_id 'summarize.*: ')
  [[ -n "$id" ]] || fail 'no summarize job id in the submit.sh output'
  record campaign.summarize "$id"; CAMPAIGN_SUMMARY=$id
}

stage_targets() {
  header "targets: multi-target campaign W1, train -> validate per run file -> summarize (configs/targets/submit.sh)"
  local id
  if [[ -z "$T_SUMMARY" ]]; then say 'no configs/targets (base.conf, submit.sh): skipped'; return 0; fi
  if [[ -f "$T_SUMMARY/targets/target_summary.csv" && $FORCE == false ]]; then
    say "done: $T_SUMMARY/targets/target_summary.csv (--only targets --force resubmits)"; return 0
  fi
  id=$(queued targets.summarize)
  if [[ -n "$id" ]]; then say "queued: summarize job $id"; return 0; fi
  local -a cmd=(bash "$TARGETS_DIR/submit.sh")
  [[ -z "$DEP_WARM" ]] || cmd+=("--after=$DEP_WARM")
  is_dry && cmd+=(--dry-run)
  capture "${cmd[@]}" ${TARGETS_FILTERS[@]+"${TARGETS_FILTERS[@]}"}
  is_dry && return 0
  local name t v
  while read -r name t v; do record "targets.train.$name" "$t"; record "targets.validate.$name" "$v"
    TARGETS_VALIDATE[$name]=$v
  done < <(awk '$2 == "train" && $4 == "->" && $5 == "validate" {print $1, $3, $6}' <<< "$OUT")
  id=$(slurm_id 'summarize.*: ')
  [[ -n "$id" ]] || fail 'no summarize job id in the targets submit.sh output'
  record targets.summarize "$id"
}

stage_external() {
  header "external: external cohorts -> <EXTERNAL_ROOT>/<dataset>/cohort.csv (prepare_external.slurm)"
  [[ $MAMA_SKIPPED == false ]] || say 'mama_mia: SKIPPED: $SYNAPSE is not set (read -rs SYNAPSE && export SYNAPSE in this shell to include it; the token is not shown)'
  ((${#EXT[@]})) || { say 'no external dataset selected'; return 0; }
  local ds id from s
  for ds in "${EXT[@]}"; do
    if [[ -f "$EXTERNAL_ROOT/$ds/cohort.csv" && $FORCE == false ]]; then say "$ds: done ($EXTERNAL_ROOT/$ds/cohort.csv)"; continue; fi
    id=$(queued "ext.$ds.cohort"); if [[ -n "$id" ]]; then say "$ds: queued: cohort job $id"; EXT_COHORT[$ds]=$id; continue; fi
    cpu_account "$ds: conversion and cohort table" || continue
    from=select
    if login_downloads "$ds"; then
      for s in select check download; do
        if [[ "$ds" == mama_mia ]]; then with_token act env DATASET=$ds STAGE=$s EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" run
        else act env DATASET=$ds STAGE=$s EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" run; fi
      done
      from=convert
    fi
    local -a dry=(); is_dry && dry=(--dry-run)
    capture env DATASET="$ds" FROM_STAGE=$from EXTERNAL_ROOT="$EXTERNAL_ROOT" bash "$ROOT/prepare_external.slurm" submit "${dry[@]+"${dry[@]}"}"
    id=$(slurm_id 'cohort: '); id=${id:-$(placeholder "ext.$ds.cohort")}
    [[ -n "$id" ]] || fail "$ds: no cohort job id in the prepare_external.slurm output"
    pack_ledger "ext.$ds.convert" "$(slurm_id 'convert: ')" external; pack_ledger "ext.$ds.cohort" "$id" external
    record "ext.$ds.cohort" "$id"; EXT_COHORT[$ds]=$id
  done
}

# ------------------------------------------------------------------------------------------------ pooled data (P2)
mama_converted() { # converted, and neither the conversion nor the completeness check misses a case
  [[ -f "$MAMA_ROOT/converted/study_table.csv" ]] || return 1
  ! grep -q ',missing_images,' "$MAMA_ROOT/converted/convert_audit.csv" 2>/dev/null &&
    [[ "$(json_value "$POOLED_ROOT/completeness/images.json" source_mama_mia)" != incomplete ]]
}
duke_full_done() { # the Duke download list comes from the full-cohort selection and every listed series is converted
  local summary=$EXTERNAL_ROOT/duke/selection_summary.json list=$EXTERNAL_ROOT/duke/download_list.csv
  local report=$DUKE_NIFTI/_conversion/conversion_report.csv
  [[ -f "$summary" && -f "$list" && -f "$report" ]] && grep -q '"cohort": "all"' "$summary" || return 1
  awk -F, 'NR == FNR {if (FNR == 1) {for (i = 1; i <= NF; i++) if ($i == "series_uid") c = i; next} need[$c] = 1; next}
           FNR == 1 {for (i = 1; i <= NF; i++) {if ($i == "series_uid") u = i; if ($i == "status") s = i}; next}
           $s == "converted" || $s == "skipped_existing" {delete need[$u]}
           END {for (k in need) exit 1}' "$list" "$report"
}
duke_dicom_left() { local n; n=$({ compgen -G "$EXTERNAL_ROOT/duke/download/*" || true; } | wc -l); printf '%s' "${n// /}"; }   # finished series only
duke_wait_convert() { # job id: until that job wrote its report; stops when it ended without one
  local id=$1 run=$DUKE_NIFTI/_conversion/conversion_run.txt gone=0
  say "waiting for convert job $id (keep this shell open, or stop it and re-run submit later)"
  while [[ "$(cat "$run" 2>/dev/null)" != "$id" ]]; do
    if job_active "$id"; then gone=0; else gone=$((gone + 1)); fi   # squeue can fail once: three misses in a row count
    ((gone < 3)) || fail "convert job $id ended before it finished (log: $C_SCRATCH/slurm/prepare_external-*$id*).
  The DICOM it did not convert is kept. Fix the cause and re-run pipeline.sh submit: converted series are skipped."
    sleep "$PIPELINE_POLL"
  done
}
duke_check_left() { # batch size: DICOM still there after a conversion = series that failed; many mean a common cause
  local left; left=$(duke_dicom_left)
  ((left == 0)) || say "WARNING: $left series not converted or not verified; their DICOM is kept (see conversion_report.csv)"
  ((left * 20 <= $1)) || fail "more than 5% of a Duke batch failed: see $DUKE_NIFTI/_conversion/conversion_report.csv"
}
duke_download() { # batch, batch size, environment command...: single series that cannot be downloaded do not stop the others
  local k=$1 size=$2 stamp failed; shift 2
  local -a cmd=("$@" STAGE=download BATCH="$k/$DUKE_BATCHES" bash "$ROOT/prepare_external.slurm" run)
  local report=$EXTERNAL_ROOT/duke/download_manifests/download_shard$(printf '%04d' "$k").csv
  if is_dry; then act "${cmd[@]}"; return 0; fi
  say "run: $(cmdline "${cmd[@]}")"
  mkdir -p -- "$STATE_DIR"; stamp=$STATE_DIR/duke_download.stamp; : > "$stamp"
  "${cmd[@]}" && return 0
  # a new report with failed rows = every other series arrived; anything else (storage, network, crash) stops here
  [[ "$report" -nt "$stamp" ]] || fail "step failed: $(cmdline "${cmd[@]}") -- fix it and re-run pipeline.sh (finished steps are skipped)"
  failed=$(awk -F, 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "status") c = i; next} $c ~ /^failed/ {n++} END {print n + 0}' "$report")
  ((failed > 0 && failed * 20 <= size)) || fail "$failed series of this Duke batch could not be downloaded ($report); re-run pipeline.sh"
  say "WARNING: $failed series could not be downloaded ($report); they go to the list you approve, or re-run to try again"
}
duke_full_batches() { # download part k here -> convert job -> its DICOM is deleted -> part k+1; the last job is not waited for
  local k id unit size step=(env DATASET=duke SELECTION="$DUKE_FULL_SELECTION" EXTERNAL_ROOT="$EXTERNAL_ROOT") after=$DEP_DUKE
  local -a dry=(); is_dry && dry=(--dry-run)
  id=$(queued pooled.duke.batch)
  if [[ -n "$id" ]]; then is_dry && say "queued: batch convert job $id" || duke_wait_convert "$id"; fi
  [[ "$COMPUTE_INTERNET" == 0 ]] || say 'duke: the full cohort is always downloaded on this login node, in batches'
  act "${step[@]}" STAGE=select bash "$ROOT/prepare_external.slurm" run
  act "${step[@]}" STAGE=check bash "$ROOT/prepare_external.slurm" run
  size=$(awk 'END {print int((NR - 1) / '"$DUKE_BATCHES"') + 1}' "$EXTERNAL_ROOT/duke/download_list.csv" 2>/dev/null || echo 1)
  for ((k = 0; k < DUKE_BATCHES; k++)); do
    say "duke: full cohort, batch $((k + 1)) of $DUKE_BATCHES"
    duke_download "$k" "$size" "${step[@]}"
    if ! is_dry && (($(duke_dicom_left) == 0)); then say 'nothing to convert in this batch'; continue; fi
    capture "${step[@]}" FROM_STAGE=convert PURGE_DICOM=1 AFTER="$after" bash "$ROOT/prepare_external.slurm" submit "${dry[@]+"${dry[@]}"}"
    unit=pooled.duke.batch; ((k < DUKE_BATCHES - 1)) || unit=pooled.duke.convert
    id=$(slurm_id 'convert: '); id=${id:-$(placeholder "$unit")}
    [[ -n "$id" ]] || fail 'no Duke full-cohort convert job id in the prepare_external.slurm output'
    record "$unit" "$id"; pack_ledger "${unit#pooled.}" "$id" duke
    if ((k == DUKE_BATCHES - 1)); then DUKE_LAST=$id
    elif ! is_dry; then duke_wait_convert "$id"; after=; duke_check_left "$size"; fi
  done
}
JOB_ID= DUKE_LAST=
pooled_job() { # unit dependency KEY=VALUE... -> queue prepare_mama_mia.slurm (CPU job); id in JOB_ID
  local unit=$1 dep=$2; shift 2
  local log=$C_SCRATCH/slurm
  [[ $CPU_ON_GPU == 0 || $unit != pooled.mama.convert ]] || set -- "$@" WORKERS=40
  local -a args=(--parsable --chdir="$ROOT" --job-name="pooled_${unit##*.}" --output="$log/prepare_mama_mia-%x-%j.out"
                 --error="$log/prepare_mama_mia-%x-%j.err" --export="ALL,$(IFS=,; printf '%s' "$*")")
  if [[ $CPU_ON_GPU == 1 ]]; then
    args+=(--account="${GPU_ACCOUNT:-plgvirtudrel2026-gpu-gh200}" --partition="${GPU_PARTITION:-plgrid-gpu-gh200}" --gres=gpu:1)
    if [[ $unit == pooled.mama.convert ]]; then args+=(--cpus-per-task=72 --mem=119G --time=06:00:00); fi
  else
    [[ -z "${ACCOUNT:-}" ]] || args+=(--account="$ACCOUNT")
    [[ -z "${PARTITION:-}" ]] || args+=(--partition="$PARTITION")
  fi
  [[ -z "$dep" ]] || args+=(--dependency="$dep")
  if is_dry; then say "would submit: $(cmdline sbatch "${args[@]}" "$ROOT/prepare_mama_mia.slurm")"; JOB_ID=$(placeholder "$unit"); return 0; fi
  mkdir -p -- "$log"
  JOB_ID=$(env -u SYNAPSE sbatch "${args[@]}" "$ROOT/prepare_mama_mia.slurm") ||
    fail "submission failed: $unit -- re-run pipeline.sh to resume"
  JOB_ID=${JOB_ID%%;*}
  say "submitted $unit: Slurm ID $JOB_ID"
  record "$unit" "$JOB_ID"
  if [[ $unit == pooled.phases ]]; then pack_ledger phases "$JOB_ID" phases; else pack_ledger mama.convert "$JOB_ID" mama; fi
}

cohort_note() { local why; why=$(pooled_incomplete "$1"); [[ -z "$why" ]] || say "$why"; }
cohort_closed() { # images|masks -> status 1 and the reason while patients are unaccounted for (before every GPU stage)
  local why job=$P_DEP; [[ $1 == images ]] || job=$M_DEP
  if [[ -n "$job" ]]; then why="WAITING: the job that checks the $1 of all patients has not finished (${job#*:}); re-run submit afterwards"
  else why=$(pooled_incomplete "$1"); fi
  [[ -z "$why" ]] || { say "$why; nothing started"; return 1; }
}
do_approve() { # PART [CODE]: the code is the start of the list's checksum, so only the list that was shown can be approved
  local dir list sum why; dir=$(completeness_dir "$part"); list=$dir/${part}_review.csv
  why=$(pooled_incomplete "$part")
  if [[ -z "$why" ]]; then printf 'Nothing to approve: %s is complete or already approved.\n' "$part"; return 0; fi
  [[ "$why" == *'not approved'* ]] || fail "$why"
  sum=$(pooled_sha "$list")
  if [[ "$code" != "${sum:0:12}" ]]; then
    printf 'Patients left out or with fewer phases (%s):\n' "$list"
    awk -F, 'NR > 1 {r = $5; gsub(/"/, "", r); sub(/[:(].*/, "", r); sub(/ +$/, "", r); n[$1 ", " $4 ", " r]++} END {for (k in n) printf "  %4d  %s\n", n[k], k}' "$list" | sort -k2
    [[ -z "$code" ]] || fail "code '$code' does not belong to this list; nothing approved"
    printf 'Read the list. To leave these patients out of the study: bash pipeline.sh approve %s %s\n' "$part" "${sum:0:12}"
    return 0
  fi
  printf '%s\n' "$sum" > "$dir/$part.approved"
  printf 'Approved: %s (%s)\n' "$part" "$list"
}
stage_pooled_data() {
  header "pooled_data: pooled cohort images (MAMA-MIA ISPY1/ISPY2/NACT, Duke full cohort, TCGA) -> phase records"
  local records=$POOLED_ROOT/phase_records.csv id from s
  local -a deps=()
  if [[ -f "$records" && $FORCE == false ]]; then
    if [[ "$POOLED_DUKE_FULL" != 0 && "$(json_value "$POOLED_ROOT/completeness/images.json" status)" == incomplete ]]; then
      say "$records exists, but selected patients were never processed: the missing ones are prepared now"
    elif [[ -f "$MAMA_ROOT/converted/cohort.csv" ]] || ! mama_converted; then
      say "done: $records"; cohort_note images; return 0
    else say "$MAMA_ROOT/converted/cohort.csv is missing (records of an older version): the records job runs again"; fi
  fi
  id=$(queued pooled.phases); if [[ -n "$id" ]]; then say "queued: phase-records job $id"; P_DEP=afterok:$id; return 0; fi
  cpu_account 'the conversion of the images and the phase records' || return 0
  if [[ "$(json_value "$POOLED_ROOT/completeness/images.json" source_tcga_breast)" == incomplete ]]; then
    say "NOTE: the last check missed TCGA studies ($POOLED_ROOT/completeness/images_missing.csv): first run --only external --datasets duke,tcga_breast --force"
  fi
  # Prerequisites first, so that nothing starts when the stage cannot finish.
  if [[ -f "$EXTERNAL_ROOT/tcga_breast/cohort.csv" ]]; then say "tcga_breast: cohort.csv present"
  elif [[ -n "${EXT_COHORT[tcga_breast]:-}" ]]; then
    say "tcga_breast: after cohort job ${EXT_COHORT[tcga_breast]}"; deps+=("afterany:${EXT_COHORT[tcga_breast]}")
  else
    say 'WAITING: no tcga_breast cohort.csv and no cohort job (stage external with --datasets ...,tcga_breast first); nothing started'
    return 0
  fi
  local mama_todo=true
  if mama_converted && [[ $FORCE == false ]]; then mama_todo=false; say "mama_mia: done ($MAMA_ROOT/converted/study_table.csv)"
  else
    id=$(queued pooled.mama.convert)
    if [[ -n "$id" ]]; then mama_todo=false; say "mama_mia: queued: convert job $id"; deps+=("afterany:$id")
    elif [[ -z "$SYNAPSE_TOKEN" ]]; then
      say 'SKIPPED: MAMA-MIA images need $SYNAPSE (read -rs SYNAPSE && export SYNAPSE in this shell); nothing started'
      return 0
    fi
  fi
  if [[ $mama_todo == true ]]; then   # images of ISPY1/ISPY2/NACT only (never DUKE); token on the login node only
    with_token act env STAGE=fetch OUT_ROOT="$MAMA_ROOT" COLLECTIONS='DUKE ISPY1 ISPY2 NACT' \
      IMAGE_COLLECTIONS='ISPY1 ISPY2 NACT' bash "$ROOT/prepare_mama_mia.slurm"
    pooled_job pooled.mama.convert '' STAGE=convert "OUT_ROOT=$MAMA_ROOT" 'IMAGE_COLLECTIONS=ISPY1 ISPY2 NACT'
    deps+=("afterany:$JOB_ID")
  fi
  if [[ $POOLED_DUKE_FULL == 0 ]]; then
    say 'duke: full cohort off (POOLED_DUKE_FULL=0): the records use the Duke series already converted'
    [[ -z "$DEP_DUKE" ]] || deps+=("$DEP_DUKE")
  elif duke_full_done && [[ $FORCE == false ]]; then say "duke: full cohort converted ($DUKE_NIFTI)"
  elif id=$(queued pooled.duke.convert); [[ -n "$id" ]]; then say "duke: queued: full-cohort convert job $id"; deps+=("afterany:$id")
  else   # same tree as the Oncotype Duke stage: the selection is a superset, conversion skips what exists
    duke_full_batches
    [[ -z "$DUKE_LAST" ]] || deps+=("afterany:$DUKE_LAST")
  fi
  # afterany: the records job itself refuses (exit 3) when a selected study was never processed
  local allow=0; [[ $POOLED_DUKE_FULL != 0 ]] || allow=1
  pooled_job pooled.phases "$(join_dep "${deps[@]+"${deps[@]}"}")" STAGE=phases "OUT_ROOT=$MAMA_ROOT" \
    "POOLED_ROOT=$POOLED_ROOT" "TCGA_ROOT=$EXTERNAL_ROOT/tcga_breast" "METADATA=$EXTERNAL_ROOT/duke/meta/$DUKE_DIGEST_NAME" \
    "IMAGE_ROOT=$DUKE_NIFTI" "ALLOW_INCOMPLETE=$allow" 'PHASE_SOURCES=mama_mia tcga_breast duke'
  P_DEP=afterok:$JOB_ID
}

# ------------------------------------------------------------------------------------------------ pooled segmentation (P3)
seg_fold_state() { # fold -> done | open | short (a smoke run: fewer steps than the plan needs, never used as a fold)
  local dir=$POOLED_SEG_ROOT/train/$1 steps
  [[ -f "$dir/COMPLETE" ]] || { printf open; return; }
  steps=$(sed -n 's/^ *"steps": *\([0-9][0-9]*\),*\r*$/\1/p' "$dir/train_manifest.json" 2>/dev/null | head -n 1)
  if [[ -n "$steps" ]] && ((steps >= SEG_MIN_STEPS)); then printf 'done'; else printf short; fi
}
seg_folds_done() { local f; for f in "${SEG_FOLDS[@]}"; do [[ "$(seg_fold_state "$f")" == done ]] || return 1; done; }
prep_ledger() { is_dry || ledger_add prep "$1" "$2" 1 "$3"; }   # GPU preparation jobs count against the 400 GPU-h
prep_allowed() { # GPU-h what -> stops before a GPU job that would pass the limit
  local why; why=$(prep_budget_open "$1")
  [[ -z "$why" ]] || fail "$2: $why (configs/pooled/budget.sh)"
}
seg_gate() { local f=$POOLED_SEG_ROOT/evaluation/gate_g_s.json; [[ -f "$f" ]] && sed -n 's/^  "status": "\(.*\)",*$/\1/p' "$f" | head -n 1; }
seg_job() { # stage unit dependency -> submit segment_mri_core.slurm STAGE=<stage>; ids recorded; JOB_ID = last id
  local stage=$1 unit=$2 dep=$3 id
  local -a cmd=(env "STAGE=$stage" "POOLED_ROOT=$POOLED_ROOT" "MAMA_ROOT=$MAMA_ROOT" "SEG_ROOT=$POOLED_SEG_ROOT"
                "BOXES=${DUKE_INPUT[annotation_boxes_file]}" "MRI_FOUNDATION_REPO=$MRI_FOUNDATION_REPO"
                "NNUNET_MANIFESTS=${NNUNET_MANIFESTS:-}" "NNUNET_DUKE_MASKS=${NNUNET_DUKE_MASKS:-}"
                "TCGA_MASK_MANIFEST=${TCGA_MASK_MANIFEST:-}" bash "$ROOT/segment_mri_core.slurm")
  [[ -z "$dep" ]] || cmd+=(--dependency "$dep")
  is_dry && cmd+=(--dry-run)
  prep_allowed "${PREP_HOURS[$stage]}" "segmentation $stage"
  capture "${cmd[@]}"
  if [[ $stage == train ]]; then
    id=$(slurm_id 'pooled-seg items: '); [[ -z "$id" ]] || { record pooled.seg.items "$id"; prep_ledger seg.items "$id" "${PREP_HOURS[items]}"; }
  fi
  id=$(slurm_id "pooled-seg $stage: ")
  if [[ -n "$id" ]]; then record "$unit" "$id"; prep_ledger "seg.$stage" "$id" "${PREP_HOURS[$stage]}"; JOB_ID=$id
  elif is_dry; then JOB_ID=$(placeholder "$unit")
  else fail "no Slurm ID for $unit in the segment_mri_core.slurm output"; fi
}
stage_pooled_seg() {
  header "pooled_seg: lesion segmentation S0-S3 (MRI-CORE fine-tuning, LOCO Dice + gate G-S, Duke predictions) -> unified masks"
  local unified=$POOLED_SEG_ROOT/unified/mask_manifest.csv id t_dep= e_dep= repo=$MRI_FOUNDATION_REPO
  if [[ -f "$POOLED_SEG_ROOT/unified/COMPLETE" && $FORCE == false ]]; then
    say "done: $unified (gate G-S: $(seg_gate || true))"; cohort_note masks; return 0
  fi
  id=$(queued pooled.seg.predict); if [[ -n "$id" ]]; then say "queued: prediction job $id"; M_DEP=afterany:$id; return 0; fi
  if [[ ! -f "$POOLED_ROOT/phase_records.csv" && -z "$P_DEP" ]]; then
    say 'WAITING: no phase records and no phase-records job (stage pooled_data first); nothing started'; return 0
  fi
  cohort_closed images || return 0
  say "phase records present: $POOLED_ROOT/phase_records.csv"
  if [[ ! ( -f "$MAMA_ROOT/converted/mask_manifest.csv" && -d "$MAMA_ROOT/raw/segmentations/expert" ) ]]; then
    say "WAITING: MAMA-MIA expert masks not prepared ($MAMA_ROOT/converted/mask_manifest.csv, raw/segmentations/expert; stage pooled_data with \$SYNAPSE); nothing started"
    return 0
  fi
  if [[ -z "$(mricore_checkpoint)" ]]; then
    say "BLOCKED: MRI-CORE checkpoint missing ($repo/pretrained_weights/mri_foundation.pth; see the mricore stage); nothing started"
    return 0
  fi
  if [[ ! -f "$repo/models/sam/__init__.py" ]]; then act clone_mri_foundation "$repo"; fi
  if [[ ! -f "$repo/pretrained_weights/sam_vit_b_01ec64.pth" ]]; then act fetch_sam "$repo/pretrained_weights/sam_vit_b_01ec64.pth"; fi
  if [[ ! -f "$repo/pretrained_weights/mri_foundation.pth" ]]; then act ln -s MRI_CORE_vitb.pth "$repo/pretrained_weights/mri_foundation.pth"; fi
  local fold
  for fold in "${SEG_FOLDS[@]}"; do   # pooled-seg-train repeats a fold whose settings (steps) differ from the job's
    [[ "$(seg_fold_state "$fold")" != short ]] || say "train: $fold is a short run (fewer than $SEG_MIN_STEPS steps, or no step count in train_manifest.json): not a real fold, trained again"
  done
  if seg_folds_done && [[ $FORCE == false ]]; then say "train: ${#SEG_FOLDS[@]} folds complete"
  elif id=$(queued pooled.seg.train); [[ -n "$id" ]]; then say "train: queued: fold array job $id"; t_dep=afterok:$id
  else seg_job train pooled.seg.train ''; t_dep=afterok:$JOB_ID; fi
  if [[ -f "$POOLED_SEG_ROOT/evaluation/COMPLETE" && -z "$t_dep" && $FORCE == false ]]; then say "eval: done (gate G-S: $(seg_gate || true))"
  elif id=$(queued pooled.seg.eval); [[ -n "$id" ]]; then say "eval: queued: job $id"; e_dep=afterany:$id
  else seg_job eval pooled.seg.eval "$t_dep"; e_dep=afterany:$JOB_ID; fi
  seg_job predict pooled.seg.predict "$(join_dep "$t_dep" "$e_dep")"
  M_DEP=afterany:$JOB_ID   # exit 1 = some studies failed, the unified manifest is written all the same
}

# ------------------------------------------------------------------------------------------------ pooled features (P5)
feat_job() { # stage dependency -> submit pooled_features.slurm STAGE=<stage>; ids recorded
  local stage=$1 dep=$2 id s
  local -a cmd=(env "STAGE=$stage" PHASE_RULE=time "POOLED_ROOT=$POOLED_ROOT" "FEATURES_ROOT=$POOLED_FEATURES_ROOT"
                "PHASE_RECORDS=$POOLED_ROOT/phase_records.csv" "MASKS=$POOLED_SEG_ROOT/unified/mask_manifest.csv"
                "MRICORE_REPO=$MRI_FOUNDATION_REPO" "CHECKPOINT=$(mricore_checkpoint)" "LOG_DIR=$C_SCRATCH/slurm"
                bash "$ROOT/pooled_features.slurm" submit)
  [[ -z "$dep" ]] || cmd+=(--dependency "$dep")
  is_dry && cmd+=(--dry-run)
  [[ $stage != mricore ]] || prep_allowed "${PREP_HOURS[mricore]:-0}" 'MRI-CORE embeddings'
  capture "${cmd[@]}"
  is_dry && return 0
  for s in mricore radiomics merge; do
    id=$(slurm_id "pooled-features $s: "); [[ -z "$id" ]] || record "pooled.feat.$s" "$id"
    [[ -z "$id" || $s != mricore ]] || prep_ledger feat.mricore "$id" "${PREP_HOURS[mricore]:-0}"   # the others use no GPU
    [[ $s != merge ]] || pack_ledger feat.radiomics "$id" radiomics    # unless CPU_ON_GPU=1
  done
  [[ -n "$(slurm_id)" ]] || fail "no Slurm ID for pooled features ($stage) in the pooled_features.slurm output"
}
stage_pooled_features() {
  header "pooled_features: MRI-CORE mask-ROI embeddings (GPU) + PyRadiomics (CPU array) of all collections"
  local masks=$POOLED_SEG_ROOT/unified/mask_manifest.csv id f todo_m=true todo_r=true merge_dep=
  for f in "$F_MRICORE" "$F_RADIOMICS"; do
    [[ -f "$f" && $FORCE == false ]] || continue
    say "done: $f"
    [[ ! "$masks" -nt "$f" ]] || say 'NOTE: the unified masks are newer than this table: --only pooled_features --force recomputes the changed studies'
    if [[ "$f" == "$F_MRICORE" ]]; then todo_m=false; else todo_r=false; fi
  done
  if [[ $todo_m == true ]]; then
    id=$(queued pooled.feat.mricore); [[ -z "$id" ]] || { say "mricore: queued: job $id"; todo_m=false; }
  fi
  if [[ $todo_r == true ]]; then
    id=$(queued pooled.feat.merge)
    if [[ -n "$id" ]]; then say "radiomics: queued: assembly job $id"; todo_r=false
    else   # the array still runs but its assembly job is gone: only the assembly is missing
      id=$(queued pooled.feat.radiomics); [[ -z "$id" ]] || { say "radiomics: queued: array job $id"; merge_dep=afterany:$id; }
    fi
  fi
  [[ $todo_m == true || $todo_r == true ]] || return 0
  if [[ -z "$M_DEP" && ! -f "$masks" ]]; then
    say 'WAITING: no unified mask manifest and no segmentation job (stage pooled_seg first); nothing started'; return 0
  fi
  if [[ ! -f "$POOLED_ROOT/phase_records.csv" && -z "$P_DEP" && -z "$M_DEP" ]]; then
    say 'WAITING: no phase records and no phase-records job (stage pooled_data first); nothing started'; return 0
  fi
  cohort_closed images && cohort_closed masks || return 0
  if [[ $todo_m == true ]]; then
    if [[ -z "$(mricore_checkpoint)" ]]; then
      say "mricore: BLOCKED: MRI-CORE checkpoint missing ($MRI_FOUNDATION_REPO/pretrained_weights/mri_foundation.pth; see the mricore stage)"
    elif [[ ! -f "$MRI_FOUNDATION_REPO/models/sam/build_sam.py" ]] && is_dry; then
      act clone_mri_foundation "$MRI_FOUNDATION_REPO"; say 'would submit: pooled_features.slurm STAGE=mricore (after the clone)'
    else
      [[ -f "$MRI_FOUNDATION_REPO/models/sam/build_sam.py" ]] || act clone_mri_foundation "$MRI_FOUNDATION_REPO"
      feat_job mricore ''
    fi
  fi
  if [[ $todo_r == true ]] && cpu_account 'radiomics'; then
    if [[ -n "$merge_dep" ]]; then feat_job merge "$merge_dep"; else feat_job radiomics ''; fi
  fi
}

stage_pooled() {
  header "pooled: pCR and receptor study, train -> validate per run file, tiers $POOLED_TIERS (configs/pooled/submit.sh)"
  local name t v failed=false
  if [[ ! -f "$POOLED_DIR/submit.sh" ]]; then say 'no configs/pooled: skipped'; return 0; fi
  if [[ -n "$P_DEP$M_DEP" ]]; then
    say "WAITING: phase records or lesion masks are still being made (job $(join_dep "$P_DEP" "$M_DEP")); re-run submit afterwards; nothing started"
    return 0
  fi
  # submit.sh keeps its own ledger (runs/pooled/ledger.tsv): it never submits a queued run twice, and it sees a
  # validation that waits for a failed training
  local -a cmd=(env "MRI_FOUNDATION_REPO=$MRI_FOUNDATION_REPO" "EXTERNAL_ROOT=$EXTERNAL_ROOT" "MAMA_ROOT=$MAMA_ROOT"
    "POOLED_ROOT=$POOLED_ROOT" "POOLED_SEG_ROOT=$POOLED_SEG_ROOT" "POOLED_FEATURES_ROOT=$POOLED_FEATURES_ROOT"
    bash "$POOLED_DIR/submit.sh")
  ((${#POOLED_FILTERS[@]})) || cmd+=("--tier=$POOLED_TIERS")
  [[ $FORCE == false ]] || cmd+=(--force)
  is_dry && cmd+=(--dry-run)
  cmd+=(${POOLED_FILTERS[@]+"${POOLED_FILTERS[@]}"})
  say "$(is_dry && echo 'dry run' || echo 'submit'): $(cmdline "${cmd[@]}")"
  OUT=$("${cmd[@]}" 2>&1) || failed=true
  printf '%s\n' "$OUT" | cut -c1-330 | sed 's/^/    | /'
  is_dry || while read -r name t v; do   # also after a failure: what was submitted must be known to the next run
    record "pooled.train.$name" "$t"; record "pooled.validate.$name" "$v"
  done < <(awk '$2 == "train" && $4 == "->" && $5 == "validate" {print $1, $3, $6}' <<< "$OUT")
  [[ $failed == false ]] || fail 'configs/pooled/submit.sh failed (see above); re-run pipeline.sh to resume'
}
pooled_status() { # rows of do_status; values from configs/pooled in a subshell
  [[ -f "$POOLED_DIR/submit.sh" ]] || return 0
  local -a PV; local k
  mapfile -t PV < <(set +u; source "$POOLED_DIR/base.conf" >/dev/null
    for k in g_init r2_init g_hr g_r3; do printf '%s\n' "$(pooled_decision $k)"; done
    pooled_plan_open | head -n 1 | grep . || echo fixed
    printf '%s\n' "$POOLED_DIR/${PATHS[validation_root]}")
  show pooled gates "G-init ${PV[0]:-open}${PV[1]:+ (${PV[1]})}, G-HR ${PV[2]:-open}, G-R3 ${PV[3]:-open}" ''
  show pooled plan "${PV[4]}" ''
  show pooled evaluations "$(count "$ROOT"/runs/pooled/gates/validation/tr-*/ev-*/COMPLETE) gate, $(count "${PV[5]}"/tr-*/ev-*/COMPLETE) study" ''
  while IFS= read -r k; do show pooled run "$k" ''; done < <(
    env "MRI_FOUNDATION_REPO=$MRI_FOUNDATION_REPO" "EXTERNAL_ROOT=$EXTERNAL_ROOT" "MAMA_ROOT=$MAMA_ROOT" "POOLED_ROOT=$POOLED_ROOT" \
      "POOLED_SEG_ROOT=$POOLED_SEG_ROOT" "POOLED_FEATURES_ROOT=$POOLED_FEATURES_ROOT" bash "$POOLED_DIR/submit.sh" --status 2>&1 |
      grep -Ev '^[^ ]+ +(WAITING|DEFERRED|not submitted|would run)' || true)
}

run_file() { # prefix -> the one run file it names (Oncotype campaign A-D, or the target campaign T)
  local -a hits=()
  for f in "$CAMPAIGN_DIR"/[A-D][0-9][0-9]_*.conf "$TARGETS_DIR"/T[0-9][0-9]_*.conf; do
    [[ -f "$f" && "$(basename "$f" .conf)" == "$1"* ]] && hits+=("$f")
  done
  ((${#hits[@]} == 1)) || fail "--runs: '$1' must name exactly one run file in $CAMPAIGN_DIR or $TARGETS_DIR (matches: ${#hits[@]})"
  printf '%s' "${hits[0]}"
}
ext_done() { # validation_root run_name dataset key=value... -> a COMPLETE external evaluation of that run exists
  local root=$1 name=$2 ds=$3 dir kv ok; shift 3
  for dir in "$root"/*/ext-"$ds"-*/; do
    [[ -f "$dir/COMPLETE" && -f "$dir/validation_config.json" ]] || continue
    grep -q "\"experiment_id\": \"$name\"" "$dir/validation_config.json" || continue
    ok=true
    for kv in "$@"; do grep -Eq "\"${kv%%=*}\": \"?${kv#*=}\"?,?\$" "$dir/validation_config.json" || ok=false; done
    [[ $ok == false ]] || return 0
  done
  return 1
}

stage_extcheck() {
  header "extcheck: Duke trainings applied to the external cohorts (validate --external_cohort_file), then summarize"
  local -a specs=() kvs=() cohorts=() todo=() lines=() ids=() deps=()
  local spec name file ds id unit kv cfg cohort_ids vroot vdep new_checks=false target_checks=false
  local -a target_ids=()
  IFS=, read -r -a specs <<< "$runs"
  for spec in "${specs[@]}"; do
    IFS=: read -r -a kvs <<< "$spec"; name=${kvs[0]}; kvs=("${kvs[@]:1}")
    file=$(run_file "$name"); name=$(basename "$file" .conf)
    if [[ "$file" == "$TARGETS_DIR"/* ]]; then vroot=$T_VALIDATION vdep=${TARGETS_VALIDATE[$name]:-}
    else vroot=$C_VALIDATION vdep=${CAMPAIGN_VALIDATE[$name]:-}; fi
    unit=extcheck.$(printf '%s' "$spec" | tr -c 'A-Za-z0-9_.=-' '_')
    id=$(queued "$unit"); if [[ -n "$id" ]]; then say "$spec: queued: job $id"; ids+=("$id"); continue; fi
    todo=() cohort_ids=
    for ds in "${EXT[@]+"${EXT[@]}"}"; do
      if ext_done "$vroot" "$name" "$ds" ${kvs[@]+"${kvs[@]}"} && [[ $FORCE == false ]]; then say "$spec on $ds: done"; continue; fi
      if [[ -f "$EXTERNAL_ROOT/$ds/cohort.csv" || -n "${EXT_COHORT[$ds]:-}" ]]; then todo+=("$ds")
        [[ -z "${EXT_COHORT[$ds]:-}" ]] || cohort_ids+=:${EXT_COHORT[$ds]}
      else say "$spec on $ds: no cohort.csv and no cohort job (run the external stage first)"; fi
    done
    ((${#todo[@]})) || continue
    cohorts=(); for ds in "${todo[@]}"; do cohorts+=("$EXTERNAL_ROOT/$ds/cohort.csv"); done
    lines=("unset 'VALIDATE_GRID[fusion_alpha]'; VALIDATE[fusion_alpha]=$EXTCHECK_ALPHA   # image branch only")
    for kv in ${kvs[@]+"${kvs[@]}"}; do
      lines+=("if [[ -n \${TRAIN[${kv%%=*}]+x} || -n \${TRAIN_GRID[${kv%%=*}]+x} ]]; then unset 'TRAIN_GRID[${kv%%=*}]'; TRAIN[${kv%%=*}]=$(printf '%q' "${kv#*=}")
else unset 'VALIDATE_GRID[${kv%%=*}]'; VALIDATE[${kv%%=*}]=$(printf '%q' "${kv#*=}"); fi")
    done
    if ((${#cohorts[@]} == 1)); then lines+=("VALIDATE[external_cohort_file]=$(printf '%q' "${cohorts[0]}")")
    else lines+=("VALIDATE_GRID[external_cohort_file]=$(IFS='|'; printf '%q' "${cohorts[*]}")"); fi
    cfg=$(gen_config "${unit//./-}" "$file" "${lines[@]}")
    deps=()
    [[ -z "$vdep" ]] || deps+=("afterany:$vdep")
    [[ -z "$cohort_ids" ]] || deps+=("afterany${cohort_ids}")
    local -a cmd=(bash "$ROOT/run_experiment.sh" --validate --config "$cfg")
    ((${#deps[@]} == 0)) || cmd+=(--dependency "$(join_dep "${deps[@]}")")
    is_dry && cmd+=(--dry-run)
    say "$spec on ${todo[*]}"
    capture "${cmd[@]}"
    id=$(slurm_id); id=${id:-$(placeholder "$unit")}
    [[ -n "$id" ]] || fail "$spec: no job id from run_experiment.sh --validate"
    record "$unit" "$id"; new_checks=true
    if [[ "$file" == "$TARGETS_DIR"/* ]]; then target_ids+=("$id"); target_checks=true; else ids+=("$id"); fi
  done
  if [[ $target_checks == true ]]; then   # per-target tables (target_summary.csv, Table S6) with the external rows
    local tfirst; tfirst=$(ls "$TARGETS_DIR"/T[0-9][0-9]_*.conf | head -n 1)
    local -a tcmd=(bash "$ROOT/run_experiment.sh" --summarize --config "$tfirst"
                   --dependency "afterany:$(IFS=:; printf '%s' "${target_ids[*]}")")
    is_dry && tcmd+=(--dry-run)
    capture "${tcmd[@]}"
    id=$(slurm_id); [[ -n "$id" ]] && record targets.final.summarize "$id"
  fi
  ((${#ids[@]})) || { say 'nothing to check'; return 0; }
  # Final summary: the campaign summary + external_evaluations.csv and the paper's external table.
  id=$(queued final.summarize)
  if [[ -n "$id" && $new_checks == false ]]; then say "final summarize queued: job $id"; return 0; fi
  local -a cmd=(bash "$ROOT/run_experiment.sh" --summarize --config "$CAMPAIGN_DIR/B01_models.conf"
                --dependency "afterany:$(IFS=:; printf '%s' "${ids[*]}")${CAMPAIGN_SUMMARY:+:$CAMPAIGN_SUMMARY}")
  is_dry && cmd+=(--dry-run)
  capture "${cmd[@]}"
  id=$(slurm_id); [[ -n "$id" ]] && record final.summarize "$id"
  return 0
}

adopt_queued() { # dependencies of stages that are not selected this time: jobs still queued from earlier runs
  local id unit ds
  selected duke || { id=$(queued duke.convert); [[ -z "$id" ]] || DEP_DUKE=afterany:$id; }
  selected mricore || {
    id=$(queued mricore.embed); [[ -z "$id" ]] || E_DEP=afterok:$id
    id=$(queued mricore.seg); [[ -z "$id" ]] || S_DEP=afterok:$id
  }
  selected warmup || { id=$(queued warmup); [[ -z "$id" ]] || DEP_WARM=afterok:$id; }
  selected campaign || {
    CAMPAIGN_SUMMARY=$(queued campaign.summarize)
    while IFS= read -r unit; do
      id=$(queued "$unit"); [[ -z "$id" ]] || CAMPAIGN_VALIDATE[${unit#campaign.validate.}]=$id
    done < <(units_like campaign.validate.)
  }
  selected targets || while IFS= read -r unit; do
    id=$(queued "$unit"); [[ -z "$id" ]] || TARGETS_VALIDATE[${unit#targets.validate.}]=$id
  done < <(units_like targets.validate.)
  selected external || for ds in "${EXT[@]+"${EXT[@]}"}"; do id=$(queued "ext.$ds.cohort"); [[ -z "$id" ]] || EXT_COHORT[$ds]=$id; done
  selected pooled_data || { id=$(queued pooled.phases); [[ -z "$id" ]] || P_DEP=afterok:$id; }
  selected pooled_seg || { id=$(queued pooled.seg.predict); [[ -z "$id" ]] || M_DEP=afterany:$id; }
  return 0
}

# ------------------------------------------------------------------------------------------------ status (read-only)
count() { local n=0 p; for p in "$@"; do [[ -e "$p" ]] && n=$((n + 1)); done; printf '%s' "$n"; }
rows() { [[ -f "$1" ]] && printf '%s' $(($(wc -l < "$1") - 1)) || printf -- '-'; }
jobline() { local id; id=$(last_job "$1"); [[ -z "$id" ]] || printf 'job %s %s' "$id" "$(job_state "$id")"; }
show() { printf '  %-10s %-14s %-38s %s\n' "$1" "$2" "$3" "$4"; }

feat_failed() { # feature CSV -> failed studies in its audit
  local a=${1%.csv}_audit.csv
  [[ -f "$a" ]] || { printf '?'; return; }
  awk -F, 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "status") c = i; next} $c == "failed" {n++} END {print n + 0}' "$a"
}

do_status() {
  printf 'pipeline status (read-only; state %s)\n' "$JOBS"
  show STAGE ITEM RESULT JOB
  local ds f n failed
  for ds in duke "${EXT[@]+"${EXT[@]}"}"; do
    fetch_complete "$ds" && f=complete || f=$([[ -f "$EXTERNAL_ROOT/$ds/meta/FETCHED.csv" ]] && echo incomplete || echo missing)
    show fetch "$ds" "meta/FETCHED.csv: $f" ''
  done
  [[ $MAMA_SKIPPED == false ]] || show fetch mama_mia 'skipped ($SYNAPSE not set)' ''
  f=$C_IMAGE_ROOT/_conversion/conversion_report.csv
  if [[ -f "$f" ]]; then
    failed=$(awk -F, 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "status") c = i; next} c && $c != "converted" && $c != "skipped_existing" {n++} END {print n + 0}' "$f")
    show duke images "$(rows "$f") series, $failed not converted" "$(jobline duke.convert)"
  else show duke images 'not converted' "$(jobline duke.convert)"; fi
  [[ $EMBED_NEEDED == false ]] || show mricore embeddings "$([[ -f "$C_EMBEDDINGS" ]] && echo "$(rows "$C_EMBEDDINGS") studies" || echo missing)" "$(jobline mricore.embed)"
  [[ $SEG_NEEDED == false ]] || show mricore masks "$([[ -f "$C_MASKS" ]] && echo "$(rows "$C_MASKS") masks" || echo missing)" "$(jobline mricore.seg)"
  n=$(count "$C_CHECKPOINTS"/_prepare/*/prepare_manifest.json)
  show warmup cache "$([[ $n -gt 0 ]] && echo done || echo missing)" "$(jobline warmup)"
  show campaign folds "$(count "$C_CHECKPOINTS"/tr-*/fold_*/COMPLETE) complete training folds" ''
  show campaign evaluations "$(count "$C_VALIDATION"/tr-*/ev-*/COMPLETE) complete Duke evaluations" ''
  show campaign summary "$([[ -f "$C_SUMMARY/ranked_configurations.csv" ]] && echo present || echo missing)" "$(jobline campaign.summarize)"
  local unit id state bad=0
  while IFS= read -r unit; do
    id=$(last_job "$unit"); state=$(job_state "$id")
    [[ "$state" != *FAIL* && "$state" != *TIMEOUT* && "$state" != *CANCEL* && "$state" != *OUT_OF_ME* ]] || { show campaign "${unit#campaign.}" FAILED "job $id $state"; bad=$((bad + 1)); }
  done < <(units_like campaign.train.; units_like campaign.validate.)
  ((bad)) || show campaign jobs 'no failed train/validate job recorded' ''
  [[ -z "$T_SUMMARY" ]] || show targets summary "$([[ -f "$T_SUMMARY/targets/target_summary.csv" ]] && echo 'target_summary.csv present' || echo missing)" "$(jobline targets.summarize)"
  bad=0
  while IFS= read -r unit; do
    id=$(last_job "$unit"); state=$(job_state "$id")
    [[ "$state" != *FAIL* && "$state" != *TIMEOUT* && "$state" != *CANCEL* && "$state" != *OUT_OF_ME* ]] || { show targets "${unit#targets.}" FAILED "job $id $state"; bad=$((bad + 1)); }
  done < <(units_like targets.train.; units_like targets.validate.)
  for ds in "${EXT[@]+"${EXT[@]}"}"; do
    f=$EXTERNAL_ROOT/$ds/cohort.csv
    show external "$ds" "$([[ -f "$f" ]] && echo "cohort.csv: $(rows "$f") studies" || echo 'cohort.csv missing')" "$(jobline "ext.$ds.cohort")"
    show extcheck "$ds" "$(count "$C_VALIDATION"/*/ext-"$ds"-*/COMPLETE) complete external evaluations" ''
  done
  f=$MAMA_ROOT/converted/study_table.csv
  show pooled_data mama_mia "$([[ -f "$f" ]] && echo "study_table.csv: $(rows "$f") studies" || echo 'not converted')" "$(jobline pooled.mama.convert)"
  show pooled_data duke_full "$(duke_full_done && echo 'all selected series converted' || echo 'not (fully) converted')" "$(jobline pooled.duke.convert)"
  f=$POOLED_ROOT/phase_records.csv
  show pooled_data records "$([[ -f "$f" ]] && echo "phase_records.csv: $(rows "$f") studies" || echo missing)" "$(jobline pooled.phases)"
  f=$POOLED_SEG_ROOT/items/items.csv
  show pooled_seg items "$([[ -f "$f" ]] && echo "items.csv: $(rows "$f") expert masks" || echo missing)" "$(jobline pooled.seg.items)"
  n=0; for f in "${SEG_FOLDS[@]}"; do case $(seg_fold_state "$f") in done) n=$((n + 1)) ;; short) show pooled_seg "$f" 'SHORT RUN: not a real fold' '' ;; esac; done
  show pooled_seg train "$n/${#SEG_FOLDS[@]} folds complete" "$(jobline pooled.seg.train)"
  show pooled_seg evaluation "$([[ -f "$POOLED_SEG_ROOT/evaluation/gate_g_s.json" ]] && echo "gate G-S: $(seg_gate)" || echo missing)" "$(jobline pooled.seg.eval)"
  for f in images masks masks_tcga; do
    n=$(pooled_incomplete "$f"); show pooled_data "all $f" "${n:-every patient accounted for}" ''
  done
  f=$POOLED_SEG_ROOT/unified/mask_manifest.csv
  show pooled_seg masks "$([[ -f "$f" ]] && echo "unified mask_manifest.csv: $(rows "$f") masks" || echo missing)" "$(jobline pooled.seg.predict)"
  f=$F_MRICORE
  show pooled_feat mricore "$([[ -f "$f" ]] && echo "$(rows "$f") studies, $(feat_failed "$f") failed" || echo missing)" "$(jobline pooled.feat.mricore)"
  f=$F_RADIOMICS
  show pooled_feat radiomics "$([[ -f "$f" ]] && echo "$(rows "$f") studies, $(feat_failed "$f") failed" || echo missing)" "$(jobline pooled.feat.merge)"
  pooled_status
  while IFS= read -r unit; do show extcheck "${unit#extcheck.}" '' "$(jobline "$unit")"; done < <(units_like extcheck.)
  show summary external "$([[ -f "$C_SUMMARY/external_evaluations.csv" ]] && echo 'external_evaluations.csv present' || echo 'no external table yet')" "$(jobline final.summarize)"
}

# ------------------------------------------------------------------------------------------------ main
if [[ "$command" == status ]]; then do_status; exit 0; fi
if [[ "$command" == approve ]]; then do_approve; exit 0; fi

printf 'pipeline %s%s: stages %s; datasets duke %s\n' "$command" "$(is_dry && [[ $command != plan ]] && echo ' --dry-run')" \
  "${SELECTED[*]}" "${EXT[*]-}"
((${#LEFT_OUT[@]} == 0)) || printf 'left out (on request only, with --only): %s\n' "${LEFT_OUT[*]}"
[[ $MAMA_SKIPPED == false ]] || printf 'mama_mia: skipped: $SYNAPSE is not set (read -rs SYNAPSE && export SYNAPSE in this interactive shell to include it)\n'
preflight
if ((${#BLOCKERS[@]})); then
  printf 'BLOCKED (nothing was started):\n'; printf '  %s\n' "${BLOCKERS[@]}"
  is_dry || exit 2
fi
if ! is_dry && [[ -z "${TMUX:-}${STY:-}" ]]; then
  for ds in duke "${EXT[@]+"${EXT[@]}"}"; do
    if login_downloads "$ds" && { selected duke || selected external || selected pooled_data; }; then
      printf 'NOTE: downloads run on this login node and can take many hours (Duke ~100 GB): use tmux; a re-run resumes.\n'
      break
    fi
  done
fi
is_dry || submit_lock   # the job record and the GPU ledger allow one submit at a time (configs/pooled/budget.sh)
adopt_queued
if selected warmup || selected extcheck; then init_gen_dir; fi
for s in "${STAGES[@]}"; do if selected "$s"; then "stage_$s"; fi; done
printf '\npipeline %s finished.%s\n' "$command" "$(is_dry && echo ' Nothing was changed.' || echo ' bash pipeline.sh status shows progress; re-run submit to resume.')"
