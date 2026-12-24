#!/bin/bash -l
# segment_mri_core.slurm -- MRI-CORE/SAM box-prompted lesion masks as one Helios GPU job.
#
# Login node:  bash segment_mri_core.slurm [options] [-- extra segment-mri-core arguments]
#   e.g.       bash segment_mri_core.slurm -- --limit 5 --previews 5      (smoke run first)
# Checks inputs, then submits ITSELF with sbatch. On the GPU node it loads MODULES, builds or reuses
# $PYTHON_VENV_ROOT/<arch>/segment-<hash>/ (the config's PYTHON_PACKAGES + einops + torchvision, with
# the module's NumPy/PyTorch as pip constraints) and runs
#   python -m mribreast prepare-data segment-mri-core ...
# Paths, MODULES, PYTHON_* and the account/partition come from the experiment config (default
# configs/duke_2d_mri_core_mask.conf); the output directory is dirname(PATHS[mask_manifest_file]), so
# the training config finds the manifest. Documentation: docs/slurm.md "Lesion segmentation".
#
# Pooled study (docs/research/pooled-design.md section 3, P3; pipeline.sh stage pooled_seg), STAGE=... in the
# environment (or --stage); unset = segment (the Duke zero-shot job above):
#   STAGE=train    one job pooled-seg-items (expert masks of DUKE/ISPY1/ISPY2/NACT + slice cache; skipped when
#                  $SEG_ROOT/items/COMPLETE exists), then an array job pooled-seg-train, one task per fold
#                  (SEG_ARRAY, default 0-4 = loco-DUKE loco-ISPY1 loco-ISPY2 loco-NACT final)
#   STAGE=eval     pooled-seg-eval: zero-shot MRI-CORE/SAM, fine-tuned LOCO models, nnU-Net (NNUNET_MANIFESTS,
#                  NNUNET_DUKE_MASKS when given) -> Dice tables + gate G-S under $SEG_ROOT/evaluation
#   STAGE=predict  pooled-seg-predict (final model, Duke boxes, Duke patients without expert masks + QC sheet) and
#                  pooled-seg-unify -> $SEG_ROOT/unified/mask_manifest.csv
# Inputs (environment): POOLED_ROOT (phase_records.csv; its image_root column locates every image), MAMA_ROOT
# (converted/mask_manifest.csv, raw/segmentations/expert), SEG_ROOT (default $POOLED_ROOT/segmentation; outputs
# items/ train/<fold>/ evaluation/ predict/ unified/), BOXES (default the config's PATHS[annotation_boxes_file]),
# SEG_ARRAY, NNUNET_MANIFESTS (space-separated), NNUNET_DUKE_MASKS, TCGA_MASK_MANIFEST (optional).
set -euo pipefail
export LC_ALL=C
fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }
((BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3))) || fail 'Bash >= 4.3 is required'

usage() {
  cat <<'HELP'
Usage: bash segment_mri_core.slurm [options] [-- extra segment-mri-core arguments]
  --config FILE          experiment config (default <project>/configs/duke_2d_mri_core_mask.conf)
  --mri-foundation DIR   mri_foundation checkout with pretrained_weights/ (default $MRI_FOUNDATION_REPO,
                         else <project>/../mri_foundation)
  --output-dir DIR       default: directory of PATHS[mask_manifest_file]
  --stage STAGE          segment (default, or $STAGE) | train | eval | predict (pooled study, see the header)
  --time HH:MM:SS        Slurm time limit (default 12:00:00; train 24:00:00 per fold)
  --dependency SPEC      Slurm dependency of the job (e.g. afterany:123; used by pipeline.sh)
  --dry-run              check inputs and print the sbatch and python commands; submit nothing
  --local                run here instead of submitting (same environment setup)
Extra arguments after -- go to segment-mri-core and override the defaults
(--weights mri_core --device cuda --batch_size 16 --previews 50), e.g. --limit 5 --overwrite.
Pooled stages: they go to pooled-seg-train | pooled-seg-eval | pooled-seg-predict, e.g. -- --steps 200.
HELP
}

SELF=$(realpath -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=$(dirname -- "$SELF")
config= repo=${MRI_FOUNDATION_REPO:-} out_dir= time_limit= dependency= dry_run=false local_mode=false job_mode=false
stage=${STAGE:-segment}
extra=()
while (($#)); do
  case "$1" in
    --config|--mri-foundation|--output-dir|--time|--dependency|--project-root|--stage)
      (($# >= 2)) || fail "$1 needs a value"
      case "$1" in
        --config) config=$2;; --mri-foundation) repo=$2;; --output-dir) out_dir=$2;; --time) time_limit=$2;; --dependency) dependency=$2;;
        --stage) stage=$2;;
        --project-root) PROJECT_ROOT=$(realpath -e -- "$2") || fail "Project root not found: $2";;
      esac
      shift 2;;
    --dry-run) dry_run=true; shift;;
    --local) local_mode=true; shift;;
    --job) job_mode=true; shift;;   # internal: running inside the Slurm job
    --help|-h) usage; exit 0;;
    --) shift; extra=("$@"); break;;
    *) fail "Unknown argument: $1 (see --help)";;
  esac
done
case "$stage" in
  segment|train|eval|predict) ;;
  items) [[ "$job_mode" == true ]] || fail 'STAGE=items is internal (STAGE=train queues it)';;
  *) fail "Unknown STAGE/--stage: $stage (segment|train|eval|predict)";;
esac
[[ -n "$time_limit" ]] || { [[ "$stage" == train ]] && time_limit=24:00:00 || time_limit=12:00:00; }
[[ "$time_limit" =~ ^([0-9]+-)?[0-9]+(:[0-9]{1,2}){0,2}$ ]] || fail "Invalid --time: $time_limit"

# ---------------------------------------------------------------- configuration
config=$(realpath -e -- "${config:-$PROJECT_ROOT/configs/duke_2d_mri_core_mask.conf}") || fail "Configuration not found: ${config:-<default>}"
config_dir=$(dirname -- "$config")
unset PYTHON_BIN PYTHON_VENV_ROOT AUTO_INSTALL_PYTHON_PACKAGES PYTHON_PACKAGES MODULES PATHS TRAIN JOB_TRAIN
declare -a PYTHON_PACKAGES=() MODULES=()
declare -A PATHS=() TRAIN=() JOB_TRAIN=()
# shellcheck disable=SC1090
source "$config"
PYTHON_BIN=${PYTHON_BIN:-python3}
PYTHON_VENV_ROOT=${PYTHON_VENV_ROOT:-}
AUTO_INSTALL_PYTHON_PACKAGES=${AUTO_INSTALL_PYTHON_PACKAGES:-false}
SEGMENT_PACKAGES=('einops>=0.7' torchvision)

resolve() { # path relative to $2 (default config dir) -> absolute
  local p=$1 base=${2:-$config_dir}
  [[ "$p" == /* || "$p" =~ ^[A-Za-z]:[/\\] ]] || p=$base/$p
  realpath -m -- "$p"
}
[[ -n "$repo" ]] || repo=$PROJECT_ROOT/../mri_foundation
repo=$(resolve "$repo" "$PWD")
[[ -z "$PYTHON_VENV_ROOT" ]] || PYTHON_VENV_ROOT=$(resolve "$PYTHON_VENV_ROOT")
if [[ "$stage" == segment ]]; then
  for key in clinical_features_file metadata_file annotation_boxes_file image_root; do
    [[ -n "${PATHS[$key]:-}" ]] || fail "PATHS[$key] is not set in $config"
    PATHS[$key]=$(resolve "${PATHS[$key]}")
  done
  if [[ -n "$out_dir" ]]; then
    out_dir=$(resolve "$out_dir" "$PWD")
  else
    [[ -n "${PATHS[mask_manifest_file]:-}" ]] || fail "PATHS[mask_manifest_file] is not set in $config (or pass --output-dir)"
    out_dir=$(dirname -- "$(resolve "${PATHS[mask_manifest_file]}")")
  fi
else   # pooled study: inputs from the environment (pipeline.sh passes absolute paths)
  POOLED_ROOT=$(resolve "${POOLED_ROOT:-/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/pooled}" "$PWD")
  MAMA_ROOT=$(resolve "${MAMA_ROOT:-/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/mama_mia}" "$PWD")
  SEG_ROOT=$(resolve "${SEG_ROOT:-$POOLED_ROOT/segmentation}" "$PWD")
  if [[ -n "${BOXES:-}" ]]; then BOXES=$(resolve "$BOXES" "$PWD")   # Duke images: image_root of the phase records
  else
    [[ -n "${PATHS[annotation_boxes_file]:-}" ]] || fail "BOXES unset and PATHS[annotation_boxes_file] missing in $config"
    BOXES=$(resolve "${PATHS[annotation_boxes_file]}")
  fi
  SEG_ARRAY=${SEG_ARRAY:-0-4}
  [[ "$SEG_ARRAY" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || fail "Invalid SEG_ARRAY: $SEG_ARRAY"
  read -r -a NNUNET <<< "${NNUNET_MANIFESTS:-}"
  out_dir=${out_dir:+$(resolve "$out_dir" "$PWD")}
  out_dir=${out_dir:-$SEG_ROOT}
  RECORDS=$POOLED_ROOT/phase_records.csv MAMA_MASKS=$MAMA_ROOT/converted/mask_manifest.csv
  MAMA_TABLE=$MAMA_ROOT/raw/clinical_and_imaging_info.xlsx   # tcia_series_uid: the study each Duke mask was drawn on
  DUKE_MASKS=$MAMA_ROOT/raw/segmentations/expert ITEMS=$out_dir/items TRAIN_DIR=$out_dir/train
fi

# Every input must be readable before a job is queued (and again on the node). Pooled stages queued behind a
# --dependency only check what no upstream job produces; the job itself checks everything.
preflight() {
  local key missing=() upstream=false
  [[ -n "$dependency" && "$job_mode" != true ]] && upstream=true
  if [[ "$stage" == segment ]]; then
    for key in clinical_features_file metadata_file annotation_boxes_file; do
      [[ -f "${PATHS[$key]}" ]] || missing+=("PATHS[$key]=${PATHS[$key]}")
    done
    [[ -d "${PATHS[image_root]}" ]] || missing+=("PATHS[image_root]=${PATHS[image_root]} (directory)")
  else
    [[ -f "$BOXES" ]] || missing+=("BOXES=$BOXES")
    if [[ $upstream == false ]]; then
      case "$stage" in
        train|items)
          [[ -f "$RECORDS" ]] || missing+=("phase records: $RECORDS (pipeline.sh stage pooled_data)")
          [[ -f "$MAMA_MASKS" ]] || missing+=("MAMA-MIA mask manifest: $MAMA_MASKS (prepare_mama_mia.slurm STAGE=convert)")
          [[ -d "$DUKE_MASKS" ]] || missing+=("MAMA-MIA expert masks (DUKE_*.nii.gz): $DUKE_MASKS (STAGE=fetch)")
          [[ -f "$MAMA_TABLE" ]] || missing+=("MAMA-MIA table (series uid of every Duke mask): $MAMA_TABLE (STAGE=fetch)")
          [[ "$stage" != train || ! "$job_mode" == true || -f "$ITEMS/COMPLETE" ]] || missing+=("segmentation items: $ITEMS/COMPLETE");;
        eval) [[ -f "$ITEMS/COMPLETE" ]] || missing+=("segmentation items: $ITEMS/COMPLETE (STAGE=train)");;
        predict)
          [[ -f "$RECORDS" ]] || missing+=("phase records: $RECORDS")
          [[ -f "$TRAIN_DIR/final/segmenter_state_dict.pt" ]] || missing+=("final segmenter: $TRAIN_DIR/final/segmenter_state_dict.pt (STAGE=train)");;
      esac
    fi
  fi
  [[ -f "$repo/models/sam/__init__.py" ]] || missing+=("mri_foundation checkout: $repo/models/sam/__init__.py")
  for key in mri_foundation.pth sam_vit_b_01ec64.pth; do
    [[ -f "$repo/pretrained_weights/$key" ]] || missing+=("weights (git-ignored, copy them): $repo/pretrained_weights/$key")
  done
  ((${#missing[@]} == 0)) || fail "missing inputs:"$'\n'"$(printf '  %s\n' "${missing[@]}")"
}
preflight

COMMAND2=()
case "$stage" in
  segment)
    # Cohort-defining values of the training config, so the masks cover the same studies.
    COMMAND=(-m mribreast prepare-data segment-mri-core
      --clinical_features_file "${PATHS[clinical_features_file]}" --metadata_file "${PATHS[metadata_file]}")
    for key in profile label_scheme phase_order phase_count; do
      [[ -z "${TRAIN[$key]:-}" ]] || COMMAND+=(--cohort_option "$key=${TRAIN[$key]}")
    done
    COMMAND+=(--annotation_boxes_file "${PATHS[annotation_boxes_file]}" --image_root "${PATHS[image_root]}"
      --mri_foundation_repo "$repo" --weights mri_core --device cuda --batch_size 16
      --output_dir "$out_dir" --previews 50 "${extra[@]}");;
  items)
    COMMAND=(-m mribreast prepare-data pooled-seg-items --phase_records "$RECORDS" --mama_mask_manifest "$MAMA_MASKS"
      --duke_masks_root "$DUKE_MASKS" --annotation_boxes_file "$BOXES" --mama_table "$MAMA_TABLE" --out_dir "$ITEMS" --workers "${SLURM_CPUS_PER_TASK:-8}");;
  train)
    task=${SLURM_ARRAY_TASK_ID:-'<array task id>'}
    COMMAND=(-m mribreast prepare-data pooled-seg-train --items_dir "$ITEMS" --out_dir "$TRAIN_DIR" --fold "$task"
      --mri_foundation_repo "$repo" --device cuda "${extra[@]}");;
  eval)
    COMMAND=(-m mribreast prepare-data pooled-seg-eval --items_dir "$ITEMS" --train_dir "$TRAIN_DIR"
      --out_dir "$out_dir/evaluation" --mri_foundation_repo "$repo" --annotation_boxes_file "$BOXES"
      --device cuda --batch_size 16)
    for key in ${NNUNET[@]+"${NNUNET[@]}"}; do COMMAND+=(--nnunet_mask_manifest "$key"); done
    [[ -z "${NNUNET_DUKE_MASKS:-}" ]] || COMMAND+=(--nnunet_duke_masks_root "$NNUNET_DUKE_MASKS" --phase_records "$RECORDS" --mama_table "$MAMA_TABLE")
    COMMAND+=("${extra[@]}");;
  predict)
    COMMAND=(-m mribreast prepare-data pooled-seg-predict --phase_records "$RECORDS"
      --checkpoint "$TRAIN_DIR/final/segmenter_state_dict.pt" --annotation_boxes_file "$BOXES"
      --exclude_mask_manifest "$ITEMS/duke_expert/mask_manifest.csv" --out_dir "$out_dir/predict"
      --mri_foundation_repo "$repo" --device cuda --batch_size 16 "${extra[@]}")
    COMMAND2=(-m mribreast prepare-data pooled-seg-unify --out_dir "$out_dir/unified" --phase_records "$RECORDS"
      --mama_mask_manifest "$MAMA_MASKS" --duke_expert_manifest "$ITEMS/duke_expert/mask_manifest.csv"
      --predicted_manifest "$out_dir/predict/mask_manifest.csv" --qc_flags "$out_dir/predict/qc_flags.csv"
      --gate "$out_dir/evaluation/gate_g_s.json" --completeness_dir "$out_dir/completeness")
    [[ -z "${TCGA_MASK_MANIFEST:-}" ]] || COMMAND2+=(--tcga_mask_manifest "$TCGA_MASK_MANIFEST");;
esac

# ---------------------------------------------------------------- compute node
prepare_environment() { # -> PY
  local base constraints signature env_dir lock_fd installed
  base=$(command -v -- "$PYTHON_BIN") || fail "Python is unavailable: $PYTHON_BIN"
  if [[ "$AUTO_INSTALL_PYTHON_PACKAGES" != true ]]; then
    if [[ -z "$PYTHON_VENV_ROOT" ]]; then PY=$base
    elif [[ -f "$PYTHON_VENV_ROOT/pyvenv.cfg" ]]; then PY=$PYTHON_VENV_ROOT/bin/python
    else PY=$PYTHON_VENV_ROOT/$(uname -m)/bin/python; fi
    [[ -x "$PY" ]] || fail "Missing prepared environment: $PY (see docs/slurm.md)"
    "$PY" -c 'import torch, torchvision, einops' || fail "The prepared environment lacks einops/torchvision: $PY"
    return
  fi
  [[ -n "$PYTHON_VENV_ROOT" ]] || fail 'AUTO_INSTALL_PYTHON_PACKAGES=true requires PYTHON_VENV_ROOT'
  "$base" -c 'import numpy, torch' || fail 'Compute module NumPy/PyTorch cannot be imported with user-site disabled'
  constraints=$("$base" -m pip show numpy torch | awk '$1 == "Name:" {name = tolower($2)} $1 == "Version:" {print name "==" $2}')
  [[ "$constraints" == *numpy==* && "$constraints" == *torch==* ]] || fail 'Could not constrain module NumPy/PyTorch'
  signature=$({
    printf '%s\0' segment-v1 "$(readlink -f -- "$base")" "$("$base" --version 2>&1)" "$constraints"
    printf '%s\0' "${MODULES[@]}" -- "${PYTHON_PACKAGES[@]}" -- "${SEGMENT_PACKAGES[@]}"
  } | sha256sum); signature=${signature%% *}
  env_dir=$PYTHON_VENV_ROOT/$(uname -m)/segment-${signature:0:16}
  mkdir -p -- "$(dirname -- "$env_dir")"
  exec {lock_fd}>"$env_dir.lock"
  if command -v flock >/dev/null 2>&1; then flock -x "$lock_fd" || fail "Cannot lock $env_dir.lock"; fi
  if [[ ! -f "$env_dir/.ready" ]]; then
    printf 'Preparing segmentation environment: %s\n' "$env_dir"
    "$base" -m venv --system-site-packages --clear "$env_dir" || fail "Cannot create venv $env_dir"
    PY=$env_dir/bin/python
    printf '%s\n' "$constraints" > "$env_dir/module-constraints.txt"
    # torchvision is resolved to the release that matches the module's torch (pinned by the constraint).
    PIP_CONFIG_FILE=/dev/null PIP_USER=false PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 "$PY" -m pip install \
      --constraint "$env_dir/module-constraints.txt" "${PYTHON_PACKAGES[@]}" "${SEGMENT_PACKAGES[@]}" ||
      fail 'Dependency installation failed. If no torchvision wheel matches the module torch, check `module spider torchvision` and add that module to MODULES'
    "$PY" -m pip check || fail 'pip check failed in the segmentation environment'
    installed=$("$PY" -m pip show numpy torch | awk '$1 == "Name:" {name = tolower($2)} $1 == "Version:" {print name "==" $2}')
    [[ "$installed" == "$constraints" ]] || fail "Module NumPy/PyTorch were replaced: $installed"
    "$PY" -c 'import torch, torchvision, einops' || fail 'torch/torchvision/einops do not import together'
    "$PY" -m mribreast --help >/dev/null || fail 'python -m mribreast --help failed in the segmentation environment'
    touch -- "$env_dir/.ready"
  fi
  exec {lock_fd}>&-
  PY=$env_dir/bin/python
}

run_job() {
  local module_name
  cd -- "$PROJECT_ROOT"
  export PYTHONNOUSERSITE=1   # ~/.local is shared by x86 login and ARM GH200 nodes
  if ((${#MODULES[@]})); then
    declare -F module >/dev/null 2>&1 || command -v module >/dev/null 2>&1 || fail 'MODULES is set but the module command is unavailable'
    for module_name in "${MODULES[@]}"; do module load "$module_name" || fail "module load $module_name failed"; done
  fi
  export PYTHONNOUSERSITE=1
  if [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* ]] && command -v cygpath >/dev/null 2>&1; then
    export PYTHONPATH="$(cygpath -m -- "$PROJECT_ROOT/src")${PYTHONPATH:+;$PYTHONPATH}"   # Git Bash --local only
  else
    export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  fi
  prepare_environment
  if [[ "$stage" != items && " ${extra[*]} " != *" --device "* ]]; then
    "$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' ||
      fail 'No CUDA device visible (request --gres=gpu:1, or pass -- --device cpu)'
  fi
  mkdir -p -- "$out_dir"
  printf 'MRI-CORE segmentation (%s): repo %s (%s)\n' "$stage" "$repo" "$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo 'no git')"
  printf '%q ' "$PY" "${COMMAND[@]}"; printf '\n'
  if ((${#COMMAND2[@]})); then   # predict, then the unified manifest even when some studies failed (exit 1)
    local rc=0
    "$PY" "${COMMAND[@]}" || rc=$?
    ((rc <= 1)) || exit "$rc"
    printf '%q ' "$PY" "${COMMAND2[@]}"; printf '\n'
    "$PY" "${COMMAND2[@]}" || exit $?
    exit "$rc"
  fi
  exec "$PY" "${COMMAND[@]}"
}

if [[ "$job_mode" == true || "$local_mode" == true ]]; then
  if [[ "$dry_run" == true ]]; then
    printf '%q ' python "${COMMAND[@]}"; printf '\n'
    ((${#COMMAND2[@]} == 0)) || { printf '%q ' python "${COMMAND2[@]}"; printf '\n'; }
    exit 0
  fi
  [[ "$local_mode" != true || "$stage" != train ]] || fail '--local STAGE=train: run pooled-seg-items and pooled-seg-train directly (array job)'
  run_job
fi

# ---------------------------------------------------------------- submit
# Memory: segment peaked at MaxRSS 17275840K (16.5 GiB; job 27552666, 257 studies, 32G requested), so 16G was
# too small. predict runs the same per-study code on about 2.5 times more studies and has not been measured: 64G. The arrays of one
# study explain only ~1 GB of the peak and nothing but QC rows is kept (docs/segmentation-mri-core.md section 7).
# Pooled stages (estimates, not measured): items = CPU work on 16 cores (MAMA-MIA + Duke volumes, one per process);
# train = ViT-B at 1024 px with gradients through the encoder (batch 8, bf16) + the slice cache in RAM (~3 GB).
declare -A MEM=([segment]=32G [items]=48G [train]=64G [eval]=24G [predict]=64G)
declare -A CPUS=([segment]=8 [items]=16 [train]=8 [eval]=8 [predict]=8)
sbatch_for() { # stage [dependency] -> SBATCH array
  local s=$1 dep=${2:-} log=slurm-%j
  [[ "$s" != train ]] || log=slurm-%A_%a
  [[ "$s" == segment ]] || log=pooled_seg_${s}-${log#slurm-}
  SBATCH=(sbatch --parsable "--job-name=$([[ $s == segment ]] && echo mricore_seg || echo "pooled_seg_$s")" --nodes=1
    --ntasks=1 "--cpus-per-task=${CPUS[$s]}" "--mem=${MEM[$s]}" "--time=$([[ $s == items ]] && echo 06:00:00 || echo "$time_limit")"
    --gres=gpu:1 "--chdir=$PROJECT_ROOT" "--output=$out_dir/$log.out" "--error=$out_dir/$log.err")
  [[ "$s" != train ]] || SBATCH+=("--array=$SEG_ARRAY")
  # the pooled inputs as resolved here (paths must not contain commas, as in prepare_external.slurm)
  [[ "$s" == segment ]] || SBATCH+=("--export=ALL,POOLED_ROOT=$POOLED_ROOT,MAMA_ROOT=$MAMA_ROOT,SEG_ROOT=$SEG_ROOT,BOXES=$BOXES,NNUNET_MANIFESTS=${NNUNET[*]+${NNUNET[*]}},NNUNET_DUKE_MASKS=${NNUNET_DUKE_MASKS:-},TCGA_MASK_MANIFEST=${TCGA_MASK_MANIFEST:-}")
  for key in account partition; do [[ -z "${JOB_TRAIN[$key]:-}" ]] || SBATCH+=("--$key=${JOB_TRAIN[$key]}"); done
  [[ -z "$dep" ]] || SBATCH+=("--dependency=$dep")
  ARGS=("$SELF" --job --project-root "$PROJECT_ROOT" --stage "$s" --config "$config" --mri-foundation "$repo"
    --output-dir "$out_dir" --time "$time_limit" -- "${extra[@]}")
}
submit() { # label stage [dependency] -> JOB_ID (dry run: prints only)
  sbatch_for "$2" "${3:-}"
  if [[ "$dry_run" == true ]]; then
    printf '%q ' "${SBATCH[@]}" "${ARGS[@]}"; printf '\n'
    JOB_ID='<id>'
    return 0
  fi
  JOB_ID=$("${SBATCH[@]}" "${ARGS[@]}")
  JOB_ID=${JOB_ID%%;*}
  printf '%s: Slurm ID %s\n' "$1" "$JOB_ID"
}
[[ "$dry_run" == true ]] || command -v sbatch >/dev/null 2>&1 || fail 'sbatch is unavailable (use --dry-run to inspect or --local to run here)'
[[ "$dry_run" == true ]] || mkdir -p -- "$out_dir"   # Slurm does not create the --output directory
case "$stage" in
  segment)
    submit 'Submitted MRI-CORE segmentation' segment "$dependency"
    if [[ "$dry_run" == true ]]; then printf 'Task: '; printf '%q ' '<segment env python>' "${COMMAND[@]}"; printf '\n'; exit 0; fi
    printf 'Log: %s/slurm-%s.out\nMask manifest: %s/mask_manifest.csv\n' "$out_dir" "$JOB_ID" "$out_dir";;
  train)
    dep=$dependency
    if [[ -f "$ITEMS/COMPLETE" ]]; then
      printf 'Segmentation items done: %s\n' "$ITEMS"
    else
      submit 'pooled-seg items' items "$dependency"
      [[ "$dry_run" == true ]] && dep=afterok:@items || dep=afterok:$JOB_ID
    fi
    submit 'pooled-seg train' train "$dep"
    [[ "$dry_run" != true ]] || { printf 'Task: '; printf '%q ' '<segment env python>' "${COMMAND[@]}"; printf '\n'; };;
  eval|predict)
    submit "pooled-seg $stage" "$stage" "$dependency"
    if [[ "$dry_run" == true ]]; then
      printf 'Task: '; printf '%q ' '<segment env python>' "${COMMAND[@]}"; printf '\n'
      ((${#COMMAND2[@]} == 0)) || { printf 'Then: '; printf '%q ' '<segment env python>' "${COMMAND2[@]}"; printf '\n'; }
    fi;;
esac
