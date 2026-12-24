#!/usr/bin/env bash
# Submit the whole screening campaign (configs/campaign/README.md) with its dependencies:
#
#   MRI-CORE embeddings ──> A03 (mricore feature groups)
#   MRI-CORE segmentation ─> C02, C03 (2D mask runs)
#   every run: train ──afterok──> validate ; all validations ──afterany──> one summarize
#
# Usage (from anywhere; runs from the project root):
#   bash configs/campaign/submit.sh             # submit everything
#   bash configs/campaign/submit.sh --dry-run   # print what would be submitted, submit nothing
#   bash configs/campaign/submit.sh B01 B04     # only these run files (prefix match), prerequisites as needed
# Hooks used by pipeline.sh (all optional; without them the script behaves as before):
#   --after=SPEC       Slurm dependency added to the MRI-CORE jobs and to every train job (e.g. afterok:123)
#   --embed-dep=SPEC   MRI-CORE embeddings already queued: use this dependency instead of submitting them
#   --seg-dep=SPEC     the same for the MRI-CORE segmentation
#   --prereqs-only     submit only the MRI-CORE prerequisites (as needed by the selected run files), then stop
#
# A real submit needs ONCOTYPE_V2=1: the full campaign was decided against (2026-12-24). Its hours go into the ledger of
# the pooled study and count against its limit (configs/pooled/budget.sh).
#
# Prerequisites are skipped when their output already exists. Do not edit or switch the checkout
# while jobs are queued (tasks run src/ as it is when they start): use a separate git worktree.
set -euo pipefail
CAMPAIGN=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)   # the run files next to this script
ROOT=$(cd -- "$CAMPAIGN/../.." && pwd)
cd -- "$ROOT"
SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
# MRI-CORE output paths come from base.conf (relative paths resolve against configs/campaign, as in the controller).
mapfile -t _mc < <(set +u; cd -- "$CAMPAIGN"; source ./base.conf >/dev/null; printf '%s\n' "$MRICORE_EMBEDDINGS" "$MRICORE_MASKS")
((${#_mc[@]} == 2)) || { echo "could not read MRICORE_EMBEDDINGS/MRICORE_MASKS from $CAMPAIGN/base.conf" >&2; exit 1; }
abs_path() { if [[ $1 == /* || $1 =~ ^[A-Za-z]:[/\\] ]]; then printf '%s' "$1"; else realpath -m -- "$CAMPAIGN/$1"; fi; }
EMBEDDINGS=$(abs_path "${_mc[0]}") MASKS=$(abs_path "${_mc[1]}")

dry=false prereqs_only=false after= embed_dep= seg_dep=; filters=()
for arg in "$@"; do
  case $arg in
    --dry-run) dry=true;;
    --prereqs-only) prereqs_only=true;;
    --after=*) after=${arg#*=};;
    --embed-dep=*) embed_dep=${arg#*=};;
    --seg-dep=*) seg_dep=${arg#*=};;
    -h|--help) sed -n '2,23p' "$0"; exit 0;;
    -*) echo "Unknown option: $arg (see --help)" >&2; exit 2;;
    *) filters+=("$arg");;
  esac
done

runs=()
for f in "$CAMPAIGN"/[A-D][0-9][0-9]_*.conf; do
  name=$(basename "$f" .conf)
  if ((${#filters[@]})); then
    keep=false; for p in "${filters[@]}"; do [[ $name == "$p"* ]] && keep=true; done
    [[ $keep == true ]] || continue
  fi
  runs+=("$f")
done
((${#runs[@]})) || { echo "No run files match: ${filters[*]}" >&2; exit 1; }

source "$ROOT/configs/pooled/budget.sh"   # one GPU ledger and one limit for every study
if [[ $dry == false ]]; then
  oncotype_switch "the Oncotype screening campaign v2" || exit 2
  submit_lock
  total=0; for f in "${runs[@]}"; do total=$(calc "$total + $(oncotype_hours "$f")"); done
  why=$(gpu_room "$total" "these runs"); [[ -z $why ]] || { echo "$why" >&2; exit 2; }
fi

slurm_id() { sed -n 's/.*Slurm ID \([0-9_]*\).*/\1/p' | tail -1; }
needs() { grep -q "$1" "$2"; }   # does run file $2 reference prerequisite variable $1?
join_dep() { local out= d; for d in "$@"; do [[ -z $d ]] || out=${out:+$out,}$d; done; printf '%s' "$out"; }

if [[ -n $embed_dep ]]; then echo "embeddings: given dependency $embed_dep"
elif grep -l 'MRICORE_EMBEDDINGS' "${runs[@]}" >/dev/null 2>&1; then
  if [[ -f $EMBEDDINGS ]]; then echo "embeddings exist: $EMBEDDINGS"
  elif [[ $dry == true ]]; then echo "would submit: sbatch --export=ALL,OUTPUT=$EMBEDDINGS run_mricore_embed.slurm${after:+ after $after}"; embed_dep=afterok:EMBED
  else
    mkdir -p "$SCRATCH/slurm"   # Slurm cannot create the --output directory itself
    id=$(sbatch --parsable --export="ALL,OUTPUT=$EMBEDDINGS" ${after:+"--dependency=$after"} run_mricore_embed.slurm); id=${id%%;*}; embed_dep=afterok:$id; ledger_add oncotype mricore.embed "$id" 1 2
    echo "MRI-CORE embeddings: Slurm ID $id"
  fi
fi
if [[ -n $seg_dep ]]; then echo "masks: given dependency $seg_dep"
elif grep -l 'MRICORE_MASKS' "${runs[@]}" >/dev/null 2>&1; then
  seg=(bash segment_mri_core.slurm --output-dir "$(dirname -- "$MASKS")"); [[ -z $after ]] || seg+=(--dependency "$after")
  if [[ -f $MASKS ]]; then echo "masks exist: $MASKS"
  elif [[ $dry == true ]]; then "${seg[@]}" --dry-run | tail -2; seg_dep=afterok:SEG
  else
    id=$("${seg[@]}" | slurm_id); [[ -n $id ]] || { echo "segmentation submit failed" >&2; exit 1; }
    seg_dep=afterok:$id; ledger_add oncotype mricore.seg "$id" 1 2; echo "MRI-CORE segmentation: Slurm ID $id"
  fi
fi
[[ $prereqs_only == false ]] || exit 0

validations=()
for f in "${runs[@]}"; do
  name=$(basename "$f" .conf); pre=
  needs MRICORE_EMBEDDINGS "$f" && pre=$embed_dep
  needs MRICORE_MASKS "$f" && pre=$seg_dep
  dep=$(join_dep "$after" "$pre")
  train=(bash run_experiment.sh --train --config "$f"); [[ -z $dep ]] || train+=(--dependency "$dep")
  if [[ $dry == true ]]; then
    printf '%-34s %s\n' "$name" "$("${train[@]}" --dry-run | sed -n 's/^train: //p')${dep:+ after $dep}"
    continue
  fi
  t=$("${train[@]}" | slurm_id); [[ -n $t ]] || { echo "$name: train submit failed" >&2; exit 1; }
  ledger_add oncotype "$name" "$t" 1 "$(oncotype_hours "$f")"
  v=$(bash run_experiment.sh --validate --config "$f" --dependency "afterok:$t" | slurm_id)
  [[ -n $v ]] || { echo "$name: validate submit failed" >&2; exit 1; }
  ledger_add oncotype-validate "$name" "$v" 1 0.05
  validations+=("$v"); printf '%-34s train %s -> validate %s\n' "$name" "$t" "$v"
done

if [[ $dry == true ]]; then echo "would submit: summarize after all validations"; exit 0; fi
s=$(bash run_experiment.sh --summarize --config "$CAMPAIGN/B01_models.conf" \
      --dependency "afterany:$(IFS=:; echo "${validations[*]}")" | slurm_id)
echo "summarize (whole campaign, runs/campaign_v2/summary): Slurm ID $s"
