# Hard guard of the pooled study (sourced by base.conf and submit.sh). No run on pCR or receptor labels except the gate
# runs (G*) may start while the analysis plan is a draft, or while a required gate is missing or failed. No run at all
# starts while selected patients are unaccounted for (prepare/completeness.py).
# Needs POOLED_ROOT and POOLED_SEG_ROOT. Every function is read-only.
POOLED_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
POOLED_PLAN=$POOLED_PROJECT/docs/article/analysis-plan-pooled.md
POOLED_GATE_DECISION=${POOLED_GATE_DECISION:-$POOLED_PROJECT/runs/pooled/gates/decision.json}   # written by gates.py

json_value() { [[ ! -f $1 ]] || sed -n 's/^  "'"$2"'": "\(.*\)",*\r*$/\1/p' "$1" | head -n 1; }   # file key (top level)
pooled_decision() { json_value "$POOLED_GATE_DECISION" "$1"; }

pooled_sha() { [[ ! -f $1 ]] || sha256sum < "$1" | cut -d' ' -f1; }
completeness_dir() { if [[ $1 == images ]]; then echo "$POOLED_ROOT/completeness"; else echo "$POOLED_SEG_ROOT/completeness"; fi; }

pooled_incomplete() { # images|masks|masks_tcga -> why patients are unaccounted for; prints nothing when all are
  local part=$1 dir state; dir=$(completeness_dir "$part")
  state=$(json_value "$dir/$part.json" status)
  case $state in
    complete|review) ;;
    '') echo "WAITING: completeness of $part not checked ($dir/$part.json)"; return ;;
    *) echo "BLOCKED: selected patients were never processed ($part: $dir/${part}_missing.csv and $part.json); prepare them first"; return ;;
  esac
  if [[ "$(json_value "$dir/$part.json" records_sha256)" != "$(pooled_sha "$POOLED_ROOT/phase_records.csv")" ||
        ( $part != images && "$(json_value "$dir/$part.json" manifest_sha256)" != "$(pooled_sha "$POOLED_SEG_ROOT/unified/mask_manifest.csv")" ) ]]; then
    echo "WAITING: the completeness check of $part belongs to other files (records or masks changed since); repeat that stage"; return
  fi
  if [[ $state == review && "$(cat "$dir/$part.approved" 2>/dev/null)" != "$(pooled_sha "$dir/${part}_review.csv")" ]]; then
    echo "BLOCKED: patients left out are not approved: bash pipeline.sh approve $part"
  fi
}

pooled_plan_open() { # prints why the analysis plan is not fixed; prints nothing when it is
  local head changed
  [[ -f $POOLED_PLAN ]] || { echo "analysis plan missing: $POOLED_PLAN"; return; }
  head=$(head -n 5 "$POOLED_PLAN")
  if [[ $head == *DRAFT* ]] || ! grep -Eq '^\**Fixed on 20[0-9]{2}-[0-9]{2}-[0-9]{2}' <<< "$head"; then
    echo 'the analysis plan is a draft (docs/article/analysis-plan-pooled.md: the first lines must say "Fixed on <date>" and no longer DRAFT)'; return
  fi
  if grep -Fq '[to fill' "$POOLED_PLAN"; then echo 'the analysis plan still has a "[to fill ...]" setting'; return; fi
  # the commit is the plan's timestamp
  if git -C "$POOLED_PROJECT" rev-parse --git-dir >/dev/null 2>&1; then
    changed=$(git -C "$POOLED_PROJECT" diff HEAD -- docs/article/analysis-plan-pooled.md 2>/dev/null | grep -c '^[-+]' || true)
    if [[ $changed != 0 ]] || ! git -C "$POOLED_PROJECT" ls-files --error-unmatch docs/article/analysis-plan-pooled.md >/dev/null 2>&1; then
      echo 'the fixed analysis plan is not committed (the commit is its timestamp)'
    fi
  fi
}

pooled_segmentation_open() { # gate G-S
  local s; s=$(json_value "$POOLED_SEG_ROOT/evaluation/gate_g_s.json" status)
  case $s in
    pass) ;;
    '') echo "WAITING: gate G-S not evaluated ($POOLED_SEG_ROOT/evaluation/gate_g_s.json; stage pooled_seg)" ;;
    incomplete)   # no nnU-Net comparison. Off by default; it never accepts a failed Dice check
      [[ ${POOLED_ACCEPT_GS_INCOMPLETE:-0} == 1 ]] ||
        echo 'BLOCKED: gate G-S is incomplete (no nnU-Net comparison): supply NNUNET_MANIFESTS and repeat the evaluation, or decide to accept it with POOLED_ACCEPT_GS_INCOMPLETE=1 and report that' ;;
    *) echo "BLOCKED: gate G-S is '$s'" ;;
  esac
}

pooled_guard() { # run name -> status 0, or status 1 and the reason ("WAITING: ..." / "BLOCKED: ...")
  local reason state
  reason=$(pooled_segmentation_open); [[ -z $reason ]] || { echo "$reason"; return 1; }
  for state in images masks; do
    reason=$(pooled_incomplete "$state"); [[ -z $reason ]] || { echo "$reason"; return 1; }
  done
  if [[ $1 == F[0-9]* ]]; then   # only the final models are tested on TCGA
    reason=$(pooled_incomplete masks_tcga); [[ -z $reason ]] || { echo "$reason"; return 1; }
  fi
  [[ $1 != G[0-9]* ]] || return 0
  state=$(pooled_decision r2_init)
  case $state in scratch|pretrained) ;; *) echo "WAITING: gate G-init not decided ($POOLED_GATE_DECISION)"; return 1 ;; esac
  state=$(pooled_decision g_hr)
  [[ $state == pass ]] || { echo "BLOCKED: gate G-HR is '${state:-missing}' (hr_pos AUC >= 0.60 needed): debug the pipeline before any pCR or TN run"; return 1; }
  if [[ $1 == *_R3__* ]]; then
    state=$(pooled_decision g_r3)
    [[ $state == pass ]] || { echo "WAITING: gate G-R3 is '${state:-missing}' (pilot G03)"; return 1; }
  fi
  reason=$(pooled_plan_open); [[ -z $reason ]] || { echo "WAITING: $reason"; return 1; }
  if [[ $1 == F[0-9]* && ${POOLED_FINAL:-0} != 1 ]]; then
    echo 'WAITING: final model on TCGA, the last step: submit it with POOLED_FINAL=1 once every other choice is final'; return 1
  fi
}
