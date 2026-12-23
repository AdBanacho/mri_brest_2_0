#!/usr/bin/env bash
# configs/pooled/submit.sh and guard.sh against fake sbatch/python/module, in a mirror of the project: tiers, the hard
# guard (gate G-S, G-init, G-HR, G-R3, draft plan, TCGA runs last), missing inputs, done and queued runs, the budget list.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
HELIOS_SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
P=$TMP/proj SCR=$TMP/scratch
mkdir -p "$P/src/mribreast/config" "$P/configs" "$P/docs/article"
cp "$ROOT"/run_experiment.sh "$ROOT"/run_experiment.slurm "$P/"
cp -r "$ROOT/configs/campaign" "$ROOT/configs/pooled" "$P/configs/"
cp "$ROOT/src/mribreast/config/fields.tsv" "$P/src/mribreast/config/"
cp "$ROOT/docs/article/analysis-plan-pooled.md" "$TMP/shipped-plan.md"
sed -i "s#$HELIOS_SCRATCH#$SCR#g" "$P"/configs/campaign/* "$P"/configs/pooled/*
unset POOLED_FINAL POOLED_ACCEPT_GS_INCOMPLETE POOLED_GATE_DECISION MEDICALNET_WEIGHTS EXTERNAL_ROOT MAMA_ROOT POOLED_ROOT \
  POOLED_SEG_ROOT POOLED_FEATURES_ROOT MRI_FOUNDATION_REPO stage dry_run || true
SUBMIT=$P/configs/pooled/submit.sh PLAN=$P/docs/article/analysis-plan-pooled.md DEC=$P/runs/pooled/gates/decision.json
nsub() { local n; n=$(grep -c '^--parsable$' "$FAKE_SBATCH_LOG.all" 2>/dev/null) || true; echo "${n:-0}"; }
cat > "$TMP/bin/sbatch" <<'FAKE'
#!/usr/bin/env bash
echo --parsable >> "$FAKE_SBATCH_LOG.all"; printf '%s\n' "$@" > "$FAKE_SBATCH_LOG.last"
echo $((100 + $(wc -l < "$FAKE_SBATCH_LOG.all")))
FAKE
gs() { mkdir -p "$SCR/pooled/segmentation/evaluation"; printf '{\n  "status": "%s"\n}\n' "$1" > "$SCR/pooled/segmentation/evaluation/gate_g_s.json"; }
decision() { mkdir -p "$(dirname "$DEC")"; printf '{\n  "r2_init": "%s",\n  "g_hr": "%s",\n  "g_r3": "%s"\n}\n' "$1" "$2" "$3" > "$DEC"; }
fixed() { printf '# Analysis plan\n\n**Fixed on 2027-01-05, before any pooled result was seen.**\n' > "$PLAN"; }
submit() { bash "$SUBMIT" "$@"; }
nothing() { assert_eq "$(nsub)" 0 "$1"; }

cp "$TMP/shipped-plan.md" "$PLAN"
assert_contains "$(submit)" 'WAITING: gate G-S not evaluated'
gs fail;       assert_contains "$(submit)" "BLOCKED: gate G-S is 'fail'"
assert_contains "$(POOLED_ACCEPT_GS_INCOMPLETE=1 bash "$SUBMIT")" "BLOCKED: gate G-S is 'fail'"
gs incomplete; assert_contains "$(submit)" 'BLOCKED: gate G-S is incomplete'
gs pass;       assert_contains "$(submit G01)" 'WAITING: missing'
nothing 'closed gates or missing inputs'
pass 'gate G-S and missing inputs stop every run, the gate runs included'

mkdir -p "$SCR/mama_mia/converted" "$SCR/pooled/segmentation/unified" "$SCR/pooled/features/mricore" "$SCR/pooled/features/radiomics"
touch "$SCR/mama_mia/converted/cohort.csv" "$SCR/pooled/phase_records.csv" "$SCR/pooled/segmentation/unified/mask_manifest.csv" \
  "$SCR/pooled/features/mricore/mricore_pooled.csv" "$SCR/pooled/features/radiomics/radiomics_pooled.csv"
out=$(submit G02); assert_contains "$out" 'MedicalNet weights'
assert_contains "$(submit P01)" 'WAITING: gate G-init not decided'
decision scratch fail pending; assert_contains "$(submit P01)" "BLOCKED: gate G-HR is 'fail'"
decision scratch pass pending; assert_contains "$(submit P01)" 'WAITING: the analysis plan is a draft'   # the shipped plan
nothing 'open gates or draft plan'
# every way around submit.sh meets the same guard
expect_fail_msg 'the analysis plan is a draft' bash "$P/run_experiment.sh" --train --config "$P/configs/pooled/P01_R2__pcr.conf"
expect_fail_msg 'the analysis plan is a draft' bash "$P/run_experiment.sh" --validate --config "$P/configs/pooled/P01_R2__pcr.conf"
expect_fail_msg 'the analysis plan is a draft' bash "$P/run_experiment.sh" --train --local --config "$P/configs/pooled/P01_R2__pcr.conf"
bash "$P/run_experiment.sh" --train --dry-run --config "$P/configs/pooled/P01_R2__pcr.conf" > /dev/null || die 'a preview must stay possible'
printf '# Plan\nFixed on <date>\n' > "$PLAN"; assert_contains "$(submit P01)" 'is a draft'
fixed; echo '*[to fill from base.conf]*' >> "$PLAN"; assert_contains "$(submit P01)" '[to fill ...]'
nothing 'half-fixed plan'
pass 'G-init, G-HR and the draft plan stop the study runs, in submit.sh and in run_experiment.sh'

fixed; out=$(submit --dry-run P01)
assert_contains "$out" 'would submit train'; nothing 'dry run'
out=$(submit P01); assert_eq "$(nsub)" 2 'train + validate'
assert_contains "$out" 'train 101 -> validate 102'
assert_contains "$(cat "$FAKE_SBATCH_LOG.last")" '--dependency=afterok:101'
assert_contains "$(submit --skip=P01_R2__pcr P01)" 'queued'
assert_contains "$(submit F01)" 'POOLED_FINAL=1'
assert_contains "$(submit O23)" 'gate G-R3'
assert_eq "$(nsub)" 2 'queued, final and R3 runs are not submitted'
out=$(submit --dry-run)
for name in S01_ F01_ O01_; do assert_not_contains "$out" "$name"; done
assert_contains "$(submit --dry-run --tier=secondary)" 'S01_R2__hr'
expect_fail_msg 'Unknown tier' submit --tier=all-of-it
pass 'default tiers are gates + primary; TCGA only with POOLED_FINAL=1; R3 only after its pilot; queued runs reused'

V=$P/runs/pooled/validation
done_run() { mkdir -p "$V/$1/ev-x"; touch "$V/$1/ev-x/COMPLETE"; printf '{\n  "experiment_id": "%s",\n  "x": 1\n}\n' "$2" > "$V/$1/ev-x/validation_config.json"; }
done_run tr-1 P01_R2__pcr; assert_contains "$(submit P01)" 'done'
done_run tr-2 P03_R1__targets; assert_contains "$(submit --dry-run P03)" 'would submit'      # one of two rows
done_run tr-3 P03_R1__targets; assert_contains "$(submit --dry-run P03)" 'done'
assert_eq "$(nsub)" 2 'finished runs are skipped'
pass 'a run is done when every training row has a complete evaluation'

if command -v git > /dev/null; then
  git -C "$P" init -q; assert_contains "$(submit --dry-run P02)" 'not committed'
  git -C "$P" -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m x
  assert_contains "$(submit --dry-run P02)" 'not committed'
  git -C "$P" add docs; git -C "$P" -c user.name=t -c user.email=t@example.invalid commit -q -m plan
  assert_contains "$(submit --dry-run P02)" 'would submit'
  echo change >> "$PLAN"; assert_contains "$(submit --dry-run P02)" 'not committed'
  pass 'the fixed plan must be committed unchanged'
fi

out=$(submit --list)
grep -Eq '^total gates +10 GPU trainings' <<< "$out" || die "gate count: $out"
grep -Eq '^total primary +60 GPU trainings' <<< "$out" || die "primary count: $out"
awk '/^total (gates|primary|secondary)/ {for (i = 1; i <= NF; i++) if ($i == "GPU-h") h += $(i-1)} END {exit !(h > 0 && h <= 200)}' <<< "$out" ||
  die 'gates + primary + secondary exceed the approved 200 GPU-h'
pass 'budget: gates + primary + secondary stay within the approved 200 GPU-h (estimates)'
printf 'All %d pooled campaign checks passed\n' "$PASSED"
