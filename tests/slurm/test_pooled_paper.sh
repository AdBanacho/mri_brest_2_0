#!/usr/bin/env bash
# pooled_paper.slurm (tables and figures of the two pooled papers) against fake sbatch and python: the finished runtime
# environment is used, tables come before the images, both jobs are in the GPU ledger, a failed image step is reported.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
for f in sbatch squeue sacct; do cp "$SLURM_TEST_DIR/fakes_prepare/$f" "$TMP/bin/$f"; done; chmod +x "$TMP/bin/"*
HELIOS_SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
P="$TMP/proj dir" SCR=$TMP/scratch
mkdir -p "$P/configs"; cp "$ROOT/pooled_paper.slurm" "$P/"; cp -r "$ROOT/configs/campaign" "$ROOT/configs/pooled" "$P/configs/"
sed -i "s#$HELIOS_SCRATCH#$SCR#g" "$P"/configs/campaign/* "$P"/configs/pooled/*
unset POOLED_LEDGER POOLED_HOURS_FILE EXTERNAL_ROOT POOLED_ROOT POOLED_SEG_ROOT POOLED_FEATURES_ROOT MAMA_ROOT PROJECT_ROOT || true
JOB=$P/pooled_paper.slurm L=$P/runs/pooled/ledger.tsv
export FAKE_SQUEUE_ACTIVE=$TMP/active FAKE_SACCT_STATES=$TMP/sacct CALLS=$TMP/calls; : > "$TMP/active"; : > "$TMP/sacct"
nsub() { cat "$FAKE_SBATCH_LOG.count" 2>/dev/null || echo 0; }

expect_fail_msg 'pcr|receptor' bash "$JOB" submit other
expect_fail_msg 'no finished evaluation' bash "$JOB" submit pcr
mkdir -p "$P/runs/pooled/validation/tr-1/ev-1"; touch "$P/runs/pooled/validation/tr-1/ev-1/COMPLETE"
E=$SCR/.venvs/aarch64
expect_fail_msg 'no finished runtime environment' bash "$JOB" submit pcr
mkdir -p "$E/runtime-old/bin" "$E/runtime-new/bin" "$E/runtime-broken/bin"; touch "$E/runtime-old/.ready" "$E/runtime-new/.ready"
touch -d '2 days ago' "$E/runtime-old/.ready"
assert_eq "$(nsub)" 0 'nothing submitted while something is missing'
out=$(bash "$JOB" submit pcr --dry-run); assert_contains "$out" 'sbatch'; assert_eq "$(nsub) $(ls "$P/runs/pooled")" '0 validation' 'a dry run changes nothing'
out=$(bash "$JOB" submit pcr); assert_contains "$out" 'paper pcr: Slurm ID'
args=$(cat "$FAKE_SBATCH_LOG"); assert_contains "$args" '--gres=gpu:1'; assert_contains "$args" '--account=plgvirtudrel2026-gpu-gh200'
assert_contains "$args" $'run\npcr'
grep -Pq '\tmanual\tpaper_pcr\t12345\t1\t1.50\topen' "$L" || grep -Pq '\tmanual\tpaper_pcr\t12345\t1\t1.5\topen' "$L" || die "not in the ledger: $(cat "$L")"
printf 'x\ttrain\tx\t9\t1\t329\topen\t0\n' >> "$L"; expect_fail_msg 'GPU budget' bash "$JOB" submit receptor
assert_eq "$(nsub)" 1 'the limit holds'
pass 'submit: needs evaluations, a finished environment and room in the 400 GPU-h; one GPU, booked in the ledger'

for e in old new broken; do
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" "env=%s $*" >> "$CALLS"\n[[ "$*" != *--render_images* ]] || exit "${FAKE_RENDER_EXIT:-0}"\nexit "${FAKE_TABLES_EXIT:-0}"\n' "$e" > "$E/runtime-$e/bin/python"
  chmod +x "$E/runtime-$e/bin/python"; done
export ENV_ARCH=aarch64
run() { : > "$CALLS"; bash "$JOB" run "$1" > "$TMP/run.out" 2>&1; }
run pcr || die "run failed: $(cat "$TMP/run.out")"
assert_eq "$(wc -l < "$CALLS" | tr -d ' ')" 2 'tables, then images'
assert_not_contains "$(sed -n 1p "$CALLS")" '--render_images'; assert_contains "$(sed -n 2p "$CALLS")" '--render_images'
assert_contains "$(cat "$CALLS")" 'env=new -m mribreast paper --study pcr '; assert_contains "$(cat "$CALLS")" '--journal radiology-ai'
assert_not_contains "$(cat "$CALLS")" '--ispy2_clinical_file'; assert_contains "$(cat "$TMP/run.out")" 'NOTE: no I-SPY2 clinical table'
mkdir -p "$SCR/external/ispy2/meta" "$P/runs/campaign_v2/validation"; touch "$SCR/external/ispy2/meta/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx"
run pcr; assert_contains "$(cat "$CALLS")" "--ispy2_clinical_file $SCR/external/ispy2/meta/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx"
run receptor; assert_contains "$(cat "$CALLS")" '--journal eur-radiol'; assert_contains "$(cat "$CALLS")" '/runs/campaign_v2/validation'
assert_not_contains "$(cat "$CALLS")" 'ispy2_clinical'
FAKE_RENDER_EXIT=1 run pcr && die 'a failed image step must be visible in the exit code'
assert_contains "$(cat "$TMP/run.out")" 'the tables of the first step are kept'
FAKE_TABLES_EXIT=1 run pcr && die 'a failed table step must fail'
assert_eq "$(wc -l < "$CALLS" | tr -d ' ')" 1 'no images after failed tables'
pass 'run: newest finished environment, tables before images, optional inputs, exit codes'

printf 'All %d paper job checks passed\n' "$PASSED"
