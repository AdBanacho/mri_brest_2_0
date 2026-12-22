#!/usr/bin/env bash
# prepare_ispy2.slurm: fetch/submit dry runs change nothing, the chain is queued with dependencies and the
# CPU account, each stage builds/reuses its venv once and calls the right ispy2-* command with shard args.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
JOB=$ROOT/prepare_ispy2.slurm
installs() { grep -c '^install ' "$FAKE_BOOTSTRAP_LOG" 2>/dev/null || true; }

export OUT_ROOT="$TMP/out root" LOG_DIR="$TMP/work/ispy2 logs" VENV_ROOT="$TMP/ispy2-envs"
export BASE_PYTHON="$TMP/bin/bootstrap-python" MODULES=stub-module ACCOUNT=test-cpu PARTITION=test-part

out=$(bash "$JOB" fetch --dry-run)
assert_contains "$out" 'getSeries?Collection=ISPY2&format=json'
assert_contains "$out" 'ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx'
[[ ! -e "$OUT_ROOT" ]] || die 'fetch --dry-run created files'
pass 'fetch --dry-run lists the listings and tables and writes nothing'

expect_fail_msg 'run '"'"'bash prepare_ispy2.slurm fetch'"'"' first' bash "$JOB" submit
[[ ! -e "$FAKE_SBATCH_LOG" ]] || die 'submitted without listings'
expect_fail_msg 'SUBSET must be pilot or full' env SUBSET=all bash "$JOB" submit --dry-run
expect_fail_msg 'usage' bash "$JOB"
pass 'missing listings, bad SUBSET and a bare call outside Slurm fail before anything is queued'

out=$(bash "$JOB" submit --dry-run)
assert_eq "$(grep -c '^sbatch ' <<< "$out")" 4 'four stages'
assert_contains "$out" '--array=0-7%4'
assert_contains "$out" '--dependency=afterok:\<select\>'
assert_contains "$out" '--dependency=afterany:\<convert\>'
assert_contains "$out" '--account=test-cpu'
assert_not_contains "$out" 'gpu'
[[ ! -e "$FAKE_SBATCH_LOG" && ! -e "$LOG_DIR" ]] || die 'dry run submitted or created directories'
pass 'submit --dry-run prints the select -> download -> convert -> tables chain on the CPU account'

mkdir -p "$OUT_ROOT/meta"
touch "$OUT_ROOT/meta/getSeries_ISPY2.json" "$OUT_ROOT/meta/getSeries_ACRIN-6698.json"
out=$(SUBSET=full bash "$JOB" submit)
assert_contains "$out" 'tables: Slurm ID 12348'
assert_eq "$(cat "$FAKE_SBATCH_LOG.count")" 4 'four sbatch calls'
[[ -d "$LOG_DIR" ]] || die 'log directory not created before sbatch'
log=$(cat "$FAKE_SBATCH_LOG")
assert_contains "$log" '--dependency=afterany:12347'
assert_contains "$log" '--partition=test-part'
assert_contains "$log" "--output=$LOG_DIR/prepare_ispy2-%x-%A_%a.out"
assert_contains "$log" 'STAGE=tables'
assert_contains "$log" 'SUBSET=full'
pass 'submit queues four jobs chained on the previous Slurm IDs with an existing log directory'

# Run the stages as Slurm would; the venv is built once and reused.
expect_fail_msg 'selected_series.csv missing' env STAGE=download SLURM_JOB_ID=1 bash "$JOB"
for stage in select download; do
  STAGE=$stage SLURM_JOB_ID=7 SLURM_ARRAY_TASK_ID=2 SLURM_ARRAY_TASK_COUNT=8 LIMIT=5 bash "$JOB" > "$TMP/$stage.out" 2>&1 ||
    die "$stage failed: $(cat "$TMP/$stage.out")"
  [[ "$stage" != select ]] || touch "$OUT_ROOT/selected_series.csv"
done
assert_eq "$(installs)" 1 'environment built once'
assert_contains "$(cat "$FAKE_BOOTSTRAP_LOG")" 'pydicom>=2.4'
assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load stub-module'
[[ -f "$VENV_ROOT/$(uname -m)/prepare-ispy2-v1/.ready" ]] || die 'venv not under VENV_ROOT/<arch>'
call=$(last_py)
assert_eq "$(sed -n '1,3p' "$call" | tr '\n' ' ')" '-m mribreast.prepare.ispy2 ispy2-download ' 'entry point'
assert_eq "$(arg_value --dest "$call")" "$OUT_ROOT/dicom"
assert_eq "$(arg_value --patients_file "$call")" "$OUT_ROOT/selected_series_pilot.csv" 'pilot by default'
assert_eq "$(arg_value --shard "$call")/$(arg_value --num_shards "$call")/$(arg_value --limit "$call")" 2/8/5 'shard args'
assert_contains "$(cat "${call%.lines}.env")" 'PYTHONNOUSERSITE=1'
assert_contains "$(cat "${call%.lines}.env")" 'PYTHONPATH=src'
pass 'select/download stages: one venv build, pilot subset, array shard and limit passed through'

STAGE=convert SUBSET=full SLURM_JOB_ID=8 bash "$JOB" > /dev/null
call=$(last_py)
grep -qx -- '--patients_file' "$call" && die 'full subset must not restrict patients'
assert_eq "$(arg_value --image_root "$call")" "$OUT_ROOT/nifti"
assert_eq "$(arg_value --shard "$call")/$(arg_value --num_shards "$call")" 0/1 'no array -> one shard'
STAGE=tables SLURM_JOB_ID=9 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(sed -n '3p' "$call")" ispy2-tables
assert_eq "$(arg_value --output_dir "$call")" "$OUT_ROOT/tables"
pass 'convert (full subset, single task) and tables stages'

printf 'All %d I-SPY2 job checks passed\n' "$PASSED"
