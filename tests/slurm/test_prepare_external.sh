#!/usr/bin/env bash
# prepare_external.slurm: validation, fetch/submit dry runs, the select -> check -> download -> convert -> cohort
# chain per dataset, the Synapse token never reaching a job, and the exact Python commands of every stage.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
JOB=$ROOT/prepare_external.slurm
cp "$SLURM_TEST_DIR/fakes_prepare/sbatch" "$TMP/bin/sbatch"
chmod +x "$TMP/bin/sbatch"
installs() { grep -c '^install ' "$FAKE_BOOTSTRAP_LOG" 2>/dev/null || true; }
py_line() { sed -n "$2p" "$1"; }

export EXTERNAL_ROOT="$TMP/ext root" LOG_DIR="$TMP/work/ext logs" VENV_ROOT="$TMP/ext-envs"
export BASE_PYTHON="$TMP/bin/bootstrap-python" MODULES=stub-module ACCOUNT=test-cpu PARTITION=test-part
unset SYNAPSE DATASET STAGE SUBSET FROM_STAGE || true

expect_fail_msg 'DATASET must be' bash "$JOB" submit --dry-run
expect_fail_msg 'DATASET must be' env DATASET=duke2 bash "$JOB" submit --dry-run
expect_fail_msg 'SUBSET must be pilot or full' env DATASET=ispy2 SUBSET=all bash "$JOB" submit --dry-run
expect_fail_msg 'FROM_STAGE must be one of' env DATASET=ispy2 FROM_STAGE=tables bash "$JOB" submit --dry-run
expect_fail_msg 'usage' env DATASET=ispy2 bash "$JOB"
expect_fail_msg "run 'DATASET=ispy2 bash prepare_external.slurm fetch' first" env DATASET=ispy2 bash "$JOB" submit
[[ ! -e "$FAKE_SBATCH_LOG" ]] || die 'submitted without meta'
pass 'bad DATASET / SUBSET / FROM_STAGE, a bare call and missing meta fail before anything is queued'

out=$(DATASET=ispy2 bash "$JOB" submit --dry-run)
assert_eq "$(grep -c '^sbatch ' <<< "$out")" 5 'five stages'
assert_contains "$out" 'STAGE=select\,DATASET=ispy2'   # printf %q escapes the commas
assert_contains "$out" '--dependency=afterok:\<select\>'
assert_contains "$out" '--dependency=afterok:\<check\>'
assert_contains "$out" '--array=0-7%4'
assert_contains "$out" '--dependency=afterany:\<convert\>'
assert_contains "$out" '--account=test-cpu'
assert_not_contains "$out" 'gpu'
[[ ! -e "$FAKE_SBATCH_LOG" && ! -e "$LOG_DIR" && ! -e "$EXTERNAL_ROOT" ]] || die 'dry run wrote something'
out=$(DATASET=duke bash "$JOB" submit --dry-run)
assert_eq "$(grep -c '^sbatch ' <<< "$out")" 4 'duke: no cohort stage'
assert_not_contains "$out" 'STAGE=cohort'
out=$(DATASET=tcga_breast FROM_STAGE=convert CONVERT_TASKS=3 bash "$JOB" submit --dry-run)
assert_eq "$(grep -c '^sbatch ' <<< "$out")" 2 'from convert: convert + cohort'
assert_contains "$out" '--array=0-2'
assert_not_contains "$out" '--dependency=afterok'
pass 'submit --dry-run: select -> check -> download -> convert -> cohort on the CPU account; FROM_STAGE; Duke without cohort'

expect_fail_msg 'the Synapse token never goes into a job' env DATASET=mama_mia SYNAPSE=tok bash "$JOB" submit --dry-run
out=$(DATASET=mama_mia FROM_STAGE=convert CONVERT_TASKS=9 bash "$JOB" submit --dry-run)
assert_eq "$(grep -c '^sbatch ' <<< "$out")" 2 'mama: convert + cohort'
assert_contains "$out" '--array=0-0'
pass 'MAMA-MIA: download is never queued as a job; convert runs as one task'

mkdir -p "$EXTERNAL_ROOT/ispy2/meta"
out=$(DATASET=ispy2 SUBSET=full SYNAPSE=tok-SECRET bash "$JOB" submit)
assert_contains "$out" 'cohort: Slurm ID 12349'
assert_eq "$(cat "$FAKE_SBATCH_LOG.count")" 5 'five sbatch calls'
[[ -d "$LOG_DIR" ]] || die 'log directory not created before sbatch'
assert_eq "$(sort -u "$FAKE_SBATCH_LOG.env")" 'SYNAPSE=unset' 'token reached sbatch'
log=$(cat "$FAKE_SBATCH_LOG.all")
assert_contains "$log" '--dependency=afterok:12346'
assert_contains "$log" '--dependency=afterany:12348'
assert_contains "$log" '--partition=test-part'
assert_contains "$log" 'SUBSET=full'
assert_contains "$log" '--parsable'
assert_not_contains "$log" 'tok-SECRET'
pass 'submit queues five chained jobs; $SYNAPSE is stripped from the sbatch environment'

# fetch (login node)
expect_fail_msg 'read -rs SYNAPSE && export SYNAPSE' env DATASET=mama_mia bash "$JOB" fetch
DATASET=tcga_breast bash "$JOB" fetch --dry-run > /dev/null
call=$(last_py)
assert_eq "$(sed -n '1,3p' "$call" | tr '\n' ' ')" '-m mribreast.prepare.external external-fetch ' 'fetch entry point'
assert_eq "$(arg_value --dataset "$call")" tcga_breast
assert_eq "$(arg_value --external_root "$call")" "$EXTERNAL_ROOT"
grep -qx -- '--dry_run' "$call" || die 'dry run not passed'
SYNAPSE=tok-SECRET DATASET=mama_mia bash "$JOB" fetch > /dev/null
call=$(last_py)
assert_not_contains "$(cat "$call" "${call%.lines}.env")" 'tok-SECRET'
assert_contains "$(cat "${call%.lines}.env")" 'PYTHONNOUSERSITE=1'
assert_contains "$(cat "${call%.lines}.env")" "PYTHONPATH=$ROOT/src"
pass 'fetch calls external-fetch; the token is never an argument'

# stages as Slurm runs them
expect_fail_msg 'download_list.csv missing' env DATASET=ispy2 STAGE=download SLURM_JOB_ID=1 bash "$JOB"
expect_fail_msg 'no cohort stage' env DATASET=duke STAGE=cohort SLURM_JOB_ID=1 bash "$JOB"
reset_py
DATASET=ispy2 STAGE=select SUBSET=pilot LIMIT=5 SLURM_JOB_ID=7 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(py_line "$call" 3)" external-select
assert_eq "$(arg_value --subset "$call")/$(arg_value --limit "$call")" pilot/5 'subset and limit'
touch "$EXTERNAL_ROOT/ispy2/download_list.csv"
DATASET=ispy2 STAGE=check CHECK_ARGS='--strict --show 5' SLURM_JOB_ID=7 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(py_line "$call" 3)" external-check
grep -qx -- '--strict' "$call" || die 'CHECK_ARGS not passed'
DATASET=ispy2 STAGE=download SLURM_JOB_ID=7 SLURM_ARRAY_TASK_ID=2 SLURM_ARRAY_TASK_COUNT=8 MAX_GB_PER_TASK=50 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(py_line "$call" 3)" external-download
assert_eq "$(arg_value --shard "$call")/$(arg_value --num_shards "$call")/$(arg_value --max_gb "$call")" 2/8/50 'shard args'
assert_eq "$(installs)" 1 'environment built once'
assert_contains "$(cat "$FAKE_BOOTSTRAP_LOG")" 'synapseclient'
[[ -f "$VENV_ROOT/$(uname -m)/prepare-external-v1/.ready" ]] || die 'venv not under VENV_ROOT/<arch>'
pass 'select / check / download stages: one venv, subset, limit, CHECK_ARGS and array shard passed through'

DATASET=ispy2 STAGE=convert SLURM_JOB_ID=8 SLURM_ARRAY_TASK_ID=1 SLURM_ARRAY_TASK_COUNT=4 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(sed -n '2,3p' "$call" | tr '\n' ' ')" 'mribreast.prepare.ispy2 ispy2-convert ' 'ispy2 convert'
assert_eq "$(arg_value --download_root "$call")" "$EXTERNAL_ROOT/ispy2/download"
assert_eq "$(arg_value --image_root "$call")|$(arg_value --mask_root "$call")" "$EXTERNAL_ROOT/ispy2/nifti|$EXTERNAL_ROOT/ispy2/masks"
assert_eq "$(arg_value --shard "$call")/$(arg_value --num_shards "$call")" 1/4
reset_py
DATASET=ispy2 STAGE=cohort SLURM_JOB_ID=9 bash "$JOB" > /dev/null
assert_eq "$(py_calls)" 3 'ispy2-tables, external-reorient, external-cohort'
first=$(ls "$FAKE_PY_LOG"/*.lines | sort | head -n 1)
second=$(ls "$FAKE_PY_LOG"/*.lines | sort | sed -n 2p)
assert_eq "$(py_line "$first" 3)" ispy2-tables
assert_eq "$(arg_value --output_dir "$first")" "$EXTERNAL_ROOT/ispy2/tables"
assert_eq "$(py_line "$second" 3)|$(arg_value --to "$second")" 'external-reorient|LPS'
assert_eq "$(py_line "$(last_py)" 3)" external-cohort
reset_py
DATASET=ispy2 STAGE=cohort REORIENT_TO= SLURM_JOB_ID=10 bash "$JOB" > /dev/null
assert_eq "$(py_calls)" 2 'REORIENT_TO= skips the reorientation'
pass 'I-SPY2 convert (sharded) and cohort (ispy2-tables, reorient to LPS, external-cohort)'

mkdir -p "$EXTERNAL_ROOT/tcga_breast/meta" "$EXTERNAL_ROOT/tcga_breast/nifti/_phases"
touch "$EXTERNAL_ROOT/tcga_breast/download_list.csv" "$EXTERNAL_ROOT/tcga_breast/nifti/_phases/tcga_phases.0of2.csv" \
  "$EXTERNAL_ROOT/tcga_breast/nifti/_phases/tcga_phases.1of2.csv"
DATASET=tcga_breast STAGE=convert SLURM_JOB_ID=8 SLURM_ARRAY_TASK_ID=1 SLURM_ARRAY_TASK_COUNT=2 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(py_line "$call" 3)" tcga-breast-convert
assert_eq "$(arg_value --shard "$call")" 1/2
DATASET=tcga_breast STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > /dev/null
grep -qx -- '--shard' "$(last_py)" && die 'single task must not shard'
reset_py
DATASET=tcga_breast STAGE=cohort SLURM_JOB_ID=9 bash "$JOB" > /dev/null
first=$(ls "$FAKE_PY_LOG"/*.lines | sort | head -n 1)
assert_eq "$(py_line "$first" 3)" tcga-breast-tables
assert_eq "$(arg_value --raw_dir "$first")" "$EXTERNAL_ROOT/tcga_breast/meta"
assert_eq "$(arg_values --phases 2 "$first")" "$EXTERNAL_ROOT/tcga_breast/nifti/_phases/tcga_phases.0of2.csv $EXTERNAL_ROOT/tcga_breast/nifti/_phases/tcga_phases.1of2.csv"
pass 'TCGA convert (k/n shard only for arrays) and cohort (tables with every phase table, then external-cohort)'

mkdir -p "$EXTERNAL_ROOT/mama_mia/meta" "$EXTERNAL_ROOT/duke/meta"
touch "$EXTERNAL_ROOT/mama_mia/download_list.csv" "$EXTERNAL_ROOT/duke/download_list.csv"
expect_fail_msg 'needs $SYNAPSE' env DATASET=mama_mia STAGE=download bash "$JOB" run
DATASET=mama_mia STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(py_line "$call" 3)" mama-mia-convert
assert_eq "$(arg_values --collections 2 "$call")" 'ISPY1 NACT' 'collections from the committed selection'
assert_eq "$(arg_value --masks_root "$call")" "$EXTERNAL_ROOT/mama_mia/meta/segmentations/expert"
assert_eq "$(arg_value --out_root "$call")" "$EXTERNAL_ROOT/mama_mia"
SYNAPSE=tok-SECRET DATASET=mama_mia STAGE=download bash "$JOB" run > /dev/null
assert_not_contains "$(cat "$(last_py)")" 'tok-SECRET'
DATASET=duke STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > /dev/null
call=$(last_py)
assert_eq "$(sed -n '2,3p' "$call" | tr '\n' ' ')" 'mribreast.prepare dicom-to-nifti ' 'duke convert'
assert_eq "$(arg_value --orientation "$call")" LPS 'Duke is converted to the axes of the other collections'
assert_not_contains "$(cat "$call")" 'purge'                       # deleting DICOM is opt-in
DATASET=duke STAGE=convert PURGE_DICOM=1 SLURM_JOB_ID=8 bash "$JOB" > /dev/null
assert_contains "$(cat "$(last_py)")" '--purge_verified'
DATASET=duke STAGE=download BATCH=2/4 bash "$JOB" run > /dev/null
assert_eq "$(arg_value --shard "$(last_py)")/$(arg_value --num_shards "$(last_py)")" 2/4 'BATCH selects the shard'
expect_fail_msg 'BATCH must be k/n' env DATASET=duke STAGE=download BATCH=4 bash "$JOB" run
pass 'MAMA-MIA convert/download (login node, token only in the environment) and Duke dicom-to-nifti'


# CPU_ON_GPU=1: one job with one GPU instead of a CPU array; the parts run side by side
out=$(CPU_ON_GPU=1 DATASET=tcga_breast FROM_STAGE=convert bash "$JOB" submit --dry-run)
for want in --gres=gpu:1 --cpus-per-task=72 --mem=119G --array=0-0 --account=plgvirtudrel2026-gpu-gh200; do assert_contains "$out" "$want"; done
assert_not_contains "$out" 'test-cpu'
assert_eq "$(grep -c -- '--cpus-per-task=72' <<< "$out")" 1 'the cohort job stays small'
expect_fail_msg 'downloads never hold a GPU' env CPU_ON_GPU=1 DATASET=tcga_breast bash "$JOB" submit --dry-run
mkdir -p "$EXTERNAL_ROOT/tcga_breast/meta" "$EXTERNAL_ROOT/duke/meta"
touch "$EXTERNAL_ROOT/tcga_breast/download_list.csv" "$EXTERNAL_ROOT/duke/download_list.csv"
reset_py
CPU_ON_GPU=1 CONVERT_TASKS=3 DATASET=tcga_breast STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > "$TMP/pack.out" 2>&1 || die "packed convert: $(cat "$TMP/pack.out")"
assert_eq "$(for f in "$FAKE_PY_LOG"/*.lines; do arg_value --shard "$f"; done | sort | tr '\n' ' ')" '0/3 1/3 2/3 ' 'every part once'
FAKE_PY_EXIT=1 CPU_ON_GPU=1 CONVERT_TASKS=3 DATASET=tcga_breast STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > "$TMP/pack.out" 2>&1 && die 'failed parts not reported'
assert_contains "$(cat "$TMP/pack.out")" '3 parts, 3 failed'
CPU_ON_GPU=1 PACK_WORKERS=50 DATASET=duke STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > /dev/null
assert_eq "$(arg_value --workers "$(last_py)")" 50 'duke: worker processes'
CPU_ON_GPU=0 DATASET=duke STAGE=convert SLURM_JOB_ID=8 bash "$JOB" > /dev/null
! grep -qx -- '--workers' "$(last_py)" || die 'workers on a CPU job'
pass 'CPU_ON_GPU=1: conversion packed on one GPU; downloads refused; failures reported'

printf 'All %d external-cohort job checks passed\n' "$PASSED"
