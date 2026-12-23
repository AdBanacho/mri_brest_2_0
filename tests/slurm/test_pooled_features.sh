#!/usr/bin/env bash
# pooled_features.slurm: stage and input checks before queueing, resources per stage, radiomics array -> assembly job,
# array task -> --shard, one venv per kind built once (PyRadiomics from source without build isolation).
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
cp "$SLURM_TEST_DIR/fakes_prepare/sbatch" "$TMP/bin/sbatch"; chmod +x "$TMP/bin/sbatch"
JOB=$ROOT/pooled_features.slurm
export POOLED_ROOT="$TMP/pool dir" MRICORE_REPO="$TMP/mri_foundation" VENV_ROOT="$TMP/envs" LOG_DIR="$TMP/logs"
export PYTHON_BIN="$TMP/bin/bootstrap-python" MODULE_NAME=stub-module
unset STAGE FEATURES_ROOT PHASE_RECORDS MASKS PHASE_RULE CHECKPOINT RADIOMICS_SHARDS ACCOUNT PARTITION PROJECT_ROOT \
  GPU_ACCOUNT GPU_PARTITION SLURM_ARRAY_TASK_ID || true
nsub() { cat "$FAKE_SBATCH_LOG.count" 2>/dev/null || echo 0; }
job_id() { sed -n "s/^pooled-features $1: Slurm ID //p" <<< "$out"; }

expect_fail_msg "unknown STAGE=''" bash "$JOB" submit
expect_fail_msg 'usage:' env STAGE=mricore bash "$JOB" go
expect_fail_msg 'unknown argument' env STAGE=mricore bash "$JOB" submit --limit 3
expect_fail_msg 'RADIOMICS_SHARDS must be' env STAGE=radiomics RADIOMICS_SHARDS=0 bash "$JOB" submit
expect_fail_msg 'PHASE_RULE must be' env STAGE=radiomics PHASE_RULE=x bash "$JOB" submit
expect_fail_msg 'unified mask manifest' env STAGE=mricore bash "$JOB" submit
assert_contains "$(cat "$TMP/failure.out")" 'phase records:'
assert_contains "$(cat "$TMP/failure.out")" 'MRI-CORE checkpoint:'
out=$(STAGE=radiomics bash "$JOB" submit --dependency afterany:9 --dry-run)
assert_contains "$out" '--dependency=afterany:9'
assert_contains "$out" '--dependency=afterany:@radiomics'
[[ "$(nsub)" == 0 && ! -e "$LOG_DIR" ]] || die 'a refused or dry run submitted or wrote something'
pass 'stage, option and input checks; inputs relaxed behind --dependency; dry run submits nothing'

mkdir -p "$POOLED_ROOT/segmentation/unified" "$MRICORE_REPO/models/sam" "$MRICORE_REPO/pretrained_weights"
echo x > "$POOLED_ROOT/phase_records.csv"; echo x > "$POOLED_ROOT/segmentation/unified/mask_manifest.csv"
touch "$MRICORE_REPO/models/sam/build_sam.py" "$MRICORE_REPO/pretrained_weights/mri_foundation.pth"
out=$(STAGE=radiomics RADIOMICS_SHARDS=4 PARTITION=cpu bash "$JOB" submit)
array=$(job_id radiomics) merge=$(job_id merge)
a=$(cat "$FAKE_SBATCH_LOG.job$array") m=$(cat "$FAKE_SBATCH_LOG.job$merge")
assert_contains "$a" '--array=0-3'
assert_contains "$a" '--partition=cpu'
assert_not_contains "$a" '--gres'
assert_not_contains "$a" 'gh200'
assert_contains "$m" "--dependency=afterany:$array"
assert_not_contains "$m" '--array'
assert_contains "$m" 'STAGE=merge'
out=$(STAGE=mricore bash "$JOB" submit --dependency afterok:3 -- --limit 3)
g=$(cat "$FAKE_SBATCH_LOG.job$(job_id mricore)")
assert_contains "$g" '--gres=gpu:1'
assert_contains "$g" '--partition=plgrid-gpu-gh200'
assert_contains "$g" '--dependency=afterok:3'
assert_contains "$g" $'run\n--\n--limit\n3'
[[ -d "$LOG_DIR" ]] || die 'log directory not created before sbatch'
pass 'radiomics: CPU array then assembly job; mricore: one GPU job with pass-through arguments'

for task in 2 3; do
  STAGE=radiomics RADIOMICS_SHARDS=4 SLURM_ARRAY_TASK_ID=$task bash "$JOB" run > "$TMP/task.out" 2>&1 || die "task failed: $(cat "$TMP/task.out")"
done
call=$(last_py)
assert_eq "$(sed -n '1,3p' "$call" | tr '\n' ' ')" '-m mribreast.prepare radiomics ' 'entry point'
assert_eq "$(arg_value --shard "$call")" 3/4 'array task -> shard'
assert_eq "$(arg_value --mask_manifest "$call")" "$POOLED_ROOT/segmentation/unified/mask_manifest.csv"
assert_eq "$(arg_value --output "$call")" "$POOLED_ROOT/features/radiomics/radiomics_pooled.csv"
assert_eq "$(grep -c '^install ' "$FAKE_BOOTSTRAP_LOG")" 2 'environment built once: dependencies, then PyRadiomics'
assert_contains "$(tail -n 1 "$FAKE_BOOTSTRAP_LOG")" '--no-build-isolation pyradiomics==3.0.1'
expect_fail_msg 'runs as an array task' env STAGE=radiomics bash "$JOB" run
STAGE=merge PHASE_RULE=index bash "$JOB" run > "$TMP/task.out" 2>&1 || die "merge failed: $(cat "$TMP/task.out")"
call=$(last_py)
assert_eq "$(arg_value --shard "$call")" '' 'the assembly has no shard'
assert_eq "$(arg_value --output "$call")" "$POOLED_ROOT/features/radiomics/radiomics_pooled_index.csv" 'sensitivity run has its own file'
STAGE=mricore bash "$JOB" run -- --limit 3 > "$TMP/task.out" 2>&1 || die "mricore failed: $(cat "$TMP/task.out")"
call=$(last_py)
assert_eq "$(sed -n '3,5p' "$call" | tr '\n' ' ')" 'mricore-embed --roi mask ' 'embedding entry point'
assert_eq "$(arg_value --limit "$call")" 3
assert_eq "$(arg_value --checkpoint "$call")" "$MRICORE_REPO/pretrained_weights/mri_foundation.pth"
FAKE_PY_EXIT=1 STAGE=merge bash "$JOB" run > "$TMP/task.out" 2>&1 && die 'exit code not propagated'
pass 'jobs run the prepare commands; environments built once per kind; exit codes propagate'

printf 'All %d pooled-feature job checks passed\n' "$PASSED"
