#!/usr/bin/env bash
# prepare_tcga_breast.slurm: the login-node submit stage queues manifest -> download array -> convert array
# -> tables with dependencies and an existing log directory (no Python); each job stage builds its venv once
# (module NumPy/PyTorch constraints), shards array tasks and calls the tcga_breast entry point.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
JOB=$ROOT/prepare_tcga_breast.slurm
installs() { grep -c '^install ' "$FAKE_BOOTSTRAP_LOG" 2>/dev/null || true; }

# The shared fake sbatch keeps only the last call: wrap it to keep every call (one argv per block).
cat > "$TMP/bin/sbatch-all" <<'WRAP'
#!/usr/bin/env bash
set -euo pipefail
id=$("$(dirname "$0")/sbatch-one" "$@")
{ printf '%s\n' "$@"; printf -- '---\n'; } >> "${FAKE_SBATCH_LOG:?}.all"
printf '%s;cluster\n' "$id"
WRAP
mv "$TMP/bin/sbatch" "$TMP/bin/sbatch-one"
mv "$TMP/bin/sbatch-all" "$TMP/bin/sbatch"
chmod +x "$TMP/bin/sbatch"

RAW="$TMP/raw files"
OUT="$TMP/work/tcga out"
mkdir -p "$RAW"
export RAW_DIR=$RAW OUT_ROOT=$OUT LOG_DIR="$TMP/work/tcga logs" VENV_ROOT="$TMP/tcga envs" MODULES=stub-module
export BASE_PYTHON="$TMP/bin/bootstrap-python" SCRATCH="$TMP/scratch" GDC_PATIENT="$RAW/gdc patient.txt"

expect_fail_msg 'doiJNLP-I50pw3G-nbia-digest.xlsx' bash "$JOB" submit
[[ ! -e "$FAKE_SBATCH_LOG.all" ]] || die 'submitted without the digest'
pass 'missing analysis-result digest is reported before anything is queued'

touch "$RAW/doiJNLP-I50pw3G-nbia-digest.xlsx" "$RAW/tcga-breast-radiologist-reads.xls"
DRY_RUN=1 bash "$JOB" submit > "$TMP/dry.out" 2> "$TMP/dry.err"
[[ ! -e "$FAKE_SBATCH_LOG.all" && ! -d "$LOG_DIR" ]] || die 'dry run submitted or created the log directory'
assert_contains "$(cat "$TMP/dry.err")" '--array=0-15'
pass 'dry run prints the sbatch commands only'

ACCOUNT=cpu-grant PARTITION=plgrid DOWNLOAD_TASKS=2 CONVERT_TASKS=3 bash "$JOB" submit > "$TMP/submit.out"
[[ -d "$LOG_DIR" ]] || die 'log directory not created before sbatch'
assert_contains "$(cat "$TMP/submit.out")" 'manifest 12345 -> download 12346 -> convert 12347 -> tables 12348'
mapfile -t blocks < <(awk 'BEGIN {RS = "---\n"} {gsub(/\n/, " "); print}' "$FAKE_SBATCH_LOG.all")
assert_eq "${#blocks[@]}" 4 'four jobs queued'
assert_contains "${blocks[0]}" '--export=ALL,STAGE=manifest'
assert_not_contains "${blocks[0]}" '--dependency'
assert_contains "${blocks[1]}" '--array=0-1'
assert_contains "${blocks[1]}" '--dependency=afterok:12345'
assert_contains "${blocks[2]}" '--array=0-2'
assert_contains "${blocks[2]}" '--dependency=afterany:12346'
assert_contains "${blocks[3]}" '--dependency=afterany:12347'
for b in "${blocks[@]}"; do
  assert_contains "$b" '--account=cpu-grant'
  assert_contains "$b" '--partition=plgrid'
  assert_contains "$b" "--output=$LOG_DIR/tcga_breast-%A_%a.out"
  assert_contains "$b" "$JOB"
done
[[ "$(py_calls)" == 0 && ! -e "$FAKE_BOOTSTRAP_LOG" ]] || die 'submit stage ran Python'
pass 'submit queues the dependency chain with arrays, account/partition overrides and logs, without Python'

# Run the job stages as Slurm would (cwd elsewhere, SLURM_SUBMIT_DIR = project root).
run_stage() { # stage [env assignments...]
  local stage=$1; shift
  (cd "$TMP" && env SLURM_JOB_ID=9 SLURM_SUBMIT_DIR="$ROOT" STAGE="$stage" "$@" bash "$JOB") > "$TMP/$stage.out" 2>&1 \
    || die "$stage failed: $(cat "$TMP/$stage.out")"
}
LIMIT=2 run_stage manifest
call=$(last_py)
assert_eq "$(sed -n '1,3p' "$call" | tr '\n' ' ')" '-m mribreast.prepare.tcga_breast tcga-breast-manifest ' 'entry point'
assert_eq "$(arg_value --digest "$call")" "$RAW/doiJNLP-I50pw3G-nbia-digest.xlsx"
assert_eq "$(arg_value --limit "$call")" 2 'LIMIT passed'
assert_eq "$(arg_value --output "$call")" "$OUT/tcga_dce_manifest.csv"
env_file=$(cat "${call%.lines}.env")
assert_contains "$env_file" 'PYTHONNOUSERSITE=1'
assert_contains "$env_file" "cwd=$ROOT"
assert_contains "$env_file" "PYTHONPATH=$ROOT/src"
pass 'manifest stage: offline digest, LIMIT, project src on PYTHONPATH, user site disabled'

FULL_COLLECTION=1 run_stage manifest
[[ -z "$(arg_value --digest "$(last_py)")" ]] || die 'FULL_COLLECTION still passes the digest'
pass 'FULL_COLLECTION=1 drops the digest (NBIA listing)'

expect_fail_msg 'run STAGE=manifest first' env SLURM_JOB_ID=9 SLURM_SUBMIT_DIR="$ROOT" STAGE=download bash "$JOB"
touch "$OUT/tcga_dce_manifest.csv"
run_stage download SLURM_ARRAY_TASK_ID=1 SLURM_ARRAY_TASK_COUNT=2
call=$(last_py)
assert_eq "$(sed -n '3p' "$call")" tcga-breast-download
assert_eq "$(arg_value --shard "$call")" 1/2 'download shard'
assert_eq "$(arg_value --dest "$call")" "$OUT/dicom"
run_stage convert SLURM_ARRAY_TASK_ID=2 SLURM_ARRAY_TASK_COUNT=3
call=$(last_py)
assert_eq "$(sed -n '3p' "$call")" tcga-breast-convert
assert_eq "$(arg_value --shard "$call")" 2/3 'convert shard'
assert_eq "$(arg_value --output_root "$call")" "$OUT/nifti"
run_stage convert
assert_not_contains "$(cat "$(last_py)")" '--shard'
pass 'download/convert stages shard by array task (none outside an array)'

mkdir -p "$OUT/nifti/_phases"
touch "$OUT/nifti/_phases/tcga_phases.1of2.csv" "$OUT/nifti/_phases/tcga_phases.0of2.csv"
run_stage tables
call=$(last_py)
assert_eq "$(arg_values --phases 2 "$call")" "$OUT/nifti/_phases/tcga_phases.0of2.csv $OUT/nifti/_phases/tcga_phases.1of2.csv"
assert_not_contains "$(cat "$call")" '--gdc_patient'
assert_eq "$(arg_value --output_dir "$call")" "$OUT/tables"
touch "$GDC_PATIENT"
run_stage tables
assert_eq "$(arg_value --gdc_patient "$(last_py)")" "$GDC_PATIENT" 'GDC clinical file passed when present'
pass 'tables stage merges every shard phase table and adds the GDC file when present'

assert_eq "$(installs)" 1 'environment built once for all stages'
boot=$(cat "$FAKE_BOOTSTRAP_LOG")
assert_contains "$boot" 'pydicom>=2.4'
assert_contains "$boot" 'xlrd>=2.0'
[[ -f "$(find "$VENV_ROOT" -name .ready | head -n 1)" ]] || die 'no ready marker'
assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load stub-module'
pass 'venv: module constraints, prepare packages, built once under the lock and reused'

expect_fail_msg "unknown stage 'bogus'" bash "$JOB" bogus
pass 'unknown stage rejected'

printf 'All %d TCGA preparation job checks passed\n' "$PASSED"
