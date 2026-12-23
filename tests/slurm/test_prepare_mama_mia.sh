#!/usr/bin/env bash
# prepare_mama_mia.slurm: stage selection, input/token preflight before any Python, env built once under
# the module constraints, argv of the stages (images of ISPY1/ISPY2/NACT only, never DUKE; phase records), and
# the Synapse token never written anywhere.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
JOB=$ROOT/prepare_mama_mia.slurm
installs() { grep -c '^install ' "$FAKE_BOOTSTRAP_LOG" 2>/dev/null || true; }

[[ "$(head -n 1 "$JOB")" == '#!/bin/bash -l' ]] || die 'job script must start with #!/bin/bash -l'
! grep -q $'\r' "$JOB" || die 'CRLF line endings in prepare_mama_mia.slurm'
grep -q '^set -euo pipefail$' "$JOB" || die 'missing set -euo pipefail'
pass 'login shell, strict mode, LF endings'

DATA="$TMP/data dir"
mkdir -p "$DATA/nifti"
touch "$DATA/boxes.xlsx"
export PYTHON_BIN="$TMP/bin/bootstrap-python" VENV_ROOT="$TMP/envs" OUT_ROOT="$TMP/work/mama mia"
export IMAGE_ROOT="$DATA/nifti" BOXES="$DATA/boxes.xlsx" METADATA="$DATA/absent.xlsx" MODULE_NAME=stub-module
unset SYNAPSE MY_TOKEN || true

expect_fail_msg 'unknown STAGE=everything' env STAGE=everything bash "$JOB"
expect_fail_msg '$SYNAPSE' env STAGE=fetch bash "$JOB"
expect_fail_msg "missing $DATA/missing" env STAGE=box-check IMAGE_ROOT="$DATA/missing" bash "$JOB"
expect_fail_msg 'MAMA-MIA DUKE images are not used' env STAGE=convert IMAGE_COLLECTIONS='DUKE ISPY2' bash "$JOB"
assert_eq "$(py_calls)" 0 'no Python before the preflight passes'
[[ ! -e "$VENV_ROOT" ]] || die 'environment built before the preflight passed'
pass 'unknown stage, missing token, missing Duke inputs and DUKE images fail before any Python runs'

TOKEN='syn-token-SECRET-123'
for run in 1 2; do
  env MY_TOKEN="$TOKEN" TOKEN_ENV=MY_TOKEN SLURM_JOB_ID=7 bash "$JOB" > "$TMP/job$run.out" 2>&1 \
    || die "job failed: $(cat "$TMP/job$run.out")"
done
assert_eq "$(installs)" 1 'environment built once'
boot=$(cat "$FAKE_BOOTSTRAP_LOG")
assert_contains "$boot" 'synapseclient>=4.4'
assert_contains "$boot" 'nibabel>=5.0'
assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load stub-module'
env_dir=$(dirname "$(find "$VENV_ROOT" -name .ready)")
assert_eq "$env_dir" "$VENV_ROOT/$(uname -m)/mama-mia-v1" 'venv location'
assert_eq "$(py_calls)" 6 'three stages per run'
pass 'env (pandas/nibabel/openpyxl/synapseclient under module constraints) built once and reused'

calls=$(ls "$FAKE_PY_LOG"/*.lines | sort | head -n 3)
fetch=$(sed -n 1p <<< "$calls"); convert=$(sed -n 2p <<< "$calls"); check=$(sed -n 3p <<< "$calls")
assert_eq "$(sed -n '1,3p' "$fetch" | tr '\n' ' ')" '-m mribreast.prepare.mama_mia mama-mia-fetch ' 'fetch entry point'
assert_eq "$(arg_value --source "$fetch")" synapse
assert_eq "$(arg_value --dest "$fetch")" "$OUT_ROOT/raw"
assert_eq "$(arg_values --parts 3 "$fetch")" 'tables masks images'
assert_eq "$(arg_values --collections 4 "$fetch")" 'DUKE ISPY1 ISPY2 NACT'   # tables + masks of all four
assert_eq "$(arg_values --image_collections 3 "$fetch")" 'ISPY1 ISPY2 NACT' 'images: never DUKE'
assert_eq "$(arg_values --collections 3 "$convert")" 'ISPY1 ISPY2 NACT' 'convert: the image collections'
assert_eq "$(arg_value --token_env "$fetch")" MY_TOKEN 'token passed by variable name only'
assert_eq "$(sed -n 3p "$convert")" mama-mia-convert
assert_eq "$(arg_value --table "$convert")" "$OUT_ROOT/raw/clinical_and_imaging_info.xlsx"
assert_eq "$(arg_value --images_root "$convert")" "$OUT_ROOT/raw/images"
assert_eq "$(arg_value --masks_root "$convert")" "$OUT_ROOT/raw/segmentations/expert"
assert_eq "$(arg_value --axcodes "$convert")" LPS
! grep -qx -- '--metadata_file' "$convert" || die 'absent digest passed to convert'
assert_eq "$(sed -n 3p "$check")" mama-mia-box-check
assert_eq "$(arg_value --image_root "$check")" "$DATA/nifti"
assert_eq "$(arg_value --annotation_boxes_file "$check")" "$DATA/boxes.xlsx"
assert_eq "$(arg_value --output_dir "$check")" "$OUT_ROOT/box_check"
assert_contains "$(cat "${check%.lines}.env")" 'PYTHONNOUSERSITE=1'
assert_contains "$(cat "${check%.lines}.env")" 'PYTHONPATH=src'
! grep -qx -- '--limit' "$fetch" || die '--limit passed without LIMIT'
pass 'fetch -> convert -> box-check with the expected paths and defaults'

if grep -rqF -- "$TOKEN" "$TMP" --exclude-dir=nothing 2>/dev/null; then die 'Synapse token written to disk'; fi
assert_not_contains "$(cat "$TMP/job1.out" "$TMP/job2.out")" "$TOKEN"
pass 'Synapse token never appears in argv, logs or files'

reset_py
touch "$DATA/digest.xlsx"
env STAGE=convert IMAGE_COLLECTIONS=NACT LIMIT=3 AXCODES=keep METADATA="$DATA/digest.xlsx" bash "$JOB" > "$TMP/smoke.out" 2>&1 \
  || die "convert smoke failed: $(cat "$TMP/smoke.out")"
assert_eq "$(py_calls)" 1 'only the convert stage ran (no token needed)'
call=$(last_py)
assert_eq "$(arg_value --collections "$call")" NACT
assert_eq "$(arg_value --limit "$call")" 3
assert_eq "$(arg_value --axcodes "$call")" keep
assert_eq "$(arg_value --metadata_file "$call")" "$DATA/digest.xlsx"
pass 'single stage with IMAGE_COLLECTIONS/LIMIT/AXCODES overrides and the Duke digest'

reset_py
mkdir -p "$OUT_ROOT/raw"; touch "$OUT_ROOT/raw/clinical_and_imaging_info.xlsx"
env STAGE=phases POOLED_ROOT="$TMP/work/pooled" TCGA_ROOT="$TMP/ext/tcga breast" METADATA="$DATA/digest.xlsx" \
  bash "$JOB" > "$TMP/phases.out" 2>&1 || die "phases failed: $(cat "$TMP/phases.out")"
assert_eq "$(py_calls)" 1 'one pooled-phases call, no token needed'
call=$(last_py)
assert_eq "$(sed -n '1,3p' "$call" | tr '\n' ' ')" '-m mribreast.prepare.phases pooled-phases ' 'phases entry point'
assert_eq "$(arg_value --out_dir "$call")" "$TMP/work/pooled"
assert_eq "$(arg_values --sources 3 "$call")" 'mama_mia tcga_breast duke'
assert_eq "$(arg_value --mama_study_table "$call")" "$OUT_ROOT/converted/study_table.csv"
assert_eq "$(arg_value --mama_table "$call")" "$OUT_ROOT/raw/clinical_and_imaging_info.xlsx" 'Duke fallback times'
assert_eq "$(arg_value --mama_cohort "$call")" "$OUT_ROOT/converted/cohort.csv" 'pooled MAMA-MIA cohort'
assert_eq "$(arg_value --tcga_cohort "$call")" "$TMP/ext/tcga breast/cohort.csv"
assert_eq "$(arg_value --duke_metadata_file "$call")" "$DATA/digest.xlsx"
assert_eq "$(arg_value --duke_image_root "$call")" "$DATA/nifti"
reset_py
env STAGE=phases PHASE_SOURCES=mama_mia POOLED_ROOT="$TMP/work/pooled" bash "$JOB" > /dev/null 2>&1 || die 'phases (mama_mia only) failed'
! grep -qx -- '--tcga_cohort' "$(last_py)" || die 'TCGA inputs passed although not a phase source'
expect_fail_msg 'unknown phase source' env STAGE=phases PHASE_SOURCES=ispy9 bash "$JOB"
pass 'phases: pooled-phases with the MAMA-MIA, TCGA and Duke inputs of PHASE_SOURCES'

printf 'All %d MAMA-MIA job checks passed\n' "$PASSED"
