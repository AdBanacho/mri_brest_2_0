#!/usr/bin/env bash
# prepare_*.slurm Python bootstrap per architecture: the x86_64 login node loads plain Python (ML-bundle exists only
# for aarch64) and builds its venv without NumPy/PyTorch constraints; a GH200 node loads ML-bundle and still fails
# when the module brings neither package. An explicit module always wins.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

# uname -m under test control; a base Python without NumPy/PyTorch (pip show exits 1, as the real one does)
printf '#!/usr/bin/env bash\n[[ "$*" != -m ]] || { echo "$FAKE_ARCH"; exit 0; }\nexec "$(PATH=/usr/bin:/bin command -v uname)" "$@"\n' > "$TMP/bin/uname"
cat > "$TMP/bin/bare-python" <<'PY'
#!/usr/bin/env bash
set -euo pipefail
case "$*" in
  '-m pip show numpy torch') echo 'WARNING: Package(s) not found: numpy, torch' >&2; exit 1 ;;
  '-m venv '*) mkdir -p "${!#}/bin"; cp "$0" "${!#}/bin/python" ;;
  '-m pip install '*) [[ "$4" == --constraint && ! -s "$5" ]] || exit 5; echo install >> "$FAKE_BOOTSTRAP_LOG" ;;
  *) exec "${FAKE_BASE_PYTHON:?}" "$@" ;;
esac
PY
chmod +x "$TMP/bin/uname" "$TMP/bin/bare-python"
export BASE_PYTHON="$TMP/bin/bare-python" PYTHON_BIN="$TMP/bin/bare-python" LOG_DIR="$TMP/work/logs"
unset MODULES MODULE_NAME SYNAPSE || true

run_script() { # script arch -> one stage that needs the Python environment
  local out=$TMP/work/$1-$2
  export FAKE_ARCH=$2 VENV_ROOT=$TMP/envs-$1 OUT_ROOT=$out EXTERNAL_ROOT=$out
  rm -f -- "$FAKE_MODULE_LOG" "$FAKE_BOOTSTRAP_LOG"
  mkdir -p "$out/ispy2/meta" "$out/meta"
  touch "$out/selected_series.csv" "$out/selected_series_pilot.csv" "$out/tcga_dce_manifest.csv"
  case "$1" in
    external) DATASET=ispy2 STAGE=select bash "$ROOT/prepare_external.slurm" run ;;
    mama_mia) STAGE=convert bash "$ROOT/prepare_mama_mia.slurm" ;;
    ispy2) STAGE=download SLURM_JOB_ID=1 bash "$ROOT/prepare_ispy2.slurm" ;;
    tcga_breast) bash "$ROOT/prepare_tcga_breast.slurm" download ;;
  esac
}

for script in external mama_mia ispy2 tcga_breast; do
  run_script "$script" x86_64 > "$TMP/x86.out" 2>&1 || die "$script on x86_64: $(cat "$TMP/x86.out")"
  assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load Python/3.11.5'
  assert_not_contains "$(cat "$FAKE_MODULE_LOG")" 'ML-bundle'
  assert_eq "$(cat "$FAKE_BOOTSTRAP_LOG")" install "$script: environment built without constraints"
  expect_fail run_script "$script" aarch64
  assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load ML-bundle'
  [[ ! -e "$FAKE_BOOTSTRAP_LOG" ]] || die "$script on aarch64: installed without the module's NumPy/PyTorch"
  MODULES=my-module MODULE_NAME=my-module run_script "$script" x86_64 > "$TMP/x86.out" 2>&1 || die "$script: override"
  assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load my-module'
  pass "prepare_$script.slurm: Python/3.11.5 on x86_64, ML-bundle (strict) on aarch64, explicit module wins"
done

# pooled_features.slurm: radiomics needs no PyTorch and runs on x86_64 CPU nodes; the embeddings stay strict
mkdir -p "$TMP/pool/segmentation/unified" "$TMP/repo/models/sam" "$TMP/repo/pretrained_weights"
touch "$TMP/pool/phase_records.csv" "$TMP/pool/segmentation/unified/mask_manifest.csv" "$TMP/repo/models/sam/build_sam.py" "$TMP/repo/pretrained_weights/mri_foundation.pth"
features() { # stage arch
  rm -f -- "$FAKE_MODULE_LOG" "$FAKE_BOOTSTRAP_LOG"
  FAKE_ARCH=$2 STAGE=$1 POOLED_ROOT=$TMP/pool MRICORE_REPO=$TMP/repo VENV_ROOT=$TMP/envs-features-$2 PROJECT_ROOT=$ROOT bash "$ROOT/pooled_features.slurm" run
}
features merge x86_64 > "$TMP/x86.out" 2>&1 || die "radiomics on x86_64: $(cat "$TMP/x86.out")"
assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load Python/3.11.5'
expect_fail features merge aarch64
assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load ML-bundle'
expect_fail features mricore x86_64
pass 'pooled_features.slurm: radiomics on x86_64 without PyTorch; aarch64 and embeddings stay strict'
