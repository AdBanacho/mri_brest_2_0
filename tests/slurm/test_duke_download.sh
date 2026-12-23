#!/usr/bin/env bash
# pipeline.sh duke_download: a few series that cannot be downloaded go to the list of failures; every other failure stops.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
eval "$(sed -n '/^duke_download() {/,/^}/p' "$ROOT/pipeline.sh")"
DUKE_BATCHES=4 EXTERNAL_ROOT=$TMP/ext STATE_DIR=$TMP/state
say() { echo "$*"; }; cmdline() { echo "$*"; }; is_dry() { false; }; fail() { echo "STOP: $*"; exit 2; }
R=$EXTERNAL_ROOT/duke/download_manifests/download_shard0001.csv; mkdir -p "$(dirname "$R")"
cat > "$TMP/step" <<'S'
#!/usr/bin/env bash
sleep 0.02
if [[ -n "$ROWS" ]]; then { echo series_uid,status; for ((i = 0; i < ROWS; i++)); do echo "s$i,failed"; done; echo ok,downloaded; } > "$REPORT"; fi
exit "$CODE"
S
chmod +x "$TMP/step"; export REPORT=$R ROWS CODE
try() { ROWS=$1 CODE=$2; out=$(duke_download 1 100 "$TMP/step"); }
try 0 0 && assert_eq "$(grep -c WARNING <<< "$out")" 0 'success is silent'
try 5 1 || die 'five failed series of 100 stopped the batch'; assert_contains "$out" 'WARNING: 5 series'
try 6 1 && die 'more than 5% continued'; assert_contains "$out" 'STOP: 6 series'
try 0 1 && die 'an unexplained failure continued'
try '' 1 && die 'a crash continued on the report of an earlier run'; assert_contains "$out" 'STOP: step failed'
pass 'Duke batch: up to 5% failed downloads are reported and passed on; crashes, old reports and larger losses stop'
