#!/usr/bin/env bash
# pipeline.sh (one entry point for Helios) against fake sbatch/squeue/sacct/python/module: stage order of the plan,
# dependency wiring between stages, --from/--only, resume (queued jobs reused, finished outputs skipped), MAMA-MIA
# skipped without $SYNAPSE and the token never on a command line or in a job, and no login-node Python beyond the
# allowed steps (external-fetch; select/check/download only when downloads run on the login node), and the pooled_data
# stage (MAMA-MIA ISPY1/ISPY2/NACT fetch on the login node -> convert job; Duke full cohort with its own selection;
# phase-records job after both conversions and the TCGA cohort; never DUKE images from MAMA-MIA), and the pooled_seg
# stage (segment_mri_core.slurm STAGE=train/eval/predict chained after the phase records; resume from outputs), and
# the pooled_features stage (pooled_features.slurm: GPU embeddings, CPU radiomics array + assembly after the masks).
#
# The pipeline runs in a mirror of the project (scripts, configs, fields.tsv) whose Helios scratch path is replaced
# by a temporary directory, so the real campaign configs, submit.sh, prepare_external.slurm, segment_mri_core.slurm
# and the controller run unmodified and nothing is written outside $TMP.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
for f in sbatch squeue sacct scancel; do cp "$SLURM_TEST_DIR/fakes_prepare/$f" "$TMP/bin/$f"; done
chmod +x "$TMP/bin/"*

HELIOS_SCRATCH=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
P="$TMP/proj dir"
SCR=$TMP/scratch
EXTR=$SCR/external
mkdir -p "$P/src/mribreast/config" "$P/configs"
cp "$ROOT"/pipeline.sh "$ROOT"/run_experiment.sh "$ROOT"/run_experiment.slurm "$ROOT"/prepare_external.slurm \
  "$ROOT"/segment_mri_core.slurm "$ROOT"/run_mricore_embed.slurm "$ROOT"/prepare_mama_mia.slurm \
  "$ROOT"/pooled_features.slurm "$P/"
cp -r "$ROOT/configs/campaign" "$ROOT/configs/datasets" "$ROOT/configs/targets" "$ROOT/configs/pooled" "$ROOT/configs/oncotype_two" "$P/configs/"
mkdir -p "$P/docs/article"; printf '# Analysis plan: DRAFT\n' > "$P/docs/article/analysis-plan-pooled.md"
cp "$ROOT/configs/duke_2d_mri_core_mask.conf" "$P/configs/"
cp "$ROOT/src/mribreast/config/fields.tsv" "$P/src/mribreast/config/"
grep -rl "$HELIOS_SCRATCH" "$P" | while IFS= read -r f; do sed -i "s#$HELIOS_SCRATCH#$SCR#g" "$f"; done
grep -rq "$HELIOS_SCRATCH" "$P" && die 'mirror still holds the Helios scratch path'
PIPE=$P/pipeline.sh
JOBS=$SCR/pipeline/jobs.tsv
REPO=$TMP/mri_foundation

export BASE_PYTHON="$TMP/bin/bootstrap-python" MODULES=stub-module MRI_FOUNDATION_REPO=$REPO
export PYTHON_BIN="$TMP/bin/bootstrap-python" MODULE_NAME=stub-module   # prepare_mama_mia.slurm (login-node fetch)
export CAMPAIGN_RUNS='A03 B01 C02'   # one run per dependency kind: embeddings, plain, segmentation masks
export TARGETS_RUNS='T01 T03'           # one tabular run + the image run (skipped: FULL_COHORT_IMAGES unset)
export FAKE_SQUEUE_ACTIVE=$TMP/active FAKE_SACCT_STATES=$TMP/sacct FAKE_SQUEUE_NEVER=$TMP/never FAKE_CANCELLED=$TMP/cancelled
unset SYNAPSE COMPUTE_INTERNET EXTERNAL_ROOT STATE_DIR ACCOUNT PARTITION SUBSET DATASET STAGE FROM_STAGE TMUX STY \
  FULL_COHORT_IMAGES POOLED_ROOT MAMA_ROOT POOLED_DUKE_FULL SELECTION AFTER \
  POOLED_FEATURES_ROOT RADIOMICS_SHARDS PHASE_RULE POOLED_TIERS POOLED_RUNS POOLED_FINAL MEDICALNET_WEIGHTS \
  POOLED_GATE_DECISION POOLED_ACCEPT_GS_INCOMPLETE || true
: > "$FAKE_SQUEUE_ACTIVE"; : > "$FAKE_SACCT_STATES"

nsub() { cat "$FAKE_SBATCH_LOG.count" 2>/dev/null || echo 0; }
job_of() { awk -F'\t' -v u="$1" '$2 == u {id = $3} END {print id}' "$JOBS"; }
dep_of() { sed -n 's/^--dependency=//p' "$FAKE_SBATCH_LOG.job$1"; }
py_steps() { local f; for f in "$FAKE_PY_LOG"/*.lines; do [[ -f "$f" ]] && printf '%s %s\n' "$(sed -n 2p "$f")" "$(sed -n 3p "$f")"; done; true; }
stage_headers() { sed -n 's/^== \([a-z_]*\):.*/\1/p' <<< "$1" | tr '\n' ' '; }
mark_fetched() { # write meta/FETCHED.csv with every listed file present (what a finished external-fetch leaves)
  mkdir -p "$EXTR/$1/meta"
  awk -F, 'NR == 1 {print "file,source_url,auth,status,detail,sha256,bytes,date"; next} {print $1 ",x,none,present,,,,"}' \
    "$P/configs/datasets/$1.files.csv" > "$EXTR/$1/meta/FETCHED.csv"
}
DUKE_BOOKS=(Clinical_and_Other_Features.xlsx Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx Imaging_Features.xlsx Annotation_Boxes.xlsx)

# Oncotype screening v2 (mricore, campaign, extcheck) runs on request only: the full chain is tested by naming every stage.
ALL=env,fetch,duke,mricore,warmup,campaign,targets,external,pooled_data,pooled_seg,pooled_features,pooled,extcheck

# --------------------------------------------------------------------------------------------- plan: nothing changes
out=$(bash "$PIPE" plan)
assert_eq "$(stage_headers "$out")" 'env fetch duke external pooled_data pooled_seg pooled_features pooled ' 'default stages'
assert_contains "$out" 'left out (on request only, with --only): mricore warmup campaign targets extcheck'
assert_not_contains "$out" 'BLOCKED (nothing was started)'   # the MRI-CORE stage of the campaign is not selected
assert_not_contains "$out" '@campaign.'
out=$(bash "$PIPE" plan --only campaign); assert_contains "$out" 'the full Oncotype campaigns were decided against'
for s in mricore warmup campaign targets extcheck; do
  expect_fail_msg 'the full Oncotype campaigns were decided against' bash "$PIPE" submit --only "$s"
done
expect_fail_msg 'was decided against' bash "$P/configs/campaign/submit.sh" A01
expect_fail_msg 'was decided against' bash "$P/configs/targets/submit.sh" T01
assert_eq "$(nsub)" 0 'the Oncotype campaigns start nothing without ONCOTYPE_V2=1'
export ONCOTYPE_V2=1     # the wiring of the full campaigns is still tested

# CPU jobs need a CPU grant: said before any download, not by sbatch after it
for acc in '' plgx-gpu-gh200; do
  out=$(ACCOUNT=$acc SYNAPSE=tok-SECRET bash "$PIPE" submit --only duke,external,pooled_data --datasets duke,tcga_breast)
  assert_eq "$(grep -c 'BLOCKED: .*needs a CPU grant in ACCOUNT' <<< "$out")" 3 "duke, external and pooled data wait for a CPU grant ('$acc')"
  assert_eq "$(nsub) $(py_steps | wc -l | tr -d ' ')" '0 0' 'nothing downloaded or submitted without a CPU grant'
done
out=$(bash "$PIPE" plan --only duke); assert_contains "$out" 'needs a CPU grant in ACCOUNT'; assert_contains "$out" 'STAGE=download'
out=$(CPU_ON_GPU=1 SYNAPSE=tok-SECRET bash "$PIPE" plan --only duke,external,pooled_data --datasets duke,tcga_breast)
assert_not_contains "$out" 'needs a CPU grant'; assert_not_contains "$out" 'tok-SECRET'
assert_contains "$out" 'WORKERS=40'; assert_contains "$out" '--gres=gpu:1'
assert_eq "$(nsub)" 0 'plan submits nothing'
expect_fail_msg 'a download never holds a GPU' env CPU_ON_GPU=1 COMPUTE_INTERNET=1 bash "$PIPE" plan --only duke
( cp -r "$P" "$TMP/packed"; cd "$TMP/packed"
  export CPU_ON_GPU=1 STATE_DIR="$TMP/packed-state" POOLED_LEDGER="$TMP/packed-ledger.tsv" FAKE_SBATCH_LOG="$TMP/packed-sbatch" FAKE_PY_LOG="$TMP/packed-py"
  mkdir -p "$FAKE_PY_LOG"
  export EXTERNAL_ROOT="$TMP/packed-ext" LOG_DIR="$TMP/packed-logs"
  mkdir -p "$EXTERNAL_ROOT/tcga_breast/meta"
  touch "$EXTERNAL_ROOT/tcga_breast/download_list.csv"
  bash pipeline.sh submit --only external --datasets tcga_breast ) > "$TMP/packed.out" 2>&1 || die "packed submit: $(cat "$TMP/packed.out")"
assert_eq "$(cut -f2,3,5,6 "$TMP/packed-ledger.tsv" | tr '\t\n' '  ')" 'pack ext.tcga_breast.convert 1 1 pack ext.tcga_breast.cohort 1 1 ' 'packed jobs are in the GPU ledger'
rm -rf -- "$TMP"/packed* "${SCR:?}"        # the submit above made its log and venv folders there
pass 'CPU_ON_GPU=1: no CPU grant needed, jobs with one GPU, booked in the ledger'
export ACCOUNT=plgx-cpu
assert_not_contains "$(bash "$PIPE" plan --only duke)" 'needs a CPU grant'
out=$(bash "$PIPE" plan --only fetch,external,pooled_data --datasets duke,tcga_breast)
assert_contains "$out" 'DATASET=ispy2'                                        # clinical table of paper A
assert_not_contains "$out" 'DATASET=ispy2 STAGE='                             # tables only, no images
assert_not_contains "$(bash "$PIPE" plan --only fetch --datasets duke,tcga_breast)" 'DATASET=ispy2'
pass 'CPU jobs: a CPU grant is asked for before any download; pooled data fetches the I-SPY2 clinical table'
out=$(bash "$PIPE" plan --only "$ALL")
assert_not_contains "$out" 'left out (on request only'
assert_eq "$(stage_headers "$out")" 'env fetch duke mricore warmup campaign targets external pooled_data pooled_seg pooled_features pooled extcheck ' 'stage order'
assert_contains "$out" 'T01_tabular_clinical'
assert_contains "$out" 'T03_image_reference: skipped (needs the full-cohort Duke images'
assert_contains "$out" 'mama_mia: skipped: $SYNAPSE is not set'
assert_contains "$out" 'BLOCKED (nothing was started)'
assert_contains "$out" 'MRI-CORE checkpoint missing'
assert_contains "$out" "git clone --depth 1 https://github.com/mazurowski-lab/mri_foundation.git"
assert_contains "$out" "would run: clone_mri_foundation $REPO"
assert_contains "$out" 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth'
assert_contains "$out" 'DATASET=duke STAGE=download'                          # COMPUTE_INTERNET=0: login node
assert_contains "$out" '--after=afterany:@duke.convert'
assert_contains "$out" '--prepare'
assert_contains "$out" 'C02_2d_mricore_roi_crop'
assert_contains "$out" 'afterok:@warmup,afterok:@mricore.seg'
assert_contains "$out" 'external_cohort_file'
assert_contains "$out" 'afterany:@campaign.validate.B01_models'
assert_contains "$out" 'tcga_breast: after cohort job @ext.tcga_breast.cohort'
assert_contains "$out" 'SKIPPED: MAMA-MIA images need $SYNAPSE'
assert_contains "$out" 'WAITING: gate G-S not evaluated'
assert_contains "$out" 'Nothing was changed.'
[[ "$(nsub)" == 0 && "$(py_calls)" == 0 ]] || die 'plan submitted or ran Python'
[[ ! -e "$SCR" && ! -e "$P/data" && ! -e "$REPO" ]] || die 'plan wrote files'
expect_fail_msg 'BLOCKED' bash "$PIPE" submit --only "$ALL"
[[ "$(nsub)" == 0 && "$(py_calls)" == 0 && ! -e "$SCR" ]] || die 'a blocked submit started something'
pass 'plan: 13 stages in order, nothing submitted/run/written; a missing MRI-CORE checkpoint blocks submit up front'

expect_fail_msg 'unknown command' bash "$PIPE" go
expect_fail_msg '--from and --only cannot be combined' bash "$PIPE" plan --from duke --only env
expect_fail_msg "unknown stage 'train'" bash "$PIPE" plan --only train
expect_fail_msg "unknown dataset 'ispy1'" bash "$PIPE" plan --datasets ispy1
expect_fail_msg 'COMPUTE_INTERNET must be 0 or 1' env COMPUTE_INTERNET=2 bash "$PIPE" plan
out=$(bash "$PIPE" plan --from campaign)
assert_eq "$(stage_headers "$out")" 'campaign external pooled_data pooled_seg pooled_features pooled ' '--from campaign names it'
out=$(bash "$PIPE" plan --from duke)
assert_eq "$(stage_headers "$out")" 'duke external pooled_data pooled_seg pooled_features pooled ' '--from duke'
expect_fail_msg 'POOLED_DUKE_FULL must be 0 or 1' env POOLED_DUKE_FULL=2 bash "$PIPE" plan
out=$(bash "$PIPE" plan --only env,extcheck)
assert_eq "$(stage_headers "$out")" 'env extcheck ' '--only'
pass 'argument checks; --from and --only select stages'

# --------------------------------------------------------------------------------------------- full submission
mkdir -p "$REPO/models/sam" "$REPO/pretrained_weights" "$EXTR/duke/meta" "$EXTR/ispy2/meta" "$EXTR/tcga_breast/meta"
touch "$REPO/models/sam/__init__.py" "$REPO/pretrained_weights/mri_foundation.pth" "$REPO/pretrained_weights/sam_vit_b_01ec64.pth"
for b in "${DUKE_BOOKS[@]}"; do touch "$EXTR/duke/meta/$b"; done
out=$(COMPUTE_INTERNET=1 bash "$PIPE" submit --only "$ALL")
assert_eq "$(py_steps | sort | uniq -c | awk '{print $1, $3}' | tr '\n' ' ')" '3 external-fetch ' 'login-node Python: fetch only'
for b in "${DUKE_BOOKS[@]}"; do [[ -e "$P/data/duke/$b" ]] || die "data/duke/$b not linked"; done
[[ -d "$P/data/duke/nifti" ]] || die 'data/duke/nifti not linked'
convert=$(job_of duke.convert) embed=$(job_of mricore.embed) seg=$(job_of mricore.seg) warm=$(job_of warmup)
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$convert")" 'STAGE=convert'
assert_eq "$(dep_of "$embed")" "afterany:$convert" 'embeddings after the Duke conversion'
assert_eq "$(dep_of "$seg")" "afterany:$convert" 'segmentation after the Duke conversion'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$embed")" 'run_mricore_embed.slurm'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$embed")" "OUTPUT=$P/data/duke/mricore_v2/mricore_embeddings.csv"   # base.conf, not v1's
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$seg")" '--gres=gpu:1'
assert_eq "$(dep_of "$warm")" "afterany:$convert" 'warm-up after the Duke conversion'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$warm")" '--prepare'
assert_eq "$(dep_of "$(job_of campaign.train.B01_models)")" "afterok:$warm" 'B01 after warm-up'
assert_eq "$(dep_of "$(job_of campaign.train.A03_tabular_rich)")" "afterok:$warm,afterok:$embed" 'A03 after warm-up + embeddings'
assert_eq "$(dep_of "$(job_of campaign.train.C02_2d_mricore_roi_crop)")" "afterok:$warm,afterok:$seg" 'C02 after warm-up + masks'
b01v=$(job_of campaign.validate.B01_models)
assert_eq "$(dep_of "$b01v")" "afterok:$(job_of campaign.train.B01_models)" 'validate after train'
assert_contains "$(dep_of "$(job_of campaign.summarize)")" "afterany:"
ispy=$(job_of ext.ispy2.cohort) tcga=$(job_of ext.tcga_breast.cohort)
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$ispy")" 'STAGE=cohort'
ext=$(job_of extcheck.B01_models_mri_model=densenet121) ext11=$(job_of extcheck.B11_lambda)   # base.conf EXTCHECK_RUNS
assert_eq "$(dep_of "$ext")" "afterany:$b01v,afterany:$ispy:$tcga" 'external check after B01 validation and both cohorts'
assert_eq "$(dep_of "$ext11")" "afterany:$ispy:$tcga" 'B11 (not in CAMPAIGN_RUNS here): after both cohorts only'
assert_eq "$(dep_of "$(job_of final.summarize)")" "afterany:$ext:$ext11:$(job_of campaign.summarize)" 'final summary after the checks'
t01=$(job_of targets.train.T01_tabular_clinical)
assert_eq "$(dep_of "$t01")" "afterok:$warm" 'targets T01 after warm-up'
assert_eq "$(dep_of "$(job_of targets.validate.T01_tabular_clinical)")" "afterok:$t01" 'targets validate after train'
assert_eq "$(dep_of "$(job_of targets.summarize)")" "afterany:$(job_of targets.validate.T01_tabular_clinical)" 'targets summary'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$t01")" 'targets_v1/slurm'   # its own roots, never campaign_v2
[[ -z "$(job_of targets.train.T03_image_reference)" ]] || die 'T03 submitted without FULL_COHORT_IMAGES=1'
cfg="$SCR/pipeline/configs/extcheck-B01_models_mri_model=densenet121.conf"
assert_contains "$(cat "$cfg")" "VALIDATE_GRID[external_cohort_file]=$EXTR/ispy2/cohort.csv\\|$EXTR/tcga_breast/cohort.csv"
assert_contains "$(cat "$cfg")" 'TRAIN[mri_model]=densenet121'
assert_contains "$(cat "$SCR/pipeline/configs/warmup.conf")" 'MAX_JOBS=1'
snap=$(grep -l -- '--validate' "$FAKE_SBATCH_LOG.job$ext" >/dev/null && sed -n '/^--snapshot$/{n;p;}' "$FAKE_SBATCH_LOG.job$ext")
assert_contains "$(cat "$snap")" "[external_cohort_file]=\"$EXTR/ispy2/cohort.csv|$EXTR/tcga_breast/cohort.csv\""
assert_contains "$(cat "$snap")" "[clinical_features_file]=\"$(native "$(realpath -m -- "$P/data/duke/Clinical_and_Other_Features.xlsx")")\""   # snapshots resolve links
assert_eq "$(sort -u "$FAKE_SBATCH_LOG.env")" 'SYNAPSE=unset' 'no token in any job environment'
assert_eq "$(nsub)" 30 'jobs: duke 4, MRI-CORE 2, warm-up 1, campaign 7, targets 3, external 10, checks 2, summary 1'
assert_contains "$out" 'mama_mia: SKIPPED'
ledger=$P/runs/pooled/ledger.tsv
grep -Pq "\toncotype\tB01_models\t$(job_of campaign.train.B01_models)\t1\t4.50\t" "$ledger" || die "B01 (3 rows) not in the GPU ledger: $(cat "$ledger")"
grep -Pq "\toncotype\tT01_tabular_clinical\t$t01\t1\t" "$ledger" || die 'T01 not in the GPU ledger'
pass 'submit: every stage wired by Slurm dependencies; links, generated configs and snapshot paths are absolute'

# --------------------------------------------------------------------------------------------- resume
mark_fetched duke; mark_fetched ispy2; mark_fetched tcga_breast
cut -f3 "$JOBS" > "$FAKE_SQUEUE_ACTIVE"          # everything still queued
reset_py; before=$(nsub)
out=$(COMPUTE_INTERNET=1 bash "$PIPE" submit --only "$ALL")
assert_eq "$(nsub)" "$before" 'queued jobs are not submitted again'
assert_eq "$(py_calls)" 0 'nothing to fetch'
assert_contains "$out" "queued: convert job $convert"
assert_contains "$out" "queued: summarize job $(job_of campaign.summarize)"
assert_contains "$out" "queued: summarize job $(job_of targets.summarize)"
assert_contains "$out" "final summarize queued"
pass 'resume while jobs are queued: nothing is submitted twice, fetched files are not fetched again'

: > "$FAKE_SQUEUE_ACTIVE"                         # everything finished: outputs present
mkdir -p "$P/data/duke/nifti/_conversion" "$P/data/duke/mricore_v2" "$SCR/segmentation/mri_core_v2" \
  "$SCR/campaign_v2/checkpoints/_prepare/tr-x" "$P/runs/campaign_v2/summary" "$P/runs/targets_v1/summary/targets"
touch "$P/runs/targets_v1/summary/targets/target_summary.csv"
echo 'series_uid,status' > "$P/data/duke/nifti/_conversion/conversion_report.csv"
touch "$P/data/duke/mricore_v2/mricore_embeddings.csv" "$SCR/segmentation/mri_core_v2/mask_manifest.csv" \
  "$SCR/campaign_v2/checkpoints/_prepare/tr-x/prepare_manifest.json" "$P/runs/campaign_v2/summary/ranked_configurations.csv"
for ds in ispy2 tcga_breast; do
  echo 'patient_id' > "$EXTR/$ds/cohort.csv"
  d="$P/runs/campaign_v2/validation/tr-x/ext-$ds-0123abcd"; mkdir -p "$d"; touch "$d/COMPLETE"
  printf '{\n  "experiment_id": "B01_models",\n  "fusion_alpha": 0.5,\n  "mri_model": "densenet121"\n}\n' > "$d/validation_config.json"
  d="$P/runs/campaign_v2/validation/tr-y/ext-$ds-4567cdef"; mkdir -p "$d"; touch "$d/COMPLETE"
  printf '{\n  "experiment_id": "B11_lambda",\n  "fusion_alpha": 0.5\n}\n' > "$d/validation_config.json"
done
out=$(COMPUTE_INTERNET=1 bash "$PIPE" submit --only "$ALL")
assert_eq "$(nsub)" "$before" 'finished stages are skipped'
assert_eq "$(py_calls)" 0 'no Python when everything is done'
assert_contains "$out" 'done: '
assert_contains "$out" 'targets/target_summary.csv (--only targets --force resubmits)'
assert_contains "$out" 'B01_models:mri_model=densenet121 on ispy2: done'
assert_contains "$out" 'nothing to check'
pass 'resume after completion: every stage is skipped from its outputs'

out=$(COMPUTE_INTERNET=1 bash "$PIPE" submit --runs B01:mri_model=resnet18 --only extcheck)
ext2=$(job_of extcheck.B01_mri_model=resnet18)
assert_eq "$(dep_of "$ext2")" '' 'finished cohorts and validations need no dependency'
cfg="$SCR/pipeline/configs/extcheck-B01_mri_model=resnet18.conf"
assert_contains "$(cat "$cfg")" 'TRAIN[mri_model]=resnet18'
assert_contains "$(cat "$cfg")" 'VALIDATE_GRID[external_cohort_file]='
assert_eq "$(dep_of "$(job_of final.summarize)")" "afterany:$ext2" 'final summary after the new check'
expect_fail_msg "must name exactly one run file" bash "$PIPE" plan --only extcheck --runs B
pass '--runs: another training checked against the finished cohorts, then summarized; ambiguous run names fail'

# --------------------------------------------------------------------------------------------- the two appendix runs
TWO=$P/configs/oncotype_two/submit.sh; unset ONCOTYPE_V2; before=$(nsub); mv "$ledger" "$TMP/ledger.full"
mv "$P/data/duke/nifti/_conversion" "$TMP/_conversion"; mkdir "$P/data/duke/nifti/_conversion"
expect_fail_msg 'no converter sidecars' bash "$TWO"
assert_contains "$(bash "$TWO" --dry-run)" 'a submit would be BLOCKED'
touch "$P/data/duke/nifti/_conversion/1.2.3.json"
assert_not_contains "$(bash "$TWO" --dry-run)" 'BLOCKED'
mkdir -p "$(dirname "$ledger")"; printf 't\ttrain\tx\t9\t1\t329\topen\t0\n' > "$ledger"
expect_fail_msg 'GPU budget' bash "$TWO"; rm "$ledger"
assert_eq "$(nsub)" "$before" 'nothing submitted while blocked'
out=$(bash "$TWO"); assert_eq "$(($(nsub) - before))" 4 'two trainings, two validations'
for r in B01_models:1.5 A01_tabular_clinical:0.2; do
  id=$(awk -F'\t' -v n="${r%%:*}" '$2 == "oncotype" && $3 == n {print $4 " " $5 " " $6}' "$ledger"); read -r id g h <<< "$id"
  assert_eq "$g $h" "1 ${r##*:}" "${r%%:*} in the GPU ledger"
  job=$(cat "$FAKE_SBATCH_LOG.job$id"); assert_contains "$job" 'campaign_v2/slurm'; assert_contains "$job" '--array=0-0'
done
assert_contains "$(bash "$TWO")" 'already submitted'; assert_eq "$(($(nsub) - before))" 4 'not submitted twice'
rm -r "$P/data/duke/nifti/_conversion"; mv "$TMP/_conversion" "$P/data/duke/nifti/_conversion"; mv "$TMP/ledger.full" "$ledger"
export ONCOTYPE_V2=1
pass 'the two appendix runs: need the new Duke conversion, one row each, in the GPU ledger, once'

# --------------------------------------------------------------------------------------------- status (read-only)
echo "$(job_of campaign.train.C02_2d_mricore_roi_crop) FAILED" > "$FAKE_SACCT_STATES"
listing=$(tree_listing "$TMP/scratch"; tree_listing "$P")
out=$(bash "$PIPE" status)
assert_eq "$(tree_listing "$TMP/scratch"; tree_listing "$P")" "$listing" 'status wrote something'
assert_contains "$out" 'meta/FETCHED.csv: complete'
assert_contains "$out" 'train.C02_2d_mricore_roi_crop'
assert_contains "$out" 'FAILED'
assert_contains "$out" 'cohort.csv: 0 studies'
assert_contains "$out" '2 complete external evaluations'   # B01 + B11 (EXTCHECK_RUNS)
assert_contains "$out" 'target_summary.csv present'
pass 'status: read-only report from outputs, the job record and sacct (failed jobs listed)'

# --------------------------------------------------------------------------------------------- one stage again
rm "$EXTR/ispy2/cohort.csv"; before=$(nsub)
out=$(COMPUTE_INTERNET=1 bash "$PIPE" submit --only external --datasets ispy2)
assert_eq "$(stage_headers "$out")" 'external ' '--only external'
assert_eq "$(($(nsub) - before))" 5 'only the I-SPY2 chain (select, check, download, convert, cohort)'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$(job_of ext.ispy2.cohort)")" 'STAGE=cohort'
pass '--only external --datasets ispy2 resubmits just that chain'

# Duke with downloads on the login node (COMPUTE_INTERNET=0, the default)
rm -rf "$P/data/duke/nifti"; mkdir -p "$P/data/duke/nifti"
expect_fail_msg 'is not a link to' bash "$PIPE" submit --only duke
assert_contains "$(cat "$TMP/failure.out")" 'do not delete it'
rm -rf "$P/data/duke/nifti"; mkdir -p "$TMP/old store"; touch "$TMP/old store/1.nii.gz"
if ln -s "$TMP/old store" "$P/data/duke/nifti" 2>/dev/null && [[ -L "$P/data/duke/nifti" ]]; then   # Git Bash may copy instead
  expect_fail_msg "rm '$P/data/duke/nifti'" bash "$PIPE" submit --only duke      # names the link ...
  assert_not_contains "$(cat "$TMP/failure.out")" "rm '$TMP/old store"           # ... never its target
  [[ -f "$TMP/old store/1.nii.gz" ]] || die 'old image store changed'
fi
rm -rf "$P/data/duke/nifti" "$EXTR/duke/nifti"; touch "$EXTR/duke/download_list.csv"   # (on Linux the report sat behind the link)
reset_py; before=$(nsub)
out=$(bash "$PIPE" submit --only duke)
assert_eq "$(py_steps | awk '{print $2}' | tr '\n' ' ')" 'external-select external-check external-download ' 'login-node download steps'
assert_eq "$(($(nsub) - before))" 1 'only the conversion is queued'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$(job_of duke.convert)")" 'STAGE=convert'
assert_contains "$out" 'NOTE: downloads run on this login node'
pass 'Duke: an unmanaged data/duke/nifti is refused; COMPUTE_INTERNET=0 downloads on the login node, then queues convert'
if [[ -L "$P/data/duke/nifti" ]]; then   # the job stopped before its report existed: the pipeline's own link is accepted
  : > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
  out=$(bash "$PIPE" submit --only duke) || die "resume refused its own link: $out"
  assert_eq "$(($(nsub) - before))" 1 'the conversion is queued again'
fi
pass 'Duke: an interrupted download or conversion resumes through the existing link'

# --------------------------------------------------------------------------------------------- MAMA-MIA and the token
reset_py; before=$(nsub)
out=$(bash "$PIPE" submit --only fetch,external --datasets mama_mia)
assert_contains "$out" 'mama_mia: skipped'
assert_eq "$(py_calls)/$(($(nsub) - before))" 0/0 'without $SYNAPSE nothing of MAMA-MIA runs'
mkdir -p "$EXTR/mama_mia/meta"; touch "$EXTR/mama_mia/download_list.csv"
out=$(SYNAPSE=tok-SECRET COMPUTE_INTERNET=1 bash "$PIPE" submit --only fetch,external --datasets mama_mia)
assert_eq "$(py_steps | awk '{print $2}' | tr '\n' ' ')" 'external-fetch external-select external-check external-download ' 'MAMA-MIA: fetch + download steps on the login node'
assert_eq "$(($(nsub) - before))" 2 'convert + cohort queued'
assert_eq "$(sort -u "$FAKE_SBATCH_LOG.env")" 'SYNAPSE=unset' 'token reached a job'
assert_not_contains "$out" 'tok-SECRET'
assert_not_contains "$(cat "$FAKE_SBATCH_LOG.all" "$FAKE_PY_LOG"/*.lines "$JOBS" "$SCR"/pipeline/configs/*)" 'tok-SECRET'
pass 'MAMA-MIA: skipped without $SYNAPSE; with it the token is only in the login-node environment, never an argument or a job'

# --------------------------------------------------------------------------------------------- pooled_data (P2)
POOL=$SCR/pooled MAMA=$SCR/mama_mia
out=$(bash "$PIPE" submit --only pooled_data)
assert_contains "$out" 'tcga_breast: cohort.csv present'
assert_contains "$out" 'SKIPPED: MAMA-MIA images need $SYNAPSE'
before=$(nsub); reset_py
out=$(bash "$PIPE" plan --only pooled_data)
[[ "$(nsub)" == "$before" && "$(py_calls)" == 0 && ! -e "$POOL" && ! -e "$MAMA" ]] || die 'pooled_data plan changed something'

# COMPUTE_INTERNET=0 (default): MAMA-MIA fetch and the Duke full-cohort download run here, then three CPU jobs
# Duke in batches: each download leaves one series; the convert job (stand-in: at submission) deletes it and signs off.
DL=$EXTR/duke/download RUN=$EXTR/duke/nifti/_conversion/conversion_run.txt
cat > "$TMP/bin/python-dicom" <<HOOK
#!/usr/bin/env bash
[[ "\$*" != *external-download*duke* ]] || mkdir -p "$DL/1.2.\$RANDOM"
exec "$TMP/bin/python" "\$@"
HOOK
mv "$TMP/bin/sbatch" "$TMP/bin/sbatch-plain"
cat > "$TMP/bin/sbatch" <<HOOK
#!/usr/bin/env bash
id=\$("$TMP/bin/sbatch-plain" "\$@") || exit 1
if [[ "\$*" == *STAGE=convert,DATASET=duke* && ! -e "$TMP/convert-dies" ]]; then
  mkdir -p "$(dirname "$RUN")"; echo "\$id" > "$RUN"
  [[ -e "$TMP/convert-fails" ]] || rm -rf "$DL"
fi
echo "\$id"
HOOK
chmod +x "$TMP/bin/python-dicom" "$TMP/bin/sbatch"
export FAKE_BASE_PYTHON=$TMP/bin/python-dicom PIPELINE_POLL=0
touch "$TMP/convert-dies"; rm -rf "$DL"
expect_fail_msg 'ended before it finished' env SYNAPSE=tok-SECRET bash "$PIPE" submit --only pooled_data
rm "$TMP/convert-dies"; touch "$TMP/convert-fails"
expect_fail_msg 'more than 5% of a Duke batch failed' env SYNAPSE=tok-SECRET bash "$PIPE" submit --only pooled_data
rm -rf "$TMP/convert-fails" "$DL"; reset_py
[[ -z "$(job_of pooled.phases)" ]] || die 'phase records queued after a failed Duke batch'
pass 'Duke batches: a conversion that dies or mostly fails stops the pipeline before the next download'

before=$(nsub)
out=$(SYNAPSE=tok-SECRET bash "$PIPE" submit --only pooled_data)
assert_eq "$(py_steps | awk '{print $2}' | tr '\n' ' ')" 'mama-mia-fetch external-select external-check external-download external-download external-download external-download ' 'pooled_data login-node steps'
shards=; for f in $(grep -l '^external-download$' "$FAKE_PY_LOG"/*.lines); do shards+="$(arg_value --shard "$f")/$(arg_value --num_shards "$f") "; done
assert_eq "$shards" '0/4 1/4 2/4 3/4 ' 'every batch once'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$(job_of pooled.duke.convert)")" 'PURGE_DICOM=1'
fetch=$(grep -l '^mama-mia-fetch$' "$FAKE_PY_LOG"/*.lines)
assert_eq "$(arg_values --image_collections 3 "$fetch")" 'ISPY1 ISPY2 NACT' 'MAMA-MIA images: ISPY1/ISPY2/NACT'
assert_eq "$(arg_value --dest "$fetch")" "$MAMA/raw"
assert_eq "$(arg_value --token_env "$fetch")" SYNAPSE 'token by variable name only'
select=$(grep -l '^external-select$' "$FAKE_PY_LOG"/*.lines)
assert_eq "$(arg_value --selection "$select")" "$P/configs/datasets/duke_full.selection.csv" 'Duke full-cohort selection'
assert_eq "$(($(nsub) - before))" 6 'jobs: MAMA-MIA convert, four Duke batches, phase records'
mconv=$(job_of pooled.mama.convert) dconv=$(job_of pooled.duke.convert) phj=$(job_of pooled.phases)
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$mconv")" 'STAGE=convert'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$mconv")" 'IMAGE_COLLECTIONS=ISPY1 ISPY2 NACT'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$mconv")" 'prepare_mama_mia.slurm'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$dconv")" "SELECTION=$P/configs/datasets/duke_full.selection.csv"
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$dconv")" 'STAGE=convert'
assert_eq "$(dep_of "$phj")" "afterany:$mconv,afterany:$dconv" 'phase records after both conversions'
job=$(cat "$FAKE_SBATCH_LOG.job$phj")
assert_contains "$job" 'STAGE=phases'
assert_contains "$job" "POOLED_ROOT=$POOL"
assert_contains "$job" "TCGA_ROOT=$EXTR/tcga_breast"
assert_contains "$job" "METADATA=$EXTR/duke/meta/Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx"
assert_contains "$job" 'PHASE_SOURCES=mama_mia tcga_breast duke'
assert_not_contains "$(cat "$FAKE_SBATCH_LOG.all")" 'IMAGE_COLLECTIONS=DUKE'
assert_eq "$(sort -u "$FAKE_SBATCH_LOG.env")" 'SYNAPSE=unset' 'token reached a pooled job'
assert_not_contains "$out" 'tok-SECRET'
assert_not_contains "$(cat "$FAKE_SBATCH_LOG.all" "$FAKE_PY_LOG"/*.lines "$JOBS")" 'tok-SECRET'
pass 'pooled_data: MAMA-MIA (no DUKE images) and Duke full cohort prepared, phase records queued after both; token stays on the login node'

cut -f3 "$JOBS" > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub); reset_py
out=$(SYNAPSE=tok-SECRET bash "$PIPE" submit --only pooled_data)
assert_contains "$out" "queued: phase-records job $phj"
assert_eq "$(nsub)/$(py_calls)" "$before/0" 'queued pooled jobs are reused'
: > "$FAKE_SQUEUE_ACTIVE"
mkdir -p "$MAMA/converted" "$POOL"; echo 'patient_id' > "$MAMA/converted/study_table.csv"
printf 'patient_id,study_id\nP1,S1\nP2,S2\n' > "$POOL/phase_records.csv"
out=$(bash "$PIPE" submit --only pooled_data)
assert_contains "$out" 'cohort.csv is missing (records of an older version)'   # ISPY2 rows the study needs
echo 'patient_id' > "$MAMA/converted/cohort.csv"
out=$(bash "$PIPE" submit --only pooled_data)
assert_contains "$out" "done: $POOL/phase_records.csv"
before=$(nsub)
rm "$POOL/phase_records.csv"
out=$(POOLED_DUKE_FULL=0 bash "$PIPE" submit --only pooled_data)   # MAMA-MIA converted: no token needed
assert_contains "$out" 'mama_mia: done'
assert_contains "$out" 'full cohort off'
assert_eq "$(($(nsub) - before))" 1 'only the phase-records job'
assert_eq "$(dep_of "$(job_of pooled.phases)")" '' 'nothing left to wait for'
printf 'patient_id,study_id\nP1,S1\nP2,S2\n' > "$POOL/phase_records.csv"
out=$(bash "$PIPE" status)
assert_contains "$out" 'phase_records.csv: 2 studies'
assert_contains "$out" 'study_table.csv: 0 studies'
pass 'pooled_data resume: queued jobs reused, finished outputs skipped, POOLED_DUKE_FULL=0, status rows'

# --------------------------------------------------------------------------------------------- pooled_seg (P3)
SEGR=$POOL/segmentation
rm "$POOL/phase_records.csv"; : > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_seg)
assert_contains "$out" 'WAITING: no phase records'
assert_eq "$(nsub)" "$before" 'pooled_seg waits for the phase records'
printf 'patient_id,study_id\nP1,S1\n' > "$POOL/phase_records.csv"
out=$(bash "$PIPE" submit --only pooled_seg)
assert_contains "$out" 'WAITING: completeness of images not checked'
completeness "$POOL" incomplete images
assert_contains "$(bash "$PIPE" submit --only pooled_seg)" 'BLOCKED: selected patients were never processed (images'
assert_contains "$(bash "$PIPE" submit --only pooled_data --dry-run)" 'the missing ones are prepared now'
expect_fail_msg 'never processed' bash "$PIPE" approve images
completeness "$POOL" review images
assert_contains "$(bash "$PIPE" submit --only pooled_seg)" 'not approved: bash pipeline.sh approve images'
out=$(bash "$PIPE" approve images); assert_contains "$out" 'DUKE, failed, missing_post_contrast'
code=$(sed -n 's/.*approve images \([0-9a-f]*\)$/\1/p' <<< "$out")
[[ ${#code} == 12 && ! -e "$POOL/completeness/images.approved" ]] || die 'showing the list approved it'
expect_fail_msg 'nothing approved' bash "$PIPE" approve images 000000000000
expect_fail_msg 'usage:' bash "$PIPE" approve everything
assert_contains "$(bash "$PIPE" approve images "$code")" 'Approved: images'
assert_contains "$(bash "$PIPE" approve images)" 'Nothing to approve'
echo "$(job_of pooled.phases)" > "$FAKE_SQUEUE_ACTIVE"
assert_contains "$(bash "$PIPE" submit --only pooled_data,pooled_seg)" 'done:'
: > "$FAKE_SQUEUE_ACTIVE"
pass 'completeness: GPU stages stop for missing patients and unapproved lists; approval belongs to the list shown'
out=$(bash "$PIPE" submit --only pooled_seg)
assert_contains "$out" 'WAITING: MAMA-MIA expert masks not prepared'
assert_eq "$(nsub)" "$before" 'pooled_seg waits for the MAMA-MIA masks'
mkdir -p "$MAMA/raw/segmentations/expert"; touch "$MAMA/raw/clinical_and_imaging_info.xlsx"; echo 'patient_id' > "$MAMA/converted/mask_manifest.csv"
out=$(bash "$PIPE" plan --only pooled_seg)
assert_contains "$out" '--job-name=pooled_seg_items'
[[ "$(nsub)" == "$before" && ! -e "$SEGR" ]] || die 'pooled_seg plan changed something'
out=$(bash "$PIPE" submit --only pooled_seg)
assert_eq "$(($(nsub) - before))" 4 'jobs: items, fold array, evaluation, prediction'
items=$(job_of pooled.seg.items) strain=$(job_of pooled.seg.train) seval=$(job_of pooled.seg.eval) spred=$(job_of pooled.seg.predict)
assert_eq "$(dep_of "$strain")" "afterok:$items" 'folds after the items'
assert_eq "$(dep_of "$seval")" "afterok:$strain" 'evaluation after the folds'
assert_eq "$(dep_of "$spred")" "afterok:$strain,afterany:$seval" 'prediction after the folds and the evaluation'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$strain")" '--array=0-4'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$spred")" "SEG_ROOT=$SEGR"
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$spred")" "BOXES=$(realpath -m -- "$P/data/duke/Annotation_Boxes.xlsx")"   # links resolved at submission
assert_eq "$(awk '$0 == "--stage" {getline; print; exit}' "$FAKE_SBATCH_LOG.job$seval")" eval 'evaluation job stage'
pass 'pooled_seg: waits for phase records; items -> fold array -> evaluation -> prediction + unified manifest'

cut -f3 "$JOBS" > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_seg)
assert_contains "$out" "queued: prediction job $spred"
assert_eq "$(nsub)" "$before" 'queued pooled_seg jobs are reused'

# One fold failed: evaluation and prediction wait for a job that can never succeed. Slurm keeps them in the queue.
printf '%s\n' "$seval" "$spred" | tee "$FAKE_SQUEUE_NEVER" > "$FAKE_SQUEUE_ACTIVE"; printf '%s\n' "$strain TIMEOUT" "$seval PENDING" "$spred PENDING" > "$FAKE_SACCT_STATES"
: > "$FAKE_CANCELLED"
out=$(bash "$PIPE" plan --only pooled_seg 2>&1)
assert_contains "$out" "job $spred (pooled.seg.predict) can never start"
assert_eq "$(nsub)$(cat "$FAKE_CANCELLED")" "$before" 'plan neither submits nor cancels'
assert_contains "$(bash "$PIPE" status)" "job $spred PENDING, can never start"
out=$(bash "$PIPE" submit --only pooled_seg 2>&1)
assert_contains "$out" "job $spred (pooled.seg.predict) can never start"
assert_not_contains "$out" 'queued: prediction job'
assert_eq "$(sort "$FAKE_CANCELLED" | tr '\n' ' ')" "$(printf '%s\n' "$seval" "$spred" | sort | tr '\n' ' ')" 'only the two dead jobs are cancelled'
[[ $(nsub) -gt $before ]] || die 'the folds are not trained again'
[[ $(job_of pooled.seg.predict) != "$spred" ]] || die 'the prediction is not submitted again'
: > "$FAKE_SQUEUE_NEVER"; : > "$FAKE_SACCT_STATES"
pass 'jobs behind a failed fold are named, cancelled and submitted again'

# Two submits at the same time: the second one stops, whoever holds the lock.
LOCK=$P/runs/pooled/submit.lock; before=$(nsub)
[[ ! -e "$LOCK" ]] || die 'the lock stays after a submit'
mkdir -p "$LOCK"; printf '%s %s\n' "$(hostname)" "$$" > "$LOCK/owner"
expect_fail_msg 'another submit is running' bash "$PIPE" submit --only pooled_seg
expect_fail_msg 'another submit is running' bash "$P/configs/pooled/submit.sh" G01
printf 'otherhost 1\n' > "$LOCK/owner"
expect_fail_msg 'otherhost' bash "$PIPE" submit --only pooled_seg
assert_eq "$(nsub)" "$before" 'nothing is submitted behind a lock'
bash "$PIPE" plan --only pooled_seg > /dev/null 2>&1 || die 'plan needs no lock'
sleep 0 & dead=$!; wait "$dead"; printf '%s %s\n' "$(hostname)" "$dead" > "$LOCK/owner"
cut -f3 "$JOBS" > "$FAKE_SQUEUE_ACTIVE"
bash "$PIPE" submit --only pooled_seg > /dev/null 2>&1 || die 'the lock of a killed submit is not taken over'
[[ ! -e "$LOCK" ]] || die 'the lock stays after a submit'
pass 'one submit at a time; the lock of a killed one is taken over'
: > "$FAKE_SQUEUE_ACTIVE"
mkdir -p "$SEGR/items" "$SEGR/evaluation"; touch "$SEGR/items/COMPLETE"; printf 'patient_id\nA\nB\n' > "$SEGR/items/items.csv"
for f in loco-DUKE loco-ISPY1 loco-ISPY2 loco-NACT final; do
  mkdir -p "$SEGR/train/$f"; touch "$SEGR/train/$f/COMPLETE"
  printf '{\n  "settings": {\n    "steps": 6000,\n    "seed": 1\n  }\n}\n' > "$SEGR/train/$f/train_manifest.json"
done
sed -i 's/6000/200/' "$SEGR/train/loco-NACT/train_manifest.json"; before=$(nsub)      # a smoke run left in the real folder
out=$(bash "$PIPE" plan --only pooled_seg)
assert_contains "$out" 'loco-NACT is a short run'; assert_contains "$out" '--job-name=pooled_seg_train'
assert_not_contains "$out" 'eval: done'; assert_eq "$(nsub)" "$before" 'plan submits nothing'
out=$(bash "$PIPE" status); assert_contains "$out" 'SHORT RUN'; assert_contains "$out" '4/5 folds complete'
sed -i 's/200/6000/' "$SEGR/train/loco-NACT/train_manifest.json"
touch "$SEGR/train/final/segmenter_state_dict.pt"
printf '{\n  "status": "pass",\n  "note": "x"\n}\n' > "$SEGR/evaluation/gate_g_s.json"; touch "$SEGR/evaluation/COMPLETE"
out=$(bash "$PIPE" submit --only pooled_seg)
assert_contains "$out" 'train: 5 folds complete'
assert_contains "$out" 'eval: done (gate G-S: pass)'
assert_eq "$(($(nsub) - before))" 1 'only the prediction job is left'
assert_eq "$(dep_of "$(job_of pooled.seg.predict)")" '' 'nothing left to wait for'
mkdir -p "$SEGR/unified"; printf 'patient_id\nA\nB\nC\n' > "$SEGR/unified/mask_manifest.csv"; touch "$SEGR/unified/COMPLETE"; completeness "$POOL" complete images masks
before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_seg)
assert_contains "$out" "done: $SEGR/unified/mask_manifest.csv (gate G-S: pass)"
assert_eq "$(nsub)" "$before" 'finished segmentation is skipped'
out=$(bash "$PIPE" status)
assert_contains "$out" '5/5 folds complete'
assert_contains "$out" 'unified mask_manifest.csv: 3 masks'
assert_contains "$out" 'items.csv: 2 expert masks'
pass 'pooled_seg resume: queued jobs reused, complete folds/evaluation skipped, status rows'

# --------------------------------------------------------------------------------------------- pooled_features (P5)
FEAT=$POOL/features
touch "$REPO/models/sam/build_sam.py"
mv "$SEGR/unified/mask_manifest.csv" "$TMP/unified.csv"; : > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_features)
assert_contains "$out" 'WAITING: no unified mask manifest'
echo "$(job_of pooled.seg.predict)" > "$FAKE_SQUEUE_ACTIVE"
mv "$SEGR/unified/COMPLETE" "$TMP/unified.complete"
out=$(bash "$PIPE" plan --only pooled_seg,pooled_features)   # its masks are not checked yet
mv "$TMP/unified.complete" "$SEGR/unified/COMPLETE"
assert_contains "$out" 'WAITING: the job that checks the masks of all patients has not finished'
: > "$FAKE_SQUEUE_ACTIVE"
mv "$TMP/unified.csv" "$SEGR/unified/mask_manifest.csv"
mv "$POOL/phase_records.csv" "$TMP/records.csv"
out=$(bash "$PIPE" submit --only pooled_features)
assert_contains "$out" 'WAITING: no phase records'
mv "$TMP/records.csv" "$POOL/phase_records.csv"
out=$(bash "$PIPE" plan --only pooled_features)
assert_contains "$out" '--array=0-19'
[[ "$(nsub)" == "$before" && ! -e "$FEAT" && -z "$(job_of pooled.feat.mricore)" ]] || die 'pooled_features waited or planned but changed something'
pass 'pooled_features waits for the unified masks and phase records; plan changes nothing'

out=$(ACCOUNT=cpu-acc bash "$PIPE" submit --only pooled_features)
assert_eq "$(($(nsub) - before))" 3 'jobs: embeddings, radiomics array, radiomics assembly'
fm=$(job_of pooled.feat.mricore) fr=$(job_of pooled.feat.radiomics) fa=$(job_of pooled.feat.merge)
assert_eq "$(dep_of "$fm")$(dep_of "$fr")" '' 'inputs present: nothing to wait for'
assert_eq "$(dep_of "$fa")" "afterany:$fr" 'assembly after the array'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$fm")" '--gres=gpu:1'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$fm")" "MASKS=$SEGR/unified/mask_manifest.csv"
assert_not_contains "$(cat "$FAKE_SBATCH_LOG.job$fr")" '--gres'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$fr")" '--account=cpu-acc'
printf '%s\n' "$fm" "$fa" > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_features)
assert_contains "$out" "mricore: queued: job $fm"
assert_contains "$out" "radiomics: queued: assembly job $fa"
assert_eq "$(nsub)" "$before" 'queued feature jobs are reused'
echo "$fr" > "$FAKE_SQUEUE_ACTIVE"; mkdir -p "$FEAT/mricore"
printf 'patient_id,study_id\nA,1\nB,2\n' > "$FEAT/mricore/mricore_pooled.csv"
printf 'patient_id,study_id,collection,status,detail\nA,1,DUKE,ok,\nB,2,DUKE,ok,\nC,3,DUKE,failed,"x, y"\n' > "$FEAT/mricore/mricore_pooled_audit.csv"
out=$(bash "$PIPE" submit --only pooled_features)
assert_contains "$out" "done: $FEAT/mricore/mricore_pooled.csv"
assert_eq "$(($(nsub) - before))" 1 'only the assembly job is missing'
assert_eq "$(dep_of "$(job_of pooled.feat.merge)")" "afterany:$fr" 'new assembly after the running array'
: > "$FAKE_SQUEUE_ACTIVE"; mkdir -p "$FEAT/radiomics"; printf 'patient_id\nA\n' > "$FEAT/radiomics/radiomics_pooled.csv"
before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_features)
assert_eq "$(nsub)" "$before" 'finished features are skipped'
assert_contains "$(bash "$PIPE" status)" '2 studies, 1 failed'
touch -d '+1 hour' "$SEGR/unified/mask_manifest.csv"
assert_contains "$(bash "$PIPE" plan --only pooled_features)" 'NOTE: the unified masks are newer'
pass 'pooled_features: GPU job, CPU array and assembly; queued jobs reused, finished tables skipped, status rows'

rm -rf "$FEAT"; mv "$REPO/pretrained_weights/mri_foundation.pth" "$TMP/ckpt"; before=$(nsub)
out=$(bash "$PIPE" submit --only pooled_features)
assert_contains "$out" 'mricore: BLOCKED: MRI-CORE checkpoint missing'
assert_eq "$(($(nsub) - before))" 2 'radiomics does not need the checkpoint'
mv "$TMP/ckpt" "$REPO/pretrained_weights/mri_foundation.pth"
pass 'pooled_features: a missing MRI-CORE checkpoint blocks only the embeddings'

# --------------------------------------------------------------------------------------------- pooled (P7)
GATES=$P/runs/pooled/gates
: > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
mv "$SEGR/evaluation/gate_g_s.json" "$TMP/gs.json"
out=$(bash "$PIPE" submit --only pooled)
assert_contains "$out" 'WAITING: gate G-S not evaluated'
assert_eq "$(nsub)" "$before" 'nothing without the segmentation gate'
mv "$TMP/gs.json" "$SEGR/evaluation/gate_g_s.json"
echo "$(job_of pooled.seg.predict)" > "$FAKE_SQUEUE_ACTIVE"
assert_contains "$(bash "$PIPE" submit --only pooled)" 'WAITING: phase records or lesion masks are still being made'
: > "$FAKE_SQUEUE_ACTIVE"
out=$(bash "$PIPE" plan --only pooled)
assert_contains "$out" 'would submit train'
assert_eq "$(nsub)" "$before" 'plan submits nothing'
out=$(bash "$PIPE" submit --only pooled)              # G01 only: G02 needs the MedicalNet file
assert_contains "$out" 'WAITING: missing'
assert_contains "$out" 'WAITING: gate G-init not decided'
assert_eq "$(($(nsub) - before))" 3 'crop warm-up, G01 train + validate'
warm=$(awk -F'\t' '$2 == "warm" {print $4}' "$P/runs/pooled/ledger.tsv")
g01=$(job_of pooled.train.G01_R2-scratch__init)
assert_eq "$(dep_of "$g01")" "afterok:$warm" 'training after the crop warm-up'
assert_eq "$(dep_of "$(job_of pooled.validate.G01_R2-scratch__init)")" "afterok:$g01" 'gate validation after its training'
{ cut -f3 "$JOBS"; echo "$warm"; } > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
sed -i "/^$(job_of pooled.seg.predict)\$/d; /^$(job_of pooled.phases)\$/d" "$FAKE_SQUEUE_ACTIVE"
mkdir -p "$SCR/weights/medicalnet"; touch "$SCR/weights/medicalnet/resnet_18_23dataset.pth"
out=$(bash "$PIPE" submit --only pooled)
grep -Eq 'G01_R2-scratch__init +queued' <<< "$out" || die 'a queued gate run was not reused'
assert_eq "$(($(nsub) - before))" 2 'only G02 is new'
pass 'pooled: waits for G-S and the masks, submits gate runs only, reuses queued ones'

mkdir -p "$GATES"
printf '{\n  "g_init": "done",\n  "r2_init": "scratch",\n  "g_hr": "pass",\n  "g_r3": "pending"\n}\n' > "$GATES/decision.json"
: > "$FAKE_SQUEUE_ACTIVE"; before=$(nsub)
out=$(POOLED_RUNS=P01 bash "$PIPE" submit --only pooled)
assert_contains "$out" 'WAITING: the analysis plan is a draft'
assert_eq "$(nsub)" "$before" 'no study run on a draft plan'
printf '# Analysis plan\n\nFixed on 2027-01-05, before any pooled result was seen.\n' > "$P/docs/article/analysis-plan-pooled.md"
out=$(POOLED_RUNS=P01 bash "$PIPE" submit --only pooled)
assert_eq "$(($(nsub) - before))" 3 'crop warm-up of all collections, P01 train + validate'
[[ -n "$(job_of pooled.train.P01_R2__pcr)" ]] || die 'P01 not recorded'
out=$(bash "$PIPE" status)
assert_contains "$out" 'G-init done (scratch), G-HR pass, G-R3 pending'
assert_contains "$out" 'fixed'
assert_contains "$out" 'GPU budget: '
awk -F'\t' '$2 == "prep" {n++} END {exit !(n >= 4)}' "$P/runs/pooled/ledger.tsv" || die 'segmentation jobs are missing in the GPU ledger'
pass 'pooled: study runs only with the gates passed and a fixed plan; status rows'

printf 'All %d pipeline checks passed\n' "$PASSED"
