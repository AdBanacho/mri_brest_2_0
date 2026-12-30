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
unset POOLED_LEDGER POOLED_HOURS_FILE POOLED_VIA_SUBMIT POOLED_FINAL POOLED_GATE_DECISION MEDICALNET_WEIGHTS EXTERNAL_ROOT MAMA_ROOT POOLED_ROOT \
  POOLED_SEG_ROOT POOLED_FEATURES_ROOT MRI_FOUNDATION_REPO stage dry_run || true
SUBMIT=$P/configs/pooled/submit.sh PLAN=$P/docs/article/analysis-plan-pooled.md DEC=$P/runs/pooled/gates/decision.json
nsub() { local n; n=$(grep -c '^--parsable$' "$FAKE_SBATCH_LOG.all" 2>/dev/null) || true; echo "${n:-0}"; }
cat > "$TMP/bin/sbatch" <<'FAKE'
#!/usr/bin/env bash
echo --parsable >> "$FAKE_SBATCH_LOG.all"; printf '%s\n' "$@" > "$FAKE_SBATCH_LOG.last"
id=$((100 + $(wc -l < "$FAKE_SBATCH_LOG.all"))); printf '%s\n' "$@" > "$FAKE_SBATCH_LOG.$id"; echo "$id"
FAKE
# Slurm state: $TMP/live lists "id reason" of jobs in the queue, $TMP/ended lists "id|elapsed seconds|state"
: > "$TMP/live"; : > "$TMP/ended"; export FAKE_LIVE=$TMP/live FAKE_ENDED=$TMP/ended FAKE_CANCEL=$TMP/cancelled
cat > "$TMP/bin/squeue" <<'FAKE'
#!/usr/bin/env bash
while (($#)); do case $1 in -j) id=$2; shift;; -o) f=$2; shift;; esac; shift; done
awk -v id="$id" -v f="$f" '$1 == id {print (f == "%r" ? $2 : "PENDING")}' "$FAKE_LIVE"
FAKE
cat > "$TMP/bin/sacct" <<'FAKE'
#!/usr/bin/env bash
while (($#)); do case $1 in -j) id=$2; shift;; -o) f=$2; shift;; esac; shift; done
awk -F'|' -v id="$id" -v f="$f" '$1 == id {print (f == "State" ? $3 : f == "ElapsedRaw" ? $2 : $2 "|" $3)}' "$FAKE_ENDED"
FAKE
printf '#!/usr/bin/env bash\necho "$1" >> "$FAKE_CANCEL"\n' > "$TMP/bin/scancel"
chmod +x "$TMP/bin/"*
gs() { mkdir -p "$SCR/pooled/segmentation/evaluation"; printf '{\n  "status": "%s"\n}\n' "$1" > "$SCR/pooled/segmentation/evaluation/gate_g_s.json"; }
decision() { mkdir -p "$(dirname "$DEC")"; printf '{\n  "r2_init": "%s",\n  "g_hr": "%s",\n  "g_r3": "%s"\n}\n' "$1" "$2" "$3" > "$DEC"; }
fixed() { printf '# Analysis plan\n\n**Fixed on 2027-01-05, before any pooled result was seen.**\n' > "$PLAN"; }
submit() { bash "$SUBMIT" "$@"; }
nothing() { assert_eq "$(nsub)" 0 "$1"; }
export POOLED_WARMUP=0      # crop warm-ups have their own section below

cp "$TMP/shipped-plan.md" "$PLAN"
assert_contains "$(submit)" 'WAITING: gate G-S not evaluated'
gs fail;       assert_contains "$(submit)" "BLOCKED: gate G-S is 'fail'"
gs incomplete; assert_contains "$(submit)" 'BLOCKED: gate G-S is incomplete'
assert_contains "$(POOLED_ACCEPT_GS_INCOMPLETE=1 bash "$SUBMIT")" 'BLOCKED: gate G-S is incomplete'   # the former switch is gone
gs pass;       assert_contains "$(submit G01)" 'WAITING: completeness of images not checked'
nothing 'closed gates or missing inputs'
pass 'gate G-S and missing inputs stop every run, the gate runs included'

mkdir -p "$SCR/mama_mia/converted" "$SCR/pooled/segmentation/unified" "$SCR/pooled/features/mricore" "$SCR/pooled/features/radiomics"
touch "$SCR/mama_mia/converted/cohort.csv" "$SCR/pooled/phase_records.csv" "$SCR/pooled/segmentation/unified/mask_manifest.csv" \
  "$SCR/pooled/features/mricore/mricore_pooled.csv" "$SCR/pooled/features/radiomics/radiomics_pooled.csv"
assert_contains "$(submit G01)" 'WAITING: completeness of images not checked'
completeness "$SCR/pooled" incomplete images; assert_contains "$(submit G01)" 'BLOCKED: selected patients were never processed (images'
completeness "$SCR/pooled" complete images; assert_contains "$(submit G01)" 'WAITING: completeness of masks not checked'
completeness "$SCR/pooled" review masks; assert_contains "$(submit G01)" 'BLOCKED: patients left out are not approved: bash pipeline.sh approve masks'
D=$SCR/pooled/segmentation/completeness; sha256sum < "$D/masks_review.csv" | cut -d' ' -f1 > "$D/masks.approved"
assert_not_contains "$(submit --dry-run G01)" 'approve'
echo 'DUKE,P8,S8,failed,error' >> "$D/masks_review.csv"; assert_contains "$(submit G01)" 'not approved'   # the list changed
completeness "$SCR/pooled" complete masks; echo x >> "$SCR/pooled/phase_records.csv"
assert_contains "$(submit G01)" 'WAITING: the completeness check of images belongs to other files'
nothing 'patients unaccounted for'
completeness "$SCR/pooled" complete images masks
assert_contains "$(submit F01)" 'WAITING'; pass 'no run while patients are unaccounted for, not approved, or checked for other files'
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
printf '101 None\n102 Dependency\n' > "$TMP/live"           # the ids come from the ledger, not from pipeline.sh
assert_contains "$(submit P01)" 'queued (train 101, validate 102)'
expect_fail_msg 'start it with bash configs/pooled/submit.sh' bash "$P/run_experiment.sh" --train --config "$P/configs/pooled/P02_R2__tn.conf"
assert_contains "$(submit F01)" 'WAITING: completeness of masks_tcga not checked'
completeness "$SCR/pooled" complete masks_tcga
assert_contains "$(submit F01)" 'POOLED_FINAL=1'
assert_contains "$(submit O23)" 'gate G-R3'
assert_eq "$(nsub)" 2 'queued, final and R3 runs are not submitted'
out=$(submit --dry-run)
for name in S03_ F01_ O07_ O05_; do assert_not_contains "$out" "$name"; done
assert_contains "$(submit --dry-run --tier=secondary)" 'S03_R2-2D__pcr'
expect_fail_msg 'Unknown tier' submit --tier=all-of-it
pass 'default tiers are gates + primary; TCGA only with POOLED_FINAL=1; R3 only after its pilot; queued runs reused'

# a failed training: its validation waits for ever, and must not block the next submission
printf '102 DependencyNeverSatisfied\n' > "$TMP/live"; printf '101|36000|FAILED\n' > "$TMP/ended"
out=$(submit --dry-run P01); assert_contains "$out" 'validation job 102 can never start'; assert_contains "$out" 'would submit'
[[ ! -e $TMP/cancelled ]] || die 'a dry run cancelled a job'
out=$(submit P01); assert_contains "$out" 'ended as FAILED'; assert_contains "$out" 'train 103 -> validate 104'
assert_eq "$(cat "$TMP/cancelled")" 102 'only the stuck validation is cancelled'
assert_contains "$(cat "$P/runs/pooled/ledger.tsv")" $'\tFAILED\t10.00'                    # 10 h measured instead of 30 estimated
assert_eq "$(nsub)" 4 'resubmitted once'
# training finished, evaluation failed: only the evaluation is repeated
: > "$TMP/live"; printf '101|36000|FAILED\n103|72000|COMPLETED\n104|60|FAILED\n' > "$TMP/ended"
out=$(submit P01); assert_contains "$out" 'validate 105 (training finished earlier)'; assert_eq "$(nsub)" 5 'evaluation only'
assert_not_contains "$(cat "$FAKE_SBATCH_LOG.last")" '--dependency'
printf '105|60|COMPLETED\n' >> "$TMP/ended"
pass 'stuck validations are reported and cancelled, failed trainings resubmitted, finished ones only evaluated again'

V=$P/runs/pooled/validation CK=$SCR/pooled_v1/checkpoints MASKS=$SCR/pooled/segmentation/unified/mask_manifest.csv
done_run() { # train id, experiment id, number of evaluations
  local k
  for ((k = 1; k <= ${3:-1}; k++)); do
    mkdir -p "$V/$1/ev-$k"; touch "$V/$1/ev-$k/COMPLETE"; printf '{\n  "experiment_id": "%s",\n  "x": 1\n}\n' "$2" > "$V/$1/ev-$k/validation_config.json"
  done
  mkdir -p "$CK/$1"
  printf '{\n  "config": {\n    "mask_manifest_file": "/x"\n  },\n  "input_fingerprints": {\n    "mask_manifest_file": "sha256:%s",\n    "z": "absent"\n  }\n}\n' \
    "$(sha256sum < "$MASKS" | cut -d' ' -f1)" > "$CK/$1/train_manifest.json"
}
done_run tr-1 P01_R2__pcr; assert_contains "$(submit P01)" 'done'
done_run tr-2 P02_R2__tn 5; assert_contains "$(submit --dry-run P02)" 'would submit'       # five of six heads evaluated
done_run tr-2 P02_R2__tn 6; assert_contains "$(submit --dry-run P02)" 'done'
done_run tr-3 P03_R1__targets; assert_contains "$(submit --dry-run P03)" 'would submit'     # one of two rows
done_run tr-4 P03_R1__targets; assert_contains "$(submit --dry-run P03)" 'done'
assert_eq "$(nsub)" 5 'finished runs are skipped'
echo new >> "$MASKS"
completeness "$SCR/pooled" complete images masks masks_tcga     # unify checks every new manifest
for call in '' --status; do assert_contains "$(submit $call P01)" 'CHANGED INPUTS: a finished training read another version of: mask_manifest_file'; done
assert_eq "$(nsub)" 5 'changed inputs are reported, never retrained silently'
assert_contains "$(submit --dry-run --force P01)" 'would submit train'
: > "$MASKS"
completeness "$SCR/pooled" complete images masks masks_tcga     # unify checks every new manifest
pass 'a run is done when every training row and head has a complete evaluation of the current inputs'

# ---- budget
mkdir -p "$SCR/weights/medicalnet"; touch "$SCR/weights/medicalnet/resnet_18_23dataset.pth"
L=$P/runs/pooled/ledger.tsv; cp "$L" "$TMP/ledger"
budget_line() { grep '^GPU budget: ' <<< "$1"; }
assert_contains "$(budget_line "$(submit --status P01)")" 'GPU budget: 100.79 of 400'       # 70 + 10 h failed + 20 h trained + 0.79 evaluation
out=$(submit --dry-run O25); assert_contains "$out" 'DEFERRED: GPU budget'
assert_contains "$(submit --dry-run O07)" 'would submit'
printf 'x\ttrain\tother\t900\t1\t290\topen\t0\n' >> "$L"
before=$(nsub); assert_contains "$(submit O07)" 'BLOCKED: GPU budget'; assert_eq "$(nsub)" "$before" 'the limit holds'
cp "$TMP/ledger" "$L"
assert_contains "$(submit --set-hours-3d=1.0)" 'hours of one 3D training: 1.0'
assert_contains "$(submit --dry-run O25)" 'DEFERRED: GPU budget'                             # 1 h in G01 is 1.8 h in a pCR fold
submit --set-hours-3d=0.9 > /dev/null; assert_contains "$(submit --dry-run O25)" 'would submit'    # cheaper than estimated: it fits now
submit --set-hours-3d=1.0 > /dev/null
# G01 trains on fewer patients than the study runs: its measured time is scaled by the size of the training folds
hours_in() { sed -n "s/^[a-z]* *$1[^ ]* .* \([0-9.]*\)\$/\1/p" <<< "$(submit --list)"; }
assert_eq "$(hours_in G01) $(hours_in P01) $(hours_in P02) $(hours_in F01) $(hours_in O14) $(hours_in P03)" '5.1 27.2 27.9 13.9 28.8 0.9' 'measured hours per fold size'
submit --set-hours-3d=3.0 > /dev/null; assert_contains "$(submit --dry-run O07)" '3 jobs in a row'
expect_fail_msg 'needs hours' submit --set-hours-3d=0
rm -- "$P/runs/pooled/hours_3d"
assert_eq "$(hours_in G01) $(hours_in P01) $(hours_in F01)" '10.2 30.8 11.5' 'the 2 h estimate holds for every fold until G01 is measured'
# jobs started by hand are booked, once, and count with their measured hours
cp "$L" "$TMP/ledger"
expect_fail_msg 'needs JOBID:HOURS:NAME' submit --book=abc:1:x
submit --book=555:3.5:seg_test > /dev/null; assert_contains "$(budget_line "$(submit --status P01)")" 'GPU budget: 104.29 of 400'
expect_fail_msg 'already in the ledger' submit --book=555:3.5:seg_test
printf '555|7200|COMPLETED\n' >> "$TMP/ended"; assert_contains "$(budget_line "$(submit --status P01)")" 'GPU budget: 102.79 of 400'
cp "$TMP/ledger" "$L"
# the 70 h kept for segmentation and embeddings are released once these jobs have ended and their outputs exist
for u in seg.items:1 seg.train:4 seg.eval:1 seg.predict:2 feat.mricore:2; do
  printf 'x\tprep\t%s\t60%s\t1\t10\tCOMPLETED\t%s\n' "${u%:*}" "${u#*:}" "${u#*:}" >> "$L"; done
assert_contains "$(budget_line "$(submit --status P01)")" 'GPU budget: 100.79 of 400'       # not yet: no COMPLETE of the masks
touch "$SCR/pooled/segmentation/unified/COMPLETE"
assert_contains "$(budget_line "$(submit --status P01)")" 'GPU budget: 40.79 of 400'
printf 'x\tprep\tseg.predict\t700\t1\t7\topen\t0\n' >> "$L"
assert_contains "$(budget_line "$(submit --status P01)")" 'GPU budget: 100.79 of 400'       # a repeated job is still running
rm "$SCR/pooled/segmentation/unified/COMPLETE"; cp "$TMP/ledger" "$L"
decision scratch pass pass; before=$(nsub)
printf 'x\ttrain\tP02_R2__tn\t901\t1\t0\tCOMPLETED\t0\n' >> "$L"
out=$(submit O14); first=$((101 + before))
assert_contains "$out" "training jobs in a row: $first $((first + 1))"                      # 50 h of training > 48 h
assert_contains "$(cat "$FAKE_SBATCH_LOG.last")" "--dependency=afterok:$((first + 1))"
assert_eq "$(($(nsub) - before))" 3 'two training jobs and one validation'
cp "$TMP/ledger" "$L"
pass 'budget: ledger with measured hours, hard limit, deferred runs refused, long runs split over jobs'

# ---- crop warm-up: one job per distinct cache, before the trainings
unset POOLED_WARMUP; mv "$V" "$TMP/old_validation"; rm -- "$L"; : > "$TMP/live"; : > "$TMP/ended"; : > "$TMP/cancelled"
C=$SCR/pooled_v1
warm_job() { awk -F'\t' '$2 == "warm" {id = $4} END {print id}' "$L"; }
warm_name() { awk -F'\t' '$2 == "warm" {id = $3} END {print id}' "$L"; }
args_of() { cat "$FAKE_SBATCH_LOG.$1"; }
before=$(nsub)
gs fail; assert_not_contains "$(submit G01)" 'warm-up'
expect_fail_msg "gate G-S is 'fail'" bash "$P/run_experiment.sh" --prepare --config "$P/configs/pooled/G01_R2-scratch__init.conf"
gs pass; expect_fail_msg 'start it with bash configs/pooled/submit.sh' bash "$P/run_experiment.sh" --prepare --config "$P/configs/pooled/G01_R2-scratch__init.conf"
out=$(submit --dry-run G01 G02); assert_eq "$(grep -c 'would submit warm-up' <<< "$out")" 1 'G01 and G02 read the same crops'
assert_eq "$(nsub)" "$before" 'closed gate, call by hand and dry run'; [[ ! -e $P/runs/pooled/warmup ]] || die 'a dry run wrote a configuration'
out=$(submit G01 G02); W=$(warm_job); assert_eq "$W" $((101 + before)) 'the warm-up comes first'
assert_eq "$(($(nsub) - before))" 5 'one warm-up, two trainings, two validations'
assert_contains "$out" "train $((W + 1)) -> validate $((W + 2)) (after warm-up $W)"                   # the format pipeline.sh reads
assert_contains "$out" "train $((W + 3)) -> validate $((W + 4)) (after warm-up $W)"
for k in 1 3; do assert_contains "$(args_of $((W + k)))" "--dependency=afterok:$W"; done
out=$(args_of "$W"); for a in --job-name=pool_prepare --gres=gpu:1 '--array=0-0%4'; do assert_contains "$out" "$a"; done
assert_not_contains "$out" '--dependency'
assert_contains "$(cat "$L")" $'\twarm\t'"$(warm_name)"$'\t'"$W"$'\t1\t1.5\topen'
out=$(bash "$P/run_experiment.sh" --prepare --dry-run --config "$P/runs/pooled/warmup/$(warm_name).conf")
for a in "--experiment_id $(warm_name)" "--checkpoint_root $C/warmup" "--prepared_root $C/prepared" '--num_workers 16' "--clinical_features_file $P/data/duke/"; do
  assert_contains "${out#*Example task}" "$a"; done
pass 'one GPU warm-up for all runs with the same crops, in the ledger, behind the guard; trainings depend on it'

# the warm-up failed: the waiting jobs are cancelled and everything is submitted again
printf '%s DependencyNeverSatisfied\n%s Dependency\n' $((W + 1)) $((W + 2)) > "$TMP/live"; printf '%s|1800|FAILED\n' "$W" > "$TMP/ended"
out=$(submit --dry-run G01); assert_contains "$out" "training job $((W + 1)) can never start"; assert_contains "$out" "warm-up job $W ended as FAILED"
[[ ! -s $TMP/cancelled ]] || die 'a dry run cancelled a job'
out=$(submit G01); assert_eq "$(sort "$TMP/cancelled" | paste -sd' ')" "$((W + 1)) $((W + 2))" 'only the jobs of this run'
W2=$(warm_job); assert_eq "$W2" $((W + 5)) 'a new warm-up'; assert_contains "$out" "train $((W2 + 1)) -> validate $((W2 + 2)) (after warm-up $W2)"
assert_contains "$(cat "$L")" $'\tFAILED\t0.50'
printf '%s None\n' "$W2" > "$TMP/live"; before=$(nsub)                                                # still running: reused
assert_contains "$(submit --force G02)" "after warm-up $W2"; assert_eq "$(($(nsub) - before))" 2 'no second warm-up'
pass 'a failed warm-up is repeated, its waiting trainings are cancelled; a running one is reused'

# finished: no job and no dependency; the study runs read more collections than the gate runs
finish() { mkdir -p "$C/prepared/dce4" "$C/warmup/_prepare/tr-$1"; printf '{\n  "config": {\n    "experiment_id": "%s"\n  }\n}\n' "$1" > "$C/warmup/_prepare/tr-$1/prepare_manifest.json"; }
finish "$(warm_name)"; : > "$TMP/live"; before=$(nsub)
out=$(submit --force G02); assert_not_contains "$out" 'warm-up'; assert_not_contains "$(args_of $((101 + before)))" '--dependency'
submit --set-hours-3d=3.0 > /dev/null; before=$(nsub); out=$(submit P01 O07); W=$(warm_job)
assert_eq "$W $(($(nsub) - before))" "$((101 + before)) 9" 'P01 and O07 share one new warm-up (80 h each: three jobs in a row)'
assert_contains "$(submit --dry-run O10)" 'would submit warm-up'; assert_contains "$(submit --dry-run S03)" 'would submit warm-up'
finish "$(warm_name)"; rm -- "$P/runs/pooled/hours_3d"
assert_not_contains "$(submit --dry-run O14)" 'warm-up'                                               # Duke is part of it
echo x >> "$SCR/mama_mia/converted/cohort.csv"; before=$(nsub); submit O14 > /dev/null; W=$(warm_job)
assert_eq "$W $(($(nsub) - before))" "$((101 + before)) 4" 'another cohort file: another warm-up'
assert_contains "$(args_of $((W + 1)))" "--dependency=afterok:$W"
assert_contains "$(args_of $((W + 2)))" "--dependency=afterok:$W,afterany:$((W + 1))"                 # both jobs in a row
: > "$SCR/mama_mia/converted/cohort.csv"; mv "$C/prepared" "$C/purged"
assert_contains "$(submit --dry-run P02)" 'would submit warm-up'; mv "$C/purged" "$C/prepared"        # scratch was purged
assert_not_contains "$(submit --dry-run P03)" 'warm-up'                                               # frozen features read no image
pass 'finished warm-ups are skipped, also for a part of their collections; new inputs, other crops or a lost cache need one'

expect_fail_msg 'needs a CPU grant' env POOLED_WARMUP=cpu bash "$SUBMIT" P01
expect_fail_msg 'needs a CPU grant' env POOLED_WARMUP=cpu ACCOUNT=plgx-gpu-gh200 bash "$SUBMIT" P01
before=$(nsub); POOLED_WARMUP=cpu ACCOUNT=plgx-cpu PARTITION=plgrid bash "$SUBMIT" S03 > /dev/null; out=$(args_of $((101 + before)))
assert_contains "$out" '--account=plgx-cpu'; assert_contains "$out" '--partition=plgrid'; assert_not_contains "$out" '--gres'
assert_contains "$(args_of $((102 + before)))" '--gres=gpu:1'; assert_contains "$(grep -P '\twarm\t' "$L" | tail -n 1)" $'\t0\t0\topen'
cp "$TMP/ledger" "$L"; rm -rf -- "$V"; mv "$TMP/old_validation" "$V"
pass 'no CPU-only warm-up without a CPU account of its own'

if command -v git > /dev/null; then
  git -C "$P" init -q; assert_contains "$(submit --dry-run S03)" 'not committed'
  git -C "$P" -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m x
  assert_contains "$(submit --dry-run S03)" 'not committed'
  git -C "$P" add docs; git -C "$P" -c user.name=t -c user.email=t@example.invalid commit -q -m plan
  assert_contains "$(submit --dry-run S03)" 'would submit'
  echo change >> "$PLAN"; assert_contains "$(submit --dry-run S03)" 'not committed'
  pass 'the fixed plan must be committed unchanged'
fi

out=$(submit --list)
grep -Eq '^total gates +10 GPU trainings' <<< "$out" || die "gate count: $out"
grep -Eq '^total primary +60 GPU trainings' <<< "$out" || die "primary count: $out"
awk '/^total planned/ {n = 1; h = $3} /^total deferred/ {d = $(NF-1)} END {exit !(n && h > 0 && h <= 400 && h + d > 400)}' <<< "$out" ||
  die "everything outside the deferred tier, with segmentation and the reserve, must fit 400 GPU-h: $out"
grep -Eq '^primary +P06_RAD__receptors +5 +5 +13 ' <<< "$out" || die 'ER and PR have two folds, not three'
awk '$2 ~ /^P0[3-6]_/ {n++; if (!($NF > 0)) bad = 1} END {exit !(n == 4 && !bad)}' <<< "$out" || die "P03-P06 hold a GPU: their hours count: $out"
for f in "$P"/configs/pooled/P0[3-6]_*.conf; do
  gpus=$(set +u; unset stage dry_run; source "$f" > /dev/null; echo "${JOB_TRAIN[gpus]}${JOB_VALIDATE[gpus]}")
  assert_eq "$gpus" 11 "$(basename "$f"): no CPU-only job on the GPU account"
done
pass 'budget: all runs outside the deferred tier + segmentation + rerun reserve stay within 400 GPU-h (estimates)'
printf 'All %d pooled campaign checks passed\n' "$PASSED"
