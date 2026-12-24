#!/usr/bin/env bash
# segment_mri_core.slurm: input preflight before queueing, self-submission with a GPU and an
# existing log directory, segmentation env (config packages + einops/torchvision, module
# NumPy/PyTorch constraints) built once and reused, cohort options taken from the config.
# Pooled stages (STAGE=train|eval|predict, P3): per-stage preflight (relaxed behind --dependency), items job then
# a fold array job, array task -> --fold index, predict followed by unify, nnU-Net manifests passed through.
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
SEG=$ROOT/segment_mri_core.slurm
installs() { grep -c '^install ' "$FAKE_BOOTSTRAP_LOG" 2>/dev/null || true; }

DATA="$TMP/data dir"
REPO="$TMP/mri_foundation"
mkdir -p "$DATA/nifti" "$REPO/models/sam" "$REPO/pretrained_weights"
touch "$DATA/clinical.xlsx" "$DATA/digest.xlsx" "$DATA/boxes.xlsx" "$REPO/models/sam/__init__.py"
SEGCONF="$TMP/config with spaces/seg.conf"
cp "$ROOT/configs/duke_2d_mri_core_mask.conf" "$SEGCONF"
cat >> "$SEGCONF" <<OVERRIDES
PYTHON_BIN='$TMP/bin/bootstrap-python'
PYTHON_VENV_ROOT='$TMP/seg-envs'
AUTO_INSTALL_PYTHON_PACKAGES=true
MODULES=(stub-module)
PATHS[clinical_features_file]='$DATA/clinical.xlsx'
PATHS[metadata_file]='$DATA/digest.xlsx'
PATHS[annotation_boxes_file]='$DATA/boxes.xlsx'
PATHS[image_root]='$DATA/nifti'
PATHS[mask_manifest_file]='$TMP/work/seg out/mask_manifest.csv'
OVERRIDES

expect_fail_msg 'pretrained_weights/mri_foundation.pth' bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO"
assert_contains "$(cat "$TMP/failure.out")" 'sam_vit_b_01ec64.pth'
[[ ! -e "$FAKE_SBATCH_LOG" ]] || die 'submitted despite missing weights'
pass 'missing (git-ignored) weights are reported before anything is queued'

touch "$REPO/pretrained_weights/mri_foundation.pth" "$REPO/pretrained_weights/sam_vit_b_01ec64.pth"
out=$(bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO" --dry-run)
assert_contains "$out" '--gres=gpu:1'
[[ ! -e "$FAKE_SBATCH_LOG" && ! -e "$TMP/work/seg out" ]] || die 'dry run submitted or created directories'
bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO" -- --limit 5 > "$TMP/submit.out"
assert_contains "$(cat "$TMP/submit.out")" 'Slurm ID'
[[ -d "$TMP/work/seg out" ]] || die 'log directory not created before sbatch'
assert_eq "$(sbatch_arg --job)" --project-root 'job flag passed'
log=$(cat "$FAKE_SBATCH_LOG")
assert_contains "$log" '--gres=gpu:1'
assert_contains "$log" '--account=plgvirtudrel2026-gpu-gh200'
assert_contains "$log" '--mem=32G'   # a real job peaked at MaxRSS 17275840K, above 16G
assert_contains "$log" "--output=$TMP/work/seg out/slurm-%j.out"
pass 'submits itself with a GPU, the config account and an existing log directory'

# Run the job as Slurm would (the queued argv), twice: one install, then reuse.
mapfile -t job_args < <(awk 'found {print} /segment_mri_core\.slurm$/ {found = 1; print}' "$FAKE_SBATCH_LOG")
for run in 1 2; do
  SLURM_JOB_ID=7 bash "${job_args[@]}" > "$TMP/job$run.out" 2>&1 || die "job failed: $(cat "$TMP/job$run.out")"
done
assert_eq "$(installs)" 1 'environment built once'
boot=$(cat "$FAKE_BOOTSTRAP_LOG")
assert_contains "$boot" 'einops>=0.7 torchvision'
assert_contains "$boot" 'monai==1.5.1'
assert_contains "$(cat "$FAKE_MODULE_LOG")" 'load stub-module'
env_dir=$(dirname "$(find "$TMP/seg-envs" -name .ready)")
[[ "$env_dir" == "$TMP/seg-envs/$(uname -m)/segment-"* ]] || die "unexpected env dir $env_dir"
pass 'segmentation env: config packages + einops/torchvision under module constraints, reused'

call=$(last_py)
assert_eq "$(sed -n '1,4p' "$call" | tr '\n' ' ')" '-m mribreast prepare-data segment-mri-core ' 'entry point'
assert_eq "$(arg_value --output_dir "$call")" "$TMP/work/seg out" 'output dir = mask manifest dir'
assert_eq "$(arg_value --image_root "$call")" "$DATA/nifti"
assert_eq "$(arg_value --mri_foundation_repo "$call")" "$REPO"
assert_eq "$(arg_value --limit "$call")" 5 'extra args passed through'
grep -qx 'profile=general' "$call" && grep -qx 'phase_order=explicit' "$call" || die 'cohort options not taken from TRAIN'
assert_contains "$(cat "${call%.lines}.env")" 'PYTHONNOUSERSITE=1'
pass 'runs segment-mri-core with config paths, cohort options and pass-through arguments'

# ------------------------------------------------------------------------------------------- pooled stages (P3)
cp "$SLURM_TEST_DIR/fakes_prepare/sbatch" "$TMP/bin/sbatch"; chmod +x "$TMP/bin/sbatch"
POOL="$TMP/pool dir" MAMA="$TMP/mama" SEGR="$TMP/seg root"
export POOLED_ROOT=$POOL MAMA_ROOT=$MAMA SEG_ROOT=$SEGR
unset SEG_ARRAY NNUNET_MANIFESTS NNUNET_DUKE_MASKS TCGA_MASK_MANIFEST BOXES || true
nsub() { cat "$FAKE_SBATCH_LOG.count" 2>/dev/null || echo 0; }
start=$(nsub)
expect_fail_msg 'Unknown STAGE' env STAGE=bogus bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO"
expect_fail_msg 'STAGE=items is internal' env STAGE=items bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO"
expect_fail_msg 'phase records' env STAGE=train bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO"
assert_contains "$(cat "$TMP/failure.out")" 'raw/segmentations/expert'
expect_fail_msg 'segmentation items' env STAGE=eval bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO"
expect_fail_msg 'final segmenter' env STAGE=predict bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO"
[[ "$(nsub)" == "$start" && ! -e "$SEGR" ]] || die 'a pooled stage submitted or wrote despite missing inputs'
out=$(STAGE=train bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO" --dependency afterany:77 --dry-run)
assert_contains "$out" '--array=0-4'
assert_contains "$out" 'afterok:@items'
[[ "$(nsub)" == "$start" && ! -e "$SEGR" ]] || die 'pooled dry run submitted or created directories'
pass 'pooled stages: unknown/internal stages refused, inputs checked per stage, relaxed behind --dependency'

mkdir -p "$POOL" "$MAMA/converted" "$MAMA/raw/segmentations/expert"; touch "$MAMA/raw/clinical_and_imaging_info.xlsx"
echo 'patient_id' > "$POOL/phase_records.csv"; echo 'patient_id' > "$MAMA/converted/mask_manifest.csv"
out=$(STAGE=train bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO" -- --steps 7)
items=$(sed -n 's/^pooled-seg items: Slurm ID //p' <<< "$out") train=$(sed -n 's/^pooled-seg train: Slurm ID //p' <<< "$out")
[[ -n "$items" && -n "$train" ]] || die "no items/train job ids in: $out"
job=$(cat "$FAKE_SBATCH_LOG.job$train")
assert_contains "$job" "--dependency=afterok:$items"
assert_contains "$job" '--array=0-4'
assert_contains "$job" '--time=24:00:00'
assert_contains "$job" "--output=$SEGR/pooled_seg_train-%A_%a.out"
assert_eq "$(awk '$0 == "--stage" {getline; print; exit}' "$FAKE_SBATCH_LOG.job$items")" items 'items job stage'
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$items")" '--cpus-per-task=16'
assert_contains "$job" "--export=ALL,POOLED_ROOT=$POOL,MAMA_ROOT=$MAMA,SEG_ROOT=$SEGR,BOXES=$DATA/boxes.xlsx,"
pass 'STAGE=train: an items job, then the fold array job after it (logs under SEG_ROOT)'

reset_py
mapfile -t job_args < <(awk 'found {print} /segment_mri_core\.slurm$/ {found = 1; print}' "$FAKE_SBATCH_LOG.job$items")
SLURM_JOB_ID=8 SLURM_CPUS_PER_TASK=16 bash "${job_args[@]}" > "$TMP/items.out" 2>&1 || die "items job failed: $(cat "$TMP/items.out")"
call=$(last_py)
assert_eq "$(sed -n 4p "$call")" pooled-seg-items 'items entry point'
assert_eq "$(arg_value --out_dir "$call")" "$SEGR/items"
assert_eq "$(arg_value --duke_masks_root "$call")" "$MAMA/raw/segmentations/expert"
assert_eq "$(arg_value --annotation_boxes_file "$call")" "$DATA/boxes.xlsx" 'the boxes decide the slice direction of the Duke masks'
assert_eq "$(arg_value --mama_table "$call")" "$MAMA/raw/clinical_and_imaging_info.xlsx" 'the series uid of every Duke mask'
assert_eq "$(arg_value --workers "$call")" 16
mapfile -t job_args < <(awk 'found {print} /segment_mri_core\.slurm$/ {found = 1; print}' "$FAKE_SBATCH_LOG.job$train")
expect_fail_msg 'segmentation items' env SLURM_ARRAY_TASK_ID=2 bash "${job_args[@]}"
mkdir -p "$SEGR/items"; touch "$SEGR/items/COMPLETE"
SLURM_ARRAY_TASK_ID=2 bash "${job_args[@]}" > "$TMP/train.out" 2>&1 || die "train task failed: $(cat "$TMP/train.out")"
call=$(last_py)
assert_eq "$(sed -n 4p "$call")" pooled-seg-train 'train entry point'
assert_eq "$(arg_value --fold "$call")" 2 'array task id = fold index'
assert_eq "$(arg_value --steps "$call")" 7 'extra arguments reach the training'
assert_eq "$(arg_value --train_dir "$call")" '' 'train has no --train_dir'
assert_eq "$(arg_value --out_dir "$call")" "$SEGR/train"
before=$(nsub)
out=$(STAGE=train bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO")
assert_contains "$out" 'Segmentation items done'
assert_eq "$(($(nsub) - before))" 1 'only the array job once items are complete'
pass 'items and fold tasks run their commands (array task id -> --fold); complete items are not rebuilt'

out=$(STAGE=eval NNUNET_MANIFESTS="$TMP/nn1.csv $TMP/nn2.csv" NNUNET_DUKE_MASKS="$MAMA/raw/segmentations/automatic" \
  bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO" --dependency afterok:5)
eval_id=$(sed -n 's/^pooled-seg eval: Slurm ID //p' <<< "$out")
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$eval_id")" '--dependency=afterok:5'
mapfile -t job_args < <(awk 'found {print} /segment_mri_core\.slurm$/ {found = 1; print}' "$FAKE_SBATCH_LOG.job$eval_id")
NNUNET_MANIFESTS="$TMP/nn1.csv $TMP/nn2.csv" NNUNET_DUKE_MASKS="$MAMA/raw/segmentations/automatic" \
  bash "${job_args[@]}" > "$TMP/eval.out" 2>&1 || die "eval job failed: $(cat "$TMP/eval.out")"
call=$(last_py)
assert_eq "$(sed -n 4p "$call")" pooled-seg-eval 'eval entry point'
assert_eq "$(grep -c '^--nnunet_mask_manifest$' "$call")" 2 'both nnU-Net manifests'
assert_eq "$(arg_value --nnunet_duke_masks_root "$call")" "$MAMA/raw/segmentations/automatic"
assert_eq "$(arg_value --out_dir "$call")" "$SEGR/evaluation"
pass 'STAGE=eval: one GPU job with the nnU-Net predictions passed through'

mkdir -p "$SEGR/train/final"; touch "$SEGR/train/final/segmenter_state_dict.pt"
out=$(STAGE=predict TCGA_MASK_MANIFEST="$TMP/tcga.csv" bash "$SEG" --config "$SEGCONF" --mri-foundation "$REPO" -- --device cuda:0)
pred=$(sed -n 's/^pooled-seg predict: Slurm ID //p' <<< "$out")
assert_contains "$(cat "$FAKE_SBATCH_LOG.job$pred")" '--mem=64G'
mapfile -t job_args < <(awk 'found {print} /segment_mri_core\.slurm$/ {found = 1; print}' "$FAKE_SBATCH_LOG.job$pred")
reset_py
TCGA_MASK_MANIFEST="$TMP/tcga.csv" bash "${job_args[@]}" > "$TMP/pred.out" 2>&1 || die "predict job failed: $(cat "$TMP/pred.out")"
calls=$(for f in "$FAKE_PY_LOG"/*.lines; do sed -n 4p "$f"; done | grep '^pooled-seg' | tr '\n' ' ')
assert_eq "$calls" 'pooled-seg-predict pooled-seg-unify ' 'predict, then unify'
call=$(last_py)
assert_eq "$(arg_value --predicted_manifest "$call")" "$SEGR/predict/mask_manifest.csv"
assert_eq "$(arg_value --gate "$call")" "$SEGR/evaluation/gate_g_s.json"
assert_eq "$(arg_value --tcga_mask_manifest "$call")" "$TMP/tcga.csv"
first=$(grep -l '^pooled-seg-predict$' "$FAKE_PY_LOG"/*.lines)
assert_eq "$(arg_value --checkpoint "$first")" "$SEGR/train/final/segmenter_state_dict.pt"
assert_eq "$(arg_value --exclude_mask_manifest "$first")" "$SEGR/items/duke_expert/mask_manifest.csv"
reset_py
FAKE_PY_EXIT=1 bash "${job_args[@]}" > "$TMP/pred.out" 2>&1 && die 'predict exit 1 not propagated'
assert_eq "$(py_calls)" 2 'unify still runs when some studies failed (exit 1)'
reset_py
FAKE_PY_EXIT=3 bash "${job_args[@]}" > "$TMP/pred.out" 2>&1 && die 'predict error not propagated'
assert_eq "$(py_calls)" 1 'no unify after a predict crash'
pass 'STAGE=predict: predicted Duke masks, then the unified manifest (also after exit 1, not after a crash)'

printf 'All %d segmentation job checks passed\n' "$PASSED"
