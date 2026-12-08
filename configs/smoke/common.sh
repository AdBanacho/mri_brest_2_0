# Smoke-test overrides, sourced by B01.conf / A01.conf after their campaign run file. Small and fast (1 epoch,
# 2 folds, alpha 0.5) with separate output roots. The image caches stay shared with the campaign, so the smoke
# run also warms them. Paths in base.conf (../../data) resolve against THIS directory, which sits at the same
# depth as configs/campaign/.
SMOKE=$SCRATCH/smoke
TRAIN[epoch]=1; TRAIN[num_folds]=2; TRAIN[threshold_calibration_folds]=2
declare -A VALIDATE_GRID=( [fusion_alpha]=0.5 )
PATHS[checkpoint_root]=$SMOKE/checkpoints
PATHS[logs_root]=$SMOKE/lightning_logs
PATHS[validation_root]=$SMOKE/validation
PATHS[summary_root]=$SMOKE/summary
PATHS[slurm_logs]=$SMOKE/slurm
JOB_TRAIN[time]=08:00:00      # the first job also builds the Python env and the image cache (257 studies)
JOB_VALIDATE[time]=02:00:00
SUMMARIZE[expected_folds]=2
SUMMARIZE[paper_n_boot]=200
