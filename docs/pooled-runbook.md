# Pooled study on Helios: runbook

For the pCR paper and the virtual biopsy paper. Written 2026-12-23 from the code. **Nothing here has run on Helios or on
real images yet.** Times, memory, storage and GPU hours are **estimates** unless a line says otherwise.

Background: design `docs/research/pooled-design.md`, draft plan `docs/article/analysis-plan-pooled.md`, run list and
settings `configs/pooled/README.md`, stage details `docs/slurm.md`.

Run everything on the **login node**, in the project checkout, inside `tmux`. Three commands do the work:

```bash
bash pipeline.sh plan      # what would run; changes nothing
bash pipeline.sh submit    # starts what is ready; run it again to continue
bash pipeline.sh status    # done / queued / failed, gates, state of the plan
```

* Without `--only`, `submit` also prepares the external cohorts. The full Oncotype campaigns never start by themselves:
  they need `--only` and `ONCOTYPE_V2=1`. The steps below use `--only`.
* Pooled runs start through `pipeline.sh` or `configs/pooled/submit.sh`. Both use one ledger (`runs/pooled/ledger.tsv`) with
  the job ids and GPU hours. Do not delete it: it knows what is queued and how much of the 400 GPU-h is used.
* Do not edit, pull or switch the checkout while jobs are queued. Jobs run the code as it is when they start.
* Below, `S` is the `SCRATCH` value in `configs/campaign/base.conf`. Set it once per shell: `S=<that path>`. Scratch is
  purged from time to time: back up after each stage (end of §3).

## 1. What you must supply

| Item | Where | Needed for | Without it |
|---|---|---|---|
| MRI-CORE checkpoint `mri_foundation.pth` (435,830,190 bytes; Google Drive, link in the `mri_foundation` README) | `<project>/../mri_foundation/pretrained_weights/` (or set `MRI_FOUNDATION_REPO`) | segmentation, embeddings, R3 | `pooled_seg` says BLOCKED, so nothing after it can start. The repository and the SAM weights are fetched for you |
| MedicalNet ResNet18 `resnet_18_23dataset.pth` (source and licence note: `configs/pooled/README.md`) | `$S/weights/medicalnet/` (or set `MEDICALNET_WEIGHTS`) | G02, and R2 if G-init chooses it | G02 waits, and so does everything after G-init |
| Synapse token (free account, scopes *view* and *download*) | the environment of the login shell only (§2) | MAMA-MIA images and masks | `pooled_data` starts nothing |
| nnU-Net predictions for the Duke cases (MAMA-MIA automatic masks, 49.7 MB for all collections) | step 3 fetches them | nnU-Net comparison reported next to gate G-S | the comparison is missing from ESM S4; the gate does not need it |
| TCGA lesion masks as a mask manifest | `TCGA_MASK_MANIFEST` | the TCGA test (F runs) | every TCGA patient is dropped and the F evaluation fails. Made from the TCIA `.les` files in step 3; you have to choose the coordinate convention after looking at overlays |
| CPU account and partition | `ACCOUNT`, `PARTITION` | download, conversion and radiomics jobs | `pooled_data`, `external` and radiomics say `BLOCKED` and download nothing. Partition `plgrid` accepts only `*-cpu` accounts |

**Storage on scratch.** Duke full cohort is downloaded in four batches (`DUKE_BATCHES`). The DICOM of a series is deleted
automatically once its NIfTI was read back and equals it voxel by voxel (decided by the user, 2026-12-23); a series that
fails keeps its DICOM. Sizes are estimates unless marked.

| Part | Size |
|---|---|
| Duke full cohort, DICOM | 343.6 GB and 714,846 files in total (from the selection list); one batch at a time: about 86 GB and 179,000 files |
| Duke full cohort, NIfTI | about 150 GB (scaled from 1,458 converted series) |
| MAMA-MIA images of ISPY1, ISPY2, NACT | 50 GB downloaded, plus a converted copy |
| TCGA DICOM | 16 GB, plus NIfTI |
| 3D crop cache | about 18 MB per study, so about 40 GB for about 2,150 studies |

## 2. The Synapse token

Type this in the login shell inside `tmux`, then paste the token at the silent prompt:

```bash
read -rs SYNAPSE && export SYNAPSE
```

The token then appears neither on the screen nor in the shell history. Never put it in a file, a config, a job or a
command line. The scripts use it for the login-node download only and never pass it to a job. When the download is
finished: `unset SYNAPSE`. Step 3 needs it once more, for the nnU-Net masks; or fetch them together with the images:
`STAGE=fetch PARTS=masks_automatic bash prepare_mama_mia.slurm`.

The Synapse client keeps its cache in `$S/mama_mia/.synapseCache`, not in home. You can delete it after the download.

## 3. Steps

### Step 0. Check the free space on Helios (before any download)

- [ ] Quota and use of scratch. The commands are not tried yet; `hpc-fs` is Cyfronet's own quota tool:

```bash
hpc-fs                     # quota and use per file system
df -h "$S"                 # whole file system, not your quota
du -sh "$S"                # what this project uses already (can be slow)
```

- [ ] At least **450 GB** and **350,000 files** free: go on with step 1. The download itself stops before it would fill
  more than 95% of either limit (it reads `hpc-fs`), but later steps need room too.
- [ ] Less: free space or ask for more first. Do not start with `POOLED_DUKE_FULL=0` as a workaround for the final
  study (step 1 says why).

Write the result (date, free space) into `docs/acceptance.md`. All sizes are estimates.

### Step 1. Data

```bash
export ACCOUNT=<CPU grant, ends in -cpu> PARTITION=<CPU partition>
P=env,fetch,external,pooled_data
bash pipeline.sh plan   --only $P --datasets duke,tcga_breast
bash pipeline.sh submit --only $P --datasets duke,tcga_breast
bash pipeline.sh status
```

Conversion, phase records and radiomics are CPU jobs. Without a CPU grant in `ACCOUNT` the stages say `BLOCKED` and download
nothing. `fetch` also gets the I-SPY2 tables (about 45 MB, no images); step 10 reads the clinical workbook
`$S/external/ispy2/meta/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx`.

**Without a CPU grant:** `export CPU_ON_GPU=1` instead of `ACCOUNT`/`PARTITION`, in every shell that runs `pipeline.sh`.
Each of these jobs then takes one GH200 on the GPU account and runs many processes side by side on its 72 cores (one GPU
is billed like 72 cores or 119 GB). The GPU is not used. The jobs count against the 400 GPU-h (ledger kind `pack`).
Downloads stay on the login node. Duke conversion and radiomics passed a GH200 test on synthetic data (2026-12-24,
`docs/acceptance.md`); the MAMA-MIA and TCGA conversions have not run on a node yet, so read their logs first. For the
3-study test of step 4, put `CPU_ON_GPU=1 PACK_WORKERS=3` before the `STAGE=radiomics` command.

`--datasets` selects the cohorts of the older external check. MAMA-MIA for the pooled study is fetched by `pooled_data`,
so it does not belong in that list. Downloads run on the login node and can take many hours; `submit` resumes them.

The Duke batches alternate download (login node) and conversion (CPU job), so `submit` stays open and waits for each
conversion: run it in `tmux`. If it is interrupted, run it again; converted series are not downloaded again. It stops when
more than 5% of a batch fails (`$S/external/duke/nifti/_conversion/conversion_report.csv`). The DICOM of the smaller
Oncotype download (stage `duke`) is deleted under the same check.

**Every patient must be accounted for.** The phase-records job compares each selected study with what was downloaded and
converted. Results are in `$S/pooled/completeness/`:

* `images_missing.csv`: studies never processed. No phase records are written and no GPU job starts. Run `submit` again.
* `images_review.csv`: studies that failed, have fewer phases than published, or a selection with another number of
  patients than published. At least 20 Duke patients are always here: their phases are missing, repeated or unreadable.

Read that list, then approve it once. The first command shows it with a code, the second approves exactly that list:

```bash
bash pipeline.sh approve images
bash pipeline.sh approve images <code>
```

If the list changes later, it needs a new approval. Check also `$S/pooled/phase_summary.json` (rule use and times per
collection) and `$S/pooled/phase_audit.csv` (excluded studies and why).

To start without the full Duke download, set `POOLED_DUKE_FULL=0`. The records then hold only the Duke series that are
already converted, and GPU jobs of `pipeline.sh` stay blocked because patients are missing. Do not use this for the final study: later records change the input, and with it every `train_id`.

### Step 2. Small segmentation test (optional)

```bash
STAGE=train SEG_ARRAY=4 bash segment_mri_core.slurm -- --steps 200
```

It makes the items, then trains the `final` fold for 200 steps. Look at the log, `loss.csv`, run time and memory. Wait
until both jobs have ended before step 3. The real job trains this fold again: a fold with fewer than 6,000 steps is
reported as a short run and never counts as done. This test is started by hand: put both jobs
into the GPU ledger with `bash configs/pooled/submit.sh --book=<job id>:0.5:seg_test`.

### Step 3. Segmentation and gate G-S

**First the TCGA masks** (`docs/datasets/tcga-breast-radiogenomics.md` §5.3). The `.les` files do not say where their
coordinates start or how slices are numbered. Run this on a compute node with the Python of step 10; it needs no GPU:

```bash
Z=<path of TCGA_Segmented_Lesions_UofC.zip>       # the fetch puts it below $S/external/tcga_breast/
$PY -m mribreast prepare-data tcga-les-check --lesions_zip $Z --phase_records $S/pooled/phase_records.csv \
  --out_dir $S/pooled/tcga_les/check
```

Read `report.json` and open the PNGs in `overlays/` (one per patient and convention). Then choose:

```bash
$PY -m mribreast prepare-data tcga-les-convert --lesions_zip $Z --phase_records $S/pooled/phase_records.csv \
  --check_report $S/pooled/tcga_les/check/report.json --convention <the one you chose> --out_dir $S/pooled/tcga_les/masks
export TCGA_MASK_MANIFEST=$S/pooled/tcga_les/masks/mask_manifest.csv
```

If the report says `unresolved`, stop and look at the images. You can still choose with `--accept_unsupported "<reason>"`,
which is stored with the masks. Patients without a mask are listed in `conversion_audit.csv`.

```bash
PARTS=masks_automatic STAGE=fetch bash prepare_mama_mia.slurm       # login node, needs the token
export NNUNET_DUKE_MASKS=$S/mama_mia/raw/segmentations/automatic
bash pipeline.sh submit --only pooled_seg
```

Then read, under `$S/pooled/segmentation/`:

* `evaluation/gate_g_s.json`: the gate (§4);
* `items/duke_expert/mapping_audit.csv`: expert masks left out, because they did not fit our Duke grid, because
  neither slice direction clearly matched the tumour box (`orientation_unclear`, expect about 8 %) or because the
  series they were drawn on is in no study we use (`series_not_in_phase_records`);
* `predict/qc_sheet.csv` and `predict/qc_sheet/*.png`: 30 predicted Duke masks for you to review. The code does not read
  your verdict, so stop here yourself if the masks look wrong;
* `unified/unified_summary.json`: masks per collection and known limits;
* `completeness/masks_review.csv`: patients without a usable tumour mask (none, empty or unreadable). Approve with
  `bash pipeline.sh approve masks`, as in step 1. TCGA is separate (`approve masks_tcga`) and is needed only for the
  final models (step 9).

Features and training wait for this check, so run `submit` again after the segmentation job has finished.

**Warning.** The content of the mask manifest, the phase records and the feature tables is part of every `train_id`. If
you add TCGA masks after the study has started, all later runs get new ids and earlier runs cannot be validated again.
Supply the TCGA masks here if you can.

### Step 4. Features, after a 3-study test

```bash
STAGE=radiomics RADIOMICS_SHARDS=1 bash pooled_features.slurm submit -- --limit 3
STAGE=mricore bash pooled_features.slurm submit -- --limit 3
```

The first job also compiles PyRadiomics (built on the x86_64 login node, not yet in a job; `docs/radiomics.md`, "Installation"). Check
`$S/pooled/features/{radiomics,mricore}/*_limit3*.csv`. Then run all studies:

```bash
bash pipeline.sh submit --only pooled_features
```

`early_clipped_fraction` in `mricore/mricore_pooled_audit.csv` is 0 with the study setting (decision 3 in §6). Look at the number of failed
studies in `status`.

### Step 5. One gate run to measure GPU time

```bash
POOLED_RUNS=G01 bash pipeline.sh submit --only pooled
bash configs/pooled/submit.sh --status G01                          # when it has finished: "G01 measured ... h"
bash configs/pooled/submit.sh --set-hours-3d=<that number>          # all estimates now use it
bash configs/pooled/submit.sh --list                                # the plan with the measured time
```

G01 needs a passed gate G-S. It is one job with five trainings (five folds, one seed). The budget assumes 2 h per 3D
training (an upper estimate; one v1 job suggests much less). The hard limit for the whole study is 400 GPU-h. Two notes:

* G01 also fills the crop cache for its patients, which makes it slower.
* G01 has no I-SPY2 patients. Folds that train on I-SPY2 have more batches per epoch; `submit.sh` multiplies the measured
  hours by 1.6 to 2.4 for them. Enter the hours as printed, without a factor of your own.

Then decide about the deferred runs (decision 4) before you fix the plan. O08 and O09 (index phases) are approved: start them
first, in step 8.

Also check the G02 manifest later: `initial_weights.tensors_loaded` must be 102.

**Warm-up.** The first submit of G01/G02, and later of the study runs, also queues a job `pool_prepare` that builds the
image crops once; the trainings wait for it. If it fails, read `$S/pooled_v1/slurm/pool_prepare-*`, fix the cause and run
submit again: the waiting jobs are cancelled and queued again. It uses one GPU node for CPU work (estimate 1.5 h each)
because CPU nodes have no `ML-bundle` module. Do not set `POOLED_WARMUP=cpu`, also not with a CPU grant. `0` switches it off.

### Step 6. Gates G-init and G-HR

```bash
bash pipeline.sh submit --only pooled     # submits G02; the study runs say WAITING
# after G01 and G02 are validated:
bash pipeline.sh submit --only pooled     # writes runs/pooled/gates/decision.json
bash pipeline.sh status
```

### Step 7. Fix the analysis plan

See §5. Nothing below starts before the plan is fixed **and committed**.

### Step 8. Study runs

```bash
bash pipeline.sh submit --only pooled                                 # tiers gates + primary
POOLED_TIERS=secondary bash pipeline.sh submit --only pooled          # after the primary tier
POOLED_TIERS=optional bash pipeline.sh submit --only pooled           # strict pCR, Duke box crops
POOLED_RUNS="O08 O09" bash pipeline.sh submit --only pooled           # single runs of any tier, by prefix
bash configs/pooled/submit.sh --status                                # state of every run, and the budget
```

One training of P02 gives all receptor targets, so there are no separate HR, HER2, ER, PR or subtype runs. The limit of
400 GPU-h is enforced: `BLOCKED: GPU budget` means that the run would pass it, `DEFERRED` that it would take hours which
planned runs or the rerun reserve need. The R3 pilot is `POOLED_RUNS=G03` (deferred); one more `submit` after it writes gate
G-R3.

### Step 9. TCGA, the last step of paper B

Do this only when every other choice is final and the TCGA masks are in the unified manifest (rows with
`mask_origin=tcga_lesion`).

```bash
POOLED_RUNS=F01 POOLED_FINAL=1 bash pipeline.sh submit --only pooled
```

Each head of the final model can be evaluated with one setting only. A second setting is refused.

### Step 10. Tables and figures

One GPU job per paper, booked in the GPU ledger (1.5 GPU-h each, a guess). The script was tested with fakes only, not on
Helios:

```bash
bash pooled_paper.slurm submit pcr --dry-run
bash pooled_paper.slurm submit pcr            # -> runs/pooled/paper_a
bash configs/oncotype_two/submit.sh           # the two Oncotype runs of paper B's appendix; needs the new Duke conversion
bash pooled_paper.slurm submit receptor       # -> runs/pooled/paper_b, after the two Oncotype runs are evaluated
```

The job writes all tables and figures that need no images first, then repeats with `--render_images` (Fig 6, site probe). If
the second step fails, the tables are kept. For commands on a compute node by hand (`$PY`, step 3) use the newest finished
environment: `PY=$(dirname "$(ls -t $S/.venvs/aarch64/runtime-*/.ready | head -n 1)")/bin/python`, after
`module load ML-bundle` and `export PYTHONNOUSERSITE=1 PYTHONPATH=src`.

Read `slots.csv` and `paper_report.md` first: they say what is done, incomplete or pending. q values are provisional while
any pre-specified test is pending. Never share `private/`. Details: `docs/article/figures-and-tables.md`, "Pooled papers".

### When a job fails

* Logs: `$S/pooled_v1/slurm/` (study runs), `$S/slurm/` (data and features), `$S/pooled/segmentation/pooled_seg_*`.
* Fix the cause and run `submit` again. Finished folds and finished seeds are kept.
* Only one `submit` runs at a time (`runs/pooled/submit.lock`). A second one stops and names the host and process of the
  first. The lock of a killed `submit` is taken over on the same login node; on another one, remove it as the message says.
* A segmentation, feature or preparation job behind a failed one never starts. `submit` names it, cancels it and submits
  the step again; `status` shows it as `can never start`.
* If a training failed, its validation job can wait for ever (`DependencyNeverSatisfied`). `submit` says so, cancels that one
  job and submits the run again. If only the evaluation failed, only the evaluation is repeated.
* `CHANGED INPUTS`: a finished training read another version of a file (cohort, phase records, masks or features) than the
  one there now. Its results do not belong to the current data. Restore the file, or move the old results aside and use
  `--force`. A change of the images themselves is found by the evaluation, not by this check.

### Back up after each stage

Scratch is purged and holds the only copy. A new segmentation model gives new masks and with them new `train_id`s, so lost
masks mean that finished trainings must be repeated. Copy to group storage (`hpc-fs` shows its free space) after steps 1, 3, 4
and 8; commands not tried:

```bash
B=<group storage>/mri_brest_pooled; mkdir -p $B
rsync -a $S/pooled/ $B/pooled/                                   # phase records, approvals, masks, segmentation model, features
rsync -a $S/external/duke/nifti $S/mama_mia/converted $B/images/ # large: about 210 GB
rsync -a $S/pooled_v1/checkpoints $B/                            # after step 8
rsync -a runs/pooled $B/runs/                                    # ledger, gate decision, evaluations
```

## 4. Gates

| Gate | Passes when | If it passes | If not |
|---|---|---|---|
| **G-S** segmentation | median Dice on held-out Duke ≥ 0.75 (the nnU-Net comparison is reported and does not decide; user, 2026-12-30) | go to step 4 | `incomplete`: no Dice of the fine-tuned model on held-out Duke; repeat only the evaluation: `STAGE=eval bash segment_mri_core.slurm`. `fail`: always blocks. Look at `dice_per_case.csv`, the mapping audit and the training loss |
| **G-init** backbone | always decides: the higher mean fold AUC for `hr_pos` wins; a difference below 0.01 means DenseNet121 | write the backbone into the plan | `gates.py` prints an error if the two runs are not comparable: fix that cause |
| **G-HR** positive control | the chosen backbone has mean fold AUC ≥ 0.60 | fix the plan, then the study runs | everything else is BLOCKED. Debug data, masks and training. Do not look at pCR or TN |
| **G-R3** (deferred tier) | five folds finished, training loss falls, mean AUC > 0.5 | R3 runs may start | R3 stays out; report that |

**Repeating G-init and G-HR after a fix.** A decision is never changed silently. Move the old decision file and the
outdated evaluations under `runs/pooled/gates/` aside, keep them, and write down why. Then run the gates again. Also say
so in the plan.

The gate runs never use I-SPY2 patients. They use one head and one seed, so they test the pipeline, not the full R2 model.

## 5. How to fix the analysis plan

File: `docs/article/analysis-plan-pooled.md`. The guard reads its first five lines, looks for open brackets, and checks Git.

1. Settle the decisions in §6 and change the plan text where needed.
2. Line 1: remove "— DRAFT" from the title.
3. Line 3: replace the paragraph that starts with "**DRAFT, 2026-12-22. Not yet fixed.**" by a line that **starts** with
   `Fixed on <YYYY-MM-DD>, before any pooled result was seen.` The word DRAFT must not remain in the first five lines.
4. §2: replace the bracket `[to fill from configs/pooled/base.conf: ...]` with the backbone from G-init and the settings
   in `configs/pooled/README.md` ("Settings of R2 and why"). No `[to fill` may remain anywhere in the file.
5. Commit it. The commit is the timestamp:

```bash
git add docs/article/analysis-plan-pooled.md
git commit -m "Fix the pooled analysis plan"
```

6. If you committed on another machine, pull on Helios while no job is queued. `bash pipeline.sh status` must then show
   `plan  fixed`.

After that, every change is a dated entry under *Amendments* in the plan.

## 6. Open decisions before the plan is fixed

"Recommendation" is given only where the project documents contain one.

| # | Decision | Now in the code | Why it matters | Recommendation in the docs |
|---|---|---|---|---|
| 1 | **Late phase after the early one** (**decided 2026-12-23: yes**) | the late phase is chosen only among phases after the early phase | without it, a study with a late first post-contrast phase would use one phase as both early and late. The rule was added during implementation | done: in the plan (`docs/imaging.md` §9b) |
| 2 | **Balanced batches: `balanced_group`** (**decided 2026-12-23: yes**) | DUKE, ISPY2 and ISPY1+NACT in equal parts | the design says "collections". With `balanced_collection`, the 64 NACT patients would repeat several times per epoch | done: in the plan |
| 3 | **Intensity clipping for the MRI-CORE embeddings** (**decided 2026-12-30: minimum to maximum of each slice**) | `--intensity per_slice` | on 120 studies the original pre-contrast percentiles saturated 83 % of the lesion voxels on average, the percentiles of each phase 45 %, this setting none. The enhancement map keeps the scale between the phases. R2 is not affected: it clips at 4 | decided by the user; say it in both papers |
| 4 | **Which runs to keep within 400 GPU-h** | P7b is built. Planned: gates, primary, secondary and optional tier, 268.9 GPU-h, plus 7.5 for crop warm-ups, 70 for segmentation and embeddings, 1.7 for the Oncotype appendix and 40 in reserve = 388.1 (estimates). Deferred: index phases (O08, O09: approved, first to run), the other initialisation, R2-seg, R3, internal pCR CV, four more outer seeds | analyses that stay undone must leave the plan, or q values stay provisional | measure G01, enter the hours, look at `--list`, then remove what does not fit from the plan before fixing it |
| 5 | **Five outer seeds or ensemble members** | O25 and O26 repeat the whole procedure with four more seeds (246 GPU-h, estimate): deferred, they do not fit. Every evaluation already gives the spread of its five ensemble members | the plan (§4, "Both", item 6) asks for outer seeds. Members vary initialisation, sampling and augmentation, but not the inner split | members do not replace outer seeds (`configs/pooled/README.md`). If you drop O25/O26, change the plan text |
| 6 | **Rule for G-R3** | five folds finished, loss finite and falling, mean AUC > 0.5 | the design only says "trains stably" | the rule is a proposal: accept it, change it, or drop R3 |
| 7 | **I-SPY2 treatment arm** (**decided 2026-12-23: side analysis, no q value**) | `T0+arm` against `T0` inside I-SPY2, cross-validated, table S6. Arms with fewer than 30 patients in the fit rows are pooled. No q value | the plan lists it among the secondary analyses (§4, A5), which share one q family, but does not say whether it is a test | done: in the plan (§4, A5) |
| 8 | **Scale of the random-effects summary** | AUCs are combined on the logit scale, ΔAUC on its own scale (DerSimonian–Laird) | the plan does not say it. With three collections the prediction interval is very wide on any scale | none stated. Write the method into the plan |
| 9 | **One q-value family per paper** | all secondary tests of a paper form one Benjamini–Hochberg family: 52 tests in paper A, 45 in paper B | an unfinished optional analysis keeps every q value provisional. Cutting tests changes the family | matches the plan ("within each paper"). Fix the final list together with decision 4 |
| 10 | **Checkpoint ties** (**decided 2026-12-23: yes**) | at equal inner AUC, the epoch with the lower inner loss (`checkpoint_tie_break=val_loss`) | the old rule keeps the earliest epoch, which can be the untrained epoch 0. A training choice made before any real result | done: in the plan. Changing it later changes every image `train_id` |
| 11 | **Heads selected on TN** (**decided 2026-12-24: yes, one network**) | HR+, HER2+, ER+, PR+, subtype and grade 3 come from networks whose checkpoints were selected on TN | part of "one model, all targets". A weak result for such a target may partly reflect this | confirmed by the user; say it in the paper |

Also correct or confirm in the plan text:

* The plan says that α comes from inner cross-validation. The code chooses it on one inner holdout, the threshold patients.
  The penalty of the logistic regressions does use inner cross-validation.
* ER and PR are not recorded in I-SPY2, so they have no test and no fold there, and no pooled estimate (in the plan).
* G-HR is tested on the better of the G01/G02 runs, with one head and one seed, inside DUKE and UCSF only.
* The rule of gate G-S was changed after its result was seen (2026-12-30, nnU-Net comparison no longer decides): say so
  and give both numbers (analysis plan, *Amendments*).
* The input scaling of the MRI-CORE embeddings was changed twice after tests on images (2026-12-30): state it in Methods
  and ESM S8 of both papers (analysis plan, *Amendments*).
* The predicted Duke masks were reviewed on 30 random patients, not by a radiologist; Breast_MRI_563 and Breast_MRI_727 stay in
  and are noted as doubtful. Report it with the size and side check (`docs/segmentation-mri-core.md`, review of 2026-12-30).
* If no TCGA masks can be made, the TCGA analysis must leave the plan. If they can, name the chosen `.les` convention.
