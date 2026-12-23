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

* Without `--only`, `submit` also runs the Oncotype campaign, the target campaign and the external checks. The steps
  below use `--only`.
* Start pooled runs through `pipeline.sh`, not `configs/pooled/submit.sh`. Only `pipeline.sh` records job ids, so only it
  knows that a run is already queued.
* Do not edit, pull or switch the checkout while jobs are queued. Jobs run the code as it is when they start.
* Below, `S` is the `SCRATCH` value in `configs/campaign/base.conf`. Set it once per shell: `S=<that path>`. Scratch is
  purged from time to time.

## 1. What you must supply

| Item | Where | Needed for | Without it |
|---|---|---|---|
| MRI-CORE checkpoint `mri_foundation.pth` (435,830,190 bytes; Google Drive, link in the `mri_foundation` README) | `<project>/../mri_foundation/pretrained_weights/` (or set `MRI_FOUNDATION_REPO`) | segmentation, embeddings, R3 | `pooled_seg` says BLOCKED, so nothing after it can start. The repository and the SAM weights are fetched for you |
| MedicalNet ResNet18 `resnet_18_23dataset.pth` (source and licence note: `configs/pooled/README.md`) | `$S/weights/medicalnet/` (or set `MEDICALNET_WEIGHTS`) | G02, and R2 if G-init chooses it | G02 waits, and so does everything after G-init |
| Synapse token (free account, scopes *view* and *download*) | the environment of the login shell only (§2) | MAMA-MIA images and masks | `pooled_data` starts nothing |
| nnU-Net predictions for the Duke cases (MAMA-MIA automatic masks, 49.7 MB for all collections) | step 3 fetches them | second half of gate G-S | G-S is `incomplete` and blocks |
| TCGA lesion masks as a mask manifest | `TCGA_MASK_MANIFEST` | the TCGA test (F runs) | every TCGA patient is dropped and the F evaluation fails. **No command in this repository makes these masks yet**, because the coordinate convention of the `.les` files is unverified (`docs/datasets/tcga-breast-radiogenomics.md`, TC-D-TCGA-07) |
| CPU account and partition | `ACCOUNT`, `PARTITION` | download, conversion and radiomics jobs | the Slurm default is used; only the GPU grant has been verified |

**Storage on scratch (estimates).** The temporary 350 GB of Duke DICOM is accepted (user, 2026-12-23), but the free space
must be checked on Helios first: step 0. If nothing is deleted, the parts below add up to roughly 600–700 GB.

| Part | Size |
|---|---|
| Duke full cohort, DICOM | about 350 GB, until you delete it |
| Duke full cohort, NIfTI | about 90–130 GB |
| MAMA-MIA images of ISPY1, ISPY2, NACT | 50 GB downloaded, plus a converted copy |
| TCGA DICOM | 16 GB, plus NIfTI |
| 3D crop cache | about 18 MB per study, so about 40 GB for about 2,150 studies |

Delete `$S/external/duke/download` only when `status` shows `duke_full: all selected series converted`.

## 2. The Synapse token

Type this in the login shell inside `tmux`, then paste the token at the silent prompt:

```bash
read -rs SYNAPSE && export SYNAPSE
```

The token then appears neither on the screen nor in the shell history. Never put it in a file, a config, a job or a
command line. The scripts use it for the login-node download only and never pass it to a job. When the download is
finished: `unset SYNAPSE`.

## 3. Steps

### Step 0. Check the free space on Helios (before any download)

- [ ] Quota and use of scratch. The commands are not tried yet; `hpc-fs` is Cyfronet's own quota tool:

```bash
hpc-fs                     # quota and use per file system
df -h "$S"                 # whole file system, not your quota
du -sh "$S"                # what this project uses already (can be slow)
```

- [ ] At least **700 GB** free: go on with step 1.
- [ ] Less than 700 GB but at least 450 GB free: go on, but delete the Duke DICOM as soon as `status` shows
  `duke_full: all selected series converted`, and before the segmentation and the crop cache.
- [ ] Less than 450 GB free: stop. Free space or ask for more first. Do not start with `POOLED_DUKE_FULL=0` as a
  workaround for the final study (step 1 says why).
- [ ] The limit on the number of files, if `hpc-fs` shows one: the full Duke DICOM has very many small files.

Write the result (date, free space) into `docs/acceptance.md`. All sizes are estimates.

### Step 1. Data

```bash
P=env,fetch,external,pooled_data
bash pipeline.sh plan   --only $P --datasets duke,tcga_breast
bash pipeline.sh submit --only $P --datasets duke,tcga_breast
bash pipeline.sh status
```

`--datasets` selects the cohorts of the older external check. MAMA-MIA for the pooled study is fetched by `pooled_data`,
so it does not belong in that list. Downloads run on the login node and can take many hours; `submit` resumes them.

Check before you go on: `$S/pooled/phase_summary.json` (rule use and times per collection) and
`$S/pooled/phase_audit.csv` (excluded studies and why).

To start without the full Duke download, set `POOLED_DUKE_FULL=0`. The records then hold only the Duke series that are
already converted. Do not use this for the final study: later records change the input, and with it every `train_id`.

### Step 2. Small segmentation test (optional)

```bash
STAGE=train SEG_ARRAY=4 bash segment_mri_core.slurm -- --steps 200
```

It makes the items, then trains the `final` fold for 200 steps. Look at the log, `loss.csv`, run time and memory. Wait
until both jobs have ended before step 3. The real job trains this fold again, because the settings differ.

### Step 3. Segmentation and gate G-S

```bash
PARTS=masks_automatic STAGE=fetch bash prepare_mama_mia.slurm       # login node, needs the token
export NNUNET_DUKE_MASKS=$S/mama_mia/raw/segmentations/automatic
# export TCGA_MASK_MANIFEST=<manifest>    # when it exists; see the warning below
bash pipeline.sh submit --only pooled_seg
```

Then read, under `$S/pooled/segmentation/`:

* `evaluation/gate_g_s.json`: the gate (§4);
* `items/duke_expert/mapping_audit.csv`: expert masks that did not fit our Duke grid;
* `predict/qc_sheet.csv` and `predict/qc_sheet/*.png`: 30 predicted Duke masks for you to review. The code does not read
  your verdict, so stop here yourself if the masks look wrong;
* `unified/unified_summary.json`: masks per collection and known limits.

**Warning.** The content of the mask manifest, the phase records and the feature tables is part of every `train_id`. If
you add TCGA masks after the study has started, all later runs get new ids and earlier runs cannot be validated again.
Supply the TCGA masks here if you can.

### Step 4. Features, after a 3-study test

```bash
STAGE=radiomics RADIOMICS_SHARDS=1 bash pooled_features.slurm submit -- --limit 3
STAGE=mricore bash pooled_features.slurm submit -- --limit 3
```

The first job also compiles PyRadiomics, which has not been tried on Helios (`docs/radiomics.md`, "Installation"). Check
`$S/pooled/features/{radiomics,mricore}/*_limit3*.csv`. Then run all studies:

```bash
bash pipeline.sh submit --only pooled_features
```

Look at `early_clipped_fraction` in `mricore/mricore_pooled_audit.csv` (decision 3 in §6), and at the number of failed
studies in `status`.

### Step 5. One gate run to measure GPU time

```bash
POOLED_RUNS=G01 bash pipeline.sh submit --only pooled
grep pooled.train.G01 $S/pipeline/jobs.tsv                          # the job id
sacct -j <id> -o JobID,State,Elapsed,MaxRSS                         # when it has finished
```

G01 needs a passed gate G-S. It is one job with five trainings (five folds, one seed), so `Elapsed / 5` is the time of one
training. The budget assumes 2 h per 3D training (estimate); the limit for the whole study is 400 GPU-h. Two caveats:

* G01 also fills the crop cache for its patients, which makes it slower.
* G01 has no I-SPY2 patients. Folds that train on I-SPY2 have more batches per epoch and take longer.

Use the result to choose the optional runs (decision 4).

### Step 6. Gates G-init and G-HR

```bash
bash pipeline.sh submit --only pooled     # submits G02; the study runs say WAITING
# after G01 and G02 are validated:
bash pipeline.sh submit --only pooled     # writes runs/pooled/gates/decision.json
bash pipeline.sh status
```

### Step 7. Fix the analysis plan

See §5. Nothing below starts before the plan is fixed **and committed**. Wait for task P7b first (decision 4): it changes
which runs exist.

### Step 8. Study runs

```bash
bash pipeline.sh submit --only pooled                                 # tiers gates + primary
POOLED_TIERS=secondary bash pipeline.sh submit --only pooled          # after the primary tier
POOLED_RUNS="O01 O07" bash pipeline.sh submit --only pooled           # single runs of any tier, by prefix
```

The estimated hours of every run: `bash configs/pooled/submit.sh --list`. Nothing in the code enforces the 400 GPU-h limit,
so add up what you submit. The tiers are as built today; P7b will change them. The R3 pilot is `POOLED_RUNS=G03`; one more
`submit` after it writes gate G-R3.

### Step 9. TCGA, the last step of paper B

Do this only when every other choice is final and the TCGA masks are in the unified manifest (rows with
`mask_origin=tcga_lesion`).

```bash
POOLED_RUNS=F01 POOLED_FINAL=1 bash pipeline.sh submit --only pooled
```

Each final model can be evaluated with one setting only. A second setting is refused.

### Step 10. Tables and figures

The login node has no suitable Python, and there is no job script for this step. Use an interactive GH200 job (this
command sequence has not been tried):

```bash
srun -A <gpu-account> -p plgrid-gpu-gh200 --gres=gpu:1 -c 8 --mem=48G -t 2:00:00 --pty bash -l
S=<SCRATCH>; export PYTHONNOUSERSITE=1; module load ML-bundle; export PYTHONNOUSERSITE=1 PYTHONPATH=src
ls -d $S/.venvs/aarch64/runtime-*/        # built by the training jobs; use the one named in a training log
PY=<that directory>/bin/python
$PY -m mribreast paper --study pcr --journal radiology-ai --validation_root runs/pooled/validation \
  --checkpoint_root $S/pooled_v1/checkpoints --segmentation_dir $S/pooled/segmentation/evaluation \
  --out runs/pooled/paper_a --render_images
$PY -m mribreast paper --study receptor --journal eur-radiol --validation_root runs/pooled/validation \
  --checkpoint_root $S/pooled_v1/checkpoints --segmentation_dir $S/pooled/segmentation/evaluation \
  --oncotype_root runs/campaign_v2/validation --out runs/pooled/paper_b --render_images
```

Read `slots.csv` and `paper_report.md` first: they say what is done, incomplete or pending. q values are provisional while
any pre-specified test is pending. Never share `private/`. Details: `docs/article/figures-and-tables.md`, "Pooled papers".

### When a job fails

* Logs: `$S/pooled_v1/slurm/` (study runs), `$S/slurm/` (data and features), `$S/pooled/segmentation/pooled_seg_*`.
* Fix the cause and run `submit` again. Finished folds and finished seeds are kept.
* If a training failed or reached its 48 h limit, its validation job can stay pending with the reason
  `DependencyNeverSatisfied`. The pipeline then keeps reporting the run as `queued`. Cancel that job
  (`scancel <validate job id>`), then run `submit` again.

## 4. Gates

| Gate | Passes when | If it passes | If not |
|---|---|---|---|
| **G-S** segmentation | median Dice on held-out Duke ≥ 0.75, and ≥ nnU-Net − 0.05 on the same cases | go to step 4 | `incomplete`: nnU-Net masks are missing. Set `NNUNET_DUKE_MASKS` and repeat only the evaluation: `STAGE=eval bash segment_mri_core.slurm`. Or decide to accept it with `POOLED_ACCEPT_GS_INCOMPLETE=1` on every `submit`, and report that. `fail`: always blocks. Look at `dice_per_case.csv`, the mapping audit and the training loss. The nnU-Net was trained on these patients, so it is an optimistic comparator |
| **G-init** backbone | always decides: the higher mean fold AUC for `hr_pos` wins; a difference below 0.01 means DenseNet121 | write the backbone into the plan | `gates.py` prints an error if the two runs are not comparable: fix that cause |
| **G-HR** positive control | the chosen backbone has mean fold AUC ≥ 0.60 | fix the plan, then the study runs | everything else is BLOCKED. Debug data, masks and training. Do not look at pCR or TN |
| **G-R3** (optional tier) | five folds finished, training loss falls, mean AUC > 0.5 | R3 runs may start | R3 stays out; report that |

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
5. §2: remove the note that the late-phase rule "still needs the user's confirmation" once you have decided it.
6. Commit it. The commit is the timestamp:

```bash
git add docs/article/analysis-plan-pooled.md
git commit -m "Fix the pooled analysis plan"
```

7. If you committed on another machine, pull on Helios while no job is queued. `bash pipeline.sh status` must then show
   `plan  fixed`.

After that, every change is a dated entry under *Amendments* in the plan.

## 6. Open decisions before the plan is fixed

"Recommendation" is given only where the project documents contain one.

| # | Decision | Now in the code | Why it matters | Recommendation in the docs |
|---|---|---|---|---|
| 1 | **Late phase after the early one** | the late phase is chosen only among phases after the early phase | without it, a study with a late first post-contrast phase would use one phase as both early and late. The rule was added during implementation | confirm it and keep it in the plan (`docs/imaging.md` §9b) |
| 2 | **Balanced batches: `balanced_group`** | DUKE, ISPY2 and ISPY1+NACT in equal parts | the design says "collections". With `balanced_collection`, the 64 NACT patients would repeat several times per epoch | none stated. `base.conf` uses `balanced_group`; if you keep it, say so in the plan |
| 3 | **Intensity clipping for the MRI-CORE embeddings** | each phase is scaled with the pre-contrast percentiles and clipped to [0, 1] | strongly enhancing lesions can saturate in the early and late inputs of R1 and R1-mt. The alternative is `--intensity per_volume`, which removes the enhancement scale between phases. R2 is not affected: it clips at 4 | look at `early_clipped_fraction` on the first real run, then decide (`docs/segmentation-mri-core.md` §10) |
| 4 | **Which optional runs to keep within 400 GPU-h** (pending task P7b) | the limit is decided (user, 2026-12-23): at most 400 GPU-h for the whole study, including segmentation, embeddings, gates and R3. Today the code trains one R2 per main target: gates + primary + secondary 166 GPU-h, segmentation and embeddings 35–70, optional tier about 1,196 more (all estimates) | the full plan does not fit, and analyses that stay undone must leave the plan. "One model, all targets" is approved: one trained R2 will be evaluated on all its heads. It is **not built yet**; P7b builds it and proposes the optional runs that fit | wait for P7b, measure G01, then choose before fixing the plan |
| 5 | **Five outer seeds or ensemble members** | O25 and O26 repeat the whole procedure with four more seeds (240 GPU-h, estimate). Every evaluation already gives the spread of its five ensemble members | the plan (§4, "Both", item 6) asks for outer seeds. Members vary initialisation, sampling and augmentation, but not the inner split | members do not replace outer seeds (`configs/pooled/README.md`). If you drop O25/O26, change the plan text |
| 6 | **Rule for G-R3** | five folds finished, loss finite and falling, mean AUC > 0.5 | the design only says "trains stably" | the rule is a proposal: accept it, change it, or drop R3 |
| 7 | **I-SPY2 treatment arm** | not implemented. The slot stays pending | the plan lists it (§4, A5), and pCR in I-SPY2 depends on the arm | none stated. Implement it, or remove it from the plan and name it as a limitation |
| 8 | **Scale of the random-effects summary** | AUCs are combined on the logit scale, ΔAUC on its own scale (DerSimonian–Laird) | the plan does not say it. With three collections the prediction interval is very wide on any scale | none stated. Write the method into the plan |
| 9 | **One q-value family per paper** | all secondary tests of a paper form one Benjamini–Hochberg family: 52 tests in paper A, 45 in paper B | an unfinished optional analysis keeps every q value provisional. Cutting tests changes the family | matches the plan ("within each paper"). Fix the final list together with decision 4 |

Also correct or confirm in the plan text:

* The plan says that α comes from inner cross-validation. The code chooses it on one inner holdout, the threshold patients.
  The penalty of the logistic regressions does use inner cross-validation.
* ER and PR are not recorded in I-SPY2, so they have no test and no fold there.
* G-HR is tested on the better of the G01/G02 runs, with one head and one seed, inside DUKE and UCSF only.
* If G-S was accepted as `incomplete`, say so.
* If no TCGA masks can be made, the TCGA analysis must leave the plan.
