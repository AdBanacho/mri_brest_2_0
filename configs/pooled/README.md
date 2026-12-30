# Pooled study: pCR (paper A) and virtual biopsy (paper B)

**Step by step on Helios: `docs/pooled-runbook.md`.** Design: `docs/research/pooled-design.md`. Plan: `docs/article/analysis-plan-pooled.md`. Nothing here has run on Helios
yet. All settings below are fixed before any pooled result is seen; none may be tuned on a held-out collection.

```bash
bash configs/pooled/submit.sh --list       # runs, trainings, estimated hours
bash configs/pooled/submit.sh --dry-run    # what would be submitted, and why the rest waits
bash configs/pooled/submit.sh --status     # every run: done, changed inputs, queued, failed; the GPU budget
bash pipeline.sh submit --only pooled      # tiers gates + primary
```

`pipeline.sh` and `submit.sh` are equivalent here: `submit.sh` keeps its own ledger of job ids and hours
(`runs/pooled/ledger.tsv`), so neither submits a queued run twice. Starting a run with `run_experiment.sh` by hand is refused,
because it would miss the ledger.

| File | Role |
|---|---|
| `base.conf` | every fixed setting and one function per model (`r2`, `two_d`, `r3`, `frozen`, `final_model`, ...) |
| `guard.sh` | the hard guard, used by `submit.sh` and by the controller itself |
| `gates.py` | reads the gate evaluations only, writes `runs/pooled/gates/decision.json` |
| `budget.sh` | the 400 GPU-h limit, hours per kind of run, the job ledger |
| `submit.sh` | crop warm-up, tiers, budget list, skips finished and queued runs, finds changed inputs and stuck validations |
| `<slot>_<model id>__<what>.conf` | one run; the file name is its `experiment_id` |

**Names.** `reporting/pooled_runs.py` takes the model id from the token between `_`: `R1 R1-mt R2 R2-pre R2-scratch R2-seg
R2-2D R3 RAD`. `R2` is the initialisation G-init chose; the other one is submitted as `R2-other` files whose
`experiment_id` becomes `R2-pre` or `R2-scratch`. F, AGE+R2 and RAD+T0 are the fusion branch of the R2 / RAD runs.
`tests/unit/test_pooled_configs.py` checks every file, for both gate outcomes, against the reporting code.

**One model, all receptor targets.** A run file may evaluate several output heads of its one training
(`evaluate_heads`, key `eval_head`, `docs/protocol.md` §1.8):

| Training | Main target (checkpoints are selected on it) | Heads evaluated as well |
|---|---|---|
| P01, S03, O07 and every other pCR run | pCR | none |
| P02 | TN | HR+, HER2+, ER+, PR+, subtype; each with its own AGE model and fusion weight |
| S04 (2D) | TN | HR+, HER2+, ER+, PR+ |
| F01 (TCGA) | TN | HR+, HER2+, ER+, PR+, subtype |
| O14 (inside Duke) | TN | HR+, HER2+, ER+, PR+, grade 3 |

pCR keeps its own training: it is the primary endpoint of paper A, so its checkpoints are selected on pCR. The pCR head of
P02 is never evaluated. Thresholds, recalibration and fusion weight are fitted per head on inner patients. Checkpoints are
not: they are the best ones for TN, which can cost the other heads some performance. The manifest and the tables say so.

## Settings of R2 and why

| Setting | Value | Reason |
|---|---|---|
| Backbone | DenseNet121 from scratch, or ResNet18 with MedicalNet weights | decided by gate G-init |
| Input | `dce4`: pre, early, late, enhancement map | design section 4; the same for every collection |
| Phases | `phase_selection=time` | fixed rule for every protocol. It does not make the timing comparable: "early" is about 135 s in I-SPY2, 210 s in Duke, 376–420 s in UCSF (design §2.3). Index 0-2 is the sensitivity run |
| Crop | 96 x 96 x 96 voxels at 1 mm, lesion centred | 96 mm holds most lesions with surrounding tissue; 1 mm is between the in-plane and slice spacings; one size for every collection |
| Lesion masks | `mixed` (expert where available, else ours); missing or empty = dropped and listed, invalid = error | one image source rule; no silent whole-image fallback |
| Augmentation | `light`: flips, +-10 % intensity | conservative; no operation that changes lesion size or enhancement pattern |
| Loss | cross-entropy per head, heads weighted equally, missing labels masked | no loss weight left to tune |
| Heads | main target + er_pos, her2_pos, hr_pos, pcr_pooled, pr_pos, subtype4_hr, tn_hr | the study targets. grade3 is a head in O14 only: no other collection records it, so the fold that holds out Duke would have no labels |
| Batches | 8, `balanced_group` | no collection dominates; 8 is a memory estimate for 96^3 |
| Optimiser | AdamW, lr 1e-4, weight decay 0.01, cosine | values of the Oncotype campaign (lr, epochs) and library default (weight decay), not tuned here |
| Epochs | 30, early stopping on inner validation AUC, patience 10 | campaign value; patience 10 lets the cosine schedule act |
| Checkpoint ties | `checkpoint_tie_break=val_loss`: at equal inner AUC the lower inner loss | small inner sets often tie, and the earliest epoch of a tie can be the untrained epoch 0. Confirmed by the user, 2026-12-23. Frozen features + LR select no checkpoint |
| Ensemble | mean of 5 seeds | design: less dependence on one initialisation |
| Inner split | `selection_split=separate`, 4 inner folds | checkpoint choice and threshold/recalibration/alpha use different patients |
| Recalibration | `platt` on inner rows | calibration is reported; ranking is unchanged |
| Threshold | balanced accuracy on inner rows | one pre-set rule for every model |
| Report unit | patient | DeLong needs independent rows |

R2-2D: the same on the largest lesion slice and its two neighbours, 24 slices (8 studies) per batch. R3: 8 slices of
192 x 192 at 0.5 mm (the same 96 mm). R1 / RAD: penalised logistic regression, penalty from inner CV. R1-mt: one hidden
layer of 128, lr 1e-3, batch 32. T0 = HR, HER2, age; AGE = age. Fusion weight from {0.25, 0.5, 0.75} on inner rows.

## Gates

| Gate | Runs | Rule |
|---|---|---|
| G-S | stage `pooled_seg` | `gate_g_s.json` must say `pass`. `incomplete` (no Dice on held-out Duke) and `fail` block. The nnU-Net comparison is reported and does not decide (user, 2026-12-30) |
| G-init | G01, G02 | hr_pos, 5-fold CV inside DUKE + UCSF-sagittal. Higher mean fold AUC wins; difference < 0.01 -> DenseNet121 |
| G-HR | the winner of G01/G02 | mean fold AUC >= 0.60 |
| G-R3 | G03 (deferred tier) | five folds finished, training loss finite and falling, mean AUC > 0.5. The design only says "trains stably": this rule is a proposal |

G-init and G-HR share runs: both ask for hr_pos, internal CV, no held-out label. The better of two is tested against
0.60, which is slightly optimistic. I-SPY2 patients are not in the cohort of these runs (one head, one seed), and
`gates.py` stops if it finds one, or any run that is not a gate run. A decision that exists is never changed silently.

**Guard.** Nothing starts before G-S. Every other run also needs G-init, G-HR and a fixed plan: no `DRAFT` in its first
lines, a line starting `Fixed on <date>`, no `[to fill`, and committed to Git. R3 also needs G-R3. TCGA runs (`F*`) also
need `POOLED_FINAL=1`; they are the last step and each can be evaluated only once. They
also need TCGA lesion masks in the unified manifest, which the guard does not check (`docs/pooled-runbook.md`, step 3).

## Budget

Hard limit: **400 GPU-h for the whole pooled study** (user, 2026-12-23), including segmentation, embeddings, gates,
evaluations, reruns and R3. **Hours are estimates, not measurements**: 2 h for a 3D training (one fold, one seed), scaled by
voxels from an assumed 9 h for 5 folds of the Oncotype model at 256x256x64. That job really took 0.91 h (v1, 27552671_0), so the
2 h are probably far too high; they stay as an upper estimate until G01 is measured. 2.6 h with the segmentation
decoder, 0.5 h in 2D, 3.5 h for R3; 0.05 h (3D) to evaluate one trained member for one head.

| Tier | GPU trainings | GPU-h | Content |
|---|---|---|---|
| gates | 10 | 20.5 | G01, G02: G-init, G-HR |
| primary | 60 + 30 CPU fits | 70.4 | P01 pCR (R2, T0, F); P02 TN and five heads (R2, AGE, AGE+R2); R1-mt; CPU fits on a job with one GPU (P03–P06, 4.6 GPU-h, a guess): R1, single-collection R1, RAD |
| secondary | 60 | 85.8 | S03/S04 R2-2D; F01 TCGA; O14 inside Duke with grade 3 |
| optional | 45 | 92.2 | O07 strict pCR; O10/O11 Duke box crops |
| crop warm-ups | – | 7.5 | 5 distinct caches (gate runs; all collections; Duke box; 2D; with TCGA), 1.5 h each |
| segmentation + embeddings | – | 70 | upper estimate, counted in full from the start |
| Oncotype appendix | – | 1.7 | two runs, `configs/oncotype_two/submit.sh` |
| rerun reserve | – | 40 | failed or repeated jobs |
| **planned total** | **175 + 30 CPU fits** | **388.1** | 11.9 GPU-h below the limit |
| deferred | 295 | 677 | below |

**Deferred: pre-specified, does not fit.** In the order in which they should return if G01 measures less than 2 h:

| Runs | Analysis | GPU-h | Why it ranks here |
|---|---|---|---|
| O08, O09 | phases by index instead of time | 61.5 | **approved by the user (2026-12-24)** as the sensitivity analysis of the phase times; start them first once G01 is measured |
| O05, O06 | the R2 initialisation G-init did not choose | 61.5 | G-init compares both on HR+ |
| O12, O13 | R2-seg | 79.5 | a variant of the method, no question of either paper |
| G03, O23, O24 | R3, fine-tuned MRI-CORE, and its pilot | 126 | R1 already tests the foundation model with frozen features |
| O27 | pCR inside Duke and inside I-SPY2 | 102.5 | extra to the plan: no pre-specified test uses it |
| O25, O26 | four more outer seeds | 246 | the five ensemble members show part of the spread, not the inner split |

Every test of the plan stays defined. While a deferred run is missing, its row says "pending" and the q values stay
provisional; dropping it needs a change of the plan text **before** the plan is fixed.

**How the limit is kept** (`budget.sh`, `submit.sh`):

* every submitted job is written to `runs/pooled/ledger.tsv` with its estimate; `sacct` replaces it by the measured time;
* a job that would take the committed hours above 400 is refused, in every tier, and also for segmentation and embeddings
  submitted by `pipeline.sh`. No option raises the limit;
* a deferred run also has to leave room for every planned run that has not started and for the reserve;
* measure first: after G01, `submit.sh` prints the measured hours of one training. Enter them once with
  `submit.sh --set-hours-3d=<hours>`; all estimates scale with it, and deferred runs that then fit become available. G01
  trains without I-SPY2, so its time is multiplied by the size of the other training folds: 1.77 for pCR runs, 1.62 for
  receptor runs, 2.42 for the TCGA model, 1 inside one collection (from the splits and the expected cohort sizes);
* the 70 GPU-h for segmentation and embeddings are kept until all these jobs have ended and their outputs exist; then only
  the measured hours count;
* one array task may need more than the 48 h job limit (O14, R3): the same training is then queued twice in a row. Finished
  ensemble members are kept, so the second job continues.

**Crop warm-up.** The lesion crops are cached per study (`$SCRATCH/pooled_v1/prepared/dce4`). Without a warm-up, runs that
start together ask for the same crops in a similar order: the file locks let one job build a crop while the others wait for
it on their GPUs. `submit.sh` therefore puts one job (`run_experiment.sh --prepare`, `pool_prepare`) before the trainings:

* one per distinct cache: crop settings, collections and the content of the cohort, phase, mask and box files. G01 and G02
  share one; so do all 3D runs on masks (P01, P02, O07, O14, ...). Runs on frozen features need none;
* trainings wait for it (`afterok`). If it fails, they can never start: the next `submit.sh` cancels them, repeats the
  warm-up (finished crops are kept) and submits them again;
* it is submitted only together with a run that the guard, the inputs and the budget allow, and is in the ledger (`warm`);
* it is finished when `$SCRATCH/pooled_v1/warmup/_prepare/*/prepare_manifest.json` names it and the cache directory exists.
  Crops missing after that (for example images converted again) are built by the training, as before;
* `POOLED_WARMUP=gpu` (default): one GPU for work that uses only CPUs, because CPU-only jobs do not go to the GPU account.
  `POOLED_WARMUP=cpu ACCOUNT=<CPU grant> PARTITION=<name>`: no GPU hours; the Python module and packages on CPU nodes are
  unverified, and x86_64 nodes have no `ML-bundle` module, so it is expected to fail there: do not use it. `POOLED_WARMUP=0`: no warm-up.

GPU jobs started by hand (for example `segment_mri_core.slurm`) must be booked: `submit.sh --book=<job id>:<hours>:<name>`.
`sacct` replaces the hours by the measured ones.

Seed spread: `predictions_members.csv` of each evaluation gives the five members at no extra cost (Table S6_members).
It varies initialisation, sampling and augmentation but not the inner split, so it does not replace O25/O26.

## MedicalNet weights

`MEDICALNET_WEIGHTS`, default `$SCRATCH/weights/medicalnet/resnet_18_23dataset.pth`. Source: Tencent MedicalNet,
`https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18`, file `resnet_18_23dataset.pth`; the page states the MIT
licence and credits a volunteer for the upload (the original is a zip linked from `https://github.com/Tencent/MedicalNet`; not
compared). Downloaded 2026-12-23 at revision `47a2b8bf9d562a8e3d8630d33470780e90f06857`, 131,992,196 bytes, SHA-256
`61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4`. No job or test downloads it. Without
the file G02 waits, and with it everything after G-init.
