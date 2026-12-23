# Pooled study: pCR (paper A) and virtual biopsy (paper B)

**Step by step on Helios: `docs/pooled-runbook.md`.** Design: `docs/research/pooled-design.md`. Plan: `docs/article/analysis-plan-pooled.md`. Nothing here has run on Helios
yet. All settings below are fixed before any pooled result is seen; none may be tuned on a held-out collection.

```bash
bash configs/pooled/submit.sh --list       # runs, trainings, estimated hours
bash configs/pooled/submit.sh --dry-run    # what would be submitted, and why the rest waits
bash pipeline.sh submit --only pooled      # tiers gates + primary
```

Submit through `pipeline.sh`. `configs/pooled/submit.sh` alone works too, but it does not record job ids, so a second call
can submit a queued run again.

| File | Role |
|---|---|
| `base.conf` | every fixed setting and one function per model (`r2`, `two_d`, `r3`, `frozen`, `final_model`, ...) |
| `guard.sh` | the hard guard, used by `submit.sh` and by the controller itself |
| `gates.py` | reads the gate evaluations only, writes `runs/pooled/gates/decision.json` |
| `submit.sh` | tiers, budget list, skips finished and queued runs |
| `<slot>_<model id>__<what>.conf` | one run; the file name is its `experiment_id` |

**Names.** `reporting/pooled_runs.py` takes the model id from the token between `_`: `R1 R1-mt R2 R2-pre R2-scratch R2-seg
R2-2D R3 RAD`. `R2` is the initialisation G-init chose; the other one is submitted as `R2-other` files whose
`experiment_id` becomes `R2-pre` or `R2-scratch`. F, AGE+R2 and RAD+T0 are the fusion branch of the R2 / RAD runs.
`tests/unit/test_pooled_configs.py` checks every file, for both gate outcomes, against the reporting code.

## Settings of R2 and why

| Setting | Value | Reason |
|---|---|---|
| Backbone | DenseNet121 from scratch, or ResNet18 with MedicalNet weights | decided by gate G-init |
| Input | `dce4`: pre, early, late, enhancement map | design section 4; the same for every collection |
| Phases | `phase_selection=time` | comparable contrast timing across protocols; index 0-2 is a sensitivity run |
| Crop | 96 x 96 x 96 voxels at 1 mm, lesion centred | 96 mm holds most lesions with surrounding tissue; 1 mm is between the in-plane and slice spacings; one size for every collection |
| Lesion masks | `mixed` (expert where available, else ours); missing or empty = dropped and listed, invalid = error | one image source rule; no silent whole-image fallback |
| Augmentation | `light`: flips, +-10 % intensity | conservative; no operation that changes lesion size or enhancement pattern |
| Loss | cross-entropy per head, heads weighted equally, missing labels masked | no loss weight left to tune |
| Heads | main target + er_pos, her2_pos, hr_pos, pcr_pooled, pr_pos, subtype4_hr, tn_hr | the study targets. grade3 is no auxiliary head: only Duke has it, so the fold that holds out Duke has no labels |
| Batches | 8, `balanced_group` | no collection dominates; 8 is a memory estimate for 96^3 |
| Optimiser | AdamW, lr 1e-4, weight decay 0.01, cosine | values of the Oncotype campaign (lr, epochs) and library default (weight decay), not tuned here |
| Epochs | 30, early stopping on inner validation AUC, patience 10 | campaign value; patience 10 lets the cosine schedule act |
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
| G-S | stage `pooled_seg` | `gate_g_s.json` must say `pass`. `incomplete` (no nnU-Net comparison) blocks unless `POOLED_ACCEPT_GS_INCOMPLETE=1`; `fail` always blocks |
| G-init | G01, G02 | hr_pos, 5-fold CV inside DUKE + UCSF-sagittal. Higher mean fold AUC wins; difference < 0.01 -> DenseNet121 |
| G-HR | the winner of G01/G02 | mean fold AUC >= 0.60 |
| G-R3 | G03 (optional tier) | five folds finished, training loss finite and falling, mean AUC > 0.5. The design only says "trains stably": this rule is a proposal |

G-init and G-HR share runs: both ask for hr_pos, internal CV, no held-out label. The better of two is tested against
0.60, which is slightly optimistic. I-SPY2 patients are not in the cohort of these runs (one head, one seed), and
`gates.py` stops if it finds one, or any run that is not a gate run. A decision that exists is never changed silently.

**Guard.** Nothing starts before G-S. Every other run also needs G-init, G-HR and a fixed plan: no `DRAFT` in its first
lines, a line starting `Fixed on <date>`, no `[to fill`, and committed to Git. R3 also needs G-R3. TCGA runs (`F*`) also
need `POOLED_FINAL=1`; they are the last step and each can be evaluated only once. They
also need TCGA lesion masks in the unified manifest, which the guard does not check (no command makes these masks yet).

## Budget

Limit: **400 GPU-h for the whole pooled study** (user, 2026-12-23), including segmentation, embeddings, gates and R3.
The tiers below are as built for one training per target. Task P7b (approved, **not built yet**) will evaluate all heads of
one R2 and choose the optional runs that fit; it will then update this section. A training is one fold with one seed. **Hours are estimates, not
measurements**: 2 h for a 3D training, scaled by voxels from about 9 h for 5 folds of the Oncotype model at 256x256x64
(range 0.5-2.9 h with early stopping and cohort size); 2.6 h with the segmentation decoder, 0.5 h in 2D, 3.5 h for R3.

| Tier | GPU trainings | GPU-h | Content |
|---|---|---|---|
| gates | 10 | 20 | G-init, G-HR |
| primary | 60 | 61 | F vs T0 on pCR; R2 and AGE+R2 on TN; R1, R1-mt, RAD, single-collection R1 (30 of the 60 are small MLPs) |
| secondary | 65 | 85 | HR+, HER2+; R2-2D (pCR, TN); TN on TCGA |
| optional | 600 | 1196 | everything else in the plan, listed by `--list --tier=optional` |

Gates + primary + secondary = 166 GPU-h. Segmentation and embeddings (design: 35-70 GPU-h) come on top, so these
three tiers fit the limit. **The full plan, with the optional tier, does not.** Optional holds pre-specified analyses that would stay
undone: strict pCR, ER+, PR+, subtype, grade 3, the other TCGA targets, the other initialisation, R2-seg, R3, box
crops, index phases, the Duke internal CV next to Saha 2018, and four more outer seeds. While they are missing, the
report marks its q values provisional. Which of them to keep must be decided
before the plan is fixed (`docs/pooled-runbook.md` §6). Measure first: `sacct -j <G01 train job> -o
Elapsed` divided by 5 is the real cost of one training.

Seed spread: `predictions_members.csv` of each evaluation gives the five members at no extra cost (Table S6_members).
It varies initialisation, sampling and augmentation but not the inner split, so it does not replace O25/O26.

## MedicalNet weights

`MEDICALNET_WEIGHTS`, default `$SCRATCH/weights/medicalnet/resnet_18_23dataset.pth`. Source: Tencent MedicalNet,
`https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18`, file `resnet_18_23dataset.pth`; licence MIT according to
the design document (check it on the page when you download). Copy it there yourself: no job or test downloads it. Without
the file G02 waits, and with it everything after G-init.
