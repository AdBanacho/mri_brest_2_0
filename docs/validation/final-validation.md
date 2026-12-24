# Final validation before the Helios campaign

## Status after the fixes (2026-12-24, branch `fix/final-validation`, merged into `fun/super-fun`)

You approved decisions 1–7 as recommended and the fixes F1–F14. They are committed, one per finding. The rest of this report
is the state **before** the fixes (commit `0c5b931`) and is unchanged. Nothing was submitted, downloaded or deleted.

| | Verdict now | What is still missing |
|---|---|---|
| **Paper A (pCR)** | **GO for data preparation** once the CPU grant is there. Training after the checks on real data below | CPU grant, Synapse token; gates; you fix the plan. The two weight files are on Helios (checked 2026-12-24) |
| **Paper B (receptors)** | **GO for data preparation**, as paper A | the same, and your choice of the TCGA `.les` convention after looking at overlays |
| **Oncotype appendix** | **GO** for the two runs only, after the new Duke conversion | replace the link `data/duke/nifti` (it points to the old images) |

**GO means: the code is ready as far as it can be tested here.** No GPU job, no real conversion and no training has run with it.

| Fix | Commit | Result |
|---|---|---|
| F1 Duke pCR only with neoadjuvant chemotherapy | `906d360` | real workbook: 281 labelled, 76 pCR, 19 left out |
| F2 Duke converted to LPS | `2c28038` | boxes and expert masks follow; synthetic series only |
| F3 Duke scanner columns | `4f50d7c` | real workbook: 628 GE, 294 Siemens; 468 at 1.5 T, 454 at 3 T; median slice 2 mm |
| F4 TCGA masks on the original grid | `a927660` | synthetic images only |
| F5 jobs that can never start; one submit at a time | `e4a7621` | fake Slurm |
| F6 ER and PR on I-SPY2 "not recorded" | `4a42d9c` | paper B's Fig 4, Table 2 and S1 no longer wait for them |
| F7 P03–P06 on one GPU, in the ledger | `a0f5fbc` | 4.6 GPU-h, a guess |
| F8 two Oncotype runs; full campaigns need `ONCOTYPE_V2=1` | `cb9e98b` | same run ids as the campaign's own rows |
| F9 job script for tables and figures | `8b5affc` | `pooled_paper.slurm`; fake Slurm and Python |
| F10 no download without a CPU grant; I-SPY2 table fetched | `4245a53` | fake Slurm; seen in the real `plan` |
| F11 damaged or outdated slice cache; 64 GB for `predict` | `d6adff6` | memory of `predict` still unmeasured |
| F12 hours per fold size, manual jobs, unused preparation hours | `b9bbbe7` | enter G01's hours as printed: the factor 1.5 of section 12 is no longer needed |
| F13 training starts from MedicalNet | `f651271` | the test fails when the loading is removed |
| F14 runbook, reversed series, phase times, backup, draft plan | `ee21955` | the plan is still a DRAFT |

**Tests:** on commit `ee21955`, login node, CPU only: 1,428 passed, 11 skipped, 1 failed (`test_class_weights_match_legacy`: the test environment has no `tensorboard`; it failed the same way before the fixes). All 16 Bash suites pass (fake Slurm). Run ids are unchanged (identity tests). Most new tests were seen to fail before their fix; for F7 and the id test of F8 this was not done.

**Budget:** `submit.sh --list` plans 388.1 of 400 GPU-h with the old upper estimates (2 h per 3D training). The expected
figure of section 4 is about 77. G01 decides.

**New `pipeline.sh plan`:** without a CPU grant every data stage says `BLOCKED` and nothing is downloaded; later stages say
`WAITING`. The plain `plan` still ends with exit code 2 at stage `duke`, because `data/duke/nifti` links to the old images.
The pooled steps do not use that link.

**Changed behaviour you should know**

* After G01, a pCR run counts 1.77 times and a receptor run 1.62 times the measured hours. The factors come from expected cohort sizes.
* O08 and O09 (index phases) are approved but stay in the deferred tier: 61.5 GPU-h by the old estimate would break the limit.
  Start them after G01: `POOLED_RUNS="O08 O09"`.

**Still open**

* Decision 8 is closed: you confirmed every entry ([assumption-register.md](assumption-register.md), section 2).
* Runbook section 6 still lists six open plan decisions: 3, 4, 5, 6, 8 and 9. All must be settled before you fix the plan.
* Decision 5: which deferred runs to keep. After G01, before you fix the plan.
* Paper B prints 7 main tables, European Radiology allows 5. Not fixed: which tables move is your choice.
* Sections 12 and 13 still hold, except where F5, F8, F9 and F12 replace a step. Follow `docs/pooled-runbook.md`.

---

Commit `0c5b931`, branch `fun/super-fun`, clean tree. Run on the Helios login node (x86_64), 2026-12-24. No Slurm job was
submitted and no image or weight was downloaded. Seven agents audited; an eighth, which took no part, tried to refute every
BLOCKER and HIGH finding. Severities below are the verified ones. Labels: PROVEN, TESTED, READ, UNKNOWN.

# Page one

## 1. Verdict

| | Verdict | Why |
|---|---|---|
| **Paper A (pCR)** | **GO AFTER FIXES** | Wrong patients in the cohort (B1), wrong scanner data (B2), rotated Duke images (H1) |
| **Paper B (receptors)** | **GO AFTER FIXES** | Wrong scanner data (B2), rotated Duke images (H1), TCGA masks cannot be placed safely (H2) |
| **Oncotype appendix** | **NO-GO** | No permitted source until you choose (decision 3) |

The CPU grant is not the only thing missing. Configuration, leakage rules, statistics, disk and tests are in good order.

## 2. Blockers and main risks

| | Finding | Evidence | Fix |
|---|---|---|---|
| **B1** BLOCKER, A | 18 Duke patients without neoadjuvant chemotherapy are in the pCR cohort. All are HR+ without pCR, so they are easy negatives. The plan excludes them; no code does | `analysis-plan-pooled.md:18`; `data/targets.py:431`; real cohort: 276 with, 18 without. PROVEN | Require chemotherapy = 1 in Duke, before the first training |
| **B2** BLOCKER, A and B | Duke vendor, field strength and slice thickness are decoded wrongly: vendor missing for 628 of 922 patients, slice median 18 mm instead of 2 mm. Affects Table 1 and S5 only | `reporting/pooled_cohort.py:58-73`, real workbook. PROVEN | Read `label = code`. No GPU time |
| **H1** HIGH, A and B | About 72% of Duke images are rotated by 180° against the other collections and are never corrected. This reaches segmentation, gate G-S, R1 and R1-mt, not R2 | `prepare_external.slurm:150`; `mricore_pooled.py:40-44`; `segmentation/pooled.py:487-496`; image headers. PROVEN; effect UNKNOWN | Convert Duke to LPS, then recheck boxes and expert masks. Before the first segmentation |
| **H2** HIGH, B | TCGA lesion masks are matched after the images were re-oriented, which the check cannot handle. It should stop rather than give wrong masks | `tcga_lesions.py:36`; `external.py:1085`. TESTED | Place on the original grid, then re-orient |
| **H3** HIGH, A and B | After one failed segmentation fold, `submit` reports the later jobs as "queued" for ever, also with `--force` | `pipeline.sh:253, 779`. TESTED | Detect jobs that can never start |
| **H4** HIGH, B | Fig 4, Table 2 and S1 stay incomplete: they ask for ER and PR on I-SPY2, which records neither | `pooled_analysis.py:30`. TESTED | Mark as "not recorded" |
| **H5** HIGH, A and B | Images, masks and checkpoints have one copy, on scratch that is purged | `pooled-runbook.md:22`. READ; purge age UNKNOWN | Back up after each stage |

## 3. Decisions you must make

| # | Decision | Options and cost (expected GPU-h) | My recommendation |
|---|---|---|---|
| 1 | Duke patients without chemotherapy | (a) exclude them: 0. (b) change the population in the plan: 0 | **(a)** It leaves 276 patients; the plan says 280 |
| 2 | Phase timing. "Early" is about 135 s in I-SPY2 but 376–420 s in I-SPY1 and NACT, so the phases are not comparable | (a) keep the rule, correct the text, print the times: 0. (b) as (a), plus the index-phase runs O08, O09: about 11. (c) a new rule before any crop is built: 0 now | **(b)** |
| 3 | Oncotype appendix | (a) v1, labelled as affected by the box error: 0. (a2) as (a), plus the unaffected v1 run without boxes, marked post hoc: 0. (b) v1 untouched, plus only the two v2 runs B1 and A1: about 1.7. (c) full v2: about 90 | **(b)**: the pre-specified comparison with correct input. If "no v2" of 2026-12-24 stands, then (a2) |
| 4 | P03–P06 are CPU fits, but always go to the GPU account | (a) one GPU each: small, not measured. (b) CPU grant, needs a new x86_64 environment: 0. (c) leave as is, against your rule | **(a)** |
| 5 | Deferred runs. While they are missing, 12 of 52 (A) and 12 of 45 (B) tests stay open and all q values provisional | (a) decide after G01. (b) remove them now: 0. All of them: about 100 | **(a)**, but before the plan is fixed and any result is seen |
| 6 | Small inner groups in the main fold of paper A: 383 patients train, 64 (16 pCR) choose the checkpoint, 64 (19 pCR) set α and threshold | (a) state it in the plan: 0. (b) change the inner split | **(a)** |
| 7 | Pooled ER and PR estimate from two collections | (a) none. (b) give it without a prediction interval | **(a)** |
| 8 | Entries "decided by the user" found only in AI-written text | Confirm or correct the list in [assumption-register.md](assumption-register.md), section 2 | – |

## 4. GPU hours against the limit of 400

| | Low | Expected | High |
|---|---|---|---|
| All planned runs, preparation, reruns | 29 | **75** | 262 |
| plus Oncotype option (b) | 30 | **77** | 267 |
| plus all deferred runs | 73 | **181** | 654 |

The repository says 381.9 h. It rests on 9 h for a job that really took 0.91 h (PROVEN). The new figures are a model, not a
measurement: **G01 decides**. Slow image loading is the main risk; some v1 runs on crops took 5.8–12.6 h without a cache.

---

# Details

## 5. Readiness

| Area | Status | Label | Main point |
|---|---|---|---|
| Data | not on scratch yet; sources, sizes and paths correct | PROVEN / READ | Duke 922 patients (at most 902 usable), MAMA-MIA 980 / 171 / 64, TCGA 91 |
| Storage | ready | PROVEN quota, estimated use | peak about 0.6 TB and 420,000 files: 6% and 42% of the limits |
| Cache | crops ready; segmentation slice cache weak | TESTED | damaged files crash it, changed images are reused (A2-02) |
| RAM | ready, one doubt | TESTED on synthetic data | segmentation `predict` has 32 GB; a similar v1 job used 17.7 GB on fewer patients |
| Slurm | works, needs H3 | TESTED with fake Slurm | no double submission in sequence; use one shell only |
| CPU grant | mostly ready | TESTED | data and radiomics jobs reach it; P03–P06 do not; `POOLED_WARMUP=cpu` fails |
| Models | ready | PROVEN | MRI-CORE, SAM and MedicalNet load (102 of 102 tensors) |
| Configuration | matches the plan | TESTED | 29 runs, 5,302 values, 0 mismatches, both backbones |
| Leakage | no leak found | TESTED / READ | 13 of 15 planted errors were caught by the tests |
| Budget | far below the limit, not measured | PROVEN v1, estimate for pooled | see page one |
| Figures and tables | generated for both papers | TESTED | B2, H4 and the open q values remain |

**Tests** (login node, CPU): 1,402 passed, 1 failed, 15 skipped; all 15 Bash suites passed. The failure was a missing
`tensorboard` in the test environment and passed with a stand-in. Eleven skipped MRI-CORE tests passed with the real
weights. One file ran twice and is counted twice. The radiomics and Oncotype pin tests were not run here.

**Do the tests catch real errors?** Mostly. Their weak spot is synthetic data that copies the code's own assumptions: B1,
B2, H2 and H4 all passed the tests for that reason. A trainer that skips the MedicalNet weights would also go unnoticed.

## 6. Your eight leads

| # | Result |
|---|---|
| 1 | **Partly fixed.** A plain `submit` no longer starts Oncotype v2 (commit `0c5b931`). It still starts `warmup` and `targets`, which neither paper reads, and `configs/campaign/submit.sh` can still be run by hand without the ledger. Safeguard: make both stages on-request only, and let both scripts refuse without an explicit switch |
| 2 | **Confirmed.** See decision 3. Not affected by the box error: A01 (2 runs), A03 without MRI-CORE (2), B06 with `box_mode=none`, C01, and the tabular branch of B1 |
| 3 | **Confirmed** for P03–P06. The pooled study submits no summarize job; the targets and warm-up stages do send CPU jobs to the GPU account |
| 4 | **Confirmed** for the crop warm-up. Keep `POOLED_WARMUP=gpu`; the runbook advises the opposite |
| 5 | **Confirmed.** Edits in section 11 |
| 6 | **Confirmed.** The `srun` line should be accepted, but was never run. A job script is proposed (F9) |
| 7 | **Confirmed.** 12 files; no logic depends on it. List in the register, section 3 |
| 8 | **Still open on real data.** Cheapest checks in section 10 |

Also found: a plain `pipeline.sh plan` stops at stage `duke` with exit code 2, because `data/duke/nifti` links to the old
images (PROVEN). The runbook's `--only` paths are not affected, and pooled runs do not read that link. `runs/archive/` is not
on this machine and `runs/campaign` has no `FROZEN` marker; both were left alone.

## 7. Run list

Expected GPU-h, with the repository's estimate in brackets.

| Run | Needed for | GPU-h | Mark |
|---|---|---|---|
| Segmentation, embeddings | every image run | 14 (70) | REQUIRED |
| Crop warm-ups | trainings | 3 (7.5) | REQUIRED |
| G01, G02 | gates G-init and G-HR | 2.4 (20.5) | REQUIRED |
| P01 | A: primary test, Tables 1–4, Figs 1, 3–6 | 5.4 (30.8) | REQUIRED |
| P02 | B: primary test, Tables 1–3, Figs 1, 3–6 | 5.8 (34.5) | REQUIRED |
| F01 | B: TCGA, Table 4, Fig 3 | 2.6 (11.5) | REQUIRED |
| O14 | B: Duke internal, Table 3 (Saha), Table 4 (grade 3) | 6.4 (57.5) | REQUIRED |
| O07 | A: strict pCR, Table 3, S6. Changes only 12 Duke labels | 5.4 (30.8) | REQUIRED while in the plan |
| P03, P04 | S1, S2, S5: R1 and pooling | 0 on CPU | USEFUL |
| P05, P06 | S1: radiomics | 0 on CPU | USEFUL |
| P07, P08 | S1: R1-mt | 0.8 (0.6) | USEFUL |
| S03, S04 | S1: 2D against 3D | 5.0 (16.8) | USEFUL |
| O10, O11 | S6: Duke boxes instead of masks | 10.5 (61.5) | USEFUL |
| O08, O09 (deferred) | S6: index phases | 10.6 (61.5) | USEFUL, first to return |
| O05, O06 (deferred) | S1: other initialisation | 10.6 (61.5) | USEFUL |
| O12, O13 (deferred) | S1: R2-seg | 13 (79.5) | USEFUL, low |
| G03, O23, O24 (deferred) | S1: R3. Its input scaling needs a fix first | 14.3 (126) | USEFUL, low |
| O25, O26 (deferred) | S6: outer seeds, no test | 42 (246) | USEFUL, low |
| O27 (deferred) | nothing | 11.8 (102.5) | **DROP** |
| Targets campaign | nothing in either paper | 0.5 | **DROP** |

No two runs repeat the same training. Manual tests, the paper job and reruns add about 13.5 h.

**If G01 is slow.** True hours per 3D training up to which everything fits: all planned runs 1.43. Then cut in this order:
O11 (1.64), O10 (1.94), O07 (2.39), S03 (2.54), S04 (2.72), O14 (3.54). Never cut G01, G02, P01 or P02.
G01 contains no I-SPY2 patients, so the other runs take about 1.5 times as long: enter **1.5 × the measured hours**. The
budget check acts only at submission; a job that runs too long is not stopped.

## 8. Figures and tables after all planned runs

| Slot | Paper A | Paper B |
|---|---|---|
| Fig 1 flowchart, Fig 2 design | done; text runs over boxes | done; text runs over boxes |
| Fig 3 ROC, Fig 5 calibration | done (P01) | done (P02, F01) |
| Fig 4 forest | done (P01) | **never complete** (H4) |
| Fig 6 cases with saliency | needs `--render_images`; you choose the cases | same |
| Table 1 | **Duke wrong** (B2) | **Duke wrong** (B2) |
| Table 2 | done (P01) | **never complete** (H4) |
| Table 3 | done (P01, O07); q provisional | done (P02, O14); q provisional |
| Table 4 | done (P01); q provisional | done (F01, O14) |
| Table 5 prior studies | manual, in the supplement | manual |
| S1 models, S8 details | incomplete (deferred runs; hardware by hand) | same |
| S2 pooling | done; q provisional | done; q provisional |
| S3 partitions, S7 data sets | done | done |
| S4 segmentation | done if the nnU-Net masks are fetched | same |
| S5 site probe | needs rendering; Duke groups wrong (B2) | same |
| S6 sensitivity | incomplete; also needs the I-SPY2 clinical table | incomplete |
| S9 Oncotype | – | pending (decision 3) |

* **Statistics:** 150 tests, Wilson intervals, random effects and q values were recomputed independently with no mismatch.
  Primary hypotheses match the plan and stay outside the q family.
* **q values:** open tests are already left out of the calculation, so removing the 12 tests changes no q value and only
  clears the "provisional" mark. Running them later would change q.
* **Journal limits:** paper B prints 7 main tables; European Radiology allows 5. The check in the code does not notice.
  Radiology: AI limits could not be confirmed (its page refused access).

## 9. Proposed fixes for step 4

One small commit each, with a test that fails first. No pooled run exists, so no result is lost.

| # | Fix | Finding | When |
|---|---|---|---|
| F1 | Duke pCR labels only with chemotherapy = 1 (decision 1). Cohort fingerprint and split hash change, `train_id` does not | B1 | before any training |
| F2 | Duke to LPS at conversion; recheck sidecars, box flip and expert masks | H1 | **before Duke is converted** |
| F3 | Decode the real Duke scanner columns | B2 | before step 10 |
| F4 | TCGA masks: place on the original grid | H2 | before the TCGA masks |
| F5 | Report jobs that can never start; lock against two submits at once | H3 | before the first submit |
| F6 | ER and PR on I-SPY2 "not recorded" (decision 7) | H4 | before step 10 |
| F7 | P03–P06 on one GPU, in the ledger (decision 4) | lead 3 | before the study runs |
| F8 | `targets` and `warmup` on request only; both older submit scripts need a switch | lead 1 | before the first submit |
| F9 | Job script for tables and figures; render on the GPU; tables first | lead 6 | before step 10 |
| F10 | Stop before any download if no CPU account is set; fetch the I-SPY2 clinical table | A1-02, A3-05 | before the first submit |
| F11 | Slice cache: catch damaged files, include the image in the key; 64 GB for `predict` | A2-02, A2-03 | before segmentation |
| F12 | Weight each run by its fold sizes; count manual jobs; release unused preparation hours | A4-02 to 05 | before G01 is entered |
| F13 | Test that training really loads MedicalNet | A5-13 | before G02 |
| F14 | Correct the runbook, the 10% texts, the timing text and the backup step | several | with the fixes |

Smaller points without a fix proposal: pin `ML-bundle/25.04`; Duke masks for patients without chemotherapy come from a
segmenter also trained on Duke (disclose, or use the `loco-DUKE` model); report Duke TN results by mask origin; the
lesion exceeds the 96 mm crop in 83 of 1,506 cases; home is at 63% of space and 76% of files and nothing checks it.

## 10. What you can do now, before the grant

1. **Answer the decisions** on page one.
2. **Ask the PLGrid helpdesk:** How old may files on Helios scratch become? Are jobs rejected when home is over 90% full? May
   jobs without a GPU run on a GPU account? Are downloads of many hours allowed on the login node?
3. **Download, in this order,** in `tmux`, from the project folder. None of these commands submits a job. They were checked
   by reading and dry runs only; the real downloads were not run.

```bash
S=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0; R=$PWD
# tables, including the I-SPY2 clinical table that the runbook forgets
for d in duke tcga_breast ispy2; do DATASET=$d bash prepare_external.slurm fetch; done
# TCGA images, 16 GB
for s in select check download; do DATASET=tcga_breast STAGE=$s bash prepare_external.slurm run; done
# MAMA-MIA, about 50 GB, and the nnU-Net masks. Repeat each until it ends without an error
read -rs SYNAPSE && export SYNAPSE
STAGE=fetch bash prepare_mama_mia.slurm
STAGE=fetch PARTS=masks_automatic bash prepare_mama_mia.slurm
unset SYNAPSE
# Duke part 1 of 4, 85 GB, about 178,000 files. BATCH=1/4 also fits. Do not fetch all four: the file limit is reached
export DATASET=duke SELECTION=$R/configs/datasets/duke_full.selection.csv
for s in select check; do STAGE=$s bash prepare_external.slurm run; done
STAGE=download BATCH=0/4 bash prepare_external.slurm run; unset DATASET SELECTION
# radiomics environment (compiles PyRadiomics; prints a help text at the end)
STAGE=merge PHASE_RECORDS=/etc/hostname MASKS=/etc/hostname bash pooled_features.slurm run -- --help
```

4. **Approve the fixes** of section 9. F2 must be in place before Duke is converted; downloading first is fine.

## 11. Plan edits for your approval

Not applied. For `docs/article/analysis-plan-pooled.md` §4, "Both". They belong to option (b) of decision 5. If deferred runs
are kept, remove only the ones that will not run. If O08 and O09 run (decision 2), leave item 4 as it is and count 43 and 36
tests instead of 40 and 33.

* **Item 2**, delete: `the R2 initialisation not chosen by G-init, R2-seg (auxiliary segmentation head), R3 (fine-tuned MRI-CORE),`
* **Item 4**, old: `**Phase selection:** by index (0–2) instead of by acquisition time.`
  New: `*Phase selection by index instead of by acquisition time: removed before fixing (computing limit), see below.*`
* **Item 6**, old: `Robustness: five seeds of the outer procedure (folds fixed by collection; seeds vary inner splits and initialisation); report the spread.`
  New: `Robustness: spread of the five ensemble members on each held-out collection (initialisation, sampling and augmentation vary; the inner split does not). Descriptive, no test. The outer procedure is run with one seed.`
* **Paragraph "Computing limit"**, new text:

> **Computing limit: 400 GPU-hours in total** (user, 2026-12-23). Removed for this reason before the plan was fixed and before
> any pooled result was seen: phase selection by index; the R2 initialisation not chosen by G-init; R2-seg; R3 (with its pilot
> and gate G-R3); four additional outer seeds; internal pCR cross-validation. They are not run and not tested.
>
> **Test family.** The secondary tests with a *q* value are 40 in paper A (other collections 2, HR×HER2 strata 12, image alone
> 3, strict pCR 3, RAD+T0 vs T0 3, R1 / R1-mt / R2-2D / RAD vs R2 12, pooling 2, Duke boxes 3) and 33 in paper B (other
> collections 2, other targets 10, grade 3 1, AGE+R2 vs AGE 3, the same four models vs R2 12, pooling 2, Duke boxes 3). A test
> that is not estimable (fewer than two patients in a class) gets no *q* value and does not count. TCGA, the four-class
> subtype, the Saha 2018 comparison, calibration and Brier score are descriptive, without a test.
>
> **Summary across collections.** DerSimonian–Laird random effects, AUC on the logit scale, ΔAUC on its own scale; 95 %
> prediction interval from the t distribution with k − 2 degrees of freedom.

The reason "computing limit" is only true if G01 confirms it; otherwise the text must name the real reason. The test list is
also written into the code (`reporting/pooled_analysis.py:31, 76-98`), so the plan edit alone does not clear the q values.

## 12. Day-one runbook, after the grant and the fixes

`STOP` marks a point where you must act. `<grant>-cpu` is your new CPU account; partition `plgrid` accepts only such accounts
(PROVEN). Use one shell in `tmux`, and do not edit the checkout while jobs are queued.

```bash
# 1. Does the grant work? (minutes)
sbatch --test-only -A <grant>-cpu -p plgrid -c 1 --mem=1G -t 5 --wrap true
srun -A <grant>-cpu -p plgrid -c 1 --mem=2G -t 10 bash -lc 'uname -m; module load Python/3.11.5; which gcc; curl -sI https://pypi.org | head -1'
export ACCOUNT=<grant>-cpu PARTITION=plgrid        # never POOLED_WARMUP=cpu
S=/net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0
```

**2. Cheapest real-data test:** convert TCGA only (16 GB, CPU), then look at the `from` and `to` columns of
`$S/external/tcga_breast/reorient_report.csv` and the job memory in `sacct`.

```bash
bash pipeline.sh submit --only env,fetch,external --datasets duke,tcga_breast
# 3. All images. STOP: token first (read -rs SYNAPSE && export SYNAPSE), unset it afterwards
bash pipeline.sh submit --only env,fetch,external,pooled_data --datasets duke,tcga_breast
bash pipeline.sh status
bash pipeline.sh approve images                    # STOP: read the list, then approve with the code it prints
```

**4. STOP: check before any GPU job.** Orientation of the Duke sidecars, the slice-order audit of the full Duke cohort,
Duke times against MAMA-MIA for the 291 shared patients, and the TCGA overlays (runbook step 3), where you choose the
convention.

```bash
export TCGA_MASK_MANIFEST=$S/pooled/tcga_les/masks/mask_manifest.csv NNUNET_DUKE_MASKS=$S/mama_mia/raw/segmentations/automatic
STAGE=train SEG_ARRAY=4 bash segment_mri_core.slurm -- --steps 200     # 5. short GPU test: time and memory; wait for it
bash pipeline.sh submit --only pooled_seg                              # 6. segmentation and gate G-S
squeue -u $USER -o '%i %j %T %r'                                       #    until F5: look for DependencyNeverSatisfied
bash pipeline.sh approve masks                                         # STOP: gate G-S, 30 example masks, mapping audit
bash pipeline.sh approve masks_tcga                                    # STOP: needed for F01
# 7. STOP: back up phase records, approvals, segmentation checkpoint, unified masks to group storage
STAGE=radiomics RADIOMICS_SHARDS=1 bash pooled_features.slurm submit -- --limit 3
STAGE=mricore bash pooled_features.slurm submit -- --limit 3           # STOP: read early_clipped_fraction, decide clipping
bash pipeline.sh submit --only pooled_features
POOLED_RUNS=G01 bash pipeline.sh submit --only pooled                  # 8. first real training
bash configs/pooled/submit.sh --status G01
bash configs/pooled/submit.sh --set-hours-3d=<1.5 x measured hours>    # STOP: until F12; then decide the deferred runs
bash pipeline.sh submit --only pooled                                  # 9. G02. Check tensors_loaded = 102 in its manifest
bash pipeline.sh submit --only pooled                                  #    again when G02 is validated: writes the gates
```

**10. STOP: fix the plan.** Fill the backbone and the removed runs, remove "DRAFT", commit (runbook §5). Only you can do this.

```bash
bash pipeline.sh submit --only pooled                                  # 11. primary; check --status between tiers
POOLED_TIERS=secondary bash pipeline.sh submit --only pooled
POOLED_TIERS=optional bash pipeline.sh submit --only pooled
POOLED_RUNS=F01 POOLED_FINAL=1 bash pipeline.sh submit --only pooled   # 12. STOP: TCGA, once, last
```

In step 11 the secondary tier also lists F01; without `POOLED_FINAL=1` it is refused. Then tables and figures: runbook step 10
or the job script of F9. Run each paper first without `--render_images`, and add
`--ispy2_clinical_file $S/external/ispy2/meta/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx` for paper A. The Oncotype step depends on
decision 3; option (b) also needs the new Duke images and the old `data/duke/nifti` link replaced.

## 13. Still UNKNOWN

| Open | What answers it |
|---|---|
| GPU time and memory of pooled runs | G01, then `sacct -j <id> -o JobID,Elapsed,MaxRSS,State` |
| Segmentation speed and `predict` memory | the 200-step test; `sacct` after `predict` |
| Effect of the Duke rotation on Dice and AUC | not needed if F2 is done |
| Module, compiler and internet on CPU nodes | step 1 of section 12 |
| PyRadiomics in a job | the `--limit 3` radiomics test |
| MRI-CORE clipping | the `--limit 3` embedding test, `early_clipped_fraction` |
| TCGA coordinate convention | `tcga-les-check` and its overlays, after F4 |
| Direction of the original expert Duke masks | `items/duke_expert/mapping_audit.csv` and about 10 overlays |
| Slice order in the full Duke cohort | `docs/research/audit_box_slice_order.py DOWNLOAD_ROOT Annotation_Boxes.xlsx` |
| MAMA-MIA and TCGA labels on the real files | the cohort notes in the G01 `train_manifest.json` |
| Time and memory of `--render_images`; fonts on GH200 | first paper job |
| Scratch purge age, home limit, 0-GPU jobs | PLGrid helpdesk |
| Radiology: AI limits | https://pubs.rsna.org/page/ai/author-instructions in a browser |

## 14. How far to trust this report

* **Independently verified:** all BLOCKER and HIGH findings. None was refuted on its facts; several were lowered. Five random
  items reported as correct were repeated and held. H1's wider effect was found by the verifier and confirmed by the main agent.
* **Not independently verified:** most MEDIUM and LOW findings, the memory and disk estimates, and the wider tables.
* **Rule deviations:** one agent downloaded about 0.8 MB of public tables and two series listings into a temporary folder and
  deleted them. A test environment was installed in a temporary folder. The repository gained only these two files.
