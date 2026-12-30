# Pivot design: pooled multi-cohort training for pCR (A) and receptors/subtype (B)

**Status, 2026-12-23: implemented (tasks P1–P7), tested on synthetic data only. Nothing has run on Helios or on real
images.** The user's decisions are in section 10; section 6 lists the commits and where the code differs from this design.
The analysis plan `docs/article/analysis-plan-pooled.md` is still a **draft**. It must be approved and committed **before**
any pooled result is computed, because that commit is its timestamp. What must be decided first:
[Open decisions before the plan is fixed](../pooled-runbook.md#6-open-decisions-before-the-plan-is-fixed). How to run it:
[`docs/pooled-runbook.md`](../pooled-runbook.md).

The Oncotype work does not change. The pre-specified Oncotype plan (`docs/article/analysis-plan.md`), the frozen v1
results (`runs/archive/oncotype_v1`) and campaign v2 (`configs/campaign/`) remain a separate, earlier record. Oncotype
becomes a secondary or negative result in the new paper, or a short paper of its own.

Sources this design builds on: `docs/datasets/{mama-mia,ispy2,tcga-breast-radiogenomics,external-contract}.md`,
`docs/research/{multi-target-design,lit-pcr-neoadjuvant,lit-receptor-subtype-grade}.md`,
`docs/segmentation-mri-core.md`.

## 1. Papers and questions

| | Paper A: pCR | Paper B: virtual biopsy |
|---|---|---|
| Question | Does pre-treatment DCE-MRI, learned on pooled public cohorts, add to receptor status for predicting pCR at a **new site**? | Can pre-treatment DCE-MRI predict receptor status and subtype at a **new site**? |
| Primary endpoint | pCR (ypT0/is ypN0) | triple-negative vs rest |
| Main secondary endpoints | pCR within HR×HER2 strata, strict ypT0 variant, pCR image-only | HR+ (positive control), HER2+ (weak/negative control), subtype4 (macro AUC), ER/PR where present, grade 3 (Duke only) |
| Primary comparison | fused (receptors + image) vs receptor-only baseline, ΔAUC on held-out collections | image model AUC vs 0.5 on held-out collections, and vs the published Duke hold-out (Saha 2018: TN 0.65) |
| Honest expectation (literature) | cross-site image-only pCR 0.51–0.57; receptors alone ≈ 0.66–0.72. A **null result is likely** and is publishable if pre-specified and well powered | TN 0.65–0.75, HR 0.62–0.70, HER2 0.50–0.66 |

Both papers share one infrastructure and one model family: a shared image representation with one head per
target, trained on all cohorts, evaluated leave-one-collection-out (LOCO).

Why this is worth doing although the expected pCR effect is small:

1. Most of the pCR literature uses single-centre internal splits. Public cross-site tests sit at 0.51–0.57
   (MAMA-MIA challenge, Ioannidis 2026 LOCO, Granzier 2021). A pre-specified, patient-grouped, LOCO study with
   ~1,500 pCR-labelled patients and a strong receptor baseline answers the question with tight intervals
   (±0.04 on I-SPY2).
2. Paper B has real signal, well-defined controls and true external tests on four collections plus TCGA.
3. It also measures whether pooling and a foundation model (MRI-CORE) help: single-cohort vs pooled, and frozen
   vs fine-tuned encoder.

## 2. Data

### 2.1 Cohorts and roles

| Collection | Source of images | n | Labels | Lesion location | Role |
|---|---|---|---|---|---|
| DUKE | our Duke NIfTI (TCIA, converted on Helios with sidecars) | 922 | ER, PR, HER2, grade, nodes, pCR (291 NAC; 280 known, 64 strict / ≈76 ypT0/is) | Duke boxes (all); MAMA-MIA expert masks (291 NAC) | training + LOCO held-out fold |
| ISPY2 | MAMA-MIA `images/ISPY2` (47.3 GB) | 980 | pCR (316), HR, HER2, age; MammaPrint and arm from the TCIA I-SPY2 clinical workbook | MAMA-MIA expert masks | training + **primary held-out fold** |
| ISPY1 | MAMA-MIA `images/ISPY1` (2.1 GB) | 171 | pCR (49), ER, PR, HER2, HR | MAMA-MIA expert masks | training + held-out fold (merged with NACT) |
| NACT | MAMA-MIA `images/NACT` (0.6 GB) | 64 | pCR (11), ER, PR, HER2 | MAMA-MIA expert masks | merged with ISPY1 as fold "UCSF-sagittal" |
| TCGA | TCIA TCGA Breast Radiogenomics, selected DCE (16.1 GB) | 91 | ER, PR, HER2, PAM50 (100), no pCR | 91 TCIA lesion segmentations | **untouched external test for B**; never used for training or tuning |

Patient-level deduplication is required: MAMA-MIA DUKE = our Duke patients, MAMA-MIA ISPY2 = TCIA I-SPY2
(985) = ACRIN-6698 Cohort-1. Every case gets one canonical TCIA patient key (`Breast_MRI_<nnn>`, the 6-digit
I-SPY2 research id, the I-SPY1 id, the TCGA barcode). A key may appear in only one collection and in one fold
(test TC-P-01). The MAMA-MIA DUKE images are not downloaded; the 291 masks are mapped onto our Duke grid
(done once already for the box-convention check).

Not used: BreastDCEDL (rebuilt from the same I-SPY patients), the MAMA-MIA challenge test set (574, three European
centres; not distributed. If the organisers reopen evaluation we submit once, frozen model, as a descriptive
comparison), ACRIN-6698 extra 119 patients (no Cohort-1 labels), I-SPY2 T1–T3 visits (baseline-only study).

### 2.2 Label harmonisation (target registry, `src/mribreast/data/targets.tsv`)

| Target | Definition | Per collection | Notes |
|---|---|---|---|
| `pcr_pooled` (primary A) | ypT0/is ypN0 (I-SPY definition) | Duke from the workbook: code 1 complete, 3 DCIS only, 4 LCIS only → 1; 2 → 0; 5 unavailable → missing; only patients with "Neoadjuvant Chemotherapy" = 1 (user decision 2026-12-24: 281 labelled, 76 pCR; 19 with another or no neoadjuvant therapy left out). Others: MAMA-MIA `pcr` | Duke strict codes differ from MAMA-MIA's Duke `pcr` (12 cases flip) |
| `pcr_pooled_strict` | ypT0 ypN0 | Duke code 1 only; others as reported | sensitivity analysis |
| `hr_pos` | ER+ or PR+ | Duke from ER/PR; MAMA-MIA `hr`; TCGA ER/PR | positive control |
| `her2_pos` | HER2+ (IHC 3+ or ISH+), borderline → missing | all | weak / negative control |
| `tn_hr` (primary B) | HR− and HER2− | from `hr`×`her2`; never from free-text `tumor_subtype` | |
| `subtype4_hr` | HR+/HER2−, HR+/HER2+, HR−/HER2+, HR−/HER2− | from `hr`×`her2` | macro AUC |
| `er_pos`, `pr_pos` | as now | Duke, ISPY1, NACT, TCGA (not ISPY2) | secondary |
| `grade3` | Nottingham 3 | Duke only | secondary, single-cohort |
| `collection`, `scanner_ge` | probes | all | confound documentation, never predictors |

New registry rows (`tn_hr`, `subtype4_hr`, `pcr_pooled`, `pcr_pooled_strict`) replace the planned `pcr_pooled`
row. Existing Duke-only targets keep their keys and ids.

### 2.3 Acquisition differences and harmonisation

From the MAMA-MIA table: Duke and ISPY2 are axial, ISPY1 and NACT are sagittal; the first post-contrast phase is at
a median of 135 s (ISPY2), 210 s (Duke), 376 s (ISPY1) and 420 s (NACT) after the pre-contrast phase; 1.5 T and 3 T are mixed; GE dominates. Rules:

1. **Reorientation** to LPS, lossless: `external-reorient` for the external collections, `dicom-to-nifti --orientation LPS` for Duke
   (added 2026-12-24; before that Duke kept its DICOM axes).
2. **Phase selection by acquisition time**, not by index: pre-contrast (t = 0), early post (nearest 120–180 s,
   else the first post) and late post (nearest 450–600 s, else the last). Recorded per study. The fallback is
   phases 0–2 by index. Both are pre-specified; time-based is primary.
   The rule does **not** make the phases comparable (published MAMA-MIA times; corrected 2026-12-24). The rule stays; the times
   are reported and the index rule is the sensitivity analysis (O08, O09):

   | Collection | early, median (s) | early inside 120–180 s | late, median (s) |
   |---|---|---|---|
   | ISPY2 | 135 | 483 of 960 | 490 |
   | DUKE (291 in MAMA-MIA) | 210 | 60 of 291 | 473 |
   | ISPY1 | 376 | 4 of 158 | 688 |
   | NACT | 420 | 0 of 64 | 782 |

3. **Lesion-centred crops on the native grid** from the mask (§3), resampled to an isotropic 1 mm grid inside the
   crop, so plane differences matter less.
4. **Intensity**: per study, percentile scaling on the pre-contrast phase; enhancement maps (post − pre)/pre as
   additional channels. Exception (user, 2026-12-30): the MRI-CORE embeddings (R1, R1-mt) scale each slice from its
   minimum to its maximum, because enhancing lesions saturated with percentiles; reported in both papers (Methods, ESM S8). No ComBat or other harmonisation fitted on held-out collections.
5. **Balanced sampling**: training batches draw DUKE, ISPY2 and ISPY1+NACT in equal proportion (weights recorded; NACT merged
   with ISPY1: user, 2026-12-23).
6. **Confound documentation**: a collection classifier on the image representation (expected AUC ≈ 1) and every
   result also reported within collection and within HR×HER2 strata.

## 3. Lesion segmentation with MRI-CORE

All collections must use one kind of lesion location. MAMA-MIA gives expert masks for 1,506 cases (including
291 Duke), TCGA has 91 lesion segmentations, but 631 Duke patients (non-NAC) only have boxes. Paper B needs all
922 Duke patients. MRI-CORE (`C:\code\mri_foundation`, ViT-B encoder; our loader in
`prepare/segmentation/mri_core.py`, `docs/segmentation-mri-core.md`) fills that gap.

| Step | What | Data | Output | Gate |
|---|---|---|---|---|
| S0 zero-shot | existing `segment-mri-core` (MRI-CORE encoder + SAM decoder, `num_cls=3`, box prompt) and plain SAM ViT-B as a baseline | Duke 291 with expert masks, prompts from the Duke boxes (tcia convention) | Dice vs expert mask, per lesion size | reported; S1 needed if median Dice < 0.75 |
| S1 fine-tune | MRI-CORE encoder with adapters (blocks 0, 1, 10, 11) + SAM prompt encoder and decoder, trained with box prompts derived from expert masks (jittered ±10 %, random margin), Dice+CE, 2D slices through the lesion | MAMA-MIA expert masks; **leave-collection-out** for evaluation (train on 3, test on the 4th); a final model on all collections | Dice per held-out collection; final `state_dict` loaded with `--weights state_dict` | median Dice ≥ 0.75 on the held-out Duke masks (the second condition, ≥ the MAMA-MIA nnU-Net baseline − 0.05, is reported only: §8) |
| S2 baseline | MAMA-MIA nnU-Net weights (`syn61247992`, 1.18 GB) | same held-out masks | Dice | comparison only |
| S3 apply | the S1 final model prompted with the Duke boxes | 631 Duke non-NAC patients | masks + `mask_manifest.csv` (`mask_kind=predicted`, `mask_provenance=frozen_external`) | visual QC sheet of 30 random cases; flags: empty mask, mask outside box > 10 %, volume outliers |

Segmentation sees **no target labels**, only images and masks, so it is not a label leak. It is still recorded in the
manifest which collections trained the segmenter (`known_overlap`), and a sensitivity analysis on Duke uses box crops
instead of masks (`box_mode=roi_crop`), which needs no segmenter.

MRI-CORE is used a second time as the **image representation** (§4, R1): the frozen encoder's ROI embeddings,
generalised from the current Duke-only `mricore-embed` (box ROI) to mask ROI for every collection.

## 4. Models

| Id | Representation | Head | Training data per LOCO fold | Purpose |
|---|---|---|---|---|
| T0 | none | penalised logistic regression on receptors (+ age) | pooled | **receptor baseline** (A) |
| R1 | frozen MRI-CORE ROI embeddings (768-d, pre / early / late post and enhancement maps, mask ROI, pooled over lesion slices) | penalised LR per target (single-task) | pooled | **key secondary**: cheap, low overfitting risk, uses the foundation model |
| R1-mt | same embeddings | small MLP with one head per target, label masking | pooled | does multi-task help on frozen features? |
| **R2** | 3D CNN on lesion crops (pre, early post, late post, enhancement map = 4 channels); DenseNet121 from scratch **or** ResNet18 with MedicalNet weights, chosen by gate G-init | multi-task heads (one per target), label masking; **primary prediction = mean of 5 seeds** | pooled | **primary image model** (decided 2026-12-22) |
| R2-pre / R2-scratch | the R2 initialisation not chosen by G-init | as R2 | pooled | does 3D pretraining help? |
| R2-seg | R2 + auxiliary lesion-segmentation decoder trained on the expert masks | as R2 + Dice loss | pooled | does attending to the tumour help? |
| R2-2D | same network family and settings in **2D** (`image_dim=2d`, existing branch): the largest-area mask slice and its neighbours (`slice_selection=mask_max_area`), 4 channels | multi-task heads, mean of 5 seeds | pooled | does 3D help? (sagittal ISPY1/NACT have ≈ 2.3 mm slices vs 1 mm Duke) |
| RAD | **pooled radiomics**: PyRadiomics features (shape, first-order, texture; on pre, early, late and enhancement map) extracted from the lesion mask in every collection with one fixed parameter file; penalised LR per target | per target | pooled | literature-standard, interpretable comparator; deep learning vs radiomics |
| RAD+T0 | `α·p_RAD + (1−α)·p_T0` | | pooled | radiomics fused with receptors (A) |
| AGE | penalised LR on age only | per target | pooled | **clinical baseline for B** (receptors are the targets, so age is the only clinical variable common to all collections) |
| AGE+R2 | `α·p_R2 + (1−α)·p_AGE` | | pooled | does the image add to age? (B) |
| R3 | MRI-CORE encoder fine-tuned with adapters (2.5D: lesion slices, attention pooling) | multi-task heads | pooled | does fine-tuning the foundation model help over frozen? (GPU-heavy; gate G-R3) |
| R1-single | R1 trained on one collection only | per target | ISPY2 only, Duke only | **does pooling help?** |
| F | late fusion `p = α·p_R2 + (1−α)·p_T0`, α chosen in inner CV | | pooled | fused model (A) |

**R2 safeguards (fixed before the analysis plan is fixed).** Architecture, crop size and spacing, channels,
augmentations, optimiser, learning-rate schedule, epochs and early-stopping rule are written into
`configs/pooled/base.conf` and copied into the analysis plan. No hyperparameter search uses a held-out collection;
early stopping, α, calibration and thresholds use inner folds only. The primary prediction is the mean probability
of 5 seeds, so no seed is picked. Balanced sampling across collections; time-based phases; lesion-centred crops.

**Other foundation models considered (literature check 2026-12-22).**

| Model | What | Fit for us | Decision |
|---|---|---|---|
| MRI-CORE (`mri_foundation`) | 2D ViT-B, DINOv2 on MRI, plus SAM decoder | already integrated (embeddings, segmentation) | R1, R3, segmentation |
| MedicalNet (Tencent) | 3D ResNet10–200 pretrained on 23 CT/MRI segmentation datasets, MIT licence | matches our `resnet10`/`resnet18` (MONAI); weights on Hugging Face | candidate R2 initialisation (G-init) |
| Juno (NKI-AI, [arXiv 2612.29117](https://arxiv.org/abs/2612.29117), Dec 2026) | 3D ViT-B, DINOv2-style, pretrained on 27,732 breast MRI exams (11,260 patients) from NKI | breast-specific and 3D. Checked 2026-12-23: weights CC BY-NC 4.0 ([3D-B model card](https://huggingface.co/NKI-AI/juno-b-3d)); no public cohort is named as pretraining data; the authors already evaluated it on MAMA-MIA and Duke, with HER2/HR/TN/grade AUCs of about 0.45–0.59 across all compared encoders (from a summary of the paper: check its tables before citing) | **not used** (decided 2026-12-23, user): cite the published result in the discussion |
| Pillar-0 (general 3D medical FM; used for longitudinal I-SPY2 pCR, arXiv 2608.09991) | 3D, 155k scans | that work needs serial scans; licence unchecked | not used |
| 2D natural-image or CT-only FMs (DINOv2, SwinUNETR-CT) | | no MRI / no 3D benefit over MRI-CORE | not used |

Label masking: a patient contributes loss only for the targets it has; each head's loss is averaged over labelled
patients and weighted equally across heads. pCR heads are trained only on NAC patients.

Predictor policy (`allowed_predictors_v2.json`, new profile `pooled`): receptors (HR, HER2, ER/PR where present)
and age are allowed for pCR; for receptor targets only age (and image or radiomics features), nothing receptor-related;
radiomics features (group `radiomics_pooled`) are image-derived and allowed for every target; collection, scanner, field strength and
plane are **never** predictors.

## 5. Evaluation

1. **LOCO (primary)**: outer folds = held-out collections {ISPY2, DUKE, UCSF-sagittal (ISPY1+NACT)}. Inside the
   training collections, patient-grouped StratifiedGroupKFold (stratified by collection × target) for α, early
   stopping, calibration and thresholds; the held-out collection is never touched before the final prediction.
   ISPY2 (980, 316 pCR, ±0.04) and DUKE (280, ≈76 pCR, ±0.08) are reported separately and pooled across folds is
   **not** the headline (collections differ in prevalence).
2. **Internal (secondary)**: patient-grouped nested CV within ISPY2 and within Duke (the existing protocol), to
   compare with single-centre literature.
3. **TCGA (B only)**: the final pooled model (trained on all of DUKE, ISPY1, ISPY2, NACT) applied once.
4. Metrics: AUC with DeLong CI, ΔAUC with paired DeLong, Brier and ΔBrier, calibration intercept and slope,
   sensitivity/specificity at the inner-CV threshold. Subgroups: HR×HER2 strata (A), vendor and field strength.
5. Multiplicity: one primary hypothesis per paper, no correction across the two papers; secondaries Benjamini–Hochberg within the paper.
6. Leakage and review tests extended: canonical patient keys unique across collections; no held-out collection
   in any fit/calibration/selection/threshold role; no collection or scanner column in any predictor matrix;
   segmentation training sets recorded.

## 6. Pipeline changes (implementation tasks)

**State on 2026-12-23**

| Task | State | Commit |
|---|---|---|
| P1 cohort source | implemented | `5f93c85` |
| P2 image preparation | implemented | `ac573f8` |
| P3 segmentation | implemented | `8ff4bbc` |
| P4 splits | implemented | `0aa4b32` |
| P5 models and features | implemented | `cfc4aa4` (multi-task models, ensemble, inner α, final split), `f081ecb` and `b687e00` (embeddings, radiomics), `bd7c6b4` (recalibration, single-collection transfer, Duke box crops) |
| P6 reporting | implemented | `42b4ee2` |
| P7 campaign, gates, guard, stage | implemented | `23526d3` (R1-juno dropped in `ba421c7`) |
| P8 tests across tasks | implemented 2026-12-23, synthetic data only | `3d97507` |
| P9 documentation | done 2026-12-23 | `ef3a183` |
| P7b one R2 evaluated on all its heads; 400 GPU-h budget with ledger; I-SPY2 treatment arm; TCGA `.les` masks; checkpoint ties | implemented 2026-12-23, tested on synthetic data and fake Slurm only | `f526eaf` |
| P10 viewer | implemented 2026-12-23; checked in headless Edge (light, dark, desktop, narrow) | – |

**Where the code differs from this design**

| Design | Code |
|---|---|
| Inner split by `StratifiedGroupKFold` (§5) | `StratifiedKFold` over unique patients, stratified by collection × label. Patients still never cross roles; the strata are exact (`docs/protocol.md` §1.2) |
| α chosen "in inner CV" (§4) | chosen on one inner holdout, the threshold patients. Only the penalty of the logistic regressions uses inner cross-validation |
| Batches draw *collections* equally (§2.3) | `balanced_group`: DUKE, ISPY2, and ISPY1+NACT together (confirmed by the user, 2026-12-23) |
| Late phase nearest 450–600 s (§2.3) | the same, but only among phases after the early one |
| G-init, then G-HR (§8) | both read the runs G01 and G02. These use one head (`hr_pos`), one seed, and DUKE + UCSF-sagittal only |
| G-R3: "trains stably" (§8) | five folds finished, loss finite and falling, mean AUC > 0.5 (a proposal) |
| One multi-task R2 serves all targets (§4, §7) | the TN run supplies the receptor, subtype and grade heads; pCR keeps its own training. Checkpoints are selected on the main target only (`docs/protocol.md` §1.8) |
| ≈ 145–260 GPU-h, up to 410 with R3 (§7) | 382 GPU-h planned: 264 for the runs (at an estimated 2 h per 3D training), 7.5 for crop warm-ups, 70 for segmentation and embeddings, 40 in reserve. Index phases, the other initialisation, R2-seg, R3, internal pCR CV and four outer seeds (677 GPU-h) are deferred: `submit.sh` refuses them while they do not fit (`configs/pooled/README.md`) |
| Peak scratch ≈ 250 GB (§7) | the Duke DICOM is 335 GB in total, but it is handled in four batches of ≈ 84 GB and deleted after verified conversion (user, 2026-12-23); free space is checked on Helios first (`docs/pooled-runbook.md`, step 0) |

**Not implemented**

* the I-SPY2 treatment arm as a covariate of the pooled models (§9). Built instead: `T0+arm` against `T0` inside I-SPY2, a
  side analysis (§6b ESM S6);
* the choice of the `.les` coordinate convention for the TCGA masks: the commands exist, the check needs the real images;
* slice thickness outside Duke in Table 1;
* running the MAMA-MIA nnU-Net itself: only its published predictions are compared.

The original task list follows. File names in it are the planned ones; `docs/architecture.md` §1 has the real ones.

| # | Task | Main files | Depends |
|---|---|---|---|
| P1 | Pooled cohort source: Duke + MAMA-MIA collections + TCGA, canonical keys, dedupe, `collection` column, harmonised labels via the registry; `cohort_profile=pooled` | `data/pooled.py`, `data/targets.tsv`, `contracts.py` (CohortTable gains `collection`), `cli.py` | – |
| P2 | Image preparation on Helios: MAMA-MIA fetch/convert for ISPY1/ISPY2/NACT (not DUKE), reorient, time-based phase selection; TCGA selected DCE; Duke full cohort (W0.2) | `prepare_mama_mia.slurm`, `prepare/mama_mia.py`, `prepare/phases.py`, `pipeline.sh` stage `pooled_data` | – |
| P3 | Segmentation S0–S3: MRI-CORE fine-tuning with box prompts, LOCO Dice, nnU-Net baseline, prediction for Duke non-NAC, unified mask manifest | `prepare/segmentation/{train,evaluate}.py`, `segment_mri_core.slurm` (`STAGE=train|eval|predict`) | P2 |
| P4 | Splits: `split_scheme=leave_collection_out` (+ inner patient-grouped) | `protocol/splits.py`, `fields.tsv`, `schema.py` | P1 |
| P5 | Representations and models: `mricore-embed` with mask ROI and phase triplet for all collections; multi-task trainer with label masking (R1-mt, R2, R2-2D, R3); balanced collection sampler; **pooled radiomics extractor** (`prepare-data radiomics`, PyRadiomics, fixed parameter file, CPU job, per-study cache, feature group `radiomics_pooled`); AGE baseline | `prepare/mricore_embed.py`, `models/multitask.py`, `models/image_branch.py` | P1, P3 |
| P6 | Reporting: per-held-out-collection tables, strata, collection probe, TCGA external, and the full radiology figure/table set of §6b (`paper --study pcr|receptor --journal radiology-ai|eur-radiol`: both formats for paper A) | `reporting/pooled.py`, `reporting/paper.py` | P4, P5 |
| P7 | Campaign `configs/pooled/` (runs per §4) and `pipeline.sh` stage `pooled` after `targets` | `configs/pooled/*`, `pipeline.sh`, `tests/slurm/test_pipeline.sh` | P1–P6 |
| P8 | Tests on synthetic multi-collection data (planted site effect, planted pCR signal inside one stratum), leakage tests, identity pins (Oncotype and targets ids unchanged) | `synthetic/pooled.py`, `tests/unit`, `tests/review`, `tests/e2e` | each task |
| P9 | Docs: architecture, protocol, imaging, slurm, acceptance | docs | P7 |
| P10 | **Final step, always last: update the viewer (`workflow-viewer/index.html` and its data)** so it shows the state after P1–P9: pipeline flow with the pooled stages (P2, P3, `pooled`), Datasets tab (MAMA-MIA and TCGA images now used for training/testing, and why), configurations (`configs/pooled/`, new fields), Propositions/design status (pooled design items done), models R1/R2/R3 and gates. Regenerate `workflow-data.js` (`sync_data.py`) and `config-data.js` (`config_space.py`); `node --check`; headless browser load in light and dark without console errors | `workflow-viewer/` | P1–P9 |

Rules carried over: identities of all existing configs stay pinned; no image download on the local PC; data never
committed; `runs/campaign` and `runs/archive` frozen; all cluster paths in root scripts only.

## 6b. Figures and tables for the two radiology papers (what P6 must generate)

Checked 2026-12-22: the existing `python -m mribreast paper` produces the full radiology set (Eur Radiol limits:
≤ 5 tables, ≤ 6 figures; CLAIM, TRIPOD+AI, STARD items; source data; draft statistics text) **for the single-cohort
Oncotype study only**. It loads only Oncotype runs. Multi-cohort items are missing. P6 therefore adds
`python -m mribreast paper --study pcr|receptor` with the set below. It reuses the existing generators (ROC with
bootstrap bands, calibration with Wilson CIs, decision curves, Table 2 layout, FDR tables, source data,
`numbers.json`, `paper_report.md`) and adds the multi-site items. Every number comes from out-of-fold or held-out
predictions; nothing is typed by hand except the prior-studies table and the graphical abstract.

Slots follow Eur Radiol (5 tables, 6 figures main text); the same files fit Radiology / Radiology: AI after
renumbering. **Journals (decided 2026-12-22, user): paper A → Radiology: Artificial Intelligence (`docs/article/radiology-ai.md`,
instructions and checklist verified: 4 tables, 6 figures with ≤ 4 parts, **supplement ≤ 12 pages**, 35 references,
Methods ≤ 800 words, ≤ 10 abbreviations, charts as EPS/1200 dpi TIF, images 300 dpi TIF, no PNG at revision; so
Table 5 of paper A moves to the supplement, the ESM is page-budgeted (priority list in radiology-ai.md §6) and
everything else goes to a public repository with source data);
paper B → European Radiology (`docs/article/eur-radiol.md`: 5 tables, 6 figures).**

**Submission order for paper A (decided 2026-12-22, user):** Radiology: AI first; if rejected, European Radiology.
Never both at once (sole-submission rule; ICMJE/COPE duplicate submission). `paper --study pcr --journal
radiology-ai|eur-radiol` produces both formats from the same results (limits, abstract headings, Key Points /
summary statement, table and figure numbering, supplement budget, figure file formats), so a switch after rejection
is a re-run, not a rewrite. If paper A ends up in European Radiology, paper B moves to another journal (e.g.
Radiology: Imaging Cancer, Insights into Imaging, Breast Cancer Research), so one journal never holds both.

### Paper A: pCR

| Slot | Content | Guideline item |
|---|---|---|
| **Fig 1** | Flowchart per collection: available → exclusions by reason (no pre-treatment DCE, no pCR, no NAC, duplicate patient, failed conversion, no lesion mask) → analysed; with pCR counts | STARD/CLAIM flow, TRIPOD+AI |
| **Fig 2** | Study design: collections → preparation (reorientation, time-based phases, lesion masks) → R2 multi-task CNN + receptor model → fusion; leave-one-collection-out scheme drawn as folds | CLAIM model + partitions |
| **Fig 3** | ROC on each held-out collection (ISPY2 primary, DUKE, UCSF-sagittal): receptor baseline, R2 image, fused; bootstrap bands | primary result |
| **Fig 4** | **Forest plot of AUC and ΔAUC per held-out collection**, with random-effects pooled estimate, I² and 95 % prediction interval (heterogeneity across sites) | TRIPOD+AI / TRIPOD-Cluster |
| **Fig 5** | **a** calibration per held-out collection, **b** decision curve (treatment-planning thresholds) | TRIPOD+AI calibration, clinical utility |
| **Fig 6** | Representative cases: correct and wrong predictions per subtype, with the lesion mask and the model's saliency map (Grad-CAM) | CLAIM interpretability, failure analysis |
| **Table 1** | Patient and acquisition characteristics **per collection** (age, HR, HER2, subtype, pCR, vendor, field strength, plane, slice thickness, first post-contrast time) | CLAIM data, TRIPOD+AI |
| **Table 2** | Discrimination and calibration per held-out collection and model: AUC (CI), Brier, calibration intercept/slope, sensitivity/specificity/PPV/NPV (n/N, Wilson CI) at the inner-CV threshold | primary + key metrics |
| **Table 3** | Pre-specified primary comparison (fused vs receptor baseline on ISPY2, paired DeLong), then secondary comparisons with BH *q* | analysis plan §2, §4 |
| **Table 4** | Within HR×HER2 strata: n, pCR rate, AUC of receptor-free image model and fused model per held-out collection | subtype confounding |
| **Table 5** | Comparison with prior baseline-MRI pCR studies, marked internal vs cross-site (by hand, `lit-pcr-neoadjuvant.md`) | discussion |
| ESM S1 | All models (R1, R1-mt, R2 variants, R2-seg, **R2-2D**, R3, **RAD, RAD+T0**, single-collection training) vs R2, ΔAUC, FDR | secondary analyses |
| ESM S2 | Does pooling help? AUC of single-collection vs pooled training on each held-out collection (figure + table) | secondary |
| ESM S3 | Data partitions: per LOCO fold and role (fit, calibration, selection, threshold, held-out) the n and events | CLAIM partitions |
| ESM S4 | Segmentation: Dice per held-out collection (MRI-CORE zero-shot, fine-tuned, nnU-Net), by lesion size; QC counts | CLAIM ground truth / annotation |
| ESM S5 | Site probe: collection-classifier AUC on the representations; results by vendor and field strength | bias / generalisability |
| ESM S6 | Sensitivity analyses: strict ypT0, index-based phases, box crops (Duke), I-SPY2 arm added to the baseline, seed spread | robustness |
| ESM S7 | Datasets: source, licence, n, selection (update of Table S5) | data availability |
| ESM S8 | Model and training details: architecture, inputs, augmentations, optimiser, schedule, early stopping, software and hardware; input scaling of the MRI-CORE embeddings and why it was changed (analysis plan, *Amendments*) | CLAIM model + training |
| Checklists | CLAIM 2024 and TRIPOD+AI filled with section/page pointers (`paper_report.md` drafts the evidence column) | submission |

### Paper B: virtual biopsy (receptors and subtype)

Same structure, with these differences:

| Slot | Content |
|---|---|
| Fig 1 | Flowchart per collection **plus TCGA** (external test) |
| Fig 3 | ROC for TN on each held-out collection and TCGA; HR+ and HER2+ as positive/negative controls in a second row |
| Fig 4 | Forest plot of AUC per target × held-out collection (TN, HR+, HER2+, ER+, PR+), random-effects pooled AUC, I², prediction interval |
| Fig 5 | **a** calibration for TN per held-out collection, **b** confusion matrix and one-vs-rest AUCs for `subtype4_hr` |
| Fig 6 | Representative cases per subtype with saliency maps, including failures |
| Table 1 | Characteristics per collection and TCGA |
| Table 2 | Per target and held-out collection: AUC (CI), Brier, calibration, sensitivity/specificity/PPV/NPV |
| Table 3 | Primary hypothesis (TN on ISPY2 vs 0.5) and secondary comparisons (BH *q*), incl. comparison with Saha 2018 on Duke |
| Table 4 | TCGA external test (all targets) and Duke grade 3 (internal CV) |
| ESM (B) | S1 additionally lists AGE, AGE+R2, R2-2D and RAD per target |
| Table 5 | Prior receptor/subtype MRI studies, internal vs external (by hand, `lit-receptor-subtype-grade.md`) |
| ESM | as paper A (S1 models, S2 pooling, S3 partitions, S4 segmentation, S5 site probe, S6 sensitivity, S7 datasets, S8 model details, checklists) |

### Oncotype in paper B (decided 2026-12-22, user)

Paper B reports the Oncotype study as a **negative result** in one discussion paragraph and one supplement item
(Oncotype DX is a molecular assay, like receptor status, so it belongs with the virtual-biopsy question):

* **What is reported:** the Oncotype analysis exactly as pre-specified in `docs/article/analysis-plan.md` (fixed
  2026-12-07): binary recurrence score ≤ 18 vs > 18, Duke patients with a score, patient-grouped nested CV, reference
  model B1 and the clinical baseline, from **campaign v2** (`runs/campaign_v2`). Expected message, if v2 confirms v1: MRI
  did not predict the recurrence score at n ≈ 257 (image and fused AUC near 0.5, clinical baseline ≈ 0.57), in contrast
  to receptor status, which MRI does capture across sites. Possible reasons stated: few patients and events, a score
  driven by proliferation and hormone-receptor genes that are only partly visible on DCE-MRI, and no external cohort
  with the clinical assay.
* **What is not reported:** v1 numbers as results. v1 image models read the Duke boxes with the wrong slice order
  (box convention, `docs/imaging.md` §4), so v1 is cited at most as the motivation for the pivot, labelled superseded.
  If v2 has not run when paper B is written, the paragraph waits; it is never filled from v1.
* **How it is framed:** a separate, earlier, pre-specified analysis on a subset of Duke, not a target of the pooled
  study and not part of its hypothesis tests or multiplicity. It is a reason for the pivot, stated openly, which
  protects the pooled papers from the appearance of target shopping.
* **Slots:** discussion paragraph (paper B) + ESM table "Oncotype DX recurrence score (pre-specified, Duke only)" with AUC
  (CI) for the clinical, image and fused models and the primary comparison. Paper A only mentions it in one sentence of
  the introduction or discussion, if space allows.

### Not generated (manual)

Graphical abstract, cover figure, final translation of workbook codes in Table 1, Table 5 (literature), and the
final choice of representative cases (the code proposes candidates by fixed rules: highest/lowest probability
per stratum and true/false class, so cases are not cherry-picked).

### Checks for P6 (tests on synthetic multi-collection data)

* every slot above is produced for both `--study` values, with source data CSVs;
* the primary comparison in Table 3 matches the analysis plan (model ids, held-out collection, test);
* no slot mixes held-out predictions of different LOCO folds into one AUC unless labelled as pooled;
* the random-effects summary reproduces a hand-computed DerSimonian–Laird example;
* Oncotype `paper` output stays byte-identical (pinned).

## 7. Helios resources (estimates, not measured)

**Limit: at most 400 GPU-h in total** for the whole pooled study, including segmentation, embeddings, gates and R3 (user,
2026-12-23). The table is the original estimate; the estimate per run is in `configs/pooled/README.md`.

| Item | Storage | GPU-h (GH200) |
|---|---|---|
| Duke full cohort DICOM → NIfTI (W0.2) | ≈ 350 GB DICOM transient, ≈ 90–130 GB NIfTI | – (CPU) |
| MAMA-MIA ISPY1 + ISPY2 + NACT images | 50 GB | – |
| TCGA selected DCE | 16 GB | – |
| Segmentation S0 + S1 (4 LOCO + final) + S3 | < 5 GB | 30–60 |
| R1 embeddings, all ≈ 2,150 studies × 3 phases | < 1 GB | 5–10 |
| Pooled radiomics, ≈ 2,150 studies × 4 inputs | < 1 GB | – (CPU, ≈ 1–2 h per 100 studies per core) |
| R2-2D, 3 LOCO folds + final, 5 seeds | cache ≈ 5 GB | 15–30 |
| R1 / R1-mt / T0 / F, LOCO + internal, 5 seeds | – | CPU or < 5 |
| R2 multi-task 3D, 3 LOCO folds + final, 5 seeds; G-init pilot; R2-seg | cache ≈ 20 GB | 90–170 |
| R3 fine-tuned MRI-CORE (only if gate G-R3 passes) | – | 60–150 |
| **Total** | ≈ 250 GB peak scratch | **≈ 145–260**, up to 410 with R3 (R2 primary adds G-init and R2-seg; R2-2D adds 15–30) |

## 8. Gates (pre-specified)

* **G-S**: segmentation quality (§3) before any mask-based run on Duke non-NAC patients.
  **Changed by the user on 2026-12-30, after the result was seen:** only the median Dice ≥ 0.75 decides; the comparison
  with nnU-Net is reported. Result: 0.830 on 261 held-out Duke cases (passes); 0.839 against 0.911 − 0.05 = 0.861 on the
  229 cases with an nnU-Net mask (the original rule failed). Reason: the expert masks are corrected nnU-Net outputs, so
  nnU-Net is not an independent comparator. Both papers have to say this.
* **G-HR**: R2 `hr_pos` in internal patient-grouped CV within the training collections (never a held-out fold) must
  reach AUC ≥ 0.60 (positive control). If not, the pipeline
  is debugged before any pCR or TN result is looked at.
* **G-init**: R2's initialisation (DenseNet121 from scratch vs ResNet18 with MedicalNet weights) is chosen on the
  control target `hr_pos`, internal patient-grouped CV within DUKE and UCSF-sagittal only (ISPY2 labels unseen,
  no primary or secondary endpoint looked at). Higher mean AUC wins; if |ΔAUC| < 0.01, DenseNet121 (the tested
  existing branch). Decided before the analysis plan is fixed, and written into it.
* **G-R3**: R3 runs only if a pilot on `hr_pos` (same data as G-init) shows it trains stably; it is a secondary
  comparison either way.
* No gate looks at held-out collection pCR or TN results.

## 9. Risks

| Risk | Mitigation |
|---|---|
| The image adds nothing to receptors for pCR (most likely outcome) | pre-specified null-tolerant reporting ("numerically higher", CIs), strata, power stated up front |
| Site signal dominates (plane, timing, vendor) | LOCO, balanced sampling, time-based phases, collection probe, strata |
| I-SPY2 pCR depends on the randomised arm | arm from the TCIA clinical workbook as a reported covariate in strata; not a predictor in the primary model |
| Duke non-NAC masks are predicted, NAC masks are expert | box-crop sensitivity analysis; `mask_kind` reported; G-S gate |
| MAMA-MIA expert masks were made with an nnU-Net trained on Duke/TCGA images | recorded; affects lesion location only, not labels |
| ISPY2 has HR but no ER/PR | primary B target uses HR×HER2 only |
| Full-cohort Duke download is large | the A paper does not need it (Duke NAC 291 is a subset); B's Duke part does |

## 10. Decisions for the user

1. ~~Primary endpoints: TN (B) and pCR ypT0/is (A), as proposed?~~ **Decided 2026-12-22 (user): yes** — `tn_hr` for B, `pcr_pooled` (ypT0/is ypN0) for A.
2. ~~Primary image model?~~ **Decided 2026-12-22 (user): R2** (3D CNN, multi-task, mean of 5 seeds, safeguards
   above); R1 is the key secondary; R2-pre/R2-scratch, R2-seg and R3 are secondary. R1-juno was dropped on 2026-12-23 (user), before any pooled result.
3. ~~TCGA held out entirely?~~ **Decided 2026-12-22 (user): yes**, never trained on or tuned on; applied once in paper B.
4. ~~Helios budget?~~ **Decided 2026-12-23 (user): at most 400 GPU-h in total**, including segmentation, embeddings, gates
   and R3. This replaces the figure approved on 2026-12-22 (≈ 100–200 GPU-h, up to 350 with R3). Scratch:
   roughly 600–700 GB if nothing is deleted (estimate). The 350 GB of temporary Duke DICOM was accepted on 2026-12-23;
   check the free space first (runbook, step 0).
5. ~~One paper or two?~~ **Decided 2026-12-22 (user): two papers** (A pCR, B virtual biopsy) on one infrastructure; each
   has its own primary hypothesis at α = 0.05 (no Holm across papers).
6. **One model, all targets. Decided 2026-12-23 (user): yes.** One trained multi-task R2 is evaluated on all of its heads,
   instead of one training per target. Built as task P7b; pCR keeps its own training.
