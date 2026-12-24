# Assumption register

Audit of commit `0c5b931`, 2026-12-24, on the Helios login node. Main report: [final-validation.md](final-validation.md).

**Who decided:** `AI` = written by an AI session, no sign that you were asked. `Owner(text)` = an AI-written document says you
decided it. All commits carry an AI co-author line, so Git cannot confirm any `Owner(text)` entry: please confirm the list
in section 2. `Documented` = follows a published source.

**Labels:** PROVEN (real data or Helios), TESTED (synthetic, fake Slurm, dry run), READ (code only), UNKNOWN.
Ordered by risk. Rows marked **confirmed wrong** are findings of the main report.

## 1. Register

| # | Assumption | Where | Who | Evidence | What breaks if it is wrong | Paper | Cheap check before GPU hours |
|---|---|---|---|---|---|---|---|
| 1 | Everyone with a known pCR label had neoadjuvant chemotherapy | `data/targets.py:431` | AI | **confirmed wrong**: 19 of 300 Duke patients had none. PROVEN | easy negatives in the pCR cohort (18 remain after the phase rules, all HR+ without pCR) | A | done |
| 2 | All images reach the models in LPS orientation | `pooled-design.md:85`; `prepare_external.slurm:150` | AI | **confirmed wrong for Duke**: about 72% of old Duke series are RAS (rotated 180° in plane). PROVEN | segmentation and gate G-S, R1, R1-mt | A, B | count `orientation` in the new Duke sidecars |
| 3 | Duke workbook codes are written `0 = GE` | `reporting/pooled_cohort.py:58-73` | AI | **confirmed wrong**: the header says `GE MEDICAL SYSTEMS=0`. PROVEN | Table 1 and S5 show wrong vendor, field strength, slice thickness | A, B | done |
| 4 | Early 120–180 s and late 450–600 s make the collections comparable | `prepare/phases.py` | AI; "late after early" Owner(text) | **contradicted**: early medians 135 (I-SPY2) to 420 s (NACT). PROVEN on the public table | other contrast phase per held-out collection | A, B | done; your decision |
| 5 | One of 8 conventions maps the TCGA `.les` masks onto our NIfTI | `tcga_lesions.py:36` | AI | fails after re-orientation of RAS and sagittal images. TESTED | no usable TCGA expert masks | B | `from`/`to` in `reorient_report.csv`, then overlays |
| 6 | The Oncotype appendix comes from campaign v2 | plan §8 | Owner(text), superseded 2026-12-24 | v2 is not to be run. READ | appendix stays empty | B | your decision |
| 7 | Duke sidecar AcquisitionTime equals the MAMA-MIA time | `phases.py:107-114, 338-341` | AI | falls back to other time tags. UNKNOWN | other phases chosen in Duke | A, B | compare the 291 NAC cases after the first Duke batch |
| 8 | The direction of the expert Duke masks can be found from overlap with the box (≥ 0.2, gap ≥ 0.1) | `segmentation/pooled.py:58-61` | AI | tuned on a public copy: 268 of 291 pass, 23 left out. Original files UNKNOWN | mirrored masks; mask not independent of the box | A, B | `mapping_audit.csv` and about 10 overlays |
| 9 | Duke slice order follows InstanceNumber, box convention `tcia` | converter sidecar, `annotations.py` | AI, checked on a sample | 32 of 40 sampled series are reversed; full cohort open | boxes on wrong slices | A, B, Onc | `docs/research/audit_box_slice_order.py DOWNLOAD_ROOT Annotation_Boxes.xlsx` |
| 10 | Expert and predicted masks are interchangeable | `segmentation/predict.py:4-9` | AI | in Duke, 29% TN with chemotherapy (mostly expert masks), 12.5% without (predicted). PROVEN counts | in folds that train on Duke, RAD could learn the mask source; with Duke held out, test features shift with it | B, A | Duke results by mask origin |
| 11 | Pre-contrast percentiles suit the MRI-CORE input after contrast | `mricore_pooled.py:34-35` | AI; open in runbook §6 | MRI-CORE was trained on per-slice min–max | saturated tumours in R1, R1-mt | A, B | `--limit 3` test, read `early_clipped_fraction` |
| 12 | Phases 0, 1, 2 are a fair fallback when times are missing | `phases.py` | AI | 33 cases; I-SPY2 "late" is then about 223 s, not 490 s. PROVEN | "late" is really early | A, B | done |
| 13 | 2 h per 3D training, 1.5 h per warm-up, 70 h preparation | `configs/pooled/budget.sh:10-20` | AI | the source job took 0.91 h, not 9 h. PROVEN for v1; pooled UNKNOWN | wrong cuts, or 400 h passed | all | 200-step segmentation test, then G01 |
| 14 | Every hour estimate can be scaled with G01 | `submit.sh --set-hours-3d` | AI | G01 has no I-SPY2; other runs need about 1.5 times as many steps on average. READ | budget admits too much between 1.4 and 2.1 h | all | enter 1.5 × the measured value |
| 15 | `POOLED_WARMUP=cpu` works with a CPU grant | runbook step 5 | AI | **confirmed wrong**: `ML-bundle` does not load on x86_64. PROVEN on the login node | warm-up fails, trainings never start | A, B | keep the default `gpu` |
| 16 | A 96 mm crop holds the lesion | `pooled_input.py:106-128` | unclear | larger in 83 of 1,506 cases. PROVEN | extent of the largest tumours is cut | A, B | done; state it |
| 17 | "Strict" pCR is strict in every collection | `targets.py` | AI | differs only in 12 Duke cases. PROVEN | misleading label, GPU hours | A | done |
| 18 | Gate limits: G-S 0.75 and −0.05, G-HR 0.60, G-init 0.01, the G-R3 rule | `configs/pooled/`, design §8 | AI (G-R3 marked as a proposal) | no source given | pass or fail without a reason | A, B | confirm before results |
| 19 | The nnU-Net masks are a neutral comparator for G-S | gate G-S | AI | it was trained on Duke and TCGA cases, inside hand-drawn volumes. PROVEN | gate misread | A, B | disclose |
| 20 | Hyperparameters: batch 8, lr 1e-4, weight decay 0.01, 30 epochs, patience 10, α grid, MLP 128, 8 slices for R3 | `configs/pooled/base.conf` | AI | no source beyond "campaign value" | under- or overfitting | A, B | confirm before fixing the plan |
| 21 | Flips on all three axes are acceptable augmentation | `pooled_input.py:420-424` | AI | anatomically implausible, often used | mild loss | A, B | confirm |
| 22 | `balanced_group`: Duke, I-SPY2 and UCSF in equal parts | `base.conf` | Owner(text) | 235 UCSF patients repeat often | memorising UCSF | A, B | confirm |
| 23 | I-SPY1 and NACT form one held-out collection | design | Owner(text) | first post 376 against 420 s; pCR 49/167 against 11/64 | mixed estimate | A, B | separate lines in the supplement |
| 24 | The primary-lesion mask represents the patient | input design | AI | bilateral: 30 cases; multifocal: Duke 139/291, I-SPY2 389/980. PROVEN | label may belong to another tumour | A, B | sensitivity without bilateral cases |
| 25 | Checkpoints chosen on TN are fair to the other heads | plan §2 | Owner(text) | disclosed in runbook §6, item 11 | weaker HR, HER2, ER, PR results | B | state it |
| 26 | MedicalNet is used as it was trained | `models/multitask.py` | AI | other strides, no dilation, other normalisation. READ | G-init undervalues pretraining | A, B | disclose, or change before G02 |
| 27 | 2D against 3D isolates the dimension | `base.conf` `two_d()` | AI | if G-init picks MedicalNet, 2D is untrained and 3D pretrained. TESTED | "does 3D help?" also measures pretraining | A, B | state the limit |
| 28 | MRI-CORE never saw the test patients | `segmentation-mri-core.md:211` | AI, left open | its exams are from 2016–2020, the Duke cohort ends in 2014: same exams excluded, same patients possible | mild exposure of R1 and the segmenter | A, B | disclose |
| 29 | Radiomics settings: bin width 5, 1 mm, clip −1 to 5 | `radiomics_params_v1.json` | AI | no source in the file; frozen after the first run | unstable texture features | A, B | confirm before the first run |
| 30 | Three different intensity rules are comparable (R2, MRI-CORE, radiomics) | `pooled_input.py:49-52` and others | AI | READ | models do not see the same input | A, B | state in Methods |
| 31 | PyRadiomics compiles and runs in a CPU job | `pooled_features.slurm:102-120` | AI | built on the login node only; internet on CPU nodes UNKNOWN | RAD rows missing | A, B | `--limit 3` radiomics test |
| 32 | `.les` support rule: 10 cases, 70% agreement, 4-voxel shell | `tcga_lesions.py:37` | AI | two conventions differ by one voxel, so `unresolved` is likely | manual choice | B | overlays |
| 33 | Duke clinical columns are found by Excel letter | `duke.py` | legacy code | all pooled labels match an independent decoding. PROVEN for labels | wrong predictor in the Oncotype models | Onc | compare header row and letters |
| 34 | The Duke pre-contrast series is the one named without a phase token | `duke.py:244-263` | AI | ambiguous series are excluded, not guessed | wrong pre phase | A, B | phase audit after the download |
| 35 | DerSimonian–Laird is usable with 3 collections; 2,000 bootstraps | `reporting/meta.py:19` | AI | matches a hand calculation; the code warns about small k | interval too narrow | A, B | statistician confirms |
| 36 | Treatment-arm analysis: 5 folds, at least 30 patients per arm | `treatment_arm.py:25` | AI; the analysis itself Owner(text) | arms have 19–115 patients | small arms merged | A | confirm |
| 37 | Scratch keeps the only copy of images, masks and checkpoints long enough | runbook §1 | AI | scratch is purged; age UNKNOWN | see A2-01 in the report | all | ask the PLGrid helpdesk |
| 38 | Slurm rejects jobs when home is over 90% full | memory note | AI | source not found on Helios | jobs rejected | all | ask the PLGrid helpdesk |
| 39 | 0-GPU jobs may run on the GPU account | `base.conf:134` | AI | they ran in December; charge and permission UNKNOWN. You ruled them out on 2026-12-23 | breaks your rule | A, B | ask the PLGrid helpdesk |
| 40 | "About 10% of Duke series are reversed" | section 3 | AI | a later sample found 32 of 40 | wrong text only; no logic uses it | A, B, Onc | full-cohort audit (row 9) |
| 41 | HR = ER or PR everywhere | `mama_mia.py` | Documented | equal in every Duke, I-SPY1 and NACT row. PROVEN | – | B | done, correct |

## 2. "Decided by the user" entries: all confirmed

The user confirmed each entry one by one after the fixes of 2026-12-24 (decision 8). The limit of 400 GPU-h was already in
their brief.

| Entry | Confirmed |
|---|---|
| Endpoints | A: pCR as ypT0/is ypN0; B: triple-negative |
| Main image model | R2, mean of 5 seeds, backbone by gate G-init |
| TCGA | never trained or tuned on; applied once in paper B, descriptive |
| Papers | two, one primary hypothesis each, no correction across them |
| Receptor targets | one network with several heads, checkpoints selected on triple-negative |
| Late phase | only among phases after the early one |
| Batches | Duke, I-SPY2 and UCSF in equal parts (`balanced_group`) |
| Tied epochs | lowest inner validation loss |
| I-SPY2 treatment arm | side analysis of paper A, table S6, no q value |
| Journals | A: Radiology: Artificial Intelligence, then European Radiology; B: European Radiology |
| Duke DICOM | deleted per series after the voxel check |
| "Virtual biopsy" | used, and defined at first use: a prediction from images that does not replace a tissue biopsy |
| Oncotype | reported in paper B (one paragraph, one supplement table) from the two new runs, whatever they show |

## 3. Places that still give the old 10% number

Your lead 7. No logic depends on it (READ, checked twice). One text reaches the generated paper report.

`src/mribreast/reporting/paper.py:76-80` (goes into the report) · `configs/campaign/README.md:32,61` ·
`docs/datasets/mama-mia.md:168-173,347` · `docs/imaging.md:153-156` (contradicted by lines 172-180) · `docs/acceptance.md:738` ·
`src/mribreast/config/schema.py:486` · `src/mribreast/imaging/annotations.py:13` ·
`tests/unit/test_box_axis_convention.py:13,170` · `workflow-viewer/datasets.js:38,77` · `workflow-viewer/workflow-data.js:2604,4383` ·
`workflow-viewer/workflow.json:1081,1860` · `docs/article/analysis-plan.md:124` (frozen plan: leave it).

## 4. Citations and external facts checked at the source

* **Correct (PROVEN):** MAMA-MIA counts 980 / 291 / 171 / 64; Saha 2018 test AUCs (TN 0.654, ER 0.649, HER2 0.500);
  arXiv 2612.29117, 2608.09991, 2603.01250, 2506.12190; MedicalNet MIT licence; Duke 922 patients; `.les` header and mask format.
* **Not documented at the source:** the first index of the `.les` coordinates.
* **Not reachable:** Radiology: AI instructions (HTTP 403) and the Cyfronet documentation.
