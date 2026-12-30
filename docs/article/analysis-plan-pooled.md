# Analysis plan: pooled pCR (A) and receptor/subtype (B) study — DRAFT

**DRAFT, 2026-12-22. Not yet fixed.** It becomes fixed when the user approves it and the commit that changes this
line to "Fixed on <date>, before any pooled result was seen" is made. Until then nothing in `configs/pooled/` may
be run on real labels except the gates in §6 that do not look at held-out results. After fixing, any change is a
dated entry under *Amendments*, and the manuscript reports it.

Design: `docs/research/pooled-design.md`. This plan is separate from the Oncotype plan
(`docs/article/analysis-plan.md`, fixed 2026-12-07), which stays unchanged; Oncotype results are reported as an
earlier, separate analysis.

## 1. Questions and endpoints

| | Paper A (pCR) | Paper B (virtual biopsy) |
|---|---|---|
| Question | Does pre-treatment DCE-MRI add to receptor status for predicting pCR at a new site? | Does pre-treatment DCE-MRI predict triple-negative status at a new site? |
| Label | `pcr_pooled`: ypT0/is ypN0. Duke derived from the workbook (codes 1, 3, 4 → pCR; 2 → no pCR; 5 → missing) | `tn_hr`: HR− and HER2−, from HR×HER2 (HR+ = ER+ or PR+; HER2 borderline → missing) |
| Population | neoadjuvant chemotherapy patients (Duke: workbook column "Neoadjuvant Chemotherapy" = 1) with a pre-treatment DCE study and known label | all patients with a pre-treatment DCE study and known HR and HER2 |
| Unit | patient (one pre-treatment study per patient) | patient |

## 2. Primary models and comparison

* **Image model (both papers): R2**, a 3D CNN on lesion-centred crops (mask ROI; pre-contrast, early and late
  post-contrast selected by acquisition time, and the enhancement map as four channels), one output head per target,
  trained on all training collections with label masking and balanced sampling: DUKE, ISPY2 and UCSF-sagittal
  (ISPY1 and NACT together) contribute equally to the training batches (user, 2026-12-23). The
  **prediction is the mean probability of 5 seeds**. The backbone (DenseNet121 from scratch or ResNet18 with MedicalNet
  weights) is chosen by gate G-init (§6) and, with every training setting, written into this section before the plan
  is fixed: *[to fill from `configs/pooled/base.conf`: backbone, crop, spacing, augmentations, optimiser, schedule,
  epochs, early stopping]*. No setting is tuned on a held-out collection.
  Phase rule `pooled-phases-v1` (`docs/imaging.md` §9b): pre = phase 0. Early = the post phase at 120–180 s nearest
  150 s, else the first post. Late = among post phases **after the early one**, the one at 450–600 s nearest 525 s,
  else the last post, else the early phase. Studies without strictly increasing times per phase use phases 0, 1, 2 by
  index. The rule does not make the contrast timing comparable; the times are reported and the index rule is the sensitivity
  analysis (§4, "Both", 4). Published MAMA-MIA times, seconds after the pre-contrast phase:

  | Collection | early, median (s) | early inside 120–180 s | late, median (s) |
  |---|---|---|---|
  | ISPY2 | 135 | 483 of 960 | 490 |
  | DUKE (291 in MAMA-MIA) | 210 | 60 of 291 | 473 |
  | ISPY1 | 376 | 4 of 158 | 688 |
  | NACT | 420 | 0 of 64 | 782 |

  The "after the early one" condition was added during implementation and confirmed by the user on
  2026-12-23.
* **One network, several targets** (user, 2026-12-23). Paper A uses a network whose checkpoints are selected on pCR.
  Paper B uses one network whose checkpoints are selected on `tn_hr`; its other output heads give `hr_pos`, `her2_pos`,
  `er_pos`, `pr_pos` and `subtype4_hr`. A second network trained inside Duke, with an added grade head, gives the Duke
  internal results including `grade3`. For each head, thresholds, recalibration, α and the clinical partner model are
  fitted on inner patients with that head's label. A patient who contributed any label to a fold's network is never
  evaluated in that fold. The pCR output of the paper B network is not reported.
* **Checkpoint ties.** Among epochs with equal inner validation AUC, the epoch with the lowest inner validation loss is
  kept. Set before any real result was seen; confirmed by the user on 2026-12-23.
* **Receptor baseline (A): T0**, logistic regression on HR, HER2 and age.
* **Fused model (A): F** = `α·p_R2 + (1−α)·p_T0`, α from {0.25, 0.5, 0.75}, chosen on one inner
  holdout (the threshold patients of the fold, who train no model).
* **Size of the inner groups** in the primary fold of paper A (I-SPY2 held out), before patients without images or masks are
  left out: 383 patients (101 pCR) fit the network, 64 (16 pCR) choose the checkpoint, 64 (19 pCR) set α, the recalibration
  and the threshold. These choices are therefore uncertain; this is reported as a limitation (user, 2026-12-24).
* **Primary hypothesis A:** on the held-out **ISPY2** collection, AUC(F) − AUC(T0) > 0 (paired DeLong, two-sided).
* **Primary hypothesis B:** on the held-out **ISPY2** collection, AUC(R2, `tn_hr`) > 0.5 (DeLong, two-sided).
* α = 0.05 per paper. A and B are **two separate papers** (decided 2026-12-22), each with one primary hypothesis,
  so no correction across them. Each manuscript cites the other and this shared plan.
* ISPY2 is the primary held-out collection because it is the largest (980; 316 pCR, ≈ 360 TN) and gives a 95 % CI
  half-width of about ±0.04. The DUKE held-out result is the **key secondary** analysis.
* Wording: a non-significant ΔAUC is reported as such ("numerically higher", never "no difference" or "equivalent").

## 3. Validation

1. **Leave-one-collection-out.** Outer folds: ISPY2, DUKE, UCSF-sagittal (ISPY1 + NACT). The model is trained on the
   other collections; the penalty comes from patient-grouped inner CV; α, calibration and
   threshold come from one patient-grouped inner holdout inside them,
   stratified by collection × label. The held-out collection is used once, for the final prediction.
2. **TCGA (B only):** the final model, trained on all four collections, is applied once to TCGA (91). Descriptive.
3. Canonical patient keys are unique across collections (MAMA-MIA DUKE = Duke; MAMA-MIA ISPY2 = TCIA I-SPY2).
4. No harmonisation step (ComBat, normalisation statistics, feature selection) is fitted on a held-out collection.

## 4. Secondary analyses (Benjamini–Hochberg within each paper)

A:
1. Same comparison on the held-out DUKE and UCSF-sagittal collections.
2. Within HR×HER2 strata (four strata, each held-out collection).
3. R2 image-only AUC vs 0.5.
4. Strict definition `pcr_pooled_strict` (ypT0 ypN0).
5. Side analysis, not a test of this family (no *q* value): the I-SPY2 treatment arm added to T0, against T0, by
   patient-grouped five-fold cross-validation inside I-SPY2 only. Arms with fewer than 30 patients in the fit rows are
   pooled; missing arms form their own level. The arm is in no other model.

B:
1. Held-out DUKE and UCSF-sagittal collections; TCGA.
2. `hr_pos` (positive control), `her2_pos` (weak/negative control), `subtype4_hr` (macro AUC, one-vs-rest),
   `er_pos`/`pr_pos` (held-out DUKE and UCSF-sagittal only; I-SPY2 does not record them, so no random-effects estimate is given; user, 2026-12-24), `grade3` (Duke internal CV only).
3. Comparison with the published Duke hold-out (Saha 2018: TN 0.65, ER 0.65, HER2 0.50) on our Duke internal CV.
4. **Clinical baseline:** AGE (penalised LR on age, the only clinical variable common to all collections) and the fused
   AGE+R2 (`α·p_R2 + (1−α)·p_AGE`), each held-out collection: does the image add to age?

Both:
1. **Does pooling help?** R1 trained on the training collections vs R1 trained on a single collection (ISPY2-only
   applied to DUKE; Duke-only applied to ISPY2).
2. **Model comparisons (each vs R2, paired DeLong):** R1 (frozen MRI-CORE features + LR; key secondary), R1-mt,
   the R2 initialisation not chosen by G-init, R2-seg (auxiliary segmentation head), R3 (fine-tuned MRI-CORE),
   **R2-2D** (same network in 2D on the
   largest-area mask slice and its neighbours: does 3D help?) and **RAD** (pooled PyRadiomics features from the lesion
   mask, one fixed parameter file, penalised LR: deep learning vs radiomics). For A also **RAD+T0** vs T0.
3. **Lesion location:** Duke with box crops instead of masks.
4. **Phase selection:** by index (0–2) instead of by acquisition time (runs O08, O09; to be run: user, 2026-12-24).
5. Calibration (intercept, slope), Brier and ΔBrier, sensitivity and specificity at the inner-holdout threshold.
6. Robustness: five seeds of the outer procedure (folds fixed by collection; seeds vary inner splits and
   initialisation); report the spread.

**Computing limit: 400 GPU-hours in total** (user, 2026-12-23). The following are done only if the measured training time
allows, in this order: phase selection by index; the R2 initialisation not chosen; R2-seg; R3; four additional outer
seeds. The spread of the five ensemble members is reported in any case; it does not include variation of the inner split.
Analyses removed for this reason are named here before the plan is fixed: *[to fill after G01]*.

## 5. Confounding and bias checks (reported, not tested)

* Collection classifier on R2 and R1 representations (expected AUC ≈ 1).
* Results by vendor and field strength inside each held-out collection.
* Label prevalence per collection; calibration-in-the-large per held-out collection.
* Segmentation provenance per case (`mask_kind` expert or predicted) and Dice of the segmenter on held-out expert masks.

## 6. Gates allowed before fixing this plan

Gates may look only at quantities that are not primary or secondary outcomes on a held-out collection:

* G-S: segmenter Dice on expert masks.
* G-init: R2 backbone choice on `hr_pos`, internal CV within DUKE and UCSF-sagittal only (rule in the design §8).
* G-HR: R2 `hr_pos` internal CV within the training collections (positive control). **Amendment needed** if the
  final plan moves this gate to a held-out collection.
* Pipeline checks on synthetic data and descriptive cohort tables (counts, prevalence, acquisition parameters).

## 7. Sample size

| Held-out collection | A: n (pCR) | A: CI half-width at AUC 0.65 | B: n (TN, approx.) |
|---|---|---|---|
| ISPY2 | 980 (316) | ±0.04 | 980 (358) |
| DUKE | 281 labelled (76); 276 with usable phases | ±0.07 | ≈ 900 (≈ 160) |
| UCSF-sagittal | 231 (60) | ±0.08 | ≈ 210 (≈ 50) |
| TCGA | – | – | 91 (11), descriptive |

## 8. Relation to the Oncotype analysis

The Oncotype DX analysis (`analysis-plan.md`, fixed 2026-12-07; Duke only, recurrence score ≤ 18 vs > 18) is a separate,
earlier, pre-specified study. Its near-chance v1 result motivated this pivot, which is stated openly in paper B. It is
reported in paper B as a negative result from two runs of campaign v2 (B1 and A1; user, 2026-12-24) under its own plan (discussion paragraph + one supplement
table), never from v1 (image models affected by the box-reading error), and it is not part of the hypotheses or the
multiplicity correction of this plan.

## Amendments

The plan is still a draft, but these changes followed a result or a look at the images, so they are recorded here.
**Both papers report every entry of this list.**

* **2026-12-30, gate G-S (user).** Original rule: the fine-tuned segmenter's median Dice on held-out Duke is ≥ 0.75
  **and** ≥ the nnU-Net median on the same cases − 0.05. Result: 0.830 on 261 cases (met); 0.839 against a limit of
  0.861 on 229 cases (not met), so the gate failed. New rule: only the first condition decides; the nnU-Net comparison
  is reported. Reason: the expert masks are expert-corrected nnU-Net outputs and nnU-Net was trained on these patients,
  so it is not an independent comparator. No outcome model had been trained when the rule was changed.
* **2026-12-30, input scaling of the MRI-CORE embeddings (R1, R1-mt; user).** The setting was changed twice on the same
  day, on images and masks only, before any embedding model was trained and without looking at a label.
  Original: every phase scaled with the 0.5 and 99.5 percentiles of the pre-contrast volume and clipped. In a test on
  three Duke studies 9 %, 99 % and 70 % of the lesion voxels of the early phase saturated. Second setting: every phase
  with its own percentiles; 3 %, 28 % and 45 % still saturated. Six scalings were then compared on 120 studies (24 drawn
  at random per collection, seed 20261230; early phase, lesion slices used by the encoder):

  | Scaling | Mean share of lesion voxels saturated | Studies with more than 25 % |
  |---|---|---|
  | pre-contrast volume, 99.5th percentile (original) | 83 % | 96 % |
  | own volume, 99.5th percentile (second setting) | 45 % | 60 % |
  | own volume, 99.9th percentile | 19 % | 33 % |
  | own volume, 99.99th percentile | 2 % | 0 % |
  | each slice, 99.5th percentile | 29 % | 48 % |
  | **each slice, minimum to maximum (final)** | **0 %** | **0 %** |

  Final setting: minimum to maximum of each slice, for the pre, early and late inputs. Reason: nothing saturates, it is
  what MRI-CORE's own data code does, and it has no threshold to choose. Limits: brightness is not comparable between
  slices or phases, and one very bright spot darkens its slice; the enhancement map (0-300 %) keeps the scale between
  the phases. With the second setting the share differed between collections (25 % TCGA to 63 % NACT). R2 is not
  affected.
  *For the papers:* Methods (image preprocessing of R1 and R1-mt) states the final scaling; ESM S8 states both changes,
  the reason and this table.
