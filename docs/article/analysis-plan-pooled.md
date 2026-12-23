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
| Population | neoadjuvant chemotherapy patients with a pre-treatment DCE study and known label | all patients with a pre-treatment DCE study and known HR and HER2 |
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
  index. The "after the early one" condition was added during implementation and confirmed by the user on
  2026-12-23.
* **Receptor baseline (A): T0**, logistic regression on HR, HER2 and age.
* **Fused model (A): F** = `α·p_R2 + (1−α)·p_T0`, α from {0.25, 0.5, 0.75} chosen in inner CV.
* **Primary hypothesis A:** on the held-out **ISPY2** collection, AUC(F) − AUC(T0) > 0 (paired DeLong, two-sided).
* **Primary hypothesis B:** on the held-out **ISPY2** collection, AUC(R2, `tn_hr`) > 0.5 (DeLong, two-sided).
* α = 0.05 per paper. A and B are **two separate papers** (decided 2026-12-22), each with one primary hypothesis,
  so no correction across them. Each manuscript cites the other and this shared plan.
* ISPY2 is the primary held-out collection because it is the largest (980; 316 pCR, ≈ 360 TN) and gives a 95 % CI
  half-width of about ±0.04. The DUKE held-out result is the **key secondary** analysis.
* Wording: a non-significant ΔAUC is reported as such ("numerically higher", never "no difference" or "equivalent").

## 3. Validation

1. **Leave-one-collection-out.** Outer folds: ISPY2, DUKE, UCSF-sagittal (ISPY1 + NACT). The model is trained on the
   other collections; penalty, α, calibration and threshold come from patient-grouped inner CV inside them,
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
5. I-SPY2 treatment arm added to the receptor baseline (reported, not part of the primary model).

B:
1. Held-out DUKE and UCSF-sagittal collections; TCGA.
2. `hr_pos` (positive control), `her2_pos` (weak/negative control), `subtype4_hr` (macro AUC, one-vs-rest),
   `er_pos`/`pr_pos` where available, `grade3` (Duke internal CV only).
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
4. **Phase selection:** by index (0–2) instead of by acquisition time.
5. Calibration (intercept, slope), Brier and ΔBrier, sensitivity and specificity at the inner-CV threshold.
6. Robustness: five seeds of the outer procedure (folds fixed by collection; seeds vary inner splits and
   initialisation); report the spread.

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
| DUKE | 280 (≈ 76) | ±0.07 | ≈ 900 (≈ 160) |
| UCSF-sagittal | 231 (60) | ±0.08 | ≈ 210 (≈ 50) |
| TCGA | – | – | 91 (≈ 15), descriptive |

## 8. Relation to the Oncotype analysis

The Oncotype DX analysis (`analysis-plan.md`, fixed 2026-12-07; Duke only, recurrence score ≤ 18 vs > 18) is a separate,
earlier, pre-specified study. Its near-chance v1 result motivated this pivot, which is stated openly in paper B. It is
reported in paper B as a negative result from campaign v2 under its own plan (discussion paragraph + one supplement
table), never from v1 (image models affected by the box-reading error), and it is not part of the hypotheses or the
multiplicity correction of this plan.

## Amendments

(none yet)
