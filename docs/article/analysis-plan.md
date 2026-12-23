# Analysis plan (pre-specified)

**Fixed on 2026-12-07, before any Duke campaign result was seen.** The git commit that adds this file is
its timestamp. Any later change must be a new dated entry under *Amendments* that gives its reason, and
the manuscript must report it. Choosing the headline model, α or comparison after seeing outer-fold
results inflates them (`docs/acceptance.md` §5, `GENERALISATION_NOTE`).

Working title: **Deep Learning in Breast MRI to Determine the Need for Oncotype Testing**
(European Radiology, Original Article; `eur-radiol.md`).

## 1. Question and endpoint

* **Clinical question:** can pre-treatment breast MRI, analysed with deep learning and combined with
  routine clinicopathologic data, identify patients whose Oncotype DX recurrence score (RS) is low,
  so that the assay could be omitted?
* **Label:** binary RS, **≤ 18 low (0) vs > 18 high (1)** (`label_scheme=oncotype_binary_18`).
  This keeps comparability with prior Duke work. TAILORx ≤ 25 is *not* part of this plan: it needs a
  new label scheme and retraining (`figures-and-tables.md`, "Not generated"). If it is added later,
  it is a secondary analysis on the reference configuration only and goes under *Amendments*.
* **Unit of analysis:** the **patient** (`report_unit=patient`, set in `configs/campaign/base.conf`).
  Every patient contributes one pooled out-of-fold prediction.

## 2. Primary model (reference configuration)

**B1 at α = 0.5**: the campaign baseline (`configs/campaign/base.conf`, first row of
`B01_models.conf`):

* MRI branch: 3D DenseNet121, 4 DCE phases, 256×256×64, background outside the Duke annotation box
  erased during training.
* Tabular branch: XGBoost after LASSO on **clinical + kinetic + morphology + heterogeneity**
  features. The last three are radiomic features computed *from the MRI*, so this branch is
  "clinical + radiomics", not clinical-only.
* Late fusion p = 0.5·p_MRI + 0.5·p_tabular, fixed a priori. The α = 0…1 sweep is reported only
  in the supplement (Table S2, Fig. S1), to show where the signal comes from. It is never used to
  pick α.
* Protocol: 5 outer folds grouped by patient; checkpoint and threshold chosen on inner patients
  (`selection_split=shared`); decision threshold maximises balanced accuracy on threshold patients.

## 3. Primary hypothesis and comparison

**H1:** the fused B1 model (MRI deep learning + clinical + MRI radiomics) has a higher AUC than a
**clinical-only** model, **A1** (`A01_tabular_clinical.conf`, `feature_model=xgboost`: XGBoost on
clinical features, no feature selector).

* Test: two-sided paired DeLong test on the patients evaluated by both models, α = 0.05, not adjusted
  (one primary test). Effect size: ΔAUC with its 95% CI.
* A1 differs from B1's tabular branch in feature groups *and* in having no LASSO selector. It is the
  clinical-only model the campaign trains, and it is defined before any result. The comparison asks
  "does MRI add to clinicopathologic data?", not "does one setting matter?".
* A non-significant result is reported as such ("numerically higher", never "no difference" or
  "equivalent").

```bash
python -m mribreast paper \
  --validation_root runs/campaign_v2/validation --checkpoint_root <checkpoint_root> \
  --reference tr-<B1>/ev-a0.5 \
  --primary_comparison tr-<B1>/ev-a0.5:fusion tr-<A1 xgboost>/ev-a0.5:tabular \
  --label tr-<B1>/ev-a0.5="B1" tr-<A1 xgboost>/ev-a0.5="A1 clinical" \
  --out runs/campaign_v2/paper   # v1 (frozen, superseded): runs/archive/oncotype_v1
```

## 4. Secondary analyses (Benjamini–Hochberg within the family)

Within B1, paired DeLong on the same patients (Table 4, "secondary"):

1. Fused vs clinical + radiomics (tabular): does deep learning add beyond handcrafted MRI features?
2. MRI (image) vs clinical + radiomics (tabular).
3. Fused vs MRI (image).

Also reported for the primary model and A1, without hypothesis tests: sensitivity, specificity, PPV
and NPV at the pre-specified threshold (Table 2), calibration intercept, slope and Brier score
(Table 2, Fig. 4a), and decision curves (Fig. 4b).

**Rule-out (Table 3)**, the clinical reading of the title: the share of patients classified low risk,
with NPV and missed high-RS patients, at a target sensitivity whose threshold is tuned per fold on
threshold patients. Targets 90% and 95% are both reported. **Primary: 95% target sensitivity**
(fixed 2026-12-07, before results; §7). 90% is secondary. The headline rule-out sentence (share classified
low risk, NPV, missed high-RS patients) uses the per-fold 95% thresholds. If the achieved sensitivity falls below
95%, it is reported as achieved, not re-tuned.

## 5. Sensitivity and exploratory analyses

Every other campaign configuration (architectures, subtraction, box inputs, losses, 2D, MRI-CORE
masks, phase order, 3-class) is a **sensitivity analysis**. It is reported in Table S1 and Figs.
S2–S3 as ΔAUC vs the same model type of B1, with FDR over the whole table, and is labelled
exploratory. The best-ranked configuration is not promoted to the headline result. If it is
discussed, it is called the best of *k* configurations, with *k* stated, and its AUC is
called optimistic.

## 6. Statistics

As implemented in `python -m mribreast paper` (`figures-and-tables.md`, "Statistical choices"):

* Pooled out-of-fold predictions, with per-fold AUCs only in the ESM.
* AUC and Brier score with patient-level percentile bootstrap 95% CIs (2000 resamples, seed
  20261201).
* Wilson CIs and n/N for proportions.
* Calibration intercept and slope.
* Decision curves for threshold probabilities 0.05–0.80.
* *p* written as "*p* < 0.001", otherwise 2 decimals (3 below 0.01 or near 0.05).

## 7. Open items (decide before results, then record here)

| Item | Status |
|---|---|
| Primary rule-out target sensitivity (90% or 95%) | **decided 2026-12-07: 95% primary, 90% secondary** (before any result) |
| External or temporal validation cohort | no external Oncotype cohort (limitation #1). **External surrogate check added 2026-12-22** (amendment below), after v1 results |
| Table 1 variables and code translation | open (needs the Duke workbook legend) |

## Amendments

Format: date, what changed, why, and whether results had been seen.

* **2026-12-07 — how the analysis is run; the analysis itself is unchanged.** The campaign now runs `paper`
  in its summarize job. `configs/campaign/base.conf` names B1 at α = 0.5 and A1 (xgboost) by selectors
  (`experiment_id=B01_models,mri_model=densenet121,fusion_alpha=0.5`;
  `experiment_id=A01_tabular_clinical,feature_model=xgboost,fusion_alpha=0.5`) instead of train ids pasted in
  later. Same reference, α, comparison, test, bootstrap (2000, seed 20261201) and unit. Reason: remove a manual
  step where the wrong run could be pasted. No campaign result had been seen (no Duke run had started).
* **2026-12-07 — primary rule-out target fixed at 95% sensitivity** (§4, §7; was open). 90% stays as a
  secondary operating point. Reason: a rule-out test is judged first on how few high-RS patients it misses.
  No campaign result had been seen (no Duke run had started).
* **2026-12-22 — v2 campaign: annotation boxes read correctly; the reference and the primary comparison are
  unchanged.** The Duke annotation boxes were read 0-based and without the slice flip that ~10 % of the series need
  (`docs/imaging.md` §4, `box_convention`). From v2 they are read as the data owner documents (`box_convention=tcia`).
  B1 is still the configuration of §2 (background outside the Duke box erased during training); only the reading of
  the box was corrected, so B1 gets a new `train_id`, as does every run that uses boxes or MRI-CORE outputs (which
  are computed from the boxes). A1, α = 0.5, the comparison, the test, the bootstrap and the unit are unchanged. The
  manuscript reports v2. **v1 results had been seen** (frozen in `runs/archive/oncotype_v1`: B1 fused AUC 0.53,
  A1 0.58); the correction was triggered by a geometry check against expert masks, not by those results, and no
  pre-specified element was changed after seeing them. v1 is reported, if at all, only as the uncorrected run.
* **2026-12-22 — phase-2 seeds (sensitivity analysis).** `seed` draws the outer folds and the initialisation. B1 and
  A1 are also trained with seeds 1 and 2 (`B18_seeds_reference`, `A09_seeds_clinical`), and the primary comparison
  is repeated per seed; the primary result stays seed 42 (§2-3), the others are reported as its spread (supplement),
  never as a choice among seeds. B11 (λ = 0.2) and B2 (resnet10) also get seeds 1 and 2 because they ranked first and
  second in v1; they stay exploratory (§5). Chosen after v1 results had been seen.
* **2026-12-22 — external surrogate check (§7).** The B1 image branch (fold ensemble, Duke thresholds, nothing
  refitted) is applied to the external cohorts (I-SPY2, TCGA-BRCA, MAMA-MIA; `docs/protocol.md` §9) and its score
  is related to Oncotype surrogates (receptor status, grade, the TCGA research recurrence score). Reported in
  `tableS_external_check` as a surrogate check, never as Oncotype validation; the tabular branch and fusion (so the
  primary comparison) cannot be transferred. B11 is checked too, as exploratory. Box-input models and the MRI-CORE
  mask models cannot be transferred. Added after v1 results had been seen; no v2 or external result had been seen.
* **2026-12-22 — multi-target analyses are secondary and exploratory.** Other Duke targets (receptors, grade, subtype,
  nodes, pCR, Oncotype reframings, controls; `docs/research/multi-target-design.md`, `configs/targets/`) are trained
  with the same pipeline into separate roots (`runs/targets_v1`). They are secondary/exploratory: they change nothing
  in §1-7 (endpoint, reference, primary comparison, thresholds, statistics), are reported in a supplementary table
  (Table S6, one row per target and branch, AUC with DeLong CI, positive/negative controls flagged), are never ranked
  against each other or against the Oncotype models, and none of them can replace the primary hypothesis. No
  multi-target result had been seen (nothing had been run).
* **2026-12-24 — correction of the 2026-12-22 box entry: more series need the slice flip than stated there.** The "~10 %"
  (28 of 291) was measured against expert masks that turned out to be mirrored along the slices relative to the original
  scans. By the slice number in the DICOM headers, 32 of 40 Duke series are stored in descending order (one series each
  of 40 patients, drawn at random from the 258 whose earlier NIfTI and boxes we hold, not from all 922).
  The count for the full cohort is still open and will be reported. The slice order is now read from the DICOM
  `InstanceNumber`, because the file names TCIA serves no longer carry it (`docs/imaging.md` §4). The v1 box-based runs,
  including B1, were therefore affected much more often than that entry says. The box convention itself (`tcia`), B1, A1,
  α, the comparison, the test, the bootstrap and the unit are unchanged. Reason: a geometry check on images, DICOM headers
  and expert masks, without any model result. v1 results had been seen; no v2 result existed.
