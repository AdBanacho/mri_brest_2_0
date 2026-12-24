# Data sources, cohort and tabular branch

Scope: `mribreast.data` (Duke sources, cohort, labels, allowed-predictor policy,
density), `mribreast.tabular` (preprocessing, LASSO, XGBoost/MLP, `TabularBranch`)
and `mribreast.synthetic.duke` (synthetic workbooks). Legacy references are to
`C:\code\mri_brest` (`mriBreastDuke/...`).

## 1. Data model

| Level | Id | Source | Notes |
| --- | --- | --- | --- |
| patient | `patient_id` (`Breast_MRI_NNN`) | clinical workbook col A, metadata `Patient ID` | label, clinical predictors; **every split groups by patient** |
| study | `study_id` (StudyInstanceUID) | metadata `Study Instance UID` | one cohort row; patients may have several studies |
| series / phase | SeriesInstanceUID | metadata `Series Instance UID` | image file `<image_root>/<uid>.nii.gz`; `series_uids` = ordered phase tuple |
| slice | `slice_id` | loaded volume | not in metadata (optional `Number of Images` only) |

`mribreast.data.duke.SeriesRecord` / `StudyRecord` and `study_records(frame, metadata)`
expose this explicitly (row index in the metadata file, description, parsed phase
index, slice count).

## 2. Inputs

### Clinical workbook (`clinical_features_file`)
`Clinical_and_Other_Features.xlsx`, sheet `Data`, **3 header rows** (group, name,
coding), data from row 4, 922 patients. Read columns (legacy `read_from_xlmx.py:16-29`):

| Letter | Name | Use |
| --- | --- | --- |
| A | `patient_id` | key |
| T | `date_of_birth_days` | `age_at_diagnosis_years = -T / 365.25` |
| U | `menopause` | clinical (categorical) |
| V | `race_ethnicity` | sensitive, only with `include_sensitive=true` |
| AB | `oncotype_score` | **label / eligibility only, never a predictor** |
| AK | `tumor_laterality` (L/R) | clinical (categorical, string) |
| AW..BA | multicentric, contralateral, suspicious nodes, skin/nipple, pectoral/chest | clinical (categorical) |

Tokens `"", NA, N/A, NC, NP, X, NAN, NONE` → missing; every column except id and
laterality is coerced numeric (legacy-identical). Duplicate patient ids raise.
Verified on the real workbook: 922 patients, 261 numeric scores, binary 160/101,
3-class 160/79/22 (= legacy `test_clinical_predictors.py`).

### NBIA metadata digest (`metadata_file`) — ASSUMED columns
The file (`Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx`) is not in the
legacy repo. From legacy `read_from_xlmx.py:161-177` it is an xlsx with sheet
`Metadata`, header row 0, and at least `Patient ID`, `Study Instance UID`,
`Series Instance UID`. Optional columns used when present: `Series Description`
(phase parsing), `Phase Index` (explicit phase, wins over parsing), `Series Number`,
`Number of Images`, `Modality`, `Study Date`. CSV with the same header is accepted.
**Row order matters** for `duke_legacy_3d` (see 3.1).

### Imaging features (`imaging_features_file`)
`Imaging_Features.xlsx`, sheet `Imaging Features`, `Patient ID` + 529 numeric
columns (or a CSV export). Family classification is the legacy one
(`precomputed_imaging_features.py:87-100`): morphology exact names → heterogeneity
markers → kinetic markers; real file: kinetic 161, morphology 15, heterogeneity 353.
Columns are renamed `<family>_<source name>`. Id column = `imaging_patient_id_column`
(default `Patient ID`). Missing/duplicate ids and non-numeric columns raise. Left
many-to-one merge by patient; zero matches always raise; incomplete matches raise
unless `allow_missing_imaging_features=true` (then features are imputed fold-locally
and the audit column `imaging_features_matched` records it).

### Density (`density_file`, group `density`, default OFF) — `mribreast.data.density`
Real schema of `Breast_Radiologist_Density_Assessments.xlsx`: sheet `Assessments`,
**50 rows**, `Subject_ID` (= patient id, unique), `Radiologist A/B/C` with BI-RADS
letters `a` almost entirely fat, `b` scattered, `c` heterogeneous, `d` extreme;
a 5th empty column whose header is the legend. Raters disagree on 26/50. Coverage:
**18 of the 261 scored patients** (≈7 %). Predictors: `density_consensus`
(categorical; majority vote, else lower-median category) and `density_ordinal_mean`
(continuous; mean of a=1..d=4). Cohort patients without an assessment get NaN; the
cohort notes report coverage and warn below 50 %. Prediction-time eligibility:
allowed at `prediction_time=mri` (policy v1) because the reads were made on the
same pre-treatment MRI; it is a research reader study, not a routinely available
report field, and its availability is non-random (selection bias) — use only as an
explicit sensitivity analysis.

### MRI-CORE embeddings (`mricore_features_file`, group `mricore`, default OFF) — `mribreast.data.mricore`
Frozen encoder embeddings from the MRI-CORE foundation model
(`~/mri_foundation`, ViT-B, adapters off), produced by the separate GPU job
`python -m mribreast.prepare mricore-embed` (`run_mricore_embed.slurm`). Per
cohort study it takes one DCE phase (`--phase 1` = first post-contrast by
default, optional `--subtract_phase`; the cohort is built with `--profile general
--phase_count 4` like the shipped configs, so the index means the same acquisition
in every study), the axial slices inside the patient's
annotation box (thinned to `--max_slices`), clips each volume to its
[0.5, 99.5] percentiles, resizes slices to 1024², applies ImageNet
normalisation and average-pools the encoder map over the box (`roi`) and/or the
whole slice (`global`), then averages over slices. Features are the 768-d ViT
patch tokens after the backbone's final LayerNorm (`--layer blocks`): the
released `MRI_CORE_vitb.pth` is a DINOv2-style `backbone.*` checkpoint with no
trained SAM neck. The job loads it with its own key mapping because upstream
`build_sam.py` stores the resized `pos_embed` under the unmapped key, so with
`strict=False` the positional embedding is silently left at zero.
Output CSV: `patient_id, study_id, series_uid, phase, n_slices,
mricore_<pool>_<k>`; only `mricore_*` columns become (continuous) predictors.
`*_audit.csv` lists skipped studies (missing box/NIfTI); `*_provenance.json`
records the checkpoint sha256, MRI-CORE commit, arguments and a weight-loading
check (MRI-CORE loads with `strict=False`, so the job fails if encoder tensors
stay at random init). The CSV is written outside `image_root`, never next to the
NIfTI files. The encoder is label-free and applied per study, so the features
hold no fold information; studies without a row get NaN (fold-local imputation)
and the cohort notes warn when coverage < 100 %. With ~256 predictors use
`feature_selector=lasso`.

### Annotation boxes
Read by the imaging package; the synthetic writer produces the legacy 7-column
`Sheet1` layout (see 6).

## 3. Cohort (`DukeCohortSource(cfg).load(cfg) -> CohortTable`)

cfg keys used: `clinical_features_file, metadata_file, imaging_features_file,
density_file, allowed_predictors_file, profile, phase_count, phase_order,
label_scheme, positive_class, branches, feature_groups, imaging_patient_id_column,
allow_missing_imaging_features, include_sensitive, prediction_time`.

`frame`: `patient_id, study_id, label (int64), series_uids (tuple)`, tabular
columns, plus informational `series_descriptions` (tuple). `oncotype_score` is
dropped (kept only in `audit`). Use `cohort_to_csv_frame` / `cohort_from_csv_frame`
for the `|`-joined CSV form. Tabular groups are attached only when `tabular` is in
`branches`.

### 3.1 Profile `duke_legacy_3d` (requires `phase_order=metadata`)
Exact port of `get_oncotype_score_for_series_as_studyId_and_label_df`
(`read_from_xlmx.py:226-247`) + `get_oncotype_clinical_predictors_as_study_df`
(`:250-267`):
1. patients with a numeric score; label from the score;
2. inner join of metadata rows with those patients (file row order preserved);
3. keep studies with **≥ 2 unique** series UIDs;
4. `series_uids = first phase_count (5) rows of the study in metadata-file order`
   — duplicate rows are kept and studies with 2–4 series keep 2–4 entries (audit
   notes `duplicate_series_rows_selected`, `only_k_series`, `truncated_n_to_5`);
5. one row per study, sorted by study UID (`groupby` order); `patient_id` = first row.

**Ordering assumption:** the digest lists a study's series in acquisition order
(pre, post1, …). Legacy never checks this; the note is written into cohort notes.
Verified exact parity with legacy on synthetic data (`test_data_legacy_parity.py`).

**On the real Duke digest this assumption is false** (checked 2026-11-25): in 220 of the 261
scored studies the first five rows mix in the non-DCE `ax t1` series and are not in
pre→post order (e.g. `3rd pass, 1st pass, ax t1, pre, 2nd pass`), so image channels differ
between patients and only 37/261 studies get an eligible annotation box. Use this profile
only to reproduce legacy numbers; the shipped Duke configs use `general` (3.2).

### 3.2 Profile `general`
Phase index per series = `Phase Index` column, else parsed from `Series Description`
(`parse_phase_index`: `pre` → 0, `Nth pass` / `postN` / `phN` → N, else not a DCE
phase). Duke names the pre-contrast series like its post-contrast siblings minus the
phase token (`ax 3d dyn` next to `Ph1/ax 3d dyn`, `ax dyn` next to `ax dyn 1st pass`):
in a study with parsed posts but no phase 0, an unparsed series whose description equals a
post's description without its phase token becomes phase 0 (several candidates →
`ambiguous_phase_index`). On the real digest this gives 257/261 studies at
`phase_count=4` (pre + 3 posts; 111 at 5, most studies have three posts), all with one
geometry across phases and an eligible annotation box. Missing both columns → `CohortError` (cannot interpret pre/post). Metadata
verification: missing ids raise; a series UID in several studies raises; per study
(excluded with reason): `study_spans_patients`, `duplicate_series_uid`,
`phase_unparseable`, `ambiguous_phase_index`, `missing_pre_contrast`,
`missing_post_contrast`, `insufficient_phases` (fewer than `phase_count`),
`non_contiguous_or_unordered_phases`. `phase_order=explicit` sorts by phase index;
`phase_order=metadata` keeps row order but rejects studies whose order is not
0..phase_count-1. Non-phase series are ignored and noted.

### 3.3 Audit (`CohortTable.audit`, one row per study, plus scored patients without metadata)
`patient_id, study_id, oncotype_score, label, n_series_rows, n_unique_series,
n_selected, included, reason, notes[, imaging_features_matched]`; reasons for
excluded patients: `missing_oncotype_score`, `no_clinical_record`, `no_metadata_series`,
`fewer_than_2_unique_series` (legacy) and the general reasons above.

### 3.4 Labels
`contracts.label_definition`: binary `score <= 18 → 0, > 18 → 1`; 3-class `<=18 / (18,31] / >31`
— identical to legacy `_categorize_oncotype_score` (`read_from_xlmx.py:70-79`).
Legacy fusion always used the binary scheme (`configurable_imaging_features_fusion_workflow.py:409`);
3 classes were historical image-only.

## 4. Allowed-predictor policy (`mribreast.data.predictor_policy`)
Packaged `src/mribreast/data/allowed_predictors_v1.json` (`policy_id
duke_oncotype_allowed_predictors`, version `1.1`; 1.1 added the `mricore` group); `allowed_predictors_file`
overrides it (major version must be 1). Per `prediction_time` (`mri`), allowed
groups: clinical (8 legacy columns), clinical_sensitive (`race_ethnicity`, needs
`include_sensitive`), `kinetic_`/`morphology_`/`heterogeneity_` prefixes, density
(2 columns), `mricore_` prefix. Forbidden: exact names (`oncotype_score`, `label`, ids), tokens (ER,
PR, HER2, subtype, stage/staging, grade/Nottingham/histologic, metastatic,
surgery/therapy/chemo/endocrine/radiation, response, recurrence, death …) and
substrings (`oncotype`, `label`, …). `check()` rejects every column that is
forbidden or not explicitly allowed; `check_label_leakage()` additionally rejects
any predictor whose values equal the label or the score. Both run in
`DukeCohortSource.load` and in `TabularBranch.__init__`. The policy id, version,
source and sha256 are written into cohort notes and `tabular_branch.json`.
All 529 real imaging columns and the 8 clinical columns pass v1.

## 5. Tabular branch (`mribreast.tabular`)

`build_tabular_branch(cfg, *, continuous_columns, categorical_columns, num_classes) -> TabularBranch`
(`contracts.BranchTrainer`, `branch="tabular"`). `fit(FoldData)` uses **`data.fit`
only** (`data.selection` ignored, as legacy), requires every class present, and writes
into `data.output_dir`:

`preprocessor.joblib, selector.joblib (lasso), model.joblib, feature_names.txt,
selected_feature_names.txt, coefficients.csv (lasso: feature, group, selected,
coefficient_class_*), lasso_feature_selection.csv (+fold column),
lasso_feature_importance.png, model_feature_importance.csv/.png (XGBoost),
tabular_branch.json` (fold, seeds, columns, policy, class counts, sample-weight per
class, dims, model params, best C, effective inner folds, MLP epochs, library
versions, schema_version). `FittedTabular.predict_proba(frame)` returns `[n, C]`
aligned to classes 0..C-1 (legacy `aligned_predict_proba`); `load(directory, fold)`
rejects other folds / class counts / column lists.

| Step | Implementation | Legacy |
| --- | --- | --- |
| Preprocess | `TabularPreprocessor`: median+StandardScaler / most_frequent+OneHot(ignore), `keep_empty_features`, names `continuous__x`, `categorical__x_level` | `clinical_preprocessing.py` (bit-identical output) |
| Sample weights | `balanced_sample_weights`: `compute_sample_weight('balanced')`, binary × `positive_boost` on `positive_class` | `n_fold_cv_run.py:360-366` (label 1) |
| LASSO | `LassoFeatureSelector`: `LogisticRegressionCV(penalty=l1, solver=saga, Cs=lasso_cs, scoring roc_auc / roc_auc_ovr_weighted, refit)`, patient-grouped `StratifiedGroupKFold(shuffle, random_state=seed)`, folds capped at groups of rarest class, `min_features` fallback, threshold 1e-8 | `lasso_feature_selection.py` (identical coefficients) |
| XGBoost | `hist`, legacy defaults, binary:logistic / multi:softprob, `xgb_extra_json` last | `make_feature_model` |
| MLP | relu/adam, `hidden_layers`, alpha, lr, max_iter, `mlp_extra_json` last | idem |
| Seed | `duke_legacy_3d`: global `cfg.seed` for every fold; `general`: `FoldData.seed` | `args.seed` |

`selector_preprocessing`:
* `outer` (legacy): preprocess the fit set once, then LASSO CV on that matrix — inner
  validation rows influence medians/scales/levels.
* `fold_local`: each inner subfold fits `Pipeline([TabularPreprocessor, LogisticRegression(l1)])`
  on its own training rows only (same splits, C grid `logspace(-4,4,cs)`, unweighted
  ROC-AUC, first max of summed scores = LogisticRegressionCV rule). Final coefficients:
  `LogisticRegression(C=best)` on the outer-preprocessed fit set (LogisticRegressionCV
  warm-starts its refit from mean fold coefficients — small numerical difference).
  `cv_details_` records each subfold preprocessor (not persisted).

`feature_model=logreg` (task P5): `GroupedCVLogisticRegression`, L2, on the same preprocessing and balanced sample
weights. C from `logreg_cs` log-spaced values in 1e-4..1e2 by the weighted log loss of a patient-grouped stratified CV
(`logreg_cv_folds`) on the fit rows; ties take the smaller C; refit on all fit rows. `tabular_branch.json` records
`logreg_best_c`. Imputation and scaling are fitted once on all fit rows, not per inner fold.

`mlp_early_stopping`:
* `internal` (legacy): sklearn `early_stopping=True, validation_fraction=0.15,
  n_iter_no_change=20` — random **row** holdout, a patient's studies can straddle it.
* `grouped`: `GroupedEarlyStoppingMLP` holds out ≈15 % of **patients** (first fold of
  shuffled `StratifiedGroupKFold(round(1/0.15)=7)`), trains with `partial_fit` one epoch
  at a time (adam state kept), scores weighted accuracy on the holdout with sklearn's
  rule (improve > tol, stop after `n_iter_no_change`), restores the best epoch.
* `off`: no early stopping, `max_iter` epochs on all fit rows.
`mlp_extra_json.early_stopping=true` with `grouped`/`off` is rejected.

**Sample weights in MLP:** `MLPClassifier.fit(sample_weight=…)` exists from
scikit-learn 1.7 (installed 1.7.2 = legacy pin in `requirementsCuda.txt`); older
versions make the legacy call fail. `require_mlp_sample_weight()` raises an explicit
error when absent. Compatible range: `scikit-learn>=1.7,<1.8` (pyproject pins `<1.8`;
1.8 changes the L1 spelling — handled — but is unverified).

Stability: `lasso_stability(reports)` (legacy `n_fold_cv_run.py:676-707`: per
feature `feature_occurrence_count, selection_count, mean/max_lasso_importance,
mean_lasso_rank, selection_frequency = count / n_folds`, sorted by frequency,
mean importance desc, name asc); `save_lasso_stability(reports, dir, top_n)` writes
`lasso_feature_selection_by_fold.csv`, `lasso_feature_stability.csv/.png`;
`save_lasso_feature_importance_chart` = legacy chart (+ density colour).

## 6. Synthetic tables (`mribreast.synthetic.duke.write_duke_tables`)
`write_duke_tables(root, n_patients=60, seed=0, shape=(32,32,16), studies_per_patient_extra=0,
label_scheme_balance=(0.5,0.3,0.2))` → dict with paths keyed by config field
(`clinical_features_file`, `metadata_file` (`nbia_metadata.xlsx`), `imaging_features_file`,
`annotation_boxes_file`, `density_file`), `root`, `studies` (legacy-eligible:
`patient_id, study_id, label` (binary), `label_3class, oncotype_score, series_uids`),
`series`, `patients`, `boxes`. Contents: ~10 % unscored patients, two patients whose only
study has 1 series, 2 (+extra) patients with two studies, ~30 % studies with a 6th
non-DCE series after the five DCE phases, two studies with DCE rows out of order
(same 5 UIDs in both profiles), one study with blank descriptions (`general`
excludes it), exact scores 18/19/31, `NC`/`NP` tokens, real imaging column names with
synthetic values, density in the real schema, boxes zero-based inclusive inside
`shape` as (columns, rows, slices) = NIfTI axes (0,1,2). Predictors correlate weakly
with the score. UIDs are `2.25.<random>`; no real patient data.

## 7. Differences from legacy (summary)
| Item | Legacy | New | Test |
| --- | --- | --- | --- |
| Phase order | metadata row order only | `general` parses + verifies phases | `test_general_profile_*` |
| Metadata checks | none | `general`: spans/duplicates/phase reasons, audit | idem |
| Per-study audit | none (prints) | `CohortTable.audit` | `test_legacy_eligibility_*` |
| Predictor policy | hard-coded list + `_clinical-safe-v2` name suffix | versioned JSON + checks | `test_policy_*` |
| Density | not read | optional group | `test_density_*` |
| MRI-CORE embeddings | not available | optional group `mricore` | `tests/unit/test_mricore.py` |
| Selector preprocessing | outer | `outer` default, `fold_local` option | `test_fold_local_preprocessing_differs_from_outer` |
| MLP early stopping | random 15 % rows | `internal` default, `grouped`, `off` | `test_mlp_grouped_early_stopping_respects_groups` |
| Positive boost class | label 1 | `positive_class` (default 1) | `test_sample_weights_*` |
| Artifact names | `tabular_preprocessor.joblib`, `<model>_model.joblib`, `tabular_*names.txt` | architecture names (§5) | `test_tabular_branch_round_trip` |
| Metadata patient id | `astype(str)` | same in legacy profile; stripped in `general` | — |
| Image-only runs | tabular always loaded | tabular groups only when `tabular` in branches | `test_image_only_branch_skips_tabular` |

## Known limitation: data-based label-leak check

`predictor_policy.check_label_leakage` (`src/mribreast/data/predictor_policy.py`) rejects a feature
column only when its values are an exact copy (`np.allclose`) of the label or the Oncotype score.
Transformed leaks are **not** caught: `1 - label`, `score / 100`, or the label stored as text
("low"/"high"). The primary defence is the name-based, versioned allowed-predictor policy
(`allowed_predictors_v1.json`): only listed columns per group and prediction time may enter the
model. Adding a new feature source therefore requires an explicit policy entry and a human review
of its provenance. Demonstrated by `tests/review/test_review_splits_leakage.py::test_label_leakage_guard_only_catches_exact_copies`
(independent review, 2026-11-18).

## 8. External cohorts (`mribreast.data.external`, added 2026-12-22)

`ExternalCohortSource(cohort_file).load(cfg) -> CohortTable` reads only `<external_root>/<dataset>/cohort.csv`
(`docs/datasets/external-contract.md` §3; never a dataset's raw tables) and validates it: required columns
`patient_id, study_id, collection, series_uids, phase_count`, non-empty ids, unique `study_id`, valid and
non-repeated UIDs, `phase_count` = number of listed phases; codes `er, pr, her2, hr_pos, pcr, mask_available` ∈
{0, 1, empty}, `grade` ∈ {1, 2, 3, empty}, `subtype` ∈ {`luminal_a, luminal_b, her2_enriched, triple_negative`},
numeric `age, field_strength, rs_research`. `series_uids` entries are NIfTI names under `nifti/`: DICOM UIDs or
phase keys of split multi-phase series (`<uid>_ph<k>`, `<uid>.p<j>`, `mamamia-<case>-<k>`). They pass the same
file-name check as Duke UIDs (`imaging.geometry.validate_uid`: `[A-Za-z0-9._-]` only, no path separators, not
`.`/`..`), which was not loosened. `patient_id` is the grouping key across collections (I-SPY2 `ISPY2_<id>` equals
the MAMA-MIA id), so pooled cohorts and the Duke-overlap check group by it. All violations are listed in one `ExternalCohortError` (a configuration
error in the CLI).

Frame: `patient_id, study_id, label (= -1 placeholder), series_uids (first phase_count), phases_available`, the
audit columns `collection, timepoint, manufacturer, field_strength, age` and the harmonised targets `er, pr, her2,
hr_pos, subtype, grade, pcr, rs_research`, `mask_available`. `oncotype_score` is dropped if present. No column is a
predictor (`continuous_columns = categorical_columns = []`). The target columns flow through unchanged to
`external_predictions.csv`, so the later multi-target work (`docs/research/multi-target-design.md`, TargetSpec
registry) can read them from the same frame. Audit: one row per cohort row, `included` or `insufficient_phases`
(+ `truncated_<n>_to_<k>` notes); the external check adds its own exclusions (`docs/protocol.md` §9).

**Tabular branch and external data.** A Duke-trained tabular model is never applied to an external cohort: the
Duke clinical workbook variables and the 529 imaging features do not exist there, and a feature mapping (e.g. age
and receptors only) would be a different, untrained model. The external check therefore evaluates the image branch
only; `fusion_alpha` is irrelevant to it. Pooled multi-cohort tabular models need the target-aware predictor
policy (`allowed_predictors_v2`) of the multi-target design and are not part of this change.

Synthetic data: `mribreast.synthetic.external.write_external_cohort` writes a contract-shaped cohort (NIfTI, optional
masks) whose lesion enhancement follows a latent class that also drives `rs_research` and `hr_pos`, with options for
short studies, axis-swapped studies and Duke patient ids.

## 9. Targets (`mribreast.data.targets`, multi-target stage 1, added 2026-12-22)

`target` (train field, default `oncotype` = everything above, unchanged) selects what the cohort's label is.
The registry is `src/mribreast/data/targets.tsv` (one row per target: `status` active/planned, `family`, `kind`,
`role` primary/secondary/exploratory/control+/control-/sanity/confound, `classes`, `sources`, `rule`, `eligibility`,
policy `profile`, harmonised `external` column, design id, note); `targets.py` holds the source columns and one
encoder per rule. Planned rows (ordinal grade, mitotic/nuclear score, histology, Ki-67, node burden, continuous RS,
survival) say why they are not implemented and are rejected by `validate_combinations`. The pooled targets
(`pcr_pooled`, `pcr_pooled_strict`, `tn_hr`, `subtype4_hr`) are active since task P1 (§10).

* **Columns by header text, never by letter.** `SOURCE_COLUMNS` maps each source (ER, PR, HER2, Oncotype score,
  Nottingham grade, staging T/N, multifocal, date of birth, menopause, manufacturer, pathologic response to NAT) to a
  regex on the second header row of sheet `Data`; it must match exactly one column, else `TargetError` names the
  source, the pattern, the expected letter and every match. Codes are parsed from the third header row
  (`{0 = neg, 1 = pos, 2 = borderline}`); a value whose code has no readable coding is an error. The patterns are
  verified on the synthetic workbook only: run the G0 inventory on the real workbook before trusting any count.
* **Eligibility** is per target; every other workbook patient is audited (`cohort_audit.csv`: columns `target`,
  `target_value` instead of `oncotype_score`; reason `target_<key>:<why>`, e.g. `missing_er`, `grade_2_excluded`,
  `nx_unknown`, `receptor_unknown_or_her2_borderline`, `not_er_pos_her2_neg`, `excluded_code_pcr_response=4`).
  Selection of studies, phases and the final clinical join is the same code path as for Oncotype.
* **Predictor policy v2** (`allowed_predictors_v2.json`, `duke_multitarget_allowed_predictors` 2.0), used for every
  non-Oncotype target and for `prediction_time=post_biopsy`; Oncotype at `mri` keeps v1 (byte-identical behaviour).
  `mri` groups are those of v1 plus `radiomics_pooled` (prefix `radiomics_`, §10). `post_biopsy` adds group
  `pathology` (`pathology_er/pr/her2/grade`, and `pathology_hr` for pooled cohorts; exempt from the forbidden tokens
  only there). Profiles forbid extra columns: `node` (`suspicious_lymph_nodes`), `age_control`
  (age, menopause), `size_control` (`multicentric_multifocal`), `post_biopsy`/`default` nothing. On top, every
  predictor derived from the target's own sources is forbidden (`target_forbidden`), `oncotype_score`,
  `target_value`, `master_fold`, `label` and pCR/scanner tokens are forbidden by name. The loader leaves such
  columns out of the clinical/pathology groups (noted), then `check_cfg` and `check_label_leakage(score=target_value)`
  run in the loader and again in `TabularBranch`. Tests: `tests/unit/test_predictor_policy_v2.py` (every active
  target, every profile).
* **Feature group `pathology`** (needs `prediction_time=post_biopsy`, allowed only for the Oncotype family and
  `profile=post_biopsy` targets): biopsy receptors and grade as categorical predictors, minus the target's sources.
  A comparator ("what the biopsy already tells"), never an MRI result.
* **Config rules** (`schema.validate_combinations`): `label_scheme` must stay default for another target;
  `profile=duke_legacy_3d` is Oncotype-only; size targets (`size_control`) reject `box_mode`/`mask_mode=roi_crop`
  with an image branch (the crop removes absolute size); multiclass targets (`subtype4`) need `fixed_0.5`.
* **`split_scheme=master`**: `master_strata` (ER × grade 3 × has Oncotype, from the workbook) feeds
  `protocol.splits.make_master_table`; the cohort carries `master_fold` (docs/protocol.md §1.1).
* **Synthetic workbook**: `write_duke_tables` adds Manufacturer (C), Mol Subtype (AA), staging T/N/M (AC-AE) and the
  NAT response (BQ) and fills ER/PR/HER2/grade with planted signals from a separate generator, so every other value
  and table is unchanged (checked against the previous version for two seeds).

## 10. Pooled cohort (`mribreast.data.pooled`, task P1, added 2026-12-22)

`cohort_profile=pooled` (default `duke`) builds one cohort from several collections
(docs/research/pooled-design.md §2). `PooledCohortSource(cfg).load(cfg) -> CohortTable`; no file is read at import.

| Collection | Source (precedence order) | Rows |
|---|---|---|
| DUKE | `DukeCohortSource` (`clinical_features_file`, `metadata_file`, `image_root`) | profile `general`, labels from the workbook encoder |
| ISPY1, ISPY2, NACT | MAMA-MIA `cohort.csv` (`mama_mia_cohort_file`) | `DUKE` rows of that file are never used (`duke_from_duke_source`) |
| ISPY2 (incl. ACRIN-6698 cohort 1) | TCIA I-SPY2 `cohort.csv` (`ispy2_cohort_file`) | patients already loaded from MAMA-MIA are dropped (`duplicate_patient:kept_from_mama_mia`) |
| TCGA | `cohort.csv` (`tcga_cohort_file`) | `cohort_role=external_test` |

* **External files** are read only through `ExternalCohortSource` (contract `docs/datasets/external-contract.md` §3,
  phase rule: at least `phase_count` phases, the first `phase_count` used). Each file may only hold its source's
  collections (a TCGA file with ISPY rows is an error).
* **Canonical keys** (`canonical_patient_key`): `Breast_MRI_<nnn>` (also from `DUKE_<n>`), `ISPY2_<research id>`
  (from `ISPY2_`, `ISPY2-`, `ACRIN-6698-` or a bare number), `ISPY1_<id>`, `NACT_<id>`, the 12-character TCGA
  barcode. An id that matches no pattern raises; nothing is guessed. Collection aliases: `ACRIN-6698` → `ISPY2`,
  `TCGA-BRCA` → `TCGA`. Deduplication: precedence `duke > mama_mia > ispy2 > tcga_breast` by canonical key;
  `check_canonical_keys` (TC-P-01) then requires one collection per key and unique study ids.
* **Labels** come from the target registry: Duke rows from the target's workbook encoder, all other rows from its
  `external` rule over the harmonised columns. Rows without a label are audited (`target_<key>:no_label`).
  New rows (pooled design §2.2): `pcr_pooled` (ypT0/is ypN0: Duke response categories complete, DCIS only, LCIS only
  → 1, not complete → 0, unavailable → missing; no label without neoadjuvant chemotherapy; others `pcr`), `pcr_pooled_strict` (ypT0: Duke complete only → 1,
  DCIS/LCIS only → 0; others as reported), `tn_hr` and `subtype4_hr` (HR = ER+ or PR+ / ER− and PR−, × HER2;
  HER2 borderline → missing; externally `hr_pos`, falling back to `er`/`pr`, × `her2`; never the free-text
  subtype). Duke categories are read from the coding text of the response column, which must name complete / not
  complete / DCIS only / LCIS only (else `TargetError`). `duke_pcr_crosscheck` compares the workbook with MAMA-MIA's
  Duke `pcr` when a MAMA-MIA file carries DUKE rows (expected: strict agrees 100 %, 12 ypT0/is flips; note only).
* **Predictors** (tabular branch), besides the frozen image features below: only `clinical` → `age_at_diagnosis_years` and `pathology` →
  `pathology_hr`, `pathology_her2` (needs `prediction_time=post_biopsy`, so pCR targets only). Duke values from the
  workbook (`targets.pooled_duke_features`), external values from `age`, `hr_pos`/`er`/`pr`, `her2`. ER/PR are not
  built (ISPY2 has none, so their missingness would encode the collection); grade is Duke-only and forbidden.
* **Policy profile `pooled`** (`allowed_predictors_v2.json`; `predictor_policy.pooled_forbidden`, added by
  `target_forbidden` when `cohort_profile=pooled`): forbids `collection`, `collection_group`, `cohort_role`, the
  bookkeeping columns, `manufacturer`, `scanner(_ge)`, `field_strength`, `plane`, `vendor`, `site`, `timepoint` and
  `pathology_grade`; receptor predictors (`pathology_hr/her2/er/pr`) are allowed only for target family `nat` (pCR).
  v2 also gains `pathology_hr` in the `post_biopsy` pathology group and group `radiomics_pooled` (prefix
  `radiomics_`, task P5) at both prediction times; no v1 column starts with `radiomics_`, so Oncotype (v1) is unchanged.
* **TCGA** rows are kept in `PooledCohortSource.load` with `cohort_role=external_test`; `cli.build_cohort` removes
  them (`drop_external_test`, audit `external_test_held_out`) unless `split_scheme` is in
  `SPLITS_HONOURING_COHORT_ROLE` (`leave_collection_out`: the rows stay, the split ignores them; `final`: they are the
  only `outer_eval` rows, docs/protocol.md §1.3).
  `development_frame` gives the rows a split may use.
* **Collection filter** (task P4): `filter_collection_groups(table, cfg)` keeps the development rows of the groups in
  `collection_filter` (`DEVELOPMENT_GROUPS = DUKE, ISPY2, UCSF_SAGITTAL`; empty = all), audits the rest as
  `collection_filter`, leaves `external_test` rows to the split (docs/protocol.md §1.2).
* **Training groups** (task P5c): `loco_train_groups` does **not** filter the cohort. All development groups stay in
  `cohort.csv`; the split plan keeps the other groups out of the training roles (docs/protocol.md §1.5). Coverage notes
  of the cohort therefore describe all groups.
* **Duke boxes** (task P5c): with `duke_lesion_source=annotation_box` the patient ids of `annotation_boxes_file` are
  mapped to the canonical key (`canonical_patient_key`) before matching (docs/imaging.md §9e).
* **Multi-task labels** (task P5): `PooledCohortSource.labels_for(cfg, targets)` returns `study_id` + one label column
  per target (NaN = unlabelled), each loaded with its own registry rule.
* **Series and image roots** (task P5): with `phase_records_file` a study needs only two phases, `series_uids` become
  `(pre, early, late)` and `image_root` that of the record (`image_root` in the config is not needed); labelled studies
  without a record are audited as `no_phase_record`. A record whose patient differs from the cohort's is an error.
* **Frozen image features** (task P5): feature groups `mricore` (`pooled_mricore_file`, columns `mricore_*`) and
  `radiomics_pooled` (`pooled_radiomics_file`, columns `radiomics_*`), read by `load_pooled_mricore` /
  `load_pooled_radiomics`, merged by `study_id` (duplicates and foreign patients are errors; coverage per collection in
  the cohort notes; missing values are imputed fold-locally). In `feature_groups` they are tabular predictors (alone, or
  with `clinical`/`pathology`); in `image_feature_groups` they feed the image slot (`image_arch=feature_mlp/feature_lr`),
  so they can be late-fused with a tabular baseline. One group cannot be in both.
* **Baselines**: T0 = `branches=tabular, feature_model=logreg, feature_groups=clinical,pathology,
  prediction_time=post_biopsy` (age, HR, HER2; pCR targets); AGE = `feature_groups=clinical` (age only).
* **I-SPY2 treatment arm**: never a predictor. No cohort table carries it and no policy profile allows it. Only the side
  analysis `reporting/treatment_arm.py` reads it from the TCIA clinical table (`python -m mribreast.reporting.treatment_arm
  --clinical_file <xlsx> --out <json>`, or `paper --study pcr --ispy2_clinical_file <xlsx>`).
* **Extra heads**: `load_auxiliary(cfg)` builds the label table of `multitask_targets` (development rows only; one column
  `target__<key>` per target). Who may use which row: docs/protocol.md §1.4.
* Tests: `tests/unit/test_data_pooled.py`, `tests/review/test_review_pooled_leakage.py` (synthetic tables only).

