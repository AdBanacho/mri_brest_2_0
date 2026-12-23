# Protocol: splits, selection, thresholds, evaluation, reporting

Code: `src/mribreast/protocol/` (`splits`, `thresholds`, `fusion`, `train`, `validate`, `manifests`, `external`;
pooled study: `auxiliary`, `ensemble`, `recalibration`) and `src/mribreast/reporting/` (`tables`, `plots`, `report`,
`summarize`; metric definitions in `metrics.py`; pooled papers in `pooled*.py`).
The protocol depends only on `contracts.BranchTrainer` / `FittedPredictor`; branches are injected by `cli.py`.
Test doubles for every area: `tests/fakes.py` (`FakeTrainer`, `make_fake_cohort`, `make_cfg`, `make_trainers`,
`import_legacy`).

## 1. Split plan (`split_manifest.csv`)

* Outer: `StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)` over the cohort rows **in
  cohort order**, grouped by `patient_id` (all studies, phases, slices and variants of one person stay together).
* Inner (fold *k*): legacy `make_inner_calibration_split` on the outer-train rows (cohort order) with
  `random_state=seed+k`, `requested_folds=threshold_calibration_folds`; the first inner fold is held out.
  `effective_inner_folds = min(requested, smallest number of patients per class)` is recorded per row.
* `selection_split`:
  * `shared` (legacy fusion): roles `fit`, `calibration`, `outer_eval`.
  * `separate`: the calibration patients are split once more (grouped, stratified, 2 folds,
    `random_state=seed+k+1000`) into `selection` and `threshold`.
  * `outer` (historical image-only; legacy profile, `branches=image` only): `fit` = whole outer-train, no inner
    split (`requested/effective_inner_folds=0`, `inner_seed=-1`).
* Columns: `fold, patient_id, study_id, label, role, requested_inner_folds, effective_inner_folds, outer_seed,
  inner_seed`, rows ordered by fold, role, then cohort order. `split_hash = "sha256:" + sha256(canonical CSV)`
  and equals `artifacts.file_fingerprint(split_manifest.csv)`.
* Validators (`validate_split_plan`): each (fold, study) once; patients disjoint across roles inside a fold; each
  study in `outer_eval` exactly once; every class present in `fit` and in every inner held-out role; one label per
  patient; plan covers exactly the cohort studies with the same patient ids.
* **Frozen**: once `split_manifest.csv` exists in the train directory it is reused and verified (ids, roles vs
  `selection_split`, fold count, class presence with the *current* labels), never regenerated. Labels that differ
  from the stored ones are counted in `train_manifest.json::split_label_changes`.

### 1.1 Master split (`split_scheme=master`, opt-in, 2026-12-22)

For comparing targets on the same patients. The cohort source adds `master_fold` from one table of **every
workbook patient** (`splits.make_master_table`): patients sorted by id, stratum = ER (pos/neg/unknown) × grade 3
(yes/no/unknown) × has an Oncotype score, strata smaller than `num_folds` pooled as `rare`,
`StratifiedKFold(num_folds, shuffle=True, random_state=seed)` assigns folds 1..K. It depends on the patients,
`num_folds` and `seed` only, never on a target, so a patient is in the same outer fold for every target; its hash
(`master_table_hash`) is in the cohort notes. `make_split_plan` then takes the outer folds from `master_fold`
(a fold without any study of the cohort is an error); the inner split, roles and validators are unchanged. Outer
folds are not stratified by the target label: for rare targets check `check_plan_classes` errors (a fold without
one class fails loudly). `master_fold` is never a predictor (forbidden by name in policy v2). The default
`per_run` ignores the column and is byte-identical to before.

### 1.2 Leave-collection-out (`split_scheme=leave_collection_out`, pooled cohorts, task P4, 2026-12-23)

Primary evaluation of the pooled studies (docs/research/pooled-design.md §5.1). Only with `cohort_profile=pooled`.

* **Outer**: one fold per development `collection_group`, folds numbered in sorted group order (full pooled cohort:
  1 = `DUKE`, 2 = `ISPY2`, 3 = `UCSF_SAGITTAL` (ISPY1 + NACT)). The held-out group is `outer_eval` only; the other
  groups form the training part. `num_folds` is not used (the fold count is the number of groups; at least 2, else
  `SplitError` / `ConfigError`). `train_manifest.json::num_folds` is the fold count of the plan.
* **Inner** (inside the training groups): `splits.make_inner_stratified_split`, patient-grouped and stratified by
  `collection` × label: the unique patients (first-appearance order; one label and one collection each) are split by
  `StratifiedKFold(effective_inner_folds, shuffle=True, random_state=seed+k)` over `<collection>|<label>` (strata with
  fewer patients than folds pooled per label as `rare|<label>`), the first fold is `calibration`, mapped back to all
  studies of each patient. `effective_inner_folds = min(threshold_calibration_folds, smallest #patients per class)`.
  This is exact per stratum, unlike sklearn's greedy `StratifiedGroupKFold`, which balances single-class groups badly.
* **`selection_split`**: `shared` and `separate` as in §1 (`separate` splits the calibration patients again with the
  same stratified function, 2 folds, `seed+k+1000`). `outer` is **rejected** (schema and `make_split_plan`): it would
  select checkpoints and tune thresholds on the held-out collection.
* **External test**: `cohort_role=external_test` rows (TCGA) stay in the cohort (`leave_collection_out` is in
  `pooled.SPLITS_HONOURING_COHORT_ROLE`, so `cli.build_cohort` keeps them for the final model, §1.3) but are
  never in the plan: the plan covers exactly the development rows (`validate_split_plan` checks this for every scheme
  when the frame has `cohort_role`).
* **Plan columns**: §1 columns plus `collection, collection_group, held_out_group` (`splits.LOCO_COLUMNS`), so the
  collection assignment is part of `split_hash`; plans of `per_run`/`master` keep exactly the old columns and hashes.
  Extra validators (`_validate_loco`): one held-out group per fold, distinct and sorted; held-out rows only in
  `outer_eval`, never in fit/calibration/selection/threshold; one collection group per patient; plan collection
  columns equal the cohort's (a changed assignment is a `SplitError`; train/validate also raise `ArtifactMismatch`
  because the cohort fingerprint changes); held-out groups equal the cohort's groups.
* **Outputs**: `fold_manifest.json::held_out_group`, `train_manifest.json::held_out_groups`,
  `evaluation_manifest.json::held_out_groups` and a `held_out_group` column in `validation_metrics.csv` (only for LOCO
  plans; other outputs unchanged). The pooled-across-folds metrics of `validate` mix collections with different
  prevalence and are not the headline (`paper --study` reports each held-out collection separately:
  docs/article/figures-and-tables.md, "Pooled papers").
* **Collection filter** (`collection_filter`, csv of `DUKE|ISPY2|UCSF_SAGITTAL`, empty = all; pooled only): applied in
  `cli.build_cohort` before splitting (`pooled.filter_collection_groups`, audit reason `collection_filter`). With
  `per_run` it gives internal patient-grouped CV within those groups (gates G-init/G-HR: `DUKE,UCSF_SAGITTAL`;
  secondary internal CV within `ISPY2` or `DUKE`); with `leave_collection_out` it restricts the folds to those groups
  (>= 2). It enters `train_id` only when set, sorted (order-free).
* **Final model** (paper B, TCGA): `split_scheme=final`, §1.3.

### 1.3 Final model (`split_scheme=final`, pooled receptor targets, task P5, 2026-12-23)

One fold. Every `cohort_role=development` patient of every collection is in `fit` / `calibration` (or `selection` and
`threshold`), with the inner split of §1.2 (collection × label); `outer_eval` is exactly the `external_test` rows
(TCGA). Rules:

* schema: `cohort_profile=pooled`, `tcga_cohort_file` given, target family other than `nat` (TCGA has no pCR), empty
  `collection_filter`, `selection_split` `shared` or `separate`; `num_folds` is not used;
* the plan carries the §1.2 columns plus `cohort_role` (`splits.FINAL_COLUMNS`), so `split_hash` covers the role of
  every row. `_validate_final` (run on creation, on every load in train and validate) requires external rows in
  `outer_eval` and nowhere else, development rows nowhere in `outer_eval`, and role, collection and group equal to the
  cohort's; editing a plan file therefore cannot move TCGA into training;
* **applied once**: `validate` refuses a second evaluation setting (another `eval_id`) for a trained final model
  (`ArtifactMismatch`); repeating the same setting returns the finished directory. It cannot see evaluations of other
  `train_id`s or deleted directories: fixing one configuration before the TCGA run stays a rule of the analysis plan.

### 1.4 Labels of the extra heads (`multitask_targets`, task P5)

`protocol/auxiliary.py::auxiliary_fit_rows` is the only path by which labels of the extra heads reach a trainer. Per
fold it returns the auxiliary labels of the **fit** studies, plus rows of patients who have no label for the main target
at all (`aux_only`; e.g. Duke surgery-first patients for the receptor heads of a pCR model). Those patients are in no role;
they are used only if they are development patients outside the fold's held-out collection group (and inside
`collection_filter`). Never included: calibration, selection, threshold and outer_eval patients, the held-out
collection, TCGA. The result is checked again by an independent function, and `models.multitask.training_rows` rejects
rows of selection patients a third time. Checkpoint selection sees the main label only. The table's fingerprint is in
`train_manifest.json::auxiliary_labels` (a change blocks a resume), row counts are in every `fold_manifest.json`.
Tests: `tests/review/test_review_pooled_models.py`.

### 1.5 Training on some collections only (`loco_train_groups`, task P5c, 2026-12-23)

For "does pooling help" (R1-single, any model): `split_scheme=leave_collection_out` with
`loco_train_groups=DUKE` (csv of `DUKE|ISPY2|UCSF_SAGITTAL`, default empty = §1.2 unchanged).

* **Folds**: one per group that still has a training group other than itself. With one training group G the folds are the
  other groups and G gets no fold; with two groups every group keeps a fold. A held-out group is evaluated on exactly
  the patients of the pooled run, so paired comparison is possible. **Pair by `held_out_group` and `patient_id`, not by
  `fold`**: folds are numbered 1..K over the groups that have one.
* **Inner roles** (fit, calibration, selection, threshold) come from the training groups only; the other development
  groups are absent from the fold. The same function and seeds as §1.2 (`seed+k`) make the inner split, so two folds
  with the same training group are two separate fits with different inner splits.
* **Extra heads** (§1.4): `aux_only` patients must also belong to the training groups; checked twice.
* **Plan**: extra column `loco_train_groups` (`+`-joined), part of `split_hash`. `validate_split_plan` requires that a
  fold holds exactly the held-out group and the training groups. A plan with another restriction than the configuration
  is an `ArtifactMismatch`. Naming every group is rejected (that is the pooled run).
* **Outputs**: `loco_train_groups` in `train_manifest.json`, `evaluation_manifest.json` and `validation_metrics.csv`.
* A single-collection model also has fewer training patients than the pooled one: the comparison shows the effect of
  adding the other collections, not of heterogeneity at equal sample size.

Tests: `tests/unit/test_loco_transfer.py`, `tests/review/test_review_p5c_leakage.py`.

### 1.8 Evaluating another head of a training (`eval_head`, task P7b, 2026-12-23)

`validate --eval_head <target>` evaluates an extra head (`multitask_targets`) of a finished multi-task training instead of the
main target. Nothing is trained again except the tabular partner. The default `main` leaves every `eval_id` unchanged; any
other value enters `eval_id`, so each head has its own evaluation directory. Code: `protocol/heads.py`,
`protocol/validate.py`; the inputs are built in `cli.build_head`.

Some patients have the head's label and no main label. They are in no role of the split plan, and most of them trained the
shared network as `aux_only` rows (§1.4). Per fold:

| Role | Rows used for the head |
|---|---|
| `outer_eval`, leave-collection-out | every patient of the held-out collection group with the head's label, with or without a main label. The group trained nothing in this fold |
| `outer_eval`, `final` | every TCGA patient with the head's label |
| `outer_eval`, internal CV | patients in the fold's `outer_eval` role only. Patients without a main label trained **every** fold's network, so they are never evaluated; `excluded_studies.csv` lists them |
| threshold, recalibration, α | the plan's threshold patients that have the head's label |
| fit of the tabular partner (T0/AGE) | the rows whose label entered the head's loss, with the head's label as target |

`check_head_fold` checks the final rows again: no evaluated or threshold patient trained any head of the fold's network, and
none has an inner role. The labels are compared with the fingerprint in `train_manifest.json`. A fold whose held-out
collection has no label for the head is left out (ER and PR in I-SPY2). The external test set is evaluated once **per head**.

**Checkpoints were selected on the main target.** `evaluation_manifest.json::evaluated_head` records
`was_checkpoint_selection_target: false`; `validation_config.json` has `target` = head and `trained_target` = main target; the
report and the paper tables say it. A four-class head uses argmax and no recalibration.

Rules: the head must be in `multitask_targets`; not with `selection_split=outer`, `positive_class != 1` or an external
cohort; a receptor head cannot have a partner that reads receptors (`prediction_time=post_biopsy`).

Which run supplies which head: `configs/pooled/README.md`. Tests: `test_pooled_heads.py`, `test_review_pooled_heads.py`.

### 1.9 Equal validation AUC (`checkpoint_tie_break`, task P7b, 2026-12-23)

The checkpoint of an epoch is chosen by the inner validation AUC. On few patients several epochs often have the same AUC.
`earliest` (default, as in the legacy pipeline) keeps the first of them, which can be the untrained epoch 0. `val_loss` keeps
the one with the lower validation loss (class-weighted log loss of the study probabilities on the same patients). Early
stopping counts as before. The rule applies to multi-task networks only, enters `train_id` only when it is not `earliest`,
and is on in `configs/pooled/base.conf`. No held-out patient is involved.

## 2. What data each decision uses

| mode | fit (weights, preprocessing, selector, tabular model) | checkpoint selection / early stopping (`FoldData.selection`) | threshold tuning | evaluation |
| --- | --- | --- | --- | --- |
| shared | fit | calibration | calibration | outer_eval |
| separate | fit | selection | threshold | outer_eval |
| outer | fit (= outer-train) | **outer_eval** | **outer_eval** | outer_eval |

With `split_scheme=leave_collection_out` only `shared` and `separate` exist, and outer_eval = the held-out collection.

`evaluation_manifest.json` records these roles plus `selection_uses_outer_eval` / `threshold_uses_outer_eval`.
Labels used for metrics always come from the current cohort; the split file only fixes the assignment.

Comparing many configurations (grid rows, `fusion_alpha`) on the same outer folds and reporting the best one is a
selection step on the evaluation data: both `validation_report.md` files state that a generalisation claim for the
selected configuration needs an independent test set or an extra level of nesting.

## 3. Thresholds and decisions

* `balanced_accuracy` (legacy `select_balanced_accuracy_threshold`, ported verbatim): candidates
  `np.unique({0, 0.5, 1} ∪ scores)` ascending; key `(balanced_accuracy, sensitivity, -|t-0.5|)`; Python `max`
  keeps the **first (lowest)** candidate on a full tie. A full tie between two distinct candidates is in fact
  impossible (equal sensitivity forces all rows between them to be negatives, which changes specificity), so the
  effective rules are BA → sensitivity → float64 `|t-0.5|` (note `|0.7-0.5| < |0.3-0.5|` in float64, which favours
  the upper candidate). Locked by `test_protocol_thresholds.py::test_reference_against_legacy_on_tie_heavy_inputs`
  (400 tie-heavy random cases vs the legacy function) and `::test_documented_tie_breaks`.
* Decision: `p[:, positive_class] >= threshold` → `positive_class`, else the other class
  (`thresholds.decide`, `metrics.binary_decisions`).
* `fixed_0.5`: threshold 0.5; the calibration table still reports calibration metrics at 0.5.
* Three classes: no threshold, `argmax` for predictions, metrics and confusion matrices; macro sensitivity /
  specificity / OvR ROC-AUC (`reporting.metrics`). `decision_thresholds.json` stores `null`.
* Thresholds are independent per branch; the fusion threshold is tuned on fused calibration probabilities.
* Pooled metrics and the pooled confusion matrix concatenate per-fold decisions, each made with that fold's
  threshold; pooled ROC-AUC uses concatenated probabilities.

## 4. Fusion

`p_fusion = alpha * p_image + (1 - alpha) * p_tabular`, then the legacy row renormalisation. Branch outputs are
aligned by `study_id` (`fusion.align_to_reference`), rejecting missing / duplicate / unexpected studies, class
columns other than `prob_0..prob_{C-1}` and rows that are not distributions. `alpha` is evaluation identity only
(`eval_id`), so every alpha reuses the same training run.

**Alpha chosen inside (`fusion_alpha_selection=inner`, task P5).** Per fold, `fusion.choose_alpha` takes the value of
`fusion_alpha_grid` (default 0.25, 0.5, 0.75) with the highest AUC (macro one-vs-rest for several classes) of the fused
probabilities on the **threshold rows** in the report unit; ties take the smallest weight. The fused threshold is then
tuned with that alpha and the outer fold is predicted with it. The held-out fold never enters the choice. Recorded in
`evaluation_manifest.json::fusion_alpha_selection` (AUC of every candidate per fold; `fusion_alpha` is `null`) and in
the column `fusion_alpha_selected` of `validation_metrics.csv`. It is one inner holdout, not a full inner CV. With
`selection_split=shared` the same rows also chose the image checkpoint, which favours the image weight; `separate`
avoids that. The default `fixed` is unchanged.

### 4.1 Probability recalibration (`recalibration=platt`, task P5c, 2026-12-23)

Class-balanced losses shift the predicted probabilities, so raw probabilities are not risks. `recalibration=platt`
(validate; default `none`; binary targets) fits `logit(p) = intercept + slope · logit(p_raw)` per fold, separately for
image, tabular and fusion (`protocol/recalibration.py`). Order inside a fold; every fitted step uses only the
**threshold rows** (calibration for `shared`, threshold for `separate`) in the report unit:

1. raw branch probabilities (mean of the seed ensemble, then the patient mean with `report_unit=patient`);
2. alpha (fixed, or `inner` on the **raw** probabilities), fusion of the **raw** probabilities;
3. recalibration of image, tabular and the fused probability, each with its own two parameters;
4. thresholds tuned on the recalibrated probabilities;
5. the outer fold is transformed with these parameters and decided with these thresholds.

So alpha, ranking and per-fold AUC are the same with and without recalibration, and thresholds are on the scale of the
reported probabilities. The reported fused probability is **not** the alpha mix of the reported branch probabilities;
it is the recalibrated mix of the raw ones. Pooled-over-folds AUC can change (each fold has its own monotone map).

* **Fit**: maximum likelihood with Platt's smoothed targets (finite when the classes are separated); logits clipped at
  1e-6 for the fit only. The map is non-decreasing and keeps ties.
* **Slope not positive** (≤ 0.001) or constant scores: the slope is fixed at 1 and only the intercept is fitted
  (`method=intercept_only`, `reason`, `fitted_slope`). A wrong-way model keeps its AUC below 0.5; it is never flipped.
* **One class** among the threshold rows: error, no silent fallback.
* **Rejected**: targets with more than two classes (`subtype4_hr`), `selection_split=outer` (no inner rows),
  `external_cohort_file` (§9 applies raw probabilities, and it skips recalibrated evaluations when it looks for
  thresholds).
* **Outputs**: `prob_*` are the recalibrated probabilities. Extra columns `probability_raw` and
  `probability_recalibrated` (positive class; the latter equals `prob_<positive class>`) in both prediction files,
  `recalibration_parameters.csv`, `evaluation_manifest.json::recalibration` (`"platt"`) and `::recalibration_details`,
  a section in `validation_report.md`. With `none` nothing is added and `eval_id` is unchanged.
* **Limits**: with `shared` the same rows chose the checkpoint, set the threshold and fit the two parameters; the outer
  fold stays untouched, but `separate` is cleaner. The parameters carry the prevalence of the training collections, so
  calibration in a held-out collection is an open question that the outer fold measures. A final model (§1.3) is
  evaluated once: decide on `recalibration` before that evaluation, a second setting is refused.

Tests: `tests/unit/test_recalibration.py`, `tests/review/test_review_p5c_leakage.py`.

## 5. Training loop and resume (`protocol.train.run_training`)

1. `train_id = schema.train_id(cfg, input_fingerprints)`; directory `<checkpoint_root>/<train_id>/`.
2. New directory: split plan (or frozen one), `cohort.csv` (no `oncotype_score`, `series_uids` `|`-joined),
   `cohort_audit.csv`, extra audits (`<name>.csv`), `train_manifest.json` (schema versions, ids, train identity,
   code + environment versions, resolved config, label definition, input fingerprints, cohort fingerprint
   (= sha256 of `cohort.csv`), split hash, branches, classes, folds, counts).
   Existing directory: manifest verified → `ArtifactMismatch` on a different train_id, label definition, input
   fingerprints, cohort fingerprint or split hash.
3. Per fold: skip when `fold_k/COMPLETE` exists and `fold_manifest.json` matches train_id + split_hash; otherwise
   build in a staging directory: per branch `FoldData(fit, selection, seed, output_dir=staging/<branch>)`,
   `trainer.fit`, then `predictor.save(output_dir)` (**must be idempotent**; artifacts must reference each other
   with relative paths because the directory is renamed). `fold_manifest.json` stores role counts, inner-fold
   metadata and sha256 of every branch artifact. Published with `atomic_dir` + `COMPLETE`.
4. After all folds: optional `trainer.after_all_folds(train_dir)` hooks; if the tabular branch left
   `fold_k/tabular/lasso_feature_selection.csv` files and no hook wrote `lasso_feature_stability.csv`, the legacy
   aggregation (`n_fold_cv_run.py` 676-708) is applied. Top-level `COMPLETE`.

**Seed ensemble (`ensemble_seeds`, task P5; `protocol/ensemble.py`).** The image branch is trained N times per fold with
seeds `seed + 10007·k`; the prediction is the mean probability of the members, formed before alpha selection, threshold
tuning and metrics, so all of those are fitted on the ensemble and no seed is ever chosen. Default: 5 for the pooled
networks, 1 otherwise. Resume is per seed: each finished member is published (atomic, `COMPLETE`) under
`<train_id>/_partial/`, survives an interruption of the fold, and is copied into the fold artifact when the fold is
complete.

Class-balanced losses shift predicted probabilities; `recalibration=platt` corrects them on inner rows (§4.1).

`validation_config.json::num_folds` holds the number of folds actually evaluated for leave_collection_out and final
runs, so `summarize` judges their completeness correctly.

## 6. Validation outputs (`<validation_root>/<train_id>/<eval_id>/`, atomic, `COMPLETE`)

| file | content |
| --- | --- |
| `evaluation_manifest.json` | ids, eval identity, code/env versions, split hash, cohort fingerprint, label definition, roles, flags, primary branch, decision rule, report unit, pooled metrics |
| `validation_config.json` | resolved config + `train_id, eval_id, run_id, primary_branch_resolved, num_classes, threshold_strategy_effective` |
| `validation_metrics.csv` | one row per fold: legacy head `fold, checkpoint_path, inner_fit_rows, inner_calibration_rows, effective_inner_calibration_folds, outer_validation_rows`, then `<branch>_{accuracy, balanced_accuracy, sensitivity, decision_threshold, specificity, auc_roc}` for image, tabular, fusion (legacy order; no `decision_threshold` for 3 classes), then `requested_inner_folds, selection_rows, threshold_rows, evaluation_units, report_unit, selection_split, run_id` |
| `validation_summary.csv` | `metric, mean, std (ddof=0), pooled` |
| `decision_thresholds.json` | `{threshold_strategy, positive_class, threshold_split, report_unit, folds: {"k": {branch: t}}}` |
| `threshold_calibration_metrics.csv` | `fold, branch, threshold, balanced_accuracy, sensitivity, specificity, strategy, calibration_rows, threshold_split, report_unit` |
| `predictions_calibration.csv`, `predictions_validation.csv` | `contracts.predictions_frame` + `decision`, long format over branches; with `recalibration=platt` also `probability_raw, probability_recalibrated` |
| `predictions_members.csv` | only with an image seed ensemble and a binary target: raw positive-class probability of every member (`seed`) on the outer rows, branches `image` and `fusion` (weight of the ensemble). For the spread over training seeds; nothing is selected on it |
| `recalibration_parameters.csv` | only with `recalibration=platt`: `fold, branch, method, intercept, slope, reason, fitted_slope, n, n_positive, fit_roles, report_unit` |
| `branch_comparison.csv` | per branch `<metric>_{mean,std,pooled}`, `is_primary` |
| `confusion_matrices.json` | per branch pooled + per fold (rows true, columns predicted) |
| `roc_<branch>.png`, `confusion_<branch>.png`, `validation_report.md` | pooled charts; report with data-usage statement |

`report_unit=patient`: study probabilities are averaged per patient before thresholds, decisions and metrics;
prediction rows are then per patient with `study_id` = `|`-joined study ids. `checkpoint_path` is the image
predictor's `checkpoint_path` attribute when present, else the first branch directory.
An evaluation that is already complete is returned unchanged (identity checked).

## 7. Summary (`reporting.summarize.summarize`)

Scans `<validation_root>/*/*/validation_metrics.csv` (hidden staging dirs skipped). Per run: mean and population
std of every numeric column except `fold`; `is_complete` = folds `1..num_folds` (from `validation_config.json`,
fallback `expected_folds`) **and** a `COMPLETE` flag. Ranking: the legacy `sort_values` call (descending,
`na_position="last"`, ties in discovery order) on `primary_{auc_roc, balanced_accuracy, sensitivity,
specificity}_mean` — copies of the primary branch columns, equal to the legacy `fusion_*` keys for fusion runs
(`test_reporting_summarize.py::test_ranking_matches_legacy_implementation`). Incomplete runs are listed and
warned about, ranked only with `include_incomplete`. Outputs: `all_validation_metrics.csv`,
`configuration_summary.csv`, `ranked_configurations.csv` (legacy column prefix), `best_configuration.json`,
`validation_report.md`, `fusion_metric_comparison.png`, `branch_auc_comparison.png`.

**Per target (2026-12-22).** The target of a run is `validation_config.json::target` (missing = `oncotype`). The
files above hold the Oncotype runs only (layout unchanged). Every other target is summarised on its own in
`targets/<target>/{all_validation_metrics,configuration_summary,ranked_configurations}.csv` (ranked within that
target), plus `targets/target_summary.csv`, `targets/target_report.md` and `targets/tableS6_multi_target.{csv,md}`
(`reporting.targets`: pooled out-of-fold AUC of the positive class with DeLong 95% CI per branch, fold mean, control
flags: ER lower CI <= 0.55 "positive control not reached", HER2 image AUC > 0.60 "negative control predicted",
scanner lower CI > 0.5 "acquisition readable"). Targets are never ranked together. `paper` loads Oncotype runs only
(others are listed as warnings), writes `tables/tableS6_multi_target` when target runs exist and keeps their
external checks out of Table S4.

## 8. Compatibility profile vs general protocol

| # | Legacy / compatibility behaviour | New / general protocol | Test |
| --- | --- | --- | --- |
| 1 | Outer SGKF(seed) + inner split seed+fold, effective folds recorded | identical (bit-for-bit) | `test_protocol_splits.py::test_plan_reproduces_legacy_fold_loop`, `::test_inner_split_matches_legacy_bit_for_bit`, `::test_effective_inner_folds_recorded_when_requested_exceeds_groups` |
| 2 | One study per patient (Duke) | several studies/slices per patient grouped by `patient_id` | `::test_plan_is_deterministic_and_patient_disjoint_with_multi_study_patients` |
| 3 | Validation re-derived the split and compared it with `inner_calibration_split.csv` | split frozen in `split_manifest.csv`, hash in every manifest, reused on resume | `test_protocol_train_validate.py::test_existing_split_manifest_is_frozen_and_reused`, `::test_rejects_modified_split_or_fold_artifacts` |
| 4 | Calibration set both selects the checkpoint and tunes thresholds (`shared`) | optional `separate` selection/threshold patients | `::test_selection_split_modes_feed_branches_and_flags[separate]` |
| 5 | Historical image-only: outer fold selects checkpoint, ungrouped `StratifiedKFold`, argmax | `outer` mode keeps the optimistic selection but groups by patient and flags it | `::test_selection_split_modes_feed_branches_and_flags[outer]` |
| 6 | Legacy 3-class metrics: no specificity | argmax + macro specificity from `reporting.metrics` | `::test_three_class_flow_uses_argmax` |
| 7 | Study-level metrics only | `report_unit=patient` (mean probability per patient) | `::test_patient_report_unit_aggregates_studies` |
| 8 | Outer-eval labels never touched training/thresholds (claimed) | proven on artifacts with a frozen split | `::test_frozen_split_outer_eval_labels_only_change_evaluation` |
| 9 | No resume / no identity checks | resume per fold, `ArtifactMismatch` on foreign artifacts | `::test_resume_after_interrupted_fold`, `::test_rejects_artifacts_from_another_configuration` |
| 10 | Per-fold sub-directories `fold_k/{decision_thresholds.json,...}`, tabular columns named `xgboost_*`/`mlp_*` | flat files with a `fold` column, `tabular_*` (legacy exporter restores model-named copies; summarize canonicalises `xgboost_*` → `tabular_*`) | `test_reporting_summarize.py::test_ranking_order_and_completeness` |
| 11 | Summary: any `validation_metrics.csv` below the root; complete = all folds | two-level layout, also requires `COMPLETE`; ranking on primary branch | `test_reporting_summarize.py::test_ranking_order_and_completeness`, `::test_include_incomplete` |
| 12 | Pooled confusion from per-fold thresholds; decision `p >= t` | identical | `test_protocol_train_validate.py::test_pooled_confusion_uses_per_fold_thresholds`, `test_protocol_thresholds.py::test_decision_is_greater_or_equal` |
| 13 | Fusion with renormalisation; alpha=0/1 equals one branch | identical | `test_protocol_fusion.py::test_alpha_extremes_equal_single_branch`, `test_protocol_train_validate.py::test_alpha_extremes_match_single_branch` |

Preprocessing inside selector CV (`selector_preprocessing`) and grouped MLP early stopping (`mlp_early_stopping`)
are tabular-branch options and are documented/tested by that branch.

## 9. External check (`validate` with `external_cohort_file`; `protocol.external.run_external_evaluation`)

Added 2026-12-22. Applies a **complete Duke training** to an external cohort written to the external contract
(`docs/datasets/external-contract.md`: `<external_root>/<dataset>/cohort.csv`, `nifti/`, `masks_manifest.csv`).
Nothing is refitted, selected or tuned on the external cohort.

* **Same arguments as the Duke `validate`, plus `--external_cohort_file`.** The Duke `train_id` is recomputed and
  the training verified exactly as in §6 (manifest, cohort fingerprint, split hash, every fold's files), so the
  Duke inputs must be present. In the controller: a validate config whose `VALIDATE[external_cohort_file]` (absolute
  path; a `VALIDATE_GRID` over several cohorts works) is set; run it after the Duke validation, into the same
  `validation_root`, with `CLEAN_BEFORE_VALIDATE=false` (cleaning would delete the Duke evaluation it needs).
* **Image branch only.** The tabular branch and fusion are never applied: the Duke clinical/imaging features do not
  exist in external cohorts, and mapping them (e.g. age, receptor status) would be a different model. A tabular-only
  training is rejected (`ConfigError`); for image+tabular trainings `branches_not_transferred` records
  `tabular, fusion`. `box_mode` models are rejected (they need a Duke box at inference). Mask models
  (`mask_provider=local_files`) use the cohort's `masks_manifest.csv`; it must exist, and its masks must have the
  `source` the model was trained with (`mask_kind`; MAMA-MIA expert masks are `manual`).
* **Thresholds from Duke.** Binary decisions use the image-branch thresholds of a complete Duke evaluation of the
  same training with the same `threshold_strategy` and `report_unit` (any `fusion_alpha`); without one the check
  stops and asks for the Duke validation first. Fold ensemble = mean of the fold probabilities, threshold = mean of
  the fold thresholds. 3-class trainings use argmax.
* **Exclusions (audited in `external_cohort_audit.csv`, counted in the manifest):** `insufficient_phases` (fewer than
  `phase_count` phases; the first `phase_count` are used otherwise), `overlaps_duke_training:<patient_id|study_id|
  series_uid>` (e.g. Duke cases inside MAMA-MIA), the header geometry audit (`missing_series_file`,
  `orientation_mismatch` under `external_orientation_policy=exclude`, `phase_grid_mismatch` with a subtraction mode;
  `docs/imaging.md` §9), and `no_prediction_in_some_fold` (mask policy `drop`; one denominator for all models).
* **Surrogate analyses (`reporting.external`), never called Oncotype validation.** Score = probability of the
  positive class. Binary `er, pr, her2, hr_pos, pcr`: AUC for code 1 (DeLong CI, z-test vs 0.5; AUC < 0.5 = higher
  score for code 0). `rs_research` (TCGA research score, not the clinical test): Spearman rho (Fisher-z CI) and AUC
  for `rs_research > external_rs_cutoff` (`median` of the evaluated units or a number). `grade`: Spearman and AUC
  grade 3 vs 1-2. `age`: Spearman. `subtype`, `collection`, `manufacturer`: score per level + Kruskal-Wallis. Plus
  the score distribution and the share predicted positive at the Duke threshold (Wilson CI). Per fold and ensemble.

Outputs (`<validation_root>/<train_id>/ext-<dataset>-<hash8>/`, atomic, `COMPLETE`): `evaluation_manifest.json`
(`evaluation_kind: external`, ids, external fingerprints, thresholds and their source, exclusions by reason,
surrogate note), `validation_config.json`, `external_predictions.csv` (`model` = `fold_k`/`ensemble`, `fold`,
`patient_id, study_id, branch, prob_*, score, threshold, decision` + the harmonised surrogate and site columns),
`external_metrics.csv` (`model, surrogate, analysis, definition, n, n_positive, estimate, ci_low, ci_high, p_value,
cutoff, note`), `external_cohort_audit.csv`, `external_geometry_audit.csv`, `external_report.md`. There is no
`validation_metrics.csv`, so external checks never enter §7's ranking; `summarize` writes them to
`external_evaluations.csv` and a separate report section, and `paper` adds `tables/tableS_external_check.{csv,md}`
(fold-ensemble rows of the main runs' trainings). Tests: `tests/unit/test_external_eval.py`,
`tests/unit/test_external_config.py`, `tests/e2e/test_external_check.py`.

**External validation of a target (2026-12-22, multi-target stage 1).** For a training on a non-Oncotype target
whose registry row names a harmonised external column (`data/targets.tsv` column `external`: `er_pos` <-> `er`,
`pr_pos` <-> `pr`, `hr_pos`, `her2_pos` <-> `her2`, `triple_negative`/`luminal_a` <-> `subtype`, `subtype4` <->
`subtype` (4 levels), `grade3` <-> `grade == 3`, `grade3_vs_1`, `pcr_duke` <-> `pcr`, `age_ge50` <-> `age >= 50`,
`scanner_ge` <-> `manufacturer`), the check also writes proper external validation rows before the surrogates
(`reporting.external.target_validation`; `analysis` starts with `target_`): AUC of the model's positive-class
probability (DeLong 95% CI, z-test vs 0.5), Brier score, calibration-in-the-large and slope, sensitivity and
specificity at the Duke threshold (Wilson CI); multiclass: one-vs-rest AUC per class and their macro mean. Units with
an unknown external value are left out of these rows only. The manifest records `target` and `target_validation`;
the report puts the target section first and uses a target-neutral surrogate note (the Oncotype note is unchanged).
Targets without an external column (`node_pos`, `t_stage_2plus`, `multifocal`, `postmeno`, `rs25_erpos`, `rs_age`)
get the surrogates only. Test: `tests/unit/test_external_target.py`.
