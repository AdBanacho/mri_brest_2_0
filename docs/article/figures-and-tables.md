# Manuscript tables and figures: what the code generates

`python -m mribreast paper` turns finished evaluations into the tables, figures and numbers the
manuscript needs. It retrains nothing. Every number comes from the pooled out-of-fold predictions
that `validate` writes (`predictions_validation.csv`, `predictions_calibration.csv`), so each patient
is evaluated exactly once. Code: `src/mribreast/reporting/{stats,paper,paper_figures}.py`. Tests:
`tests/unit/test_reporting_paper.py`.

## Running it

**On Helios (campaign v2):** nothing to run by hand. `bash pipeline.sh submit` runs the campaign
(`configs/campaign/submit.sh`), whose summarize job also runs `paper`, because `configs/campaign/base.conf` sets
`SUMMARIZE[paper_reference]` and `SUMMARIZE[paper_primary_comparison]` to the pre-specified B1 and A1
(`analysis-plan.md`). After the external checks (`pipeline.sh` stage `extcheck`) a final summarize rewrites the
paper with Table S4 / Fig. S4. Output: **`runs/campaign_v2/summary/paper/`** (validation in
`runs/campaign_v2/validation/`). To regenerate it (e.g. after the phase-2 seeds), resubmit only
`bash run_experiment.sh --summarize --config configs/campaign/B01_models.conf`. The login node has no suitable
Python, so a by-hand `python -m mribreast paper` belongs in a compute job.

**v1 results (frozen, read only).** The first campaign is archived in `runs/archive/oncotype_v1/`
(`summary/paper/` = its tables and figures, `validation/` = its predictions; `docs/acceptance.md` §4e). Its
box-based runs read the Duke annotation boxes with the old convention (0-based, no slice flip). That is wrong in every
series stored in descending slice order: 32 of 40 series sampled from the 258 patients whose earlier NIfTI we hold, not the ~10% stated before 2026-12-24; the
full-cohort count is still open (`docs/imaging.md` §4). That includes the **reference B1** (background erasing uses the box) and
B06 roi_crop, B08, B14–B17. **No v1 number goes into the manuscript**; Table 5's "This study" row and the
abstract draft must be filled from v2. `paper` warns about such runs ("box_convention=legacy") and footnotes
them in Table S1. Never write below `runs/archive/`.

**Selecting runs.** `--reference`, `--runs`, `--label` and `--primary_comparison` take a run id
(`tr-x/ev-a0.5`), a unique prefix, or a selector `key=value,key=value` matched against the evaluation's
`validation_config.json`, e.g. `experiment_id=B01_models,mri_model=densenet121,fusion_alpha=0.5`. List values
are written with `+` (`feature_groups=clinical+kinetic`). A selector must match exactly one evaluation, so name
`fusion_alpha` whenever a training was scored at several α. A selector's label goes after the last `=`
(`--label "experiment_id=A01_tabular_clinical,feature_model=xgboost=A1 clinical"`). The campaign sets
`experiment_id` to the run file name; when every evaluation has one, default labels are that name plus the keys
that vary within it (`B01_models; mri_model=resnet10`).

**By hand:**

```bash
# after train + validate (e.g. the screening campaign, configs/campaign/README.md)
python -m mribreast paper \
  --validation_root runs/campaign_v2/validation \
  --checkpoint_root <checkpoint_root> \            # for Table 1 + Figure 1 (cohort.csv, cohort_audit.csv)
  --reference tr-<B1 train_id>/ev-a0.5 \           # the PRE-SPECIFIED configuration (run id or unique prefix)
  --primary_comparison tr-<B1>/ev-a0.5:fusion tr-<A1>/ev-a0.5:tabular \  # pre-specified H1 (analysis-plan.md)
  --runs tr-<...>/ev-a0.5 tr-<...>/ev-a1 \         # optional: more main configurations (default: the reference)
  --label tr-<...>/ev-a0.5="3D DenseNet, box crop" \
  --out runs/campaign_v2/paper                     # tables/, figures/, paper_report.md, numbers.json
```

Options: `--n_boot` (default 2000, minimum 100), `--seed`, `--targets 0.90 0.95` (rule-out
sensitivities), `--formats pdf png tiff eps svg`, `--cohort_dir` (instead of `--checkpoint_root`),
`--include_incomplete`. On the synthetic 3D acceptance runs it takes about 10 s.

`--primary_comparison A B` takes two `RUN[:BRANCH]` specs (branch `image|tabular|fusion`, default the
run's primary branch). The two models may come from different trainings. The comparison heads Table 4
as "primary (pre-specified)" and is tested alone, without FDR. Model B joins Tables 2–3, and it is
drawn in the reference's Figures 3–4 (amber, dotted, diamond) when it comes from another run.

**Model names follow the feature groups.** The tabular branch is called "Clinical (tabular)" only when
it uses clinical features alone. With kinetic, morphology or heterogeneity features (radiomics computed
from the MRI) it is "Clinical + radiomics (tabular)", and with MRI-CORE embeddings it says so. B1's
tabular branch is therefore *not* a clinical baseline; the clinical-only model is A1.

**Choose the reference before you look at the results.** The reference anchors Table S1 and the
forest plots. Picking it as "the best of the grid" makes its outer-fold AUC optimistic (see
`GENERALISATION_NOTE` and `docs/acceptance.md` §5). Record it in the analysis plan, e.g. B1 at α = 0.5.

## Map to the manuscript (Eur Radiol: ≤ 5 tables, ≤ 6 figures)

Main text uses 5 of 5 tables and 4 of 6 figures; two figure slots stay free (candidates: Fig. S4 external check
if a reviewer asks for it in the main text, and representative cases / Grad-CAM, not generated). Status as of
2026-12-22: **code ready** = generated and tested on synthetic data; every Duke number still has to come from v2.

| Manuscript slot | Main / ESM | File | Content | Status after the box fix |
|---|---|---|---|---|
| **Figure 1** (mandatory flowchart) | main | `figures/fig1_flowchart.{pdf,png}`, `tables/flowchart_counts.csv` | Source → exclusions by reason → cohort → analysed. Patients and studies, plus the **RS class of excluded patients** where the score was known | code ready; **needs v2** (the tcia box reading adds exclusion reasons such as `missing_slice_order`, so counts may differ from v1's 257) |
| Figure 2 | main | `docs/article/figures/fig2_pipeline.{pdf,png}` (by hand: `python docs/article/figures/make_fig2.py`) | **a** flow (updated 2026-12-24): Duke and external cohorts → preparation on the HPC cluster (DICOM → NIfTI with slice order, boxes read with the data owner's convention, external series reoriented, cache) → tabular and MRI branches inside the patient-grouped nested CV → fusion → decision; external check of the frozen MRI models below. **b** example case (4 DCE phases + post 1 − pre, lesion box, out-of-fold predictions) | panel a regenerated; its "32 of 40 sampled" is a sample, to be replaced by the full-cohort count before submission; panel b is a **synthetic phantom** until run on Helios with a Duke case and the v2 predictions (`--phases --workbook_box --image_root --series_uid --patient --predictions`; `--workbook_box` applies the tcia reading, so the drawn box is the one the model saw). Optional `--n_patients` from Figure 1 |
| **Figure 3** | main | `figures/fig3_roc_<run>.*` | ROC for the clinical, MRI and fused models, with pointwise 95% bootstrap bands and a marker at the pre-specified operating point | code ready; **needs v2** (v1 reference used the old box reading) |
| **Figure 4** | main | `figures/fig4_calibration_dca_<run>.*` | **a** calibration (quantile bins + Wilson CIs, logistic recalibration curve, prediction histogram), **b** decision curve against treat all / treat none | code ready; **needs v2** |
| **Table 1** | main | `tables/table1_patient_characteristics.*` | One row per patient, by RS group: median (IQR) + Mann–Whitney, or n (%) + χ²/Fisher. Duke workbook codes are kept as codes: **translate them before submission** | code ready; needs v2 cohort (no image dependence, but exclusions may change) and the code translation |
| **Table 2** | main | `tables/table2_discrimination.*` | Per model: AUC (bootstrap CI), sensitivity/specificity/PPV/NPV as % (n/N; Wilson CI) at the per-fold pre-specified threshold, Brier (CI), calibration intercept and slope | code ready; **needs v2** |
| **Table 3** | main | `tables/table3_rule_out.*` | "Who could skip the assay" (Nguyen 2026 framing): specificity, NPV, % classified low risk and missed high-risk patients at 90/95% target sensitivity (95% primary). Thresholds come per fold from threshold patients; the pooled out-of-fold variant sits next to them and is labelled optimistic | code ready; **needs v2** |
| **Table 4** | main | `tables/table4_model_comparisons.*` | The pre-specified primary comparison (unadjusted, possibly across configurations, e.g. B1 fused vs A1 clinical-only: "does MRI add to clinicopathology?"), then the secondary within-configuration comparisons with BH-FDR *q*: fused vs tabular, MRI vs tabular, fused vs MRI | code ready; **needs v2** (A1 is box-free, B1 is not) |
| Table 5 | main | `docs/article/tables/table5_prior_studies.{md,csv}` (by hand) | Comparison with prior MRI–Oncotype studies (`related-work.md`); † rows come from abstracts/search summaries and must be checked against the full text | updated 2026-12-22: "This study" row emptied (v1 numbers superseded) and a note on TCGA's research RS added; **fill from v2** |
| ESM Table S1 | ESM | `tables/tableS1_configurations.*` | Every distinct model (sensitivity analyses: lesion modes, 2D/3D, architectures, feature groups, seeds), ΔAUC vs the reference with FDR over the whole table. Fused rows carry their α; CSV column `box_convention` | code ready; needs v2. Runs with the old box reading are footnoted |
| ESM Table S2 / Fig. S1 | ESM | `tables/tableS2_fusion_weight.*`, `figures/figS1_fusion_weight.*` | AUC across α = 0…1: where the signal comes from (the analogue of Janse 2025's ensemble weights) | code ready; needs v2 |
| ESM Fig. S2 / S3 | ESM | `figures/figS2_forest_image.*`, `figS3_forest_tabular.*` | Forest plots of all MRI and all clinical configurations, with the reference as a diamond | code ready; needs v2 |
| ESM Table S3 | ESM | `tables/tableS3_folds.*` | Rows per role and fold, events, per-fold AUC and thresholds (CLAIM: data partitions) | code ready; needs v2 |
| ESM Table S4 | ESM | `tables/tableS_external_check.*` (file name kept) | External check of the Duke-trained MRI models (fold ensemble, image branch): AUC for HR, HER2, pCR, grade 3 and TCGA research RS > median; Spearman rho with the research RS, grade and age; Kruskal–Wallis by subtype/site/scanner. Column **Role**: pre-specified reference (B1), main analysis, or exploratory (e.g. B11, chosen after the v1 results) | code ready (synthetic); **needs v2 + external cohorts on Helios**. Surrogate analysis only, never "Oncotype validation" (`docs/protocol.md` §9) |
| ESM Fig. S4 | ESM | `figures/figS4_external_check.*` | Forest plot of the Table S4 AUCs per cohort and variable (n, positives), chance line at 0.5 | new 2026-12-22, code ready (synthetic); needs v2 + external cohorts |
| ESM Table S5 | ESM | `docs/article/tables/tableS5_datasets.{md,csv}` (by hand) | Datasets: Duke, TCGA-BRCA, I-SPY2, MAMA-MIA: patients available → selected, vendors, field strength, DCE protocol, labels, clinical RS, use, licence | new 2026-12-22 from `docs/datasets/*.md`; external evaluated n and field strengths to fill after conversion on Helios |
| Source data | – | `source_data/fig3_roc_<run>.csv`, `fig4a_calibration_bins_<run>.csv`, `fig4a_recalibration_<run>.csv`, `fig4b_decision_curve_<run>.csv`, `cohort.csv`, `cohort_audit.csv` | The numbers behind Figures 3–4 (ROC with bootstrap band and operating points; calibration bins with Wilson CIs; recalibration curve; net benefit incl. treat all / none), for redrawing or the journal's source-data request. The cohort files are copies of the reference training's, so `--cohort_dir <out>/source_data` rebuilds Table 1 and Figure 1 after scratch is purged. Figure 1, S1, S2–S3 and S4 data are in `flowchart_counts`, Table S2, Table S1 and Table S4 | code ready |
| Text | – | `paper_report.md`, `numbers.json` | Draft statistics paragraph (with software versions taken from the manifest), draft result sentences in journal style, draft captions, warnings (incl. old box reading, `selection_split=outer`) | code ready |

**Planned, not implemented (no slot reserved yet).** The multi-target extension
(`docs/research/multi-target-design.md`: receptor status, pCR, nodes as model targets) would add, at most, one ESM
table of per-target AUCs and one ESM forest plot. Nothing is generated for it until it is implemented and
pre-specified in `analysis-plan.md`.

Tables are CSV (raw numbers + formatted columns) and Markdown (formatted columns only, no colour,
footnotes included) so they can be pasted into Word. Figures are vector PDF plus a 600 dpi PNG,
sized for Springer columns (84 / 174 mm), with 7–9 pt sans-serif text and bold lowercase panel letters.
Branches keep one colour, line style and marker throughout, so the figures survive greyscale print.
No caption is drawn into a figure: the caption goes in the manuscript.

## Statistical choices (and why)

| Choice | Reason |
|---|---|
| Pooled out-of-fold predictions; per-fold AUCs only in the ESM | Every patient counted once; per-fold AUCs with ~20 events are noisy |
| Patient-level **cluster** bootstrap, one index set per seed shared by all statistics | Studies of one patient are not independent; shared draws keep intervals paired |
| DeLong for paired AUC comparisons, Benjamini–Hochberg within each table | Writing guide + Nguyen 2026 (FDR across many lesion-mode comparisons) |
| Sensitivity/specificity/PPV/NPV with Wilson CIs and counts | STARD asks for counts; Wilson behaves at small n and at 0 or 100% |
| Decisions use the threshold tuned **per fold on threshold patients** | Never tuned on `outer_eval` (writing guide §1) |
| Calibration intercept and slope + Brier + calibration plot | TRIPOD+AI; calibration is rarely reported in this literature |
| Decision curve analysis (net benefit, thresholds 0.05–0.80) | Clinical utility (writing guide §2, Figure 4) |
| Models deduplicated by prediction content | α evaluations share image/tabular predictions; identical image models from trainings that differ only in tabular settings would otherwise enter the FDR family twice |
| *p* written as `< 0.001`, 3 decimals below 0.01 or near 0.05, else 2 | Journal rule (`eur-radiol.md`) |
| Non-significant comparisons are flagged "write *numerically* higher" | Style rule from Park 2026 / Tong 2024 (`writing-guide.md` §4) |

Limits that the paper should state:

* DeLong assumes independent units. The campaign uses `report_unit=patient` (`configs/campaign/base.conf`,
  `analysis-plan.md`); the bootstrap handles both units.
* A cross-configuration comparison uses only the patients both evaluations contain (`n_common` in
  Table 4); the two trainings may exclude different studies.
* Per-fold rule-out thresholds come from small threshold sets, so the achieved sensitivity can fall
  below the target. That is the honest estimate, and it should be reported as such.
* The 3-class runs (D02) are skipped with a warning: the manuscript analyses are binary.
* `selection_split=outer` runs are flagged in the warnings, because their metrics are optimistic.

## Pooled papers: `paper --study pcr|receptor`

Everything above describes the Oncotype manuscript, whose output does not change (pinned by
`tests/unit/test_paper_oncotype_pin.py`). With `--study` the command writes the two papers of the pooled study
(`docs/research/pooled-design.md` §6b, `analysis-plan-pooled.md`). Tested on synthetic data only.

```bash
# --journal eur-radiol formats the same results for European Radiology
python -m mribreast paper --study pcr --journal radiology-ai \
  --validation_root runs/pooled/validation --checkpoint_root <SCRATCH>/pooled_v1/checkpoints --out runs/pooled/paper_a \
  --segmentation_dir <SCRATCH>/pooled/segmentation/evaluation --render_images
python -m mribreast paper --study receptor --journal eur-radiol --validation_root runs/pooled/validation \
  --checkpoint_root <SCRATCH>/pooled_v1/checkpoints --out runs/pooled/paper_b \
  --segmentation_dir <SCRATCH>/pooled/segmentation/evaluation --render_images \
  --oncotype_root runs/campaign_v2/validation
```

On Helios this needs a compute node: `docs/pooled-runbook.md`, step 10. Other options: `--model ID=RUN`,
`--acquisition_file`, `--datasets_dir`, `--n_boot` (2000), `--seed`, `--formats`, `--tif_dpi` (drafts).
`--render_images` loads images and checkpoints (Fig. 6, R2 site probe); everything else needs only the evaluation and
training directories and the input tables named in the run configurations.

**Outputs.** `tables/*.{csv,md}`, `figures/`, `source_data/*.csv`, `slots.csv` (state, number, placement, sources of every
slot), `numbers.json`, `checklist_evidence.csv`, `paper_report.md` (draft abstract with the journal's headings, legends,
statistics text, limits, warnings) and `private/case_key_DO_NOT_PUBLISH.csv` (case code → patient id; never commit or submit).

**Slot states.** `done`; `incomplete` (some pre-specified rows read "pending", the title says INCOMPLETE); `pending` (nothing
written, reason given); `manual`. No number is estimated for an absent run.

| Slot | Paper A (pCR) | Paper B (receptors) |
|---|---|---|
| Fig 1 | Flowchart per collection | the same plus TCGA |
| Fig 2 | Design schematic (no data) | the same |
| Fig 3 | ROC: T0, R2, F on each held-out collection | TN, and HR+/HER2+ controls, plus TCGA |
| Fig 4 | Forest: AUC and ΔAUC, random effects | Forest: five targets |
| Fig 5 | Calibration of F; decision curve on I-SPY2 | Calibration for TN; subtype confusion matrix on I-SPY2 |
| Fig 6 | Candidate cases by the fixed rule, Grad-CAM (`models/saliency.py`) | the same |
| Table 1 | Characteristics per collection | plus TCGA |
| Table 2 | Performance per collection and model | per target; subtype table |
| Table 3 | Primary and secondary comparisons | the same; Saha 2018 next to our Duke CV (descriptive) |
| Table 4 | HR×HER2 strata | TCGA and Duke grade 3 |
| Table 5 | manual; goes to the supplement for Radiology: AI | manual |
| S1–S8 | models, pooling, partitions, segmentation, site probe and vendor groups, sensitivity, I-SPY2 treatment arm (paper A: S6_treatment_arm, S6_arms) and seeds (S6_seeds: repeated outer procedure; S6_members: ensemble members, from `predictions_members.csv`), data sets, model details | the same |
| S9 | – | Oncotype negative result, campaign v2 only; v1 is refused |

**How runs are found.** Only complete evaluations with `cohort_profile=pooled` and `report_unit=patient` count. The model id
follows from the configuration (`reporting/pooled_runs.py`); `experiment_id` must contain the image model id as one
`_`-separated token (`P01_R2__pcr`), which is what tells `R2` (the initialisation chosen by gate G-init) from `R2-pre` or
`R2-scratch`. An id that contradicts the configuration is refused. Two different prediction sets for one slot make it
pending ("ambiguous"). If an image+tabular run with `fusion_alpha_selection=inner` exists, R2, T0 and F are all taken from
it, so they share their patients.

**Heads of one training.** An evaluation with `eval_head` fills the slot of that target. The table notes name the target its
checkpoints were selected on, and `numbers.json::evaluated_heads` lists them. A dedicated run and a head of another run for
one slot are always "ambiguous" when their predictions differ, whatever their recalibration or fusion.

**Treatment arm (S6, paper A).** Needs `--ispy2_clinical_file` (TCIA clinical table). `T0+arm` against `T0`, both refitted by
patient-grouped five-fold cross-validation on the I-SPY2 patients of the main model; paired DeLong, no q value. Arms with
fewer than 30 patients in a fold's fit rows are pooled; a missing arm is its own level. The arm is assigned after the MRI and
depends on the subtype, so this is no pre-treatment model.

**Statistics.** AUC: DeLong intervals on each held-out collection, never on merged collections. Paired DeLong on common
patients, with the number lost. One Benjamini-Hochberg family per paper over all secondary tests; q is provisional while one
is pending. Random effects: DerSimonian-Laird, AUC on the logit scale, prediction interval with `t(k − 2)`; at k = 3 this is
very wide by construction. Internal Duke CV (grade 3, Saha comparison) pools out-of-fold predictions and says so. With
`recalibration=platt`, Brier score, calibration and decision curves use the recalibrated probability and AUC the raw one.

**Journal rules** (`reporting/journals.py`): number of tables, figures and parts, figure formats, supplement order and page
budget for Radiology: AI (items that do not fit are marked for the repository; page counts are estimates), abstract
headings and length, summary statement length. Word counts, references and abbreviations of the final text are not checked.

## Not generated for the Oncotype paper (needs data, a new label scheme, or manual work)

* **TAILORx ≤ 25 sensitivity analysis.** Needs a new `label_scheme` (a `fields.tsv` choice +
  `contracts.label_definition`), retraining, then `paper` on those runs. Not implemented.
* **Scanner / field-strength subgroups** (writing guide §2, Results item 5). The cohort table does not
  carry scanner metadata. It would need the NBIA digest columns joined into `cohort.csv`.
* **Grad-CAM / representative cases** (Figure 5/6 option) and the graphical abstract (mandatory at revision;
  EURA-GA template). The pipeline figure (Figure 2), the literature table (Table 5) and the datasets table
  (Table S5) are hand-made (see the map).
* **External validation of Oncotype prediction.** Not possible with the public cohorts: none has the clinical
  test (TCGA's RS is a research re-implementation). The external check (Table S4, Fig. S4) is a surrogate
  analysis and is written up as such. A temporal or partner-site Duke-like cohort remains limitation #1.
