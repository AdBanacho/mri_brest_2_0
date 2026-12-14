# Manuscript tables and figures: what the code generates

`python -m mribreast paper` turns finished evaluations into the tables, figures and numbers the
manuscript needs. It retrains nothing. Every number comes from the pooled out-of-fold predictions
that `validate` writes (`predictions_validation.csv`, `predictions_calibration.csv`), so each patient
is evaluated exactly once. Code: `src/mribreast/reporting/{stats,paper,paper_figures}.py`. Tests:
`tests/unit/test_reporting_paper.py`.

## Running it

**On Helios (campaign):** nothing to run by hand. The campaign's summarize job (`configs/campaign/submit.sh`)
also runs `paper`, because `configs/campaign/base.conf` sets `SUMMARIZE[paper_reference]` and
`SUMMARIZE[paper_primary_comparison]` to the pre-specified B1 and A1 (`analysis-plan.md`). Output:
`runs/campaign/summary/paper/`. To regenerate it (e.g. after the phase-2 seeds or a label change), resubmit only
`bash run_experiment.sh --summarize --config configs/campaign/B01_models.conf`. The login node has no
suitable Python, so a by-hand `python -m mribreast paper` belongs in a compute job.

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
  --validation_root runs/campaign/validation \
  --checkpoint_root <checkpoint_root> \            # for Table 1 + Figure 1 (cohort.csv, cohort_audit.csv)
  --reference tr-<B1 train_id>/ev-a0.5 \           # the PRE-SPECIFIED configuration (run id or unique prefix)
  --primary_comparison tr-<B1>/ev-a0.5:fusion tr-<A1>/ev-a0.5:tabular \  # pre-specified H1 (analysis-plan.md)
  --runs tr-<...>/ev-a0.5 tr-<...>/ev-a1 \         # optional: more main configurations (default: the reference)
  --label tr-<...>/ev-a0.5="3D DenseNet, box crop" \
  --out runs/campaign/paper                        # tables/, figures/, paper_report.md, numbers.json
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

| Manuscript slot | File | Content |
|---|---|---|
| **Figure 1** (mandatory flowchart) | `figures/fig1_flowchart.{pdf,png}`, `tables/flowchart_counts.csv` | Source → exclusions by reason → cohort → analysed. Patients and studies, plus the **RS class of excluded patients** where the score was known (writing guide: report the class balance of exclusions) |
| Figure 2 | `docs/article/figures/fig2_pipeline.{pdf,png}` (by hand: `python docs/article/figures/make_fig2.py`) | **a** pipeline overview, **b** example case (4 DCE phases + post 1 − pre, lesion box, out-of-fold predictions). Panel b is a **synthetic phantom** until the script is run with a Duke case (`--phases --box --patient --predictions`) where the images are |
| **Figure 3** | `figures/fig3_roc_<run>.*` | ROC for the clinical, MRI and fused models, with pointwise 95% bootstrap bands and a marker at the pre-specified operating point |
| **Figure 4** | `figures/fig4_calibration_dca_<run>.*` | **a** calibration (quantile bins + Wilson CIs, logistic recalibration curve, prediction histogram), **b** decision curve against treat all / treat none |
| **Table 1** | `tables/table1_patient_characteristics.*` | One row per patient, by RS group: median (IQR) + Mann–Whitney, or n (%) + χ²/Fisher. Duke workbook codes are kept as codes: **translate them before submission** |
| **Table 2** | `tables/table2_discrimination.*` | Per model: AUC (bootstrap CI), sensitivity/specificity/PPV/NPV as % (n/N; Wilson CI) at the per-fold pre-specified threshold, Brier (CI), calibration intercept and slope |
| **Table 3** | `tables/table3_rule_out.*` | "Who could skip the assay" (Nguyen 2026 framing): specificity, NPV, % classified low risk and missed high-risk patients at 90/95% target sensitivity. Thresholds come per fold from threshold patients; the pooled out-of-fold variant sits next to them and is labelled optimistic |
| **Table 4** | `tables/table4_model_comparisons.*` | The pre-specified primary comparison (unadjusted, possibly across configurations, e.g. B1 fused vs A1 clinical-only: "does MRI add to clinicopathology?"), then the secondary within-configuration comparisons with BH-FDR *q*: fused vs tabular, MRI vs tabular, fused vs MRI |
| Table 5 | `docs/article/tables/table5_prior_studies.{md,csv}` (by hand) | Comparison with prior MRI–Oncotype studies (`related-work.md`); † rows come from abstracts/search summaries and must be checked against the full text |
| ESM Table S1 | `tables/tableS1_configurations.*` | Every distinct model (sensitivity analyses: lesion modes, 2D/3D, architectures, feature groups), ΔAUC vs the reference with FDR over the whole table |
| ESM Table S2 / Fig. S1 | `tables/tableS2_fusion_weight.*`, `figures/figS1_fusion_weight.*` | AUC across α = 0…1: where the signal comes from (the analogue of Janse 2025's ensemble weights) |
| ESM Fig. S2 / S3 | `figures/figS2_forest_image.*`, `figS3_forest_tabular.*` | Forest plots of all MRI and all clinical configurations, with the reference as a diamond |
| ESM Table S3 | `tables/tableS3_folds.*` | Rows per role and fold, events, per-fold AUC and thresholds (CLAIM: data partitions) |
| Source data | `source_data/fig3_roc_<run>.csv`, `fig4a_calibration_bins_<run>.csv`, `fig4a_recalibration_<run>.csv`, `fig4b_decision_curve_<run>.csv`, `cohort.csv`, `cohort_audit.csv` | The numbers behind Figures 3–4 (ROC with bootstrap band and operating points; calibration bins with Wilson CIs; recalibration curve; net benefit incl. treat all / none), for redrawing or the journal's source-data request. The cohort files are copies of the reference training's, so `--cohort_dir <out>/source_data` rebuilds Table 1 and Figure 1 after scratch is purged. Figure 1, S1 and S2–S3 data are in `flowchart_counts`, Table S2 and Table S1 |
| Text | `paper_report.md`, `numbers.json` | Draft statistics paragraph (with software versions taken from the manifest), draft result sentences in journal style, draft captions, warnings |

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

## Not generated (needs data, a new label scheme, or manual work)

* **TAILORx ≤ 25 sensitivity analysis.** Needs a new `label_scheme` (a `fields.tsv` choice +
  `contracts.label_definition`), retraining, then `paper` on those runs. Not implemented.
* **Scanner / field-strength subgroups** (writing guide §2, Results item 5). The cohort table does not
  carry scanner metadata. It would need the NBIA digest columns joined into `cohort.csv`.
* **Grad-CAM / representative cases** (Figure 6 option), the pipeline figure, the graphical abstract
  and the literature comparison table.
* **External or temporal validation.** Run `paper` on those evaluations once they exist. The code
  is agnostic to where the predictions come from.
