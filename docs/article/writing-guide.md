# How to write the mribreast article (European Radiology, Original Article)

This guide combines `eur-radiol.md`, the papers in `related-work.md` and the reporting checklists. Use it as the working plan for the manuscript.

## 1. Where we stand in the literature (the gap)

The reviewed papers share the same weaknesses (see the cross-cutting observations in `related-work.md`):

| Common weakness in prior work | What mribreast already does |
|---|---|
| Slice-level CV, or feature selection before the split, inflates AUC (Ha 2019, Wan 2016, Park 2026) | Patient-grouped **nested** CV. Selection, threshold and calibration are separate split roles. Leakage tests are in `tests/review/` |
| A single random hold-out with very few events (Saha: 7 high-risk test cases) | Every patient is evaluated once across the outer folds, which gives tighter CIs on the same n |
| A Youden threshold tuned on the evaluation data | The threshold is tuned on its own `threshold` role and never on `outer_eval` |
| Calibration seldom reported | A calibration role exists. Report Brier score and a calibration curve |
| Image-only models rarely compared with a clinical baseline | Late fusion `α·p_image + (1−α)·p_tabular`, with tabular-only and image-only branches as built-in baselines |
| Hard to reproduce, no code | Content-hashed `train_id`/`eval_id`, manifests, a public dataset (Duke/TCIA), public code |
| Lesion localization is fixed (manual mask) and never ablated | Mask, box (roi_crop / box_channel / dual_stream) and MRI-CORE segmentation modes, compared under one protocol |

**A gap claim we can defend:** "No prior study has evaluated deep learning Oncotype DX prediction on the public Duke cohort under a leakage-safe, patient-grouped nested protocol with calibrated clinical, imaging and fused models." Check this against the literature again just before submission.

**Positioning.** Original Articles in Eur Radiol are judged on the **clinical question**, not the engineering. The pipeline is the means, and the paper answers a clinical question such as:
> *Can pretreatment DCE-MRI, alone or combined with routine clinicopathology, identify patients with a low Oncotype DX recurrence score who could forgo the assay?*

Present the methodological rigour as the reason the answer can be trusted. On Duke, the honest AUC range is 0.60–0.80, and the ≤18 task is hard (Saha 0.51). A well-calibrated ~0.70 with a clear comparison against the clinical baseline is acceptable *if* the clinical framing is sharp, for example NPV at high sensitivity as a "rule-out" use.

**Main weakness for an Original Article:** we have **no external test set**. Reviewers will ask for one. Options, in order of value:
1. External validation on another cohort. Candidates are TCGA-BRCA/TCIA with a research-version Oncotype score (as Li 2016 and Wen 2026 used), or an institutional partner.
2. A temporal split within Duke (train on earlier exams, test on later ones, as Arefan 2024 did).
3. A held-out scanner/vendor subset of Duke.
4. At minimum, state clearly that nested CV gives internal validation only, and list it as limitation #1.

## 2. Manuscript template (≤ 3,000 words, 5 tables, 6 figures)

**Title** (≤ 15 words, no company names). For example: *"Deep learning on pretreatment breast MRI to predict Oncotype DX recurrence score: a leakage-safe nested cross-validation study"*

**Abstract** (250 words, structured):
- *Objectives:* one sentence with the clinical question.
- *Materials and Methods:* say it is retrospective, give the public Duke cohort with n, date range, label definition, models (image / clinical / fused), patient-grouped nested CV and metrics.
- *Results:* the final cohort (n, % high-risk), then the main AUC [95% CI] per model, with the comparison and p-value, plus calibration and NPV.
- *Conclusion:* answer the objective only, without elaborating on importance.

**Key points:**
- *Question* (20–25 words): e.g. "Can deep learning on pretreatment breast MRI combined with clinicopathology predict a high Oncotype DX recurrence score without the risk of data leakage?"
- *Findings* (20–25 words): the main number with its CI, and how it compares with the clinical model.
- *Clinical relevance statement* (≤ 40 words): the practical implication, for example triaging which patients need the assay. No "could" or "might".

**Introduction** (≤ 400 words, short paragraphs):
1. Oncotype DX guides adjuvant chemotherapy in HR+/HER2− early breast cancer (TAILORx), but it costs money, needs tissue and takes weeks.
2. MRI radiomics and DL studies report AUCs of 0.66–0.92 [Saha 2018, Ha 2019, Romeo 2023, Chen 2026; reviews Kim 2025, Davey 2021]. However, many designs are prone to leakage, few report calibration, and the gain over clinicopathology is unclear.
3. Aim and hypothesis, in one or two sentences.

**Materials and Methods** (~1,200 words):
- *Study design and ethics (first sentence):* retrospective analysis of a public, de-identified dataset, with an IRB waiver statement. Give the dataset citation, TCIA licence and date range.
- *Patients:* inclusion/exclusion criteria (HR+/HER2− with an available Oncotype score), and report the **class balance among excluded patients**. This links to Figure 1, the flowchart.
- *Reference standard:* the Oncotype DX recurrence score. Label ≤ 18 → 0, > 18 → 1, and justify the threshold. Run a sensitivity analysis at TAILORx ≤ 25 / > 25.
- *MRI acquisition:* scanners and field strengths as trade name (manufacturer), phases used, and the phase-selection rule.
- *Lesion localization and preprocessing:* Duke boxes, masks or MRI-CORE; native-grid crop, then resample (see `docs/imaging.md`).
- *Models:* image branch architecture; tabular branch using **only pretreatment allowed predictors** (list them, and say that the Oncotype score and any treatment variables are excluded); late fusion with α.
- *Evaluation protocol:* outer StratifiedGroupKFold by patient, with inner roles fit / calibration / selection / threshold. α and the threshold are chosen without touching `outer_eval`. Give enough detail for a reviewer to rebuild it.
- *Statistics:* AUC with bootstrap 95% CI (≥ 2,000 resamples, patient level) on pooled out-of-fold predictions; DeLong or paired bootstrap for model comparisons; Brier score and calibration curve; sensitivity, specificity, PPV and NPV at the pre-specified threshold; decision curve analysis. Use the *p*-value format "*p* < 0.05". List software versions.

**Results** (~800 words):
1. The first sentence describes the final cohort: n, % high-risk, demographics (Table 1).
2. Discrimination per model: clinical, image, fused (Table 2, Figure 3).
3. Calibration and clinical utility (Figure 4).
4. Lesion-localization and threshold sensitivity analyses (Table 3).
5. Subgroups, such as scanner field strength or tumour size (supplement, or Table 4).

**Discussion** (~600 words, exactly 4 paragraphs):
1. Summary: the answer to the question in two sentences.
2. Comparison with the literature: why our numbers are lower than some published ones (leakage-safe design and a harder threshold) is a *finding*, not an excuse. Use Table 5 or the supplementary comparison table.
3. Limitations, numbered: no external test; Oncotype as a surrogate endpoint; a single public cohort with scanner heterogeneity (14 years, ~10 scanners); DCE only (no DWI/T2); a small high-risk class; retrospective design.
4. Conclusion with clinical implications.

## 3. Figures and tables plan (≤ 6 + ≤ 5)

| # | Figure | Table |
|---|---|---|
| 1 | **Study flowchart** (mandatory first figure) | Patient characteristics by label (age, grade, ER/PR, Ki-67 if available, size, scanner) |
| 2 | Pipeline overview: lesion localization, branches, late fusion. Include an example case | Discrimination: AUC [95% CI], sensitivity, specificity, PPV, NPV, Brier per model |
| 3 | ROC curves with bootstrap CI bands (clinical, image, fused) | Sensitivity analyses: lesion-localization modes, ≤ 18 vs ≤ 25, 2D vs 3D |
| 4 | Calibration plot and decision curve | Model comparisons (DeLong *p*) |
| 5 | Nested CV and split-role diagram (or move it to the supplement) | Comparison with prior MRI–Oncotype studies (n, threshold, validation, AUC) |
| 6 | Explanation maps (Grad-CAM) or representative cases | – |

Figures 1, 3 and 4, Tables 1–4 and the ESM tables/figures are generated by `python -m mribreast paper` (see `figures-and-tables.md`).

The **graphical abstract** is required at revision, using the EURA-GA.pptx template. Put the CLAIM checklist, full hyperparameters and per-fold results in the supplement (ESM).

## 4. Style rules learned from the papers and the journal

- **Report a 95% CI for every AUC,** with the statistical test for each comparison.
- **Say "numerically higher"** when a difference isn't significant (Park 2026). Never write "superior" without a *p*-value.
- **Don't headline training AUCs.** Zhang 2025's training AUC of 0.995 signals overfitting.
- **Report the class balance of excluded patients** (Park 2026).
- **Make the text and tables agree.** Romeo and Ha contradict their own tables.
- **Use only pretreatment predictors.** Zhang 2025 used treatment variables as predictors, so state our allowed-predictor policy explicitly.
- **Number the limitations,** and admit the surrogate-endpoint issue (Wan 2016).
- **Tables carry no colour or highlighting,** and figure captions must stand alone (journal rule).
- **Use common abbreviations only** in key points. Define study-specific abbreviations in the abstract and again in the text.
- **Disclose any LLM-assisted editing** (check the publication-ethics page for the exact wording).
- **Submit the CLAIM checklist.** Consider TRIPOD+AI as well, since the work develops a prediction model. Almost no paper in this area self-assesses, which is an easy differentiator.

## 4b. Lessons from recent Eur Radiol ML papers (see `eur-radiol-examples.md`)

- **Precedent:** Hadidchi 2025 (E1) published a **Duke-only** CNN study in Eur Radiol by framing it as a treatment-decision problem. Our protocol fixes its weak points, since it chose the slice count on test data.
- **A negative result is acceptable** (Janse 2025, E2). If the image branch ≤ the tabular branch, write that paper. Use ensemble or α weights to show where the signal comes from.
- **Rule-out framing** (Nguyen 2026, E3): report specificity and NPV at a fixed 90/95/97.5% sensitivity for "low risk → skip Oncotype", and correct for multiple comparisons with FDR.
- **Declare cohort overlap:** Duke patients appear in Saha 2018, Romeo 2023, Hadidchi 2025 and Nguyen 2026 (external).
- **The disclosure block** contains Guarantor, Conflict of interest, Statistics and biometry, Informed consent, Ethical approval, Cohort overlap, and Methodology (retrospective · diagnostic/prognostic · one data source).
- **Avoid hype** ("pioneering", "impressive"), and don't present a non-significant p-value as "no benefit" (Tong 2024, E4).
- **Give a code link** in the Methods "Software" paragraph (E1, E2).
- **Cite the Eur Radiol methodology papers:** the sample-size meta-research to justify n, and the ESR Essentials paper on AI metrics.

## 5. Evidence checklist before writing

- [ ] Final runs recorded in `docs/acceptance.md` (only verified runs are quoted)
- [ ] Bootstrap CIs and DeLong comparisons from out-of-fold predictions (code ready: `paper`; needs real runs)
- [ ] Calibration (Brier score and curve) and decision curve analysis for every model (code ready: `paper`; needs real runs)
- [ ] Clinical-only baseline computed with the same protocol
- [ ] Threshold sensitivity analysis (≤ 18 vs ≤ 25) (needs a new label scheme; not implemented)
- [ ] An external or temporal test set, or a decision documented to go without one
- [ ] Flowchart counts (including excluded patients by class) (code ready: `paper`, from `cohort_audit.csv`)
- [ ] Re-search the literature for 2026 Duke/Oncotype papers (check whether Wen 2026 has been published after peer review)
- [ ] Read the publication-ethics page (AI-tool disclosure, ethics wording)
- [ ] Disclosure paragraph template filled in
