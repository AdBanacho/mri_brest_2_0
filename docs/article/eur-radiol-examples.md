# European Radiology ML papers: worked examples (2024–2026)

Four recent **Original Articles** on ML for breast MRI, read in full through Europe PMC on 2026-11-27. They show what the journal actually accepts, and the house style it applies in practice. Each card ends with *Take for us*.

## [E1] Hadidchi R, et al. 2025: DL on **Duke** DCE-MRI to split grade-2 tumours
- *A deep learning framework to stratify Nottingham histologic grade 2 breast tumors based on dynamic contrast-enhanced MRI.* Eur Radiol. doi:10.1007/s00330-025-12208-6 (PMC13086883). Section: Breast.
- **Design:** public **Duke-Breast-Cancer-MRI** (n=877), plus the TCIA advanced-MRI-breast-lesions dataset (n=37) for external validation. A small 2D CNN (DeepRadGrade) on 3 DCE phases, with a 64×64 crop guided by a radiologist. It is trained NHG1 vs NHG3, then applied to NHG2 tumours to split them into "NHG1-like" and "NHG3-like". The endpoint is recurrence-free survival (RFS), analysed with Kaplan–Meier and Cox models adjusted for age, N stage, T stage and subtype.
- **Results:** AUC 0.84 [0.83–0.86] train, 0.82 [0.71–0.91] test, 0.84 [0.69–0.96] external. NHG3-like vs NHG1-like adjusted HR 2.39 [1.29–4.45], p = 0.0059. C-index rose from 0.68 to 0.73 (paired bootstrap, p = 0.040).
- **Structure:** Intro 4 paragraphs (NHG → NHG2 heterogeneity → genomics are costly / DL is an alternative → gap on MRI → aim). Methods cover data sources, MRI acquisition, preprocessing, CNN, training, RFS analysis, statistics, and software with a **GitHub link**. Results: flowchart (Fig 2), slice-count table, baseline table, KM curves, Cox table. The discussion has the summary, comparison with genomic and histology methods (with their HRs), clinical implications, and one long limitations paragraph.
- **Weaknesses a reviewer could raise:**
  - The number of input slices (4–14) was chosen by looking at **test** AUC (Table 1).
  - Slices were treated as independent training samples.
  - A single random 80/20 split.
  - The external set has only 37 patients and no follow-up.
  - No comparison with Oncotype DX or radiologists, which the authors admit.
- **Take for us:** this is the strongest precedent. *Eur Radiol accepted a Duke-only, small-CNN paper* because the clinical question was sharp (who among intermediate-risk patients should be treated more or less) and it was framed against genomic assays. It also cites MRI→Oncotype DL as prior work. Our nested protocol fixes exactly its weak points: no model selection on test data, and patient-level grouping.

## [E2] Janse MHA, et al. 2025: **negative result**, deep radiomics adds nothing over volume and subtype
- *Deep learning-based radiomics does not improve residual cancer burden prediction post-chemotherapy in LIMA breast MRI trial.* Eur Radiol. doi:10.1007/s00330-025-11801-z (PMC12953280)
- **Design:** training on 105 patients at a single centre. The **external** test set is 41 patients from 3 other centres in the prospective LIMA trial, on different vendors and in a later period; the training centre is explicitly excluded from the test set. Deep features come from the bottleneck of 3 segmentation networks (nnU-Net, Attention U-Net, VQ encoder-decoder), then PCA and a random-forest regression for the residual cancer burden (RCB) score. **Baselines:** tumour volume alone, and volume + subtype. Also an ensemble constrained to positive weights. Metrics: Spearman ρ, AUC for pCR and RCB-0/I, DeLong CIs and comparisons, and cvAUC for CV confidence intervals.
- **Results:** deep radiomics AUC 0.68–0.79 vs volume-only 0.70–0.74. **No significant difference**, and no complementary value. The ensemble weights show the clinical model and VQED doing the work.
- **Structure:** the title states the negative finding. In the Key points, the Question is "it is unknown which deep radiomics approach…", and the Findings say "similar…, do not provide complementary information". The Clinical relevance turns the null result into advice: volume and subtype remain the key predictors, and deep radiomics is a fallback. The limitations openly say that "we cannot exclude subtler differences at larger n".
- **The declarations block** is an example of the mandatory disclosure: Guarantor, Conflict of interest, **Statistics and biometry** (who provided statistical expertise), Informed consent, Ethical approval, **Study subjects or cohorts overlap** (prior papers on the same patients), Methodology. A **code link** on GitHub is included.
- **Take for us:** **a rigorous negative result against a clinical baseline is publishable in Eur Radiol.** If our image branch doesn't beat the tabular branch, that *is* the paper ("MRI deep learning does not add to clinicopathology for Oncotype prediction under leakage-safe evaluation"). Use their framing, the ensemble-weight analysis (analogous to our α), and the cohort-overlap statement. Our Duke patients overlap with Saha 2018, Romeo 2023 and Hadidchi 2025, so we must declare it.

## [E3] Nguyen T-T, et al. 2026: adapted **foundation model** (DINOv2 slice transformer) for MRI triage
- *Adapted foundation models for breast MRI triaging in contrast-enhanced and non-contrast-enhanced protocols.* Eur Radiol. doi:10.1007/s00330-026-12782-3 (PMC13793396). Section: Breast.
- **Design:** 1,847 single-breast in-house exams (BI-RADS 1–3 vs 4–6). **External test on Duke** (924) without retraining. Input is a pretrained DINOv2 slice encoder plus a transformer aggregator (MST), with 4 abbreviated protocols compared. 5-fold CV (80/10/10).
- **Reporting choices:**
  - **Specificity at fixed high sensitivity** (90 / 95 / 97.5%) is the primary clinical metric, framed as a rule-out triage use. AUC is secondary.
  - DeLong tests with **FDR correction** for multiple comparisons.
  - An explicit note that operating points at different sensitivities are not compared statistically.
  - **False-negative analysis** by lesion type and size.
  - Attention maps **rated by a radiologist** on a Likert scale (88% good or moderate).
- **Results:** AUC 0.77 (in-house and Duke). Specificity 19% at 97.5% sensitivity. They acknowledge honestly that this is far below radiologists (94% specificity).
- **Take for us:**
  - Foundation-model papers are welcome. Our MRI-CORE embeddings (`mricore` feature group) fit this trend.
  - Copy the metric framing: report **NPV/specificity at a fixed high sensitivity**, i.e. "which patients can skip Oncotype testing", next to AUC.
  - Apply FDR correction across our many lesion-mode comparisons.
  - Add a qualitative error analysis of missed high-risk cases.
  - Explain why Duke results differ from those in other papers. Duke is cancer-enriched, so there is distribution shift.

## [E4] Tong Y, et al. 2024: MRI deep learning to guide anti-HER2 (de-)escalation (a cautionary example)
- *Anti-HER2 therapy response assessment for guiding treatment (de-)escalation in early HER2-positive breast cancer using a novel deep learning radiomics model.* Eur Radiol 2024. doi:10.1007/s00330-024-10609-7 (PMC11255056)
- **Design:** 726 HER2+ patients from a single centre, split by the treatment received. DeepTEPP is an MM_ResNet with multi-view augmentation, jigsaw shuffle and clinicopathologic fusion. The learning target is recurrence. A Youden cut-off plus K-means define low, moderate and high risk groups. Treatment benefit is tested within each risk group (with PSM for the dual-blockade comparison).
- **Results:** fused model AUC 0.88 (CV) and 0.87 (test), vs MR alone 0.65 test. Low-risk patients showed no trastuzumab benefit (p = 0.144). HRs of 12–28 for risk groups.
- **Format note:** this is the **2024 format**: Clinical relevance statement plus 3 bullet Key Points. The journal later moved to Question / Findings / Clinical relevance (E1–E3). Use the current one.
- **Weaknesses (avoid these):**
  - Hype words ("pioneering", "impressive", "novel").
  - A single centre with no external validation.
  - The "independent testing set" is not clearly defined.
  - Unsupervised K-means cut-offs.
  - "No benefit" claims rest on non-significant p-values (absence of evidence presented as evidence of absence).
  - "Statistics and biometry: no complex statistical methods were necessary", despite PSM, Cox models and DeLong tests.
- **Take for us:** it shows that a *treatment-decision* framing sells, but our language and statistics must be more careful than this paper's.

## What these 4 papers teach about Eur Radiol in practice

1. **The clinical question comes first.** Every abstract opens with a decision problem (who to treat, who to triage), not with "we propose a network". The architecture sits in Methods, sometimes in one paragraph.
2. **Duke is accepted** as the main dataset (E1) and as the external test (E3). TCIA's other breast collections serve as small external sets (E1).
3. **Comparison with a clinical baseline is expected** (E1 adjusted Cox models, E2 volume + subtype, E4 CP-only). E2 shows that "no added value" is an acceptable conclusion.
4. **Statistics:** 95% CIs on all AUCs, DeLong tests (with FDR when many are run), paired-bootstrap C-index comparisons, and specificity at fixed sensitivity for rule-out uses.
5. **Key points (current format):** Question, then Findings with the main number and its CI, then Clinical relevance.
6. **The mandatory declarations block** (the disclosure paragraph) contains:
   - Guarantor
   - Conflict of interest
   - Statistics and biometry
   - Informed consent
   - Ethical approval
   - **Study subjects or cohorts overlap**
   - Methodology (e.g. "retrospective · diagnostic or prognostic study · multicentre")
7. **Code availability** on GitHub is common (E1, E2), and expected for public-data studies.
8. **Explainability** means Grad-CAM or attention maps, ideally rated by a radiologist (E3), not just shown.
9. **The limitations** paragraph is long and specific. It names the comparisons that weren't done (radiologists, genomic assays) and the confounders (race in E1, treatment era in E2).

## Methodology papers from Eur Radiol worth citing or following
- ESR Essentials: common performance metrics in AI, EuSoMII recommendations (2026). doi:10.1007/s00330-025-11890-w
- ESR Essentials: AI in breast imaging, EUSOBI recommendations (2026). doi:10.1007/s00330-025-11954-x
- Overlooked and underpowered: sample size in radiomics prediction models for binary outcomes (2025). doi:10.1007/s00330-024-11331-0. Use it to justify our n and event count.
- Availability and transparency of AI models in radiology, a meta-research study (2025). doi:10.1007/s00330-025-11492-6. Supports our open-code argument.
- Reproducibility of the METRICS score, EuSoMII (2025). doi:10.1007/s00330-025-11443-1. Consider self-scoring with METRICS alongside CLAIM.
