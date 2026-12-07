# Related work: Oncotype DX from breast MRI

One card per paper. Numbers are copied from the paper. "n/a" means the paper doesn't report it, and "unverified" means it came from a search summary and hasn't been checked against the full text. Full texts were read through Europe PMC on 2026-11-27, because the publisher sites block automated access.

## Papers provided by the user

### [W16] Wan et al., Sci Rep 2016: textural kinetics on DCE-MRI
- **Citation:** Wan T, et al. *A Radio-genomics Approach for Identifying High Risk Estrogen Receptor-positive Breast Cancers on DCE-MRI: Preliminary Results in Predicting OncotypeDX Risk Scores.* Sci Rep 6:21394. doi:10.1038/srep21394 (PMC4757835)
- **Cohort:** 96 ER+ patients from 2 sites (17 + 79), 1.5 T. Intermediate scores were **excluded**: low <18 (n=55) vs high >30 (n=41).
- **Input and segmentation:** one representative 2D slice with the largest lesion diameter, chosen by a radiologist. The lesion was segmented automatically.
- **Method:** 176 handcrafted features (shape, pharmacokinetic Ktrans/Kep, enhancement kinetics, textural kinetics, and two new features: dynamic HoG and dynamic LBP), then sequential floating forward selection and an LDA classifier.
- **Validation:** iterative 2-fold CV repeated 100×, reporting mean and 95% CI. No held-out or external test. Feature selection appears to run on the full dataset, which is a leakage risk.
- **Result:** combined AUC 0.87 (95% CI 0.78–0.96). DHoG alone 0.84, DLBP alone 0.80.
- **Limitations the authors state:** preliminary, small n, intermediate class excluded, Oncotype is a surrogate endpoint, no inter-reader variability study.
- **Writing:** Sci Rep format (Intro → Results → Discussion → Methods). The intro is a classic funnel: ER+ prevalence → Oncotype guides chemo → cost, tissue handling, delay → CAD/radiogenomics prior work → how ours differs from each of three named papers. The discussion sets out the novelty claim ("first attempt"), compares itself point by point with prior AUCs, and ends with an honest limitations paragraph.

### [L16] Li et al., Radiology 2016: TCGA/TCIA radiomics vs multigene assays (abstract only)
- **Citation:** Li H, Zhu Y, Burnside ES, … Giger ML. *MR Imaging Radiomics Signatures for Predicting the Risk of Breast Cancer Recurrence as Given by Research Versions of MammaPrint, Oncotype DX, and PAM50 Gene Assays.* Radiology 2016. doi:10.1148/radiol.2016152110 (PMC5069147). Full text could not be retrieved, so this card uses the abstract only.
- **Cohort:** 84 multi-institutional TCGA-BRCA / TCIA exams. The Oncotype score is a *research version* computed from TCGA gene expression.
- **Method:** computer-extracted tumour phenotypes (size, shape, margin, enhancement texture, kinetics), then regression and ROC analysis.
- **Result:** Oncotype good vs poor prognosis AUC 0.76 (SE 0.06). MammaPrint 0.88, PAM50 ROR-S 0.68, ROR-P 0.55. Recurrence score regression R² 0.25–0.32.
- **Writing:** a Radiology structured abstract (Purpose / Materials and Methods / Results / Conclusion), with standard errors reported for each AUC and an explicit test against chance. It is often cited as the "first" correlational radiomics–Oncotype paper.

### [P26] Park et al., Bioengineering 2026: habitat imaging (iTED)
- **Citation:** Park SJ, et al. *Predictions of Oncotype DX® High-Risk Classification Using Magnetic Resonance Imaging-Based Intratumoral Heterogeneity.* Bioengineering 13(6):611. doi:10.3390/bioengineering13060611 (PMC13296280)
- **Cohort:** 312 ER+/HER2− patients from 2 centres. Development set n=168 (29 high-risk), **external validation** set n=144 (only **8** high-risk). Threshold **RS >25** (TAILORx).
- **Input and segmentation:** second post-contrast subtraction image, 3 T. Preprocessing: LPS orientation, 1 mm isotropic resampling, N4 bias correction, Nyul normalization. Manual 3D masks by a resident, reviewed by a breast radiologist.
- **Method:** SLIC superpixels (50 per tumour), then 93 PyRadiomics features per superpixel. A GMM is fitted per feature, and the optimal K (chosen by AIC) becomes the "diversity" feature, giving a 93-D K-vector. LASSO selects features, then L2 logistic regression. The paper compares 4 models: clinical, conventional radiomics, iTED, and clinical+iTED.
- **Validation:** stratified 5-fold CV on the development set, with a single final model tested on the external set. Bootstrap CIs (2000 iterations), DeLong tests, Brier score and calibration curves, decision curve analysis, SHAP, and subgroup ROC.
- **Result:** external AUC for iTED 0.811 (0.570–0.965), C-radiomics 0.587, clinical 0.819, combined 0.889 (0.745–0.977). None of the differences from the clinical model are significant (p=0.951, 0.480).
- **Weakness the authors admit:** LASSO feature selection was run on the **full development set** before CV, so the CV AUCs are optimistic. The external CIs are wide because there are only 8 events, and every model is worse than the null model on external Brier score. The threshold comes from Youden's J. There is a single annotator.
- **Writing:** a model of honest reporting. It says "numerically higher" when a difference isn't significant, gives CIs everywhere, reports the exclusion breakdown by risk class to show that exclusions weren't risk-driven, and has a separate *Related Work* section that ends on "the intersection is unexplored". The limitations are numbered (First… Fifth), and the final section is *Conclusions*. It discloses LLM use for language editing in the Acknowledgments.

### [Z25] Zhang et al., Breast Cancer Res 2025: multimodal 2.5D MIL deep learning
- **Citation:** Zhang R, Wang K, et al. *Multimodal deep learning model for prediction of breast cancer recurrence risk and correlation with oncotype DX.* Breast Cancer Res 2025. doi:10.1186/s13058-025-02129-z (PMC12522914)
- **Cohort:** 574 patients from 2 Chinese centres (training 285 / validation 123 from centre I, split 7:3 at random; testing 166 from centre II). The **target is actual recurrence**, not Oncotype. Only **59** patients have Oncotype, and those are used for exploratory gene-correlation analysis. Their Oncotype classes are <15 / 15–25 / ≥26.
- **Input and segmentation:** T2WI, DWI and DCE at 3 T. Manual ROIs by 2 radiologists, with a senior radiologist resolving disagreements. The 2.5D input is the largest slice ±1, ±2, ±4 (7 slices), with the 3 sequences as 3 channels.
- **Method:** ResNet18 on slices, then multi-instance learning fusion (a predicted-likelihood histogram plus bag-of-words TF-IDF), then LASSO and XGBoost (with SMOTE). Radiomics uses 1834 PyRadiomics features reduced to 27. The final fusion is logistic regression over clinical, MIL and radiomics features.
- **Validation:** internal random split plus an external centre. Hosmer–Lemeshow test, calibration curves, DCA, Kaplan–Meier with an X-tile cut-off, and time-dependent ROC for 3, 5 and 7 years. The paper says it follows TRIPOD and STARD-2015.
- **Result:** test AUC 0.915 (0.845–0.986) and test C-index 0.803. Training AUC is 0.995, which points to a large gap between training and test performance.
- **Weaknesses:** the clinical predictors include treatment variables (surgery type, endocrine therapy, radiotherapy, NAC), which are post-baseline and a leakage risk for a "risk prediction" model. The cut-off is optimized on outcomes. The Oncotype link rests on only 59 patients.
- **Writing:** BMC structured abstract (Background / Methods / Results / Conclusions). Figure 1 is the flowchart and Figure 2 the study design. Grad-CAM is used for interpretability. The discussion follows the pattern of the earlier papers: summary, comparison with prior nomograms and DL models, a 2.5D MIL novelty claim, an explanation of the external drop, and limitations.

## Literature search results (2026-11-27)

These come from a search agent working mostly from Europe PMC abstracts. Check each number against the full text before citing it. "Unverified" marks values that came only from secondary sources.

### Duke cohort (our data)

| Paper | n | Threshold | Input / method | Validation | AUC |
|---|---|---|---|---|---|
| **Saha 2018**, J Cancer Res Clin Oncol 144:799, doi:10.1007/s00432-018-2595-7 | 261 (145/93/23) | <18 / 18–30 / ≥31, two binary tasks | DCE pre + post phases, box → fuzzy-C-means mask, 529 handcrafted features, LR | one patient-level hold-out (131/130) | high vs rest 0.77 (0.56–0.98); **low vs rest 0.51** |
| **Romeo 2023**, Cancers 15:1840, doi:10.3390/cancers15061840 | 248 | age-dependent (>16 if <50 y, >26 if ≥50 y) | 1st post-contrast, PyRadiomics, L2-LR | hold-out 166/82 | 0.66, no CI |
| **Chen Y 2026**, Insights Imaging 17:177, doi:10.1186/s13244-026-02342-0 | 452 internal + **230 Duke external** | <26 / ≥26 | last DCE phase, STU-Net auto-seg, habitat ITH + radiomics, SVM | internal split + Duke external | 0.86 internal → 0.82 Duke. Radiomics alone 0.65 on Duke. Youden threshold transfers badly (specificity 0.39) |
| **Wen 2026**, Research Square **preprint**, doi:10.21203/rs.3.rs-11748607/v1 | 324 (incl. Duke) + 123 TCGA external | ≥18 | DCE, 2.5D tri-planar DL + radiomics + clinical, LR fusion | 5-fold CV + external | DL 0.686, radiomics 0.616, clinical 0.669, **fusion 0.800 (0.722–0.872)**. Closest design to ours |

### Other cohorts

| Paper | n | Threshold | Method | Validation | AUC |
|---|---|---|---|---|---|
| **Ha 2019**, JMRI 49:518, doi:10.1002/jmri.26244 | 134 | <18/18–30/>30; also <18 vs ≥18 | 2D CNN on 32×32 slices (1,649 slices) | 5-fold CV, **grouping by patient not stated** | 0.92. Probably inflated by slice-level leakage |
| **Chen Y 2023**, JMRI 58:444, doi:10.1002/jmri.28547 | 151 | <26 / ≥26 | T2 + ADC + DCE radiomics, SVM | internal split | 0.77 (train 0.92) |
| **Chen Y 2026**, BMC Med Imaging 26:83, doi:10.1186/s12880-026-02153-1 | 154 + 39 external | <26 / ≥26 | peritumoral shells 1–9 mm, SVM | internal + small external | 0.82 → 0.75 |
| **Arefan 2024**, Radiology 310:e230269, doi:10.1148/radiol.230269 | 127 + 60 | ≤25 / >25 | background parenchymal enhancement (both breasts) + tumour radiomics | **temporal** hold-out | 0.94 → 0.79 |
| **Chiacchiaretta 2023**, J Digit Imaging 36:1071, doi:10.1007/s10278-023-00781-5 | 62 | >25 | tumour + peritumoral, PLS | **nested LOOCV** | 0.76 |
| **Nam 2019**, Medicine 98:e15871, doi:10.1097/MD.0000000000015871 | 67 | <18 / ≥18 | 3 T DCE radiomics, LASSO-LR | LOOCV (unverified) | 0.759 |
| **Thakur 2018**, JMRI 47:401, doi:10.1002/jmri.25796 | 31 | <18 / ≥18 | mean ADC (DWI) | none | ~0.79 (unverified) |
| **Sutton 2015**, JMRI 42:1398, doi:10.1002/jmri.24890 | 95 | continuous | DCE texture + grade, regression | none | R² 0.23 |
| **Woodard 2018**, Radiology 286:60, doi:10.1148/radiol.2017162333 | 408 | continuous | BI-RADS descriptors read by radiologists | none | irregular margin → higher RS |

Related multigene assays (MammaPrint): Kim HJ 2024 Clin Breast Cancer (MRI 0.60, clinical 0.66, combined 0.70), and Yang 2026 Acad Radiol (two external sites, combined 0.76–0.79).

### Systematic reviews
- **Kim N, Adam R, Maldjian T, Duong TQ.** *Radiomics Analysis of Breast MRI to Predict Oncotype Dx Recurrence Score: Systematic Review.* Diagnostics 2025;15:1054. doi:10.3390/diagnostics15091054. Covers 16 studies in a narrative synthesis, with no quality scoring and no pooled estimate. AUCs range about 0.75–0.92, and multiparametric MRI scores best. Some of its table entries are wrong.
- **Davey MG, et al.** *Is radiomic MRI a feasible alternative to OncotypeDX recurrence score testing?* BJS Open 2021;5:zrab081. doi:10.1093/bjsopen/zrab081. A meta-analysis of 9 studies (1,216 patients) giving pooled sensitivity and specificity. It mostly pools unvalidated studies and contains internal inconsistencies.
- No meta-analysis yet includes deep learning studies, and no transformer or foundation-model paper on MRI → Oncotype was found.

### Cross-cutting observations
1. **Thresholds vary between papers:** ≤18/>18 (legacy), ≤25/>25 or <26/≥26 (TAILORx, now the most common), 3-class, age-dependent, or a continuous score. AUCs from different thresholds can't be compared directly. **Low vs rest (≤18) is the hardest task** (Saha 0.51, Wen DL 0.69).
2. **On honest held-out or external tests, AUC is about 0.60–0.80.** Values of 0.86–0.94 appear only for training sets, development CV, or slice-level evaluation.
3. **Samples are small and high-risk cases rare:** n of 30–250 with 8–45 high-risk events, which gives wide CIs. Many papers report no CI at all.
4. **External validation is rare,** and performance drops when it is done. A threshold fixed on the development set transfers badly.
5. **Leakage is common:** slice-level CV, and feature selection run before the split (Wan 2016, Park 2026). Patient-grouped nested CV is rare (only Chiacchiaretta).
6. **Calibration and clinical utility are seldom reported.** Only Chen 2026 and Park 2026 show calibration curves. None evaluates the relevant use case: ruling out testing for confidently low-risk patients (NPV or specificity at fixed high sensitivity).
7. **Clinical predictors (Ki-67, grade, PR) dominate.** Imaging adds only modestly on top of them, and fusion beats any single image branch.
8. **Reporting quality is uneven:** text and tables contradict each other (Romeo, Ha), and no study self-assesses with TRIPOD+AI or CLAIM.
