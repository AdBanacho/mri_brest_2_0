# Related work: receptor status, molecular subtype, grade and Ki-67 from breast MRI

This note looks for prediction targets other than Oncotype DX that exist in the Duke clinical workbook and might be learnable from pre-treatment DCE-MRI. The targets covered are ER, PR, HER2, surrogate molecular subtype (luminal A/B, HER2-enriched, triple-negative), Nottingham grade and Ki-67. Our Oncotype result on 257 Duke patients (patient-grouped nested 5-fold CV) was near chance: fused AUC 0.52, image 0.49, clinical 0.57.

The search ran on 2026-12-22, mostly through Europe PMC abstracts and full texts, plus two web searches. "Verified (full text)" means the number was checked against the PMC full text. "Abstract" means it was checked against the abstract only. "Unverified" means it came only from a secondary source such as a search summary. Every DOI listed was returned by Europe PMC, except where marked otherwise. Check numbers against the paper before citing them in the manuscript.

Abbreviations: CV = cross-validation; LOOCV = leave-one-out CV; LR = logistic regression; DL = deep learning; FM = foundation model; HR = hormone receptor (ER and/or PR).

## ER status

| Paper | Cohort & n | Target definition | Input / method | Validation | AUC (95% CI) |
|---|---|---|---|---|---|
| **Saha 2018**, Br J Cancer, doi:10.1038/s41416-018-0185-8 (PMC6134102) | **Duke**, 922 (461 train / 461 test) | ER+ if Allred ≥3 | DCE, 529 computer-extracted tumour and parenchyma features, multivariate ML | single hold-out test set of 461 patients | **0.649 (0.591–0.705)**. Verified (full text) |
| **Li H 2016**, npj Breast Cancer, doi:10.1038/npjbcancer.2016.12 (PMC5108580) | TCGA/TCIA, 91, multi-institutional | ER+ vs ER− (IHC) | 3D lesion segmentation, computer-extracted phenotypes, stepwise selection, LDA | LOOCV (with selection inside the loop, per the abstract) | 0.89. Abstract. Small n |
| **Zhong 2022**, Diagnostics, doi:10.3390/diagnostics12102558 (PMC9601361) | single centre, 443 (356/87) | ER+ vs ER− | DCE parametric maps, intra- and peritumoral radiomics, LASSO-LR | random internal split | train 0.851, validation **0.833**. Abstract |

## PR status

| Paper | Cohort & n | Target definition | Input / method | Validation | AUC (95% CI) |
|---|---|---|---|---|---|
| **Saha 2018**, Br J Cancer, doi:10.1038/s41416-018-0185-8 | **Duke**, 922 (461/461) | PR+ if Allred ≥3 | as above | hold-out 461 | **0.622 (0.569–0.674)**. Verified (full text) |
| **Li H 2016**, npj Breast Cancer, doi:10.1038/npjbcancer.2016.12 | TCGA/TCIA, 91 | PR+ vs PR− | as above | LOOCV | 0.69. Abstract |
| **Zhong 2022**, Diagnostics, doi:10.3390/diagnostics12102558 | single centre, 443 | PR+ vs PR− | as above | random internal split | train 0.848, validation **0.763**. Abstract |

## HER2 status

| Paper | Cohort & n | Target definition | Input / method | Validation | AUC (95% CI) |
|---|---|---|---|---|---|
| **Saha 2018**, Br J Cancer, doi:10.1038/s41416-018-0185-8 | **Duke**, 922 (461/461) | IHC 3+, or 2+ with FISH amplification | as above | hold-out 461 | **0.500 (0.433–0.567)**, chance. HER2-enriched vs other subtypes 0.633 (0.539–0.727), p = 0.03, not significant after correction. Verified (full text) |
| **Li H 2016**, npj Breast Cancer, doi:10.1038/npjbcancer.2016.12 | TCGA/TCIA, 91 | HER2+ vs HER2− | as above | LOOCV | 0.65. Abstract |
| **Fridman & Goldstein 2026**, Bioengineering 13:788, doi:10.3390/bioengineering13070788 (PMC13405843) | BreastDCEDL I-SPY1/2, n = 1,149, external AMBL set of 43 lesions | HER2+ vs HER2− | 3 DCE phases, triple-head dual-attention ResNet vs ViT/CvT (ImageNet-pretrained), 14 preprocessing variants | internal test plus small external set | internal **0.74 (0.65–0.83)**, external **0.66 (0.49–0.81)**. Transformers 0.63–0.66. N4 bias correction did not help. Abstract |
| **Wong 2025**, Breast Cancer Res, doi:10.1186/s13058-025-02118-2 (PMC12465374) | multicentre (n not in the abstract) | 3-class HER2-zero / low / positive | pretrained FM plus task-specific classifier on DCE | 2 external validation sets | macro-AUC 0.833 (0.818–0.847) and 0.857 (0.837–0.872), micro-AUC 0.821 and 0.835. Abstract |
| **Luo 2026**, Sci Rep, doi:10.1038/s41598-026-52394-x (PMC13365819) | 5 hospitals, 515 | HER2+ vs HER2−, and HER2-low vs zero | habitat (GMM) and peritumoral radiomics, plus clinical | internal test plus 2 external cohorts | HER2+ vs HER2−: 0.71–0.79 across cohorts. HER2-low vs zero: external 0.80 / 0.73 (combined model 0.80 / 0.76). Abstract |
| **BreastMR-FM v1.0** (SPIE conference paper; authors, year and DOI not confirmed) | self-supervised pretraining on MAMA-MIA, 1,506 cases | "HER2 mutation" | DCE foundation model | reports Duke and I-SPY2 as external | accuracy 0.89 on Duke, 0.81 on I-SPY2. **Unverified** (search summary only). Accuracy is not informative here: HER2+ is ~18% in Duke, so predicting all-negative already gives ~0.82 |

## Molecular subtype and TNBC

| Paper | Cohort & n | Target definition | Input / method | Validation | AUC (95% CI) |
|---|---|---|---|---|---|
| **Saha 2018**, Br J Cancer, doi:10.1038/s41416-018-0185-8 | **Duke**, 922 (461/461) | IHC surrogate: LumA (ER/PR+, HER2−), LumB (ER/PR+, HER2+), HER2 (ER−PR−HER2+), TNBC | 529 features, ML | hold-out 461 | **LumA vs rest 0.697 (0.647–0.746)**, **TNBC vs rest 0.654 (0.589–0.720)**, LumB vs rest 0.566 (0.494–0.638), HER2-enriched vs rest 0.633 (0.539–0.727). Verified (full text). The abstract gives the TNBC CI as 0.589–0.727 and Table 4 as 0.589–0.720 |
| **Zhu Z 2019**, Comput Biol Med, doi:10.1016/j.compbiomed.2019.04.018 (PMC7155381) | single institution (Duke group), 270. Probably overlaps the Duke TCIA cohort, but the paper doesn't say so | LumA vs other subtypes | tumour patches: CNN from scratch, fine-tuned, or off-the-shelf deep features + SVM | 10-fold CV (patient grouping not stated in the abstract) | best **0.65 (0.57–0.71)** (off-the-shelf features). From scratch 0.58, fine-tuned 0.60. Abstract |
| **Grimm 2015**, JMRI, doi:10.1002/jmri.24879 | single institution (Duke group), 275 | 4 surrogate subtypes | 56 computer-vision features, multivariate association test | none (association only) | LumA p = 0.0007, LumB p = 0.0063, HER2 and basal not significant. No AUC. Abstract |
| **Cama 2025**, J Med Imaging 12:054501, doi:10.1117/1.jmi.12.5.054501 (PMC12443385) | **Duke**, 244 (71 TNBC / 173 non-TNBC) | TNBC vs non-TNBC | 1st post-contrast, PyRadiomics on manual and perturbed masks, SHAP selection, LR | repeated random splits, mean with 95% CI | radiomics baseline 0.52–0.58, best-SHAP models ~0.67–0.70. **Biopsy grade components alone (tubules, nuclear grade, mitoses) 0.687.** Demographics 0.50. Verified (full text) |
| **Fontes 2025**, Comput Biol Med, doi:10.1016/j.compbiomed.2025.109903 | **Duke** (n and split not in the abstract) | LumA vs non-LumA | 3D CNN on quantitative-imaging-biomarker volumes | not described in the abstract | **0.961** (F1 0.93). Abstract. Far above every other Duke result (Saha 0.70). Treat as likely leakage until the split is checked |
| **Acquaah-Mensah 2025**, Cancers 17:2912, doi:10.3390/cancers17172912 (PMC12427701) | **Duke** 529 precomputed features, 346 Black/White patients ≤50 y | 4 subtypes | RF, SMO, J48, MLP; SMOTE | 10-fold CV with **SMOTE applied before CV** | F-measures only. Minority classes jump from ~0.1–0.3 to 0.85–0.97 after SMOTE, which signals oversampling leakage. Verified (full text). Do not use as a baseline |
| **El Jiani 2026**, Front Radiol, doi:10.3389/fradi.2026.1915426 (PMC13572697) | TCGA-BRCA (n not in the abstract) | LumA vs basal-like | 2D slice-level vs 3D volumetric radiomics, 7 classifiers | **StratifiedGroupKFold (k = 5) by patient** | mean 3D 0.682 vs 2D 0.631. Best 0.768 ± 0.066 (3D SVM) and 0.769 ± 0.109 (2D LR). Abstract. Methodologically closest to our protocol |
| **Ha 2019**, J Digit Imaging, doi:10.1007/s10278-019-00179-2 (PMC6456631) | single centre, 216 (74 LumA, 106 LumB, 13 HER2, 23 basal) | 4 classes | 14-layer CNN on 3D-segmented 1st post-contrast | class-balanced hold-out of 40 patients | accuracy 70%, macro-AUC 0.853, micro 0.871. Abstract. Tiny test set |
| **Zhang Y 2021**, Eur Radiol, doi:10.1007/s00330-020-07274-x (PMC8547260) | 2 centres, 244 (99 train at 1.5 T; 83 + 62 test at 3 T) | HR+/HER2−, HER2+, TN | CNN and ConvLSTM on DCE tumour box | 10-fold CV, then independent test sets | CV accuracy 0.79–0.91 **falls to 0.39–0.50 on the independent sets**, recovering to 0.74–0.91 only after re-tuning on target-site data. Abstract. A clear demonstration of scanner and site shift |
| **Leithner 2019**, Breast Cancer Res, doi:10.1186/s13058-019-1187-z (PMC6739929) | 91 train + 52 validation from a 2nd institution, 3 T | pairwise subtypes | CE-MRI radiomics, LDA/kNN | LOOCV plus external | pairwise training accuracies >80%, lower on validation. Abstract (validation numbers not checked) |
| **Kovačević 2023**, J Pers Med, doi:10.3390/jpm13071150 (PMC10381456) | single centre, 360 lesions / 319 patients | 5 surrogate subtypes | multi-phase DCE radiomics, LR | repeated 5-fold CV plus validation cohort. Lesion-level with some multi-lesion patients; grouping not stated | LumA vs rest 0.78, TNBC 0.83, HER2+ 0.81, LumB-HER2− 0.57, LumB-HER2+ 0.60. Abstract |
| **Wang T 2026**, Tomography, doi:10.3390/tomography12020027 (PMC12944185) | multicentre, 935 | HR+/HER2−, HER2+, TNBC | DCE time-intensity-curve parametric radiomics, CatBoost, late fusion | internal plus external validation | external macro-AUC **0.75**, micro 0.77. Best one-vs-rest: TNBC 0.81 internal, HER2+ 0.76 external. Abstract |
| **Liao 2026**, Breast Cancer Targets Ther, doi:10.2147/bctt.s594356 (PMC13052252) | single centre, 162 | TNBC vs rest | clinical + conventional MRI, qMRI, radiomics, fused | 113/49 split, SMOTE on the training set | fused model train 0.986 → **test 0.718**. The clinical + conventional-MRI model (incl. Ki-67, BPE) held at 0.862. Abstract. A clear overfitting example |

## Grade and Ki-67

| Paper | Cohort & n | Target definition | Input / method | Validation | AUC (95% CI) |
|---|---|---|---|---|---|
| **Wang S 2022**, Breast Cancer Targets Ther, doi:10.2147/bctt.s380651 (PMC9574565) | **Duke (TCIA)**, 901 (630/271). Grade 1–2: 618 (68.6%), grade 3: 283 (31.4%) | grade 1–2 vs 3 | MRI radiomics (fuzzy-C-means segmentation per the full text), multivariate LR signature | random 7:3 split | train 0.761 (0.728–0.794), **validation 0.722 (0.664–0.777)**. Verified that the cohort is Duke (full text) |
| **Hadidchi 2026**, Eur Radiol, doi:10.1007/s00330-025-12208-6 (PMC13086883) | **Duke**, 877 + Advanced-MRI-Breast-Lesions (TCIA), 37 external | NHG1 (n = 162) vs NHG3 (n = 269). NHG2 (n = 456) excluded from training and then stratified | CNN on a tumour crop, pre-contrast + 3 post-contrast phases, min–max normalized | random 80/20 split plus external | train 0.84 (0.83–0.86), **test 0.82 (0.71–0.91), external 0.84 (0.69–0.96)**. DRG2+ vs DRG2− RFS adjusted HR 2.39, and the C-index improves from 0.68 to 0.73. Verified (full text for counts and split). Extreme-class design: the intermediate grade is excluded from training |
| **Taheri 2026**, Cancer Treat Res Commun, doi:10.1016/j.ctarc.2026.101382 | **Duke**, 576 (288 high / 288 non-high, balanced subsample) | high vs non-high Nottingham grade | 529 public precomputed Duke features, MI/χ²/LASSO selection, NN etc. | stratified 5-fold CV, **not nested** (the authors call it exploratory) | best pooled out-of-fold AUC 0.82 (LASSO), NN 0.77. Abstract |
| **Wang Z 2025**, Front Oncol, doi:10.3389/fonc.2025.1593075 (PMC12875966) | single centre, 198 IDC | high vs intermediate-low | DCE radiomics, LASSO, 5 classifiers | random 3:1 split | validation 0.795 (0.664–0.927). Abstract |
| **Saha 2018**, Br J Cancer, doi:10.1038/s41416-018-0185-8 | **Duke**, Ki-67 available for 450 (246/204) | Ki-67 >14% = high | 529 features | hold-out | **0.624 (0.531–0.718)**, p = 0.01, not significant after correction. Verified (full text) |
| **Cao Y 2026**, Cancer Imaging, doi:10.1186/s40644-026-01100-1 (PMC13488245) | single centre, 308 | Ki-67 high vs low | 2.5D DCE slices, transformer fusion vs MIL vs radiomics | independent test (internal split) | transformer 0.875, MIL 0.825, radiomics lower. Abstract |

## Duke cohort papers

These are the directly comparable baselines. All use the same TCIA collection as our project, though the patient subsets differ.

1. **Saha 2018 (Br J Cancer)** is the reference. Its 922 patients were split once into two halves of 461, and it reports honest hold-out AUCs. LumA 0.70, TNBC 0.65, ER 0.65, PR 0.62, Ki-67 0.62, HER2-enriched 0.63 (n.s.), LumB 0.57 (n.s.), **HER2 status 0.50**. The 529 features it used are the ones released with the TCIA collection.
2. **Wang S 2022** (grade 1–2 vs 3, n = 901): hold-out 0.72. This is the only full-cohort grade baseline, and it doesn't drop the intermediate grade.
3. **Hadidchi 2026 (Eur Radiol)**: CNN for NHG1 vs NHG3, test 0.82 and external 0.84, then used to stratify NHG2 for RFS. This is the strongest Duke DL result, and the only one with an external set (though only 37 cases). Its design is easier than ours would be, because the middle class is excluded.
4. **Taheri 2026** (grade, precomputed features, balanced subsample, non-nested CV): 0.77–0.82. This is optimistic, as the authors acknowledge.
5. **Cama 2025** (TNBC, 244 patients with manual masks): radiomics ~0.55–0.70. Pathology grade components alone reach 0.69, and imaging doesn't clearly beat them.
6. **Zhu 2019 / Grimm 2015** (Duke institution, earlier subsets, ~270 patients): LumA vs rest with DL features 0.65 (10-fold CV). Imaging features are associated with LumA/LumB but not with HER2 or basal.
7. **Fontes 2025** (LumA 0.96) and **Acquaah-Mensah 2025** (SMOTE before CV): their numbers are implausibly high relative to Saha 2018, and the validation is unclear or leaky. Cite them only as cautionary examples.
8. **Fridman 2026 (BreastDCEDL, Sci Data, doi:10.1038/s41597-026-06589-6)** is a dataset paper, not a model. It harmonizes Duke (n = 916, bounding boxes) with I-SPY1/2 and gives unified HR (64.1% positive) and HER2 (22.2% positive) labels for over 99% of patients. This could supply an external cohort for HR and HER2 targets (I-SPY ↔ Duke). Fridman & Goldstein 2026 trained HER2 on the I-SPY part only, so a Duke HER2 result from that line of work is still missing.

**Class balance in Duke** (Saha 2018, Table 3, train / test halves): LumA 66% / 63%, LumB 10% / 12%, HER2-enriched 6% / 7%, TNBC 18% / 18%. ER+ 74% / 75%, PR+ 66% / 63%, HER2+ 16% / 19%. Ki-67 high 62% / 76% (only 450 patients have Ki-67). Grade (Wang 2022, n = 901): grade 3 31.4%. Hadidchi gives NHG1 / 2 / 3 = 162 / 456 / 269.

## Systematic reviews

- **Zhang Y 2022**, Ann Transl Med, doi:10.21037/atm-22-5986 (PMC9843333). 38 studies, PROBAST + RQS. Radiomics c-statistics: LumA 0.76, LumB 0.78, basal/TNBC 0.89, HER2 0.83. Only 14 of 43 radiomics models were externally validated. The pooled values are dominated by internal validation. Abstract.
- **Sha & Chen 2022**, Clin Radiol, doi:10.1016/j.crad.2022.04.015. MRI radiomics for TNBC: 6 studies, 1,223 patients, SROC AUC 0.88, sensitivity 0.72, specificity 0.91. Abstract.
- **Mohammadzadeh 2026**, Eur J Radiol Open, doi:10.1016/j.ejro.2026.100808 (PMC13542999). MRI DL for TNBC vs non-TNBC: 9 studies, 2,985 patients, pooled validation AUC 0.85 (0.81–0.88). **GRADE certainty low.** Abstract.
- **Tabnak 2024**, Acad Radiol, doi:10.1016/j.acra.2023.10.010. MRI radiomics for Ki-67: 31 studies, 21 meta-analysed. Pooled training AUC 0.88. Validation cohorts were pooled separately (only 5); the full validation AUC was not captured. Mean RQS ~6/36 (16.6%). DWI performed better than DCE. Abstract.
- **Wang M 2023**, Br J Radiol, doi:10.1259/bjr.20230172 (PMC10546437). RQS appraisal of 18 Ki-67 MRI radiomics studies, mean RQS 10.2. None used open data, phantoms or prospective validation. Abstract.
- **V S & Das 2026**, Abdom Radiol, doi:10.1007/s00261-026-05843-0. AI for HER2 across modalities (histopathology and MRI dominate): 51 studies, 14 pooled, SROC AUC 0.852. It mixes pathology and imaging, so it is not MRI-specific. Abstract.
- **Morales-Duran 2026**, Technol Cancer Res Treat, doi:10.1177/15330338261465062 (PMC13401657). AI subtype prediction from imaging: **67 of 76 full-text studies were excluded for high or unclear risk of bias**, leaving 9 low-risk studies, mostly DCE-MRI. Abstract.

## Takeaways for our project

1. **Honest AUCs on Duke-like data are modest.** On a true hold-out or external test with DCE-only input, the typical results are: ER 0.65, PR 0.62, LumA vs rest 0.65–0.70, TNBC 0.65–0.70, Ki-67 0.62, HER2 status 0.50–0.66, grade 1–2 vs 3 ≈ 0.72, and NHG1 vs NHG3 ≈ 0.82. Values of 0.85–0.96 in single-centre papers and meta-analyses come from internal splits, non-nested selection, SMOTE before CV, slice-level splits or extreme-class designs. Zhang Y 2021 shows that accuracy collapses from ~0.8–0.9 to ~0.4–0.5 across scanners.
2. **The most learnable target is histologic grade, framed as high (3) vs not-high.** It has the best Duke evidence (0.72 hold-out on n = 901, and DL 0.82 for 1 vs 3), about 31% positives, and near-complete labels. It is also clinically connected to Oncotype, because grade is a strong Oncotype correlate, which makes it a natural "proxy target" story. Grade 3 vs 1 is easier (0.82 to 0.84), but dropping the ~50% NHG2 patients is a design choice we should report explicitly.
3. **Second choice: LumA vs rest (≈64% positive) or TNBC vs rest (≈18%).** Both have Saha hold-out baselines (0.70 and 0.65) on the full 922, so we can make a direct, like-for-like comparison. TNBC is the more clinically meaningful of the two, and also the most frequently reported in the literature, where pooled meta-analytic AUC is 0.85 at low certainty. ER alone (≈75% positive) behaves like LumA at about 0.65.
4. **Avoid HER2 and LumB as primary targets.** Saha got 0.50 for HER2 on the 461-patient test half, Grimm found no imaging association, and the best multicentre DL reaches only 0.66 externally. Ki-67 is missing for about half of Duke (450 of 922 patients) and was only marginal (0.62).
5. **Watch for leakage in fusion.** The Duke workbook contains ER, PR, HER2, grade components and Ki-67. Whichever one we pick as the target, it and anything derived from it (subtype from ER/PR/HER2, grade from tubules/nuclear/mitoses) must be removed from the tabular branch. This needs an update to the allowed-predictor policy for the new target. Cama 2025 shows that grade components alone predict TNBC at 0.69, so a "clinical" branch can look strong for the wrong reason.
6. **What we can offer methodologically.** Patient-grouped nested CV on ~900 patients would already be rarer and more honest than most of this literature. Only El Jiani 2026 reports StratifiedGroupKFold by patient, and that was on TCGA. With ~900 patients and an expected AUC around 0.65–0.75, the 95% CI half-width is roughly ±0.04–0.05, so the result can be clearly separated from chance, unlike our 257-patient Oncotype run. BreastDCEDL (I-SPY1/2 with harmonized HR and HER2 labels) offers a possible external set for HR-based targets. No external public set with Nottingham grade was found other than Advanced-MRI-Breast-Lesions (n = 37 usable in Hadidchi).
