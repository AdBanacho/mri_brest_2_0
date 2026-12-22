# Literature: lymph nodes, recurrence and survival from pre-treatment breast MRI

Why this note exists: on the Duke Oncotype subset (257 patients, patient-grouped nested 5-fold CV) our fused model is at chance (AUC 0.52). The Duke clinical workbook has other labels: T/N/M staging, tumour size, nodal status, recurrence with days-to-recurrence, follow-up and vital status. This note collects what the literature says about predicting those targets from pre-treatment MRI, and what performance is honest to expect.

Numbers are copied from abstracts or full texts read through Europe PMC (REST API, `fullTextXML`) and NCBI E-utilities on 2026-12-22. "Abstract only" means the full text was not retrievable. "Unverified" means the number came from a search summary or a secondary source and was not checked against the paper. DOIs come from Europe PMC records. AUC = area under the ROC curve, C = Harrell's concordance index, CV = cross-validation, NAC = neoadjuvant chemotherapy, ALNM = axillary lymph node metastasis, RFS/DFS/DRFS/OS = recurrence-free / disease-free / distant recurrence-free / overall survival.

## Key facts about the Duke cohort for these targets

These come from papers that tabulate the Duke-Breast-Cancer-MRI clinical workbook. Different papers use different subsets and definitions, so the counts differ slightly.

| Quantity | Value | Source |
|---|---|---|
| Recurrence events, whole cohort | **87 / 920** (9.4%); 2 missing | Addasi 2026, Table 1 (full text) |
| Recurrence events, whole cohort (other count) | 90 / 922 (9.76%) | Mohebbi 2026 (abstract only) |
| Deaths, whole cohort | **62 / 922** (6.7%) | Addasi 2026; Mohebbi 2026 agrees |
| Median follow-up | 1,415 days (IQR 835–1,805) | Addasi 2026 |
| Nodal stage at diagnosis | N0 529/898 (58.9%), node-positive 369/898 (41.1%), 24 missing | Addasi 2026 |
| Nodal stage, multi-class | N0 490, N1 179, N2 61, N3 29, Nx 34 (of about 793 with complete labels) | Salehzehi 2025, Table 1 |
| T stage | T1 318, T2 385, T3 70, T4 20 (of about 793) | Salehzehi 2025, Table 1 |
| Metastatic at presentation | 29 (3.1%) [Addasi]; M1 25, Mx 229 of about 793 [Salehzehi] | as listed |
| NAC subset | 292 patients, **41 recurrences**; N0 110, N1 127, N2 31, N3 21; pCR 87 | Fan 2026, Table 1 |
| Upfront-surgery subset with radiotherapy data | 267 patients, **27 recurrences** (8 locoregional, 19 distant) | Long 2026 (full text) |

The order of magnitude is what matters. The whole cohort has about 87–90 recurrences and 62 deaths. Any clinically homogeneous subset has 25–40 recurrences. **Our Oncotype subset (257 patients, ER+/HER2−, Oncotype-tested and therefore mostly lower-risk early disease) probably has fewer than 25 recurrence events and very few deaths.** That is an estimate, not a count, and has to be checked in the workbook.

## A. Axillary lymph node metastasis (ALNM) / N status

| Paper | n | Target | Input / method | Validation | AUC (95% CI) |
|---|---|---|---|---|---|
| Yu Y et al. 2020, JAMA Netw Open, doi:10.1001/jamanetworkopen.2020.28086 | 1,214 (4 Chinese hospitals) | pathological ALNM (SLNB/ALND) | DCE-MRI tumour radiomics, LASSO-logistic; clinical-radiomic nomogram | random 7:3 split of the pooled centres (not centre-held-out) | radiomics 0.88 dev / **0.85** val; nomogram 0.92 / 0.90 |
| Ha R et al. 2018, J Digit Imaging, doi:10.1007/s10278-018-0086-7 | 275 nodes (133 metastatic) | metastatic vs negative **node** | 32×32 patch CNN on segmented axillary node, first post-contrast | 5-fold CV; controls partly from healthy screening MRI | accuracy 84.3% (no AUC). Node-level, spectrum-biased |
| Ren T et al. 2020, Clin Breast Cancer, doi:10.1016/j.clbc.2019.11.009 | 259 nodes / 99 patients | abnormal node (PET-defined, not pathology) | CNN on node patches, peak-contrast DCE | validation split | 0.91 ± 0.02 (abstract only). Weak reference standard |
| Wang Q et al. 2024, Eur Radiol, doi:10.1007/s00330-024-10638-2 | 485 (2 hospitals) | ALNM | tumour **and node** radiomics, MRI + mammography, random forest + clinical | internal + external (2nd hospital) | multi-modality 0.916 internal / **0.892** external (abstract only) |
| **Dai Y et al. 2025, BMC Med Imaging**, doi:10.1186/s12880-025-01988-4 | 1,002 (4 centres + **Duke**) | pathological ALN status | CNN-GCN (HRNet) on tumour + ALN ROIs, DCE-MRI | internal test 83; external 1 (3 centres) 110; **external 2 = Duke** 67 (26 ALN+) | internal 0.873; ext-1 0.870 (0.637–0.928); **Duke 0.789 (0.682–0.896)**. Tumour-only HRNet-GCN 0.806 and tumour-only radiomics LR 0.691 (internal) |
| **Wang H, Gong L 2025, Transl Cancer Res**, doi:10.21037/tcr-2025-1418 | 605 (**Duke only**) | N0 vs N+; N1 vs N2–3; N0/N1/N2–3 | DCE radiomics + clinical (LASSO, several ML) | single random train/test split | combined 0.890 train / **0.854** test; N1 vs N2–3 0.835 test. Clinical predictors include MRI-read lymphadenopathy and M stage (see leakage below) |
| **Hong M et al. 2024, J Transl Med**, doi:10.1186/s12967-024-05619-4 | 1,211 (4 centres) + TCIA 99 + **Duke 226** | ALN burden (≥3 vs <3 positive nodes) | radiomics, backpropagation NN radscore | 3 external centres; Duke used only as prognostic (OS) cohort | 0.781–0.809 in three validation cohorts. Duke KM HR = 20.72 for predicted high burden (implausibly large) |
| **Cai D et al. 2026, Research**, doi:10.34133/research.1402 | Duke 313, TCIA 85, Foshan 101 | lymph node metastasis | 3D CNN ("MV3S") | Duke train/internal; TCIA and Foshan external | Duke 0.869 (internal); TCIA 0.838; Foshan **0.756**. Its Duke data is described as "obtained from TCGA", so the cohort identity is unclear |
| **Salehzehi S et al. 2025, Discov Oncol**, doi:10.1007/s12672-025-04359-1 | Duke 922 (about 793 labelled) | multi-label: T, N, M, HER2, grade components | graph isomorphism network on voxel graphs + clinical, SMOTE inside training folds | patient-wise 5-fold CV | accuracy only: N 82–84%, T 70–72%, M 80–83%. No AUC. Majority class N0 is 64.5% |

**Tumour-only vs axilla-in-field.** Most high AUCs come from models that see the **axillary nodes themselves**, either as node ROIs or as radiomics of the node region (Ha, Ren, Wang Q, Dai tumour+ALN). Models restricted to the primary tumour do worse: Dai's tumour-only CNN-GCN scored 0.806 and tumour-only radiomics 0.691, against 0.873 for tumour+ALN on the same internal test. The Kiani 2026 meta-analysis reports AUC 0.81 for intra+peritumoral models against 0.75 for intratumoral-only. Duke images are bilateral axial DCE, so the low axilla is often but not always in the field of view (Dai drew ALN ROIs on Duke cases). Our current pipeline crops around the Duke tumour box, so it sits in the **tumour-only** regime. A realistic honest AUC for tumour-only ALNM is roughly 0.65–0.75.

## B. Recurrence, distant recurrence and survival

| Paper | n (events) | Target | Input / method | Validation | AUC / C-index (95% CI) |
|---|---|---|---|---|---|
| **Mazurowski MA et al. 2015, Eur J Radiol**, doi:10.1016/j.ejrad.2015.07.012 | 275, single institution (Duke; likely overlaps the TCIA cohort, unverified) | RFS | semi-automatic enhancement-dynamics feature vs background parenchyma, Cox adjusted for grade, size, age, race, menopause | none (association) | p = 0.024 for the feature (abstract only) |
| **Mazurowski MA et al. 2019, J Magn Reson Imaging**, doi:10.1002/jmri.26648 | 892 (Duke; same author group and size as the TCIA release). Event count not stated in the text we could search | DRFS | 529 algorithmic features; 20 selected on 446 development cases | **independent test set** of 446 | single features on test: SER partial tumour volume **C = 0.768 (0.679–0.856)**, major axis length 0.742 (0.650–0.834). Univariate C per feature, not a multivariable model |
| **Long M et al. 2026, Radiat Oncol**, doi:10.1186/s13014-026-02868-z | train 504 (95 rec.), **Duke test 267 (27 rec.)** | RFS (5-year) | radiomics Rad-score (clustering) + clinical nomogram; risk groups by "best cut-off" | **external test on Duke** | nomogram AUC 0.752 (0.698–0.807) train vs **0.611 (0.495–0.727) Duke**. KM split on Duke p = 0.048 |
| **Fan M et al. 2026, Insights Imaging**, doi:10.1186/s13244-026-02284-7 | Duke NAC 292 (41 rec.); I-SPY1 180; NACT-Pilot 61 | recurrence (binary), pCR, TNM downstaging | random-forest multitask radiomics on DCE-MRI | inner validation on Duke; external I-SPY1 / NACT-Pilot for survival stratification only | recurrence AUC 0.905 on inner validation (binary label, no censoring). External: Cox association only (OS p < 0.001, RFS p = 0.004). Uses post-NAC TNM change, which is not a pre-treatment target |
| **Hadidchi R et al. 2026, Eur Radiol**, doi:10.1007/s00330-025-12208-6 | Duke 877 + 37 external; 456 NHG2 | grade (NHG1 vs 3), then RFS in NHG2 | CNN on DCE-MRI | train/test + small external (for grade only) | grade AUC 0.82 test; DRG2+ adj. HR 2.39 (1.29–4.45); Cox C rises from **0.68 to 0.73** when the DL class is added (same cohort) |
| **Zhu Y et al. 2026, Breast Cancer Res Treat**, doi:10.1007/s10549-026-07941-5 | Duke 922 + I-SPY2 152 | OS, RFS, pCR | automated BPE quantification | association; I-SPY2 for pCR | BPE adj. HR for OS 0.58 (0.34–0.99); **not associated with RFS** (HR 0.85, 0.59–1.23) |
| **Mohebbi A et al. 2026, J Imaging Inform Med**, doi:10.1007/s10278-025-01500-y | Duke 922 (90 rec., 62 deaths) | 2/3/5/8-year survival and recurrence | Cox + logistic on clinical, pathology and radiologist MRI variables | bootstrap / LOO internal only | optimism-adjusted AUC: 5-year recurrence 0.696 (0.664–0.727), 3-year 0.769; 5-year survival 0.741 (abstract only; predictor timing not checked) |
| **Acquaah-Mensah GK et al. 2025, Cancers**, doi:10.3390/cancers17172912 | Duke, age ≤50, Black/White, 346 (e.g. 29 rec. among 347 in one table) | recurrence (binary) | precomputed Duke radiomics + RF/AdaBoost etc. | 10-fold CV **after SMOTE** (29 events become 319) | reported classifier metrics mostly 0.83–0.96 (metric type per column not checked). **Not credible**: synthetic minority samples leak across folds |
| **Addasi R et al. 2026, Front Oncol**, doi:10.3389/fonc.2026.1732495 | Duke 922 (87 rec., 62 deaths) | OS, recurrence by race | clinical Cox only (no imaging) | none | clinical multivariable OS model not better than null (LR test p = 0.359). Useful as a Duke descriptive table |
| Park H et al. 2018, Clin Cancer Res, doi:10.1158/1078-0432.ccr-17-3783 | 294 (single centre) | DFS | elastic-net Rad-score; nomogram with MRI + clinical | random 194/100 split | nomogram C 0.76 (0.74–0.77); clinical 0.72; **Rad-score alone 0.67** (abstract only). Cut-off chosen by ROC on training |
| Chitalia RD et al. 2020, Clin Cancer Res, doi:10.1158/1078-0432.ccr-18-4067 | 95 (10-year follow-up) + 163 TCIA (I-SPY1) | 10-year RFS | SER-map heterogeneity phenotypes (unsupervised clustering) | phenotypes reproduced on TCIA; outcome model on discovery set | added prognostic value C = 0.73 |
| Yu Y et al. 2020, JAMA Netw Open (see A) | 1,214 | 3-year DFS | radiomics + random-forest Cox | random 7:3 split | radiomics 3-year DFS AUC 0.81 dev / **0.73** val. KM HR 0.04 (cut-off driven) |
| Yu Y et al. 2023, Breast Cancer Res, doi:10.1186/s13058-023-01688-3 | 1,113 (multicentre) | RFS | radiomics → DeepSurv ("RDeepNet") | validation 171, testing 244 | 3-year RFS AUC 0.91 val / 0.94 test. Implausibly high for pre-treatment imaging; treat with caution |
| Yu Y et al. 2026, NPJ Breast Cancer, doi:10.1038/s41523-026-00991-4 | 1,120 (train 459, ext 661) | DFS | multimodal DL (DCE + DWI + clinical text, DCCA) | **external cohort** | C 0.742 train / **0.735 (0.667–0.803)** external |
| Li Y et al. 2026, Technol Cancer Res Treat, doi:10.1177/15330338261473041 | 428 (2 centres) | RFS | intratumoural heterogeneity score + random survival forest | random validation 86 + "independent" test 86 | C 0.826 val / 0.814 test (abstract only) |
| Gong X et al. 2026, BMC Med Imaging, doi:10.1186/s12880-026-02774-6 | 428 + external 196 | 3-year RFS | DL + radiomics on mpMRI | internal 129 + **external 196** | DLR 0.82 / 0.83 internal → **0.67 (0.55–0.80) external**; DL alone 0.65 external |
| Rabinovici-Cohen S et al. 2022, Cancers, doi:10.3390/cancers14163848 | 1,738 NAC (Institut Curie) | 5-year recurrence | clinical + IHC + mpMRI, classical ML + DL | holdout | multimodal AUC **0.75 (0.70–0.80)** on holdout |

## C. Tumour size, T stage and multifocality (short)

- **T stage is defined by tumour size**, and in Duke the size fields are themselves MRI measurements or radiologist reads (unverified for each field; check the workbook data dictionary). Predicting T1/T2 from the same MRI is therefore mostly a measurement task, and a segmentation-derived diameter should solve it almost trivially. It is not a meaningful "AI prediction" target. Salehzehi 2025 reports only 70–72% accuracy for 4-class T on Duke, against a 48.5% majority class (T2), with a heavy graph model. That shows how weak an end-to-end classifier can look on a task that a ruler solves.
- **Multifocality / multicentricity** in Duke comes from the MRI report, so predicting it from the MRI is circular. It is useful as a covariate or as a stratifier, not as a target.
- **M stage**: only about 25–29 M1 patients (about 3%), with many Mx. Not learnable.
- **N stage beyond N0/N+** (N1 vs N2–3): Wang & Gong report 0.835 on a single Duke split, but with N2–3 at about 90 patients the CI must be wide (not reported).

## Duke cohort papers (summary)

1. **ALNM:** Wang & Gong 2025 (Duke-only, test AUC 0.854 combined), Dai 2025 (Duke as external: 0.789), Cai 2026 (Duke internal 0.869, other externals 0.76–0.84), Salehzehi 2025 (accuracy only), Hong 2024 (Duke for prognosis only).
2. **Recurrence / survival:** Mazurowski 2019 (DRFS, held-out half, single-feature C up to 0.77: the most honest Duke imaging result), Long 2026 (Duke as external test: **0.611**), Fan 2026 (NAC subset, binary recurrence), Hadidchi 2026 (C 0.68→0.73 with DL grade), Zhu 2026 (BPE: OS yes, RFS no), Mohebbi 2026 (clinical + MRI variables, internal 5-year recurrence AUC about 0.70), Acquaah-Mensah 2025 (leaky).
3. **Event counts stated:** 87 recurrences / 62 deaths (Addasi), 90 / 62 (Mohebbi), 41 in the NAC subset (Fan), 27 in the upfront-surgery subset (Long).
4. None of these uses patient-grouped nested CV with a pre-registered time-to-event metric on the whole Duke cohort, and none uses a foundation model. We found no paper applying an MRI foundation model to ALNM or survival on Duke.

## Systematic reviews and meta-analyses

| Review | Scope | Pooled result |
|---|---|---|
| Kiani I et al. 2026, Eur Radiol, doi:10.1007/s00330-026-12682-6 | DL + handcrafted radiomics, MRI and US, ALNM; 41 studies to Nov 2024 | internal AUC 0.84; **external AUC 0.82** (sens 0.78, spec 0.74); LR+ 3.0 / LR− 0.33, "limited standalone utility"; intra+peritumoral 0.81 vs intratumoral 0.75 (abstract only) |
| Lee CF et al. 2025, Cancer Imaging, doi:10.1186/s40644-025-00863-3 | DL on breast MRI for ALNM; 10 studies | sens 0.76, spec 0.81, SROC AUC **0.788** |
| Dong F et al. 2024, PLoS One, doi:10.1371/journal.pone.0314653 | DCE-MRI radiomics for ALNM/SLNM; 24 studies, 5,588 patients | AUC 0.90 (0.87–0.92), high heterogeneity (I² 75–83%); includes Chinese-language databases and unvalidated models |
| Chen C et al. 2021, Insights Imaging, doi:10.1186/s13244-021-01034-1 | ML-based MRI for ALNM; 14 studies, 2,247 patients | validation AUC **0.80 (0.76–0.83)** |
| Le Boulc'h M et al. 2021, J Clin Med, doi:10.3390/jcm10071543 | radiologist imaging for axillary staging (US/MRI/PET); 62 studies | MRI sens 83%, spec 85%. The baseline a model must beat |
| Lu D et al. 2023, Front Oncol, doi:10.3389/fonc.2023.1173090 | radiomics models for DFS; 13 studies, 5,014 patients | radiomics C 0.763 train → **0.702 (0.637–0.774) validation**; combined models 0.840 validation (higher than training, which suggests selective reporting) |
| Song N et al. 2025, J Transl Med, doi:10.1186/s12967-025-07341-1 | MRI prognostic signatures with biological correlates; 16 studies | median RQS 12.5; **high risk of bias** by QUAPAS |
| Corti C et al. 2022, Cancer Treat Rev, doi:10.1016/j.ctrv.2022.102410 | AI for breast cancer treatment outcomes; 64 studies | calibration unreported in 63/64; high PROBAST risk of bias in 72% |
| Zhao S et al. 2024, Eur Radiol, doi:10.1007/s00330-024-10612-y | peritumoral MRI features and prognosis; 24 studies | peritumoral oedema OR 2.83 for nodal metastasis. Supports peritumoral context for ALNM |

## Takeaways for our project

1. **ALNM (N0 vs N+) is the most feasible alternative target on Duke.** It has about 369 positives out of 898 with known N status (41%), so class balance is good. Even within our 257-patient Oncotype subset there should be tens of node-positive patients (to be counted). Pooled honest external AUC in the literature is about 0.78–0.82, mostly from models that **see the axilla**. Tumour-only models sit at about 0.69–0.81. The only Duke external test we found gave 0.789 with tumour+ALN ROIs. For a tumour-box-cropped model under nested CV we should expect **about 0.65–0.75**. Two experiments are worth running: tumour box only, and a wider field that includes the ipsilateral low axilla.
2. **Check the definition of the N label.** Clinical (imaging- or exam-based) N contains a radiologist's read of the same MRI, while pathological N is the real target. Use pathological N if the workbook has it. Exclude MRI-read "lymphadenopathy" fields and M stage from the tabular branch, because Wang & Gong's combined model includes both and they partly encode the target.
3. **Recurrence and survival on Duke are severely event-limited.** The whole cohort has about 87–90 recurrences and 62 deaths, and homogeneous subsets have 27–41. Our Oncotype subset likely has fewer than 25 recurrences. With about 25 events, the 95% CI of a C-index is roughly ±0.10, so only a very strong signal could be distinguished from chance. Image-only survival is **not feasible as a primary endpoint on the 257-patient subset**. At most it is an exploratory secondary endpoint on the full cohort (all 922, with NAC status as a stratifier).
4. **Honest performance for imaging prognosis is modest.** Single MRI features on the Duke held-out half reached C about 0.74–0.77 (Mazurowski 2019; univariate, so optimistic as a model estimate). An external nomogram fell to 0.611 when tested on Duke (Long 2026). Radiomics-only DFS models pool to C about 0.70 in validation, and DL models with real external validation give 0.65–0.74. Clinical stage, size and nodes usually carry most of the signal, so any imaging claim must be **added value over a clinical Cox model** (ΔC with CI), as Hadidchi 2026 does (0.68→0.73).
5. **Survival-modelling pitfalls seen in this literature, to avoid:**
   - **Binary recurrence labels that ignore censoring and follow-up time** (Fan 2026, Acquaah-Mensah 2025). Use Cox, DeepSurv-style partial likelihood, or discrete-time models, and report Harrell's / Uno's C plus time-dependent AUC at fixed horizons (for example 3 and 5 years). Follow-up is short: median about 3.9 years.
   - **Outcome-optimised cut-offs** for Kaplan-Meier splits (Park 2018, Long 2026 "best cut-off"; huge HRs such as 0.04 in Yu 2020 and 20.7–31.5 in Hong 2024). Fix the cut-off on training folds, or report continuous C instead.
   - **Post-treatment predictors**: pCR, surgery type, adjuvant radiotherapy and chemotherapy, and post-NAC TNM change are not available at pre-treatment MRI. Keep them out of the tabular branch, or use them only as stratifiers. NAC and upfront-surgery patients have different risk, so stratify or restrict.
   - **SMOTE or feature selection before the CV split** (Acquaah-Mensah 2025). Our nested patient-grouped CV already prevents this. Keep resampling inside the training fold.
   - **Time origin**: check what Duke "days to recurrence" counts from (diagnosis vs MRI vs surgery), handle death without recurrence (competing risk, or a composite RFS endpoint), and exclude M1-at-presentation patients from recurrence analyses.
   - **Random splits of pooled multicentre data reported as "validation"** (Yu 2020, Li 2026). Only centre-held-out or truly external tests (Gong 2026: 0.83 → 0.67) show the real drop.
6. **T stage, size and multifocality are not useful new targets.** They are measurements or MRI reads that a segmentation solves directly. They are useful as tabular covariates (size from our own masks) and as sanity checks that the image branch learns anything at all: an image branch that cannot predict tumour size from a crop is broken.
7. **Suggested order:** (a) pathological N0 vs N+ on the full Duke cohort and on the Oncotype subset, tumour-only vs axilla-included; (b) exploratory RFS/DRFS on the full cohort with a clinical Cox baseline and the image score as added covariate, reported as ΔC with bootstrap CI; (c) no survival claims from the 257-patient subset alone.

## Sources consulted via web search (unverified beyond what is cited above)
- [PMC9405765 (Rabinovici-Cohen 2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9405765)
- [Duke Scholars record pub1302383](https://scholars.duke.edu/individual/pub1302383) (led to Mazurowski 2019 DRFS, which was then verified through Europe PMC and NCBI)
- [SAGE record for Li Y 2026](https://journals.sagepub.com/doi/10.1177/15330338261473041)
