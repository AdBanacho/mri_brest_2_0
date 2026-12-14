**Table 5 Comparison with prior studies predicting the Oncotype DX recurrence score (RS) from breast MRI**

| study | cohort | RS threshold | MRI input and method | validation | reported AUC (95% CI) |
|---|---|---|---|---|---|
| Wan 2016 (Sci Rep) | 96, 2 sites (41 high; intermediate RS excluded) | < 18 vs > 30 | one 2D slice; 176 kinetic, texture and shape features; SFFS + LDA | repeated 2-fold CV; features selected on all data | 0.87 (0.78–0.96) |
| Li 2016 (Radiology)‡ | 84, TCGA/TCIA (research-version RS) | good vs poor prognosis | computer-extracted tumour phenotypes; regression | not stated in abstract | 0.76 (SE 0.06) |
| Saha 2018 (J Cancer Res Clin Oncol)† | 261, **Duke** | < 18 / 18–30 / ≥ 31 | DCE; box → fuzzy-C-means mask; 529 features; LR | one patient-level hold-out | high vs rest 0.77 (0.56–0.98); **low vs rest 0.51** |
| Ha 2019 (JMRI)† | 134 | < 18 vs ≥ 18 | 2D CNN on 32×32 slices | 5-fold CV; grouping by patient not stated | 0.92 |
| Romeo 2023 (Cancers)† | 248, **Duke** | age-dependent (> 16 / > 26) | 1st post-contrast; PyRadiomics; L2-LR | hold-out 166 / 82 | 0.66 (no CI) |
| Chiacchiaretta 2023 (J Digit Imaging)† | 62 | > 25 | tumour + peritumoral features; PLS | nested LOOCV | 0.76 |
| Arefan 2024 (Radiology)† | 127 + 60 | ≤ 25 vs > 25 | background parenchymal enhancement + tumour radiomics | temporal hold-out | 0.94 → 0.79 (temporal) |
| Chen Y 2026 (Insights Imaging)† | 452 + 230 **Duke** external | < 26 vs ≥ 26 | last DCE phase; automatic segmentation; habitat + radiomics; SVM | internal split + Duke external | 0.86 → 0.82 (Duke) |
| Park 2026 (Bioengineering) | 312, 2 centres (dev 168 / 29 high; external 144 / 8 high) | > 25 | 2nd post-contrast subtraction; manual 3D mask; habitat heterogeneity (iTED) + clinical; LASSO + LR | 5-fold CV + external; features selected on all development data | external: combined 0.889 (0.745–0.977); clinical alone 0.819 |
| Wen 2026 (preprint)† | 324 incl. **Duke** + 123 TCGA external | ≥ 18 | DCE; 2.5D tri-planar DL + radiomics + clinical; LR fusion | 5-fold CV + external | fusion 0.800 (0.722–0.872); DL alone 0.686 |
| **This study** | **257, Duke (98 high)** | **≤ 18 vs > 18** | **4 DCE phases, 3D DenseNet121 + clinical/radiomics XGBoost; late fusion α = 0.5** | **patient-grouped 5-fold CV; checkpoint and threshold on inner patients; no external** | **fused 0.52 (0.44–0.59); MRI 0.49 (0.42–0.56); clinical only 0.57 (0.49–0.64)** |

AUCs at different RS thresholds and from different validation designs are not directly comparable; ≤ 18 vs > 18 (and low vs rest) is the hardest task reported. Numbers are as reported by each paper (`docs/article/related-work.md`). † From abstracts and a literature-search summary (Europe PMC, 2026-11-27): check against the full text before submission. ‡ Abstract only; full text not retrieved. Zhang 2025 (Breast Cancer Res) is not listed: its endpoint is recurrence, with Oncotype available for 59 patients only. CV, cross-validation; LOOCV, leave-one-out CV; LR, logistic regression; LDA, linear discriminant analysis; SFFS, sequential floating forward selection; PLS, partial least squares; SVM, support vector machine; DL, deep learning.
