# TCGA Breast Radiogenomics (TCIA analysis result) and TCGA-BRCA MRI

Status: **inventory, offline code and design, 2026-12-22.** The non-image files were downloaded and analysed on
the workstation. No image was downloaded or converted on this PC, so the DICOM→NIfTI path (phase splitting
included) has been tested **only on synthetic DICOM**. Real-image conversion is planned on Helios
(`prepare_tcga_breast.slurm`). The job script has been checked with the fake Slurm/Python only. It has not run
on Helios yet.

Code: `src/mribreast/prepare/tcga_breast.py`, `prepare_tcga_breast.slurm`. Tests:
`tests/unit/test_prepare_tcga_breast.py` and `tests/slurm/test_prepare_tcga_breast.sh`. Local data (git-ignored):
`data/external/tcga_breast_radiogenomics/` (`MANIFEST.csv` lists every file with its source URL, licence,
sha256, size and date).

---

## 1. What it is

An analysis result published on TCIA by the TCGA Breast Phenotype Research Group (UChicago, MSKCC, MD Anderson,
UPMC, UNC and others). It covers the breast DCE-MRI of the **TCGA-BRCA** image collection. The group restricted it
to GE 1.5 T scanners and to patients with gene-expression data. Their published cohort has **84 patients** from
four sites: MSKCC 9, Mayo 5, UPMC 46 and Roswell Park 24. TCIA lists **91 imaged patients** and **91 lesion
segmentations** for it.

It provides:

* **Computer-extracted MRI phenotypes (CEIP).** UChicago V2010 workstation, 36 features per lesion: kinetics,
  enhancement variance, GLCM texture, morphology, margin and size. They were computed from a semi-automatic 3D
  lesion segmentation.
* **Lesion segmentations.** One UChicago `.les` file per lesion (91 files): a cuboid box plus a binary mask.
* **Radiologist reads.** 3 of 10 TCGA radiologists per patient scored BI-RADS-style features (108 patients,
  324 reads). Each read includes the annotated series UID and the endpoints of the longest diameter.
* **Research multigene assays.** For 100 patients: PAM50 call, ROR-S and ROR-P, a research re-implementation of
  the 21-gene recurrence score (`GHI_RS`), and MammaPrint (NKI70). All were computed by UNC (Perou lab) from TCGA
  RNA expression. **None of them is a clinical assay result.**
* **Clinical data.** A 2012 TCIA extract of the TCGA clinical data (334 patients).
* **Original images.** A TCIA manifest and digest of the 91 patients: 104 studies, 1,129 series, 114,323
  images, 36.4 GB. These include CAD-derived series and 4 MG series.

Papers that used it include Li 2016 npj Breast Cancer (receptor and subtype prediction), Li 2016 Radiology
(research Oncotype, MammaPrint and PAM50 ROR; see `docs/article/related-work.md` [L16]), Burnside 2016 Cancer
(stage), Zhu 2015 Sci Rep and Guo 2015 JMI.

## 2. Licence and citation

* Analysis result: **CC BY 3.0**, TCIA data citation required:
  Morris E, Burnside E, Whitman G, et al. *Using Computer-extracted Image Phenotypes from Tumors on Breast MRI to
  Predict Stage* [Data set]. TCIA 2014. doi:10.7937/K9/TCIA.2014.8SIPIY6G.
* Images: TCGA-BRCA collection, CC BY 3.0, doi:10.7937/K9/TCIA.2016.AB2NAZRP. Also cite TCIA (Clark et al.,
  J Digit Imaging 2013).
* GDC clinical supplement (BCR Biotab): **open-access tier** of the NCI GDC; cite TCGA. No controlled-access file
  was fetched.
* Cite the papers listed in §1 when their features or assays are used (Li 2016 Radiology for the research RS).

## 3. Inventory (downloaded 2026-12-22)

Local root: `data/external/tcga_breast_radiogenomics/`, about 5 MB in total. Nothing was written to `E:`
except the empty folder `E:/mribreast_external/tcga_breast_radiogenomics/`.

| File | Source | Bytes | Content |
|---|---|---|---|
| `raw/tcga-breast-radiologist-reads.xls` | TCIA wp-content | 227,328 | 324 reads × 26 columns (108 patients × 3 readers); BI-RADS-style features, `MEASUREMENTS` (mm), `POINTS`, `SERIES_UID`, `IMAGE_UID` |
| `raw/TCGA_Segmented_Lesions_UofC.zip` | TCIA | 105,181 | 91 `.les` (89 lesion 1, 2 lesion 2; 7 from DCE sequence `S2`) |
| `raw/TCGA-Run-2014_91cases_features_UChicago-V2010-MRI-Workstation.xls` | TCIA | 74,752 | 91 lesions × 36 CEIP features, no missing cells |
| `raw/Perou-TCGA-BRCA-MRIsPAM50GHI21NKI70-MAILED.xlsx` | TCIA | 28,391 | 100 patients: PAM50, ROR-S/P, GHI_RS (score + 3 groups), MammaPrint, centroid correlations |
| `raw/brca-clinicalforwiki.xls` | TCIA | 160,768 | 334 patients × 25 columns (ER/PR, HER2 IHC level, AJCC T/N/M/stage, histology, age, menopause) |
| `raw/doiJNLP-I50pw3Gc.tcia` | TCIA | 73,615 | 1,129 series UIDs (download manifest) |
| `raw/doiJNLP-I50pw3G-nbia-digest.xlsx` | TCIA | 199,872 | series digest: patient, study, series, description, protocol, manufacturer/model, image count, size |
| `gdc/nationwidechildrens.org_clinical_patient_brca.txt` | GDC open | 1,700,943 | 1,097 TCGA-BRCA patients: receptors incl. `her2_fish_status`, pathological pT/pN, histology, menopause, neoadjuvant history |
| `gdc/…follow_up_v1.5/v2.1/v4.0_brca.txt`, `…nte_brca.txt` | GDC open | 682,097 | follow-up and new tumour events (not used yet) |
| `gdc/gdc_files_listing.json` | GDC API | 5,675 | listing of the BCR Biotab files |
| `nbia_getSeries_TCGA-BRCA.json` | NBIA REST | 1,755,754 | all 2,041 TCGA-BRCA series (137 MR patients) |
| `tcga_dce_manifest.csv`, `tables/*.csv` | derived (this repo) | ~150 k | DCE series manifest, labels, CEIP features, lesion boxes, read consensus |

`nationwidechildrens.org_clinical_drug_brca.txt` (drug data) failed to download because the connection was
reset twice. It is not needed for the targets below.

**Not available anywhere in the open data:** Nottingham grade (TCGA has no grade field), Ki-67, the clinical
Oncotype DX RS, and pCR (TCGA patients are treatment-naive at surgery: 90/91 have
`history_neoadjuvant_treatment = No`). Survival is also unusable here: all 91 are `Alive` in the patient file,
and the follow-up files are not analysed.

### 3.1 Images (from the digest and the NBIA API; nothing downloaded)

| Scope | Patients | Studies | Series | GB |
|---|---|---|---|---|
| Analysis result, all series | 91 | 103 MR (+1 MG) | 1,125 MR | 36.3 |
| Analysis result, selected pre-treatment DCE series (`tcga-breast-manifest`) | 91 | 91 | 287 | **16.1** |
| Whole TCGA-BRCA collection, MR | 137 | — | 1,858 | 87.7 |
| Whole collection, selected DCE series (study rule without reads) | 134 | 134 | 395 | 31.4 |

The selected DCE series per site (`dce_role`: `pre`/`post`/`multiphase`/`unnamed`):

| Site (TSS) | Institution | Patients | Series | GB | Typical DCE storage |
|---|---|---|---|---|---|
| BH | UPMC | 46 | 108 | 12.36 | axial `Ax Vibrant MULTIPHASE` (≈290–644 images: pre + 4–5 posts in **one** series) plus sagittal `Sag Vibrant Pre`/`+C` |
| E2 | Roswell Park | 31 | 66 | 2.34 | sagittal `SAG 3D (PRE-CONTRAST)` (~128 images) plus `SAG 3D (POST-CONTRAST)` (~384 = 3 posts in one series), probably **bilateral** sagittal |
| AO | MSKCC | 9 | 103 | 0.73 | unilateral sagittal series **without a description**, one per phase per breast (45/51 images), or `Bind(…)`/`T1 Sagittal pre/post fat sat` |
| AR | Mayo | 5 | 10 | 0.67 | `VIBRANT` (352–464 images, multiphase) and `sag 3d/pre`/`post` |

Every one of the 91 studies is GE (SIGNA EXCITE 82, SIGNA HDx/HDxt 9). The analysis result states 1.5 T for all.
The digest has no field-strength column, so check it in the DICOM headers on Helios (TC-D-TCGA-09).

## 4. Analysis of the tables

### 4.1 Patient sets and overlap

| Set | Patients |
|---|---|
| Analysis-result images (digest) | 91 |
| Radiologist reads (TCGA-BRCA) | 108 (all 91 imaged patients included; every one has an annotated DCE series, which picks the study) |
| CEIP features / `.les` segmentations | 91 / 91 (= imaged patients) |
| Research assays (PAM50, RS, MammaPrint) | 100, of which **84** are imaged (= the published cohort) |
| TCIA clinical file / GDC clinical | 334 / 1,097, both cover all 91 |
| Imaged patients with 2 MR studies | 12 (the reads pick one) |

### 4.2 Labels for the 91 imaged patients (`tables/tcga_labels.csv`, target ids of `multi-target-design.md`)

Receptors: GDC `*_status_by_ihc`, and HER2 by FISH when present, else IHC 3+ = positive, 0/1+ = negative,
2+ without FISH = missing. The TCIA clinical file is the fallback. Nodes and T are **pathological** (AJCC pN/pT).

| target | n labelled | positive | negative | missing |
|---|---|---|---|---|
| `er_pos` | 91 | 77 | 14 | 0 |
| `pr_pos` | 91 | 72 | 19 | 0 |
| `hr_pos` | 91 | 78 | 13 | 0 |
| `her2_pos` | 90 | 18 | 72 | 1 |
| `tn` | 91 | 11 | 80 | 0 |
| `luminal_a` (receptor-defined HR+/HER2−, as Duke) | 90 | 61 | 29 | 1 |
| `er_pos_her2_neg` (eligibility) | 90 | 60 | 30 | 1 |
| `node_pos` (pN0 incl. i+ vs pN1mi+) | 90 | 44 | 46 | 1 |
| `t_stage_2plus` | 91 | 53 | 38 | 0 |
| `age_ge50` | 91 | 56 | 35 | 0 |
| `postmeno` | 87 | 48 | 39 | 4 |
| `lobular` | 91 | 11 | 80 | 0 |
| `pam50_luma` (PAM50 LumA vs rest) | 84 | 55 | 29 | 7 |
| `pam50_basal` | 84 | 10 | 74 | 7 |
| `mammaprint_high` (research NKI70 "Bad") | 84 | 14 | 70 | 7 |
| `research_rs_top_tercile_erpos` | 56 | 20 | 36 | 35 |

Other aggregates:

* PAM50 in the 84 imaged patients: LumA 55, LumB 10, Basal 10, Her2 5, Normal 4.
* Age 29–82, median 53.
* By site, ER+/n: BH 42/46, E2 24/31, AO 7/9, AR 4/5. TN by site: 4, 5, 1, 1.
* HER2 source for the 91: FISH positive 7 and negative 25; FISH not evaluated or missing in 56, where IHC
  decides (3+ 7, 2+ 22, 1+ 18, 0 5).
* GDC pN: N0 46, N1 34, N2 6, N3 4, NX 1.

### 4.3 The research recurrence score is not the clinical Oncotype RS

This is the key finding for the Oncotype target.

* In the 100 assay patients, `GHI_RS Score` is capped to 0–100. 31 patients sit at exactly 100 and 7 at 0. The
  3-group call is High 74, Intermediate 8 and Low 18. Its cut-offs are the clinical ones (<18 / 18–30 / ≥31):
  the cross-tab is exact.
* In the eligible population (ER+/HER2−, n = 56 with a score), 38/56 = **68 % have RS > 30**, and 30 PAM50-LumA
  tumours are "High". In clinical Oncotype cohorts (TAILORx, and Duke: 22/261 > 31) about 10–15 % are high. The
  research score is therefore **miscalibrated in absolute terms**. It is an RNA-microarray re-implementation of
  the 21-gene algorithm without the GHI RT-PCR normalisation, so values are only meaningful as a ranking.
* Consequence: `rs18`, `rs3`, `rs25_erpos` and `rs_age` **cannot be evaluated on TCGA**. Applying the 18/25
  thresholds to this score would label two thirds of ER+ tumours as high risk. At most a rank-based check is
  possible: Spearman ρ between the model's predicted Duke-RS probability and the research RS, or AUC for the
  top tercile (`research_rs_top_tercile_erpos`; the tercile is cut within TCGA ER+/HER2−). With n = 56
  (20 positive), that check is exploratory only. Wen 2026 (preprint) reports 123 TCGA cases with an "Oncotype"
  label. That label must come from a similar RNA-derived score, so its 0.80 external AUC is not comparable with
  clinical RS.

### 4.4 Feature families and match with the Duke 529 features

CEIP families: kinetics K1–K7 (7, K7 = SER), enhancement variance E1–E4 (4), GLCM texture T1–T14 (14),
morphology G1–G3 (3), margin M1–M3 (3), size S1–S5 (5). The table compares them with the column names of the
Duke `Imaging_Features.xlsx` (headers only were read):

| UChicago CEIP | Nearest Duke column(s) | Match |
|---|---|---|
| K1 max enhancement, K2 time to peak, K3 uptake rate, K4 washout rate | `Max_Enhancement_from_char_curv`, `Time_to_Peak_from_char_curv`, `Uptake_rate_from_char_curv`, `Washout_rate_from_char_curv` | same concept (characteristic kinetic curve); different software, segmentation and normalisation |
| K5 curve shape index, K6 E1 (early enhancement), K7 SER | `Peak_SER_tumor`, `SER_*` volumes (no curve-shape index) | partial (SER defined voxel-wise in Duke) |
| E1–E4 enhancement-variance max, time to peak, increase/decrease rate | `Maximum_variance_of_enhancement_Tumor`, `Peak_location_of_enhancement_variance_dynamics_Tumor`, `Enhancement_variance_increasing/decreasing_rate_Tumor` | same names (Chen 2007 definitions); likely the closest pairs |
| T1–T14 GLCM (contrast, correlation, entropy, energy, homogeneity, IMC1/2, sum avg/var/entropy, variance, diff entropy/variance, MCC) | `Contrast_Tumor`, `Correlation1/2_Tumor`, `Energy_Tumor`, `Entropy_Tumor`, `Homogeneity1/2_Tumor`, `Sum_avg/variance/entropy_Tumor`, `Diff_entropy_Tumor`, `Sum_of_squares_variance_Tumor`; IMC only on maps | names match for about 11/14; quantisation, image (first post-contrast vs maps) and offsets differ |
| M1 margin sharpness, M2 its variance, M3 vRGH | `Margin_Gradient_Tumor`, `Variance_of_Margin_Gradient_Tumor`, `Variance_of_RGH_values_Tumor` | same concept |
| S1 volume, S5 max diameter, S2 effective diameter, S3 surface, G3 surface/volume | `Volume_cu_mm_Tumor`, `TumorMajorAxisLength_mm`; no surface terms | volume and diameter only |
| G1 sphericity, G2 irregularity | `Median_solidity_Tumor` (no sphericity) | no direct match |

About 25 of the 36 CEIP features have a **namesake** in Duke, but none is the same implementation. A Duke model
trained on the 529 features **cannot be applied** to the CEIP table. Feature-level transfer would need the same
extractor on both cohorts: our own radiomics, or the MRI-CORE embeddings computed identically on both.

### 4.5 Radiologist reads (108 patients, 3 readers each; consensus = strict majority)

* Side: Left 56, Right 48, not applicable 4.
* Dominant finding: mass 103, non-mass 4.
* Shape: irregular 66, round-oval 38.
* Margin: irregular 62, spiculated 32, circumscribed 8.
* Internal enhancement: heterogeneous 58, homogeneous 38, no majority 7.
* FGT: scattered 42, heterogeneous 42, extreme 13, fatty 9.
* BPE: mild 44, minimal 26, moderate 21, marked 5, no majority 11.
* Longest diameter: median 21.8 mm (IQR 18.4–28.3).

### 4.6 Lesion boxes (`.les`)

Box extent in voxels, median (IQR):

* y: 36 (27–42)
* x: 35 (29–46)
* z: 8 (7–11) slices
* Mask: 2,428 voxels (1,363–5,239)

The header is six little-endian uint16 values `(y0, x0, z0, y1, x1, z1)`, inclusive. The mask is int8 in MATLAB
column-major order. The coordinate base (0 or 1) and which DCE series the coordinates refer to (the annotated
sequence; `S2` = second DCE sequence) are **not documented**. They must be checked on the images
(TC-D-TCGA-07; commands in §5.3).

## 5. Design: adding TCGA to the workflow

### 5.1 Role

The cohort is used **only for external validation (test-only)**. With 91 patients, training on it would add
little and would cost the only independent test set. Models are trained on Duke (all ~922 patients, master split,
`multi-target-design.md` §3.1), frozen, then applied once to TCGA.

| Target (TargetSpec id) | TCGA label | Use | Why |
|---|---|---|---|
| `er_pos`, `hr_pos` | GDC IHC | **primary external check of the positive control** | same definition as Duke (IHC pos/neg); few negatives (14 / 13), so the CI is wide |
| `tn` | ER−/PR−/HER2− | secondary | 11 events: report with CI only |
| `luminal_a` | receptor-defined HR+/HER2− | secondary | Duke "Mol Subtype" is receptor-based, so keep the TCGA definition receptor-based; PAM50 LumA (`pam50_luma`) is an extra exploratory check of intrinsic vs surrogate subtype |
| `her2_pos` | FISH, else IHC 3+ / 0–1+ | **negative control** | Duke borderline (2) is excluded; TCGA 2+ without FISH is excluded the same way |
| `node_pos` | AJCC pN | secondary | pathological; Duke's N field must be verified to be pathological too (design gate in `multi-target-design.md` §2.4) |
| `t_stage_2plus`, `age_ge50` | pT, age | sanity | checks that the image pipeline transfers at all |
| `rs18`, `rs3`, `rs25_erpos`, `rs_age` | — | **not evaluable** | research RS is not the clinical RS (§4.3) |
| `rs_rank_tcga` (new, exploratory) | research RS within ER+/HER2− | rank check only | Spearman ρ of the Duke-RS model score vs research RS, n = 56 |
| `grade3*`, `ki67_high`, `pcr_*`, survival | — | not available | no grade, no NAT, no events |

### 5.2 Images: series selection, phases, harmonisation

* **Study.** One per patient: the study holding the series annotated by the TCGA radiologists (all 91
  patients), else the earliest study with DCE.
* **Series roles** (`classify_series`):
  * `subtraction`: scanner subtraction descriptions `(a/b/c)-(d/e/f)`. Never used.
  * `other`: CAD (`CAD~`), sub, MIP, reformat, localizer, calibration, T2/STIR/DWI/IDEAL, non-fat-sat T1,
    `PJN`, derived/MOCO.
  * `pre`: descriptions with pre / pre-contrast.
  * `post`: post / +C / post-contrast.
  * `multiphase`: names like VIBRANT, Bind, BRAVA, or unknown T1-like names.
  * `unnamed`: empty description (MSKCC).

  The headers decide the content of `multiphase` and `unnamed` series.
* **Phases** (`group_phases`). The first key that splits a series into groups with unique slice positions is
  used: `TemporalPositionIdentifier`, then `TriggerTime`, then `AcquisitionTime`, then `ContentTime`. If none
  works, `InstanceNumber` chunks of equal size are used, after checking that positions are unique. Phases are
  ordered by time. Each phase is converted by `dicom_to_nifti.convert_series` with full UID and geometry
  verification. Its key is `<SeriesUID>.p<j>`, or the plain series UID for single-phase series.
* **Bilateral sagittal series.** A gap along the slice normal larger than 3× the median step splits the series
  into slabs. Each slab gets `.s<m>` and a side (`L`/`R` from the LPS x sign).
* **Study ordering** (`order_study_phases`):
  1. Keep the tumour side, taken from the reads `BREAST_SIDE` consensus.
  2. Keep the geometry group (shape, orientation, side) that contains a pre or multiphase phase and has the most
     phases. For UPMC, the axial multiphase beats the delayed sagittal `+C`.
  3. A dedicated `pre` series goes first; the rest follow by acquisition time.

  `study_status` flags `missing_pre_contrast`, `insufficient_phases` and `no_time`.
* **Output for the cohort loader.**
  * `tcga_study_table.csv` (`patient_id, study_id, series_uids` pre→post `|`-joined, `n_phases`,
    `phase_times_s`, plane, side, shape, spacing, site, manufacturer, model).
  * `tcga_metadata_general.csv` with `Phase Index`, so `profile=general, phase_order=explicit` reads TCGA
    exactly like Duke. `image_root` = the NIfTI folder on Helios.
* **Harmonisation with Duke.** Duke is axial, bilateral, pre + 3–4 posts, GE and Siemens, 1.5 T and 3 T. TCGA is
  GE 1.5 T, axial at UPMC and AR, and **sagittal, often unilateral** at E2 and AO, with 3–5 posts and different
  temporal resolution. Proposals:
  1. Use **box-crop inputs only** (`box_mode=roi_crop`, already the design decision). A lesion crop resampled to
     the training grid is orientation-agnostic once the crop is reoriented to RAS. Add an explicit reorientation
     check (TC-D-TCGA-08).
  2. Use **pre + first post** (+ optionally the second post) only. Map phases by time after injection, not by
     index: post 1 is the first phase with t > 0. Record the delay. Duke's first post is about 1–2 min.
  3. Use per-volume percentile normalisation, as `mricore_embed` already does. Do no histogram matching to Duke
     (it would use test data in preprocessing).
  4. Report AUC within site (UPMC n = 46 alone) and by plane (axial vs sagittal) as a stability check.

### 5.3 Boxes and masks (TCGA has no Duke annotation boxes)

Three sources, in order of preference:

1. **UChicago `.les` boxes and masks** (91 patients, expert-checked segmentations). Map `(y, x, z)` to our
   `(column, row, slice)` box convention after checking base and axis order on the images (TC-D-TCGA-07). They
   can also feed `mask_provider=local_files` (mask NIfTI written onto the annotated series' grid).
2. **Radiologist reads `POINTS` + `IMAGE_UID`**: 3 readers × longest-diameter endpoints on one slice. This
   gives an in-plane box (diameter ± margin) and a slice. The z-extent is estimated from the diameter, or taken
   from the `.les` file.
3. **MRI-CORE/SAM box-prompted segmentation** (`prepare-data segment-mri-core`), prompted with box 1 or 2, for a
   mask on the selected phase grid.

The box must be transferred from the annotated series to the selected phase. When both come from the same
multiphase series this is the identity. Otherwise it goes through world (LPS) coordinates using the NIfTI
affines.

**Commands (2026-12-23, tested on synthetic files only, never on the real ones):**

* `python -m mribreast prepare-data tcga-les-check --lesions_zip <zip> --phase_records <csv> --out_dir <dir>` tries eight
  conventions, named `base<0|1>-<yx|xy>-<up|down>` (first index, order of the in-plane axes, slice order). For each it
  compares the contrast enhancement inside the mask with that in a shell around it. It writes `les_check.csv` (case by
  convention), `report.json`, `check_audit.csv` and overlay PNGs. A convention counts as supported only when it beats every
  other one in at least 70 % of at least 10 cases; otherwise the report says `unresolved`. Mirrored in-plane axes are not
  tried, so look at the overlays before choosing.
* `python -m mribreast prepare-data tcga-les-convert ... --check_report <report.json> --convention <name> --out_dir <dir>`
  writes the masks and `mask_manifest.csv` for `TCGA_MASK_MANIFEST`. The convention has no default. One that the report does
  not support needs `--accept_unsupported "<reason>"`, which is stored in `conversion.json`.
* Both commands place a mask on the image as published and then turn it to LPS with the image. The original axes come from
  `reorient_report.csv`; `report.json` counts them under `original_axes`. If that report is lost, the sagittal and RAS
  images would be read in the wrong axes, so do not delete it (fixed 2026-12-24; before, the masks were placed directly on
  the turned image).
* Only lesion 1 drawn on the first DCE sequence is converted. `S2` files and second lesions are left out and listed in the
  audit.

### 5.4 Label mapping and leakage notes

* The label table never contains `oncotype_score`, and the research RS is not mapped to any `rs*` id.
* TCGA patients are disjoint from Duke by construction (different institutions and IDs). Still add a check that
  no `study_id`/`series_uid` overlaps the Duke digest.
* **Nothing is tuned on TCGA:** no threshold, no checkpoint selection, no fusion α, no normalisation statistics.
  Decision thresholds come from Duke's threshold split. Report AUC (threshold-free) plus sensitivity and
  specificity at the Duke threshold.
* The CEIP features and the segmentations used tumour delineations made by the TCGA group. Using them as boxes is
  fine (Duke boxes are also expert-drawn), but they must not be used as predictors.
* MRI-CORE was pre-trained on Duke Health MRI. Whether TCGA images were included is not documented (to be checked
  in the MRI-CORE paper before the pilot is called "external").
* ER/PR/HER2, PAM50 and the research assays come from the surgical specimen and RNA. They are post-image facts,
  so they are labels only. The `post_biopsy` policy may use receptors as predictors only for non-receptor
  targets.

### 5.5 Helios commands (job script checked with fakes only)

Copy the non-image inputs (about 1 MB) from the workstation first:

```bash
rsync -a data/external/tcga_breast_radiogenomics/raw data/external/tcga_breast_radiogenomics/gdc \
  helios:<project root>/data/external/tcga_breast_radiogenomics/
cd <project root>
DRY_RUN=1 bash prepare_tcga_breast.slurm submit      # print the 4 sbatch commands
LIMIT=2 bash prepare_tcga_breast.slurm submit        # smoke: 2 patients (manifest -> download -> convert -> tables)
bash prepare_tcga_breast.slurm submit                # 91 patients, 287 series, ~16 GB DICOM
# if compute nodes have no outbound HTTPS (not verified), run the download on the login node in tmux:
STAGE=download bash prepare_tcga_breast.slurm        # resumable; then resubmit convert/tables:
sbatch --array=0-15 --export=ALL,STAGE=convert prepare_tcga_breast.slurm
sbatch --export=ALL,STAGE=tables prepare_tcga_breast.slurm
```

Outputs, under `OUT_ROOT` (default `$SCRATCH/external/tcga_breast_radiogenomics`):

* `tcga_dce_manifest.csv`
* `dicom/<SeriesUID>/` (atomic, `.download.json` markers)
* `nifti/<phase_key>.nii.gz` + `nifti/_conversion/*.json`
* `nifti/_phases/tcga_phases.<k>of<n>.csv`
* `tables/` (labels, features, boxes, reads, `tcga_phases.csv`, `tcga_study_table.csv`,
  `tcga_metadata_general.csv`)

`FULL_COLLECTION=1` lists all 137 TCGA-BRCA MR patients through the API (needs internet, ~31 GB DCE). The script sets
no account or partition (coordinator change, 2026-12-22; empty = Slurm's default). The job needs no GPU: pass
`ACCOUNT=`/`PARTITION=` (or `sbatch -A/-p`) for the CPU grant Helios accepts.

**Coordinator wiring (not done here, coordinator-owned files):**

* `src/mribreast/prepare/cli.py`, in `build_parser()` after `mricore_embed.add_parser(sub)`, add:
  `from mribreast.prepare import tcga_breast; tcga_breast.add_parser(sub)`. Then the commands are also
  available as `python -m mribreast prepare-data tcga-breast-{manifest,download,convert,tables}`. Until then:
  `python -m mribreast.prepare.tcga_breast <command>`.
* `pyproject.toml` `[project.optional-dependencies] prepare`: add `"xlrd>=2.0"`. The analysis-result `.xls` files
  need it. pydicom and nibabel are already there.
* `docs/slurm.md`, one line under the segmentation section: "**TCGA-BRCA external cohort:**
  `bash prepare_tcga_breast.slurm submit` queues manifest → download → convert array → tables (CPU only; see
  `docs/datasets/tcga-breast-radiogenomics.md` §5.5)."
* `tests/unit/test_controller_bash.py::test_launchers_are_thin_and_lf`: add `ROOT / "prepare_tcga_breast.slurm"`
  to the LF list. It uses LF today; the Bash suite already runs via `tests/slurm/test_*.sh`.

## 6. Verification plan: is the dataset useful, and does it fit our tests?

### 6.1 Sample size and power (two-sided α = 0.05, Hanley–McNeil)

| target | pos/neg | plausible AUC | 95 % CI half-width | smallest AUC detectable vs 0.5 (80 % power) |
|---|---|---|---|---|
| `er_pos` | 77/14 | 0.68 | ±0.14 | 0.72 |
| `hr_pos` | 78/13 | 0.68 | ±0.14 | 0.73 |
| `her2_pos` | 18/72 | 0.55 | ±0.15 | 0.71 |
| `tn` | 11/80 | 0.70 | ±0.18 | 0.76 |
| `luminal_a` | 61/29 | 0.67 | ±0.11 | 0.68 |
| `node_pos` | 44/46 | 0.68 | ±0.11 | 0.67 |
| `t_stage_2plus` | 53/38 | 0.75 | ±0.10 | 0.67 |
| `age_ge50` | 56/35 | 0.75 | ±0.10 | 0.67 |
| `pam50_luma` | 55/29 | 0.67 | ±0.12 | 0.68 |
| `research_rs_top_tercile_erpos` | 20/36 | 0.65 | ±0.16 | 0.72 |

Reading: TCGA can **confirm** a strong transferable signal (AUC ≳ 0.70 for nodes, Luminal A, T and age). It
cannot confirm the expected receptor AUCs of 0.62–0.70 (ER has 14 negatives). It is a **plausibility and
transport check, not a precise estimate.** Adding the 43 non-radiogenomics TCGA-BRCA MR patients
(`FULL_COLLECTION=1`) would add mostly non-GE, other-site scans with the GDC labels. That helps ER and nodes
(about +40 %), at the cost of heterogeneity.

### 6.2 Label-definition match with Duke

| Check | Duke | TCGA | Action |
|---|---|---|---|
| ER/PR | IHC pos/neg (code 0/1) | IHC status (GDC) | equal; record the positivity threshold if `er_positivity_scale_used` varies (≥1 % vs ≥10 %) |
| HER2 | 0/1, borderline 2 excluded | FISH, else IHC; 2+ without FISH excluded | equal in spirit; count the 2+ exclusions (22 IHC 2+ in the 91, most resolved by FISH) |
| Subtype | receptor-based "Mol Subtype" | receptor-based plus PAM50 | use the receptor-based definition for the primary check |
| Nodes | `Staging(Nodes)` (pathological or clinical: **to verify**) | AJCC pN | only if Duke N is pathological (W0 inventory) |
| RS | clinical Oncotype DX | research RNA RS | **no match** (§4.3) |
| T stage | `Staging(Tumor Size)` | AJCC pT | equal (both pathological T, AJCC 7th edition) |

### 6.3 Acquisition compatibility

Compare per study, from the DICOM headers on Helios (field strength, TR/TE/flip angle, matrix, voxel size,
plane, number of posts, temporal spacing, fat saturation) with the Duke clinical-table scanner columns. Report
distributions side by side. A study is "Duke-compatible" when:

* it is 1.5 T (or 3 T) GE,
* it has a pre phase plus at least 2 posts,
* the first post is ≤ 150 s after the pre,
* in-plane spacing is ≤ 1 mm,
* slice spacing is ≤ 3 mm.

Report results on all studies and on the compatible subset.

### 6.4 Pilot experiment (cheap, before any CNN transfer)

1. Run `prepare_tcga_breast.slurm` (smoke with `LIMIT=2`, then all 91). Inspect 5 overlays of the `.les`
   box on the selected phase.
2. Compute **MRI-CORE frozen embeddings** for TCGA with exactly the Duke `mricore_embed` settings (phase 1 =
   first post, ROI pool from the `.les` box, `max_slices=16`). This needs a small adapter: a box table in the
   annotation-box format.
3. Train an L2 logistic **linear probe** (R2 in the design) on **all Duke patients** for `er_pos`, `tn`,
   `luminal_a`, `node_pos`, `t_stage_2plus` and `age_ge50`. Tune C with inner CV on Duke only. Freeze the model.
   Score TCGA once.
4. Report:
   * TCGA AUC with bootstrap CI;
   * the Duke nested-CV AUC of the same probe;
   * the difference;
   * calibration slope and intercept on TCGA;
   * a permutation null (probe trained on permuted Duke labels, 20×).
5. Same, as a comparator, with the clinical-only model (age, menopause) and with a model using only box size.
   This detects transfer that is explained by size alone.

### 6.5 Go / no-go

* **Go (use TCGA as the external cohort in the paper and the W2/W3 campaigns):**
  * the conversion yields ≥ 75/91 `ok` studies with pre + ≥ 2 posts and a verified box;
  * `age_ge50` or `t_stage_2plus` transfers with TCGA AUC ≥ 0.65 (sanity: the pipeline transports);
  * the `er_pos` or `luminal_a` probe has a TCGA AUC whose 95 % CI overlaps the Duke CV CI and whose point
    estimate is > 0.55;
  * `her2_pos` ≤ 0.60 (negative control holds).
* **Conditional go:** the sanity targets transfer but receptors do not. Then report TCGA as a transport and
  harmonisation check only, not as a validation of receptor or RS claims.
* **No-go:**
  * fewer than 60 usable studies;
  * the box mapping cannot be verified on ≥ 90 % of the cases checked visually;
  * or the sanity targets fail on TCGA while they pass on Duke (acquisition mismatch dominates). Then drop TCGA
    and use I-SPY/MAMA-MIA for HR/HER2 external checks.
* Independent of all this: **no Oncotype external validation on TCGA** (§4.3).

### 6.6 Proposed tests

| ID | Where | Given / when / then | Status |
|---|---|---|---|
| TC-D-TCGA-01 | `test_prepare_tcga_breast.py` | series descriptions of all four sites map to the documented roles (CAD/sub/MIP/subtraction excluded, empty description = `unnamed`) | **passes** (33 cases) |
| TC-D-TCGA-02 | same | study selection: the annotated study wins; else earliest with DCE; patients without DCE are dropped | **passes** |
| TC-D-TCGA-03 | same | phase splitting by TemporalPositionIdentifier / TriggerTime / AcquisitionTime / instance chunks; impossible splits raise; bilateral sagittal slabs get L/R | **passes** |
| TC-D-TCGA-04 | same | synthetic multiphase DICOM → `<uid>.p<j>.nii.gz` with the right voxels per phase, sidecars, resume; study order pre → posts with relative times | **passes** |
| TC-D-TCGA-05 | same | study ordering keeps one geometry and the tumour side; metadata with `Phase Index`; `missing_pre_contrast` excluded | **passes** |
| TC-D-TCGA-06 | same | label rules: GDC before wiki, HER2 FISH > IHC, 2+ → NaN, pN0(i+) negative, N1mi positive, NX NaN, composite TN/LumA/HR; no `oncotype_score`/`rs*` column; RS tercile only in ER+/HER2− | **passes** |
| TC-D-TCGA-07 | Helios, manual + script | `.les` box drawn on the annotated series for 10 patients: lesion visible inside; determines base (0/1) and axis order; same for reads `POINTS` | to run |
| TC-D-TCGA-08 | unit (to add with the adapter) | box transfer annotated series → selected phase via affines; sagittal crop reoriented to RAS equals the axial crop of the same synthetic lesion | to write |
| TC-D-TCGA-09 | Helios | header audit: field strength, manufacturer, TR/TE/FA, posts, temporal spacing per study; compatibility table vs Duke (§6.3) | to run |
| TC-D-TCGA-10 | unit | `tcga_metadata_general.csv` + study table load through `DukeCohortSource` profile `general` (`phase_order=explicit`) with a TCGA label table, no Duke ids overlap | to write (needs a TCGA label-source adapter, coordinator) |
| TC-D-TCGA-11 | pilot | MRI-CORE probe trained on Duke, scored once on TCGA; permutation null; go/no-go of §6.5 | to run |
| TC-D-TCGA-12 | `test_prepare_tcga_breast.py` | importing the module pulls in no pydicom/torch/requests/xlrd and has no cluster path; listing client uses the injected HTTP getter | **passes** |
| TC-D-TCGA-13 | `tests/slurm/test_prepare_tcga_breast.sh` | submit chain (afterok/afterany, arrays, account/partition, logs, no Python on the login node); stage argv, sharding, LIMIT, FULL_COLLECTION; venv built once | **passes** (9 checks) |

## 7. What was run and verified here

* Downloaded all non-image files of the analysis result, the open GDC clinical supplements and the NBIA series
  listing (`MANIFEST.csv`, sha256 recorded).
* Ran `tcga-breast-manifest` on the real digest: 91 patients, 91 studies, 287 DCE series, 16.1 GB.
* Ran `tcga-breast-tables` on the real files: the label, feature, box and read tables used in §4.
* Not run on real data: download, conversion and phase splitting. No image was downloaded, per the user
  instruction; those steps run on Helios. The phase rules in §5.2 are derived from series descriptions and image
  counts only and must be confirmed by TC-D-TCGA-09. In particular, E2's sagittal series are assumed to be
  bilateral slabs, and at MSKCC the unnamed per-phase series are assumed to carry acquisition times.

## 8. Acquisition on Helios with the common flow (2026-12-22)

Run with `prepare_external.slurm` (`docs/slurm.md` "External cohorts"; contract
`docs/datasets/external-contract.md`). Fake-Slurm and unit tested only; not yet run on Helios.

* **Non-image files** (`configs/datasets/tcga_breast.files.csv`, all sha256-checked, so nothing has to be copied
  from the workstation any more): the six analysis-result files read by `tcga-breast-manifest`/`-tables` (digest,
  reads, `.les` zip, CEIP features, PAM50/RS assays, TCIA clinical extract) from TCIA `wp-content`, and the GDC
  open-access `clinical_patient_brca.txt` from the GDC data API by file UUID (immutable; `auth=gdc`, no token).
  Not fetched (unused): the `.tcia` manifest, follow-up/NTE files, the GDC listing and the full-collection NBIA
  listing.
* **Selection** (`configs/datasets/tcga_breast.selection.csv`): the 91 digest patients, the annotated study, DCE
  roles `pre|post|multiphase|unnamed` = 287 series, 16.1 GB (re-derived 2026-12-22). The 43 other TCGA-BRCA MR
  patients (`FULL_COLLECTION=1` of the old script) are not selected. Note: at UPMC both the axial multiphase and the
  sagittal pre/+C series are downloaded, because which geometry wins is decided only after reading the headers
  (`order_study_phases`); `external-check` then lists the sagittal NIfTI as used (same series).
* **`cohort.csv` coding:** `er`, `pr`, `her2`, `hr_pos` from `tcga_labels.csv` (GDC IHC, FISH for HER2);
  `subtype` from receptors; `rs_research` = `GHI_RS Score` (research RNA score, **not** Oncotype, §4.3); `pcr` and
  `grade` empty (not available); `phase_count`/`series_uids` from `tcga_study_table.csv`; studies with
  `study_status != ok` are excluded with that reason in `cohort_audit.csv`. **No `masks_manifest.csv` yet:** the
  `.les` coordinate base and series are unverified (TC-D-TCGA-07), so `mask_available = 0`. The pooled study takes its TCGA
  masks from `tcga-les-convert` (§5.3) instead.
