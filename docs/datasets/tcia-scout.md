# TCIA dataset scout: breast MRI sources beyond Duke

Status: **survey only, 2026-12-22.** No code, config or test was changed. Nothing in this file has been run through
the pipeline. Counts marked *(table)* come from the public clinical tables downloaded on 2026-12-22 (see
`data/external/tcia_scout/MANIFEST.csv`). Counts marked *(NBIA)* come from the NBIA REST API
(`getCollectionValues`, `getSeries?Collection=…`, 2026-12-22). Counts marked *(page)* come from the TCIA website API
(`/api/v1/collections/`, `/api/v1/analysis-results/`, `/api/v1/downloads/<id>`). Anything else is marked
**unverified**.

Scope: other agents cover TCGA-BRCA / TCGA Breast Radiogenomics, I-SPY2 and MAMA-MIA (ISPY1, ISPY2, Duke,
NACT-Pilot). Those appear below for completeness only.

Image policy: **no images or masks were downloaded on this PC.** Images are fetched only on Helios. The only things
downloaded here are five clinical tables and data dictionaries (5.3 MB in total, under
`data/external/tcia_scout/`, which is git-ignored by `/data/`).

---

## 1. How the search was done

* NBIA `getCollectionValues` lists 161 public collections. Every collection whose site metadata mentions breast was
  checked, plus EA1141, which is not tagged as breast.
* The TCIA site API returned 241 collections and 60 analysis results (`X-WP-Total`). Each one with "breast" in its
  location, type, title or abstract was reviewed, and its download records were fetched for sizes, licences and file
  URLs.
* A web search for new breast MRI collections from 2025 and 2026 found no new TCIA collection. It found only
  MAMA-MIA (Sci Data 2025, doi:10.1038/s41597-025-04707-4), BreastDCEDL (arXiv 2506.12190; its ISPY2 part is now the
  TCIA analysis result `BreastDCEDL_ISPY2`) and a 2026 PhysioNet whole-breast mask derivative of MAMA-MIA. All three
  are covered by other agents.
* **Restricted collections:** none of the breast MRI collections found is restricted. Every download record checked
  is `download_access = Public`. CMB-BRCA clinical and genomic data sit in dbGaP or the Biobank catalogue, which are
  controlled access. Nothing was requested from them.

---

## 2. Ranked candidate table

Score (0–10) = usefulness for our targets × feasibility, judged by hand. Effort covers work in our pipeline (S < 1 wk,
M 1–3 wk, L > 3 wk). Size is the full image collection *(NBIA FileSize sum)* unless stated.

| # | Collection (DOI) | n | Pre-treatment DCE? | Labels | Masks / boxes | Size | Licence | Best use for us | Effort | Score |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **ACRIN-6698** (10.7937/tcia.kk02-6d95) | 385 pts; 385 with T0 *(table)* | **yes**: T0 before NAC, DCE + DWI + T2, multi-vendor 1.5/3T, 10 sites | HR/HER2 4-group 324, SBR grade 328, pCR 261 (84 pCR), MRI longest diameter, lesion type *(table)* | DWI whole-tumour DICOM SEG (≈380 T0), I-SPY2 "VOLSER" analysis masks (FTV, unilateral crop) as SEG | 842 GB total; earliest study per patient ≈ 298 GB (all series) | CC BY 4.0 | **External validation** of hr_pos, her2_pos, TN, grade3, pCR (leave-collection-out) | M | **8** (falls to 5 if MAMA-MIA/I-SPY2 already includes these patients, see card) |
| 2 | **Advanced-MRI-Breast-Lesions** (10.7937/C7X1-YN57) | 632 sessions; clinical data for 200 *(table)* | mostly (index cancers referred for extent of disease); 23/200 referred post-NAT and must be excluded | malignant vs benign (145/145 lesions), histology, grade, ER/PR/HER2 (SII or %), **Ki-67** *(table)* | radiologist-delineated, thresholded DICOM SEG ROI for **99** patients *(NBIA)*; slice position per lesion in the table | 645.6 GB total; DCE "AX Sen Vibrant MultiPhase" alone 192.9 GB | CC BY 4.0 | **Small external test** for ER/HR, Ki-67, grade; benign-vs-malignant sanity target | M | **6** |
| 3 | **ACRIN-Contralateral-Breast-MR** (ACRIN 6667; 10.7937/Q1EE-J082) | 984 pts imaged; 1,007 in forms | yes: MRI soon after diagnosis of a unilateral cancer (before treatment: **unverified**). **Whether the index breast is in the field of view is unverified**, since many series are unilateral sagittal | index histology: 750 invasive, **ILC 109, mixed ductal/lobular 49**, DCIS-only 208; menopause, HRT; contralateral cancer outcome 30/969 | none for the index tumour; MRI findings form (location, size, BI-RADS) for **contralateral** findings | 199.6 GB | CC BY 4.0 | **External set for lobular histology** (only if index breast imaged); contralateral-cancer negative-domain set | L | **5** |
| 4 | **BREAST-DIAGNOSIS** (10.7937/K9/TCIA.2015.SDNRQXXR) | 88 pts *(NBIA)*; 51 in clinical sheet | partly; Philips 1.5T "BLISS" DCE | ER/PR/HER2 21, Ki-67 16, **Oncotype 11 (5 > 18, 3 > 25)**, histology (18 invasive, 4 lobular, 6 DCIS, 9 benign) *(table)* | key slice + approximate X-Y centre in the sheet (point, not box) | 60.9 GB | CC BY 3.0 (page; 429/523 NBIA series carry no licence tag) | qualitative Oncotype / receptor sanity cases only; **too small for any AUC** | S | **3** |
| 5 | **EA1141** (10.7937/2BAS-HR33) | 500 screened women (957 MR studies) | screening abbreviated MRI (1 pre + 1–2 post), not a cancer cohort | 83 MRI-detected lesions → **7 invasive, 2 DCIS**; BI-RADS, density, BPE, BCSC risk *(table)* | lesion clock-face location only | 2.82 TB total; MR part 367.1 GB | CC BY 4.0 | domain-shift / BPE / density probes; source of normal breasts for self-supervision. **Not for our targets** | M | **2** |
| 6 | QIN-BREAST (10.7937/K9/TCIA.2016.21JUEBH0) | 68 | yes (t1 before NAC), Philips 3T research DCE + DWI + T1 maps | treatment response table (pCR counts not checked) | none | 11.4 GB (MR 6.3 GB) | CC BY 3.0 | tiny pCR check; protocol unlike Duke | M | 2 |
| 7 | CMB-BRCA (10.7937/dx22-8j71) | 50 (MR in a subset; 379 MR series, many body MRI) | mixed, longitudinal, metastatic biobank | clinical in dbGaP / Biobank (**controlled**) | none | 78.9 GB (MR+SEG 23.1 GB) | CC BY 4.0 (images) | none now | L | 1 |
| 8 | QIN-BREAST-02 (10.7937/TCIA.2019.4cfm06rr) | 13 | yes, research protocol | clinical sheet | none | 4.2 GB | CC BY 4.0 / 3.0 | none | – | 1 |
| 9 | QIN Breast DCE-MRI (10.7937/k9/tcia.2014.a2n1ixox) | 10 | yes (V1), Siemens TWIST | pCR 3 / non-pCR 7 (page) | none | 15.9 GB | CC BY 3.0 | none | – | 1 |
| 10 | RIDER Breast MRI (10.7937/K9/TCIA.2015.H1SXNUXL) | 5 | DWI test-retest | none | none | 0.4 GB | CC BY 3.0 | none | – | 0 |
| – | *Covered elsewhere:* Duke-Breast-Cancer-MRI (current cohort; also 0.4 GB NRRD breast/FGT/vessel masks and density assessments), ISPY1 (222) + ISPY1-Tumor-SEG-Radiomics (163 STV masks + radiomics), ISPY2 (719 / 985 incl. 6698) + BreastDCEDL_ISPY2 (982), Breast-MRI-NACT-Pilot (64), TCGA-BRCA (139) + TCGA-Breast-Radiogenomics (84) + LuminalB-Breast-MR-Enhancement (48), DICOM-SR-Breast-Clinical (structured clinical SR for TCGA-BRCA, BREAST-DIAGNOSIS, ISPY1, NACT-Pilot), MAMA-MIA (1,506) | | | | | | | | | |
| – | *Not MRI:* ACRIN-FLT-Breast (PET/CT), CBIS-DDSM, CMMD, CDD-CESM, Breast-Cancer-Screening-DBT, VICTRE, TOMPEI-CMMD (mammography); Breast-Lesions-USG (US); CPTAC-BRCA, HER2-tumor-ROIs, Post-NAT-BRCA, SLN-Breast, HistologyHSI-BC-Recurrence, AURORA (pathology / omics); Mouse-Mammary (mouse) | | | | | | | | | |

**No TCIA dataset other than Duke and BREAST-DIAGNOSIS (n = 11) carries Oncotype or MammaPrint.** No dataset in this
list has survival with enough events except the ones covered elsewhere (ISPY1 RFS/OS, NACT-Pilot RFS). Node status
is not available as a clean pre-treatment label in any of the top 5.

---

## 3. Helios image fetch and reuse of `prepare/nbia.py` + `prepare/dicom_to_nifti.py`

Facts about the code (read 2026-12-22):
* `nbia.RestNbiaClient` and `download_studies(..., collection=...)` are collection-agnostic and work for any public
  collection without a token. Study selection (`read_nbia_metadata`, `read_outcome_patients`, `select_study_uids`) is
  Duke-specific: it uses the Duke digest and the Oncotype column. Every new collection needs its own selector
  (patient list → T0 study UIDs → wanted series).
* `dicom_to_nifti.inspect_series` raises `GeometryError("duplicate slice positions (multi-phase …)")` when one series
  holds several phases. Duke stores one phase per series. Most other collections store **all DCE phases in one
  series**, so they need a phase splitter (group by `TemporalPositionIdentifier`, `TriggerTime` or
  `AcquisitionTime`) before conversion.
* The repo has **no DICOM SEG reader** (no highdicom or `SegmentSequence` code under `src/`).

| Dataset | Images to fetch on Helios (minimum useful subset) | nbia.py | dicom_to_nifti.py | Special handling |
|---|---|---|---|---|
| ACRIN-6698 | T0 study only. All T0 series ≈ **298 GB**. DCE + SEG only is smaller; the exact figure is **unverified** because series filtering by description is needed | reusable with a new selector (T0 = earliest study; `ACRIN-6698-<id>` patient IDs) | **no as-is**: `dynVIEWS_1+6` / `multiPhase` DCE series are multi-phase | phase splitter; DICOM SEG reader for VOLSER/DWI masks (VOLSER masks are on a **unilateral cropped** grid, so registration back to the full FOV must be checked); vendor mix GE/Siemens/Philips; Philips enhanced multi-frame DICOM possible (**unverified**) |
| Advanced-MRI-Breast-Lesions | `AX Sen Vibrant MultiPhase` (non-registered) for the 200 clinical patients ≈ **61 GB** (192.9 GB × 200/632, estimate); SEG 0.66 GB | reusable with a new selector (one study per patient) | **no as-is**: the 5 phases are in one series | phase splitter; DICOM SEG reader (labels `tumor1…`, `benign1…`, ordered as in the table); skip the "Registered" duplicates and TRAM maps |
| ACRIN-Contralateral-Breast-MR | 199.6 GB (all). A pilot of 50 patients is ≈ 10 GB to check whether the index breast is imaged | reusable with a new selector | **partly**: per-phase series exist at some sites, but many protocols are sagittal unilateral or multi-phase | phase splitter; per-site series-description map (25+ protocol names); laterality check |
| BREAST-DIAGNOSIS | 60.9 GB (all); the cancers with labels are ≈ 21 patients | reusable with a new selector | **probably no**: `AX BLISS_AUTO` holds several dynamics (**unverified**) | phase splitter; licence tag missing on 429 series in NBIA |
| EA1141 | MR only, **367 GB** (exclude 2.4 TB of DBT/MG) | reusable with modality=MR filter | **no as-is** for `dynaVIEWS` / `eTHRIVE` multi-phase | phase splitter; abbreviated protocol (1–2 post phases) |

---

## 4. Detailed cards (top 5)

### 4.1 ACRIN-6698 (rank 1)

* **What:** a DWI sub-study of I-SPY2, run at 10 sites from 2012 to 2015. MRI at T0 (pre-NAC), T1, T2 and T3, with
  DCE + 4-b-value DWI + T2. CC BY 4.0. Cite the TCIA collection DOI 10.7937/tcia.kk02-6d95 and the trial papers
  listed on the page.
* **Table** *(Full-Collection-Ancillary-Patient-Information-file.xlsx, 385 rows)*: T0 is present for 385/385. The
  primary-aim cohort is 242. The BMMR2 challenge split is 117 train / 74 test. T0 DWI QC passed in 362. Age and race
  are present. Lesion type: multiple masses 190, single mass 145, NME 46.
  * `hrher4g`: HR+/HER2− 147, TN 89, HR+/HER2+ 55, HR−/HER2+ 33, missing 61. This gives HR+ 202 / HR− 122 and
    HER2+ 88 / HER2− 236.
  * `SBRgrade`: III 209, II 108, I 11, missing 57.
  * `pcr`: pCR 84, non-pCR 177, unknown 124. pCR by subtype: HR−/HER2+ 19/27, TN 31/81, HR+/HER2+ 19/45,
    HR+/HER2− 15/108.
* **Overlap risk:** ACRIN-6698 patients are I-SPY2 patients. Their TCIA IDs (`ACRIN-6698-<id>`) do not overlap with
  the 719 `ISPY2-<id>` IDs, but the TCIA "ISPY2 Cohort 1 incl. ACRIN-6698" manifest has 985 patients, and MAMA-MIA
  ISPY2 (980) and BreastDCEDL_ISPY2 (982) are probably built from it. Probably a **duplicate of the I-SPY2 agent's
  data** (**unverified**). Deduplicate with the `I-SPY 2 Research ID` column before counting it as a separate cohort.
* **Fit:** HR, HER2 and grade definitions (SBR grade ≈ Nottingham) match Duke's pathology-report labels closely.
  pCR in I-SPY2 is ypT0/is ypN0, which allows residual DCIS. Duke's pCR coding has categories for DCIS-only and
  LCIS-only, so the two must be harmonised.
* **Plug-in:** add a `CohortSource` for ACRIN-6698 T0 (or reuse the I-SPY2/MAMA-MIA source if overlap is confirmed)
  and a target map: `hr_pos` from `hrher4g`, `her2_pos`, `tn`, `grade3` from `SBRgrade`, `pcr`. Masks: VOLSER FTV
  SEG → `mask_provider=local_files` manifest, or MRI-CORE segmentation with boxes derived from the masks. Split:
  `leave_collection_out` (design V4), with Duke as training and ACRIN-6698 held out.
* **Power:** at a true AUC of 0.70, the 95 % CI half-width is ±0.056 for HR and for grade3, ±0.068 for HER2 and
  ±0.071 for pCR (Hanley–McNeil). That is enough to separate 0.70 from 0.60.

### 4.2 Advanced-MRI-Breast-Lesions (rank 2)

* **What:** a single-institution, retrospective dataset from 2018 to 2021, all GE 1.5T. It has a 5-time-point DCE
  (1 pre + 4 post), T2, delayed post-contrast series (20–28 min) and TRAM maps. All 632 patients have one session
  each *(NBIA)*. CC BY 4.0. DOI 10.7937/C7X1-YN57.
* **Table** *(clinical xlsx, 200 patients; −1 = missing)*: referral reason is extent of known disease 80, high-risk
  follow-up 70, work-up 26, **post-NAT 23**. There are 290 lesions (145 malignant, 145 benign), and 111 patients
  have ≥ 1 malignant lesion. Excluding post-NAT referrals leaves **89 index tumours**. Their labels, harmonised by
  me with a heuristic (SII > 0.5 or % ≥ 1 counts as positive):
  * ER: 59 positive / 18 negative / 12 missing. HR: 59 / 18. HER2: 16 / 57 / 16 missing.
  * Ki-67 ≥ 20 %: 34 high / 31 low / 24 missing. "Intermediate" (16–30 %) was left out because it is ambiguous.
  * Grade: 1: 7, 2: 36, 3: 21, ranges 9, missing 16.
  * Histology: IDC (± DCIS) 68, ILC (± LCIS) 7, DCIS-only 6.
* **Annotations:** DICOM SEG "ROI" for 99 patients. These were drawn by hand by a radiologist and then thresholded on
  the subtraction images. The table gives each lesion's slice position.
* **Fit:** receptor reporting changed over time (SII scale vs %), so ER at the 1 % cutoff cannot always be recovered.
  Ki-67 categories (low < 15, intermediate 16–30, high > 30) do not match Duke's Ki-67 coding (Ki-67 is not in the
  Duke public workbook per `alternative-targets-proposal.md`). It is single-vendor GE 1.5T, like most of Duke.
* **Power:** at AUC 0.70, the 95 % CI half-width is ±0.13 for ER, ±0.16 for HER2, ±0.13 for Ki-67 and ±0.14 for
  grade3. That is only enough to detect gross failure, not to estimate performance precisely.
* **Plug-in:** add a `CohortSource` over the 89–111 patients with a malignant index lesion, with boxes from the SEG
  bounding box (where present) or from the table slice position plus MRI-CORE segmentation. Targets: `er_pos`,
  `hr_pos`, `her2_pos`, `grade3`, plus a new exploratory `ki67_high`. Its only role is external test.

### 4.3 ACRIN-Contralateral-Breast-MR / ACRIN 6667 (rank 3)

* **What:** a 2003–2004 trial at 25+ sites of contralateral-breast MRI in women with a recently diagnosed unilateral
  cancer. 984 patients are imaged (872 with one study). Vendors: GE 5,287 series, Siemens 3,601, Philips 801,
  others. CC BY 4.0. DOI 10.7937/Q1EE-J082.
* **Tables** *(zip: 16 ACRIN forms + dictionaries)*: the on-study form I1 has the index-cancer histology for 1,007
  patients. Invasive 750: IDC 578, **ILC 109**, mixed ductal/lobular 49, tubular 16, mucinous 18. In situ: DCIS 415
  (208 DCIS-only), LCIS 36. Menopausal status is complete. The dictionaries contain **no receptor, grade, Ki-67 or
  node fields** (grep for estrogen/progesterone/HER2/grade found only HRT and contralateral-lesion pathology). The
  MRI form M3 describes contralateral findings.
* **Main risk:** the trial aimed at the contralateral breast. Many series are unilateral sagittal (`LT SAG SPGR
  POST`, `RT SAG SPGR POST`). It is **unverified** whether the index cancer is inside the FOV in most patients, and
  no box or location is given for the index tumour.
* **Use:** if a 50-patient pilot shows the index breast is imaged in ≥ 60 % of patients, this becomes the only
  sizeable external set for **lobular vs ductal** (ILC 109 vs IDC 578 → ±0.058 at AUC 0.70). Otherwise it is only
  a negative-domain or contralateral-detection set.

### 4.4 BREAST-DIAGNOSIS (rank 4)

* **What:** 88 patients (high-risk normals, DCIS, fibroids, lobular carcinomas) on a Philips 1.5T. Protocol is T2,
  STIR and "BLISS" DCE. Also mammograms of specimens and some PET/CT. CC BY 3.0. DOI 10.7937/K9/TCIA.2015.SDNRQXXR.
* **Table** *(transposed sheet, 51 cases)*: ER/PR/HER2 for 21, Ki-67 (text) for 16, **Oncotype score for 11** (5 > 18,
  3 > 25), E-cadherin for 3. Histology: 18 invasive (4 lobular), 6 DCIS, 9 benign. Each case has an MRI BI-RADS score,
  a key slice and an approximate X-Y centre.
* **Use:** case-level qualitative checks of the Oncotype model (11 cases). No metric is meaningful (AUC CI ±0.33).
  The structured version of the same clinical data is in the DICOM-SR-Breast-Clinical analysis result.

### 4.5 EA1141 (rank 5)

* **What:** an ECOG-ACRIN randomised trial of abbreviated MRI vs DBT in women with dense breasts, at year 0 and
  year 1. 500 of the 1,516 enrolled women are released. CC BY 4.0. DOI 10.7937/2BAS-HR33.
* **Tables** *(zip: 7 CSV + PDF dictionaries)*: demographics, BCSC risk, year-0 screening (scanner, field strength,
  density, BPE, BI-RADS), 83 MRI-detected lesions (outcome: 7 invasive, 2 DCIS, 27 benign, …), and follow-up at 6 and
  12 months.
* **Use:** not a source for any of our targets. Useful for (a) checking MRI-CORE embedding drift on mostly normal
  breasts from three vendors, (b) BPE and density as auxiliary or confound variables, and (c) self-supervised
  pre-training data if that is ever needed.

---

## 5. Recommended acquisition order

1. **ACRIN-6698 T0**, but only after the I-SPY2/MAMA-MIA agent confirms whether these 385 patients are already in
   its cohort. If they are, take nothing extra and use its copy. If they are not, fetch T0 DCE + SEG on Helios.
2. **Advanced-MRI-Breast-Lesions**: the MultiPhase DCE and SEG for the 200 clinical patients (≈ 61 GB). This is the
   cheapest external receptor/grade/Ki-67 check, and it adds a GE single-site 1.5T domain.
3. **ACRIN 6667 pilot**: 50 patients (≈ 10 GB) to settle whether the index breast is visible. Fetch the full 200 GB
   only on a go.
4. BREAST-DIAGNOSIS: the ≈ 21 labelled cancers only, for qualitative review.
5. EA1141 MR: only if a domain-shift study is planned.

Before step 2, write a phase splitter for multi-phase DCE series and a DICOM SEG reader in `prepare/`. Both are
needed by steps 1–3.

---

## 6. Workflow design and verification plan per top dataset

Common skeleton (follows `docs/research/multi-target-design.md` V4 and principle 3 "controls before claims"):

1. **Prepare (Helios):** fetch the selected series with `nbia.download_studies(collection=…)` using a
   collection-specific selector. Split the phases and convert to NIfTI. Write a per-collection manifest
   (patient, study, phase files, vendor, field strength, mask path).
2. **Labels:** map each collection to the target registry (`er_pos`, `hr_pos`, `her2_pos`, `tn`, `grade3`, `pcr`,
   `ilc`, `ki67_high`). Keep the raw codes and the coding rule beside each mapping.
3. **Cohort source:** add a new `CohortSource` per collection, constructed only in `cli.py`. Split with
   `leave_collection_out`, where external patients only ever have the role `outer_eval`. Thresholds are tuned on
   Duke only and carried over frozen.
4. **Identity:** the external collection enters the eval identity (`eval_id`), not the train identity, so Duke
   `train_id`s stay stable.

Verification gates, all of which must pass before any external number is reported:

| Gate | ACRIN-6698 | Advanced-MRI-Breast-Lesions | ACRIN 6667 |
|---|---|---|---|
| G-dup (deduplication) | 0 patients shared with the MAMA-MIA / I-SPY2 cohort after matching `I-SPY 2 Research ID`; otherwise reuse that copy | n/a (single site, no known overlap) | n/a |
| G-label (definition match with Duke) | HR/HER2 positivity rules and pCR (ypT0/is ypN0 vs Duke coding) written down; ≥ 95 % of labels mapped without manual override | receptor heuristic (SII > 0.5 or % ≥ 1) cross-checked by hand on 20 cases; Ki-67 cutoff fixed **before** looking at predictions | ILC / IDC / mixed coding fixed (mixed excluded in the primary analysis) |
| G-acq (acquisition compatibility) | phase split gives 1 pre + ≥ 2 post per patient in ≥ 90 %; slice spacing and FOV within the ranges the Duke cache handles; vendor mix recorded | 5 phases split correctly in ≥ 95 %; 1.5T GE matches most Duke scans | ≥ 60 % of the 50-patient pilot shows the index breast in an axial or sagittal DCE; otherwise **no-go** |
| G-power | ≥ 100 per class for HR and grade (met: 202/122, 209/119); pCR 84/177 | only the "gross failure" check (CI ±0.13–0.16) is allowed; no headline claim | ILC ≥ 100 (met if imaging is usable) |
| G-pilot (frozen MRI-CORE + linear probe) | Train an L2-logistic probe on Duke frozen MRI-CORE embeddings (design R1/B0) and apply it unchanged. **Go** if the ER/HR AUC lower CI is > 0.55 **and** ≥ the Duke internal AUC − 0.10. **No-go** for the whole external track if the HR probe is ≤ 0.55, which means the domain shift dominates | same probe. **Go** if HR AUC > 0.60 (point estimate); otherwise report as a domain-shift finding | same probe, trained for `ilc` on Duke. **Go** if AUC lower CI > 0.55 |
| G-control | label permutation null on the external set (AUC within 0.5 ± CI); age as sanity target | same | same |

MRI-CORE may have seen Duke, and possibly I-SPY data, during self-supervised pre-training. Results on these
collections are "external to the Duke-trained probe", but not necessarily external to the foundation model. Report
that caveat as `multi-target-design.md` already requires for Duke.

---

## 7. Open points (unverified)

* Whether ACRIN-6698 patients are inside MAMA-MIA ISPY2 or BreastDCEDL_ISPY2 (likely, not checked).
* The exact size of the ACRIN-6698 T0 DCE + SEG subset (needs series filtering by description per site).
* Whether the ACRIN 6667 index breast is in the FOV, and whether the MRI preceded surgery and systemic therapy.
* Whether BREAST-DIAGNOSIS BLISS and ACRIN-6698 Philips series are enhanced multi-frame DICOM.
* QIN-BREAST response table (not downloaded); pCR counts unknown.
* The TCIA site API lists only 60 analysis results. Older wiki-only analysis results may exist that the API does not
  return.

## 8. Downloaded files

See `data/external/tcia_scout/MANIFEST.csv` (file, source URL, licence, sha256, bytes, date). There are five files,
5.3 MB in total including the extracted zips. All are public, CC BY 3.0 or 4.0, and non-image. The intermediate NBIA
and website JSON used for this survey is in the session scratchpad and was not kept in the repo.
