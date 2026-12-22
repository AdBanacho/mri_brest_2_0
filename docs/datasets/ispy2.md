# I-SPY2 (TCIA `ISPY2` + `ACRIN-6698`): baseline DCE-MRI for external pCR and receptor tests

Status (2026-12-22): inventory, non-image tables, series selection, code and offline tests are done.
**No DCE image was downloaded or converted on this PC** (user instruction: images only on Helios). One small
T0 FTV analysis-mask SEG (4.2 MB) was downloaded to check the mask format. Real-image phase splitting and
SEG-to-DCE grid alignment are therefore **not tested on real data**. They are tested only on synthetic DICOM
(`tests/unit/test_prepare_ispy2.py`), and the SEG parser was run once on the real SEG against a grid built from
the SEG's own geometry. All numbers below are aggregates. No patient-level rows appear in this document.

## 1. What it is

I-SPY2 (ACRIN 6698 / I-SPY 2 TRIAL) is a multicentre adaptive-randomisation phase II neoadjuvant trial. All
patients receive paclitaxel ± an experimental agent, then AC, then surgery. Breast MRI was done at four visits:
**T0 pre-treatment**, T1 after 3 weeks, T2 between paclitaxel and AC, and T3 before surgery. The imaging is
standardised: axial bilateral fat-suppressed 3D T1 DCE, 80–100 s per phase, 1 pre + 5–8 post-contrast phases,
about 8 min of post-injection imaging, 1.4 mm in-plane, 2.5 mm slices
(`ACRIN-6698-MRI-Acquisition-Parameters_20210520.pdf`, Table 4).

TCIA splits **I-SPY2 Imaging Cohort 1 (985 patients)** across two collections:

| Collection | Patients | Studies | Series | Size (NBIA `FileSize`) | Patient ID |
|---|---|---|---|---|---|
| `ISPY2` | 719 | 2,688 (T0 717, T1 690, T2 647, T3 634) | 32,411 (29,723 MR, 2,688 SEG) | 1,746 GB | `ISPY2-<6 digits>` |
| `ACRIN-6698` (DWI sub-study) | 385, of which **266** are in Cohort 1 | 1 per visit | 18,747 | 842 GB | `ACRIN-6698-<6 digits>` |

* The 6-digit number is the I-SPY 2 Research ID. It is the `Patient_ID` in the clinical table and the
  `I-SPY 2 Research ID` in the ACRIN ancillary workbook. Checked: for all 385 ACRIN patients,
  `I-SPY 2 Research ID` equals the number in `TCIA PATIENT ID`. **None** of the 385 numbers occur among the 719
  `ISPY2` IDs, so the two collections are disjoint. 719 + 266 = 985 = the clinical table, with no patient
  unmatched. The other 119 ACRIN patients (not randomised or not in Cohort 1) have no Cohort-1 labels and are
  excluded.
* **Deduplication rule** (ISPY2 vs ACRIN-6698 vs MAMA-MIA ISPY2 vs BreastDCEDL_ISPY2): use the 6-digit research ID
  as the patient key. `ispy2.patient_number()` strips the prefixes `ISPY2-` and `ACRIN-6698-`. MAMA-MIA's ISPY2
  case IDs embed the same number (check the exact prefix in the MAMA-MIA table; the MAMA-MIA agent owns that
  mapping). MAMA-MIA ISPY2 (980) and BreastDCEDL_ISPY2 (982) are almost certainly built from these 985 patients.
  **Treat them as the same patients, never as independent external sets.**
* Derived DCE objects per study (from the UCSF core lab, all on the same cropped grid):
  `VOLSER: uni-lateral cropped: original DCE` (all phases in one classic single-frame MR series, cropped to the
  breast with the index tumour; `bi-lateral` = not cropped because the image had < 384 columns),
  `... SER`, `... PE<n>` maps, and `... Analysis Mask`. The Analysis Mask is a **DICOM SEG, FRACTIONAL**, with
  one segment. Its pixel value is a **bit code** of the FTV filtering steps (legend in private tag
  `(0117,10D3)`: 1 PE threshold, 2 other SER filter, 16 automatic background, 32 outside manual VOI; the
  `.docx` also lists 8 background and 64 OMIT). **0 = voxel counted in the functional tumour volume (FTV)**.
* DCE timing is stored in UCSF private tags `(0117,1030)` total phases, `(0117,1031)` phase duration,
  `(0117,1034)` effective post-injection delay per phase, `(0117,1035)` **SER indices** (pre, early, late), and
  `(0117,1036)` first post-contrast index. The real T0 SEG we checked (Siemens) has 9 phases of 89 s, effective
  delays −160, 45, 134, 223, 312, 401, 490, 579, 672 s, and SER indices 0/2/6 (early ≈ 134 s, late ≈ 490 s).

### Licence and citation

CC BY 4.0 (images, spreadsheets, documents), plus the TCIA Data Usage Policy. Cite:

* Li W, Newitt DC, Gibbs J, et al. *I-SPY 2 Breast Dynamic Contrast Enhanced MRI Trial (ISPY2)* (Version 1)
  [Data set]. The Cancer Imaging Archive, 2022. doi:10.7937/TCIA.D8Z0-9T85
* Newitt DC, Partridge SC, Zhang Z, et al. *ACRIN 6698/I-SPY2 Breast DWI* [Data set]. TCIA, 2021.
  doi:10.7937/TCIA.KK02-6D95 (needed for the 266 Cohort-1 patients stored there)
* Li W, Newitt DC, Gibbs J, et al. Predicting breast cancer response to neoadjuvant treatment using multi-feature
  MRI: results from the I-SPY 2 TRIAL. *npj Breast Cancer* 2020;6:63. doi:10.1038/s41523-020-00203-7
* the TCIA citation (Clark K, et al. *J Digit Imaging* 2013;26:1045)

## 2. Inventory and downloads (non-image only)

Everything is in `data/external/ispy2/` (git-ignored). `MANIFEST.csv` lists every file with its source URL,
licence, sha256, size and date (22 files, 68.6 MB including the copies on E:).

| File | Content |
|---|---|
| `supplementary/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx` | 985 patients: `Patient_ID, Arm, HR, HER2, MP` (MammaPrint 0/1), `pCR, Age_at_Screening, Race, menopausal_status, ethnicity` |
| `supplementary/Full-Collection-Ancillary-Patient-Information-file.xlsx` | ACRIN-6698 (385): visits, BMMR2 train/test flags, primary-aim and QC flags, `SBRgrade`, `Ltype`, `MRLD`, `pcr` |
| `supplementary/BMMR2-{Training,Testing}-set-cases-with-clinical-data_20210520.csv`, `ACRIN-6698-test-retest-cases-with-clinical-data_20210520.csv` | BMMR2 challenge and test-retest label files (ACRIN 6698) |
| `supplementary/Multi-feature-MRI-NACT-Data.xlsx` | 384 patients: FTV, sphericity, longest diameter and BPE at T0–T3 and their changes (Li 2020) |
| `supplementary/Analysis-mask-files-description.v20211020.docx`, `ACRIN-6698-ISPY2-DWI-and-DCE-MRI-Data-Descriptions_20210520.pdf`, `ACRIN-6698-ISPY2-Shared-Private-Tag-Data-Dictionary_20210520.xlsx`, `ACRIN-6698-MRI-Acquisition-Parameters_20210520.pdf`, `ACRIN-6698_protocol.pdf`, `ACRIN-6698_CRF-Set.pdf` | Data dictionaries, mask encoding, private tags, protocol |
| `supplementary/ISPY2-*-manifest*.tcia`, `*-nbia-digest.xlsx` | TCIA manifests and digests (719-patient collection; Cohort 1 incl. ACRIN-6698) |
| `selected_series.csv` (+ `_pilot.csv`, `_summary.json`) | The selected subset (§3) |
| `E:/mribreast_external/ispy2/meta/getSeries_{ISPY2,ACRIN-6698}.json` | NBIA series metadata (27 MB + 17 MB) |
| `E:/mribreast_external/ispy2/seg_sample/` | One T0 Analysis Mask SEG (format check), plus test NIfTIs derived from it |

**Image data on this PC: none.** The only DICOM object is the 4.2 MB SEG above. `E:/mribreast_external/ispy2/`
holds 47 MB in total.

The `Multi-feature` T1–T3 columns and the BMMR2 files are kept for completeness. They must not be used as
predictors (§6).

## 3. Chosen subset

**Patients:** all I-SPY2 Imaging Cohort 1 patients with pCR, HR and HER2 known, which is all 985 because none
are missing. **Visit:** T0 only. **Series:** the VOLSER `original DCE` (one multi-phase series) and the
`Analysis Mask` SEG. 982 patients have both. Three Cohort-1 patients have no T0 VOLSER DCE.

| | Patients | Series | Images | Size |
|---|---|---|---|---|
| **Full T0 subset** (`selected_series.csv`) | 982 (ISPY2 717, ACRIN-6698 265) | 1,964 | 731,063 | **134.9 GB** (DCE 126.0, SEG 8.9; ISPY2 105.0, ACRIN 29.8) |
| **Pilot** (`selected_series_pilot.csv`) | 100: pCR × subtype4, 12–13 per cell (8 cells) | 200 | 74,541 | **14.9 GB** |
| Optional maps at T0: SER / all PE<n> | – | – | – | 18.4 / 36.5 GB |
| *For comparison:* all raw T0 acquisitions of the same patients | – | – | – | 485 GB (raw DCE-like series ≈ 380 GB, keyword heuristic) |
| *For comparison:* both collections, all visits | 1,104 | 51,158 | – | 2,588 GB |

Why this subset:

1. **T0 only.** Every target is predicted from the pre-treatment scan, as with Duke. T1–T3 encode the
   treatment response (§6).
2. **The VOLSER original DCE, not the raw acquisition.** It is one series per study with every phase. It is
   the image the trial's FTV was computed on. It sits on exactly the grid of the FTV mask and carries the UCSF
   timing tags. Raw DCE is stored very differently by vendor (single multi-phase series, `Ph<n>/` per-phase
   series for GE, separate pre/post series for Siemens) and costs about 3× more. The cost of the choice: the
   image is cropped to the tumour breast (817 studies), and 165 are bilateral. Duke is bilateral. This does not
   matter for lesion-centred models (masks, crops, ROI embeddings), but it rules out whole-breast or
   contralateral features.
3. **SEG masks are included.** They are small (8.9 GB) and give voxel-level semi-automatic tumour masks at T0,
   which Duke does not have (boxes only).
4. **The pilot first.** It is balanced so that every pCR × subtype cell has ≥ 12 patients, enough to debug
   conversion, timing and orientation checks and to get a first linear-probe signal before the 135 GB run.

**Scratch needed on Helios:** pilot ≈ 15 GB DICOM + ≈ 10–15 GB NIfTI + < 1 GB masks, so **≈ 35 GB**. Full run
≈ 135 GB DICOM + 80–130 GB NIfTI (gzip int16, all phases; estimate, not measured) + ≈ 2 GB masks, so **≈ 300 GB
peak**. The DICOM can be deleted after conversion and `tables`, leaving ≈ 150 GB.

## 4. Analysis (aggregates)

### Labels (985 patients; 982 with T0 images)

| | n | pCR | rate |
|---|---|---|---|
| All | 985 | 317 | **32.2 %** |
| HR+/HER2− | 381 | 64 | 16.8 % |
| HR+/HER2+ | 156 | 57 | 36.5 % |
| HR−/HER2+ | 88 | 55 | 62.5 % |
| Triple negative | 360 | 141 | 39.2 % |
| Collection `ISPY2` / `ACRIN-6698` (T0 imaged) | 717 / 265 | 234 / 82 | 32.6 % / 30.9 % |

* HR+ 537, HER2+ 244, TN 360. MammaPrint high 481. MP high is 303/360 in TN and 105/381 in HR+/HER2−.
* Arms (13): paclitaxel control 178 (pCR 17.4 %). Experimental arms have 19–115 patients each, with pCR from
  22.6 % (ganitumab) to 59.1 % (pertuzumab + trastuzumab). **Arm assignment depends on subtype** (adaptive
  randomisation; HER2-targeted arms only in HER2+).
* Missing values: pCR, HR, HER2, MP and arm 0. Age 3, race 3, ethnicity 1, menopausal status 38 (plus 134
  "not applicable", split by age 50).
* Age median 49 (IQR 41–56). Race: White 780, Black 118, Asian 68, other or multiple 16, missing 3.
* **Subtype-only baselines** (in-sample AUC of the group pCR rate, so slightly optimistic): subtype4 **0.666**,
  subtype × MP 0.702, subtype × arm 0.719. Any imaging model for pCR has to beat these (compare Duke ≈ 0.65–0.67
  in `docs/research/lit-pcr-neoadjuvant.md`).
* ACRIN-6698 ancillary only (385, of which 266 are in Cohort 1): SBR grade III 209, II 108, I 11, missing 57.
  Of the 266 Cohort-1 ACRIN patients, **117 are BMMR2 training and 73 BMMR2 test cases**.

### Acquisition (selected T0 DCE, NBIA metadata; field strength and site need DICOM headers)

* Vendor: GE 611, Siemens 252, Philips 119. 15 models; the largest are Signa HDxt 536, Avanto 123, Achieva 75,
  Intera 40, Symphony Tim 39, Verio 38, Optima MR450w 36.
* Phases per DCE (= DCE image count / SER-map slice count): 6: 181, 7: 471, 8: 280, 9: 39, other (4, 5, 10,
  11): 11. Slices per phase: median 80 (52–256).
* **Field strength, site and the exact timing are read from the headers by `ispy2-convert`** (columns
  `field_strength`, `site` = `ClinicalTrialSiteID`, `effective_delay_s`, `ser_indices`) on Helios. TCIA
  anonymises sites as `SITE AAA`, …. Not available here.

### Temporal sampling vs Duke

| | Duke | I-SPY2 T0 |
|---|---|---|
| Phases | pre + 2–4 post (pipeline uses `phase_count=4`) | pre + 5–8 post (median 7 phases in total) |
| Phase duration | ≈ 1.5–2 min (literature; check headers) | 80–100 s (89 s in the checked case) |
| First post-contrast | ≈ 241 s pre → 1st post (MAMA-MIA paper); Duke posts are separate series | MAMA-MIA reports ≈ 145 s for ISPY2; UCSF tags in the checked case: 1st post effective delay ≈ 45 s (assumed injection = start of 1st post), SER "early" ≈ 134–150 s, "late" ≈ 450–490 s. The definitions differ, so compare header times, not these numbers |
| Orientation | axial, bilateral | axial (protocol); tumour-side crop for 83 % |
| Field strength | 1.5 T and 3 T (GE, Siemens) | 1.5 T and 3 T (GE, Siemens, Philips); per-study value on Helios |

The I-SPY2 "pre, early (≈ 2.5 min), late (≈ 7.5 min)" triplet, given by the SER indices, is the natural match
for a Duke "pre, first post, last post" triplet. Duke's per-phase delays have to be read from its headers
(`TriggerTime`/`AcquisitionTime`) before the matching is final.

### Overlap with MAMA-MIA

MAMA-MIA includes about 980 I-SPY2 cases with baseline DCE, expert-corrected masks and harmonised pCR and
subtype. Overlap rule: 6-digit research ID (§1). Expected overlap ≈ 980/982 of our subset. MAMA-MIA's nnU-Net
was **trained on these patients**, so its predicted masks on I-SPY2 are not external
(`known_overlap=ispy2:mama-mia-train`). The MAMA-MIA agent's mapping must report the actual overlap count. The
same applies to BreastDCEDL_ISPY2 (982), which is very likely the same set.

## 5. Code (`src/mribreast/prepare/ispy2.py`)

| Subcommand | Does |
|---|---|
| `ispy2-select` | NBIA `getSeries` listings (or saved JSON with `--series_json`) + clinical table → `selected_series.csv` (one row per series: collection, patient_id, study_uid, timepoint, series_uid, series_type, crop, vendor, image count, bytes, labels). Filters: `--timepoints` (default T0), `--series_types` (dce, seg, ser, pe; default dce seg), `--require_labels` (default pcr hr her2), `--collections`. `--pilot N` writes a pCR × subtype-balanced patient list. `_summary.json` gives sizes |
| `ispy2-download` | `nbia.download_series` per selected series → `<dest>/<SeriesUID>/` (atomic, resumable, `.download.json` marker). `--patients_file`, `--limit`, `--shard/--num_shards` (default from `SLURM_ARRAY_TASK_ID/COUNT`), `--max_gb` guard, `--dry_run`. Per-shard manifest in `<dest>/_manifests/` |
| `ispy2-convert` | **Phase split** of the multi-phase series: the first consistent of `TemporalPositionIdentifier` → `TriggerTime` → `AcquisitionTime` → InstanceNumber blocks (count from UCSF `(0117,1030)` or `NumberOfTemporalPositions`) → position rank. Consistent means equal group sizes, identical unique slice positions, and the expected phase count. Enhanced multi-frame MR is first exploded into classic frames with its geometry and temporal index. Each phase is converted by the **unchanged** `dicom_to_nifti.convert_series` (UID, geometry and duplicate-position checks) to `<SeriesUID>_ph<k>.nii.gz`, plus a sidecar. Phases must share shape and affine. `_conversion/<uid>.phases.json` records method, timing tags and acquisition (vendor, model, field strength, site, TR/TE/flip). **SEG → mask**: frames are placed on the phase-0 grid by position (integer voxel offsets only, no resampling; orientation and spacing must match), rule `ftv_zero` (lesion = code 0) or `nonzero`. Writes `masks/<uid>_ftv.nii.gz` and the raw code volume `masks/<uid>_codes.nii.gz` (VOI box = voxels without bit 32) |
| `ispy2-tables` | `ispy2_labels.csv` (pcr, hr_pos, her2_pos, tn, subtype4, mp, arm, age, race_group, menopause, ethnicity, collection, plus SBR grade and BMMR2 flags from the ancillary file). `ispy2_studies_{all,ser}.csv` in the Duke-like format `patient_id, study_id, series_uids` (`|`-joined, pre → post; `ser` = pre/early/late), `mask_manifest.csv` for `mask_provider=local_files` (`series_id=<uid>_ph0`, `source=manual`, `model_id=ispy2_volser_ftv`) and `ispy2_summary.json` (aggregates) |

Also usable for ACRIN-6698 because it has the same layout and prefix handling. `nbia.py` gets one fix: NBIA now
adds a top-level `LICENSE` file to every series zip, so `download_series` failed its `ImageCount` check on every
series. **This also affects new Duke downloads.** `LICENSE` is still extracted, but it no longer counts as an
image (`NON_IMAGE_MEMBERS`).

**Wiring (coordinator-owned `src/mribreast/prepare/cli.py`, `build_parser`, after `mricore_embed.add_parser(sub)`):**

```python
    from mribreast.prepare import ispy2

    ispy2.add_parser(sub)
```

Until that is added, the module runs as `python -m mribreast.prepare.ispy2 <cmd>`, which is what the Slurm
script uses. **New dependencies: none.** It uses `pydicom` (already in `.[prepare]`) and `nibabel`, `pandas`
and `openpyxl` (already required). Docstring line for `prepare/cli.py`:
`* ispy2-select / ispy2-download / ispy2-convert / ispy2-tables - I-SPY2 T0 DCE + FTV masks (docs/datasets/ispy2.md)`.

### Helios (`prepare_ispy2.slurm`; checked with fake Slurm only, not yet run on Helios)

```bash
cd <project root>                                   # login node
bash prepare_ispy2.slurm fetch                      # curl: NBIA listings + clinical/ancillary -> $OUT_ROOT/meta
bash prepare_ispy2.slurm submit --dry-run           # prints the 4 sbatch commands
bash prepare_ispy2.slurm submit                     # SUBSET=pilot (100 patients, ~15 GB)
SUBSET=full bash prepare_ispy2.slurm submit         # all 982 (~135 GB DICOM); rerun = resume
# one stage by hand, e.g. resume downloads on the login node if compute nodes have no internet:
STAGE=download SUBSET=full bash prepare_ispy2.slurm run
```

* Chain: `select` (offline, from the fetched JSON) → `download` (array, `DOWNLOAD_TASKS=8`, at most
  `DOWNLOAD_CONCURRENT=4` at once to be gentle with TCIA, `afterok:select`) → `convert` (array,
  `CONVERT_TASKS=16`, `afterany:download`) → `tables` (`afterany:convert`). Every stage is resumable.
* Defaults: `OUT_ROOT=/net/scratch/.../mri_brest_2_0/data/ispy2`, logs in `.../slurm/`, venv
  `.../.venvs/<arch>/prepare-ispy2-v1` (built once under `flock`, with a `mkdir` lock as fallback; `MODULES`
  default `ML-bundle`, whose NumPy and Torch are pip constraints). Everything can be overridden from the
  environment or with `--export`: `OUT_ROOT SUBSET LIMIT ACCOUNT PARTITION LOG_DIR DOWNLOAD_TASKS
  DOWNLOAD_CONCURRENT CONVERT_TASKS MAX_GB_PER_TASK VENV_ROOT MODULES BASE_PYTHON PILOT_SIZE`.
* **Account and partition:** `docs/slurm.md` names only the GPU grant (`plgvirtudrel2026-gpu-gh200` /
  `plgrid-gpu-gh200`). The script sets no account by default (coordinator change, 2026-12-22): pass
  `ACCOUNT`/`PARTITION` (or `sbatch -A/-p`) with the CPU grant Helios accepts; empty means Slurm's default.
* **Internet:** `fetch` must run on the login node. Outbound HTTPS from compute nodes is **unverified**. If the
  download array fails with connection errors, run the download stage on the login node in tmux (resumable)
  and then submit convert and tables.
* Line for `docs/slurm.md` (coordinator):
  `## I-SPY2 preparation — bash prepare_ispy2.slurm fetch|submit [--dry-run]; CPU array jobs select → download → convert → tables; see docs/datasets/ispy2.md (fake-Slurm tested in tests/slurm/test_prepare_ispy2.sh, not yet on Helios)`.

## 6. Design: adding I-SPY2 to the workflow

### Targets (TargetSpec registry, `docs/research/multi-target-design.md` §3.2)

| target_id | kind | source_columns / encode | eligibility | role with I-SPY2 | policy_profile |
|---|---|---|---|---|---|
| `pcr_pooled` | B | `pcr` (I-SPY2: ypT0/is ypN0) | all | V4 leave-collection-out: train on Duke (+ I-SPY1), test on I-SPY2 T0, and the reverse | `post_biopsy` (subtype baseline) |
| `pcr_ispy2` | B | `pcr` | all, or by subtype stratum | internal nested CV on I-SPY2 alone (5× Duke's events) | `post_biopsy`; `arm` only in a named "assigned treatment" comparator |
| `hr_pos` | B | `hr` | all | external check: train Duke, test I-SPY2 | `default` |
| `her2_pos` | B | `her2` | all | negative-control check (image AUC > 0.60 triggers a leakage review, as on Duke) | `default` |
| `tn` | B | `hr==0 & her2==0` | all | external check | `default` |
| `subtype4` | M | `hr, her2` | all | external, exploratory (Duke "LumB" = HR+/HER2+ here) | `default` |
| `mp_high` | B | `mp` | all | exploratory (proliferation, related to the Oncotype question) | `default` |
| `grade3` | B | ancillary `sbr_grade` | ACRIN subset (328 of 385 graded; fewer within Cohort 1) | small external grade check | `default` |

* **Cohort source:** a new `CohortSource` (`data/ispy2.py`, built in `cli.py` only) reads `ispy2_studies_ser.csv`
  or `_all.csv` plus `ispy2_labels.csv`, and carries `collection` (`ISPY2`, `ACRIN-6698`) and `dataset=ispy2`
  for leave-collection-out splits (`split_source=leave_collection_out`, design item 15).
* **Label definitions:** I-SPY2 pCR = **ypT0/is ypN0** (in-situ residual counts as pCR). Duke as used by Cain
  2019 = ypT0 ypN0. Before pooling, check how the Duke workbook codes in-situ residual disease. Either recode
  Duke to ypT0/is ypN0 when the workbook allows it, or report the mismatch as a limitation. HR in I-SPY2 =
  ER or PR positive, which matches `hr_pos`. HER2 = trial central assessment (0/1, no borderline code).
* **Phase harmonisation:** use the 3-phase `ser` table (pre, early ≈ 2.5 min, late ≈ 7.5 min) and a matching
  Duke triplet (pre, first post, last post, by header time). Alternatively, resample the enhancement curve to
  common times. Never take phase *k* from both cohorts by index, because I-SPY2 has 6–9 phases at 90 s and Duke
  has 3–5 at a longer interval. Intensity: per-volume z-score or percent enhancement relative to pre (PE maps
  are scale-free across vendors).
* **Grid and field of view:** I-SPY2 VOLSER images are mostly unilateral crops. Use lesion-centred inputs only
  (`mask_mode=roi_crop` or MRI-CORE ROI pooling). Whole-image 3D CNNs trained on bilateral Duke would see a
  different field of view.
* **Masks vs Duke boxes:** I-SPY2 has FTV masks (semi-automatic thresholded enhancing tumour within a manual
  VOI). Duke has only boxes. For a like-for-like comparison, derive an I-SPY2 **box from the FTV mask or the
  VOI** (code volume, bit 32 clear) and run the same `box_mode` models on both. Use the FTV mask itself only for
  I-SPY2-internal analyses. Masks are `source=manual`, `training_provenance=unknown` (core-lab semi-automatic).
* **Scanners:** GE dominates (62 %, mostly Signa HDxt, 1.5 T). Report results by vendor and field strength
  (V5) and run a vendor/site probe (can the embedding predict vendor or site?) as a confound check.

### Leakage notes

* **Never use T1–T3** images, or the `Multi-feature` T1–T3 columns and changes, for any pCR or receptor model.
  The default selection is T0 only, and a test checks this.
* `arm` is assigned after T0 and depends on subtype and MammaPrint (adaptive randomisation). It is allowed only
  in a separately named treatment-aware comparator, never in "imaging adds to subtype" models. Report pCR by
  subtype as well.
* PE thresholds of the FTV were tuned per patient by looking at the T0 segmentation. That is fine at T0. Do not
  use FTV masks from later visits.
* Patient grouping: one T0 study per patient (verified, 0 duplicates). The 6-digit ID is the group key across
  ISPY2, ACRIN-6698, MAMA-MIA and BreastDCEDL. An I-SPY2 patient must never be in both the training data and
  the "external" test (e.g. MAMA-MIA ISPY2 pre-training and an I-SPY2 test).
* Models or weights trained on I-SPY2 (MAMA-MIA nnU-Net, BreastDCEDL models, BMMR2 entries) are not external
  for I-SPY2. Check MRI-CORE's pre-training data for I-SPY2 before calling the probe external.
  `known_overlap` must say so.
* The BMMR2 splits use T0–T2 images. They are not a benchmark for baseline-only models.

## 7. Verification plan (decide whether I-SPY2 is useful and fits our tests)

**Power (95 % CI half-width of AUC, Hanley–McNeil, for the full T0 subset):** pCR all (316/666) ±0.039, pCR
TN ±0.061, pCR HR+/HER2− (64 events) ±0.079, `hr_pos` ±0.035, `her2_pos` ±0.042, `tn` ±0.037. For the 100-patient
pilot (50/50) the half-width is ±0.11, enough to catch bugs but not to estimate effects. The full subset gives
about 5× Duke's pCR events.

Steps:

1. **Pilot conversion (Helios, `SUBSET=pilot`).** Go: ≥ 98 % of the 100 studies convert. The split method is
   one of the first three header keys for ≥ 95 %. The phase count equals `(0117,1030)`. Every SEG lands on the
   phase-0 grid, with FTV volume within ±1 % of the UCSF `FTV` value in the SER map `(0117,10B4)`. A visual
   overlay of 10 studies (mask over early-minus-pre) confirms orientation (`write_mask_preview`).
2. **Acquisition compatibility.** Tabulate field strength, vendor, site, phase count, effective delays and
   voxel size, against Duke. Go: the "early" phase delay is known for ≥ 90 % and there is ≥ 1 vendor/field
   stratum shared with Duke with ≥ 100 patients.
3. **Label-definition match.** Find Duke's in-situ coding and decide whether to recode. Confirm HR = ER|PR and
   HER2 definitions. Record the decision in the registry.
4. **Full conversion** (`SUBSET=full`). Same checks on 982 studies.
5. **Pilot model: MRI-CORE embeddings + linear probe.** Embed I-SPY2 T0 (phase "early", ROI = FTV mask bbox or
   VOI box, same settings as Duke `mricore-embed`). Train a logistic probe on **Duke only** (nested CV for
   hyperparameters) and test it frozen on I-SPY2 for `hr_pos`, `tn`, `her2_pos`, and `pcr` alongside the
   subtype-only baseline. Also run I-SPY2-internal nested CV and the reverse direction (train I-SPY2, test
   Duke).
6. **Go / no-go:**
   * **Go for receptor transfer** if Duke→I-SPY2 `hr_pos` or `tn` AUC has a lower 95 % CI bound > 0.55 and
     `her2_pos` stays in the null band (0.35–0.65).
   * **Go for pCR pooling** if the I-SPY2-internal imaging + subtype model beats subtype alone by ΔAUC with a
     CI excluding 0, or Duke→I-SPY2 pCR AUC lower bound > 0.55. Otherwise report it as a negative external
     result (consistent with MAMA-MIA ≤ 0.57) and keep I-SPY2 only as a receptor and subtype check.
   * **No-go** (drop from W4) if the conversion checks fail for > 5 % after fixes, or if a vendor/site probe
     predicts collection with AUC > 0.95 *and* all transfer AUCs are at chance (the domain shift dominates).

### Proposed tests

| ID | Where | Checks |
|---|---|---|
| TC-D-ISPY2-01 | `test_prepare_ispy2.py::test_select_t0_dce_seg_with_labels` | default selection is T0 only, dce+seg only, labelled patients only, both collections, size audit (**done**) |
| TC-D-ISPY2-02 | `::test_pilot_is_balanced_and_shards_partition` | pilot balanced over pCR × subtype, deterministic; shards partition the patients (**done**) |
| TC-D-ISPY2-03 | `::test_split_phases_strategies` | temporal position / trigger time / instance blocks (UCSF count) / position rank each recover the true phases; per-slice acquisition times are rejected (**done**) |
| TC-D-ISPY2-04 | `::test_converter_checks_are_not_weakened`, `::test_split_rejects_inconsistent_phases`, `::test_convert_dce_uid_mismatch_publishes_nothing` | the whole series is still rejected by `dicom_to_nifti`; inconsistent splits fail; nothing is published on error (**done**) |
| TC-D-ISPY2-05 | `::test_convert_dce_writes_verified_phases` | per-phase voxels and affine for ascending and descending slice order; sidecars; resume (**done**) |
| TC-D-ISPY2-06 | `::test_enhanced_multiframe_is_exploded_and_split` | enhanced MR with out-of-order frames (**done**) |
| TC-D-ISPY2-07 | `::test_seg_ftv_zero_on_image_grid`, `::test_seg_partial_frames_and_geometry_errors` | bit-code rule, axis order, partial coverage, off-grid / rotated / duplicate / out-of-volume / multi-segment errors (**done**) |
| TC-D-ISPY2-08 | `::test_cli_end_to_end_offline` | convert → tables → `mask_manifest.csv` loads in `LocalFileMaskProvider` on the `_ph0` key; labels have no `oncotype_score` (**done**) |
| TC-D-ISPY2-09 | `::test_download_selected_counts_without_license_and_resumes` | NBIA `LICENSE` member, resume, failures recorded (**done**) |
| TC-D-ISPY2-10 | `tests/slurm/test_prepare_ispy2.sh` | fetch/submit dry runs write nothing; 4-job dependency chain on the CPU account; venv built once; stage argv (pilot, shards, limit) (**done**) |
| TC-D-ISPY2-11 | real-data, Helios (marked `slow`, skips without `ISPY2_ROOT`) | pilot: phase count = `(0117,1030)`, FTV voxels × voxel volume = SER-map FTV ± 1 % |
| TC-D-ISPY2-12 | `tests/review/` | no I-SPY2 patient (6-digit ID) in both training and test across ISPY2 / ACRIN-6698 / MAMA-MIA / BreastDCEDL |
| TC-D-ISPY2-13 | `test_data_ispy2.py` (with the cohort source) | `pcr` encoding ypT0/is; `arm` and T1–T3 columns rejected as predictors by the policy check |
| TC-D-ISPY2-14 | `test_data_ispy2.py` | `ser` study table picks the SER indices; studies without timing are excluded and audited, never index-matched |

## 8. Open limits

* Real DCE conversion is untested (no images on this PC). In particular: whether the VOLSER DCE carries
  `TemporalPositionIdentifier` or `TriggerTime` for every vendor (the fallbacks cover it if not), and whether
  the SEG frames sit exactly on the cropped DCE grid (expected from the documentation).
* Field strength and site per study are only known after conversion on Helios.
* The Helios CPU account/partition names and compute-node internet access are unverified.
* Duke DCE timing and in-situ pCR coding have to be checked before pooling.

## 9. Acquisition on Helios with the common flow (2026-12-22)

Run with `prepare_external.slurm` (`docs/slurm.md` "External cohorts"; contract
`docs/datasets/external-contract.md`). Fake-Slurm and unit tested only; not yet run on Helios.

* **Non-image files** (`configs/datasets/ispy2.files.csv`, fetched by `external-fetch` into `meta/`): the clinical
  table, the ACRIN-6698 ancillary workbook, the SEG mask-encoding description and the private-tag dictionary
  (sha256-checked), and the two NBIA `getSeries` listings. The listings are **not byte-stable** (TCIA rewrites
  `TimeStamp`/order), so they are checked by row count (≥ 32,411 / ≥ 18,747) and required columns instead of sha256.
  BMMR2 files, `Multi-feature-MRI-NACT-Data.xlsx` (forbidden as predictors), digests/manifests and PDFs are not
  pipeline inputs and are not fetched.
* **Selection** (`configs/datasets/ispy2.selection.csv`): T0, `dce|seg`, labels pCR/HR/HER2 required,
  `subset=pilot` (100 patients, 200 series, 14.9 GB) or `SUBSET=full` (982 / 1,964 / 134.9 GB). Re-derived from the
  real listings on 2026-12-22 with `external-select`: same numbers as §3. T1–T3, SER/PE maps and raw acquisitions
  are never in the download list; `external-check` fails if one is added.
* **Layout:** `download/<uid>/` (not `dicom/`), `nifti/<uid>_ph<k>.nii.gz`, `masks/<uid>_ftv.nii.gz`, `reports/`,
  `tables/` (from `ispy2-tables`), then `cohort.csv` / `cohort_audit.csv` / `masks_manifest.csv` from
  `external-cohort`.
* **`cohort.csv` coding:** `patient_id = ISPY2_<research id>` (the MAMA-MIA case id, so the same patient has one
  id in both sources); `hr_pos`, `her2`, `pcr` from the clinical table; `er`/`pr` empty (not published);
  `subtype` from HR × HER2 (`luminal_a` HR+/HER2−, `luminal_b` HR+/HER2+, `her2_enriched` HR−/HER2+,
  `triple_negative`); `grade` = ACRIN `SBRgrade` (ACRIN-6698 patients only); `field_strength`/`manufacturer` from
  the DICOM headers; `series_uids` = all phases (`_ph0` pre-contrast first); `mask_available` = FTV SEG converted.
