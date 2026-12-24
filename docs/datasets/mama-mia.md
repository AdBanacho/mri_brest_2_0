# MAMA-MIA: access, inventory, Duke box convention and integration design

Status 2026-12-22. Everything here was checked from this PC against the public endpoints, the
credential-free mirrors, and the read-only Duke workbooks. **No MRI volume was downloaded.** All counts
are aggregates. Per-patient outputs stay in git-ignored folders (`data/external/`, `E:/mribreast_external/`).

Dataset: Garrucho L. et al., *A large-scale multicenter breast cancer DCE-MRI benchmark dataset with expert
segmentations*, Sci Data 12:453 (2025), doi:10.1038/s41597-025-04707-4. Code: github.com/LidiaGarrucho/MAMA-MIA.
Challenge: Garrucho L. et al., IEEE TMI 2026, doi:10.1109/TMI.2026.3733343 (arXiv:2603.01250).

## 1. Access and licence

| Source | What | Credentials | Checked how |
|---|---|---|---|
| **Synapse `syn60868042`** (canonical) | everything: `clinical_and_imaging_info.xlsx` (syn64854989), `train_test_splits.csv` (syn60880777), `preliminary_automatic_segmentations_quality_scores.csv` (syn61338741), `images/` (syn64871114, 1506 case folders), `segmentations/expert` (syn64871175) and `/automatic` (syn64874864), `patient_info_files/` (syn64889927, 1506 JSON), `nnUNet_pretrained_weights/` (syn61247992) | **free Synapse account + personal access token** for every file. Anonymous users have READ (metadata) only. DOWNLOAD is granted to principal 273948 (= all registered users). `accessRequirement` is empty, so there is **no DUA or click-through** | anonymous REST: `/entity/{id}`, `/entity/children`, `/entity/{id}/acl`, `/entity/{id}/accessRequirement`; `/entity/{id}/file` → "Anonymous users have only READ access permission" |
| Sci Data supplements (Springer static content) | `MOESM2_ESM.xlsx` = the clinical/imaging table (sheets `dataset_info` 1506×50, `legend`); `MOESM1_ESM.xlsx` = quality scores (1506×7) | none | downloaded |
| GitHub `LidiaGarrucho/MAMA-MIA` | README, licence, notebooks, helper code. **No tables, no splits** | none | API tree listing |
| Health-RI XNAT (`mama_mia` project) | mirror of the release for users blocked from Synapse | XNAT account | README only (not tried) |
| HF `YongchengYAO/MAMA-MIA-Lite` | 1506 first-post-contrast images (`_0001`) + 1506 expert masks, **reoriented to RAS+**, masks uint16; two stored (uncompressed) zips, 10.7 + 9.5 GB | none (not gated), CC BY-NC 4.0 | zip central directories read with HTTP Range |
| HF `YongchengYAO/MedVision` `Datasets/MAMA-MIA.zip` (57 MB) | landmark JSONs and benchmark plans. `benchmark_plan_detection_v1.2.1.json.gz` holds, per case, the image/mask affine, array size and per-slice 2D mask boxes (RAS+) | none | downloaded (plan only) |
| Zenodo 15052678 | challenge description PDF only (no data) | none | API |

**Licence:** CC BY-NC 4.0 for the whole release. That is the licence of the most restrictive source,
Duke-Breast-Cancer-MRI. The sources themselves: I-SPY1 and NACT-Pilot CC BY 3.0, I-SPY2 CC BY 4.0. Non-commercial use only. Cite the
Sci Data paper **and** the four TCIA collections (README "Citation and Attribution"). The challenge paper
applies only when its framework is used.

**What the user must do for Synapse** (no account was created and nothing was accepted on the user's behalf):
1. Create a free account at synapse.org (no certification or DUA is needed for this project).
2. Account Settings → Personal Access Tokens → create a token with the *view* and *download* scopes.
3. On the machine that downloads, type `read -rs SYNAPSE && export SYNAPSE` in the shell and paste the token at the silent
   prompt (never in a file, never on a command line). The code reads it only from the environment variable `TOKEN_ENV` (default `SYNAPSE`,
   `--token_env` to change it).

The Synapse client's cache is `.synapseCache` beside the download destination (`$OUT_ROOT/.synapseCache` for
`prepare_mama_mia.slurm`, `$EXTERNAL_ROOT/mama_mia/.synapseCache` for `prepare_external.slurm`), not the client's default
`~/.synapseCache`: it keeps a directory with a `.cacheMap` for every file and would fill the home file quota. It can be
deleted after the download; resuming relies on the downloaded files, not on the cache.

## 2. Inventory and local downloads

Synapse sizes (anonymous `includeSumFileSizes`, metadata only):

| Part | Files | Size |
|---|---|---|
| images, DUKE (291 cases) | 1,288 (3–5 phases) | 44.1 GB |
| images, ISPY1 (171) | 567 | 2.1 GB |
| images, ISPY2 (980) | 5,870 | 47.3 GB |
| images, NACT (64) | 201 | 0.6 GB |
| **images total** | 7,926 | **94.1 GB** (Helios only) |
| segmentations/expert | 1,506 | 79.5 MB |
| segmentations/automatic | 1,506 | 49.7 MB |
| patient_info_files | 1,506 JSON | 1.1 MB |
| nnU-Net weights (zip) | 1 | 1.18 GB |
| tables (3 files) | 3 | 0.49 MB |

Downloaded to this PC (git-ignored; `data/external/mama_mia/MANIFEST.csv` has URL, licence, sha256, bytes, date):

| Where | What | Size |
|---|---|---|
| `data/external/mama_mia/` | MOESM1/MOESM2 xlsx, GitHub README/LICENSE/helper code, MAMA-MIA-Lite README, Sci Data article HTML, Zenodo challenge PDF, Synapse image-folder inventory (`synapse_image_inventory.csv`, names and sizes only), `mama_mia_summary.json` (aggregates) | ~1.3 MB |
| `E:/mribreast_external/mama_mia/medvision/` | `benchmark_plan_detection_v1.2.1.json.gz` (mask boxes, no images) | 22.8 MB |
| `E:/mribreast_external/mama_mia/lite_masks/duke/` | 291 Duke expert masks from MAMA-MIA-Lite (RAS+, uint16; masks only; `fetch_zip_members` refuses image members). `E:/mribreast_external/mama_mia/MANIFEST.csv` lists them with sha256 | 104 MB (291 files) |
| `E:/mribreast_external/mama_mia/box_check_*` | box-check outputs (per-case CSV contains patient ids: stays here) | < 1 MB |

Not available without credentials: `train_test_splits.csv` and `patient_info_files`. The official
1054/452 train/test split is **not** the MedVision 1054/452 split (MedVision draws its own with seed 1024). Neither
split is used for our CV.

## 3. Analysis of the clinical/imaging table (MOESM2 `dataset_info`, 1506 cases)

| | DUKE | ISPY1 | ISPY2 | NACT | All |
|---|---|---|---|---|---|
| n | 291 | 171 | 980 | 64 | 1506 |
| pCR known / pCR / rate | 280 / 64 / 22.9 % | 167 / 49 / 29.3 % | 980 / 316 / 32.2 % | 64 / 11 / 17.2 % | 1491 / 440 / 29.5 % |
| HR known (rate +) | 291 (60.5 %) | 169 (55.0 %) | 980 (54.7 %) | 50 (62.0 %) | |
| ER / PR | 291 / 291 | 169 / 169 | **0 / 0** (HR only) | 50 / 50 | |
| HER2 known (rate +) | 291 (28.5 %) | 166 (32.5 %) | 980 (24.6 %) | 47 (31.9 %) | |
| Age median (IQR) | 47 (41–55) | 48 (41.5–54) | 49 (41–56) | 48 (40–54) | |
| Vendor | GE 176, Siemens 115 | GE 115, Siemens 44, Philips 12 | GE 611, Siemens 252, Philips 117 | GE 64 | |
| Field strength | 1.5 T 136, 3 T 155 | 1.5 T 171 | 1.5 T 715, 3 T 265 | 1.5 T 64 | |
| Plane | axial | **sagittal** | axial | **sagittal** | |
| Phases | 3–5 (mostly 4–5) | 3 (some 4, 6) | 6 | 3 | |
| Bilateral MRI | 291 | 4 | 172 | 0 | |
| Slice thickness (median) | 1.0 mm | 2.3 mm | 2.0 mm | 2.0 mm | |
| Example acquisition times (s) | 0, 584, 714, 846, 977 | 0, 378, 707 | 0, 132, 223, 315, 406, 498 | 0, 421, 782 | |
| Grade | 192 known | — | — | — | |
| Oncotype score | 22 | — | — | — | |
| Follow-up / survival | 282 | 171 | — | 64 | |
| MammaPrint | — | — | 980 | — | |

pCR by receptor group, re-derived from `hr`×`her2` (rate):

| | HR+/HER2− | HR+/HER2+ | HR−/HER2+ | HR−/HER2− |
|---|---|---|---|---|
| DUKE | 14/119 (0.12) | 15/51 (0.29) | 12/28 (0.43) | 23/82 (0.28) |
| ISPY1 | 7/66 (0.11) | 7/24 (0.29) | 18/29 (0.62) | 15/43 (0.35) |
| ISPY2 | 64/381 (0.17) | 57/155 (0.37) | 54/86 (0.63) | 141/358 (0.39) |
| NACT | 3/21 (0.14) | 3/9 (0.33) | 1/6 (0.17) | 3/11 (0.27) |
| all | 88/587 (0.15) | 82/239 (0.34) | 85/149 (0.57) | 182/494 (0.37) |

Missingness (> 30 %): Duke has grade 34 %, density/size ≈ 80 %, Oncotype 92 %. ISPY1 and NACT have no
treatment, menopause or grade fields. ISPY2 has no ER/PR, no follow-up and no treatment fields, and its menopause values
are free text with two spellings of "pre".

**Harmonisation vs Duke's own coding** (cross-tab of the 291 MAMA-MIA Duke cases against
`Clinical_and_Other_Features.xlsx`, counts only):

* `pcr = 1` ⇔ Duke "Pathologic response" code 1 (64/64). Codes 3 "DCIS only" (11) and 4 "LCIS only" (1) are
  coded **`pcr = 0`**, and code 5 "unavailable" (11) is missing. So MAMA-MIA's Duke pCR is the **strict
  ypT0** definition (in-situ residual = non-pCR), whereas I-SPY2 defines pCR as **ypT0/is ypN0** (DCIS
  allowed; lit-pcr-neoadjuvant.md). The pooled label therefore mixes definitions. With the I-SPY definition,
  12 Duke cases would flip to pCR (64 → 76 events).
* ER, PR and HER2 agree 100 % with the Duke workbook (HER2 borderline code 2 does not occur among the 291).
* **`tumor_subtype` is not harmonised across collections.** `her2_enriched` = HR+/HER2+ in DUKE, ISPY1 and NACT
  but HR−/HER2+ in ISPY2. ISPY2 `luminal_a` = HR+/HER2− and `luminal_b` = HR+/HER2+, which are receptor
  labels and not Ki-67 classes. `her2_pure` (HR−/HER2+) exists only outside ISPY2. Never use `tumor_subtype`
  across collections. Derive the 4 receptor groups from `hr`×`her2`.
* All 291 Duke cases had NAC (Duke "Neoadjuvant Chemotherapy" = 1 for all 291 of the 292 Duke NAC patients).
  The `tcia_series_uid` of every Duke case is in the NBIA digest, belongs to the expected `Breast_MRI_NNN`, and is the
  `ax dyn pre` series (DUKE_001: 448×448×160, the same geometry as all its DCE passes).

**Overlap with our Duke Oncotype cohort** (`mama-mia-summary` with the NBIA digest, clinical workbook and
boxes): MAMA-MIA Duke cases 291 → in digest 291 → with an annotation box 291 → **with an Oncotype score: 22 of
the 261 Oncotype patients**, all of whom also have a box. Oncotype is tested mainly in ER+/HER2− patients who go to surgery first, and MAMA-MIA
Duke is the NAC subset. So **MAMA-MIA masks cannot replace the boxes for the Oncotype cohort** (8 % coverage).
They are the reference for the box convention (section 4) and the lesion location for `pcr_*` targets.

## 4. Duke annotation-box convention, measured against expert masks

The question (docs/imaging.md §4) is whether `Annotation_Boxes.xlsx` rows, columns and slices are 0-based array
indices in our converter's order, as our loader assumes, or something else.

**Method** (`mama-mia-box-check`). The 3D bounding box of each Duke expert mask is compared with the
workbook box under five hypotheses (`BOX_CONVENTIONS`): `current` (0-based, no flip: our loader),
`slice_1based`, `all_1based`, `all_1based_flip` (TCIA wiki: series starting at its highest slice, start = M − B + 1)
and `tcia_rule` (flip only where our converter sidecar says file 1 is the highest slice; Helios only).
Mask boxes come from the MedVision plan (all 291 cases) and, as a cross-check, from the 291 MAMA-MIA-Lite mask
files. The images are not needed: the mask header carries the geometry.
Off-cluster grid (`fit`): the mask box is reoriented losslessly to `LPS` codes (our converter's codes for
standard axial DICOM). The in-plane flip is chosen per case to best match the box, because DICOM in-plane
directions differ by scanner. **The slice axis is never fitted.** It stays in ascending S position, as our
converter orders axial slices.

**Result (291 Duke cases, fit grid):**

| Convention | median 3D IoU | IoU > 0 | slices disjoint | median slice centre offset (IQR) | median col/row offset | mask box inside box (median) |
|---|---|---|---|---|---|---|
| `current` (our loader) | 0.77 | 95.9 % | 4.1 % | **−1** (−1, −1) | −1 / −1 | 0.93 |
| `slice_1based` | 0.82 | 95.9 % | 4.1 % | 0 (0, 0) | −1 / −1 | 0.96 |
| **`all_1based`** | **0.86** | 95.9 % | 4.1 % | **0 (0, 0)** | **0 / 0** | **1.00** |
| `all_1based_flip` | 0.15 | 55.7 % | 44.3 % | 0.5 (−16, 33) | 0 / 0 | 0.28 |

Best convention per case: `all_1based` 183, `current` 47, `slice_1based` 33 (these three differ only by
±1 voxel and tie often), **`all_1based_flip` 28** (GE 25 of 176, Siemens 3 of 115).
In-plane fit by vendor: **every GE case needs both in-plane axes flipped relative to every Siemens case**
(GE `flip_both` 176/176, Siemens `as_is` 113 + `flip_row` 2). So the workbook rows and columns follow DICOM pixel
storage (patient position and orientation differ by vendor), which is exactly our converter's axes 0/1. This
confirms X01 (Column → axis 0, Row → axis 1).

`Breast-Cancer-MRI-filepath_filename-mapping.xlsx`: in all 773,126 rows the original file number
(`…_post_1_NNN.dcm`) equals the TCIA file number (`1-NNN.dcm`), and all 5,034 series are numbered 1..N without
gaps. Both numberings are therefore the same, and the workbook slices are DICOM file numbers.

**Conclusions:**
1. **Rows, columns and slices are all 1-based.** Our loader is off by one voxel on every axis (X02 extended to rows
   and columns: the median offset is −1 on all three axes). The default `box_margin` 0.1 absorbs this, as X03 says.
2. **Correction 2026-12-24: the 28/291 below is not the share of reversed series.** The masks used here are mirrored along
   the slices, so the count belongs to the mirrored grid; by `InstanceNumber`, 32 of 40 sampled series are reversed
   (`docs/imaging.md` §4). As measured then: 28/291 series (mostly GE) are reversed: file 1 is the highest slice. For these 28 the median
   slice IoU is 0.99 with the flip and 0.16 without it, and 26/28 have more than half the mask box inside the flipped
   box. Our loader places the box at the mirrored slice range. All 12 cases (4.1 %) whose slice ranges do not overlap
   at all under every non-flip convention are among these 28, and the other 16 overlap only partially. This is the
   X04 failure mode, now measured on real data. Among the 263 non-reversed cases, 97.3 % have more than half the mask
   box inside the 1-based box. The full Duke rate still needs counting.
3. The fix is `tcia_rule`: subtract 1 on all axes, and flip the slice index when the converter sidecar shows that
   file 1 sits at the highest position. The sidecar (`_conversion/<uid>.json`, `files` in position order) already
   holds this. On Helios, `STAGE=box-check` evaluates `tcia_rule` on the real reference grid. If `tcia_rule` matches
   ≥ 95 % of cases with median offsets 0, fix `imaging/annotations.py` and re-run the box runs. That fix is
   coordinator-owned, and these docs only propose it.
4. Mask boxes from the MedVision plan and from the 291 MAMA-MIA-Lite mask files are identical (291/291 `lo` and
   `hi`, the same best convention in every case). Caveats: the fit grid assumes standard axial geometry and picks the
   in-plane flips. Masks cover only the primary lesion, while some boxes are larger (median col/row extent −1/0
   voxels). The authoritative numbers come from the `reference` grid on Helios, with our NIfTI and sidecars.

## 5. Design: adding MAMA-MIA to the workflow

This is the original proposal. The pooled study implements it with some changes: the cohort source is
`PooledCohortSource` (`data/pooled.py`, not `MamaMiaCohortSource`), NACT is merged with ISPY1, and phases are chosen by
time. Current behaviour: `docs/data-and-tabular.md` §10, `docs/protocol.md` §1.2, `docs/imaging.md` §9b.

### 5.1 Data layout (code: `src/mribreast/prepare/mama_mia.py`)

`mama-mia-convert` writes `<out>/nifti/mamamia-<CASE>-<phase:04d>.nii.gz`. Phases are reoriented losslessly
(permutation/flip with an updated affine, **no resampling**) to `LPS`, the codes our Duke stage converts to
(`--orientation LPS`; without it about 70 % of the Duke series would be RAS). MAMA-MIA published axial cases as LAS and sagittal ones as PSR (Sci Data, "Data Records"), so without
reorientation a Duke case from MAMA-MIA would be AP-flipped against our own Duke NIfTI. The tool also writes
`masks/<CASE>.nii.gz` (uint8 on the phase-0 grid), `study_table.csv` (`patient_id, study_id, series_uids`
pre→post `|`-joined, `collection, case_id, tcia_series_uid, n_phases, source_axcodes, axcodes, shape, spacing`)
and `mask_manifest.csv` for `mask_provider=local_files`. The key series is phase 0, as the imaging datasets use.
`grid_source` is phase 1 (the masks were drawn on the first post-contrast), `source=manual`,
`training_provenance=frozen_external`. Images and masks are checked to share one grid (`phase_geometry_mismatch`
and `mask_geometry_mismatch` go to `convert_audit.csv`). The conversion is resumable and its settings are pinned in `conversion.json`.

Duke cases get `patient_id = Breast_MRI_NNN` and the real Study UID (with the NBIA digest), so they group with
our own Duke rows. Do **not** load a Duke patient twice in one run, once from our NIfTI and once from MAMA-MIA.
Sagittal ISPY1 and NACT cases end up with axis 0 = L–R after reorientation. Their in-plane resolution sits on axes 1 and 2,
which a 3D CNN resized to `target_size` handles, but it is a domain shift to report.

### 5.2 Cohort source (new, coordinator-owned `data/` + `contracts.py`)

`MamaMiaCohortSource(CohortSource)` reads `study_table.csv` and the MOESM2/Synapse table and returns the usual
`CohortTable` (`patient_id, study_id, label, series_uids`). It adds a **`collection`** column that the protocol
uses for grouping. Requirements:

* `split_strategy = leave_collection_out` (new): outer folds = collections (DUKE, ISPY1, ISPY2, NACT). Within
  each training fold, StratifiedGroupKFold by patient for calibration/selection, stratified on collection × label.
  NACT (64 cases, 11 pCR) is too small to be a held-out fold on its own: merge it with ISPY1 into an "UCSF
  sagittal" fold or report it descriptively only.
* `phase_count`: Duke 3–5, ISPY1 3, ISPY2 6, NACT 3. Use phases 0–2 (pre + 2 post) for pooled runs. Better still,
  select by acquisition time (`acquisition_times`) nearest 0/≈150/≈450 s, because the first post-contrast lands at
  a median of about 135 s (ISPY2) versus 210 s (Duke), 376 s (ISPY1) and 420 s (NACT); the 378 and 584 s given here before
  were single example rows.
* Tabular branch: only `age`, `hr`, `her2` (and `er`/`pr` where present) are common to all collections.
  `prediction_time=post_biopsy` is required, because receptors are known after biopsy.

### 5.3 Labels → `TargetSpec` ids (docs/research/multi-target-design.md)

| target_id | Encoder from MAMA-MIA | Eligible | n / events |
|---|---|---|---|
| `pcr_pooled` | `pcr` (0/1), missing → excluded. Variant `pcr_pooled_ypT0is` re-derives Duke pCR from the Duke workbook (codes 1, 3, 4 → 1) to match the I-SPY definition | all collections | 1491 / 440 (strict Duke) or ≈1491 / 452 |
| `pcr_duke` | Duke workbook (authoritative) or MAMA-MIA `pcr` | DUKE | 280 / 64 |
| `hr_pos` | `hr` | all | 1490 known |
| `her2_pos` | `her2` | all | 1484 known |
| `er_pos`, `pr_pos` | `er`, `pr` | not ISPY2 | 510 |
| `tn` / `subtype4` | **from `hr`×`her2`**, never `tumor_subtype` | all | 494 HR−/HER2− |
| `scanner_ge` (confound probe) | `manufacturer` | all | |

`oncotype_score` (22 Duke) is not a target here. As always it is never a predictor.

### 5.4 Masks as lesion location

`mask_mode=roi_crop` with `mask_provider=local_files` and `mask_manifest_file=<out>/mask_manifest.csv`. This gives one
lesion-location source for all four collections, and no box is needed at inference. The masks are expert-corrected
nnU-Net outputs whose segmenter was trained on Duke and TCGA. They are not trained on our folds, but the expert
saw the full image, so record `known_overlap`. A deployable variant uses the MAMA-MIA nnU-Net weights
(`syn61247992`) to predict masks for new cases (`mask_kind=predicted`).

### 5.5 Leakage notes

* **Same patients from several sources:** Duke (our NIfTI vs MAMA-MIA), ISPY2 (TCIA ISPY2 via the ispy2 dataset agent
  vs MAMA-MIA `ISPY2_<id>`), ISPY1 (TCIA ISPY1 vs MAMA-MIA). Map every case to one canonical TCIA patient id before
  splitting and refuse duplicates (TC-D-MAMA-17).
* The expert masks of 251 Duke cases come from Caballo 2023 (lit-pcr-neoadjuvant.md). Their segmenter saw Duke images, not labels.
* I-SPY2 pCR depends on the randomised arm. Arm is not in the table (`nac_agent` is empty for ISPY2), so arm
  confounding cannot be adjusted. Report pCR within HR×HER2 strata.
* Scanner and collection are nearly collinear with plane and timing, so a `scanner_ge` / `collection` probe must accompany every pooled result.
* MAMA-MIA's own train/test split and the MedVision split are irrelevant to our CV. Never tune on the MAMA-MIA challenge test set.

## 6. Helios

```bash
# login node (internet): tables + expert masks + images; token only in the environment
read -rs SYNAPSE && export SYNAPSE           # paste the token at the silent prompt
mkdir -p /net/scratch/hscra/plgrid/plgabanacho/mri_brest_2_0/slurm
STAGE=fetch bash prepare_mama_mia.slurm                                   # all collections (~94 GB, resumable)
STAGE=fetch COLLECTIONS=DUKE PARTS="tables masks" bash prepare_mama_mia.slurm   # masks only (box check)
# compute nodes (CPU; pass account/partition, not named in docs/slurm.md)
sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=box-check prepare_mama_mia.slurm
sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=convert,COLLECTIONS=DUKE,LIMIT=3 prepare_mama_mia.slurm
sbatch -A <cpu-account> -p <cpu-partition> --export=ALL,STAGE=convert prepare_mama_mia.slurm
```

Overridable: `STAGE OUT_ROOT COLLECTIONS PARTS LIMIT AXCODES TOKEN_ENV IMAGE_ROOT BOXES METADATA VENV_ROOT
PYTHON_BIN MODULE_NAME`. The venv is `$VENV_ROOT/<arch>/mama-mia-v1` (pandas, nibabel, openpyxl, filelock and synapseclient
under the module's numpy/torch constraints on GH200; plain `Python/3.11.5` on the x86_64 login node), built once under `flock`. Compute-node internet access is **unverified**, so run
the fetch stage on a login node. Without credentials the box check can be rerun anywhere with
`mama-mia-fetch --source medvision-plan` or `--source lite-masks --collections DUKE` (masks only), then
`mama-mia-box-check --medvision_plan …` / `--masks_root …`.

Proposed line for `docs/slurm.md` (coordinator):
`| prepare_mama_mia.slurm | MAMA-MIA fetch (login node, $SYNAPSE) → convert → Duke box check (CPU job; -A/-p on sbatch) | docs/datasets/mama-mia.md §6 |`

## 7. Verification plan

**Power** (Hanley–McNeil 95 % CI half-width at AUC 0.60):

| Held-out collection | n (events) | ± CI | Use |
|---|---|---|---|
| ISPY2 | 980 (316) | ±0.04 | primary held-out fold |
| DUKE | 280 (64) | ±0.08 | the honest external test for Duke-trained models. Power ≈ 0.67 to detect 0.60 vs 0.50 |
| ISPY1 | 167 (49) | ±0.10 | descriptive |
| NACT | 64 (11) | ±0.19 | merge with ISPY1 or descriptive only |
| `hr_pos`, `her2_pos` pooled | ~1490 | ±0.03 | positive control (`hr_pos`) / negative control (`her2_pos`) |

**Label-definition checks:** (a) re-derive Duke pCR from the Duke workbook, report strict vs ypT0/is, and run
both variants. (b) The receptor groups from `hr`×`her2` must reproduce the counts in section 3. (c) Assert that
`tumor_subtype` is never read across collections.

**Acquisition compatibility:** per collection, report plane, the timing of phase 1, slice thickness, field strength and
vendor. Run a `collection` classifier on the image branch (expected AUC ≈ 1, which documents the site signal). Check
every pCR result within collection and HR×HER2 strata.

**Pilots** (in order):
1. P0, box convention: `STAGE=box-check` on Helios (reference grid + sidecars). **Go** if `tcia_rule` gives median
   offsets 0/0/0 and ≥ 95 % `mask_in_box` > 0.5 → fix `imaging/annotations.py`, then re-run B06–B17.
2. P1, Duke masks vs boxes: on the 291 NAC cases, `mask_mode=roi_crop` (MAMA-MIA masks) vs `box_mode=roi_crop` on the same target (`pcr_duke`, `hr_pos`). Masks should be at least as good.
3. P2, `pcr_pooled` LOCO with tabular-only (age, HR, HER2) baseline → image-only → fusion. **Go** for wave 4 only if
   the image branch adds ≥ +0.03 AUC over the receptor baseline on the ISPY2 and Duke held-out folds, with the CI excluding 0.
   Literature (lit-pcr-neoadjuvant.md) puts cross-site image-only pCR at 0.51–0.57, so a **no-go is the expected outcome**.
4. P3, `hr_pos` pooled as a positive control for the multi-collection loader (expected 0.62–0.70).

## 8. Tests (TC-D-MAMA-xx)

| ID | Test | Status |
|---|---|---|
| TC-D-MAMA-01 | `test_prepare_mama_mia.py::test_mama01_http_download_resumes_and_publishes_atomically` | done |
| TC-D-MAMA-02 | `::test_mama02_fetch_public_writes_manifest` (sha256, bytes, licence, upsert) | done |
| TC-D-MAMA-03 | `::test_mama03_remote_zip_fetches_masks_only` (Range reads; image members refused and not transferred; resume) | done |
| TC-D-MAMA-04 | `::test_mama04_synapse_plan_filters_and_fetch_is_resumable` (fake Synapse; collections/limit; atomic) | done |
| TC-D-MAMA-05 | `::test_mama05_anonymous_rest_pages_and_refuses_download` (token message) | done |
| TC-D-MAMA-06 | `::test_mama06_summary_aggregates_and_duke_overlap` (no patient ids in the summary) | done |
| TC-D-MAMA-07 | `::test_mama07_convert_restores_converter_grid_and_writes_manifest` (LAS/PSR → LPS voxel-exact; manifest readable by `LocalFileMaskProvider`; resume; pinned settings) | done |
| TC-D-MAMA-08 | `::test_mama08_phase_geometry_mismatch_is_audited` | done |
| TC-D-MAMA-09 | `::test_mama09_box_conventions_are_exact` (incl. TCIA M − B + 1) | done |
| TC-D-MAMA-10 | `::test_mama10_box_check_reference_grid_recovers_planted_convention` (×3) | done |
| TC-D-MAMA-11 | `::test_mama11_box_check_fit_grid_handles_vendor_in_plane_flip` | done |
| TC-D-MAMA-12 | `::test_mama12_box_check_reports_missing_inputs_and_bad_grids` | done |
| TC-D-MAMA-13 | `::test_mama13_medvision_plan_boxes_and_sidecar_order` | done |
| TC-D-MAMA-14 | `::test_mama14_filename_numbering_check` | done |
| TC-D-MAMA-15 | `::test_mama15_cli_box_check_and_summary_end_to_end` (reference grid + sidecar → `tcia_rule`) | done |
| TC-D-MAMA-16 | `::test_mama16_add_parser_registers_subcommands` | done |
| TC-D-MAMA-S1 | `tests/slurm/test_prepare_mama_mia.sh` (preflight before Python, env once, argv per stage, token never on disk/argv/logs) | done |
| TC-D-MAMA-17 | cohort: one canonical TCIA patient id per case across Duke/ISPY sources; duplicates refused | proposed (needs `MamaMiaCohortSource`) |
| TC-D-MAMA-18 | leave-collection-out splits: each outer fold = one collection; no patient in two folds; inner split stratified by collection × label | proposed |
| TC-D-MAMA-19 | `tn`/`subtype4` encoders use `hr`×`her2`, never `tumor_subtype` (fixture with ISPY2 `her2_enriched` = HR−) | proposed |
| TC-D-MAMA-20 | Duke pCR variants: strict vs ypT0/is from the Duke workbook codes 1/3/4/5 | proposed |
| TC-D-MAMA-21 | annotation fix: `tcia_rule` boxes cover the planted lesion for ascending and reversed sidecars (extends X02/X04 of `test_box_axis_convention.py` from xfail to pass) | proposed (after P0) |

## 9. Wiring and dependencies (coordinator)

* `src/mribreast/prepare/cli.py`: `from mribreast.prepare import mama_mia; mama_mia.add_parser(sub)` (like
  `mricore_embed`). Until then the module has its own entry point: `python -m mribreast.prepare.mama_mia <cmd>`,
  which the Slurm job uses. The existing `mama-mia-download` / `mama-mia-map` stay as they are. Note that legacy
  `LEGACY_ENTITY_ID = syn64871114` is the **whole images folder (44–94 GB)**, not a table. For the table use
  `--entity_id syn64854989`, or `mama-mia-fetch --source synapse --parts tables`.
* `pyproject.toml` `[prepare]` extra: `synapseclient>=4.4` (only for Synapse downloads; imported lazily). No new dependency
  otherwise (nibabel, pandas and openpyxl are already present).
* `docs/slurm.md`: the line in section 6. `docs/imaging.md` §4: the measured result of section 4 (1-based on all axes, 28/291
  reversed series, corrected later, vendor-dependent in-plane storage confirmed). `docs/acceptance.md`: record that the box check ran
  on the fit grid only and the reference-grid run is pending on Helios.

## 10. Acquisition on Helios with the common flow (2026-12-22)

Run with `prepare_external.slurm` (`docs/slurm.md` "External cohorts"; contract
`docs/datasets/external-contract.md`). Fake-Slurm and unit tested only; not yet run on Helios.

* **Non-image files** (`configs/datasets/mama_mia.files.csv`): MOESM2 (`dataset_info`, sha256 from Springer; it is
  the published copy of the Synapse `clinical_and_imaging_info.xlsx`, so the Synapse table is not needed), the
  anonymous Synapse listing of `images/` (`synapse-list:syn64871114`, metadata only, not byte-stable: checked by
  ≥ 7,926 rows) and the 1,506 expert masks (`synapse:syn64871175/`, ~79.5 MB, `files>=1506`; needs `$SYNAPSE`).
* **Selection** (`configs/datasets/mama_mia.selection.csv`): images of **ISPY1 and NACT only** (235 cases, 768
  files, ≈2.7 GB). DUKE images (44.1 GB) duplicate our own Duke NIfTI and ISPY2 images (47.3 GB) duplicate the TCIA
  I-SPY2 dataset: one canonical image source per patient (§5.5). All expert masks are still fetched (box-convention
  reference for Duke, second mask source for I-SPY2). This selection serves the external check only.
  The **pooled study** uses MAMA-MIA's own ISPY2 images: `prepare_mama_mia.slurm` fetches ISPY1, ISPY2 and NACT and
  writes `<MAMA_ROOT>/converted/cohort.csv` (`docs/slurm.md`, "Pooled cohort images"). Do not load `ispy2/` as well.
* **Token:** `$SYNAPSE` is read only from the environment by `external-fetch`/`external-download`; the
  Slurm script refuses to queue the download as a job and strips the variable from `sbatch`. Run select, check and
  download on the login node, then `FROM_STAGE=convert submit`.
* **`cohort.csv` coding:** `age, er, pr, her2, pcr` from `dataset_info`; `hr_pos` = `hr`; `subtype` from `hr` ×
  `her2` (never `tumor_subtype`); `grade` = `nottingham_grade` low/intermediate/high → 1/2/3; `oncotype_score`
  only for DUKE rows; `masks_manifest.csv` = `mama-mia-convert`'s manifest restricted to cohort studies.

## 11. Pooled cohort images (P2, 2026-12-23)

For the pooled pCR/receptor study (`docs/research/pooled-design.md` section 2.1) MAMA-MIA is the image source of
**ISPY1, ISPY2 and NACT**; DUKE images are never fetched or converted (our own Duke NIfTI is the only Duke image
source). Run by `pipeline.sh` stage `pooled_data` with `prepare_mama_mia.slurm` (`docs/slurm.md` "Pooled cohort
images"); unit and fake-Slurm tested only, not run on Helios.

* `mama-mia-fetch --image_collections` (default: `--collections` without DUKE) restricts the `images` part; tables and
  expert masks still cover all four collections (box-convention reference, Duke acquisition times).
  `mama-mia-convert --collections` defaults to ISPY1 ISPY2 NACT. DUKE images need `--allow_duke_images` (Python) and
  are refused by the job script (`IMAGE_COLLECTIONS`).
* Output under `<MAMA_ROOT>` (default `<SCRATCH>/mama_mia`, separate from `<EXTERNAL_ROOT>/mama_mia`, whose selection
  stays ISPY1|NACT for the external check of Duke-trained models).
* ISPY2 images come from MAMA-MIA here, not from the TCIA I-SPY2 dataset (`ispy2/`): the pooled cohort must not load
  both (same patients, `ISPY2_<id>`).
* Phases are chosen by acquisition time from the table's `acquisition_times` (`docs/imaging.md` section 9b); the
  `view` column gives the plane recorded per study.
