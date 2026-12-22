# External cohorts: contract between data preparation and train/validate

Written 2026-12-22 (Task 3). Binding for `prepare/` (acquisition) and `data/` + `protocol/` (use). Everything
runs on Helios; the local PC holds only code, docs and the committed file lists. Images are never downloaded
locally.

## 1. Committed inputs (`configs/datasets/`)

| File | Content |
|---|---|
| `<dataset>.files.csv` | every non-image file the pipeline needs: `file` (path under `meta/`), `source_url` (http(s), or `synapse:<id>` / `synapse-list:<id>`), `auth` (`none` \| `synapse` \| `gdc`), `sha256`, `bytes`, `licence`, optional `verify` (how a file that is not byte-stable is checked, e.g. minimum rows + required columns) and `note`. Fetched on Helios, checked by sha256 or `verify`. |
| `<dataset>.selection.csv` | `key,value,reason` rows: which patients/timepoints/series are used, and why (e.g. I-SPY2 pilot vs full, T0 only). The image download list is derived from it, never hand-written; `external-check` fails on anything outside it. |

Datasets: `ispy2`, `tcga_breast`, `mama_mia` (and `duke` for the same checks). Data files themselves are
not committed (`data/` and `*.xlsx` are git-ignored; several licences are CC BY-NC).

## 2. Layout on Helios (`<external_root>/<dataset>/`)

```
meta/                       non-image files from <dataset>.files.csv (sha256-checked; meta/FETCHED.csv records them)
download_list.csv           series to download, derived from the selection
check_report.csv            selection vs download list vs downloaded/converted series
download/                   DICOM (only the selected series), may be deleted after conversion
nifti/<series_uid>.nii.gz   converted volumes (+ nifti/_conversion/<uid>.json sidecars)
masks/ + masks_manifest.csv optional lesion masks, LocalFileMaskProvider manifest format
reorient_report.csv         nifti/ and masks/ rewritten to the Duke axis codes (default LPS) by axis
                            permutation/flip only (no resampling), before cohort.csv is written
cohort.csv                  harmonised study table (section 3), written by prepare-data
cohort_audit.csv            one row per candidate study: included / excluded + reason
```

## 3. `cohort.csv` (one row per study; the only thing train/validate read)

Required: `patient_id`, `study_id`, `collection`, `series_uids` (`|`-joined, phase order: pre-contrast first,
then post-contrast 1..k; entries are NIfTI names under `nifti/`, which for split multi-phase series are phase
keys such as `<uid>_ph<k>`, `<uid>.p<j>` or `mamamia-<case>-<k>`, not only DICOM UIDs), `phase_count`.
I-SPY2 patients are `ISPY2_<research id>`, the same id MAMA-MIA uses, so one patient never has two ids. Optional, empty when unknown: `timepoint`, `manufacturer`,
`field_strength`, `age`, `er`, `pr`, `her2`, `hr_pos` (0/1), `subtype` (`luminal_a|luminal_b|her2_enriched|
triple_negative`), `grade` (1-3), `pcr` (0/1), `rs_research` (TCGA research recurrence score, **not** Oncotype),
`oncotype_score` (Duke only; never a predictor), `mask_available` (0/1). Columns are harmonised to these names
and codes by the dataset's prepare module; the original source column is named in `cohort_audit.csv` notes.

## 4. Ownership (Task 3)

* Acquisition (`prepare/`, `configs/datasets/`, `prepare_*.slurm`, `docs/datasets/`): sections 1-2, writes
  section 3.
* Use (`data/`, `config/`, `cli.py`, `protocol/`, `reporting/`): reads only section 3 (+ `nifti/`, `masks/`),
  never a dataset's raw tables.
