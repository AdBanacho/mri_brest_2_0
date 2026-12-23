# Pooled radiomics (model RAD)

Status (2026-12-23): implemented; tested with synthetic volumes and a fake extractor only. PyRadiomics is not installed
on the development PC, so neither the real extractor nor its acceptance of the parameter file has been run. Nothing has
run on Helios or on real images.

`python -m mribreast prepare-data radiomics` extracts one row of PyRadiomics features per study, for every collection,
from the unified lesion masks. It is the image input of the models RAD and RAD+T0 (`docs/research/pooled-design.md`
section 4). The code is `src/mribreast/prepare/radiomics.py`; the part shared with the MRI-CORE embeddings (phases,
masks, intensity rules, cache, shards) is `src/mribreast/prepare/pooled_studies.py`.

## Running it

```bash
bash pipeline.sh submit --only pooled_features                       # Helios: CPU array + assembly job (docs/slurm.md)
python -m mribreast prepare-data radiomics \
  --phase_records <POOLED_ROOT>/phase_records.csv \
  --mask_manifest <POOLED_ROOT>/segmentation/unified/mask_manifest.csv \
  --output <POOLED_ROOT>/features/radiomics/radiomics_pooled.csv     # one process, resumable
```

| Option | Meaning |
|---|---|
| `--phase_rule time\|index` | `time` (default): the primary phase selection of the phase records. `index`: phases 0-1-2 for every study (sensitivity analysis); give it its own `--output` |
| `--shard I/N` | compute only every N-th study into the cache. A run without `--shard` assembles the table and computes what is missing |
| `--params_file` | default: the committed `radiomics_params_v1.json` |
| `--limit N` | first N studies; writes `<stem>_limitN*`, never the real table |

## Outputs

| File | Content |
|---|---|
| `radiomics_pooled.csv` | `patient_id` (canonical key, as in the pooled cohort), `study_id`, `collection`, `radiomics_*`. Written last: its presence means the job is done |
| `radiomics_pooled_audit.csv` | one row per study: `status` (`ok`, `failed`, `no_mask`, `no_phases`, `no_phase_record`), `detail`, phase rule used, `same_early_late`, mask origin and QC flag, lesion volume, number of undefined features |
| `radiomics_pooled_manifest.json` | parameter file (version, sha256, content), PyRadiomics and SimpleITK versions, input fingerprints, gate G-S status, counts per collection |
| `radiomics_pooled_cache/<key>/` | one JSON per study. The key covers the parameter hash, the PyRadiomics version and the phase rule; an entry is reused only while its series and the size/mtime of its image and mask files are unchanged |
| `radiomics_pooled_shards/` | audit per array task |

A failed study does not stop the job. It is listed in the audit, has no row in the table, and is tried again by the next
run.

**Columns.** `radiomics_shape_<Feature>` once per study, and `radiomics_<phase>_<class>_<Feature>` with phase
`pre|early|late|enh` and class `firstorder|glcm|glrlm|glszm|gldm|ngtdm` (about 390 features). `diagnostics_*` columns are
dropped. Names are checked against this pattern when writing and when loading, so a collection, scanner, spacing, plane,
field-strength or phase-time value cannot become a feature. When early and late are the same phase, the early values are
copied.

`mribreast.data.radiomics.load_pooled_radiomics(path)` reads the table without PyRadiomics. It raises on duplicate
studies, on any other column and on non-numeric or infinite values. An empty cell (NaN) is a feature that is undefined
for that lesion; impute it inside the training folds. **No scaling, selection or harmonisation across patients happens
here.**

## Fixed parameters (`src/mribreast/data/radiomics_params_v1.json`)

The file is versioned and never edited after release: a change is a new file. A test pins its hash (sha256 of the
canonical JSON content, so line endings do not matter).

| Choice | Value | Reason |
|---|---|---|
| Intensity scale | pre, early and late: `100 x (I - p0.5) / (p99.5 - p0.5)` with the percentiles of the whole **pre-contrast** volume of the same study; not clipped | the rule of design section 2.3, identical for all collections. One scale per study keeps the enhancement between phases |
| Enhancement map | `100 x (early - pre) / max(pre, 0.05 x p99.5(pre))`, clipped to -100..500 % | the floor prevents division by air or zero voxels |
| Bin width | 5, fixed | a fixed width keeps the meaning of a grey level the same in all studies. It is 5 % of the pre-contrast range, or 5 percentage points of enhancement |
| Resampling | 1 mm isotropic, B-spline (mask: nearest neighbour) | spacing and plane differ between collections; texture is not comparable without it |
| Image types | original only | no wavelet or LoG filters: fewer features and fewer choices |
| Classes | shape, first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM; 3D, distance 1 | the PyRadiomics default set |
| Lesion | mask code > 0; at least 8 voxels after resampling and 2 dimensions | smaller lesions fail and are audited |
| Crop | lesion bounding box + 20 mm | speed only; percentiles are taken before cropping |

Limits to keep in mind:

* Sagittal ISPY1/NACT slices are about 2.3 mm thick, so 1 mm resampling interpolates between slices there.
* The percentiles depend on the field of view (one breast in sagittal, both in axial series). Site differences remain;
  the collection probe of the analysis plan measures them.
* Duke patients without neoadjuvant treatment have predicted masks, the others expert masks (`mask_origin` in the audit).

## Installation

`pip install '.[radiomics]'` = `pyradiomics==3.0.1` + SimpleITK. PyPI has no wheel of 3.0.1 for Python 3.10 or newer, so
pip compiles it. It needs a C compiler and numpy already installed, and `--no-build-isolation`. `pooled_features.slurm`
does this in its own venv. **Built and imported on the Helios login node (x86_64, `Python/3.11.5`, NumPy 2.4.6) on
2026-12-23; not yet run in a job, on aarch64 or on real images.** x86_64 nodes load `Python/3.11.5`, aarch64 nodes `ML-bundle`. If it fails, build the venv once by hand or use an
image with PyRadiomics, then run the same command; `tests/unit/test_pooled_features.py::test_real_pyradiomics_accepts_the_parameter_file`
runs as soon as PyRadiomics can be imported and should be the first check.
