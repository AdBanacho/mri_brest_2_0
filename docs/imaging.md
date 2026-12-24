# Imaging, masks and the image branch

Packages: `mribreast.imaging` (geometry, volumes, cache, boxes, 2D, datasets),
`mribreast.imaging.masks` (providers, policies, audit, preview), `mribreast.models`
(networks, Lightning classifier, `ImageBranch`), `mribreast.synthetic.imaging`.
Legacy references point to `C:\code\mri_brest` (`mriBreastDuke/...`).

## 1. Geometry conventions

| Item | Convention |
| --- | --- |
| Series file | `<image_root>/<SeriesInstanceUID>.nii.gz`, else `.nii`. UIDs may contain only `[A-Za-z0-9._-]`; anything else is an invalid UID (`ValueError`), a missing file is `SeriesNotFoundError`. |
| Phase order | Order of `series_uids` in the cohort (`|`-joined or tuple); phase 0 = pre-contrast. |
| Axis order | nibabel voxel axes `(i, j, k)` with **no reorientation** (legacy MONAI `LoadImaged` + nibabel reader, `as_closest_canonical=False`). For Duke volumes written by SimpleITK (v1) this is `(column, row, slice)`. The Duke stage of `prepare_external.slurm` flips them to LPS while converting (`dicom-to-nifti --orientation LPS`; in the 1,458 series of v1, 1,016 are RAS and 442 LPS). The sidecar lists the reversed axes (`flipped_axes`), and the annotation boxes are mirrored with them. |
| Affine, units | 4x4 voxel→world (nibabel RAS+, millimetres). Spacing = column norms of the affine; orientation = `nib.aff2axcodes` (stored in `Geometry`). |
| Resize | `torch.nn.functional.interpolate`, trilinear/bilinear, `align_corners=False` (identical to MONAI `ResizeD`, verified numerically). Masks: `nearest-exact`. |
| Affine after resize | `A_out = A_in @ [diag(in/out), 0.5*(in/out - 1)]` (= MONAI MetaTensor affine). **Legacy wrote the stale pre-resize affine** into cached files (`img_meta_dict`); we store the correct one. |
| Padding | Missing phases → zero channels appended at the end; spatial zero padding at the high end of each axis (legacy `pad_collate`). With a fixed `target_size` no spatial padding occurs. |
| 2D slices | Slice along `slice_axis` keeps the remaining axes in increasing order → `[C, H, W]`. `slice_id` = index along `slice_axis` in the **original** grid of the study's first series (the mask grid). |

## 2. Order of operations (verified against legacy `dataLoaders/NiftiDataset.py`)

* `subtraction_mode=none` (`_monai_preprocess_and_save`, L133-155): load → z-score of
  the whole volume (MONAI `NormalizeIntensityd(nonzero=False, channel_wise=True)`:
  population std, **no epsilon**, std==0 → divide by 1) → trilinear resize.
  Normalisation happens **before** resize (test proves the order is observable and
  matches the MONAI pipeline to 1e-5).
* `post_minus_pre` / `consecutive` (`_load_or_create_subtraction`, L241-296):
  verify identical original shape and affine (`allclose rtol=1e-4, atol=1e-3`) →
  resize the raw phases → `minuend - subtrahend` → z-score with population std
  (`unbiased=False`) and `+1e-5`. Pairs (`subtraction.py`): `post_minus_pre` =
  `(p_k, p_0)`, `consecutive` = `(p_k, p_{k-1})`.
* Channels: `phase_count` for `none`, `phase_count - 1` for subtraction (legacy
  `get_input_channels`, 5/4); `+1` for `mask_channel`. Ready 2D images: channels of
  the image files.
* The custom (non-MONAI) legacy path used `std + 1e-5` for phases; it was not the
  default (`use_monai=True` in `NiftiDataModule`) and is not reproduced.

## 3. Deterministic cache (`prepared_root`, `subtraction_root`)

Key = sha256 of `{cache_schema_version (2), kind (phase|difference), sources [uid, size,
sha256(first 64 KiB), sha256(last 64 KiB) (+ mtime_ns for uncompressed files)], target_size,
normalisation, resize_backend, align_corners, dtype}`. For `.nii.gz` sources the last 8 bytes are
the gzip CRC32 + length of the whole stream, so the key follows the content: copies, `touch` and a
restored scratch keep it; changed voxels change it. Nothing that does not change the array is in
the key (`image_root` path, model, `box_mode`, margins, `phase_count`, mask settings), so every
run/config with the same target size, subtraction and normalisation shares the same entries (all
campaign configs share `$SCRATCH/duke/prepared`). Legacy keyed only on `abspath(image_root)` + size.

Layout: `<root>/<kind>/<key[:2]>/<key>.npz` (uncompressed zip: `data` float32, `affine`, `version`)
+ `<key>.json` (key payload, shape, voxel sha256; audit only) + `<key>.lock`. Uncompressed because
z-scored float32 hardly compresses (gzip saved ~10 %) while inflating it was ~10x slower (0.30 s vs
0.03 s per 256x256x64 phase on a laptop). `np.load` verifies each member's zip CRC32: a truncated,
damaged or old-schema entry is rebuilt from the read-only sources; other read errors (e.g.
`PermissionError`) are raised, never rebuilt. Disk: 16.8 MB per phase at 256x256x64, i.e. ~84 MB per
5-phase study (~22 GB for 257 studies, ~170 GB for 2000).

**Whole native volumes are never cached**: a native float32 entry is ~2x the int16 source (~180 MB per
Duke phase, ~1.8 TB for 2000 studies) and reading it (3.6 s) was slower than recomputing (2.0 s per
512x512x170 phase). Schema-1 `.nii.gz` entries are ignored and can be deleted.

**Native slices and crops are cached** (`imaging/native_cache.py`, since 2026-12-23), because an item uses only
that small region and used to decode every phase (and the mask) of the study in every epoch. An entry is the
region after z-score / subtraction, before any resize or augmentation, so the network input is bit-identical to
the uncached path (`tests/unit/test_imaging_native_cache.py`). It lives in `prepared_root`, or in
`subtraction_root` for subtraction modes; without that root nothing is cached.

| Kind | One entry per | Key besides sources, channels, subtraction, normalisation, rule `native-v1` |
| --- | --- | --- |
| `native_slice` | (study, slice), `[C, H, W]` | slice axis and index, mask identity |
| `native_crop`, annotation box (`box_mode=roi_crop`, `dual_stream` local) | (study, crop), `[C, *crop]` | crop start/end voxels (= box, convention and margin) |
| `native_crop`, 3D `mask_mode=roi_crop` | (study, crop) | mask identity, ROI classes, `roi_margin` |

* With a mask, the entry has one more plane with the mask class codes, and a hit decodes neither images nor the mask.
  Mask identity = provider fingerprint (sha256 of the mask file) + mask geometry + class codes, resolved when the item
  table is built (every fold). A mask without fingerprint is not cached. Output sizes, model and mask mode are not in
  the key: C02 reuses the slices of C03, and `roi_crop` / `dual_stream` with one margin share their crops.
* The first miss of a 2D study decodes it once and stores all its slices of the item table.
* Entries are built with one torch thread, as DataLoader workers run: the float32 mean of a volume depends on the
  thread count in its last bits.
* Still uncached: the `dual_stream` fallback without a box (`box_missing_policy=full_image`: the whole native volume),
  and mask decoding in the 3D `mask_channel` / `foreground_only` modes.
* Size (estimate from NIfTI headers and the v1 MRI-CORE masks, 257 Duke studies, 4 phases; 3 files per entry): C03
  4,663 slices, ~22 GB, ~14,000 files; C02 adds nothing; C01 ~1 GB, 771 files; box crops ~0.4 GB, 771 files per
  subtraction mode and margin. The pooled study (`dce4`, section 9c) does not use these entries.

Concurrency: readers take a shared lock (`fcntl.flock` / Windows `LockFileEx`; fallback
`filelock.FileLock`, exclusive). A miss or corrupt entry takes the exclusive lock, re-checks, removes
this key's temp files older than 1 h (left by killed jobs), builds, writes a temp file in the entry
directory, fsyncs it and publishes with `os.replace`. `flock` locks die with their process, so a
killed Slurm task never leaves a held lock. On Lustre, locks are cluster-wide only with the `flock`
mount option (`localflock`: node-local); if `flock` is unsupported (ENOSYS/EOPNOTSUPP/ENOLCK) the lock
becomes a no-op with one warning. Either way readers only see complete entries; at worst an entry is
built twice. Augmentations are never cached.

`python -m mribreast prepare` (`run_experiment.sh --prepare`) warms the cache once for the whole
cohort (`ImageBranch.warm_cache`, `num_workers` threads), so training tasks only read it. For 2D, `roi_crop` and
`dual_stream` configurations it also stores the native slices/crops (`num_workers` processes, one study each); a run
that was not warmed builds them in its first epoch.
The pooled crops have the
same step (`MultiTaskImageBranch.warm_cache`), which `configs/pooled/submit.sh` queues before the trainings. Its threads
share the mask provider: `MaskArrayCache` is locked, decodes files outside the lock and each file once at a time, and holds
at most `cache_size` masks plus one per loading thread.

### Memory (verified 2026-12-22 with unit tests; no cluster measurement)

Nothing is preloaded: datasets hold the item table, and every item is read from the cache when it
is used. Per item, channels are prepared one at a time into one preallocated array. Native-grid crops
(`box_mode=roi_crop|dual_stream`, 3D `mask_mode=roi_crop`) load the native grid one phase at a time
and keep only the crop, so peak memory is one native phase plus the crop (it was all phases twice, ~1.8 GB
per worker for a 5-phase Duke study). `roi_crop` with a box no longer reads the target volume. The 3D
dataset keeps no study memo (the 2D one keeps one study for consecutive slices, only when slices are not cached). Item tables keep
mask decisions for audits without their voxel arrays (`datasets.audit_copy`), so RAM no longer grows
with the cohort (before: one int64 native mask per study, ~0.3 GB each). Estimate for the 3D baseline
(5 x 256x256x64, batch 4, 4 workers, prefetch 2): batch 335 MB; in-flight batches ~2.7 GB; workers
~0.5 GB each; main process ~4-6 GB (torch/CUDA/Lightning). Peak ~10-14 GB, independent of cohort size.

## 4. Annotation boxes (`use_annotation_boxes`)

Verified from `dataLoaders/annotation_boxes.py` (docstring L1-7, `load_annotation_boxes`
L23-47) and `tests/test_annotation_boxes.py` (`Breast_MRI_207` → `((358,374,34),(365,387,40))`):
workbook indices are **zero-based and inclusive**; `(Start/End Column, Row, Slice)`
map to array axes `(0, 1, 2)`; stored half-open as `((c0,r0,s0),(c1+1,r1+1,s1+1))`.

* Audit (`annotation_coverage`, statuses as legacy): `eligible`, `missing_box`,
  `ambiguous_patient_studies` (patient ≠ 1 study), `missing_series`,
  `incompatible_series_geometry` (non-3D, shape/affine disagreement between all
  series), `out_of_volume_box` (any series), `unmatched_annotation`; new
  `missing_series_file` (legacy crashed). Duplicate workbook rows / duplicate
  `study_id` / malformed coordinates raise. `write_annotation_coverage` writes
  `annotation_coverage.csv`.
* Resize: start `floor(a*dst/src)`, exclusive end `ceil(b*dst/src)`.
* Erasing (NiftiDataset L324-342): after resize one background cuboid with sides
  `max(1, dim//4)`, shared across channels, up to `annotation_erase_attempts` (8)
  uniform draws; draws intersecting the lesion box on all axes are rejected; if
  none fits the sample is unchanged. RNG = `default_rng([seed, epoch, item])`
  (legacy used the global torch RNG). Only the training dataset of `fit` rows;
  selection/calibration/validation/inference see full images.
* If no fit study is eligible, `fit` raises (legacy behaviour).
* **Open assumption (requires checking on real data):** the workbook names no
  series UID, origin or orientation. The column/row/slice → axis mapping and the
  slice numbering were checked on overlays of six real series on 2026-12-23 (below); the full cohort
  has not been checked after the new conversion. Until then, treat results with boxes as provisional.
* **Box convention: fixed 2026-12-22 (`box_convention`, default `tcia`).** The TCIA collection wiki
  (https://wiki.cancerimagingarchive.net/x/IQNdC, quoted in `tests/unit/test_box_axis_convention.py`) says:
  values are start/end **row**, **column**, **slice**; the slice number is the number after the hyphen in the
  DICOM file name (`1-050.dcm` = slice 50, **1-based**); a series may start at its *highest* slice, and a reader
  that puts the lowest slice first must then use Start = M − B + 1, End = M − A + 1. Our converter puts the lowest
  position first. Until 2026-12-22 the loader read every workbook number as a **0-based** index with **no flip**
  (the reference pipeline's reading, now `box_convention=legacy`).

  **Measured on real data (mask geometry only).** `prepare-data mama-mia-box-check` compared
  `Annotation_Boxes.xlsx` with the 291 MAMA-MIA expert Duke masks (`docs/datasets/mama-mia.md` §4): the boxes
  are **1-based on all three axes** (median 3D IoU 0.86, centre offset 0/0/0); 28/291 series (25 GE, 3 Siemens)
  start at their highest slice **on the mirrored grid of these masks: not the share of reversed series, see below** (median slice IoU 0.99 with the flip, 0.16 without; all 12 boxes that
  share no slice with the expert mask are among them); rows/columns follow DICOM pixel storage, as our
  converter does. `Breast-Cancer-MRI-filepath_filename-mapping.xlsx`: original and TCIA file numbers agree in
  all 773,126 rows and every series is numbered 1..N.

  **What `tcia` does** (`imaging/annotations.py`, the single place where workbook numbers become array indices,
  `annotation_coverage`): subtract 1 on every axis; read the series' slice order from the converter sidecar
  `<image_root>/_conversion/<uid>.json` (`instance_numbers` in ascending slice position, since 2026-12-23) and flip
  the slice range when slice 1 is the highest slice. New coverage statuses: `missing_slice_order` (no sidecar),
  `unknown_slice_order` (slice numbers not monotonic, or contradicting `<n>-<k>.dcm` names), `inconsistent_slice_order` (the study's series disagree);
  flipped studies say `slice order descending: flipped` in `detail`. A workbook value 0 is `out_of_volume_box`.
  Boxes travel as `AnnotationBoxes` (a dict that carries its convention); a plain mapping without a convention
  is refused, so a copy can never fall back to the old reading silently.

  **Slice order from `InstanceNumber` (2026-12-23).** TCIA now serves `00000001.dcm`, … in an order unrelated to the
  slices, so the file-name rule used before gave `unknown_slice_order` for all six real series tried. `<n>-<k>.dcm`
  names are still read from sidecars without instance numbers. Evidence, by enhancement (phase 1 − pre) inside the box
  versus its surroundings on the earlier NIfTI: over 258 patients the flipped reading is higher in 223. In 40 random
  patients (of these 258) `InstanceNumber` picks the higher reading in 39 (the other is a tie), 32/32 where the readings differ clearly;
  32 of the 40 series are descending. **Independent check:** 291 Duke expert-mask boxes
  (MedVision detection plan v1.2.1 of MAMA-MIA-Lite, SHA-256 of the zip `b8b09bdabaa87466aded25b4fe6d46291be707a53352145d673def378048e877`)
  include 22 patients whose earlier NIfTI we hold. Placed by their published affine, those masks are **mirrored along the
  slice axis** relative to our images: mirroring them gives more enhancement inside the mask in 20 of 22 (equal to two
  decimals in the other two), and median 3D IoU 0.85 with the boxes read by `InstanceNumber`, against 0.07 as placed. Our own
  affine was compared with `ImagePositionPatient` and the pixels of the first and last slice on six series and is right.
  The "28/291 reversed" above therefore counts the mirrored grid and must not be used as the share of reversed series.
  Whether the original Synapse masks and images are mirrored too, or only the Lite copy, has not been checked.
  `map_duke_masks` (pooled segmentation) therefore compares every Duke mask with the patient's box in both slice
  directions and keeps the better one: 3D IoU ≥ 0.2 and ≥ 0.1 above the other, met by 268 of the 291 cases. The rest
  are left out as `orientation_unclear` in `mapping_audit.csv` (their study gets a predicted mask instead). Masks and
  boxes are therefore no longer independent evidence of the slice direction. The grid tolerance is 0.45 voxel: with the
  earlier 0.1 the rounded spacing of the release rejected 12 of the 22 masks.

  **Identity:** `box_convention` enters `train_id` only for runs that use boxes (`use_annotation_boxes` or
  `box_mode != none`) and only when it is not `legacy`. Runs without boxes keep their ids; every box run
  (B01 baseline with background erasing, B06–B17) gets a new id; `legacy` reproduces the v1 ids
  (`runs/archive/oncotype_v1`). MRI-CORE masks and embeddings are recomputed automatically, because their reuse
  requires the same (array) box (`docs/segmentation-mri-core.md`); `segment-mri-core` and `mricore-embed` take
  `--box_convention` too.

  **Sidecars on Helios:** a NIfTI converted before its sidecar existed has none, which makes every box study
  `missing_slice_order` (with `box_missing_policy=error` the run stops at once). Re-running the Duke conversion
  (`python -m mribreast.prepare dicom-to-nifti ...`, same arguments) skips the pixels and writes the missing
  sidecars from the DICOM headers (`reconstructed_from_headers: true`); it needs the DICOM download.

  | Check (`test_box_axis_convention.py`, synthetic DICOM → converter → NIfTI → crop) | Status |
  |---|---|
  | Row → DICOM pixel rows = array axis 1; Column → axis 0; 1-based | passes (X01; a swap is detected, X01b) |
  | Slice = 1-based file number, ascending series | exact lesion (X02); legacy reading one slice off (X02b), absorbed by `box_margin` 0.1 (X03) |
  | Series whose file 1 is the highest slice | flipped, exact lesion (X04); legacy reading holds **no** lesion voxel (X04b) |
  | Sidecar file order, missing sidecar, value 0, mixed series order, sidecar restored by re-conversion | X05–X08 |
  | TCIA names without slice numbers, unclear or contradicting numbers refused, older sidecar rebuilt | X09–X11 |

  Still open: the box check against our own Duke NIfTI on Helios (`STAGE=box-check prepare_mama_mia.slurm`) and
  `docs/research/audit_box_slice_order.py DOWNLOAD_ROOT Annotation_Boxes.xlsx` over all 922 patients (the
  MAMA-MIA measurement covers 291).
* **Crop-only contract** (`tests/unit/test_box_crop_only.py`): with `box_mode=roi_crop` no voxel
  outside box ± `ceil(box_margin · extent)` reaches the network (NaN-sentinel test over margins
  0–1, up/down-sampling, boxes at the volume edge); the margin ring is really included; a study
  without a box raises under the default `box_missing_policy=error`.

## 4b. Annotation boxes as a model input (`box_mode`)

New (not in legacy). In these modes the Duke box is part of the model input, so it is needed at
**training and at inference**: for fit, selection, calibration, validation and prediction frames. That is
a research setting. Deployment would need a radiologist box or a lesion detector for every test study.
`image_branch.json` records it as `box.requires_box_at_inference: true`.

| `box_mode` | Input | Network |
|---|---|---|
| `none` | unchanged | `mri_model` |
| `roi_crop` | box ± `box_margin` cropped on the **native** grid, resized to `target_size`; the only image | `mri_model` |
| `box_channel` | full volume at `target_size` + one binary channel = box mapped with `resize_box` (outward rounding, no lesion voxel lost) | `mri_model`, `in_channels + 1` |
| `dual_stream` | global = full volume at `target_size`; local = box ± `box_margin` cropped on the native grid, resized to `box_local_size` | `DualStreamNetwork`: two independent `mri_model` encoders (output `dual_stream_embed_dim`), concat → ReLU → Dropout(0.2) → Linear |

Fields: `box_mode`, `box_margin` (fraction of box extent per side, `ceil`, clipped to the
volume, [0, 2], default 0.1; same rule as mask `roi_margin`), `box_local_size` (default `64 64 32`),
`dual_stream_embed_dim` (default 128), `box_missing_policy`.

* Code: `imaging/boxes/` (`policies.py` decisions + audit, `common.py` `BoxInput`/`expand_box`,
  `roi_crop.py`, `channel.py`, `dual.py`), `models/dual_stream.py`.
* **Missing box** = any `annotation_coverage` status other than `eligible`. `box_missing_policy`:
  `error` (default) fails; `full_image` keeps the study (`roi_crop` → full volume, `box_channel` →
  all-zero channel, `dual_stream` → local = full native volume resized); `drop` gives the study no
  items, so prediction returns a NaN row (same as mask `drop`). Decisions are written to
  `box_audit.csv` (`split` = fit/selection) and to `last_audit` at prediction.
* Rules: 3D NIfTI + image branch + `annotation_boxes_file` required; mutually exclusive with
  `mask_mode` and mask-based slice selection (one lesion-location source). `use_annotation_boxes`
  (erasing) is allowed with `box_channel` and `dual_stream` (only the global volume is erased; the
  local crop comes from the unerased native volume) and rejected with `roi_crop`.
* Native grid = the first series' loaded array without resize. A box whose `source_shape`
  differs from the loaded native volume raises instead of being silently mis-placed.
* `roi_crop` and `dual_stream` resize the crop to a fixed size, so the aspect ratio is not preserved
  (same as mask `roi_crop`).
* `load()` refuses a saved branch whose `box_mode`, `box_margin`, `box_local_size` or
  `dual_stream_embed_dim` differs from the current config.
* **Risk:** the open axis-convention assumption of §4 matters more here than for erasing. A wrong
  mapping makes erasing hit some other background region, but it makes these modes crop or mark
  the wrong region at training and inference. Verify overlays on real data before trusting results.
* Smoke configs: `configs/synthetic_cpu_3d_box_{roi_crop,box_channel,dual_stream}.conf`
  (parametrised into `tests/e2e/test_modes_smoke.py`).

## 5. 2D contract

* **Ready images** (`image_source=manifest_2d`): CSV `patient_id, study_id,
  series_id, slice_id, path [, channel|phase]` (+ any extra columns); relative paths
  resolve against the manifest directory; PNG (PIL, always HWC→CHW) and TIFF
  (`tifffile`); rows sharing a key are stacked by `channel`. Reader:
  `read_image_manifest(path)`. Each image channel is z-scored (population std),
  then masks are applied, then the joint resize to `target_size_2d`.
* **Slices of NIfTI** (`image_source=nifti, image_dim=2d`): `slice_axis`,
  `slice_selection` = `center` (contiguous block around `n//2`), `uniform`
  (`int((i+0.5)n/k)`), `mask_max_area` (top-k ROI area, ties → lower index),
  `mask_all` (every slice with ROI); `slices_per_study`. Channels = phases or
  subtraction images in phase order.
* One measurement path for 1..n images per study: every image is an item with a
  `study_index`; the loss unit is the image (class weights from image labels);
  checkpoint metrics and predictions are aggregated per study:
  `mean_prob` (default) or `max_prob` (binary: `p_pos = max_i p_i[pos]`;
  multiclass: per-class max renormalised). Tabular fusion joins at study level.
* Studies whose images are all dropped by a mask policy get NaN probability rows
  (`ImagePredictor.last_audit` lists them); the protocol must exclude them and
  report the denominators.

## 6. Masks

Key: `ImageKey(patient_id, study_id, series_id, slice_id)`; `slice_id=""` = whole
volume. Providers (`contracts.MaskProvider`):

* `LocalFileMaskProvider(manifest, slice_axis=2, source=None)` – CSV with key
  columns + `path` and optional `class_codes` (JSON), `source` (`manual|predicted`),
  `model_id`, `model_version`, `grid_source`, `training_provenance`
  (`unknown|frozen_external|fold_trained:<k>`), `known_overlap`, `fold`. PNG/TIFF
  2D masks; NIfTI masks as whole volumes or slices extracted on demand. `get(key, fold)`
  prefers rows of that fold, else fold-agnostic rows, never another fold's masks.
  Records carry geometry (shape, affine, spacing, orientation), class codes,
  model id/version, sha256 fingerprint and provenance.
* `SyntheticMaskProvider(seed)` – deterministic ellipsoids on the image grid;
  `ImageBranch` binds it to `image_root` / `image_manifest_file`.
* Manual masks, predicted masks and 3D annotation boxes are separate sources:
  `mask_kind` must match the record `source` (`synthetic` accepted), boxes never
  enter the mask path.
* Optional manifest column `prompt_source` (read-time default `""`, written only by tools that use it,
  so older manifests and their fingerprints are unchanged). `annotation_box` marks masks from a
  segmenter prompted with the Duke boxes (`prepare-data segment-mri-core`,
  `docs/segmentation-mri-core.md`). Such masks exist only where a box exists. `MaskRecord.prompt_source`
  is copied into `mask_audit*.csv`, `describe()` reports `prompt_sources` and
  `requires_box_at_inference` plus a limitation, and `image_branch.json` sets
  `mask.requires_box_at_inference` when the branch uses masks.

Modes: `none`, `roi_crop` (bbox of `mask_roi_classes` ± `roi_margin` × extent per
side, joint crop then joint resize), `mask_channel` (binary ROI appended), and
`foreground_only` (image zeroed outside ROI after the joint resize).

ROI geometry is always computed on the **native mask grid** (2D and 3D):

* `roi_crop`: bbox on the native grid; image and mask are cropped at native
  resolution and then resized to the target (3D uses the native
  volume, cached as a crop (section 3) and loaded only inside the ROI bbox, i.e. phases z-scored / differences built on the original grid, then
  crop+resize; cannot be combined with `use_annotation_boxes`).
* `mask_channel` / `foreground_only`: the binary ROI is resampled to the target
  grid with the image's own interpolation (bilinear/trilinear, `align_corners=False`)
  and thresholded at `> 0` (rule `linear>0`, so ROI and interpolated image content
  coincide). If that is empty although the native ROI is not (a lesion smaller than
  the sampling stride), the `any_overlap` rule is used (output voxel is ROI iff its
  floor/ceil footprint overlaps any ROI voxel), so an accepted mask never yields an
  empty ROI. The rule used is written to the transform log (`roi_resample`).
  Emptiness is decided once on the native grid by `mask_empty_policy` (audited).

Reference grid: the grid of a study is the header geometry of its **first series**
(the key's `series_id`). Masks are validated against it with `Geometry.matches`
(shape equality, affine `atol=1e-4`) both when items are built and when an item is
loaded; for subtraction, `StudyVolume.affine` is also reported on that grid (phases
must agree within the legacy `same_grid` tolerance, `rtol=1e-4, atol=1e-3`). Joint
transforms (`joint_crop/flip/resize`) share parameters; image continuous, mask
nearest; every op is logged. `write_mask_preview` writes a PNG (image | overlay)
and a JSON of the applied transforms.

Policies: `mask_missing_policy`, `mask_empty_policy` ∈ `error|full_image|drop`.
`full_image` = whole image is ROI (no crop/zeroing; `mask_channel` gets an all-ones
channel, so the channel count is kept). Invalid masks (key or geometry mismatch,
undeclared class codes, wrong source kind) → error (no config field yet). Mask
geometry must equal the image grid (shape, and the affine for NIfTI). Audit:
`mask_audit` (one row per decision: key, purpose, status, action, provenance,
fingerprint) and `mask_audit_summary` (studies/images in/out = cohort change and
metric denominators). The cohort audit (`ImageBranch.audit`) never raises: a
policy `error` is reported as action `error`; with fold-trained masks it is
computed once per fold present in the mask manifest (`fold` column; fold-agnostic
masks give `fold=""`). Mask-based slice selection needs masks at inference too; a
missing mask follows the missing policy (`full_image` → centre selection).

### Provenance protocol

* **Frozen external segmenter:** record model id/version, its training data and
  any known overlap with this cohort (`known_overlap`); masks are fold-agnostic.
* **Segmenter trained on cohort data:** masks for outer fold *k* must come from a
  model fitted only on the patients allowed for fold *k* (`fold=k`,
  `training_provenance=fold_trained:k`, `mask_provenance=fold_trained`).
* **Unknown provenance:** allowed, but `describe()["unknown_provenance"]` and
  `limitations` flag it. Report it as a limitation of the result.
* Segmentation quality (Dice etc.) is evaluated separately from the classifier,
  with its own data/artifacts/metrics. Without reference masks, report mask
  coverage (audit) and the geometry checks only.

## 7. Models and training

`make_network(name, spatial_dims, in_channels, num_classes, extra=mri_extra_json)`:
`fcn` (port of `Simple3DFCN`, 2D/3D; legacy hard-coded 1 input channel and failed
when the workflow passed `in_channels`), MONAI `DenseNet121`, `resnet10`, `resnet18`.
`ImageClassifier` reproduces `NiftiClassifier`: Adam (or AdamW), weighted CE with
balanced class weights `total/(K*max(count,1))` and `positive_boost` on the
positive class (`n_fold_cv_run._compute_balanced_class_weights`, L889-903), plus
`sensitivity_lambda*(1 - soft sensitivity)` (`loss=ce` drops it). Logged:
`val_auc_roc` (macro AUROC), `val_sensitivity`, `val_balanced_accuracy`,
`val_specificity`. `ModelCheckpoint(monitor=val_auc_roc, max, save_top_k=1,
save_last=True)`; early stopping off by default (legacy declared it but left it
commented out, `n_fold_cv_run.py` L560-578); scheduler `none|cosine`; CSV logger.
`trainer_extra_json` cannot override `callbacks, logger, default_root_dir,
enable_checkpointing`. The training loader is not shuffled (legacy).

Probabilities are computed as a float64 softmax of the logits (float32 saturates to
exactly 1.0 for confident studies and creates artificial ROC-AUC ties), both for
validation metrics and `predict_proba`, before study aggregation.

`ImageBranch.fit` writes `best.ckpt, last.ckpt, image_branch.json, history.csv`
(+ `annotation_coverage.csv`, `mask_audit_fit.csv`). `load` rejects artifacts
trained with different geometry/channel/mask settings or class count.

## 8. Synthetic data

`write_nifti_series(image_root, studies, shape, boxes=None, seed=0)`,
`make_annotation_boxes(studies, shape, seed)` (Duke format, label-independent),
`write_2d_dataset(root, studies, size, n_images_per_study, seed, vary_count=False)`
(even rows PNG, odd rows TIFF; `series_id = <study_id>.2d`),
`write_masks(root, manifest_or_studies, seed=0, n_missing=1, n_empty=1,
image_root=None, boxes=None, folds=None, nifti_studies=None)`. To make one mask
manifest that covers both ready 2D images and NIfTI slices, call
`write_masks(out/"masks", image_manifest, seed=seed, nifti_studies=studies,
image_root=out/"nifti", boxes=boxes)`.

## 9. External cohorts (TCGA, I-SPY2, MAMA-MIA; added 2026-12-22)

The image path is unchanged; external NIfTI from our converter (`prepare/dicom_to_nifti.py`, same SimpleITK voxel
order and LPS→RAS affine as Duke) or MAMA-MIA's reoriented files go through the same loader, cache (content-keyed,
so external entries share `prepared_root` without collisions) and resize. What differs, and how it is handled
(`imaging/external_audit.py`, `data/external.py`, `cli.build_external`):

* **Orientation.** The loader does **not** reorient (§1). A Duke model therefore expects Duke axis semantics. Before
  an external check every study's first-series header is compared with the axis codes (`nib.aff2axcodes`) of the
  Duke training series: a different code (sagittal TCGA/I-SPY series, LAS/PSR MAMA-MIA files that were not
  reoriented) is `orientation_mismatch` and is excluded (`external_orientation_policy=exclude`, default) or kept and
  flagged (`keep`). Codes are compared exactly, so a flipped axis also counts. Reorienting to the Duke codes is not
  done here (it belongs to preparation, as MAMA-MIA's converter does).
* **Spacing, matrix and field of view.** Not harmonised: every volume is resized to `target_size` as for Duke. Shape
  and spacing per study are written to `external_geometry_audit.csv` for stratified reporting (unilateral I-SPY2
  crops and sagittal slabs are a domain shift; lesion-centred inputs — `mask_mode=roi_crop` — are the planned
  remedy).
* **Phases.** `series_uids` is pre first, then posts. The first `phase_count` phases are used; studies with fewer are
  excluded (`insufficient_phases`), never zero-padded (the Duke legacy profile pads, which on external data would
  look like no enhancement). Phase timing differs between cohorts (I-SPY2 ~90 s vs Duke); choosing phases by time is
  the preparation side's job (section 9b) and is not checked here. Subtraction modes need identical phase grids:
  `phase_grid_mismatch` excludes the study instead of failing the run.
* **Missing files.** `missing_series_file` excludes the study (audited) instead of a loader error mid-run.
* **Boxes.** External cohorts have no Duke annotation boxes: `box_mode` models are rejected for the external check.
  `use_annotation_boxes` (training-only erasing) is fine: inference never uses boxes.
* **Masks.** `mask_provider=local_files` reads `<dataset>/masks_manifest.csv` (LocalFileMaskProvider format, key
  series = phase 0). The usual mask policies apply; a mask whose `source` differs from the model's `mask_kind` is an
  invalid mask (`mask_invalid_policy`), so a model trained on MRI-CORE predictions is not silently fed expert masks.

## 9b. Phase selection for pooled runs (time-based; added 2026-12-23, P2)

Collections acquire their post-contrast phases at different times (first post, median [5th-95th percentile] from
the MAMA-MIA table: ISPY2 129 s [90-248], DUKE 210 s [156-454], ISPY1 376 s [266-572], NACT 420 s [360-589]), so
phase *k* is not the same contrast state across sites. The pooled study therefore picks
its three DCE inputs by acquisition time (`src/mribreast/prepare/phases.py`, rule version `pooled-phases-v1`;
pre-specified in `docs/research/pooled-design.md` section 2.3):

| Input | Time rule (primary) | Index rule (fallback, sensitivity analysis) |
|---|---|---|
| pre | phase 0 (t = 0; times are made relative to it) | phase 0 |
| early post | the post phase in **120-180 s** nearest to 150 s (tie: earlier); none in the window: the **first** post | phase 1 |
| late post | among the post phases **after the early one**, the one in **450-600 s** nearest to 525 s; none: the **last** post; no post after the early one: the early one (`same_as_early`) | phase 2 (phase 1 with two phases) |

* The time rule is used when the study has one time per phase and the times increase strictly; otherwise the index
  rule is primary for that study and `time_status` says why (`missing`, `length_mismatch`, `not_increasing`).
  Studies with fewer than two phases are excluded. Both selections are always recorded (`phase_records.csv`,
  `docs/slurm.md` "Pooled cohort images").
* "After the early one" is a clarification of the design text: without it a study with a late first post (one Duke example: 584 s)
  would use the same phase as early and late. It must be written into the analysis plan with the rest of the rule.
* Times come from the MAMA-MIA table (`acquisition_times`, ISPY1/ISPY2/NACT and the 291 Duke NAC cases), the TCGA
  DICOM headers (`tcga_study_table.csv` `phase_times_s`) and, for Duke, the converter sidecar (`acquisition_time_s`:
  earliest `AcquisitionTime`, else `ContentTime`, else `SeriesTime`; a clock time before the pre's counts as after
  midnight). Sidecars of earlier conversions are backfilled from the DICOM headers when the conversion is re-run.
* The rule applied to the MAMA-MIA table (MOESM2 `acquisition_times`, all 1,506 cases; aggregates computed locally,
  no image read): time rule primary for DUKE 291/291, ISPY1 158/171, ISPY2 960/980, NACT 64/64 (times missing for the
  others: index rule). Early = window / first post: ISPY2 483/477, DUKE 60/231, ISPY1 4/154, NACT 0/64. Late = window
  / last post: ISPY2 868/92, DUKE 159/132, ISPY1 37/121, NACT 0/64. Same phases as the index rule: ISPY2 6, DUKE 24,
  ISPY1 146, NACT 58. So the time rule changes almost every ISPY2 and Duke selection (mainly the late phase) and
  rarely the sagittal ones. The full Duke cohort's times come from the sidecars on Helios (not yet available).
* Config: `phase_records_file` + `phase_selection=time` (default; the primary columns `pre/early/late_series`, which
  already contain the per-study index fallback) or `index` (phases 0-2 for every study, sensitivity analysis). The cohort's
  `series_uids` are then exactly `(pre, early, late)`; early and late may be the same series.
* Geometry: MAMA-MIA and TCGA volumes are reoriented losslessly to LPS during preparation (permutation/flip, no
  resampling); sagittal ISPY1/NACT keep their in-plane resolution on axes 1-2 (plane is recorded per study).

## 9c. Pooled crop input (`channel_set=dce4`; `imaging/pooled_input.py`; added 2026-12-23, P5)

One study = three series (§9b) from the study's own `image_root` plus one mask of the unified manifest
(`mask_provider=local_files`, `mask_kind=mixed`, `mask_mode=roi_crop`; docs/segmentation-mri-core.md §9). Order:

1. mask checks on the pre-contrast grid (key, geometry, codes, source, filters, policies);
2. window: `target_size` voxels of `crop_spacing` mm (default 1 mm isotropic), centred on the middle of the lesion's
   bounding box in patient space; if the lesion is larger than the window (multifocal), on its largest connected part.
   The physical size is fixed, so lesion size stays visible; `mask_audit.csv` reports `lesion_extent_mm` and
   `lesion_truncated`;
3. each phase is cropped on its **native** grid and sampled once (trilinear) at the output positions; 0 outside the
   volume. Output axes are always left, posterior, superior, whatever the acquisition plane, and phases with different
   grids stay aligned. There is no anti-aliasing filter: with 1 mm output, finer in-plane voxels are point-sampled;
4. channels: pre, early, late scaled with p1/p99 of the study's pre-contrast volume and clipped to [0, 4];
   enhancement `(early − pre) / max(pre, 5 % of pre p99)` on raw intensities, clipped to [−1, 4];
5. the nearest-neighbour mask is a fifth cached plane, used only by the segmentation loss, never a network input;
6. cache `<prepared_root>/dce4` (§3 keys: sources, mask fingerprint, all parameters, rule version `dce4-v1`), filled by
   `prepare`; about 18 MB per study at 96³. Augmentation (`light`: flips of every axis, ±10 % intensity of the phase
   channels) comes after the cache, on fit rows only. It is seeded with (seed, epoch, item, draw), where `draw` counts
   the earlier draws of the item in that epoch: a study that a balanced batch sampler repeats gets another
   augmentation each time. The result does not depend on `num_workers` or prefetching, and a restarted fit repeats it
   (a fold or ensemble member always restarts at epoch 0; there is no resume inside a fit).

2D (`image_dim=2d`): axial slices `[C, H=posterior, W=left]` of the same patient-space grid (`target_size_2d`,
`crop_spacing`), so sagittal studies are reformatted. `mask_max_area`: slice with the largest lesion area and its
neighbours, `crop_spacing` apart (`slices_per_study` odd); `mask_all`: `slices_per_study` positions spread evenly over
the lesion.

Mask policies: `full_image` is rejected (there is no crop without a lesion); `error` or `drop`. `mask_origin_filter`
(`expert_mama_mia, expert_duke_mapped, tcga_lesion, predicted_mri_core`) and `mask_qc_filter=unflagged` remove masks, and
`mask_missing_policy` then decides about the study. The manifest may spell a patient id as its source does; it must map
to the same canonical key.

## 9d. Pooled image models (`models/multitask.py`; added 2026-12-23, P5)

| `image_arch` | Input | Network |
|---|---|---|
| `cnn` | dce4, 3D or 2D | `mri_model` backbone (`densenet121`, `resnet10/18`, `fcn`) → global mean → one linear head per target; `seg_loss_weight > 0` adds a small top-down decoder with a soft Dice loss on **expert** masks only |
| `mricore_adapter` | dce4, 2D | MRI-CORE ViT-B per slice (trainable 4→3 channel projection, adapters in blocks 0, 1, 10, 11; all pretrained tensors frozen) → attention pooling over the slices → heads |
| `feature_mlp` | `image_feature_groups` | fold-local median imputation + z-score → MLP (`mlp_hidden_layers`, ReLU, dropout 0.2) → heads |
| `feature_lr` | `image_feature_groups` | L2 logistic regression (docs/data-and-tabular.md §5) in the image slot; single task |

* **Loss**: per head, class-balanced cross-entropy summed over the labelled rows of the batch / their number; mean over
  the heads that have labelled rows. Class weights come from the labelled fit rows. `loss=ce` and `positive_boost=1`
  are required. Which labels a fit may use: docs/protocol.md §1.4.
* **Batches** (`batch_sampling`): `balanced_collection` (DUKE, ISPY1, ISPY2, NACT) or `balanced_group` (ISPY1 + NACT
  together) fill every batch in equal proportion (the remainder rotates), reshuffled passes inside each collection,
  `ceil(n / batch_size)` batches per epoch; counts and weights in `image_branch.json::sampling`. NACT has few patients,
  so `balanced_collection` repeats each of them several times per epoch (with a different `light` augmentation each
  time; without augmentation the repeats are identical). `shuffle` = no balancing; `legacy` is rejected.
* **Checkpoint**: highest study-level AUC of the main head on the selection rows; weights only (`best.ckpt`).
* **MedicalNet** (`pretrained_weights_file`, 3D resnet10/18): local file, never downloaded; `conv1` replicated over 4
  channels / 4; every backbone tensor must match, else an error. The pooled resnets use MedicalNet's architecture
  (stride-2 `conv1`, its shortcut type) with and without weights, so the comparison is about weights only.
* **MRI-CORE** (`sam_checkpoint_file`, `mricore_checkpoint_file`, `mri_foundation_repo`): SAM encoder first, then the
  MRI-CORE blocks and patch embedding, SAM position embedding interpolated to `target_size_2d` (square, multiple of 16).
  Frozen tensors are not stored per fold; the weight files must still exist, with the same hash, at validation.
* Studies without any frozen feature, or dropped by a mask policy, get no prediction and leave every branch.
* Verified on CPU with synthetic volumes and random weights only (`tests/unit/test_pooled_input.py`,
  `test_pooled_models.py`, `test_pooled_draw_augmentation.py`, `tests/e2e/test_e2e_pooled_models.py`): no real image,
  published weight file or GPU run.

## 9e. Duke boxes in pooled runs (`duke_lesion_source=annotation_box`; added 2026-12-23, P5c)

Sensitivity analysis: DUKE rows take the lesion location from the Duke annotation box, all other collections keep their
masks. Default `mask` = §9c for every row. `box_mode` / `use_annotation_boxes` stay rejected for pooled cohorts.

**Why mixing is sound.** In §9c the lesion location only sets the centre of a window of fixed physical size. Neither the
mask nor the box is a network input, and no crop size depends on it, so a box gives the same four channels on the same
1 mm grid. What can differ is the centre: a box and a mask of one lesion need not share a midpoint, so the lesion may
sit a few mm off. The rule applies to every DUKE row in every role (no per-study choice, no fall-back to the mask), but
collection and location source are confounded, as with the mask provenance in §9c.

* **Box reading** as §4 with `box_convention=tcia` (1-based, slice order from the converter sidecar, flip when
  descending; `legacy` is rejected). `annotation_coverage` must say `eligible`: pre, early and late on one grid with one
  slice order, box inside the volume, one study per patient. The half-open array box becomes a filled volume on the
  pre-contrast grid and goes through steps 2-6 of §9c. A box gives one connected part, so the "largest part" rule for
  multifocal lesions does not apply.
* **Not eligible**: `box_missing_policy=error` (default) stops, `drop` leaves the study out of every role; `full_image`
  is rejected. The box is needed at training **and** inference.
* **2D**: every slice of a box has the same area, so `mask_max_area` centres on the middle slice of the box; `mask_all`
  spreads the slices over the box.
* **Masks**: `mask_manifest_file` is still required for the other collections; Duke masks are not read, and
  `mask_origin_filter` / `mask_qc_filter` do not apply to Duke rows.
* **Rejected**: `seg_loss_weight > 0` (a box is not a contour), `feature_mlp` / `feature_lr` (their features were
  extracted with masks).
* **Cache and audit**: the box is part of the cache key; entries made from masks keep their keys. `mask_audit.csv` has
  `source=annotation_box` and the coverage status for these rows; `image_branch.json` records `duke_lesion_source`.
* The slice-order sidecars are not part of `input_fingerprints` (as for `box_mode`).
* Verified with synthetic volumes only (`tests/unit/test_pooled_duke_box.py`, `tests/e2e/test_e2e_p5c.py`).
