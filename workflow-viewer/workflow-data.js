// GENERATED from workflow.json by sync_data.py - do not edit by hand.
window.WORKFLOW = {
 "meta": {
  "project": "mribreast 2.0 (folder mri_brest_2_0)",
  "title": "MRI breast pipeline: Oncotype DX, pCR and receptor status from MRI",
  "analysedOn": "2026-12-24",
  "schemaVersion": 1,
  "oneLiner": "Two studies on one code base. Oncotype study: high (>18) or low (<=18) Oncotype DX recurrence score from DCE-MRI and tabular features on Duke, with patient-grouped nested cross-validation and late fusion. Pooled study: pCR and receptor status from pre-treatment DCE-MRI, trained on several public collections and tested on a collection the model has never seen.",
  "howToRead": "Top part, left to right: the Oncotype study. Its full campaigns (screening v2, multi-target) are switched off by a decision of 2026-12-24; only two runs for the appendix of the Virtual biopsy paper are planned (configs/oncotype_two). The diagram shows how the code works, not what will run. On Helios, pipeline.sh fetches the non-image files, downloads and converts the Duke images, computes MRI-CORE masks and embeddings, warms the image cache, then submits the screening campaign and the multi-target campaign (targets_v1). The controller turns each campaign config into one command per experiment. Train fits one image model and one tabular model per cross-validation fold. Validate scores the held-out patients, fuses the two models and tunes decision thresholds. The external-cohort column prepares I-SPY2, TCGA and MAMA-MIA and applies a finished Duke image model to them unchanged. Summarize ranks all configurations and lists external checks apart. Bottom part: the pooled study (pCR paper and Virtual biopsy). It adds its own data, segmentation and feature stages, stops at gates and at a guard on the analysis plan, and then uses the same controller, train and validate code as the top part. TCGA is its last step. Nothing in the bottom part has run on Helios or on real images yet; its hours are estimates.",
  "entryPoints": [
   {
    "command": "bash pipeline.sh plan | submit | status [--from STAGE] [--only a,b] [--datasets ...] [--runs ...]",
    "file": "pipeline.sh",
    "role": "One entry point on the Helios login node (inside tmux): env -> fetch -> duke -> mricore -> warmup -> campaign -> targets -> external -> pooled_data -> pooled_seg -> pooled_features -> pooled -> extcheck. Each stage is skipped when its outputs exist; re-run to resume"
   },
   {
    "command": "bash run_experiment.sh --train|--validate|--summarize|--prepare [--local] [--config FILE]",
    "file": "run_experiment.sh -> run_experiment.slurm",
    "role": "Bash controller (Slurm arrays, or --local on this machine)"
   },
   {
    "command": "python -m mribreast {prepare,train,validate,summarize,make-synthetic,import-legacy,prepare-data,fields} --<key> <value>",
    "file": "src/mribreast/cli.py",
    "role": "Python composition root; the only place that builds concrete sources, mask providers and branch trainers"
   },
   {
    "command": "python -m mribreast prepare-data {nbia-download,dicom-to-nifti,nifti-info,mama-mia-*,segment-mri-core,mricore-embed,pooled-phases,pooled-seg-*,radiomics,tcga-les-*}  |  python -m mribreast.prepare.external {external-fetch,-select,-check,-download,-reorient,-cohort}",
    "file": "src/mribreast/prepare/cli.py",
    "role": "Separate data-preparation tools with their own optional dependencies (.[prepare], .[segment])"
   },
   {
    "command": "experiment.conf, configs/*.conf",
    "file": "experiment.conf",
    "role": "Bash-readable configuration: PATHS, TRAIN, TRAIN_GRID, VALIDATE, VALIDATE_GRID, SUMMARIZE"
   },
   {
    "command": "bash configs/campaign/submit.sh [--dry-run] [A01 B01 ...]",
    "file": "configs/campaign/README.md",
    "role": "NOT PLANNED since 2026-12-24 (needs ONCOTYPE_V2=1). Screening campaign (v2 roots runs/campaign_v2, $SCRATCH/campaign_v2): submits MRI-CORE prerequisites, train -> validate per run file, one summarize (+ paper). pipeline.sh calls it with --after/--embed-dep/--seg-dep/--prereqs-only"
   },
   {
    "command": "bash configs/targets/submit.sh [--dry-run] [--after=SPEC] [T01 T04 ...]",
    "file": "configs/targets/README.md",
    "role": "NOT PLANNED since 2026-12-24 (needs ONCOTYPE_V2=1). Multi-target campaign W1 (roots runs/targets_v1, $SCRATCH/targets_v1, split_scheme=master): train -> validate per run file T01-T05, one summarize (per-target tables, Table S6). T03 (image) only with FULL_COHORT_IMAGES=1. pipeline.sh stage targets"
   },
   {
    "command": "bash configs/oncotype_two/submit.sh [--dry-run]",
    "file": "configs/oncotype_two/submit.sh",
    "role": "The two planned Oncotype runs, B1 and A1, for the appendix of the Virtual biopsy paper; after the new Duke conversion. About 1.7 GPU-h (estimate)"
   },
   {
    "command": "bash configs/pooled/submit.sh [--list | --status | --dry-run] [--tier=...] [--set-hours-3d=X] [P01 ...]",
    "file": "configs/pooled/README.md",
    "role": "Pooled study: train -> validate per run file, one job ledger and a hard limit of 400 GPU-h. Runs wait while a gate or the analysis plan is open. pipeline.sh stage pooled"
   },
   {
    "command": "python -m mribreast paper --study pcr|receptor --journal radiology-ai|eur-radiol",
    "file": "src/mribreast/reporting/pooled.py",
    "role": "Tables and figures of the two pooled papers from finished evaluations"
   },
   {
    "command": "src/mribreast/config/fields.tsv",
    "file": "src/mribreast/config/fields.tsv",
    "role": "Single field registry read by both Bash and Python (key, section, type, default, choices, identity)"
   },
   {
    "command": "DATASET=ispy2|tcga_breast|mama_mia|duke bash prepare_external.slurm fetch | submit | run",
    "file": "prepare_external.slurm",
    "role": "One CPU job chain per dataset: fetch -> select -> check -> download -> convert -> cohort (reorient + cohort.csv). Called by pipeline.sh; usable alone"
   },
   {
    "command": "python -m mribreast archive --source DIR --dest NEW [--freeze_source] | --verify NEW",
    "file": "src/mribreast/cli.py",
    "role": "Copies a results tree with a SHA-256 manifest and writes FROZEN; every stage refuses to write below a FROZEN file"
   }
  ],
  "labelNote": "Label: Oncotype DX recurrence score <=18 -> class 0, >18 -> class 1 (optional 3-class <=18 / (18,31] / >31). These cut-offs are research definitions of this project, not clinical guidance. oncotype_score is never used as a predictor. Pooled study: pCR = ypT0/is ypN0; triple-negative = HR- and HER2-. Collection and scanner are never predictors.",
  "placeholderNote": "All examples in this viewer are illustrative placeholders (IDs such as PLACEHOLDER-P001). No real patient data is shown or was read to build it.",
  "sources": [
   "docs/research/pooled-design.md",
   "docs/pooled-runbook.md",
   "configs/pooled/**",
   "docs/article/analysis-plan-pooled.md",
   "configs/targets/README.md",
   "src/mribreast/data/targets.tsv",
   "src/mribreast/data/allowed_predictors_v2.json",
   "docs/research/multi-target-design.md",
   "README.md",
   "CLAUDE.md",
   "docs/architecture.md",
   "docs/protocol.md",
   "docs/imaging.md",
   "docs/slurm.md",
   "docs/segmentation-mri-core.md",
   "docs/acceptance.md",
   "src/mribreast/**",
   "pipeline.sh",
   "prepare_external.slurm",
   "configs/campaign/README.md",
   "configs/datasets/*.selection.csv",
   "docs/datasets/external-contract.md",
   "docs/datasets/ispy2.md",
   "docs/datasets/tcga-breast-radiogenomics.md",
   "docs/datasets/mama-mia.md",
   "docs/datasets/tcia-scout.md"
  ]
 },
 "lanes": [
  {
   "id": "prep",
   "title": "1. Data preparation",
   "subtitle": "Helios, pipeline.sh, run once",
   "col": 0,
   "span": 1
  },
  {
   "id": "orchestrate",
   "title": "2. Orchestration",
   "subtitle": "campaign -> commands",
   "col": 1,
   "span": 1
  },
  {
   "id": "train",
   "title": "3. Train",
   "subtitle": "per outer fold",
   "col": 2,
   "span": 2
  },
  {
   "id": "validate",
   "title": "4. Validate",
   "subtitle": "per outer fold",
   "col": 4,
   "span": 1
  },
  {
   "id": "external",
   "title": "5. External cohorts",
   "subtitle": "Helios only, test-only",
   "col": 5,
   "span": 1
  },
  {
   "id": "summarize",
   "title": "6. Summarize",
   "subtitle": "across runs",
   "col": 6,
   "span": 1
  },
  {
   "id": "pooled",
   "title": "7. Pooled study: pCR paper and Virtual biopsy",
   "subtitle": "separate from Oncotype; tested on synthetic data only, not run on Helios or on real images yet; all hours are estimates",
   "col": 0,
   "span": 7,
   "row": 7,
   "rowSpan": 2
  }
 ],
 "stages": [
  {
   "id": "make_synthetic",
   "name": "Make synthetic data",
   "lane": "prep",
   "col": 0,
   "row": 6,
   "kind": "alternative",
   "command": "python -m mribreast make-synthetic --out runs/synthetic/data",
   "summary": "Creates a small, completely made-up dataset that has the same file formats as the real Duke data. This lets you run and test the whole pipeline on a laptop without any patient data.",
   "purpose": "Stand-in for the real Duke inputs in CPU acceptance runs and tests.",
   "inputs": [
    {
     "name": "Command-line options",
     "description": "number of fake patients, random seed, volume size"
    }
   ],
   "outputs": [
    {
     "name": "Synthetic Duke-style workbooks",
     "description": "clinical features, NBIA metadata digest, imaging features, annotation boxes (.xlsx)"
    },
    {
     "name": "nifti/<SeriesInstanceUID>.nii.gz",
     "description": "fake 3D MRI phases with a bright ellipsoid 'lesion'"
    },
    {
     "name": "images2d/ + image manifest",
     "description": "ready 2D images for image_source=manifest_2d"
    },
    {
     "name": "masks/ + mask manifest",
     "description": "lesion masks for mask_provider=local_files"
    }
   ],
   "parameters": [
    {
     "key": "n_patients",
     "default": "48"
    },
    {
     "key": "seed",
     "default": "0"
    },
    {
     "key": "shape",
     "default": "24 24 12",
     "note": "3D volume size"
    },
    {
     "key": "size_2d",
     "default": "32 32"
    },
    {
     "key": "images_per_study",
     "default": "3"
    }
   ],
   "libraries": [
    "numpy",
    "pandas",
    "nibabel",
    "openpyxl",
    "pillow"
   ],
   "source": [
    {
     "file": "src/mribreast/cli.py",
     "symbol": "cmd_make_synthetic",
     "line": 439
    },
    {
     "file": "src/mribreast/synthetic/dataset.py",
     "symbol": "make_synthetic_dataset",
     "line": 30
    },
    {
     "file": "src/mribreast/synthetic/duke.py",
     "symbol": "write_duke_tables",
     "line": 143
    },
    {
     "file": "src/mribreast/synthetic/imaging.py",
     "symbol": "write_nifti_series / write_2d_dataset / write_masks",
     "line": 107
    }
   ],
   "details": [
    "Alternative to the Helios data stages: point experiment.conf PATHS (or configs/synthetic_cpu_*.conf) at runs/synthetic/data.",
    "Used by the CPU acceptance configs configs/synthetic_cpu_2d.conf and synthetic_cpu_3d*.conf and by tests/e2e (including the external-check e2e test).",
    "Synthetic boxes follow the Duke convention with about 1/4 of patients stored top-down, so every box test exercises the slice flip."
   ],
   "example": "PLACEHOLDER output: runs/synthetic/data/nifti/PLACEHOLDER-SERIES-UID.nii.gz (24x24x12 voxels, synthetic).",
   "uncertain": []
  },
  {
   "id": "nbia_download",
   "name": "Duke images: select & download",
   "lane": "prep",
   "col": 0,
   "row": 2,
   "kind": "core",
   "command": "bash pipeline.sh (stage duke)  ->  DATASET=duke prepare_external.slurm: external-select, external-check, external-download",
   "summary": "Works out exactly which Duke MRI series the experiments need (the 261 patients with an Oncotype score, the phases the campaign profiles read), checks that list against the committed selection, and downloads only those series from the public TCIA archive.",
   "purpose": "Derive the Duke download list from configs/datasets/duke.selection.csv and fetch it on Helios.",
   "inputs": [
    {
     "name": "meta/ (from Fetch)",
     "description": "NBIA digest Duke-Breast-Cancer-MRI_v2_20220609 + Clinical_and_Other_Features.xlsx"
    },
    {
     "name": "configs/datasets/duke.selection.csv",
     "description": "cohort=outcome (261 patients); profiles general:explicit:4 | duke_legacy_3d:metadata:5"
    }
   ],
   "outputs": [
    {
     "name": "<EXTERNAL_ROOT>/duke/download_list.csv, check_report.csv",
     "description": "series to download; external-check fails on anything outside the selection"
    },
    {
     "name": "<EXTERNAL_ROOT>/duke/download/<SeriesUID>/",
     "description": "DICOM of the selected series only"
    }
   ],
   "parameters": [
    {
     "key": "COMPUTE_INTERNET",
     "default": "0",
     "note": "0: download on the login node (tmux); 1: as Slurm jobs (compute-node HTTPS unverified)"
    },
    {
     "key": "expected",
     "default": "1,380 series / 101.5 GB",
     "note": "union of both profiles; general:explicit:4 alone 1,028 series / 85.0 GB"
    },
    {
     "key": "--cohort all",
     "default": "not used",
     "note": "368 GB, used by no experiment"
    }
   ],
   "libraries": [
    "urllib (stdlib)",
    "zipfile",
    "pandas"
   ],
   "source": [
    {
     "file": "pipeline.sh",
     "symbol": "stage_duke",
     "line": 381
    },
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "select",
     "line": 564
    },
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "check",
     "line": 591
    },
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "download",
     "line": 647
    },
    {
     "file": "src/mribreast/prepare/nbia.py",
     "symbol": "download_studies",
     "line": 194
    }
   ],
   "details": [
    "The download list is derived from the committed selection, never hand-written.",
    "Old nbia-download --cohort outcome fetched whole studies: 1,458 series / 103.9 GB, of which 78 series (2.4 GB) are never used (docs/slurm.md, Duke audit).",
    "Skipped by pipeline.sh when data/duke/nifti/_conversion/conversion_report.csv exists.",
    "Zip members are checked for unsafe paths before extraction (_safe_members)."
   ],
   "example": "PLACEHOLDER: download/PLACEHOLDER-SERIES-UID/1-001.dcm ... 1-160.dcm",
   "uncertain": [
    "Selection checked on the real digest locally (1,380 series); the Helios download itself has not run (fake Slurm only, docs/acceptance.md §4h, §4k)."
   ]
  },
  {
   "id": "dicom_to_nifti",
   "name": "DICOM -> NIfTI + sidecars",
   "lane": "prep",
   "col": 0,
   "row": 3,
   "kind": "core",
   "command": "pipeline.sh (stage duke, CPU job)  ->  python -m mribreast prepare-data dicom-to-nifti --download_root ... --image_root ...",
   "summary": "Converts each downloaded scan from many DICOM slice files into one 3D NIfTI file and writes a small sidecar per series that records the order of the DICOM files. The corrected box reading needs that sidecar to know whether a series was stored top-down.",
   "purpose": "Produce <image_root>/<SeriesInstanceUID>.nii.gz plus _conversion/<uid>.json sidecars.",
   "inputs": [
    {
     "name": "DICOM series directories",
     "description": "from the download stage"
    }
   ],
   "outputs": [
    {
     "name": "<image_root>/<SeriesInstanceUID>.nii.gz",
     "description": "one 3D volume per MRI series (phase)"
    },
    {
     "name": "<image_root>/_conversion/<uid>.json",
     "description": "sidecar: DICOM files in ascending slice position (needed by box_convention=tcia)"
    },
    {
     "name": "_conversion/conversion_report.csv",
     "description": "per-series status; pipeline.sh skips the stage when it exists"
    },
    {
     "name": "data/duke/nifti -> <EXTERNAL_ROOT>/duke/nifti",
     "description": "link made by pipeline.sh; a link to the legacy tciaNifti store without sidecars is refused"
    }
   ],
   "parameters": [
    {
     "key": "--backend",
     "default": "nibabel",
     "note": "or sitk"
    },
    {
     "key": "--overwrite",
     "default": "off"
    }
   ],
   "libraries": [
    "pydicom",
    "nibabel",
    "SimpleITK (optional backend)"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/cli.py",
     "symbol": "_dicom_to_nifti",
     "line": 57
    },
    {
     "file": "src/mribreast/prepare/dicom_to_nifti.py",
     "symbol": "convert_tree",
     "line": 270
    },
    {
     "file": "src/mribreast/prepare/dicom_to_nifti.py",
     "symbol": "inspect_series",
     "line": 102
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_duke",
     "line": 381
    }
   ],
   "details": [
    "Raises SeriesUidMismatch / GeometryError instead of writing a doubtful volume.",
    "Re-running on existing NIfTI skips the pixels and writes only missing sidecars from the DICOM headers (reconstructed_from_headers: true); needs the DICOM download.",
    "Matches the legacy SimpleITK path on synthetic oblique series: voxels exact, affine within 1e-4 mm (docs/acceptance.md)."
   ],
   "example": "PLACEHOLDER: nifti/PLACEHOLDER-SERIES-UID.nii.gz",
   "uncertain": [
    "Tested on synthetic series only; sidecar presence on the real Duke NIfTI on Helios not yet verified (docs/acceptance.md §4g)."
   ]
  },
  {
   "id": "segment_mri_core",
   "name": "Lesion masks (MRI-CORE/SAM)",
   "lane": "prep",
   "col": 0,
   "row": 4,
   "kind": "optional",
   "command": "pipeline.sh (stage mricore) -> configs/campaign/submit.sh --prereqs-only -> segment_mri_core.slurm -> prepare-data segment-mri-core ...",
   "summary": "Uses a pretrained segmentation model (MRI-CORE, based on SAM) to draw a lesion outline inside each radiologist's bounding box. The result is a mask file per study that the image model can later use to focus on the tumour.",
   "purpose": "Box-prompted lesion segmentation -> mask manifest for mask_provider=local_files.",
   "inputs": [
    {
     "name": "Cohort",
     "description": "built from clinical + metadata tables (same DukeCohortSource as training), or --cohort_csv"
    },
    {
     "name": "Annotation_Boxes.xlsx",
     "description": "Duke lesion bounding boxes (zero-based, inclusive)"
    },
    {
     "name": "NIfTI volumes",
     "description": "image_root"
    },
    {
     "name": "mri_foundation checkout + weights",
     "description": "external, read-only (MRI_FOUNDATION_REPO)"
    }
   ],
   "outputs": [
    {
     "name": "masks/<study_id>.nii.gz",
     "description": "uint8 {0 background, 1 lesion} on the first series' grid"
    },
    {
     "name": "mask_manifest.csv",
     "description": "LocalFileMaskProvider format + prompt_source=annotation_box"
    },
    {
     "name": "segmentation_qc.csv, annotation_coverage.csv, segmentation_manifest.json, COMPLETE",
     "description": "QC and provenance"
    }
   ],
   "parameters": [
    {
     "key": "--weights",
     "default": "mri_core",
     "note": "mri_core | sam | state_dict"
    },
    {
     "key": "--input",
     "default": "post_minus_pre:1",
     "note": "first post-contrast minus pre-contrast"
    },
    {
     "key": "--context",
     "default": "3.0",
     "note": "window side / longest box side"
    },
    {
     "key": "--min_window",
     "default": "64"
    },
    {
     "key": "--threshold",
     "default": "0.0",
     "note": "logit threshold"
    },
    {
     "key": "--mask_output",
     "default": "best_iou"
    },
    {
     "key": "clip_to_box / --box_margin",
     "default": "on / 0.1"
    },
    {
     "key": "--slice_margin",
     "default": "0"
    }
   ],
   "libraries": [
    "torch",
    "torchvision",
    "einops",
    "nibabel",
    "mri_foundation (external)"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/cli.py",
     "symbol": "_segment",
     "line": 153
    },
    {
     "file": "src/mribreast/prepare/segmentation/pipeline.py",
     "symbol": "run_nifti",
     "line": 352
    },
    {
     "file": "src/mribreast/prepare/segmentation/pipeline.py",
     "symbol": "segment_volume",
     "line": 176
    },
    {
     "file": "src/mribreast/prepare/segmentation/mri_core.py",
     "symbol": "MRI-CORE loader"
    }
   ],
   "details": [
    "Per slice: square context window around the box, percentile clipping [0.5, 99.5], min-max to uint8, 3 channels, resize to 1024^2, ImageNet normalisation, box prompt, 3 masks, choose best IoU, threshold logits, paste back, clip to box +- margin.",
    "Resumable: a study is skipped when its sidecar settings_fingerprint matches; files published with os.replace; manifest and COMPLETE written last.",
    "Never use the repo's num_cls=1 setup zero-shot (random mask tokens); the project's own loader reproduces the num_cls=3 build.",
    "Masks only exist where a Duke box exists, so a classifier using them needs the box at inference (requires_box_at_inference=true).",
    "GPU job after the Duke conversion (afterany). pipeline.sh clones the mri_foundation repo and fetches the SAM ViT-B weights if missing; the MRI-CORE checkpoint must be copied to Helios by hand (submit stops before anything starts when it is missing).",
    "Takes --box_convention: masks are reused only for the same array box, so they are recomputed after the box fix.",
    "v2 output: $SCRATCH/segmentation/mri_core_v2/mask_manifest.csv (base.conf MRICORE_MASKS)."
   ],
   "example": "PLACEHOLDER: masks/PLACEHOLDER-STUDY-001.nii.gz, coverage 'eligible'",
   "uncertain": [
    "Not verified on any real Duke slice: mask quality unchecked (docs/acceptance.md §4b).",
    "Zero-shot quality measured on toy 2D images only; MRI-CORE pretraining overlap with Duke unknown."
   ]
  },
  {
   "id": "mricore_embed",
   "name": "MRI-CORE embeddings",
   "lane": "prep",
   "col": 0,
   "row": 5,
   "kind": "optional",
   "command": "pipeline.sh (stage mricore) -> configs/campaign/submit.sh --prereqs-only -> prepare-data mricore-embed ...",
   "summary": "Runs a frozen, pretrained MRI foundation model (MRI-CORE) over the slices inside each radiologist's lesion box and turns them into a list of numbers (an embedding) per study. These numbers can then be used by the tabular model as an extra feature group, next to the clinical data.",
   "purpose": "Frozen-encoder study embeddings -> CSV for feature group mricore (PATHS[mricore_features_file]).",
   "inputs": [
    {
     "name": "Cohort",
     "description": "built from clinical + metadata tables (same DukeCohortSource as training, --profile)"
    },
    {
     "name": "Annotation_Boxes.xlsx",
     "description": "Duke lesion boxes; needed for --pool roi / both"
    },
    {
     "name": "NIfTI volumes",
     "description": "image_root (read only; the output may not be inside it)"
    },
    {
     "name": "mri_foundation checkout + MRI_CORE_vitb.pth",
     "description": "external, read-only (--mricore_repo, --checkpoint)"
    }
   ],
   "outputs": [
    {
     "name": "<output>.csv",
     "description": "patient_id, study_id, series_uid, phase, n_slices + mricore_<pool>_<k> (768 per pool)"
    },
    {
     "name": "<stem>_audit.csv",
     "description": "one row per cohort study with status / detail"
    },
    {
     "name": "<stem>_provenance.json",
     "description": "checkpoint sha256, MRI-CORE git commit, arguments, weight-loading check, counts"
    }
   ],
   "parameters": [
    {
     "key": "--phase",
     "default": "1",
     "note": "index into the study's ordered series (0 = pre, 1 = first post-contrast)"
    },
    {
     "key": "--subtract_phase",
     "default": "none",
     "note": "e.g. 0 for post minus pre"
    },
    {
     "key": "--pool",
     "default": "roi",
     "note": "roi | global | both"
    },
    {
     "key": "--layer",
     "default": "blocks",
     "note": "blocks (final backbone LayerNorm) | neck"
    },
    {
     "key": "--image_size",
     "default": "1024"
    },
    {
     "key": "--max_slices",
     "default": "16",
     "note": "box slices evenly thinned to this many"
    },
    {
     "key": "--roi_margin",
     "default": "0.1",
     "note": "box widening per side for roi pooling"
    }
   ],
   "libraries": [
    "torch",
    "nibabel",
    "pandas",
    "mri_foundation (external)"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/mricore_embed.py",
     "symbol": "run",
     "line": 420
    },
    {
     "file": "src/mribreast/prepare/mricore_embed.py",
     "symbol": "study_embedding",
     "line": 252
    },
    {
     "file": "src/mribreast/prepare/mricore_embed.py",
     "symbol": "map_backbone_state / load_encoder",
     "line": 141
    },
    {
     "file": "src/mribreast/data/mricore.py",
     "symbol": "merge_mricore",
     "line": 67
    },
    {
     "file": "run_mricore_embed.slurm",
     "symbol": "Helios GPU job (GH200)"
    }
   ],
   "details": [
    "Per volume: clip to [0.5, 99.5] percentiles, scale to [0, 1]; per slice: resize to --image_size, 3 channels, ImageNet normalisation (MRI-CORE normalize_type=ours).",
    "Frozen ViT-B image encoder, no adapters, weights loaded strictly; 768-d patch tokens average-pooled over the box (roi) and/or the whole slice (global), then averaged over slices.",
    "Label-free and applied to each study independently, so the features carry no fold information and are computed once for the whole cohort.",
    "Studies without a row (no NIfTI, or no box with --pool roi) get NaN and are imputed fold-locally like any predictor; predictor policy allows the mricore_ prefix.",
    "Cached per study and resumable (cache review 2026-12-22); takes --box_convention, so the embeddings are recomputed after the box fix.",
    "v2 output: data/duke/mricore_v2/mricore_embeddings.csv (base.conf MRICORE_EMBEDDINGS)."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-P001, PLACEHOLDER-STUDY-001, mricore_roi_000=PLACEHOLDER ... mricore_roi_767=PLACEHOLDER",
   "uncertain": [
    "Not yet run on real Duke data; the embeddings' predictive value for the Oncotype label is unknown.",
    "MRI-CORE pretraining overlap with Duke unknown."
   ]
  },
  {
   "id": "controller",
   "name": "Experiment controller",
   "lane": "orchestrate",
   "col": 1,
   "row": 1,
   "kind": "core",
   "command": "bash run_experiment.sh --train [--local] [--dry-run] [--show-config] [--config experiment.conf]",
   "summary": "Reads the experiment settings file, expands the grid of settings to try (for example 3 network types x 2 feature sets x 2 tabular models x 2 loss weights = 24 runs), and launches one job per combination, either on the Slurm cluster or one after another on this computer.",
   "purpose": "Turn experiment.conf + fields.tsv into one exact Python command line per grid row, frozen in a snapshot.",
   "inputs": [
    {
     "name": "experiment.conf / configs/*.conf",
     "description": "PATHS, TRAIN, TRAIN_GRID, VALIDATE, VALIDATE_GRID, SUMMARIZE, JOB_* resources"
    },
    {
     "name": "fields.tsv",
     "description": "allowed keys, types and choices"
    },
    {
     "name": "Prepared input files",
     "description": "workbooks, NIfTI directory, optional mask manifest (referenced in PATHS)"
    }
   ],
   "outputs": [
    {
     "name": "argv per task",
     "description": "python -m mribreast <stage> --key value ... (identical for Slurm and --local)"
    },
    {
     "name": "<slurm_logs>/run-<stage>-<timestamp>/",
     "description": "read-only snapshot: resolved config, controller copy, fields.tsv, code_version.txt"
    }
   ],
   "parameters": [
    {
     "key": "--train | --validate | --summarize | --prepare",
     "default": "-",
     "note": "stage to launch"
    },
    {
     "key": "--local",
     "default": "off",
     "note": "run tasks here instead of sbatch"
    },
    {
     "key": "--dependency",
     "default": "-",
     "note": "e.g. afterok:<job id>"
    },
    {
     "key": "MAX_JOBS",
     "default": "0",
     "note": "0 = full grid"
    },
    {
     "key": "MAX_CONCURRENT",
     "default": "4",
     "note": "array throttle"
    },
    {
     "key": "TRAIN_GRID",
     "default": "24 rows in experiment.conf",
     "note": "mri_model x feature_groups x feature_model x sensitivity_lambda"
    },
    {
     "key": "VALIDATE_GRID[fusion_alpha]",
     "default": "0.5"
    }
   ],
   "libraries": [
    "Bash 4.3+",
    "Slurm sbatch (cluster)",
    "Git Bash on Windows"
   ],
   "source": [
    {
     "file": "run_experiment.sh",
     "symbol": "thin launcher (exec run_experiment.slurm)",
     "line": 3
    },
    {
     "file": "run_experiment.slurm",
     "symbol": "parse_grid",
     "line": 332
    },
    {
     "file": "run_experiment.slurm",
     "symbol": "build_command",
     "line": 485
    },
    {
     "file": "run_experiment.slurm",
     "symbol": "run_task",
     "line": 597
    },
    {
     "file": "experiment.conf",
     "symbol": "TRAIN / TRAIN_GRID / VALIDATE_GRID"
    }
   ],
   "details": [
    "Grid keys are sorted; the last sorted key varies fastest (legacy select_grid). Verified identical to the reference controller for all 24 rows.",
    "Validation task i = training row i / |VALIDATE_GRID|, validation row i % |VALIDATE_GRID| (24 tasks for one alpha, 72 for three).",
    "The controller never computes train_id / eval_id; Python is authoritative.",
    "Stages are chained with --dependency afterok:<id> on Slurm (train -> validate -> summarize).",
    "Refuses CLEAN_BEFORE_* on a directory below a FROZEN file (frozen v1 results)."
   ],
   "loop": "One task per grid row (train, validate) or one task (summarize).",
   "example": "PLACEHOLDER task: python -m mribreast train --mri_model resnet10 --feature_model xgboost --sensitivity_lambda 0.05 ...",
   "uncertain": [
    "Helios GH200 smoke-tested 2026-12-08 (2 folds, 1 epoch); a full-length campaign driven by pipeline.sh has not run there yet (docs/acceptance.md §4d, §4k)."
   ]
  },
  {
   "id": "resolve_config",
   "name": "Resolve config & IDs",
   "lane": "orchestrate",
   "col": 1,
   "row": 2,
   "kind": "core",
   "command": "python -m mribreast <stage> --key value ...  (cli._resolve_cfg)",
   "summary": "Checks every setting against the registry, rejects combinations that do not make sense, confirms the input files exist, and computes short IDs (train_id, eval_id) that uniquely name this exact experiment, so results are never mixed up.",
   "purpose": "Typed, validated configuration plus deterministic identities for artifacts.",
   "inputs": [
    {
     "name": "argv",
     "description": "--<key> <value> for every key in fields.tsv (or --config_json)"
    },
    {
     "name": "Input files",
     "description": "content fingerprints of identity paths that this mode needs"
    }
   ],
   "outputs": [
    {
     "name": "Resolved cfg",
     "description": "typed dict, paths made absolute"
    },
    {
     "name": "train_id",
     "description": "\"tr-\" + sha256(train identity)[:12]"
    },
    {
     "name": "eval_id",
     "description": "\"ev-a<alpha>-\" + sha256(validate identity)[:8]"
    }
   ],
   "parameters": [
    {
     "key": "fields.tsv identity column",
     "default": "1/0",
     "note": "parallelism, output/cache roots and experiment_id are excluded from identity"
    },
    {
     "key": "BOX_IDENTITY_FIELDS",
     "default": "-",
     "note": "enter the identity only when box_mode != none (keeps old train_ids stable)"
    }
   ],
   "libraries": [
    "argparse",
    "hashlib",
    "json"
   ],
   "source": [
    {
     "file": "src/mribreast/cli.py",
     "symbol": "_resolve_cfg",
     "line": 26
    },
    {
     "file": "src/mribreast/cli.py",
     "symbol": "required_inputs",
     "line": 60
    },
    {
     "file": "src/mribreast/config/schema.py",
     "symbol": "resolve",
     "line": 190
    },
    {
     "file": "src/mribreast/config/schema.py",
     "symbol": "validate_combinations",
     "line": 215
    },
    {
     "file": "src/mribreast/config/schema.py",
     "symbol": "train_id",
     "line": 783
    },
    {
     "file": "src/mribreast/config/schema.py",
     "symbol": "eval_id",
     "line": 853
    }
   ],
   "details": [
    "Runs at the start of every Python stage: prepare, train and validate each resolve the config, build the cohort and recompute train_id independently.",
    "Lesion location comes from exactly one source: external masks (mask_mode), Duke boxes as model input (box_mode, 3D only), or mask-based 2D slice selection. Combinations are rejected in validate_combinations.",
    "required_inputs lists which path keys this mode actually needs (e.g. annotation_boxes_file only with boxes)."
   ],
   "example": "PLACEHOLDER: train_id=tr-000000000000, eval_id=ev-a0.5-00000000",
   "uncertain": []
  },
  {
   "id": "prepare_audit",
   "name": "Warm-up: audit & cache build",
   "lane": "orchestrate",
   "col": 1,
   "row": 3,
   "kind": "core",
   "command": "pipeline.sh (stage warmup) -> bash run_experiment.sh --prepare (first B01 row)  |  python -m mribreast prepare ...",
   "summary": "Before the campaign starts, one CPU job builds the compute environment once, writes the reports of which patients are included or excluded and why, and fills the shared image cache so the training jobs only read it.",
   "purpose": "Cohort audit + deterministic image-cache warm-up, no training.",
   "inputs": [
    {
     "name": "Resolved cfg",
     "description": "same as train"
    },
    {
     "name": "Input workbooks and images",
     "description": "via PATHS"
    }
   ],
   "outputs": [
    {
     "name": "<checkpoint_root>/_prepare/<train_id>/",
     "description": "cohort.csv (no oncotype_score), cohort_audit.csv, mask/box audits, prepare_manifest.json"
    },
    {
     "name": "Warm cache",
     "description": "prepared_root / subtraction_root entries reused by training"
    }
   ],
   "parameters": [
    {
     "key": "prepared_root",
     "default": "runs/duke/prepared"
    },
    {
     "key": "subtraction_root",
     "default": "runs/duke/prepared_subtraction"
    }
   ],
   "libraries": [
    "pandas",
    "nibabel",
    "torch"
   ],
   "source": [
    {
     "file": "pipeline.sh",
     "symbol": "stage_warmup",
     "line": 449
    },
    {
     "file": "src/mribreast/cli.py",
     "symbol": "cmd_prepare",
     "line": 220
    },
    {
     "file": "src/mribreast/imaging/cache.py",
     "symbol": "VolumeCache",
     "line": 177
    }
   ],
   "details": [
    "pipeline.sh runs it for the first B01 row on the GH200 partition (JOB_PREPARE) after the Duke conversion; skipped when a _prepare/*/prepare_manifest.json exists.",
    "The existing $SCRATCH/duke/prepared cache is rebuilt once under cache schema 2 (docs/acceptance.md §4f).",
    "Augmentations are never cached."
   ],
   "example": "PLACEHOLDER: cohort_audit.csv row -> PLACEHOLDER-P007, reason 'fewer_than_2_unique_series'",
   "uncertain": []
  },
  {
   "id": "build_cohort",
   "name": "Build cohort & labels",
   "lane": "train",
   "col": 2,
   "row": 0,
   "kind": "core",
   "command": "cli.build_cohort -> DukeCohortSource.load",
   "summary": "Reads the clinical spreadsheet and the scan list, keeps patients that have an Oncotype score, turns the score into a label (low risk 0 / high risk 1), and picks which MRI series (contrast phases) belong to each study.",
   "purpose": "One row per study: patient_id, study_id, label, ordered series_uids (+ audit of every exclusion).",
   "inputs": [
    {
     "name": "Clinical_and_Other_Features.xlsx",
     "description": "sheet 'Data', 3 header rows"
    },
    {
     "name": "NBIA metadata digest",
     "description": "sheet 'Metadata': Patient ID, Study/Series Instance UID, Series Description"
    }
   ],
   "outputs": [
    {
     "name": "CohortTable.frame",
     "description": "patient_id, study_id, label, series_uids"
    },
    {
     "name": "CohortTable.audit",
     "description": "included / excluded studies with reasons"
    }
   ],
   "parameters": [
    {
     "key": "profile",
     "default": "duke_legacy_3d",
     "note": "shipped Duke configs and campaign: general"
    },
    {
     "key": "label_scheme",
     "default": "oncotype_binary_18",
     "note": "or oncotype_3class_18_31"
    },
    {
     "key": "target",
     "default": "oncotype",
     "note": "any other registered target (targets.tsv) derives its label from the workbook by header text"
    },
    {
     "key": "phase_count",
     "default": "5",
     "note": "shipped Duke configs: 4 (pre + 3 posts)"
    },
    {
     "key": "phase_order",
     "default": "metadata",
     "note": "shipped Duke configs: explicit (requires profile=general)"
    },
    {
     "key": "positive_class",
     "default": "1"
    }
   ],
   "libraries": [
    "pandas",
    "openpyxl"
   ],
   "source": [
    {
     "file": "src/mribreast/cli.py",
     "symbol": "build_cohort",
     "line": 136
    },
    {
     "file": "src/mribreast/data/duke.py",
     "symbol": "DukeCohortSource.load",
     "line": 516
    },
    {
     "file": "src/mribreast/data/duke.py",
     "symbol": "select_studies_legacy",
     "line": 308
    },
    {
     "file": "src/mribreast/data/duke.py",
     "symbol": "select_studies_general",
     "line": 345
    }
   ],
   "details": [
    "duke_legacy_3d: series = the first phase_count series of each study in metadata row order (bit-compatible with the legacy repo). On the real Duke digest this puts the non-DCE 'ax t1' series into 220/261 studies in arbitrary order; use it only to reproduce legacy numbers.",
    "general: phases parsed from series descriptions; an unlabelled pre-contrast series named like its posts without the phase token ('ax 3d dyn' next to 'Ph1/ax 3d dyn') becomes phase 0. Requires pre-contrast + consecutive post-contrast phases, otherwise the study is excluded with a reason.",
    "Real Duke data (checked 2026-11-25): general / explicit / phase_count=4 keeps 257 of 261 scored studies (159 / 98), one geometry across phases, every annotation box inside the volume.",
    "Final inner join with the clinical table; oncotype_score is dropped before anything is written.",
    "target != oncotype (2026-12-22): label from the target's source columns (found by header text; a missing or ambiguous header stops the run), per-target eligibility, audit column target_value; label_scheme must stay at its default."
   ],
   "example": "PLACEHOLDER row: patient_id=PLACEHOLDER-P001, study_id=PLACEHOLDER-S001, label=1, series_uids=UID-A|UID-B|UID-C|UID-D|UID-E",
   "uncertain": [
    "The NBIA digest is not in either repository; its column names were inferred from legacy code (they load correctly on the real digest)."
   ]
  },
  {
   "id": "tabular_features",
   "name": "Attach tabular features",
   "lane": "train",
   "col": 2,
   "row": 1,
   "kind": "core",
   "command": "data/duke.py add_tabular_groups (only when 'tabular' in branches)",
   "summary": "Adds the non-image information for each study: clinical facts (e.g. age, tumour characteristics) and, optionally, numeric features already computed from the images. A safety check makes sure nothing that reveals the answer is used as an input.",
   "purpose": "Join the configured feature groups and enforce the allowed-predictor policy.",
   "inputs": [
    {
     "name": "Cohort frame",
     "description": "from the previous stage"
    },
    {
     "name": "Imaging_Features.xlsx",
     "description": "kinetic / morphology / heterogeneity groups (optional)"
    },
    {
     "name": "Density workbook",
     "description": "radiologist density (optional group)"
    },
    {
     "name": "MRI-CORE embeddings CSV",
     "description": "mricore_features_file from mricore-embed (optional group mricore)"
    },
    {
     "name": "allowed_predictors_v1.json",
     "description": "packaged predictor policy (Oncotype at prediction_time=mri, unchanged)"
    },
    {
     "name": "allowed_predictors_v2.json",
     "description": "target-aware policy for every other target and for post_biopsy: profiles, pathology group, the target's own sources always forbidden"
    }
   ],
   "outputs": [
    {
     "name": "Cohort frame + predictor columns",
     "description": "continuous_columns and categorical_columns lists"
    }
   ],
   "parameters": [
    {
     "key": "feature_groups",
     "default": "clinical",
     "note": "clinical|kinetic|morphology|heterogeneity|density|mricore|pathology (post_biopsy only)"
    },
    {
     "key": "prediction_time",
     "default": "mri",
     "note": "or post_biopsy (receptors and grade known)"
    },
    {
     "key": "include_sensitive",
     "default": "false",
     "note": "race_ethnicity excluded by default"
    },
    {
     "key": "imaging_patient_id_column",
     "default": "Patient ID"
    },
    {
     "key": "allow_missing_imaging_features",
     "default": "false"
    }
   ],
   "libraries": [
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/data/duke.py",
     "symbol": "add_tabular_groups",
     "line": 437
    },
    {
     "file": "src/mribreast/data/imaging_features.py",
     "symbol": "merge_imaging_features",
     "line": 110
    },
    {
     "file": "src/mribreast/data/predictor_policy.py",
     "symbol": "PredictorPolicy / check_label_leakage",
     "line": 63
    }
   ],
   "details": [
    "Policy check is name-based (primary control) plus a data-based leakage check.",
    "Density with <50% coverage adds a warning; missing values are imputed fold-locally later."
   ],
   "example": "PLACEHOLDER columns: age_at_diagnosis_years=PLACEHOLDER, tumor_grade=PLACEHOLDER",
   "uncertain": [
    "The data-based label-leak check catches only exact copies of the score (documented limitation, docs/acceptance.md §4)."
   ]
  },
  {
   "id": "split_plan",
   "name": "Patient-grouped split plan",
   "lane": "train",
   "col": 2,
   "row": 2,
   "kind": "core",
   "command": "protocol/train.py run_training -> splits.make_split_plan",
   "summary": "Divides patients into 5 groups (folds). Each fold in turn is held out for testing while the model learns on the others; the learning part is split again to keep some patients aside for choosing the best model and the decision cut-off. All scans of one patient always stay in the same group, so the model is never tested on someone it has seen.",
   "purpose": "Frozen nested-CV plan with roles fit / calibration (or selection + threshold) / outer_eval, and the train manifest.",
   "inputs": [
    {
     "name": "Cohort frame",
     "description": "labels + patient_id groups, in cohort order"
    }
   ],
   "outputs": [
    {
     "name": "split_manifest.csv",
     "description": "fold, patient_id, study_id, label, role, inner-fold metadata; its sha256 = split_hash"
    },
    {
     "name": "train_manifest.json",
     "description": "ids, resolved config, input + cohort fingerprints, split_hash, versions"
    },
    {
     "name": "cohort.csv, cohort_audit.csv",
     "description": "written into <checkpoint_root>/<train_id>/"
    }
   ],
   "parameters": [
    {
     "key": "num_folds",
     "default": "5"
    },
    {
     "key": "threshold_calibration_folds",
     "default": "5",
     "note": "first inner fold is held out as calibration"
    },
    {
     "key": "seed",
     "default": "42",
     "note": "outer seed; inner seed = seed + fold"
    },
    {
     "key": "selection_split",
     "default": "shared",
     "note": "shared | separate | outer"
    },
    {
     "key": "split_scheme",
     "default": "per_run",
     "note": "master: outer fold from the cohort column master_fold (same fold per patient for every target)"
    }
   ],
   "libraries": [
    "scikit-learn StratifiedGroupKFold",
    "numpy",
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/train.py",
     "symbol": "run_training",
     "line": 120
    },
    {
     "file": "src/mribreast/protocol/splits.py",
     "symbol": "make_split_plan",
     "line": 230
    },
    {
     "file": "src/mribreast/protocol/splits.py",
     "symbol": "make_inner_calibration_split",
     "line": 87
    },
    {
     "file": "src/mribreast/protocol/splits.py",
     "symbol": "validate_split_plan",
     "line": 586
    },
    {
     "file": "src/mribreast/protocol/splits.py",
     "symbol": "make_master_table",
     "line": 526
    }
   ],
   "details": [
    "shared (legacy fusion): calibration patients pick the checkpoint AND tune thresholds.",
    "separate: calibration patients are split again (seed + fold + 1000) into selection and threshold.",
    "outer (historical image-only): the outer fold selects the checkpoint and is evaluated - optimistic, flagged as selection_uses_outer_eval.",
    "Frozen: an existing split_manifest.csv is reused and verified, never regenerated. An existing train dir with different identity raises ArtifactMismatch.",
    "Leakage checks live in tests/review/test_review_splits_leakage.py.",
    "Pooled study: split_scheme=leave_collection_out makes one outer fold per collection group (ISPY2, DUKE, UCSF-sagittal); final trains on all of them for the single TCGA test."
   ],
   "example": "PLACEHOLDER: fold 1 -> fit: 60% of patients, calibration: 20%, outer_eval: 20%",
   "uncertain": []
  },
  {
   "id": "image_preprocess",
   "name": "Image loading & preprocessing",
   "lane": "train",
   "col": 3,
   "row": 1,
   "kind": "core",
   "command": "models/image_branch.py ImageBranch.fit -> ItemBuilder.build + ImageDataset",
   "summary": "Loads the MRI phases of each study, normalises their brightness, resizes them to a fixed size and stacks them as channels. Depending on the settings it can also crop to the tumour, add a mask channel, or cut 2D slices. During training it randomly blanks a patch of background as data augmentation.",
   "purpose": "Turn studies into model-ready tensors [C, D, H, W] (3D) or [C, H, W] (2D items).",
   "inputs": [
    {
     "name": "fit + selection rows of this fold",
     "description": "from the split plan"
    },
    {
     "name": "NIfTI volumes or 2D image manifest",
     "description": "image_root / image_manifest_file"
    },
    {
     "name": "Masks or annotation boxes (optional)",
     "description": "mask_manifest_file / annotation_boxes_file"
    },
    {
     "name": "Deterministic cache",
     "description": "prepared_root, subtraction_root"
    }
   ],
   "outputs": [
    {
     "name": "ItemTable + ImageDataset",
     "description": "(x, y, study_index) items; dual_stream yields (global, local)"
    },
    {
     "name": "Audits",
     "description": "annotation_coverage.csv, mask_audit_fit.csv, box_audit.csv"
    }
   ],
   "parameters": [
    {
     "key": "image_dim / image_source",
     "default": "3d / nifti",
     "note": "2d with nifti slices or manifest_2d"
    },
    {
     "key": "target_size",
     "default": "256 256 64"
    },
    {
     "key": "subtraction_mode",
     "default": "none",
     "note": "post_minus_pre | consecutive"
    },
    {
     "key": "mask_mode",
     "default": "none",
     "note": "roi_crop | mask_channel | foreground_only"
    },
    {
     "key": "box_mode",
     "default": "none",
     "note": "roi_crop | box_channel | dual_stream (3D only)"
    },
    {
     "key": "use_annotation_boxes",
     "default": "false (true in experiment.conf)",
     "note": "background erasing augmentation"
    },
    {
     "key": "slice_selection / slices_per_study",
     "default": "center / 1",
     "note": "2D only"
    }
   ],
   "libraries": [
    "nibabel",
    "torch (interpolate)",
    "monai",
    "filelock",
    "pillow",
    "tifffile"
   ],
   "source": [
    {
     "file": "src/mribreast/imaging/datasets.py",
     "symbol": "ItemBuilder",
     "line": 92
    },
    {
     "file": "src/mribreast/imaging/datasets.py",
     "symbol": "ImageDataset",
     "line": 273
    },
    {
     "file": "src/mribreast/imaging/loader.py",
     "symbol": "StudyVolumeLoader",
     "line": 37
    },
    {
     "file": "src/mribreast/imaging/volume.py",
     "symbol": "prepare_phase / prepare_difference",
     "line": 135
    },
    {
     "file": "src/mribreast/imaging/masks/policies.py",
     "symbol": "resolve_mask / apply_mask_mode",
     "line": 122
    },
    {
     "file": "src/mribreast/imaging/boxes/policies.py",
     "symbol": "decide_boxes",
     "line": 57
    },
    {
     "file": "src/mribreast/imaging/annotations.py",
     "symbol": "erase_background_box",
     "line": 230
    }
   ],
   "details": [
    "subtraction_mode=none: load -> z-score whole volume (population std, no epsilon) -> trilinear resize (align_corners=False). Normalisation before resize, as in legacy MONAI.",
    "Subtraction: verify same grid -> resize raw phases -> minuend - subtrahend -> z-score with +1e-5. Channels: phase_count (5) or phase_count - 1 (4); +1 for mask_channel.",
    "Crops (mask roi_crop, box roi_crop/dual_stream) are computed on the NATIVE grid before resizing, so small lesions are not lost.",
    "Mask policies (missing/empty/invalid): error | full_image | drop; every decision is audited.",
    "Erasing: one background cuboid of side dim//4, up to 8 draws, rejected if it touches the lesion box (read with box_convention, see the Duke boxes stage); fit rows only; RNG = default_rng([seed, epoch, item]).",
    "Reads target-grid volumes from the content-keyed cache (schema 2); native-grid crops are recomputed from the source one phase at a time, so RAM does not grow with the cohort."
   ],
   "example": "PLACEHOLDER tensor: 4 channels x 256 x 256 x 64 (pre + 3 post-contrast phases, shipped Duke configs)",
   "uncertain": []
  },
  {
   "id": "image_branch_fit",
   "name": "Train image model",
   "lane": "train",
   "col": 3,
   "row": 2,
   "kind": "core",
   "command": "ImageBranch.fit -> pytorch_lightning Trainer.fit(ImageClassifier)",
   "summary": "Trains a 3D convolutional neural network (DenseNet or ResNet) to predict the risk label from the images. After each pass over the training patients it checks performance on the held-aside patients and keeps the best version.",
   "purpose": "Fit the image branch on fit rows; pick the checkpoint by ROC-AUC on selection rows.",
   "inputs": [
    {
     "name": "Train dataset (fit rows)",
     "description": "with augmentation"
    },
    {
     "name": "Validation dataset (selection rows)",
     "description": "calibration (shared) or selection (separate)"
    }
   ],
   "outputs": [
    {
     "name": "fold_<k>/image/best.ckpt, last.ckpt",
     "description": "Lightning checkpoints"
    },
    {
     "name": "image_branch.json",
     "description": "network, imaging, mask/box settings, class weights, best epoch, counts"
    },
    {
     "name": "history.csv",
     "description": "per-epoch metrics"
    }
   ],
   "parameters": [
    {
     "key": "mri_model",
     "default": "densenet121",
     "note": "fcn | densenet121 | resnet10 | resnet18"
    },
    {
     "key": "epoch",
     "default": "30"
    },
    {
     "key": "batch_size",
     "default": "4"
    },
    {
     "key": "lr",
     "default": "1e-4"
    },
    {
     "key": "optimizer",
     "default": "adam",
     "note": "or adamw"
    },
    {
     "key": "loss",
     "default": "ce_soft_sensitivity",
     "note": "weighted CE + sensitivity_lambda * (1 - soft sensitivity)"
    },
    {
     "key": "sensitivity_lambda",
     "default": "0.05"
    },
    {
     "key": "positive_boost",
     "default": "1.0"
    },
    {
     "key": "early_stopping",
     "default": "false"
    },
    {
     "key": "aggregation",
     "default": "mean_prob",
     "note": "study-level aggregation of item probabilities"
    }
   ],
   "libraries": [
    "torch",
    "pytorch-lightning 2.5.6",
    "monai 1.5.1 (DenseNet121, ResNet)",
    "torchmetrics"
   ],
   "source": [
    {
     "file": "src/mribreast/models/image_branch.py",
     "symbol": "ImageBranch.fit",
     "line": 309
    },
    {
     "file": "src/mribreast/models/classifier.py",
     "symbol": "ImageClassifier",
     "line": 88
    },
    {
     "file": "src/mribreast/models/classifier.py",
     "symbol": "compute_balanced_class_weights",
     "line": 35
    },
    {
     "file": "src/mribreast/models/networks.py",
     "symbol": "make_network",
     "line": 49
    },
    {
     "file": "src/mribreast/models/dual_stream.py",
     "symbol": "DualStreamNetwork",
     "line": 21
    }
   ],
   "details": [
    "Class weights: total / (K * max(count, 1)), positive class multiplied by positive_boost.",
    "ModelCheckpoint(monitor=val_auc_roc, mode=max, save_top_k=1, save_last=True). Metrics are computed per study.",
    "Training loader is not shuffled (legacy); a trailing batch of exactly one sample is dropped (BatchNorm).",
    "Probabilities use a float64 softmax to avoid artificial ROC-AUC ties.",
    "Pooled study: one multi-task network with one head per target, five seeds averaged (models/multitask.py, protocol/ensemble.py)."
   ],
   "example": "PLACEHOLDER: best epoch 12 of 30, val_auc_roc = PLACEHOLDER",
   "uncertain": []
  },
  {
   "id": "tabular_branch_fit",
   "name": "Train tabular model",
   "lane": "train",
   "col": 2,
   "row": 3,
   "kind": "core",
   "command": "TabularBranch.fit",
   "summary": "Trains a classic machine-learning model (gradient-boosted trees or a small neural network) on the spreadsheet features. Missing values are filled in and, optionally, a LASSO step keeps only the most useful features.",
   "purpose": "Fit preprocessor -> optional LASSO selector -> XGBoost or MLP on fit rows.",
   "inputs": [
    {
     "name": "fit rows of this fold",
     "description": "predictor columns + labels + patient groups"
    }
   ],
   "outputs": [
    {
     "name": "fold_<k>/tabular/",
     "description": "preprocessor.joblib, selector.joblib, model.joblib, feature_names.txt, selected_feature_names.txt, coefficients.csv, lasso_feature_selection.csv, tabular_branch.json, *.png"
    }
   ],
   "parameters": [
    {
     "key": "feature_model",
     "default": "xgboost",
     "note": "or mlp"
    },
    {
     "key": "feature_selector",
     "default": "none (lasso in experiment.conf)"
    },
    {
     "key": "selector_preprocessing",
     "default": "outer",
     "note": "or fold_local"
    },
    {
     "key": "lasso_cv_folds / lasso_cs",
     "default": "5 / 20"
    },
    {
     "key": "xgb_n_estimators / max_depth / learning_rate",
     "default": "300 / 3 / 0.03"
    },
    {
     "key": "mlp_hidden_layers / mlp_early_stopping",
     "default": "128,64 / internal"
    },
    {
     "key": "positive_boost",
     "default": "1.0",
     "note": "balanced sample weights"
    }
   ],
   "libraries": [
    "scikit-learn (SimpleImputer, StandardScaler, OneHotEncoder, LogisticRegressionCV l1/saga, MLPClassifier)",
    "xgboost",
    "joblib"
   ],
   "source": [
    {
     "file": "src/mribreast/tabular/branch.py",
     "symbol": "TabularBranch.fit",
     "line": 175
    },
    {
     "file": "src/mribreast/tabular/preprocessing.py",
     "symbol": "TabularPreprocessor",
     "line": 33
    },
    {
     "file": "src/mribreast/tabular/lasso.py",
     "symbol": "LassoFeatureSelector",
     "line": 77
    },
    {
     "file": "src/mribreast/tabular/models.py",
     "symbol": "make_tabular_model",
     "line": 105
    },
    {
     "file": "src/mribreast/tabular/models.py",
     "symbol": "balanced_sample_weights",
     "line": 33
    }
   ],
   "details": [
    "Continuous: median imputation + standardisation. Categorical: most-frequent imputation + one-hot (unknown categories ignored).",
    "LASSO CV folds are grouped by patient; a minimum-feature fallback keeps at least lasso_min_features.",
    "Selection rows are NOT used by the tabular branch (selection_rows_used=false).",
    "duke_legacy_3d profile: every fold uses the global seed for XGBoost/MLP/LASSO (legacy behaviour)."
   ],
   "example": "PLACEHOLDER: LASSO kept 7 of 42 features in fold 1",
   "uncertain": []
  },
  {
   "id": "publish_fold",
   "name": "Publish fold (resumable)",
   "lane": "train",
   "col": 3,
   "row": 3,
   "kind": "core",
   "command": "run_training: atomic_dir(fold_<k>) + mark_complete",
   "summary": "Saves everything learned in this fold in one go and marks it COMPLETE. If the job crashes, a restart skips finished folds and redoes only the unfinished one. After the last fold the whole training run is marked complete.",
   "purpose": "Atomic, verifiable fold artifacts; loop to the next outer fold; finalise the training run.",
   "inputs": [
    {
     "name": "Fitted image + tabular predictors",
     "description": "saved into a staging directory"
    }
   ],
   "outputs": [
    {
     "name": "fold_<k>/fold_manifest.json + COMPLETE",
     "description": "role counts, inner-fold metadata, sha256 of every branch artifact"
    },
    {
     "name": "lasso_feature_stability.csv/.png",
     "description": "after all folds (tabular + LASSO)"
    },
    {
     "name": "<checkpoint_root>/<train_id>/COMPLETE",
     "description": "training run finished"
    }
   ],
   "parameters": [
    {
     "key": "checkpoint_root",
     "default": "runs/duke/checkpoints"
    }
   ],
   "libraries": [
    "os.replace",
    "hashlib",
    "json"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/train.py",
     "symbol": "run_training (fold loop)",
     "line": 120
    },
    {
     "file": "src/mribreast/artifacts/core.py",
     "symbol": "atomic_dir",
     "line": 242
    },
    {
     "file": "src/mribreast/artifacts/core.py",
     "symbol": "mark_complete",
     "line": 235
    },
    {
     "file": "src/mribreast/protocol/train.py",
     "symbol": "aggregate_lasso_stability",
     "line": 91
    }
   ],
   "details": [
    "Resume: a fold is skipped only if fold_k/COMPLETE exists and fold_manifest.json matches the current train_id and split_hash.",
    "predictor.save must be idempotent and use relative paths because the staging directory is renamed on publish."
   ],
   "loop": "Repeats image preprocessing -> image fit -> tabular fit -> publish for each outer fold (default 5).",
   "example": "PLACEHOLDER: runs/duke/checkpoints/tr-000000000000/fold_1/COMPLETE",
   "uncertain": []
  },
  {
   "id": "verify_artifacts",
   "name": "Verify training artifacts",
   "lane": "validate",
   "col": 4,
   "row": 0,
   "kind": "core",
   "command": "bash run_experiment.sh --validate  ->  python -m mribreast validate ... -> run_validation",
   "summary": "Before scoring anything, validation recomputes the experiment ID and checks that the saved training run really belongs to this exact configuration, data and split. If anything differs it stops with an error instead of producing misleading numbers.",
   "purpose": "Reject mismatched or incomplete training runs; load predictors per fold.",
   "inputs": [
    {
     "name": "<checkpoint_root>/<train_id>/",
     "description": "train_manifest.json, split_manifest.csv, fold_<k>/..."
    },
    {
     "name": "Recomputed cfg, cohort, fingerprints",
     "description": "validate re-runs config resolution and cohort building"
    }
   ],
   "outputs": [
    {
     "name": "Loaded predictors per fold",
     "description": "image (best.ckpt) + tabular (joblib)"
    },
    {
     "name": "Verified split plan",
     "description": "roles per fold"
    }
   ],
   "parameters": [
    {
     "key": "validation_root",
     "default": "runs/duke/validation"
    },
    {
     "key": "validate_num_workers",
     "default": "4"
    }
   ],
   "libraries": [
    "torch",
    "joblib"
   ],
   "source": [
    {
     "file": "src/mribreast/cli.py",
     "symbol": "cmd_validate",
     "line": 315
    },
    {
     "file": "src/mribreast/protocol/validate.py",
     "symbol": "run_validation",
     "line": 193
    },
    {
     "file": "src/mribreast/protocol/manifests.py",
     "symbol": "verify_train_manifest",
     "line": 76
    },
    {
     "file": "src/mribreast/protocol/manifests.py",
     "symbol": "verify_fold",
     "line": 100
    }
   ],
   "details": [
    "ArtifactMismatch when train_id, label definition, input fingerprints, cohort fingerprint or split hash differ.",
    "Branch load() refuses artifacts trained with different geometry, channels, mask/box settings or class count.",
    "An evaluation already marked COMPLETE with the same ids is returned unchanged."
   ],
   "example": "PLACEHOLDER: verified tr-000000000000, 5 folds",
   "uncertain": []
  },
  {
   "id": "predict_branches",
   "name": "Predict each branch",
   "lane": "validate",
   "col": 4,
   "row": 1,
   "kind": "core",
   "command": "run_validation -> _predict (threshold rows and outer_eval rows)",
   "summary": "Each trained model gives a probability of high risk for two groups of patients: the held-aside patients used to choose the cut-off, and the held-out test patients of this fold. Studies that one model could not score are removed from all models so the comparison is fair.",
   "purpose": "Per-branch class probabilities on threshold-role rows and outer_eval rows, same denominator for all branches.",
   "inputs": [
    {
     "name": "Loaded predictors",
     "description": "image + tabular for fold k"
    },
    {
     "name": "threshold rows + outer_eval rows",
     "description": "from the split plan"
    }
   ],
   "outputs": [
    {
     "name": "p_image, p_tabular",
     "description": "[n, C] probability arrays aligned by study_id"
    },
    {
     "name": "Excluded studies",
     "description": "studies with NaN rows (e.g. mask policy drop)"
    }
   ],
   "parameters": [
    {
     "key": "report_unit",
     "default": "study",
     "note": "patient = average study probabilities per patient"
    },
    {
     "key": "aggregation",
     "default": "mean_prob",
     "note": "image items -> study"
    }
   ],
   "libraries": [
    "torch",
    "numpy",
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/validate.py",
     "symbol": "_predict",
     "line": 71
    },
    {
     "file": "src/mribreast/protocol/validate.py",
     "symbol": "_units",
     "line": 52
    },
    {
     "file": "src/mribreast/imaging/datasets.py",
     "symbol": "aggregate_study_probs",
     "line": 480
    }
   ],
   "details": [
    "A study excluded by ANY branch is excluded from ALL branches and fusion; counts go to excluded_studies.csv.",
    "Partially missing probability rows raise an error."
   ],
   "loop": "Runs once per outer fold.",
   "example": "PLACEHOLDER: PLACEHOLDER-S013 -> p_image(high)=0.62, p_tabular(high)=0.48",
   "uncertain": []
  },
  {
   "id": "fusion",
   "name": "Late fusion",
   "lane": "validate",
   "col": 4,
   "row": 2,
   "kind": "core",
   "command": "fusion.fuse_aligned -> fuse_probabilities",
   "summary": "Combines the two opinions into one with a weighted average: alpha times the image model's probability plus (1 - alpha) times the tabular model's probability. Trying a different alpha does not require retraining.",
   "purpose": "p_fusion = alpha * p_image + (1 - alpha) * p_tabular, row-renormalised.",
   "inputs": [
    {
     "name": "p_image, p_tabular",
     "description": "aligned by study_id"
    }
   ],
   "outputs": [
    {
     "name": "p_fusion",
     "description": "added as a third branch when both image and tabular exist"
    }
   ],
   "parameters": [
    {
     "key": "fusion_alpha",
     "default": "0.5",
     "note": "image weight; part of eval_id only"
    }
   ],
   "libraries": [
    "numpy"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/fusion.py",
     "symbol": "fuse_probabilities",
     "line": 69
    },
    {
     "file": "src/mribreast/protocol/fusion.py",
     "symbol": "fuse_aligned",
     "line": 118
    },
    {
     "file": "src/mribreast/protocol/fusion.py",
     "symbol": "align_to_reference",
     "line": 38
    }
   ],
   "details": [
    "alpha = 1 or 0 returns the single branch unchanged (avoids float noise changing ROC-AUC ties).",
    "Alignment rejects missing, duplicate or unexpected studies and rows that are not distributions.",
    "Skipped when only one branch is configured (branches=image or branches=tabular).",
    "Pooled study: fusion_alpha_selection=inner chooses alpha from 0.25, 0.5 and 0.75 on inner patients of each fold; Oncotype runs keep a fixed alpha."
   ],
   "example": "PLACEHOLDER: 0.5 * 0.62 + 0.5 * 0.48 = 0.55",
   "uncertain": []
  },
  {
   "id": "thresholds",
   "name": "Tune decision thresholds",
   "lane": "validate",
   "col": 4,
   "row": 3,
   "kind": "core",
   "command": "thresholds.tune_branch_thresholds (on threshold-role rows)",
   "summary": "Chooses, for each model separately, the probability cut-off above which a patient is called 'high risk'. It picks the cut-off with the best balanced accuracy on the held-aside patients, never on the test patients (except in the documented 'outer' mode).",
   "purpose": "One threshold per branch (image, tabular, fusion) per fold; decisions p[:, pos] >= t.",
   "inputs": [
    {
     "name": "Probabilities on threshold rows",
     "description": "calibration (shared) or threshold (separate)"
    }
   ],
   "outputs": [
    {
     "name": "Thresholds per branch",
     "description": "-> decision_thresholds.json, threshold_calibration_metrics.csv"
    },
    {
     "name": "Decisions",
     "description": "0/1 per study on calibration and outer_eval rows"
    }
   ],
   "parameters": [
    {
     "key": "threshold_strategy",
     "default": "balanced_accuracy",
     "note": "or fixed_0.5"
    },
    {
     "key": "positive_class",
     "default": "1"
    }
   ],
   "libraries": [
    "numpy",
    "scikit-learn metrics"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/thresholds.py",
     "symbol": "tune_branch_thresholds",
     "line": 89
    },
    {
     "file": "src/mribreast/protocol/thresholds.py",
     "symbol": "select_balanced_accuracy_threshold",
     "line": 44
    },
    {
     "file": "src/mribreast/protocol/thresholds.py",
     "symbol": "decide",
     "line": 75
    }
   ],
   "details": [
    "Candidates = unique({0, 0.5, 1} U scores); key = (balanced accuracy, sensitivity, -|t - 0.5|). Ported verbatim from legacy, locked by 400 tie-heavy test cases.",
    "3-class label scheme: no threshold, argmax."
   ],
   "example": "PLACEHOLDER: fusion threshold fold 1 = 0.47",
   "uncertain": []
  },
  {
   "id": "metrics_report",
   "name": "Metrics & evaluation report",
   "lane": "validate",
   "col": 4,
   "row": 4,
   "kind": "core",
   "command": "tables.branch_metrics, plots, report.validation_report, atomic_dir(eval dir)",
   "summary": "Measures how well each model did on the test patients of every fold (accuracy, balanced accuracy, sensitivity, specificity, ROC-AUC), pools all folds together, draws ROC curves and confusion matrices, and writes a readable report.",
   "purpose": "Per-fold and pooled metrics; publish <validation_root>/<train_id>/<eval_id>/ with COMPLETE.",
   "inputs": [
    {
     "name": "outer_eval probabilities + decisions",
     "description": "all branches, all folds"
    }
   ],
   "outputs": [
    {
     "name": "validation_metrics.csv",
     "description": "one row per fold, columns <branch>_<metric>"
    },
    {
     "name": "validation_summary.csv, branch_comparison.csv",
     "description": "mean, std, pooled"
    },
    {
     "name": "predictions_calibration.csv, predictions_validation.csv",
     "description": "long format over branches"
    },
    {
     "name": "evaluation_manifest.json, decision_thresholds.json, confusion_matrices.json",
     "description": "provenance and decisions"
    },
    {
     "name": "roc_<branch>.png, confusion_<branch>.png, validation_report.md, COMPLETE",
     "description": "charts and report"
    }
   ],
   "parameters": [
    {
     "key": "primary_branch",
     "default": "auto",
     "note": "fusion when both branches exist"
    }
   ],
   "libraries": [
    "scikit-learn metrics",
    "matplotlib",
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/validate.py",
     "symbol": "run_validation (publish block)",
     "line": 193
    },
    {
     "file": "src/mribreast/reporting/tables.py",
     "symbol": "branch_metrics",
     "line": 32
    },
    {
     "file": "src/mribreast/reporting/report.py",
     "symbol": "validation_report",
     "line": 60
    },
    {
     "file": "src/mribreast/reporting/plots.py",
     "symbol": "save_roc / save_confusion",
     "line": 35
    }
   ],
   "details": [
    "Pooled confusion matrix concatenates per-fold decisions, each made with that fold's own threshold; pooled ROC-AUC uses concatenated probabilities.",
    "evaluation_manifest.json records selection_uses_outer_eval / threshold_uses_outer_eval."
   ],
   "loop": "Fold metrics are gathered in the fold loop; pooled outputs are written once after the last fold.",
   "example": "PLACEHOLDER: fusion_auc_roc fold 1 = PLACEHOLDER (synthetic run)",
   "uncertain": []
  },
  {
   "id": "summarize",
   "name": "Summarize & rank",
   "lane": "summarize",
   "col": 6,
   "row": 4,
   "kind": "core",
   "command": "configs/campaign/submit.sh (final job) -> bash run_experiment.sh --summarize -> python -m mribreast summarize ... (+ paper)",
   "summary": "Collects the results of every experiment, averages them over folds, and ranks the configurations by ROC-AUC, then balanced accuracy, sensitivity and specificity of the main (usually fused) model. External checks are listed in a separate table and never ranked. The paper step writes the manuscript tables and figures.",
   "purpose": "Aggregate all evaluations, rank configurations, write the summary directory.",
   "inputs": [
    {
     "name": "<validation_root>/*/*/",
     "description": "validation_metrics.csv, validation_config.json, evaluation_manifest.json, COMPLETE"
    },
    {
     "name": "<validation_root>/<train_id>/ext-<dataset>-<hash8>/",
     "description": "external checks (external_metrics.csv, ...)"
    }
   ],
   "outputs": [
    {
     "name": "all_validation_metrics.csv, configuration_summary.csv, ranked_configurations.csv",
     "description": "legacy-compatible tables"
    },
    {
     "name": "best_configuration.json",
     "description": "top-ranked run"
    },
    {
     "name": "validation_report.md, fusion_metric_comparison.png, branch_auc_comparison.png",
     "description": "summary report and charts"
    },
    {
     "name": "external_evaluations.csv",
     "description": "external checks, listed apart, never ranked"
    },
    {
     "name": "paper/ tables, figures, source_data, paper_report.md",
     "description": "incl. tables/tableS_external_check.{csv,md} when external checks exist; tables/tableS6_multi_target when target runs exist"
    },
    {
     "name": "targets/<target>/, targets/target_summary.csv, targets/target_report.md, targets/tableS6_multi_target.{csv,md}",
     "description": "every non-Oncotype target summarised on its own (ranked within that target); Oncotype tables unchanged"
    }
   ],
   "parameters": [
    {
     "key": "expected_folds",
     "default": "5"
    },
    {
     "key": "top_n",
     "default": "20"
    },
    {
     "key": "include_incomplete",
     "default": "false"
    },
    {
     "key": "summary_root",
     "default": "runs/duke/validation/summary",
     "note": "campaign: runs/campaign_v2/summary (v1 runs/campaign is frozen)"
    }
   ],
   "libraries": [
    "pandas",
    "matplotlib"
   ],
   "source": [
    {
     "file": "src/mribreast/cli.py",
     "symbol": "cmd_summarize",
     "line": 350
    },
    {
     "file": "src/mribreast/reporting/summarize.py",
     "symbol": "summarize",
     "line": 209
    },
    {
     "file": "src/mribreast/reporting/summarize.py",
     "symbol": "collect_results",
     "line": 104
    },
    {
     "file": "src/mribreast/reporting/summarize.py",
     "symbol": "rank_configurations",
     "line": 181
    },
    {
     "file": "src/mribreast/reporting/targets.py",
     "symbol": "target_results",
     "line": 127
    }
   ],
   "details": [
    "is_complete = folds 1..num_folds present AND a COMPLETE flag; incomplete runs are listed and warned about but not ranked by default.",
    "Ranking columns primary_{auc_roc, balanced_accuracy, sensitivity, specificity}_mean; equal to the legacy fusion_* keys for fusion runs.",
    "pipeline.sh runs a final summarize after the external checks so the external table is included.",
    "Per target (2026-12-22): the target of a run is validation_config.json::target (missing = oncotype). Targets are never ranked together; paper loads Oncotype runs only."
   ],
   "example": "PLACEHOLDER: rank 1 -> tr-000000000000/ev-a0.5-00000000",
   "uncertain": [
    "Ranking reuses the outer folds, so the best configuration's scores are optimistic; a generalisation claim needs an independent test set or an extra nesting level (stated in every validation_report.md)."
   ]
  },
  {
   "id": "pipeline_sh",
   "name": "pipeline.sh: one entry point",
   "lane": "prep",
   "col": 0,
   "row": 0,
   "kind": "core",
   "command": "bash pipeline.sh plan | submit | status",
   "summary": "A single command on the Helios login node that runs or submits every stage in order: environment check, file fetch, Duke images, MRI-CORE, cache warm-up, campaign, multi-target campaign, external cohorts, the pooled study and external checks. It skips whatever is already done, so running it again resumes.",
   "purpose": "Drive the whole pipeline on Helios with dependencies between Slurm jobs and resume from outputs.",
   "inputs": [
    {
     "name": "configs/campaign/base.conf",
     "description": "paths, accounts, GPU resources"
    },
    {
     "name": "Settings (environment)",
     "description": "EXTERNAL_ROOT, STATE_DIR, COMPUTE_INTERNET, ACCOUNT/PARTITION, SUBSET, MRI_FOUNDATION_REPO, CAMPAIGN_RUNS, TARGETS_RUNS, FULL_COHORT_IMAGES, EXTCHECK_ALPHA; SYNAPSE (interactive shell only)"
    }
   ],
   "outputs": [
    {
     "name": "$STATE_DIR/jobs.tsv",
     "description": "job ids per stage; a recorded job still in squeue is reused as a dependency, never submitted twice"
    },
    {
     "name": "Slurm jobs",
     "description": "submitted per stage with afterok / afterany dependencies"
    }
   ],
   "parameters": [
    {
     "key": "--datasets",
     "default": "duke,ispy2,tcga_breast,mama_mia",
     "note": "Duke is always prepared; MAMA-MIA skipped without $SYNAPSE"
    },
    {
     "key": "--runs",
     "default": "base.conf EXTCHECK_RUNS",
     "note": "B01 densenet121 + B11_lambda: trainings that get an external check"
    },
    {
     "key": "--from / --only",
     "default": "-",
     "note": "select stages"
    },
    {
     "key": "--force",
     "default": "off",
     "note": "ignore finished outputs (queued jobs still reused)"
    },
    {
     "key": "--campaign",
     "default": "configs/campaign"
    }
   ],
   "libraries": [
    "Bash",
    "Slurm (sbatch, squeue, sacct)"
   ],
   "source": [
    {
     "file": "pipeline.sh",
     "symbol": "STAGES",
     "line": 63
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_env",
     "line": 330
    },
    {
     "file": "docs/slurm.md",
     "symbol": "One entry point",
     "line": 9
    }
   ],
   "details": [
    "Stage order: env -> fetch -> duke -> mricore -> warmup -> campaign -> targets -> external -> pooled_data -> pooled_seg -> pooled_features -> pooled -> extcheck. external runs after campaign and targets so the GPU work is queued before login-node downloads start. targets is skipped when configs/targets is absent or runs/targets_v1/summary/targets/target_summary.csv exists.",
    "env (login node, no Python): Bash/sbatch, checkout state, run_experiment.sh --dry-run on the campaign base.",
    "Must exist beforehand: the checkout, Slurm, module load ML-bundle, and the MRI-CORE checkpoint (copied with scp). Everything else is fetched.",
    "Durations from the docs, not measured end to end: Duke images ~85-104 GB, I-SPY2 pilot 14.9 GB, TCGA 16.1 GB, MAMA-MIA 2.7 GB; one full 3D training ~8-10 h."
   ],
   "example": "PLACEHOLDER: bash pipeline.sh plan -> env done, fetch done, duke queued (job PLACEHOLDER-JOB-ID), ...",
   "uncertain": [
    "Fake-Slurm tested only (tests/slurm/test_pipeline.sh); not yet run on Helios (docs/acceptance.md §4k)."
   ]
  },
  {
   "id": "external_fetch",
   "name": "Fetch non-image files",
   "lane": "prep",
   "col": 0,
   "row": 1,
   "kind": "core",
   "command": "pipeline.sh (stage fetch) -> prepare_external.slurm fetch -> python -m mribreast.prepare.external external-fetch",
   "summary": "Downloads the small, non-image files every dataset needs (clinical tables, scan lists, Duke workbooks, MAMA-MIA expert masks) from their public sources and checks each one against a committed checksum.",
   "purpose": "Fill <EXTERNAL_ROOT>/<dataset>/meta/ from configs/datasets/<dataset>.files.csv.",
   "inputs": [
    {
     "name": "configs/datasets/<dataset>.files.csv",
     "description": "file, source_url, auth (none | synapse | gdc), sha256, bytes, licence, verify, note"
    }
   ],
   "outputs": [
    {
     "name": "<EXTERNAL_ROOT>/<dataset>/meta/",
     "description": "the files, sha256-checked (or row count + columns for listings that are not byte-stable)"
    },
    {
     "name": "meta/FETCHED.csv",
     "description": "what was fetched; pipeline.sh skips the stage when every file is present"
    },
    {
     "name": "data/duke/*.xlsx -> <EXTERNAL_ROOT>/duke/meta",
     "description": "links made by pipeline.sh"
    }
   ],
   "parameters": [
    {
     "key": "DATASET",
     "default": "duke | ispy2 | tcga_breast | mama_mia"
    },
    {
     "key": "$SYNAPSE",
     "default": "-",
     "note": "MAMA-MIA only; read from the environment, never from a file or argument"
    }
   ],
   "libraries": [
    "urllib (stdlib)",
    "synapseclient (MAMA-MIA, lazy import)"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "fetch",
     "line": 334
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_fetch",
     "line": 367
    },
    {
     "file": "docs/datasets/external-contract.md",
     "symbol": "section 1"
    }
   ],
   "details": [
    "Runs on the login node (internet). Resumable: .part file + os.replace; failures are listed and exit 1.",
    "The 17 sha-verified entries of configs/datasets/*.files.csv match the local copies (checked 2026-12-22)."
   ],
   "example": "PLACEHOLDER: meta/FETCHED.csv -> PLACEHOLDER-FILE.xlsx, present, sha256 ok",
   "uncertain": [
    "Login-node fetch not yet run on Helios (docs/acceptance.md §4h)."
   ]
  },
  {
   "id": "campaign_submit",
   "name": "Campaign submit (v2)",
   "lane": "orchestrate",
   "col": 1,
   "row": 0,
   "kind": "core",
   "command": "pipeline.sh (stage campaign) -> bash configs/campaign/submit.sh [--after=...] [--embed-dep=...] [--seg-dep=...]",
   "summary": "Switched off since 2026-12-24: only two of its runs (B1, A1) are planned, through configs/oncotype_two/submit.sh. What the stage does: it submits the screening campaign: for each run file one training array, then its validation, then one summary over the whole campaign. New results go to the v2 folders because the first (v1) results are frozen.",
   "purpose": "Chain train -> validate per run file -> one summarize (+ paper) with Slurm dependencies.",
   "inputs": [
    {
     "name": "configs/campaign/*.conf",
     "description": "base.conf (baseline B0) + one-factor variations; each run file sources base.conf"
    },
    {
     "name": "Prerequisite jobs",
     "description": "warm-up (afterok), MRI-CORE embeddings / masks (afterok, only for runs that use them)"
    }
   ],
   "outputs": [
    {
     "name": "runs/campaign_v2/, $SCRATCH/campaign_v2/",
     "description": "checkpoints, validations, summary (v1 in runs/campaign is FROZEN)"
    },
    {
     "name": "runs/campaign_v2/summary/ranked_configurations.csv",
     "description": "pipeline.sh skips the stage when it exists"
    }
   ],
   "parameters": [
    {
     "key": "CAMPAIGN_RUNS",
     "default": "all",
     "note": "run-file prefix filter, e.g. \"B01 A01\""
    },
    {
     "key": "box_convention",
     "default": "tcia",
     "note": "legacy reproduces a v1 run exactly"
    },
    {
     "key": "VALIDATE_GRID[fusion_alpha]",
     "default": "0, 0.25, 0.5, 0.75, 1",
     "note": "validated without retraining"
    }
   ],
   "libraries": [
    "Bash",
    "Slurm"
   ],
   "source": [
    {
     "file": "configs/campaign/submit.sh",
     "symbol": "submit.sh"
    },
    {
     "file": "configs/campaign/README.md",
     "symbol": "Screening campaign"
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_campaign",
     "line": 466
    }
   ],
   "details": [
    "Every run that uses boxes (B01 baseline with background erasing, B06-B17, MRI-CORE masks/embeddings) gets a new train_id after the box fix; runs without boxes keep theirs.",
    "Without the pipeline.sh hooks submit.sh behaves as before (it submits its own MRI-CORE prerequisites).",
    "Phase-2 seed run files A09_seeds_clinical, B18_seeds_reference, B20_seeds_resnet10, B22_seeds_lambda (configs/campaign/README.md)."
   ],
   "example": "PLACEHOLDER: B01_models -> train array PLACEHOLDER-JOB-ID -> validate (afterok) -> summarize",
   "uncertain": []
  },
  {
   "id": "targets_submit",
   "name": "Multi-target campaign (W1)",
   "lane": "orchestrate",
   "col": 1,
   "row": 4,
   "kind": "optional",
   "command": "pipeline.sh (stage targets, after warmup) -> bash configs/targets/submit.sh [--after=<warm-up job>] [TARGETS_RUNS]",
   "summary": "Switched off since 2026-12-24 (needs ONCOTYPE_V2=1). What the stage does: it runs the same pipeline for other things the Duke workbook can predict (tumour grade, receptors, triple negative, nodes, pCR, plus control targets such as age and scanner). Each run file trains, validates and is summarised per target. These are secondary, exploratory analyses: targets are never ranked against each other or against Oncotype.",
   "purpose": "Submit train -> validate per run file T01-T05 (one train task per target), then one summarize writing per-target tables and Table S6.",
   "inputs": [
    {
     "name": "configs/targets/T01-T05 *.conf + base.conf",
     "description": "base.conf sources configs/campaign/base.conf; changes only roots (targets_v1), split_scheme=master, the run label and no Oncotype paper selectors"
    },
    {
     "name": "src/mribreast/data/targets.tsv",
     "description": "target registry: key, kind (binary / multiclass / label_scheme), role (primary, secondary, control+, control-, sanity, confound, exploratory), policy profile, harmonised external column"
    },
    {
     "name": "src/mribreast/data/allowed_predictors_v2.json",
     "description": "target-aware predictor policy: profiles default / node / age_control / post_biopsy / size_control; prediction_time post_biopsy adds the pathology group"
    },
    {
     "name": "Prerequisite job",
     "description": "warm-up (afterok)"
    }
   ],
   "outputs": [
    {
     "name": "$SCRATCH/targets_v1/checkpoints, runs/targets_v1/validation",
     "description": "never mixed with campaign_v2 or the frozen v1 results"
    },
    {
     "name": "runs/targets_v1/summary/targets/<target>/",
     "description": "all_validation_metrics.csv, configuration_summary.csv, ranked_configurations.csv (ranked within that target only)"
    },
    {
     "name": "targets/target_summary.csv, targets/target_report.md",
     "description": "pipeline.sh skips the stage when target_summary.csv exists"
    },
    {
     "name": "targets/tableS6_multi_target.{csv,md} (Table S6)",
     "description": "pooled out-of-fold AUC with DeLong 95% CI per branch; controls flagged (er_pos positive, her2_pos negative, scanner_ge confound)"
    }
   ],
   "parameters": [
    {
     "key": "target",
     "default": "oncotype",
     "note": "train field; non-default enters train_id; planned targets are rejected with their reason"
    },
    {
     "key": "split_scheme",
     "default": "per_run",
     "note": "targets campaign: master (same outer fold per patient for every target); enters train_id only when not per_run"
    },
    {
     "key": "TARGETS_RUNS",
     "default": "all",
     "note": "run-file prefix filter, e.g. \"T01 T02\""
    },
    {
     "key": "FULL_COHORT_IMAGES",
     "default": "0",
     "note": "T03 (image runs) only with 1: needs full-cohort Duke images (W0.2, ~900 patients, ~350 GB)"
    },
    {
     "key": "prediction_time",
     "default": "mri",
     "note": "T04: post_biopsy (clinical + pathology comparator)"
    }
   ],
   "libraries": [
    "Bash",
    "Slurm"
   ],
   "source": [
    {
     "file": "configs/targets/submit.sh",
     "symbol": "submit.sh"
    },
    {
     "file": "configs/targets/README.md",
     "symbol": "Multi-target campaign W1"
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_targets",
     "line": 509
    },
    {
     "file": "src/mribreast/data/targets.tsv",
     "symbol": "target registry"
    },
    {
     "file": "src/mribreast/protocol/splits.py",
     "symbol": "make_master_table",
     "line": 526
    },
    {
     "file": "src/mribreast/reporting/targets.py",
     "symbol": "target_results / write_table_s6",
     "line": 127
    },
    {
     "file": "docs/research/multi-target-design.md",
     "symbol": "Implementation status"
    }
   ],
   "details": [
    "T01 tabular clinical (10 binary targets), T02 tabular clinical + 529 Saha features with LASSO (same 10), T03 B1 reference image + tabular model (grade3, er_pos, her2_pos, triple_negative, age_ge50; GPU, ~31 h per target, estimate), T04 post_biopsy comparator (rs25_erpos, pcr_duke), T05 4-class subtype (argmax, macro one-vs-rest AUC).",
    "Each target leaves out its own source columns and its profile's predictors (node_pos without suspicious_lymph_nodes; age_ge50 without age and menopause; rs25_erpos without ER/HER2).",
    "Master split: master_fold from one table of every workbook patient (seed, num_folds; strata ER x grade 3 x has Oncotype), so targets can be compared per patient. Oncotype runs keep per_run and their pinned ids.",
    "Per-target external validation: a training whose registry row names a harmonised external column (er_pos <-> er, her2_pos <-> her2, hr_pos, triple_negative / subtype4 <-> subtype, grade3 <-> grade == 3, pcr_duke <-> pcr, age_ge50 <-> age >= 50, scanner_ge <-> manufacturer) gets target_* rows (AUC, Brier, calibration, sensitivity/specificity at the Duke threshold) in its external check. base.conf sets EXTCHECK_RUNS=T03_image_reference."
   ],
   "example": "PLACEHOLDER: T01_tabular_clinical -> train array PLACEHOLDER-JOB-ID (10 targets) -> validate (afterok) -> summarize -> targets/grade3/",
   "uncertain": [
    "Synthetic data only (docs/acceptance.md §4n): target header patterns and codings are unverified on the real workbook (G0 inventory); nothing run on Helios; the GPU-hour estimate is scaled from B1, not measured.",
    "T03 is gated on full-cohort images (design W0.2, ~350 GB); the current Duke download covers the 261 Oncotype patients only.",
    "pipeline.sh extcheck resolves --runs against [A-D]* run files of --campaign, so T03_image_reference is not reached through it as shipped; run validate --external_cohort_file on the T03 trainings directly (checked from pipeline.sh run_file, not tested)."
   ]
  },
  {
   "id": "image_cache",
   "name": "Image cache (schema 2)",
   "lane": "train",
   "col": 2,
   "row": 4,
   "kind": "core",
   "command": "imaging/cache.py VolumeCache (prepared_root, subtraction_root)",
   "summary": "A shared store of the resized, normalised MRI phases. Its key is computed from the file contents and the resize settings, so every run and configuration with the same settings reuses the same entries.",
   "purpose": "Deterministic, content-keyed cache of target-grid volumes shared by all campaign configs.",
   "inputs": [
    {
     "name": "NIfTI sources",
     "description": "uid, size, sha256 of the first and last 64 KiB (gzip CRC + length)"
    },
    {
     "name": "Settings in the key",
     "description": "target_size, normalisation, resize_backend, align_corners, dtype, kind (phase | difference)"
    }
   ],
   "outputs": [
    {
     "name": "<root>/<kind>/<key[:2]>/<key>.npz",
     "description": "uncompressed float32 + affine + version; <key>.json audit; <key>.lock"
    }
   ],
   "parameters": [
    {
     "key": "cache_schema_version",
     "default": "2"
    },
    {
     "key": "prepared_root",
     "default": "$SCRATCH/duke/prepared",
     "note": "shared by all campaign configs"
    },
    {
     "key": "subtraction_root",
     "default": "-",
     "note": "difference volumes"
    }
   ],
   "libraries": [
    "numpy",
    "fcntl.flock / LockFileEx (fallback filelock)"
   ],
   "source": [
    {
     "file": "src/mribreast/imaging/cache.py",
     "symbol": "CACHE_SCHEMA_VERSION",
     "line": 52
    },
    {
     "file": "docs/imaging.md",
     "symbol": "section 3"
    }
   ],
   "details": [
    "Not in the key (so entries are shared): image_root path, model, box_mode, margins, phase_count, mask settings.",
    "Only the target grid is cached; native-grid crops are recomputed (faster than reading a float32 native entry).",
    "A truncated, damaged or schema-1 entry is rebuilt from the read-only sources; writers lock, write a temp file, fsync, os.replace.",
    "About 16.8 MB per phase at 256x256x64 (~22 GB for 257 studies)."
   ],
   "example": "PLACEHOLDER: prepared/phase/ab/ab12...npz",
   "uncertain": [
    "RAM and cache behaviour on Helios (Lustre locks) not measured (docs/acceptance.md §4f)."
   ]
  },
  {
   "id": "annotation_boxes",
   "name": "Duke boxes: tcia convention",
   "lane": "train",
   "col": 3,
   "row": 0,
   "kind": "core",
   "command": "imaging/annotations.py annotation_coverage (AnnotationBoxes with a convention)",
   "summary": "Turns the radiologist's box numbers from the Duke workbook into array positions. Since 2026-12-22 they are read the data owner's way: numbered from 1, and flipped for the series stored from the top slice down.",
   "purpose": "The single place where Annotation_Boxes.xlsx numbers become array indices.",
   "inputs": [
    {
     "name": "Annotation_Boxes.xlsx",
     "description": "start/end row, column, slice per patient"
    },
    {
     "name": "_conversion/<uid>.json sidecars",
     "description": "DICOM file order per series (from the conversion stage)"
    }
   ],
   "outputs": [
    {
     "name": "AnnotationBoxes",
     "description": "0-based half-open array boxes that carry their convention"
    },
    {
     "name": "annotation_coverage.csv",
     "description": "statuses incl. missing_slice_order, unknown_slice_order, inconsistent_slice_order; flipped studies say so in detail"
    }
   ],
   "parameters": [
    {
     "key": "box_convention",
     "default": "tcia",
     "note": "legacy = v1 reading (0-based, no flip)"
    },
    {
     "key": "box_missing_policy",
     "default": "error"
    },
    {
     "key": "box_margin",
     "default": "0.1"
    }
   ],
   "libraries": [
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/imaging/annotations.py",
     "symbol": "annotation_coverage",
     "line": 123
    },
    {
     "file": "src/mribreast/imaging/annotations.py",
     "symbol": "AnnotationBoxes",
     "line": 42
    },
    {
     "file": "docs/imaging.md",
     "symbol": "section 4"
    }
   ],
   "details": [
    "tcia: subtract 1 on every axis; flip the slice range when the sidecar shows file 1 is the highest slice.",
    "Measured on 291 MAMA-MIA expert Duke masks: boxes 1-based on all axes (median 3D IoU 0.86); the slice flip is per series (32 of 40 sampled by InstanceNumber).",
    "Identity: box_convention enters train_id only for box runs and only when not legacy, so runs without boxes keep their ids.",
    "A plain mapping without a convention is refused, so a copy never falls back to the old reading silently."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-P001 -> slice order descending: flipped",
   "uncertain": [
    "Checked against expert-mask geometry and synthetic DICOM only; the check against our own Duke NIfTI on Helios and the slice-order audit over all 922 patients are pending (docs/imaging.md §4)."
   ]
  },
  {
   "id": "ext_select",
   "name": "External: select & check",
   "lane": "external",
   "col": 5,
   "row": 0,
   "kind": "optional",
   "command": "DATASET=<ds> prepare_external.slurm: external-select, external-check",
   "summary": "For each external dataset, derives the exact list of series to download from a committed selection file (for example only the pre-treatment scan), and refuses anything outside it.",
   "purpose": "configs/datasets/<ds>.selection.csv + meta/ -> download_list.csv, checked.",
   "inputs": [
    {
     "name": "configs/datasets/<ds>.selection.csv",
     "description": "key,value,reason rows"
    },
    {
     "name": "meta/",
     "description": "listings and tables from Fetch"
    }
   ],
   "outputs": [
    {
     "name": "download_list.csv, selection_summary.json",
     "description": "series to download, sizes"
    },
    {
     "name": "check_report.csv",
     "description": "selection vs download list vs downloaded / converted"
    }
   ],
   "parameters": [
    {
     "key": "SUBSET (I-SPY2)",
     "default": "pilot",
     "note": "100 patients / 200 series / 14.9 GB; full: 982 / 1,964 / 134.9 GB"
    },
    {
     "key": "TCGA",
     "default": "91 patients / 287 series / 16.1 GB"
    },
    {
     "key": "MAMA-MIA",
     "default": "ISPY1 + NACT images, 235 cases / 768 files / 2.7 GB"
    }
   ],
   "libraries": [
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "select",
     "line": 564
    },
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "check",
     "line": 591
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_external",
     "line": 532
    }
   ],
   "details": [
    "Selections re-derived from the real listings on 2026-12-22; same numbers as the dataset docs.",
    "See the Datasets tab for why each selection is what it is."
   ],
   "example": "PLACEHOLDER: ispy2/download_list.csv -> PLACEHOLDER-SERIES-UID, T0, dce",
   "uncertain": []
  },
  {
   "id": "ext_download",
   "name": "External: download",
   "lane": "external",
   "col": 5,
   "row": 1,
   "kind": "optional",
   "command": "external-download (array over the checked list; NBIA per series or Synapse per file)",
   "summary": "Downloads only the checked series of each external dataset, on Helios, resumably.",
   "purpose": "download_list.csv -> <EXTERNAL_ROOT>/<ds>/download/.",
   "inputs": [
    {
     "name": "download_list.csv",
     "description": "checked"
    }
   ],
   "outputs": [
    {
     "name": "download/<uid>/",
     "description": "DICOM (I-SPY2, TCGA) or MAMA-MIA NIfTI files; may be deleted after conversion"
    }
   ],
   "parameters": [
    {
     "key": "DOWNLOAD_TASKS / DOWNLOAD_CONCURRENT",
     "default": "-",
     "note": "array size and throttle"
    },
    {
     "key": "MAX_GB_PER_TASK",
     "default": "-",
     "note": "guard"
    },
    {
     "key": "COMPUTE_INTERNET",
     "default": "0",
     "note": "0: login node; MAMA-MIA always on the login node (token never enters a job)"
    }
   ],
   "libraries": [
    "urllib (stdlib)",
    "synapseclient (MAMA-MIA)"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "download",
     "line": 647
    }
   ],
   "details": [
    "Images are downloaded only on Helios; the local PC holds code, docs and the committed lists."
   ],
   "example": "PLACEHOLDER: download/PLACEHOLDER-SERIES-UID/.download.json",
   "uncertain": [
    "Not yet run on Helios; compute-node internet unverified (docs/acceptance.md §4h)."
   ]
  },
  {
   "id": "ext_convert",
   "name": "External: convert (phase split)",
   "lane": "external",
   "col": 5,
   "row": 2,
   "kind": "optional",
   "command": "ispy2-convert | tcga-breast-convert | mama-mia-convert | prepare dicom-to-nifti",
   "summary": "Converts the external scans to NIfTI. Unlike Duke, most of these collections keep all contrast phases in one series, so the converter splits them into one file per phase.",
   "purpose": "download/ -> nifti/ (+ masks/), one file per phase.",
   "inputs": [
    {
     "name": "download/",
     "description": "DICOM / MAMA-MIA files"
    }
   ],
   "outputs": [
    {
     "name": "nifti/<uid>_ph<k>.nii.gz, <uid>.p<j>.nii.gz, mamamia-<case>-<k>.nii.gz",
     "description": "phase keys, pre-contrast first"
    },
    {
     "name": "masks/",
     "description": "I-SPY2 FTV SEG masks, MAMA-MIA expert masks"
    }
   ],
   "parameters": [
    {
     "key": "CONVERT_TASKS",
     "default": "-"
    }
   ],
   "libraries": [
    "pydicom",
    "nibabel",
    "SimpleITK"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/ispy2.py",
     "symbol": "convert_selected",
     "line": 763
    },
    {
     "file": "src/mribreast/prepare/tcga_breast.py",
     "symbol": "convert_manifest",
     "line": 489
    },
    {
     "file": "src/mribreast/prepare/mama_mia.py",
     "symbol": "convert_cases",
     "line": 688
    }
   ],
   "details": [
    "Phase splitting by TemporalPositionIdentifier / TriggerTime / AcquisitionTime, tested on synthetic DICOM.",
    "I-SPY2 uses the VOLSER original DCE (one series with every phase, on the grid of the FTV mask)."
   ],
   "example": "PLACEHOLDER: nifti/PLACEHOLDER-SERIES-UID_ph0.nii.gz",
   "uncertain": [
    "Real-image phase splitting and SEG-to-DCE grid alignment are untested (no images on the local PC)."
   ]
  },
  {
   "id": "ext_reorient",
   "name": "Reorient to Duke axes",
   "lane": "external",
   "col": 5,
   "row": 3,
   "kind": "optional",
   "command": "python -m mribreast.prepare.external external-reorient --to LPS (REORIENT_TO, cohort stage)",
   "summary": "Rewrites every external volume and mask to the axis order of the Duke images (axial, LPS) by swapping and flipping axes only. Without this, sagittal scans would be excluded by the external check.",
   "purpose": "Lossless reorientation of nifti/ and masks/ before cohort.csv is written.",
   "inputs": [
    {
     "name": "nifti/, masks/",
     "description": "converted volumes"
    }
   ],
   "outputs": [
    {
     "name": "nifti/, masks/ (rewritten)",
     "description": "axis permutation / flip only, voxel values and scanner positions unchanged"
    },
    {
     "name": "reorient_report.csv",
     "description": "per file: axis codes before / after, action"
    }
   ],
   "parameters": [
    {
     "key": "REORIENT_TO",
     "default": "LPS",
     "note": "empty = skip"
    }
   ],
   "libraries": [
    "nibabel"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "reorient_tree",
     "line": 1032
    },
    {
     "file": "prepare_external.slurm",
     "symbol": "REORIENT_TO",
     "line": 55
    }
   ],
   "details": [
    "No resampling. Idempotent.",
    "I-SPY2/TCGA DCE are mostly sagittal; MAMA-MIA published LAS / PSR."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-SERIES-UID_ph0.nii.gz PSR -> LPS, reoriented",
   "uncertain": [
    "The Duke conversion now turns every series to LPS (2026-12-24). Tested on synthetic series only; older Duke NIfTI files are mostly RAS."
   ]
  },
  {
   "id": "ext_cohort",
   "name": "cohort.csv contract",
   "lane": "external",
   "col": 5,
   "row": 4,
   "kind": "optional",
   "command": "ispy2-tables | tcga-breast-tables, then external-cohort",
   "summary": "Writes one harmonised table per dataset: one row per study, its phase files, and the labels coded the same way for every dataset. This table is the only thing training and validation read from an external dataset.",
   "purpose": "Harmonised study table per docs/datasets/external-contract.md section 3.",
   "inputs": [
    {
     "name": "tables/, nifti/, masks/",
     "description": "dataset-specific tables and converted files"
    }
   ],
   "outputs": [
    {
     "name": "cohort.csv",
     "description": "patient_id, study_id, collection, series_uids, phase_count; optional er, pr, her2, hr_pos, subtype, grade, pcr, rs_research, ..."
    },
    {
     "name": "cohort_audit.csv",
     "description": "included / excluded + reason"
    },
    {
     "name": "masks_manifest.csv",
     "description": "LocalFileMaskProvider format (not for Duke)"
    }
   ],
   "parameters": [
    {
     "key": "patient_id (I-SPY2)",
     "default": "ISPY2_<research id>",
     "note": "same id as MAMA-MIA, so one patient never has two ids"
    }
   ],
   "libraries": [
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/prepare/external.py",
     "symbol": "_cmd_cohort",
     "line": 1055
    },
    {
     "file": "docs/datasets/external-contract.md",
     "symbol": "section 3"
    }
   ],
   "details": [
    "rs_research is the TCGA research recurrence score, not Oncotype; oncotype_score exists for Duke only and is never a predictor.",
    "TCGA: no masks_manifest.csv yet, mask_available = 0. For the pooled study the masks come from tcga-les-check and tcga-les-convert once a convention is chosen on real images."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-P001, PLACEHOLDER-STUDY, ispy2, ..._ph0|..._ph1|..., 7",
   "uncertain": [
    "No real cohort.csv exists yet; tested with synthetic builders only (docs/acceptance.md §4j)."
   ]
  },
  {
   "id": "extcheck",
   "name": "External check (Duke model)",
   "lane": "external",
   "col": 5,
   "row": 5,
   "kind": "optional",
   "command": "pipeline.sh (stage extcheck) -> python -m mribreast validate ... --external_cohort_file <EXTERNAL_ROOT>/<ds>/cohort.csv",
   "summary": "Applies a finished Duke image model, unchanged, to an external cohort, with the decision thresholds tuned on Duke. Nothing is refitted or tuned there. Results are surrogate checks (receptors, pCR, grade, research score), never an Oncotype validation.",
   "purpose": "protocol.external.run_external_evaluation: verify the Duke training, predict per fold + fold ensemble, surrogate metrics.",
   "inputs": [
    {
     "name": "Complete Duke training + its Duke evaluation",
     "description": "same train_id; image-branch thresholds"
    },
    {
     "name": "cohort.csv, nifti/, masks_manifest.csv",
     "description": "external contract"
    }
   ],
   "outputs": [
    {
     "name": "<validation_root>/<train_id>/ext-<dataset>-<hash8>/",
     "description": "external_predictions.csv, external_metrics.csv, external_cohort_audit.csv, external_geometry_audit.csv, external_report.md, COMPLETE"
    }
   ],
   "parameters": [
    {
     "key": "external_cohort_file",
     "default": "-",
     "note": "absolute path"
    },
    {
     "key": "external_orientation_policy",
     "default": "exclude",
     "note": "or keep (flagged)"
    },
    {
     "key": "external_rs_cutoff",
     "default": "median",
     "note": "for rs_research"
    },
    {
     "key": "--runs",
     "default": "B01_models:mri_model=densenet121,B11_lambda",
     "note": "base.conf EXTCHECK_RUNS (B11 exploratory)"
    },
    {
     "key": "EXTCHECK_ALPHA",
     "default": "0.5",
     "note": "labels the eval only"
    }
   ],
   "libraries": [
    "torch",
    "scipy",
    "pandas"
   ],
   "source": [
    {
     "file": "src/mribreast/protocol/external.py",
     "symbol": "run_external_evaluation",
     "line": 138
    },
    {
     "file": "src/mribreast/reporting/external.py",
     "symbol": "target_validation",
     "line": 93
    },
    {
     "file": "src/mribreast/cli.py",
     "symbol": "build_external",
     "line": 270
    },
    {
     "file": "pipeline.sh",
     "symbol": "stage_extcheck",
     "line": 833
    },
    {
     "file": "docs/protocol.md",
     "symbol": "section 9"
    }
   ],
   "details": [
    "Image branch only: tabular and fusion are not transferred; box_mode models are rejected (no Duke box at inference).",
    "Exclusions audited: insufficient_phases, overlaps_duke_training, orientation_mismatch, phase_grid_mismatch, missing_series_file.",
    "External settings never enter eval_identity, so existing ids are unchanged; ext-* evaluations never enter the ranking.",
    "Per-target external validation (2026-12-22): for a training on a non-Oncotype target with a harmonised external column (targets.tsv column external), target_* rows come first: AUC of the model's own positive-class probability, Brier, calibration, sensitivity/specificity at the Duke threshold (multiclass: one-vs-rest and macro AUC). Targets without an external column (node_pos, t_stage_2plus, multifocal, postmeno, rs25_erpos, rs_age) get the surrogates only."
   ],
   "example": "PLACEHOLDER: ext-ispy2-00000000 -> hr_pos AUC (ensemble) = PLACEHOLDER",
   "uncertain": [
    "Verified on synthetic data only; no real external cohort has been checked yet (docs/acceptance.md §4i)."
   ]
  },
  {
   "id": "frozen_archive",
   "name": "Freeze results (v1 archive)",
   "lane": "summarize",
   "col": 6,
   "row": 5,
   "kind": "optional",
   "command": "python -m mribreast archive --source runs/campaign --dest runs/archive/oncotype_v1 --freeze_source",
   "summary": "Copies a finished results folder with a checksum list and marks the original read-only. The first Oncotype campaign (v1, before the box fix) is frozen this way; new runs write to campaign_v2.",
   "purpose": "Archive + FROZEN guard so no stage can overwrite published results.",
   "inputs": [
    {
     "name": "A finished results tree",
     "description": "e.g. runs/campaign (validation, summary, paper)"
    }
   ],
   "outputs": [
    {
     "name": "<dest>/ARCHIVE_MANIFEST.csv, ARCHIVE.json, FROZEN",
     "description": "path, bytes, SHA-256; label, source, code version"
    },
    {
     "name": "<source>/FROZEN",
     "description": "with --freeze_source"
    }
   ],
   "parameters": [
    {
     "key": "--verify NEW",
     "default": "-",
     "note": "re-hash an archive"
    }
   ],
   "libraries": [
    "hashlib (stdlib)"
   ],
   "source": [
    {
     "file": "src/mribreast/artifacts/core.py",
     "symbol": "archive_tree",
     "line": 66
    },
    {
     "file": "src/mribreast/artifacts/core.py",
     "symbol": "frozen_marker",
     "line": 40
    },
    {
     "file": "src/mribreast/cli.py",
     "symbol": "cmd_archive",
     "line": 490
    }
   ],
   "details": [
    "A FROZEN file in a directory or any ancestor makes prepare/train/validate/summarize/paper refuse to write there (FrozenArtifactError) and the controller refuse CLEAN_BEFORE_*.",
    "v1 (2026-12-22, local PC): 2,064 files, 56.6 MB archived to runs/archive/oncotype_v1 and the external disk; both verify intact.",
    "box_convention=legacy reproduces the v1 train_ids.",
    "No pooled result is stored in or taken from the v1 archive."
   ],
   "example": "PLACEHOLDER: runs/archive/oncotype_v1/FROZEN",
   "uncertain": [
    "Not yet done on Helios (same freeze, and an archive of the v1 checkpoints on scratch; docs/acceptance.md §4e)."
   ]
  },
  {
   "id": "pooled_data",
   "name": "Pooled images & phases",
   "lane": "pooled",
   "col": 0,
   "row": 7,
   "kind": "core",
   "command": "pipeline.sh (stage pooled_data) -> prepare_mama_mia.slurm, prepare_external.slurm (Duke full cohort) -> prepare-data pooled-phases",
   "summary": "Collects the pre-treatment scans of five public collections and picks the same three moments for every patient: before contrast, early after contrast and late after contrast. The moments are chosen by the time of the scan, not by its position in the list, because hospitals scan at different intervals.",
   "purpose": "Images of all pooled collections, one phase record per study (rule pooled-phases-v1) and one harmonised cohort table.",
   "inputs": [
    {
     "name": "MAMA-MIA images",
     "description": "ISPY1, ISPY2 and NACT from Synapse (needs a token in the login shell). DUKE images are never fetched"
    },
    {
     "name": "Duke full cohort",
     "description": "all 922 patients, about 350 GB of DICOM until it is deleted (estimate)"
    },
    {
     "name": "TCGA cohort.csv + NIfTI",
     "description": "from the external-cohorts stage"
    }
   ],
   "outputs": [
    {
     "name": "phase_records.csv",
     "description": "pre / early / late series per study, by time and by index"
    },
    {
     "name": "phase_audit.csv, phase_summary.json",
     "description": "excluded studies and why"
    },
    {
     "name": "mama_mia/converted/cohort.csv",
     "description": "harmonised labels"
    }
   ],
   "parameters": [
    {
     "key": "POOLED_DUKE_FULL",
     "default": "1",
     "note": "0 = only Duke series already converted; not for the final study"
    },
    {
     "key": "phase_selection",
     "default": "time",
     "note": "index = sensitivity runs O08/O09 (deferred)"
    }
   ],
   "libraries": [
    "nibabel",
    "pydicom",
    "pandas",
    "synapseclient"
   ],
   "source": [
    {
     "file": "pipeline.sh",
     "symbol": "stage_pooled_data",
     "line": 585
    },
    {
     "file": "src/mribreast/prepare/phases.py",
     "symbol": "rule pooled-phases-v1"
    },
    {
     "file": "src/mribreast/data/pooled.py",
     "symbol": "PooledCohortSource",
     "line": 324
    },
    {
     "file": "docs/pooled-runbook.md",
     "symbol": "Step 0 and step 1"
    }
   ],
   "details": [
    "Early = the post-contrast phase at 120-180 s nearest 150 s, else the first one. Late = after the early one, at 450-600 s nearest 525 s, else the last one. Studies without usable times use phases 0, 1, 2.",
    "Every patient has one canonical key; MAMA-MIA DUKE cases are our own Duke patients and are dropped.",
    "Check the free scratch space on Helios first: the parts add up to roughly 600-700 GB if nothing is deleted (estimate)."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-P001 -> pre 0 s, early PLACEHOLDER s, late PLACEHOLDER s",
   "uncertain": [
    "Not run on Helios or on real images yet (docs/acceptance.md §4p).",
    "Acquisition times in real Duke and TCGA DICOM are unverified."
   ]
  },
  {
   "id": "pooled_seg",
   "name": "Lesion masks, all collections",
   "lane": "pooled",
   "col": 0,
   "row": 8,
   "kind": "core",
   "command": "pipeline.sh (stage pooled_seg) -> segment_mri_core.slurm STAGE=train | eval | predict -> prepare-data pooled-seg-*",
   "summary": "Every collection must show the tumour in the same way. Experts outlined it for part of the patients. A segmentation model learns from those outlines, is tested on a collection it has not seen, and then outlines the remaining Duke patients.",
   "purpose": "Fine-tune MRI-CORE for lesion segmentation, measure Dice on held-out collections, predict masks for Duke patients without an expert mask, write one mask manifest.",
   "inputs": [
    {
     "name": "Expert masks",
     "description": "MAMA-MIA, 1,506 cases including 291 Duke patients"
    },
    {
     "name": "Duke annotation boxes",
     "description": "prompts"
    },
    {
     "name": "MRI-CORE checkpoint",
     "description": "must be copied to Helios by hand"
    },
    {
     "name": "TCGA lesion masks",
     "description": "made from the .les files with tcga-les-check and tcga-les-convert; a person chooses the coordinate convention"
    }
   ],
   "outputs": [
    {
     "name": "evaluation/gate_g_s.json",
     "description": "result of gate G-S"
    },
    {
     "name": "predict/qc_sheet/*.png",
     "description": "30 predicted masks for visual review"
    },
    {
     "name": "unified/mask_manifest.csv",
     "description": "expert and predicted masks of all collections"
    }
   ],
   "parameters": [
    {
     "key": "NNUNET_DUKE_MASKS",
     "default": "(unset)",
     "note": "published nnU-Net masks for the comparison in gate G-S"
    },
    {
     "key": "TCGA_MASK_MANIFEST",
     "default": "(unset)",
     "note": "without it every TCGA patient is dropped"
    }
   ],
   "libraries": [
    "torch",
    "mri_foundation (external)",
    "nibabel"
   ],
   "source": [
    {
     "file": "pipeline.sh",
     "symbol": "stage_pooled_seg",
     "line": 676
    },
    {
     "file": "src/mribreast/prepare/segmentation/train.py",
     "symbol": "pooled-seg-train"
    },
    {
     "file": "src/mribreast/prepare/segmentation/evaluate.py",
     "symbol": "pooled-seg-eval"
    },
    {
     "file": "src/mribreast/prepare/tcga_lesions.py",
     "symbol": "tcga-les-*"
    },
    {
     "file": "docs/segmentation-mri-core.md",
     "symbol": "pooled segmentation"
    }
   ],
   "details": [
    "Four leave-one-collection-out folds plus one final model. Adapters, prompt encoder and decoder are trained; the rest of MRI-CORE stays frozen.",
    "The segmenter sees images and masks only, never a target label. Which collections trained it is recorded.",
    "The content of the mask manifest is part of every train_id: supply the TCGA masks before the study starts."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-P001, mask_origin=predicted_mri_core, qc_flag=0",
   "uncertain": [
    "Not run on Helios or on real images yet (docs/acceptance.md §4r).",
    "The coordinate convention of the TCGA .les files is unknown until it is checked on the real images."
   ]
  },
  {
   "id": "gate_gs",
   "name": "Gate G-S: segmentation",
   "lane": "pooled",
   "col": 1,
   "row": 7,
   "kind": "gate",
   "command": "prepare-data pooled-seg-eval -> evaluation/gate_g_s.json; read by configs/pooled/guard.sh",
   "summary": "A stop sign. The automatic tumour outlines must be good enough before any model may use them.",
   "purpose": "Block every pooled run until the segmentation is good enough.",
   "inputs": [
    {
     "name": "dice_per_case.csv",
     "description": "held-out Duke cases with an expert mask"
    }
   ],
   "outputs": [
    {
     "name": "status",
     "description": "pass | incomplete | fail"
    }
   ],
   "parameters": [
    {
     "key": "POOLED_ACCEPT_GS_INCOMPLETE",
     "default": "0",
     "note": "1 accepts a missing nnU-Net comparison (must be reported); a fail always blocks"
    }
   ],
   "libraries": [],
   "source": [
    {
     "file": "configs/pooled/guard.sh",
     "symbol": "pooled_segmentation_open",
     "line": 28
    },
    {
     "file": "docs/pooled-runbook.md",
     "symbol": "4. Gates"
    }
   ],
   "details": [
    "Passes when the median Dice on held-out Duke is at least 0.75 and at least the nnU-Net result minus 0.05 on the same cases.",
    "incomplete = the nnU-Net masks are missing. The nnU-Net was trained on these patients, so it is an optimistic comparator."
   ],
   "example": "PLACEHOLDER: status = PLACEHOLDER",
   "uncertain": [
    "Not evaluated yet."
   ]
  },
  {
   "id": "pooled_features",
   "name": "Frozen features",
   "lane": "pooled",
   "col": 1,
   "row": 8,
   "kind": "core",
   "command": "pipeline.sh (stage pooled_features) -> pooled_features.slurm -> prepare-data mricore-embed --roi mask | radiomics",
   "summary": "Turns each tumour into a list of numbers in two ways: with a pretrained MRI model that is not trained further, and with classical shape and texture measurements. Simple models can then be trained on these numbers.",
   "purpose": "Per-study feature tables for R1, R1-mt (MRI-CORE) and RAD (PyRadiomics), same definition in every collection.",
   "inputs": [
    {
     "name": "unified/mask_manifest.csv",
     "description": "lesion masks"
    },
    {
     "name": "phase_records.csv",
     "description": "pre, early and late phase"
    }
   ],
   "outputs": [
    {
     "name": "mricore/mricore_pooled.csv",
     "description": "MRI-CORE embeddings (GPU job)"
    },
    {
     "name": "radiomics/radiomics_pooled.csv",
     "description": "PyRadiomics features (CPU array)"
    }
   ],
   "parameters": [
    {
     "key": "RADIOMICS_SHARDS",
     "default": "20",
     "note": "array tasks"
    },
    {
     "key": "--intensity",
     "default": "pre-contrast percentiles",
     "note": "open decision 3: early_clipped_fraction must be checked on real data"
    }
   ],
   "libraries": [
    "torch",
    "PyRadiomics",
    "mri_foundation (external)"
   ],
   "source": [
    {
     "file": "pipeline.sh",
     "symbol": "stage_pooled_features",
     "line": 729
    },
    {
     "file": "src/mribreast/prepare/mricore_pooled.py",
     "symbol": "mask-ROI embeddings"
    },
    {
     "file": "src/mribreast/prepare/radiomics.py",
     "symbol": "radiomics"
    },
    {
     "file": "docs/radiomics.md",
     "symbol": "PyRadiomics extraction"
    }
   ],
   "details": [
    "Inputs: pre, early, late and the enhancement map. No label is read.",
    "Run a 3-study test first (runbook, step 4)."
   ],
   "example": "PLACEHOLDER: PLACEHOLDER-P001, mricore_000=PLACEHOLDER ...",
   "uncertain": [
    "Not run on Helios or on real images yet (docs/acceptance.md §4s).",
    "PyRadiomics has not been built on Helios. Strongly enhancing lesions may be clipped in the MRI-CORE input."
   ]
  },
  {
   "id": "pooled_gate_runs",
   "name": "Gate runs G01, G02",
   "lane": "pooled",
   "col": 2,
   "row": 7,
   "kind": "core",
   "command": "POOLED_RUNS=G01 bash pipeline.sh submit --only pooled; then bash pipeline.sh submit --only pooled (G02)",
   "summary": "Two small test trainings on an easy, known target (hormone receptor status). They check that the pipeline can learn at all and decide which network is used. I-SPY2 patients are not in them.",
   "purpose": "R2 from scratch (G01) and with MedicalNet weights (G02): hr_pos, five-fold CV inside DUKE + UCSF-sagittal, one head, one seed.",
   "inputs": [
    {
     "name": "Gate G-S",
     "description": "must pass first"
    },
    {
     "name": "MedicalNet ResNet18 weights",
     "description": "copied by hand; needed for G02"
    }
   ],
   "outputs": [
    {
     "name": "runs/pooled/gates/validation/",
     "description": "gate evaluations, apart from the study results"
    },
    {
     "name": "measured hours of one 3D training",
     "description": "from G01; entered once with --set-hours-3d, all estimates scale with it"
    }
   ],
   "parameters": [
    {
     "key": "target",
     "default": "hr_pos",
     "note": "control target, not an endpoint"
    },
    {
     "key": "ensemble_seeds",
     "default": "1",
     "note": ""
    }
   ],
   "libraries": [
    "torch",
    "MONAI"
   ],
   "source": [
    {
     "file": "configs/pooled/G01_R2-scratch__init.conf",
     "symbol": "G01"
    },
    {
     "file": "configs/pooled/G02_R2-pre__init.conf",
     "symbol": "G02"
    },
    {
     "file": "configs/pooled/base.conf",
     "symbol": "gate_run"
    }
   ],
   "details": [
    "G01 runs alone first, to measure the GPU time.",
    "G03 (pilot of R3) uses the same patients and folds, but is deferred."
   ],
   "example": "PLACEHOLDER: G01 -> 5 trainings, PLACEHOLDER h each",
   "uncertain": [
    "Not run on Helios or on real images yet (docs/acceptance.md §4w)."
   ]
  },
  {
   "id": "gate_init_hr",
   "name": "Gates G-init and G-HR",
   "lane": "pooled",
   "col": 2,
   "row": 8,
   "kind": "gate",
   "command": "configs/pooled/submit.sh -> gates.py -> runs/pooled/gates/decision.json",
   "summary": "Two decisions from the gate runs. First: which of the two networks is used for everything that follows. Second: can it recognise hormone receptor status well enough? If not, the pipeline is debugged and nobody looks at the real questions.",
   "purpose": "G-init chooses the R2 backbone; G-HR is the positive control.",
   "inputs": [
    {
     "name": "G01 and G02 evaluations",
     "description": "mean fold AUC for hr_pos"
    }
   ],
   "outputs": [
    {
     "name": "decision.json",
     "description": "r2_init = scratch | pretrained; g_hr = pass or not"
    }
   ],
   "parameters": [
    {
     "key": "G-init",
     "default": "higher mean fold AUC",
     "note": "difference below 0.01: DenseNet121 from scratch"
    },
    {
     "key": "G-HR",
     "default": "AUC >= 0.60",
     "note": "of the chosen network"
    }
   ],
   "libraries": [
    "Python standard library"
   ],
   "source": [
    {
     "file": "configs/pooled/gates.py",
     "symbol": "decide",
     "line": 107
    },
    {
     "file": "docs/pooled-runbook.md",
     "symbol": "4. Gates"
    }
   ],
   "details": [
    "gates.py refuses any run that is not a gate run, or that contains an I-SPY2 patient.",
    "A decision that exists is never changed silently."
   ],
   "example": "PLACEHOLDER: r2_init = PLACEHOLDER, g_hr = PLACEHOLDER",
   "uncertain": [
    "Not evaluated yet."
   ]
  },
  {
   "id": "plan_guard",
   "name": "Plan guard",
   "lane": "pooled",
   "col": 3,
   "row": 7,
   "kind": "gate",
   "command": "configs/pooled/guard.sh (called by submit.sh and by the controller through base.conf)",
   "summary": "A second stop sign. The written analysis plan must be finished, dated and saved in Git before the study may start, so that nobody can change the questions after seeing the answers.",
   "purpose": "Refuse every study run while the analysis plan is a draft.",
   "inputs": [
    {
     "name": "docs/article/analysis-plan-pooled.md",
     "description": "still a DRAFT on 2026-12-23"
    },
    {
     "name": "decision.json",
     "description": "G-init decided, G-HR passed"
    }
   ],
   "outputs": [
    {
     "name": "runs may start",
     "description": "or WAITING / BLOCKED with the reason"
    }
   ],
   "parameters": [
    {
     "key": "Fixed on <date>",
     "default": "-",
     "note": "must replace DRAFT in the first five lines"
    },
    {
     "key": "[to fill ...]",
     "default": "-",
     "note": "no such bracket may remain"
    }
   ],
   "libraries": [
    "Bash"
   ],
   "source": [
    {
     "file": "configs/pooled/guard.sh",
     "symbol": "pooled_guard",
     "line": 40
    },
    {
     "file": "docs/pooled-runbook.md",
     "symbol": "5. How to fix the analysis plan"
    }
   ],
   "details": [
    "The plan must also be committed: the commit is its timestamp. Later changes are dated amendments.",
    "The open decisions are listed in the Design status tab."
   ],
   "example": "PLACEHOLDER: P01_R2__pcr WAITING: the analysis plan is a draft",
   "uncertain": [
    "The plan is not fixed: open decisions remain (Design status tab)."
   ]
  },
  {
   "id": "gate_r3",
   "name": "Gate G-R3: pilot G03",
   "lane": "pooled",
   "col": 3,
   "row": 8,
   "kind": "gate",
   "command": "POOLED_RUNS=G03 bash pipeline.sh submit --only pooled",
   "summary": "Checks with one small run whether the large pretrained model can be trained further without failing. Only then may the full version run. It is postponed because of the computing limit.",
   "purpose": "Pilot G03 of the adapter-tuned MRI-CORE (R3) on hr_pos.",
   "inputs": [
    {
     "name": "G03 evaluation and loss curves",
     "description": "same patients and folds as G01"
    }
   ],
   "outputs": [
    {
     "name": "g_r3 in decision.json",
     "description": "pass, or R3 stays out"
    }
   ],
   "parameters": [
    {
     "key": "rule",
     "default": "five folds finished, loss finite and falling, mean AUC > 0.5",
     "note": "a proposal: open decision 6"
    }
   ],
   "libraries": [
    "torch",
    "mri_foundation (external)"
   ],
   "source": [
    {
     "file": "configs/pooled/G03_R3__pilot.conf",
     "symbol": "G03"
    },
    {
     "file": "configs/pooled/gates.py",
     "symbol": "pilot_state",
     "line": 94
    }
   ],
   "details": [
    "Deferred tier: it starts only if it fits under 400 GPU-h next to all planned runs."
   ],
   "example": "PLACEHOLDER: g_r3 = pending",
   "uncertain": [
    "Not evaluated yet; the rule still needs the user's decision."
   ]
  },
  {
   "id": "pooled_runs",
   "name": "Pooled study runs",
   "lane": "pooled",
   "col": 4,
   "row": 7,
   "kind": "core",
   "command": "bash pipeline.sh submit --only pooled -> configs/pooled/submit.sh -> run_experiment.sh --train / --validate",
   "summary": "The study itself. The model learns from all collections except one and is then tested on the one left out. Each collection takes its turn. Several models are compared: the main 3D network, simpler image models, and models that see no image at all.",
   "purpose": "Leave-one-collection-out training and evaluation of R2 and its comparators for pCR and receptor targets.",
   "inputs": [
    {
     "name": "Crops: pre, early, late, enhancement",
     "description": "96 mm cube around the lesion"
    },
    {
     "name": "Feature tables",
     "description": "for R1, R1-mt and RAD"
    },
    {
     "name": "Receptors and age",
     "description": "for the baselines T0 (pCR paper) and AGE (Virtual biopsy)"
    }
   ],
   "outputs": [
    {
     "name": "runs/pooled/validation/<train_id>/<eval_id>/",
     "description": "one evaluation per run and head"
    },
    {
     "name": "runs/pooled/ledger.tsv",
     "description": "job ids and GPU hours"
    }
   ],
   "parameters": [
    {
     "key": "split_scheme",
     "default": "leave_collection_out",
     "note": "held out in turn: ISPY2, DUKE, UCSF-sagittal (ISPY1 + NACT)"
    },
    {
     "key": "ensemble_seeds",
     "default": "5",
     "note": "prediction = mean probability of five seeds"
    },
    {
     "key": "eval_head",
     "default": "main | ...",
     "note": "one training on TN also gives HR, HER2, ER, PR and subtype"
    },
    {
     "key": "fusion_alpha_selection",
     "default": "inner",
     "note": "weight from inner patients, never from the held-out collection"
    },
    {
     "key": "POOLED_TIERS",
     "default": "gates,primary",
     "note": "also secondary, optional, deferred"
    }
   ],
   "libraries": [
    "torch",
    "MONAI",
    "scikit-learn"
   ],
   "source": [
    {
     "file": "configs/pooled/submit.sh",
     "symbol": "submit.sh"
    },
    {
     "file": "configs/pooled/budget.sh",
     "symbol": "POOLED_GPU_LIMIT",
     "line": 10
    },
    {
     "file": "src/mribreast/models/multitask.py",
     "symbol": "multi-task models"
    },
    {
     "file": "src/mribreast/protocol/ensemble.py",
     "symbol": "seed ensemble"
    },
    {
     "file": "src/mribreast/protocol/recalibration.py",
     "symbol": "Platt recalibration"
    },
    {
     "file": "docs/protocol.md",
     "symbol": "leave-one-collection-out"
    }
   ],
   "details": [
    "Uses the same controller, train and validate stages as the Oncotype study (upper part of the diagram).",
    "Hard limit: 400 GPU-h for the whole pooled study. A job that would pass it is refused; no option raises it.",
    "Runs, tiers and estimated hours: Configurations tab, Pooled study runs. Models: Design status tab, Pooled models.",
    "pCR has its own training because it is the primary endpoint of the pCR paper."
   ],
   "loop": "Held-out collections x five seeds; each evaluated head has its own thresholds, recalibration and fusion weight.",
   "example": "PLACEHOLDER: P01_R2__pcr, held out ISPY2 -> AUC = PLACEHOLDER",
   "uncertain": [
    "Not run on Helios or on real images yet (docs/acceptance.md §4t-4w, §4z).",
    "GPU memory and hours are estimates until G01 has run."
   ]
  },
  {
   "id": "pooled_r3",
   "name": "R3 runs (deferred)",
   "lane": "pooled",
   "col": 4,
   "row": 8,
   "kind": "optional",
   "command": "POOLED_RUNS=\"O23 O24\" bash pipeline.sh submit --only pooled",
   "summary": "The large pretrained MRI model, trained further on our tumours. It answers a side question and costs a lot of computing time, so it is postponed.",
   "purpose": "R3: MRI-CORE encoder with adapters on lesion slices, attention pooling, multi-task heads.",
   "inputs": [
    {
     "name": "Gate G-R3",
     "description": "must pass"
    },
    {
     "name": "Plan guard",
     "description": "must be open"
    },
    {
     "name": "Budget",
     "description": "must leave room for every planned run and the reserve"
    }
   ],
   "outputs": [
    {
     "name": "evaluations for ESM S1",
     "description": "comparison with R2"
    }
   ],
   "parameters": [
    {
     "key": "image_arch",
     "default": "mricore_adapter",
     "note": ""
    },
    {
     "key": "slices_per_study",
     "default": "8",
     "note": "192 x 192 at 0.5 mm"
    }
   ],
   "libraries": [
    "torch",
    "mri_foundation (external)"
   ],
   "source": [
    {
     "file": "configs/pooled/O23_R3__pcr.conf",
     "symbol": "O23"
    },
    {
     "file": "configs/pooled/O24_R3__tn.conf",
     "symbol": "O24"
    }
   ],
   "details": [
    "While a deferred run is missing, its table row says pending and the q values stay provisional. Dropping it needs a change of the plan text before the plan is fixed."
   ],
   "example": "PLACEHOLDER: O23_R3__pcr DEFERRED: GPU budget",
   "uncertain": [
    "Not run on Helios or on real images yet (docs/acceptance.md §4t)."
   ]
  },
  {
   "id": "pooled_tcga",
   "name": "TCGA: final test, last step",
   "lane": "pooled",
   "col": 5,
   "row": 7,
   "kind": "core",
   "command": "POOLED_RUNS=F01 POOLED_FINAL=1 bash pipeline.sh submit --only pooled",
   "summary": "At the very end, one final model is trained on all other collections and applied once to TCGA, a set that no model of this study has used before.",
   "purpose": "Virtual biopsy only: the only external test, on 91 patients, descriptive.",
   "inputs": [
    {
     "name": "DUKE, ISPY1, ISPY2, NACT",
     "description": "all of them train the final model"
    },
    {
     "name": "TCGA images, labels and lesion masks",
     "description": "the masks must be in the unified manifest"
    }
   ],
   "outputs": [
    {
     "name": "one evaluation per head",
     "description": "TN, HR+, HER2+, ER+, PR+, subtype"
    }
   ],
   "parameters": [
    {
     "key": "POOLED_FINAL",
     "default": "0",
     "note": "must be 1; set it when every other choice is final"
    },
    {
     "key": "split_scheme",
     "default": "final",
     "note": ""
    }
   ],
   "libraries": [
    "torch"
   ],
   "source": [
    {
     "file": "configs/pooled/F01_R2__tcga_tn.conf",
     "symbol": "F01"
    },
    {
     "file": "configs/pooled/guard.sh",
     "symbol": "pooled_guard",
     "line": 40
    },
    {
     "file": "docs/pooled-runbook.md",
     "symbol": "Step 9"
    }
   ],
   "details": [
    "Each head can be evaluated with one setting only; a second setting is refused.",
    "TCGA patients are never in a fit, selection, threshold or calibration role.",
    "No pCR: TCGA patients were not treated before surgery."
   ],
   "example": "PLACEHOLDER: F01_R2__tcga_tn WAITING: final model on TCGA, the last step",
   "uncertain": [
    "Needs TCGA lesion masks, which do not exist yet."
   ]
  },
  {
   "id": "pooled_paper",
   "name": "Tables & figures, both papers",
   "lane": "pooled",
   "col": 6,
   "row": 7,
   "kind": "core",
   "command": "python -m mribreast paper --study pcr|receptor --journal radiology-ai|eur-radiol",
   "summary": "Writes the tables and figures of the two papers from the finished evaluations. A slot without its results says so instead of showing a number.",
   "purpose": "pCR paper (Radiology: AI first, then European Radiology) and Virtual biopsy (European Radiology).",
   "inputs": [
    {
     "name": "runs/pooled/validation/",
     "description": "study evaluations"
    },
    {
     "name": "segmentation evaluation",
     "description": "Dice table"
    },
    {
     "name": "runs/campaign_v2/validation",
     "description": "Oncotype result for the Virtual biopsy paper; v1 is refused"
    }
   ],
   "outputs": [
    {
     "name": "slots.csv, paper_report.md",
     "description": "what is done, incomplete or pending; draft text"
    },
    {
     "name": "tables, figures, source data",
     "description": "private/ must never be shared"
    }
   ],
   "parameters": [
    {
     "key": "--study",
     "default": "-",
     "note": "pcr | receptor"
    },
    {
     "key": "--ispy2_clinical_file",
     "default": "(unset)",
     "note": "treatment-arm side analysis (Table S6)"
    }
   ],
   "libraries": [
    "pandas",
    "matplotlib",
    "scipy"
   ],
   "source": [
    {
     "file": "src/mribreast/reporting/pooled.py",
     "symbol": "paper --study"
    },
    {
     "file": "src/mribreast/reporting/treatment_arm.py",
     "symbol": "T0+arm vs T0"
    },
    {
     "file": "docs/article/figures-and-tables.md",
     "symbol": "Pooled papers"
    },
    {
     "file": "docs/article/README.md",
     "symbol": "Paper names"
    }
   ],
   "details": [
    "Primary tests on held-out ISPY2: fused model against receptors and age (pCR paper); triple-negative AUC against 0.5 (Virtual biopsy).",
    "Collections are reported one by one, never merged into one AUC."
   ],
   "example": "PLACEHOLDER: Table 3 -> pending",
   "uncertain": [
    "Tested on synthetic data only; no pooled result exists."
   ]
  }
 ],
 "edges": [
  {
   "from": "pipeline_sh",
   "to": "external_fetch",
   "label": "stage order",
   "kind": "data"
  },
  {
   "from": "pipeline_sh",
   "to": "campaign_submit",
   "label": "campaign stage",
   "kind": "data"
  },
  {
   "from": "pipeline_sh",
   "to": "targets_submit",
   "label": "targets stage",
   "kind": "optional"
  },
  {
   "from": "targets_submit",
   "to": "controller",
   "label": "one T* run file per call",
   "kind": "optional"
  },
  {
   "from": "external_fetch",
   "to": "nbia_download",
   "label": "Duke meta/ (digest, workbooks)",
   "kind": "data"
  },
  {
   "from": "external_fetch",
   "to": "ext_select",
   "label": "meta/ per dataset",
   "kind": "optional"
  },
  {
   "from": "nbia_download",
   "to": "dicom_to_nifti",
   "label": "DICOM series",
   "kind": "data"
  },
  {
   "from": "dicom_to_nifti",
   "to": "segment_mri_core",
   "label": "NIfTI volumes",
   "kind": "optional"
  },
  {
   "from": "dicom_to_nifti",
   "to": "mricore_embed",
   "label": "NIfTI volumes",
   "kind": "optional"
  },
  {
   "from": "dicom_to_nifti",
   "to": "controller",
   "label": "image_root: NIfTI + sidecars",
   "kind": "data"
  },
  {
   "from": "segment_mri_core",
   "to": "controller",
   "label": "mask_manifest.csv",
   "kind": "optional"
  },
  {
   "from": "mricore_embed",
   "to": "controller",
   "label": "mricore_features_file",
   "kind": "optional"
  },
  {
   "from": "make_synthetic",
   "to": "controller",
   "label": "synthetic inputs (PATHS)",
   "kind": "alternative"
  },
  {
   "from": "campaign_submit",
   "to": "controller",
   "label": "one run file per call",
   "kind": "data"
  },
  {
   "from": "controller",
   "to": "resolve_config",
   "label": "argv per grid row",
   "kind": "data"
  },
  {
   "from": "resolve_config",
   "to": "prepare_audit",
   "label": "resolved cfg",
   "kind": "data"
  },
  {
   "from": "resolve_config",
   "to": "build_cohort",
   "label": "resolved cfg + train_id",
   "kind": "data"
  },
  {
   "from": "prepare_audit",
   "to": "image_cache",
   "label": "warm cache",
   "kind": "data"
  },
  {
   "from": "build_cohort",
   "to": "annotation_boxes",
   "label": "studies + workbook boxes",
   "kind": "data"
  },
  {
   "from": "build_cohort",
   "to": "tabular_features",
   "label": "studies + labels",
   "kind": "data"
  },
  {
   "from": "tabular_features",
   "to": "split_plan",
   "label": "cohort frame",
   "kind": "data"
  },
  {
   "from": "annotation_boxes",
   "to": "image_preprocess",
   "label": "array boxes",
   "kind": "data"
  },
  {
   "from": "split_plan",
   "to": "image_preprocess",
   "label": "fit / selection rows",
   "kind": "data"
  },
  {
   "from": "image_cache",
   "to": "image_preprocess",
   "label": "cached phases",
   "kind": "data"
  },
  {
   "from": "split_plan",
   "to": "tabular_branch_fit",
   "label": "fit rows",
   "kind": "data"
  },
  {
   "from": "image_preprocess",
   "to": "image_branch_fit",
   "label": "tensors [C,D,H,W]",
   "kind": "data"
  },
  {
   "from": "image_branch_fit",
   "to": "publish_fold",
   "label": "best.ckpt + meta",
   "kind": "data"
  },
  {
   "from": "tabular_branch_fit",
   "to": "publish_fold",
   "label": "joblib models",
   "kind": "data"
  },
  {
   "from": "publish_fold",
   "to": "image_preprocess",
   "label": "next outer fold",
   "kind": "loop"
  },
  {
   "from": "publish_fold",
   "to": "verify_artifacts",
   "label": "checkpoint_root/train_id",
   "kind": "data"
  },
  {
   "from": "verify_artifacts",
   "to": "predict_branches",
   "label": "loaded predictors",
   "kind": "data"
  },
  {
   "from": "predict_branches",
   "to": "fusion",
   "label": "p_image, p_tabular",
   "kind": "data"
  },
  {
   "from": "fusion",
   "to": "thresholds",
   "label": "probs incl. p_fusion",
   "kind": "data"
  },
  {
   "from": "thresholds",
   "to": "metrics_report",
   "label": "thresholds + decisions",
   "kind": "data"
  },
  {
   "from": "metrics_report",
   "to": "predict_branches",
   "label": "next outer fold",
   "kind": "loop"
  },
  {
   "from": "metrics_report",
   "to": "summarize",
   "label": "validation_root/train_id/eval_id",
   "kind": "data"
  },
  {
   "from": "ext_select",
   "to": "ext_download",
   "label": "checked download list",
   "kind": "optional"
  },
  {
   "from": "ext_download",
   "to": "ext_convert",
   "label": "DICOM / files",
   "kind": "optional"
  },
  {
   "from": "ext_convert",
   "to": "ext_reorient",
   "label": "NIfTI per phase",
   "kind": "optional"
  },
  {
   "from": "ext_reorient",
   "to": "ext_cohort",
   "label": "LPS volumes",
   "kind": "optional"
  },
  {
   "from": "ext_cohort",
   "to": "extcheck",
   "label": "cohort.csv",
   "kind": "optional"
  },
  {
   "from": "metrics_report",
   "to": "extcheck",
   "label": "Duke model + thresholds",
   "kind": "optional"
  },
  {
   "from": "extcheck",
   "to": "summarize",
   "label": "ext-* evaluations",
   "kind": "optional"
  },
  {
   "from": "summarize",
   "to": "frozen_archive",
   "label": "finished results",
   "kind": "optional"
  },
  {
   "from": "pipeline_sh",
   "to": "pooled_data",
   "label": "pooled stages",
   "kind": "data"
  },
  {
   "from": "pooled_data",
   "to": "pooled_seg",
   "label": "images, phases",
   "kind": "data"
  },
  {
   "from": "pooled_seg",
   "to": "gate_gs",
   "label": "Dice",
   "kind": "data"
  },
  {
   "from": "gate_gs",
   "to": "pooled_features",
   "label": "masks",
   "kind": "data"
  },
  {
   "from": "gate_gs",
   "to": "pooled_gate_runs",
   "label": "pass",
   "kind": "data"
  },
  {
   "from": "pooled_gate_runs",
   "to": "gate_init_hr",
   "label": "AUC for HR+",
   "kind": "data"
  },
  {
   "from": "gate_init_hr",
   "to": "plan_guard",
   "label": "backbone",
   "kind": "data"
  },
  {
   "from": "pooled_gate_runs",
   "to": "gate_r3",
   "label": "same folds",
   "kind": "optional"
  },
  {
   "from": "plan_guard",
   "to": "pooled_runs",
   "label": "plan fixed",
   "kind": "data"
  },
  {
   "from": "pooled_features",
   "to": "pooled_runs",
   "label": "feature tables",
   "kind": "data"
  },
  {
   "from": "plan_guard",
   "to": "pooled_r3",
   "label": "plan fixed",
   "kind": "optional"
  },
  {
   "from": "gate_r3",
   "to": "pooled_r3",
   "label": "pass",
   "kind": "optional"
  },
  {
   "from": "pooled_runs",
   "to": "pooled_tcga",
   "label": "all final",
   "kind": "data"
  },
  {
   "from": "pooled_tcga",
   "to": "pooled_paper",
   "label": "TCGA",
   "kind": "data"
  },
  {
   "from": "pooled_runs",
   "to": "pooled_paper",
   "label": "held-out results",
   "kind": "data"
  },
  {
   "from": "pooled_r3",
   "to": "pooled_paper",
   "label": "R3 vs R2",
   "kind": "optional"
  }
 ],
 "playOrder": [
  "pipeline_sh",
  "external_fetch",
  "nbia_download",
  "dicom_to_nifti",
  "segment_mri_core",
  "mricore_embed",
  "make_synthetic",
  "campaign_submit",
  "targets_submit",
  "controller",
  "resolve_config",
  "prepare_audit",
  "image_cache",
  "build_cohort",
  "annotation_boxes",
  "tabular_features",
  "split_plan",
  "image_preprocess",
  "image_branch_fit",
  "tabular_branch_fit",
  "publish_fold",
  "verify_artifacts",
  "predict_branches",
  "fusion",
  "thresholds",
  "metrics_report",
  "ext_select",
  "ext_download",
  "ext_convert",
  "ext_reorient",
  "ext_cohort",
  "extcheck",
  "summarize",
  "frozen_archive",
  "pooled_data",
  "pooled_seg",
  "gate_gs",
  "pooled_features",
  "pooled_gate_runs",
  "gate_init_hr",
  "plan_guard",
  "pooled_runs",
  "gate_r3",
  "pooled_r3",
  "pooled_tcga",
  "pooled_paper"
 ],
 "branchesAndOptions": [
  {
   "title": "Input source",
   "text": "Real Duke data on Helios (pipeline.sh: fetch -> select/check/download -> convert with sidecars; optional MRI-CORE masks and/or embeddings) OR make-synthetic. Both end up as file paths in the config PATHS."
  },
  {
   "title": "Branches",
   "text": "branches = image,tabular (default; fusion added automatically), image only, or tabular only. Fusion exists only when both branches are trained."
  },
  {
   "title": "Image mode",
   "text": "3D NIfTI (default), 2D slices cut from NIfTI, or ready 2D images (manifest_2d). Subtraction modes none | post_minus_pre | consecutive."
  },
  {
   "title": "Lesion location (exactly one)",
   "text": "external masks (mask_mode roi_crop | mask_channel | foreground_only), Duke boxes as model input (box_mode roi_crop | box_channel | dual_stream, 3D only), or mask-based 2D slice selection. use_annotation_boxes is a separate augmentation (background erasing)."
  },
  {
   "title": "Selection split",
   "text": "shared (calibration picks checkpoint and threshold), separate (selection vs threshold patients), outer (historical, optimistic: uses outer_eval)."
  },
  {
   "title": "Loops",
   "text": "Grid rows (controller) x outer folds (train and validate). Validation additionally loops over VALIDATE_GRID (e.g. several fusion_alpha) without retraining."
  },
  {
   "title": "Resume",
   "text": "pipeline.sh skips every stage whose outputs exist and reuses queued jobs; training skips folds with a matching COMPLETE flag; validation returns an existing COMPLETE evaluation; segmentation and embeddings skip studies with matching settings."
  },
  {
   "title": "Box convention",
   "text": "box_convention=tcia (default since 2026-12-22): 1-based rows/columns/slices, slice range flipped for series stored top-down. legacy reproduces v1. Enters train_id only for runs that use boxes."
  },
  {
   "title": "External check",
   "text": "Optional: validate --external_cohort_file applies a complete Duke image model to I-SPY2, TCGA or MAMA-MIA cohort.csv with Duke thresholds; image branch only, box_mode models rejected, results listed apart and never ranked."
  },
  {
   "title": "Frozen results",
   "text": "v1 Oncotype results are archived read-only (runs/archive/oncotype_v1, runs/campaign/FROZEN); v2 writes to runs/campaign_v2 and $SCRATCH/campaign_v2."
  },
  {
   "title": "Pooled study",
   "text": "cohort_profile=pooled: Duke, ISPY1, ISPY2 and NACT train; each collection group is held out in turn; TCGA is tested once at the end. Separate configs, results and plan (configs/pooled, runs/pooled)."
  },
  {
   "title": "Gates and plan guard",
   "text": "G-S (segmentation), G-init (backbone), G-HR (positive control), G-R3 (fine-tuning pilot), then the fixed analysis plan. Without them submit prints WAITING or BLOCKED with the reason."
  },
  {
   "title": "CPU grant",
   "text": "Conversion, phase records and radiomics are CPU jobs and need a CPU grant in ACCOUNT. Without one pipeline.sh says BLOCKED and downloads nothing."
  },
  {
   "title": "Computing limit",
   "text": "400 GPU-h for the pooled study and the two Oncotype runs together, enforced by a ledger. Deferred runs wait until they fit. All hours are estimates."
  }
 ],
 "sideTools": [
  {
   "name": "fields",
   "command": "python -m mribreast fields [--stage train]",
   "text": "Prints the field registry.",
   "source": "src/mribreast/cli.py:222"
  },
  {
   "name": "import-legacy",
   "command": "python -m mribreast import-legacy --summary_dir ... --output_dir ...",
   "text": "Normalises historical mri_brest results (run ids lg-<hash>/ev-a<alpha>-legacy) into a separate output_dir. Not part of the main flow.",
   "source": "src/mribreast/legacy/importer.py:413"
  },
  {
   "name": "mama-mia-download / mama-mia-map",
   "command": "python -m mribreast prepare-data mama-mia-map ...",
   "text": "Legacy MAMA-MIA helpers (map MAMA-MIA series UIDs onto Duke). The acquisition now runs through prepare_external.slurm DATASET=mama_mia; mama-mia-box-check measured the Duke box convention.",
   "source": "src/mribreast/prepare/mama_mia.py:104"
  },
  {
   "name": "nifti-info",
   "command": "python -m mribreast prepare-data nifti-info --image_root ...",
   "text": "Lists the geometry of converted NIfTI files.",
   "source": "src/mribreast/prepare/cli.py:60"
  },
  {
   "name": "Duke download audit",
   "command": "DATASET=duke STAGE=check CHECK_ARGS=\"--audit_only ...\" bash prepare_external.slurm run",
   "text": "Lists downloaded Duke series / NIfTI that no experiment uses.",
   "source": "docs/slurm.md (External cohorts)"
  }
 ],
 "uncertainties": [
  {
   "stage": "pooled_runs",
   "text": "Nothing of the pooled study has run on Helios or on real images; no pooled result exists. All hours are estimates."
  },
  {
   "stage": "plan_guard",
   "text": "The pooled analysis plan is a draft; open decisions remain."
  },
  {
   "stage": "pooled_tcga",
   "text": "TCGA lesion masks do not exist yet; the .les coordinate convention must be checked on real images."
  },
  {
   "stage": "pipeline_sh",
   "text": "On Helios only pipeline.sh plan has been run (2026-12-24); submit is tested with fake Slurm only. The data stages are BLOCKED until there is a CPU grant."
  },
  {
   "stage": "annotation_boxes",
   "text": "Box convention measured on 291 expert masks and synthetic DICOM; check on our own Duke NIfTI and the 922-patient slice-order audit pending on Helios."
  },
  {
   "stage": "dicom_to_nifti",
   "text": "Only synthetic DICOM series tested; sidecar presence on Helios unverified."
  },
  {
   "stage": "segment_mri_core",
   "text": "MRI-CORE masks not verified on real Duke slices."
  },
  {
   "stage": "mricore_embed",
   "text": "MRI-CORE embeddings not yet computed on real Duke data."
  },
  {
   "stage": "controller",
   "text": "Helios smoke-tested (2 folds, 1 epoch); no full-length campaign yet."
  },
  {
   "stage": "nbia_download",
   "text": "Duke download from Helios not yet run (selection checked locally)."
  },
  {
   "stage": "ext_convert",
   "text": "External phase splitting tested on synthetic DICOM only; no external image downloaded yet."
  },
  {
   "stage": "extcheck",
   "text": "External check verified on synthetic data only; no real external cohort yet."
  },
  {
   "stage": "summarize",
   "text": "Ranking on the outer folds is optimistic for the selected configuration."
  },
  {
   "stage": "targets_submit",
   "text": "Multi-target stage 1 verified on synthetic data only; header patterns unverified on the real workbook (G0); T03 waits for full-cohort images (W0.2)."
  },
  {
   "stage": "tabular_features",
   "text": "Data-based label-leak check detects exact copies only."
  }
 ]
};
