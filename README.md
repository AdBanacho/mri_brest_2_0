# mribreast: can breast MRI predict tumour biology at a hospital the model has never seen?

A research pipeline that trains and tests deep learning on contrast-enhanced breast MRI, from raw DICOM files to
manuscript tables. It pools public cohorts from several sources and always tests on a collection that was left out of
training.

**Python · PyTorch · MONAI · XGBoost · Slurm (NVIDIA GH200) · about 1,400 automated tests**

> **Status (December 2026): research in progress.** The software is implemented and tested. The multi-centre study has not
> been run, so this page reports no performance results. Not for clinical use.

## Why it matters

Treatment of breast cancer depends on tumour biology, which today is read from biopsy tissue. Many studies report that MRI
can predict it, but most test on patients from the same hospital as the training data. This project asks the harder
question: does the signal survive at a new site?

| Study | Question | Main endpoint |
| --- | --- | --- |
| **Treatment response** | Does MRI before treatment add to receptor status when predicting response to chemotherapy? | pathological complete response (pCR) |
| **Virtual biopsy** | Can MRI predict receptor status and subtype? | triple-negative vs other tumours |
| **Genomic risk** (earlier, single-centre) | Can MRI and clinical data predict the Oncotype DX risk group? | recurrence score ≤ 18 vs > 18 |

A null result is a realistic outcome for treatment response. The design is meant to make it informative too.

## Data

All cohorts are public. The table shows the planned study cohorts, 2,228 patients in total.

| Collection | Patients | Role |
| --- | ---: | --- |
| Duke Breast Cancer MRI (TCIA) | 922 | training, and held out in turn |
| I-SPY2 (via MAMA-MIA) | 980 | training, and held out in turn |
| I-SPY1 + NACT (via MAMA-MIA) | 235 | training, and held out in turn |
| TCGA-BRCA (TCIA) | 91 | external test for the virtual biopsy study, used once at the end |

No patient images or clinical tables are stored in this repository. Each collection has its own terms of use; see
[docs/datasets](docs/datasets).

## How it works

```mermaid
flowchart LR
  A[Public DICOM and NIfTI] --> B[Convert and verify<br/>geometry, slice order, phases]
  B --> C[Locate the tumour<br/>expert masks or MRI-CORE]
  C --> D[3D / 2D networks]
  C --> E[MRI-CORE embeddings<br/>and radiomics]
  F[Clinical data] --> G[Tabular models]
  D --> H[Late fusion]
  E --> H
  G --> H
  H --> I[Test on the<br/>held-out collection]
  I --> J[Statistics, tables, figures]
```

- **Imaging:** 3D and 2D DenseNet and ResNet models, multi-task heads for patients with incomplete labels, and seed ensembles.
- **Foundation model:** MRI-CORE for tumour segmentation and image embeddings, frozen or fine-tuned with adapters.
- **Comparators:** radiomics, clinical-only models and late fusion, so that deep learning has to beat simpler methods.

## What makes the evaluation trustworthy

- **Leave-one-collection-out testing.** All scans of a patient stay on the same side of every split.
- **No tuning on test data.** Checkpoints, thresholds, calibration and fusion weights come from inner training patients only.
- **Fixed plan.** Guards in the launcher block the study runs until the analysis plan is fixed.
- **Statistics built in:** confidence intervals, DeLong tests, calibration and decision curves.
- **Traceable results.** Run ids are hashes of the configuration and input data; changed inputs are refused, not silently mixed.
- **Open record.** [docs/acceptance.md](docs/acceptance.md) lists what was run, what failed and what is not verified.

### Example: a data error that raises no exception

Duke publishes a box around each tumour, numbered by slice, and some scans are stored in the opposite slice order. The usual
way to detect this, from file names, no longer works with the names TCIA serves today. We therefore read the slice number
inside each DICOM file and tested the rule on real scans:

| Check | Result |
| --- | --- |
| 40 random patients: rule agrees with tumour contrast | 39 (the other is a tie) |
| 22 patients with expert masks: median overlap (3D IoU) of mask and box | 0.07 as published, **0.85** after turning the mask over |

The second check showed that the copy of the expert masks we tested is itself mirrored relative to the original scans. The
pipeline now checks every Duke mask and leaves out unclear ones. Details: [docs/imaging.md](docs/imaging.md).

## Engineering

- **One configuration for laptop and cluster.** `--local` runs the same commands as a Slurm array task.
- **Resumable at scale.** Atomic writes, checksums, locked caches and a GPU-hour ledger with a fixed budget.
- **Safe data handling.** DICOM files are deleted only after the converted volume is compared voxel by voxel.
- **Tested without patient data.** Synthetic cohorts exercise the pipeline end to end on a CPU.

## Try it (no patient data, CPU only)

Python 3.10 or newer, and Bash.

```bash
python -m pip install -e ".[test]"
```

```bash
python -m mribreast make-synthetic --out runs/synthetic/data
# 3D image + tabular + fusion (legacy profile, annotation boxes, LASSO; xgboost|mlp × α∈{0,0.5,1})
bash run_experiment.sh --local --train     --config configs/synthetic_cpu_3d.conf
bash run_experiment.sh --local --validate  --config configs/synthetic_cpu_3d.conf
bash run_experiment.sh --local --summarize --config configs/synthetic_cpu_3d.conf
# 2D slices selected by mask + external masks (roi_crop|mask_channel) + tabular + fusion
bash run_experiment.sh --local --train     --config configs/synthetic_cpu_2d.conf
bash run_experiment.sh --local --validate  --config configs/synthetic_cpu_2d.conf
bash run_experiment.sh --local --summarize --config configs/synthetic_cpu_2d.conf
python -m pytest -q                           # unit, parity (set MRI_BREAST_LEGACY_REPO), bash controller tests
```

Optional extras: `.[prepare]` (download and DICOM conversion), `.[segment]` (MRI-CORE segmentation), `.[radiomics]`.
To run on real data or on a Slurm cluster, see [docs/slurm.md](docs/slurm.md) and
[docs/pooled-runbook.md](docs/pooled-runbook.md).

<details>
<summary><b>Commands and code layout</b></summary>

```bash
bash run_experiment.sh --prepare | --train | --validate | --summarize \
     [--config experiment.conf] [--local] [--dry-run] [--show-config] [--dependency afterok:ID]
```

The Python entry point is `python -m mribreast`. Every setting is declared once, in `src/mribreast/config/fields.tsv`, which
Bash and Python share.

| Path | Contents |
| --- | --- |
| `src/mribreast/config` | `fields.tsv` registry, typed parsing, combination rules, `train_id` / `eval_id` |
| `src/mribreast/contracts.py` | typed columns, label definition, geometry, mask record, Protocols (`CohortSource`, `MaskProvider`, `BranchTrainer`, `FittedPredictor`) |
| `src/mribreast/data` | Duke readers, cohort profiles, imaging features, density adapter, allowed-predictor policy |
| `src/mribreast/tabular` | preprocessing, LASSO, XGBoost/MLP, `TabularBranch` |
| `src/mribreast/imaging` | geometry, NIfTI loading, subtraction, locked atomic cache, annotation boxes, 2D slicing, masks |
| `src/mribreast/models` | 3D/2D networks, Lightning classifier, `ImageBranch` |
| `src/mribreast/protocol` | split plan, thresholds, fusion, resumable training, validation |
| `src/mribreast/reporting` | metrics, validation tables/plots, summary ranking |
| `src/mribreast/legacy` | historical report importer/exporter, legacy checkpoint names |
| `src/mribreast/prepare` | explicit data preparation (NBIA/TCIA, DICOM→NIfTI, MAMA-MIA, MRI-CORE lesion segmentation → mask manifest) |
| `run_experiment.{sh,slurm}`, `experiment.conf`, `configs/` | Bash controller and example configurations |

</details>

## Documentation

| For | Read |
| --- | --- |
| Study design and analysis | [pooled design](docs/research/pooled-design.md), [draft analysis plan](docs/article/analysis-plan-pooled.md), [protocol](docs/protocol.md) |
| Literature | [related work](docs/article/related-work.md), [treatment response](docs/research/lit-pcr-neoadjuvant.md), [receptors and subtype](docs/research/lit-receptor-subtype-grade.md) |
| Software | [architecture](docs/architecture.md), [imaging](docs/imaging.md), [data and tabular models](docs/data-and-tabular.md), [segmentation](docs/segmentation-mri-core.md), [radiomics](docs/radiomics.md) |
| Evidence and limits | [acceptance record](docs/acceptance.md), [parity with the first version](docs/legacy-parity.md), [migration](docs/migration.md) |

## Limits

- The full multi-centre study, including the new Duke conversion, has not been run.
- The slice-order and mask checks above cover samples, not yet the whole cohort.
- The Oncotype cut-off (18) is a definition of this project, not clinical guidance.
- Raw images, identifying metadata, checkpoints and run outputs are git-ignored and must never be committed.

## Licence

The code and documentation are released under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE). The licence
does not cover the datasets or the pretrained models, which keep their own terms. Some of them exclude commercial use,
which may also affect models trained on them.

## Author

Adrian Banachowicz ([@AdBanacho](https://github.com/AdBanacho)). Questions and collaboration: please open an issue.
