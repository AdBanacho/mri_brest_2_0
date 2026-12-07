# Reporting guidelines

The Eur Radiol article-types page (read 2026-11-27) points AI papers to CLAIM and points to EQUATOR for the rest.

| Guideline | Applies? | Link |
|---|---|---|
| CLAIM (Checklist for AI in Medical Imaging) | yes, primary | https://pubs.rsna.org/page/ai/claim |
| TRIPOD / TRIPOD+AI (prediction models) | yes, Oncotype risk is a prediction model | https://www.equator-network.org/reporting-guidelines/tripod-statement/ |
| STARD (diagnostic accuracy) | partly, if we report threshold-based sensitivity/specificity | http://www.equator-network.org/reporting-guidelines/stard/ |
| EQUATOR index | – | https://www.equator-network.org/ |

## Where the evidence lives in the repo

Fill this in as you go: one line per checklist item, pointing at the doc or test that supports the claim.

| Checklist topic | Repo evidence |
|---|---|
| Data source, cohort, labels | `docs/data-and-tabular.md`; label rule in `CLAUDE.md` (≤18 → 0, >18 → 1) |
| Allowed predictors, no leakage of `oncotype_score` | `src/mribreast/data/allowed_predictors_v1.json` |
| Data partitions, patient-level splitting | `docs/protocol.md`; `tests/review/` |
| Preprocessing, lesion localization | `docs/imaging.md`; `docs/segmentation-mri-core.md` |
| Model, training, selection, thresholds | `docs/protocol.md` |
| Reproducibility (ids, manifests) | `docs/architecture.md` |
| What was actually run | `docs/acceptance.md` |
| Statistical analysis, CIs, calibration, partitions per fold | `docs/article/figures-and-tables.md`; `src/mribreast/reporting/stats.py`; `tests/unit/test_reporting_paper.py` |
