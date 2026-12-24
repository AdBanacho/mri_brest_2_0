# Article writing knowledge base

These are notes on writing up `mribreast` 2.0 as an **Original Article in European Radiology** (https://journals.myesr.org/eur-radiol/). Record the source URL and the date you read it for every requirement, because author guidelines change.

| File | Contents |
|---|---|
| [`writing-guide.md`](writing-guide.md) | **Start here.** Literature gap, positioning, manuscript template, figures/tables plan, style rules, evidence checklist |
| [`eur-radiol.md`](eur-radiol.md) | European Radiology requirements: Original Article limits, mandatory files, formatting rules |
| [`eur-radiol-examples.md`](eur-radiol-examples.md) | 4 recent Eur Radiol ML Original Articles on breast MRI (2024–2026), read in full, with house-style lessons |
| [`related-work.md`](related-work.md) | Paper cards (the 4 papers you supplied) and a search of 15 papers and 2 reviews on MRI → Oncotype |
| [`reporting-guidelines.md`](reporting-guidelines.md) | CLAIM, TRIPOD(+AI), STARD: which apply and where the repo evidence lives |
| [`analysis-plan.md`](analysis-plan.md) | **Pre-specified analysis plan (2026-12-07):** working title, RS ≤ 18, patient unit, B1 at α = 0.5, primary comparison B1 fused vs A1 clinical-only |
| [`analysis-plan-pooled.md`](analysis-plan-pooled.md) | **Draft** plan of the pooled study (pCR paper and virtual biopsy). How to fix it, and the open decisions: [`../pooled-runbook.md`](../pooled-runbook.md) §5–6 |
| [`radiology-ai.md`](radiology-ai.md) | Radiology: Artificial Intelligence requirements (first choice for the pCR paper) |
| [`figures-and-tables.md`](figures-and-tables.md) | What `python -m mribreast paper` generates for the Oncotype manuscript, and `paper --study pcr\|receptor` for the two pooled papers |

## Paper names

Since the pooled pivot (2026-12-22, `docs/research/pooled-design.md`) there are two papers on one infrastructure. Use
these short names in docs, commits and file names:

| Short name | Paper | Question | Journal |
|---|---|---|---|
| **pCR paper** (paper A) | pooled pCR | Does pre-treatment DCE-MRI add to receptor status for predicting pCR at a new site? | Radiology: AI, then European Radiology ([`radiology-ai.md`](radiology-ai.md)) |
| **Virtual biopsy** (paper B) | receptors and subtype | Can pre-treatment DCE-MRI predict receptor status and subtype (primary: triple-negative) at a new site, without tissue? | European Radiology ([`eur-radiol.md`](eur-radiol.md)) |

"Virtual biopsy" is the preferred name for paper B (user, 2026-12-23). Define it at first use: a prediction from images that
does not replace a tissue biopsy (user, confirmed in decision 8). The term is used in the literature for
image-based prediction of tissue-derived markers. Make clear that the aim is to complement a biopsy, not replace it.
The Oncotype analysis is reported inside the virtual-biopsy paper as a pre-specified negative result
(`docs/research/pooled-design.md` §6b).

## Open questions

- External validation: which cohort (TCGA/TCIA research-version Oncotype, a temporal split of Duke, or a partner institution)? See `writing-guide.md` §1.
- Primary threshold: decided, ≤ 18 (`analysis-plan.md`). TAILORx ≤ 25 is not planned.
- Primary rule-out target sensitivity (90% or 95%): decide with a clinical co-author before results.
- Which results count as reportable? Only runs recorded as verified in `docs/acceptance.md`.
