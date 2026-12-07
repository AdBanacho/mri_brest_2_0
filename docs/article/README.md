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
| [`figures-and-tables.md`](figures-and-tables.md) | What `python -m mribreast paper` generates (Figure 1, 3, 4, Tables 1–4, ESM) and where each output goes in the manuscript |

## Open questions

- External validation: which cohort (TCGA/TCIA research-version Oncotype, a temporal split of Duke, or a partner institution)? See `writing-guide.md` §1.
- Primary threshold: decided, ≤ 18 (`analysis-plan.md`). TAILORx ≤ 25 is not planned.
- Primary rule-out target sensitivity (90% or 95%): decide with a clinical co-author before results.
- Which results count as reportable? Only runs recorded as verified in `docs/acceptance.md`.
