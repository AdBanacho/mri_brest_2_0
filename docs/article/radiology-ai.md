# Radiology: Artificial Intelligence (RSNA): target journal of paper A (pooled pCR)

Decided 2026-12-22 (user): paper A (pCR, `docs/research/pooled-design.md`) → **Radiology: Artificial Intelligence**;
paper B (receptors/subtype) → **European Radiology** (`eur-radiol.md`). Two journals, because two papers from one
study submitted to one journal at the same time can look like salami slicing; both cite the shared analysis plan
(`analysis-plan-pooled.md`).

## Original Research requirements

**Status: UNVERIFIED.** pubs.rsna.org refuses automated reads (HTTP 403, 2026-12-22). The values below come from
search-engine summaries of the author page and the AI manuscript checklist, which may be outdated. Read the live
pages in a browser before formatting the manuscript, and fix this file:
<https://pubs.rsna.org/page/ai/author-instructions>, <https://pubs.rsna.org/page/ai/author-instructions/checklist>.

| Item | Value (unverified) |
|---|---|
| Main text | ≤ 3,000 words; Introduction, Materials and Methods, Results, Discussion |
| Section limits (checklist) | Introduction ≤ 400 words; Materials and Methods ≤ 800 words |
| Abstract | structured, ≤ 250 words; state retrospective/prospective and the study date range |
| References | ≤ 35 |
| Figures | ≤ 6 (images, charts, graphs) |
| Tables | ≤ 4 |
| Checklist | CLAIM (the journal's own checklist; CLAIM 2024 update); TRIPOD+AI for prediction models |
| Not yet known | key results / summary statement format and length, supplement rules, data/code availability policy, statistics and abbreviation style, figure format/resolution, visual abstract |

Note: the main journal *Radiology* has different limits (e.g. 300-word abstract). Do not copy them.

## Consequences for the figure/table set (pooled-design.md §6b)

* Paper A has 5 main tables in §6b, one more than the (unverified) limit of 4: **Table 5 (prior studies) moves to
  the supplement** for Radiology: AI, or merges into the discussion. Figures (6) fit.
* `paper --study pcr` gets `--journal radiology-ai|eur-radiol` for slot numbering and limits; the generated content is the
  same.
* 35 references: the related-work list (`lit-pcr-neoadjuvant.md`) must be cut to the essentials.
