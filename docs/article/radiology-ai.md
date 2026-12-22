# Radiology: Artificial Intelligence (RSNA): target journal of paper A (pooled pCR)

Decided 2026-12-22 (user): paper A (pCR, `docs/research/pooled-design.md`) → **Radiology: Artificial Intelligence**;
paper B (receptors/subtype) → **European Radiology** (`eur-radiol.md`). Two journals, because two papers from one
study submitted to one journal at the same time can look like salami slicing; both cite the shared analysis plan
(`analysis-plan-pooled.md`) and declare the overlap (below).

## Sources (read 2026-12-22 from pages saved by the user in a browser; pubs.rsna.org refuses automated reads)

* **Radiology: AI Manuscript Preparation Checklist** (`https://pubs.rsna.org/page/ai/author-instructions/checklist`,
  page footer © 2025): **verified**, everything in the first table below.
* **Radiology (main journal) Instructions for Authors** (`https://pubs.rsna.org/page/radiology/author-instructions`):
  the saved file is the *main journal's* page, not Radiology: AI's. Used only for RSNA-wide style points, marked
  "Radiology" below. The Radiology: AI author-instructions page itself (manuscript types, data-sharing policy) is
  still unread.

The saved HTML files are not committed (third-party pages); this summary replaces them.

## Original Research: requirements (Radiology: AI checklist, verified)

| Item | Requirement |
|---|---|
| Files | manuscript as .docx or PDF: anonymised abbreviated title page, Abstract, Introduction, (Methods), Results, Discussion, References, Acknowledgments (anonymised), Tables. Separate full title page. Cover letter: sole submission, **conflicts of interest and subject overlap with prior publications** |
| Reporting checklist | "fully complete the appropriate checklist" for human studies; listed: STARD (diagnostic accuracy), CONSORT, PRISMA, STROBE; N/A where not applicable. For AI: CLAIM (the journal's own checklist, linked from its menu). Paper A: **CLAIM 2024 + STARD** (and TRIPOD+AI as the prediction-model guideline) |
| Abbreviated title page | full title, article type, **five keywords**, abbreviations (**≤ 10**) |
| Key Points | up to **3** main points with summary data; no repetition of the summary statement; no vague language; no abbreviations except obvious ones (CT, MRI). They become the visual abstract |
| Summary statement | **one sentence, ≤ 255 characters, bold**, the key finding |
| Abstract | **≤ 250 words**. Purpose = last sentence of the introduction. Methods: retrospective (or retrospective interpretation of prospectively acquired data), **date range**, number of patients with age (and sex), groups incl. controls, procedures, evaluation parallel to results, **one sentence on statistics**. Results: quantitative with statistical significance. Conclusions drawn from the results |
| Introduction | **≤ 400 words**; literature case, **clear hypothesis**, last sentence = purpose |
| Materials and Methods | **≤ 800 words**. First paragraph: conflicts of interest, **overlap in subjects with prior publications described and referenced**, IRB approval / HIPAA, informed consent (waiver). Retrospective/prospective, date range, subject group with age (and sex), inclusion/exclusion with **numbers excluded per cause**, consecutive or random selection, **how sample size was determined**, readers' number and expertise (initials if authors), how evaluation was done, **pre-specified primary outcome** and secondary variables. Last paragraph: statistical tests, P threshold, software with year and version, statistician's initials |
| Results | **≤ 1000 words**; mirror the methods; results for **all** variables analysed, not only significant ones; **numerators and denominators for every percentage** (sensitivity, specificity, accuracy, PPV, NPV) |
| Discussion | **≤ 800 words**; new findings without repeating results; comparison with literature; **no table or figure citations**; **limitations paragraph required, just before the conclusion** |
| Supplement | one Word document (text, tables, figures with captions), "Supplemental File for Review"; called out in the text |
| References | **≤ 35**, numbered in order of citation, journal style, verified |
| Tables | **≤ 4** (more in the supplement); title each; define abbreviations below each |
| Figures | **≤ 6** (more in the supplement); **300 dpi, 1200 dpi for line art, ≥ 3 × 3 inches**; at first submission all figures in one document in citation order with legends right after each; legends define every finding, label and abbreviation; for single-patient figures: **age and sex, image type, contrast, plane** |
| Style | ≤ 10 defined abbreviations; **no claims of priority or novelty** ("new", "novel", "unique", "ground-breaking") |

Section limits add up to 3,000 words (400 + 800 + 1000 + 800).

## RSNA-wide points from the Radiology page (apply in spirit; confirm for Radiology: AI)

* First sentence of Results: number of participants, sex, mean age ± SD or median age and IQR (whole numbers).
* State the significance threshold; report every analysed variable; no hedge terms ("trend", "marginal").
* Data-sharing statement required (policy page `https://pubs.rsna.org/page/policies#clinical`).
* Submission exclusivity: no same or similar material submitted elsewhere before publication. **For papers A and
  B:** they answer different questions on overlapping patients and one infrastructure; declare B (and A) in each
  cover letter and in the Methods first paragraph ("overlap in subjects with prior publications described"), cite the
  shared analysis plan, and do not duplicate results. Submit B first or simultaneously with an explicit statement.

## Consequences for the figure/table set (pooled-design.md §6b)

* **Tables: 4.** Paper A's Table 5 (prior studies) goes to the supplement.
* **Figures: 6.** Fits. Charts are line art: deliver vector PDF or **1200 dpi** PNG (the generator writes 600 dpi PNG
  today; `paper --journal radiology-ai` must write 1200 dpi). Images (Figure 6 cases): ≥ 300 dpi, legend with age, sex,
  sequence (DCE, contrast, phase), plane.
* **Methods 800 words:** the detailed methods (preprocessing, segmentation, model and training settings, splits,
  harmonisation) go to the supplement (ESM S3, S4, S8); the main Methods keep cohort, design, primary outcome, models in
  one paragraph, statistics.
* **Abbreviations ≤ 10:** fix a list (e.g. AUC, DCE, pCR, HR, HER2, LOCO, CNN, CI, IQR, NAC) and avoid others in the
  main text.
* **Results:** every percentage with n/N (the generator already writes "x% (n/N; CI)").
* **Key Points, summary statement:** `paper_report.md` drafts them with numbers, under the length limits.
* **35 references:** cut `lit-pcr-neoadjuvant.md` to the essentials.
* **Checklists:** CLAIM 2024 + STARD filled; TRIPOD+AI in the supplement.
