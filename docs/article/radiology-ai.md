# Radiology: Artificial Intelligence (RSNA): target journal of paper A (pooled pCR)

**Submission order for paper A:** Radiology: AI first, European Radiology if rejected; never both at once. Both formats
are generated from the same results (`paper --journal radiology-ai|eur-radiol`).

Decided 2026-12-22 (user): paper A (pCR, `docs/research/pooled-design.md`) → **Radiology: Artificial Intelligence**;
paper B (receptors/subtype) → **European Radiology** (`eur-radiol.md`). Two journals, because two papers from one
study submitted to one journal at the same time can look like salami slicing; both cite the shared analysis plan
(`analysis-plan-pooled.md`) and declare the overlap (§4).

## 1. Sources (read 2026-12-22; pages saved by the user in a browser, because pubs.rsna.org refuses automated reads)

| Page | URL | Status |
|---|---|---|
| Radiology: AI, Instructions for Authors (mentions the move to Editorial Manager on 2026-12-08) | `https://pubs.rsna.org/page/ai/author-instructions` | **verified**, source of §2–§5 |
| Radiology: AI, Manuscript Preparation Checklist (© 2025) | `https://pubs.rsna.org/page/ai/author-instructions/checklist` | **verified**, agrees with the instructions |
| Radiology (main journal), Instructions for Authors | `https://pubs.rsna.org/page/radiology/author-instructions` | read; **not** this journal; different limits (e.g. 300-word abstract) |
| Radiology: AI, Editorial Policies (data-sharing statement details) | linked from the instructions | **not read** |

The saved HTML files are not committed (third-party pages); this summary replaces them.

## 2. Original Research: limits and parts

| Item | Requirement |
|---|---|
| Main text | **≤ 3,000 words**, Introduction to Discussion; headings Introduction, Materials and Methods, Results, Discussion (subheadings allowed). Checklist section limits: Introduction ≤ 400, Methods ≤ 800, Results ≤ 1,000, Discussion ≤ 800 |
| Abstract | structured, **≤ 250 words**, headings **Purpose / Materials and Methods / Results / Conclusion**. Methods: retrospective or prospective, **date range**, n with age and sex, groups incl. controls, procedures, evaluation parallel to results, **one sentence on statistics**. Results: actual numbers, percentages, significance. Conclusion: follows from the results, answers the purpose, no elaboration on significance |
| Summary statement | **one sentence, ≤ 255 characters, bold, no abbreviations** (the manuscript-type list says "1–2 sentences"; the title-page rule is stricter, so we follow it) |
| Key Points | **up to 3**, with summary data, not repeating the summary statement, no vague language, no abbreviations except obvious ones (CT, MRI) |
| Keywords, abbreviations | 5 keywords; **≤ 10 abbreviations**, spelled out at first use in abstract and text; none in the summary statement; tables/figures define theirs in footnotes/legends |
| References | **≤ 35**, numbered in order of citation, NLM journal abbreviations, **DOI included** |
| Tables | **≤ 4**; Word, one per page at the end of the manuscript, titled, understandable alone, abbreviations in footnotes, **no merged cells** (use sub-headings), numerators/denominators for all percentages (here or in Results) |
| Figures | **≤ 6** (images, charts or graphs), **≤ 4 parts (a–d) each**; at first submission all in one document in citation order with the legend after each figure |
| Supplement | **≤ 12 pages**, one Word document (text, tables, figures with captions), "Supplemental File for Review"; summarised and referenced in the main text; not copy-edited. Raw data/spreadsheets online are encouraged; algorithms and Jupyter notebooks are accepted as supplemental material |
| Reporting checklist | required at first submission (paper returned otherwise): **CLAIM** for AI in medical imaging (2024 update); STARD for diagnostic accuracy. Items that do not apply: "N/A" |
| Alternative type | **AI in Brief**: 1,500 words, unstructured abstract ≤ 200 words, 20 references, 4 figures + tables in total, up to 3 key points; for studies applying known AI methods, may be smaller. A fallback if paper A ends up short |

## 3. Content rules that affect the text

* **Introduction:** brief, no extensive literature review; final paragraph states the **hypothesis and purpose**.
* **Methods, first paragraph:** IRB approval and consent (waiver), HIPAA if US, trial registry if any, and **whether all or
  part of the patients were previously reported, with references**. For us: public de-identified TCIA/Synapse data;
  state the ethics position of the authors' institution for secondary use of public data; cite the collections and the
  papers that used them (Saha 2018, MAMA-MIA, I-SPY2), and paper B.
* **Methods, body:** inclusion/exclusion with **numbers excluded per cause**; how the sample size was derived; who made the
  reference standard (the expert masks, pathology) and their experience; anonymisation; pre-specified primary and
  secondary outcomes; references for established methods, reasons for modified ones. Background statistics may go to the
  supplement.
* **Methods, last paragraph:** statistical methods, software with version and manufacturer, the P value for
  significance, **sample size / power justification (strongly recommended)**.
* **Results:** first paragraph = demographics; same order and subheadings as Methods; results for every analysed
  variable; "significant" only for statistical significance; numerators/denominators; coefficients or means with P values.
* **Discussion:** first paragraph restates the problem and primary results; no tables/figures cited; no unqualified
  claims, no priority claims; **limitations = second-to-last paragraph**; final paragraph summarises.
* **Style:** Word (.docx) or PDF, double spaced, Arial/Calibri/Times 11 pt, not right-justified, no page numbers; no
  "novel", "unique", "ground-breaking"; SI units.
* **Double-anonymised review:** anonymised abbreviated title page and acknowledgments; **no institution or funding in the
  manuscript**; no "as we previously described"; anonymise readers' initials.

## 4. Submission documents and policies

* **Cover letter (REQUIRED items):** title, authors; **subject overlap with published work and work under review or in
  press, explaining what is new** (PDFs of overlapping articles uploaded); conflicts of interest / industry support; sole
  submission; reasons for dual first authorship or fast-track, if any. Subject overlap is also reported in Methods.
* **Full title page:** authors with degrees and affiliations, originating institution, corresponding author, funding,
  manuscript type, word count, unanonymised acknowledgments, **data sharing statement** (Editorial Policies; not read).
* **Sole submission:** no same or similar material published or submitted elsewhere before publication. **Papers A
  and B:** different questions on overlapping patients and one infrastructure. Each cover letter and Methods declares
  the other (under review or published), explains what is new, and cites the shared analysis plan; results are not
  duplicated.
* **Preprints:** allowed before submission (arXiv etc.), not counted as prior publication; must be **disclosed with
  access**; after submission add the journal's preprint notice; after acceptance replace with the accepted version and
  the RSNA notice.
* At most two first authors; one corresponding author; Editorial Manager at `https://www.editorialmanager.com/rad-ai/`.

## 5. Figure files

| Kind | First submission | Revision (production files) |
|---|---|---|
| All | one combined document, legends after each figure | uploaded individually, file name with the figure number, legend in the caption box |
| Images (MRI cases) | ≥ 300 dpi | **TIF, PSD, AI or EPS; PNG not accepted**; 300 dpi; 3–7 inches wide; labels/arrows on a separate layer, touching the feature; crop to the area of interest; radiological orientation ("view from below" for axial MRI, patient's right on the viewer's left); same magnification across panels |
| Graphs, drawings | as image in the document | **TIF, EPS, AI, PSD or PPT at 1200 dpi**, layers kept, not upsampled; symbols legible at column width; colour allowed; all symbols defined in the legend or inside the plot area |
| Legends | | for patient images: **age, sex, clinical history**, image type, plane, contrast, **pulse-sequence information**, features to observe; define all labels and abbreviations; scale markers where appropriate. For graphs: the important points to observe |

## 6. Consequences for paper A (pooled-design.md §6b) and for `paper --journal radiology-ai`

1. **Tables 4, figures 6 (≤ 4 parts each).** Paper A's Table 5 (prior studies) goes to the supplement or the
   discussion. Fig 5 (calibration per collection + decision curve) and Fig 6 (cases) are planned within 4 parts each.
2. **Supplement ≤ 12 pages: a hard constraint.** ESM S1–S8 of §6b exceed it. Priority order inside the 12 pages:
   S3 data partitions, S8 model and training details, S1 model comparisons, S4 segmentation, S5 site probe, S6
   sensitivity, S2 pooling. The rest (full per-configuration tables, all subgroup numbers, source data) goes to a
   public repository (code + `numbers.json` + source-data CSVs), linked in the data sharing statement and allowed
   as "raw data/spreadsheets online". `paper` must write a page-budgeted supplement.
3. **Figure formats.** Charts: EPS (vector) and 1200 dpi TIF. Images: 300 dpi TIF. **No PNG for revisions.** The
   generator writes PDF + 600 dpi PNG today; `--journal radiology-ai` adds EPS and TIF at the required resolutions.
4. **Methods 800 words.** Main text keeps cohorts, design (LOCO), outcomes, models in one paragraph, statistics with
   power; the rest goes to the supplement (within the 12 pages).
5. **Abbreviations ≤ 10.** Proposed: AUC, CI, DCE, MRI (standard), pCR, HR, HER2, NAC, CNN, LOCO. "TN", "IQR" and other
   abbreviations spelled out in the main text.
6. **Summary statement and Key Points:** `paper_report.md` drafts them from `numbers.json` (≤ 255 characters, no
   abbreviations; 3 key points with numbers).
7. **Results first paragraph:** demographics (n, age as median and IQR or mean ± SD, whole numbers; all female).
8. **Double-anonymised:** generated text and figures contain no institution, cluster name or author initials; the
   ethics and data-source statements are written anonymously.
9. **Checklists:** CLAIM 2024 (primary) and STARD filled with section pointers; TRIPOD+AI cited, in the supplement if
   space allows.
10. **Preprint:** allowed; decide whether to post A and B on arXiv/medRxiv at submission (user decision).
