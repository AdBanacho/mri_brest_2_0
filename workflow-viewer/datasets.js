/* Datasets view: which datasets the pipeline uses and why, and which candidates are not used and why.
   Hand-written mirror of docs/datasets/*.md and configs/datasets/*.selection.csv (state 2026-12-23) and of
   docs/research/pooled-design.md section 2 (pooled study); keep them in step. Facts only from those files; "unknown" where the docs do not say. No patient-level data. */
(function () {
  "use strict";

  const W = window.WFV;
  if (!W) return;
  const esc = W.esc;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  const docLink = (f, label) => `<a href="../${esc(f)}" target="_blank" rel="noopener"><code>${esc(label || f)}</code></a>`;

  // ------------------------------------------------------------------ pooled study: collection -> use
  // [collection, patients, images from, training, held-out fold, external test, why]
  const POOLED = [
    ["DUKE", "922 (pCR known for 280)", "TCIA, our own conversion", "yes", "yes: key secondary test", "no", "Receptors for all patients, and annotation boxes. The full cohort is needed for the Virtual biopsy paper"],
    ["ISPY2", "980 (316 with pCR)", "MAMA-MIA", "yes", "yes: **primary test** of both papers", "no", "Largest collection, so the narrowest confidence interval. It records HR and HER2, but not ER and PR"],
    ["ISPY1", "171 (49 with pCR)", "MAMA-MIA", "yes", "yes, together with NACT as \"UCSF-sagittal\"", "no", "Another scan orientation (sagittal) and older protocols"],
    ["NACT", "64 (11 with pCR)", "MAMA-MIA", "yes", "yes, together with ISPY1", "no", "Too small for a fold of its own; same site and scan orientation as ISPY1"],
    ["TCGA", "91", "TCIA TCGA Breast Radiogenomics", "**never**", "no", "yes: once, as the last step", "The only untouched test set. Receptors only: no pCR, because these patients were not treated before surgery"],
    ["MAMA-MIA DUKE images", "291", "—", "**never**", "**never**", "**never**", "The same patients as our own Duke data. The images are not downloaded; only the 291 expert masks are used"],
  ];

  // ------------------------------------------------------------------ used datasets
  // role: train | heldout | final | external | masks. Each fact is [label, markdown-ish text].
  const USED = [
    {
      id: "duke", name: "Duke-Breast-Cancer-MRI", tag: "Primary cohort", roles: ["train", "heldout", "masks"],
      why: "The only TCIA breast MRI collection with a clinical Oncotype DX score for a usable number of patients (the scout found only BREAST-DIAGNOSIS otherwise, with 11 scores). All Oncotype models are trained and cross-validated here; the annotation boxes give lesion location. In the pooled study the full cohort trains, and is held out once.",
      facts: [
        ["Role", "Training and patient-grouped nested CV (Oncotype target); source of every model applied to external cohorts"],
        ["Patients", "922 in the workbook; **261** with a numeric Oncotype score; **257 studies** included by the campaign profile (159 RS ≤ 18 / 98 RS > 18). The other 661 have no Oncotype score; the multi-target campaign and the pooled study use them"],
        ["Selection", "`duke.selection.csv`: cohort `outcome` (261); profiles `general:explicit:4` (pre + 3 posts) and `duke_legacy_3d:metadata:5` (D01 only)"],
        ["Labels", "`oncotype_score` → binary ≤ 18 / > 18 (optional 3-class ≤ 18 / (18,31] / > 31); never a predictor. Clinical and 529 imaging features for the tabular branch"],
        ["Lesion location", "`Annotation_Boxes.xlsx`, read with `box_convention=tcia` (1-based, ~10 % of series flipped)"],
        ["Image download", "1,380 series / **101.5 GB** (both profiles); `general:explicit:4` alone 1,028 / 85.0 GB. Old whole-study download: 1,458 / 103.9 GB; The pooled study needs the full cohort (`duke_full.selection.csv`): about 350 GB of DICOM until it is deleted (estimate)"],
        ["Where", "Helios: `pipeline.sh` stage `duke` (download on the login node, convert as a CPU job, sidecars written)"],
        ["Licence", "CC BY-NC 4.0 (TCIA, doi:10.7937/TCIA.e3sv-re93)"],
      ],
      docs: [["configs/datasets/duke.selection.csv"], ["docs/slurm.md", "docs/slurm.md (Duke audit)"], ["docs/imaging.md", "docs/imaging.md §4"]],
    },
    {
      id: "ispy2", name: "I-SPY2 (TCIA ISPY2 + ACRIN-6698)", tag: "External check; labels for the pooled study", roles: ["heldout", "train", "external", "masks"],
      why: "The largest pre-treatment DCE cohort with pCR, HR and HER2 for every patient, a standardised multi-site protocol and voxel tumour masks (FTV SEG) that Duke lacks. Used to check whether a Duke image model carries receptor / pCR signal to other sites. It has no Oncotype score.",
      facts: [
        ["Role", "Oncotype study: external check only (`validate --external_cohort_file`). Pooled study: trains, and is the **primary held-out collection**; its images and masks then come from MAMA-MIA, the treatment arm from the TCIA workbook"],
        ["Patients", "Imaging Cohort 1: **985** (719 in `ISPY2` + 266 stored in `ACRIN-6698`); 982 with T0 images. ACRIN-6698 is handled as part of I-SPY2 (deduplicated by the 6-digit research ID)"],
        ["Selection", "`ispy2.selection.csv`: T0 only, VOLSER original DCE + FTV SEG, pCR/HR/HER2 required. **Pilot first** (default): 100 patients, pCR × subtype balanced, 200 series, **14.9 GB**. `SUBSET=full`: 982 patients, 1,964 series, **134.9 GB**"],
        ["Labels (cohort.csv)", "`hr_pos`, `her2`, `pcr` (all 985); `subtype` from HR × HER2; `grade` = ACRIN SBR grade (ACRIN-6698 patients only); `er`/`pr` empty (not published). pCR 317/985 (32.2 %), HR+ 537, HER2+ 244, TN 360"],
        ["Scratch on Helios", "pilot ≈ 35 GB; full ≈ 300 GB peak (estimate), ≈ 150 GB after deleting DICOM"],
        ["Where", "Helios only (`prepare_external.slurm DATASET=ispy2`); no DCE image on the local PC"],
        ["Licence", "CC BY 4.0 + TCIA Data Usage Policy (doi:10.7937/TCIA.D8Z0-9T85; ACRIN-6698 doi:10.7937/TCIA.KK02-6D95)"],
        ["Caveats", "Image cropped to the tumour breast in 817 studies (Duke is bilateral); pre + 5–8 posts vs Duke 4; MAMA-MIA ISPY2 and BreastDCEDL_ISPY2 are the same patients, never independent sets"],
      ],
      docs: [["docs/datasets/ispy2.md"], ["configs/datasets/ispy2.selection.csv"]],
    },
    {
      id: "tcga_breast", name: "TCGA-BRCA / TCGA Breast Radiogenomics", tag: "External check; last test of the pooled study", roles: ["final", "external"],
      why: "An independent multi-site set (UPMC, Roswell Park, MSKCC, Mayo) with receptors from the GDC: an external check of the receptor positive control and the HER2 negative control. Its recurrence score is a research RNA re-implementation, so Oncotype targets are not evaluable; only a rank check is possible.",
      facts: [
        ["Role", "Never used for training or tuning; training on 91 patients would cost the only independent test set. Oncotype study: external check. Pooled study: tested once, as the last step of the Virtual biopsy paper"],
        ["Patients", "**91** imaged patients of the analysis result (84 = published cohort with research assays); all GE 1.5 T"],
        ["Selection", "`tcga_breast.selection.csv`: the 91 digest patients, the radiologist-annotated study, DCE roles pre/post/multiphase/unnamed → **287 series, 16.1 GB**"],
        ["Labels (cohort.csv)", "`er`, `pr`, `her2` (FISH, else IHC), `hr_pos`, `subtype` from receptors; `rs_research` = research GHI_RS (**not** Oncotype); `pcr`, `grade` empty (not available). ER+ 77 / ER− 14, HER2+ 18 / 72, TN 11"],
        ["Masks", "none yet: the `.les` files do not say where their coordinates start. `tcga-les-check` and `tcga-les-convert` exist; a person must choose the convention on the real images. Without masks the pooled TCGA test cannot run"],
        ["Where", "Helios only (`prepare_external.slurm DATASET=tcga_breast`)"],
        ["Licence", "CC BY 3.0 (analysis result doi:10.7937/K9/TCIA.2014.8SIPIY6G; images doi:10.7937/K9/TCIA.2016.AB2NAZRP); GDC clinical: open-access tier"],
        ["Caveats", "Few ER-negatives (14): wide CIs. Research RS: 68 % of ER+/HER2− are > 30, so the 18/25 cut-offs are meaningless there"],
      ],
      docs: [["docs/datasets/tcga-breast-radiogenomics.md"], ["configs/datasets/tcga_breast.selection.csv"]],
    },
    {
      id: "mama_mia", name: "MAMA-MIA", tag: "Pooled images and masks", roles: ["train", "heldout", "masks", "external"],
      why: "1,506 expert-corrected tumour segmentations. The 291 Duke masks measured the Duke box convention (1-based, ~10 % flipped series), which led to the box fix. Its ISPY1, ISPY2 and NACT images and masks train and test the pooled study. Its DUKE images duplicate our own and are never downloaded.",
      facts: [
        ["Role", "Box-convention reference (Duke expert masks); second mask source for I-SPY2; images of ISPY1, ISPY2 and NACT for the pooled study; ISPY1 + NACT for the external check"],
        ["Cases", "1,506: DUKE 291, ISPY1 171, ISPY2 980, NACT 64. Only **22** of the 261 Duke Oncotype patients are among the 291 DUKE cases, so the masks cannot replace the boxes for Oncotype"],
        ["Selection", "Pooled study (`pooled_data`): images of ISPY1, ISPY2 and NACT (1,215 cases, about 50 GB) and the expert masks. External check (`mama_mia.selection.csv`): images of ISPY1 + NACT only (235 cases, 768 files, 2.7 GB). DUKE images: never"],
        ["Labels (cohort.csv)", "`age`, `er`, `pr`, `her2`, `pcr`; `hr_pos` = `hr`; `subtype` from HR × HER2 (never `tumor_subtype`, which is not harmonised); `grade` Nottingham → 1/2/3; `oncotype_score` only on DUKE rows. pCR known 1,491 / 440 events"],
        ["Access", "Free Synapse account + personal access token in `$SYNAPSE` (no DUA). The token never enters a job: download always on the login node"],
        ["Where", "Helios only (`prepare_mama_mia.slurm` for the pooled study, `prepare_external.slurm DATASET=mama_mia` for the external check); MAMA-MIA-Lite Duke masks (RAS+) were read on the local PC for the box check only"],
        ["Licence", "CC BY-NC 4.0 (non-commercial; cite the Sci Data paper and the four TCIA collections)"],
        ["Caveats", "Duke pCR is strict ypT0 here vs ypT0/is for I-SPY2; ISPY1 and NACT are sagittal; the masks are expert-corrected nnU-Net outputs (record `known_overlap`; for I-SPY2 the nnU-Net was trained on these patients)"],
      ],
      docs: [["docs/datasets/mama-mia.md"], ["docs/research/pooled-design.md", "docs/research/pooled-design.md §2"], ["configs/datasets/mama_mia.selection.csv"]],
    },
  ];
  const ROLE_LABEL = { train: "Training", heldout: "Held-out collection (pooled)", final: "Final external test (pooled)", external: "External check (Oncotype)", masks: "Masks / lesion location" };

  // ------------------------------------------------------------------ not used
  // status: later (candidate for later) | dup (duplicate of a used source) | excluded (deliberately left out)
  //         | no (not useful for our targets) | notmri
  // [name, status, n, size, licence, reason, source doc]
  const NOT_USED = [
    ["Advanced-MRI-Breast-Lesions", "later", "632 sessions; clinical data for 200 (89 index tumours after excluding post-NAT)", "645.6 GB (DCE for the 200 ≈ 61 GB, estimate)", "CC BY 4.0", "Scout rank 2 (score 6): small external test for ER/HR, Ki-67, grade and a benign-vs-malignant sanity target. Power only detects gross failure (CI ±0.13–0.16). Needs a phase splitter and a DICOM SEG reader. Survey only, nothing fetched", "docs/datasets/tcia-scout.md"],
    ["ACRIN-Contralateral-Breast-MR (ACRIN 6667)", "later", "984 imaged", "199.6 GB", "CC BY 4.0", "Scout rank 3 (score 5): possible external set for lobular histology (ILC 109). **Unverified** whether the index breast is in the field of view; no receptor/grade fields. Only after a 50-patient (~10 GB) pilot shows the index breast in ≥ 60 %", "docs/datasets/tcia-scout.md"],
    ["BREAST-DIAGNOSIS", "no", "88 (51 in the clinical sheet)", "60.9 GB", "CC BY 3.0 (429/523 NBIA series carry no licence tag)", "Scout rank 4 (score 3): Oncotype for only 11 cases (5 > 18) — too small for any AUC (CI ±0.33). At most qualitative case review", "docs/datasets/tcia-scout.md"],
    ["EA1141", "no", "500 screened women", "2.82 TB (MR 367.1 GB)", "CC BY 4.0", "Scout rank 5 (score 2): screening abbreviated MRI, 7 invasive cancers. Not a source for any of our targets (domain-shift / BPE probes only)", "docs/datasets/tcia-scout.md"],
    ["QIN-BREAST", "no", "68", "11.4 GB", "CC BY 3.0", "Score 2: tiny pCR check, research protocol unlike Duke; pCR counts not checked", "docs/datasets/tcia-scout.md"],
    ["CMB-BRCA", "no", "50", "78.9 GB", "CC BY 4.0 (images)", "Score 1: clinical data are controlled access (dbGaP / Biobank); nothing requested", "docs/datasets/tcia-scout.md"],
    ["QIN-BREAST-02", "no", "13", "4.2 GB", "CC BY 4.0 / 3.0", "Score 1: too small", "docs/datasets/tcia-scout.md"],
    ["QIN Breast DCE-MRI", "no", "10", "15.9 GB", "CC BY 3.0", "Score 1: too small (pCR 3 / non-pCR 7)", "docs/datasets/tcia-scout.md"],
    ["RIDER Breast MRI", "no", "5", "0.4 GB", "CC BY 3.0", "Score 0: DWI test-retest, no labels", "docs/datasets/tcia-scout.md"],
    ["ACRIN-6698 (as a separate cohort)", "dup", "385 (266 in I-SPY2 Cohort 1)", "842 GB (whole collection)", "CC BY 4.0", "Handled as part of I-SPY2: its 266 Cohort-1 patients are selected (T0) with the I-SPY2 dataset. The other 119 are not randomised / not in Cohort 1 and have no Cohort-1 labels", "docs/datasets/ispy2.md"],
    ["BreastDCEDL_ISPY2", "dup", "982", "unknown", "unknown", "Very likely the same I-SPY2 patients; never an independent external set", "docs/datasets/ispy2.md"],
    ["MAMA-MIA DUKE images", "dup", "291 cases", "44.1 GB", "CC BY-NC 4.0", "**Never used, in no study.** The same patients as our own Duke data (one image source per patient). Only the DUKE expert masks are used", "configs/datasets/mama_mia.selection.csv"],
    ["TCIA I-SPY2 images in the pooled study", "dup", "same patients", "—", "CC BY 4.0", "The pooled study reads the MAMA-MIA copy of ISPY2 (with expert masks). The TCIA copy serves the external check of the Oncotype models; a patient is never loaded twice", "docs/research/pooled-design.md"],
    ["ACRIN-6698 patients outside Cohort 1", "excluded", "119", "—", "CC BY 4.0", "No Cohort-1 labels", "docs/research/pooled-design.md"],
    ["MAMA-MIA challenge test set", "excluded", "574", "—", "—", "Three European centres; not distributed. If the organisers reopen the evaluation: one submission with the frozen model, descriptive only", "docs/research/pooled-design.md"],
    ["ISPY1 (TCIA collection) + ISPY1-Tumor-SEG-Radiomics", "dup", "222 (+163 STV masks)", "unknown", "CC BY 3.0 (ISPY1 per MAMA-MIA doc)", "ISPY1 images are taken from MAMA-MIA (171 cases), so the TCIA copy is not fetched", "configs/datasets/mama_mia.selection.csv"],
    ["Breast-MRI-NACT-Pilot (TCIA collection)", "dup", "64", "unknown", "CC BY 3.0 (per MAMA-MIA doc)", "NACT images are taken from MAMA-MIA (64 cases)", "configs/datasets/mama_mia.selection.csv"],
    ["MAMA-MIA nnU-Net weights", "later", "—", "1.18 GB", "CC BY-NC 4.0", "We do not run it. Gate G-S compares our masks with its published masks (49.7 MB)", "docs/datasets/mama-mia.md"],
    ["MAMA-MIA official / MedVision train-test splits", "excluded", "1,054 / 452", "—", "—", "Irrelevant to our CV; never tune on the MAMA-MIA challenge test set", "docs/datasets/mama-mia.md"],
    ["I-SPY2 timepoints T1–T3", "excluded", "—", "part of 2,588 GB (both collections, all visits)", "CC BY 4.0", "Encode the treatment response: leakage for pCR. `external-check` fails if one is added", "configs/datasets/ispy2.selection.csv"],
    ["I-SPY2 raw DCE, SER/PE maps, DWI, T2", "excluded", "—", "raw T0 ≈ 485 GB; SER/PE 18.4 / 36.5 GB", "CC BY 4.0", "VOLSER original DCE already holds every phase on the mask grid; raw DCE costs about 3× more and differs by vendor", "docs/datasets/ispy2.md"],
    ["I-SPY2 BMMR2 files, Multi-feature-MRI-NACT-Data.xlsx", "excluded", "384 (multi-feature)", "—", "CC BY 4.0", "Not pipeline inputs; the multi-feature table (FTV, diameters, BPE over T0–T3) is forbidden as predictors", "docs/datasets/ispy2.md"],
    ["Other TCGA-BRCA MR patients", "excluded", "43", "whole collection MR 87.7 GB", "CC BY 3.0", "No radiologist reads, assays or segmentations; only the 91 analysis-result patients are selected", "configs/datasets/tcga_breast.selection.csv"],
    ["TCGA research RS for Oncotype targets", "excluded", "56 ER+/HER2− with a score", "—", "CC BY 3.0", "Research RNA score, miscalibrated against clinical RS: `rs18`/`rs3`/`rs25` not evaluable; rank check only", "docs/datasets/tcga-breast-radiogenomics.md"],
    ["LuminalB-Breast-MR-Enhancement", "no", "48", "unknown", "unknown", "Listed as covered by the TCGA work in the scout; not part of the TCGA selection. Reason not documented (unknown)", "docs/datasets/tcia-scout.md"],
    ["DICOM-SR-Breast-Clinical", "no", "—", "unknown", "unknown", "Structured clinical SR of TCGA-BRCA, BREAST-DIAGNOSIS, ISPY1, NACT-Pilot: the same clinical data come from the tables already fetched", "docs/datasets/tcia-scout.md"],
    ["Duke patients without an Oncotype score (Oncotype study)", "excluded", "661", "part of the full cohort", "CC BY-NC 4.0", "No Oncotype label. The multi-target campaign and the pooled study use them", "configs/datasets/duke.selection.csv"],
    ["Duke NRRD breast/FGT/vessel masks, density assessments", "no", "—", "0.4 GB", "CC BY-NC 4.0", "Mentioned in the scout only; not in `duke.files.csv`. Reason not documented (unknown)", "docs/datasets/tcia-scout.md"],
    ["PhysioNet 2026 whole-breast masks (MAMA-MIA derivative)", "no", "unknown", "unknown", "unknown", "Found by the scout's web search; not evaluated in the docs (unknown)", "docs/datasets/tcia-scout.md"],
    ["Non-MRI collections", "notmri", "—", "—", "—", "ACRIN-FLT-Breast (PET/CT); CBIS-DDSM, CMMD, CDD-CESM, Breast-Cancer-Screening-DBT, VICTRE, TOMPEI-CMMD (mammography); Breast-Lesions-USG (US); CPTAC-BRCA, HER2-tumor-ROIs, Post-NAT-BRCA, SLN-Breast, HistologyHSI-BC-Recurrence, AURORA (pathology / omics); Mouse-Mammary (mouse)", "docs/datasets/tcia-scout.md"],
  ];
  const STATUS = {
    later: ["Candidate for later", "ds-st-later"], dup: ["Duplicate of a used source", "ds-st-dup"],
    excluded: ["Deliberately excluded", "ds-st-excl"], no: ["Not useful / not evaluated", "ds-st-no"], notmri: ["Not MRI", "ds-st-no"],
  };

  // ------------------------------------------------------------------ builders
  function buildUsed() {
    $("#sub-ds-used").innerHTML = `
      <div class="rs-intro">
        <p><strong>Four sources, two studies.</strong> The <strong>pooled study</strong> (pCR paper, Virtual biopsy) trains on several collections and tests on
        the one left out; the table below shows who does what. In the <strong>Oncotype study</strong> Duke trains and cross-validates every model, and
        I-SPY2, TCGA and MAMA-MIA are only checks: a finished Duke image model is applied unchanged, with Duke thresholds, and the results are surrogate checks
        (receptors, pCR, grade, research score), never an Oncotype validation (no external cohort has a clinical Oncotype score).
        Every image is downloaded and converted <strong>on Helios only</strong>; the local PC holds code, docs and the committed lists
        (${docLink("docs/datasets/external-contract.md")}).</p>
        <p class="rs-note">State 2026-12-23. Selections and sizes come from <code>configs/datasets/*.selection.csv</code>, re-derived from the real
        metadata listings. None of the external or pooled downloads has run on Helios yet (fake Slurm only, <code>docs/acceptance.md</code> §4h–4k, §4p).</p>
      </div>
      <h3 class="rs-h" id="ds-pooled">Pooled study: what each collection is used for</h3>
      <div class="table-wrap"><table class="cx-table pp-table">
        <thead><tr><th>Collection</th><th>Patients</th><th>Images from</th><th>Training</th><th>Held-out test</th><th>External test</th><th>Why</th></tr></thead>
        <tbody>${POOLED.map((r) => `<tr>${r.map((c, i) => `<td class="pp-wrap">${i === 0 ? `<strong>${esc(c)}</strong>` : inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="rs-note">A collection trains the model only while another one is held out; it is never in training and test at the same time.
        Every patient has one key and belongs to one collection. Collection and scanner are never predictors.
        <button type="button" class="linkbtn" data-ds-stage="pooled_data">See the pooled stages in the pipeline</button></p>
      <h3 class="rs-h">Sources in detail</h3>
      <div class="ds-grid">${USED.map((d) => `
        <section class="rs-slot ds-card" id="ds-${esc(d.id)}" aria-labelledby="ds-h-${esc(d.id)}">
          <div class="rs-slot-head"><h3 id="ds-h-${esc(d.id)}">${esc(d.name)}</h3><span class="badge id">${esc(d.tag)}</span></div>
          <p class="ds-roles">${d.roles.map((r) => `<span class="badge ds-role ds-role-${r}">${esc(ROLE_LABEL[r])}</span>`).join(" ")}</p>
          <p class="ds-why"><strong>Why:</strong> ${inline(d.why)}</p>
          <dl class="ds-facts">${d.facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${inline(v)}</dd>`).join("")}</dl>
          <p class="rs-note">Sources: ${d.docs.map(([f, l]) => docLink(f, l)).join(", ")}</p>
        </section>`).join("")}</div>
      <h3 class="rs-h">Harmonised codes (<code>cohort.csv</code>, external contract §3)</h3>
      <div class="table-wrap"><table class="cx-table pp-table">
        <thead><tr><th>Column</th><th>Duke</th><th>I-SPY2</th><th>TCGA</th><th>MAMA-MIA</th></tr></thead>
        <tbody>
          ${[
            ["oncotype_score (label only)", "yes (261)", "—", "—", "DUKE rows only"],
            ["er / pr", "workbook", "empty", "GDC IHC", "yes (not ISPY2)"],
            ["her2", "workbook", "yes", "FISH, else IHC", "yes"],
            ["hr_pos", "workbook", "yes", "yes", "yes"],
            ["subtype (from receptors)", "workbook", "HR × HER2", "receptors", "HR × HER2"],
            ["pcr", "workbook", "yes (ypT0/is)", "— (treatment-naive)", "yes (Duke strict ypT0)"],
            ["grade (1–3)", "workbook", "ACRIN-6698 only", "— (not in TCGA)", "Nottingham"],
            ["rs_research", "—", "—", "research GHI_RS (not Oncotype)", "—"],
            ["masks", "boxes; MRI-CORE masks", "FTV SEG", "none yet (.les files)", "expert masks"],
          ].map((r) => `<tr>${r.map((c, i) => `<td class="pp-wrap">${i === 0 ? `<code>${esc(c)}</code>` : esc(c)}</td>`).join("")}</tr>`).join("")}
        </tbody></table></div>
      <p class="rs-note">The Duke tabular branch reads the Duke workbooks directly (not a <code>cohort.csv</code>); the external check of the Oncotype models uses the image branch only, so these columns are surrogate targets, not predictors.
      <button type="button" class="linkbtn" data-ds-stage="ext_cohort">See the cohort.csv stage in the pipeline</button></p>`;
  }

  const nState = { status: "", q: "" };
  function buildNotUsed() {
    const root = $("#sub-ds-notused");
    const counts = {};
    NOT_USED.forEach((r) => { counts[r[1]] = (counts[r[1]] || 0) + 1; });
    root.innerHTML = `
      <div class="rs-intro">
        <p><strong>${NOT_USED.length} candidates or parts of datasets are not used.</strong> The TCIA scout (2026-12-22, survey only) checked
        every public breast collection: none is restricted, and no TCIA dataset other than Duke and BREAST-DIAGNOSIS (11 cases) carries
        Oncotype or MammaPrint. Scores 0–10 are the scout's hand-judged usefulness × feasibility. "unknown" = not stated in the docs.</p>
      </div>
      <div class="rs-filters">
        <label>Status<select id="ds-f-status"><option value="">All (${NOT_USED.length})</option>${Object.entries(STATUS).map(([k, v]) => `<option value="${k}">${esc(v[0])} (${counts[k] || 0})</option>`).join("")}</select></label>
        <label class="rs-grow">Search<input id="ds-f-q" type="search" placeholder="name, reason"></label>
        <span id="ds-n-count" class="rs-note" aria-live="polite"></span>
      </div>
      <div id="ds-n-table"></div>`;
    const update = () => {
      const q = nState.q.toLowerCase();
      const rows = NOT_USED.filter((r) => (!nState.status || r[1] === nState.status) && (!q || r.join(" ").toLowerCase().includes(q)));
      $("#ds-n-count").textContent = `${rows.length} of ${NOT_USED.length}`;
      $("#ds-n-table").innerHTML = `<div class="table-wrap"><table class="cx-table pp-table">
        <thead><tr><th>Dataset / part</th><th>Status</th><th>n</th><th>Size</th><th>Licence</th><th>Why not used</th><th>Source</th></tr></thead>
        <tbody>${rows.map((r) => `<tr><td class="pp-wrap"><strong>${esc(r[0])}</strong></td><td><span class="badge ds-st ${STATUS[r[1]][1]}">${esc(STATUS[r[1]][0])}</span></td>
          <td class="pp-wrap">${esc(r[2])}</td><td class="pp-wrap">${esc(r[3])}</td><td class="pp-wrap">${esc(r[4])}</td>
          <td class="pp-wrap">${inline(r[5])}</td><td>${docLink(r[6], r[6].replace(/^.*\//, ""))}</td></tr>`).join("")}</tbody></table></div>`;
    };
    $("#ds-f-status").addEventListener("change", (e) => { nState.status = e.target.value; update(); });
    $("#ds-f-q").addEventListener("input", (e) => { nState.q = e.target.value; update(); });
    update();
    root.insertAdjacentHTML("beforeend", `
      <h3 class="rs-h">Recommended order if more data are added (scout §5)</h3>
      <ol class="pp-list">
        <li>ACRIN-6698 T0: settled, its Cohort-1 patients are already part of the I-SPY2 dataset.</li>
        <li>Advanced-MRI-Breast-Lesions: MultiPhase DCE + SEG for the 200 clinical patients (≈ 61 GB).</li>
        <li>ACRIN 6667 pilot: 50 patients (≈ 10 GB) to settle whether the index breast is visible.</li>
        <li>BREAST-DIAGNOSIS: the ≈ 21 labelled cancers, qualitative review only.</li>
        <li>EA1141 MR: only if a domain-shift study is planned.</li>
      </ol>`);
  }

  // ------------------------------------------------------------------ sub tabs, wiring
  const SUBS = ["used", "notused"];
  const tabs = Array.from(document.querySelectorAll("#datasets-view .subtab"));
  function setSub(name) {
    const sub = SUBS.includes(name) ? name : "used";
    tabs.forEach((t) => {
      const on = t.getAttribute("data-sub") === sub;
      t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1;
    });
    SUBS.forEach((n) => { $(`#sub-ds-${n}`).hidden = n !== sub; });
  }
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => setSub(t.getAttribute("data-sub")));
    t.addEventListener("keydown", (ev) => {
      const d = ev.key === "ArrowRight" ? 1 : ev.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      ev.preventDefault();
      const n = tabs[(i + d + tabs.length) % tabs.length];
      setSub(n.getAttribute("data-sub")); n.focus();
    });
  });
  $("#datasets-view").addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-ds-stage]");
    if (b) W.showStage(b.getAttribute("data-ds-stage"));
  });

  let built = false;
  function ensureBuilt() {
    if (built) return;
    built = true;
    buildUsed(); buildNotUsed();
    const h = new URLSearchParams(location.hash.replace(/^#/, ""));
    setSub(h.get("sub"));
    const card = h.get("ds") && document.getElementById("ds-" + h.get("ds"));
    if (card) { setSub("used"); card.scrollIntoView({ block: "start" }); }
  }
  W.onShowDatasets = ensureBuilt;
  if (!document.getElementById("datasets-view").hidden) ensureBuilt();
})();
