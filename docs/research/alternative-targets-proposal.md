# Alternative prediction targets for `mribreast`: inventory, scorecard and proposed pipeline

Written 2026-12-22. This is a proposal, not an implementation. No code, config or other doc was changed.

Sources:
* The repo: `CLAUDE.md`, `docs/architecture.md`, `docs/data-and-tabular.md`, `docs/protocol.md`, `docs/imaging.md`,
  `docs/article/{related-work,analysis-plan,ecr2027-abstract}.md`, `src/mribreast/config/fields.tsv`,
  `src/mribreast/data/{duke,predictor_policy}.py`, `allowed_predictors_v1.json`, `contracts.py`, and the legacy
  `CLINICAL_FEATURE_POLICY.md` (`C:\code\mri_brest`).
* Three parallel literature reviews, cited as **[LR-R]** `docs/research/lit-receptor-subtype-grade.md`,
  **[LR-P]** `docs/research/lit-pcr-neoadjuvant.md` and **[LR-N]** `docs/research/lit-nodes-recurrence-survival.md`.
* My own searches (Europe PMC REST and the TCIA collection page, 2026-12-22). Every DOI below was resolved through
  Europe PMC. Counts marked *(unverified)* come from a single secondary source, or are my own sums or estimates.

---

## Recommendation (executive summary)

1. **Run a positive control before anything else.** On the 257-patient Oncotype cohort the MRI branch reaches
   AUC 0.49 and 18 variants span 0.51–0.62. This cannot tell us whether the target is unlearnable or the image
   pipeline is not learning anything on real data. So far the pipeline has been shown to learn only on synthetic
   data (`docs/acceptance.md`: synthetic image AUC 0.93/0.85). I believe a real-data positive control is
   **mandatory** before any further Oncotype modelling or manuscript claim about "MRI adds nothing". Candidates:
   **ER status** (Saha 2018 hold-out, 529 handcrafted features: 0.65 [LR-R]) and **Nottingham grade 3 vs 1–2**
   (0.72 radiomics on 901 Duke patients; deep-learning NHG1 vs NHG3 0.82 [LR-R]). Both have labels for about 900
   patients.
2. **Recommended new pipeline, "biology-first, gated transfer":**
   * **Stage A (primary new target):** histologic grade, high (NHG3) vs not high (NHG1–2). Run on the whole Duke
     cohort (about 880–900 patients, about 270–283 events), with ER and triple-negative status as positive-control
     co-targets and HER2 as a negative control. Inputs are the 4 DCE phases, a box-cropped 3D CNN, a linear probe
     on frozen MRI-CORE embeddings, the 529 Duke features and clinical data. Evaluation uses patient-grouped
     nested 5-fold CV repeated over 3 seeds, plus a leave-scanner-out sensitivity split.
   * **Stage B (pre-specified transfer, secondary):** Oncotype **RS > 25 (TAILORx) in ER+/HER2−** patients, with
     RS > 18 kept for continuity. The image encoder is pre-trained on Stage A labels from the **~660 patients
     without an RS only**, so there is no overlap with the Oncotype test patients.
   * **Gate:** Stage B DL results are interpreted only if Stage A passes. Pre-specified pass criteria: image-branch
     ER AUC with 95% CI lower bound > 0.55, and grade 3 vs 1–2 AUC ≥ 0.65.
3. **Alternative 1, axillary node status (N0 vs N+):** about 369/898 positive [LR-N]. It has more clinical value
   than grade, but only if the workbook N field is **pathological**, and the field of view must include the
   axilla.
   **Alternative 2, pCR to neoadjuvant chemotherapy, pooled with I-SPY1/2 through MAMA-MIA/BreastDCEDL** and
   evaluated leave-one-cohort-out. Clinical value is the highest, but honest cross-site imaging-only AUC is
   0.51–0.57 and the engineering cost is the largest [LR-P].
4. **Not recommended as primary targets:**
   * recurrence or survival (about 87–90 events in the whole cohort, probably < 25 in the Oncotype subset [LR-N])
   * continuous RS (n = 257)
   * HER2 (0.50 in Saha)
   * Ki-67 (about 450/922, and possibly not in the public workbook)
   * T stage, size and multifocality (measurements or MRI reads, so circular)
5. **Cheapest strong baseline everywhere:** an L2-logistic linear probe on the existing `mricore` embeddings
   (needs one new `feature_model` choice), next to the 529-feature tabular branch.

Expected honest performance under our protocol (from the literature, not yet measured):

| Target | Expected AUC |
|---|---|
| Grade 3 vs 1–2 | 0.68–0.75 |
| ER | 0.62–0.70 |
| TN vs rest | 0.65–0.72 |
| N0 vs N+ (box crop) | 0.65–0.75 |
| RS > 25 in ER+/HER2− | 0.60–0.75 |
| pCR, Duke only | 0.55–0.67, with subtype alone already at about 0.65 |

Estimated effort for Stage A + B: **about 7–10 developer days** plus about 2–3 GPU-days of compute on the existing
Slurm grid.

---

## 1. Inventory of candidate target columns in `Clinical_and_Other_Features.xlsx`

**What the code reads today** (`CLINICAL_EXCEL_COLUMNS`, `data/duke.py`): A, T, U, V, AB, AK, AW–BA. That is
11 of 98 columns (A..CT). The workbook uses sheet `Data` with 3 header rows (group / name / coding) and has 922
patients.

**Where the letters come from:**
* Confirmed in code or legacy docs: A, B, T–AB, AI, AK, AW–BA, BB, BI.
* The legacy `CLINICAL_FEATURE_POLICY.md` gives the ranges W (metastatic), X–AA (ER, PR, HER2, molecular subtype),
  AC–AE (T/N/M staging), AF–AI (tubule/nuclear/mitotic/Nottingham), AJ (histologic type), and "BB onward"
  (surgery, therapy, response, recurrence, follow-up).
* Codings marked "syn" are copied from `src/mribreast/synthetic/duke.py`, which mirrors real headers but is not a
  verified copy.
* The variable categories come from the TCIA collection page (doi:10.7937/TCIA.e3sv-re93; CC BY-NC 4.0).

| Column (letter) | Coding (as published / syn) | n available, class balance (source) | Known at MRI time? |
|---|---|---|---|
| ER (X) | 0 neg, 1 pos (syn) | 922: **686 pos / 236 neg** (Saha 2018 BJC, doi:10.1038/s41416-018-0185-8, Table 2) | yes (biopsy); target-safe |
| PR (Y) | 0 neg, 1 pos (syn) | 922: **598 pos / 324 neg** (Saha 2018) | yes |
| HER2 (Z) | 0 neg, 1 pos, 2 borderline (syn) | 922: **163 pos** (Saha 2018). 916: 163 pos / 753 neg, FISH > 2.2 (BreastDCEDL, doi:10.1038/s41597-026-06589-6) | yes |
| HR (ER or PR) | derived | 916: **696 pos / 220 neg**, Allred > 3 (BreastDCEDL) | yes |
| Molecular subtype (AA) | surrogate from ER/PR/HER2; exact codes *(unverified)* | 922: **LumA 595, LumB 104, HER2-enriched 59, TN 164** (Saha 2018). Note that "LumB" here means HR+/HER2+, not Ki-67-defined | yes |
| Oncotype score (AB) | numeric | **261 numeric**; ≤18 160, (18,31] 79, > 31 22 (repo-verified, `docs/data-and-tabular.md`). Saha 2018 JCRC (doi:10.1007/s00432-018-2595-7): < 18 145 / 18–30 93 / ≥ 31 23. **RS > 25: not published, to count** | assay on surgical/biopsy tissue; label only |
| T stage (AC) | T0–T4 *(unverified codes)* | T1 409, T2 395, T3 90, T4 22, n/a 6 (Saha 2018). Other subsets in [LR-N] | partly an MRI measurement → circular as a target |
| N stage (AD) | "Nx replaced by −1" *(unverified)* | **N0 529 / N+ 369 of 898** (Addasi 2026 via [LR-N]). My sum of Hadidchi 2026 Table 2 (n = 877): N0 515, N1 250, N2 56, N3 37, NX 19 *(unverified)*. **Clinical or pathological: unknown** | if pathological: post-surgery target (fine); if clinical: contains an MRI read |
| M stage (AE) / Metastatic at presentation (W) | 0/1 | about 18–29 M1 (Addasi 29 [LR-N]; Hadidchi sums 18) | too few events |
| Tubule / nuclear / mitotic (AF–AH) | 1–3 each | near-complete *(unverified)* | from pathology |
| Nottingham grade (AI) | 1 low, 2 intermediate, 3 high (syn) | NHG1 162, NHG3 269, NHG2 446–456, 21 missing (Hadidchi 2026, doi:10.1007/s00330-025-12208-6; internally inconsistent). Grade 1–2 618 / grade 3 283 of 901 (Wang S 2022 [LR-R]) | biopsy grade known; workbook grade probably surgical *(unverified)* |
| Histologic type (AJ) | codes *(unverified)* | ductal 84%, lobular 10%, other 4% (Saha 2018) → about 90 lobular | yes |
| Ki-67 | — | 450/922 in Saha 2018 (> 14% high). **Not listed in the TCIA variable description; may be absent from the public workbook** | yes |
| Surgery, days to surgery, surgery type (BB–) | 0/1, days, BCS vs mastectomy | n/a | decision, not biology; reject as target |
| Neoadjuvant/adjuvant radiation, chemotherapy, endocrine, anti-HER2, "received neoadjuvant therapy" | 0/1 *(unverified)* | NAT about 288–299. NAC 217/619 in one subset (You 2024 npj Precis Oncol, doi:10.1038/s41698-024-00666-y) | treatment decisions; forbidden as predictors |
| Clinical response (imaging-based) | categorical | n/a | post-treatment; never a predictor |
| Pathologic response to NAT / pCR | complete / not complete / DCIS only / LCIS only / unavailable / n.a. (TCIA page) | **288 NAT, 64 pCR** (Cain 2019, doi:10.1007/s10549-018-4990-9, ypT0 ypN0 incl. no in situ). 298/63 (BreastDCEDL). MAMA-MIA Duke 291: 64 / 216 / 11 n/a (doi:10.1038/s41597-025-04707-4). 299/61 (doi:10.1590/1806-9282.20260878) | post-NAT target |
| Near-pCR (stricter / looser / graded), post-NAT ypT/ypN/ypM | categorical | n/a | post-NAT |
| Recurrence event(s) (BI), days to local / distant recurrence | 0/1, days from diagnosis | **87/920** (Addasi 2026) or 90/922 (Mohebbi 2026) [LR-N]. 57/619, median FU 47.1 mo (You 2024). TCIA: DRFS analysis set 892 | outcome; confounded by treatment |
| Days to death, last local/distant recurrence-free assessment, last contact | days | **62 deaths/922**; median FU 1,415 days [LR-N] | outcome |
| Mammography / US descriptors | various | about 1–13% coverage among RS patients (legacy policy) | unusable |
| MRI technical (B–S): days to MRI, manufacturer, field strength, … | — | complete *(unverified)*. MAMA-MIA Duke: 1.5 T 136 / 3 T 155 | useful for **leave-scanner-out** validation, not as a predictor |

How to read this table:
* The 257-patient Oncotype cohort is almost certainly nearly all ER+/HER2− (assay eligibility), but this is **not
  verified**. ER, TN and HER2 targets are therefore impossible *inside* that cohort and need the full ~900 patients.
* MAMA-MIA expert masks cover the **291 NAT patients**, who barely overlap the Oncotype patients (upfront surgery).
  The legacy `mama-mia-map` intersection count should confirm this.

### Snippet to run on the cluster (prints every column and the candidate targets)

The snippet is read-only and writes nothing. It uses the project convention: sheet `Data`, 3 header rows, the same
missing-value tokens as `read_clinical_workbook`. It finds columns **by header text**, not by assumed letters, and
prints each match with its letter. I tested it only against the repo's synthetic workbook
(`python -m mribreast make-synthetic`), **never against real data**. Pass a training directory's `cohort.csv` as
the second argument to repeat the tables for that subset (for example the 257 patients).

```python
"""Print value counts for candidate target columns of the Duke clinical workbook (read-only).

Usage (on the cluster, inside the project environment):
    python inspect_duke_targets.py /path/to/Clinical_and_Other_Features.xlsx [cohort.csv]

`cohort.csv` is optional: a training directory's cohort.csv (column patient_id). When given,
every table is repeated for that subset (e.g. the 257 Oncotype patients).
Reading convention = mribreast.data.duke.read_clinical_workbook: sheet "Data", 3 header rows
(feature group, feature name, coding), data from row 4, the same missing tokens.
Columns are located by header text, not by letter, and every match is printed with its letter.
"""
import re
import sys

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter

MISSING = {"", "NA", "N/A", "NC", "NP", "X", "NAN", "NONE"}
TOP = 25

# label -> regex on the feature-name header row (case-insensitive); all matches are printed
CANDIDATES = {
    "ER": r"^ER\b",
    "PR": r"^PR\b",
    "HER2": r"^HER2\b",
    "Molecular subtype": r"subtype",
    "Oncotype": r"oncotype",
    "Ki-67": r"ki.?67",
    "Staging T": r"staging.*tumor|\[T\]",
    "Staging N": r"staging.*node|\[N\]",
    "Staging M": r"staging.*metast|\[M\]",
    "Metastatic at presentation": r"metastatic at presentation",
    "Grade components": r"tumor grade",
    "Nottingham grade": r"nottingham",
    "Histologic type": r"histologic",
    "Surgery": r"surgery",
    "Radiation": r"radiation",
    "Chemotherapy": r"chemotherapy",
    "Endocrine": r"endocrine",
    "Anti-HER2": r"anti.?her2",
    "Neoadjuvant received": r"neoadjuvant",
    "Clinical response": r"clinical response",
    "Pathologic response / pCR": r"pathologic response|complete response|\bpcr\b",
    "Post-NAT pathologic stage": r"pathologic stage|yp",
    "Recurrence": r"recurrence",
    "Days to death / follow-up": r"death|last contact|follow|recurrence.free",
    "Days to MRI": r"days to mri",
    "Scanner": r"manufacturer|field strength",
}


def clean(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        if value.upper() in MISSING:
            return np.nan
    return value


def text(value):
    return "" if value is None or (not isinstance(value, str) and pd.isna(value)) else " ".join(str(value).split())


def describe(series, title):
    s = series.dropna()
    print(f"    [{title}] non-missing {len(s)}/{len(series)}")
    numeric = pd.to_numeric(s, errors="coerce")
    if len(s) and numeric.notna().all() and numeric.nunique() > 15:
        q = numeric.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).round(1).tolist()
        print(f"      continuous: min/5/25/50/75/95/max = {q}; negative values: {(numeric < 0).sum()}")
    else:
        counts = s.astype(str).value_counts().head(TOP)
        print("      " + ", ".join(f"{k}: {v}" for k, v in counts.items()))


def main(path, cohort_path=None):
    raw = pd.read_excel(path, sheet_name="Data", header=None, dtype=object)
    head = raw.iloc[:3]
    group = head.iloc[0].map(text).replace("", np.nan).ffill().fillna("")
    names = head.iloc[1].map(text)
    coding = head.iloc[2].map(text)
    data = raw.iloc[3:].apply(lambda column: column.map(clean))
    data = data[data[0].notna()].reset_index(drop=True)
    data[0] = data[0].astype(str).str.strip()
    print(f"patients: {len(data)}  columns: {raw.shape[1]} (A..{get_column_letter(raw.shape[1])})")

    subsets = {"all": data}
    if cohort_path:
        ids = set(pd.read_csv(cohort_path, dtype={"patient_id": str})["patient_id"])
        subsets["cohort"] = data[data[0].isin(ids)].reset_index(drop=True)
        print(f"cohort subset: {len(subsets['cohort'])} of {len(ids)} cohort patients found")

    print("\n=== Full column inventory (letter | group | name | coding | non-missing) ===")
    for j in range(raw.shape[1]):
        print(f"{get_column_letter(j + 1):>3} | {group[j][:30]:30} | {names[j][:70]:70} | "
              f"{coding[j][:80]} | {data[j].notna().sum()}")

    print("\n=== Candidate target columns ===")
    found = {}
    for label, pattern in CANDIDATES.items():
        hits = [j for j in range(raw.shape[1]) if re.search(pattern, names[j], flags=re.IGNORECASE)]
        found[label] = hits
        print(f"\n## {label}: {len(hits)} column(s)")
        for j in hits:
            print(f"  {get_column_letter(j + 1)} | {group[j]} | {names[j]} | coding: {coding[j]}")
            for title, frame in subsets.items():
                describe(frame[j], title)

    def first(label):
        return found[label][0] if found.get(label) else None

    print("\n=== Derived tables (check codings above before trusting them) ===")
    er, pr, her2, rs = first("ER"), first("PR"), first("HER2"), first("Oncotype")
    for title, frame in subsets.items():
        print(f"\n-- subset: {title} (n={len(frame)})")
        if None not in (er, pr, her2):
            combo = frame[[er, pr, her2]].astype(str).agg("/".join, axis=1)
            print("  ER/PR/HER2 combinations:", combo.value_counts().to_dict())
        if rs is not None:
            score = pd.to_numeric(frame[rs], errors="coerce")
            scored = frame[score.notna()]
            s = score.dropna()
            print(f"  RS numeric: {len(s)}; <=18: {(s <= 18).sum()}, 19-25: {((s > 18) & (s <= 25)).sum()}, "
                  f">25 (TAILORx >=26): {(s > 25).sum()}, 26-30: {((s > 25) & (s <= 30)).sum()}, "
                  f">=31: {(s >= 31).sum()}")
            if er is not None and her2 is not None:
                erpos = pd.to_numeric(scored[er], errors="coerce") == 1
                her2neg = pd.to_numeric(scored[her2], errors="coerce") == 0
                sub = pd.to_numeric(scored.loc[erpos & her2neg, rs], errors="coerce")
                print(f"  RS within ER+/HER2- (ER==1, HER2==0): n={len(sub)}; <=25: {(sub <= 25).sum()}, "
                      f">25: {(sub > 25).sum()}; <=18: {(sub <= 18).sum()}, >18: {(sub > 18).sum()}")
                print(f"  RS patients not ER+/HER2-: {(~(erpos & her2neg)).sum()}")
        nat_cols = found.get("Neoadjuvant received", [])
        pcr_cols = found.get("Pathologic response / pCR", [])
        for n_col in nat_cols:
            for p_col in pcr_cols:
                if n_col != p_col:
                    print(f"  crosstab {names[n_col][:40]} x {names[p_col][:40]}:")
                    print(pd.crosstab(frame[n_col].astype(str), frame[p_col].astype(str)).to_string())
        rec = found.get("Recurrence", [])
        if rec:
            event = rec[0]
            print(f"  recurrence event column {get_column_letter(event + 1)}: "
                  f"{frame[event].astype(str).value_counts().to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
```

```bash
python inspect_duke_targets.py "$DUKE/Clinical_and_Other_Features.xlsx" \
    "$CHECKPOINT_ROOT/<B1 train_id>/cohort.csv" > duke_target_inventory.txt
```

---

## 2. Evaluation of each candidate

### 2.1 Criteria

| Criterion | What scores high (5) |
|---|---|
| Clinical value | changes a decision that is not already made from routine data |
| n / events (Duke) | ≥ 250 events and near-complete labels |
| Plausibility of an imaging signal | a known DCE phenotype (enhancement kinetics, margin, rim, heterogeneity) |
| Literature evidence | honest hold-out, external or patient-grouped AUC ≥ 0.70 on DCE |
| Leakage safety | label defined independently of the MRI read; no post-MRI predictor needed |
| Engineering cost (5 = cheap) | a new `label_scheme` row plus a loader change, with no new contracts |

### 2.2 Scorecard (ranked)

The total is an unweighted sum out of 30, and the "Role" column carries the actual recommendation.

| Rank | Target | Clin. | n/events | Plaus. | Lit. | Leak-safe | Cost | Sum | Expected honest AUC | Role |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Grade 3 vs 1–2** (NHG1 vs 3 as secondary) | 3 | 5 (~280/900) | 4 | 4 | 4 | 5 | **25** | 0.68–0.75 (1 vs 3: ~0.80) | **Primary of the recommended pipeline**; pretraining source; strongest pathological correlate of RS |
| 2 | **TN vs rest** | 3 | 4 (164) | 4 | 3 | 5 | 5 | **24** | 0.65–0.72 | positive control / co-target |
| 3 | **ER (or HR) status** | 2 | 5 (236 neg) | 3 | 3 | 5 | 5 | **23** | 0.62–0.70 | **positive control** (direct comparison with Saha 0.649) |
| 3 | LumA vs rest | 2 | 5 | 3 | 3 | 5 | 5 | 23 | 0.65–0.70 | alternative to ER; Duke "LumA" = HR+/HER2− |
| 5 | **Node status N0 vs N+** | 4 | 5 (369/898) | 3 | 4 | 2 | 4 | **22** | 0.65–0.75 box crop; higher with axilla in view | **Alternative 1** (conditional on pathological N) |
| 6 | **RS > 25 in ER+/HER2−** (TAILORx) | 5 | 2 (~45–55, estimate) | 3 | 3 | 4 | 4 | **21** | 0.60–0.75 | **Stage B** of the recommended pipeline |
| 7 | pCR, Duke only | 5 | 2 (64/288) | 3 | 2 | 4 | 4 | 20 | 0.55–0.67 (subtype alone ~0.65) | not alone |
| 7 | pCR, pooled MAMA-MIA / BreastDCEDL | 5 | 5 (440/1491) | 3 | 2 | 4 | 1 | 20 | within-site 0.65–0.75; cross-site 0.51–0.57 | **Alternative 2** |
| 9 | RS > 18 (status quo) | 4 | 3 (98/257) | 2 | 1 | 4 | 5 | 19 | 0.50–0.69 (Saha low vs rest 0.51) | keep only for continuity |
| 9 | HER2 status | 3 | 4 (163) | 1 | 1 | 5 | 5 | 19 | ~0.50 | **negative control** |
| 11 | Ki-67 high | 3 | 2 (450, maybe absent) | 3 | 2 | 4 | 4 | 18 | ~0.62 | skip unless present |
| 12 | Continuous RS (regression) | 4 | 3 (261) | 2 | 2 | 4 | 2 | 17 | R² ~0.2–0.3 (Sutton 2015, Li 2016) | skip; needs new loss/contract |
| 13 | Recurrence / DRFS (time-to-event) | 5 | 1 (87–90; < 25 in RS cohort) | 2 | 2 | 2 | 1 | 13 | C 0.61–0.70 | exploratory association only |
| 14 | Overall survival | 5 | 1 (62) | 1 | 1 | 2 | 1 | 11 | — | no |
| — | T stage / size, multifocality, MRI findings | — | — | — | — | circular | — | — | trivial or circular | **sanity checks only** |
| — | Surgery type, adjuvant therapies, metastatic at presentation | — | — | — | — | decision proxies / ~25 events | — | — | — | reject |

### 2.3 Notes per target

**Histologic grade (rank 1).**
* *Evidence:* Wang S 2022 (doi:10.2147/bctt.s380651), Duke n = 901, grade 1–2 vs 3: hold-out 0.72. Hadidchi 2026
  Eur Radiol (doi:10.1007/s00330-025-12208-6), CNN on tumour crops of pre + 3 post-contrast phases, NHG1 vs NHG3:
  test 0.82, external 0.84 (37 cases). Hadidchi also used the CNN to split NHG2, and the result was prognostic for
  RFS (adjusted HR 2.39; C 0.68 → 0.73) [LR-R], [LR-N].
* *Biology:* grade reflects proliferation and necrosis, which drive rim enhancement, washout and heterogeneity.
  Proliferation genes are also a major component of the 21-gene RS, so grade is the natural bridge to Oncotype.
* *Clinical value:* moderate. Grade is already known from core biopsy, so the value is in NHG2 re-stratification
  and in being a scientifically clean target.
* *Leakage:* the target is pathology, and the predictors (clinical-safe set, MRI) stay as they are. The grade
  components AF–AH must be forbidden as predictors (the token policy already does this).
* *Cost:* lowest of all candidates. The label is categorical, `num_classes = 2`, and no new contract is needed.

**ER/HR, TN, LumA (ranks 2–3): positive controls.**
* *Evidence:* Saha 2018, 922 patients, one 461/461 hold-out with the same 529 features we already load: ER 0.649
  (0.591–0.705), TNBC 0.654, LumA 0.697, PR 0.622, HER2 0.500. The DL meta-analysis for TNBC pools 0.85
  (doi:10.1016/j.ejro.2026.100808), but this is optimistic: mostly single-centre with random splits [LR-R].
* *Clinical value:* low, because biopsy gives these labels routinely.
* *Value here:* high, because they are learnable and large-n, and Saha gives a like-for-like reference. If our
  tabular branch on `kinetic,morphology,heterogeneity` does not reproduce about 0.65 for ER, there is a join or
  label bug. If the image branch cannot reach that level, the image pipeline is the problem, not Oncotype.
* *HER2:* use it as a negative control. An image AUC well above 0.6 for HER2 should raise a leakage question.

**Node status (rank 5).**
* *Evidence:* 369/898 node-positive. Duke used as an external test: 0.789 with tumour + node ROIs (Dai 2025,
  doi:10.1186/s12880-025-01988-4). Tumour-only models reach about 0.69–0.81 [LR-N].
* *Leakage and definition risks:*
  * The staging field may be clinical N, which partly comes from the same MRI read as the predictor
    `suspicious_lymph_nodes` (AY). If so, the target is circular.
  * NAT patients may carry clinical N while others carry pathological N.
  * When node status is the target, AY and M stage must leave the tabular branch.
* *Imaging:* box-cropped models (`box_mode=roi_crop`) do not see the axilla. A full-volume or laterally extended
  crop is needed to get the high AUCs.
* *Cost:* low (label scheme plus a predictor-policy exception).

**RS > 25 in ER+/HER2− (rank 6).**
* *Clinical value:* highest of all candidates. It is the TAILORx decision threshold (Sparano 2018 NEJM,
  doi:10.1056/NEJMoa1804710), and it is the version of our question that clinicians actually use.
* *Evidence:* Saha 2018 JCRC got high (≥ 31) vs rest 0.77 but low vs rest 0.51. Chen 2026 (Insights Imaging,
  doi:10.1186/s13244-026-02342-0) used **Duke as external validation at ≥ 26: 0.82** with habitat ITH radiomics,
  but radiomics alone gave 0.65. Its Youden threshold transferred badly (`related-work.md`).
* *Sample size:* the weakness. My estimate is about 45–55 events, which must be counted. Treat it as secondary
  and give it the best possible prior (a pre-trained encoder, frozen embeddings).
* *Cost:* low. One label scheme plus an eligibility filter on ER/HER2. ER and HER2 are used for **eligibility**,
  never as predictors.

**pCR (rank 7).**
* *Clinical value:* high (NAT tailoring).
* *Evidence:* weak for baseline imaging alone [LR-P]:
  * Cain 2019, Duke: 0.59–0.66 overall, 0.707 in TN/HER2+.
  * BreastDCEDL ViT on the Duke test subset: 0.54 (41 patients, 8 pCR).
  * MAMA-MIA challenge, cross-site: about 0.51–0.57.
  * Subtype alone gives about 0.65–0.67.
* *Definitions differ:* Duke (Cain: no invasive or in-situ disease) vs I-SPY (ypT0/is ypN0).
* *Pooling:* adds about 5× the events and an external design, but needs a new multi-collection `CohortSource`.
  It also has to handle sagittal I-SPY1 and masks instead of boxes.
* *Predictor policy:* subtype and receptors must be **allowed** as predictors here. Today's policy forbids them,
  so pCR needs its own policy section.

**Recurrence / survival (ranks 13–14).**
* *Events:* about 87–90 recurrences and 62 deaths in the whole cohort. Homogeneous subsets have 27–41
  recurrences, and the Oncotype subset probably has fewer than 25 [LR-N].
* *Confounding:* treatment (chemotherapy given *because of* the RS).
* *Contracts:* the current `FittedPredictor` contract returns class probabilities only. Survival would need a
  risk-score contract, censoring-aware metrics (C-index, time-dependent AUC) and a Cox or DeepSurv loss in the
  image branch.
* *Recommendation:* at most an **exploratory association**. Use the Stage A grade score as an added covariate in a
  clinical Cox model on the full cohort, reported as ΔC with a bootstrap CI. This can be done entirely in
  `reporting/` without touching training contracts.

**Continuous RS.** R² of about 0.23–0.32 in the literature (`related-work.md`), with n = 257. It needs a
regression loss, outputs other than `prob_*`, and new metrics, so the cost is high for little gain. A cheaper
version is an **ordinal 3-class** model (scheme `oncotype_3class_18_31` already exists), scored by its expected
class.

---

## 3. Reframing, not just retargeting

| Idea | Assessment |
|---|---|
| **Positive-control experiment** | **Essential.** An image AUC of 0.49 on 98 events cannot separate "no signal" from "pipeline cannot learn on real Duke data" (preprocessing, crop, capacity, recipe). ER, grade and TN on about 900 patients are cheap, well-referenced controls. Also add a **label-permutation null run** (expect AUC ≈ 0.5, which catches leakage) and a **size sanity check** (T1 vs T2+ with `box_channel` or full image, *not* `roi_crop`, because resizing a crop erases absolute size). |
| **Supervised pretraining on the large labelled pool** | Recommended (Stage B). Pre-train the image encoder on grade (± ER/TN) using only the **~660 patients without an RS**, then initialise the Oncotype image branch from it. This avoids any overlap with Oncotype evaluation patients. Pre-training on all 922 would put outer-fold Oncotype patients' images (with their ER/grade labels) into training: not label leakage, but transductive optimism. |
| **Multi-task learning** (grade + ER + TN + RS heads) | Scientifically attractive, but it breaks the single-label `LabelDefinition` and `prob_0..C-1` contracts. Defer. Sequential pretraining gets most of the benefit with no contract change. |
| **Frozen foundation-model embeddings + linear probe** | Recommended as **baseline B0 in every experiment**. `mricore` embeddings already exist as a feature group, but `feature_model` offers only `xgboost` and `mlp`. Add `logistic` (L2, inner-CV C) for a true linear probe. Caveats: MRI-CORE may have seen Duke during self-supervised pretraining (`docs/acceptance.md`). That is label-free, but limits any "external" wording. Embeddings must be recomputed for the ~900-patient cohort. |
| **Restrict Oncotype to ER+/HER2−, TAILORx 25** | Recommended (Stage B). Clinically correct population and threshold, and Duke has been used externally at ≥ 26 with AUC 0.82 (Chen 2026). Fewer events, so it is secondary. Add it to `analysis-plan.md` as a dated amendment **before** running, as that file requires. |
| **Continuous RS** | Not now (see 2.3). |
| **pCR with MAMA-MIA / I-SPY pooling** | Alternative 2. Leave-one-collection-out gives true external validation. Expect modest AUCs (cross-site 0.51–0.57); it is a methodologically honest benchmark paper rather than a clinical tool. |
| **Survival modelling** | Exploratory association only, on the full cohort, in `reporting/` (see 2.3). |
| **External validation sources** | ER/HR/HER2/pCR: BreastDCEDL / MAMA-MIA I-SPY cohorts (harmonised HR, HER2, pCR). RS: TCGA-BRCA with RNA-seq-derived research RS (Wen 2026 preprint used 123 cases, doi:10.21203/rs.3.rs-11748607/v1). Feasibility not checked. Within Duke: **leave-scanner-out** (manufacturer / field strength columns) as a pseudo-external split. |

---

## 4. Proposed pipelines

### 4.1 Recommended: "biology-first, gated transfer"

**Targets**

| Stage | Role | Target | Scheme name (proposed) |
|---|---|---|---|
| A | primary | NHG3 vs NHG1–2 | `grade3_vs_12` |
| A | secondary | NHG1 vs NHG3 (NHG2 excluded) | `grade3_vs_1` |
| A | positive control | ER pos vs neg | `er_binary` |
| A | positive control | TN vs rest | `tn_binary` |
| A | negative control | HER2 | `her2_binary` |
| B | secondary | RS > 25 vs ≤ 25 in ER+/HER2− | `oncotype_binary_25`, with `cohort_filter=er_pos_her2_neg` |
| B | continuity | RS > 18 vs ≤ 18 in ER+/HER2− | existing scheme, with the same filter |

**Cohort and inclusion**
* Stage A: `profile=general` (legacy parity is irrelevant for new targets), all patients with a non-missing target,
  ≥ 4 DCE phases and an eligible annotation box. Expected about 880–915 patients. Exclude M1 at presentation from
  the grade analysis only if a sensitivity analysis is wanted.
* Pretraining source for Stage B: `cohort_filter=no_oncotype_score` (about 660 patients).
* Stage B: patients with a numeric RS who are ER+ and HER2− (expected ≤ 257).

**Inputs**
* 4 DCE phases (pre + 3 post), as in B1/MRI-CORE runs.
* Image: `box_mode=roi_crop` with margin 0.1–0.25 (lesion-centred, which the literature favours for grade and
  receptors), plus `post_minus_pre` subtraction as one variant.
* Tabular groups: `clinical` (8 safe predictors), `kinetic,morphology,heterogeneity` (529 Duke features),
  `mricore`.

**Models** (each run as its own branch configuration, so every comparison is paired on the same folds)
* **B0:** MRI-CORE linear probe (`feature_groups=mricore`, `feature_model=logistic`).
* **T1:** clinical only (XGBoost).
* **T2:** clinical + 529 features (LASSO → XGBoost), the Saha-comparable reference.
* **I1:** 3D ResNet18 / DenseNet121 on the box crop, trained from scratch.
* **I2 (Stage B only):** the same network initialised from the Stage A grade encoder trained on non-RS patients.
* **Fusion:** `fusion_alpha=0.5` fixed a priori, with the α sweep in the supplement only (as in the current plan).

**Validation**
* Outer `StratifiedGroupKFold` by patient (5 folds) and inner calibration/selection split, as now.
* Stage A: `selection_split=separate`. With about 900 patients the selection and threshold sets are big enough.
* Repeat over 3 seeds (`seed` as a grid axis). Report pooled OOF AUC per seed and the mean.
* Sensitivity analysis: leave-scanner-out (manufacturer or 1.5 T vs 3 T). This needs a new split mode, so it is
  optional and second priority.
* External: BreastDCEDL I-SPY HR/HER2 for ER/TN (optional, after Stage A). None available for grade or RS unless
  TCGA-BRCA proves feasible.

**Primary metrics**
* Stage A: pooled OOF ROC-AUC with a patient-bootstrap 95% CI (the existing `paper` statistics).
* Stage B: AUC, plus the existing rule-out table (sensitivity 95% target, NPV, share spared), calibration and DCA.
* Pre-specified primary comparison:
  * Stage A: fused (I1 + T1) vs T1.
  * Stage B: fused (I2 + T1) vs T1, and I2 vs I1 (does biology pretraining help?).
* DeLong tests, with BH correction within the secondary family.

**Gate (pre-specified, written into `analysis-plan.md` before any run)**
* Stage A passes if:
  1. the image branch (I1) ER AUC has a 95% CI lower bound > 0.55, **and**
  2. I1 or B0 reaches grade 3 vs 1–2 AUC ≥ 0.65, **and**
  3. T2 reproduces ER ≥ 0.60 (sanity check of the feature join).
* If (3) fails, check the joins and labels. If (1)–(2) fail but (3) passes, debug the image pipeline:
  * normalisation, phase order (`phase_order=explicit`)
  * the crop
  * the training recipe (epochs, LR, augmentation)
  * capacity vs n
  Stage B DL conclusions are not drawn until Stage A passes.

**Sample size and power (Hanley–McNeil approximations)**

| Target | Events / non-events | Assumed AUC | 95% CI half-width | Minimum AUC detectable vs 0.5 (α 0.05, power 0.8) |
|---|---|---|---|---|
| ER (all) | 236 / 686 | 0.70 | ±0.036 | ≈ 0.56 |
| Grade 3 vs 1–2 | ~270 / ~600 | 0.70 | ±0.039 | ≈ 0.56 |
| Grade 1 vs 3 | 162 / 269 | 0.80 | ±0.041 | — |
| TN vs rest | 164 / 758 | 0.70 | ±0.048 | ≈ 0.57 |
| N+ vs N0 | ~343–369 / ~515–529 | 0.65 | ±0.038 | ≈ 0.56 |
| RS > 18 (current) | 98 / 159 | 0.60 | ±0.072 | ≈ 0.60 |
| RS > 25 in ER+/HER2− | ~50 / ~200 (estimate) | 0.65 | ±0.089 | ≈ 0.63 |
| pCR, Duke | 64 / 224 | 0.70 | ±0.078 | ≈ 0.62 |
| pCR, pooled MAMA-MIA | 440 / 1051 | 0.70 | ±0.031 | ≈ 0.55 |
| Recurrence (binary proxy) | 57–90 / ~560–830 | 0.65 | ±0.08 | — |

What this means:
* Stage A has about 3× the events of the current Oncotype task (about 270 vs 98). For the tabular branch the EPV
  is about 34 with 8 clinical predictors, and LASSO handles the 529 features.
* A paired ΔAUC of about 0.05 between fused and clinical is detectable at Stage A scale and not at Stage B scale,
  where ΔAUC < 0.08–0.10 is realistically undetectable. That is why Stage B is labelled secondary or exploratory.

**Expected performance (literature-based priors, not results)**
* grade 3 vs 1–2: 0.68–0.75
* ER: 0.62–0.70
* TN: 0.65–0.72
* HER2: ~0.5
* RS > 25 in ER+/HER2−: 0.60–0.75, with pretraining expected to help mostly at the lower end

### 4.2 Alternative 1: axillary node status

* **Target:** N0 vs N+, *only if* the workbook N field is pathological (or pathological N can be derived). If it is
  clinical, stop: the target contains the MRI read.
* **Cohort:** about 900 patients. Analyse NAT and upfront-surgery patients separately (staging timing differs).
* **Inputs:** box crop (tumour-only) **and** a full-volume or ipsilateral-axilla field of view (`box_mode=none`,
  full image; or a laterally extended crop).
* **Predictor policy:** remove `suspicious_lymph_nodes` (AY) and M stage from the tabular branch [LR-N].
* **Expected AUC:** 0.65–0.75 tumour-only, possibly higher with the axilla in view.
* **Clinical framing:** axillary surgery de-escalation.
* **Cost:** about 1–2 days on top of the Stage A label work.

### 4.3 Alternative 2: pCR with external validation via MAMA-MIA / BreastDCEDL

* **Target:** pCR after NAC, using the harmonised MAMA-MIA definition.
* **Cohort:** MAMA-MIA, 1,506 patients: ISPY1 171, ISPY2 980, Duke 291, NACT 64; 440 pCR.
* **Validation:** leave-one-collection-out, with Duke as one held-out site.
* **Inputs:** expert masks (`mask_mode=roi_crop`) instead of Duke boxes.
* **Baseline:** subtype + age is mandatory.
* **Expected AUC:** within-site about 0.65–0.75, cross-site 0.51–0.57 [LR-P].
* **Cost:** about 2–4 weeks:
  * a new `CohortSource` for MAMA-MIA images and its clinical table
  * the legacy `mama-mia-map` extended to an image/mask importer
  * sagittal-orientation handling
  * a `split_mode=leave_one_site_out`
  * a pCR-specific predictor policy that allows receptors and subtype
* **When to choose it:** only if the group wants a new clinical endpoint with genuine external validation and
  accepts likely modest numbers.

---

## 5. Implementation plan mapped to this repo (no code written)

Architecture constraints: `config/`, `contracts.py`, `artifacts/`, `reporting/metrics.py` and `cli.py` are
coordinator-owned. Every change there requires updates to `docs/architecture.md` and the matching area doc.
Existing `train_id`s must stay stable.

| # | Change | Files | Notes | Effort |
|---|---|---|---|---|
| 1 | Generalise labels: `LabelDefinition` gains `source_column`, `kind` (`threshold` / `categorical`) and a `mapping`; a scheme registry replaces the `if` chain | `contracts.py`, `docs/architecture.md`, `docs/data-and-tabular.md` §3.4 | `to_json()` must stay byte-identical for `oncotype_binary_18` / `oncotype_3class_18_31`, because manifests compare the label definition | 1 d |
| 2 | New `label_scheme` choices: `er_binary`, `tn_binary`, `her2_binary`, `grade3_vs_12`, `grade3_vs_1`, `oncotype_binary_25` (later `node_binary`, `pcr_binary`) | `config/fields.tsv`; `schema.py` (`num_classes()` from the registry, not the hard-coded 3-class check; `validate_combinations`: non-Oncotype schemes require `profile=general`) | `label_scheme` is already identity=1; new values only create new ids | 0.5 d |
| 3 | New field `cohort_filter` (`none\|er_pos_her2_neg\|no_oncotype_score\|nat_received`) | `fields.tsv`, `schema.py` (identity only when ≠ `none`, like `BOX_IDENTITY_FIELDS`; rule: `no_oncotype_score` is invalid with `oncotype_*` schemes) | keeps old `train_id`s stable | 0.5 d |
| 4 | Loader: read ER/PR/HER2/subtype/grade (+ staging, NAT, pCR later) **by verified letter after the cluster inventory**; generic `_labelled_patients(clinical, label_def, cohort_filter)`; audit gains `target_value` (keep `oncotype_score` for parity) | `data/duke.py`, `synthetic/duke.py` (fill AA, AC–AJ, BF… with realistic codes), `tests/unit/` | `duke_legacy_3d` path must stay identical (parity tests) | 1.5 d |
| 5 | Target-aware predictor policy `allowed_predictors_v2.json`: per-target forbidden sets (receptor/grade targets: all pathology stays forbidden; node: also AY + staging; pCR: allow a `pathology_pre` group); `check_label_leakage(score=…)` → `target_value=…` | `data/predictor_policy.py`, `data/allowed_predictors_v2.json`, `docs/data-and-tabular.md` | v1 stays the default for Oncotype schemes, so existing ids do not change | 1 d |
| 6 | Linear probe `feature_model=logistic` (L2, inner-CV C, balanced weights) | `fields.tsv`, `tabular/` factory, tests | baseline B0 | 0.5 d |
| 7 | Encoder initialisation `image_init_checkpoint` (path, identity via content fingerprint, only when set) and `image_init_strict_head=false` (drop classifier head); records sha in `image_branch.json` | `fields.tsv`, `schema.py`, `models/image_branch.py`, `cli.py` | Stage B; the checkpoint is a fold-independent Stage A model trained on `no_oncotype_score` | 1.5 d |
| 8 | Reporting: class names and titles from `LabelDefinition` (no "RS" hard-coding); `legacy/exporter.py` uses `schema.num_classes` | `reporting/paper.py`, `reporting/summarize.py`, `legacy/exporter.py` | | 0.5 d |
| 9 | Data preparation on the cluster: confirm NIfTI for all 922 (the legacy downloader's `__main__` calls `download_all`, but this is unverified); rebuild the cache for about 900 studies (about 13 GB, extrapolated from 3.6 GB for 257); rerun `mricore-embed` on the ~900-study cohort | `run_mricore_embed.slurm`, campaign `base.conf` | | 0.5 d + GPU |
| 10 | Campaign configs: `E01_positive_controls.conf` (er/tn/her2 × B0/T2/I1), `E02_grade.conf` (grade3_vs_12, grade3_vs_1 × B0/T1/T2/I1 × 3 seeds), `E03_pretrain_grade_no_rs.conf`, `F01_rs25_erpos.conf` (B0/T1/I1/I2), optional `E04_permutation_null.conf` | `configs/campaign/`, `configs/campaign/README.md` | `test_controller_cli_parity.py` covers the argv automatically | 0.5 d |
| 11 | Docs: `analysis-plan.md` amendment (dated, **before** results); `docs/acceptance.md` (what was run); `docs/legacy-parity.md` rows marked "new, no legacy counterpart"; `docs/protocol.md` if `cohort_filter` touches splits | docs | required by CLAUDE.md conventions | 0.5 d |
| — | *Alt 1 (nodes):* scheme + policy exception + wide-FOV config | as above | | +1–2 d |
| — | *Alt 2 (pCR pooled):* MAMA-MIA `CohortSource`, image/mask import, leave-one-site-out split mode | `data/`, `prepare/mama_mia.py`, `protocol/splits.py`, `contracts.py` | | +2–4 wk |
| — | *Survival (not recommended):* risk-score `FittedPredictor`, censoring metrics, Cox loss | `contracts.py`, `protocol/`, `reporting/metrics.py`, `models/` | | +3–6 wk |

**Compute.** B1 needed about 2 min per epoch per fold on 257 patients (GH200). About 900 patients needs about
7 min per epoch, so 30 epochs ≈ 3.5 h per fold. The 5 folds run as an array, so one 3D configuration takes about
3.5 h wall time or 17 GPU-h. About 10 image configurations across Stages A and B (with 3 seeds for the key ones)
come to about 2–3 GPU-days. B0/T1/T2 cost minutes.

**Order of work**
1. Cluster inventory (§1 snippet).
2. Analysis-plan amendment.
3. Items 1–6 and 10 (E01/E02).
4. Run Stage A, then check the gate.
5. Items 7–8, E03 + F01.
6. Write-up.

---

## 6. Open questions to verify on the cluster

Run the §1 snippet first. It answers most of these.

1. **Exact headers, letters and codings** for X–AJ (receptors, subtype, staging, grade components, histology) and
   BB–CT (surgery, therapy, response, recurrence, follow-up). Is there a **Ki-67** column in the public workbook?
2. **RS distribution in the clinically correct population:**
   * How many of the 261 (and of the 257 in `cohort.csv`) are ER+/HER2−?
   * How many have RS > 25 (TAILORx) overall and within ER+/HER2−?
   * Are any RS patients HER2+ or ER−?
3. **Grade:** NHG1/2/3/missing counts. Is it the surgical or the biopsy grade? Are the tubule, nuclear and mitotic
   components complete?
4. **Staging N:** clinical or pathological? How is it coded for NAT patients (separate ypN columns)? What is the
   cross-tab with `suspicious_lymph_nodes` (AY)? A strong agreement suggests clinical N.
5. **NAT and pCR:**
   * Which column says "received neoadjuvant therapy", and how does it split by chemotherapy vs endocrine?
   * How are DCIS-only and LCIS-only coded in the pathologic-response column?
   * How many Oncotype patients had NAT (expected ≈ 0)?
6. **Recurrence and follow-up:**
   * Local vs distant events.
   * Time origin of the days-to-event columns (diagnosis vs MRI).
   * Deaths without recurrence.
   * Events within the RS cohort.
7. **Images:**
   * Do NIfTI series exist for all ~922 patients, or only the RS subset?
   * How many pass `profile=general` (≥ 4 phases, eligible box)?
   * Is the MRI-CORE embedding coverage only the 257 so far?
8. **Days to MRI (column B):** its sign and distribution. Is the MRI after the diagnostic biopsy (so receptors
   and grade are known at MRI time)?
9. **Scanner columns** (manufacturer, field strength) for a leave-scanner-out split. How many patients per level?
10. **MAMA-MIA ∩ RS cohort:** the size of the intersection (legacy `mama-mia-map` `legacy_intersection`). Can
    expert masks help Stage B at all?
11. **External RS data:** is TCGA-BRCA MRI (TCIA) with an RNA-seq-derived 21-gene score obtainable for an RS
    external set? Licence and number of cases need checking.
12. **Leakage audit:** confirm that the 529 Duke imaging features contain no columns derived from pathology
    (expected none). Confirm that `cohort.csv` for the new schemes carries no target-derived columns.

---

## References verified through Europe PMC (this note)

* Saha A, et al. Br J Cancer 2018;119:508. doi:10.1038/s41416-018-0185-8 (PMC6134102): 922 patients, receptor and
  subtype counts and hold-out AUCs.
* Saha A, et al. J Cancer Res Clin Oncol 2018;144:799. doi:10.1007/s00432-018-2595-7: Oncotype on Duke.
* Cain EH, et al. Breast Cancer Res Treat 2019. doi:10.1007/s10549-018-4990-9: pCR, 288 NAT, 64 pCR.
* Garrucho L, et al. Sci Data 2025. doi:10.1038/s41597-025-04707-4 (PMC11923173): MAMA-MIA, Duke 291 (pCR 64/216/11).
* MAMA-MIA Challenge, IEEE TMI 2026. doi:10.1109/tmi.2026.3733343.
* Fridman N, et al. (BreastDCEDL), Sci Data 2026. doi:10.1038/s41597-026-06589-6 (PMC12917191): Duke 916, HR+ 696,
  HER2+ 163, pCR 63/298.
* Fridman N, et al. Acad Radiol 2026. doi:10.1016/j.acra.2026.09.024: ViT pCR, Duke test AUC 0.54.
* Hadidchi R, et al. Eur Radiol 2026. doi:10.1007/s00330-025-12208-6 (PMC13086883): grade CNN on Duke.
* You C, et al. (FUSCC/Duke/I-SPY1 radio-multiomic) npj Precis Oncol 2024. doi:10.1038/s41698-024-00666-y
  (PMC11380684): Duke 619, 57 recurrences, 31 deaths, C 0.61.
* Dai Y, et al. BMC Med Imaging 2025. doi:10.1186/s12880-025-01988-4: ALN, Duke external 0.789.
* Chen Y, et al. Insights Imaging 2026. doi:10.1186/s13244-026-02342-0: RS ≥ 26, Duke external 0.82.
* Sparano JA, et al. (TAILORx) N Engl J Med 2018. doi:10.1056/NEJMoa1804710.
* TNBC DL meta-analysis, Eur J Radiol Open 2026. doi:10.1016/j.ejro.2026.100808.
* Duke-Breast-Cancer-MRI data citation: doi:10.7937/TCIA.e3sv-re93.

Further references (Wang S 2022, Addasi 2026, Mohebbi 2026, Mazurowski 2019, Long 2026, Kessler 2026, …) are in
[LR-R], [LR-P] and [LR-N] with their own verification status.
