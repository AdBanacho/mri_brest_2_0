# Multi-target design: everything the Duke cohort can predict

Status: **stage 1 implemented 2026-12-22 (local PC, synthetic data only; nothing run on Helios or on the real
workbook).** See "Implementation status" below; the rest of the document is the design as written. This document turns
`alternative-targets-proposal.md` (ranking and argument) and the three literature reviews
(`lit-receptor-subtype-grade.md` [LR-R], `lit-pcr-neoadjuvant.md` [LR-P], `lit-nodes-recurrence-survival.md`
[LR-N]) into a buildable design that covers **every usable target** in the Duke workbook.

Counts are from the literature until the cluster inventory (proposal §1 script) is run. They are marked *(lit)*.
Every count, column letter and coding in this file must be replaced by the inventory output before
implementation starts (design gate **G0**, §8).

The workflow viewer shows the same content in its **Propositions** tab (`workflow-viewer/proposals.js`).

### Implementation status (2026-12-22)

Implemented (map items of §4 in brackets); verified with unit, e2e and Bash-controller tests on synthetic data only
(`docs/acceptance.md` §4n):

* **Target registry** [1] as a separate train field `target` (not by growing `label_scheme`, which stays the Oncotype
  selector): `src/mribreast/data/targets.tsv` + `mribreast.data.targets`. Active: oncotype, er_pos, pr_pos, hr_pos,
  her2_pos, triple_negative, luminal_a, subtype4, grade3, grade3_vs_1, node_pos, t_stage_2plus, multifocal,
  age_ge50, postmeno, scanner_ge, rs25_erpos, rs_age, pcr_duke. Planned (rejected with their reason): grade_ord,
  mitotic_high, nuclear_high, lobular, ki67_high, node_burden, rs_cont, drfs, rfs, os, pcr_pooled.
  `LabelDefinition` JSON for Oncotype byte-identical.
* **Config, identity, combination rules** [2]: `target` and `split_scheme` enter the train identity only when not
  default; all 214 shipped Oncotype tasks keep their ids (pinned).
* **Loader** [3] by header text with coding parse, per-target eligibility and audit (`target_value`).
* **Synthetic workbook** [4] with planted target signals from a separate generator (existing outputs unchanged).
* **Policy v2** [5] with profiles, `post_biopsy` and the `pathology` group; v1 unchanged for Oncotype.
* **Master split** [7] `split_scheme=master` (opt-in).
* **Reporting by target** [11]: per-target summaries, Table S6, external validation per target (§3.6).
* **Campaign** [12] `configs/targets/` (W1) and the `pipeline.sh` stage `targets`.

Not implemented: [6] logistic linear probe, [8] fold-wise pre-training, [9] auxiliary OOF features, [10]
leave-scanner-out, [13] ordinal/regression heads, [14] survival, [15] MAMA-MIA cohort source; W0.2 (full-cohort
images; the image run T03 is gated on it) and the G0 inventory (header patterns are unverified on the real workbook).

---

## 1. Goals and principles

1. **Use the whole cohort, not 257 patients.** Today only patients with an Oncotype score enter training. Most
   targets below exist for about 900 of the 922 patients, so the images, the cache and the MRI-CORE embeddings
   must be prepared for all of them once, and every target reuses them.
2. **One target registry, many targets.** A target is data (source columns, coding, eligibility, kind, predictor
   policy), not code paths. Adding a target means adding a registry row and tests, not editing the loader.
3. **Controls before claims.** Every campaign carries a positive control (ER), a negative control (HER2), a label
   permutation null, and a non-pathology sanity target (age). The current Oncotype result (image AUC 0.49) cannot
   be interpreted until the positive control passes.
4. **Leakage is target-specific.** What is a legal predictor depends on what is predicted (receptors are illegal
   when predicting subtype, legal when predicting pCR). The predictor policy becomes target-aware.
5. **One master split for all targets.** Patients keep the same outer fold for every target. This makes
   cross-target stacking and transfer leakage-free by construction, and lets results be compared target by target
   on the same patients.
6. **Old results stay reproducible.** Existing `train_id`s, manifests and parity tests do not change. New
   behaviour enters identity only when it differs from the default (the `BOX_IDENTITY_FIELDS` pattern).
7. **Pre-register before running.** Each wave gets a dated amendment in `docs/article/analysis-plan.md` that names
   its primary target, primary comparison and gate before any result is seen.

---

## 2. Target catalogue

Kinds: **B** binary, **M** multiclass, **O** ordinal, **R** regression, **S** survival (time-to-event).
Roles: **primary**, **secondary**, **control+** (positive control), **control−** (negative control),
**sanity**, **exploratory**, **transfer** (used to pre-train or stack for another target).

### 2.1 Receptors and subtype (family `receptor`, ~922 patients)

| ID | Kind | Definition | n / events *(lit)* | Role | Expected AUC | Notes |
|---|---|---|---|---|---|---|
| `er_pos` | B | ER positive vs negative | 922 / 236 neg | control+, transfer | 0.62–0.70 | Saha 2018: 0.649 with the 529 features we already load |
| `pr_pos` | B | PR positive vs negative | 922 / 324 neg | secondary | 0.60–0.66 | Saha 0.622 |
| `hr_pos` | B | ER or PR positive | 916 / 220 neg | secondary | 0.62–0.70 | BreastDCEDL harmonised definition; allows an external I-SPY check |
| `her2_pos` | B | HER2 positive vs negative; borderline (code 2) excluded | 916 / 163 pos | **control−** | ~0.50 | Image AUC > 0.60 triggers a leakage review |
| `tn` | B | ER−, PR−, HER2− vs rest | 922 / 164 | primary (family) | 0.65–0.72 | Strong DCE phenotype (rim, T2-bright, round) |
| `luminal_a` | B | Duke "LumA" (HR+/HER2−) vs rest | 922 / 595 | secondary | 0.65–0.70 | Duke subtype is receptor-defined, not Ki-67-defined |
| `subtype4` | M | LumA / LumB / HER2-enriched / TN | 922 | exploratory | macro AUC ~0.62 | HER2-enriched (59) is the weak class |

### 2.2 Grade and histology (family `pathology`, ~900 patients)

| ID | Kind | Definition | n / events *(lit)* | Role | Expected AUC | Notes |
|---|---|---|---|---|---|---|
| `grade3` | B | Nottingham 3 vs 1–2 | ~900 / ~280 | **primary** (whole design) | 0.68–0.75 | Wang 2022 Duke 0.72; proliferation link to RS |
| `grade3_vs_1` | B | NHG 3 vs NHG 1, NHG 2 excluded | ~430 / ~270 | secondary | ~0.80 | Hadidchi 2026: 0.82 test, 0.84 external |
| `grade_ord` | O | NHG 1 < 2 < 3 | ~900 | exploratory | — | Metric: Somers' D, quadratic κ |
| `mitotic_high` | B | mitotic score 3 vs 1–2 | ~900 *(to verify)* | exploratory | — | Grade component closest to proliferation |
| `nuclear_high` | B | nuclear pleomorphism 3 vs 1–2 | ~900 *(to verify)* | exploratory | — | |
| `lobular` | B | invasive lobular vs other | ~920 / ~90 | exploratory | 0.65–0.75 | Known non-mass phenotype; few events |
| `ki67_high` | B | Ki-67 > 14 % | ≤ 450, **may be absent** | conditional | ~0.62 | Only if the inventory finds the column |

### 2.3 Oncotype reframings (family `oncotype`, ≤ 261 patients)

| ID | Kind | Definition | n / events *(lit)* | Role | Expected AUC | Notes |
|---|---|---|---|---|---|---|
| `rs18` | B | existing `oncotype_binary_18` | 257 / 98 | continuity | 0.50–0.62 (measured) | Unchanged scheme, unchanged ids |
| `rs3` | M | existing `oncotype_3class_18_31` | 257 | continuity | — | |
| `rs25_erpos` | B | RS > 25 vs ≤ 25 in ER+/HER2− | ~250 / ~45–55 *(estimate)* | **secondary** | 0.60–0.75 | TAILORx threshold; Chen 2026 used Duke externally at ≥ 26 |
| `rs_age` | B | TAILORx age-aware: > 25 if age > 50, > 15 if age ≤ 50 | ~250 | exploratory | — | Matches the clinical decision for younger women (Romeo 2023 used a similar rule) |
| `rs_cont` | R | continuous RS | 261 | exploratory | R² 0.2–0.3 | Needs a regression task kind |

### 2.4 Staging and nodes (family `staging`)

| ID | Kind | Definition | n / events *(lit)* | Role | Expected AUC | Notes |
|---|---|---|---|---|---|---|
| `node_pos` | B | N0 vs N+ (pathological only) | 898 / 369 | secondary | 0.65–0.75 box crop | **Blocked** if the N field is clinical (contains the MRI read) |
| `node_burden` | O | N0 < N1 < N2–3 | ~880 | exploratory | — | |
| `t_stage_2plus` | B | T2+ vs T1 | 916 / ~500 | **sanity** | high, by construction | Needs a size-preserving input (`box_channel` or full image), never `roi_crop` (resizing removes size) |
| `multifocal` | B | multicentric/multifocal | ~920 | sanity | — | Today a predictor (AW); it leaves the tabular branch when it is the target |

### 2.5 Neoadjuvant response (family `nat`)

| ID | Kind | Definition | n / events *(lit)* | Role | Expected AUC | Notes |
|---|---|---|---|---|---|---|
| `pcr_duke` | B | pCR (no invasive, no in-situ) after NAC | ~288 / 64 | secondary | 0.55–0.67 | Mandatory baseline: subtype + age (~0.65 alone) |
| `pcr_pooled` | B | harmonised MAMA-MIA pCR | 1,506 / 440 | exploratory (wave 4) | cross-site 0.51–0.57 | Leave-one-collection-out, Duke held out |

### 2.6 Outcomes (family `outcome`)

| ID | Kind | Definition | n / events *(lit)* | Role | Expected | Notes |
|---|---|---|---|---|---|---|
| `drfs` | S | distant recurrence-free survival from diagnosis | ~900 / ~60–90 | exploratory | C 0.60–0.70 | Confounded by treatment; adjusted model only |
| `rfs` | S | any recurrence | 920 / 87 | exploratory | C 0.60–0.70 | |
| `os` | S | overall survival | 922 / 62 | exploratory | — | Report only, never optimised |

### 2.7 Controls without pathology (family `control`)

| ID | Kind | Definition | Role | Expected | Why |
|---|---|---|---|---|---|
| `perm_<target>` | B | the target's labels permuted within each fold's training patients | control (null) | AUC ≈ 0.50 ± CI | Anything above chance means leakage |
| `age_ge50` | B | age at diagnosis ≥ 50 | **sanity**, control+ | 0.70–0.85 | Breast parenchyma and BPE change with age; tests the image pipeline without any pathology label. Age leaves the tabular branch |
| `postmeno` | B | post-menopausal | sanity | similar | Same idea, workbook column U |
| `scanner_ge` | B | manufacturer (or 3 T vs 1.5 T) | **confound probe** | ~1.0 | Not a scientific target: measures how much site signal the images carry. Every target result is re-checked within scanner strata |

### 2.8 Rejected

Surgery type, adjuvant therapies, "received NAT", clinical (imaging) response and post-NAT ypTNM: these are
decisions or post-treatment facts, never targets or predictors. M1 at presentation: ~20–30 events, report only.
Mammography/US descriptors: 1–13 % coverage.

---

## 3. Pipeline design

The design keeps the current stages (prepare → train → validate → summarize, Slurm grid, atomic artifacts) and
adds one stage in front (cohort-wide preparation) and one layer across targets (representations and transfer).

```
 W0 cohort-wide preparation          (once, all ~922 patients)
    inventory → images/cache for all → MRI-CORE embeddings for all → master split
          │
 Target registry + target-aware predictor policy  (per run: target_id)
          │
 Representation layer   ┌ frozen MRI-CORE embeddings (shared)
                        ├ supervised encoder pre-trained per outer fold (grade/ER/TN heads)
                        └ out-of-fold auxiliary predictions (for stacking)
          │
 Branches   tabular (clinical, 529 features, embeddings, linear probe) │ image (3D CNN, box crop or wide FOV)
          │
 Task heads   binary / multiclass (today) │ ordinal │ regression │ survival
          │
 Validate per task kind → Summarize target × model matrix → gate → next wave
```

### 3.1 Stage W0: cohort-wide preparation

| Step | What | Where |
|---|---|---|
| W0.1 Inventory | Run the proposal §1 script on the cluster. Commit only **aggregate counts** (no patient rows) as `docs/research/duke-target-inventory.md`. Fix every column letter and coding in the registry from it. | cluster, docs |
| W0.2 Images for all | Confirm NIfTI for all 922 studies; extend the cache to the whole cohort (~13 GB est.) with `profile=general` | `prepare`, `imaging/cache` |
| W0.3 Embeddings for all | Re-run `run_mricore_embed.slurm` on the full cohort; the provenance JSON records coverage | `data/mricore`, slurm |
| W0.4 Master split | One patient → outer fold table for all 922 patients, stratified on a composite key (ER × grade3 × has_RS), saved with a hash | `protocol/splits.py` |
| W0.5 Scanner table | Manufacturer and field strength per study, for confound probes and leave-scanner-out | `data/duke.py` |
| W0.6 Box convention audit | Run `docs/research/audit_box_slice_order.py` on the DICOM downloads; fix the slice mapping (1-based file numbers, flip of series whose file 1 is the highest slice) if any series is affected; re-run box-based runs | `imaging/annotations.py`, `docs/imaging.md` §4 |

**Master split.** Today each run builds its split from its own cohort, so a patient can be in fold 2 for ER and
fold 4 for Oncotype. The design adds `split_source = per_run | master` (default `per_run`, so old ids stay
stable). With `master`, the outer fold of each patient comes from the W0.4 table, and each target only drops the
patients it cannot label. The inner calibration/selection split stays per run, stratified on that run's labels.
The split hash of the master table enters identity. Folds keep the target's class balance only approximately, so
`check_plan_classes` stays mandatory and a run fails if any outer fold lacks a class.

### 3.2 Target registry (replaces the `label_definition` if-chain)

```python
@dataclass(frozen=True)
class TargetSpec:
    target_id: str                 # "grade3", "er_pos", "rs25_erpos", "drfs", …
    family: str                    # receptor | pathology | oncotype | staging | nat | outcome | control
    kind: str                      # binary | multiclass | ordinal | regression | survival
    source_columns: tuple[str, ...]  # canonical names from the inventory, e.g. ("nottingham_grade",)
    encode: str                    # name of a pure function in data/targets.py: raw columns -> label or NaN
    eligibility: str               # name of a filter: "all" | "er_pos_her2_neg" | "nat_received" | …
    class_names: tuple[str, ...]   # () for regression/survival
    positive_class: int = 1
    policy_profile: str = "default"  # key into allowed_predictors_v2.json
    forbidden_extra: tuple[str, ...] = ()  # predictors removed when this is the target (e.g. "suspicious_lymph_nodes")
```

* `label_scheme` stays as the config key. Its choices grow to the target IDs. The two existing schemes become
  registry rows whose `to_json()` output is **byte-identical** to today's `LabelDefinition.to_json()`, so existing
  manifests still match (test TC-U02).
* `LabelDefinition` stays in `contracts.py` as the binary/multiclass view of a `TargetSpec`. Ordinal, regression
  and survival get their own small dataclasses; `FoldData` carries `targets` (label or `(time, event)`).
* Encoders are pure functions over the cleaned workbook frame, so every one is unit-testable on a handful of
  rows, including missing tokens and borderline codes.
* The cohort audit gains `target_id`, `target_value` (kept out of predictors) and `eligibility_reason`. For the
  Oncotype rows the audit keeps `oncotype_score` exactly as today (parity).

### 3.3 Target-aware predictor policy (`allowed_predictors_v2.json`)

| Profile | Allowed groups | Forbidden on top of today's list | Used by |
|---|---|---|---|
| `default` (= v1) | clinical, kinetic, morphology, heterogeneity, density, mricore | — | `rs18`, `rs3`, all receptor/grade/histology targets |
| `node` | default | `suspicious_lymph_nodes`, staging T/N/M | `node_pos`, `node_burden` |
| `age_control` | default minus `age_at_diagnosis_years`, `menopause` | age, menopause | `age_ge50`, `postmeno` |
| `post_biopsy` | default + ER, PR, HER2, subtype, grade, histology | the target itself and anything derived from it | `rs25_erpos` comparator model, `pcr_*`, survival |
| `size_control` | default minus `multicentric_multifocal` | T stage | `t_stage_2plus`, `multifocal` |

* `prediction_time` gains `post_biopsy`. At that moment ER/PR/HER2/grade are clinically known, so a
  **clinico-pathological comparator** (receptors + grade + age, the logic of the Magee equations) becomes the
  honest baseline for Oncotype and pCR. Imaging only matters if it adds to that model. This comparator is new and
  is the most important single addition for the Oncotype question.
* The policy check runs on every target: the target's own columns and anything derived from them are always
  forbidden (`check_label_leakage(target_spec, predictors)`), whatever the profile allows.
* v1 stays the default file for the two existing schemes, so their ids do not change.

### 3.4 Representation layer

| Representation | How | Leakage rule | Cost |
|---|---|---|---|
| R1 Frozen MRI-CORE embeddings | existing `mricore` group, recomputed for all patients | label-free; may have seen Duke in self-supervised pre-training, so never call it "external" | GPU-hours, once |
| R2 Linear probe | new `feature_model=logistic` (L2, inner-CV C, balanced) on R1 | fold-local, as every tabular model | minutes per target |
| R3 Fold-wise supervised pre-training | for outer fold *k*, train a 3D encoder on grade3 (+ER, +TN heads) using **only the training patients of fold *k*** in the master split; the downstream run of fold *k* loads that encoder (`image_init=fold_pretrained`) | the outer-test patients of fold *k* are never seen by the encoder of fold *k*, for any label | 5 × one 3D run per source target |
| R4 Out-of-fold auxiliary predictions | for outer fold *k*, the predicted P(grade3), P(ER), P(TN) of the fold-*k* models become features `aux_*` for another target's fold *k* | same master split; inside fold *k*, training patients' `aux_*` come from inner cross-fitting, not from a model that saw them | reuses W1/W2 predictions |

R3 replaces the proposal's "pre-train on the ~660 patients without an RS". Fold-wise pre-training uses more
patients (all training patients of the fold, about 720) and is leak-free for every downstream target, not only
Oncotype. It needs the master split. The simpler "no-RS pool" encoder stays as a fallback (`image_init=checkpoint`).

### 3.5 Task heads and contracts

| Kind | Image head / loss | Tabular model | Prediction artifact | Metrics |
|---|---|---|---|---|
| binary, multiclass | today | today + `logistic` | `prob_0..C-1` (today) | AUC + bootstrap CI, balanced accuracy, calibration, DCA, rule-out table |
| ordinal | CORAL / cumulative-link head (C−1 logits) | ordinal logistic | `prob_0..C-1` (cumulative converted to class probabilities) | Somers' D, quadratic κ, per-threshold AUC |
| regression | MSE / Huber head | XGBoost regressor, ridge | `pred_value` | R², Spearman ρ, MAE, AUC at clinical thresholds |
| survival | Cox partial-likelihood head (DeepSurv style) | Cox-net, random survival forest | `risk_score` | Harrell's and Uno's C, time-dependent AUC at 3 and 5 y, IBS |

Contract change (coordinator-owned, `contracts.py`): `FittedPredictor` gets a sibling `FittedScorer` protocol with
`predict_score(frame) -> np.ndarray[len(frame)]` for regression and survival. `BranchTrainer.fit` is unchanged.
Fusion for survival and regression is a weighted average of **standardised** scores (z-scored on the calibration
split), never of probabilities. Schema rule: `kind ∈ {regression, survival}` requires `threshold_strategy` to be
unused and forbids `positive_class`.

Phasing: binary and multiclass need no contract change and come first. Ordinal, regression and survival come in
waves 3–4, only after waves 0–2 have passed their gates.

### 3.6 Validation designs

| Design | Applies to | Description |
|---|---|---|
| V1 Nested CV, master split | every target | outer `StratifiedGroupKFold` by patient from the master table; inner calibration/selection per run; `selection_split=separate` when n ≥ 500 |
| V2 Repeated seeds | primary and controls | 3 master-split seeds; report pooled OOF AUC per seed and the mean |
| V3 Leave-scanner-out | receptor, grade, controls | train on one manufacturer, test on the other (new `split_source=leave_scanner_out`) |
| V4 Leave-collection-out | `pcr_pooled`, `hr_pos`, `her2_pos` | Duke vs I-SPY1 vs I-SPY2 via MAMA-MIA / BreastDCEDL; Duke always held out once |
| V5 Within-stratum check | every positive result | AUC within 1.5 T and 3 T separately; a result that disappears within strata is a scanner artefact |
| V6 Permutation null | every campaign | `perm_<target>`: 5 permutations per primary target, the observed AUC is compared with the null distribution |

### 3.7 Cross-target transfer and stacking (the Oncotype question, re-asked)

1. **Clinico-pathological comparator** (`post_biopsy` policy): RS25 ~ age + ER + PR + HER2 + grade + histology.
   This is what a clinician already knows before ordering the assay.
2. **Biology-informed image model:** RS25 ~ comparator + image score, where the image branch starts from the
   fold-wise grade encoder (R3).
3. **Stacking:** RS25 ~ comparator + `aux_grade3`, `aux_er`, `aux_tn` (R4). Asks whether imaging adds anything
   to pathology through the biology it can see.
4. Primary comparison for the Oncotype wave: (2) vs (1), ΔAUC with paired bootstrap CI. Power is limited (about
   50 events); this wave is secondary by design.

### 3.8 Campaign waves and gates

| Wave | Content | Configs (proposed) | Gate to pass before the next wave |
|---|---|---|---|
| **W0** | inventory, full-cohort images, embeddings, master split, scanner table, box convention audit | — | **G0:** inventory committed; registry letters/codings verified; ≥ 850 patients with 4 phases and a box; box slice audit run and TC-X02/X04 passing (xfail markers removed) |
| **W1** | cheap baselines on **all** B/M targets: clinical, 529 features, linear probe R2, permutation null, age and scanner probes | `E01_controls.conf`, `E02_all_targets_tabular.conf` | **G1:** 529-feature model reproduces Saha (ER ≥ 0.60, TN ≥ 0.60); permutation runs within null; HER2 ≤ 0.60 |
| **W2** | 3D CNN on targets passing G1: ER, TN, grade3, grade3_vs_1, node_pos, age_ge50; 3 seeds for primaries; leave-scanner-out | `F01_image_controls.conf`, `F02_grade.conf`, `F03_nodes.conf` | **G2 (positive control):** image ER AUC lower CI > 0.55 **and** image or probe grade3 ≥ 0.65 |
| **W3** | transfer and stacking: fold-wise pre-training, Oncotype reframings, pCR within Duke with subtype baseline, ordinal grade | `H01_pretrain.conf`, `H02_rs25.conf`, `H03_pcr_duke.conf` | **G3:** pre-registered primary comparison reported whatever its sign |
| **W4** | new task kinds and pooling: survival (exploratory), regression RS, pCR pooled with MAMA-MIA | `S01_survival.conf`, `P01_pcr_pooled.conf` | — |

If **G2 fails** while G1 passes, the image pipeline is debugged before any new target is trained: phase order,
normalisation, crop margin, augmentation, learning rate, capacity, and an overfit-one-batch test (TC-E05).

### 3.9 Multiplicity and reporting

* Families: (a) primary targets with pre-registered comparisons; (b) secondary targets; (c) exploratory.
  Benjamini–Hochberg within (b) and (c). Controls are not tested for significance; they pass or fail their gates.
* Summary: a target × model matrix (AUC with CI, colour by family), a forest plot per family, the gate table and
  the scanner-stratified table. The viewer's Results tab gains a "by target" filter.
* `docs/acceptance.md` records which wave ran on real data and which only on synthetic data.

---

## 4. Implementation map (stage 1 done 2026-12-22: items 1-5, 7, 11, 12; see Implementation status)

Effort is for one developer who knows the repo. Items marked ★ touch coordinator-owned files and need
`docs/architecture.md` and the matching area doc updated in the same change.

| # | Change | Files | Effort |
|---|---|---|---|
| 1 ★ | `TargetSpec` registry; `LabelDefinition` becomes a view; byte-identical JSON for legacy schemes | `contracts.py`, new `data/targets.py`, `docs/architecture.md`, `docs/data-and-tabular.md` | 1.5 d |
| 2 ★ | `label_scheme` choices = target IDs; `num_classes()` from the registry; combination rules (kind × threshold, eligibility × scheme, size targets × `box_mode=roi_crop` rejected) | `config/fields.tsv`, `config/schema.py` | 1 d |
| 3 | Loader reads all target columns by inventory-verified header; eligibility filters; audit `target_value` | `data/duke.py` | 1.5 d |
| 4 | Synthetic workbook with every target column and **planted signals** (§5.2) | `synthetic/duke.py` | 1.5 d |
| 5 | Predictor policy v2, `prediction_time=post_biopsy`, `check_label_leakage(target_spec, …)` | `data/predictor_policy.py`, `data/allowed_predictors_v2.json` | 1 d |
| 6 | `feature_model=logistic` (linear probe) | `tabular/`, `fields.tsv` | 0.5 d |
| 7 ★ | Master split: `split_source`, master table builder, hash in identity only when ≠ `per_run` | `protocol/splits.py`, `fields.tsv`, `docs/protocol.md` | 1.5 d |
| 8 | Fold-wise pre-training and `image_init=none|checkpoint|fold_pretrained` | `models/image_branch.py`, `cli.py` ★, `fields.tsv` | 2 d |
| 9 | Auxiliary OOF features `aux_*` with inner cross-fitting | `protocol/`, `tabular/` | 2 d |
| 10 | Leave-scanner-out split; scanner-stratified metrics | `protocol/splits.py`, `reporting/` | 1 d |
| 11 | Reporting by target: class names from the spec, target × model matrix, gate table | `reporting/summarize.py`, `reporting/paper.py`, viewer | 1.5 d |
| 12 | Campaign configs per wave; README | `configs/campaign/` | 0.5 d |
| 13 ★ | Ordinal and regression heads, `FittedScorer` | `contracts.py`, `models/`, `reporting/metrics.py` | 3 d |
| 14 ★ | Survival: Cox head, Cox-net/RSF, C-index, td-AUC, censoring-aware splits | `contracts.py`, `models/`, `tabular/`, `reporting/metrics.py`, `protocol/` | 5–8 d |
| 15 | MAMA-MIA cohort source and leave-collection-out | `data/`, `prepare/mama_mia.py`, `protocol/splits.py` | 2–4 wk |

Waves W0–W2 need items 1–7, 10–12: about **12–14 developer days**. W3 adds 8–9 (≈ 4 d). W4 adds 13–15.

---

## 5. Test design

New tests follow the existing layout (`tests/unit`, `tests/review`, `tests/parity`, `tests/slurm`, `tests/e2e`)
and markers (`slow`, `parity`, `bash`). Test IDs below are referenced from the viewer.

### 5.1 Unit tests

| ID | File | Given / when / then |
|---|---|---|
| TC-U01 | `test_targets_registry.py` | every registry row has a known kind, family, encoder and eligibility filter; IDs are unique and equal the `label_scheme` choices in `fields.tsv` |
| TC-U02 | `test_targets_registry.py` | `rs18` and `rs3` produce `to_json()` byte-identical to the pre-change `LabelDefinition` (golden strings checked in) |
| TC-U03 | `test_targets_encode.py` | each encoder on a hand-made 10-row frame: codes map to classes; missing tokens (`NA`, `NC`, `X`, …) give NaN; HER2 borderline (2) is excluded; NHG 2 is excluded by `grade3_vs_1`; a negative N code ("Nx → −1") is NaN |
| TC-U04 | `test_targets_encode.py` | `rs25_erpos` keeps only ER+/HER2− rows; `rs_age` applies 15/25 by age; RS exactly 25 → class 0, 26 → 1 |
| TC-U05 | `test_targets_encode.py` | survival encoders return `(time, event)`; event without time raises; time ≤ 0 raises; censored rows keep last-contact time |
| TC-U06 | `test_predictor_policy_v2.py` | for every target, the target's source columns and derived columns are rejected as predictors by every profile |
| TC-U07 | `test_predictor_policy_v2.py` | `node` forbids `suspicious_lymph_nodes`; `age_control` forbids age and menopause; `post_biopsy` allows ER/PR/HER2/grade only when the target is not one of them |
| TC-U08 | `test_config_schema.py` (extend) | invalid combinations are rejected: survival + `threshold_strategy`; `t_stage_2plus` + `box_mode=roi_crop`; `rs*` + eligibility `no_oncotype_score`; `split_source=leave_scanner_out` + `num_folds≠2` |
| TC-U09 | `test_identity_stability.py` | golden `train_id`s of every shipped `configs/*.conf` and campaign config are unchanged after the change (hashes checked in before the refactor) |
| TC-U10 | `test_master_split.py` | master table: each patient in exactly one outer fold; same table for all targets; restricting to a target keeps the patient's fold; hash changes when the seed changes; every fold has both classes for each binary target in the synthetic cohort |
| TC-U11 | `test_tabular_branch.py` (extend) | `feature_model=logistic` gives probabilities summing to 1, is fold-local (C chosen on inner folds only) and reproducible with a seed |
| TC-U12 | `test_metrics_tasks.py` | ordinal (Somers' D, κ), regression (R², ρ) and survival (Harrell/Uno C, td-AUC) against hand-computed toy values and against `lifelines` / `scikit-survival` where installed (skip otherwise) |
| TC-U13 | `test_fusion_scores.py` | score fusion z-scores on the calibration split only; probabilities and scores are never mixed |
| TC-U14 | `test_reporting_targets.py` | report titles, class names and table headers come from the `TargetSpec`; no "RS" string appears for non-Oncotype targets |

### 5.1b Image input: box crop only, and the box axis convention

Decision for the image branch of every new target except the size sanity targets: **the network sees only
the annotation box plus a margin** (`box_mode=roi_crop`, `box_margin` ≥ 0.1, `box_missing_policy=error`).
Written and run on 2026-12-22.

| ID | File | Given / when / then | Status |
|---|---|---|---|
| TC-I01 | `tests/unit/test_box_crop_only.py` | Everything outside box ± margin is NaN; for margins 0–1, down/up/odd resizes and boxes at the volume edge, the network input has no NaN | passes (30 cases) |
| TC-I02 | same | crop region = box expanded by `ceil(margin · extent)` per side, clipped to the volume; the box is always fully inside | passes |
| TC-I03 | same | box interior 0, margin ring 1: every ring voxel reaches the input and nothing else; margin 0 gives the interior only | passes |
| TC-I04 | same | a study without an eligible box raises under `box_missing_policy=error` (no silent full-image fallback) | passes |
| TC-I05 | same | `fields.tsv` defaults: `box_missing_policy=error`, `box_margin` > 0 | passes |
| TC-X01 | `tests/unit/test_box_axis_convention.py` | Synthetic DICOM → converter → NIfTI → box → crop: Start/End Row → DICOM pixel rows, Column → columns (non-square matrix) | passes |
| TC-X01b | same | the same lesion with rows and columns swapped in the workbook is not recovered (the test can see a swap) | passes |
| TC-X02 | same | TCIA slice numbers are 1-based file numbers | **strict xfail**: one-slice shift today |
| TC-X03 | same | with the default margin 0.1 the one-slice shift loses no lesion voxel | passes |
| TC-X04 | same | series whose file 1 is the highest slice are flipped (Start = M − B + 1) | **strict xfail**: lesion missed today |
| TC-X05 | same | the converter sidecar lists file names in position order (what the fix needs) | passes |
| TC-A06 | cluster | `docs/research/audit_box_slice_order.py` on the real downloads: count of descending series and of box ranges that miss the TCIA range | to run (part of G0) |

### 5.2 Synthetic data with planted signals

`make-synthetic --targets all` writes every target column with a **known** relation to the images and features,
so end-to-end tests can assert that the pipeline finds what is there and nothing that is not:

| Synthetic target | Planted signal | Expected on synthetic data |
|---|---|---|
| `er_pos` | enhancement washout slope in the lesion and one kinetic feature | image and tabular AUC ≥ 0.80 |
| `grade3` | lesion texture variance (heterogeneity feature + image noise inside the box) | AUC ≥ 0.80 |
| `tn` | rim enhancement pattern | AUC ≥ 0.75 |
| `her2_pos` | none (independent draw) | AUC in null band (0.35–0.65) |
| `age_ge50` | background parenchyma intensity outside the box | full-image AUC ≥ 0.80; `roi_crop` AUC lower |
| `t_stage_2plus` | lesion size | `box_channel` AUC ≥ 0.90; `roi_crop` near chance (documents why size targets need size-preserving input) |
| `rs25_erpos` | depends on grade3 latent + noise | comparator with grade > clinical only |
| `drfs` | hazard depends on grade3 latent | C-index ≥ 0.65 |

### 5.3 Leakage and review tests (`tests/review/`)

| ID | Given / when / then |
|---|---|
| TC-R01 | For every target and every fold, no patient is in both training (any role) and `outer_eval`, and the patient's outer fold equals the master table |
| TC-R02 | Fold-wise pre-training: the encoder used for fold *k* lists its training patients in its manifest; the set is disjoint from fold *k*'s `outer_eval` patients for **every** downstream target |
| TC-R03 | Auxiliary features: for fold *k*, `aux_*` values of training patients come from inner cross-fitting; a deliberately leaking implementation (aux from the full-fold model) is detected by the test |
| TC-R04 | `cohort.csv`, `predictions_*.csv` and feature matrices of a run never contain the target's source columns or `target_value` as a predictor |
| TC-R05 | Permutation null: on synthetic data with a strong planted signal, `perm_er_pos` gives AUC within the null band over 5 permutations |
| TC-R06 | Threshold and checkpoint selection use only selection/threshold roles (extends the existing `test_review_splits_leakage.py` to all task kinds) |
| TC-R07 | Leave-scanner-out: train and test manufacturers are disjoint; the scanner column is never a predictor |

### 5.4 Parity tests (`tests/parity/`, marker `parity`)

| ID | Given / when / then |
|---|---|
| TC-P01 | All existing parity tests pass unchanged with the registry in place (legacy cohort, labels, split, weights, summary) |
| TC-P02 | `duke_legacy_3d` + `rs18` produces the same `cohort.csv`, split hash and `train_id` as before the change |

### 5.5 Controller tests (`tests/slurm/`, marker `bash`)

| ID | Given / when / then |
|---|---|
| TC-B01 | `test_grid.sh`: a grid over `label_scheme` × `seed` expands to the expected task count and order; each task gets one target |
| TC-B02 | `test_argv.sh`: every new campaign config's argv is accepted by the Python CLI (already covered by `test_controller_cli_parity.py` once configs exist) |
| TC-B03 | `test_submit.sh`: wave dependency — W2 configs can be submitted with `--dependency` on W1 summarize, and `--dry-run --show-config` prints the target per task |
| TC-B04 | `run_experiment.sh` stays ≤ 5 lines; no cluster paths in the package (existing checks keep passing) |

### 5.6 End-to-end tests (`tests/e2e/`, marker `slow`)

| ID | Given / when / then |
|---|---|
| TC-E01 | Synthetic cohort, `er_pos`, image + tabular, 2 folds, 2 epochs: train → validate → summarize complete; AUC ≥ planted floor |
| TC-E02 | Synthetic `her2_pos`: AUC inside the null band (negative control works end-to-end) |
| TC-E03 | Synthetic master split with three targets (`er_pos`, `grade3`, `rs25_erpos`): same fold per patient across the three runs |
| TC-E04 | Fold-wise pre-training on `grade3`, then `rs25_erpos` with `image_init=fold_pretrained`: runs, manifests link the encoder, TC-R02 holds |
| TC-E05 | Overfit check: the image branch reaches training AUC ≥ 0.95 on 16 synthetic patients in ≤ 30 epochs (detects a pipeline that cannot learn at all) |
| TC-E06 | Survival (wave 4): synthetic `drfs` → C-index ≥ planted floor; resume skips complete folds |
| TC-E07 | Resume and identity: re-running any target with an unchanged config skips all complete folds; changing only `label_scheme` produces a new `train_id` |

### 5.7 Real-data acceptance (cluster, recorded in `docs/acceptance.md`)

| ID | Check | Pass criterion |
|---|---|---|
| TC-A01 | Inventory committed (aggregate counts only) | every registry column found; counts within ±5 % of the literature or explained |
| TC-A02 | Saha reproduction: 529-feature tabular model on `er_pos`, `tn`, `luminal_a` | AUC within 0.05 of Saha 2018 (0.65 / 0.65 / 0.70) |
| TC-A03 | Positive control G2 | image ER lower CI > 0.55; grade3 ≥ 0.65 |
| TC-A04 | Negative control and null | HER2 ≤ 0.60; permutation runs inside the null distribution |
| TC-A05 | Scanner confound | each positive result holds within both field-strength strata (point estimate within its CI) |

---

## 6. Data needs per wave

| Wave | Images | Embeddings | Workbook columns | External |
|---|---|---|---|---|
| W1 | not needed | full cohort | receptors, subtype, grade + components, histology, staging, age, menopause, scanner | — |
| W2 | full cohort, 4 phases, boxes | — | same | — |
| W3 | same | same | + Oncotype, NAT, pCR | — |
| W4 | same + MAMA-MIA I-SPY | + MAMA-MIA | + recurrence, follow-up, death | MAMA-MIA / BreastDCEDL |

---

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| N field is clinical | `node_pos` is circular | G0 inventory; block the target if clinical |
| Images only exist for the RS subset | W2 impossible | W0.2 check first; W1 still runs on features and embeddings |
| MRI-CORE saw Duke during pre-training | optimistic probe results | never call it external; compare with the 529 features and the CNN |
| Scanner confounding (subtype mix differs by site/era) | spurious AUC | V3/V5 for every positive result |
| Many targets → many tests of significance | false discoveries | pre-registered primaries, BH within families, controls not tested |
| Duke "LumB" is HER2-defined | mislabelled comparisons with Ki-67 literature | name it `hr_pos_her2_pos` in reports |
| Survival confounded by treatment | misleading prognosis claims | adjusted models only, exploratory label, no cut-off optimisation |

---

## 8. Decisions needed from the team

1. Approve the primary target of the whole design (`grade3`) and the gates G1–G2.
2. Approve the master split (changes how new runs split; old runs are unaffected).
3. Decide whether wave 4 (survival, pooled pCR) is in scope for this project or a follow-up.
4. Run the inventory script on the cluster (G0). Nothing else starts before it.
