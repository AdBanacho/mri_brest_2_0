/* Propositions view: the multi-target design (targets, pipeline, tests, evidence) proposed on 2026-12-22.
   Hand-written mirror of docs/research/multi-target-design.md; keep both in step. Design only: nothing
   here has been implemented or run, and every count is from the literature until the cluster inventory.
   Updated 2026-12-22: items now implemented (box convention fix, external-cohort prerequisites; multi-target stage 1:
   registry, loader, synthetic workbook, predictor policy v2, master split, per-target reporting, targets campaign)
   are marked done. REGISTRY mirrors src/mribreast/data/targets.tsv (edit together). */
(function () {
  "use strict";

  const W = window.WFV;
  if (!W) return;
  const esc = W.esc;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  const DOC = "../docs/research/multi-target-design.md";

  // ------------------------------------------------------------------ data
  const FAMILIES = {
    receptor: "Receptors & subtype", pathology: "Grade & histology", oncotype: "Oncotype reframings",
    staging: "Staging & nodes", nat: "Neoadjuvant response", outcome: "Outcomes (survival)", control: "Controls",
  };
  const KINDS = { B: "binary", M: "multiclass", O: "ordinal", R: "regression", S: "survival" };
  const ROLES = {
    primary: "Primary", secondary: "Secondary", "control+": "Positive control", "control-": "Negative control",
    sanity: "Sanity", exploratory: "Exploratory", continuity: "Continuity", conditional: "Conditional", probe: "Confound probe",
  };
  // [id, family, kind, definition, n/events, role, wave, auc [lo, hi] or null, expected text, notes]
  const TARGETS = [
    ["er_pos", "receptor", "B", "ER positive vs negative", "922 / 236 neg", "control+", "W1–W2", [0.62, 0.70], "0.62–0.70", "Saha 2018: 0.649 with the 529 features already loaded. Also a transfer source."],
    ["pr_pos", "receptor", "B", "PR positive vs negative", "922 / 324 neg", "secondary", "W1", [0.60, 0.66], "0.60–0.66", "Saha 0.622"],
    ["hr_pos", "receptor", "B", "ER or PR positive", "916 / 220 neg", "secondary", "W1", [0.62, 0.70], "0.62–0.70", "BreastDCEDL definition: allows an external I-SPY check"],
    ["her2_pos", "receptor", "B", "HER2 positive vs negative (borderline excluded)", "916 / 163 pos", "control-", "W1–W2", [0.45, 0.55], "~0.50", "Image AUC > 0.60 triggers a leakage review"],
    ["tn", "receptor", "B", "Triple-negative vs rest", "922 / 164", "primary", "W1–W2", [0.65, 0.72], "0.65–0.72", "Strong DCE phenotype (rim, round, T2-bright)"],
    ["luminal_a", "receptor", "B", "Duke LumA (HR+/HER2−) vs rest", "922 / 595", "secondary", "W1", [0.65, 0.70], "0.65–0.70", "Duke subtype is receptor-defined, not Ki-67-defined"],
    ["subtype4", "receptor", "M", "LumA / LumB / HER2-enriched / TN", "922", "exploratory", "W1", [0.58, 0.66], "macro ~0.62", "HER2-enriched (59) is the weak class"],
    ["grade3", "pathology", "B", "Nottingham 3 vs 1–2", "~900 / ~280", "primary", "W1–W3", [0.68, 0.75], "0.68–0.75", "Primary target of the whole design. Wang 2022 Duke 0.72; proliferation links grade to RS. Pre-training source."],
    ["grade3_vs_1", "pathology", "B", "NHG 3 vs NHG 1 (NHG 2 excluded)", "~430 / ~270", "secondary", "W2", [0.76, 0.84], "~0.80", "Hadidchi 2026: 0.82 test, 0.84 external"],
    ["grade_ord", "pathology", "O", "NHG 1 < 2 < 3", "~900", "exploratory", "W3", null, "Somers' D", "Ordinal head (CORAL)"],
    ["mitotic_high", "pathology", "B", "Mitotic score 3 vs 1–2", "~900 (verify)", "exploratory", "W1", null, "—", "Grade component closest to proliferation"],
    ["nuclear_high", "pathology", "B", "Nuclear pleomorphism 3 vs 1–2", "~900 (verify)", "exploratory", "W1", null, "—", ""],
    ["lobular", "pathology", "B", "Invasive lobular vs other", "~920 / ~90", "exploratory", "W1", [0.65, 0.75], "0.65–0.75", "Known non-mass phenotype; few events"],
    ["ki67_high", "pathology", "B", "Ki-67 > 14 %", "≤ 450, may be absent", "conditional", "W1", [0.58, 0.65], "~0.62", "Only if the inventory finds the column"],
    ["rs18", "oncotype", "B", "Existing oncotype_binary_18", "257 / 98", "continuity", "W3", [0.49, 0.62], "0.49–0.62 measured", "Scheme and train_ids unchanged"],
    ["rs3", "oncotype", "M", "Existing oncotype_3class_18_31", "257", "continuity", "W3", null, "—", ""],
    ["rs25_erpos", "oncotype", "B", "RS > 25 vs ≤ 25 in ER+/HER2−", "~250 / ~45–55 (estimate)", "secondary", "W3", [0.60, 0.75], "0.60–0.75", "TAILORx threshold. Compared against a clinico-pathological model (age + ER/PR/HER2 + grade)."],
    ["rs_age", "oncotype", "B", "Age-aware: > 25 if age > 50, > 15 if ≤ 50", "~250", "exploratory", "W3", null, "—", "Matches the clinical decision for younger women"],
    ["rs_cont", "oncotype", "R", "Continuous RS", "261", "exploratory", "W4", null, "R² 0.2–0.3", "Needs the regression task kind"],
    ["node_pos", "staging", "B", "N0 vs N+ (pathological only)", "898 / 369", "secondary", "W2", [0.65, 0.75], "0.65–0.75", "Blocked if the N field is clinical (it would contain the MRI read). Removes suspicious_lymph_nodes from the tabular branch."],
    ["node_burden", "staging", "O", "N0 < N1 < N2–3", "~880", "exploratory", "W3", null, "—", ""],
    ["t_stage_2plus", "staging", "B", "T2+ vs T1", "916 / ~500", "sanity", "W2", [0.80, 0.95], "high by construction", "Needs size-preserving input (box_channel or full image), never roi_crop"],
    ["multifocal", "staging", "B", "Multicentric / multifocal", "~920", "sanity", "W2", null, "—", "Leaves the tabular branch when it is the target"],
    ["pcr_duke", "nat", "B", "pCR (no invasive, no in-situ) after NAC", "~288 / 64", "secondary", "W3", [0.55, 0.67], "0.55–0.67", "Mandatory baseline: subtype + age (~0.65 alone)"],
    ["pcr_pooled", "nat", "B", "Harmonised MAMA-MIA pCR", "1,506 / 440", "exploratory", "W4", [0.51, 0.57], "cross-site 0.51–0.57", "Leave-one-collection-out, Duke held out"],
    ["drfs", "outcome", "S", "Distant recurrence-free survival", "~900 / ~60–90", "exploratory", "W4", null, "C 0.60–0.70", "Confounded by treatment: adjusted models only"],
    ["rfs", "outcome", "S", "Any recurrence", "920 / 87", "exploratory", "W4", null, "C 0.60–0.70", ""],
    ["os", "outcome", "S", "Overall survival", "922 / 62", "exploratory", "W4", null, "—", "Report only, never optimised"],
    ["perm_<target>", "control", "B", "Target labels permuted within training patients", "as target", "control-", "every wave", [0.45, 0.55], "≈ 0.50", "Anything above chance means leakage"],
    ["age_ge50", "control", "B", "Age at diagnosis ≥ 50", "~920", "sanity", "W1–W2", [0.70, 0.85], "0.70–0.85", "Tests the image pipeline without any pathology label; age leaves the tabular branch"],
    ["postmeno", "control", "B", "Post-menopausal", "~920", "sanity", "W1", null, "similar to age", ""],
    ["scanner_ge", "control", "B", "Manufacturer (or 3 T vs 1.5 T)", "~920", "probe", "W1", null, "~1.0", "Measures site signal; every positive result is re-checked within scanner strata"],
  ];

  // Implemented registry (src/mribreast/data/targets.tsv, 2026-12-22): [key, status, kind, role, policy profile, external column]
  const REGISTRY = [
    ["oncotype", "active", "label_scheme", "continuity", "default", ""],
    ["er_pos", "active", "binary", "control+", "default", "er"],
    ["pr_pos", "active", "binary", "secondary", "default", "pr"],
    ["hr_pos", "active", "binary", "secondary", "default", "hr_pos"],
    ["her2_pos", "active", "binary", "control-", "default", "her2"],
    ["triple_negative", "active", "binary", "primary", "default", "subtype==triple_negative"],
    ["luminal_a", "active", "binary", "secondary", "default", "subtype==luminal_a"],
    ["subtype4", "active", "multiclass", "exploratory", "default", "subtype"],
    ["grade3", "active", "binary", "primary", "default", "grade==3"],
    ["grade3_vs_1", "active", "binary", "secondary", "default", "grade3_vs_1"],
    ["node_pos", "active", "binary", "secondary", "node", ""],
    ["t_stage_2plus", "active", "binary", "sanity", "size_control", ""],
    ["multifocal", "active", "binary", "sanity", "size_control", ""],
    ["age_ge50", "active", "binary", "sanity", "age_control", "age>=50"],
    ["postmeno", "active", "binary", "sanity", "age_control", ""],
    ["scanner_ge", "active", "binary", "confound", "default", "manufacturer~ge"],
    ["rs25_erpos", "active", "binary", "secondary", "default", ""],
    ["rs_age", "active", "binary", "exploratory", "age_control", ""],
    ["pcr_duke", "active", "binary", "secondary", "post_biopsy", "pcr"],
    ["grade_ord", "planned", "ordinal", "exploratory", "", "grade"],
    ["mitotic_high", "planned", "binary", "exploratory", "", ""],
    ["nuclear_high", "planned", "binary", "exploratory", "", ""],
    ["lobular", "planned", "binary", "exploratory", "", ""],
    ["ki67_high", "planned", "binary", "exploratory", "", ""],
    ["node_burden", "planned", "ordinal", "exploratory", "", "node"],
    ["rs_cont", "planned", "regression", "exploratory", "", ""],
    ["drfs", "planned", "survival", "exploratory", "", "post_biopsy"],
    ["rfs", "planned", "survival", "exploratory", "", "post_biopsy"],
    ["os", "planned", "survival", "exploratory", "", "post_biopsy"],
    ["pcr_pooled", "planned", "binary", "exploratory", "", "post_biopsy"]
  ];

  const WAVES = [
    { id: "W0", name: "Cohort-wide preparation", what: ["Cluster inventory of the workbook (aggregate counts only)", "Images and cache for all ~922 patients", "MRI-CORE embeddings for all patients", "Master split + scanner table (**master split done 2026-12-22:** `split_scheme=master`; scanner table open)", "**Done 2026-12-22:** box convention fixed (`box_convention=tcia`: 1-based, slice flip from the converter sidecar), measured on 291 MAMA-MIA expert masks. Still open: the 922-patient slice-order audit on Helios"], gate: "G0", gateText: "Inventory committed; registry columns verified; ≥ 850 patients with 4 phases and a box; box slice audit run and TC-X02/X04 fixed (**fixed 2026-12-22**; audit pending)" },
    { id: "W1", name: "Cheap baselines on every target", what: ["Clinical, 529 features, MRI-CORE linear probe", "All binary/multiclass targets", "Permutation null, age and scanner probes", "**Done 2026-12-22 (configs, not run):** targets campaign `configs/targets/` T01–T05 and `pipeline.sh` stage `targets` (T03 image runs wait for full-cohort images, W0.2); linear probe and permutation null still open"], gate: "G1", gateText: "529 features reproduce Saha (ER ≥ 0.60, TN ≥ 0.60); permutations in null; HER2 ≤ 0.60" },
    { id: "W2", name: "Image models (positive control)", what: ["3D CNN on ER, TN, grade3, grade3_vs_1, node_pos, age_ge50", "3 seeds for primaries", "Leave-scanner-out"], gate: "G2", gateText: "Image ER lower CI > 0.55 and grade3 ≥ 0.65. If not: debug the image pipeline before anything else" },
    { id: "W3", name: "Transfer & stacking", what: ["Fold-wise grade/ER/TN pre-training", "RS > 25 in ER+/HER2− vs clinico-pathological model", "pCR in Duke with subtype baseline; ordinal grade"], gate: "G3", gateText: "Pre-registered primary comparison reported, whatever its sign" },
    { id: "W4", name: "New task kinds & pooling", what: ["Survival (exploratory)", "Continuous RS", "pCR pooled with MAMA-MIA, leave-collection-out", "**Done 2026-12-22 (prerequisite):** acquisition flow for I-SPY2, TCGA and MAMA-MIA and the external check of Duke models (not yet run on Helios; leave-collection-out not implemented)"], gate: "—", gateText: "Exploratory" },
  ];

  const LAYERS = [
    { name: "W0 cohort-wide preparation", lane: "prep", items: ["Inventory → verified column letters and codings", "NIfTI + deterministic cache for all studies (profile=general)", "MRI-CORE embeddings for all patients", "**Master split**: one patient → outer fold table, stratified on ER × grade3 × has_RS"] },
    { name: "Target registry (done 2026-12-22)", lane: "orchestrate", items: ["**Done:** separate train field `target` (not `label_scheme`, which stays the Oncotype selector); `data/targets.tsv` + `mribreast.data.targets`; planned targets rejected with their reason", "`TargetSpec`: id, family, kind, source columns, encoder, eligibility, class names, policy profile", "`label_scheme` choices = target IDs; rs18/rs3 keep byte-identical JSON and train_ids", "Audit gains `target_value`, `eligibility_reason`"] },
    { name: "Target-aware predictor policy (v2, done 2026-12-22)", lane: "orchestrate", items: ["**Done:** `allowed_predictors_v2.json` with profiles, `prediction_time=post_biopsy` and the `pathology` group; v1 unchanged for Oncotype", "Profiles: default · node · age_control · post_biopsy · size_control", "`prediction_time=post_biopsy` enables a clinico-pathological comparator (age + ER/PR/HER2 + grade)", "The target and anything derived from it is always forbidden"] },
    { name: "Representation layer", lane: "train", items: ["R1 frozen MRI-CORE embeddings (shared by all targets)", "R2 linear probe `feature_model=logistic`", "R3 fold-wise supervised pre-training: the encoder of fold k sees only fold k's training patients", "R4 out-of-fold auxiliary predictions `aux_grade3`, `aux_er`, `aux_tn` for stacking"] },
    { name: "Branches", lane: "train", items: ["Tabular: clinical, 529 features, embeddings", "Image: 3D CNN on the annotation box + margin only (roi_crop, margin ≥ 0.1, missing box = error); size targets use box_channel", "Late fusion α = 0.5 (scores z-scored for regression/survival)"] },
    { name: "Task heads", lane: "validate", items: ["Binary / multiclass (today)", "Ordinal (CORAL), regression, survival (Cox) via a new `FittedScorer` protocol", "Phased: no contract change until W3"] },
    { name: "Validation", lane: "validate", items: ["V1 nested CV on the master split · V2 three seeds", "V3 leave-scanner-out · V5 within-stratum check", "V4 leave-collection-out (MAMA-MIA) · V6 permutation null"] },
    { name: "Summarize & gate", lane: "summarize", items: ["**Done 2026-12-22:** per-target summaries `targets/<target>/`, `target_summary.csv`, Table S6 (pooled AUC, DeLong CI, controls flagged); external validation per target on harmonised external columns", "Target × model matrix with CIs, forest plot per family", "Gate table G0–G3; BH within secondary and exploratory families", "Results tab gains a by-target filter"] },
  ];

  const POLICY = [
    ["default (= v1)", "clinical, kinetic, morphology, heterogeneity, density, mricore", "—", "rs18, rs3, receptor, grade, histology"],
    ["node", "default", "suspicious_lymph_nodes, staging T/N/M", "node_pos, node_burden"],
    ["age_control", "default minus age, menopause", "age, menopause", "age_ge50, postmeno"],
    ["post_biopsy", "default + ER, PR, HER2, subtype, grade, histology", "the target and anything derived from it", "rs25_erpos comparator, pcr_*, survival"],
    ["size_control", "default minus multicentric_multifocal", "T stage", "t_stage_2plus, multifocal"],
  ];

  const IMPL = [
    [1, true, "TargetSpec registry; LabelDefinition becomes a view", "contracts.py, data/targets.py", "1.5 d", "W1", "2026-12-22"],
    [2, true, "Train fields target and split_scheme (label_scheme stays the Oncotype selector); combination rules", "config/fields.tsv, config/schema.py", "1 d", "W1", "2026-12-22"],
    [3, false, "Loader reads every target column; eligibility filters", "data/duke.py", "1.5 d", "W1", "2026-12-22"],
    [4, false, "Synthetic workbook with every target and planted signals", "synthetic/duke.py", "1.5 d", "W1", "2026-12-22"],
    [5, false, "Predictor policy v2, prediction_time=post_biopsy", "data/predictor_policy.py, allowed_predictors_v2.json", "1 d", "W1", "2026-12-22"],
    [6, false, "feature_model=logistic (linear probe)", "tabular/, fields.tsv", "0.5 d", "W1", ""],
    [7, true, "Master split (split_scheme=master), in identity only when ≠ per_run", "protocol/splits.py, fields.tsv", "1.5 d", "W1", "2026-12-22"],
    [8, true, "Fold-wise pre-training; image_init=none|checkpoint|fold_pretrained", "models/image_branch.py, cli.py", "2 d", "W3", ""],
    [9, false, "Auxiliary OOF features with inner cross-fitting", "protocol/, tabular/", "2 d", "W3", ""],
    [10, false, "Leave-scanner-out split; scanner-stratified metrics", "protocol/splits.py, reporting/", "1 d", "W2", ""],
    [11, false, "Reporting by target (done: per-target summaries, Table S6, external validation per target); target × model matrix and gate table open", "reporting/, workflow-viewer", "1.5 d", "W1", "2026-12-22"],
    [12, false, "Campaign configs per wave (W1: configs/targets/ T01–T05 + pipeline.sh stage targets)", "configs/targets/, pipeline.sh", "0.5 d", "W1", "2026-12-22"],
    [13, true, "Ordinal and regression heads, FittedScorer", "contracts.py, models/, reporting/metrics.py", "3 d", "W4", ""],
    [14, true, "Survival: Cox head, Cox-net/RSF, C-index, td-AUC", "contracts.py, models/, tabular/, reporting/metrics.py", "5–8 d", "W4", ""],
    [15, false, "MAMA-MIA cohort source, leave-collection-out (done 2026-12-22: external cohort source + external check; leave-collection-out still open)", "data/, prepare/mama_mia.py, protocol/splits.py", "2–4 wk", "W4", ""],
  ];

  const TEST_CATS = { image: "Box crop & axis (written, run)", unit: "Unit", synthetic: "Planted-signal synthetic", review: "Leakage review", parity: "Parity", bash: "Controller (Bash)", e2e: "End-to-end", acceptance: "Real-data acceptance" };
  // [id, category, file, given/when/then]
  const TESTS = [
    ["TC-I01", "image", "test_box_crop_only.py", "**Passes.** Everything outside box ± margin is NaN; for margins 0–1, down/up/odd resizes and boxes at the volume edge, the network input contains no NaN"],
    ["TC-I02", "image", "test_box_crop_only.py", "**Passes.** Crop = box expanded by ceil(margin · extent) per side, clipped to the volume; the box is always fully inside"],
    ["TC-I03", "image", "test_box_crop_only.py", "**Passes.** Box interior 0, margin ring 1: every ring voxel reaches the input and nothing else; margin 0 = interior only"],
    ["TC-I04", "image", "test_box_crop_only.py", "**Passes.** A study without an eligible box raises under box_missing_policy=error (no silent full-image fallback)"],
    ["TC-I05", "image", "test_box_crop_only.py", "**Passes.** fields.tsv defaults: box_missing_policy=error, box_margin > 0"],
    ["TC-X01", "image", "test_box_axis_convention.py", "**Passes.** Synthetic DICOM → converter → NIfTI → box → crop: Start/End Row → DICOM pixel rows (axis 1), Column → columns (axis 0)"],
    ["TC-X01b", "image", "test_box_axis_convention.py", "**Passes.** Rows and columns swapped in the workbook miss the lesion (the test can see a swap)"],
    ["TC-X02", "image", "test_box_axis_convention.py", "**Passes (fixed 2026-12-22, `box_convention=tcia`).** TCIA slice numbers are 1-based file numbers; the v1 reading as 0-based indices (one-slice shift) is kept as X02b"],
    ["TC-X03", "image", "test_box_axis_convention.py", "**Passes.** With the default margin 0.1 the one-slice shift loses no lesion voxel"],
    ["TC-X04", "image", "test_box_axis_convention.py", "**Passes (fixed 2026-12-22).** Series whose file 1 is the highest slice need Start = M − B + 1; the pipeline now flips from the converter sidecar. The v1 reading (no flip, lesion missed) is kept as X04b"],
    ["TC-X05", "image", "test_box_axis_convention.py", "**Passes.** The converter sidecar lists file names in position order: the data a fix needs"],
    ["TC-A06", "acceptance", "audit_box_slice_order.py", "Run on the cluster downloads: count descending series and box ranges that miss the TCIA range (part of G0)"],
    ["TC-U01", "unit", "test_targets_registry.py", "Every registry row has a known kind, family, encoder and eligibility; IDs are unique and equal the label_scheme choices in fields.tsv"],
    ["TC-U02", "unit", "test_targets_registry.py", "rs18 and rs3 produce to_json() byte-identical to the pre-change LabelDefinition (golden strings)"],
    ["TC-U03", "unit", "test_targets_encode.py", "Each encoder on a 10-row frame: codes → classes; missing tokens → NaN; HER2 borderline excluded; NHG 2 excluded by grade3_vs_1; Nx (−1) → NaN"],
    ["TC-U04", "unit", "test_targets_encode.py", "rs25_erpos keeps only ER+/HER2−; rs_age applies 15/25 by age; RS 25 → 0, 26 → 1"],
    ["TC-U05", "unit", "test_targets_encode.py", "Survival encoders return (time, event); event without time raises; time ≤ 0 raises"],
    ["TC-U06", "unit", "test_predictor_policy_v2.py", "For every target, its source and derived columns are rejected as predictors by every profile"],
    ["TC-U07", "unit", "test_predictor_policy_v2.py", "node forbids suspicious_lymph_nodes; age_control forbids age/menopause; post_biopsy allows receptors/grade only when they are not the target"],
    ["TC-U08", "unit", "test_config_schema.py", "Rejected: survival + threshold_strategy; t_stage_2plus + roi_crop; rs* + no_oncotype_score; leave_scanner_out + num_folds ≠ 2"],
    ["TC-U09", "unit", "test_identity_stability.py", "Golden train_ids of every shipped config are unchanged after the refactor"],
    ["TC-U10", "unit", "test_master_split.py", "Each patient in one outer fold; the same fold for every target; hash changes with the seed; every fold has both classes"],
    ["TC-U11", "unit", "test_tabular_branch.py", "Linear probe: probabilities sum to 1, C chosen on inner folds only, reproducible"],
    ["TC-U12", "unit", "test_metrics_tasks.py", "Somers' D, κ, R², ρ, Harrell/Uno C, td-AUC against hand-computed values and lifelines / scikit-survival (skip if absent)"],
    ["TC-U13", "unit", "test_fusion_scores.py", "Score fusion z-scores on the calibration split only; probabilities and scores never mixed"],
    ["TC-U14", "unit", "test_reporting_targets.py", "Titles and class names come from TargetSpec; no 'RS' text for non-Oncotype targets"],
    ["TC-S01", "synthetic", "synthetic/duke.py", "er_pos planted in washout slope + one kinetic feature → AUC ≥ 0.80"],
    ["TC-S02", "synthetic", "synthetic/duke.py", "grade3 planted in lesion texture → AUC ≥ 0.80"],
    ["TC-S03", "synthetic", "synthetic/duke.py", "her2_pos independent of everything → AUC in null band 0.35–0.65"],
    ["TC-S04", "synthetic", "synthetic/duke.py", "t_stage_2plus planted in lesion size → box_channel ≥ 0.90, roi_crop near chance"],
    ["TC-S05", "synthetic", "synthetic/duke.py", "age_ge50 planted outside the box → full image ≥ 0.80, roi_crop lower"],
    ["TC-S06", "synthetic", "synthetic/duke.py", "drfs hazard depends on the grade latent → C-index ≥ 0.65"],
    ["TC-R01", "review", "tests/review/", "No patient in training and outer_eval of the same fold; outer fold equals the master table, for every target"],
    ["TC-R02", "review", "tests/review/", "Fold-wise encoder manifests list training patients, disjoint from fold k's outer_eval for every downstream target"],
    ["TC-R03", "review", "tests/review/", "aux_* of training patients come from inner cross-fitting; a deliberately leaking implementation is detected"],
    ["TC-R04", "review", "tests/review/", "cohort.csv, predictions and feature matrices never carry the target's source columns as predictors"],
    ["TC-R05", "review", "tests/review/", "Permutation null on a strong planted signal stays in the null band over 5 permutations"],
    ["TC-R06", "review", "tests/review/", "Threshold and checkpoint selection use only selection/threshold roles, for every task kind"],
    ["TC-R07", "review", "tests/review/", "Leave-scanner-out: train and test manufacturers disjoint; scanner never a predictor"],
    ["TC-P01", "parity", "tests/parity/", "All existing parity tests pass unchanged with the registry in place"],
    ["TC-P02", "parity", "tests/parity/", "duke_legacy_3d + rs18 gives the same cohort.csv, split hash and train_id as before"],
    ["TC-B01", "bash", "tests/slurm/test_grid.sh", "Grid over label_scheme × seed expands to the expected count and order"],
    ["TC-B02", "bash", "test_controller_cli_parity.py", "Every new campaign config's argv is accepted by the Python CLI"],
    ["TC-B03", "bash", "tests/slurm/test_submit.sh", "Wave dependency via --dependency; --dry-run --show-config prints the target per task"],
    ["TC-B04", "bash", "test_controller_bash.py", "run_experiment.sh ≤ 5 lines; LF endings; no cluster paths (existing checks keep passing)"],
    ["TC-E01", "e2e", "tests/e2e/", "Synthetic er_pos, image + tabular, 2 folds: train → validate → summarize; AUC ≥ planted floor"],
    ["TC-E02", "e2e", "tests/e2e/", "Synthetic her2_pos: AUC inside the null band"],
    ["TC-E03", "e2e", "tests/e2e/", "Master split with er_pos, grade3, rs25_erpos: same fold per patient across runs"],
    ["TC-E04", "e2e", "tests/e2e/", "Fold-wise grade3 pre-training then rs25_erpos with image_init=fold_pretrained; TC-R02 holds"],
    ["TC-E05", "e2e", "tests/e2e/", "Overfit check: image branch reaches training AUC ≥ 0.95 on 16 synthetic patients in ≤ 30 epochs"],
    ["TC-E06", "e2e", "tests/e2e/", "Synthetic drfs → C-index ≥ floor; resume skips complete folds"],
    ["TC-E07", "e2e", "tests/e2e/", "Unchanged config resumes; changing only label_scheme gives a new train_id"],
    ["TC-A01", "acceptance", "docs/acceptance.md", "Inventory committed; every registry column found; counts within ±5 % of the literature or explained"],
    ["TC-A02", "acceptance", "docs/acceptance.md", "Saha reproduction with 529 features: ER, TN, LumA within 0.05 of 0.65 / 0.65 / 0.70"],
    ["TC-A03", "acceptance", "docs/acceptance.md", "Positive control G2: image ER lower CI > 0.55; grade3 ≥ 0.65"],
    ["TC-A04", "acceptance", "docs/acceptance.md", "HER2 ≤ 0.60; permutation runs inside the null distribution"],
    ["TC-A05", "acceptance", "docs/acceptance.md", "Each positive result holds within both field-strength strata"],
  ];

  // [target, best Duke evidence, honest AUC, source doc]
  const EVIDENCE = [
    ["Receptors / subtype", "Saha 2018 Br J Cancer, 461/461 hold-out: LumA 0.70, TN 0.65, ER 0.65, PR 0.62, HER2 0.50", "0.62–0.70", "lit-receptor-subtype-grade.md"],
    ["Grade", "Wang 2022 (Duke, n = 901) grade 1–2 vs 3: 0.72; Hadidchi 2026 Eur Radiol NHG1 vs 3: 0.82 test, 0.84 external", "0.68–0.80", "lit-receptor-subtype-grade.md"],
    ["Nodes", "Dai 2025: Duke as external test with tumour + node ROIs: 0.789; tumour-only models 0.69–0.81", "0.65–0.75", "lit-nodes-recurrence-survival.md"],
    ["Recurrence / survival", "~87–90 recurrences, 62 deaths in 922; Long 2026: 0.75 → 0.61 on Duke", "C 0.60–0.70", "lit-nodes-recurrence-survival.md"],
    ["pCR", "Cain 2019 Duke 0.59–0.66; MAMA-MIA challenge cross-site ≤ 0.57; subtype alone ~0.65", "0.55–0.67", "lit-pcr-neoadjuvant.md"],
    ["Oncotype", "Saha 2018 JCRC high vs rest 0.77, low vs rest 0.51; Chen 2026 Duke external at ≥ 26: 0.82 (radiomics alone 0.65); our CV: 0.49–0.62", "0.60–0.75", "../article/related-work.md"],
  ];

  // ------------------------------------------------------------------ helpers
  const table = (head, rows, cls) => `<div class="table-wrap"><table class="cx-table pp-table ${cls || ""}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  const roleBadge = (r) => `<span class="badge pp-role pp-role-${r.replace(/[+-]/, (c) => (c === "+" ? "pos" : "neg"))}">${esc(ROLES[r] || r)}</span>`;
  function range(auc, text) {
    if (!auc) return `<span class="muted">${esc(text)}</span>`;
    const x = (v) => Math.max(0, Math.min(100, ((v - 0.4) / 0.6) * 100));
    return `<span class="pp-range" title="Expected AUC ${esc(text)} (axis 0.40–1.00; tick at 0.50)"><span class="pp-chance"></span><span class="pp-fill" style="left:${x(auc[0])}%;width:${Math.max(1.5, x(auc[1]) - x(auc[0]))}%"></span></span> <span class="pp-rtext">${esc(text)}</span>`;
  }
  const docLink = (f) => `<a href="../docs/research/${esc(f)}" target="_blank" rel="noopener"><code>${esc(f.replace("../", "docs/"))}</code></a>`;

  // ------------------------------------------------------------------ builders
  function buildPlan() {
    const counts = {};
    TARGETS.forEach((t) => { counts[t[5]] = (counts[t[5]] || 0) + 1; });
    $("#sub-prop-plan").innerHTML = `
      <div class="rs-intro">
        <div class="banner pp-banner" role="note"><strong>Design only.</strong> Nothing in this tab has been implemented or run, except the items marked <strong>done</strong> (2026-12-22: box convention, external-cohort prerequisites, and multi-target stage 1: target registry, predictor policy v2, master split, per-target reporting and the targets campaign <code>configs/targets/</code>, verified on synthetic data only; nothing run on Helios or the real workbook). Counts come from the literature until the cluster inventory of the Duke workbook is run (gate G0). Full text: <a href="${DOC}" target="_blank" rel="noopener"><code>docs/research/multi-target-design.md</code></a>.</div>
        <p><strong>Why.</strong> Oncotype on 257 patients reaches fused AUC 0.52 (MRI 0.49, clinical 0.57). That cannot separate "no signal" from "the image pipeline does not learn on real data". The Duke workbook labels about 900 patients for receptors, grade, nodes and outcomes, so the design uses the whole cohort, adds controls, and comes back to Oncotype only through transfer from targets that pass.</p>
        <p><strong>${TARGETS.length} targets</strong> in 7 families: ${Object.keys(counts).map((r) => `${roleBadge(r)} ${counts[r]}`).join(" &nbsp;")}</p>
      </div>
      <h3 class="rs-h">Principles</h3>
      <ol class="pp-list">
        <li><strong>Whole cohort:</strong> images, cache and embeddings for all ~922 patients, reused by every target.</li>
        <li><strong>One target registry:</strong> a target is data (columns, coding, eligibility, kind, policy), not a code path.</li>
        <li><strong>Controls before claims:</strong> ER (positive), HER2 (negative), permutation null and age (no pathology) in every campaign.</li>
        <li><strong>Target-aware leakage policy:</strong> receptors are illegal predictors for subtype, legal for pCR.</li>
        <li><strong>One master split:</strong> a patient keeps the same outer fold for every target, so transfer and stacking are leak-free by construction.</li>
        <li><strong>Old results stay reproducible:</strong> existing train_ids, manifests and parity tests do not change.</li>
        <li><strong>Pre-register each wave</strong> in <code>analysis-plan.md</code> before any result is seen.</li>
      </ol>
      <h3 class="rs-h">Waves and gates</h3>
      <div class="pp-waves">${WAVES.map((w) => `
        <section class="rs-slot pp-wave">
          <div class="rs-slot-head"><h3>${w.id} · ${esc(w.name)}</h3><span class="badge id">${esc(w.gate)}</span></div>
          <ul>${w.what.map((x) => `<li>${inline(x)}</li>`).join("")}</ul>
          <p class="pp-gate"><strong>Gate ${esc(w.gate)}:</strong> ${inline(w.gateText)}</p>
        </section>`).join('<div class="pp-arrow" aria-hidden="true">→</div>')}</div>
      <h3 class="rs-h">Decisions needed</h3>
      <ol class="pp-list">
        <li>Approve <code>grade3</code> as the primary target of the design, and gates G1–G2.</li>
        <li>Approve the master split (new runs only; old runs unaffected).</li>
        <li>Decide whether W4 (survival, pooled pCR) is in scope or a follow-up.</li>
        <li>Run the inventory script on the cluster (G0). Nothing else starts before it.</li>
      </ol>`;
  }

  const tState = { family: "", role: "", q: "" };
  function buildTargets() {
    const root = $("#sub-prop-targets");
    root.innerHTML = `
      <p class="rs-note">Expected AUC bars span 0.40–1.00; the tick marks chance (0.50). Expectations are literature priors, not results. Kinds: B binary, M multiclass, O ordinal, R regression, S survival.</p>
      <div class="rs-filters">
        <label>Family<select id="pp-f-family"><option value="">All</option>${Object.entries(FAMILIES).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("")}</select></label>
        <label>Role<select id="pp-f-role"><option value="">All</option>${Object.entries(ROLES).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("")}</select></label>
        <label class="rs-grow">Search<input id="pp-f-q" type="search" placeholder="id, definition, notes"></label>
        <span id="pp-t-count" class="rs-note" aria-live="polite"></span>
      </div>
      <div id="pp-t-table"></div>`;
    const update = () => {
      const q = tState.q.toLowerCase();
      const rows = TARGETS.filter((t) => (!tState.family || t[1] === tState.family) && (!tState.role || t[5] === tState.role) &&
        (!q || t.join(" ").toLowerCase().includes(q)));
      $("#pp-t-count").textContent = `${rows.length} of ${TARGETS.length} targets`;
      $("#pp-t-table").innerHTML = table(["Target", "Family", "Kind", "Definition", "n / events (lit)", "Role", "Wave", "Expected", "Notes"],
        rows.map((t) => `<tr><td><code>${esc(t[0])}</code></td><td>${esc(FAMILIES[t[1]])}</td><td title="${esc(KINDS[t[2]])}">${esc(t[2])}</td><td class="pp-wrap">${esc(t[3])}</td><td>${esc(t[4])}</td><td>${roleBadge(t[5])}</td><td>${esc(t[6])}</td><td>${range(t[7], t[8])}</td><td class="pp-wrap pp-notes">${inline(t[9])}</td></tr>`));
    };
    $("#pp-f-family").addEventListener("change", (e) => { tState.family = e.target.value; update(); });
    $("#pp-f-role").addEventListener("change", (e) => { tState.role = e.target.value; update(); });
    $("#pp-f-q").addEventListener("input", (e) => { tState.q = e.target.value; update(); });
    update();
    root.insertAdjacentHTML("beforeend", `<h3 class="rs-h">Registered targets (implemented 2026-12-22)</h3>
      <p class="rs-note">The registry as shipped in <code>src/mribreast/data/targets.tsv</code> (train field <code>target</code>; registry keys differ from some design ids above, e.g. <code>triple_negative</code> = tn, <code>oncotype</code> = rs18/rs3). ${REGISTRY.filter((r) => r[1] === "active").length} active, ${REGISTRY.filter((r) => r[1] === "planned").length} planned (rejected by the CLI with their reason). External column = the harmonised column of an external <code>cohort.csv</code> used for the per-target external validation.</p>
      ${table(["Target", "Status", "Kind", "Role", "Policy profile", "External column"], REGISTRY.map((r) => `<tr><td><code>${esc(r[0])}</code></td><td>${r[1] === "active" ? `<span class="badge pp-done">active</span>` : `<span class="muted">planned</span>`}</td><td>${esc(r[2])}</td><td>${esc(r[3])}</td><td>${r[4] ? `<code>${esc(r[4])}</code>` : ""}</td><td>${r[5] ? `<code>${esc(r[5])}</code>` : `<span class="muted">—</span>`}</td></tr>`), "pp-registry")}
      <h3 class="rs-h">Rejected</h3><p class="rs-note">Surgery type, adjuvant therapies, "received NAT", clinical response and post-NAT ypTNM are decisions or post-treatment facts: never targets or predictors. M1 at presentation (~20–30 events): report only. Mammography/US descriptors: 1–13 % coverage.</p>`);
  }

  function buildPipeline() {
    $("#sub-prop-pipeline").innerHTML = `
      <p class="rs-note">The current stages (prepare → train → validate → summarize, Slurm grid, atomic artifacts) stay. The design adds cohort-wide preparation in front and a representation layer shared across targets.</p>
      <div class="pp-flow">${LAYERS.map((l) => `
        <section class="pp-layer" style="--lane: var(--lane-${l.lane})">
          <h3>${esc(l.name)}</h3>
          <ul>${l.items.map((x) => `<li>${inline(x)}</li>`).join("")}</ul>
        </section>`).join('<div class="pp-down" aria-hidden="true">↓</div>')}</div>
      <h3 class="rs-h">The Oncotype question, re-asked (W3)</h3>
      <ol class="pp-list">
        <li><strong>Clinico-pathological comparator</strong> (<code>post_biopsy</code>): RS25 ~ age + ER + PR + HER2 + grade + histology. What the clinician already knows before ordering the assay.</li>
        <li><strong>Biology-informed image model:</strong> comparator + image score, image branch initialised from the fold-wise grade encoder.</li>
        <li><strong>Stacking:</strong> comparator + <code>aux_grade3</code>, <code>aux_er</code>, <code>aux_tn</code>. Does imaging add anything to pathology through the biology it can see?</li>
        <li><strong>Primary comparison:</strong> (2) vs (1), ΔAUC with a paired bootstrap CI. About 50 events, so secondary by design.</li>
      </ol>
      <h3 class="rs-h">Predictor policy profiles</h3>
      ${table(["Profile", "Allowed groups", "Forbidden on top of today", "Used by"], POLICY.map((p) => `<tr>${p.map((c, i) => `<td class="pp-wrap">${i === 0 ? `<code>${esc(c)}</code>` : esc(c)}</td>`).join("")}</tr>`))}
      <h3 class="rs-h">Implementation map (stage 1 done 2026-12-22: items 1–5, 7, 11, 12; synthetic data only)</h3>
      <p class="rs-note">★ touches a coordinator-owned file: update <code>docs/architecture.md</code> and the area doc in the same change. W0–W2 need items 1–7 and 10–12 (≈ 12–14 developer days).</p>
      ${table(["#", "Change", "Files", "Effort", "Needed by", "Status"], IMPL.map((r) => `<tr><td class="num">${r[0]}${r[1] ? " ★" : ""}</td><td class="pp-wrap">${esc(r[2])}</td><td class="pp-wrap"><code>${esc(r[3])}</code></td><td>${esc(r[4])}</td><td>${esc(r[5])}</td><td>${r[6] ? `<span class="badge pp-done">done ${esc(r[6])}</span>` : `<span class="muted">open</span>`}</td></tr>`))}`;
  }

  const sState = { cat: "" };
  function buildTests() {
    const root = $("#sub-prop-tests");
    const counts = {};
    TESTS.forEach((t) => { counts[t[1]] = (counts[t[1]] || 0) + 1; });
    root.innerHTML = `
      <p class="rs-note">${TESTS.length} test cases, in the existing layout and markers (<code>slow</code>, <code>parity</code>, <code>bash</code>). The box crop &amp; axis tests are written and run (2026-12-22; X02/X04 pass since the box convention fix); the rest are proposals. Planted-signal synthetic data lets end-to-end tests check that the pipeline finds a signal that is there and none that is not.</p>
      <div class="pills" role="group" aria-label="Test category">
        ${[["", "All", TESTS.length], ...Object.entries(TEST_CATS).map(([k, v]) => [k, v, counts[k] || 0])].map(([k, v, n], i) =>
          `<span class="pill"><input type="radio" name="pp-cat" id="pp-cat-${i}" value="${k}"${i === 0 ? " checked" : ""}><label for="pp-cat-${i}">${esc(v)} <span class="cnt">${n}</span></label></span>`).join("")}
      </div>
      <div id="pp-tests-table"></div>`;
    const update = () => {
      const rows = TESTS.filter((t) => !sState.cat || t[1] === sState.cat);
      $("#pp-tests-table").innerHTML = table(["ID", "Category", "Where", "Given / when / then"],
        rows.map((t) => `<tr><td><code>${esc(t[0])}</code></td><td>${esc(TEST_CATS[t[1]])}</td><td><code>${esc(t[2])}</code></td><td class="pp-wrap">${inline(t[3])}</td></tr>`));
    };
    root.addEventListener("change", (e) => { if (e.target.name === "pp-cat") { sState.cat = e.target.value; update(); } });
    update();
  }

  function buildEvidence() {
    $("#sub-prop-evidence").innerHTML = `
      <p class="rs-note">Best Duke-relevant evidence per target family, from the three literature reviews (Europe PMC, checked 2026-12-22; entries marked unverified in the source docs are not repeated here).</p>
      ${table(["Family", "Best Duke-relevant evidence", "Honest AUC", "Source"], EVIDENCE.map((e) => `<tr><td>${esc(e[0])}</td><td class="pp-wrap">${esc(e[1])}</td><td>${esc(e[2])}</td><td>${docLink(e[3])}</td></tr>`))}
      <h3 class="rs-h">Documents</h3>
      <ul class="pp-list">
        <li>${docLink("multi-target-design.md")}: this design in full (targets, pipeline, tests, risks).</li>
        <li>${docLink("alternative-targets-proposal.md")}: column inventory, scorecard, power, cluster inventory script.</li>
        <li>${docLink("lit-receptor-subtype-grade.md")}: 25 papers, 9 on Duke.</li>
        <li>${docLink("lit-pcr-neoadjuvant.md")}: 27 papers and datasets.</li>
        <li>${docLink("lit-nodes-recurrence-survival.md")}: about 33 papers.</li>
      </ul>
      <h3 class="rs-h">Patterns that inflate published AUCs (avoid)</h3>
      <ul class="pp-list">
        <li>Oversampling (SMOTE) or feature selection before the train/test split.</li>
        <li>Harmonisation (ComBat) fitted with the external set included.</li>
        <li>Slice-level splits that put one patient in train and test.</li>
        <li>Outcome-optimised cut-offs and post-treatment predictors in "risk" models.</li>
      </ul>`;
  }

  // ------------------------------------------------------------------ sub tabs, wiring
  const SUBS = ["plan", "targets", "pipeline", "tests", "evidence"];
  const tabs = Array.from(document.querySelectorAll("#proposals-view .subtab"));
  function setSub(name) {
    const sub = SUBS.includes(name) ? name : "plan";
    tabs.forEach((t) => {
      const on = t.getAttribute("data-sub") === sub;
      t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1;
    });
    SUBS.forEach((n) => { $(`#sub-prop-${n}`).hidden = n !== sub; });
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

  let built = false;
  function ensureBuilt() {
    if (built) return;
    built = true;
    buildPlan(); buildTargets(); buildPipeline(); buildTests(); buildEvidence();
    setSub(new URLSearchParams(location.hash.replace(/^#/, "")).get("sub"));
  }
  W.onShowProposals = ensureBuilt;
  if (!document.getElementById("proposals-view").hidden) ensureBuilt();
})();
