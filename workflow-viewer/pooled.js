/* Pooled study (pCR paper, Virtual biopsy): run list, design status and models. Used by configs.js (Configurations ->
   Pooled study runs) and proposals.js (Design status -> Pooled study / Pooled models).
   Runs, tiers, hours, gates, settings and open decisions are generated: window.CONFIG_SPACE.pooled (config_space.py).
   Hand-written here: papers, tasks and models, a mirror of docs/research/pooled-design.md (sections 1, 4 and 6),
   docs/acceptance.md 4o-4z and docs/article/README.md; keep them in step. No results: nothing pooled has run. */
(function () {
  "use strict";

  const W = window.WFV;
  if (!W) return;
  const esc = W.esc;
  const P = window.CONFIG_SPACE && window.CONFIG_SPACE.pooled;
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  const doc = (f, label) => `<a href="../${esc(f)}" target="_blank" rel="noopener"><code>${esc(label || f)}</code></a>`;
  const h1 = (n) => Number(n).toFixed(1);
  const table = (head, rows, cls) => `<div class="table-wrap"><table class="cx-table pp-table ${cls || ""}"><thead><tr>${head.map((h) =>
    (h[0] === "#" ? `<th class="num">${esc(h.slice(1))}</th>` : `<th>${esc(h)}</th>`)).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  const wrapRow = (cells) => `<tr>${cells.map((c) => `<td class="pp-wrap">${inline(c)}</td>`).join("")}</tr>`;
  const NOTHING_RUN = `<div class="banner pp-banner" role="note"><strong>No pooled result exists.</strong> Nothing of the pooled study has run on Helios
    or on real images yet. It was tested on synthetic data and with a fake Slurm only. All hours are estimates.</div>`;

  const TIERS = {
    gates: "Decide the backbone (G-init) and check the positive control (G-HR)",
    primary: "The primary questions of both papers, and the cheap comparators",
    secondary: "2D instead of 3D, TCGA, and the Duke-only comparison",
    optional: "Strict pCR definition and Duke box crops",
    deferred: "Pre-specified, but does not fit: refused until it fits",
  };
  const TARGET = { pcr_pooled: "pCR", pcr_pooled_strict: "pCR (strict)", tn_hr: "TN", hr_pos: "HR+", her2_pos: "HER2+", er_pos: "ER+", pr_pos: "PR+", subtype4_hr: "subtype", grade3: "grade 3" };
  const tname = (t) => TARGET[t] || t;
  const tierBadge = (t) => `<span class="badge pl-tier pl-tier-${esc(t)}">${esc(t)}</span>`;
  const code = (r) => r.file.split("_")[0];
  function design(r) {
    if (r.split === "final") return "all collections train, TCGA tests once";
    if (r.split === "per_run") return `5-fold CV inside ${r.groups.split("UCSF_SAGITTAL").join("UCSF-sagittal").replace(/,/g, " + ")}`;
    return "one collection left out in turn";
  }

  // ------------------------------------------------------------------ Configurations -> Pooled study runs
  W.buildPooledRuns = function (root) {
    if (!P) { root.innerHTML = "<p class=\"muted\">config-data.js has no pooled study. Run <code>python sync_data.py</code>.</p>"; return; }
    const names = Object.keys(TIERS).filter((t) => P.tiers[t]);
    const planned = names.filter((t) => t !== "deferred");
    const nRuns = (t) => P.runs.filter((r) => r.tier === t).length;
    root.innerHTML = `
      ${NOTHING_RUN}
      <p class="pp-list">${P.runs.length} run files in <code>configs/pooled/</code>. Hard limit for the whole pooled study: <strong>${P.limit} GPU-hours</strong>, including
        segmentation, embeddings, gates and reruns. The estimate assumes ${P.hours3d} h for one 3D training (one fold, one seed). The first gate run (G01) measures it,
        and every estimate then scales with the measured value.</p>
      <h3 class="rs-h">Budget by tier (estimates)</h3>
      ${table(["Tier", "What for", "#Run files", "#GPU trainings", "#CPU fits", "#GPU-h"], [
        ...planned.map((t) => `<tr><td>${tierBadge(t)}</td><td class="pp-wrap">${esc(TIERS[t])}</td><td class="num">${nRuns(t)}</td><td class="num">${P.tiers[t].trainings}</td><td class="num">${P.tiers[t].cpuFits}</td><td class="num">${h1(P.tiers[t].hours)}</td></tr>`),
        `<tr><td class="pp-wrap" colspan="5">Segmentation and embeddings (upper estimate, counted in full from the start)</td><td class="num">${h1(P.prep)}</td></tr>`,
        `<tr><td class="pp-wrap" colspan="5">Reserve for failed or repeated jobs</td><td class="num">${h1(P.reserve)}</td></tr>`,
        `<tr class="pl-total"><td class="pp-wrap" colspan="5">Planned (${h1(P.limit - P.planned)} GPU-h below the limit of ${P.limit})</td><td class="num">${h1(P.planned)}</td></tr>`,
        `<tr><td>${tierBadge("deferred")}</td><td class="pp-wrap">${esc(TIERS.deferred)}</td><td class="num">${nRuns("deferred")}</td><td class="num">${P.tiers.deferred.trainings}</td><td class="num">${P.tiers.deferred.cpuFits}</td><td class="num">${h1(P.tiers.deferred.hours)}</td></tr>`,
      ], "pl-num")}
      <h3 class="rs-h">Runs</h3>
      <div class="rs-filters">
        <label>Tier<select id="pl-f-tier"><option value="">All (${P.runs.length})</option>${names.map((t) => `<option value="${t}">${t} (${nRuns(t)})</option>`).join("")}</select></label>
        <label class="rs-grow">Search<input id="pl-f-q" type="search" placeholder="file, model, target, purpose"></label>
        <span id="pl-count" class="rs-note" aria-live="polite"></span>
      </div>
      <div id="pl-runs"></div>
      <p class="rs-note">One training can be evaluated on several outputs ("also evaluated"). R2 is the backbone that gate G-init chooses; R2-other is the one it does not choose. CPU runs use no GPU-hours.</p>
      <h3 class="rs-h">Deferred runs, in the order in which they should return</h3>
      <p class="rs-note">They return if G01 measures less than ${P.hours3d} h per training. While one is missing, its table row says "pending" and the q values stay provisional. Dropping it needs a change of the plan text before the plan is fixed.</p>
      ${table(["Runs", "Analysis", "#GPU-h (est.)", "Why it ranks here"], P.deferred.map((d) =>
        `<tr><td class="pp-wrap">${inline(d[0])}</td><td class="pp-wrap">${inline(d[1])}</td><td class="num">${esc(d[2])}</td><td class="pp-wrap">${inline(d[3])}</td></tr>`), "pl-num")}
      <h3 class="rs-h">Fixed settings of the main image model (R2)</h3>
      <p class="rs-note">Set before any pooled result is seen; none may be tuned on a held-out collection. All fields: Every option, "Only fields added for the pooled study".</p>
      ${table(["Setting", "Value", "Reason"], P.settings.map(wrapRow))}
      <p class="rs-note">Generated from ${doc("configs/pooled/README.md")}, <code>configs/pooled/*.conf</code> and <code>submit.sh --list</code>.</p>`;
    const state = { tier: "", q: "" };
    const update = () => {
      const q = state.q.toLowerCase();
      const rows = P.runs.filter((r) => (!state.tier || r.tier === state.tier)
        && (!q || [r.file, r.model, r.about, r.tier, design(r), ...r.target.map(tname), ...r.heads.map(tname)].join(" ").toLowerCase().includes(q)));
      root.querySelector("#pl-count").textContent = `${rows.length} of ${P.runs.length} runs`;
      root.querySelector("#pl-runs").innerHTML = table(["Run", "Tier", "Model", "Main target", "Also evaluated", "Design", "#Trainings", "#GPU-h (est.)", "Purpose"], rows.map((r) =>
        `<tr><td title="${esc(r.file)}"><code>${esc(code(r))}</code></td><td>${tierBadge(r.tier)}</td><td>${esc(r.model)}</td><td class="pp-wrap">${esc(r.target.map(tname).join(", "))}</td>
          <td class="pp-wrap">${esc(r.heads.map(tname).join(", ") || "—")}</td><td class="pp-wrap">${esc(design(r))}</td><td class="num">${r.trainings}</td>
          <td class="num">${r.kind === "cpu" ? "CPU" : h1(r.hours)}</td><td class="pp-wrap pp-notes">${esc(r.about)}</td></tr>`), "pl-num");
    };
    root.querySelector("#pl-f-tier").addEventListener("change", (e) => { state.tier = e.target.value; update(); });
    root.querySelector("#pl-f-q").addEventListener("input", (e) => { state.q = e.target.value; update(); });
    update();
  };

  // ------------------------------------------------------------------ Design status -> Pooled study
  // [task, what, commit, evidence section of docs/acceptance.md]
  const TASKS = [
    ["P1", "Pooled cohort: canonical patient keys, no duplicates, harmonised labels", "5f93c85", "4o"],
    ["P2", "Images and time-based contrast phases", "ac573f8", "4p"],
    ["P3", "Lesion segmentation, gate G-S, one mask manifest", "8ff4bbc", "4r"],
    ["P4", "Leave-one-collection-out splits", "0aa4b32", "4q"],
    ["P5", "Models, frozen features, seed ensemble, recalibration", "cfc4aa4, f081ecb, bd7c6b4", "4s–4u"],
    ["P6", "Tables and figures for both papers", "42b4ee2", "4v"],
    ["P7", "Run files, gates, plan guard, pipeline stage", "23526d3", "4w"],
    ["P7b", "One model for all targets, 400 GPU-h limit, treatment-arm check, TCGA mask commands", "f526eaf", "4z"],
    ["P8", "Tests across the tasks on a synthetic multi-collection release", "3d97507", "4y"],
    ["P9", "Documentation and Helios runbook", "ef3a183", "4x"],
    ["P10", "This viewer", "", ""],
  ];
  const NEXT = [
    "Get a CPU grant and a Synapse token. The MRI-CORE and MedicalNet weights are on Helios. Check the free scratch space.",
    "Prepare the images and phase records. Choose the coordinate convention of the TCGA masks on real images.",
    "Segmentation and gate G-S, then the frozen features.",
    "Gate run G01: measure the GPU time and enter it. Then G02, and gates G-init and G-HR.",
    "Settle the open decisions, fix the analysis plan and commit it.",
    "Study runs: primary, secondary, optional; deferred runs only if they fit.",
    "TCGA, once, as the last step. Then the tables and figures.",
  ];
  const PAPERS = [
    ["pCR paper (paper A)", "Does pre-treatment DCE-MRI add to receptor status for predicting pCR at a new site?", "pCR (no invasive tumour left in breast and nodes: ypT0/is ypN0)",
      "Held-out I-SPY2: image + receptors + age (F) against receptors + age alone (T0), difference in AUC", "Radiology: Artificial Intelligence, then European Radiology"],
    ["Virtual biopsy (paper B)", "Can pre-treatment DCE-MRI predict receptor status and subtype at a new site, without tissue? It should complement a biopsy, not replace it.", "Triple-negative against the rest",
      "Held-out I-SPY2: AUC of the image model (R2) against 0.5", "European Radiology"],
  ];

  W.buildPooledStatus = function (root) {
    const open = P ? P.decisions.filter((d) => !/decided \d{4}/.test(d[1])) : [];
    const settled = P ? P.decisions.filter((d) => /decided \d{4}/.test(d[1])) : [];
    root.innerHTML = `
      ${NOTHING_RUN}
      <div class="rs-intro">
        <p><strong>State 2026-12-24:</strong> tasks P1–P10 and P7b are built. The analysis plan is <strong>${!P || P.planDraft ? "still a draft" : "fixed"}</strong>, no gate has been evaluated,
          and ${open.length} decisions are open. Data preparation is blocked until there is a CPU grant. The study runs cannot start before the gates have passed and the plan is fixed and committed.</p>
        <p class="rs-note">The Oncotype study is separate: its plan and the frozen v1 results do not change. The full campaign v2 is switched off (2026-12-24). The Virtual biopsy paper reports Oncotype from two new runs (B1 and A1), whatever they show, never from v1.
          Design ${doc("docs/research/pooled-design.md")} · steps ${doc("docs/pooled-runbook.md")} · plan ${doc("docs/article/analysis-plan-pooled.md")}</p>
      </div>
      <div class="pl-two">${PAPERS.map((p) => `<section class="rs-slot"><h3>${esc(p[0])}</h3><p>${esc(p[1])}</p>
        <dl class="ds-facts"><dt>Primary endpoint</dt><dd>${esc(p[2])}</dd><dt>Primary test</dt><dd>${esc(p[3])}</dd><dt>Journal</dt><dd>${esc(p[4])}</dd></dl></section>`).join("")}</div>
      <h3 class="rs-h">Open decisions before the plan is fixed</h3>
      ${P ? table(["No.", "Decision", "Now in the code", "Recommendation in the documents"], open.map((d) => wrapRow([d[0], d[1], d[2], d[4]]))) : ""}
      <p class="rs-note">Settled: ${settled.map((d) => inline(d[1].replace(/\s*\(\*\*decided.*$/, "").replace(/\*\*/g, ""))).join("; ")}. Why each one matters: ${doc("docs/pooled-runbook.md", "docs/pooled-runbook.md §6")}.</p>
      <h3 class="rs-h">Gates and plan guard (none evaluated yet)</h3>
      ${P ? table(["Gate", "Passes when", "If it passes", "If not"], [...P.gates.map(wrapRow),
        wrapRow(["**Plan guard**", "the plan no longer says DRAFT, starts with `Fixed on <date>`, has no `[to fill` and is committed", "study runs may start", "every run except the gate runs waits. TCGA also needs `POOLED_FINAL=1`"])]) : ""}
      <h3 class="rs-h">Next steps</h3>
      <ol class="pp-list">${NEXT.map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
      <h3 class="rs-h">Tasks</h3>
      <p class="rs-note">"Built" means implemented and tested on synthetic data, not run on the cluster.</p>
      ${table(["Task", "What", "State", "Commit", "Checked in"], TASKS.map((t) => `<tr><td>${t[0]}</td><td class="pp-wrap">${esc(t[1])}</td><td><span class="badge pp-done">built</span></td>
        <td>${t[2] ? t[2].split(", ").map((c) => `<code>${esc(c)}</code>`).join(" ") : "—"}</td><td>${t[3] ? `acceptance.md §${esc(t[3])}` : "—"}</td></tr>`))}
      <h3 class="rs-h">Not built</h3>
      <ul class="pp-list">
        <li>The treatment arm as an input of the pooled models. Built instead: a side analysis inside I-SPY2 (T0 with and without the arm).</li>
        <li>The choice of the coordinate convention for the TCGA masks. The commands exist; the choice needs the real images.</li>
        <li>Slice thickness outside Duke in Table 1.</li>
        <li>Running the MAMA-MIA nnU-Net itself. Only its published masks are compared.</li>
      </ul>`;
  };

  // ------------------------------------------------------------------ Design status -> Pooled models
  // [id, what it is, question, paper, run model ids or run codes]
  const MODELS = [
    ["R2", "**Main image model.** 3D CNN on a 96 mm cube around the lesion with four channels (before, early, late, enhancement). One output per target. Mean of five seeds", "Primary image model of both papers", "both", "=R2"],
    ["R2-scratch / R2-pre", "R2 as DenseNet121 without pretraining, or as ResNet18 with MedicalNet weights. Gate G-init chooses one as R2", "Does 3D pretraining help?", "both", "=R2-scratch,R2-pre,R2-other"],
    ["R2-2D", "The same network on the largest lesion slice and its two neighbours", "Does 3D help?", "both", "=R2-2D"],
    ["R2-seg", "R2 that also learns to outline the lesion", "Does attending to the tumour help?", "both", "=R2-seg"],
    ["R1", "Logistic regression on frozen MRI-CORE features. Also trained on one collection only", "Key secondary: a foundation model without further training. Does pooling help?", "both", "=R1"],
    ["R1-mt", "Small network on the same frozen features, one output per target", "Do several targets help on frozen features?", "both", "=R1-mt"],
    ["R3", "MRI-CORE trained further with adapters on eight lesion slices. Needs gate G-R3", "Does further training of the foundation model help?", "both", "=R3"],
    ["RAD", "Logistic regression on PyRadiomics shape and texture features", "Deep learning against classical radiomics", "both", "=RAD"],
    ["T0", "Logistic regression on HR, HER2 and age. No image", "The baseline that the image must improve on", "pCR paper", "P01,P05"],
    ["AGE", "Logistic regression on age. No image", "The only clinical variable that all collections share", "Virtual biopsy", "P02"],
    ["F, RAD+T0", "Fusion: weighted mean of the image (or radiomics) and T0 probabilities. The weight comes from inner patients", "Primary test of the pCR paper: does the image add to receptors?", "pCR paper", "P01,P05"],
    ["AGE+R2", "Fusion of R2 and AGE", "Does the image add to age?", "Virtual biopsy", "P02"],
  ];
  const UNUSED = [
    ["Juno (NKI-AI)", "3D model pretrained on 27,732 breast MRI exams. **Decided 2026-12-23: not used.** Its authors already tested it on MAMA-MIA and Duke, the same patients, with AUCs of about 0.45–0.59 for HER2, HR, TN and grade across all compared encoders (published values taken from a summary; check the paper's tables before citing). The weights are for non-commercial use only (CC BY-NC 4.0). The published result is cited in the discussion instead."],
    ["Pillar-0", "General 3D medical model. The related pCR work needs several scans over time; we use the baseline scan only. Licence not checked."],
    ["2D natural-image or CT-only models", "No MRI pretraining, or no advantage over MRI-CORE."],
  ];

  W.buildPooledModels = function (root) {
    const runsOf = (spec) => {
      if (!P) return "";
      const list = spec[0] === "=" ? P.runs.filter((r) => spec.slice(1).split(",").includes(r.model)) : P.runs.filter((r) => spec.split(",").includes(code(r)));
      return list.map((r) => `<code title="${esc(r.tier)}">${esc(code(r))}</code>${r.tier === "deferred" ? "*" : ""}`).join(" ");
    };
    const multi = P ? P.runs.filter((r) => r.heads.length) : [];
    root.innerHTML = `
      ${NOTHING_RUN}
      ${table(["Model", "What it is", "Question it answers", "Paper", "Runs (* deferred)"], MODELS.map((m) =>
        `<tr><td class="pp-wrap"><strong>${esc(m[0])}</strong></td><td class="pp-wrap">${inline(m[1])}</td><td class="pp-wrap">${esc(m[2])}</td><td>${esc(m[3])}</td><td class="pp-wrap">${runsOf(m[4])}</td></tr>`))}
      <h3 class="rs-h">One model for all targets</h3>
      <p class="pp-list">One training has one output (head) per target, and a patient teaches only the outputs for which a label exists. The run on triple-negative status therefore also gives HR, HER2, ER, PR and subtype, without a training of their own.
        Its best epoch is chosen on triple-negative status, which can cost the other outputs some performance. Each output has its own threshold, recalibration and fusion weight. pCR keeps its own training, because it is the primary endpoint of the pCR paper.</p>
      ${table(["Run", "Model", "Best epoch chosen on", "Outputs evaluated as well"], multi.map((r) =>
        `<tr><td><code>${esc(r.file.replace(/\.conf$/, ""))}</code></td><td>${esc(r.model)}</td><td>${esc(r.target.map(tname).join(", "))}</td><td class="pp-wrap">${esc(r.heads.map(tname).join(", "))}</td></tr>`))}
      <h3 class="rs-h">Considered and not used</h3>
      ${table(["Model", "Why not"], UNUSED.map((u) => `<tr><td class="pp-wrap"><strong>${esc(u[0])}</strong></td><td>${`<div class="pl-long">${inline(u[1])}</div>`}</td></tr>`))}
      <p class="rs-note">MRI-CORE is used three times: for the lesion masks, for the frozen features of R1 and R1-mt, and for R3. Source: ${doc("docs/research/pooled-design.md", "docs/research/pooled-design.md §4")}.</p>`;
  };
})();
