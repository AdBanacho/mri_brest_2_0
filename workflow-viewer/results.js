/* Results view: every evaluation of the screening campaign, and the manuscript tables and figures.
   Data: window.CAMPAIGN_RESULTS (results-data.js, written by results_data.py from runs/campaign). */
(function () {
  "use strict";

  const W = window.WFV;
  if (!W) return;
  const R = window.CAMPAIGN_RESULTS;
  const CS = window.CONFIG_SPACE;
  const esc = W.esc;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const BRANCHES = ["fusion", "image", "tabular"];
  const BRANCH_NAME = { fusion: "Fused", image: "MRI", tabular: "Tabular" };
  // Pre-specified in docs/article/analysis-plan.md and configs/campaign/base.conf (B1_SEL, A1_SEL).
  const REFERENCE = { experiment_id: "B01_models", mri_model: "densenet121", fusion_alpha: "0.5" };
  const COMPARATOR = { experiment_id: "A01_tabular_clinical", feature_model: "xgboost", fusion_alpha: "0.5" };

  // ------------------------------------------------------------------ helpers
  const f3 = (x) => (x == null ? "–" : x.toFixed(3));
  const pct = (x) => (x == null ? "–" : (100 * x).toFixed(1) + "%");
  function inline(s) {
    return esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<em>$2</em>")
      .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  }
  /** Small Markdown renderer for the generated reports and tables: headings, pipe tables, lists, paragraphs. */
  function md(text) {
    const lines = String(text || "").replace(/\r/g, "").split("\n");
    const out = [];
    let i = 0;
    const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    while (i < lines.length) {
      const l = lines[i];
      if (!l.trim()) { i++; continue; }
      let m;
      if ((m = /^(#{1,6})\s+(.*)$/.exec(l))) {
        const n = Math.min(6, m[1].length + 2);
        out.push(`<h${n}>${inline(m[2])}</h${n}>`); i++; continue;
      }
      if (/^\s*\|/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        const head = cells(l);
        const aligns = cells(lines[i + 1]).map((c) => (/^-+:$/.test(c) ? "right" : /^:-+:$/.test(c) ? "center" : ""));
        i += 2;
        const body = [];
        while (i < lines.length && /^\s*\|/.test(lines[i])) body.push(cells(lines[i++]));
        const al = (k) => (aligns[k] ? ` style="text-align:${aligns[k]}"` : "");
        out.push(`<div class="table-wrap"><table class="cx-table rs-md-table"><thead><tr>${head.map((h, k) => `<th${al(k)}>${inline(h)}</th>`).join("")}</tr></thead><tbody>` +
          body.map((r) => `<tr>${r.map((c, k) => `<td${al(k)}>${inline(c)}</td>`).join("")}</tr>`).join("") + "</tbody></table></div>");
        continue;
      }
      if (/^\s*([-*]|\d+\.)\s+/.test(l)) {
        const ordered = /^\s*\d+\./.test(l);
        const items = [];
        while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
          let item = lines[i++].replace(/^\s*([-*]|\d+\.)\s+/, "");
          while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*([-*]|\d+\.)\s+/.test(lines[i])) item += " " + lines[i++].trim();
          items.push(`<li>${inline(item)}</li>`);
        }
        out.push(ordered ? `<ol>${items.join("")}</ol>` : `<ul>${items.join("")}</ul>`);
        continue;
      }
      if (/^```/.test(l)) {
        const buf = []; i++;
        while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
        i++;
        out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`);
        continue;
      }
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|\s*\||```|\s*([-*]|\d+\.)\s+)/.test(lines[i])) para.push(lines[i++].trim());
      if (!para.length) para.push(lines[i++].trim());
      out.push(`<p>${inline(para.join(" "))}</p>`);
    }
    return out.join("\n");
  }
  function matchesSel(e, sel) {
    return Object.keys(sel).every((k) => (k === "experiment_id" ? e.experiment_id : e.settings[k]) === sel[k]);
  }

  // ------------------------------------------------------------------ data
  const evals = R ? R.evaluations : [];
  const byRunFile = new Map();
  evals.forEach((e) => {
    if (!byRunFile.has(e.experiment_id)) byRunFile.set(e.experiment_id, []);
    byRunFile.get(e.experiment_id).push(e);
  });
  // settings that vary within a run file (the run file's own axes), plus fusion_alpha everywhere
  const ownKeys = new Map();
  byRunFile.forEach((list, id) => {
    const keys = (R ? R.varyKeys : []).filter((k) => k !== "fusion_alpha" && new Set(list.map((e) => e.settings[k])).size > 1);
    ownKeys.set(id, keys);
  });
  evals.forEach((e) => {
    e.isRef = matchesSel(e, REFERENCE);
    e.isCmp = matchesSel(e, COMPARATOR);
    e.alpha = e.settings.fusion_alpha != null ? Number(e.settings.fusion_alpha) : null;
    e.variant = (ownKeys.get(e.experiment_id) || []).map((k) => `${k}=${e.settings[k]}`).join(", ");
  });
  // expected work per run file, from the controller expansion of configs/campaign/*.conf (config-data.js)
  const expected = new Map();
  if (CS) CS.shipped.filter((f) => /configs\/campaign\//.test(f.file)).forEach((f) => {
    const id = f.file.replace(/^.*\//, "").replace(/\.conf$/, "");
    expected.set(id, { train: f.trainTasks, validate: f.validateTasks, file: f.file });
  });
  const runFiles = Array.from(new Set([...expected.keys(), ...byRunFile.keys()])).sort();

  const state = { sub: "all", runFile: "", alpha: "", label: "", query: "", stat: "pooled", sort: "run", dir: 1, detail: null };
  let built = false;

  function metric(e, branch, name) {
    const m = e.metrics[branch] && e.metrics[branch][name];
    return m ? m[state.stat] : null;
  }
  function primaryOf(e) { return e.primary || (e.metrics.fusion ? "fusion" : Object.keys(e.metrics)[0]); }

  // ------------------------------------------------------------------ all results
  const COLUMNS = [
    { key: "run", label: "Run file", get: (e) => e.experiment_id + " " + e.variant + " " + String(e.alpha).padStart(5) },
    { key: "alpha", label: "α", num: true, get: (e) => e.alpha },
    { key: "primary", label: "Primary", get: (e) => primaryOf(e) },
    { key: "auc_primary", label: "AUC (primary)", num: true, get: (e) => metric(e, primaryOf(e), "auc_roc") },
    { key: "auc_fusion", label: "AUC fused", num: true, get: (e) => metric(e, "fusion", "auc_roc") },
    { key: "auc_image", label: "AUC MRI", num: true, get: (e) => metric(e, "image", "auc_roc") },
    { key: "auc_tabular", label: "AUC tabular", num: true, get: (e) => metric(e, "tabular", "auc_roc") },
    { key: "bacc", label: "Bal. acc.", num: true, get: (e) => metric(e, primaryOf(e), "balanced_accuracy") },
    { key: "sens", label: "Sens.", num: true, get: (e) => metric(e, primaryOf(e), "sensitivity") },
    { key: "spec", label: "Spec.", num: true, get: (e) => metric(e, primaryOf(e), "specificity") },
    { key: "folds", label: "Folds", num: true, get: (e) => e.folds.length },
  ];

  function filtered() {
    const q = state.query.trim().toLowerCase();
    return evals.filter((e) =>
      (!state.runFile || e.experiment_id === state.runFile) &&
      (!state.alpha || String(e.alpha) === state.alpha) &&
      (!state.label || e.label_scheme === state.label) &&
      (!q || (e.run_id + " " + e.experiment_id + " " + JSON.stringify(e.settings)).toLowerCase().includes(q)));
  }
  function sorted(list) {
    const col = COLUMNS.find((c) => c.key === state.sort) || COLUMNS[0];
    return list.slice().sort((a, b) => {
      const x = col.get(a), y = col.get(b);
      if (x == null && y == null) return 0;
      if (x == null) return 1;
      if (y == null) return -1;
      return (col.num ? x - y : String(x).localeCompare(String(y))) * state.dir;
    });
  }

  function buildAll() {
    const root = $("#sub-results-all");
    if (!R) {
      root.innerHTML = noData();
      return;
    }
    const totalExpected = [...expected.values()].reduce((s, x) => s + x.validate, 0);
    const trainings = new Set(evals.map((e) => e.train_id)).size;
    const totalTrain = [...expected.values()].reduce((s, x) => s + x.train, 0);
    const alphas = Array.from(new Set(evals.map((e) => e.alpha))).filter((a) => a != null).sort((a, b) => a - b);
    const labels = Array.from(new Set(evals.map((e) => e.label_scheme))).sort();
    root.innerHTML = `
      <div class="rs-intro">
        <p class="rs-note">Oncotype campaign only. The pooled study (pCR paper, Virtual biopsy) has not run, so it has no results here.</p>
        <p><strong>${evals.length}</strong> evaluations from <strong>${trainings}</strong> trainings${totalExpected ? ` of the ${totalExpected} evaluations / ${totalTrain} trainings the campaign expands to` : ""}.
          Collected ${esc(R.generatedAt)} from <code>${esc(R.campaign)}</code>. Re-run <code>python3 results_data.py</code> in <code>workflow-viewer/</code> as jobs finish.</p>
        <p class="rs-note">Metrics are on outer-fold (held-out) patients. <strong>Pooled</strong> = computed once over all out-of-fold predictions;
          <strong>mean</strong> = average of the per-fold values (hover a cell for mean ± SD). The pre-specified reference is
          <span class="badge rs-ref">REF</span> B1 (DenseNet121) at α = 0.5 and the primary comparator <span class="badge rs-cmp">A1</span> clinical-only XGBoost
          (<code>docs/article/analysis-plan.md</code>). Sorting by AUC to pick a "best" configuration makes its AUC optimistic.</p>
      </div>
      <h2 class="rs-h">Progress by run file</h2>
      <div class="table-wrap"><table class="cx-table rs-progress">
        <thead><tr><th>Run file</th><th>Trainings</th><th>Evaluations</th><th class="rs-barcol">Done</th><th>Distinguishing settings</th></tr></thead>
        <tbody>${runFiles.map((id) => {
          const list = byRunFile.get(id) || [];
          const ex = expected.get(id);
          const done = list.filter((e) => e.complete).length;
          const frac = ex && ex.validate ? Math.min(1, done / ex.validate) : list.length ? 1 : 0;
          const tr = new Set(list.map((e) => e.train_id)).size;
          return `<tr><td><button type="button" class="linklike" data-runfile="${esc(id)}">${esc(id)}</button></td>
            <td class="num">${tr}${ex ? " / " + ex.train : ""}</td>
            <td class="num">${done}${ex ? " / " + ex.validate : ""}</td>
            <td><span class="rs-bar" title="${Math.round(frac * 100)}%"><span style="width:${(frac * 100).toFixed(0)}%"></span></span></td>
            <td class="muted">${esc((ownKeys.get(id) || []).join(", ") || (list.length ? "single configuration" : "not started"))}</td></tr>`;
        }).join("")}</tbody></table></div>

      <h2 class="rs-h">All evaluations</h2>
      <div class="rs-filters">
        <label>Run file <select id="rs-f-run"><option value="">All</option>${runFiles.map((id) => `<option>${esc(id)}</option>`).join("")}</select></label>
        <label>α <select id="rs-f-alpha"><option value="">All</option>${alphas.map((a) => `<option>${a}</option>`).join("")}</select></label>
        <label>Label <select id="rs-f-label"><option value="">All</option>${labels.map((l) => `<option>${esc(l)}</option>`).join("")}</select></label>
        <label>Statistic <select id="rs-f-stat"><option value="pooled">Pooled</option><option value="mean">Mean of folds</option></select></label>
        <label class="rs-grow">Search <input type="search" id="rs-f-q" placeholder="run id, setting, value…"></label>
        <button type="button" class="btn ghost" id="rs-csv">Download CSV</button>
      </div>
      <p id="rs-count" class="muted" aria-live="polite"></p>
      <div class="table-wrap"><table class="cx-table rs-table" id="rs-table"></table></div>
      <div id="rs-detail"></div>
      ${summaryHtml()}`;

    root.querySelectorAll("[data-runfile]").forEach((b) => b.addEventListener("click", () => {
      state.runFile = b.getAttribute("data-runfile"); $("#rs-f-run").value = state.runFile; renderTable();
      $("#rs-table").scrollIntoView({ block: "start", behavior: "smooth" });
    }));
    const bind = (id, key) => $(id).addEventListener(id === "#rs-f-q" ? "input" : "change", (ev) => { state[key] = ev.target.value; renderTable(); });
    bind("#rs-f-run", "runFile"); bind("#rs-f-alpha", "alpha"); bind("#rs-f-label", "label"); bind("#rs-f-stat", "stat"); bind("#rs-f-q", "query");
    $("#rs-csv").addEventListener("click", downloadCsv);
    renderTable();
  }

  function renderTable() {
    const list = sorted(filtered());
    $("#rs-count").textContent = `${list.length} of ${evals.length} evaluations shown`;
    const th = COLUMNS.map((c) => {
      const s = state.sort === c.key ? (state.dir > 0 ? "ascending" : "descending") : "none";
      return `<th aria-sort="${s}"${c.num ? ' class="num"' : ""}><button type="button" class="rs-sort" data-sort="${c.key}">${esc(c.label)}${s === "none" ? "" : s === "ascending" ? " ▲" : " ▼"}</button></th>`;
    }).join("");
    const cell = (e, branch, name) => {
      const m = e.metrics[branch] && e.metrics[branch][name];
      if (!m) return '<td class="num muted">–</td>';
      const v = m[state.stat];
      const tip = `pooled ${f3(m.pooled)} · mean ${f3(m.mean)} ± ${f3(m.std)}`;
      return `<td class="num" title="${tip}">${f3(v)}</td>`;
    };
    $("#rs-table").innerHTML = `<thead><tr>${th}</tr></thead><tbody>${list.map((e) => {
      const p = primaryOf(e);
      return `<tr data-run="${esc(e.run_id)}" class="${state.detail === e.run_id ? "sel" : ""}${e.complete ? "" : " rs-incomplete"}" tabindex="0">
        <td><strong>${esc(e.experiment_id || "?")}</strong>${e.isRef ? ' <span class="badge rs-ref">REF</span>' : ""}${e.isCmp ? ' <span class="badge rs-cmp">A1</span>' : ""}${e.complete ? "" : ' <span class="badge id">incomplete</span>'}
          ${e.variant ? `<span class="bl">${esc(e.variant)}</span>` : ""}</td>
        <td class="num">${e.alpha == null ? "–" : e.alpha}</td>
        <td>${esc(BRANCH_NAME[p] || p)}</td>
        ${cell(e, p, "auc_roc").replace('class="num"', 'class="num rs-strong"')}
        ${cell(e, "fusion", "auc_roc")}${cell(e, "image", "auc_roc")}${cell(e, "tabular", "auc_roc")}
        ${cell(e, p, "balanced_accuracy")}${cell(e, p, "sensitivity")}${cell(e, p, "specificity")}
        <td class="num">${e.folds.length}</td></tr>`;
    }).join("")}</tbody>`;
    $("#rs-table").querySelectorAll(".rs-sort").forEach((b) => b.addEventListener("click", () => {
      const k = b.getAttribute("data-sort");
      if (state.sort === k) state.dir = -state.dir; else { state.sort = k; state.dir = COLUMNS.find((c) => c.key === k).num ? -1 : 1; }
      renderTable();
    }));
    $("#rs-table").querySelectorAll("tbody tr").forEach((tr) => {
      const open = () => openDetail(tr.getAttribute("data-run"));
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } });
    });
  }

  function openDetail(runId) {
    state.detail = runId;
    const e = evals.find((x) => x.run_id === runId);
    const box = $("#rs-detail");
    if (!e) { box.innerHTML = ""; return; }
    $("#rs-table").querySelectorAll("tbody tr").forEach((tr) => tr.classList.toggle("sel", tr.getAttribute("data-run") === runId));
    const branches = BRANCHES.filter((b) => e.metrics[b]);
    const metricNames = [["auc_roc", "ROC AUC", f3], ["balanced_accuracy", "Balanced accuracy", pct], ["sensitivity", "Sensitivity", pct],
      ["specificity", "Specificity", pct], ["accuracy", "Accuracy", pct]];
    const settings = Object.keys(e.settings).map((k) => `<dt>${esc(k)}</dt><dd><code>${esc(e.settings[k])}</code></dd>`).join("");
    box.innerHTML = `<div class="cx-detail">
      <div class="cx-detail-head"><h3 tabindex="-1">${esc(e.experiment_id)}${e.variant ? " · " + esc(e.variant) : ""} · α = ${e.alpha}</h3>
        <button type="button" class="btn ghost" id="rs-close">Close</button></div>
      <p class="muted"><code>${esc(e.run_id)}</code> · primary branch ${esc(BRANCH_NAME[primaryOf(e)] || primaryOf(e))} · ${esc(e.label_scheme)} ·
        ${e.complete ? "complete" : "<strong>incomplete</strong>"} · folder <code>${esc(e.dir)}</code></p>
      <h4>Metrics (outer folds)</h4>
      <div class="table-wrap"><table class="cx-table"><thead><tr><th>Metric</th>${branches.map((b) => `<th class="num">${BRANCH_NAME[b]}${b === primaryOf(e) ? " (primary)" : ""}</th>`).join("")}</tr></thead>
        <tbody>${metricNames.map(([k, label, fmt]) => `<tr><td>${label}</td>${branches.map((b) => {
          const m = e.metrics[b][k];
          return m ? `<td class="num">${fmt(m.pooled)} <span class="muted">· ${fmt(m.mean)} ± ${fmt(m.std)}</span></td>` : '<td class="num">–</td>';
        }).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="bl">Each cell: pooled · mean ± SD over folds.</p>
      <h4>Per fold (ROC AUC)</h4>
      <div class="table-wrap"><table class="cx-table"><thead><tr><th>Fold</th><th class="num">Evaluated</th>${branches.map((b) => `<th class="num">${BRANCH_NAME[b]}</th>`).join("")}</tr></thead>
        <tbody>${e.folds.map((fr) => `<tr><td>${esc(fr.fold)}</td><td class="num">${fr.n == null ? "–" : fr.n}</td>${branches.map((b) => `<td class="num">${fr[b] ? f3(fr[b].auc_roc) : "–"}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      ${e.images.length ? `<h4>Plots from validate</h4><div class="rs-thumbs">${e.images.map((src) => `<figure><img loading="lazy" src="${esc(src)}" alt="${esc(src.replace(/^.*\//, ""))}" onerror="this.closest('figure').classList.add('rs-missing')"><figcaption>${esc(src.replace(/^.*\//, ""))}</figcaption></figure>`).join("")}</div>
        <p class="bl">Linked from the run folder: they show when the page is opened inside the checkout that holds <code>runs/</code>.</p>` : ""}
      <h4>Settings that vary across the campaign</h4><dl class="kv">${settings}</dl>
      ${e.report ? `<details class="rs-report"><summary>validation_report.md</summary><div class="rs-md">${md(e.report)}</div></details>` : ""}
    </div>`;
    $("#rs-close").addEventListener("click", () => { state.detail = null; box.innerHTML = ""; renderTable(); });
    box.querySelector("h3").focus({ preventScroll: true });
    box.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  function downloadCsv() {
    const list = sorted(filtered());
    const keys = R.varyKeys;
    const head = ["run_id", "experiment_id", "complete", "primary", "label_scheme", ...keys];
    BRANCHES.forEach((b) => ["auc_roc", "balanced_accuracy", "sensitivity", "specificity", "accuracy"].forEach((m) =>
      ["pooled", "mean", "std"].forEach((s) => head.push(`${b}_${m}_${s}`))));
    const q = (v) => (v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
    const rows = list.map((e) => {
      const r = [e.run_id, e.experiment_id, e.complete, primaryOf(e), e.label_scheme, ...keys.map((k) => e.settings[k])];
      BRANCHES.forEach((b) => ["auc_roc", "balanced_accuracy", "sensitivity", "specificity", "accuracy"].forEach((m) =>
        ["pooled", "mean", "std"].forEach((s) => r.push(e.metrics[b] && e.metrics[b][m] ? e.metrics[b][m][s] : null))));
      return r.map(q).join(",");
    });
    const blob = new Blob([[head.join(","), ...rows].join("\n") + "\n"], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "campaign_results.csv"; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function summaryHtml() {
    const S = R.summary;
    if (!S) return `<h2 class="rs-h">Campaign summary</h2><p class="muted">Not written yet: the campaign's summarize job writes
      <code>runs/campaign/summary/</code> after every validation has finished.</p>`;
    const imgs = Object.keys(S.images).map((k) => figureHtml(S.images[k], k)).join("");
    const cols = S.ranked_columns;
    const show = ["rank", "run_id", "experiment_id", "primary_branch", "primary_auc_roc", "primary_balanced_accuracy"].filter((c) => cols.includes(c));
    const idx = (show.length >= 3 ? show : cols.slice(0, 8)).map((c) => cols.indexOf(c));
    return `<h2 class="rs-h">Campaign summary (summarize job)</h2>
      <p class="muted">From <code>${esc(S.dir)}</code>. Ranked by the summarize job; see the note above about choosing by rank.</p>
      ${imgs ? `<div class="rs-figs">${imgs}</div>` : ""}
      ${S.ranked.length ? `<details class="rs-report"><summary>ranked_configurations.csv (${S.ranked.length} rows)</summary><div class="table-wrap"><table class="cx-table">
        <thead><tr>${idx.map((i) => `<th>${esc(cols[i])}</th>`).join("")}</tr></thead>
        <tbody>${S.ranked.map((r) => `<tr>${idx.map((i) => `<td>${esc(r[i])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>` : ""}
      ${S.report ? `<details class="rs-report"><summary>validation_report.md (summary)</summary><div class="rs-md">${md(S.report)}</div></details>` : ""}`;
  }

  // ------------------------------------------------------------------ paper
  // Manuscript slots: docs/article/figures-and-tables.md (Eur Radiol: ≤ 5 tables, ≤ 6 figures).
  const SLOTS = [
    { group: "Main manuscript", id: "fig1", title: "Figure 1 · Flowchart", figs: ["fig1_flowchart"], tables: ["flowchart_counts"],
      what: "Source → exclusions by reason → cohort → analysed, in patients and studies, with the RS class of excluded patients." },
    { group: "Main manuscript", id: "fig2", title: "Figure 2 · Pipeline overview", manualFigs: ["fig2_pipeline"],
      manual: "Not drawn yet: run python docs/article/figures/make_fig2.py, then python3 results_data.py.",
      note: "Drawn by docs/article/figures/make_fig2.py. Panel b is a SYNTHETIC phantom until the script is run with a Duke case (--phases, --box, --patient, --predictions) where the images are.",
      what: "Pipeline overview with an example case." },
    { group: "Main manuscript", id: "fig3", title: "Figure 3 · ROC curves", figs: ["fig3_roc_"], prefix: true,
      what: "ROC of the clinical, MRI and fused models with pointwise 95% bootstrap bands and the pre-specified operating point." },
    { group: "Main manuscript", id: "fig4", title: "Figure 4 · Calibration and decision curve", figs: ["fig4_calibration_dca_"], prefix: true,
      what: "(a) Calibration with quantile bins, Wilson CIs and logistic recalibration; (b) decision curve against treat all / treat none." },
    { group: "Main manuscript", id: "t1", title: "Table 1 · Patient characteristics", tables: ["table1_patient_characteristics"],
      what: "One row per patient by RS group. Duke workbook codes must be translated before submission." },
    { group: "Main manuscript", id: "t2", title: "Table 2 · Discrimination and calibration", tables: ["table2_discrimination"],
      what: "AUC, sensitivity, specificity, PPV, NPV at the per-fold threshold, Brier, calibration intercept and slope." },
    { group: "Main manuscript", id: "t3", title: "Table 3 · Rule-out (who could skip the assay)", tables: ["table3_rule_out"],
      what: "Specificity, NPV, % classified low risk and missed high-risk patients at 90/95% target sensitivity." },
    { group: "Main manuscript", id: "t4", title: "Table 4 · Model comparisons", tables: ["table4_model_comparisons"],
      what: "Pre-specified primary comparison (B1 fused vs A1 clinical-only), then secondary comparisons with BH-FDR q." },
    { group: "Main manuscript", id: "t5", title: "Table 5 · Comparison with prior studies", manualTables: ["table5_prior_studies"],
      manual: "Not written yet: docs/article/tables/table5_prior_studies.md (from docs/article/related-work.md).",
      note: "Written by hand from docs/article/related-work.md. Rows marked † come from abstracts or a search summary: check them against the full text before submission.",
      what: "Prior MRI–Oncotype studies." },
    { group: "Electronic supplementary material", id: "s1", title: "Table S1 · All configurations", tables: ["tableS1_configurations"],
      what: "Every distinct model, ΔAUC vs the reference with FDR over the whole table." },
    { group: "Electronic supplementary material", id: "s2", title: "Table S2 + Fig. S1 · Fusion weight α", tables: ["tableS2_fusion_weight"], figs: ["figS1_fusion_weight"],
      what: "AUC across α = 0…1: where the signal comes from. Never used to pick α." },
    { group: "Electronic supplementary material", id: "fs2", title: "Fig. S2 / S3 · Forest plots", figs: ["figS2_forest_image", "figS3_forest_tabular"],
      what: "All MRI and all tabular configurations, the reference as a diamond." },
    { group: "Electronic supplementary material", id: "s3", title: "Table S3 · Data partitions per fold", tables: ["tableS3_folds"],
      what: "Rows per role and fold, events, per-fold AUC and thresholds (CLAIM)." },
  ];

  function figureHtml(item, name, files) {
    const links = files ? Object.keys(files).filter((x) => x !== "png").map((x) => `<a href="${esc(files[x])}" target="_blank" rel="noopener">${esc(x.toUpperCase())}</a>`).join(" · ") : "";
    return `<figure class="rs-fig"><button type="button" class="rs-zoom" aria-label="Enlarge ${esc(name)}"><img loading="lazy" src="${esc(item.src)}" alt="${esc(name)}"
      onerror="this.closest('figure').classList.add('rs-missing')"></button>
      <figcaption><code>${esc(name)}</code>${links ? " · " + links : ""}</figcaption></figure>`;
  }

  function buildPaper() {
    const root = $("#sub-results-paper");
    const P = R && R.paper;
    const used = new Set();
    const tableNames = P ? Object.keys(P.tables) : [];
    const figNames = P ? Object.keys(P.figures) : [];
    const M = (R && R.manual) || { dir: "docs/article", tables: {}, figures: {} };
    const tableMd = (t) => (M.tables[t] || (P && P.tables[t]) || {}).md || "";
    const tableHtml = (t, tab, dir) => `<div class="rs-md rs-tbl">${md(tab.md)}</div>
          <p class="bl"><code>${esc(dir ? dir + "/" : "")}tables/${esc(t)}.md</code>${tab.csv ? ` · <a href="${esc(tab.csv)}" target="_blank" rel="noopener">CSV</a>` : ""}
          · <button type="button" class="linklike" data-copy="${esc(t)}">Copy Markdown</button></p>`;
    const slotHtml = (s) => {
      let body = "", status;
      if (s.manual) {
        const figs = (s.manualFigs || []).filter((n) => M.figures[n]);
        const tabs = (s.manualTables || []).filter((t) => M.tables[t]);
        status = figs.length || tabs.length ? '<span class="badge st">by hand · ready</span>' : '<span class="badge id">by hand</span>';
        body = figs.length ? `<div class="rs-figs">${figs.map((n) => figureHtml(M.figures[n].png, n, M.figures[n].files)).join("")}</div>` : "";
        body += tabs.map((t) => tableHtml(t, M.tables[t], M.dir.replace(/^(\.\.\/)+/, ""))).join("");
        body = body ? (s.note ? `<p class="muted">${esc(s.note)}</p>` : "") + body : `<p class="muted">${esc(s.manual)}</p>`;
      }
      else {
        const figs = (s.figs || []).flatMap((f) => figNames.filter((n) => (s.prefix ? n.startsWith(f) : n === f)));
        const tabs = (s.tables || []).filter((t) => tableNames.includes(t));
        figs.forEach((n) => used.add("f:" + n)); tabs.forEach((t) => used.add("t:" + t));
        const want = (s.figs || []).length + (s.tables || []).length;
        const have = (s.figs || []).filter((f) => figNames.some((n) => (s.prefix ? n.startsWith(f) : n === f))).length + tabs.length;
        status = !P ? '<span class="badge id">pending</span>' : have === 0 ? '<span class="badge rs-warn">missing</span>'
          : have < want ? '<span class="badge rs-warn">partial</span>' : '<span class="badge st">generated</span>';
        body = figs.map((n) => P.figures[n].png ? figureHtml(P.figures[n].png, n, P.figures[n].files)
          : `<p>${esc(n)}: ${Object.keys(P.figures[n].files).map((x) => `<a href="${esc(P.figures[n].files[x])}">${esc(x)}</a>`).join(" · ")}</p>`).join("");
        body = body ? `<div class="rs-figs">${body}</div>` : "";
        body += tabs.map((t) => tableHtml(t, P.tables[t])).join("");
        if (!body) body = `<p class="muted">${P ? "Not written by this paper run (see the warnings below)." : "Pending: written by <code>python -m mribreast paper</code> in the campaign's summarize job."}</p>`;
      }
      return `<section class="rs-slot" id="slot-${s.id}"><div class="rs-slot-head"><h3>${esc(s.title)}</h3>${status}</div>
        <p class="rs-what">${esc(s.what)}</p>${body}</section>`;
    };
    const groups = Array.from(new Set(SLOTS.map((s) => s.group)));
    const slots = groups.map((g) => `<h2 class="rs-h">${esc(g)}</h2>${SLOTS.filter((s) => s.group === g).map(slotHtml).join("")}`).join("");
    const extraT = tableNames.filter((t) => !used.has("t:" + t));
    const extraF = figNames.filter((n) => !used.has("f:" + n));
    root.innerHTML = `
      <div class="rs-intro">
        ${P ? `<p>Generated tables and figures from <code>${esc(P.dir)}</code> (collected ${esc(R.generatedAt)}).
            Reference B1 at α = 0.5, primary comparison B1 fused vs A1 clinical-only, as pre-specified in <code>docs/article/analysis-plan.md</code>.</p>`
          : `<p><strong>Not generated yet.</strong> The campaign's summarize job runs <code>python -m mribreast paper</code> after every validation
            and writes <code>runs/campaign/summary/paper/</code>. Then run <code>python3 results_data.py</code> in <code>workflow-viewer/</code> and reload.
            The slots below show what each one will hold (<code>docs/article/figures-and-tables.md</code>).</p>`}
        <nav class="rs-toc" aria-label="Manuscript items">${SLOTS.map((s) => `<a href="#slot-${s.id}" data-slot="${s.id}">${esc(s.title.split(" · ")[0])}</a>`).join("")}</nav>
      </div>
      ${P && P.warnings.length ? `<div class="banner rs-banner"><strong>Warnings from paper</strong><ul>${P.warnings.map((w) => `<li>${inline(w)}</li>`).join("")}</ul></div>` : ""}
      ${slots}
      ${extraT.length || extraF.length ? `<h2 class="rs-h">Other generated files</h2>
        ${extraF.length ? `<div class="rs-figs">${extraF.map((n) => P.figures[n].png ? figureHtml(P.figures[n].png, n, P.figures[n].files) : "").join("")}</div>` : ""}
        ${extraT.map((t) => `<details class="rs-report"><summary>${esc(t)}</summary><div class="rs-md">${md(P.tables[t].md)}</div></details>`).join("")}` : ""}
      ${P && P.source_data.length ? `<h2 class="rs-h">Source data</h2><ul class="rs-files">${P.source_data.map((p) => `<li><a href="${esc(p)}" target="_blank" rel="noopener">${esc(p.replace(/^.*\//, ""))}</a></li>`).join("")}</ul>` : ""}
      ${P && P.report ? `<h2 class="rs-h">Draft text (paper_report.md)</h2><details class="rs-report" open><summary>Statistics paragraph, result sentences, captions</summary><div class="rs-md">${md(P.report)}</div></details>` : ""}`;

    root.querySelectorAll("[data-slot]").forEach((a) => a.addEventListener("click", (ev) => {
      ev.preventDefault(); const t = document.getElementById("slot-" + a.getAttribute("data-slot")); if (t) t.scrollIntoView({ behavior: "smooth" });
    }));
    root.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", () => {
      const t = b.getAttribute("data-copy");
      navigator.clipboard.writeText(tableMd(t)).then(() => { b.textContent = "Copied"; setTimeout(() => { b.textContent = "Copy Markdown"; }, 1500); });
    }));
  }

  function noData() {
    return `<div class="rs-intro"><p><strong>No results loaded.</strong> <code>results-data.js</code> is missing. In <code>workflow-viewer/</code> run</p>
      <pre><code>python3 results_data.py</code></pre><p>and reload. It reads <code>runs/campaign/</code> (validation folders, the summary and the paper output).</p></div>`;
  }

  // ------------------------------------------------------------------ lightbox, subtabs, wiring
  const lightbox = document.getElementById("rs-lightbox");
  document.getElementById("results-view").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".rs-zoom");
    if (!btn) return;
    const img = btn.querySelector("img");
    lightbox.querySelector("img").src = img.src;
    lightbox.querySelector("img").alt = img.alt;
    lightbox.querySelector("figcaption").textContent = img.alt;
    lightbox.showModal();
  });
  lightbox.addEventListener("click", (ev) => { if (ev.target === lightbox || ev.target.closest("button")) lightbox.close(); });

  const tabs = Array.from(document.querySelectorAll("#results-view .subtab"));
  function setSub(name) {
    state.sub = name === "paper" ? "paper" : "all";
    tabs.forEach((t) => {
      const on = t.getAttribute("data-sub") === state.sub;
      t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1;
    });
    $("#sub-results-all").hidden = state.sub !== "all";
    $("#sub-results-paper").hidden = state.sub !== "paper";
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

  function ensureBuilt() {
    if (built) return;
    built = true;
    buildAll(); buildPaper();
    const h = new URLSearchParams(location.hash.replace(/^#/, ""));
    setSub(h.get("sub") === "paper" ? "paper" : "all");
    if (h.get("run") && R) openDetail(h.get("run"));
  }
  W.onShowResults = ensureBuilt;
  if (!document.getElementById("results-view").hidden) ensureBuilt();
})();
