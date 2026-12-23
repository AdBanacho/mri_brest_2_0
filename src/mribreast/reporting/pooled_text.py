"""Draft text of the pooled papers (``paper_report.md``) and the checklist evidence. Every number is read from the analysis;
an unavailable one is written as ``[pending]``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from mribreast.reporting import meta, stats
from mribreast.reporting.pooled_runs import GROUP_NAMES, GROUPS, MODEL_NAMES, Missing

if TYPE_CHECKING:
    from mribreast.reporting.pooled import Paper, Slot

PENDING = "[pending]"
#: topic -> slots that hold the evidence. Topics, not item numbers: map them to the current CLAIM 2024 / TRIPOD+AI /
#: STARD forms by hand.
CHECKLIST = (
    ("CLAIM, TRIPOD+AI", "Data sources, access and licences", ("S7",)),
    ("CLAIM, TRIPOD+AI, STARD", "Eligibility, exclusions with counts, flow of participants", ("fig1",)),
    ("CLAIM, TRIPOD+AI", "Participant and acquisition characteristics per site", ("table1",)),
    ("CLAIM", "Reference standard and annotation (lesion masks)", ("S4",)),
    ("CLAIM", "Data partitions, level of the split", ("S3", "fig2")),
    ("CLAIM", "Model architecture, inputs, initialisation, training, ensembling, software, hardware", ("S8",)),
    ("CLAIM, TRIPOD+AI", "Performance on held-out sites with uncertainty", ("fig3", "table2")),
    ("TRIPOD+AI", "Heterogeneity between sites", ("fig4",)),
    ("TRIPOD+AI", "Calibration and clinical utility", ("fig5", "table2")),
    ("CLAIM, TRIPOD+AI", "Pre-specified comparisons and multiplicity", ("table3",)),
    ("TRIPOD+AI, STARD", "Subgroups and fairness (receptor strata, vendor, field strength)", ("table4", "S5")),
    ("CLAIM", "Robustness and sensitivity analyses", ("S1", "S2", "S6")),
    ("CLAIM", "Interpretability and failure analysis", ("fig6",)),
    ("STARD", "Counts behind sensitivity and specificity at a pre-specified threshold", ("table2",)),
)
BY_HAND = ("Ethics statement and consent", "Study registration and protocol access", "Funding and conflicts of interest",
           "Limitations and intended use", "Code, model and data availability", "Patient and public involvement (TRIPOD+AI)")


def checklist_evidence(slots: Sequence["Slot"]) -> pd.DataFrame:
    by_id = {s.id: s for s in slots}
    rows = [{"checklist": c, "topic": t, "evidence": "; ".join(f"{by_id[i].number} ({by_id[i].status})" for i in ids if i in by_id),
             "manuscript_page": ""} for c, t, ids in CHECKLIST]
    rows += [{"checklist": "all", "topic": t, "evidence": "written by hand", "manuscript_page": ""} for t in BY_HAND]
    return pd.DataFrame(rows)


def _primary(paper: "Paper") -> str:
    t = paper.an.primary
    if t.status != "done":
        return PENDING
    r = t.result
    if t.b is None:
        return f"AUC {stats.format_ci(r['estimate'], r['lo'], r['hi'])}, {paper.journal.p_phrase(r['p'])} versus {t.reference:g}"
    return (f"AUC {r['auc_a']:.2f} versus {r['auc_b']:.2f}; difference {stats.format_ci(r['estimate'], r['lo'], r['hi'])}, "
            f"{paper.journal.p_phrase(r['p'])}")


def _direction(paper: "Paper") -> str:
    """Wording of the primary result: never equivalence for a non-significant one."""
    t = paper.an.primary
    if t.status != "done":
        return PENDING
    r = t.result
    shift = r["estimate"] - (0 if t.b else t.reference)
    if r["p"] < 0.05:
        return "was higher than" if shift > 0 else "was lower than"
    return "was numerically but not significantly higher than" if shift > 0 else "was not higher than"


def _auc(paper: "Paper", group: str) -> str:
    try:
        m = paper.an.metrics(paper.main_cell(group))
    except Missing:
        return PENDING
    return stats.format_ci(m["auc"], m["auc_lo"], m["auc_hi"]) if np.isfinite(m["auc"]) else "not estimable"


def _patients(paper: "Paper") -> tuple[str, str, str]:
    """(patients, events, age) of the three held-out collections."""
    try:
        frame = pd.concat([paper.main_cell(g).frame for g in GROUPS])
    except Missing:
        return PENDING, PENDING, PENDING
    age = paper.info["age"].reindex(frame["patient_id"]).dropna().astype(float)
    text = PENDING
    if len(age):
        q1, q2, q3 = np.percentile(age, [25, 50, 75])
        text = f"{q2:.0f} years (interquartile range, {q1:.0f}–{q3:.0f})"
    return f"{len(frame):,}", f"{int(frame['y'].sum()):,}", text


def _abstract(paper: "Paper") -> str:
    first, methods, results, last = paper.journal.abstract_headings
    n, events, age = _patients(paper)
    if paper.study == "pcr":
        aim = ("To determine whether pretreatment dynamic contrast-enhanced (DCE) MRI adds to receptor status for predicting "
               "pathologic complete response (pCR) at sites not used for training.")
        model = "A multi-task three-dimensional network and a receptor model (hormone receptor, HER2, age) were fused."
        test = "The primary analysis compared fused and receptor models on I-SPY2 (paired DeLong test)."
        main = f"On I-SPY2, the AUC of the fused model {_direction(paper)} that of the receptor model ({_primary(paper)})."
    else:
        aim = ("To determine whether pretreatment dynamic contrast-enhanced (DCE) MRI identifies triple-negative breast cancer at "
               "sites not used for training.")
        model = "A multi-task three-dimensional network predicted receptor status and subtype."
        test = "The primary analysis compared the AUC on I-SPY2 with 0.5 (DeLong test)."
        main = f"On I-SPY2, the AUC for triple-negative status {_direction(paper)} 0.5 ({_primary(paper)})."
    others = "; ".join(f"{GROUP_NAMES[g].split(' (')[0]}, {_auc(paper, g)}" for g in GROUPS[1:])
    return "\n\n".join([
        f"**{first}** {aim}",
        f"**{methods}** This retrospective study used public collections (examinations [date range by hand]). {model} Each "
        f"collection was held out once. {test}",
        f"**{results}** The study included {n} patients ({events} with the outcome; median age, {age}). {main} AUCs on the other "
        f"held-out collections: {others}.",
        f"**{last}** [one sentence that answers the {first.lower().rstrip('s')}; by hand after the results are final]"])


def report(paper: "Paper", problems: list[str], evidence: pd.DataFrame) -> tuple[str, str, str]:
    """(report with a ``@@PROBLEMS@@`` mark, draft abstract, draft summary statement)."""
    j, an = paper.journal, paper.an
    abstract = _abstract(paper)
    subject = ("Adding MRI to receptor status for predicting complete response of breast cancer at unseen sites" if paper.study == "pcr"
               else "MRI-based prediction of triple-negative breast cancer at unseen sites")
    r = an.primary.result
    if an.primary.status == "done":
        value = (f"changed the area under the curve by {stats.format_ci(r['estimate'], r['lo'], r['hi']).split(' (')[0]}"
                 if an.primary.b else f"reached an area under the curve of {r['estimate']:.2f}")
        summary = f"{subject} {value} in the largest held-out collection."
    else:
        summary = f"{subject}: {PENDING}."
    lines = [f"# Draft material: {'paper A (pCR)' if paper.study == 'pcr' else 'paper B (virtual biopsy)'}, {j.name}", "",
             "Generated by `python -m mribreast paper --study`. Do not edit numbers here; re-run instead.", ""]
    waiting = [s for s in paper.slots if s.status != "done"]
    lines += [f"**{len(paper.slots) - len(waiting)} of {len(paper.slots)} slots are complete.**", "",
              "| Slot | Number | Placement | Status | Open points |", "|---|---|---|---|---|"]
    for s in paper.slots:
        why = "; ".join(s.reasons[:3]) + (f"; and {len(s.reasons) - 3} more (slots.csv)" if len(s.reasons) > 3 else "")
        lines.append(f"| {s.id} {s.title} | {s.number} | {s.placement} | {s.status} | {why.replace('|', '/')} |")
    lines += ["", "Manual: prior-studies table, graphical abstract, cover figure, final choice of cases, checklist page numbers.", "",
              "## Journal limits", "", "@@PROBLEMS@@", "",
              f"Limits: {j.max_tables} tables, {j.max_figures} figures" + (f" of at most {j.max_parts} parts" if j.max_parts else "")
              + (f", supplement {j.supplement_pages} pages (page counts here are estimates)" if j.supplement_pages else "")
              + (f", {j.max_abbreviations} abbreviations, {j.max_references} references" if j.max_references else "")
              + ". Abbreviations, references and word counts of the final text are not checked.", "",
              "## Abstract (draft)", "", abstract, ""]
    if j.key == "radiology-ai":
        lines += ["## Summary statement (draft)", "", f"**{summary}**", ""]
    lines += ["## Key Points (draft)", "", f"* Primary result on I-SPY2: {_primary(paper)}."]
    lines += [f"* {MODEL_NAMES[an.main_model]}, held-out AUC: " + "; ".join(
        f"{GROUP_NAMES[g].split(' (')[0]} {_auc(paper, g)}" for g in GROUPS) + ".", "* [third point by hand]", ""]
    try:
        s = (an.summary_delta(paper.target, "F", "T0") if paper.study == "pcr" else an.summary_auc("R2", paper.target))
        what = "Difference in AUC" if paper.study == "pcr" else "AUC"
        pooled = (f"{what} across the held-out collections: random-effects estimate {stats.format_ci(s['estimate'], s['lo'], s['hi'])}, "
                  f"I² {100 * s['i2']:.0f}%, 95% prediction interval {stats.format_ci(0, s['pi_lo'], s['pi_hi']).split(' ', 1)[1]}. "
                  + meta.note(s))
    except Missing as error:
        pooled = f"Random-effects summary: {PENDING} ({error})."
    secondary = [t for t in an.tests if t.role == "secondary"]
    done = [t for t in secondary if t.status == "done"]
    lines += ["## Results (draft sentences)", "", f"Primary analysis (I-SPY2): the AUC of the {MODEL_NAMES[an.primary.a].lower()} {_direction(paper)} "
              f"{'that of the receptor baseline' if an.primary.b else '0.5'} ({_primary(paper)}).", "",
              pooled, "", f"Secondary tests: {len(done)} of {len(secondary)} evaluated, {len(an.pending_tests)} pending, "
              f"{len(secondary) - len(done) - len(an.pending_tests)} not estimable; "
              f"{sum(t.q < 0.05 for t in done)} with q < 0.05" + (" (provisional)" if an.pending_tests else "") + ".", "",
              "Write non-significant differences as \"numerically higher\", never as \"no difference\" or \"equivalent\".", "",
              "## Statistical analysis (draft)", "",
              "The unit of analysis was the patient. Each model was evaluated on collections that took no part in training or tuning, "
              "and predictions of different held-out collections were never combined into one AUC. AUCs are given with DeLong 95% "
              "confidence intervals and compared with paired DeLong tests on the patients both models evaluated. Brier scores have "
              f"patient-level bootstrap intervals ({an.n_boot} samples), proportions Wilson intervals. The primary hypothesis was tested "
              "two-sided at α = 0.05; all secondary tests of the paper were adjusted together with the Benjamini-Hochberg method. "
              "Estimates were summarised across collections with a DerSimonian-Laird random-effects model (AUC on the logit scale) and "
              "a 95% prediction interval from a t distribution with k − 2 degrees of freedom. " + paper.calibration_note(paper.slots[0]),
              "", "The analysis plan does not name the scale for combining AUCs; the logit scale is a choice of this code and must be "
              "added to the plan before it is fixed.", "", "## Figure legends (draft)", ""]
    lines += [f"**{paper.label(s, 'Figure')}.** {s.caption}\n" for s in paper.slots if s.caption]
    lines += ["## Checklist evidence", "", "Topics, to be mapped to the current CLAIM 2024, TRIPOD+AI and STARD forms by hand.", "",
              "| Checklist | Topic | Evidence |", "|---|---|---|"]
    lines += [f"| {e.checklist} | {e.topic} | {e.evidence} |" for e in evidence.itertuples()]
    lines += ["", "## Evaluations used", ""]
    used = {r.run_id: r for r in paper.book.runs if r.run_id in paper.book.used}
    lines += [f"* `{k}` ({', '.join(sorted(paper.book.used[k]))} on {r.target}, {r.scheme}"
              f"{', ' + ', '.join(r.variant) if r.variant else ''}; {r.config.get('experiment_id') or 'no experiment_id'})"
              for k, r in sorted(used.items())] or ["* none"]
    if paper.warnings:
        lines += ["", "## Warnings", "", *(f"* {w}" for w in paper.warnings)]
    lines += ["", "## Patient-level material", "", "Tables, figures and source data hold no patient identifier. The candidate-case table "
              "lists one predicted probability per selected patient under a case code. `private/case_key_DO_NOT_PUBLISH.csv` links "
              "the codes to patients: keep it out of the repository and the submission."]
    return "\n".join(lines) + "\n", abstract, summary


__all__: list[Any] = ["checklist_evidence", "report"]
