"""Tables, figures and numbers of the two pooled papers (``paper --study pcr|receptor --journal radiology-ai|eur-radiol``).

Slots: docs/research/pooled-design.md section 6b. Statistics: docs/article/analysis-plan-pooled.md through
:mod:`mribreast.reporting.pooled_analysis`. Every slot ends in one of these states (``slots.csv``):

* ``done``: complete;
* ``incomplete``: some pre-specified entries have no input; they read "pending" and the title says INCOMPLETE;
* ``pending``: nothing could be computed; the reason is given and no number is written;
* ``manual``: written by hand (prior studies).

Held-out collections are never merged: the only summary across them is the random-effects estimate. Outputs hold no
patient identifier; the key of the candidate cases is written to ``private/``."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.artifacts import frozen_marker, write_json_atomic, write_text_atomic
from mribreast.reporting import meta, stats
from mribreast.reporting import pooled_cohort as pc
from mribreast.reporting import pooled_figures as pf
from mribreast.reporting.journals import JOURNALS, Journal, describe, estimate_pages, place, text_limits
from mribreast.reporting.paper import _json_clean, _md, box_reading, compare, load_runs, match_run, model_metrics
from mribreast.reporting.pooled_analysis import (COMPARATORS, MAIN_TARGET, PRIMARY_GROUP, RECEPTOR_TARGETS, SAHA_2018,
                                                 STRICT_TARGET, SUBTYPE_TARGET, TARGET_NAMES, Analysis, Test, recorded)
from mribreast.reporting.pooled_cohort import SUBTYPES
from mribreast.reporting.pooled_runs import (COLLECTION_NAMES, EXTERNAL, GROUP_NAMES, GROUPS, MODEL_NAMES, PRIMARY_SEED, Cell,
                                             Missing, load_book)

FPR_GRID = np.linspace(0, 1, 101)
DCA_GRID = np.round(np.arange(0.05, 0.801, 0.01), 2)
SOURCE_COLUMNS = ("train_id", "eval_id", "branch")
ONCOTYPE_B1 = "experiment_id=B01_models,mri_model=densenet121,fusion_alpha=0.5"
ONCOTYPE_A1 = "experiment_id=A01_tabular_clinical,feature_model=xgboost,fusion_alpha=0.5"
ABBREVIATIONS = ("AUC, area under the receiver operating characteristic curve; CI, confidence interval; HR, hormone receptor; "
                 "HER2, human epidermal growth factor receptor 2; NPV, negative predictive value; pCR, pathologic complete "
                 "response; PPV, positive predictive value.")


@dataclass
class Slot:
    id: str
    title: str
    status: str = "done"
    reasons: list[str] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    caption: str = ""
    sources: set[str] = field(default_factory=set)
    parts: int = 1
    pages: float = 0.25
    placement: str = ""
    number: str = ""
    patient_rows: bool = False

    def lack(self, reason: str) -> None:
        """A pre-specified entry is missing: the slot is at best incomplete."""
        self.status = "incomplete" if self.status == "done" else self.status
        if reason not in self.reasons:
            self.reasons.append(reason)

    def cite(self, *sources: Mapping[str, str]) -> None:
        self.sources |= {f"{s['train_id']}/{s['eval_id']}" for s in sources}


@dataclass
class Options:
    checkpoint_root: Path | None = None
    models: Mapping[str, str] = field(default_factory=dict)          # RUN -> model id
    oncotype_root: Path | None = None
    segmentation_dir: Path | None = None
    acquisition_file: Path | None = None
    datasets_dir: Path = Path("configs/datasets")
    n_boot: int = 2000
    seed: int = 20261201
    formats: Sequence[str] = ()                                      # default: the journal's
    tif_dpi: int | None = None                                       # default: the journal's
    render_images: bool = False
    ispy2_clinical_file: Path | None = None                          # treatment arm: read by treatment_arm.py only


def _source(cell: Cell | Mapping[str, Any]) -> dict[str, str]:
    source = cell.source if isinstance(cell, Cell) else cell
    return {k: str(source[k]) for k in SOURCE_COLUMNS}


def _ci(m: Mapping[str, Any], key: str = "auc", digits: int = 2) -> str:
    value = m.get(key, math.nan)
    if not np.isfinite(value):
        return "not estimable"
    return stats.format_ci(value, m[f"{key}_lo"], m[f"{key}_hi"], digits)


def _num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "−") if value is not None and np.isfinite(value) else "n/a"


class Paper:
    def __init__(self, study: str, journal: Journal, validation_root: Path, out: Path, options: Options):
        self.study, self.journal, self.out, self.opt = study, journal, Path(out), options
        self.book = load_book(Path(validation_root), options.models)
        self.warnings = list(self.book.warnings)
        self.target = MAIN_TARGET[study]
        self.outcome = "pCR" if study == "pcr" else "triple-negative cancer"
        self.slots: list[Slot] = []
        self.numbers: dict[str, Any] = {}
        self.formats = tuple(options.formats) or journal.chart_formats
        self.dpi = options.tif_dpi or journal.chart_dpi
        config, cohort = self._reference_inputs()
        config = {**config, **self._external_inputs(config)}
        self.info, notes = pc.load_characteristics(config, cohort, options.acquisition_file)
        self.info_notes = notes
        self.an = Analysis(study, self.book, self.info, options.n_boot, options.seed)

    # ------------------------------------------------------------------------------------------- inputs
    def train_dir(self, cell: Cell) -> Path:
        root = self.opt.checkpoint_root or cell.run.config.get("checkpoint_root")
        path = Path(root or "") / cell.run.train_id
        if not root or not path.is_dir():
            raise Missing(f"training directory of {cell.run.train_id} not found (--checkpoint_root)")
        return path

    def main_cell(self, held_out: str = PRIMARY_GROUP) -> Cell:
        return self.book.cell("F" if self.study == "pcr" else "R2", self.target, held_out)

    def _reference_inputs(self) -> tuple[Mapping[str, Any], pd.DataFrame | None]:
        """Input paths and cohort for the patient characteristics: the main run, else any run of the study."""
        try:
            cell = self.main_cell()
        except Missing:
            return (self.book.runs[0].config if self.book.runs else {}), None
        try:
            return cell.run.config, self._read(self.train_dir(cell) / "cohort.csv")
        except Missing as error:
            self.warnings.append(str(error))
            return cell.run.config, None

    def _external_inputs(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """Cohort files that only the final run names: configs/pooled gives TCGA to the final models alone, so the main
        run cannot describe the external test patients."""
        if self.study != "receptor":
            return {}
        try:
            final = self.book.cell("R2", self.target, EXTERNAL, "final").run.config
        except Missing:
            return {}
        return {k: final[k] for k in pc.EXTERNAL_FILES if final.get(k) and not config.get(k)}

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        if not path.is_file():
            raise Missing(f"{path.name} not found in {path.parent.name}")
        return pd.read_csv(path, dtype={"patient_id": str, "study_id": str})

    # ------------------------------------------------------------------------------------------- output helpers
    def build(self, slot_id: str, title: str, function: Callable[[Slot], None], parts: int = 1) -> None:
        slot = Slot(slot_id, title, parts=parts)
        self.slots.append(slot)
        try:
            function(slot)
        except Missing as error:
            slot.status, slot.tables, slot.figures = "pending", [], []
            slot.reasons = [str(error)]
        if slot.status == "incomplete" and not (slot.tables or slot.figures):
            slot.status = "pending"
        rows = sum(len(t["frame"]) for t in slot.tables)
        columns = max((len(t["columns"]) for t in slot.tables), default=0)
        slot.pages = estimate_pages(rows, columns, bool(slot.figures))

    def table(self, slot: Slot, name: str, rows: Sequence[Mapping[str, Any]] | pd.DataFrame, title: str,
              notes: Sequence[str] = (), hidden: Sequence[str] = SOURCE_COLUMNS) -> None:
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        if frame.empty:
            return
        frame = frame.copy()
        for column in frame.select_dtypes("float"):          # counts next to a pending row are floats in pandas
            values = frame[column].dropna()
            if len(values) and (values == values.round()).all():
                frame[column] = frame[column].map(lambda v: "" if pd.isna(v) else str(int(v))).astype(object)
        slot.tables.append({"name": name, "frame": frame, "title": title, "notes": [n for n in notes if n],
                            "columns": [c for c in frame.columns if c not in hidden and not c.startswith("raw_")]})

    def source_data(self, name: str, frame: pd.DataFrame) -> None:
        if {"patient_id", "study_id"} & set(frame.columns):
            raise AssertionError(f"{name}: source data must not hold patient identifiers")
        write_text_atomic(self.out / "source_data" / f"{name}.csv", frame.to_csv(index=False, lineterminator="\n"))

    def figure(self, slot: Slot, stem: str, draw: Callable[..., list[str]], *args: Any, image: bool = False) -> None:
        formats = self.journal.image_formats if image and not self.opt.formats else self.formats
        dpi = min(self.dpi, self.journal.image_dpi) if image else self.dpi
        slot.figures += draw(self.out / "figures" / stem, *args, formats, dpi)

    # ------------------------------------------------------------------------------------------- shared rows
    def metric_row(self, cell: Cell, head: Mapping[str, Any], subtype: str | None = None) -> dict[str, Any]:
        m = self.an.metrics(cell, subtype)

        def proportion(key: str) -> str:
            return stats.format_proportion(m[f"{key}_num"], m[f"{key}_den"], m[key], m[f"{key}_lo"], m[f"{key}_hi"])
        return {**head, "Patients, n": m["n"], "Events, n": m["events"], "AUC (95% CI)": _ci(m),
                "Brier score (95% CI)": _ci(m, "brier", 3), "Calibration intercept": _num(m["calibration_intercept"]),
                "Calibration slope": _num(m["calibration_slope"]), "Sensitivity": proportion("sensitivity"),
                "Specificity": proportion("specificity"), "PPV": proportion("ppv"), "NPV": proportion("npv"), **_source(cell)}

    def metric_rows(self, slot: Slot, entries: Sequence[tuple[Mapping[str, Any], str, str, str, str]]) -> list[dict[str, Any]]:
        """Rows for ``(head, model, target, held_out, scheme)``; an absent evaluation gives a "pending" row."""
        rows = []
        for head, model, target, held_out, scheme in entries:
            if not recorded(target, held_out):
                rows.append({**head, "AUC (95% CI)": "not recorded"})
                continue
            try:
                cell = self.an.cell(model, target, held_out, scheme)
                rows.append(self.metric_row(cell, head))
                slot.cite(cell.source)
            except Missing as error:
                slot.lack(str(error))
                rows.append({**head, "AUC (95% CI)": "pending"})
        return [r for r in rows] if any("Patients, n" in r for r in rows) else []

    def calibration_note(self, slot: Slot) -> str:
        used = {m["recalibrated"] for m in self.an._metrics.values()}
        text = {frozenset({True}): "Brier score, calibration and decision curves use the recalibrated probabilities (logistic "
                                   "recalibration on the inner folds of the training collections); AUCs use the model output.",
                frozenset({False}): "Brier score, calibration and decision curves use the probabilities as trained "
                                    "(recalibration=none).",
                frozenset({True, False}): "Some evaluations are recalibrated (recalibration=platt) and some are not: do not "
                                          "compare their Brier scores or calibration."}
        return text.get(frozenset(used), "")

    def test_row(self, slot: Slot, t: Test, head: Mapping[str, Any]) -> dict[str, Any]:
        base = {**head, "Held-out collection": GROUP_NAMES[t.held_out], "Comparison": self.comparison(t)}
        if t.status == "pending":
            slot.lack(t.reason)
            return {**base, "Difference or AUC (95% CI)": "pending"}
        slot.cite(*t.sources)
        r = t.result
        row = {**base, "Patients, n (events)": f"{r['n_common']} ({r['events']})", "Not in both, n": r["lost_a"] + r["lost_b"]}
        if t.status == "not estimable":
            return {**row, "Difference or AUC (95% CI)": "not estimable"}
        row.update({"AUC A": _num(r["auc_a"]), "AUC B": _num(r["auc_b"]) if t.b else f"{t.reference:g} (fixed)",
                    "Difference or AUC (95% CI)": stats.format_ci(r["estimate"], r["lo"], r["hi"]),
                    "Brier difference (95% CI)": stats.format_ci(r["delta_brier"], r["delta_brier_lo"], r["delta_brier_hi"], 3)
                    if t.b else "", "P value": self.journal.p(r["p"]),
                    "q value": "primary, unadjusted" if t.role == "primary" else self.journal.p(t.q)})
        row.update({f"{k}_{side}": s[k] for side, s in zip("ab", t.sources) for k in ("train_id", "eval_id")})
        return row

    TEST_HIDDEN = ("train_id_a", "eval_id_a", "train_id_b", "eval_id_b")

    @staticmethod
    def comparison(t: Test) -> str:
        def name(model: str, variant: Sequence[str]) -> str:
            tail = {"duke-box": "Duke annotation boxes", "phase-index": "phases by index"}
            text = [tail.get(v) or "trained on " + GROUP_NAMES.get(v.partition(":")[2], v) for v in variant]
            base = MODEL_NAMES.get(model, "3D CNN, initialisation not chosen" if "|" in model else model)
            return base + (f" ({', '.join(text)})" if text else "")
        if t.b is None:
            return f"{name(t.a, t.variant_a)} vs {t.reference:g}"
        a, b = name(t.a, t.variant_a), name(t.b, t.variant_b)
        if t.a == t.b and t.variant_b:
            a += " (all training collections)"
        return f"{a} vs {b}"

    def q_note(self) -> str:
        n = sum(t.role == "secondary" for t in self.an.tests)
        text = f"q: Benjamini-Hochberg over all {n} pre-specified secondary tests of this paper."
        if self.an.pending_tests:
            text += f" PROVISIONAL: {len(self.an.pending_tests)} of them are still pending and will change every q value."
        return text

    # ------------------------------------------------------------------------------------------- Fig 1, Table 1, S3, S7
    def _flow(self) -> pd.DataFrame:
        cells = {g: self.main_cell(g) for g in GROUPS}
        folder = self.train_dir(cells[PRIMARY_GROUP])
        run = cells[PRIMARY_GROUP].run
        flow, problems = pc.flow_table(self._read(folder / "cohort_audit.csv"), {g: c.frame for g, c in cells.items()},
                                       self._read(run.path / "excluded_studies.csv"))
        if self.study == "receptor":
            external = self.book.cell("R2", self.target, EXTERNAL, "final")
            cells[EXTERNAL] = external
            part, more = pc.flow_table(self._read(self.train_dir(external) / "cohort_audit.csv"), {EXTERNAL: external.frame},
                                       self._read(external.run.path / "excluded_studies.csv"))
            flow, problems = pd.concat([flow, part], ignore_index=True), problems + more
        if problems:
            raise Missing("the flow does not add up: " + "; ".join(problems))
        self.flow_cells = list(cells.values())
        return flow

    def fig1(self, slot: Slot) -> None:
        flow = self._flow()
        slot.cite(*(c.source for c in self.flow_cells))
        self.source_data("fig1_flow", flow)
        slot.caption = ("Flowchart of the patients of each collection. Patients listed by two sources are counted once; the "
                        "I-SPY1 and NACT collections form one held-out collection (UCSF)." +
                        (" TCGA was used only as external test." if self.study == "receptor" else ""))
        self.figure(slot, "fig1_flowchart", pf.flow, flow, COLLECTION_NAMES, "pCR" if self.study == "pcr" else "Triple-negative")

    def fig2(self, slot: Slot) -> None:
        slot.caption = ("Study design. (a) Processing and models. (b) Leave-one-collection-out validation: each collection is "
                        "held out once; checkpoint, recalibration, fusion weight and threshold come from the training "
                        "collections only. UCSF, I-SPY1 and NACT collections.")
        self.figure(slot, "fig2_design", pf.design, self.study)

    def table1(self, slot: Slot) -> None:
        cells = [self.main_cell(g) for g in GROUPS]
        if self.study == "receptor":
            try:
                cells.append(self.book.cell("R2", self.target, EXTERNAL, "final"))
            except Missing as error:
                slot.lack(str(error))
        slot.cite(*(c.source for c in cells))
        analysed = pd.concat([c.frame for c in cells]).set_index("patient_id")["y"]
        info = self.info.reindex(self.info.index.union(analysed.index))
        if self.study == "pcr":                       # the label that was evaluated, from whatever source it came
            info["pcr"] = analysed.reindex(info.index).astype(float)
        else:
            derived = (info["subtype"] == SUBTYPES[3]).reindex(analysed.index).astype(int)
            wrong = int((derived != analysed).sum())
            if wrong:
                slot.lack(f"the evaluated label disagrees with HR and HER2 of the input files in {wrong} patients")
        frame, absent = pc.characteristics_table(list(analysed.index), info, self.study)
        for name in absent:
            slot.lack(f"{name}: recorded in no input file" + (" (give --acquisition_file)" if name.startswith("Slice") else ""))
        for note in self.info_notes:
            slot.lack(note)
        self.table(slot, "table1_characteristics", frame, "Patient and acquisition characteristics by collection",
                   ["Values are median (interquartile range) or n/N (%) with N = patients with a recorded value. "
                    "First post-contrast time is relative to the pre-contrast phase.", ABBREVIATIONS])

    def s3(self, slot: Slot) -> None:
        cell = self.main_cell()
        plan = pd.read_csv(self.train_dir(cell) / "split_manifest.csv", dtype={"patient_id": str, "study_id": str})
        slot.cite(cell.source)
        frame = pc.partitions_table(plan)
        frame["Held-out collection"] = frame["Held-out collection"].map(GROUP_NAMES)
        frame = frame.rename(columns=lambda c: f"{GROUP_NAMES[c]}, n (events)" if c in GROUPS else c)
        self.table(slot, "S3_partitions", frame, "Patients and events per fold and role",
                   ["Rows are the patients assigned before the lesion-mask check; Table 2 counts evaluated patients."])

    def s7(self, slot: Slot) -> None:
        flow = self._flow()
        slot.cite(*(c.source for c in self.flow_cells))
        folder = Path(self.opt.datasets_dir)
        if not (folder / "duke.files.csv").is_file():
            raise Missing(f"dataset file lists not found in {folder} (--datasets_dir)")
        self.table(slot, "S7_datasets", pc.datasets_table(folder, flow), "Data sets",
                   ["Licence texts as recorded in configs/datasets; check them against the collection pages before submission."])

    # ------------------------------------------------------------------------------------------- Fig 3
    def _curve(self, cell: Cell, label: str, style: tuple) -> dict[str, Any]:
        f, m = cell.frame, self.an.metrics(cell)
        y, p = f["y"].to_numpy(), f["prob"].to_numpy()
        tpr, lo, hi = stats.roc_band(y, p, self.an.indices(f), FPR_GRID)
        return {"label": f"{label}: {_num(m['auc'])}", "style": style, "grid": FPR_GRID, "tpr": tpr, "lo": lo, "hi": hi,
                "op_fpr": 1 - m["specificity"], "op_tpr": m["sensitivity"], "source": cell.source}

    def fig3(self, slot: Slot) -> None:
        panels, data = [], []
        if self.study == "pcr":
            layout = [(GROUP_NAMES[g], [(m, self.target, g, "loco") for m in ("T0", "R2", "F")]) for g in GROUPS]
        else:
            columns = [(g, "loco") for g in GROUPS] + [(EXTERNAL, "final")]
            layout = [(f"Triple-negative, {GROUP_NAMES[g].split(' (')[0]}", [("R2", "tn_hr", g, s)]) for g, s in columns]
            layout += [(f"Controls, {GROUP_NAMES[g].split(' (')[0]}", [("R2", "hr_pos", g, s), ("R2", "her2_pos", g, s)])
                       for g, s in columns]
        short = {"T0": "Receptors", "R2": "Image", "F": "Fused"}
        control = {"tn_hr": pf.MODEL_STYLE["R2"], "hr_pos": pf.MODEL_STYLE["F"], "her2_pos": pf.MODEL_STYLE["T0"]}
        for title, wanted in layout:
            curves = []
            for model, target, g, scheme in wanted:
                try:
                    cell = self.an.cell(model, target, g, scheme)
                    if not np.isfinite(self.an.metrics(cell)["auc"]):
                        slot.lack(f"{TARGET_NAMES[target]} on {GROUP_NAMES[g]}: fewer than two patients in a class")
                        continue
                    label = short[model] if self.study == "pcr" else TARGET_NAMES[target]
                    curves.append(self._curve(cell, label, pf.MODEL_STYLE[model] if self.study == "pcr" else control[target]))
                except Missing as error:
                    slot.lack(str(error))
            panels.append({"title": title, "curves": curves, "pending": not curves})
            for c in curves:
                ident = {"panel": title, "curve": c["label"], **c["source"]}
                data += [pd.DataFrame({**ident, "fpr": c["grid"], "tpr": c["tpr"], "tpr_lo": c["lo"], "tpr_hi": c["hi"],
                                       "operating_point": False}),
                         pd.DataFrame([{**ident, "fpr": c["op_fpr"], "tpr": c["op_tpr"], "operating_point": True}])]
                slot.cite(c["source"])
        if not data:
            raise Missing("; ".join(slot.reasons))
        self.source_data("fig3_roc", pd.concat(data, ignore_index=True))
        slot.parts = 3 if self.study == "pcr" else 2
        rows = ("(a) I-SPY2 (primary), (b) Duke, (c) UCSF." if self.study == "pcr" else
                "(a) Triple-negative status. (b) HR+ (positive control) and HER2+ (weak control). Columns are the held-out "
                "collections; TCGA is the external test of the final model.")
        slot.caption = (f"Receiver operating characteristic curves on each held-out collection. {rows} Shaded bands are pointwise "
                        "95% bootstrap confidence intervals, markers the operating point of the threshold chosen inside the "
                        "training collections, numbers the area under the curve; the dotted diagonal is chance.")
        self.figure(slot, "fig3_roc", pf.roc_panels, panels, 3 if self.study == "pcr" else 4)

    # ------------------------------------------------------------------------------------------- Fig 4
    def _forest_block(self, slot: Slot, header: str, get: Callable[[str], dict[str, Any]], summary: Callable[[], dict[str, Any]],
                      target: str) -> list[dict[str, Any]]:
        """A target that one collection does not record has no random-effects row (user, 2026-12-24)."""
        rows: list[dict[str, Any]] = [{"kind": "header", "label": header}]
        for g in GROUPS:
            if not recorded(target, g):
                rows.append({"kind": "absent", "label": GROUP_NAMES[g]})
                continue
            try:
                rows.append({"kind": "study", "label": GROUP_NAMES[g], **get(g)})
            except Missing as error:
                slot.lack(str(error))
                rows.append({"kind": "pending", "label": GROUP_NAMES[g]})
        if any(r["kind"] == "absent" for r in rows):
            return rows
        try:
            s = summary()
            slot.cite(*s["sources"])
            self.numbers.setdefault("random_effects", {})[header] = {k: v for k, v in s.items()}
            rows.append({"kind": "pooled", "label": f"Random effects (I² = {100 * s['i2']:.0f}%)",
                         **{k: s[k] for k in ("estimate", "lo", "hi", "i2", "tau2", "q", "q_p", "k")}})
            rows.append({"kind": "interval", "label": "95% prediction interval", "estimate": math.nan, "lo": s["pi_lo"],
                         "hi": s["pi_hi"], "k": s["k"]})
        except Missing as error:
            slot.lack(str(error))
            rows.append({"kind": "pending", "label": "Random effects"})
        return rows

    def _auc_entry(self, slot: Slot, model: str, target: str) -> Callable[[str], dict[str, Any]]:
        def get(g: str) -> dict[str, Any]:
            cell = self.an.cell(model, target, g)
            m = self.an.metrics(cell)
            slot.cite(cell.source)
            return {"estimate": m["auc"], "se": m["se"], "lo": m["auc_lo"], "hi": m["auc_hi"], "n": m["n"],
                    "events": m["events"], **_source(cell)}
        return get

    def fig4(self, slot: Slot) -> None:
        if self.study == "pcr":
            blocks = [(MODEL_NAMES[m], m, self.target) for m in ("T0", "R2", "F")]
        else:
            blocks = [(TARGET_NAMES[t], "R2", t) for t in RECEPTOR_TARGETS]
        rows = [r for name, m, t in blocks for r in
                self._forest_block(slot, name, self._auc_entry(slot, m, t), lambda m=m, t=t: self.an.summary_auc(m, t), t)]
        panels = [{"title": "AUC by held-out collection", "xlabel": "AUC (95% CI)", "reference": 0.5, "rows": rows, "xlim": (0.2, 1.0)}]
        if self.study == "pcr":
            def delta(g: str) -> dict[str, Any]:
                t = self.an.test("other collections", self.target, g, "F", "T0")
                if t is None or t.status != "done":
                    raise Missing(t.reason if t else "no such comparison")
                slot.cite(*t.sources)
                r = t.result
                return {"estimate": r["estimate"], "se": r["se"], "lo": r["lo"], "hi": r["hi"], "n": r["n_common"],
                        "events": r["events"], **_source(t.sources[0])}
            panels.append({"title": "Difference in AUC", "xlabel": "ΔAUC (95% CI)", "reference": 0.0, "xlim": (-0.25, 0.25),
                           "rows": self._forest_block(slot, "Fused − receptor baseline", delta,
                                                      lambda: self.an.summary_delta(self.target, "F", "T0"), self.target)})
        if not any(r["kind"] == "study" for p in panels for r in p["rows"]):
            raise Missing("; ".join(slot.reasons))
        data = pd.concat([pd.DataFrame(p["rows"]).assign(panel=p["title"], block=pd.Series(
            [r["label"] if r["kind"] == "header" else None for r in p["rows"]]).ffill()) for p in panels], ignore_index=True)
        self.source_data("fig4_forest", data[data["kind"] != "header"])
        slot.parts = len(panels)
        slot.caption = ("Forest plot of the area under the receiver operating characteristic curve (AUC) by held-out collection "
                        "with DeLong 95% confidence intervals. Diamonds are DerSimonian-Laird random-effects estimates (AUC "
                        "combined on the logit scale), dashed lines 95% prediction intervals (t distribution, k − 2 = 1 degree of "
                        "freedom, cut at the axis limits). With k = 3 collections, heterogeneity (I²) and both intervals are "
                        "very uncertain." + ("" if self.study == "pcr" else
                                             " I-SPY2 does not record ER and PR, so these two targets have no random-effects estimate."))
        self.figure(slot, "fig4_forest", pf.forest_panels, panels)

    # ------------------------------------------------------------------------------------------- Fig 5
    def _calibration_panel(self, slot: Slot, model: str, target: str) -> dict[str, Any]:
        series, bins, curves = [], [], []
        for g in GROUPS:
            try:
                cell = self.an.cell(model, target, g)
            except Missing as error:
                slot.lack(str(error))
                continue
            y, p = cell.frame["y"].to_numpy(), cell.frame["prob_cal"].to_numpy()
            grid = np.linspace(max(p.min(), 0.001), min(p.max(), 0.999), 60)
            s = {"label": GROUP_NAMES[g].split(" (")[0], "style": pf.COLLECTION_STYLE[g], "prob": p,
                 "bins": stats.binned_calibration(y, p), "curve_x": grid, "curve_y": stats.recalibration_curve(y, p, grid)}
            series.append(s)
            slot.cite(cell.source)
            ident = {"collection": g, "recalibrated": cell.run.recalibrated, **_source(cell)}
            bins.append(s["bins"].assign(**ident))
            curves.append(pd.DataFrame({"predicted": grid, "observed": s["curve_y"], **ident}))
        if not series:
            raise Missing("; ".join(slot.reasons))
        self.source_data("fig5a_calibration_bins", pd.concat(bins, ignore_index=True))
        self.source_data("fig5a_recalibration", pd.concat(curves, ignore_index=True))
        return {"title": f"{MODEL_NAMES[model]}" if self.study == "pcr" else "Triple-negative status", "series": series}

    def fig5(self, slot: Slot) -> None:
        slot.parts = 2
        points = ("(a) Calibration on each held-out collection: points are groups of equal size with 95% Wilson intervals, lines "
                  "logistic fits, the dotted diagonal perfect calibration; the lower panel shows the distribution of predictions. ")
        if self.study == "pcr":
            panel = self._calibration_panel(slot, "F", self.target)
            series, data, treat_all = [], [], None
            for m in ("T0", "R2", "F"):
                try:
                    cell = self.an.cell(m, self.target, PRIMARY_GROUP)
                except Missing as error:
                    slot.lack(str(error))
                    continue
                y, p = cell.frame["y"].to_numpy(), cell.frame["prob_cal"].to_numpy()
                nb, treat_all = stats.net_benefit(y, p, DCA_GRID), stats.net_benefit_treat_all(y, DCA_GRID)
                series.append({"label": MODEL_NAMES[m], "style": pf.MODEL_STYLE[m], "net_benefit": nb})
                data.append(pd.DataFrame({"model": m, "threshold": DCA_GRID, "net_benefit": nb, "treat_all": treat_all,
                                          "patients": len(y), **_source(cell)}))
                slot.cite(cell.source)
            if not series:
                raise Missing("; ".join(slot.reasons))
            self.source_data("fig5b_decision_curve", pd.concat(data, ignore_index=True))
            slot.caption = points + ("(b) Decision curves on I-SPY2: net benefit against assuming a complete response in all or in "
                                     "no patients.")
            self.figure(slot, "fig5_calibration_decision", pf.calibration_dca, panel,
                        {"title": "I-SPY2", "grid": DCA_GRID, "treat_all": treat_all, "series": series}, self.outcome)
        else:
            try:
                panel = self._calibration_panel(slot, "R2", self.target)
            except Missing as error:
                slot.lack(str(error))
                panel = None
            matrix = None
            try:
                m = self._subtype(PRIMARY_GROUP)
                slot.cite(m)
                matrix = {"title": f"I-SPY2, macro AUC {stats.format_ci(m['macro'], m['macro_lo'], m['macro_hi'])}",
                          "names": list(SUBTYPES), "counts": m["counts"], "aucs": [_num(o["auc"]) for o in m["ovr"]]}
                self.source_data("fig5b_confusion", pd.DataFrame(
                    [{"true": a, "predicted": b, "patients": int(m["counts"][i, j]), **_source(m)}
                     for i, a in enumerate(SUBTYPES) for j, b in enumerate(SUBTYPES)]))
            except Missing as error:
                slot.lack(str(error))
            if panel is None and matrix is None:
                raise Missing("; ".join(slot.reasons))
            slot.caption = points + ("(b) Confusion matrix of the four subtypes on I-SPY2 with the share of each true subtype and "
                                     "one-vs-rest AUCs.")
            self.figure(slot, "fig5_calibration_subtype", pf.calibration_confusion, panel, matrix, self.outcome)

    def _subtype(self, held_out: str, scheme: str = "loco") -> dict[str, Any]:
        cell = self.an.cell("R2", SUBTYPE_TARGET, held_out, scheme)
        if cell.frame.filter(like="p_").shape[1] != len(SUBTYPES):
            raise Missing(f"{SUBTYPE_TARGET}: expected {len(SUBTYPES)} classes")
        return self.an.multiclass(cell)

    # ------------------------------------------------------------------------------------------- Fig 6
    def fig6(self, slot: Slot) -> None:
        cell = self.main_cell()
        picks = pc.representative_cases(cell.frame.assign(prob=cell.frame["prob_cal"]), self.info)
        if picks.empty:
            raise Missing("no patient of the primary held-out collection has a known subtype")
        slot.cite(cell.source)
        slot.patient_rows = True
        write_text_atomic(self.out / "private" / "case_key_DO_NOT_PUBLISH.csv",
                          picks[["case", "patient_id"]].to_csv(index=False, lineterminator="\n"))
        public = picks.drop(columns="patient_id")
        self.source_data("fig6_candidates", public.assign(**_source(cell)))
        self.table(slot, "fig6_candidates", pd.DataFrame({
            "Case": public["case"], "Subtype": public["subtype"],
            f"True {self.outcome}": public["true_class"].map({1: "Yes", 0: "No"}), "Selected as": public["probability_rank"],
            "Predicted probability": public["prob"].map(_num), "Prediction": public["correct"].map({True: "Correct", False: "Wrong"})}),
            "Candidate cases", [pc.CASE_RULE + " The final choice among them is manual."])
        slot.parts = len(SUBTYPES)
        slot.caption = (f"Candidate cases on I-SPY2, one part per subtype. {pc.CASE_RULE} Left: early post-contrast image with the lesion mask outlined; "
                        "right: Grad-CAM of the image model for the outcome (mean of the seeds). Scale bar, 20 mm. Add age, "
                        "sequence and plane by hand (journal rule).")
        if not self.opt.render_images:
            slot.lack("images not rendered: run with --render_images where the images and checkpoints are")
            return
        try:
            images = self._case_images(cell, picks)
        except (Missing, OSError, ValueError, TypeError, KeyError, RuntimeError) as error:   # RuntimeError: out of memory
            slot.lack(f"images not rendered: {type(error).__name__}: {error}")
            return
        if self.study == "pcr":
            columns = [(y, r) for y in (1, 0) for r in ("highest", "lowest")]
            names = [f"{'pCR' if y else 'No pCR'}, {r}" for y, r in columns]
        else:
            columns, names = [("highest"), ("lowest")], ["Highest probability", "Lowest probability"]
        cells = {}
        for r in picks.to_dict("records"):
            if r["case"] not in images:
                slot.lack(f"case {r['case']}: no image")
                continue
            image = images[r["case"]]
            j = columns.index((r["true_class"], r["probability_rank"]) if self.study == "pcr" else r["probability_rank"])
            cells[SUBTYPES.index(r["subtype"]), j] = {
                "image": image.image, "mask": image.mask, "cam": image.cam, "spacing_mm": image.spacing_mm,
                "text": f"{r['case']}  p = {r['prob']:.2f}  {'correct' if r['correct'] else 'wrong'}"}
        if cells:
            self.figure(slot, "fig6_cases", pf.cases, SUBTYPES, names, cells, image=True)

    def _predictor(self, cell: Cell) -> tuple[Any, pd.DataFrame]:
        """Image predictor of the fold that held ``cell`` out, and the cohort rows it can read."""
        from mribreast import cli
        from mribreast.models.saliency import to_best_device

        folds = cell.frame["fold"].unique()
        if len(folds) != 1:
            raise Missing("saliency needs the one model that held this collection out")
        config = cell.run.config
        if cell.run.trained_target != cell.run.target:
            raise Missing(f"{cell.run.run_id} evaluates a further output head: saliency and probes need an evaluation of the "
                          "target its training was selected on")
        cohort = cli.build_cohort(config)
        trainer = cli.build_trainers({**config, "branches": ["image"]}, cohort)["image"]
        fold = int(folds[0])
        return to_best_device(trainer.load(self.train_dir(cell) / f"fold_{fold}" / "image", fold)), cohort.frame

    def _case_images(self, cell: Cell, picks: pd.DataFrame) -> dict[str, Any]:
        from mribreast.models.saliency import case_images

        if "image" not in cell.run.models:
            raise Missing("the main evaluation has no image branch")
        predictor, cohort = self._predictor(cell)
        one = cohort.sort_values("study_id").drop_duplicates("patient_id")     # the design has one study per patient
        rows = picks.merge(one, on="patient_id", how="inner", validate="one_to_one")
        positive = int(cell.run.manifest.get("label_definition", {}).get("positive_class", 1))
        return {rows["case"].iloc[i]: image for i, image in case_images(predictor, rows, positive).items()}

    # ------------------------------------------------------------------------------------------- Tables 2-4
    def table2(self, slot: Slot) -> None:
        if self.study == "pcr":
            entries = [({"Held-out collection": GROUP_NAMES[g], "Model": MODEL_NAMES[m]}, m, self.target, g, "loco")
                       for g in GROUPS for m in ("T0", "R2", "F")]
        else:
            entries = [({"Target": TARGET_NAMES[t], "Held-out collection": GROUP_NAMES[g]}, "R2", t, g, "loco")
                       for t in RECEPTOR_TARGETS for g in GROUPS]
        rows = self.metric_rows(slot, entries)
        if not rows:
            raise Missing("; ".join(slot.reasons))
        self.table(slot, "table2_performance", rows, "Discrimination and calibration on each held-out collection",
                   ["AUC with DeLong and Brier score with bootstrap 95% CI; percentages with n/N and Wilson 95% CI at the threshold "
                    "chosen inside the training collections.", self.calibration_note(slot),
                    "I-SPY2 does not record ER and PR." if self.study == "receptor" else "", ABBREVIATIONS])
        if self.study == "receptor":
            rows = []
            for g in GROUPS:
                try:
                    m = self._subtype(g)
                except Missing as error:
                    slot.lack(str(error))
                    rows.append({"Held-out collection": GROUP_NAMES[g], "Macro AUC (95% CI)": "pending"})
                    continue
                slot.cite(m)
                rows.append({"Held-out collection": GROUP_NAMES[g], "Patients, n": m["n"],
                             "Macro AUC (95% CI)": stats.format_ci(m["macro"], m["macro_lo"], m["macro_hi"]),
                             **{f"{s} vs rest": f"{_ci(o)}; n = {n}" for s, o, n in zip(SUBTYPES, m["ovr"], m["class_n"])},
                             **_source(m)})
            if any("Patients, n" in r for r in rows):
                self.table(slot, "table2_subtype", rows, "Four-class subtype (macro one-vs-rest AUC, bootstrap CI)")

    def table3(self, slot: Slot) -> None:
        main = self.an.primary
        rows = [self.test_row(slot, main, {"Analysis": "Primary (pre-specified)"})]
        families = ({"other collections": "Other collections", "image alone": "Image alone", "strict pCR": "Strict pCR definition"}
                    if self.study == "pcr" else {"other collections": "Other collections", "other targets": "Other targets",
                                                 "added to age": "Added value to age"})
        for t in self.an.tests:
            if t.family in families:
                rows.append(self.test_row(slot, t, {"Analysis": families[t.family] + (f": {TARGET_NAMES[t.target]}"
                                                                                     if t.family == "other targets" else "")}))
        if all(r["Difference or AUC (95% CI)"] == "pending" for r in rows):
            raise Missing("; ".join(slot.reasons))
        self.table(slot, "table3_comparisons", rows, "Primary and secondary comparisons",
                   ["Two-sided DeLong tests on the patients both models evaluated (paired) or against a fixed AUC. "
                    + self.q_note(), "The remaining secondary tests are in Table 4 and the supplement; they share this q family.",
                    "A non-significant difference is not evidence of equivalence.", ABBREVIATIONS], self.TEST_HIDDEN)
        if self.study == "receptor":
            rows = []
            for t, (auc, lo, hi) in SAHA_2018.items():
                row = {"Target": TARGET_NAMES[t], "Saha 2018, hold-out, n = 461 (literature)": stats.format_ci(auc, lo, hi)}
                try:
                    cell = self.an.cell("R2", t, "DUKE", "internal:DUKE")
                    m = self.an.metrics(cell)
                    slot.cite(cell.source)
                    row.update({"This study, Duke internal cross-validation": _ci(m), "Patients, n (events)":
                                f"{m['n']} ({m['events']})", **_source(cell)})
                except Missing as error:
                    slot.lack(str(error))
                    row["This study, Duke internal cross-validation"] = "pending"
                rows.append(row)
            if any("train_id" in r for r in rows):
                self.table(slot, "table3_saha", rows, "Comparison with Saha 2018 on Duke",
                           ["Descriptive, not tested: other patients, label rules and validation. Our values pool the out-of-fold "
                            "predictions of a patient-grouped cross-validation inside Duke."])

    def table4(self, slot: Slot) -> None:
        if self.study == "receptor":
            entries = [({"Data": "TCGA, external test", "Target": TARGET_NAMES[t]}, "R2", t, EXTERNAL, "final")
                       for t in RECEPTOR_TARGETS]
            entries.append(({"Data": "Duke, internal cross-validation", "Target": TARGET_NAMES["grade3"]}, "R2", "grade3", "DUKE",
                            "internal:DUKE"))
            rows = self.metric_rows(slot, entries)
            if not rows:
                raise Missing("; ".join(slot.reasons))
            try:
                m = self._subtype(EXTERNAL, "final")
                slot.cite(m)
                rows.insert(5, {"Data": "TCGA, external test", "Target": "Subtype, macro one-vs-rest", "Patients, n": m["n"],
                                "AUC (95% CI)": stats.format_ci(m["macro"], m["macro_lo"], m["macro_hi"]), **_source(m)})
            except Missing as error:
                slot.lack(str(error))
            self.table(slot, "table4_external", rows, "External test on TCGA and grade 3 in Duke",
                       ["The final model, trained on all development collections, was applied once to TCGA; descriptive, not "
                        "tested. Grade 3 pools the out-of-fold predictions of the cross-validation inside Duke.",
                        self.calibration_note(slot), ABBREVIATIONS])
            return
        rows, known = [], 0
        for g in GROUPS:
            for s in SUBTYPES:
                row: dict[str, Any] = {"Held-out collection": GROUP_NAMES[g], "Subtype": s}
                for model, name in (("R2", "Image model AUC (95% CI)"), ("F", "Fused AUC (95% CI)")):
                    try:
                        cell = self.an.cell(model, self.target, g)
                    except Missing as error:
                        slot.lack(str(error))
                        row[name] = "pending"
                        continue
                    m = self.an.metrics(cell, s)
                    known += 1
                    slot.cite(cell.source)
                    if model == "F" or "Patients, n" not in row:
                        row.update({"Patients, n": m["n"], "pCR, n (%)": f"{m['events']} ({100 * m['events'] / m['n']:.0f})"
                                    if m["n"] else "0"})
                    small = min(m["events"], m["n"] - m["events"]) < 10 and np.isfinite(m["auc"])
                    row[name] = _ci(m) + ("†" if small else "")
                    row.update(_source(cell))
                t = self.an.test("strata", self.target, g, "F", "T0", s)
                if t.status == "done":
                    r = t.result
                    row.update({"Fused − receptor baseline, ΔAUC (95% CI)": stats.format_ci(r["estimate"], r["lo"], r["hi"]),
                                "P value": self.journal.p(t.p), "q value": self.journal.p(t.q)})
                else:
                    row["Fused − receptor baseline, ΔAUC (95% CI)"] = t.status
                    if t.status == "pending":
                        slot.lack(t.reason)
                rows.append(row)
        if not known:
            raise Missing("; ".join(slot.reasons))
        self.table(slot, "table4_strata", rows, "Performance within receptor subtypes",
                   ["The image model does not read the receptor status. Not estimable: fewer than two patients in a class. "
                    "† Fewer than 10 patients in a class: the DeLong interval and P value are unreliable.",
                    self.q_note(), ABBREVIATIONS])

    def table5(self, slot: Slot) -> None:
        slot.status = "manual"
        lit = "lit-pcr-neoadjuvant.md" if self.study == "pcr" else "lit-receptor-subtype-grade.md"
        slot.reasons = [f"written by hand from docs/research/{lit}; mark internal versus cross-site validation"]

    # ------------------------------------------------------------------------------------------- supplement
    def s1(self, slot: Slot) -> None:
        other = self.an.other_init
        if self.study == "pcr":
            wanted = [(self.target, m) for m in ("R2", *COMPARATORS, other, "RAD+T0", "T0", "F")]
        else:
            wanted = [(self.target, m) for m in ("R2", "AGE", "AGE+R2", *COMPARATORS, other)]
            wanted += [(t, m) for t in RECEPTOR_TARGETS[1:] for m in ("R2", "AGE", "AGE+R2", "R2-2D", "RAD")]
        rows, known = [], 0
        for target, model in wanted:
            for g in GROUPS:
                name = MODEL_NAMES.get(model, "3D CNN, initialisation not chosen")
                row = {"Target": TARGET_NAMES[target], "Model": name, "Held-out collection": GROUP_NAMES[g]}
                if not recorded(target, g):
                    rows.append({**row, "AUC (95% CI)": "not recorded"})
                    continue
                try:
                    cell = self.an.cell(model, target, g)
                except Missing as error:
                    slot.lack(str(error))
                    rows.append({**row, "AUC (95% CI)": "pending"})
                    continue
                m = self.an.metrics(cell)
                slot.cite(cell.source)
                known += 1
                row.update({"Patients, n (events)": f"{m['n']} ({m['events']})", "AUC (95% CI)": _ci(m), **_source(cell)})
                against = {"RAD+T0": "T0", "AGE+R2": "AGE"}.get(model, "R2")
                t = self.an.test("added to age" if model == "AGE+R2" else "model comparison", target, g, model, against)
                if t and t.status == "done":
                    r = t.result
                    row.update({"Compared with": MODEL_NAMES[against], "ΔAUC (95% CI)": stats.format_ci(r["estimate"], r["lo"], r["hi"]),
                                "Common patients, n": r["n_common"], "Not in both, n": r["lost_a"] + r["lost_b"],
                                "P value": self.journal.p(t.p), "q value": self.journal.p(t.q)})
                rows.append(row)
        if not known:
            raise Missing("; ".join(slot.reasons))
        if self.study == "pcr":
            rows = [{k: v for k, v in r.items() if k != "Target"} for r in rows]
        self.table(slot, "S1_models", rows, "All models",
                   ["ΔAUC on the patients both models evaluated (paired DeLong). " + self.q_note(),
                    "Comparisons are tested for triple-negative status only; other targets are descriptive."
                    if self.study == "receptor" else "", ABBREVIATIONS])

    def s2(self, slot: Slot) -> None:
        rows, forest, data = [], [], []
        for t in (t for t in self.an.tests if t.family == "pooling"):
            rows.append(self.test_row(slot, t, {}))
            forest.append({"kind": "header", "label": f"Held out: {GROUP_NAMES[t.held_out]}"})
            for label, variant in (("All training collections", t.variant_a),
                                   (f"{GROUP_NAMES[t.variant_b[0].split(':')[1]]} only", t.variant_b)):
                try:
                    cell = self.an.cell("R1", t.target, t.held_out, "loco", variant)
                except Missing as error:
                    slot.lack(str(error))
                    forest.append({"kind": "pending", "label": label})
                    continue
                m = self.an.metrics(cell)
                forest.append({"kind": "study", "label": label, "estimate": m["auc"], "lo": m["auc_lo"], "hi": m["auc_hi"]})
                data.append({"held_out": t.held_out, "training": label, "patients": m["n"], "events": m["events"], "auc": m["auc"],
                             "auc_lo": m["auc_lo"], "auc_hi": m["auc_hi"], **_source(cell)})
        if not data:
            raise Missing("; ".join(slot.reasons))
        self.source_data("S2_pooling", pd.DataFrame(data))
        self.table(slot, "S2_pooling", rows, "Pooled versus single-collection training (frozen MRI-CORE features, logistic regression)",
                   [self.q_note()], self.TEST_HIDDEN)
        slot.caption = ("AUC with DeLong 95% confidence interval of the frozen-feature model trained on all other collections or on "
                        "one collection; the dotted line is chance.")
        self.figure(slot, "S2_pooling", pf.forest_panels,
                    [{"title": "", "xlabel": "AUC (95% CI)", "reference": 0.5, "rows": forest, "xlim": (0.2, 1.0)}])

    def s4(self, slot: Slot) -> None:
        folder = self.opt.segmentation_dir
        path = Path(folder) / "esm_s4_segmentation.csv" if folder else None
        if path is None or not path.is_file():
            slot.lack("segmentation evaluation not given (--segmentation_dir with esm_s4_segmentation.csv)")
        else:
            raw = pd.read_csv(path)
            frame = pd.DataFrame({"Method": raw["method"], "Held-out collection": raw["collection"], "Lesion size": raw["size_bin"],
                                  "Cases, n": raw["n_items"], "Evaluated, n": raw["n_evaluated"],
                                  "Dice, median (IQR)": [f"{_num(a)} ({_num(b)}–{_num(c)})" for a, b, c in
                                                         zip(raw["dice_median"], raw["dice_q1"], raw["dice_q3"])],
                                  "Empty masks, %": [_num(100 * v, 1) for v in raw["empty_rate"]]})
            self.table(slot, "S4_segmentation", frame, "Segmentation on held-out expert masks")
            if not raw["method"].astype(str).str.contains("nnu", case=False).any():
                slot.lack("no nnU-Net rows in the segmentation evaluation")
        cells = [self.main_cell(g) for g in GROUPS]
        manifest = cells[0].run.config.get("mask_manifest_file")
        if manifest and Path(manifest).is_file():
            frame = pc.segmentation_qc(Path(manifest), [p for c in cells for p in c.frame["patient_id"]])
            frame["Collection"] = frame["Collection"].map(COLLECTION_NAMES)
            self.table(slot, "S4_mask_origin", frame, "Origin and quality control of the masks of the analysed patients")
            slot.cite(*(c.source for c in cells))
        else:
            slot.lack("mask manifest not readable here")

    def s5(self, slot: Slot) -> None:
        def probe(name: str, features: pd.DataFrame, columns: Sequence[str], source: Mapping[str, str]) -> None:
            patients = set(p for g in GROUPS for p in self.main_cell(g).frame["patient_id"])
            table, folds = pc.collection_probe(features[features["patient_id"].isin(patients)], columns, seed=self.opt.seed % 2 ** 31)
            slot.cite(source)
            probes.append(table.assign(Representation=name, folds=folds, **_source(source)))
        probes: list[pd.DataFrame] = []
        try:
            run, branch = self.book.find("R1", self.target)
            path = run.config.get("pooled_mricore_file")
            if not path or not Path(path).is_file():
                raise Missing("pooled_mricore_file of the R1 run not readable here")
            features, columns = pc.feature_table(Path(path), "mricore_")
            probe("Frozen MRI-CORE features (R1)", features, columns,
                  {"train_id": run.train_id, "eval_id": run.path.name, "branch": branch})
        except (Missing, ValueError) as error:
            slot.lack(f"R1 probe: {error}")
        if self.opt.render_images:
            from mribreast.models.saliency import penultimate_features

            for g in GROUPS:
                try:
                    cell = self.main_cell(g)
                    predictor, cohort = self._predictor(cell)
                    features = penultimate_features(predictor, cohort)
                    probe(f"Image model held out on {GROUP_NAMES[g]} (R2, seed 1)", features,
                          [c for c in features if c.startswith("r2_")], cell.source)
                except (Missing, OSError, ValueError, TypeError, KeyError, RuntimeError) as error:   # RuntimeError: out of memory
                    slot.lack(f"R2 probe ({g}): {type(error).__name__}: {error}")
        else:
            slot.lack("R2 probe: needs the images (--render_images)")
        if probes:
            frame = pd.concat(probes, ignore_index=True)
            self.table(slot, "S5_collection_probe", pd.DataFrame({
                "Representation": frame["Representation"], "Collection": frame["Collection"], "Patients, n": frame["Patients"],
                "One-vs-rest AUC": frame["auc"].map(_num), "raw_auc": frame["auc"], **{k: frame[k] for k in SOURCE_COLUMNS}}),
                "Collection classifier on the image representations",
                [f"Multinomial logistic regression, patient-grouped {int(frame['folds'].max())}-fold cross-validation. Values near 1 "
                 "mean that the representation identifies the collection. Documentation only, no test. The probe also sees patients "
                 "the image model was trained on."])
        rows = []
        for g in GROUPS:
            try:
                cell = self.main_cell(g)
            except Missing as error:
                slot.lack(str(error))
                continue
            info = self.info.reindex(cell.frame["patient_id"])
            for key, name in (("manufacturer", "Vendor"), ("field_strength", "Field strength")):
                values = info[key].to_numpy()
                for value in sorted({v for v in values if pd.notna(v)}, key=str):
                    part = cell.frame[values == value]
                    y = part["y"].to_numpy()
                    ok = min(y.sum(), len(y) - y.sum()) >= 2
                    a = dict(zip(("auc", "se", "auc_lo", "auc_hi"), stats.delong_ci(y, part["prob"].to_numpy()))) if ok else {}
                    rows.append({"Held-out collection": GROUP_NAMES[g], "Group": name,
                                 "Value": f"{value:g} T" if key == "field_strength" else value, "Patients, n (events)":
                                 f"{len(y)} ({int(y.sum())})", "AUC (95% CI)": _ci(a), **_source(cell)})
        if rows:
            self.table(slot, "S5_acquisition", rows, f"{MODEL_NAMES[self.an.main_model]} by vendor and field strength",
                       ["Descriptive, not tested."])
        else:
            slot.lack("vendor and field strength recorded in no input file")

    def s6(self, slot: Slot) -> None:
        families = {"strict pCR": "Strict pCR definition", "phase selection": "Phases by index instead of time",
                    "lesion location": "Duke lesions from annotation boxes"}
        rows = [self.test_row(slot, t, {"Analysis": families[t.family]}) for t in self.an.tests if t.family in families]
        if any(r["Difference or AUC (95% CI)"] != "pending" for r in rows):
            self.table(slot, "S6_sensitivity", rows, "Sensitivity analyses", [self.q_note()], self.TEST_HIDDEN)
        if self.study == "pcr":
            self.treatment_arm(slot)
        model = self.an.main_model
        seeds = sorted({v for r in self.book.runs for v in r.variant if v.startswith("seed:")})
        rows = []
        for g in GROUPS:
            values = []
            for variant in ((), *((s,) for s in seeds)):
                try:
                    cell = self.an.cell(model, self.target, g, "loco", variant)
                except Missing:
                    continue
                values.append((PRIMARY_SEED if not variant else int(variant[0].split(":")[1]), self.an.metrics(cell)["auc"], cell))
            if len(values) < 5:
                slot.lack(f"seed spread on {GROUP_NAMES[g]}: {len(values)} of 5 pre-specified seeds evaluated")
                continue
            aucs = np.array([v[1] for v in values])
            slot.cite(*(v[2].source for v in values))
            rows.append({"Held-out collection": GROUP_NAMES[g], "Seeds": len(values), "AUC, primary seed": _num(values[0][1]),
                         "AUC, mean (SD)": f"{_num(aucs.mean())} ({_num(aucs.std(ddof=1), 3)})",
                         "AUC, range": f"{_num(aucs.min())}–{_num(aucs.max())}",
                         "raw_values": "; ".join(f"{s}:{a:.4f}" for s, a, _ in values)})
        self.table(slot, "S6_seeds", rows, f"Spread over the seeds of the outer procedure ({MODEL_NAMES[model]})",
                   ["Folds are fixed by collection; the seed changes the inner splits and the initialisation."])
        rows = []
        for g in GROUPS:
            try:
                cell = self.an.cell(model, self.target, g)
            except Missing:
                continue
            aucs = self.member_aucs(cell)
            if len(aucs) < 2:
                continue
            slot.cite(cell.source)
            values = np.array(list(aucs.values()))
            rows.append({"Held-out collection": GROUP_NAMES[g], "Members": len(values),
                         "AUC, ensemble (reported model)": _num(self.an.metrics(cell)["auc"]),
                         "AUC of one member, mean (SD)": f"{_num(values.mean())} ({_num(values.std(ddof=1), 3)})",
                         "AUC of one member, range": f"{_num(values.min())}–{_num(values.max())}",
                         "raw_values": "; ".join(f"{s}:{a:.4f}" for s, a in aucs.items())})
        self.table(slot, "S6_members", rows, f"Spread over the training seeds inside the ensemble ({MODEL_NAMES[model]})",
                   ["Same inner splits for every member: initialisation, sampling and augmentation vary, the inner split "
                    "does not. Not the same as repeating the outer procedure with other seeds."])

    def treatment_arm(self, slot: Slot) -> None:
        """T0+arm against T0 inside I-SPY2 (:mod:`.treatment_arm`): a side analysis, no member of the q family."""
        from mribreast.reporting import treatment_arm as ta

        path = self.opt.ispy2_clinical_file
        if path is None or not Path(path).is_file():
            slot.lack("I-SPY2 treatment arm added to the receptor baseline: clinical table not given (--ispy2_clinical_file)")
            return
        try:
            cell = self.an.cell("T0", self.target, "ISPY2")
            r = ta.analyse(Path(path), dict(zip(cell.frame["patient_id"], cell.frame["y"].astype(int))))
        except (Missing, ValueError) as error:
            slot.lack(f"I-SPY2 treatment arm: {error}")
            return
        slot.cite(cell.source)
        self.numbers["treatment_arm"] = r
        rows = [{"Model": MODEL_NAMES[m], "Patients, n (events)": f"{r['n']} ({r['events']})",
                 "AUC (95% CI)": stats.format_ci(r["models"][m]["auc"], r["models"][m]["lo"], r["models"][m]["hi"])}
                for m in ("T0", "T0+arm")]
        d = r["difference"]
        rows[1].update({"ΔAUC (95% CI)": stats.format_ci(d["estimate"], d["lo"], d["hi"]), "P value": self.journal.p(d["p"])})
        self.table(slot, "S6_treatment_arm", rows, "Treatment arm added to the receptor baseline, I-SPY2 only",
                   [f"Patient-grouped {r['folds']}-fold cross-validation inside I-SPY2, so the receptor baseline is refitted here and differs "
                    "from the one of the held-out analysis. The arm was assigned after the MRI and depends on the subtype: this is "
                    "no pre-treatment prediction model. Paired DeLong, unadjusted P value, side analysis outside the q family.",
                    f"Arms with fewer than {r['min_arm']} patients in the fit rows of a fold were pooled. Arm not recorded: "
                    f"{r['missing_arm']} patients."])
        self.table(slot, "S6_arms", [{"Arm": a["arm"], "Patients, n": a["patients"],
                                      "pCR, n (%)": f"{a['pcr']} ({100 * a['pcr'] / a['patients']:.0f})",
                                      "Folds with an own level": f"{a['folds_with_own_level']} of {r['folds']}"} for a in r["arms"]],
                   "Patients and pCR per I-SPY2 treatment arm", ["Descriptive."])

    @staticmethod
    def member_aucs(cell: Any) -> dict[int, float]:
        """AUC of every ensemble member on one held-out collection (empty without ``predictions_members.csv``)."""
        path = cell.run.path / "predictions_members.csv"
        if not path.is_file():
            return {}
        rows = pd.read_csv(path, dtype={"patient_id": str})
        rows = rows[(rows["branch"] == cell.branch) & rows["patient_id"].isin(set(cell.frame["patient_id"]))]
        y = cell.frame.set_index("patient_id")["y"]
        return {int(s): float(stats.delong_ci(y[part["patient_id"]].to_numpy(), part["probability_raw"].to_numpy())[0])
                for s, part in rows.groupby("seed")}

    def s8(self, slot: Slot) -> None:
        runs = {}
        names = ("T0", "R2", "F", "R1", "R1-mt", "R2-seg", "R2-2D", "R3", "RAD") if self.study == "pcr" else (
            "AGE", "R2", "AGE+R2", "R1", "R1-mt", "R2-seg", "R2-2D", "R3", "RAD")
        for m in names:
            try:
                run, branch = self.book.find(m, self.target)
            except Missing as error:
                slot.lack(str(error))
                continue
            runs[m] = run
            slot.cite({"train_id": run.train_id, "eval_id": run.path.name})
        if not runs:
            raise Missing("; ".join(slot.reasons))
        if not any(k in str(r.manifest.get("environment", {})).lower() for r in runs.values() for k in ("gpu", "cuda_device")):
            slot.lack("hardware is not recorded in the manifests: add it by hand")
        self.table(slot, "S8_model_details", pc.model_details(runs), "Model and training details",
                   ["Settings as resolved by the code. " + "; ".join(f"{m}, {MODEL_NAMES[m]}" for m in runs) + "."])

    def s9(self, slot: Slot) -> None:
        """Oncotype negative result: campaign v2 only."""
        root = self.opt.oncotype_root
        if root is None or not Path(root).is_dir():
            raise Missing("campaign v2 has no results here (--oncotype_root runs/campaign_v2/validation); never filled from v1")
        parts = [p.lower() for p in Path(root).resolve().parts]
        if frozen_marker(root) or "archive" in parts or any(a == "runs" and b == "campaign" for a, b in zip(parts, parts[1:])):
            raise Missing("refused: this is the frozen v1 campaign (Duke boxes read with the wrong slice order)")
        runs, _ = load_runs(Path(root))
        try:
            b1, a1 = match_run(runs, ONCOTYPE_B1), match_run(runs, ONCOTYPE_A1)
        except ValueError as error:
            raise Missing(f"pre-specified Oncotype runs not found: {error}") from error
        if box_reading(b1.config) != "tcia" or b1.config.get("box_convention") != "tcia":
            raise Missing("refused: the reference run does not state box_convention=tcia (v1 box reading)")
        rows = []
        for name, run, branch in (("Clinical model (A1)", a1, "tabular"), ("Image model (B1)", b1, "image"),
                                  ("Fused model (B1)", b1, "fusion")):
            m = model_metrics(run.frame(branch), self.opt.n_boot, self.opt.seed)
            rows.append({"Model": name, "Patients, n (events)": f"{m['n_patients']} ({m['n_events']})", "AUC (95% CI)": _ci(m),
                         "train_id": run.train_id, "eval_id": run.path.name, "branch": branch})
        d = compare(b1.frame("fusion"), a1.frame("tabular"))
        rows.append({"Model": "Fused (B1) − clinical (A1), pre-specified primary comparison", "Patients, n (events)": str(d["n_common"]),
                     "AUC (95% CI)": stats.format_ci(d["delta"], d["delta_lo"], d["delta_hi"]), "P value": self.journal.p(d["p"]),
                     "train_id": b1.train_id, "eval_id": b1.path.name, "branch": "fusion"})
        slot.cite(*({"train_id": r.train_id, "eval_id": r.path.name} for r in (a1, b1)))
        self.table(slot, "S9_oncotype", rows, "Oncotype DX recurrence score > 18 (pre-specified earlier analysis, Duke only)",
                   ["Separate analysis under its own plan (patient-grouped nested cross-validation, pooled out-of-fold predictions, "
                    "bootstrap CI); not part of the hypotheses or the q family of this paper."])

    # ------------------------------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        for args in (("fig1", "Flowchart", self.fig1), ("fig2", "Study design", self.fig2, 2),
                     ("fig3", "ROC curves per held-out collection", self.fig3), ("fig4", "Forest plot", self.fig4),
                     ("fig5", "Calibration and decision curve" if self.study == "pcr" else "Calibration and subtype", self.fig5),
                     ("fig6", "Representative cases", self.fig6), ("table1", "Characteristics per collection", self.table1),
                     ("table2", "Performance per held-out collection", self.table2), ("table3", "Comparisons", self.table3),
                     ("table4", "Receptor strata" if self.study == "pcr" else "External test and grade 3", self.table4),
                     ("table5", "Prior studies", self.table5), ("S1", "All models", self.s1),
                     ("S2", "Does pooling help", self.s2), ("S3", "Data partitions", self.s3), ("S4", "Segmentation", self.s4),
                     ("S5", "Site probe and acquisition groups", self.s5), ("S6", "Sensitivity analyses", self.s6),
                     ("S7", "Data sets", self.s7), ("S8", "Model and training details", self.s8)):
            self.build(*args)
        if self.study == "receptor":
            self.build("S9", "Oncotype DX (negative result)", self.s9)
        problems = place(self.slots, self.journal)
        return self._write(problems)

    def label(self, slot: Slot, kind: str) -> str:
        """``Table 2``, ``Fig. 3``, ``ESM Table S1``, ``Figure S2``."""
        kind = "Fig." if kind == "Figure" and self.journal.key == "eur-radiol" else kind
        if slot.placement == "supplement":
            return f"{self.journal.supplement_prefix}{kind} {slot.number}"
        if slot.placement == "repository":
            return f"Repository {kind.lower()} {slot.id}"
        return slot.number if slot.id.startswith("table") == (kind == "Table") else f"{kind} for {slot.number}"

    def head_note(self, slot: Slot) -> str:
        """Which targets of the slot are heads of a network whose checkpoints were selected on another target."""
        heads: dict[str, set[str]] = {}
        for run in self.book.runs:
            if run.run_id in slot.sources and run.trained_target != run.target:
                heads.setdefault(run.trained_target, set()).add(run.target)

        def name(key: str) -> str:
            return TARGET_NAMES.get(key, key)
        return " ".join(f"{', '.join(sorted(map(name, targets)))}: further output heads of the network trained with "
                        f"{name(main)} as main target; its checkpoints were selected on {name(main)}, not on these targets."
                        for main, targets in sorted(heads.items()))

    def _write(self, problems: list[str]) -> dict[str, Any]:
        for s in self.slots:
            note = self.head_note(s)
            if note:
                s.caption = f"{s.caption} {note}".strip() if s.figures else s.caption
                for t in s.tables:
                    t["notes"].append(note)
            for k, t in enumerate(s.tables):
                title = f"{self.label(s, 'Table')}{'abcdefgh'[k] if len(s.tables) > 1 else ''}. {t['title']}" + (f" [INCOMPLETE: {len(s.reasons)} item(s) pending]" if s.status == "incomplete"
                                                       else "")
                frame = t["frame"].astype(object).where(t["frame"].notna(), "")
                write_text_atomic(self.out / "tables" / f"{t['name']}.csv", frame.to_csv(index=False, lineterminator="\n"))
                notes = "\n\n".join([*t["notes"], f"<!-- sources: {', '.join(sorted(s.sources))} -->"])
                write_text_atomic(self.out / "tables" / f"{t['name']}.md", f"**{title}**\n\n{_md(frame, t['columns'])}\n\n{notes}\n")
        from mribreast.reporting.pooled_text import checklist_evidence, report

        slots = pd.DataFrame([{"slot": s.id, "number": s.number, "placement": s.placement, "status": s.status, "title": s.title,
                               "files": "; ".join([*(f"tables/{t['name']}.md" for t in s.tables), *(f"figures/{f}" for f in s.figures)]),
                               "reasons": "; ".join(s.reasons), "sources": "; ".join(sorted(s.sources)),
                               "estimated_pages": s.pages, "patient_level_rows": s.patient_rows} for s in self.slots])
        write_text_atomic(self.out / "slots.csv", slots.to_csv(index=False, lineterminator="\n"))
        evidence = checklist_evidence(self.slots)
        write_text_atomic(self.out / "checklist_evidence.csv", evidence.to_csv(index=False, lineterminator="\n"))
        if len(self.formats) and self.journal.key == "radiology-ai" and "png" in self.formats:
            problems.append("PNG is not accepted at revision by Radiology: Artificial Intelligence")
        text, abstract, summary = report(self, problems, evidence)
        problems += text_limits(self.journal, abstract, summary)
        text = text.replace("@@PROBLEMS@@", "\n".join(f"* {p}" for p in problems) or "* none")
        numbers = {"study": self.study, "journal": describe(self.journal), "limits": problems, "warnings": self.warnings,
                   "slots": {s.id: {"status": s.status, "number": s.number, "reasons": s.reasons, "sources": sorted(s.sources)}
                             for s in self.slots},
                   "tests": [{"id": t.id, "role": t.role, "family": t.family, "status": t.status, "reason": t.reason, **t.result,
                              "sources": t.sources} for t in self.an.tests],
                   "q_provisional": bool(self.an.pending_tests), "metrics": list(self.an._metrics.values()), **self.numbers,
                   "models_used": {k: sorted(v) for k, v in self.book.used.items()},
                   "evaluated_heads": {r.run_id: {"head": r.target, "selected_on": r.trained_target} for r in self.book.runs
                                       if r.trained_target != r.target}}
        write_json_atomic(self.out / "numbers.json", _json_clean(numbers))
        write_text_atomic(self.out / "paper_report.md", text)
        return {"out_dir": str(self.out), "status": {s.id: s.status for s in self.slots}, "limits": problems, "warnings": self.warnings}


def study_paper(study: str, journal: str, validation_root: Path, out: Path, options: Options | None = None) -> dict[str, Any]:
    """Write all slots of one paper below ``out`` (``tables/ figures/ source_data/ private/ slots.csv numbers.json
    checklist_evidence.csv paper_report.md``)."""
    marker = frozen_marker(out)
    if marker is not None:
        raise ValueError(f"{out} is inside the frozen results tree {marker.parent}")
    return Paper(study, JOURNALS[journal], Path(validation_root), Path(out), options or Options()).run()
