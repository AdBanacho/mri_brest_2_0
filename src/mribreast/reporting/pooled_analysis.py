"""Pre-specified statistics of the pooled papers (docs/article/analysis-plan-pooled.md sections 2, 4 and 5).

:func:`pre_specified` is the plan as data: the one primary test of a paper and every secondary test. :class:`Analysis`
evaluates them on the held-out collections. A test whose input is absent stays in the list as ``pending`` with the
reason; a test with fewer than two patients in a class is ``not estimable``. Benjamini-Hochberg q-values cover all
secondary tests of one paper together, and are provisional while any of them is pending."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from mribreast.reporting import meta, stats
from mribreast.reporting.pooled_cohort import SUBTYPES
from mribreast.reporting.pooled_runs import GROUPS, Book, Cell, Missing

PRIMARY_GROUP = "ISPY2"
MAIN_TARGET = {"pcr": "pcr_pooled", "receptor": "tn_hr"}
STRICT_TARGET = "pcr_pooled_strict"
SUBTYPE_TARGET = "subtype4_hr"
RECEPTOR_TARGETS = ("tn_hr", "hr_pos", "her2_pos", "er_pos", "pr_pos")
TARGET_NAMES = {"pcr_pooled": "pCR", STRICT_TARGET: "pCR, strict (ypT0 ypN0)", "tn_hr": "Triple-negative", "hr_pos": "HR+",
                "her2_pos": "HER2+", "er_pos": "ER+", "pr_pos": "PR+", "grade3": "Grade 3", SUBTYPE_TARGET: "Subtype (4 classes)"}
#: collections that never record a target, so no test on them is pre-specified
NO_LABELS = {"er_pos": ("ISPY2",), "pr_pos": ("ISPY2",)}


def recorded(target: str, held_out: str) -> bool:
    """False where a collection does not record the target: such a cell is "not recorded", never "pending"."""
    return held_out not in NO_LABELS.get(target, ())


#: image models compared with R2 (plan section 4, "Both", item 2); the other R2 initialisation is added at run time
COMPARATORS = ("R1", "R1-mt", "R2-seg", "R3", "R2-2D", "RAD")
#: Saha 2018 (Br J Cancer, doi:10.1038/s41416-018-0185-8), Duke hold-out of 461 patients: AUC (95% CI) as verified in
#: docs/research/lit-receptor-subtype-grade.md. Literature values, shown next to ours, never tested against.
SAHA_2018 = {"tn_hr": (0.654, 0.589, 0.720), "er_pos": (0.649, 0.591, 0.705), "pr_pos": (0.622, 0.569, 0.674),
             "her2_pos": (0.500, 0.433, 0.567)}


@dataclass
class Test:
    """``a`` versus ``b`` (paired DeLong), or ``a`` versus ``reference`` (DeLong) when ``b`` is ``None``."""
    __test__ = False          # not a pytest class
    id: str
    family: str
    target: str
    held_out: str
    a: str
    b: str | None = None
    reference: float = 0.5
    role: str = "secondary"
    variant_a: tuple[str, ...] = ()
    variant_b: tuple[str, ...] = ()
    subtype: str | None = None
    scheme: str = "loco"
    status: str = "pending"
    reason: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    sources: list[dict[str, str]] = field(default_factory=list)

    @property
    def p(self) -> float:
        return float(self.result.get("p", math.nan))

    @property
    def q(self) -> float:
        return float(self.result.get("q", math.nan))


def pre_specified(study: str, other_init: str = "R2-pre|R2-scratch") -> list[Test]:
    target, tests = MAIN_TARGET[study], []

    def add(family: str, a: str, b: str | None = None, groups: Iterable[str] = GROUPS, tgt: str = target, **kw: Any) -> None:
        for g in groups:
            tail = "".join(f":{x}" for x in (kw.get("subtype"), *kw.get("variant_a", ())) if x)
            tests.append(Test(f"{family}:{tgt}:{g}:{a}{'-vs-' + b if b else ''}{tail}", family, tgt, g, a, b, **kw))
    others = [g for g in GROUPS if g != PRIMARY_GROUP]
    if study == "pcr":
        add("primary", "F", "T0", (PRIMARY_GROUP,), role="primary")
        add("other collections", "F", "T0", others)
        for s in SUBTYPES:
            add("strata", "F", "T0", subtype=s)
        add("image alone", "R2")
        add("strict pCR", "F", "T0", tgt=STRICT_TARGET)
        add("model comparison", "RAD+T0", "T0")
    else:
        add("primary", "R2", None, (PRIMARY_GROUP,), role="primary")
        add("other collections", "R2", None, others)
        for t in RECEPTOR_TARGETS[1:]:
            # "where available" (plan section 3): I-SPY2 records HR but neither ER nor PR
            add("other targets", "R2", None, [g for g in GROUPS if recorded(t, g)], tgt=t)
        add("grade", "R2", None, ("DUKE",), tgt="grade3", scheme="internal:DUKE")
        add("added to age", "AGE+R2", "AGE")
    for m in (*COMPARATORS, other_init):
        add("model comparison", m, "R2")
    add("pooling", "R1", "R1", ("DUKE",), variant_b=("train:ISPY2",))
    add("pooling", "R1", "R1", ("ISPY2",), variant_b=("train:DUKE",))
    add("lesion location", "R2", "R2", variant_a=("duke-box",))
    add("phase selection", "R2", "R2", variant_a=("phase-index",))
    return tests


class Analysis:
    def __init__(self, study: str, book: Book, info: pd.DataFrame, n_boot: int = 2000, seed: int = 20261201):
        if n_boot < 100:
            raise ValueError("n_boot must be at least 100 (2000 for the manuscript)")
        self.study, self.book, self.info = study, book, info
        self.n_boot, self.seed = int(n_boot), int(seed)
        self._metrics: dict[tuple, dict[str, Any]] = {}
        self._boot: dict[str, list[np.ndarray]] = {}
        self.other_init = self._other_init()
        self.tests = [self._run(t) for t in pre_specified(study, self.other_init)]
        secondary = [t for t in self.tests if t.role == "secondary"]
        for t, q in zip(secondary, stats.benjamini_hochberg([t.p for t in secondary])):
            t.result["q"] = float(q)
        self.pending_tests = [t for t in secondary if t.status == "pending"]

    @property
    def target(self) -> str:
        return MAIN_TARGET[self.study]

    @property
    def main_model(self) -> str:
        return "F" if self.study == "pcr" else "R2"

    def _other_init(self) -> str:
        try:
            run, _ = self.book.find("R2", self.target)
        except Missing:
            return "R2-pre|R2-scratch"
        return "R2-scratch" if run.config.get("pretrained_weights_file") else "R2-pre"

    # ------------------------------------------------------------------------------------------- inputs
    def cell(self, model: str, target: str, held_out: str, scheme: str = "loco", variant: Iterable[str] = ()) -> Cell:
        if "|" in model:
            raise Missing("the primary R2 run is needed to tell which initialisation is the comparator")
        return self.book.cell(model, target, held_out, scheme, variant)

    def in_subtype(self, frame: pd.DataFrame, subtype: str | None) -> pd.DataFrame:
        if subtype is None:
            return frame
        return frame[self.info["subtype"].reindex(frame["patient_id"]).to_numpy() == subtype].reset_index(drop=True)

    def indices(self, frame: pd.DataFrame) -> list[np.ndarray]:
        key = "\n".join(frame["patient_id"])
        if key not in self._boot:
            if len(self._boot) > 4:                       # a few collections at a time: 2000 index vectors are large
                self._boot.pop(next(iter(self._boot)))
            self._boot[key] = stats.bootstrap_indices(frame["patient_id"], self.n_boot, self.seed)
        return self._boot[key]

    # ------------------------------------------------------------------------------------------- statistics
    def metrics(self, cell: Cell, subtype: str | None = None) -> dict[str, Any]:
        """AUC (DeLong; trained probability), Brier, calibration (recalibrated probability when the run has one) and the
        operating point at the inner threshold, for one held-out collection."""
        key = (cell.run.run_id, cell.branch, cell.held_out, subtype)
        if key in self._metrics:
            return self._metrics[key]
        f = self.in_subtype(cell.frame, subtype)
        y, p, c = f["y"].to_numpy(), f["prob"].to_numpy(), f["prob_cal"].to_numpy()
        out: dict[str, Any] = {"n": len(f), "events": int(y.sum()), "recalibrated": cell.run.recalibrated,
                               "subtype": subtype, **cell.source}
        if min(y.sum(), len(y) - y.sum()) >= 2:
            out.update(zip(("auc", "se", "auc_lo", "auc_hi"), stats.delong_ci(y, p)))
        else:
            out.update(auc=math.nan, se=math.nan, auc_lo=math.nan, auc_hi=math.nan)
        if len(f):
            loss = (c - y) ** 2
            values = np.array([loss[i].mean() for i in self.indices(f)])
            out.update(brier=float(loss.mean()), brier_lo=float(np.percentile(values, 2.5)),
                       brier_hi=float(np.percentile(values, 97.5)), brier_reference=float(y.mean() * (1 - y.mean())))
            out["calibration_intercept"], out["calibration_slope"] = stats.calibration_intercept_slope(y, c)
            out.update(stats.operating_point(y, f["decision"].to_numpy()))
        self._metrics[key] = out
        return out

    def multiclass(self, cell: Cell) -> dict[str, Any]:
        """Subtype head: one-vs-rest AUC per class (DeLong), macro AUC (bootstrap CI) and the confusion matrix."""
        f = cell.frame
        y = f["label"].to_numpy()
        probs = f[[c for c in f if c.startswith("p_")]].to_numpy()
        k = probs.shape[1]
        ovr = [stats.delong_ci(y == j, probs[:, j]) if 2 <= (y == j).sum() <= len(y) - 2 else (math.nan,) * 4
               for j in range(k)]

        def macro(i: np.ndarray) -> float:
            return float(np.mean([stats.auc(y[i] == j, probs[i, j]) for j in range(k)]))
        est, lo, hi = stats.bootstrap_ci(macro, len(y), self.indices(f)[:min(self.n_boot, 1000)])
        counts = np.zeros((k, k), dtype=int)
        np.add.at(counts, (y, f["decision"].to_numpy()), 1)
        return {"n": len(f), "ovr": [dict(zip(("auc", "se", "auc_lo", "auc_hi"), v)) for v in ovr],
                "class_n": np.bincount(y, minlength=k).tolist(), "macro": est, "macro_lo": lo, "macro_hi": hi,
                "counts": counts, **cell.source}

    def paired(self, a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
        m = a.merge(b, on="patient_id", suffixes=("_a", "_b"), validate="one_to_one")
        if not np.array_equal(m["y_a"], m["y_b"]):
            raise ValueError("the compared evaluations disagree on the labels")
        out: dict[str, Any] = {"n_common": len(m), "events": int(m["y_a"].sum()), "lost_a": len(a) - len(m),
                               "lost_b": len(b) - len(m)}
        y = m["y_a"].to_numpy()
        if min(y.sum(), len(y) - y.sum()) < 2:
            return out
        d = stats.delong_paired(y, m["prob_a"].to_numpy(), m["prob_b"].to_numpy())
        out.update(auc_a=d["auc_a"], auc_b=d["auc_b"], estimate=d["delta"], se=d["se"],
                   lo=max(-1.0, d["delta_lo"]), hi=min(1.0, d["delta_hi"]), p=d["p"])
        gap = (m["prob_cal_a"] - y) ** 2 - (m["prob_cal_b"] - y) ** 2
        values = [gap.to_numpy()[i].mean() for i in self.indices(m)]
        out.update(delta_brier=float(gap.mean()), delta_brier_lo=float(np.percentile(values, 2.5)),
                   delta_brier_hi=float(np.percentile(values, 97.5)))
        return out

    def _run(self, t: Test) -> Test:
        try:
            a = self.cell(t.a, t.target, t.held_out, t.scheme, t.variant_a)
            b = self.cell(t.b, t.target, t.held_out, t.scheme, t.variant_b) if t.b else None
        except Missing as error:
            t.reason = str(error)
            return t
        t.sources = [c.source for c in (a, b) if c]
        fa = self.in_subtype(a.frame, t.subtype)
        if b is not None:
            t.result = self.paired(fa, self.in_subtype(b.frame, t.subtype))
        else:
            m = self.metrics(a, t.subtype)
            t.result = {"n_common": m["n"], "events": m["events"], "lost_a": 0, "lost_b": 0, "auc_a": m["auc"],
                        "auc_b": t.reference, "estimate": m["auc"], "se": m["se"], "lo": m["auc_lo"], "hi": m["auc_hi"],
                        "p": meta.auc_against(m["auc"], m["se"], t.reference)["p"]}
        if "p" in t.result and np.isfinite(t.result["p"]):
            t.status = "done"
        else:
            t.status = "not estimable"
            t.reason = (f"{t.result['n_common']} patients with {t.result['events']} events: fewer than two in a class, or "
                        "no variance")
        return t

    # ------------------------------------------------------------------------------------------- lookups and summary
    def test(self, family: str, target: str, held_out: str, a: str, b: str | None = None, subtype: str | None = None,
             variant_a: tuple[str, ...] = ()) -> Test | None:
        families = (family, "primary") if family == "other collections" else (family,)
        return next((t for t in self.tests if t.family in families and (t.target, t.held_out, t.a, t.b, t.subtype, t.variant_a)
                     == (target, held_out, a, b, subtype, variant_a)), None)

    @property
    def primary(self) -> Test:
        return next(t for t in self.tests if t.role == "primary")

    def summary_auc(self, model: str, target: str) -> dict[str, Any]:
        """Random-effects AUC over the three held-out collections; :class:`Missing` unless all three are there."""
        cells = [self.cell(model, target, g) for g in GROUPS]
        m = [self.metrics(c) for c in cells]
        return self._summary(meta.random_effects_auc, [x["auc"] for x in m], [x["se"] for x in m], [c.source for c in cells])

    def summary_delta(self, target: str, a: str, b: str) -> dict[str, Any]:
        tests = [self.test("other collections", target, g, a, b) for g in GROUPS]
        if any(t is None or t.status != "done" for t in tests):
            raise Missing(f"{a} versus {b} is not available on all {len(GROUPS)} held-out collections")
        return self._summary(meta.random_effects, [t.result["estimate"] for t in tests], [t.result["se"] for t in tests],
                             [s for t in tests for s in t.sources])

    @staticmethod
    def _summary(function: Any, estimates: list[float], ses: list[float], sources: list[Mapping[str, str]]) -> dict[str, Any]:
        try:
            return {**function(estimates, ses), "sources": sources}
        except ValueError as error:
            raise Missing(f"no random-effects summary: {error}") from error
