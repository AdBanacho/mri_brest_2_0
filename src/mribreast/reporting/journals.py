"""Journal rules of the two pooled papers (docs/article/radiology-ai.md and eur-radiol.md) as data and checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

STUDIES = ("pcr", "receptor")


@dataclass(frozen=True)
class Journal:
    key: str
    name: str
    max_tables: int
    max_figures: int
    max_parts: int | None                 # panels per main figure
    supplement_pages: int | None
    abstract_headings: tuple[str, ...]
    abstract_words: int
    chart_formats: tuple[str, ...]
    image_formats: tuple[str, ...]
    chart_dpi: int
    image_dpi: int
    supplement_prefix: str                # "" or "ESM " before "Table S1" / "Figure S1"
    supplement_order: tuple[str, ...]     # priority of the design's ESM items
    max_abbreviations: int | None = None
    max_references: int | None = None

    def p(self, value: float) -> str:
        """p value without the letter: Eur Radiol ``0.03`` / ``< 0.001``; RSNA ``.03`` / ``< .001``."""
        if value is None or not np.isfinite(value):
            return "n/a"
        if value < 0.001:
            text = "< 0.001"
        elif value > 0.99:
            text = "> 0.99"
        elif value < 0.01 or 0.045 <= value < 0.055:
            text = f"{value:.3f}"
        else:
            text = f"{value:.2f}"
        return text.replace("0.", ".", 1) if self.key == "radiology-ai" else text

    def p_phrase(self, value: float) -> str:
        text = self.p(value)
        letter = "P" if self.key == "radiology-ai" else "*p*"
        return f"{letter} {text}" if text[0] in "<>" else f"{letter} = {text}"


JOURNALS = {
    # EPS (vector) + 1200 dpi TIF for charts, 300 dpi TIF for images; PNG is not accepted at revision. The PDF is for
    # the single combined document of the first submission only.
    "radiology-ai": Journal("radiology-ai", "Radiology: Artificial Intelligence", 4, 6, 4, 12,
                            ("Purpose", "Materials and Methods", "Results", "Conclusion"), 250,
                            ("eps", "tif", "pdf"), ("tif",), 1200, 300, "",
                            ("S3", "S8", "S1", "S4", "S5", "S6", "S2", "S7", "table5"), 10, 35),
    "eur-radiol": Journal("eur-radiol", "European Radiology", 5, 6, None, None,
                          ("Objectives", "Materials and Methods", "Results", "Conclusion"), 250,
                          ("pdf", "png"), ("tif", "png"), 600, 300, "ESM ",
                          ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")),
}


def estimate_pages(rows: int, columns: int, figures: int = 0) -> float:
    """Rough length of a supplement item in Word (45 single-line rows per page; wide tables wrap); at least 0.25."""
    wrap = 1 + max(0, columns - 7) / 7
    return max(0.25, math.ceil(4 * (rows * wrap + 5 * (rows > 0)) / 45) / 4 + 0.5 * figures)


def place(slots: Sequence[Any], journal: Journal) -> list[str]:
    """Set ``placement`` and ``number`` of every slot (attributes ``id, kind, parts, pages``); returns violations.

    Main text: figures and tables in slot order. Supplement: the journal's priority order; with a page limit an item
    that no longer fits goes to the public repository (later, shorter items may still fit)."""
    problems = []
    by_id = {s.id: s for s in slots}
    main = [s for s in slots if s.id.startswith(("fig", "table"))]
    tables = figures = 0
    demoted = []
    for s in main:
        if s.id.startswith("table"):
            if tables + 1 > journal.max_tables:
                demoted.append(s.id)
                continue
            tables += 1
            s.placement, s.number = "main", f"Table {tables}"
        else:
            figures += 1
            s.placement, s.number = "main", f"{'Figure' if journal.key == 'radiology-ai' else 'Fig.'} {figures}"
            if journal.max_parts and s.parts > journal.max_parts:
                problems.append(f"{s.number} has {s.parts} parts; {journal.name} allows {journal.max_parts}")
    if figures > journal.max_figures:
        problems.append(f"{figures} main figures; {journal.name} allows {journal.max_figures}")
    order = [i for i in journal.supplement_order if i in by_id and (i.startswith("S") or i in demoted)]
    order += [s.id for s in slots if s.id not in order and (s.id in demoted or s not in main)]
    used, number = 0.0, 0
    for slot_id in order:
        s = by_id[slot_id]
        if journal.supplement_pages is not None and used + s.pages > journal.supplement_pages:
            s.placement, s.number = "repository", "repository"
            continue
        used += s.pages
        number += 1
        s.placement, s.number = "supplement", f"S{number}"
    moved = [i for i in order if by_id[i].placement == "repository"]
    if moved:
        problems.append(f"supplement limit {journal.supplement_pages} pages: {', '.join(moved)} moved to the public "
                        f"repository ({used:g} estimated pages used; check the real length in Word)")
    return problems


def text_limits(journal: Journal, abstract: str, summary_statement: str = "") -> list[str]:
    problems = []
    words = len(abstract.split())
    if words > journal.abstract_words:
        problems.append(f"draft abstract has {words} words (limit {journal.abstract_words})")
    missing = [h for h in journal.abstract_headings if f"**{h}" not in abstract]
    if missing:
        problems.append(f"draft abstract lacks the headings {missing}")
    if journal.key == "radiology-ai" and len(summary_statement) > 255:
        problems.append(f"summary statement has {len(summary_statement)} characters (limit 255)")
    return problems


def describe(journal: Journal) -> Mapping[str, Any]:
    return {k: getattr(journal, k) for k in ("name", "max_tables", "max_figures", "max_parts", "supplement_pages",
                                             "abstract_words", "max_abbreviations", "max_references")}
