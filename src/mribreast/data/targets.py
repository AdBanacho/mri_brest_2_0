"""Target registry: what a run predicts (``target`` config key), how the label is derived, who is eligible.

The registry is data (``targets.tsv`` next to this module, one row per target); this module holds the pure
encoders it names. Design: ``docs/research/multi-target-design.md`` section 3.2; contract: ``docs/architecture.md``.

* ``oncotype`` is the default target: the label comes from ``label_scheme`` exactly as before (no row of this module
  is used, so every existing cohort, manifest and id is unchanged).
* Every other ``active`` target reads its source columns from the Duke clinical workbook **by header text** (the
  feature-name row of sheet ``Data``), never by an assumed column letter. A header that matches no column, or more
  than one, raises :class:`TargetError` naming the target, the source and the pattern. Codes are interpreted through
  the coding row of the same column (``{0 = neg, 1 = pos}``): a value whose coding cannot be read is an error, not a
  guess. Column letters below (``letter``) are the literature/synthetic hints from
  ``docs/research/alternative-targets-proposal.md``; the G0 inventory confirms them.
* ``planned`` targets are registered (ids, kind, sources) and rejected by the config with a clear error.

Encoders are pure functions over the source frame (``patient_id`` + one column per source key) and return, per
patient, ``target_value`` (a number for audits and the data-based leakage check), ``label`` (float, NaN when not
labelled) and ``reason`` (why a patient has no label: missing value, excluded code, not eligible).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.contracts import LabelDefinition

DEFAULT_TARGET = "oncotype"
KINDS = ("label_scheme", "binary", "multiclass", "ordinal", "regression", "survival")
STATUSES = ("active", "planned")
PROFILES = ("default", "node", "age_control", "post_biopsy", "size_control")
ROLES = ("continuity", "primary", "secondary", "exploratory", "control+", "control-", "sanity", "confound")
CLINICAL_SHEET = "Data"
HEADER_ROWS = 3   # feature group, feature name, coding definition
MISSING_TOKENS = frozenset({"", "NA", "N/A", "NC", "NP", "X", "NAN", "NONE"})


class TargetError(ValueError):
    """Unknown/planned target, or the workbook cannot provide a target's source column unambiguously."""


# ----------------------------------------------------------------------------------------------- source columns
@dataclass(frozen=True)
class SourceColumn:
    key: str                 # canonical name used by the encoders
    header: str              # regex (case-insensitive) on the whitespace-normalised feature-name header
    letter: str              # expected column letter (hint only; recorded next to the found letter)
    provenance: str          # where the header text comes from
    predictors: tuple[str, ...] = ()   # tabular predictor columns derived from this source (forbidden when targeted)


SOURCE_COLUMNS: dict[str, SourceColumn] = {s.key: s for s in (
    SourceColumn("date_of_birth", r"^date of birth", "T", "legacy reader (letter T)", ("age_at_diagnosis_years",)),
    SourceColumn("menopause", r"^menopause", "U", "legacy reader (letter U)", ("menopause",)),
    SourceColumn("er", r"^ER\b", "X", "proposal section 1 (inventory pattern ^ER)", ("pathology_er",)),
    SourceColumn("pr", r"^PR\b", "Y", "proposal section 1 (inventory pattern ^PR)", ("pathology_pr",)),
    SourceColumn("her2", r"^HER2\b", "Z", "proposal section 1 (inventory pattern ^HER2)", ("pathology_her2",)),
    SourceColumn("oncotype_score", r"oncotype", "AB", "legacy reader (letter AB)", ("oncotype_score",)),
    SourceColumn("staging_t", r"staging.*tumor|\[T\]", "AC", "proposal section 1 (inventory pattern)"),
    SourceColumn("staging_n", r"staging.*node|\[N\]", "AD", "proposal section 1 (inventory pattern)"),
    SourceColumn("nottingham_grade", r"nottingham", "AI", "proposal section 1 (inventory pattern)", ("pathology_grade",)),
    SourceColumn("multifocal", r"multicentric|multifocal", "AW", "legacy reader (letter AW)",
                 ("multicentric_multifocal",)),
    SourceColumn("manufacturer", r"^manufacturer$", "C", "proposal section 1 (MRI technical B-S)"),
    SourceColumn("pcr_response", r"^pathologic response to neoadjuvant therapy$", "",
                 "TCIA variable description (pCR); letter unknown until the G0 inventory"),
    SourceColumn("neoadjuvant_chemotherapy", r"^neoadjuvant chemotherapy$", "CE", "TCIA workbook, 2026-12-24"),
)}

#: columns a rule reads besides ``sources`` of targets.tsv: who is eligible, not what the label means
RULE_SOURCES = {"pcr_pooled": ("neoadjuvant_chemotherapy",), "pcr_pooled_strict": ("neoadjuvant_chemotherapy",)}


def normalise_header(text: Any) -> str:
    return "" if text is None or (not isinstance(text, str) and pd.isna(text)) else " ".join(str(text).split())


_CODE = re.compile(r"(?<![\w.])(-?\d+)\s*=")
_CODE_LAST = re.compile(r"^(.+?)\s*=\s*(\d+)$")


def parse_coding(text: Any) -> dict[int, str]:
    """``{0 = neg,\\n1 = pos}`` -> ``{0: 'neg', 1: 'pos'}``; ``1=low 2=intermediate 3=high`` works too.

    The label of a code runs to the next ``<int> =``; commas inside a label are kept. No codes -> ``{}``.
    The scanner columns are written the other way round (``GE MEDICAL SYSTEMS=0, SIEMENS=1``; also ``1.5=0,3=1``): read
    so when every comma-separated part ends in a code and the codes count up from 0.
    """
    text = normalise_header(text).replace("{", " ").replace("}", " ")
    last = [_CODE_LAST.match(part.strip()) for part in text.split(",")]
    if len(last) > 1 and all(last) and [int(m[2]) for m in last] == list(range(len(last))):
        return {int(m[2]): m[1] for m in last}
    matches = list(_CODE.finditer(text))
    out: dict[int, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        label = text[match.end():end].strip(" ,;\n\t").strip()
        out[int(match.group(1))] = label
    return out


def _clean(value: Any) -> Any:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        if value.upper() in MISSING_TOKENS:
            return np.nan
    return value


def _letter(index: int) -> str:
    out, n = "", index + 1
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


@dataclass
class SourceTable:
    """Target source columns of the clinical workbook, one row per patient."""
    frame: pd.DataFrame                 # patient_id + one column per requested source key (cleaned, raw values)
    codings: dict[str, dict[int, str]]  # source key -> parsed coding
    headers: dict[str, str]             # source key -> header text found
    letters: dict[str, str]             # source key -> column letter found

    def describe(self) -> dict[str, str]:
        return {k: f"{self.letters[k]} '{self.headers[k]}'" for k in self.headers}


def read_workbook_sheet(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=CLINICAL_SHEET, header=None, dtype=object)


def read_sources(path: str | Path, keys: Sequence[str], *, raw: pd.DataFrame | None = None,
                 purpose: str = "target") -> SourceTable:
    """Find every source by header text (exactly one column each) and return the cleaned values.

    Raises :class:`TargetError` naming the source and the header pattern when a column is missing or ambiguous.
    """
    raw = read_workbook_sheet(path) if raw is None else raw
    if raw.shape[0] <= HEADER_ROWS:
        raise TargetError(f"{path}: sheet {CLINICAL_SHEET!r} has no data rows below its {HEADER_ROWS} header rows")
    names = [normalise_header(v) for v in raw.iloc[1].tolist()]
    codings_row = raw.iloc[2].tolist()
    data = raw.iloc[HEADER_ROWS:].reset_index(drop=True)
    ids = data[0].map(_clean)
    keep = ids.notna().to_numpy()
    frame = pd.DataFrame({"patient_id": ids[keep].astype(str).str.strip().to_numpy()})
    codings: dict[str, dict[int, str]] = {}
    headers: dict[str, str] = {}
    letters: dict[str, str] = {}
    for key in dict.fromkeys(keys):
        if key not in SOURCE_COLUMNS:
            raise TargetError(f"{purpose}: unknown source column {key!r}")
        source = SOURCE_COLUMNS[key]
        hits = [j for j, name in enumerate(names) if name and re.search(source.header, name, flags=re.IGNORECASE)]
        if len(hits) != 1:
            found = ", ".join(f"{_letter(j)} '{names[j]}'" for j in hits) or "none"
            raise TargetError(
                f"{purpose}: source column {key!r} (header pattern /{source.header}/, expected letter "
                f"{source.letter or 'unknown'}) must match exactly one column of {Path(path).name} sheet "
                f"{CLINICAL_SHEET!r}; matches: {found}. Fix the pattern in mribreast.data.targets.SOURCE_COLUMNS from "
                "the G0 inventory (docs/research/alternative-targets-proposal.md section 1); nothing is guessed")
        j = hits[0]
        frame[key] = data[j].map(_clean)[keep].to_numpy()
        codings[key] = parse_coding(codings_row[j])
        headers[key] = names[j]
        letters[key] = _letter(j)
    if frame["patient_id"].duplicated().any():
        raise TargetError(f"{path}: duplicate patient ids {sorted(frame.loc[frame['patient_id'].duplicated(), 'patient_id'])[:5]}")
    return SourceTable(frame=frame, codings=codings, headers=headers, letters=letters)


# ----------------------------------------------------------------------------------------------- code helpers
def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _code_text(table: SourceTable, key: str) -> pd.Series:
    """Per patient: the coding label of the value (numeric code via the coding row; text values as they are)."""
    values = table.frame[key]
    coding = table.codings.get(key, {})
    out = []
    unreadable = []
    for value in values:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            out.append(None)
            continue
        number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.notna(number) and float(number).is_integer():
            code = int(number)
            if code in coding:
                out.append(coding[code])
            else:
                out.append(None)
                unreadable.append(code)
        else:
            out.append(str(value))
    if unreadable and not coding:
        raise TargetError(f"source column {key!r} ({table.letters.get(key)} '{table.headers.get(key)}') holds numeric "
                          f"codes {sorted(set(unreadable))[:5]} but its coding header row cannot be read; the code "
                          "meaning is not guessed")
    return pd.Series(out, index=values.index, dtype=object)


def _match(text: pd.Series, pattern: str) -> pd.Series:
    return text.map(lambda t: bool(t) and re.search(pattern, str(t), flags=re.IGNORECASE) is not None)


POS, NEG = r"^\s*pos|positive", r"^\s*neg|negative"


def _receptor(table: SourceTable, key: str) -> pd.Series:
    """1 = positive, 0 = negative, NaN = missing or another code (e.g. HER2 borderline)."""
    text = _code_text(table, key)
    out = pd.Series(np.nan, index=text.index)
    out[_match(text, NEG)] = 0.0
    out[_match(text, POS) & ~_match(text, NEG)] = 1.0
    return out


def _reason_missing(table: SourceTable, key: str, mask: pd.Series) -> pd.Series:
    """Reason text for rows where ``mask``: 'missing_<key>' when blank, else 'excluded_code_<key>=<value>'."""
    values = table.frame[key]
    return pd.Series([("missing_" + key) if (v is None or (not isinstance(v, str) and pd.isna(v)))
                      else f"excluded_code_{key}={v}" for v in values], index=values.index).where(mask, "")


def _result(table: SourceTable, value: pd.Series, label: pd.Series, reason: pd.Series) -> pd.DataFrame:
    label = label.astype(float)
    reason = reason.where(label.isna(), "")
    reason = reason.where(~(label.isna() & (reason == "")), "not_labelled")
    return pd.DataFrame({"patient_id": table.frame["patient_id"].to_numpy(), "target_value": _numeric(value).to_numpy(),
                         "label": label.to_numpy(), "reason": reason.to_numpy()})


def _first_reason(table: SourceTable, keys: Sequence[str], parts: Sequence[pd.Series]) -> pd.Series:
    reason = pd.Series("", index=table.frame.index, dtype=object)
    for key, part in zip(keys, parts):
        reason = reason.where(reason != "", _reason_missing(table, key, part.isna()))
    return reason


def _age(table: SourceTable) -> pd.Series:
    return -_numeric(table.frame["date_of_birth"]) / 365.25


def _check_grade_coding(table: SourceTable) -> None:
    coding = table.codings.get("nottingham_grade", {})
    if coding and not (re.search("high", coding.get(3, ""), re.I) and re.search("low", coding.get(1, ""), re.I)):
        raise TargetError(f"Nottingham grade column ({table.letters['nottingham_grade']} "
                          f"'{table.headers['nottingham_grade']}') coding {coding} is not 1 = low ... 3 = high")


# ----------------------------------------------------------------------------------------------- encoders
def _enc_receptor(key: str) -> Callable[[SourceTable], pd.DataFrame]:
    def encode(table: SourceTable) -> pd.DataFrame:
        status = _receptor(table, key)
        return _result(table, status, status, _reason_missing(table, key, status.isna()))
    return encode


def _receptors(table: SourceTable) -> tuple[pd.Series, pd.Series, pd.Series]:
    return _receptor(table, "er"), _receptor(table, "pr"), _receptor(table, "her2")


def enc_hr_pos(table: SourceTable) -> pd.DataFrame:
    er, pr = _receptor(table, "er"), _receptor(table, "pr")
    label = pd.Series(np.nan, index=er.index)
    label[(er == 1) | (pr == 1)] = 1.0
    label[(er == 0) & (pr == 0)] = 0.0
    return _result(table, label, label, _first_reason(table, ("er", "pr"), (er, pr)))


def enc_triple_negative(table: SourceTable) -> pd.DataFrame:
    er, pr, her2 = _receptors(table)
    label = pd.Series(np.nan, index=er.index)
    label[(er == 1) | (pr == 1) | (her2 == 1)] = 0.0
    label[(er == 0) & (pr == 0) & (her2 == 0)] = 1.0
    return _result(table, label, label, _first_reason(table, ("er", "pr", "her2"), (er, pr, her2)))


def _subtype4(table: SourceTable) -> tuple[pd.Series, pd.Series]:
    er, pr, her2 = _receptors(table)
    hr = pd.Series(np.nan, index=er.index)
    hr[(er == 1) | (pr == 1)] = 1.0
    hr[(er == 0) & (pr == 0)] = 0.0
    label = pd.Series(np.nan, index=er.index)
    label[(hr == 1) & (her2 == 0)] = 0.0   # luminal A (receptor-defined)
    label[(hr == 1) & (her2 == 1)] = 1.0   # HR+/HER2+ (Duke "LumB")
    label[(hr == 0) & (her2 == 1)] = 2.0   # HER2-enriched
    label[(hr == 0) & (her2 == 0)] = 3.0   # triple negative
    return label, _first_reason(table, ("er", "pr", "her2"), (er, pr, her2))


def enc_subtype4(table: SourceTable) -> pd.DataFrame:
    label, reason = _subtype4(table)
    return _result(table, label, label, reason)


def enc_luminal_a(table: SourceTable) -> pd.DataFrame:
    subtype, reason = _subtype4(table)
    label = (subtype == 0).astype(float).where(subtype.notna())
    return _result(table, subtype, label, reason)


def _grade(table: SourceTable) -> pd.Series:
    _check_grade_coding(table)
    grade = _numeric(table.frame["nottingham_grade"])
    return grade.where(grade.isin([1, 2, 3]))


def enc_grade3(table: SourceTable) -> pd.DataFrame:
    grade = _grade(table)
    label = (grade == 3).astype(float).where(grade.notna())
    return _result(table, grade, label, _reason_missing(table, "nottingham_grade", grade.isna()))


def enc_grade3_vs_1(table: SourceTable) -> pd.DataFrame:
    grade = _grade(table)
    label = pd.Series(np.nan, index=grade.index)
    label[grade == 3] = 1.0
    label[grade == 1] = 0.0
    reason = _reason_missing(table, "nottingham_grade", grade.isna()).where(grade != 2, "grade_2_excluded")
    return _result(table, grade, label, reason)


def enc_node_pos(table: SourceTable) -> pd.DataFrame:
    n = _numeric(table.frame["staging_n"])
    label = pd.Series(np.nan, index=n.index)
    label[n == 0] = 0.0
    label[n.isin([1, 2, 3])] = 1.0
    reason = _reason_missing(table, "staging_n", label.isna()).where(n != -1, "nx_unknown")
    return _result(table, n, label, reason)


def enc_t_stage_2plus(table: SourceTable) -> pd.DataFrame:
    t = _numeric(table.frame["staging_t"])
    label = pd.Series(np.nan, index=t.index)
    label[t == 1] = 0.0
    label[t.isin([2, 3, 4])] = 1.0
    return _result(table, t, label, _reason_missing(table, "staging_t", label.isna()))


def enc_multifocal(table: SourceTable) -> pd.DataFrame:
    m = _numeric(table.frame["multifocal"])
    label = m.where(m.isin([0, 1]))
    return _result(table, m, label, _reason_missing(table, "multifocal", label.isna()))


def enc_age_ge50(table: SourceTable) -> pd.DataFrame:
    age = _age(table)
    label = (age >= 50).astype(float).where(age.notna())
    return _result(table, age, label, _reason_missing(table, "date_of_birth", label.isna()))


def enc_postmeno(table: SourceTable) -> pd.DataFrame:
    text = _code_text(table, "menopause")
    label = pd.Series(np.nan, index=text.index)
    label[_match(text, r"^\s*pre")] = 0.0
    label[_match(text, r"^\s*post")] = 1.0
    return _result(table, _numeric(table.frame["menopause"]), label,
                   _reason_missing(table, "menopause", label.isna()))


def enc_scanner_ge(table: SourceTable) -> pd.DataFrame:
    text = _code_text(table, "manufacturer")
    label = _match(text, r"\bge\b|general electric").astype(float).where(text.notna())
    value = pd.Series(np.where(label.isna(), np.nan, label), index=label.index)
    return _result(table, value, label, _reason_missing(table, "manufacturer", label.isna()))


def _er_pos_her2_neg(table: SourceTable) -> tuple[pd.Series, pd.Series]:
    """(eligible mask, reason for the not eligible)."""
    er, her2 = _receptor(table, "er"), _receptor(table, "her2")
    eligible = (er == 1) & (her2 == 0)
    reason = pd.Series("not_er_pos_her2_neg", index=er.index).where(~eligible, "")
    unknown = er.isna() | her2.isna()
    reason = reason.where(~(unknown & ~eligible), "receptor_unknown_or_her2_borderline")
    return eligible, reason


def enc_rs25_erpos(table: SourceTable) -> pd.DataFrame:
    score = _numeric(table.frame["oncotype_score"])
    eligible, not_eligible = _er_pos_her2_neg(table)
    label = (score > 25).astype(float).where(score.notna() & eligible)
    reason = _reason_missing(table, "oncotype_score", score.isna()).where(score.isna(), not_eligible)
    return _result(table, score, label, reason)


def enc_rs_age(table: SourceTable) -> pd.DataFrame:
    score, age = _numeric(table.frame["oncotype_score"]), _age(table)
    eligible, not_eligible = _er_pos_her2_neg(table)
    cut = pd.Series(np.where(age > 50, 25.0, 15.0), index=age.index)
    label = (score > cut).astype(float).where(score.notna() & age.notna() & eligible)
    reason = _reason_missing(table, "oncotype_score", score.isna()).where(score.isna(), not_eligible)
    reason = reason.where(~(score.notna() & age.isna()), "missing_date_of_birth")
    return _result(table, score, label, reason)


def enc_pcr_duke(table: SourceTable) -> pd.DataFrame:
    text = _code_text(table, "pcr_response")
    label = pd.Series(np.nan, index=text.index)
    label[_match(text, r"not complete|dcis")] = 0.0
    label[_match(text, r"^\s*complete") & ~_match(text, r"not complete")] = 1.0
    return _result(table, label, label, _reason_missing(table, "pcr_response", label.isna()))


#: Duke "Pathologic response to neoadjuvant therapy" categories (by coding text, never by an assumed code number)
PCR_CATEGORIES = ("complete", "not_complete", "dcis_only", "lcis_only", "unavailable")


def _pcr_category(table: SourceTable) -> pd.Series:
    """Per patient: one of :data:`PCR_CATEGORIES` or None (blank). The coding row must name complete, not complete,
    DCIS only and LCIS only, so the pooled definitions never guess what a code means."""
    coding = table.codings.get("pcr_response", {})
    texts = " | ".join(coding.values()).lower()
    if coding and not all(re.search(p, texts) for p in (r"not complete", r"(^|\| )complete", r"dcis", r"lcis")):
        raise TargetError(f"pathologic response column ({table.letters.get('pcr_response')} "
                          f"'{table.headers.get('pcr_response')}') coding {coding} does not name complete / not "
                          "complete / DCIS only / LCIS only; the pooled pCR definitions are not guessed")
    text = _code_text(table, "pcr_response")
    out = pd.Series(None, index=text.index, dtype=object)
    out[_match(text, r"unavailable|unknown|n/?a\b")] = "unavailable"
    out[_match(text, r"lcis")] = "lcis_only"
    out[_match(text, r"dcis")] = "dcis_only"
    out[_match(text, r"^\s*complete")] = "complete"
    out[_match(text, r"not complete")] = "not_complete"
    return out


def _enc_pcr_pooled(strict: bool) -> Callable[[SourceTable], pd.DataFrame]:
    """pooled design 2.2: ypT0/is (DCIS / LCIS only count as pCR) or, ``strict``, ypT0 (in-situ residual = no pCR).

    Only patients with neoadjuvant chemotherapy count (user decision 2026-12-24): the workbook also records a response
    after endocrine or anti-HER2 therapy alone, and the other collections are chemotherapy cohorts."""
    def encode(table: SourceTable) -> pd.DataFrame:
        category = _pcr_category(table)
        label = pd.Series(np.nan, index=category.index)
        label[category == "complete"] = 1.0
        label[category == "not_complete"] = 0.0
        label[category.isin(["dcis_only", "lcis_only"])] = 0.0 if strict else 1.0
        reason = _reason_missing(table, "pcr_response", label.isna())
        chemo = _code_text(table, "neoadjuvant_chemotherapy")
        without = label.notna() & _match(chemo, r"^\s*no\b")
        unknown = label.notna() & ~without & ~_match(chemo, r"^\s*yes\b")
        reason = reason.mask(without, "no_neoadjuvant_chemotherapy").mask(unknown, "neoadjuvant_chemotherapy_unknown")
        return _result(table, _numeric(table.frame["pcr_response"]), label.mask(without | unknown), reason)
    return encode


def _hr_her2(table: SourceTable) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(HR, HER2, reason): HR+ = ER+ or PR+, HR- = ER- and PR-; HER2 borderline -> NaN."""
    er, pr, her2 = _receptors(table)
    hr = pd.Series(np.nan, index=er.index)
    hr[(er == 1) | (pr == 1)] = 1.0
    hr[(er == 0) & (pr == 0)] = 0.0
    reason = _first_reason(table, ("er", "pr"), (er, pr)).where(hr.isna(), "")
    reason = reason.where(reason != "", _reason_missing(table, "her2", her2.isna()))
    return hr, her2, reason


def enc_tn_hr(table: SourceTable) -> pd.DataFrame:
    hr, her2, reason = _hr_her2(table)
    label = ((hr == 0) & (her2 == 0)).astype(float).where(hr.notna() & her2.notna())
    return _result(table, label, label, reason)


def enc_subtype4_hr(table: SourceTable) -> pd.DataFrame:
    hr, her2, reason = _hr_her2(table)
    label = pd.Series(np.nan, index=hr.index)
    label[(hr == 1) & (her2 == 0)] = 0.0
    label[(hr == 1) & (her2 == 1)] = 1.0
    label[(hr == 0) & (her2 == 1)] = 2.0
    label[(hr == 0) & (her2 == 0)] = 3.0
    return _result(table, label, label, reason)


ENCODERS: dict[str, Callable[[SourceTable], pd.DataFrame]] = {
    "er_pos": _enc_receptor("er"), "pr_pos": _enc_receptor("pr"), "her2_pos": _enc_receptor("her2"),
    "hr_pos": enc_hr_pos, "triple_negative": enc_triple_negative, "luminal_a": enc_luminal_a,
    "subtype4": enc_subtype4, "grade3": enc_grade3, "grade3_vs_1": enc_grade3_vs_1, "node_pos": enc_node_pos,
    "t_stage_2plus": enc_t_stage_2plus, "multifocal": enc_multifocal, "age_ge50": enc_age_ge50,
    "postmeno": enc_postmeno, "scanner_ge": enc_scanner_ge, "rs25_erpos": enc_rs25_erpos, "rs_age": enc_rs_age,
    "pcr_duke": enc_pcr_duke, "pcr_pooled": _enc_pcr_pooled(strict=False),
    "pcr_pooled_strict": _enc_pcr_pooled(strict=True), "tn_hr": enc_tn_hr, "subtype4_hr": enc_subtype4_hr,
}


# ----------------------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class TargetSpec:
    key: str
    status: str
    family: str
    kind: str
    role: str
    class_names: tuple[str, ...]
    sources: tuple[str, ...]
    rule: str
    eligibility: str
    profile: str
    external: str
    design_id: str
    note: str

    @property
    def is_default(self) -> bool:
        return self.key == DEFAULT_TARGET

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def label_definition(self, positive_class: int = 1) -> LabelDefinition:
        """Binary/multiclass view for the existing contracts (``LabelDefinition``; no cutoffs)."""
        if self.is_default:
            raise TargetError("the oncotype target uses label_scheme (contracts.label_definition)")
        return LabelDefinition(self.key, (), self.class_names, positive_class,
                               rule=f"target {self.key}: {self.eligibility} (mribreast.data.targets)")

    def source_predictors(self) -> tuple[str, ...]:
        """Tabular predictor columns derived from this target's source columns (never allowed as predictors)."""
        return tuple(p for s in self.sources if s in SOURCE_COLUMNS for p in SOURCE_COLUMNS[s].predictors)

    def describe(self) -> dict[str, Any]:
        return {"target": self.key, "family": self.family, "kind": self.kind, "role": self.role,
                "class_names": list(self.class_names), "sources": list(self.sources), "eligibility": self.eligibility,
                "policy_profile": self.profile, "external": self.external}


def _registry_path() -> Path:
    return Path(str(resources.files("mribreast.data").joinpath("targets.tsv")))


def load_registry() -> dict[str, TargetSpec]:
    out: dict[str, TargetSpec] = {}
    with open(_registry_path(), encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            spec = TargetSpec(
                key=row["target"], status=row["status"], family=row["family"], kind=row["kind"], role=row["role"],
                class_names=tuple(c for c in row["classes"].split("|") if c),
                sources=tuple(s for s in row["sources"].split("|") if s), rule=row["rule"],
                eligibility=row["eligibility"], profile=row["profile"] or "default", external=row["external"],
                design_id=row["design_id"], note=row["note"])
            if spec.key in out:
                raise ValueError(f"targets.tsv: duplicate target {spec.key}")
            if spec.status not in STATUSES or spec.kind not in KINDS or spec.profile not in PROFILES \
                    or spec.role not in ROLES:
                raise ValueError(f"targets.tsv: bad status/kind/profile/role for {spec.key}")
            if spec.status == "active" and not spec.is_default:
                if spec.rule not in ENCODERS:
                    raise ValueError(f"targets.tsv: active target {spec.key} names unknown rule {spec.rule!r}")
                if spec.kind not in ("binary", "multiclass") or spec.num_classes < 2:
                    raise ValueError(f"targets.tsv: active target {spec.key} must be binary/multiclass with classes")
                if (spec.kind == "binary") != (spec.num_classes == 2):
                    raise ValueError(f"targets.tsv: {spec.key}: kind {spec.kind} with {spec.num_classes} classes")
                unknown = [s for s in spec.sources if s not in SOURCE_COLUMNS]
                if unknown:
                    raise ValueError(f"targets.tsv: {spec.key} names unknown source columns {unknown}")
            out[spec.key] = spec
    if DEFAULT_TARGET not in out:
        raise ValueError("targets.tsv lacks the default target 'oncotype'")
    return out


REGISTRY = load_registry()


def get_target(key: str) -> TargetSpec:
    if key not in REGISTRY:
        raise TargetError(f"unknown target {key!r}; registered: {', '.join(REGISTRY)}")
    return REGISTRY[key]


def require_active(key: str) -> TargetSpec:
    spec = get_target(key)
    if spec.status != "active":
        raise TargetError(f"target {key} is registered as planned ({spec.kind}; {spec.note}): it cannot be trained yet "
                          "(docs/research/multi-target-design.md section 3.8)")
    return spec


# ----------------------------------------------------------------------------------------------- labels
def target_labels(path: str | Path, spec: TargetSpec, *, raw: pd.DataFrame | None = None
                  ) -> tuple[pd.DataFrame, SourceTable]:
    """Per workbook patient: ``patient_id, target_value, label, reason`` for an active non-default target."""
    if spec.is_default or spec.status != "active":
        raise TargetError(f"target_labels needs an active non-default target, got {spec.key} ({spec.status})")
    table = read_sources(path, (*spec.sources, *RULE_SOURCES.get(spec.rule, ())), raw=raw, purpose=f"target {spec.key}")
    labels = ENCODERS[spec.rule](table)
    bad = labels["label"].dropna()
    if not bad.isin(range(spec.num_classes)).all():
        raise TargetError(f"target {spec.key}: encoder produced labels outside 0..{spec.num_classes - 1}")
    return labels, table


# ----------------------------------------------------------------------------------------------- pathology group
#: post_biopsy feature group ``pathology``: predictor column -> source key (receptors and grade from the workbook)
PATHOLOGY_PREDICTORS = {"pathology_er": "er", "pathology_pr": "pr", "pathology_her2": "her2",
                        "pathology_grade": "nottingham_grade"}


def pathology_features(path: str | Path, *, raw: pd.DataFrame | None = None,
                       exclude: Sequence[str] = ()) -> tuple[pd.DataFrame, list[str], list[str]]:
    """``patient_id`` + pathology predictors (categorical codes: receptor 0/1/NaN, grade 1-3) minus ``exclude``."""
    columns = [c for c in PATHOLOGY_PREDICTORS if c not in set(exclude)]
    table = read_sources(path, [PATHOLOGY_PREDICTORS[c] for c in columns], raw=raw, purpose="feature group pathology")
    out = pd.DataFrame({"patient_id": table.frame["patient_id"]})
    for column in columns:
        key = PATHOLOGY_PREDICTORS[column]
        out[column] = (_grade(table) if key == "nottingham_grade" else _receptor(table, key)).to_numpy()
    dropped = [c for c in PATHOLOGY_PREDICTORS if c in set(exclude)]
    return out, columns, dropped


#: harmonised pooled predictors (data/pooled.py): column -> how Duke derives it from the workbook
POOLED_DUKE_PREDICTORS = {"age_at_diagnosis_years": "date_of_birth", "pathology_hr": "er|pr", "pathology_her2": "her2"}


def pooled_duke_features(path: str | Path, *, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """``patient_id`` + the pooled predictors of Duke patients: age (years), HR (ER+ or PR+ -> 1, ER- and PR- -> 0)
    and HER2 (borderline -> NaN), coded like the harmonised external columns ``age``, ``hr_pos``, ``her2``."""
    table = read_sources(path, ("date_of_birth", "er", "pr", "her2"), raw=raw, purpose="cohort_profile=pooled")
    hr, her2, _ = _hr_her2(table)
    return pd.DataFrame({"patient_id": table.frame["patient_id"].to_numpy(),
                         "age_at_diagnosis_years": _age(table).to_numpy(),
                         "pathology_hr": hr.to_numpy(), "pathology_her2": her2.to_numpy()})


# ----------------------------------------------------------------------------------------------- master split strata
MASTER_STRATA_SOURCES = ("er", "nottingham_grade", "oncotype_score")


def master_strata(path: str | Path, *, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """``patient_id, stratum`` for the master split: ER (pos/neg/NA) x grade 3 (yes/no/NA) x has an Oncotype score."""
    table = read_sources(path, MASTER_STRATA_SOURCES, raw=raw, purpose="split_scheme=master strata")
    er = _receptor(table, "er").map({1.0: "er+", 0.0: "er-"}).fillna("er?")
    grade = _grade(table).map(lambda g: "g3" if g == 3 else ("g12" if g in (1, 2) else "g?"))
    rs = _numeric(table.frame["oncotype_score"]).notna().map({True: "rs", False: "no_rs"})
    return pd.DataFrame({"patient_id": table.frame["patient_id"], "stratum": er + "|" + grade + "|" + rs})


# ----------------------------------------------------------------------------------------------- external cohorts
def external_hr(frame: pd.DataFrame) -> pd.Series:
    """HR status of harmonised external rows: ``hr_pos`` when coded 0/1, else from ``er``/``pr`` (ER+ or PR+ -> 1,
    ER- and PR- -> 0), else NaN. MAMA-MIA ISPY2 has HR only; TCGA/ISPY1/NACT carry ER and PR as well."""
    def num(column: str) -> pd.Series:
        values = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)
        return values.where(values.isin([0, 1]))

    hr, er, pr = num("hr_pos"), num("er"), num("pr")
    derived = pd.Series(np.nan, index=frame.index)
    derived[(er == 1) | (pr == 1)] = 1.0
    derived[(er == 0) & (pr == 0)] = 0.0
    return hr.where(hr.notna(), derived)


def external_labels(spec: TargetSpec, frame: pd.DataFrame) -> pd.Series | None:
    """Labels of ``spec`` from harmonised external columns (docs/datasets/external-contract.md), NaN = unknown.

    ``None`` when the target has no external counterpart (surrogate analyses only).
    """
    rule = spec.external
    if not rule or spec.is_default:
        return None

    def num(column: str) -> pd.Series:
        return pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)

    def text(column: str) -> pd.Series:
        if column not in frame:
            return pd.Series(np.nan, index=frame.index, dtype=object)
        values = frame[column].astype(str).str.strip()
        return values.where(~values.str.lower().isin(["", "nan", "none"]))

    if rule in ("er", "pr", "her2", "hr_pos", "pcr"):
        values = num(rule)
        return values.where(values.isin([0, 1]))
    if rule in ("tn_hr", "subtype4_hr"):
        hr, her2 = external_hr(frame), num("her2").where(num("her2").isin([0, 1]))
        if rule == "tn_hr":
            return ((hr == 0) & (her2 == 0)).astype(float).where(hr.notna() & her2.notna())
        out = pd.Series(np.nan, index=frame.index)
        out[(hr == 1) & (her2 == 0)] = 0.0
        out[(hr == 1) & (her2 == 1)] = 1.0
        out[(hr == 0) & (her2 == 1)] = 2.0
        out[(hr == 0) & (her2 == 0)] = 3.0
        return out
    if rule == "grade==3":
        grade = num("grade")
        return (grade == 3).astype(float).where(grade.isin([1, 2, 3]))
    if rule == "grade3_vs_1":
        grade = num("grade")
        return grade.map({3.0: 1.0, 1.0: 0.0})
    if rule.startswith("subtype=="):
        subtype = text("subtype")
        return (subtype == rule.split("==", 1)[1]).astype(float).where(subtype.notna())
    if rule == "subtype":
        mapping = {"luminal_a": 0.0, "luminal_b": 1.0, "her2_enriched": 2.0, "triple_negative": 3.0}
        return text("subtype").map(mapping)
    if rule == "age>=50":
        age = num("age")
        return (age >= 50).astype(float).where(age.notna())
    if rule == "manufacturer~ge":
        maker = text("manufacturer")
        return maker.map(lambda m: float(bool(re.search(r"\bge\b|general electric", str(m), re.I)))
                         if isinstance(m, str) else np.nan)
    raise TargetError(f"target {spec.key}: unknown external rule {rule!r}")


__all__ = ["DEFAULT_TARGET", "REGISTRY", "SOURCE_COLUMNS", "TargetError", "TargetSpec", "SourceTable", "get_target",
           "require_active", "load_registry", "parse_coding", "read_sources", "target_labels", "PATHOLOGY_PREDICTORS", "pathology_features", "master_strata", "external_labels",
           "external_hr", "ENCODERS", "PCR_CATEGORIES",
           "POOLED_DUKE_PREDICTORS", "pooled_duke_features"]
