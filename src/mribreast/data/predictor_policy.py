"""Versioned allowed-predictor policy (which tabular columns may be used at a prediction time).

The policy is a JSON document (packaged default: ``allowed_predictors_v1.json``;
``cfg["allowed_predictors_file"]`` overrides it).  Every tabular predictor that
reaches a model must

1. be allowed for the configured ``prediction_time`` by its feature group
   (exact names for clinical/density, a name prefix for imaging families), and
2. not match any forbidden name / token / substring (oncotype score, label,
   pathology, receptors, stage, grade, therapy, outcome ...).

A column that fails either rule raises :class:`PredictorPolicyError`.  The
policy id + version are written into cohort notes and ``tabular_branch.json``.

Version 2 (``allowed_predictors_v2.json``, multi-target design section 3.3) adds

* ``profiles``: per target policy profile, columns removed on top of the forbidden list;
* groups with ``exempt_from_forbidden`` (feature group ``pathology`` at ``prediction_time=post_biopsy``): their
  exact column names pass the forbidden tokens (``er``, ``grade`` ...);
* target awareness (:func:`target_forbidden`): the target's own source columns and every predictor derived from them
  are rejected whatever the profile allows.

v1 stays the packaged default of the Oncotype target at ``prediction_time=mri`` (:func:`policy_from_cfg`), so its
behaviour and the ids of existing runs do not change.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.contracts import LABEL, ONCOTYPE_SCORE, PATIENT_ID, SERIES_UIDS, STUDY_ID

DEFAULT_POLICY_FILE = "allowed_predictors_v1.json"
TARGET_POLICY_FILE = "allowed_predictors_v2.json"
RESERVED_COLUMNS = (PATIENT_ID, STUDY_ID, LABEL, SERIES_UIDS, ONCOTYPE_SCORE)


class PredictorPolicyError(ValueError):
    """A configured predictor is not allowed (post-outcome, label-leaking or unknown)."""


@dataclass(frozen=True)
class GroupRule:
    columns: tuple[str, ...] = ()
    prefixes: tuple[str, ...] = ()
    sensitive: bool = False
    exempt: bool = False      # exact ``columns`` pass the forbidden list (v2 ``exempt_from_forbidden``)

    def allows(self, column: str) -> bool:
        return column in self.columns or any(column.startswith(p) for p in self.prefixes)


@dataclass(frozen=True)
class PredictorPolicy:
    policy_id: str
    version: str
    prediction_times: Mapping[str, Mapping[str, GroupRule]]
    forbidden_exact: tuple[str, ...]
    forbidden_tokens: tuple[str, ...]
    forbidden_substrings: tuple[str, ...]
    source: str
    sha256: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    profiles: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def profile_forbidden(self, profile: str) -> tuple[str, ...]:
        """Columns a target policy profile removes; ``default`` needs no entry, any other profile does."""
        if profile in self.profiles:
            return self.profiles[profile]
        if profile == "default":
            return ()
        raise PredictorPolicyError(f"policy {self.policy_id} v{self.version} ({self.source}) has no profile "
                                   f"'{profile}' (allowed_predictors_v2.json defines the target profiles)")

    def exempt(self, column: str, prediction_time: str) -> bool:
        groups = self.prediction_times.get(prediction_time) or {}
        return any(rule.exempt and column in rule.columns for rule in groups.values())

    def describe(self) -> dict[str, Any]:
        return {"policy_id": self.policy_id, "version": self.version, "source": self.source, "sha256": self.sha256}

    # ------------------------------------------------------------------
    def forbidden_reason(self, column: str) -> str | None:
        lowered = str(column).lower()
        if column in RESERVED_COLUMNS or lowered in self.forbidden_exact:
            return "reserved/forbidden column name"
        tokens = [t for t in re.split(r"[^a-z0-9]+", lowered) if t]
        hit = sorted(set(tokens).intersection(self.forbidden_tokens))
        if hit:
            return f"forbidden token {hit}"
        for sub in self.forbidden_substrings:
            if sub in lowered:
                return f"forbidden substring '{sub}'"
        return None

    def group_of(self, column: str, prediction_time: str, include_sensitive: bool) -> str | None:
        groups = self.prediction_times.get(prediction_time)
        if groups is None:
            raise PredictorPolicyError(f"policy {self.policy_id} v{self.version} has no prediction_time '{prediction_time}'")
        for name, rule in groups.items():
            if rule.sensitive and not include_sensitive:
                continue
            if rule.allows(column):
                return name
        return None

    def check(self, columns: Iterable[str], *, prediction_time: str = "mri", include_sensitive: bool = False,
              forbidden_extra: Iterable[str] = ()) -> dict[str, str]:
        """Return ``{column: policy group}`` or raise listing every rejected column.

        ``forbidden_extra``: target-specific columns (:func:`target_forbidden`), rejected before any group rule."""
        problems: list[str] = []
        mapping: dict[str, str] = {}
        extra = {str(c).lower() for c in forbidden_extra}
        for column in columns:
            if str(column).lower() in extra:
                problems.append(f"{column}: forbidden for this target (its source, derived from it, or its policy "
                                "profile)")
                continue
            reason = None if self.exempt(column, prediction_time) and column not in RESERVED_COLUMNS \
                else self.forbidden_reason(column)
            if reason:
                problems.append(f"{column}: {reason}")
                continue
            group = self.group_of(column, prediction_time, include_sensitive)
            if group is None:
                sensitive_group = self.group_of(column, prediction_time, True)
                if sensitive_group is not None:
                    problems.append(f"{column}: sensitive predictor requires include_sensitive=true")
                else:
                    problems.append(f"{column}: not in the allowed list for prediction_time={prediction_time}")
                continue
            mapping[column] = group
        if problems:
            raise PredictorPolicyError(
                f"allowed-predictor policy {self.policy_id} v{self.version} rejected: " + "; ".join(problems))
        return mapping


def _rule(obj: Mapping[str, Any]) -> GroupRule:
    return GroupRule(columns=tuple(obj.get("columns", ())), prefixes=tuple(obj.get("prefixes", ())),
                     sensitive=bool(obj.get("sensitive", False)), exempt=bool(obj.get("exempt_from_forbidden", False)))


def parse_policy(payload: Mapping[str, Any], source: str = "<memory>") -> PredictorPolicy:
    for key in ("policy_id", "version", "prediction_times", "forbidden"):
        if key not in payload:
            raise PredictorPolicyError(f"policy {source} lacks '{key}'")
    major = str(payload["version"]).split(".")[0]
    if major not in ("1", "2"):
        raise PredictorPolicyError(f"unsupported policy major version {payload['version']} in {source}")
    if major == "1" and (payload.get("profiles") or any(
            g.get("exempt_from_forbidden") for groups in payload["prediction_times"].values() for g in groups.values())):
        raise PredictorPolicyError(f"{source}: profiles / exempt_from_forbidden need policy version 2")
    times = {t: {g: _rule(r) for g, r in groups.items()} for t, groups in payload["prediction_times"].items()}
    forbidden = payload["forbidden"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return PredictorPolicy(
        policy_id=str(payload["policy_id"]), version=str(payload["version"]), prediction_times=times,
        forbidden_exact=tuple(s.lower() for s in forbidden.get("exact", ())),
        forbidden_tokens=tuple(s.lower() for s in forbidden.get("tokens", ())),
        forbidden_substrings=tuple(s.lower() for s in forbidden.get("substrings", ())),
        source=source, sha256="sha256:" + hashlib.sha256(canonical.encode()).hexdigest(), raw=payload,
        profiles={name: tuple(spec.get("forbid", ())) for name, spec in (payload.get("profiles") or {}).items()})


def load_policy(path: str | Path | None = None, *, packaged: str = DEFAULT_POLICY_FILE) -> PredictorPolicy:
    """Load ``path`` or the packaged policy ``packaged`` (default: v1)."""
    if path:
        path = Path(path)
        with open(path, encoding="utf-8") as handle:
            return parse_policy(json.load(handle), source=str(path))
    text = resources.files("mribreast.data").joinpath(packaged).read_text(encoding="utf-8")
    return parse_policy(json.loads(text), source=f"package:mribreast.data/{packaged}")


def uses_target_policy(cfg: Mapping[str, Any]) -> bool:
    """v2 for every non-Oncotype target and for prediction_time=post_biopsy; v1 otherwise (unchanged behaviour)."""
    return cfg.get("target", "oncotype") != "oncotype" or cfg.get("prediction_time", "mri") != "mri"


def policy_from_cfg(cfg: Mapping[str, Any]) -> PredictorPolicy:
    packaged = TARGET_POLICY_FILE if uses_target_policy(cfg) else DEFAULT_POLICY_FILE
    return load_policy(cfg.get("allowed_predictors_file") or None, packaged=packaged)


POOLED_PROFILE = "pooled"


def pooled_forbidden(policy: PredictorPolicy, target_family: str) -> tuple[str, ...]:
    """Columns the cohort profile ``pooled`` removes for a target of ``target_family``: its ``forbid`` list (collection,
    scanner, field strength, plane, provenance columns ...) plus its ``receptor_predictors`` unless the family is in
    ``receptors_allowed_for_families`` (pCR: receptors allowed; receptor targets: nothing receptor-related)."""
    spec = (policy.raw.get("profiles") or {}).get(POOLED_PROFILE)
    if spec is None:
        raise PredictorPolicyError(f"policy {policy.policy_id} v{policy.version} ({policy.source}) has no profile "
                                   f"'{POOLED_PROFILE}' (cohort_profile=pooled needs allowed_predictors_v2.json)")
    out = list(spec.get("forbid", ()))
    if target_family not in set(spec.get("receptors_allowed_for_families", ())):
        out += list(spec.get("receptor_predictors", ()))
    return tuple(dict.fromkeys(out))


def target_forbidden(policy: PredictorPolicy, cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """Predictor columns never allowed for ``cfg``'s target: its policy profile + everything derived from its sources
    (+ the cohort profile ``pooled`` when ``cohort_profile=pooled``).

    The default (Oncotype) target adds nothing: ``oncotype_score`` is already forbidden by name in every policy."""
    from mribreast.data.targets import get_target

    spec = get_target(cfg.get("target", "oncotype"))
    if spec.is_default:
        return ()
    pooled = pooled_forbidden(policy, spec.family) if cfg.get("cohort_profile", "duke") == POOLED_PROFILE else ()
    return tuple(dict.fromkeys([*policy.profile_forbidden(spec.profile), *spec.source_predictors(), *pooled]))


def check_cfg(policy: PredictorPolicy, columns: Iterable[str], cfg: Mapping[str, Any]) -> dict[str, str]:
    """:meth:`PredictorPolicy.check` with ``cfg``'s prediction time, sensitive opt-in and target."""
    return policy.check(columns, prediction_time=cfg.get("prediction_time", "mri"),
                        include_sensitive=bool(cfg.get("include_sensitive", False)),
                        forbidden_extra=target_forbidden(policy, cfg))


def check_label_leakage(frame: pd.DataFrame, columns: Sequence[str], *, label: str = LABEL,
                        score: pd.Series | None = None, min_rows: int = 5, score_name: str = "oncotype_score") -> None:
    """Data-based guard: reject a predictor that reproduces the label or the score exactly."""
    targets: dict[str, pd.Series] = {}
    if label in frame:
        targets["label"] = frame[label]
    if score is not None:
        targets[score_name] = pd.Series(np.asarray(score), index=frame.index)
    bad = []
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        for name, target in targets.items():
            both = values.notna() & target.notna()
            if both.sum() >= min_rows and np.allclose(values[both].to_numpy(float), target[both].to_numpy(float)):
                bad.append(f"{column} == {name}")
    if bad:
        raise PredictorPolicyError("predictors reproduce the target: " + ", ".join(bad))
