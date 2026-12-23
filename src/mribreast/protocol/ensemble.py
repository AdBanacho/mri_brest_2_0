"""Seed ensemble around any ``BranchTrainer`` (``ensemble_seeds``; pooled design section 4, safeguard R2).

The branch is trained N times on the same fold data with different seeds; its prediction is the mean probability of
the members. The protocol sees one predictor, so thresholds, alpha and every metric are computed on the ensemble.

Resume: a member is published atomically (``COMPLETE``) in ``FoldData.resume_dir`` as soon as it is trained, outside
the fold's staging directory, which an interruption deletes. A restarted fold loads the finished members and trains
only the missing ones. The members are copied into the fold artifact; the training loop removes the resume directory
once the fold is published.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast import MANIFEST_SCHEMA_VERSION
from mribreast.artifacts import atomic_dir, is_complete, mark_complete, read_json, write_json_atomic
from mribreast.artifacts.core import COMPLETE_FLAG
from mribreast.contracts import BranchTrainer, FittedPredictor, FoldData

ENSEMBLE_FILE = "ensemble.json"
SEED_STEP = 10007      # member k is trained with seed + k * SEED_STEP (member 0 = the configured seed)


def member_seeds(seed: int, n: int) -> list[int]:
    return [int(seed) + SEED_STEP * k for k in range(int(n))]


def _member_dir(seed: int) -> str:
    return f"seed_{seed}"


class EnsemblePredictor:
    """Mean probability of the members, study by study."""

    def __init__(self, members: Sequence[FittedPredictor], seeds: Sequence[int], branch: str, directory: Path):
        self.members, self.seeds, self.branch = list(members), list(seeds), branch
        self.directory = Path(directory)
        self.last_member_probabilities: np.ndarray | None = None    # of the latest predict_proba call (validate)

    def member_probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        """``[members, studies, classes]``."""
        probs = np.stack([np.asarray(m.predict_proba(frame), dtype=np.float64) for m in self.members])
        missing = np.isnan(probs).any(axis=2)
        if (missing != missing[0]).any():
            raise ValueError("ensemble members excluded different studies")
        return probs

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self.last_member_probabilities = self.member_probabilities(frame)
        return self.last_member_probabilities.mean(axis=0)

    def for_head(self, head: str) -> "EnsemblePredictor":
        """Ensemble of one extra head: the mean of the members' probabilities for that head."""
        return EnsemblePredictor([m.for_head(head) for m in self.members], self.seeds, self.branch, self.directory)

    def save(self, directory: Path) -> None:
        """Idempotent: the members were written by ``fit``; copies them when saving elsewhere."""
        directory = Path(directory)
        if directory.resolve() != self.directory.resolve():
            shutil.copytree(self.directory, directory, dirs_exist_ok=True)


class EnsembleTrainer:
    """``BranchTrainer`` that trains ``n`` seeds of ``inner``."""

    def __init__(self, inner: BranchTrainer, n: int):
        if n < 2:
            raise ValueError("an ensemble needs at least two seeds")
        self.inner, self.n = inner, int(n)
        self.branch = inner.branch

    # cohort-level steps of the image branch
    def audit(self, frame: pd.DataFrame) -> Mapping[str, pd.DataFrame]:
        return self.inner.audit(frame) if hasattr(self.inner, "audit") else {}

    def warm_cache(self, frame: pd.DataFrame, **options: Any) -> Any:
        return self.inner.warm_cache(frame, **options) if hasattr(self.inner, "warm_cache") else {}

    def fit(self, data: FoldData) -> EnsemblePredictor:
        out = Path(data.output_dir)
        seeds = member_seeds(data.seed, self.n)
        for seed in seeds:
            final = out / _member_dir(seed)
            if data.resume_dir is None:
                final.mkdir(parents=True, exist_ok=True)
                self.inner.fit(replace(data, seed=seed, output_dir=final, resume_dir=None)).save(final)
                continue
            kept = Path(data.resume_dir) / _member_dir(seed)
            if not is_complete(kept):
                with atomic_dir(kept) as staging:
                    self.inner.fit(replace(data, seed=seed, output_dir=staging, resume_dir=None)).save(staging)
                    mark_complete(staging, {"fold": int(data.fold), "seed": seed})
            else:
                marker = read_json(kept / COMPLETE_FLAG)
                if (marker.get("fold"), marker.get("seed")) != (int(data.fold), seed):
                    raise ValueError(f"{kept} holds fold {marker.get('fold')} seed {marker.get('seed')}")
            shutil.copytree(kept, final, ignore=shutil.ignore_patterns(COMPLETE_FLAG), dirs_exist_ok=True)
        write_json_atomic(out / ENSEMBLE_FILE, {
            "schema_version": MANIFEST_SCHEMA_VERSION, "branch": self.branch, "fold": int(data.fold), "seeds": seeds,
            "combination": "mean probability, before threshold and alpha selection",
            "members": [_member_dir(s) for s in seeds]})
        return self.load(out, data.fold)

    def load(self, directory: Path, fold: int) -> EnsemblePredictor:
        directory = Path(directory)
        meta = read_json(directory / ENSEMBLE_FILE)
        if int(meta.get("fold", -1)) != int(fold) or len(meta["seeds"]) != self.n:
            raise ValueError(f"{directory}: ensemble of fold {meta.get('fold')} with {len(meta['seeds'])} seeds, expected "
                             f"fold {fold} with {self.n}")
        members = [self.inner.load(directory / name, fold) for name in meta["members"]]
        return EnsemblePredictor(members, meta["seeds"], self.branch, directory)


__all__ = ["ENSEMBLE_FILE", "EnsemblePredictor", "EnsembleTrainer", "SEED_STEP", "member_seeds"]
