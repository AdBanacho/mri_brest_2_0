"""Shared input side of the pooled per-study feature jobs (``mricore-embed --roi mask`` and ``radiomics``).

* :func:`load_studies` joins the phase records (``pooled-phases``) with the unified lesion masks
  (``pooled-seg-unify``): one :class:`PooledStudy` per study with both, an audit row for every other one.
* :func:`load_volumes` reads pre / early / late post-contrast volumes and the mask of one study and checks that they
  share one grid. When early and late are the same phase the volume is read once.
* :func:`pre_scale` and :func:`enhancement` are the intensity rules of docs/research/pooled-design.md section 2.3:
  per-study percentile scaling on the pre-contrast phase, and (post - pre) / pre with a floor on the denominator.
* :func:`run_studies` is the resumable loop: per-study cache, optional shard, failures audited and not cached.
* :func:`publish` writes the audit CSV, the manifest and, last, the feature CSV (its presence marks the job as done).

No value here is fitted across patients.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from nibabel.filebasedimages import ImageFileError

from mribreast.contracts import COLLECTION, PATIENT_ID, STUDY_ID
from mribreast.data.pooled_features import ID_COLUMNS, PHASE_KEYS, unexpected_columns
from mribreast.prepare.mricore_embed import EmbeddingCache, _input_stamp

SERIES_PHASES = ("pre", "early", "late")
PHASE_RULES = ("time", "index")
FLOOR_FRACTION = 0.05            # denominator floor of the enhancement map / upper pre-contrast percentile
# a bad study is audited; anything else (CUDA out of memory, missing package) stops the job, which then resumes
STUDY_ERRORS = (OSError, EOFError, ValueError, LookupError, zlib.error, ImageFileError)
AUDIT_COLUMNS = (PATIENT_ID, STUDY_ID, COLLECTION, "status", "detail", "phase_rule", "same_early_late", "mask_origin",
                 "qc_flag")


class PooledInputError(ValueError):
    """The phase records or the mask manifest cannot be used (duplicate study, fold-specific mask, ...)."""


@dataclass(frozen=True)
class PooledStudy:
    patient_id: str              # canonical patient key (mribreast.data.pooled)
    study_id: str
    collection: str
    plane: str
    image_root: str
    series: Mapping[str, str]    # pre / early / late -> series UID
    phase_rule: str              # rule that chose the phases: time | index
    mask_path: str
    mask_origin: str = ""
    qc_flag: str = ""

    def audit(self, status: str, detail: str = "") -> dict[str, Any]:
        return {PATIENT_ID: self.patient_id, STUDY_ID: self.study_id, COLLECTION: self.collection, "status": status,
                "detail": detail, "phase_rule": self.phase_rule,
                "same_early_late": int(self.series["early"] == self.series["late"]),
                "mask_origin": self.mask_origin, "qc_flag": self.qc_flag}


@dataclass
class StudyVolumes:
    images: dict[str, np.ndarray]     # pre / early / late (late is early when they are the same phase)
    mask: np.ndarray                  # bool
    affine: np.ndarray
    spacing: tuple[float, float, float]


def _read(path: str | Path, what: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise PooledInputError(f"{what} missing: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_studies(phase_records: str | Path, mask_manifest: str | Path, phase_rule: str = "time"
                 ) -> tuple[list[PooledStudy], list[dict[str, Any]]]:
    """``(usable studies, audit rows of the others)`` in the order of the phase records.

    ``phase_rule=time`` uses the primary selection of the records (time rule, index rule where a study has no valid
    times); ``index`` uses phases 0-1-2 for every study (sensitivity analysis)."""
    from mribreast.data.pooled import canonical_collection, canonical_patient_key
    from mribreast.imaging.masks.local import read_mask_manifest

    if phase_rule not in PHASE_RULES:
        raise PooledInputError(f"phase rule {phase_rule!r} not in {PHASE_RULES}")
    records = _read(phase_records, "phase records")
    dup = records["study_id"].duplicated()
    if dup.any():
        raise PooledInputError(f"{phase_records}: duplicate studies {records.loc[dup, 'study_id'].tolist()[:3]}")
    if not Path(mask_manifest).is_file():
        raise PooledInputError(f"unified mask manifest missing: {mask_manifest}")
    masks = read_mask_manifest(mask_manifest)
    if (masks["fold"] != "").any() or (masks["slice_id"] != "").any():
        raise PooledInputError(f"{mask_manifest}: needs whole-volume, fold-agnostic masks (pooled-seg-unify)")
    dup = masks["study_id"].duplicated()
    if dup.any():
        raise PooledInputError(f"{mask_manifest}: several masks for studies {masks.loc[dup, 'study_id'].tolist()[:3]}")
    by_study = {m["study_id"]: m for m in masks.to_dict("records")}
    studies, audit = [], []
    for r in records.to_dict("records"):
        collection = canonical_collection(r["collection"])
        mask = by_study.pop(r["study_id"], None)
        if phase_rule == "index":
            chosen = [s for s in str(r["index_series"]).split("|") if s]
        else:
            chosen = [r[f"{p}_series"] for p in SERIES_PHASES if r[f"{p}_series"]]
        study = PooledStudy(
            patient_id=canonical_patient_key(collection, r["patient_id"]), study_id=r["study_id"],
            collection=collection, plane=r["plane"], image_root=r["image_root"],
            series=dict(zip(SERIES_PHASES, chosen)) if len(chosen) == 3 else dict.fromkeys(SERIES_PHASES, ""),
            phase_rule="index" if phase_rule == "index" else r["primary_rule"], mask_path=mask["path"] if mask else "",
            mask_origin=(mask or {}).get("mask_origin", ""), qc_flag=(mask or {}).get("qc_flag", ""))
        if len(chosen) != 3:
            audit.append(study.audit("no_phases", f"{len(chosen)} of 3 series selected"))
        elif mask is None:
            audit.append(study.audit("no_mask"))
        elif mask["patient_id"] != r["patient_id"]:
            raise PooledInputError(f"study {r['study_id']}: patient differs between phase records and mask manifest")
        else:
            studies.append(study)
    for m in by_study.values():
        audit.append({**dict.fromkeys(AUDIT_COLUMNS, ""), PATIENT_ID: m["patient_id"], STUDY_ID: m["study_id"],
                      COLLECTION: m.get("collection", ""), "status": "no_phase_record",
                      "mask_origin": m.get("mask_origin", ""), "qc_flag": m.get("qc_flag", "")})
    return studies, audit


# =========================================================================== volumes and intensities
def _paths(study: PooledStudy) -> dict[str, Path]:
    from mribreast.imaging.geometry import series_path

    if not Path(study.mask_path).is_file():
        raise FileNotFoundError(f"mask file missing: {study.mask_path}")
    return {**{p: series_path(study.image_root, study.series[p]) for p in SERIES_PHASES},
            "mask": Path(study.mask_path)}


def load_volumes(study: PooledStudy) -> StudyVolumes:
    """Volumes and lesion mask (class code > 0) of one study on their common native grid."""
    import nibabel as nib

    from mribreast.imaging.geometry import geometry_from_affine, load_series, same_grid
    from mribreast.imaging.masks.local import load_mask_array

    paths = _paths(study)
    images, affine = {}, None
    for phase in SERIES_PHASES:
        if phase == "late" and study.series["late"] == study.series["early"]:
            images["late"] = images["early"]
            continue
        volume, this = load_series(paths[phase])
        if affine is None:
            affine, shape = this, volume.shape
        elif not same_grid(shape, affine, volume.shape, this):
            raise ValueError(f"{phase} phase is not on the pre-contrast grid ({volume.shape} vs {shape})")
        images[phase] = volume
    mask = load_mask_array(str(paths["mask"])) > 0
    if not same_grid(shape, affine, mask.shape, np.asarray(nib.load(str(paths["mask"])).affine)):
        raise ValueError(f"mask is not on the image grid ({mask.shape} vs {shape})")
    if not mask.any():
        raise ValueError("empty lesion mask")
    return StudyVolumes(images, mask, affine, tuple(geometry_from_affine(shape, affine).spacing))


def pre_scale(pre: np.ndarray, percentiles: Sequence[float] = (0.5, 99.5)) -> tuple[float, float]:
    """``(low, high)`` percentiles of the whole pre-contrast volume; every phase of the study is scaled with them."""
    low, high = (float(v) for v in np.percentile(pre, list(percentiles)))
    if not (math.isfinite(low) and math.isfinite(high) and high > low and high > 0):
        raise ValueError(f"pre-contrast volume has no usable intensity range (percentiles {low:g}, {high:g})")
    return low, high


def enhancement(pre: np.ndarray, post: np.ndarray, high: float, *, clip: Sequence[float],
                floor_fraction: float = FLOOR_FRACTION) -> np.ndarray:
    """``(post - pre) / max(pre, floor_fraction * high)``, clipped. ``high`` is the upper pre-contrast percentile, so
    air, zero and negative voxels never divide by (almost) zero."""
    floor = float(floor_fraction) * float(high)
    if not floor > 0:
        raise ValueError("enhancement map needs a positive denominator floor")
    pre = np.asarray(pre, dtype=np.float32)
    out = (np.asarray(post, dtype=np.float32) - pre) / np.maximum(pre, np.float32(floor))
    return np.clip(out, clip[0], clip[1], out=out)


# =========================================================================== loop
def settings_key(settings: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def parse_shard(text: str | None) -> tuple[int, int]:
    """``"i/n"`` (0-based) -> ``(i, n)``; ``None`` -> everything."""
    if not text:
        return 0, 1
    match = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not match or int(match.group(1)) >= int(match.group(2)):
        raise SystemExit(f"--shard expects i/n with 0 <= i < n, got {text!r}")
    return int(match.group(1)), int(match.group(2))


@dataclass
class FeatureTable:
    ids: list[dict[str, str]] = field(default_factory=list)
    columns: list[str] | None = None
    values: list[np.ndarray] = field(default_factory=list)

    def add(self, study: PooledStudy, columns: Sequence[str], values: np.ndarray) -> None:
        if self.columns is None:
            self.columns = list(columns)
        elif self.columns != list(columns):
            raise RuntimeError(f"{study.study_id}: feature names differ from the other studies "
                               f"({len(columns)} vs {len(self.columns)}); clear the cache or check the extractor")
        self.ids.append({PATIENT_ID: study.patient_id, STUDY_ID: study.study_id, COLLECTION: study.collection})
        self.values.append(np.asarray(values, dtype=np.float64))

    def frame(self) -> pd.DataFrame:
        columns = self.columns or []
        data = np.vstack(self.values) if self.values else np.empty((0, len(columns)))
        return pd.concat([pd.DataFrame(self.ids, columns=list(ID_COLUMNS)), pd.DataFrame(data, columns=columns)], axis=1)


Compute = Callable[[PooledStudy], tuple[Sequence[str], np.ndarray, dict[str, Any]]]


def run_studies(studies: Sequence[PooledStudy], compute: Compute, cache: EmbeddingCache, *,
                shard: tuple[int, int] = (0, 1)) -> tuple[FeatureTable, list[dict[str, Any]]]:
    """Features of every study of the shard (study ``k`` belongs to shard ``k mod n``), one study in memory at a time.

    ``compute(study)`` returns ``(feature names, values, info)``. A result is cached at once and reused only while the
    series UIDs, the canonical ids and the size/mtime of the image and mask files are unchanged; failures are audited
    (``status=failed``) and tried again by the next run."""
    index, count = shard
    mine = list(studies)[index::count]
    table, audit = FeatureTable(), []
    for n, study in enumerate(mine, start=1):
        try:
            paths = _paths(study)
            expect = {"patient_id": study.patient_id, "collection": study.collection, "plane": study.plane,
                      "series": [study.series[p] for p in SERIES_PHASES], "inputs": _input_stamp([*paths.values()])}
            cached = cache.load(study.study_id, expect)
            if cached is not None:
                columns, info = cached["columns"], cached["info"]
                values = np.asarray([np.nan if v is None else v for v in cached["values"]], dtype=np.float64)
            else:
                columns, values, info = compute(study)
                values = np.asarray(values, dtype=np.float64)
                values[~np.isfinite(values)] = np.nan
                cache.store(study.study_id, {**expect, "info": info, "columns": list(columns),
                                             "values": [None if np.isnan(v) else float(v) for v in values]})
        except STUDY_ERRORS as error:
            audit.append(study.audit("failed", f"{type(error).__name__}: {error}"))
        else:
            table.add(study, columns, values)
            audit.append({**study.audit("ok", "cached" if cached is not None else ""), **info})
        print(f"[{n}/{len(mine)}] {study.study_id} {audit[-1]['status']} {audit[-1]['detail']}", flush=True)
    return table, audit


def audit_frame(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    extra = [c for c in frame.columns if c not in AUDIT_COLUMNS]
    return frame.reindex(columns=[*AUDIT_COLUMNS, *extra])


def output_paths(output: str | Path, shard: tuple[int, int], limit: int, manifest_name: str) -> dict[str, Path]:
    """Files of one run. A shard writes only its audit (and the cache); a ``--limit`` run gets its own file names, so
    a smoke run is never taken for the finished table."""
    output = Path(output)
    stem = output.with_suffix("")
    cache = Path(f"{stem}_cache")
    if limit:
        stem = Path(f"{stem}_limit{limit}")
        output = stem.with_suffix(".csv")
    if shard[1] > 1:
        return {"cache": cache, "audit": Path(f"{stem}_shards") / f"shard_{shard[0]:03d}_of_{shard[1]:03d}_audit.csv"}
    return {"cache": cache, "output": output, "audit": Path(f"{stem}_audit.csv"),
            "manifest": Path(f"{stem}_{manifest_name}.json")}


def publish(paths: Mapping[str, Path], table: FeatureTable, audit: Sequence[Mapping[str, Any]],
            pattern: re.Pattern[str], manifest: Mapping[str, Any], cache: EmbeddingCache) -> int:
    """Write the outputs of a run; returns the exit code (1 when no study has features)."""
    from mribreast.artifacts.core import write_json_atomic, write_text_atomic

    frame = audit_frame(audit)
    write_text_atomic(paths["audit"], frame.to_csv(index=False, lineterminator="\n"))
    if "output" not in paths:       # shard: the unsharded run assembles the table from the cache
        print(f"shard done: {len(table.ids)} studies cached in {cache.directory}; audit {paths['audit']}")
        return 0 if table.ids or not len(frame) else 1
    if not table.ids:
        print(f"no study has features; see {paths['audit']}")
        return 1
    features = table.frame()
    bad = unexpected_columns(features.columns, pattern)
    if bad:
        raise RuntimeError(f"feature names outside /{pattern.pattern}/: {bad[:5]}")
    counts = frame.groupby([COLLECTION, "status"]).size()
    write_json_atomic(paths["manifest"], {
        "schema_version": 1, **manifest, "studies": int(len(features)), "features": len(table.columns or []),
        "phases": list(PHASE_KEYS), "counts": {f"{c or '-'}:{s}": int(n) for (c, s), n in counts.items()},
        "same_early_late": int((pd.to_numeric(frame.loc[frame["status"] == "ok", "same_early_late"]) == 1).sum()),
        "cache": {"dir": str(cache.directory), "reused": cache.hits, "computed": cache.writes},
        "note": "unscaled per-study values; imputation and scaling are fitted inside the training folds"})
    # published last: its presence marks the job as done (pipeline.sh stage pooled_features)
    write_text_atomic(paths["output"], features.to_csv(index=False, float_format="%.7g", lineterminator="\n"))
    print(f"wrote {paths['output']} ({len(features)} studies, {len(table.columns or [])} features; "
          f"{int((frame['status'] != 'ok').sum())} without features, see {paths['audit'].name})")
    return 0


def input_manifest(args: Any) -> dict[str, Any]:
    """Inputs with content fingerprints, the segmentation gate recorded next to the unified manifest and, per mask origin,
    what the masks were made with and which cohorts trained that segmenter (pooled design section 5.6)."""
    from mribreast.artifacts.core import file_fingerprint, read_json

    masks = _read(args.mask_manifest, "mask manifest")
    for column in ("mask_origin", "model_id", "known_overlap"):
        masks[column] = masks[column] if column in masks else ""
    origins = {str(origin): {"studies": int(len(rows)), "model_id": sorted(set(rows["model_id"]) - {""}),
                             "known_overlap": sorted(set(rows["known_overlap"]) - {""})}
               for origin, rows in masks.groupby("mask_origin", sort=True)}

    summary = Path(args.mask_manifest).parent / "unified_summary.json"
    gate = read_json(summary).get("gate_g_s") if summary.is_file() else None
    return {"inputs": {k: {"path": str(getattr(args, k)), "fingerprint": file_fingerprint(getattr(args, k))}
                       for k in ("phase_records", "mask_manifest")}, "gate_g_s": gate, "mask_origins": origins}


def check_output(output: str | Path, studies: Sequence[PooledStudy]) -> None:
    target = Path(output).resolve()
    for root in {s.image_root for s in studies if s.image_root}:
        if Path(root).resolve() in target.parents:
            raise SystemExit(f"--output must not be inside an image root ({root})")


__all__ = ["AUDIT_COLUMNS", "FLOOR_FRACTION", "PHASE_RULES", "SERIES_PHASES", "FeatureTable", "PooledInputError",
           "PooledStudy", "StudyVolumes", "check_output", "enhancement", "input_manifest", "load_studies",
           "load_volumes", "output_paths", "parse_shard", "pre_scale", "publish", "run_studies", "settings_key"]
