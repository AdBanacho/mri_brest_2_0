"""``prepare-data radiomics``: pooled PyRadiomics features from the lesion mask (model RAD; docs/radiomics.md).

Per study: shape (once) plus first-order and texture features of the pre, early and late phases and the enhancement
map, all with one committed parameter file (``data/radiomics_params_v1.json``). Phases are scaled with the study's
pre-contrast percentiles, the enhancement map is (early - pre) / pre in percent, and PyRadiomics resamples a lesion
crop to 1 mm isotropic voxels.

PyRadiomics is an optional dependency (``.[radiomics]``), imported only when features are computed. Outputs:
``<output>`` (``patient_id, study_id, collection, radiomics_*``), ``<stem>_audit.csv``, ``<stem>_manifest.json``,
per-study cache ``<stem>_cache/<settings key>/``. ``--shard I/N`` fills the cache only (Slurm array).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mribreast.data.pooled_features import PHASE_KEYS
from mribreast.data.radiomics import RADIOMICS_COLUMN, TEXTURE_CLASSES
from mribreast.prepare import pooled_studies as ps
from mribreast.prepare.mricore_embed import EmbeddingCache

CACHE_VERSION = "radiomics-pooled-v1"
PARAMS_FILE = Path(__file__).resolve().parents[1] / "data" / "radiomics_params_v1.json"
DIAGNOSTICS_PREFIX = "diagnostics_"


# =========================================================================== parameters
def load_params(path: str | Path = PARAMS_FILE) -> tuple[dict[str, Any], str]:
    """Parameter file + sha256 of its canonical JSON content (independent of line endings and formatting)."""
    params = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("params_id", "version", "preprocessing", "pyradiomics"):
        if key not in params:
            raise ValueError(f"{path}: parameter file lacks '{key}'")
    setting = params["pyradiomics"]["setting"]
    if "binWidth" not in setting or "binCount" in setting:
        raise ValueError(f"{path}: needs a fixed binWidth (no binCount)")
    if set(params["pyradiomics"]["imageType"]) != {"Original"}:
        raise ValueError(f"{path}: only imageType Original is supported (feature names)")
    if params["preprocessing"]["scale_reference"] != "pre" or params["preprocessing"]["enhancement_post_phase"] != "early":
        raise ValueError(f"{path}: scale_reference must be 'pre' and enhancement_post_phase 'early'")
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return params, "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


# =========================================================================== extractor
class PyRadiomicsExtractor:
    """PyRadiomics behind ``extract(image, mask, spacing, shape)`` (tests replace it with a fake)."""

    def __init__(self, params: Mapping[str, Any]):
        try:
            import radiomics
            import SimpleITK as sitk
            from radiomics import featureextractor
        except ImportError as error:
            raise SystemExit(f"prepare-data radiomics needs PyRadiomics and SimpleITK (pip install '.[radiomics]', "
                             f"docs/radiomics.md): {error}") from error
        radiomics.setVerbosity(40)     # errors only
        self._sitk = sitk
        self.version = str(radiomics.__version__)
        self.versions = {"pyradiomics": self.version, "SimpleITK": str(sitk.Version_VersionString())}
        config = params["pyradiomics"]
        no_shape = {**config, "featureClass": {k: v for k, v in config["featureClass"].items() if k != "shape"}}
        self._with_shape = featureextractor.RadiomicsFeatureExtractor(json.loads(json.dumps(config)))
        self._no_shape = featureextractor.RadiomicsFeatureExtractor(json.loads(json.dumps(no_shape)))

    def _image(self, array: np.ndarray, spacing: Sequence[float]) -> Any:
        image = self._sitk.GetImageFromArray(np.ascontiguousarray(array.transpose(2, 1, 0)))   # [i, j, k] -> [z, y, x]
        image.SetSpacing([float(s) for s in spacing])
        return image

    def extract(self, image: np.ndarray, mask: np.ndarray, spacing: Sequence[float], shape: bool) -> dict[str, Any]:
        extractor = self._with_shape if shape else self._no_shape
        try:
            return dict(extractor.execute(self._image(image.astype(np.float32), spacing),
                                          self._image(mask.astype(np.uint8), spacing)))
        except RuntimeError as error:       # ITK errors of this lesion
            raise ValueError(f"PyRadiomics: {error}") from error


def make_extractor(params: Mapping[str, Any]) -> Any:
    return PyRadiomicsExtractor(params)


def rename_features(raw: Mapping[str, Any], phase: str) -> dict[str, float]:
    """PyRadiomics names -> ``radiomics_shape_<F>`` / ``radiomics_<phase>_<class>_<F>``; ``diagnostics_*`` dropped."""
    out: dict[str, float] = {}
    for name, value in raw.items():
        if name.startswith(DIAGNOSTICS_PREFIX):
            continue
        kind, _, rest = name.partition("_")
        family, _, feature = rest.partition("_")
        if kind != "original" or family not in ("shape", *TEXTURE_CLASSES) or not feature:
            raise RuntimeError(f"unexpected PyRadiomics output {name!r}")
        target = f"radiomics_shape_{feature}" if family == "shape" else f"radiomics_{phase}_{family}_{feature}"
        if not RADIOMICS_COLUMN.fullmatch(target):
            raise RuntimeError(f"PyRadiomics output {name!r} gives the invalid column {target!r}")
        out[target] = float(np.asarray(value).item())
    return out


# =========================================================================== one study
def crop_window(mask: np.ndarray, spacing: Sequence[float], margin_mm: float) -> tuple[slice, ...]:
    """Mask bounding box widened by ``margin_mm`` per side, clipped to the volume."""
    window = []
    for axis in range(3):
        hits = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
        pad = int(math.ceil(margin_mm / float(spacing[axis])))
        window.append(slice(max(0, int(hits[0]) - pad), min(mask.shape[axis], int(hits[-1]) + 1 + pad)))
    return tuple(window)


def study_images(volumes: ps.StudyVolumes, prep: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Scaled lesion crops of the four inputs and the cropped mask. The percentiles come from the whole pre volume."""
    low, high = ps.pre_scale(volumes.images["pre"], prep["scale_percentiles"])
    window = crop_window(volumes.mask, volumes.spacing, prep["crop_margin_mm"])
    crops = {p: volumes.images[p][window] for p in ps.SERIES_PHASES}
    images = {p: (crops[p] - np.float32(low)) * np.float32(prep["scale_to"] / (high - low)) for p in ("pre", "early")}
    same = volumes.images["late"] is volumes.images["early"]
    images["late"] = images["early"] if same else (crops["late"] - np.float32(low)) * np.float32(prep["scale_to"] / (high - low))
    images["enh"] = ps.enhancement(crops["pre"], crops["early"], high, clip=prep["enhancement_clip"],
                                   floor_fraction=prep["enhancement_floor_fraction"]) * np.float32(prep["enhancement_scale"])
    return images, volumes.mask[window]


def study_features(volumes: ps.StudyVolumes, extractor: Any, prep: Mapping[str, Any]
                   ) -> tuple[dict[str, float], dict[str, Any]]:
    images, mask = study_images(volumes, prep)
    features: dict[str, float] = {}
    for phase in PHASE_KEYS:
        if phase == "late" and images["late"] is images["early"]:
            features.update({k.replace("radiomics_early_", "radiomics_late_", 1): v for k, v in features.items()
                             if k.startswith("radiomics_early_")})
            continue
        features.update(rename_features(extractor.extract(images[phase], mask, volumes.spacing, phase == "pre"), phase))
    values = np.array(list(features.values()), dtype=np.float64)
    info = {"lesion_voxels": int(mask.sum()), "lesion_ml": round(float(mask.sum() * np.prod(volumes.spacing)) / 1000.0, 4),
            "n_undefined_features": int((~np.isfinite(values)).sum())}
    return features, info


# =========================================================================== command
def run(args: argparse.Namespace) -> int:
    shard = ps.parse_shard(args.shard)
    params, digest = load_params(args.params_file)
    studies, audit = ps.load_studies(args.phase_records, args.mask_manifest, args.phase_rule)
    ps.check_output(args.output, studies)
    if args.limit:
        studies = studies[:args.limit]
    extractor = make_extractor(params)
    settings = {"version": CACHE_VERSION, "params_sha256": digest, "params_version": params["version"],
                "phase_rule": args.phase_rule, "pyradiomics": extractor.version}
    paths = ps.output_paths(args.output, shard, args.limit, "manifest")
    if args.cache_dir:
        paths["cache"] = Path(args.cache_dir)
    cache = EmbeddingCache(paths["cache"], ps.settings_key(settings))

    def compute(study: ps.PooledStudy) -> tuple[list[str], np.ndarray, dict[str, Any]]:
        features, info = study_features(ps.load_volumes(study), extractor, params["preprocessing"])
        return list(features), np.array(list(features.values())), info

    table, rows = ps.run_studies(studies, compute, cache, shard=shard)
    return ps.publish(paths, table, rows if shard[1] > 1 else [*rows, *audit], RADIOMICS_COLUMN, {
        "command": "radiomics", "settings": settings, "settings_key": cache.key, **ps.input_manifest(args),
        "params": {"file": Path(args.params_file).name, "params_id": params["params_id"], "version": params["version"],
                   "sha256": digest, "content": {k: params[k] for k in ("preprocessing", "pyradiomics")}},
        "versions": dict(getattr(extractor, "versions", {"pyradiomics": extractor.version}))}, cache)


def add_parser(sub) -> None:
    p = sub.add_parser("radiomics", help="pooled PyRadiomics features from the lesion masks (feature group radiomics_pooled)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase_records", required=True, help="pooled-phases phase_records.csv")
    p.add_argument("--mask_manifest", required=True, help="pooled-seg-unify mask_manifest.csv")
    p.add_argument("--output", required=True, help="feature CSV (one row per study)")
    p.add_argument("--phase_rule", choices=ps.PHASE_RULES, default="time",
                   help="time = primary selection of the records; index = phases 0-1-2 (sensitivity analysis)")
    p.add_argument("--params_file", default=str(PARAMS_FILE), help="fixed parameter file (default: the committed v1)")
    p.add_argument("--shard", default=None, metavar="I/N",
                   help="compute only every N-th study into the cache (Slurm array); a run without --shard assembles "
                        "the table and computes what is missing")
    p.add_argument("--limit", type=int, default=0, help="first N studies only (own output names <stem>_limitN*)")
    p.add_argument("--cache_dir", default=None, help="default <output stem>_cache")
    p.set_defaults(func=run)


__all__ = ["PARAMS_FILE", "PyRadiomicsExtractor", "add_parser", "crop_window", "load_params", "make_extractor",
           "rename_features", "run", "study_features", "study_images"]
