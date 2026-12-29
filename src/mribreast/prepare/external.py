"""External cohorts on Helios: non-image fetch, selection -> image download list, check, download, cohort table.

Contract: ``docs/datasets/external-contract.md``.  Committed inputs live in ``configs/datasets/``:

* ``<dataset>.files.csv``     - every non-image file the pipeline needs (``file, source_url, auth, sha256, bytes,
  licence`` + optional ``verify, note``), fetched into ``<external_root>/<dataset>/meta/``;
* ``<dataset>.selection.csv`` - ``key, value, reason``: which patients/timepoints/series the experiments use.

Subcommands (``add_parser(sub)``; also ``python -m mribreast.prepare.external <cmd>``):

* ``external-fetch``    - download the file list (resumable, atomic ``.part`` + ``os.replace``, verified).
  ``auth``: ``none`` (plain HTTPS, incl. the public NBIA REST API), ``gdc`` (GDC data API by file UUID; open
  files need no token, ``$GDC_TOKEN`` is sent only when set), ``synapse`` (personal access token **only** from
  ``$SYNAPSE``; never written, logged or put on a command line).  ``source_url`` schemes: ``https://...``,
  ``synapse:<id>`` (file), ``synapse:<id>/`` (folder, every file), ``synapse-list:<id>`` (anonymous listing of
  the MAMA-MIA image folder written as CSV; metadata only).  ``verify``: ``sha256`` (default) or, for content
  that is not byte-stable (API listings), ``json_rows>=N`` / ``table_rows>=N`` / ``files>=N`` with an optional
  ``;columns=a|b``.
* ``external-select``   - selection + meta -> ``download_list.csv`` (+ the dataset's own selection table:
  ``selected_series.csv`` for I-SPY2, ``tcga_dce_manifest.csv`` for TCGA) and ``selection_summary.json``.
  The download list is always derived, never hand-written.
* ``external-check``    - re-derives the list and fails when ``download_list.csv`` holds anything outside the
  selection; lists downloaded series / converted volumes that no selection uses (``--strict``: fail on them).
* ``external-download`` - downloads exactly the checked list (NBIA series or Synapse image files), sharded for
  Slurm arrays; refuses a list that is not a subset of the selection.
* ``external-cohort``   - ``cohort.csv`` + ``cohort_audit.csv`` (+ ``masks_manifest.csv``) per contract section 3,
  from the outputs of the dataset's own ``*-tables`` / ``*-convert`` commands.
* ``external-reorient`` - rewrites every NIfTI under ``nifti/`` and ``masks/`` to the target axis codes (default
  ``LPS``: what our converter writes for an axial series, i.e. Duke) by axis permutation/flip only - no
  resampling, voxel values unchanged - so sagittal cohorts (I-SPY2, TCGA) pass the use side's orientation audit.

No network access or data reading at import time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DATASETS = ("ispy2", "tcga_breast", "mama_mia", "duke")
COHORT_DATASETS = ("ispy2", "tcga_breast", "mama_mia")
AUTH_MODES = ("none", "synapse", "gdc")
FILES_COLUMNS = ("file", "source_url", "auth", "sha256", "bytes", "licence")
FILES_OPTIONAL = ("verify", "note")
SELECTION_COLUMNS = ("key", "value", "reason")
SYNAPSE_ENV = "SYNAPSE"
GDC_TOKEN_ENV = "GDC_TOKEN"
USER_AGENT = "mribreast-prepare/2.0 (external-fetch)"
CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "datasets"
DOWNLOAD_COLUMNS = ("series_uid", "patient_id", "study_id", "source", "path", "image_count", "bytes", "role")
COHORT_REQUIRED = ("patient_id", "study_id", "collection", "series_uids", "phase_count")
COHORT_OPTIONAL = ("timepoint", "manufacturer", "field_strength", "age", "er", "pr", "her2", "hr_pos", "subtype",
                   "grade", "pcr", "rs_research", "oncotype_score", "mask_available")
COHORT_COLUMNS = COHORT_REQUIRED + COHORT_OPTIONAL
AUDIT_COLUMNS = ("patient_id", "study_id", "collection", "status", "reason", "notes")
SUBTYPES = ("luminal_a", "luminal_b", "her2_enriched", "triple_negative")
BINARY_COLUMNS = ("er", "pr", "her2", "hr_pos", "pcr", "mask_available")
OK_STATUSES = ("converted", "skipped_existing")

ISPY2_CLINICAL = "ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx"
TCGA_DIGEST = "doiJNLP-I50pw3G-nbia-digest.xlsx"
TCGA_READS = "tcga-breast-radiologist-reads.xls"
MAMA_TABLE = "41597_2025_4707_MOESM2_ESM.xlsx"
MAMA_LISTING = "synapse_images_listing.csv"
MAMA_MASKS = "segmentations/expert"
DUKE_DIGEST = "Duke-Breast-Cancer-MRI_v2_20220609-nbia-digest.xlsx"
DUKE_CLINICAL = "Clinical_and_Other_Features.xlsx"


class ExternalError(ValueError):
    """Invalid committed list / selection, or inputs that contradict them."""


# =========================================================================== small helpers
def dataset_root(external_root: str | os.PathLike, dataset: str) -> Path:
    if dataset not in DATASETS:
        raise ExternalError(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    return Path(external_root) / dataset


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv_atomic(frame: pd.DataFrame, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        frame.to_csv(tmp, index=False, lineterminator="\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def write_json_atomic(payload: Any, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _split(value: str) -> list[str]:
    return [v.strip() for v in str(value).split("|") if v.strip()]


def _read_str_csv(path: str | os.PathLike) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# =========================================================================== committed file list
def files_csv_path(dataset: str, files_csv: str | os.PathLike | None = None) -> Path:
    return Path(files_csv) if files_csv else CONFIG_DIR / f"{dataset}.files.csv"


def read_files_list(dataset: str, files_csv: str | os.PathLike | None = None) -> pd.DataFrame:
    """Validated ``<dataset>.files.csv`` (all columns as strings)."""
    path = files_csv_path(dataset, files_csv)
    frame = _read_str_csv(path)
    missing = [c for c in FILES_COLUMNS if c not in frame.columns]
    if missing:
        raise ExternalError(f"{path}: missing columns {missing}")
    for column in FILES_OPTIONAL:
        if column not in frame.columns:
            frame[column] = ""
    if frame["file"].duplicated().any():
        raise ExternalError(f"{path}: duplicate file entries {sorted(frame.loc[frame['file'].duplicated(), 'file'])}")
    for row in frame.itertuples(index=False):
        name = PurePosixPath(row.file)
        if not row.file or name.is_absolute() or ".." in name.parts or "\\" in row.file or ":" in row.file:
            raise ExternalError(f"{path}: unsafe file path {row.file!r} (must be relative under meta/)")
        if row.auth not in AUTH_MODES:
            raise ExternalError(f"{path}: {row.file}: auth must be one of {AUTH_MODES}, got {row.auth!r}")
        scheme = row.source_url.split(":", 1)[0]
        if scheme not in ("https", "synapse", "synapse-list"):
            raise ExternalError(f"{path}: {row.file}: unsupported source_url {row.source_url!r}")
        if (scheme == "synapse") != (row.auth == "synapse"):
            raise ExternalError(f"{path}: {row.file}: synapse: URLs need auth=synapse (and only they)")
        checks = parse_verify(row.verify, row.sha256)
        if checks[0][0] == "sha256" and not re.fullmatch(r"[0-9a-f]{64}", row.sha256):
            raise ExternalError(f"{path}: {row.file}: verify=sha256 needs a 64-hex sha256")
    return frame


_VERIFY = re.compile(r"^(json_rows|table_rows|files)>=(\d+)$")


def parse_verify(spec: str, sha256: str = "") -> list[tuple]:
    """``sha256`` (default) | ``json_rows>=N`` | ``table_rows>=N`` | ``files>=N``, plus ``;columns=a|b``."""
    parts = [p.strip() for p in str(spec or "").split(";") if p.strip()]
    if not parts or parts[0] == "sha256":
        checks: list[tuple] = [("sha256", sha256)]
        parts = parts[1:]
    else:
        match = _VERIFY.match(parts[0])
        if not match:
            raise ExternalError(f"unknown verify rule {parts[0]!r}")
        checks = [(match.group(1), int(match.group(2)))]
        parts = parts[1:]
    for part in parts:
        if not part.startswith("columns="):
            raise ExternalError(f"unknown verify option {part!r}")
        if checks[0][0] in ("sha256", "files"):
            raise ExternalError("columns= applies to json_rows / table_rows only")
        checks.append(("columns", _split(part.split("=", 1)[1])))
    return checks


def _load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, sep="\t" if suffix in (".txt", ".tsv") else ",", dtype=str, keep_default_na=False)


def verify_path(path: str | os.PathLike, verify: str, sha256: str = "") -> tuple[bool, str]:
    """Check a fetched file/folder against its ``verify`` rule; returns ``(ok, detail)``."""
    path = Path(path)
    checks = parse_verify(verify, sha256)
    kind, arg = checks[0]
    try:
        if kind == "files":
            if not path.is_dir():
                return False, "folder missing"
            n = sum(1 for p in path.rglob("*") if p.is_file() and not any(s.startswith(".") for s in p.parts[-1:]))
            return (n >= arg, f"{n} files (need >= {arg})")
        if not path.is_file():
            return False, "file missing"
        if kind == "sha256":
            actual = sha256_file(path)
            return (actual == arg, "sha256 ok" if actual == arg else f"sha256 {actual} != {arg}")
        if kind == "json_rows":
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return False, f"expected a JSON list, got {type(data).__name__}"
            columns = set(data[0]) if data and isinstance(data[0], dict) else set()
            rows = len(data)
        else:
            table = _load_table(path)
            columns, rows = set(map(str, table.columns)), len(table)
        if rows < arg:
            return False, f"{rows} rows (need >= {arg})"
        for extra_kind, wanted in checks[1:]:
            missing = [c for c in wanted if c not in columns]
            if missing:
                return False, f"missing columns {missing}"
        return True, f"{rows} rows"
    except Exception as error:  # noqa: BLE001 - reported as a verification failure
        return False, f"{type(error).__name__}: {error}"


# =========================================================================== fetch
Opener = Callable[[str, Mapping[str, str]], Any]


def _urlopen(url: str, headers: Mapping[str, str]):  # pragma: no cover - network
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    return urllib.request.urlopen(request, timeout=300)


def _http_to_part(url: str, part: Path, *, headers: Mapping[str, str], resume: bool, opener: Opener) -> None:
    """Download ``url`` into ``part``; continues a partial file with a Range request when ``resume``."""
    start = part.stat().st_size if resume and part.is_file() else 0
    request_headers = dict(headers)
    if start:
        request_headers["Range"] = f"bytes={start}-"
    try:
        response = opener(url, request_headers)
    except urllib.error.HTTPError as error:
        if error.code == 416 and start:   # already complete
            return
        raise
    with response:
        if start and getattr(response, "status", 200) != 206:
            start = 0
        with open(part, "ab" if start else "wb") as out:
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)


def _synapse_id(url: str) -> str:
    syn = url.split(":", 1)[1].rstrip("/")
    if not re.fullmatch(r"syn\d+", syn):
        raise ExternalError(f"bad Synapse id in {url!r}")
    return syn


def _fetch_one(row: Mapping[str, str], target: Path, *, staging_root: Path, opener: Opener,
               synapse: Callable[[], Any], lister: Callable[[], Any]) -> None:
    """Fetch one list entry to a staging path and publish it with ``os.replace`` after verification."""
    from mribreast.prepare import mama_mia

    url, verify = row["source_url"], row.get("verify", "")
    staging_root.mkdir(parents=True, exist_ok=True)
    if url.startswith("synapse:") and url.endswith("/"):
        # folder: every file, each published atomically; resumable per file
        client = synapse()
        target.mkdir(parents=True, exist_ok=True)
        for entry in sorted(client.getChildren(_synapse_id(url), includeTypes=["file"]), key=lambda e: e["name"]):
            dest = target / entry["name"]
            if dest.is_file():
                continue
            stage = staging_root / entry["id"]
            try:
                path = mama_mia.download_resource(client, stage, entry["id"])
                os.replace(path, dest)
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        ok, detail = verify_path(target, verify, row.get("sha256", ""))
        if not ok:
            raise ExternalError(f"verification failed: {detail}")
        return
    part = staging_root / f"{target.name}.part"
    if url.startswith("synapse:"):
        stage = staging_root / _synapse_id(url)
        try:
            path = mama_mia.download_resource(synapse(), stage, _synapse_id(url))
            os.replace(path, part)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    elif url.startswith("synapse-list:"):
        syn = _synapse_id(url)
        if syn != mama_mia.SYNAPSE_LAYOUT["images"][0]:
            raise ExternalError(f"synapse-list supports the MAMA-MIA image folder only, got {syn}")
        mama_mia.synapse_plan(lister(), ["images"]).to_csv(part, index=False, lineterminator="\n")
    else:
        headers: dict[str, str] = {}
        if row["auth"] == "gdc" and os.environ.get(GDC_TOKEN_ENV):
            headers["X-Auth-Token"] = os.environ[GDC_TOKEN_ENV]
        stable = parse_verify(verify, row.get("sha256", ""))[0][0] == "sha256"
        _http_to_part(url, part, headers=headers, resume=stable, opener=opener)
    ok, detail = verify_path(part, verify, row.get("sha256", ""))
    if not ok:
        part.unlink(missing_ok=True)   # a corrupt partial file is never resumed
        raise ExternalError(f"verification failed: {detail}")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part, target)


def _default_synapse(dest: Path):
    """Real client; its cache lies beside ``dest`` (``<root>/<dataset>/.synapseCache``), never in the home directory."""
    from mribreast.prepare import mama_mia

    return mama_mia.make_synapse_client(SYNAPSE_ENV, cache_dir=mama_mia.synapse_cache_dir(dest))


def _default_lister():  # pragma: no cover - network
    from mribreast.prepare import mama_mia

    return mama_mia.AnonymousSynapseREST()


def fetch(dataset: str, external_root: str | os.PathLike, *, files_csv: str | os.PathLike | None = None,
          only: Sequence[str] = (), dry_run: bool = False, opener: Opener = _urlopen,
          synapse_factory: Callable[[], Any] | None = None, lister_factory: Callable[[], Any] = _default_lister,
          log: Callable[[str], None] = print) -> pd.DataFrame:
    """Fetch every listed file into ``<root>/<dataset>/meta/``; returns one status row per entry.

    Existing entries that verify are kept (``present``).  Failures never stop the loop; they are returned with
    ``status=failed`` and the reason (the CLI exits non-zero).  ``meta/FETCHED.csv`` records the run.
    """
    files = read_files_list(dataset, files_csv)
    if only:
        unknown = sorted(set(only) - set(files["file"]))
        if unknown:
            raise ExternalError(f"--only: not in the {dataset} file list: {unknown}")
        files = files[files["file"].isin(set(only))]
    meta = dataset_root(external_root, dataset) / "meta"
    clients: dict[str, Any] = {}

    def synapse():
        if "synapse" not in clients:
            if not os.environ.get(SYNAPSE_ENV):
                raise ExternalError(f"auth=synapse: export the Synapse personal access token in ${SYNAPSE_ENV} "
                                    "(environment only; never a file or a command-line argument)")
            clients["synapse"] = synapse_factory() if synapse_factory else _default_synapse(meta)
        return clients["synapse"]

    def lister():
        if "lister" not in clients:
            clients["lister"] = lister_factory()
        return clients["lister"]

    rows = []
    for row in files.to_dict("records"):
        target = meta / row["file"].rstrip("/")
        record = {"file": row["file"], "source_url": row["source_url"], "auth": row["auth"], "status": "",
                  "detail": "", "sha256": "", "bytes": "", "date": date.today().isoformat()}
        ok, detail = verify_path(target, row["verify"], row["sha256"]) if target.exists() else (False, "missing")
        if ok:
            record.update(status="present", detail=detail)
        elif dry_run:
            record.update(status="planned", detail=detail)
            log(f"would fetch {row['source_url']} -> {target} ({row['auth']})")
        else:
            try:
                if target.exists() and not target.is_dir():
                    target.unlink()   # failed verification: fetch again from scratch
                _fetch_one(row, target, staging_root=meta / ".partial", opener=opener, synapse=synapse,
                           lister=lister)
                ok, detail = verify_path(target, row["verify"], row["sha256"])
                record.update(status="fetched" if ok else "failed", detail=detail)
            except Exception as error:  # noqa: BLE001 - collected and reported
                record.update(status="failed", detail=f"{type(error).__name__}: {error}")
            log(f"{record['status']}: {row['file']} ({record['detail']})")
        if target.is_file():
            record.update(sha256=sha256_file(target), bytes=str(target.stat().st_size))
        rows.append(record)
    frame = pd.DataFrame(rows, columns=["file", "source_url", "auth", "status", "detail", "sha256", "bytes", "date"])
    if not dry_run:
        write_csv_atomic(frame, meta / "FETCHED.csv")
        shutil.rmtree(meta / ".partial", ignore_errors=True)
    return frame


# =========================================================================== selection
def selection_path(dataset: str, selection: str | os.PathLike | None = None) -> Path:
    return Path(selection) if selection else CONFIG_DIR / f"{dataset}.selection.csv"


def read_selection(dataset: str, selection: str | os.PathLike | None = None) -> dict[str, str]:
    path = selection_path(dataset, selection)
    frame = _read_str_csv(path)
    missing = [c for c in SELECTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ExternalError(f"{path}: missing columns {missing}")
    if frame["key"].duplicated().any():
        raise ExternalError(f"{path}: duplicate keys")
    if (frame["reason"].str.strip() == "").any():
        raise ExternalError(f"{path}: every selection entry needs a reason")
    return dict(zip(frame["key"], frame["value"]))


def _download_frame(**columns: Any) -> pd.DataFrame:
    frame = pd.DataFrame(columns)
    for column in DOWNLOAD_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    frame = frame[list(DOWNLOAD_COLUMNS)].astype(str).replace({"<NA>": "", "nan": ""})
    return frame.drop_duplicates("series_uid").reset_index(drop=True)


def _first_patients(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    if not limit:
        return frame
    keep = list(dict.fromkeys(frame["patient_id"].astype(str)))[:limit]
    return frame[frame["patient_id"].astype(str).isin(keep)]


def _derive_ispy2(meta: Path, sel: Mapping[str, str], subset: str, limit: int):
    from mribreast.prepare import ispy2

    records: list[dict] = []
    for collection in _split(sel["collections"]):
        records.extend(json.loads((meta / f"getSeries_{collection}.json").read_text(encoding="utf-8")))
    clinical = ispy2.read_clinical(meta / ISPY2_CLINICAL)
    selected, audit = ispy2.select_series(ispy2.series_frame(records), clinical,
                                          timepoints=_split(sel["timepoints"]),
                                          series_types=_split(sel["series_types"]),
                                          require_labels=_split(sel.get("require_labels", "")),
                                          collections=_split(sel["collections"]))
    if subset == "pilot":
        pilot = ispy2.stratified_pilot(selected, int(sel.get("pilot_size", 100)), seed=int(sel.get("pilot_seed", 0)))
        selected = selected[selected["patient_id"].astype(str).isin(set(pilot))]
    elif subset != "full":
        raise ExternalError(f"I-SPY2 subset must be pilot or full, got {subset!r}")
    selected = _first_patients(selected, limit).reset_index(drop=True)
    listing = _download_frame(series_uid=selected["series_uid"], patient_id=selected["patient_id"],
                              study_id=selected["study_uid"], source="nbia", image_count=selected["image_count"],
                              bytes=selected["file_size_bytes"], role=selected["series_type"])
    return listing, {"selected_series.csv": selected}, {"select_audit": audit}


def _derive_tcga(meta: Path, sel: Mapping[str, str], subset: str, limit: int):
    from mribreast.prepare import tcga_breast as tcga

    if sel.get("patients", "digest") != "digest" or sel.get("study", "annotated") != "annotated":
        raise ExternalError("TCGA selection supports patients=digest and study=annotated only")
    series = tcga.series_frame(pd.read_excel(meta / TCGA_DIGEST, sheet_name="Metadata"))
    patients = sorted(set(series["patient_id"]))
    if limit:
        patients = patients[:limit]
    annotated = tcga.read_annotated_series(meta / TCGA_READS) if (meta / TCGA_READS).is_file() else []
    manifest = tcga.select_dce_series(series, patients=patients, annotated_series=annotated)
    manifest = manifest[manifest["dce_role"].isin(_split(sel["dce_roles"]))].reset_index(drop=True)
    listing = _download_frame(series_uid=manifest["series_uid"], patient_id=manifest["patient_id"],
                              study_id=manifest["study_id"], source="nbia", image_count=manifest["image_count"],
                              bytes=manifest["file_size"], role=manifest["dce_role"])
    return listing, {"tcga_dce_manifest.csv": manifest}, {}


def _derive_mama(meta: Path, sel: Mapping[str, str], subset: str, limit: int):
    from mribreast.prepare import mama_mia

    listing = _read_str_csv(meta / MAMA_LISTING)
    wanted = {c.upper() for c in _split(sel["image_collections"])}
    unknown = wanted - set(mama_mia.COLLECTIONS)
    if unknown:
        raise ExternalError(f"unknown MAMA-MIA collections {sorted(unknown)}")
    listing = listing[listing["case_id"].map(mama_mia.collection_of).isin(wanted)]
    if limit:
        cases = sorted(set(listing["case_id"]))[:limit]
        listing = listing[listing["case_id"].isin(cases)]
    listing = listing.sort_values("path").reset_index(drop=True)
    frame = _download_frame(series_uid=listing["syn_id"], patient_id=listing["case_id"].map(mama_mia.patient_id_for_case),
                            study_id="", source="synapse", path=listing["path"],
                            bytes=listing["bytes"] if "bytes" in listing else "", role="image")
    return frame, {}, {}


def duke_profile_series(meta: Path, profile: str, phase_order: str, phase_count: int) -> set[str]:
    """Series UIDs the cohort code uses for one Duke profile (same code path as the train stage)."""
    from mribreast.cli import build_cohort
    from mribreast.config import schema

    values = {"branches": "image", "label_scheme": "oncotype_binary_18", "profile": profile,
              "phase_order": phase_order, "phase_count": str(phase_count),
              "clinical_features_file": str(meta / DUKE_CLINICAL), "metadata_file": str(meta / DUKE_DIGEST),
              "image_root": str(meta)}
    frame = build_cohort(schema.resolve("prepare", values)).frame
    uids: set[str] = set()
    for value in frame["series_uids"]:
        uids.update(value if isinstance(value, (tuple, list)) else str(value).split("|"))
    return uids


def duke_dce_series(meta: Path) -> set[str]:
    """Every DCE phase series (pre + all post passes, phase index parsed from the description as the ``general``
    profile does) of every Duke study: the full cohort (design stage W0.2), no label filter."""
    from mribreast.data.duke import assign_phase_indices, read_metadata_digest

    digest = assign_phase_indices(read_metadata_digest(meta / DUKE_DIGEST))
    return set(digest.loc[digest["phase_index"].notna(), "series_uid"].dropna().astype(str))


def _derive_duke(meta: Path, sel: Mapping[str, str], subset: str, limit: int,
                 profile_series: Callable[..., set[str]] | None = None,
                 all_series: Callable[[Path], set[str]] | None = None):
    from mribreast.prepare import nbia

    cohort = sel.get("cohort", "outcome")
    if cohort not in ("outcome", "all"):
        raise ExternalError("Duke selection supports cohort=outcome (the Oncotype cohort) or all (full cohort, W0.2)")
    profile_series = profile_series or duke_profile_series
    used: set[str] = set()
    per_profile = {}
    for spec in _split(sel["profiles"]):
        profile, order, count = spec.split(":")
        uids = profile_series(meta, profile, order, int(count))
        per_profile[spec] = len(uids)
        used |= uids
    if cohort == "all":   # every DCE phase of every patient, plus what the Oncotype profiles use
        dce = (all_series or duke_dce_series)(meta)
        per_profile["all_dce_phases"] = len(dce)
        used |= dce
    digest = nbia.read_nbia_metadata(meta / DUKE_DIGEST)
    rows = digest[digest["series_uid"].isin(used)]
    rows = _first_patients(rows, limit)
    frame = _download_frame(series_uid=rows["series_uid"], patient_id=rows["patient_id"], study_id=rows["study_id"],
                            source="nbia", image_count=rows.get("Image Count", ""), bytes=rows.get("File Size", ""),
                            role=rows.get("Series Description", "dce"))
    return frame, {}, {"series_per_profile": per_profile}


DERIVERS = {"ispy2": _derive_ispy2, "tcga_breast": _derive_tcga, "mama_mia": _derive_mama, "duke": _derive_duke}


def derive_download_list(dataset: str, external_root: str | os.PathLike, *, selection: str | os.PathLike | None = None,
                         subset: str | None = None, limit: int = 0, **kwargs: Any
                         ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    """Download list (``DOWNLOAD_COLUMNS``) derived from the committed selection and the fetched meta files."""
    sel = read_selection(dataset, selection)
    meta = dataset_root(external_root, dataset) / "meta"
    subset = subset or sel.get("subset", "full")
    listing, extras, info = DERIVERS[dataset](meta, sel, subset, limit, **kwargs)
    gb = float(pd.to_numeric(listing["bytes"], errors="coerce").fillna(0).sum()) / 1e9
    summary = {"dataset": dataset, "subset": subset, "limit": limit, "selection": sel,
               "patients": int(listing["patient_id"].nunique()), "series": int(len(listing)), "gb": round(gb, 2),
               "by_role": {str(k): int(v) for k, v in listing["role"].value_counts().items()}, **info}
    return listing, extras, summary


def select(dataset: str, external_root: str | os.PathLike, **kwargs: Any) -> dict[str, Any]:
    listing, extras, summary = derive_download_list(dataset, external_root, **kwargs)
    root = dataset_root(external_root, dataset)
    for name, frame in extras.items():
        write_csv_atomic(frame, root / name)
    write_csv_atomic(listing, root / "download_list.csv")
    write_json_atomic(summary, root / "selection_summary.json")
    return summary


# =========================================================================== check
def _downloaded_keys(dataset: str, download_root: Path) -> set[str]:
    """Series present in the download folder (NBIA: one folder per series UID; Synapse: file paths)."""
    if not download_root.is_dir():
        return set()
    if dataset == "mama_mia":
        return {p.relative_to(download_root).as_posix() for p in download_root.rglob("*.nii*") if p.is_file()}
    return {p.name for p in download_root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))}


def _volume_owner(stem: str, keys: set[str]) -> bool:
    if stem in keys:
        return True
    base = re.split(r"(_ph\d+$|\.p\d+|\.s\d+)", stem, maxsplit=1)[0]   # I-SPY2 / TCGA phase keys
    return base in keys


def check(dataset: str, external_root: str | os.PathLike, *, selection: str | os.PathLike | None = None,
          subset: str | None = None, limit: int = 0, download_root: str | os.PathLike | None = None,
          image_root: str | os.PathLike | None = None, audit_only: bool = False, strict: bool = False,
          **kwargs: Any) -> tuple[int, pd.DataFrame, dict[str, Any]]:
    """Compare the on-disk download list and downloads with the selection. Returns (exit code, report, summary)."""
    root = dataset_root(external_root, dataset)
    derived, _, summary = derive_download_list(dataset, external_root, selection=selection, subset=subset,
                                               limit=limit, **kwargs)
    rows: list[dict[str, str]] = []
    if dataset == "mama_mia":
        keys = set(derived["path"])
        cases = {PurePosixPath(p).parts[1] for p in keys if len(PurePosixPath(p).parts) > 2}
    else:
        keys = set(derived["series_uid"])
        cases = set()
    failed = False
    list_path = root / "download_list.csv"
    if not audit_only:
        if not list_path.is_file():
            rows.append({"kind": "download_list", "key": str(list_path), "status": "missing"})
            failed = True
        else:
            on_disk = _read_str_csv(list_path)
            listed = set(on_disk["path"] if dataset == "mama_mia" else on_disk["series_uid"])
            for key in sorted(listed - keys):
                rows.append({"kind": "download_list", "key": key, "status": "outside_selection"})
                failed = True
            for key in sorted(keys - listed):
                rows.append({"kind": "download_list", "key": key, "status": "selected_not_listed"})
    downloaded = _downloaded_keys(dataset, Path(download_root) if download_root else root / "download")
    for key in sorted(downloaded - keys):
        rows.append({"kind": "downloaded", "key": key, "status": "unused"})
    images = Path(image_root) if image_root else root / "nifti"
    if images.is_dir():
        for path in sorted(images.glob("*.nii.gz")):
            stem = path.name[: -len(".nii.gz")]
            if dataset == "mama_mia":
                match = re.fullmatch(r"mamamia-(.+)-\d{4}", stem)
                used = bool(match) and match.group(1) in cases
            else:
                used = _volume_owner(stem, keys)
            if not used:
                rows.append({"kind": "nifti", "key": path.name, "status": "unused"})
    report = pd.DataFrame(rows, columns=["kind", "key", "status"])
    unused = int((report["status"] == "unused").sum())
    outside = int((report["status"] == "outside_selection").sum())
    summary.update(n_selected=len(keys), n_downloaded=len(downloaded), n_unused=unused, n_outside_selection=outside,
                   n_selected_not_listed=int((report["status"] == "selected_not_listed").sum()),
                   unused_gb_note="sizes of unused folders are not computed")
    failed = failed or (strict and unused > 0)
    if root.is_dir() or not audit_only:
        write_csv_atomic(report, root / "check_report.csv")
    return (1 if failed else 0), report, summary


# =========================================================================== download
QUOTA_USE = 0.95            # share of a quota a download may fill
FILES_PER_SERIES = 6        # besides the images: folder, marker, LICENSE, NIfTI, sidecar, temporary file
NIFTI_SHARE = 0.5           # converted copy next to the DICOM (measured on 1,458 Duke series: 0.44)


def storage_state(path: str | os.PathLike, hpc_fs: Callable[[], str] | None = None) -> dict[str, Any]:
    """Used/limit bytes and files of the file system of ``path``: Cyfronet's ``hpc-fs`` quota, else the free disk space
    (no file limit known then)."""
    import subprocess

    def run() -> str:
        return subprocess.run(["hpc-fs"], capture_output=True, text=True, timeout=120, check=True).stdout

    real = Path(path).resolve()
    best: dict[str, Any] | None = None
    try:
        text = (hpc_fs or run)()
    except (OSError, subprocess.SubprocessError):
        text = ""
    units = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40, "PiB": 2**50}
    pattern = re.compile(r"^\$(\w+)(?:\((\S+)\))?\s+([\d.]+)\s*([KMGTP]?i?B)\s+([\d.]+)\s*([KMGTP]?i?B)\s+[\d.]+%"
                         r"\s*\|\s*(\d+)\s+(\d+)\s")
    for line in text.splitlines():
        match = pattern.match(line)
        base = os.environ.get(match.group(1)) if match else None
        if not base or match.group(4) not in units or match.group(6) not in units:
            continue
        root = (Path(base) / (match.group(2) or "")).resolve()
        if (real == root or root in real.parents) and (best is None or len(str(root)) > len(best["root"])):
            best = {"root": str(root), "source": "hpc-fs", "bytes": float(match.group(3)) * units[match.group(4)],
                    "bytes_limit": float(match.group(5)) * units[match.group(6)], "files": int(match.group(7)),
                    "files_limit": int(match.group(8))}
    if best is None:
        while not real.exists():
            real = real.parent
        usage = shutil.disk_usage(real)
        best = {"root": str(real), "source": "disk", "bytes": float(usage.total - usage.free),
                "bytes_limit": float(usage.total), "files": 0, "files_limit": 0}
    return best


def require_space(path: str | os.PathLike, need_bytes: float, need_files: int, *,
                  log: Callable[[str], None] = print, state: dict[str, Any] | None = None) -> None:
    """Stop before a download that would fill more than ``QUOTA_USE`` of the space or of the file limit."""
    state = state or storage_state(path)
    problems = []
    for key, need, unit, scale in (("bytes", need_bytes, "GB", 1e9), ("files", need_files, "files", 1)):
        limit = state[f"{key}_limit"]
        if not limit:
            log(f"storage {state['root']}: no {key} limit known, not checked")
            continue
        log(f"storage {state['root']} ({state['source']}): {state[key] / scale:,.0f} + up to {need / scale:,.0f} of "
            f"{limit / scale:,.0f} {unit}")
        if need > 0 and state[key] + need > QUOTA_USE * limit:
            problems.append(f"needs up to {need / scale:,.0f} {unit}, {state[key] / scale:,.0f} of "
                            f"{limit / scale:,.0f} are used")
    if problems:
        raise ExternalError(f"not enough storage at {state['root']} (limit: {QUOTA_USE:.0%} full): "
                            + "; ".join(problems) + ". Nothing was downloaded")


def download(dataset: str, external_root: str | os.PathLike, *, shard: int = 0, num_shards: int = 1,
             max_gb: float = 0.0, dry_run: bool = False, selection: str | os.PathLike | None = None,
             subset: str | None = None, limit: int = 0, nbia_client: Any = None,
             synapse_factory: Callable[[], Any] | None = None, log: Callable[[str], None] = print,
             storage: dict[str, Any] | None = None, attempts: int = 3, retry_wait: float = 20.0,
             **kwargs: Any) -> tuple[int, pd.DataFrame]:
    """Download this shard of ``download_list.csv`` (after re-checking it against the selection and the free space).

    Duke series whose NIfTI was verified against the DICOM are skipped: their DICOM may be deleted already
    (``dicom-to-nifti --purge_verified``)."""
    import time

    from mribreast.prepare import dicom_to_nifti, mama_mia, nbia

    if num_shards < 1 or not 0 <= shard < num_shards:
        raise ExternalError(f"shard {shard} outside 0..{num_shards - 1}")
    root = dataset_root(external_root, dataset)
    code, report, _ = check(dataset, external_root, selection=selection, subset=subset, limit=limit, **kwargs)
    outside = report[report["status"].isin(["outside_selection", "missing"])]
    if code or len(outside):
        raise ExternalError(f"{root / 'download_list.csv'} is missing or holds {len(outside)} entries outside the "
                            "selection: run external-select again (never edit the list by hand)")
    listing = _read_str_csv(root / "download_list.csv")
    mine = listing.iloc[[i for i in range(len(listing)) if i % num_shards == shard]]
    converted = mine.iloc[0:0]
    if dataset == "duke":
        done = mine["series_uid"].map(lambda uid: dicom_to_nifti.is_verified(root / "nifti", uid)).astype(bool)
        converted, mine = mine[done], mine[~done]
    gb = float(pd.to_numeric(mine["bytes"], errors="coerce").fillna(0).sum()) / 1e9
    log(f"external-download {dataset}: shard {shard}/{num_shards}: {len(mine)} items, {gb:.2f} GB"
        + (f" ({len(converted)} already converted)" if len(converted) else ""))
    if max_gb and gb > max_gb:
        raise ExternalError(f"{gb:.2f} GB exceeds --max_gb {max_gb}")
    dest = root / "download"
    if dry_run:
        return 0, mine
    # a boolean array, not a list: an empty list (batch fully converted) would select no columns instead of no rows
    missing = mine if dataset == "mama_mia" else \
        mine[np.array([not nbia.is_complete(dest / u) for u in mine["series_uid"]], dtype=bool)]
    need_bytes = float(pd.to_numeric(missing["bytes"], errors="coerce").fillna(0).sum()) * (1 + NIFTI_SHARE)
    images = pd.to_numeric(missing["image_count"], errors="coerce").fillna(1).sum()
    require_space(dest, need_bytes, int(images) + FILES_PER_SERIES * len(missing), log=log, state=storage)
    if dataset == "mama_mia":
        if not os.environ.get(SYNAPSE_ENV):
            raise ExternalError(f"export the Synapse token in ${SYNAPSE_ENV} (environment only)")
        plan = pd.DataFrame({"syn_id": mine["series_uid"], "path": mine["path"], "part": "images",
                             "case_id": mine["path"].map(lambda p: PurePosixPath(p).parts[1] if p else "")})
        client = synapse_factory() if synapse_factory else _default_synapse(dest)
        status = mama_mia.fetch_synapse(client, dest, plan, log=log)
        frame = status.rename(columns={"syn_id": "series_uid"})
    else:
        client = nbia_client or nbia.RestNbiaClient()
        rows = [{"series_uid": r.series_uid, "study_uid": r.study_id, "patient_id": r.patient_id,
                 "status": "skipped_converted", "error": ""} for r in converted.itertuples(index=False)]
        for item in mine.itertuples(index=False):
            series = {"SeriesInstanceUID": item.series_uid, "StudyInstanceUID": item.study_id,
                      "PatientID": item.patient_id, "ImageCount": item.image_count}
            for attempt in range(1, attempts + 1):
                try:
                    rows.append(nbia.download_series(client, series, dest))
                    break
                except Exception as error:  # noqa: BLE001 - recorded
                    if attempt < attempts:
                        log(f"retry {attempt}: {item.series_uid}: {type(error).__name__}: {error}")
                        time.sleep(retry_wait * attempt)
                        continue
                    rows.append({"series_uid": item.series_uid, "study_uid": item.study_id,
                                 "patient_id": item.patient_id, "status": "failed",
                                 "error": f"{type(error).__name__}: {error}"})
            log(f"{rows[-1]['status']}: {item.series_uid}")
        frame = pd.DataFrame(rows)
    if "status" not in frame.columns:
        frame["status"] = ""
    write_csv_atomic(frame, root / "download_manifests" / f"download_shard{shard:04d}.csv")
    return int(frame["status"].astype(str).str.startswith("failed").any()), frame


# =========================================================================== cohort tables
def subtype_from(hr: Any, her2: Any) -> str:
    """Receptor-defined subtype (contract codes); empty when HR or HER2 is unknown."""
    try:
        hr, her2 = int(float(hr)), int(float(her2))
    except (TypeError, ValueError):
        return ""
    return {(1, 0): "luminal_a", (1, 1): "luminal_b", (0, 1): "her2_enriched", (0, 0): "triple_negative"}.get((hr, her2), "")


def _binary(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if np.isnan(number) or number not in (0.0, 1.0) else str(int(number))


def _number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if np.isnan(number) else f"{number:g}"


def _grade(value: Any) -> str:
    text = str(value if value is not None else "").strip().lower()
    mapping = {"1": "1", "2": "2", "3": "3", "i": "1", "ii": "2", "iii": "3", "low": "1", "intermediate": "2",
               "high": "3", "1.0": "1", "2.0": "2", "3.0": "3"}
    return mapping.get(text, "")


def _finish(rows: list[dict], audit: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = pd.DataFrame(rows)
    for column in COHORT_COLUMNS:
        if column not in cohort.columns:
            cohort[column] = ""
    cohort = cohort[list(COHORT_COLUMNS)].fillna("").astype(str)
    cohort = cohort.sort_values(["patient_id", "study_id"], kind="stable").reset_index(drop=True)
    audit_frame = pd.DataFrame(audit, columns=list(AUDIT_COLUMNS)).fillna("").astype(str)
    validate_cohort(cohort)
    return cohort, audit_frame


def validate_cohort(cohort: pd.DataFrame) -> None:
    """Contract section 3: required columns filled, phase order/count consistent, codes from the allowed sets."""
    missing = [c for c in COHORT_REQUIRED if c not in cohort.columns]
    if missing:
        raise ExternalError(f"cohort lacks required columns {missing}")
    for column in COHORT_REQUIRED:
        if (cohort[column].astype(str).str.strip() == "").any():
            raise ExternalError(f"cohort: empty {column}")
    if cohort["study_id"].duplicated().any():
        raise ExternalError("cohort: duplicate study_id")
    counts = cohort["series_uids"].astype(str).str.split("|").map(len)
    if (counts != pd.to_numeric(cohort["phase_count"])).any() or (counts < 2).any():
        raise ExternalError("cohort: phase_count must equal the number of series_uids and be >= 2")
    for column in BINARY_COLUMNS:
        if column in cohort and not cohort[column].isin(["", "0", "1"]).all():
            raise ExternalError(f"cohort: {column} must be 0/1/empty")
    if "subtype" in cohort and not cohort["subtype"].isin(["", *SUBTYPES]).all():
        raise ExternalError(f"cohort: subtype must be one of {SUBTYPES} or empty")
    if "grade" in cohort and not cohort["grade"].isin(["", "1", "2", "3"]).all():
        raise ExternalError("cohort: grade must be 1-3 or empty")


ISPY2_NOTES = ("hr_pos<-HR; her2<-HER2; pcr<-pCR (ypT0/is ypN0); age<-Age_at_Screening; er/pr not published; "
               "grade<-SBRgrade (ACRIN-6698 ancillary only); subtype<-HR x HER2; series_uids<-<DCE uid>_ph<k> "
               "(phase split, ph0 = pre-contrast)")


def ispy2_patient_id(number: Any) -> str:
    """Canonical I-SPY2 patient id ``ISPY2_<6-digit research id>`` (= the MAMA-MIA case id: one id per patient)."""
    return f"ISPY2_{str(number).strip()}"


def build_ispy2_cohort(selected: pd.DataFrame, labels: pd.DataFrame, dce: pd.DataFrame | None,
                       masks: pd.DataFrame | None, *, masks_prefix: str = "tables") -> tuple[pd.DataFrame, ...]:
    """I-SPY2 cohort from ``selected_series.csv``, ``tables/ispy2_labels.csv``, the merged DCE conversion report and
    ``tables/mask_manifest.csv`` (paths re-based from ``tables/`` onto the dataset root)."""
    labels = labels.astype(str).set_index("patient_id")
    dce_by_study = {} if dce is None or dce.empty else {r["study_uid"]: r for r in dce.astype(str).to_dict("records")}
    mask_studies = set() if masks is None or masks.empty else set(masks["study_id"].astype(str))
    rows, audit = [], []
    studies = selected[selected["series_type"] == "dce"].astype(str).drop_duplicates("study_uid")
    for item in studies.to_dict("records"):
        pid, study = ispy2_patient_id(item["patient_id"]), item["study_uid"]
        base = {"patient_id": pid, "study_id": study, "collection": item["collection"]}
        report = dce_by_study.get(study)
        if report is None or report.get("status") not in OK_STATUSES:
            audit.append({**base, "status": "excluded", "reason": report.get("status", "not_converted")
                          if report else "not_converted", "notes": report.get("error", "") if report else ""})
            continue
        if item["patient_id"] not in labels.index:
            audit.append({**base, "status": "excluded", "reason": "no_labels", "notes": ""})
            continue
        lab = labels.loc[item["patient_id"]]
        series = _split(report["phase_series"])
        if len(series) < 2:
            audit.append({**base, "status": "excluded", "reason": "insufficient_phases", "notes": ""})
            continue
        rows.append({**base, "series_uids": "|".join(series), "phase_count": len(series), "timepoint": item["timepoint"],
                     "manufacturer": report.get("manufacturer", ""), "field_strength": _number(report.get("field_strength")),
                     "age": _number(lab.get("age")), "her2": _binary(lab.get("her2")), "hr_pos": _binary(lab.get("hr")),
                     "subtype": subtype_from(lab.get("hr"), lab.get("her2")), "grade": _grade(lab.get("sbr_grade")),
                     "pcr": _binary(lab.get("pcr")), "mask_available": "1" if study in mask_studies else "0"})
        audit.append({**base, "status": "included", "reason": "", "notes": ISPY2_NOTES})
    cohort, audit_frame = _finish(rows, audit)
    manifest = None
    if masks is not None and not masks.empty:
        manifest = masks.copy()
        manifest["patient_id"] = manifest["patient_id"].map(ispy2_patient_id)
        manifest["path"] = manifest["path"].map(lambda p: p if os.path.isabs(p) else
                                                PurePosixPath(os.path.normpath(f"{masks_prefix}/{p}").replace("\\", "/")).as_posix())
        manifest = manifest[manifest["study_id"].astype(str).isin(set(cohort["study_id"]))]
    return cohort, audit_frame, manifest


TCGA_NOTES = ("er<-GDC er_status_by_ihc (TCIA wiki fallback); pr<-pr_status_by_ihc; her2<-FISH else IHC 3+/0-1+; "
              "age<-age_at_diagnosis; rs_research<-GHI_RS Score (research RNA score, NOT Oncotype); subtype<-ER/PR x "
              "HER2; no pCR/grade in TCGA; series_uids<-phase keys of tcga-breast-convert (pre first)")


def build_tcga_cohort(manifest: pd.DataFrame, study_table: pd.DataFrame | None,
                      labels: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    labels = labels.astype(str).set_index("patient_id")
    studies = {} if study_table is None or study_table.empty else {
        r["study_id"]: r for r in study_table.astype(str).to_dict("records")}
    rows, audit = [], []
    for item in manifest.astype(str).drop_duplicates("study_id").to_dict("records"):
        base = {"patient_id": item["patient_id"], "study_id": item["study_id"], "collection": "TCGA-BRCA"}
        st = studies.get(item["study_id"])
        if st is None:
            audit.append({**base, "status": "excluded", "reason": "not_converted", "notes": ""})
            continue
        if st.get("study_status", "ok") != "ok":
            audit.append({**base, "status": "excluded", "reason": st["study_status"], "notes": ""})
            continue
        lab = labels.loc[item["patient_id"]] if item["patient_id"] in labels.index else {}
        series = _split(st["series_uids"])
        er, pr, her2 = (_binary(lab.get(c)) for c in ("er_pos", "pr_pos", "her2_pos"))
        hr = _binary(lab.get("hr_pos"))
        rows.append({**base, "series_uids": "|".join(series), "phase_count": len(series), "timepoint": "pre_treatment",
                     "manufacturer": st.get("manufacturer", ""), "age": _number(lab.get("age_at_diagnosis")),
                     "er": er, "pr": pr, "her2": her2, "hr_pos": hr, "subtype": subtype_from(hr, her2),
                     "rs_research": _number(lab.get("research_rs")), "mask_available": "0"})
        audit.append({**base, "status": "included", "reason": "", "notes": TCGA_NOTES})
    cohort, audit_frame = _finish(rows, audit)
    return cohort, audit_frame, None


MAMA_NOTES = ("age/er/pr/her2/pcr<-dataset_info (MOESM2); hr_pos<-hr; subtype<-hr x her2 (never tumor_subtype: not "
              "harmonised across collections); grade<-nottingham_grade low/intermediate/high; pcr: strict ypT0 for "
              "DUKE, ypT0/is for ISPY; series_uids<-mamamia-<case>-<phase> (0000 = pre-contrast)")


def build_mama_cohort(info: pd.DataFrame, study_table: pd.DataFrame | None, convert_audit: pd.DataFrame | None,
                      masks: pd.DataFrame | None, collections: Iterable[str]) -> tuple[pd.DataFrame, ...]:
    from mribreast.prepare import mama_mia

    wanted = {c.upper() for c in collections}
    studies = {} if study_table is None or study_table.empty else {
        r["case_id"]: r for r in study_table.astype(str).to_dict("records")}
    status = {} if convert_audit is None or convert_audit.empty else dict(
        zip(convert_audit["case_id"].astype(str), convert_audit["status"].astype(str)))
    mask_studies = set() if masks is None or masks.empty else set(masks["study_id"].astype(str))
    rows, audit = [], []
    for item in info[info["dataset"].isin(wanted)].sort_values("patient_id").to_dict("records"):
        case = str(item["patient_id"])
        pid = mama_mia.patient_id_for_case(case)
        st = studies.get(case)
        base = {"patient_id": pid, "study_id": st["study_id"] if st else f"mamamia-{case}",
                "collection": mama_mia.collection_of(case)}
        if st is None:
            audit.append({**base, "status": "excluded", "reason": status.get(case, "not_converted"), "notes": ""})
            continue
        series = _split(st["series_uids"])
        if len(series) < 2:
            audit.append({**base, "status": "excluded", "reason": "insufficient_phases", "notes": ""})
            continue
        hr, her2 = _binary(item.get("hr")), _binary(item.get("her2"))
        rows.append({**base, "series_uids": "|".join(series), "phase_count": len(series), "timepoint": "T0",
                     "manufacturer": str(item.get("manufacturer", "") or ""),
                     "field_strength": _number(item.get("field_strength")), "age": _number(item.get("age")),
                     "er": _binary(item.get("er")), "pr": _binary(item.get("pr")), "her2": her2, "hr_pos": hr,
                     "subtype": subtype_from(hr, her2), "grade": _grade(item.get("nottingham_grade")),
                     "pcr": _binary(item.get("pcr")),
                     "oncotype_score": _number(item.get("oncotype_score")) if base["collection"] == "DUKE" else "",
                     "mask_available": "1" if base["study_id"] in mask_studies else "0"})
        notes = MAMA_NOTES if status.get(case, "ok") == "ok" else f"{MAMA_NOTES}; convert status {status[case]}"
        audit.append({**base, "status": "included", "reason": "", "notes": notes})
    cohort, audit_frame = _finish(rows, audit)
    manifest = None
    if masks is not None and not masks.empty:
        manifest = masks[masks["study_id"].astype(str).isin(set(cohort["study_id"]))].copy()
    return cohort, audit_frame, manifest


def _optional_csv(path: Path) -> pd.DataFrame | None:
    return _read_str_csv(path) if path.is_file() and path.stat().st_size else None


def cohort(dataset: str, external_root: str | os.PathLike, *, selection: str | os.PathLike | None = None
           ) -> dict[str, Any]:
    """Write ``cohort.csv``, ``cohort_audit.csv`` and (when masks exist) ``masks_manifest.csv``."""
    if dataset not in COHORT_DATASETS:
        raise ExternalError(f"external-cohort supports {COHORT_DATASETS}; Duke uses its own loader (data/duke.py)")
    root = dataset_root(external_root, dataset)
    if dataset == "ispy2":
        from mribreast.prepare import ispy2

        for needed in (root / "selected_series.csv", root / "tables" / "ispy2_labels.csv"):
            if not needed.is_file():
                raise ExternalError(f"missing {needed}: run external-select and ispy2-tables first")
        dce = _optional_csv(root / "tables" / "dce_conversion_report.csv")
        if dce is None and (root / "reports").is_dir():
            dce = ispy2._merge_shards(root / "reports", "dce")
        built = build_ispy2_cohort(_read_str_csv(root / "selected_series.csv"),
                                   _read_str_csv(root / "tables" / "ispy2_labels.csv"), dce,
                                   _optional_csv(root / "tables" / "mask_manifest.csv"))
    elif dataset == "tcga_breast":
        for needed in (root / "tcga_dce_manifest.csv", root / "tables" / "tcga_labels.csv"):
            if not needed.is_file():
                raise ExternalError(f"missing {needed}: run external-select and tcga-breast-tables first")
        built = build_tcga_cohort(_read_str_csv(root / "tcga_dce_manifest.csv"),
                                  _optional_csv(root / "tables" / "tcga_study_table.csv"),
                                  _read_str_csv(root / "tables" / "tcga_labels.csv"))
    else:
        from mribreast.prepare import mama_mia

        sel = read_selection(dataset, selection)
        built = build_mama_cohort(mama_mia.read_dataset_info(root / "meta" / MAMA_TABLE),
                                  _optional_csv(root / "study_table.csv"), _optional_csv(root / "convert_audit.csv"),
                                  _optional_csv(root / "mask_manifest.csv"), _split(sel["image_collections"]))
    frame, audit, masks = built
    write_csv_atomic(frame, root / "cohort.csv")
    write_csv_atomic(audit, root / "cohort_audit.csv")
    if masks is not None and len(masks):
        from mribreast.imaging.masks.local import mask_manifest_frame

        write_csv_atomic(mask_manifest_frame(masks.to_dict("records")), root / "masks_manifest.csv")
    return {"dataset": dataset, "studies": int(len(frame)), "patients": int(frame["patient_id"].nunique()),
            "excluded": {str(k): int(v) for k, v in audit.loc[audit["status"] == "excluded", "reason"]
                         .value_counts().items()},
            "masks": 0 if masks is None else int(len(masks))}


# =========================================================================== CLI
def _common(p: argparse.ArgumentParser, datasets: Sequence[str] = DATASETS) -> None:
    p.add_argument("--dataset", required=True, choices=datasets)
    p.add_argument("--external_root", required=True, help="<external_root>/<dataset>/ (contract section 2)")


def _selection_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--selection", default=None, help="default configs/datasets/<dataset>.selection.csv")
    p.add_argument("--subset", default=None, help="I-SPY2: pilot | full (default: the selection's subset)")
    p.add_argument("--limit", type=int, default=0, help="first N patients only (smoke runs)")


def _cmd_fetch(args: argparse.Namespace) -> int:
    frame = fetch(args.dataset, args.external_root, files_csv=args.files_csv, only=args.only, dry_run=args.dry_run)
    print(frame["status"].value_counts().to_string())
    failed = frame[frame["status"] == "failed"]
    if len(failed):
        print(f"external-fetch {args.dataset}: {len(failed)} failed:")
        for row in failed.itertuples(index=False):
            print(f"  {row.file}: {row.detail}")
        return 1
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    summary = select(args.dataset, args.external_root, selection=args.selection, subset=args.subset, limit=args.limit)
    print(json.dumps({k: v for k, v in summary.items() if k != "selection"}, indent=2, sort_keys=True, default=str))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    code, report, summary = check(args.dataset, args.external_root, selection=args.selection, subset=args.subset,
                                  limit=args.limit, download_root=args.download_root, image_root=args.image_root,
                                  audit_only=args.audit_only, strict=args.strict)
    for status, group in report.groupby("status"):
        print(f"{status}: {len(group)}")
        for key in group["key"].head(args.show):
            print(f"  {key}")
    print(json.dumps({k: v for k, v in summary.items() if k != "selection"}, indent=2, sort_keys=True, default=str))
    print(f"external-check {args.dataset}: {'FAILED' if code else 'ok'}")
    return code


def _cmd_download(args: argparse.Namespace) -> int:
    code, _ = download(args.dataset, args.external_root, shard=args.shard, num_shards=args.num_shards,
                       max_gb=args.max_gb, dry_run=args.dry_run, selection=args.selection, subset=args.subset,
                       limit=args.limit)
    return code


REORIENT_COLUMNS = ("path", "from", "to", "shape_before", "shape_after", "action")


def reorient_file(path: str | os.PathLike, target: str = "LPS") -> dict[str, str]:
    """Rewrite ``path`` with axes permuted/flipped to ``target`` codes (atomic; a no-op when already there)."""
    import nibabel as nib
    from nibabel.orientations import apply_orientation, axcodes2ornt, inv_ornt_aff, io_orientation, ornt_transform

    path = Path(path)
    image = nib.load(str(path))
    before = "".join(nib.aff2axcodes(image.affine))
    row = {"path": str(path), "from": before, "to": target, "shape_before": " ".join(map(str, image.shape)),
           "shape_after": " ".join(map(str, image.shape)), "action": "unchanged"}
    if before == target:
        return row
    transform = ornt_transform(io_orientation(image.affine), axcodes2ornt(tuple(target)))
    data = np.asanyarray(image.dataobj)
    out = apply_orientation(data, transform)
    affine = image.affine @ inv_ornt_aff(transform, data.shape)
    header = image.header.copy()
    header.set_data_shape(out.shape)
    result = nib.Nifti1Image(np.ascontiguousarray(out), affine, header)
    result.set_qform(affine, code=int(image.header["qform_code"]) or 1)
    result.set_sform(affine, code=int(image.header["sform_code"]) or 1)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".nii.gz", dir=path.parent)
    os.close(fd)
    try:
        nib.save(result, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    row.update(shape_after=" ".join(map(str, out.shape)), action="reoriented")
    return row


def reorient_tree(dataset_root: str | os.PathLike, target: str = "LPS") -> pd.DataFrame:
    """Reorient ``nifti/`` and ``masks/`` of one dataset; appends to ``reorient_report.csv``. Idempotent."""
    axis_of = {"L": 0, "R": 0, "A": 1, "P": 1, "S": 2, "I": 2}
    if len(target) != 3 or any(c not in axis_of for c in target) or len({axis_of[c] for c in target}) != 3:
        raise ExternalError(f"--to needs three axis codes covering L/R, A/P, S/I once each, got {target!r}")
    root = Path(dataset_root)
    rows = [reorient_file(p, target) for sub in ("nifti", "masks") if (root / sub).is_dir()
            for p in sorted((root / sub).rglob("*.nii*")) if not p.name.startswith(".")]
    frame = pd.DataFrame(rows, columns=list(REORIENT_COLUMNS))
    report = root / "reorient_report.csv"
    if report.is_file():
        frame = pd.concat([pd.read_csv(report, dtype=str, keep_default_na=False), frame.astype(str)], ignore_index=True)
    write_csv_atomic(frame, report)
    return frame


def _cmd_reorient(args: argparse.Namespace) -> int:
    frame = reorient_tree(Path(args.external_root) / args.dataset, args.to)
    done = int((frame["action"] == "reoriented").sum()) if len(frame) else 0
    print(f"external-reorient {args.dataset}: {done} file(s) reoriented to {args.to}; report reorient_report.csv")
    return 0


def _cmd_cohort(args: argparse.Namespace) -> int:
    print(json.dumps(cohort(args.dataset, args.external_root, selection=args.selection), indent=2, sort_keys=True))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("external-fetch", help="fetch a dataset's committed non-image file list into <root>/<ds>/meta")
    _common(p)
    p.add_argument("--files_csv", default=None, help="default configs/datasets/<dataset>.files.csv")
    p.add_argument("--only", nargs="*", default=[], help="fetch only these list entries")
    p.add_argument("--dry_run", action="store_true")
    p.set_defaults(func=_cmd_fetch)
    p = sub.add_parser("external-select", help="selection + meta -> download_list.csv (+ dataset selection table)")
    _common(p)
    _selection_args(p)
    p.set_defaults(func=_cmd_select)
    p = sub.add_parser("external-check", help="fail when the download list leaves the selection; list unused series")
    _common(p)
    _selection_args(p)
    p.add_argument("--download_root", default=None, help="default <root>/<ds>/download (audit other folders)")
    p.add_argument("--image_root", default=None, help="default <root>/<ds>/nifti")
    p.add_argument("--audit_only", action="store_true", help="no download_list.csv needed (audit existing data)")
    p.add_argument("--strict", action="store_true", help="also fail on downloaded/converted series no selection uses")
    p.add_argument("--show", type=int, default=20, help="keys printed per status")
    p.set_defaults(func=_cmd_check)
    p = sub.add_parser("external-download", help="download this shard of the checked download list")
    _common(p)
    _selection_args(p)
    p.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0) or 0))
    p.add_argument("--num_shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1) or 1))
    p.add_argument("--max_gb", type=float, default=0.0, help="refuse when this shard is larger")
    p.add_argument("--dry_run", action="store_true")
    p.set_defaults(func=_cmd_download)
    p = sub.add_parser("external-reorient", help="permute/flip nifti/ and masks/ to the Duke axis codes (no resampling)")
    _common(p, COHORT_DATASETS)
    p.add_argument("--to", default="LPS", help="target axis codes (default LPS = our converter's axial output)")
    p.set_defaults(func=_cmd_reorient)
    p = sub.add_parser("external-cohort", help="cohort.csv + cohort_audit.csv (+ masks_manifest.csv), contract section 3")
    _common(p, COHORT_DATASETS)
    p.add_argument("--selection", default=None)
    p.set_defaults(func=_cmd_cohort)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mribreast.prepare.external", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except ExternalError as error:
        print(f"error: {error}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
