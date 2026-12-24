"""MAMA-MIA resource import and mapping onto Duke series/patients (isolated ``prepare`` job).

Inventory of the legacy working scripts (``C:\\code\\mri_brest\\mama_mia``, SHA 127a2604):

``downloadMamamia.py``
    Module-level script: ``load_dotenv()``, reads the token from env ``SYNAPSE``,
    ``synapseclient.Synapse().login(authToken=...)`` and ``syn.get("syn64871114")``
    - all at import time; the result is not saved anywhere explicit (default
    Synapse cache).  Needs ``synapseclient`` and ``python-dotenv`` (neither is in
    the legacy requirements/experiment.conf).
``readFromXlmx.py``
    Reads ``features/41597_2025_4707_MOESM2_ESM.xlsx`` (Scientific Data
    supplement of the MAMA-MIA paper, see legacy ``urls.txt``), sheet
    ``dataset_info``, column ``tcia_series_uid``; intersects it with the Duke
    series of patients that have a numeric Oncotype score
    (``get_oncotype_score_for_series(False)``, 3-class labels) and prints the
    count at import time.  ``mama_mia/features`` is git-ignored, so the table is
    not in the repository.

This module keeps both functions as an explicit, side-effect-free job:

* :func:`download_resource` - Synapse download through an **injected** client
  (:class:`SynapseClient`); :func:`make_synapse_client` creates the real one
  lazily from a token held in an environment variable (never logged, never
  written to artifacts);
* :func:`read_mama_mia_table` + :func:`map_to_duke` - the UID intersection,
  extended to a per-series mapping table with patient/study ids, outcome
  cohort membership and coverage counts.

Nothing here is used by train/validate; MAMA-MIA masks enter the classifier
only through the mask manifest (``mask_provider=local_files``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

import pandas as pd

LEGACY_ENTITY_ID = "syn64871114"
LEGACY_TABLE_NAME = "41597_2025_4707_MOESM2_ESM.xlsx"
LEGACY_SHEET = "dataset_info"
LEGACY_UID_COLUMN = "tcia_series_uid"
TOKEN_ENV = "SYNAPSE"
MAPPING_COLUMNS = ("patient_id", "study_id", "series_uid", "in_mama_mia", "in_outcome_cohort")

LEGACY_SCRIPTS = (
    {"file": "mama_mia/downloadMamamia.py", "function": "<module>", "status": "replaced",
     "new": "mribreast.prepare.mama_mia.download_resource / python -m mribreast.prepare mama-mia-download"},
    {"file": "mama_mia/readFromXlmx.py", "function": "read_series_uids", "status": "replaced",
     "new": "mribreast.prepare.mama_mia.read_mama_mia_table"},
    {"file": "mama_mia/readFromXlmx.py", "function": "get_mamamia_images_for_oncotype", "status": "extended",
     "new": "mribreast.prepare.mama_mia.map_to_duke (+ summary counts) / python -m mribreast.prepare mama-mia-map"},
)


class SynapseClient(Protocol):
    def get(self, entity: str, downloadLocation: str | None = None) -> Any:  # noqa: N803 - synapseclient API
        ...


def synapse_cache_dir(dest: str | os.PathLike) -> Path:
    """Cache of the Synapse client for downloads into ``dest``: ``.synapseCache`` beside it, on the same storage."""
    return Path(dest).absolute().parent / ".synapseCache"


def make_synapse_client(token_env: str = TOKEN_ENV, *, cache_dir: str | os.PathLike) -> SynapseClient:
    """Real client (lazy import, explicit call only). Token is read from ``token_env``.

    ``cache_dir`` is required: synapseclient defaults to ``~/.synapseCache`` and keeps a directory with a
    ``.cacheMap`` file for every downloaded file, which exhausts a home file quota."""
    import synapseclient

    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(f"set the Synapse personal access token in ${token_env}")
    client = synapseclient.Synapse(cache_root_dir=str(cache_dir))
    client.cache.cache_root_dir = str(cache_dir)     # [cache] location in ~/.synapseConfig overrides the argument
    client.login(authToken=token, silent=True)
    return client


def download_resource(client: SynapseClient, dest_dir: str | os.PathLike, entity_id: str = LEGACY_ENTITY_ID) -> Path:
    """Download ``entity_id`` into ``dest_dir``; returns the local file path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    entity = client.get(entity_id, downloadLocation=str(dest_dir))
    path = getattr(entity, "path", None) or (entity.get("path") if isinstance(entity, Mapping) else None)
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"Synapse entity {entity_id} did not produce a local file")
    return Path(path)


def read_mama_mia_table(path: str | os.PathLike, *, sheet: str = LEGACY_SHEET,
                        uid_column: str = LEGACY_UID_COLUMN) -> pd.DataFrame:
    """Read the MAMA-MIA dataset table (xlsx sheet or CSV); ``series_uid`` column added, UIDs stripped."""
    path = Path(path)
    frame = pd.read_csv(path, dtype=str) if path.suffix.lower() == ".csv" else pd.read_excel(path, sheet_name=sheet,
                                                                                            header=0, dtype=str)
    if uid_column not in frame.columns:
        raise ValueError(f"{path}: column {uid_column!r} not found (columns: {list(frame.columns)[:12]})")
    frame = frame.copy()
    frame["series_uid"] = frame[uid_column].astype(str).str.strip()
    frame = frame[frame["series_uid"].ne("") & frame["series_uid"].ne("nan")]
    duplicated = frame["series_uid"].duplicated()
    if duplicated.any():
        raise ValueError(f"{path}: duplicate {uid_column} values, e.g. {frame.loc[duplicated, 'series_uid'].iloc[0]}")
    return frame.reset_index(drop=True)


def map_to_duke(mama: pd.DataFrame, duke_metadata: pd.DataFrame, outcome_patients: Iterable[str] | None = None,
                *, keep_columns: Iterable[str] = ()) -> tuple[pd.DataFrame, dict[str, int]]:
    """Per-Duke-series mapping + coverage summary.

    ``duke_metadata`` needs ``patient_id, study_id, series_uid`` (see
    :func:`mribreast.prepare.nbia.read_nbia_metadata`).  ``summary['legacy_intersection']``
    equals the number printed by legacy ``get_mamamia_images_for_oncotype``
    (Duke series of outcome patients that appear in MAMA-MIA).
    """
    for column in ("patient_id", "study_id", "series_uid"):
        if column not in duke_metadata.columns:
            raise ValueError(f"duke metadata lacks {column}")
    duke = duke_metadata[["patient_id", "study_id", "series_uid"]].astype(str).drop_duplicates("series_uid")
    mama_uids = set(mama["series_uid"])
    out = duke.copy()
    out["in_mama_mia"] = out["series_uid"].isin(mama_uids)
    outcome = set(outcome_patients) if outcome_patients is not None else None
    out["in_outcome_cohort"] = out["patient_id"].isin(outcome) if outcome is not None else pd.NA
    extra = [c for c in keep_columns if c in mama.columns and c != "series_uid"]
    if extra:
        out = out.merge(mama[["series_uid", *extra]], on="series_uid", how="left", validate="one_to_one")
    summary = {
        "duke_series": int(len(out)),
        "mama_mia_series": int(len(mama_uids)),
        "mama_mia_series_in_duke": int(len(mama_uids & set(out["series_uid"]))),
        "mama_mia_series_not_in_duke": int(len(mama_uids - set(out["series_uid"]))),
        "duke_patients_with_mama_mia": int(out.loc[out["in_mama_mia"], "patient_id"].nunique()),
    }
    if outcome is not None:
        hit = out["in_mama_mia"] & out["in_outcome_cohort"].astype(bool)
        summary["legacy_intersection"] = int(out.loc[hit, "series_uid"].nunique())
        summary["outcome_patients_with_mama_mia"] = int(out.loc[hit, "patient_id"].nunique())
    return out.reset_index(drop=True), summary



# =====================================================================================================
# Current dataset layout (Synapse project syn60868042, checked 2026-12-22 through the anonymous REST API)
# =====================================================================================================
#
# Anonymous users have READ (metadata) only; DOWNLOAD is granted to every registered Synapse user
# (principal 273948) and the project has no access requirement (no click-through DUA).  So every
# Synapse file needs a free Synapse account + personal access token, held in ``$SYNAPSE`` (TOKEN_ENV).
# Credential-free mirrors: the Sci Data supplements (clinical table = ``dataset_info`` sheet, quality
# scores) and the Hugging Face redistributions (MAMA-MIA-Lite: RAS+ first post-contrast image + expert
# mask; MedVision: per-case geometry and per-slice mask boxes).  See docs/datasets/mama-mia.md.

import contextlib  # noqa: E402 - extension section keeps the legacy part of the module untouched
import gzip  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import date  # noqa: E402
from typing import Callable, Sequence  # noqa: E402

import numpy as np  # noqa: E402

USER_AGENT = "mribreast-prepare/2.0 (dataset import)"
PROJECT_ID = "syn60868042"
COLLECTIONS = ("DUKE", "ISPY1", "ISPY2", "NACT")
# Collections whose MAMA-MIA *images* the pooled cohort uses (docs/research/pooled-design.md section 2.1). DUKE images
# (44.1 GB) duplicate our own Duke NIfTI, which is the only Duke image source (one canonical image source per
# patient); DUKE masks and table rows are still fetched (box-convention reference, Duke acquisition times).
POOLED_IMAGE_COLLECTIONS = ("ISPY1", "ISPY2", "NACT")
SYNAPSE_LAYOUT = {
    "clinical_table": ("syn64854989", "clinical_and_imaging_info.xlsx"),
    "train_test_splits": ("syn60880777", "train_test_splits.csv"),
    "quality_scores": ("syn61338741", "preliminary_automatic_segmentations_quality_scores.csv"),
    "images": ("syn64871114", "images"),                                    # images/<CASE>/<CASE>_000k.nii.gz
    "segmentations_expert": ("syn64871175", "segmentations/expert"),        # <CASE>.nii.gz
    "segmentations_automatic": ("syn64874864", "segmentations/automatic"),  # <CASE>.nii.gz
    "patient_info": ("syn64889927", "patient_info_files"),                  # <CASE>.json
    "nnunet_weights": ("syn61247992", "nnUNet_pretrained_weights"),
}
SINGLE_FILES = ("clinical_table", "train_test_splits", "quality_scores")
FETCH_PARTS = {
    "tables": SINGLE_FILES,
    "patient_info": ("patient_info",),
    "masks": ("segmentations_expert",),
    "masks_automatic": ("segmentations_automatic",),
    "images": ("images",),
    "weights": ("nnunet_weights",),
}
SPRINGER_ESM = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41597-025-04707-4/MediaObjects/"
                "41597_2025_4707_{name}")


@dataclass(frozen=True)
class PublicFile:
    name: str
    url: str
    licence: str
    description: str = ""


PUBLIC_FILES = (
    PublicFile("41597_2025_4707_MOESM2_ESM.xlsx", SPRINGER_ESM.format(name="MOESM2_ESM.xlsx"), "CC BY-NC 4.0",
               "clinical and imaging table (sheets dataset_info, legend) = Synapse clinical_and_imaging_info.xlsx"),
    PublicFile("41597_2025_4707_MOESM1_ESM.xlsx", SPRINGER_ESM.format(name="MOESM1_ESM.xlsx"), "CC BY-NC 4.0",
               "preliminary automatic segmentation quality scores (2 radiologists, Dice/IoU/HD95/MSD)"),
    PublicFile("github_README.md", "https://raw.githubusercontent.com/LidiaGarrucho/MAMA-MIA/main/README.md",
               "CC BY-NC 4.0", "dataset README"),
    PublicFile("github_LICENSE.txt", "https://raw.githubusercontent.com/LidiaGarrucho/MAMA-MIA/main/LICENSE",
               "CC BY-NC 4.0", "licence text"),
    PublicFile("hf_MAMA-MIA-Lite_README.md",
               "https://huggingface.co/datasets/YongchengYAO/MAMA-MIA-Lite/resolve/main/README.md", "CC BY-NC 4.0",
               "Hugging Face redistribution (RAS+, first post-contrast only)"),
)
LITE_ZIP_URLS = tuple(f"https://huggingface.co/datasets/YongchengYAO/MAMA-MIA-Lite/resolve/main/data-part00{i}.zip"
                      for i in (1, 2))
MEDVISION_ZIP_URL = "https://huggingface.co/datasets/YongchengYAO/MedVision/resolve/main/Datasets/MAMA-MIA.zip"
MEDVISION_PLAN_MEMBER = "MAMA-MIA/benchmark_plan_detection_v1.2.1.json.gz"
MANIFEST_COLUMNS = ("file", "source_url", "licence", "sha256", "bytes", "date")
VOLUME_SUFFIXES = (".nii", ".nii.gz", ".dcm", ".mha", ".nrrd")
MASK_DIR_HINTS = ("masks/", "segmentations/")


def is_image_member(name: str) -> bool:
    """True for an image volume (not a segmentation): used to refuse images where only masks are allowed."""
    lower = name.lower().replace("\\", "/")
    return lower.endswith(VOLUME_SUFFIXES) and not any(hint in lower for hint in MASK_DIR_HINTS)


def collection_of(case_id: str) -> str:
    return str(case_id).split("_", 1)[0].upper()


def duke_patient_id(case_id: str) -> str:
    """``DUKE_001`` -> ``Breast_MRI_001`` (TCIA Duke patient id, the grouping unit of our Duke cohort)."""
    match = re.fullmatch(r"DUKE_(\d+)", str(case_id).strip(), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"not a MAMA-MIA Duke case id: {case_id!r}")
    return f"Breast_MRI_{int(match.group(1)):03d}"


def pooled_image_collections(requested: Iterable[str] | None = None, *, allow_duke_images: bool = False
                             ) -> tuple[str, ...]:
    """Collections whose images are fetched/converted: :data:`POOLED_IMAGE_COLLECTIONS` by default. DUKE is refused
    unless ``allow_duke_images`` (a deliberate exception, e.g. a box-convention smoke test on MAMA-MIA's grid)."""
    wanted = tuple(dict.fromkeys(c.upper() for c in (requested or POOLED_IMAGE_COLLECTIONS)))
    unknown = sorted(set(wanted) - set(COLLECTIONS))
    if unknown:
        raise ValueError(f"unknown MAMA-MIA collections {unknown}; choose from {COLLECTIONS}")
    if "DUKE" in wanted and not allow_duke_images:
        raise ValueError("MAMA-MIA DUKE images are not used: our own Duke NIfTI is the only Duke image source "
                         "(pass --allow_duke_images for a deliberate exception)")
    return wanted


def patient_id_for_case(case_id: str) -> str:
    """Grouping id for splits: the TCIA patient id for Duke (Duke rows from our cohort and from MAMA-MIA then
    share a patient), the MAMA-MIA case id otherwise (one case = one patient in MAMA-MIA)."""
    return duke_patient_id(case_id) if collection_of(case_id) == "DUKE" else str(case_id)


# ------------------------------------------------------------------------------------- HTTP / manifest
Opener = Callable[[str, Mapping[str, str]], Any]


def _urlopen(url: str, headers: Mapping[str, str]):  # pragma: no cover - network
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    return urllib.request.urlopen(request, timeout=120)


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def http_download(url: str, dest: str | os.PathLike, *, opener: Opener = _urlopen, chunk: int = 1 << 20) -> Path:
    """Resumable, atomic download: bytes go to ``<dest>.part`` (continued with a Range request) and the
    complete file appears only through ``os.replace``; an existing ``dest`` is never fetched again."""
    dest = Path(dest)
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.is_file() else 0
    try:
        response = opener(url, {"Range": f"bytes={start}-"} if start else {})
    except urllib.error.HTTPError as error:
        if error.code == 416 and start:   # nothing left to fetch: the partial file is complete
            os.replace(part, dest)
            return dest
        raise
    with response:
        if start and getattr(response, "status", 200) != 206:
            start = 0                     # server ignored the Range header: restart from zero
        with open(part, "ab" if start else "wb") as out:
            for block in iter(lambda: response.read(chunk), b""):
                out.write(block)
    os.replace(part, dest)
    return dest


def update_manifest(root: str | os.PathLike, records: Iterable[Mapping[str, str]], *,
                    today: str | None = None) -> pd.DataFrame:
    """Upsert ``MANIFEST.csv`` rows (``file`` relative to ``root``); sha256/bytes are recomputed from disk."""
    from mribreast.artifacts.core import write_text_atomic

    root = Path(root)
    path = root / "MANIFEST.csv"
    old = (pd.read_csv(path, dtype=str, keep_default_na=False) if path.is_file()
           else pd.DataFrame(columns=list(MANIFEST_COLUMNS)))
    rows = {r["file"]: dict(r) for r in old.to_dict("records")}
    for record in records:
        file_path = root / record["file"]
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        rows[record["file"]] = {"file": record["file"], "source_url": record.get("source_url", ""),
                                "licence": record.get("licence", ""), "sha256": sha256_file(file_path),
                                "bytes": str(file_path.stat().st_size),
                                "date": record.get("date") or today or date.today().isoformat()}
    frame = pd.DataFrame(sorted(rows.values(), key=lambda r: r["file"]), columns=list(MANIFEST_COLUMNS))
    write_text_atomic(path, frame.to_csv(index=False, lineterminator="\n"))
    return frame


def fetch_public(dest: str | os.PathLike, *, files: Sequence[PublicFile] = PUBLIC_FILES,
                 opener: Opener = _urlopen) -> pd.DataFrame:
    """Download the credential-free non-image files and record them in ``MANIFEST.csv``."""
    dest = Path(dest)
    records = []
    for item in files:
        http_download(item.url, dest / item.name, opener=opener)
        records.append({"file": item.name, "source_url": item.url, "licence": item.licence})
    return update_manifest(dest, records)


# ------------------------------------------------------------------------------------------ remote zip
class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP Range requests (only what zipfile reads)."""

    def __init__(self, url: str, opener: Opener = _urlopen, retries: int = 3):
        super().__init__()
        self.url, self.opener, self.pos, self.fetched, self.retries = url, opener, 0, 0, retries
        with opener(url, {"Range": "bytes=0-0"}) as response:
            content_range = response.headers.get("Content-Range", "")
            if getattr(response, "status", 200) != 206 or "/" not in content_range:
                raise OSError(f"{url}: server does not support Range requests")
            self.size = int(content_range.rsplit("/", 1)[1])
            self.url = response.geturl() if hasattr(response, "geturl") else url

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        end = min(self.size, self.pos + len(buffer)) - 1
        for attempt in range(self.retries + 1):
            try:
                with self.opener(self.url, {"Range": f"bytes={self.pos}-{end}"}) as response:
                    data = response.read()
                break
            except (TimeoutError, ConnectionError, urllib.error.URLError):
                if attempt == self.retries:
                    raise
        buffer[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def open_remote_zip(url: str, opener: Opener = _urlopen) -> tuple[zipfile.ZipFile, HttpRangeFile]:
    raw = HttpRangeFile(url, opener)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 16)), raw


def fetch_zip_members(url: str, dest: str | os.PathLike, select: Callable[[str], bool], *,
                      opener: Opener = _urlopen, allow_images: bool = False, strip_prefix: str = "") -> list[Path]:
    """Extract only the selected members of a remote zip (Range requests).  Resumable: members already on
    disk with the right size are skipped; each member is published with ``os.replace``.  Image volumes are
    refused unless ``allow_images`` (masks and tables never need them)."""
    archive, _ = open_remote_zip(url, opener)
    dest = Path(dest)
    written = []
    for info in archive.infolist():
        if info.is_dir() or not select(info.filename):
            continue
        if is_image_member(info.filename) and not allow_images:
            raise PermissionError(f"refusing to download image member {info.filename} (masks/tables only)")
        name = info.filename[len(strip_prefix):] if strip_prefix and info.filename.startswith(strip_prefix) else info.filename
        target = dest / name
        if target.is_file() and target.stat().st_size == info.file_size:
            written.append(target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        with archive.open(info) as source, open(tmp, "wb") as out:
            shutil.copyfileobj(source, out, 1 << 20)
        os.replace(tmp, target)
        written.append(target)
    return written


def lite_mask_selector(collections: Iterable[str] | None = None) -> Callable[[str], bool]:
    """MAMA-MIA-Lite members ``Masks/<CASE>.nii.gz`` of the wanted collections."""
    wanted = {c.upper() for c in collections} if collections else None

    def select(name: str) -> bool:
        if not (name.startswith("Masks/") and name.endswith(".nii.gz")):
            return False
        return wanted is None or collection_of(Path(name).name) in wanted
    return select


# -------------------------------------------------------------------------------------------- Synapse
class SynapseLister(Protocol):
    def getChildren(self, parent: str, includeTypes: Sequence[str] = ...) -> Iterable[Mapping[str, Any]]:  # noqa: N802,N803
        ...


class AnonymousSynapseREST:
    """Metadata-only Synapse access (listing works anonymously; downloads need :func:`make_synapse_client`)."""

    endpoint = "https://repo-prod.prod.sagebase.org/repo/v1"

    def __init__(self, post: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None):
        self._post = post or self._http_post

    def _http_post(self, path: str, body: Mapping[str, Any]) -> Mapping[str, Any]:  # pragma: no cover - network
        request = urllib.request.Request(self.endpoint + path, json.dumps(body).encode(),
                                         {"User-Agent": USER_AGENT, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    def getChildren(self, parent: str, includeTypes: Sequence[str] = ("file", "folder")):  # noqa: N802,N803
        token = None
        while True:
            body: dict[str, Any] = {"parentId": parent, "includeTypes": list(includeTypes)}
            if token:
                body["nextPageToken"] = token
            page = self._post("/entity/children", body)
            yield from page.get("page", [])
            token = page.get("nextPageToken")
            if not token:
                return

    def get(self, entity: str, downloadLocation: str | None = None):  # noqa: N803
        raise PermissionError(f"downloading {entity} needs a Synapse account: set ${TOKEN_ENV} to a personal access "
                              "token (synapse.org > Account Settings > Personal Access Tokens, scope: download)")


def _is_folder(entry: Mapping[str, Any]) -> bool:
    return str(entry.get("type", "")).lower().endswith("folder")


def synapse_plan(client: SynapseLister, parts: Iterable[str] = ("tables",), *,
                 collections: Iterable[str] | None = None, limit: int = 0,
                 image_collections: Iterable[str] | None = None) -> pd.DataFrame:
    """Files to fetch: ``syn_id, path`` (relative; mirrors the Synapse layout), ``part, case_id``.
    ``collections`` / ``limit`` (first N cases in name order) apply to the per-case parts only;
    ``image_collections`` (default: ``collections``) restricts the ``images`` part further."""
    wanted = {c.upper() for c in collections} if collections else None
    wanted_images = {c.upper() for c in image_collections} if image_collections is not None else wanted
    rows: list[dict[str, str]] = []
    for part in parts:
        if part not in FETCH_PARTS:
            raise ValueError(f"unknown part {part!r}; choose from {sorted(FETCH_PARTS)}")
        for key in FETCH_PARTS[part]:
            syn_id, rel = SYNAPSE_LAYOUT[key]
            if key in SINGLE_FILES:
                rows.append({"syn_id": syn_id, "path": rel, "part": part, "case_id": ""})
                continue
            per_case = key != "nnunet_weights"
            keep = wanted_images if key == "images" else wanted
            children = sorted(client.getChildren(syn_id, includeTypes=["file", "folder"]), key=lambda e: e["name"])
            cases = 0
            for entry in children:
                case = entry["name"] if _is_folder(entry) else entry["name"].split(".")[0]
                if per_case:
                    if keep is not None and collection_of(case) not in keep:
                        continue
                    if limit and cases >= limit:
                        break
                cases += 1
                if _is_folder(entry):
                    for item in sorted(client.getChildren(entry["id"], includeTypes=["file"]), key=lambda e: e["name"]):
                        rows.append({"syn_id": item["id"], "path": f"{rel}/{entry['name']}/{item['name']}",
                                     "part": part, "case_id": case if per_case else ""})
                else:
                    rows.append({"syn_id": entry["id"], "path": f"{rel}/{entry['name']}", "part": part,
                                 "case_id": case if per_case else ""})
    return pd.DataFrame(rows, columns=["syn_id", "path", "part", "case_id"])


def fetch_synapse(client: SynapseClient, dest: str | os.PathLike, plan: pd.DataFrame, *,
                  log: Callable[[str], None] = lambda _: None) -> pd.DataFrame:
    """Download the planned files to ``dest/<path>``.  Resumable (existing files are skipped) and atomic
    (each file is fetched into ``dest/.partial/<syn_id>/`` and moved into place with ``os.replace``)."""
    dest = Path(dest)
    status = []
    for row in plan.itertuples(index=False):
        target = dest / row.path
        if target.is_file():
            status.append("present")
            continue
        staging = dest / ".partial" / row.syn_id
        staging.mkdir(parents=True, exist_ok=True)
        try:
            path = download_resource(client, staging, row.syn_id)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
            status.append("downloaded")
            log(row.path)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    with contextlib.suppress(OSError):
        (dest / ".partial").rmdir()
    out = plan.copy()
    out["status"] = status
    return out


# ----------------------------------------------------------------------------------- dataset table
def read_dataset_info(path: str | os.PathLike) -> pd.DataFrame:
    """MAMA-MIA ``dataset_info`` table (Synapse xlsx, the Sci Data MOESM2 supplement, or a CSV export)."""
    path = Path(path)
    frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path, sheet_name=LEGACY_SHEET)
    for column in ("patient_id", "dataset"):
        if column not in frame.columns:
            raise ValueError(f"{path}: column {column!r} missing")
    frame = frame.copy()
    frame["patient_id"] = frame["patient_id"].astype(str).str.strip()
    if frame["patient_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate patient_id")
    frame["dataset"] = frame["dataset"].astype(str).str.strip().str.upper()
    return frame.reset_index(drop=True)


def _rate(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce")
    known = values.dropna()
    return {"n": int(len(values)), "known": int(len(known)), "positive": int((known == 1).sum()),
            "rate": round(float(known.mean()), 3) if len(known) else None}


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.fillna("missing").astype(str).value_counts().sort_index().items()}


def summarize_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    """Aggregate inventory of the dataset table (counts and rates only, never per-patient rows)."""
    out: dict[str, Any] = {"n_cases": int(len(frame)), "collections": {}}
    for name, group in frame.groupby("dataset", sort=True):
        entry: dict[str, Any] = {"n": int(len(group))}
        for column in ("pcr", "hr", "er", "pr", "her2", "mammaprint", "bilateral_breast_cancer", "multifocal_cancer"):
            if column in group:
                entry[column] = _rate(group[column])
        if "age" in group:
            age = pd.to_numeric(group["age"], errors="coerce").dropna()
            entry["age"] = {"known": int(len(age)), "median": float(age.median()) if len(age) else None,
                            "q1": float(age.quantile(.25)) if len(age) else None,
                            "q3": float(age.quantile(.75)) if len(age) else None}
        for column in ("tumor_subtype", "manufacturer", "field_strength", "view", "num_phases", "nottingham_grade",
                       "bilateral_mri", "fat_suppressed", "menopause"):
            if column in group:
                entry[column] = _counts(group[column])
        if "oncotype_score" in group:
            entry["oncotype_score_known"] = int(pd.to_numeric(group["oncotype_score"], errors="coerce").notna().sum())
        for column in ("days_to_follow_up", "days_to_recurrence", "days_to_death"):
            if column in group:
                entry[f"{column}_known"] = int(pd.to_numeric(group[column], errors="coerce").notna().sum())
        entry["missing_fraction"] = {c: round(float(group[c].isna().mean()), 3) for c in group.columns
                                     if c not in ("patient_id", "dataset") and group[c].isna().any()}
        out["collections"][str(name)] = entry
    if "pcr" in frame:
        out["pcr_overall"] = _rate(frame["pcr"])
        if "tumor_subtype" in frame:
            subtype = frame["tumor_subtype"].fillna("missing")
            out["pcr_by_subtype"] = {str(k): _rate(g["pcr"]) for k, g in frame.groupby(subtype)}
            out["pcr_by_collection_subtype"] = {f"{a}|{b}": _rate(g["pcr"])
                                                for (a, b), g in frame.groupby([frame["dataset"], subtype])}
    return out


def duke_overlap(frame: pd.DataFrame, duke_metadata: pd.DataFrame, outcome_patients: Iterable[str] | None = None,
                 annotation_patients: Iterable[str] | None = None) -> dict[str, Any]:
    """Aggregate overlap of the MAMA-MIA Duke cases with our Duke cohort (counts only).

    Checks that each Duke case's ``tcia_series_uid`` is in the NBIA digest and belongs to the patient implied
    by the case id (``DUKE_001`` -> ``Breast_MRI_001``)."""
    duke = frame[frame["dataset"] == "DUKE"].copy()
    duke["tcia_patient"] = duke["patient_id"].map(duke_patient_id)
    meta = duke_metadata.astype(str).drop_duplicates("series_uid")
    out: dict[str, Any] = {"mama_mia_duke_cases": int(len(duke))}
    if LEGACY_UID_COLUMN in duke:
        uids = duke[LEGACY_UID_COLUMN].astype(str).str.strip()
        patient_of = dict(zip(meta["series_uid"], meta["patient_id"]))
        found = uids.map(patient_of)
        out["series_uid_in_digest"] = int(found.notna().sum())
        out["series_uid_patient_consistent"] = int((found == duke["tcia_patient"]).sum())
        if "series_description" in meta:
            description = dict(zip(meta["series_uid"], meta["series_description"]))
            out["series_description_counts"] = _counts(uids.map(description))
    patients = set(duke["tcia_patient"])
    out["duke_patients_in_digest"] = int(len(patients & set(meta["patient_id"])))
    if outcome_patients is not None:
        outcome = set(outcome_patients)
        out["oncotype_patients"] = int(len(outcome))
        out["mama_mia_duke_with_oncotype"] = int(len(patients & outcome))
    if annotation_patients is not None:
        boxed = set(annotation_patients)
        out["mama_mia_duke_with_annotation_box"] = int(len(patients & boxed))
        if outcome_patients is not None:
            out["mama_mia_duke_with_oncotype_and_box"] = int(len(patients & set(outcome_patients) & boxed))
    return out


# --------------------------------------------------------------------------------------- conversion
CLASS_CODES_JSON = json.dumps({"0": "background", "1": "lesion"})
STUDY_COLUMNS = ("patient_id", "study_id", "series_uids", "collection", "case_id", "tcia_series_uid", "n_phases",
                 "source_axcodes", "axcodes", "shape", "spacing")
MASK_KNOWN_OVERLAP = "MAMA-MIA expert-corrected nnU-Net masks; not trained on our folds"


def series_id_for(case_id: str, phase: int) -> str:
    """Series key / file stem of a converted phase (``<image_root>/<series_id>.nii.gz``)."""
    return f"mamamia-{case_id}-{phase:04d}"


def case_phase_files(images_root: str | os.PathLike, case_id: str) -> list[Path]:
    """``images/<CASE>/<CASE>_000k.nii.gz`` sorted by phase k (k = 0 pre-contrast)."""
    folder = Path(images_root) / case_id
    pattern = re.compile(rf"{re.escape(case_id)}_(\d{{4}})\.nii\.gz")
    files = [(int(m.group(1)), p) for p in folder.glob(f"{case_id}_*.nii.gz") if (m := pattern.fullmatch(p.name))]
    return [p for _, p in sorted(files)]


def _phase_of(case_id: str, path: Path) -> int:
    return int(path.name[len(case_id) + 1:len(case_id) + 5])


def _reorient(image, axcodes: str | None):
    import nibabel as nib

    if not axcodes or axcodes == "keep":
        return image
    source = nib.orientations.io_orientation(image.affine)
    target = nib.orientations.axcodes2ornt(tuple(axcodes))
    return image.as_reoriented(nib.orientations.ornt_transform(source, target))


def _save_atomic(image, path: Path) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".nii.gz", dir=path.parent)
    os.close(fd)
    try:
        nib.save(image, tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _same_grid(a, b, atol: float = 1e-3) -> bool:
    return tuple(a.shape[:3]) == tuple(b.shape[:3]) and np.allclose(a.affine, b.affine, atol=atol)


def _convert_case(job: tuple) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """One case of :func:`convert_cases` (also in a worker process): study row, mask row (or None), audit row."""
    import nibabel as nib

    row, study_of_series, images_root, masks_root, out, axcodes, mask_source = job
    out_root = Path(out)
    case = row["patient_id"]
    uid = str(row.get(LEGACY_UID_COLUMN, "") or "").strip()
    uid = "" if uid == "nan" else uid
    patient = patient_id_for_case(case)
    study = study_of_series.get(uid) or f"mamamia-{case}"
    phases = case_phase_files(images_root, case)
    if not phases:
        return None, None, {"case_id": case, "status": "missing_images", "detail": ""}
    mask_row = None
    try:
        loaded = [nib.load(str(p)) for p in phases]
        reference = loaded[0]
        bad = [p.name for p, img in zip(phases, loaded) if not _same_grid(img, reference)]
        if bad:
            return None, None, {"case_id": case, "status": "phase_geometry_mismatch", "detail": ";".join(bad)}
        series = [series_id_for(case, _phase_of(case, p)) for p in phases]
        for image, sid in zip(loaded, series):
            target = out_root / "nifti" / f"{sid}.nii.gz"
            if not target.is_file():
                _save_atomic(_reorient(image, axcodes), target)
        converted = _reorient(reference, axcodes)
        status, detail = "ok", ""
        mask_path = Path(masks_root) / f"{case}.nii.gz"
        if not mask_path.is_file():
            status = "missing_mask"
        else:
            mask = nib.load(str(mask_path))
            if not _same_grid(mask, reference):
                status, detail = "mask_geometry_mismatch", f"mask {mask.shape[:3]} vs image {reference.shape[:3]}"
            else:
                target = out_root / "masks" / f"{case}.nii.gz"
                if not target.is_file():
                    data = (np.asanyarray(mask.dataobj) > 0).astype(np.uint8)
                    binary = nib.Nifti1Image(data, mask.affine)
                    binary.set_qform(mask.affine, code=1)
                    binary.set_sform(mask.affine, code=1)
                    _save_atomic(_reorient(binary, axcodes), target)
                mask_row = {"patient_id": patient, "study_id": study, "series_id": series[0], "slice_id": "",
                            "path": f"masks/{case}.nii.gz", "class_codes": CLASS_CODES_JSON, "source": "manual",
                            "model_id": f"mama-mia-{mask_source}", "model_version": PROJECT_ID,
                            "grid_source": series[1] if len(series) > 1 else series[0],
                            "training_provenance": "frozen_external", "known_overlap": MASK_KNOWN_OVERLAP}
        study_row = {"patient_id": patient, "study_id": study, "series_uids": "|".join(series),
                     "collection": collection_of(case), "case_id": case, "tcia_series_uid": uid,
                     "n_phases": len(series), "source_axcodes": "".join(nib.aff2axcodes(reference.affine)),
                     "axcodes": "".join(nib.aff2axcodes(converted.affine)),
                     "shape": "x".join(str(int(v)) for v in converted.shape[:3]),
                     "spacing": "x".join(f"{float(v):.4g}" for v in converted.header.get_zooms()[:3])}
        return study_row, mask_row, {"case_id": case, "status": status, "detail": detail}
    except Exception as error:  # noqa: BLE001 - recorded per case; the run continues
        return None, mask_row, {"case_id": case, "status": "error", "detail": f"{type(error).__name__}: {error}"}


def convert_cases(info: pd.DataFrame, images_root: str | os.PathLike, masks_root: str | os.PathLike,
                  out_root: str | os.PathLike, *, collections: Iterable[str] | None = None, limit: int = 0,
                  axcodes: str = "LPS", duke_metadata: pd.DataFrame | None = None, mask_source: str = "expert",
                  workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """MAMA-MIA images + masks -> our layout under ``out_root``.

    * ``nifti/<series_id>.nii.gz`` per phase (:func:`series_id_for`), reoriented losslessly (axis permutation
      / flip, affine updated, no resampling) to ``axcodes``.  Default ``LPS`` = the nibabel codes our Duke
      DICOM converter produces for standard axial series; ``keep`` = as published (axial LAS, sagittal PSR);
    * ``masks/<CASE>.nii.gz`` (uint8, label > 0 -> 1) on the grid of phase 0, reoriented the same way;
    * ``study_table.csv`` (:data:`STUDY_COLUMNS`; ``series_uids`` ``|``-joined pre -> posts),
      ``mask_manifest.csv`` (``mask_provider=local_files``; key series = first phase, as the imaging
      datasets use), ``convert_audit.csv`` (status per case).

    Resumable: existing outputs are reused, and ``conversion.json`` pins the settings (a different value
    raises).  Duke cases get ``patient_id = Breast_MRI_NNN`` and, with ``duke_metadata``, their Study UID.
    ``workers`` processes convert cases side by side; the result is the same.
    """
    from mribreast.artifacts.core import read_json, write_json_atomic, write_text_atomic
    from mribreast.imaging.masks.local import mask_manifest_frame

    out_root = Path(out_root)
    pin = out_root / "conversion.json"
    settings = {"axcodes": axcodes, "mask_source": mask_source, "series_id_pattern": "mamamia-<CASE>-<phase:04d>"}
    if pin.is_file() and read_json(pin) != settings:
        raise ValueError(f"{out_root} was converted with {read_json(pin)}, not {settings}; use another out_root")
    write_json_atomic(pin, settings)
    study_of_series: dict[str, str] = {}
    if duke_metadata is not None:
        meta = duke_metadata.astype(str).drop_duplicates("series_uid")
        study_of_series = dict(zip(meta["series_uid"], meta["study_id"]))
    rows = info.sort_values("patient_id")
    if collections:
        rows = rows[rows["dataset"].isin({c.upper() for c in collections})]
    if limit:
        rows = rows.head(limit)
    jobs = [(row, study_of_series, str(images_root), str(masks_root), str(out_root), axcodes, mask_source)
            for row in rows.to_dict("records")]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_convert_case, jobs))      # in the order of the cases, as with one process
    else:
        results = [_convert_case(job) for job in jobs]
    studies = [study for study, _, _ in results if study is not None]
    masks = [mask for _, mask, _ in results if mask is not None]
    audit = [row for _, _, row in results]
    study_frame = pd.DataFrame(studies, columns=list(STUDY_COLUMNS))
    mask_frame = mask_manifest_frame(masks) if masks else mask_manifest_frame(
        [{"patient_id": "", "study_id": "", "series_id": "", "slice_id": "", "path": ""}]).iloc[0:0]
    audit_frame = pd.DataFrame(audit, columns=["case_id", "status", "detail"])
    for name, frame in (("study_table.csv", study_frame), ("mask_manifest.csv", mask_frame),
                        ("convert_audit.csv", audit_frame)):
        write_text_atomic(out_root / name, frame.to_csv(index=False, lineterminator="\n"))
    return study_frame, mask_frame, audit_frame


# ------------------------------------------------------------------------------- box vs expert mask
@dataclass(frozen=True)
class MaskBox:
    """Inclusive voxel bounding box of a mask on its own grid (``lo``/``hi`` per array axis)."""

    case_id: str
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]
    shape: tuple[int, int, int]
    affine: tuple[tuple[float, ...], ...] = field(repr=False)

    @property
    def affine_array(self) -> np.ndarray:
        return np.asarray(self.affine, dtype=np.float64)


def _affine_tuple(affine) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in np.asarray(affine, dtype=np.float64))


def bbox_from_array(case_id: str, array: np.ndarray, affine) -> MaskBox | None:
    array = np.asarray(array)
    while array.ndim > 3 and array.shape[-1] == 1:
        array = array[..., 0]
    hits = np.argwhere(array > 0)
    if hits.size == 0:
        return None
    return MaskBox(case_id, tuple(int(v) for v in hits.min(0)), tuple(int(v) for v in hits.max(0)),
                   tuple(int(v) for v in array.shape[:3]), _affine_tuple(affine))


def bbox_from_nifti(case_id: str, path: str | os.PathLike) -> MaskBox | None:
    import nibabel as nib

    image = nib.load(str(path))
    return bbox_from_array(case_id, np.asanyarray(image.dataobj), image.affine)


def bboxes_from_medvision_plan(path: str | os.PathLike, *, prefix: str = "") -> dict[str, MaskBox]:
    """3D mask boxes from a MedVision detection plan of MAMA-MIA-Lite (RAS+ grid).  ``slice_profiles_x``
    lists, per slice along array axis 0, 2D boxes over axes 1 and 2; affine and size are in ``mask_file_info``."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        plan = json.load(handle)
    out: dict[str, MaskBox] = {}
    for task in plan["tasks"]:
        for case in itertools.chain(task.get("train_cases", []), task.get("test_cases", [])):
            case_id = case["case_ID"]
            if not case_id.startswith(prefix):
                continue
            xs, lo, hi = [], np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
            for profile in case.get("slice_profiles_x", []):
                for label in profile["slice_profile"]:
                    for box in label["bboxes"]:
                        xs.append(int(profile["slice_idx"]))
                        lo = np.minimum(lo, box["min_coords"])
                        hi = np.maximum(hi, box["max_coords"])
            if not xs:
                continue
            info = case["mask_file_info"]
            out[case_id] = MaskBox(case_id, (min(xs), int(lo[0]), int(lo[1])), (max(xs), int(hi[0]), int(hi[1])),
                                   tuple(int(v) for v in info["array_size"][:3]), _affine_tuple(info["affine"]))
    return out


def bbox_to_axcodes(box: MaskBox, axcodes: str = "LPS") -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Box on the grid of a lossless reorientation to ``axcodes`` (exact index arithmetic, no resampling)."""
    import nibabel as nib

    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(box.affine_array),
                                                nib.orientations.axcodes2ornt(tuple(axcodes)))
    lo, hi, shape = np.zeros(3, int), np.zeros(3, int), [0, 0, 0]
    for axis in range(3):
        new_axis, flip = int(transform[axis, 0]), transform[axis, 1]
        n = box.shape[axis]
        shape[new_axis] = n
        if flip > 0:
            lo[new_axis], hi[new_axis] = box.lo[axis], box.hi[axis]
        else:
            lo[new_axis], hi[new_axis] = n - 1 - box.hi[axis], n - 1 - box.lo[axis]
    return lo, hi, (shape[0], shape[1], shape[2])


def bbox_to_reference(box: MaskBox, reference_affine, reference_shape: Sequence[int], *, tol: float = 0.1
                      ) -> tuple[np.ndarray, np.ndarray, float]:
    """Map a box onto another grid of the same physical volume (our Duke NIfTI) through world coordinates.

    Returns ``lo, hi`` (inclusive, rounded) and the worst distance of a mapped corner from a voxel centre;
    raises when the grids are not related by an axis permutation / flip (distance > ``tol`` voxels) or the
    box falls outside the reference volume."""
    transform = np.linalg.inv(np.asarray(reference_affine, dtype=np.float64)) @ box.affine_array
    corners = np.array([[x, y, z, 1.0] for x in (box.lo[0], box.hi[0]) for y in (box.lo[1], box.hi[1])
                        for z in (box.lo[2], box.hi[2])])
    mapped = (transform @ corners.T).T[:, :3]
    residual = float(np.abs(mapped - np.round(mapped)).max())
    if residual > tol:
        raise ValueError(f"{box.case_id}: mask grid is not a permutation/flip of the reference grid "
                         f"(corner off by {residual:.2f} voxels)")
    lo, hi = np.round(mapped.min(0)).astype(int), np.round(mapped.max(0)).astype(int)
    if (lo < 0).any() or (hi >= np.asarray(reference_shape[:3])).any():
        raise ValueError(f"{box.case_id}: mapped box {lo}-{hi} outside reference shape {tuple(reference_shape)}")
    return lo, hi, residual


IN_PLANE_VARIANTS = ("as_is", "flip_col", "flip_row", "flip_both")


def in_plane_variant(lo, hi, shape: Sequence[int], variant: str) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.array(lo), np.array(hi)
    for axis in {"as_is": (), "flip_col": (0,), "flip_row": (1,), "flip_both": (0, 1)}[variant]:
        lo[axis], hi[axis] = shape[axis] - 1 - hi[axis], shape[axis] - 1 - lo[axis]
    return lo, hi


BOX_CONVENTIONS = ("current", "slice_1based", "all_1based", "all_1based_flip", "tcia_rule")


def box_under_convention(box, n_slices: int, convention: str, reversed_series: bool | None = None
                         ) -> tuple[np.ndarray, np.ndarray] | None:
    """Duke workbook box -> inclusive ``(col, row, slice)`` indices on our grid (axis 0 = DICOM column,
    1 = row, 2 = slice in ascending position) under one hypothesis about the workbook numbering.

    ``box`` is an annotation ``Box`` as loaded (half-open, workbook values).  ``current`` = our loader
    (0-based, no flip); ``slice_1based`` = slices are 1-based DICOM file numbers; ``all_1based`` = rows and
    columns 1-based too; ``all_1based_flip`` = and the series starts at its highest slice (TCIA: start =
    M - B + 1); ``tcia_rule`` = ``all_1based``, flipped only when the converter sidecar says the series is
    reversed (``None`` when that is unknown)."""
    if convention not in BOX_CONVENTIONS:
        raise ValueError(f"unknown convention {convention!r}")
    start = np.array(box[0], dtype=int)
    end = np.array(box[1], dtype=int) - 1
    if convention == "current":
        return start, end
    if convention == "slice_1based":
        return start - np.array([0, 0, 1]), end - np.array([0, 0, 1])
    if convention == "tcia_rule" and reversed_series is None:
        return None
    lo, hi = start - 1, end - 1
    if convention == "all_1based_flip" or (convention == "tcia_rule" and reversed_series):
        lo[2], hi[2] = n_slices - 1 - hi[2], n_slices - 1 - lo[2]
    return lo, hi


def _axis_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0) + 1)
    return float(inter / ((a1 - a0 + 1) + (b1 - b0 + 1) - inter))


def box_metrics(mask_lo, mask_hi, box_lo, box_hi) -> dict[str, float]:
    """3D IoU, fraction of the mask box inside the annotation box, per-axis IoU and centre offset (mask - box)."""
    mask_lo, mask_hi, box_lo, box_hi = (np.asarray(v, dtype=float) for v in (mask_lo, mask_hi, box_lo, box_hi))
    inter = float(np.prod(np.clip(np.minimum(mask_hi, box_hi) - np.maximum(mask_lo, box_lo) + 1, 0, None)))
    mask_volume = float(np.prod(mask_hi - mask_lo + 1))
    box_volume = float(np.prod(box_hi - box_lo + 1))
    out = {"iou3d": inter / (mask_volume + box_volume - inter), "mask_in_box": inter / mask_volume}
    for axis, name in enumerate(("col", "row", "slice")):
        out[f"{name}_iou"] = _axis_iou(mask_lo[axis], mask_hi[axis], box_lo[axis], box_hi[axis])
        out[f"{name}_centre_offset"] = float((mask_lo[axis] + mask_hi[axis]) / 2 - (box_lo[axis] + box_hi[axis]) / 2)
    return out


def series_reversed_from_sidecar(path: str | os.PathLike) -> bool | None:
    """From our converter sidecar: is slice 1 the highest slice? ``None`` when the order is missing or unclear."""
    from mribreast.imaging.annotations import sidecar_slice_order

    return {"ascending": False, "descending": True}.get(sidecar_slice_order(path))


def _fit_in_plane(lo, hi, shape, reference) -> tuple[np.ndarray, np.ndarray, str]:
    def score(variant: str) -> float:
        a, b = in_plane_variant(lo, hi, shape, variant)
        return (_axis_iou(a[0], b[0], reference[0][0], reference[1][0])
                * _axis_iou(a[1], b[1], reference[0][1], reference[1][1]))
    variant = max(IN_PLANE_VARIANTS, key=lambda v: (score(v), -IN_PLANE_VARIANTS.index(v)))
    a, b = in_plane_variant(lo, hi, shape, variant)
    return a, b, variant


def box_check(mask_boxes: Mapping[str, MaskBox], boxes: Mapping[str, Any], *, grid: str = "fit",
              references: Mapping[str, tuple[Any, Sequence[int]]] | None = None,
              reversed_series: Mapping[str, bool | None] | None = None,
              groups: Mapping[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare MAMA-MIA expert-mask boxes of Duke cases with the Duke annotation boxes.

    ``mask_boxes``: case id (``DUKE_001``) -> :class:`MaskBox`; ``boxes``: ``Breast_MRI_NNN`` -> annotation
    ``Box`` (:func:`mribreast.imaging.annotations.load_annotation_boxes`).

    ``grid``:

    * ``reference`` (authoritative; Helios): ``references[case] = (affine, shape)`` of our converted Duke NIfTI
      of the same series.  The mask box is mapped through world coordinates onto exactly the grid the pipeline
      crops from (axis 0 = DICOM column, 1 = row, 2 = ascending slice position).
    * ``fit`` (no Duke NIfTI): the mask box is reoriented to ``LPS`` codes.  The DICOM in-plane directions
      differ between scanners, so the in-plane flip that best matches the box is chosen per case and reported
      (``in_plane``).  The slice axis is never fitted: it stays in ascending S position, the order our
      converter uses for axial series, so slice conventions are tested honestly.

    Returns the per-case table (contains patient ids: keep it out of git and docs) and an aggregate summary.
    """
    rows = []
    for case_id, mbox in sorted(mask_boxes.items()):
        patient = duke_patient_id(case_id)
        record: dict[str, Any] = {"case_id": case_id, "patient_id": patient, "status": "ok",
                                  "group": (groups or {}).get(case_id, "")}
        if patient not in boxes:
            rows.append({**record, "status": "no_annotation_box"})
            continue
        try:
            if grid == "reference":
                if not references or case_id not in references:
                    rows.append({**record, "status": "no_reference_nifti"})
                    continue
                affine, shape = references[case_id]
                lo, hi, residual = bbox_to_reference(mbox, affine, shape)
                record.update(in_plane="reference", residual=residual)
            elif grid == "fit":
                lo, hi, shape = bbox_to_axcodes(mbox, "LPS")
                lo, hi, variant = _fit_in_plane(lo, hi, shape, box_under_convention(boxes[patient], shape[2], "current"))
                record["in_plane"] = variant
            else:
                raise ValueError(f"unknown grid {grid!r}")
        except ValueError as error:
            if str(error).startswith("unknown grid"):
                raise
            rows.append({**record, "status": "grid_error", "detail": str(error)})
            continue
        n_slices = int(shape[2])
        reversed_flag = (reversed_series or {}).get(case_id)
        record.update(n_slices=n_slices, mask_lo=" ".join(map(str, lo)), mask_hi=" ".join(map(str, hi)),
                      series_reversed=reversed_flag)
        best, best_iou = "", -1.0
        for convention in BOX_CONVENTIONS:
            converted = box_under_convention(boxes[patient], n_slices, convention, reversed_flag)
            if converted is None:
                continue
            metrics = box_metrics(lo, hi, *converted)
            record.update({f"{convention}__{key}": value for key, value in metrics.items()})
            if convention != "tcia_rule" and metrics["iou3d"] > best_iou + 1e-12:
                best, best_iou = convention, metrics["iou3d"]
        record["best_convention"] = best
        rows.append(record)
    frame = pd.DataFrame(rows)
    return frame, summarize_box_check(frame)


def summarize_box_check(frame: pd.DataFrame) -> dict[str, Any]:
    """Aggregates only (counts, medians, offset histograms)."""
    status = frame["status"] if "status" in frame else pd.Series(dtype=str)
    ok = frame[status == "ok"]
    summary: dict[str, Any] = {"n_cases": int(len(frame)), "n_compared": int(len(ok)), "status": _counts(status)}
    if ok.empty:
        return summary
    summary["best_convention"] = _counts(ok["best_convention"])
    if "in_plane" in ok:
        summary["in_plane"] = _counts(ok["in_plane"])
    if (ok["group"] != "").any():
        summary["best_convention_by_group"] = {f"{g}|{c}": int(n) for (g, c), n in
                                               ok.groupby(["group", "best_convention"]).size().items()}
        if "in_plane" in ok:
            summary["in_plane_by_group"] = {f"{g}|{c}": int(n) for (g, c), n in
                                            ok.groupby(["group", "in_plane"]).size().items()}
    per = {}
    for convention in BOX_CONVENTIONS:
        column = f"{convention}__iou3d"
        if column not in ok or ok[column].isna().all():
            continue
        part = ok[ok[column].notna()]
        iou = part[column]
        offset = part[f"{convention}__slice_centre_offset"]
        per[convention] = {
            "n": int(len(part)), "iou3d_median": round(float(iou.median()), 3),
            "iou3d_gt0": round(float((iou > 0).mean()), 3), "iou3d_gt0.3": round(float((iou > 0.3).mean()), 3),
            "slice_iou_median": round(float(part[f"{convention}__slice_iou"].median()), 3),
            "slice_disjoint": round(float((part[f"{convention}__slice_iou"] == 0).mean()), 3),
            "mask_in_box_median": round(float(part[f"{convention}__mask_in_box"].median()), 3),
            "slice_centre_offset_median": float(offset.median()),
            "slice_centre_offset_iqr": [float(offset.quantile(.25)), float(offset.quantile(.75))],
            "abs_slice_offset_le1": round(float((offset.abs() <= 1).mean()), 3),
            "col_centre_offset_median": float(part[f"{convention}__col_centre_offset"].median()),
            "row_centre_offset_median": float(part[f"{convention}__row_centre_offset"].median()),
            "slice_offset_histogram": {str(k): int(v) for k, v in np.floor(offset + 0.5).clip(-20, 20).astype(int)
                                       .value_counts().sort_index().items()},
        }
    summary["conventions"] = per
    return summary


def reference_grids(info: pd.DataFrame, image_root: str | os.PathLike
                    ) -> tuple[dict[str, tuple[Any, tuple[int, ...]]], dict[str, bool | None]]:
    """Header geometry of our converted Duke NIfTI (``<image_root>/<tcia_series_uid>.nii.gz``; header only,
    no voxel data) and the reversed-series flag from the converter sidecar (``_conversion/<uid>.json``).

    The boxes count DICOM rows and columns, so rows and columns the converter reversed are turned back in the grid."""
    import nibabel as nib

    from mribreast.imaging.annotations import series_flipped_axes

    grids: dict[str, tuple[Any, tuple[int, ...]]] = {}
    reversed_flags: dict[str, bool | None] = {}
    root = Path(image_root)
    for row in info[info["dataset"] == "DUKE"].to_dict("records"):
        uid = str(row.get(LEGACY_UID_COLUMN, "")).strip()
        path = root / f"{uid}.nii.gz"
        if uid and path.is_file():
            header = nib.load(str(path))
            affine, shape = np.array(header.affine, dtype=float), tuple(int(v) for v in header.shape[:3])
            for axis in series_flipped_axes(root, uid):
                if axis != 2:
                    affine[:3, 3] += affine[:3, axis] * (shape[axis] - 1)
                    affine[:3, axis] *= -1
            grids[row["patient_id"]] = (affine, shape)
        sidecar = root / "_conversion" / f"{uid}.json"
        reversed_flags[row["patient_id"]] = series_reversed_from_sidecar(sidecar) if sidecar.is_file() else None
    return grids, reversed_flags


def mask_boxes_from_dir(masks_root: str | os.PathLike, case_ids: Iterable[str]) -> dict[str, MaskBox]:
    out = {}
    for case in case_ids:
        path = Path(masks_root) / f"{case}.nii.gz"
        if path.is_file():
            box = bbox_from_nifti(case, path)
            if box is not None:
                out[case] = box
    return out


def filename_numbering_check(mapping: pd.DataFrame) -> dict[str, Any]:
    """Duke ``Breast-Cancer-MRI-filepath_filename-mapping.xlsx``: do the original file numbers
    (``..._post_1_NNN.dcm``) equal the TCIA file numbers (``1-NNN.dcm``), and is every series numbered
    1..N?  Aggregate counts only."""
    original = mapping["original_path_and_filename"].astype(str).str.extract(r"_(\d+)\.dcm$")[0]
    classic = mapping["classic_path"].astype(str).str.extract(r"/\d+-(\d+)\.dcm$")[0]
    series = mapping["classic_path"].astype(str).str.rsplit("/", n=1).str[0]
    both = original.notna() & classic.notna()
    numbers = pd.to_numeric(classic, errors="coerce")
    per_series = numbers.groupby(series).agg(["min", "max", "count"])
    return {"rows": int(len(mapping)), "parsed": int(both.sum()),
            "same_number": int((original[both].astype(int) == classic[both].astype(int)).sum()),
            "series": int(len(per_series)),
            "series_numbered_1_to_n": int(((per_series["min"] == 1) & (per_series["max"] == per_series["count"])).sum())}


# ------------------------------------------------------------------------------------------------ CLI
def _cmd_fetch(args) -> int:
    dest = Path(args.dest)
    if args.source == "public":
        frame = fetch_public(dest)
        print(f"mama-mia-fetch public: {len(frame)} files listed in {dest / 'MANIFEST.csv'}")
        return 0
    if args.source == "lite-masks":
        written: list[Path] = []
        for url in LITE_ZIP_URLS:
            written += fetch_zip_members(url, dest, lite_mask_selector(args.collections), strip_prefix="Masks/")
        print(f"mama-mia-fetch lite-masks: {len(written)} masks in {dest}")
        return 0
    if args.source == "medvision-plan":
        fetch_zip_members(MEDVISION_ZIP_URL, dest, lambda n: n == MEDVISION_PLAN_MEMBER, strip_prefix="MAMA-MIA/")
        print(f"mama-mia-fetch medvision-plan: {dest / Path(MEDVISION_PLAN_MEMBER).name}")
        return 0
    images = None
    if "images" in args.parts:
        requested = args.image_collections or [c for c in (args.collections or POOLED_IMAGE_COLLECTIONS) if c != "DUKE"]
        images = pooled_image_collections(requested, allow_duke_images=args.allow_duke_images)
        if args.collections:
            images = tuple(c for c in images if c in args.collections)
    plan = synapse_plan(AnonymousSynapseREST(), args.parts, collections=args.collections, limit=args.limit,
                        image_collections=images)
    dest.mkdir(parents=True, exist_ok=True)
    plan.to_csv(dest / "synapse_plan.csv", index=False, lineterminator="\n")
    if args.dry_run:
        print(f"mama-mia-fetch synapse (dry run): {len(plan)} files planned in {dest / 'synapse_plan.csv'}")
        return 0
    status = fetch_synapse(make_synapse_client(args.token_env, cache_dir=synapse_cache_dir(dest)), dest, plan,
                           log=lambda m: print(m, flush=True))
    status.to_csv(dest / "synapse_fetch_log.csv", index=False, lineterminator="\n")
    print(f"mama-mia-fetch synapse: {_counts(status['status'])}")
    return 0


def _cmd_convert(args) -> int:
    from mribreast.prepare import nbia

    info = read_dataset_info(args.table)
    duke = nbia.read_nbia_metadata(args.metadata_file) if args.metadata_file else None
    collections = pooled_image_collections(args.collections, allow_duke_images=args.allow_duke_images)
    studies, masks, audit = convert_cases(info, args.images_root, args.masks_root, args.out_root,
                                          collections=collections, limit=args.limit, axcodes=args.axcodes,
                                          duke_metadata=duke, mask_source=args.mask_source, workers=args.workers)
    counts = _counts(audit["status"])
    print(f"mama-mia-convert: {len(studies)} studies, {len(masks)} masks, status {counts}")
    return 0 if set(counts) <= {"ok"} else 1


def _cmd_box_check(args) -> int:
    from mribreast.artifacts.core import write_json_atomic, write_text_atomic
    from mribreast.imaging.annotations import load_annotation_boxes

    info = read_dataset_info(args.table)
    duke = info[info["dataset"] == "DUKE"]
    if args.medvision_plan:
        mask_boxes = bboxes_from_medvision_plan(args.medvision_plan, prefix="DUKE_")
    else:
        mask_boxes = mask_boxes_from_dir(args.masks_root, duke["patient_id"])
    if args.limit:
        mask_boxes = dict(sorted(mask_boxes.items())[:args.limit])
    references, reversed_flags = reference_grids(info, args.image_root) if args.image_root else ({}, {})
    groups = dict(zip(duke["patient_id"], duke["manufacturer"].astype(str))) if "manufacturer" in duke else None
    grid = "reference" if args.image_root else "fit"
    frame, summary = box_check(mask_boxes, load_annotation_boxes(args.annotation_boxes_file), grid=grid,
                               references=references, reversed_series=reversed_flags, groups=groups)
    summary["grid"] = grid
    summary["mask_source"] = "medvision_plan" if args.medvision_plan else "mask_files"
    if args.filename_mapping:
        summary["filename_numbering"] = filename_numbering_check(pd.read_excel(args.filename_mapping))
    out = Path(args.output_dir)
    write_text_atomic(out / "box_check_cases.csv", frame.to_csv(index=False, lineterminator="\n"))
    write_json_atomic(out / "box_check_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("grid", "n_compared", "best_convention") if k in summary}, sort_keys=True))
    return 0


def _cmd_summary(args) -> int:
    from mribreast.artifacts.core import write_json_atomic
    from mribreast.prepare import nbia

    info = read_dataset_info(args.table)
    summary = summarize_dataset(info)
    if args.metadata_file:
        outcome = nbia.read_outcome_patients(args.clinical_features_file) if args.clinical_features_file else None
        boxed = None
        if args.annotation_boxes_file:
            from mribreast.imaging.annotations import load_annotation_boxes
            boxed = load_annotation_boxes(args.annotation_boxes_file)
        summary["duke_overlap"] = duke_overlap(info, nbia.read_nbia_metadata(args.metadata_file), outcome, boxed)
    write_json_atomic(args.output, summary)
    print(f"mama-mia-summary: {args.output}")
    return 0


def add_parser(sub) -> None:
    """Subcommands ``mama-mia-fetch``, ``mama-mia-convert``, ``mama-mia-box-check`` and ``mama-mia-summary``."""
    p = sub.add_parser("mama-mia-fetch", help="download MAMA-MIA files (public tables, Synapse parts, HF masks)")
    p.add_argument("--source", choices=("public", "synapse", "lite-masks", "medvision-plan"), default="public")
    p.add_argument("--dest", required=True)
    p.add_argument("--parts", nargs="+", default=["tables"], choices=sorted(FETCH_PARTS),
                   help="Synapse parts; 'images' only on the cluster")
    p.add_argument("--collections", nargs="+", default=None, type=str.upper, choices=COLLECTIONS)
    p.add_argument("--limit", type=int, default=0, help="first N cases per per-case part (smoke runs)")
    p.add_argument("--token_env", default=TOKEN_ENV, help="environment variable holding the Synapse access token")
    p.add_argument("--image_collections", nargs="+", default=None, type=str.upper, choices=COLLECTIONS,
                   help="collections of the 'images' part (default: --collections without DUKE, i.e. "
                        f"{' '.join(POOLED_IMAGE_COLLECTIONS)})")
    p.add_argument("--allow_duke_images", action="store_true",
                   help="also fetch DUKE images (they duplicate our own Duke NIfTI; not used by the pooled cohort)")
    p.add_argument("--dry_run", action="store_true", help="write the Synapse plan (anonymous metadata) only")
    p.set_defaults(func=_cmd_fetch)
    p = sub.add_parser("mama-mia-convert", help="MAMA-MIA images + expert masks -> NIfTI, study table, mask manifest")
    p.add_argument("--table", required=True, help="clinical_and_imaging_info.xlsx, MOESM2 or a CSV export")
    p.add_argument("--images_root", required=True, help="Synapse images/ folder (<CASE>/<CASE>_000k.nii.gz)")
    p.add_argument("--masks_root", required=True, help="segmentations/expert (<CASE>.nii.gz)")
    p.add_argument("--out_root", required=True)
    p.add_argument("--metadata_file", default=None, help="Duke NBIA digest: Duke cases get their Study UID")
    p.add_argument("--collections", nargs="+", default=None, type=str.upper, choices=COLLECTIONS,
                   help=f"image collections to convert (default {' '.join(POOLED_IMAGE_COLLECTIONS)}; DUKE only with "
                        "--allow_duke_images)")
    p.add_argument("--allow_duke_images", action="store_true", help="convert DUKE images too (not used by the pooled cohort)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--axcodes", default="LPS", help="target nibabel axis codes or 'keep' (default LPS, as our converter)")
    p.add_argument("--mask_source", default="expert", choices=("expert", "automatic"))
    p.add_argument("--workers", type=int, default=1, help="cases converted side by side (processes)")
    p.set_defaults(func=_cmd_convert)
    p = sub.add_parser("mama-mia-box-check", help="Duke annotation boxes vs MAMA-MIA expert-mask boxes")
    p.add_argument("--table", required=True)
    p.add_argument("--annotation_boxes_file", required=True)
    p.add_argument("--output_dir", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--masks_root", help="expert masks <CASE>.nii.gz (Synapse or MAMA-MIA-Lite)")
    source.add_argument("--medvision_plan", help="MedVision benchmark_plan_detection_*.json.gz (no masks needed)")
    p.add_argument("--image_root", default=None,
                   help="our Duke NIfTI (<uid>.nii.gz + _conversion/): authoritative 'reference' grid; else 'fit'")
    p.add_argument("--filename_mapping", default=None, help="Breast-Cancer-MRI-filepath_filename-mapping.xlsx")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=_cmd_box_check)
    p = sub.add_parser("mama-mia-summary", help="aggregate inventory of the MAMA-MIA table (+ Duke overlap counts)")
    p.add_argument("--table", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metadata_file", default=None)
    p.add_argument("--clinical_features_file", default=None)
    p.add_argument("--annotation_boxes_file", default=None)
    p.set_defaults(func=_cmd_summary)


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone entry point (``python -m mribreast.prepare.mama_mia <subcommand>``), usable until
    :func:`add_parser` is wired into ``mribreast.prepare.cli``."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m mribreast.prepare.mama_mia")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
