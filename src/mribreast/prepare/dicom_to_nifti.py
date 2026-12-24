"""DICOM series -> ``<SeriesInstanceUID>.nii.gz`` with UID and geometry verification.

Replaces legacy ``mriBreastDuke/dataLoaders/transfer_dcm_to_nifti.py`` which
trusted the download directory name as the series UID, paired folders and
names with ``zip`` (misaligned when non-directories exist), wrote
``NIFTI_PATH + serie + '.nii.gz'`` without a path separator and checked no
geometry.  Here a series is written only after:

1. every DICOM file in the directory has ``SeriesInstanceUID == expected_uid``
   (and one ``StudyInstanceUID``, equal to ``expected_study_uid`` when given);
2. rows/columns, ``PixelSpacing`` and ``ImageOrientationPatient`` agree on all
   slices;
3. slice positions (``ImagePositionPatient`` projected on the slice normal) are
   unique and uniformly spaced, and all slices lie on one line along the
   normal (no gantry tilt / mixed stacks).

Voxel order and affine follow SimpleITK's ``ImageSeriesReader`` + ``WriteImage``
(the legacy converter): array axes ``(column, row, slice)`` with slices sorted
by position along the normal, NIfTI affine = LPS->RAS of the DICOM geometry.
``orientation="LPS"`` (Duke stage of ``prepare_external.slurm``) flips the axes to these codes: Duke scanners store
axial images in two in-plane directions, 180 degrees apart. No voxel moves in space. The sidecar keeps the flips
(``flipped_axes``), which the annotation boxes (DICOM rows and columns) need.
The ``nibabel`` backend (default) needs only ``pydicom`` + ``nibabel``; the
``sitk`` backend uses SimpleITK for pixel reading (legacy-identical) after the
same checks.  ``pydicom``/SimpleITK are imported lazily (``pip install .[prepare]``).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

BACKENDS = ("nibabel", "sitk")
SIDE_CAR_DIR = "_conversion"


class ConversionError(ValueError):
    """The series cannot be converted safely."""


class SeriesUidMismatch(ConversionError):
    """DICOM headers do not carry the expected SeriesInstanceUID."""


class GeometryError(ConversionError):
    """Inconsistent or ambiguous slice geometry."""


class VerificationError(ConversionError):
    """The NIfTI on disk does not reproduce its DICOM series."""


@dataclass
class SeriesGeometry:
    series_uid: str
    study_uid: str
    patient_id: str
    shape: tuple[int, int, int]                 # (columns, rows, slices) = NIfTI voxel axes
    spacing: tuple[float, float, float]         # (column spacing, row spacing, slice spacing) mm
    affine: list[list[float]]                   # voxel -> RAS mm
    orientation: str                            # nibabel axis codes, e.g. "LPS"
    files: list[str] = field(default_factory=list)   # sorted by slice position
    instance_numbers: list[int | None] = field(default_factory=list)   # InstanceNumber, same order as files
    rescale: bool = False
    dtype: str = ""
    acquisition_time_s: float | None = None     # series start (s after midnight; phases.series_start_time)
    time_source: str = ""                       # DICOM tag it came from (pooled phase selection by time)
    flipped_axes: list[int] = field(default_factory=list)   # array axes reversed against (column, row, slice)


def _require_pydicom():
    try:
        import pydicom  # noqa: F401
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError("DICOM conversion needs pydicom: pip install 'mribreast[prepare]'") from error
    return pydicom


def _read_headers(series_dir: Path) -> list[tuple[Path, Any]]:
    pydicom = _require_pydicom()
    from pydicom.errors import InvalidDicomError

    headers = []
    for path in sorted(p for p in series_dir.rglob("*") if p.is_file() and not p.name.startswith(".")):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except (InvalidDicomError, IsADirectoryError):
            continue
        if "PixelData" not in ds and getattr(ds, "Rows", None) is None:
            continue
        headers.append((path, ds))
    return headers


def _floats(value: Any, n: int, name: str, path: Path) -> np.ndarray:
    try:
        arr = np.asarray([float(v) for v in value], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise GeometryError(f"{path.name}: unreadable {name}") from error
    if arr.shape != (n,):
        raise GeometryError(f"{path.name}: {name} must have {n} values")
    return arr


def inspect_series(series_dir: str | os.PathLike, expected_uid: str, *, expected_study_uid: str | None = None,
                   orientation_atol: float = 1e-4, spacing_rtol: float = 1e-2, position_atol: float = 1e-2,
                   orientation: str | None = None) -> SeriesGeometry:
    """Verify UID + geometry from headers only (no pixel data) and return the sorted geometry, flipped to the axis
    codes ``orientation`` when given (``files`` and ``instance_numbers`` then follow the flipped slice axis)."""
    series_dir = Path(series_dir)
    headers = _read_headers(series_dir)
    if not headers:
        raise ConversionError(f"{series_dir}: no DICOM image files")
    uids = {str(ds.SeriesInstanceUID) for _, ds in headers}
    if uids != {str(expected_uid)}:
        raise SeriesUidMismatch(f"{series_dir}: expected SeriesInstanceUID {expected_uid}, headers carry {sorted(uids)}")
    studies = {str(getattr(ds, "StudyInstanceUID", "")) for _, ds in headers}
    if len(studies) != 1:
        raise ConversionError(f"{series_dir}: several StudyInstanceUIDs {sorted(studies)}")
    study_uid = studies.pop()
    if expected_study_uid is not None and study_uid != str(expected_study_uid):
        raise ConversionError(f"{series_dir}: StudyInstanceUID {study_uid} != expected {expected_study_uid}")
    first_path, first = headers[0]
    rows, cols = int(first.Rows), int(first.Columns)
    pixel_spacing = _floats(first.PixelSpacing, 2, "PixelSpacing", first_path)
    iop = _floats(first.ImageOrientationPatient, 6, "ImageOrientationPatient", first_path)
    row_dir, col_dir = iop[:3], iop[3:]        # row_dir: direction of increasing column index
    normal = np.cross(row_dir, col_dir)
    if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-3):
        raise GeometryError(f"{first_path.name}: ImageOrientationPatient is not orthonormal")
    positions = []
    for path, ds in headers:
        if int(ds.Rows) != rows or int(ds.Columns) != cols:
            raise GeometryError(f"{path.name}: matrix {ds.Rows}x{ds.Columns} differs from {rows}x{cols}")
        if not np.allclose(_floats(ds.PixelSpacing, 2, "PixelSpacing", path), pixel_spacing, rtol=1e-4, atol=1e-5):
            raise GeometryError(f"{path.name}: PixelSpacing differs within the series")
        if not np.allclose(_floats(ds.ImageOrientationPatient, 6, "ImageOrientationPatient", path), iop,
                           atol=orientation_atol):
            raise GeometryError(f"{path.name}: ImageOrientationPatient differs within the series")
        positions.append(_floats(ds.ImagePositionPatient, 3, "ImagePositionPatient", path))
    positions_arr = np.vstack(positions)
    distance = positions_arr @ normal
    order = np.argsort(distance, kind="stable")
    distance, positions_arr = distance[order], positions_arr[order]
    files = [str(headers[i][0]) for i in order]
    if len(files) > 1:
        steps = np.diff(distance)
        if np.any(steps <= position_atol):
            raise GeometryError(f"{series_dir}: duplicate slice positions (multi-phase or repeated slices)")
        step = float(np.median(steps))
        if np.max(np.abs(steps - step)) > max(position_atol, spacing_rtol * step):
            raise GeometryError(f"{series_dir}: non-uniform slice spacing {steps.min():.4f}..{steps.max():.4f} mm")
        in_plane = positions_arr - np.outer(distance - distance[0], normal) - positions_arr[0]
        if np.max(np.linalg.norm(in_plane, axis=1)) > max(position_atol, 0.05 * step):
            raise GeometryError(f"{series_dir}: slices are not stacked along the normal (tilt / mixed stacks)")
    else:
        step = float(getattr(first, "SliceThickness", 1.0) or 1.0)
    lps = np.eye(4)
    lps[:3, 0] = row_dir * pixel_spacing[1]
    lps[:3, 1] = col_dir * pixel_spacing[0]
    lps[:3, 2] = normal * step
    lps[:3, 3] = positions_arr[0]
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps
    import nibabel as nib

    from mribreast.prepare.phases import series_start_time

    start, time_tag = series_start_time(headers)
    instances = [getattr(headers[i][1], "InstanceNumber", None) for i in order]
    slopes = {float(getattr(ds, "RescaleSlope", 1) or 1) for _, ds in headers}
    intercepts = {float(getattr(ds, "RescaleIntercept", 0) or 0) for _, ds in headers}
    geometry = SeriesGeometry(
        series_uid=str(expected_uid), study_uid=study_uid, patient_id=str(getattr(first, "PatientID", "")),
        shape=(cols, rows, len(files)), spacing=(float(pixel_spacing[1]), float(pixel_spacing[0]), step),
        affine=ras.tolist(), orientation="".join(nib.aff2axcodes(ras)), files=files,
        instance_numbers=[None if v is None else int(v) for v in instances],
        rescale=slopes != {1.0} or intercepts != {0.0}, acquisition_time_s=start, time_source=time_tag)
    return geometry if orientation is None else _flip_to(geometry, orientation)


def _flip_to(geometry: SeriesGeometry, target: str) -> SeriesGeometry:
    """Reverse axes until the codes are ``target``; :class:`GeometryError` when axes would have to be swapped."""
    opposite = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    codes = geometry.orientation
    if len(target) != 3 or any(t not in (c, opposite[c]) for c, t in zip(codes, target)):
        raise GeometryError(f"{geometry.series_uid}: orientation {codes} needs an axis swap to become {target}; "
                            "only flips are supported (axial series)")
    affine = np.asarray(geometry.affine)
    geometry.flipped_axes = [a for a in range(3) if codes[a] != target[a]]
    for a in geometry.flipped_axes:
        affine[:3, 3] += affine[:3, a] * (geometry.shape[a] - 1)
        affine[:3, a] *= -1
    if 2 in geometry.flipped_axes:
        geometry.files, geometry.instance_numbers = geometry.files[::-1], geometry.instance_numbers[::-1]
    geometry.affine, geometry.orientation = affine.tolist(), target
    return geometry


def _read_volume(series_dir: Path, geometry: SeriesGeometry, backend: str) -> np.ndarray:
    """Pixels on the axes of ``geometry``."""
    if backend == "nibabel":          # reads the files in the (possibly reversed) order of geometry.files
        return np.flip(_volume_nibabel(geometry), [a for a in geometry.flipped_axes if a != 2])
    return np.flip(_volume_sitk(series_dir, geometry), geometry.flipped_axes)


def _volume_nibabel(geometry: SeriesGeometry) -> np.ndarray:
    pydicom = _require_pydicom()
    slices = []
    for path in geometry.files:
        ds = pydicom.dcmread(path)
        pixels = ds.pixel_array
        if geometry.rescale:
            pixels = pixels.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1) or 1) \
                + float(getattr(ds, "RescaleIntercept", 0) or 0)
        slices.append(np.asarray(pixels).T)          # (rows, cols) -> (cols, rows)
    return np.stack(slices, axis=2)


def _volume_sitk(series_dir: Path, geometry: SeriesGeometry) -> np.ndarray:
    try:
        import SimpleITK as sitk
    except ImportError as error:  # pragma: no cover
        raise ImportError("backend='sitk' needs SimpleITK: pip install 'mribreast[prepare]'") from error
    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(str(series_dir), geometry.series_uid, recursive=True)
    if len(names) != len(geometry.files):
        raise GeometryError(f"{series_dir}: GDCM found {len(names)} files, headers {len(geometry.files)}")
    reader.SetFileNames(names)
    image = reader.Execute()
    array = sitk.GetArrayFromImage(image)            # (slices, rows, cols)
    return np.transpose(array, (2, 1, 0))


def _write_sidecar(sidecar: Path, geometry, backend: str, reconstructed: bool = False) -> None:
    """``_conversion/<uid>.json``: geometry + ``files`` and ``instance_numbers`` in array slice order (atomic)."""
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    info = asdict(geometry)
    info["files"] = [Path(f).name for f in info["files"]]
    info["backend"] = backend
    if reconstructed:
        info["reconstructed_from_headers"] = True
    tmp = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, sidecar)


def _sidecar_complete(sidecar: Path) -> bool:
    """Sidecar present and written by a converter that records ``acquisition_time_s`` (the value may be null) and
    ``instance_numbers`` (the slice order of annotation boxes)."""
    try:
        return {"acquisition_time_s", "instance_numbers"} <= set(json.loads(sidecar.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return False


def convert_series(series_dir: str | os.PathLike, expected_uid: str, output_root: str | os.PathLike, *,
                   expected_study_uid: str | None = None, backend: str = "nibabel", overwrite: bool = False,
                   write_sidecar: bool = True, orientation: str | None = None) -> dict[str, Any]:
    """Verify and convert one series directory. Returns a report row (status ``converted``/``skipped_existing``).

    An existing NIfTI with other axis codes than ``orientation`` is an error, not a skip: it is never overwritten
    without ``overwrite``."""
    import nibabel as nib

    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    series_dir, output_root = Path(series_dir), Path(output_root)
    target = output_root / f"{expected_uid}.nii.gz"
    sidecar = output_root / SIDE_CAR_DIR / f"{expected_uid}.json"
    if target.exists() and not overwrite:
        stored = nib.load(str(target)).affine if orientation is not None or not _sidecar_complete(sidecar) else None
        if orientation is not None and "".join(nib.aff2axcodes(stored)) != orientation:
            raise ConversionError(f"{target} exists with axes {''.join(nib.aff2axcodes(stored))}, not {orientation}: "
                                  "an older conversion; use another image_root or --overwrite")
        if write_sidecar and not _sidecar_complete(sidecar):
            # NIfTI from an earlier run without its sidecar (or a sidecar without the acquisition time): annotation
            # boxes need the DICOM file order (box_convention=tcia) and the pooled phase selection the series time,
            # which the headers give without reconverting the pixels.
            try:
                geometry = inspect_series(series_dir, expected_uid, expected_study_uid=expected_study_uid,
                                          orientation=orientation)
                if not np.allclose(stored, np.asarray(geometry.affine), atol=1e-3):
                    raise ConversionError(f"{target}: affine differs from the DICOM geometry; no sidecar written")
            except ConversionError:
                if not sidecar.exists():
                    raise
                geometry = None          # keep the older sidecar (file order intact); the series has no time
            if geometry is not None:
                _write_sidecar(sidecar, geometry, backend, reconstructed=True)
        return {"series_uid": expected_uid, "status": "skipped_existing", "output": str(target), "error": ""}
    geometry = inspect_series(series_dir, expected_uid, expected_study_uid=expected_study_uid, orientation=orientation)
    volume = _read_volume(series_dir, geometry, backend)
    if tuple(volume.shape) != geometry.shape:
        raise GeometryError(f"{series_dir}: pixel volume {volume.shape} != header geometry {geometry.shape}")
    image = nib.Nifti1Image(volume, np.asarray(geometry.affine))
    image.header.set_xyzt_units("mm")
    geometry.dtype = str(volume.dtype)
    output_root.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{expected_uid}.", suffix=".nii.gz", dir=output_root)
    os.close(fd)
    try:
        nib.save(image, tmp)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    if write_sidecar:
        _write_sidecar(sidecar, geometry, backend)
    return {"series_uid": expected_uid, "status": "converted", "output": str(target), "error": "",
            "shape": " ".join(map(str, geometry.shape)), "spacing": " ".join(f"{v:.6g}" for v in geometry.spacing),
            "orientation": geometry.orientation, "study_uid": geometry.study_uid}


def verify_series(series_dir: str | os.PathLike, expected_uid: str, output_root: str | os.PathLike, *,
                  backend: str = "nibabel", orientation: str | None = None) -> None:
    """Read the published NIfTI back from disk and compare it with the DICOM series, voxel by voxel.

    Also requires the download marker (its file count = the DICOM slices read now) and a sidecar with the same slice
    order. Records ``verified_bytes`` (NIfTI size) in the sidecar, which is what :func:`is_verified` checks later.
    Raises :class:`VerificationError` and changes nothing otherwise.
    """
    import nibabel as nib

    from mribreast.prepare.nbia import COMPLETE_MARKER

    series_dir, output_root = Path(series_dir), Path(output_root)
    target = output_root / f"{expected_uid}.nii.gz"
    sidecar = output_root / SIDE_CAR_DIR / f"{expected_uid}.json"
    try:
        marker = json.loads((series_dir / COMPLETE_MARKER).read_text(encoding="utf-8"))
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise VerificationError(f"{expected_uid}: unreadable download marker or sidecar: {error}") from error
    geometry = inspect_series(series_dir, expected_uid, orientation=orientation)
    if str(marker.get("series_uid")) != str(expected_uid) or marker.get("files") != len(geometry.files):
        raise VerificationError(f"{expected_uid}: {len(geometry.files)} DICOM slices, download marker says "
                                f"{marker.get('files')} files of {marker.get('series_uid')}")
    if info.get("files") != [Path(f).name for f in geometry.files] or "acquisition_time_s" not in info \
            or info.get("flipped_axes", []) != geometry.flipped_axes:
        raise VerificationError(f"{expected_uid}: the sidecar does not hold the slice order of the DICOM series")
    volume = _read_volume(series_dir, geometry, backend)
    try:
        image = nib.load(str(target))
        stored = np.asanyarray(image.dataobj)            # reads the whole file, so the gzip checksum is verified too
    except Exception as error:  # noqa: BLE001 - any unreadable file must keep its DICOM
        raise VerificationError(f"{target}: unreadable: {type(error).__name__}: {error}") from error
    if not np.allclose(image.affine, np.asarray(geometry.affine), atol=1e-3):
        raise VerificationError(f"{target}: affine differs from the DICOM geometry")
    if stored.shape != volume.shape or not np.array_equal(stored, volume):
        raise VerificationError(f"{target}: voxels differ from the DICOM series")
    info["instance_numbers"] = geometry.instance_numbers      # must survive the deletion of the DICOM
    info["verified_bytes"] = target.stat().st_size
    tmp = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, sidecar)


def is_verified(output_root: str | os.PathLike, uid: str) -> bool:
    """NIfTI present, unchanged in size since :func:`verify_series` compared it with its DICOM series."""
    output_root = Path(output_root)
    try:
        info = json.loads((output_root / SIDE_CAR_DIR / f"{uid}.json").read_text(encoding="utf-8"))
        return info.get("verified_bytes") == (output_root / f"{uid}.nii.gz").stat().st_size
    except (OSError, ValueError):
        return False


REMOVING = ".removing-"      # hidden: neither a series directory nor a finished download


def _remove_series(series_dir: Path, uid: str, output_root: Path) -> None:
    """Delete one downloaded series; only a real ``<download_root>/<uid>`` directory whose NIfTI is verified."""
    if series_dir.is_symlink() or series_dir.name != uid or not is_verified(output_root, uid):
        raise VerificationError(f"{series_dir}: not removed (link, other name, or unverified NIfTI)")
    trash = series_dir.with_name(REMOVING + uid)
    if trash.exists():
        shutil.rmtree(trash)
    os.replace(series_dir, trash)      # an interrupted removal never looks like a complete download
    shutil.rmtree(trash)


def _convert_one(job: tuple[str, str, str, str, bool, str | None, bool]) -> dict[str, Any]:
    """One series of :func:`convert_tree` (also in a worker process): its report row; errors never leave this function."""
    directory, uid, output_root, backend, overwrite, orientation, purge_verified = job
    try:
        row = convert_series(directory, uid, output_root, backend=backend, overwrite=overwrite, orientation=orientation)
        if purge_verified:
            try:
                verify_series(directory, uid, output_root, backend=backend, orientation=orientation)
                _remove_series(Path(directory), uid, Path(output_root))
            except (ConversionError, OSError) as error:
                row.update(status="verify_failed", error=f"{type(error).__name__}: {error}")
        return row
    except SeriesUidMismatch as error:
        status, text = "uid_mismatch", str(error)
    except GeometryError as error:
        status, text = "geometry_error", str(error)
    except ConversionError as error:
        status, text = "failed", str(error)
    except Exception as error:  # noqa: BLE001 - one unreadable series must not stop the others
        status, text = "failed", f"{type(error).__name__}: {error}"
    return {"series_uid": uid, "status": status, "output": "", "error": text}


def convert_tree(download_root: str | os.PathLike, output_root: str | os.PathLike, *,
                 expected: Iterable[tuple[str, str]] | None = None, backend: str = "nibabel",
                 overwrite: bool = False, purge_verified: bool = False,
                 orientation: str | None = None, workers: int = 1) -> list[dict[str, Any]]:
    """Convert every series directory below ``download_root``.

    ``expected`` yields ``(directory name, SeriesInstanceUID)``; by default the
    directory name is the expected UID (layout written by :mod:`.nbia` and by
    ``tcia_utils``).  Failures are reported per series and never published.
    ``purge_verified`` deletes the DICOM of each series after :func:`verify_series` passed; a series that fails
    (status ``verify_failed``) keeps its DICOM. ``workers`` processes convert series side by side; the result is the same.
    """
    download_root = Path(download_root)
    if purge_verified and download_root.is_dir():
        for left in download_root.glob(f"{REMOVING}*"):          # an earlier removal was interrupted
            if is_verified(output_root, left.name[len(REMOVING):]) and not left.is_symlink():
                shutil.rmtree(left)
    pairs: Sequence[tuple[str, str]] = list(expected) if expected is not None else [
        (p.name, p.name) for p in sorted(download_root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    jobs = [(str(download_root / directory), uid, str(output_root), backend, overwrite, orientation, purge_verified)
            for directory, uid in pairs]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            return list(pool.map(_convert_one, jobs))          # rows in the order of the series, as with one process
    return [_convert_one(job) for job in jobs]


def merge_report(previous: Iterable[dict[str, Any]], report: Sequence[dict[str, Any]],
                 output_root: str | os.PathLike) -> list[dict[str, Any]]:
    """Report over all batches: this run's rows, earlier rows of other series, and verified series without a row (a
    job that was killed before it wrote its report)."""
    output_root = Path(output_root)
    rows = {str(r["series_uid"]): r for r in previous}
    rows.update({str(r["series_uid"]): r for r in report})
    for sidecar in sorted((output_root / SIDE_CAR_DIR).glob("[!.]*.json")):
        uid = sidecar.name[: -len(".json")]
        if rows.get(uid, {}).get("status") not in ("converted", "skipped_existing") and is_verified(output_root, uid):
            rows[uid] = {"series_uid": uid, "status": "converted", "output": str(output_root / f"{uid}.nii.gz"),
                         "error": ""}
    return list(rows.values())
