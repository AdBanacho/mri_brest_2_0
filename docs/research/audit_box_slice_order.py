"""Audit the Duke annotation-box slice convention on real DICOM downloads (read-only, headers only).

Usage (cluster, project env with .[prepare]):
    python audit_box_slice_order.py DOWNLOAD_ROOT ANNOTATION_BOXES.xlsx [OUT.csv]

DOWNLOAD_ROOT holds one directory per SeriesInstanceUID (the layout written by `prepare-data`/NBIA).
For every series it compares, against slice position along the normal (the order our converter and
SimpleITK use for array axis 2):
  * the number after the hyphen in the file name (TCIA: "1-050.dcm" = slice 50), when names have it;
  * InstanceNumber.
Each is classified ascending / descending / mixed / n/a. TCIA says Start/End Slice follow the file
numbers, and a series whose file 1 is the highest slice must be flipped (Start = M - B + 1).

It then reports, per patient with a box, how far the slice range used today (0-based index, no flip)
is from the TCIA-convention range, and whether the two still overlap. Prints a summary; writes a
per-series CSV if OUT.csv is given. Writes nothing else.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

NAME = re.compile(r"^\d+-(\d+)\.dcm$", re.IGNORECASE)


def order(values, positions):
    if any(v is None for v in values):
        return "n/a"
    ranked = [v for _, v in sorted(zip(positions, values))]
    if all(a < b for a, b in zip(ranked, ranked[1:])):
        return "ascending"
    if all(a > b for a, b in zip(ranked, ranked[1:])):
        return "descending"
    return "mixed"


def inspect(series_dir):
    rows = []
    for path in sorted(p for p in series_dir.iterdir() if p.is_file() and not p.name.startswith(".")):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:
            continue
        iop = np.array([float(v) for v in ds.ImageOrientationPatient])
        normal = np.cross(iop[:3], iop[3:])
        m = NAME.match(path.name)
        rows.append((float(np.dot([float(v) for v in ds.ImagePositionPatient], normal)),
                     int(m.group(1)) if m else None,
                     int(ds.InstanceNumber) if getattr(ds, "InstanceNumber", None) is not None else None,
                     str(ds.PatientID)))
    if not rows:
        return None
    positions, names, instances, patients = zip(*rows)
    sorted_names = [n for _, n in sorted(zip(positions, names))] if None not in names else None
    return {"series_uid": series_dir.name, "patient_id": patients[0], "slices": len(rows),
            "file_number_order": order(names, positions), "instance_number_order": order(instances, positions),
            "min_file_number": min(names) if None not in names else None, "sorted_file_numbers": sorted_names}


def main(download_root, boxes_path, out=None):
    series = [r for r in (inspect(d) for d in sorted(Path(download_root).iterdir()) if d.is_dir()) if r]
    frame = pd.DataFrame(series)
    print(f"series inspected: {len(frame)}")
    for col in ("file_number_order", "instance_number_order"):
        print(f"  {col}: {dict(Counter(frame[col]))}")
    print(f"  smallest file number per series: {dict(Counter(frame['min_file_number']))}")
    per_patient = frame.groupby("patient_id")["file_number_order"].agg(lambda s: "|".join(sorted(set(s))))
    print(f"  patients by file-number order (all their series): {dict(Counter(per_patient))}")

    boxes = pd.read_excel(boxes_path, sheet_name="Sheet1") if str(boxes_path).endswith("xlsx") else pd.read_csv(boxes_path)
    shifts, disjoint, checked = Counter(), 0, 0
    for _, box in boxes.iterrows():
        rows = frame[frame["patient_id"] == box["Patient ID"]]
        if rows.empty or rows.iloc[0]["sorted_file_numbers"] is None:
            continue
        numbers = rows.iloc[0]["sorted_file_numbers"]                 # file number at each array index
        index_of = {n: i for i, n in enumerate(numbers)}
        a, b = int(box["Start Slice"]), int(box["End Slice"])
        if a not in index_of or b not in index_of:
            continue
        today = (a, b)                                                # used as 0-based array indices
        tcia = tuple(sorted((index_of[a], index_of[b])))              # array indices of files a..b
        checked += 1
        shifts[today[0] - tcia[0]] += 1
        disjoint += today[1] < tcia[0] or tcia[1] < today[0]
    print(f"\npatients with a box and parsable file names: {checked}")
    print(f"  start-index shift today vs TCIA convention (slices): {dict(sorted(shifts.items()))}")
    print(f"  boxes whose slice range does not overlap the TCIA range at all: {disjoint}")
    if out:
        frame.drop(columns=["sorted_file_numbers"]).to_csv(out, index=False)
        print(f"per-series table: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
