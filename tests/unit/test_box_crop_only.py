"""Contract: with ``box_mode=roi_crop`` the image branch sees ONLY the annotation box plus its margin.

Complements ``test_box_modes.py`` (exact content at margin 0, crop coordinates at margin 1) with the
properties the multi-target design relies on (docs/research/multi-target-design.md, TC-I01..TC-I05):

* no voxel outside ``box ± ceil(margin * extent)`` can influence the network input, for any margin and
  for up- and down-sampling resizes;
* the margin ring really is included (a crop with margin > 0 is not just the box);
* a study without an eligible box never silently falls back to the full image under the default policy.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mribreast.contracts import PATIENT_ID, SERIES_UIDS, STUDY_ID
from mribreast.imaging.annotations import AnnotationBoxes
from mribreast.imaging.boxes import BoxInput, expand_box
from mribreast.imaging.boxes.policies import BoxPolicyError, decide_boxes
from mribreast.imaging.boxes.roi_crop import build_roi_crop

NATIVE_SHAPE = (40, 32, 20)
BOX = ((12, 9, 6), (22, 17, 11))      # extent (10, 8, 5), away from every edge
EDGE_BOX = ((0, 25, 15), (6, 32, 20))  # touches the low edge of axis 0 and the high edges of axes 1, 2


class S:
    """Minimal stand-in for the ImagingSettings fields ``build_roi_crop`` reads."""

    def __init__(self, target_size, box_margin):
        self.target_size, self.box_margin = tuple(target_size), float(box_margin)


def _ctx(native: np.ndarray, box) -> BoxInput:
    target = np.full((native.shape[0], 4, 4, 4), np.nan, dtype=np.float32)   # never allowed to leak through
    return BoxInput(target=target, native=lambda: native, box=box, source_shape=native.shape[1:], study_id="s1")


def _expanded_mask(box, margin) -> np.ndarray:
    starts, ends = expand_box(box, NATIVE_SHAPE, margin)
    mask = np.zeros(NATIVE_SHAPE, dtype=bool)
    mask[tuple(slice(a, b) for a, b in zip(starts, ends))] = True
    return mask


@pytest.mark.parametrize("box", [BOX, EDGE_BOX], ids=["interior", "edge"])
@pytest.mark.parametrize("margin", [0.0, 0.1, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("target_size", [(8, 8, 4), (32, 32, 16), (7, 13, 3)], ids=["down", "up", "odd"])
def test_roi_crop_uses_no_voxel_outside_box_plus_margin(box, margin, target_size):
    """Everything outside the expanded box is NaN; any leak (crop too big, wrong axis, full-image fallback,
    resize reading outside the crop) would put a NaN into the network input."""
    inside = _expanded_mask(box, margin)
    rng = np.random.default_rng(0)
    native = np.where(inside, rng.normal(size=NATIVE_SHAPE), np.nan).astype(np.float32)[None].repeat(2, axis=0)
    log: list = []
    out = build_roi_crop(_ctx(native, box), S(target_size, margin), log)
    assert out.shape == (2, *target_size)
    assert np.isfinite(out).all(), "a voxel outside box + margin reached the network input"
    entry = next(e for e in log if e["op"] == "box_roi_crop")
    assert entry["margin"] == margin and entry["box"] == [list(box[0]), list(box[1])]


@pytest.mark.parametrize("box", [BOX, EDGE_BOX], ids=["interior", "edge"])
@pytest.mark.parametrize("margin", [0.0, 0.1, 0.25, 0.5, 1.0])
def test_roi_crop_region_is_box_expanded_by_ceil_margin_and_clipped(box, margin):
    log: list = []
    native = np.zeros((1, *NATIVE_SHAPE), dtype=np.float32)
    build_roi_crop(_ctx(native, box), S((8, 8, 4), margin), log)
    crop = next(e for e in log if e["op"] == "box_roi_crop")["crop"]
    for axis, size in enumerate(NATIVE_SHAPE):
        lo, hi = box[0][axis], box[1][axis]
        pad = math.ceil(margin * (hi - lo))
        assert crop[0][axis] == max(0, lo - pad)
        assert crop[1][axis] == min(size, hi + pad)
        # the lesion box itself is always fully inside the crop
        assert crop[0][axis] <= lo and hi <= crop[1][axis]


@pytest.mark.parametrize("margin", [0.1, 0.25, 0.5])
def test_roi_crop_margin_ring_is_part_of_the_input(margin):
    """Box interior = 0, margin ring = 1, outside = NaN: the ring must reach the input (margin is real
    context, not a no-op) and nothing outside it may."""
    ring = _expanded_mask(BOX, margin) & ~_expanded_mask(BOX, 0.0)
    assert ring.any()
    native = np.where(_expanded_mask(BOX, margin), ring.astype(np.float32), np.nan)[None].astype(np.float32)
    starts, ends = expand_box(BOX, NATIVE_SHAPE, margin)
    extent = tuple(b - a for a, b in zip(starts, ends))
    out = build_roi_crop(_ctx(native, BOX), S(extent, margin))      # identity resize: exact voxels
    assert np.isfinite(out).all()
    assert int(out.sum()) == int(ring.sum())                         # every ring voxel, nothing else
    zero_margin = build_roi_crop(_ctx(native, BOX), S(tuple(b - a for a, b in zip(*BOX)), 0.0))
    assert float(zero_margin.sum()) == 0.0                           # margin 0 = box interior only


def test_missing_box_never_falls_back_to_full_image_by_default(tmp_path):
    """box_missing_policy=error (the default in fields.tsv) refuses a study without a box instead of
    feeding its full volume, so 'roi_crop' runs contain only box crops."""
    frame = pd.DataFrame({PATIENT_ID: ["Breast_MRI_001"], STUDY_ID: ["1.2.3"], SERIES_UIDS: [("1.2.3.4",)]})
    with pytest.raises(BoxPolicyError, match="missing_box"):
        decide_boxes(frame, AnnotationBoxes(), tmp_path, policy="error", box_mode="roi_crop")


def test_default_box_missing_policy_is_error():
    from mribreast.config.schema import load_fields

    fields = load_fields()
    assert fields["box_missing_policy"].default == "error"
    assert float(fields["box_margin"].default) > 0.0, "default roi_crop must include a context margin"
