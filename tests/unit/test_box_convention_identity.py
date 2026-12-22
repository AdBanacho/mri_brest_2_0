"""box_convention (2026-12-22): corrected box reading gets new train_ids, everything else keeps its id."""

from __future__ import annotations

from mribreast.config import schema


def _tid(**values):
    return schema.train_id(schema.resolve("train", {k: str(v) for k, v in values.items()}))


def test_runs_without_boxes_keep_their_train_id():
    assert schema.resolve("train")["box_convention"] == "tcia"
    base = _tid()
    assert "box_convention" not in schema.train_identity(schema.resolve("train"))
    assert _tid(box_convention="legacy") == base


def test_box_runs_get_new_ids_and_legacy_reproduces_v1():
    for boxes in ({"use_annotation_boxes": "true"}, {"box_mode": "roi_crop", "annotation_boxes_file": "b"}):
        corrected = schema.train_identity(schema.resolve("train", boxes))
        legacy = schema.train_identity(schema.resolve("train", {**boxes, "box_convention": "legacy"}))
        assert corrected["box_convention"] == "tcia" and "box_convention" not in legacy
        assert _tid(**boxes) != _tid(**boxes, box_convention="legacy")
