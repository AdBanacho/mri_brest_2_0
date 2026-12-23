"""The crop warm-up of the pooled runs (``configs/pooled/submit.sh``): what one ``prepare`` builds is enough for the runs
that share it, and its manifest carries the name by which ``submit.sh`` finds it."""

from __future__ import annotations

from pathlib import Path

import pytest

from mribreast import cli
from mribreast.config import schema
from tests.pooled_world import world_cfg, write_world

HEADS = ("er_pos", "her2_pos", "hr_pos", "pcr_pooled", "pr_pos", "subtype4_hr", "tn_hr")     # base.conf HEADS


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("pooled_warmup"))


def _prepare(world, root: Path, target: str, **overrides) -> dict[str, int]:
    heads = overrides.pop("multitask_targets", ",".join(h for h in HEADS if h != target))
    cfg = world_cfg(world, target=target, multitask_targets=heads or None, prepared_root=str(root / "prepared"),
                    checkpoint_root=str(root / "warmup"), num_workers="2",
                    tcga_cohort_file=None, **overrides)     # base.conf: only the final models name TCGA
    argv = []
    for f in schema.fields_for_stage("prepare"):
        value = schema.format_value(f, cfg[f.key]) if f.key in cfg else ""
        if value != "":
            argv += [f"--{f.key}", value]
    assert cli.main(["prepare", *argv]) == 0
    return {p.name: p.stat().st_mtime_ns for p in (root / "prepared" / "dce4").rglob("*.npz")}


def test_one_warm_up_serves_every_run_with_the_same_crops(world, tmp_path):
    first = _prepare(world, tmp_path, "pcr_pooled", experiment_id="warm_0123456789ab")
    assert first
    # the exact text submit.sh searches for
    manifests = list((tmp_path / "warmup" / "_prepare").glob("*/prepare_manifest.json"))
    assert len(manifests) == 1 and '"experiment_id": "warm_0123456789ab"' in manifests[0].read_text()
    # other main target; gate run (one head, some collections): nothing is built or rewritten
    assert _prepare(world, tmp_path, "tn_hr") == first
    assert _prepare(world, tmp_path, "hr_pos", multitask_targets="", split_scheme="per_run", num_folds="2",
                    collection_filter="DUKE,UCSF_SAGITTAL") == first
    # other geometry: other crops
    assert len(_prepare(world, tmp_path, "tn_hr", crop_spacing="1.0")) == 2 * len(first)
