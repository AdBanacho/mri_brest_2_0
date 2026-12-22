"""Every shipped Oncotype configuration keeps its train_id/eval_id (multi-target stage 1 must not move them).

``tests/fixtures/shipped_ids_pre_targets.json`` was generated BEFORE the ``target``/``split_scheme`` fields, the
predictor policy v2 and the target-aware LabelDefinition existed: ``{"<config>#<task>": [train_id, eval_id]}`` for
every validate task of experiment.conf, configs/*.conf, configs/campaign/*.conf and configs/smoke/*.conf, with fixed
fake fingerprints. The controller builds the argv (as on Helios), Python computes the ids. Never re-pin this file
to make a change pass: a different id means finished trainings would be redone.
"""

from __future__ import annotations

import json

import pytest

from mribreast.config import schema
from tests.slurm.bashenv import BASH, ROOT
from tests.unit.test_controller_cli_parity import local_dry_run, split_argv

pytestmark = [pytest.mark.bash, pytest.mark.skipif(BASH is None, reason="bash (>= 4.3) not available")]

PINNED = json.loads((ROOT / "tests" / "fixtures" / "shipped_ids_pre_targets.json").read_text(encoding="utf-8"))
FPS = {f.key: f"fp:{f.key}" for f in schema.FIELDS.values() if f.section == "path" and f.identity}
CONFIGS = sorted({key.split("#")[0] for key in PINNED})


@pytest.mark.parametrize("config", CONFIGS)
def test_shipped_ids_are_unchanged(config: str) -> None:
    expected = {k: v for k, v in PINNED.items() if k.split("#")[0] == config}
    got = {}
    for i, argv in enumerate(local_dry_run("validate", ROOT / config)):
        _, _, tail = split_argv(argv)
        cfg = schema.resolve("validate", vars(schema.build_parser("validate").parse_args(tail)))
        assert cfg["target"] == "oncotype" and cfg["split_scheme"] == "per_run"
        got[f"{config}#{i}"] = [schema.train_id(cfg, FPS), schema.eval_id(cfg)]
    assert got == expected
