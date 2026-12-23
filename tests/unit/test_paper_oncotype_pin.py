"""``paper`` without ``--study`` (the Oncotype manuscript) stays byte-identical (pooled design section 6b).

Hand-written evaluation directories (no training), so nothing but ``reporting`` decides the bytes. The pin was taken
from the code before the pooled studies were added. Regenerate only for a deliberate change of the Oncotype output:
``PYTHONPATH=src python -m tests.unit.test_paper_oncotype_pin``."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mribreast import cli

PIN = Path(__file__).resolve().parents[1] / "fixtures" / "paper_oncotype_pin.json"
LABEL = {"scheme": "oncotype_binary_18", "cutoffs": [18.0], "class_names": ["low_<=18", "high_>18"], "positive_class": 1,
         "rule": "label = number of cutoffs strictly below score (score <= cutoff[i] -> i)"}


def write_oncotype_root(root: Path) -> None:
    rng = np.random.default_rng(7)
    n = 90
    y = np.arange(n) % 3 == 0
    ids = [f"Breast_MRI_{i:03d}" for i in range(n)]
    for name, alpha, shift in (("tr-aaa", 0.5, 0.6), ("tr-aaa", 0.25, 0.6), ("tr-bbb", 0.5, 0.2)):
        gen = np.random.default_rng(11 if name == "tr-aaa" else 12)
        image = 1 / (1 + np.exp(-(shift * y + gen.normal(size=n) - 0.5)))
        tabular = 1 / (1 + np.exp(-(0.8 * y + gen.normal(size=n) - 0.5)))
        rows = []
        for branch, p in (("image", image), ("tabular", tabular), ("fusion", alpha * image + (1 - alpha) * tabular)):
            p = np.round(p, 6)
            rows.append(pd.DataFrame({"fold": np.arange(n) % 2 + 1, "patient_id": ids, "study_id": [f"s{i}" for i in ids],
                                      "label": y.astype(int), "branch": branch, "split": "outer_eval", "prob_0": 1 - p,
                                      "prob_1": p, "decision": (p >= 0.5).astype(int)}))
        out = root / "val" / name / f"ev-a{alpha:g}"
        out.mkdir(parents=True)
        frame = pd.concat(rows)
        frame.to_csv(out / "predictions_validation.csv", index=False)
        frame.assign(split="calibration").to_csv(out / "predictions_calibration.csv", index=False)
        manifest = {"train_id": name, "eval_id": f"ev-a{alpha:g}", "num_classes": 2, "fusion_alpha": alpha,
                    "eval_identity": {"fusion_alpha": alpha}, "branches_evaluated": ["image", "tabular", "fusion"],
                    "primary_branch": "fusion", "label_definition": LABEL, "report_unit": "patient",
                    "environment": {"python": "3.11"}, "code_version": {"git_sha": "pinned", "git_dirty": False}}
        config = {"feature_groups": ["clinical"], "mri_model": name[3:], "fusion_alpha": alpha, "num_folds": 2,
                  "num_classes": 2}
        (out / "evaluation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (out / "validation_config.json").write_text(json.dumps(config), encoding="utf-8")
        pd.DataFrame({"fold": [1, 2], "threshold_rows": [20, 21]}).to_csv(out / "validation_metrics.csv", index=False)
        (out / "COMPLETE").write_text("{}", encoding="utf-8")
    train = root / "ck" / "tr-aaa"
    train.mkdir(parents=True)
    cohort = pd.DataFrame({"patient_id": ids, "study_id": [f"s{i}" for i in ids], "label": y.astype(int),
                           "series_uids": "x", "age_at_diagnosis_years": np.round(rng.normal(55, 9, n), 1),
                           "menopause": np.arange(n) % 2})
    cohort.to_csv(train / "cohort.csv", index=False)
    audit = pd.DataFrame({"patient_id": ids + ["x1", "x2"], "study_id": [f"s{i}" for i in ids] + ["sx1", "sx2"],
                          "oncotype_score": np.r_[np.where(y, 25, 10), 12, np.nan], "included": [True] * n + [False] * 2,
                          "reason": [""] * n + ["missing_series", "missing_oncotype_score"]})
    audit.to_csv(train / "cohort_audit.csv", index=False)


def run_paper(root: Path) -> dict[str, str]:
    """sha256 of every text output, and the figure file names."""
    before = Path.cwd()
    os.chdir(root)      # relative paths only: the outputs record validation_root
    try:
        write_oncotype_root(Path("."))
        assert cli.main(["paper", "--validation_root", "val", "--checkpoint_root", "ck", "--out", "out", "--reference",
                         "tr-aaa/ev-a0.5", "--primary_comparison", "tr-aaa/ev-a0.5:fusion", "tr-bbb/ev-a0.5:tabular",
                         "--n_boot", "100", "--formats", "png"]) == 0
        files = sorted(p for p in Path("out").rglob("*") if p.is_file())
        return {p.as_posix(): ("figure" if p.suffix == ".png" else hashlib.sha256(p.read_bytes()).hexdigest())
                for p in files}
    finally:
        os.chdir(before)


def _versions() -> dict[str, str]:
    import scipy

    return {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}


def test_oncotype_output_is_byte_identical(tmp_path):
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    if pin["versions"] != _versions():
        pytest.skip(f"pin taken with {pin['versions']}")
    assert run_paper(tmp_path) == pin["files"]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        PIN.write_text(json.dumps({"versions": _versions(), "files": run_paper(Path(tmp))}, indent=1) + "\n",
                       encoding="utf-8", newline="\n")
