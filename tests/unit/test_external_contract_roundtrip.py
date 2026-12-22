"""The acquisition side's cohort.csv is accepted as-is by the use side (docs/datasets/external-contract.md)."""

from __future__ import annotations

import pandas as pd

from mribreast.data import external as use
from mribreast.prepare import external as acq


def _roundtrip(tmp_path, cohort: pd.DataFrame, name: str) -> pd.DataFrame:
    path = tmp_path / name / "cohort.csv"
    path.parent.mkdir(parents=True)
    acq.validate_cohort(cohort)                     # writer's own check
    acq.write_csv_atomic(cohort, path)
    frame = use.read_cohort_csv(path)
    use.validate_cohort_frame(frame, str(path))     # reader's check: must not raise
    return frame


def test_all_three_builders_produce_cohorts_the_reader_accepts(tmp_path):
    ispy2, _, _ = acq.build_ispy2_cohort(
        pd.DataFrame({"collection": ["ISPY2", "ISPY2"], "patient_id": ["100001", "100001"], "study_uid": ["s1", "s1"],
                      "timepoint": ["T0", "T0"], "series_uid": ["d1", "g1"], "series_type": ["dce", "seg"]}),
        pd.DataFrame({"patient_id": ["100001"], "hr": [1], "her2": [0], "pcr": [0], "age": [44.0], "sbr_grade": ["III"]}),
        pd.DataFrame({"study_uid": ["s1"], "status": ["converted"], "phase_series": ["d1_ph0|d1_ph1|d1_ph2"],
                      "n_phases": [3], "manufacturer": ["GE"], "field_strength": [1.5], "error": [""]}),
        None)
    tcga, _, _ = acq.build_tcga_cohort(
        pd.DataFrame({"patient_id": ["TCGA-A"], "study_id": ["s1"]}),
        pd.DataFrame({"patient_id": ["TCGA-A"], "study_id": ["s1"], "series_uids": ["u1|u2.p0|u2.p1"],
                      "study_status": ["ok"], "manufacturer": ["GE"]}),
        pd.DataFrame({"patient_id": ["TCGA-A"], "er_pos": [1.0], "pr_pos": [0.0], "hr_pos": [1.0],
                      "her2_pos": [float("nan")], "age_at_diagnosis": [55], "research_rs": [100.0]}))
    mama, _, _ = acq.build_mama_cohort(
        pd.DataFrame({"patient_id": ["ISPY1_1001"], "dataset": ["ISPY1"], "hr": [0], "her2": [1], "er": [0], "pr": [0],
                      "pcr": [1], "age": [40], "tumor_subtype": ["x"], "nottingham_grade": ["high"],
                      "field_strength": [1.5], "manufacturer": ["GE"], "oncotype_score": [None]}),
        pd.DataFrame({"patient_id": ["ISPY1_1001"], "study_id": ["mamamia-ISPY1_1001"], "case_id": ["ISPY1_1001"],
                      "series_uids": ["mamamia-ISPY1_1001-0000|mamamia-ISPY1_1001-0001"]}),
        pd.DataFrame({"case_id": ["ISPY1_1001"], "status": ["ok"]}), None, ["ISPY1"])
    for name, cohort in {"ispy2": ispy2, "tcga_breast": tcga, "mama_mia": mama}.items():
        frame = _roundtrip(tmp_path, cohort, name)
        assert len(frame) == 1 and int(frame["phase_count"].iloc[0]) == len(str(frame["series_uids"].iloc[0]).split("|"))
