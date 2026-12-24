"""Hand-written evaluation directories of the pooled campaign for the reporting tests (no training, no images): every
pre-specified run of both papers, with the files ``validate`` and ``train`` leave behind."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mribreast.data.targets import pooled_duke_features
from mribreast.synthetic.duke import write_duke_tables
from tests.unit.test_data_pooled import _row, _write

FOLDS = {"DUKE": 1, "ISPY2": 2, "UCSF_SAGITTAL": 3}
GROUP = {"DUKE": "DUKE", "ISPY2": "ISPY2", "ISPY1": "UCSF_SAGITTAL", "NACT": "UCSF_SAGITTAL", "TCGA": "TCGA"}
IMAGE = {
    "R1": {"image_arch": "feature_lr", "image_feature_groups": ["mricore"]},
    "R1-mt": {"image_arch": "feature_mlp", "image_feature_groups": ["mricore"], "mri_model": "densenet121",
              "image_dim": "3d", "channel_set": "phases"},          # unused defaults of a real configuration
    "RAD": {"image_arch": "feature_lr", "image_feature_groups": ["radiomics_pooled"]},
    "R2": {"image_arch": "cnn", "channel_set": "dce4", "image_dim": "3d", "pretrained_weights_file": "/x/y/resnet18.pth"},
    "R2-scratch": {"image_arch": "cnn", "channel_set": "dce4", "image_dim": "3d"},
    "R2-seg": {"image_arch": "cnn", "channel_set": "dce4", "image_dim": "3d", "seg_loss_weight": 0.5},
    "R2-2D": {"image_arch": "cnn", "channel_set": "dce4", "image_dim": "2d"},
    "R3": {"image_arch": "mricore_adapter", "channel_set": "dce4"},
}
#: signal (standard deviations between classes) of every model
SIGNAL = {"R1": 0.7, "R1-mt": 0.75, "RAD": 0.5, "R2": 0.9, "R2-scratch": 0.8, "R2-seg": 0.9, "R2-2D": 0.7, "R3": 0.8}


class World:
    def __init__(self, root: Path, scale: float = 1.0, seed: int = 0):
        self.root, self.rng, self.n_runs = Path(root), np.random.default_rng(seed), 0
        self.val, self.ckpt = self.root / "val", self.root / "ckpt"
        duke = write_duke_tables(self.root / "duke", n_patients=int(160 * scale), seed=seed)
        d = pooled_duke_features(duke["clinical_features_file"])
        rows = [{"patient_id": p, "source_patient_id": p, "collection": "DUKE", "age": a, "hr": h, "her2": e, "n_phase": 4}
                for p, a, h, e in zip(d["patient_id"], d["age_at_diagnosis_years"], d["pathology_hr"], d["pathology_her2"])]
        mama, tcga = [], []
        vendors = ("GE MEDICAL SYSTEMS", "SIEMENS", "Philips Medical Systems")
        for collection, first, n in (("ISPY2", 100001, 260), ("ISPY1", 1001, 80), ("NACT", 1, 40), ("TCGA", 0, 60)):
            for i in range(int(n * scale)):
                name = {"NACT": f"NACT_{first + i:02d}", "TCGA": f"TCGA-A1-A{first + i:03d}"}.get(collection, f"{collection}_{first + i}")
                hr, her2 = int(self.rng.random() < 0.55), int(self.rng.random() < 0.35)
                row = _row(name, "TCGA-BRCA" if collection == "TCGA" else collection, er=hr, pr=hr, her2=her2, hr=hr,
                           pcr="" if collection == "TCGA" else 0, age=int(self.rng.integers(28, 76)))
                if collection == "ISPY2":          # as in MAMA-MIA: I-SPY2 records HR and HER2 only
                    row["er"] = row["pr"] = ""
                row["manufacturer"] = vendors[i % 3] if collection in ("ISPY2", "TCGA") else vendors[0]
                row["field_strength"] = 3.0 if i % 4 == 0 else 1.5
                (tcga if collection == "TCGA" else mama).append(row)
                rows.append({"patient_id": name, "source_patient_id": name, "collection": collection, "age": row["age"], "hr": hr,
                             "her2": her2, "n_phase": 3})
        c = pd.DataFrame(rows)
        c["study_id"], c["group"] = "st-" + c["patient_id"], c["collection"].map(GROUP)
        known = c["hr"].notna() & c["her2"].notna()
        risk = 0.12 + 0.25 * (c["hr"] == 0) + 0.2 * (c["her2"] == 1)
        c["pcr_pooled"] = (self.rng.random(len(c)) < risk).astype(float).where(known & (c["collection"] != "TCGA"))
        c["pcr_pooled_strict"] = c["pcr_pooled"].where(self.rng.random(len(c)) < 0.9, 0).where(c["pcr_pooled"].notna())
        c["tn_hr"] = ((c["hr"] == 0) & (c["her2"] == 0)).astype(float).where(known)
        c["hr_pos"] = c["er_pos"] = c["pr_pos"] = c["hr"].astype(float)
        c.loc[c["collection"] == "ISPY2", ["er_pos", "pr_pos"]] = np.nan
        c["her2_pos"] = c["her2"].astype(float)
        c["subtype4_hr"] = np.select([(c["hr"] == 1) & (c["her2"] == 0), (c["hr"] == 1) & (c["her2"] == 1),
                                      (c["hr"] == 0) & (c["her2"] == 1)], [0, 1, 2], 3).astype(float)
        c.loc[~known, "subtype4_hr"] = np.nan
        c["grade3"] = np.where(c["collection"] == "DUKE", (np.arange(len(c)) % 3 == 0).astype(float), np.nan)
        self.cohort = c
        phases = pd.DataFrame({"patient_id": c["source_patient_id"], "study_id": c["study_id"], "collection": c["collection"],
                               "plane": np.where(c["group"] == "UCSF_SAGITTAL", "sagittal", "axial"),
                               "phase_times_s": [f"0|{90 + i % 60}|{400 + i % 90}" for i in range(len(c))]})
        phases.to_csv(self.root / "phase_records.csv", index=False)
        pd.DataFrame({"patient_id": c["source_patient_id"], "study_id": c["study_id"], "source": "manual",
                      "mask_origin": np.where(np.arange(len(c)) % 2, "expert_mama_mia", "predicted_mri_core"),
                      "qc_flag": (np.arange(len(c)) % 10 == 0).astype(int)}).to_csv(self.root / "masks.csv", index=False)
        site = c["collection"].map({k: i for i, k in enumerate(GROUP)}).to_numpy()
        features = pd.DataFrame({f"mricore_early_{k:03d}": self.rng.normal(size=len(c)) + (3 * site if k == 0 else 0) for k in range(6)})
        pd.concat([c[["patient_id", "study_id", "collection"]], features], axis=1).to_csv(self.root / "mricore.csv", index=False)
        pd.DataFrame({"patient_id": c["patient_id"], "slice_thickness_mm": 1.0 + (site % 3) * 0.5}).to_csv(self.root / "acquisition.csv", index=False)
        (self.root / "seg").mkdir()
        pd.DataFrame([{"method": m, "collection": g, "size_bin": "all", "n_items": 50, "n_evaluated": 50, "dice_median": 0.7,
                       "dice_q1": 0.6, "dice_q3": 0.8, "dice_mean": 0.68, "empty_rate": 0.02} for m in ("zero_shot", "s1", "nnunet")
                      for g in ("ISPY2", "DUKE")]).to_csv(self.root / "seg" / "esm_s4_segmentation.csv", index=False)
        self.inputs = {"clinical_features_file": str(duke["clinical_features_file"]),
                       "mama_mia_cohort_file": _write(self.root, "mama_mia", mama),
                       "tcga_cohort_file": _write(self.root, "tcga", tcga), "phase_records_file": str(self.root / "phase_records.csv"),
                       "mask_manifest_file": str(self.root / "masks.csv"), "pooled_mricore_file": str(self.root / "mricore.csv")}

    def _scores(self, y: np.ndarray, signal: float, seed: int) -> np.ndarray:
        gen = np.random.default_rng(seed)
        return 1 / (1 + np.exp(-(signal * (y - 0.5) + gen.normal(size=len(y)) - 0.6)))

    def run(self, target: str, image: str | None = None, tabular: str | None = None, scheme: str = "loco", name: str | None = None,
            platt: bool = False, train_groups: Sequence[str] = (), drop: int = 0, head_of: str = "", **config: Any) -> Path:
        """One evaluation. ``drop``: number of patients per collection the image branch could not read. ``head_of``: the
        evaluation is an output head of a training with that main target."""
        self.n_runs += 1
        train_id, eval_id = f"tr-{self.n_runs:012d}", "ev-ainner-0000abcd" if image and tabular else "ev-a0.5-0000abcd"
        data = self.cohort[self.cohort[target].notna()]
        inside = scheme.startswith("internal")
        if inside:
            data = data[data["group"] == scheme.split(":")[1]]
            folds = np.arange(len(data)) % 5 + 1
        elif scheme == "final":
            folds = np.ones(len(data), dtype=int)
        else:
            data = data[data["collection"] != "TCGA"]
            folds = data["group"].map(FOLDS).to_numpy()
        data = data.assign(fold=folds)
        ev = data[data["group"] == "TCGA"] if scheme == "final" else data
        if train_groups:
            ev = ev[ev["group"].map(lambda g: bool(set(train_groups) - {g}))]
        lost = ev.groupby("group").head(drop) if drop else ev.iloc[:0]
        ev = ev[~ev["study_id"].isin(lost["study_id"])]
        y = ev[target].astype(int).to_numpy()
        classes = 4 if target == "subtype4_hr" else 2
        seed = int(config.get("seed", 42)) * 1000 + self.n_runs
        probs = {}
        if classes == 4:
            raw = np.random.default_rng(seed).normal(size=(len(y), 4)) + 1.2 * np.eye(4)[y]
            probs["image"] = np.exp(raw) / np.exp(raw).sum(1, keepdims=True)
        else:
            if image:
                probs["image"] = self._scores(y, SIGNAL[image], seed)
            if tabular == "T0":
                probs["tabular"] = 1 / (1 + np.exp(-(-1.4 + 1.1 * (ev["hr"] == 0) + 0.9 * (ev["her2"] == 1) - 0.01 * (ev["age"] - 50)))).to_numpy(float)
            elif tabular == "AGE":
                probs["tabular"] = 1 / (1 + np.exp(0.02 * (ev["age"].astype(float) - 60))).to_numpy()
            if image and tabular:
                probs["fusion"] = 0.5 * probs["image"] + 0.5 * probs["tabular"]
        rows = []
        for branch, p in probs.items():
            base = pd.DataFrame({"fold": ev["fold"], "patient_id": ev["patient_id"], "study_id": ev["study_id"], "label": y,
                                 "branch": branch, "split": "outer_eval"})
            if classes == 4:
                rows.append(base.assign(**{f"prob_{k}": p[:, k] for k in range(4)}, decision=p.argmax(1)))
                continue
            shown = 1 / (1 + np.exp(-(0.8 * np.log(p / (1 - p)) - 0.3))) if platt else p
            base = base.assign(prob_0=1 - shown, prob_1=shown, decision=(shown >= np.median(shown)).astype(int))
            rows.append(base.assign(probability_raw=p, probability_recalibrated=shown) if platt else base)
        out = self.val / train_id / eval_id
        out.mkdir(parents=True)
        frame = pd.concat(rows, ignore_index=True)
        frame.to_csv(out / "predictions_validation.csv", index=False)
        frame.head(4).to_csv(out / "predictions_calibration.csv", index=False)
        lost.assign(split="outer_eval", reason="no prediction")[["fold", "split", "study_id", "reason"]].to_csv(
            out / "excluded_studies.csv", index=False)
        pd.DataFrame({"fold": sorted(set(ev["fold"]))}).to_csv(out / "validation_metrics.csv", index=False)
        cfg = {"cohort_profile": "pooled", "target": target, "experiment_id": name or f"P{self.n_runs:02d}_{image or tabular}",
               "branches": [b for b in ("image", "tabular") if b in probs], "num_classes": classes, "seed": 42,
               "split_scheme": {"loco": "leave_collection_out", "final": "final"}.get(scheme, "per_run"),
               "collection_filter": [scheme.split(":")[1]] if inside else [], "fusion_alpha_selection": "inner" if image and tabular else "fixed",
               "loco_train_groups": list(train_groups), "phase_selection": "time", "checkpoint_root": str(self.ckpt), **self.inputs,
               **({"trained_target": head_of, "eval_head": target} if head_of else {}),
               **(IMAGE[image] if image else {}), "lr": 0.0001, "epoch": 40, "batch_size": 8, "recalibration": "platt" if platt else "none"}
        if scheme != "final":         # as configs/pooled/base.conf: only the final models name the TCGA cohort
            cfg["tcga_cohort_file"] = ""
        if tabular:
            cfg.update(feature_model="logreg", feature_groups=["clinical", "pathology"] if tabular == "T0" else ["clinical"])
        cfg.update(config)
        held = {} if inside or scheme == "final" else {"held_out_groups": {str(f): g for g, f in FOLDS.items() if f in set(ev["fold"])}}
        manifest = {"train_id": train_id, "eval_id": eval_id, "num_classes": classes, "report_unit": "patient",
                    "branches_evaluated": list(probs), "label_definition": {"positive_class": 1}, "selection_uses_outer_eval": False,
                    "threshold_uses_outer_eval": False, "environment": {"python": "3.11", "torch": "2.1"}, **held,
                    **({"recalibration": "platt"} if platt else {})}
        (out / "validation_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (out / "evaluation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (out / "COMPLETE").write_text("{}", encoding="utf-8")
        self._training(train_id, data, target)
        return out

    def _training(self, train_id: str, data: pd.DataFrame, target: str) -> None:
        folder = self.ckpt / train_id
        folder.mkdir(parents=True)
        pd.DataFrame({"patient_id": data["patient_id"], "study_id": data["study_id"], "label": data[target], "collection": data["collection"],
                      "collection_group": data["group"], "age_at_diagnosis_years": data["age"], "pathology_hr": data["hr"],
                      "pathology_her2": data["her2"]}).to_csv(folder / "cohort.csv", index=False)
        everyone = self.cohort
        included = everyone["study_id"].isin(data["study_id"])
        audit = pd.DataFrame({"patient_id": everyone["patient_id"], "study_id": everyone["study_id"], "collection": everyone["collection"],
                              "source": "x", "status": np.where(included, "included", "excluded"),
                              "reason": np.where(included, "", f"target_{target}:no_label"), "notes": ""})
        extra = [{"patient_id": "Breast_MRI_001", "study_id": "mama-1", "collection": "DUKE", "source": "mama_mia", "status": "excluded",
                  "reason": "duke_from_duke_source", "notes": ""},
                 {"patient_id": "ISPY2_999999", "study_id": "st-x", "collection": "ISPY2", "source": "mama_mia", "status": "excluded",
                  "reason": "no_phase_record", "notes": ""}]
        pd.concat([audit, pd.DataFrame(extra)], ignore_index=True).to_csv(folder / "cohort_audit.csv", index=False)
        plan = []
        for fold in sorted(set(data["fold"])):
            for i, r in enumerate(data.to_dict("records")):
                role = "outer_eval" if r["fold"] == fold else "calibration" if i % 5 == 0 else "fit"
                plan.append({"fold": fold, "patient_id": r["patient_id"], "study_id": r["study_id"], "label": int(r[target]), "role": role,
                             "collection": r["collection"], "collection_group": r["group"],
                             "held_out_group": {v: k for k, v in FOLDS.items()}.get(fold, "")})
        pd.DataFrame(plan).to_csv(folder / "split_manifest.csv", index=False)

    def clinical_table(self) -> Path:
        """I-SPY2 clinical table as TCIA spells it, with small arms and one missing arm."""
        c = self.cohort[self.cohort["collection"] == "ISPY2"].reset_index(drop=True)
        arms = np.array(["Paclitaxel", "Paclitaxel + A", "Paclitaxel + B", "Paclitaxel + rare"])[[0, 0, 1, 1, 2, 2, 0, 1, 2, 0]]
        arm = pd.Series(arms[np.arange(len(c)) % 10])
        arm[np.arange(len(c)) % 40 == 7] = "Paclitaxel + rare"
        arm[3] = None
        path = self.root / "ispy2_clinical.csv"
        pd.DataFrame({"Patient_ID": c["patient_id"].str.replace("ISPY2_", ""), "Arm": arm, "HR": c["hr"], "HER2": c["her2"],
                      "pCR": c["pcr_pooled"].astype(int), "Age_at_Screening": c["age"]}).to_csv(path, index=False)
        return path

    def campaign(self, study: str, full: bool = True) -> "World":
        """``full``: every pre-specified run that can exist today; else the main runs only."""
        main = {"pcr": "pcr_pooled", "receptor": "tn_hr"}[study]
        tab = "T0" if study == "pcr" else "AGE"
        self.run(main, "R2", tab, platt=True, drop=3, name="P01_R2__main")
        targets = [] if study == "pcr" else ["hr_pos", "her2_pos", "er_pos", "pr_pos"]
        for t in targets:
            self.run(t, "R2", tab, platt=True, head_of=main)          # P02 evaluated on its heads
        if study == "receptor":
            self.run("subtype4_hr", "R2", head_of=main)
            for t in (main, *targets, "subtype4_hr"):
                self.run(t, "R2", scheme="final", platt=t != "subtype4_hr", head_of="" if t == main else main)
            for t in (main, "her2_pos", "er_pos", "pr_pos", "grade3"):
                self.run(t, "R2", scheme="internal:DUKE", platt=True, head_of="" if t == main else main)
        if not full:
            return self
        for m in ("R1", "R1-mt", "R2-scratch", "R2-seg", "R2-2D", "R3"):
            self.run(main, m, platt=True)
        self.run(main, "RAD", "T0" if study == "pcr" else None, platt=True, drop=5)
        for t in targets:
            self.run(t, "R2-2D", platt=True, head_of=main)
            self.run(t, "RAD", platt=True)
        for g in ("ISPY2", "DUKE"):
            self.run(main, "R1", train_groups=[g], platt=True)
        self.run(main, "R2", phase_selection="index", platt=True)
        self.run(main, "R2", duke_lesion_source="annotation_box", platt=True)
        if study == "pcr":
            self.run("pcr_pooled_strict", "R2", "T0", platt=True)
        for seed in (43, 44, 45, 46):
            self.run(main, "R2", tab, seed=seed, platt=True)
        return self


def argv(world: World, study: str, out: Path, *extra: str) -> list[str]:
    return ["--study", study, "--validation_root", str(world.val), "--checkpoint_root", str(world.ckpt), "--out", str(out),
            "--segmentation_dir", str(world.root / "seg"), "--acquisition_file", str(world.root / "acquisition.csv"),
            "--n_boot", "100", *extra]
