"""Gate decision of the pooled study (docs/research/pooled-design.md section 8): G-S, G-init, G-HR, G-R3.

    python3 configs/pooled/gates.py --validation_root runs/pooled/gates/validation --out runs/pooled/gates/decision.json \
        [--checkpoint_root <gates checkpoints>] [--segmentation <POOLED_SEG_ROOT>/evaluation/gate_g_s.json]

Standard library only (runs in seconds on the login node). It reads ONLY the gate evaluations: hr_pos, patient-grouped
5-fold CV inside DUKE + UCSF_SAGITTAL. Anything else under --validation_root (another target, a leave-collection-out
run, an I-SPY2 or TCGA patient) is an error, so no held-out pCR or TN result can enter a decision. The held-out
predictions of the study live in another root and are never opened.

Rules (fixed before the runs):
  G-init  mean AUC over the 5 folds, G01 (DenseNet121 from scratch) against G02 (ResNet18, MedicalNet). The higher mean
          wins; a difference below 0.01 -> scratch (DenseNet121). Both runs must use the same patients, folds and settings.
  G-HR    mean AUC of the chosen initialisation >= 0.60.
  G-R3    pilot G03: all folds finished, training loss finite and lower in the last epoch than in the first, mean AUC > 0.5.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import sys
from pathlib import Path

INIT_MARGIN, HR_MIN_AUC, FOLDS = 0.01, 0.60, 5
SCRATCH, PRETRAINED, PILOT = "G01_R2-scratch__init", "G02_R2-pre__init", "G03_R3__pilot"
WANTED = {"cohort_profile": "pooled", "target": "hr_pos", "split_scheme": "per_run", "num_folds": FOLDS,
          "ensemble_seeds": 1, "report_unit": "patient", "seed": 42, "loco_train_groups": []}
COLLECTIONS = {"DUKE", "UCSF_SAGITTAL"}
PATIENTS = ("Breast_MRI_", "ISPY1_", "NACT_")        # canonical keys of DUKE and UCSF_SAGITTAL; I-SPY2 is unseen here
#: the only settings that may differ between G01 and G02
MAY_DIFFER = {"mri_model", "pretrained_weights_file", "experiment_id", "experiment_name", "train_id", "eval_id", "run_id"}


class GateError(ValueError):
    pass


def items(value: object) -> set[str]:
    return {str(v).strip() for v in (value if isinstance(value, list) else str(value or "").split(","))} - {""}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_runs(root: Path) -> dict[str, dict]:
    """experiment_id -> evaluation; refuses everything that is not a gate run before its metrics are opened."""
    runs: dict[str, dict] = {}
    for done in sorted(root.glob("tr-*/*/COMPLETE")):
        path = done.parent
        config = read_json(path / "validation_config.json")
        name = str(config.get("experiment_id"))
        if name not in (SCRATCH, PRETRAINED, PILOT):
            raise GateError(f"{path}: {name!r} is not a gate run; gate evaluations have their own root")
        wrong = {k: config.get(k) for k, v in WANTED.items() if (config.get(k) or type(v)()) != v}
        if wrong or items(config.get("collection_filter")) != COLLECTIONS:
            raise GateError(f"{path}: not the gate setting ({wrong or config.get('collection_filter')})")
        if (name == PRETRAINED) != bool(config.get("pretrained_weights_file")):
            raise GateError(f"{path}: {name} and pretrained_weights_file={config.get('pretrained_weights_file')!r} disagree")
        strangers = {r["patient_id"].split("_")[0] for r in read_csv(path / "predictions_validation.csv")
                     if not r["patient_id"].startswith(PATIENTS)}
        if strangers:
            raise GateError(f"{path}: patients of other collections in a gate run ({sorted(strangers)})")
        if name in runs:
            raise GateError(f"two evaluations of {name}: {runs[name]['path']} and {path}; remove the outdated one")
        aucs = [float(r["image_auc_roc"]) for r in read_csv(path / "validation_metrics.csv")]
        if len(aucs) != FOLDS or not all(map(math.isfinite, aucs)):
            raise GateError(f"{path}: expected {FOLDS} finite fold AUCs, got {aucs}")
        runs[name] = {"path": path, "config": config, "manifest": read_json(path / "evaluation_manifest.json"),
                      "aucs": aucs, "mean": sum(aucs) / FOLDS}
    return runs


def comparable(a: dict, b: dict) -> None:
    for key in ("split_hash", "cohort_fingerprint"):
        if a["manifest"].get(key) != b["manifest"].get(key):
            raise GateError(f"G01 and G02 differ in {key}: not the same patients and folds")
    ca, cb = a["config"], b["config"]
    differ = sorted(k for k in {*ca, *cb} - MAY_DIFFER if ca.get(k) != cb.get(k))
    if differ:
        raise GateError(f"G01 and G02 differ in more than the initialisation: {differ}")


def pilot_state(run: dict, checkpoints: Path | None) -> str:
    if checkpoints is None:
        return "pending"
    histories = sorted((checkpoints / run["path"].parent.name).glob("fold_*/image/**/history.csv"))
    if len(histories) != FOLDS:
        raise GateError(f"{PILOT}: {len(histories)} training histories under {checkpoints}, expected {FOLDS}")
    for file in histories:
        loss = [float(r["train_loss"]) for r in read_csv(file)]
        if len(loss) < 2 or not all(map(math.isfinite, loss)) or loss[-1] >= loss[0]:
            return "fail"
    return "pass" if run["mean"] > 0.5 else "fail"


def decide(root: Path, checkpoints: Path | None = None, segmentation: Path | None = None) -> dict:
    runs = load_runs(root) if root.is_dir() else {}
    scratch, pretrained, pilot = runs.get(SCRATCH), runs.get(PRETRAINED), runs.get(PILOT)
    out = {"schema_version": "1", "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "g_s": "missing", "g_init": "pending", "r2_init": "", "g_hr": "pending", "g_r3": "pending"}
    if segmentation and segmentation.is_file():
        out["g_s"] = str(read_json(segmentation).get("status"))
    if scratch and pretrained:
        comparable(scratch, pretrained)
        difference = pretrained["mean"] - scratch["mean"]
        # round: 0.61 - 0.60 is a difference of 0.01, not of 0.00999...
        out["r2_init"] = "pretrained" if round(difference, 6) >= INIT_MARGIN else "scratch"
        winner = pretrained if out["r2_init"] == "pretrained" else scratch
        out.update(g_init="done", g_hr="pass" if winner["mean"] >= HR_MIN_AUC else "fail",
                   auc_difference_pretrained_minus_scratch=difference)
    if pilot:
        out["g_r3"] = pilot_state(pilot, checkpoints)
    out["rules"] = {"g_init_margin": INIT_MARGIN, "g_hr_min_auc": HR_MIN_AUC, "metric": "mean AUC over the outer folds",
                    "g_hr_note": "the better of two initialisations is tested, so its AUC is slightly optimistic"}
    out["runs"] = {name: {"evaluation": f"{r['path'].parent.name}/{r['path'].name}", "mean_auc": r["mean"],
                          "fold_aucs": r["aucs"]} for name, r in sorted(runs.items())}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation_root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint_root", type=Path)
    parser.add_argument("--segmentation", type=Path)
    args = parser.parse_args(argv)
    try:
        decision = decide(args.validation_root, args.checkpoint_root, args.segmentation)
        if args.out.is_file():      # runs already trained with one initialisation must not silently get another
            old = read_json(args.out).get("r2_init")
            if old and decision["r2_init"] != old:
                raise GateError(f"{args.out} already says r2_init={old}, the gate runs now say "
                                f"{decision['r2_init'] or 'nothing'}: delete the file only if you mean to decide again")
    except (GateError, KeyError, OSError) as error:
        print(f"gates: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".tmp")
    partial.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, args.out)
    print("gates: " + "  ".join(f"{k}={decision[k] or '-'}" for k in ("g_s", "g_init", "r2_init", "g_hr", "g_r3")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
