#!/usr/bin/env python3
"""Collect the screening campaign's results into results-data.js for the viewer's Results tab.

Reads only finished artifacts (it trains and evaluates nothing):

  <campaign>/validation/<train_id>/<eval_id>/   validation_config.json, validation_summary.csv,
                                                validation_metrics.csv, COMPLETE, *.png
  <campaign>/summary/                          ranked_configurations.csv, best_configuration.json,
                                                validation_report.md, *.png        (summarize job)
  <campaign>/summary/paper/                    tables/*.md|csv, figures/*.png|pdf, paper_report.md,
                                                numbers.json                       (paper, run by summarize)

Standard library only, Python 3.6+, so it runs on the login node:

  python3 results_data.py                       # default campaign root ../runs/campaign
  python3 results_data.py --campaign DIR        # another campaign / a copied results folder
  python3 results_data.py --link-images         # reference summary/paper PNGs instead of embedding them

Paper and summary PNGs are embedded (base64) by default so the page still shows them after copying
index.html + *.js elsewhere. Per-evaluation PNGs (ROC, confusion) are always linked by relative path.
Re-run it whenever jobs finish; the page shows when the data was collected.
"""
import argparse
import base64
import csv
import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CAMPAIGN = os.path.join(HERE, "..", "runs", "campaign")
OUT = os.path.join(HERE, "results-data.js")
MANUAL_ROOT = os.path.join(HERE, "..", "docs", "article")  # figures/fig2_*, tables/table5_* (hand-made)
BRANCHES = ("image", "tabular", "fusion")
METRICS = ("auc_roc", "balanced_accuracy", "sensitivity", "specificity", "accuracy")
# validation_config keys that never describe a configuration (ids, paths, parallelism, bookkeeping)
SKIP_KEYS = {"eval_id", "experiment_name", "run_id", "train_id", "experiment_id", "primary_branch_resolved",
             "threshold_strategy_effective", "num_classes"}
MAX_EMBED = 6 * 1024 * 1024  # bytes; larger PNGs are linked


def rel(path):
    return os.path.relpath(path, HERE).replace(os.sep, "/")


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _finite(obj):
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    return obj


def read_json(path):
    try:
        return _finite(json.loads(read_text(path)))
    except (OSError, ValueError):
        return None


def read_csv(path):
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def num(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if x == x and x not in (float("inf"), float("-inf")) else None


def image(path, embed):
    item = {"path": rel(path), "bytes": os.path.getsize(path)}
    if embed and item["bytes"] <= MAX_EMBED:
        with open(path, "rb") as fh:
            item["src"] = "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")
    else:
        item["src"] = item["path"]
    return item


def config_value(value):
    if isinstance(value, list):
        return ",".join(str(v) for v in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value)) if abs(value) >= 1 or value == 0 else str(value)
    return value if isinstance(value, str) else json.dumps(value)


def evaluation(run_dir, campaign):
    cfg = read_json(os.path.join(run_dir, "validation_config.json")) or {}
    summary = {row.get("metric"): row for row in read_csv(os.path.join(run_dir, "validation_summary.csv"))}
    folds = read_csv(os.path.join(run_dir, "validation_metrics.csv"))
    metrics = {}
    for b in BRANCHES:
        per = {}
        for m in METRICS:
            row = summary.get("%s_%s" % (b, m))
            if row:
                per[m] = {"pooled": num(row.get("pooled")), "mean": num(row.get("mean")), "std": num(row.get("std"))}
        if per:
            metrics[b] = per
    fold_rows = []
    for row in folds:
        fr = {"fold": row.get("fold"), "n": num(row.get("evaluated_outer_validation_studies"))
              or num(row.get("outer_validation_rows"))}
        for b in BRANCHES:
            if ("%s_auc_roc" % b) in row:
                fr[b] = {m: num(row.get("%s_%s" % (b, m))) for m in METRICS}
        fold_rows.append(fr)
    train_id = os.path.basename(os.path.dirname(run_dir))
    eval_id = os.path.basename(run_dir)
    images = sorted(rel(p) for p in glob.glob(os.path.join(run_dir, "*.png")))
    report = os.path.join(run_dir, "validation_report.md")
    return {
        "run_id": "%s/%s" % (train_id, eval_id),
        "train_id": train_id,
        "eval_id": eval_id,
        "experiment_id": cfg.get("experiment_id") or "",
        "complete": os.path.exists(os.path.join(run_dir, "COMPLETE")),
        "primary": cfg.get("primary_branch_resolved") or "",
        "label_scheme": cfg.get("label_scheme") or "",
        "config": {k: config_value(v) for k, v in cfg.items()
                   if k not in SKIP_KEYS and not k.endswith(("_root", "_file", "_jobs", "_workers"))},
        "metrics": metrics,
        "folds": fold_rows,
        "dir": rel(run_dir),
        "images": images,
        "report": read_text(report) if os.path.exists(report) else "",
    }


def md_or_none(path):
    return read_text(path) if os.path.exists(path) else None


def summary_block(root, embed):
    if not os.path.isdir(root):
        return None
    ranked = read_csv(os.path.join(root, "ranked_configurations.csv"))
    return {
        "dir": rel(root),
        "ranked_columns": list(ranked[0].keys()) if ranked else [],
        "ranked": [list(r.values()) for r in ranked],
        "best": read_json(os.path.join(root, "best_configuration.json")),
        "report": md_or_none(os.path.join(root, "validation_report.md")),
        "images": {os.path.splitext(os.path.basename(p))[0]: image(p, embed)
                   for p in sorted(glob.glob(os.path.join(root, "*.png")))},
    }


def paper_block(root, embed):
    if not os.path.isdir(root):
        return None
    tables = {}
    for md in sorted(glob.glob(os.path.join(root, "tables", "*.md"))):
        name = os.path.splitext(os.path.basename(md))[0]
        csv_path = os.path.splitext(md)[0] + ".csv"
        tables[name] = {"md": read_text(md), "csv": rel(csv_path) if os.path.exists(csv_path) else None}
    figures = {}
    for path in sorted(glob.glob(os.path.join(root, "figures", "*"))):
        stem, ext = os.path.splitext(os.path.basename(path))
        entry = figures.setdefault(stem, {"files": {}})
        entry["files"][ext.lstrip(".").lower()] = rel(path)
        if ext.lower() == ".png":
            entry["png"] = image(path, embed)
    source = sorted(rel(p) for p in glob.glob(os.path.join(root, "source_data", "*")))
    numbers = read_json(os.path.join(root, "numbers.json"))
    return {
        "dir": rel(root),
        "tables": tables,
        "figures": figures,
        "source_data": source,
        "report": md_or_none(os.path.join(root, "paper_report.md")),
        "warnings": (numbers or {}).get("warnings") or [],
        "numbers": numbers,
    }


def manual_block(root, embed):
    """Hand-made manuscript items (Figure 2, Table 5) kept in git under docs/article/{figures,tables}."""
    if not os.path.isdir(root):
        return None
    block = paper_block(root, embed)
    figures = {k: v for k, v in block["figures"].items() if "png" in v}  # skips make_fig2.py
    return {"dir": block["dir"], "tables": block["tables"], "figures": figures}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--campaign", default=DEFAULT_CAMPAIGN, help="campaign root (default ../runs/campaign)")
    ap.add_argument("--summary", default=None, help="summary root (default <campaign>/summary)")
    ap.add_argument("--paper", default=None, help="paper output (default <summary>/paper)")
    ap.add_argument("--link-images", action="store_true", help="link summary/paper PNGs instead of embedding")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    campaign = os.path.abspath(args.campaign)
    summary_root = os.path.abspath(args.summary or os.path.join(campaign, "summary"))
    paper_root = os.path.abspath(args.paper or os.path.join(summary_root, "paper"))
    embed = not args.link_images

    run_dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(campaign, "validation", "*", "*",
                                                                        "validation_config.json")))
    evals = [evaluation(d, campaign) for d in run_dirs]
    values = {}
    for e in evals:
        for k, v in e["config"].items():
            values.setdefault(k, set()).add(v)
    vary = sorted(k for k, s in values.items() if len(s) > 1)
    for e in evals:  # keep only the keys that distinguish evaluations; the rest is shared
        e["settings"] = {k: e["config"].get(k) for k in vary}
    shared = {k: next(iter(s)) for k, s in sorted(values.items()) if len(s) == 1}
    for e in evals:
        del e["config"]

    submitted = os.path.join(campaign, "SUBMITTED.txt")
    data = {
        "generatedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "campaign": rel(campaign),
        "submitted": read_text(submitted) if os.path.exists(submitted) else "",
        "varyKeys": vary,
        "shared": shared,
        "evaluations": evals,
        "summary": summary_block(summary_root, embed),
        "paper": paper_block(paper_root, embed),
        "manual": manual_block(MANUAL_ROOT, embed),
    }
    body = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("// GENERATED by results_data.py from %s - do not edit by hand.\n" % data["campaign"])
        fh.write("window.CAMPAIGN_RESULTS = " + body + ";\n")
    os.replace(args.out + ".tmp", args.out)
    shown = os.path.relpath(args.out) if not os.path.relpath(args.out).startswith("..") else args.out
    print("%s: %d evaluations (%d complete), summary %s, paper %s, %.1f MB" % (
        shown, len(evals), sum(e["complete"] for e in evals),
        "yes" if data["summary"] else "not yet", "yes" if data["paper"] else "not yet",
        os.path.getsize(args.out) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
