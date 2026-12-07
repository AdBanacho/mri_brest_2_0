"""Manuscript figures (matplotlib, Agg), sized and styled for European Radiology / Springer.

* Widths follow Springer's column sizes: single column 84 mm, double column 174 mm.
* Fonts are sans-serif at 7–9 pt. Panels are labelled with bold lowercase **a**, **b**.
* Every figure is written as vector PDF (preferred for line art) and as a 600 dpi PNG;
  ``formats`` can add ``tiff``/``eps``.
* Each branch keeps one colour, line style and marker in every figure, so the figures
  stay readable in greyscale print and for colour-vision deficiency (the palette was
  checked with the dataviz validator; two hues are low-contrast on white, so they are
  never used without a line style and a legend).
* Captions are not drawn: they belong in the manuscript, which must make every figure
  stand alone. ``paper.py`` writes a draft caption next to each figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MM = 1 / 25.4
SINGLE = 84 * MM
DOUBLE = 174 * MM
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#d9d8d4"
#: Fixed identity per branch (colour, line style, marker). Unknown branches cycle through EXTRA.
BRANCH_STYLE = {
    "image": ("#2a78d6", "-", "o"),
    "tabular": ("#eb6834", "--", "s"),
    "fusion": ("#1baf7a", "-.", "^"),
    "comparator": ("#eda100", ":", "D"),  # primary-comparison model from another configuration
}
EXTRA = [("#6250d6", (0, (5, 1, 1, 1)), "v"), ("#eda100", ":", "D")]
BRANCH_NAMES = {"image": "MRI (image)", "tabular": "Tabular", "fusion": "Fused"}
#: How tabular feature groups are named in the paper. kinetic/morphology/heterogeneity are radiomic
#: features computed from the MRI (Duke Imaging_Features.xlsx), so a tabular model using them is not
#: "clinical": calling it so would misstate what "MRI adds to the clinical model" means.
FEATURE_GROUP_NAMES = {"clinical": "clinical", "kinetic": "radiomics", "morphology": "radiomics",
                       "heterogeneity": "radiomics", "density": "density", "mricore": "MRI-CORE embeddings"}


def _plt():
    import logging

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.getLogger("fontTools").setLevel(logging.WARNING)  # PDF font subsetting logs every table at INFO
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    return plt


def branch_style(branch: str, index: int = 0) -> tuple[str, Any, str]:
    return BRANCH_STYLE.get(branch, EXTRA[index % len(EXTRA)])


def feature_groups_text(feature_groups: Any) -> str:
    """``clinical,kinetic,morphology`` -> ``clinical + radiomics`` (order kept, duplicates merged)."""
    if feature_groups is None:
        return ""
    groups = feature_groups.split(",") if isinstance(feature_groups, str) else list(feature_groups)
    parts: list[str] = []
    for g in (str(g).strip() for g in groups):
        name = FEATURE_GROUP_NAMES.get(g, g)
        if g and name not in parts:
            parts.append(name)
    return " + ".join(parts)


def branch_name(branch: str, feature_groups: Any = None) -> str:
    """Display name. The tabular branch is named after its feature groups: "Clinical (tabular)" only
    when it uses clinical features alone, "Clinical + radiomics (tabular)" when it also uses MRI-derived ones."""
    if branch == "tabular":
        text = feature_groups_text(feature_groups)
        if text:
            return f"{text[0].upper()}{text[1:]} (tabular)"
    return BRANCH_NAMES.get(branch, branch)


def _axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, width=0.6, length=3)
    ax.grid(color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def _panel(ax, letter: str) -> None:
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, stem: Path, formats: Sequence[str], dpi: int = 600) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = stem.parent / f"{stem.name}.{fmt}"  # not with_suffix: stems contain dots (ev-a0.5)
        kwargs: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if fmt in ("png", "tiff", "tif", "jpg"):
            kwargs["dpi"] = dpi
        if fmt in ("tiff", "tif"):
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)
        written.append(path.name)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return written


# ----------------------------------------------------------------------------- Figure 1: flowchart
def flowchart(stem: Path, main_boxes: Sequence[str], side_boxes: Sequence[str | None], formats: Sequence[str]) -> list[str]:
    """Vertical STARD/CONSORT-style flowchart: ``main_boxes[i]`` → ``main_boxes[i+1]`` with an
    optional exclusion box ``side_boxes[i]`` branching off the arrow between them."""
    plt = _plt()
    n = len(main_boxes)
    row = 0.85
    height = row * n
    fig, ax = plt.subplots(figsize=(DOUBLE, height))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, height)
    ax.axis("off")
    box = {"boxstyle": "square,pad=0.45", "facecolor": "white", "edgecolor": INK, "linewidth": 0.7}
    ys = [height - 0.4 - i * row for i in range(n)]
    for i, text in enumerate(main_boxes):
        ax.text(3.2, ys[i], text, ha="center", va="center", fontsize=7.5, bbox=box, wrap=True)
        if i + 1 < n:
            ax.annotate("", xy=(3.2, ys[i + 1] + 0.22), xytext=(3.2, ys[i] - 0.22),
                        arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.7})
            side = side_boxes[i] if i < len(side_boxes) else None
            if side:
                ymid = (ys[i] + ys[i + 1]) / 2
                ax.annotate("", xy=(6.0, ymid), xytext=(3.2, ymid),
                            arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.7})
                ax.text(6.1, ymid, side, ha="left", va="center", fontsize=7, bbox=box)
    return save(fig, stem, formats)


# ----------------------------------------------------------------------------- ROC
def roc(stem: Path, curves: Sequence[Mapping[str, Any]], formats: Sequence[str], title: str | None = None) -> list[str]:
    """``curves``: dicts with branch, grid, tpr, lo, hi, label, op_fpr, op_tpr (optional operating point)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE))
    _axes(ax)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.6, linestyle=":")
    for i, c in enumerate(curves):
        color, ls, marker = branch_style(c["branch"], i)
        if np.all(np.isfinite(c["lo"])):
            # band edges as thin lines + a faint fill: overlapping bands stay distinguishable
            ax.fill_between(c["grid"], c["lo"], c["hi"], color=color, alpha=0.08, linewidth=0)
            for edge in (c["lo"], c["hi"]):
                ax.plot(c["grid"], edge, color=color, linestyle=ls, linewidth=0.4, alpha=0.6)
        ax.plot(c["grid"], c["tpr"], color=color, linestyle=ls, linewidth=1.4, label=c["label"])
        if c.get("op_fpr") is not None and np.isfinite(c["op_fpr"]):
            ax.plot([c["op_fpr"]], [c["op_tpr"]], marker=marker, color=color, markersize=5,
                    markeredgecolor="white", markeredgewidth=0.8, linestyle="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("1 − specificity")
    ax.set_ylabel("Sensitivity")
    if title:
        ax.set_title(title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, handlelength=2.6, ncol=1)
    return save(fig, stem, formats)


# ----------------------------------------------------------------------------- calibration + DCA
def calibration_and_dca(stem: Path, branches: Sequence[Mapping[str, Any]], dca_grid: np.ndarray,
                        treat_all: np.ndarray, formats: Sequence[str]) -> list[str]:
    """Panel **a**: binned calibration (quantile bins, Wilson CIs) + logistic recalibration curve,
    with the distribution of predictions underneath. Panel **b**: decision curve.

    ``branches``: dicts with branch, label, bins (DataFrame), curve_x, curve_y, prob, net_benefit.
    """
    plt = _plt()
    fig = plt.figure(figsize=(DOUBLE, SINGLE * 1.02))
    grid = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.08, wspace=0.32)
    ax = fig.add_subplot(grid[0, 0])
    hist = fig.add_subplot(grid[1, 0], sharex=ax)
    dca = fig.add_subplot(grid[:, 1])
    for a in (ax, hist, dca):
        _axes(a)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.6, linestyle=":", label="Ideal")
    bins = np.linspace(0, 1, 21)
    n_series = len(branches)
    for i, b in enumerate(branches):
        color, ls, marker = branch_style(b["branch"], i)
        d = b["bins"]
        if len(d):
            ax.errorbar(d["predicted"], d["observed"],
                        yerr=[np.clip(d["observed"] - d["observed_lo"], 0, None),  # -1e-17 at p = 0 or 1
                              np.clip(d["observed_hi"] - d["observed"], 0, None)],
                        fmt=marker, color=color, markersize=3.5, elinewidth=0.6, capsize=1.5, linestyle="none")
        if np.all(np.isfinite(b["curve_y"])):
            ax.plot(b["curve_x"], b["curve_y"], color=color, linestyle=ls, linewidth=1.2, label=b["label"])
        counts, _ = np.histogram(b["prob"], bins=bins)
        width = (bins[1] - bins[0]) / max(n_series, 1)
        hist.bar(bins[:-1] + i * width, counts, width=width * 0.9, align="edge", color=color, linewidth=0)
        dca.plot(dca_grid, b["net_benefit"], color=color, linestyle=ls, linewidth=1.2, label=b["label"])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Observed proportion high risk")
    plt.setp(ax.get_xticklabels(), visible=False)
    hist.set_xlabel("Predicted probability of high risk")
    hist.set_ylabel("n")
    _panel(ax, "a")

    dca.plot(dca_grid, treat_all, color=MUTED, linestyle=(0, (1, 1)), linewidth=1.0, label="Treat all as high risk")
    dca.axhline(0.0, color=INK, linewidth=0.7, label="Treat none")
    finite = np.concatenate([np.asarray(b["net_benefit"]) for b in branches] + [treat_all])
    finite = finite[np.isfinite(finite)]
    top = max(0.05, float(finite.max()) * 1.1) if len(finite) else 0.5
    dca.set_ylim(-0.05, top)
    dca.set_xlim(float(dca_grid[0]), float(dca_grid[-1]))
    dca.set_xlabel("Threshold probability")
    dca.set_ylabel("Net benefit")
    _panel(dca, "b")
    # One legend for both panels, centred above them and outside the data: the branches (same style in a and b),
    # then the reference lines of each panel. A legend inside panel b covers the curves once there are 4 models.
    handles, labels = dca.get_legend_handles_labels()
    ideal_h, ideal_l = ax.get_legend_handles_labels()
    handles += ideal_h[:1]
    labels += [f"{ideal_l[0]} calibration (a)"]
    ncol = 3 if len(labels) > 4 else len(labels)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=ncol, frameon=False,
               handlelength=2.6, columnspacing=1.6)
    return save(fig, stem, formats)


# ----------------------------------------------------------------------------- alpha sweep
def alpha_sweep(stem: Path, series: Sequence[Mapping[str, Any]], formats: Sequence[str]) -> list[str]:
    """AUC (95% CI) of the fused prediction against the fusion weight α (0 = clinical, 1 = MRI)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(SINGLE * 1.25, SINGLE * 0.85))
    _axes(ax)
    k = len(series)
    for i, s in enumerate(series):
        color, ls, marker = (list(BRANCH_STYLE.values()) + EXTRA)[i % (len(BRANCH_STYLE) + len(EXTRA))]
        offset = (i - (k - 1) / 2) * 0.012
        x = np.asarray(s["alpha"], dtype=float) + offset
        auc = np.asarray(s["auc"], dtype=float)
        # a percentile bootstrap interval need not contain the estimate (skewed AUC near 1): clip bar lengths
        yerr = [np.clip(auc - np.asarray(s["lo"], dtype=float), 0, None),
                np.clip(np.asarray(s["hi"], dtype=float) - auc, 0, None)]
        ax.errorbar(x, auc, yerr=yerr, color=color, linestyle=ls,
                    marker=marker, markersize=4, linewidth=1.1, elinewidth=0.6, capsize=1.5, label=s["label"])
    ax.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlim(-0.06, 1.06)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Fusion weight α  (0 = clinical only, 1 = MRI only)")
    ax.set_ylabel("AUC (95% CI)")
    if k > 1:
        ax.legend(loc="best", frameon=False, handlelength=2.6)
    return save(fig, stem, formats)


# ----------------------------------------------------------------------------- forest plot
def forest(stem: Path, rows: Sequence[Mapping[str, Any]], reference_value: float | None, formats: Sequence[str],
           xlabel: str = "AUC (95% CI)") -> list[str]:
    """One row per configuration: estimate with CI; the reference row is a filled diamond."""
    plt = _plt()
    n = len(rows)
    fig, ax = plt.subplots(figsize=(DOUBLE, max(1.6, 0.17 * n + 0.6)))
    _axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(n)[::-1]
    for yi, r in zip(y, rows):
        ref = bool(r.get("is_reference"))
        ax.plot([r["lo"], r["hi"]], [yi, yi], color=INK, linewidth=0.8)
        ax.plot([r["estimate"]], [yi], marker="D" if ref else "s", color=INK if ref else "white",
                markeredgecolor=INK, markersize=4.5 if ref else 3.5, linestyle="none")
    if reference_value is not None and np.isfinite(reference_value):
        ax.axvline(reference_value, color=MUTED, linewidth=0.6, linestyle="--")
    ax.axvline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
    ax.set_yticks(y, labels=[r["label"] for r in rows], fontsize=6.5)
    ax.set_ylim(-0.7, n - 0.3)
    los = [r["lo"] for r in rows if np.isfinite(r["lo"])]
    his = [r["hi"] for r in rows if np.isfinite(r["hi"])]
    ax.set_xlim(min([0.4] + los) - 0.02, max([0.8] + his) + 0.02)
    ax.set_xlabel(xlabel)
    ax2 = ax.secondary_yaxis("right")
    ax2.set_yticks(y, labels=[r.get("right", "") for r in rows], fontsize=6.5)
    ax2.tick_params(length=0)
    ax2.spines["right"].set_visible(False)
    return save(fig, stem, formats)
