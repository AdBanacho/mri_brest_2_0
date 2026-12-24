"""Figures of the pooled papers (matplotlib, Agg). Style and sizes as in :mod:`mribreast.reporting.paper_figures`.

EPS has no transparency, so confidence bands use light opaque tints drawn below every line. Models and collections keep
one colour, line style and marker in all figures (palette checked with the dataviz validator, white background; the
green is below 3:1 contrast, so identity never rests on colour alone)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mribreast.reporting import paper_figures as figs
from mribreast.reporting.paper_figures import DOUBLE, GRID, INK, MUTED

#: colour, line style, marker
MODEL_STYLE = {"R2": ("#2a78d6", "-", "o"), "T0": ("#eb6834", "--", "s"), "F": ("#1baf7a", "-.", "^")}
COLLECTION_STYLE = {"ISPY2": ("#2a78d6", "-", "o"), "DUKE": ("#eb6834", "--", "s"),
                    "UCSF_SAGITTAL": ("#1baf7a", "-.", "^"), "TCGA": ("#4a3aa7", (0, (5, 1, 1, 1)), "v")}


def tint(color: str, amount: float = 0.82) -> tuple[float, ...]:
    """Opaque mix of ``color`` with white."""
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(rgb + (1 - rgb) * amount)


def save(fig, stem: Path, formats: Sequence[str], dpi: int) -> list[str]:
    """:func:`paper_figures.save`; TIF files are then flattened to RGB with their resolution kept."""
    from PIL import Image

    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None      # our own 1200 dpi pages
    try:
        names = figs.save(fig, stem, formats, dpi=dpi)
        for name in names:
            if name.endswith(("tif", "tiff")):
                path = Path(stem).parent / name
                with Image.open(path) as image:
                    flat = image.convert("RGB")
                flat.save(path, compression="tiff_lzw", dpi=(dpi, dpi))
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    return names


def _panel(ax, letter: str, x: float = -0.02) -> None:
    ax.text(x, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


# ------------------------------------------------------------------------------------------------- Fig 1
def flow(stem: Path, table: pd.DataFrame, names: Mapping[str, str], event: str, formats: Sequence[str], dpi: int
         ) -> list[str]:
    """One column per collection: available, excluded by reason, analysed (events)."""
    import textwrap

    plt = figs._plt()
    collections = list(dict.fromkeys(table["collection"]))
    n = len(collections)
    width = max(16, int(98 / n))
    excluded = {}
    for c in collections:
        lines = []
        for r in table[(table["collection"] == c) & (table["stage"] == "excluded")].itertuples():
            lines += textwrap.wrap(f"{r.reason}: {r.patients:,}", width, subsequent_indent="   ")
        excluded[c] = lines or ["None"]
    depth = max(map(len, excluded.values()))
    line = 0.125                                                     # inches per text line at 6.5 pt
    middle = (depth + 1) * line + 0.16
    height = 0.3 + 0.55 + 0.3 + middle + 0.3 + 0.62 + 0.04
    fig, ax = plt.subplots(figsize=(DOUBLE, height))
    ax.set_xlim(0, n)
    ax.set_ylim(0, height)
    ax.axis("off")

    def box(x: float, top: float, tall: float, lines: str, left: bool = False) -> None:
        ax.add_patch(plt.Rectangle((x + 0.04, top - tall), 0.92, tall, facecolor="white", edgecolor=INK, linewidth=0.7))
        ax.text(x + (0.09 if left else 0.5), top - (0.09 if left else tall / 2), lines, ha="left" if left else "center",
                va="top" if left else "center", fontsize=6.5 if left else 7.5, linespacing=1.2)

    def arrow(x: float, y0: float, y1: float) -> None:
        ax.annotate("", xy=(x + 0.5, y1), xytext=(x + 0.5, y0),
                    arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0})
    for i, c in enumerate(collections):
        part = table[table["collection"] == c]
        available = int(part.loc[part["stage"] == "available", "patients"].sum())
        done = part[part["stage"] == "analysed"].iloc[0]
        lost = int(part.loc[part["stage"] == "excluded", "patients"].sum())
        top = height - 0.3
        ax.text(i + 0.5, height - 0.14, names[c], ha="center", va="center", fontsize=8.5, fontweight="bold")
        box(i, top, 0.55, f"Patients available\nn = {available:,}")
        arrow(i, top - 0.55, top - 0.85)
        box(i, top - 0.85, middle, "\n".join([f"Excluded, n = {lost:,}", *excluded[c]]), left=True)
        arrow(i, top - 0.85 - middle, top - 1.15 - middle)
        box(i, top - 1.15 - middle, 0.62, f"Analysed\nn = {int(done['patients']):,}\n{event}: {int(done['events']):,}")
    return save(fig, stem, formats, dpi)


# ------------------------------------------------------------------------------------------------- Fig 2
def design(stem: Path, study: str, formats: Sequence[str], dpi: int) -> list[str]:
    """Schematic: pipeline (a) and the leave-one-collection-out folds (b). Holds no result."""
    plt = figs._plt()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(DOUBLE, 4.2), gridspec_kw={"height_ratios": [1.1, 1]})
    for a in (ax, bx):
        a.set_xlim(-0.5, 100.5)
        a.set_ylim(-0.5, 40)
        a.axis("off")

    def box(a, x: float, y: float, w: float, h: float, text: str, face: Any = "white", size: float = 7) -> None:
        a.add_patch(plt.Rectangle((x, y), w, h, facecolor=face, edgecolor=INK, linewidth=0.7))
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25)

    def arrow(a, x0: float, y0: float, x1: float, y1: float) -> None:
        a.annotate("", xy=(x1, y1), xytext=(x0, y0),
                   arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0})
    blue, orange, green = tint("#2a78d6"), tint("#eb6834"), tint("#1baf7a")
    extra = "\n\nExternal test:\nTCGA" if study == "receptor" else ""
    box(ax, 0, 6, 17, 28, "Public collections\n\nDuke\nI-SPY2\nI-SPY1 + NACT\n(UCSF)" + extra)
    arrow(ax, 17, 20, 21, 20)
    box(ax, 21, 6, 20, 28, "Preparation\n\ncommon orientation\nphases by time:\npre, early, late\nlesion mask\nlesion-centred crop")
    image = "3D CNN\npre, early, late, enhancement\nmulti-task heads, 5 seeds"
    arrow(ax, 41, 27, 47, 27)
    box(ax, 47, 21, 26, 14, image, blue)
    baseline = "Receptor baseline\nHR, HER2, age\n(logistic regression)" if study == "pcr" else "Age baseline\n(logistic regression)"
    box(ax, 47, 3, 26, 13, baseline, orange)
    ax.plot([9, 9, 44], [6, 1, 1], color=INK, linewidth=0.7)
    ax.plot([44, 44], [1, 9.5], color=INK, linewidth=0.7)
    arrow(ax, 44, 9.5, 47, 9.5)
    arrow(ax, 73, 28, 80, 24)
    arrow(ax, 73, 9.5, 80, 16)
    outcome = "pCR" if study == "pcr" else "receptor status\nand subtype"
    use = "Fusion\nα · image +\n(1 − α) · baseline" if study == "pcr" else "Image alone (primary)\nor fused with age\n(secondary)"
    box(ax, 80, 8, 20, 24, f"{use}\n\nprobability of\n{outcome}", green, 6.5)
    names = ("I-SPY2", "Duke", "UCSF")
    bx.text(47, 37, "Outer folds: one collection held out", ha="center", va="center", fontsize=8)
    for i in range(3):
        y = 24 - i * 11.5
        bx.text(13, y + 4.5, f"Fold {i + 1}", ha="right", va="center", fontsize=7.5)
        for j, name in enumerate(names):
            held = i == j
            box(bx, 15 + j * 16, y, 15, 9, name + ("\nheld-out test" if held else "\ntraining"),
                tint("#eb6834", 0.55) if held else tint("#52514e", 0.88), 6.5)
        arrow(bx, 63, y + 4.5, 67, y + 4.5)
    box(bx, 67, 1, 33, 32, "Inside the training collections only\n(patient-grouped, stratified):\ncheckpoint, recalibration, fusion\n"
        "weight α and decision threshold\n\nHeld-out collection: used once", size=7)
    _panel(ax, "a", 0.0)
    _panel(bx, "b", 0.0)
    return save(fig, stem, formats, dpi)


# ------------------------------------------------------------------------------------------------- Fig 3
def roc_panels(stem: Path, panels: Sequence[Mapping[str, Any]], ncols: int, formats: Sequence[str], dpi: int) -> list[str]:
    """``panels``: ``title`` and ``curves`` (``label, style, grid, tpr, lo, hi, op_fpr, op_tpr``) or ``pending``."""
    plt = figs._plt()
    nrows = -(-len(panels) // ncols)
    side = DOUBLE / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE, (side + 0.32) * nrows), squeeze=False)
    small = ncols > 3
    for i, (ax, panel) in enumerate(zip(axes.flat, panels)):
        figs._axes(ax)
        ax.set_title(panel["title"], fontsize=7 if small else 8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ticks = [0, 0.5, 1] if small else [0, 0.25, 0.5, 0.75, 1]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        if i // ncols == nrows - 1:
            ax.set_xlabel("1 − Specificity")
        if i % ncols == 0:
            ax.set_ylabel("Sensitivity")
        if panel.get("pending"):
            ax.text(0.5, 0.5, "Pending", ha="center", va="center", color=MUTED, fontsize=9)
            continue
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.6, linestyle=":")
        for c in panel["curves"]:
            if np.isfinite(c["lo"]).all():
                ax.fill_between(c["grid"], c["lo"], c["hi"], color=tint(c["style"][0], 0.85), linewidth=0, zorder=1)
        for c in panel["curves"]:
            color, ls, marker = c["style"]
            if np.isfinite(c["lo"]).all():       # opaque tints hide each other: outline every band
                for edge in ("lo", "hi"):
                    ax.plot(c["grid"], c[edge], color=tint(color, 0.5), linewidth=0.4, zorder=2)
            ax.plot(c["grid"], c["tpr"], color=color, linestyle=ls, linewidth=1.3, label=c["label"], zorder=3)
            ax.plot([c["op_fpr"]], [c["op_tpr"]], marker=marker, color=color, markeredgecolor="white",
                    markeredgewidth=0.6, markersize=5.5, linestyle="none", zorder=4)
        ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor="none", fontsize=5.8 if small else 6.2,
                  handlelength=2.4, borderpad=0.2, labelspacing=0.3)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    if len(panels) <= 4:
        for ax, letter in zip(axes.flat, "abcd"):
            _panel(ax, letter)
    else:
        for row, letter in zip(axes, "abcd"):
            _panel(row[0], letter)
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    return save(fig, stem, formats, dpi)


# ------------------------------------------------------------------------------------------------- Fig 4, S2
def forest_panels(stem: Path, panels: Sequence[Mapping[str, Any]], formats: Sequence[str], dpi: int) -> list[str]:
    """``panels``: ``title, xlabel, reference, rows``. Row kinds: ``header`` (label), ``study`` (label, estimate, lo, hi),
    ``pooled`` (the same, drawn as a diamond), ``interval`` (label, lo, hi: the prediction interval), ``pending``
    and ``absent`` (label; the collection does not record the target). Each panel has its own value column on the right; prediction intervals are cut at ``xlim``."""
    from mribreast.reporting.stats import format_ci

    plt = figs._plt()
    longest = max(len(p["rows"]) for p in panels)
    one = len(panels) == 1
    fig, axes = plt.subplots(1, len(panels), figsize=(DOUBLE, max(1.7, 0.19 * longest + 0.75)), squeeze=False)
    for ax, panel, letter in zip(axes.flat, panels, "abcd"):
        rows = panel["rows"]
        figs._axes(ax)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        finite, spans = [panel["reference"]], []
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            kind = r["kind"]
            if kind == "header":
                continue
            if kind == "interval" and np.isfinite(r["lo"]):
                spans += [r["lo"], r["hi"]]
                ax.plot([r["lo"], r["hi"]], [y, y], color=MUTED, linewidth=1.0, linestyle=(0, (3, 1.5)))
            if kind in ("pending", "absent", "interval") or not np.isfinite(r["estimate"]):
                continue
            finite += [v for v in (r["estimate"], r["lo"], r["hi"]) if np.isfinite(v)]
            if kind == "pooled":
                ax.fill([r["lo"], r["estimate"], r["hi"], r["estimate"]], [y, y + 0.28, y, y - 0.28], color=INK,
                        linewidth=0, zorder=3)
            else:
                ax.plot([r["lo"], r["hi"]], [y, y], color=INK, linewidth=0.9)
                ax.plot([r["estimate"]], [y], marker="s", color=INK, markersize=3.8, linestyle="none", zorder=3)
        limits = panel["xlim"]          # only a prediction interval may be cut
        lo = min([*finite, *(max(limits[0], v) for v in spans)])
        hi = max([*finite, *(min(limits[1], v) for v in spans)])
        pad = 0.04 * (hi - lo or 1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.axvline(panel["reference"], color=MUTED, linewidth=0.7, linestyle=":")
        ax.set_ylim(len(rows) - longest - 0.7, len(rows) - 0.3)      # the same row height in every panel
        ys = np.arange(len(rows))[::-1]
        ax.set_yticks(ys, labels=[r["label"] for r in rows], fontsize=6.5)
        for text, r in zip(ax.get_yticklabels(), rows):
            if r["kind"] in ("header", "pooled"):
                text.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(panel["xlabel"])
        ax.set_title(panel["title"], loc="left", fontsize=8)
        for y, r in zip(ys, rows):
            value = {"header": "", "pending": "pending", "absent": "not recorded"}.get(r["kind"])
            if r["kind"] == "interval":
                value = format_ci(0, r["lo"], r["hi"]).split(" ", 1)[1].strip("()") if np.isfinite(r["lo"]) else "undefined"
            if value is None:
                value = format_ci(r["estimate"], r["lo"], r["hi"]) if np.isfinite(r["estimate"]) else "not estimable"
            ax.text(1.02, y, value, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.3)
        if not one:
            ax.text(-0.02, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
    fig.tight_layout(w_pad=1.2)
    return save(fig, stem, formats, dpi)


# ------------------------------------------------------------------------------------------------- Fig 5
def _calibration(ax, hist, panel: Mapping[str, Any], outcome: str, first: bool) -> None:
    for a in (ax, hist):
        figs._axes(a)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.6, linestyle=":")
    bins = np.linspace(0, 1, 21)
    n = max(1, len(panel["series"]))
    for i, s in enumerate(panel["series"]):
        color, ls, marker = s["style"]
        d = s["bins"]
        ax.errorbar(d["predicted"], d["observed"],
                    yerr=[np.clip(d["observed"] - d["observed_lo"], 0, None), np.clip(d["observed_hi"] - d["observed"], 0, None)],
                    fmt=marker, color=color, markersize=3.5, elinewidth=0.6, capsize=1.5, linestyle="none")
        if np.isfinite(s["curve_y"]).all():
            ax.plot(s["curve_x"], s["curve_y"], color=color, linestyle=ls, linewidth=1.2)
        counts = np.histogram(s["prob"], bins=bins)[0]
        width = (bins[1] - bins[0]) / n
        hist.bar(bins[:-1] + i * width, counts / max(1, counts.sum()), width=width * 0.85, align="edge", color=color, linewidth=0)
    for a in (ax, hist):
        a.set_xlim(-0.02, 1.02)
        a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(panel["title"], fontsize=8)
    ax.tick_params(labelbottom=False)
    hist.set_xlabel(f"Predicted probability of {outcome}")
    if first:
        ax.set_ylabel("Observed proportion")
        hist.set_ylabel("Fraction")


def calibration_dca(stem: Path, panel: Mapping[str, Any], decision: Mapping[str, Any], outcome: str,
                    formats: Sequence[str], dpi: int) -> list[str]:
    """**a** calibration of one model on every held-out collection; **b** decision curve on the primary collection
    (``decision``: ``title, grid, treat_all, series[label, style, net_benefit]``)."""
    plt = figs._plt()
    fig = plt.figure(figsize=(DOUBLE, 3.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.1, wspace=0.28)
    ax, hist = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    _calibration(ax, hist, panel, outcome, True)
    _series_legend(ax, panel["series"])
    _panel(ax, "a")
    bx = fig.add_subplot(grid[:, 1])
    figs._axes(bx)
    for s in decision["series"]:
        bx.plot(decision["grid"], s["net_benefit"], color=s["style"][0], linestyle=s["style"][1], linewidth=1.3, label=s["label"])
    bx.plot(decision["grid"], decision["treat_all"], color=MUTED, linestyle=(0, (1, 1)), linewidth=1.0,
            label=f"Assume {outcome} in all")
    bx.axhline(0, color=INK, linewidth=0.7, label=f"Assume {outcome} in none")
    top = max([0.05] + [float(np.nanmax(s["net_benefit"])) for s in decision["series"]] + [float(np.nanmax(decision["treat_all"]))])
    bx.set_ylim(-0.06, top * 1.08)
    bx.set_xlim(decision["grid"][0], decision["grid"][-1])
    bx.set_xlabel("Threshold probability")
    bx.set_ylabel("Net benefit")
    bx.set_title(decision["title"], fontsize=8)
    bx.legend(loc="upper right", frameon=False, handlelength=2.6)
    _panel(bx, "b")
    return save(fig, stem, formats, dpi)


def _series_legend(ax, series: Sequence[Mapping[str, Any]]) -> None:
    from matplotlib.lines import Line2D

    ax.legend([Line2D([], [], color=s["style"][0], linestyle=s["style"][1], marker=s["style"][2], markersize=3.5, linewidth=1.2)
               for s in series], [s["label"] for s in series], loc="upper left", frameon=False, handlelength=2.8)


def calibration_confusion(stem: Path, panel: Mapping[str, Any] | None, matrix: Mapping[str, Any] | None, outcome: str,
                          formats: Sequence[str], dpi: int) -> list[str]:
    """**a** calibration per held-out collection; **b** confusion matrix (``counts, names, title, aucs``). ``None`` =
    pending panel."""
    from matplotlib.colors import LinearSegmentedColormap

    plt = figs._plt()
    fig = plt.figure(figsize=(DOUBLE, 3.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.1, wspace=0.42)
    ax, hist = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    if panel is None:
        ax.text(0.5, 0.5, "Pending", ha="center", va="center", color=MUTED)
        hist.axis("off")
    else:
        _calibration(ax, hist, panel, outcome, True)
        _series_legend(ax, panel["series"])
    _panel(ax, "a")
    bx = fig.add_subplot(grid[:, 1])
    if matrix is None:
        bx.text(0.5, 0.5, "Pending", ha="center", va="center", color=MUTED)
        bx.set_xticks([])
        bx.set_yticks([])
    else:
        counts = np.asarray(matrix["counts"], dtype=float)
        share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        bx.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff", "#2a78d6"]), vmin=0, vmax=1)
        for i in range(len(counts)):
            for j in range(len(counts)):
                bx.text(j, i, f"{int(counts[i, j])}\n{100 * share[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if share[i, j] > 0.75 else INK)
        k = np.arange(len(counts))
        bx.set_xticks(k, labels=matrix["names"], fontsize=6.3)
        bx.set_yticks(k, labels=[f"{n}\nAUC {a}" for n, a in zip(matrix["names"], matrix["aucs"])], fontsize=6.3)
        bx.set_xlabel("Predicted subtype")
        bx.set_ylabel("True subtype (one-vs-rest AUC)")
        bx.set_title(matrix["title"], fontsize=8)
        for side in bx.spines.values():
            side.set_color(GRID)
        bx.tick_params(length=0)
    _panel(bx, "b")
    return save(fig, stem, formats, dpi)


# ------------------------------------------------------------------------------------------------- Fig 6
def cases(stem: Path, rows: Sequence[str], columns: Sequence[str], cells: Mapping[tuple[int, int], Mapping[str, Any]],
          formats: Sequence[str], dpi: int) -> list[str]:
    """Grid of cases: image with the lesion contour, and the same slice with Grad-CAM. Cells: ``image, mask, cam,
    spacing_mm, text``; a grid position without a patient stays empty."""
    plt = figs._plt()
    n_rows, n_cols = len(rows), len(columns)
    side = (DOUBLE - 0.55) / (2 * n_cols)
    fig, axes = plt.subplots(n_rows, 2 * n_cols, figsize=(DOUBLE, n_rows * (side + 0.2) + 0.35), squeeze=False,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.24, "left": 0.07, "right": 1, "top": 0.93, "bottom": 0.01})
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for i, name in enumerate(rows):
        axes[i, 0].set_ylabel(name, fontsize=7, fontweight="bold")
        axes[i, 0].text(-0.12, 1.02, "abcdefgh"[i], transform=axes[i, 0].transAxes, fontsize=10, fontweight="bold", ha="right",
                        va="bottom")
        for j in range(n_cols):
            pair = axes[i, 2 * j], axes[i, 2 * j + 1]
            cell = cells.get((i, j))
            if cell is None:
                pair[0].text(0.5, 0.5, "None", transform=pair[0].transAxes, ha="center", va="center", fontsize=6, color=MUTED)
                continue
            image = np.asarray(cell["image"], dtype=float)
            lo, hi = np.percentile(image, [1, 99.5])
            gray = np.clip((image - lo) / (hi - lo or 1), 0, 1)
            pair[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
            if 0 < np.asarray(cell["mask"]).mean() < 1:
                pair[0].contour(np.asarray(cell["mask"], dtype=float), levels=[0.5], colors="#eda100", linewidths=0.7)
            heat = plt.get_cmap("inferno")(np.asarray(cell["cam"], dtype=float))[..., :3]     # blended here: no alpha in EPS
            weight = 0.55 * np.asarray(cell["cam"], dtype=float)[..., None]
            pair[1].imshow(gray[..., None] * (1 - weight) + heat * weight)
            pair[0].set_title(cell["text"], fontsize=5.6, loc="left", pad=2)
            bar = 20 / float(cell["spacing_mm"])                 # 20 mm scale bar
            if bar < 0.8 * image.shape[1]:
                y = image.shape[0] * 0.93
                pair[0].plot([2, 2 + bar], [y, y], color="white", linewidth=1.4)
    for j, name in enumerate(columns):
        box = axes[0, 2 * j].get_position(), axes[0, 2 * j + 1].get_position()
        fig.text((box[0].x0 + box[1].x1) / 2, 0.985, name, ha="center", va="top", fontsize=7)
    return save(fig, stem, formats, dpi)
