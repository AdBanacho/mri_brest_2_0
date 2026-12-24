#!/usr/bin/env python3
"""Figure 2: pipeline overview (a) with an example case (b), for the manuscript.

Not part of ``python -m mribreast paper``: Figure 2 is a hand-made item (``figures-and-tables.md``).
This script draws it in the same style as the generated figures (174 mm, 6-9 pt sans-serif, bold
lowercase panel letters, branch colours of ``reporting/paper_figures.py``) and writes
``fig2_pipeline.pdf`` + a 600 dpi ``fig2_pipeline.png`` next to itself. Panel a is a schematic (no patient
data) and is regenerated with ``python docs/article/figures/make_fig2.py``.

Panel a shows the flow as implemented on 2026-12-22 (``pipeline.sh``, ``docs/imaging.md`` sections 2, 4 and 9,
``docs/protocol.md`` section 9, ``configs/campaign/base.conf``): Duke and the external cohorts -> preparation on
the HPC cluster (DICOM -> NIfTI with the slice order recorded; Duke boxes read with the data owner's convention,
``box_convention=tcia``; external series reoriented to the Duke axes; deterministic cache) -> MRI and tabular
branches inside the patient-grouped nested cross-validation -> late fusion -> decision; below, the external
check of the frozen Duke MRI models (image branch only, surrogate variables, no Oncotype result).
``--n_patients`` adds the analysed cohort size to the evaluation text (take it from Figure 1 of the v2 run).

Panel b needs a real Duke case, which only exists where the images are (Helios scratch):

  python docs/article/figures/make_fig2.py \\
      --phases pre.nii.gz post1.nii.gz post2.nii.gz post3.nii.gz \\
      --workbook_box SR ER SC EC SS ES \\        # the Annotation_Boxes.xlsx row (Start/End Row, Column, Slice)
      --image_root <duke nifti root> --series_uid <pre-contrast series UID> \\   # slice order from the sidecar
      --patient Breast_MRI_XXX \\
      --predictions runs/campaign_v2/validation/<B1 train_id>/ev-a0.5-<hash>/predictions_validation.csv

``--workbook_box`` reads the workbook numbers exactly as the pipeline does (``box_convention=tcia``: 1-based on
every axis, slice range flipped when the series' slice 1 (DICOM InstanceNumber) is its highest; ``imaging.annotations``). Without
``--image_root``/``--series_uid`` pass ``--slice_order ascending|descending``. ``--box C0 C1 R0 R1 S0 S1`` still
takes 0-based inclusive *array* indices (axes 0, 1, 2) for a box that is already converted. Never pass workbook
numbers to ``--box``: that is the v1 reading, wrong in every descending series (32 of 40 randomly sampled series;
replace the count in panel a with the full-cohort one after the new conversion, ``docs/imaging.md`` section 4).

``--predictions`` prints that patient's out-of-fold p_MRI, p_tabular, p_fused, threshold decision and true RS
group under the case. Use the v2 reference evaluation; the v1 files (``runs/archive/oncotype_v1/validation/``,
read only) used the old box reading. Without ``--phases`` panel b shows a SYNTHETIC phantom, stamped as such: it
illustrates the layout only and must be replaced before submission.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

MM = 1 / 25.4
DOUBLE = 174 * MM
INK = "#0b0b0b"
MUTED = "#52514e"
LINE = "#8a8984"
IMAGE_C = "#2a78d6"     # paper_figures.BRANCH_STYLE["image"]
TABULAR_C = "#eb6834"   # ["tabular"]
FUSION_C = "#1baf7a"    # ["fusion"]
EVAL_C = "#6250d6"      # paper_figures.EXTRA[0]
HERE = os.path.dirname(os.path.abspath(__file__))


def _plt():
    import logging

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


# ----------------------------------------------------------------------------- panel a
def _box(ax, x, y, w, h, title, body, colour, fill_alpha=0.10):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                linewidth=0.8, edgecolor=colour, facecolor=colour, alpha=fill_alpha))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                linewidth=0.8, edgecolor=colour, facecolor="none"))
    ax.text(x + w / 2, y + h - 0.028, title, ha="center", va="top", fontsize=7, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=6, color=MUTED, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, colour=LINE, label=None, label_dy=0.018):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + label_dy, label, ha="center", va="bottom", fontsize=6.5,
                color=colour, fontweight="bold")


def _frame(ax, x, y, w, h, colour, dashed=True, fill_alpha=0.05):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", linewidth=0,
                                facecolor=colour, alpha=fill_alpha))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", linewidth=0.8,
                                edgecolor=colour, facecolor="none", linestyle=(0, (3, 2)) if dashed else "-"))


def draw_pipeline(ax, n_patients=None):
    """Data -> preparation -> (nested CV: tabular and MRI branches -> fusion -> decision); external check below."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # rows (y) and columns (x)
    y_tab, h_tab = 0.60, 0.235            # tabular row
    y_img, h_img = 0.295, 0.265           # MRI row
    y_ext, h_ext = 0.0, 0.205             # external row (outside the cross-validation)
    x_dat, w_dat = 0.0, 0.150
    x_prep, w_prep = 0.172, 0.168
    x_cv = 0.358
    x_pre, w_pre = 0.372, 0.172
    x_mod, w_mod = 0.566, 0.142
    x_fus, w_fus = 0.756, 0.116
    x_dec, w_dec = 0.884, 0.111
    # data sources
    _box(ax, x_dat, y_img, w_dat, y_tab + h_tab - y_img, "Duke cohort",
         "Duke-Breast-Cancer-\nMRI (TCIA)\n922 patients, 261\nwith Oncotype RS\n\nDCE-MRI, 1.5 T / 3 T\n"
         "lesion boxes\n(annotation workbook)\n\nclinical workbook\nradiomic features", MUTED, 0.07)
    _box(ax, x_dat, y_ext, w_dat, h_ext, "External cohorts",
         "TCGA-BRCA, I-SPY2,\nMAMA-MIA (I-SPY1,\nNACT): no clinical\nOncotype result", MUTED, 0.07)
    # preparation on the cluster (images only)
    _box(ax, x_prep, y_ext, w_prep, y_img + h_img - y_ext, "Preparation (HPC)",
         "DICOM → NIfTI per phase,\nslice order recorded\n\nDuke boxes read as\npublished: 1-based,\n"
         "slice range flipped in\ndescending series\n(32 of 40 sampled)\n\nexternal series\nreoriented to Duke axes\n\n"
         "deterministic cache", MUTED, 0.07)
    # nested cross-validation frame (Duke only)
    top = y_tab + h_tab + 0.105
    _frame(ax, x_cv, y_img - 0.03, 1.0 - x_cv - 0.002, top - (y_img - 0.03), EVAL_C)
    cohort = f"n = {n_patients}, " if n_patients else ""
    ax.text(x_cv + (1.0 - x_cv) / 2, top - 0.018,
            f"Duke: patient-grouped nested cross-validation ({cohort}5 outer folds)\n"
            "checkpoint and threshold chosen on inner patients; one out-of-fold prediction per patient",
            ha="center", va="top", fontsize=6.1, color=INK, linespacing=1.3)
    # tabular branch
    _box(ax, x_pre, y_tab, w_pre, h_tab, "Tabular preprocessing",
         "median / mode imputation\nstandardise, one-hot\nfit on training\npatients only", TABULAR_C)
    _box(ax, x_mod, y_tab, w_mod, h_tab, "Tabular model",
         "LASSO selection\n(patient-grouped CV)\n→ XGBoost", TABULAR_C)
    # MRI branch
    _box(ax, x_pre, y_img, w_pre, h_img, "MRI preprocessing",
         "4 DCE phases (pre + 3 post)\nz-score per volume\nresize to 256×256×64\ntraining only: erase one\n"
         "background cuboid\n(never the lesion box)", IMAGE_C)
    _box(ax, x_mod, y_img, w_mod, h_img, "MRI model",
         "3D DenseNet121\n4-channel input\ncheckpoint chosen on\ninner patients", IMAGE_C)
    # fusion and decision (span both rows)
    yf, hf = y_img + 0.06, y_tab + h_tab - y_img - 0.12
    _box(ax, x_fus, yf, w_fus, hf, "Late fusion",
         "p = α·p$_{MRI}$\n+ (1 − α)·p$_{tab}$\n\nα = 0.5, fixed\nbefore results", FUSION_C)
    _box(ax, x_dec, yf, w_dec, hf, "Decision",
         "threshold per fold\n(max. balanced\naccuracy on\ninner patients)\n\nRS ≤ 18: low\nRS > 18: high", FUSION_C)
    # external check (frozen Duke MRI models; outside the cross-validation)
    x_xc = x_pre
    _box(ax, x_xc, y_ext, 1.0 - x_xc - 0.002, h_ext, "External check (surrogate analysis)",
         "Duke MRI models of the 5 folds applied unchanged (mean probability, Duke threshold);\n"
         "MRI branch only, nothing refitted or tuned. Score vs HR, HER2, pCR, grade and the\n"
         "TCGA research recurrence score (not the clinical Oncotype DX test)", EVAL_C, 0.08)
    # arrows: data -> preparation / tabular branch
    _arrow(ax, x_dat + w_dat, y_img + 0.10, x_prep, y_img + 0.10)
    _arrow(ax, x_dat + w_dat, y_ext + h_ext / 2, x_prep, y_ext + h_ext / 2)
    _arrow(ax, x_dat + w_dat, y_tab + h_tab / 2, x_pre, y_tab + h_tab / 2, LINE)
    ax.text((x_dat + w_dat + x_cv) / 2 - 0.01, y_tab + h_tab / 2 + 0.012, "clinical +\nradiomic features",
            ha="center", va="bottom", fontsize=5.8, color=MUTED, linespacing=1.15)
    # preparation -> MRI branch, -> external check
    _arrow(ax, x_prep + w_prep, y_img + h_img / 2, x_pre, y_img + h_img / 2)
    _arrow(ax, x_prep + w_prep, y_ext + h_ext / 2, x_xc, y_ext + h_ext / 2)
    # within branches
    _arrow(ax, x_pre + w_pre, y_tab + h_tab / 2, x_mod, y_tab + h_tab / 2)
    _arrow(ax, x_pre + w_pre, y_img + h_img / 2, x_mod, y_img + h_img / 2)
    # branches -> fusion -> decision
    _arrow(ax, x_mod + w_mod, y_tab + h_tab / 2, x_fus, yf + hf * 0.75, TABULAR_C)
    ax.text(x_mod + w_mod + 0.004, y_tab + h_tab / 2 + 0.012, "p$_{tab}$", ha="left", va="bottom", fontsize=6.5,
            color=TABULAR_C, fontweight="bold")
    _arrow(ax, x_mod + w_mod, y_img + h_img / 2, x_fus, yf + hf * 0.25, IMAGE_C)
    ax.text(x_mod + w_mod + 0.004, y_img + h_img / 2 - 0.014, "p$_{MRI}$", ha="left", va="top", fontsize=6.5,
            color=IMAGE_C, fontweight="bold")
    _arrow(ax, x_fus + w_fus, yf + hf / 2, x_dec, yf + hf / 2, FUSION_C)
    # frozen MRI models -> external check
    xm = x_mod + w_mod / 2
    _arrow(ax, xm, y_img, xm, y_ext + h_ext, EVAL_C)
    ax.text(xm + 0.008, (y_img + y_ext + h_ext) / 2 - 0.012, "frozen Duke\nMRI models", ha="left", va="center",
            fontsize=5.8, color=EVAL_C, fontweight="bold", linespacing=1.15)


# ----------------------------------------------------------------------------- panel b
def synthetic_case(shape=(96, 96, 24), seed=7):
    """Breast-like phantom with a rim-enhancing lesion: wash-in then plateau. Illustration only."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]), np.linspace(-1, 1, shape[2]),
                          indexing="ij")
    breast = ((x / 0.85) ** 2 + ((y + 0.35) / 0.95) ** 2 < 1) & (y > -0.55)
    lesion_c = (0.15, 0.05, 0.0)
    r = np.sqrt(((x - lesion_c[0]) / 0.16) ** 2 + ((y - lesion_c[1]) / 0.13) ** 2 + ((z - lesion_c[2]) / 0.5) ** 2)
    lesion = r < 1
    rim = lesion & (r > 0.6)
    fgt = breast & (np.sin(9 * x + 3 * y) * np.cos(7 * y) > 0.55)
    phases = []
    for k, (enh_rim, enh_core, enh_fgt) in enumerate([(0, 0, 0), (1.6, 0.9, 0.25), (1.9, 1.2, 0.4), (1.9, 1.35, 0.5)]):
        v = np.where(breast, 0.55, 0.02) + np.where(fgt, 0.25 + enh_fgt, 0)
        v = v + np.where(lesion, 0.30 + enh_core, 0) + np.where(rim, enh_rim - enh_core, 0)
        phases.append(v + rng.normal(0, 0.04, shape))
    idx = np.argwhere(lesion)
    lo, hi = idx.min(0), idx.max(0)
    box = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])   # 0-based inclusive, like the Duke workbook
    return phases, box


def workbook_to_array_box(row, shape, descending, flipped=()):
    """Workbook numbers (SR, ER, SC, EC, SS, ES) -> 0-based inclusive array box (C0, C1, R0, R1, S0, S1), with the
    pipeline's own conversion (``box_convention=tcia``), so the figure shows the box the models were given."""
    from mribreast.imaging.annotations import mirror_box, to_array_box

    r0, r1, c0, c1, s0, s1 = row
    box = to_array_box(((c0, r0, s0), (c1 + 1, r1 + 1, s1 + 1)), "tcia", shape[2], descending)
    (a0, b0, z0), (a1, b1, z1) = mirror_box(box, shape, [a for a in flipped if a != 2])
    return a0, a1 - 1, b0, b1 - 1, z0, z1 - 1


def load_case(paths):
    import nibabel as nib

    vols = [np.asarray(nib.load(p).get_fdata(dtype=np.float32)) for p in paths]
    if len({v.shape for v in vols}) != 1:
        sys.exit("phases differ in shape: %s" % [v.shape for v in vols])
    return vols


def case_predictions(path, patient):
    rows = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["patient_id"] == patient:
                rows[row["branch"]] = row
    if not rows:
        sys.exit("patient %s not in %s" % (patient, path))
    return rows


def draw_case(fig, gs, phases, box, synthetic, preds=None, patient=None, rot90=1):
    import matplotlib.patches as mpatches

    c0, c1, r0, r1, s0, s1 = box
    s = (s0 + s1) // 2
    pre = phases[0]
    show = lambda v: np.rot90(v[:, :, s], rot90)   # noqa: E731
    lo, hi = np.percentile(np.stack([p[:, :, s] for p in phases]), [1, 99.5])
    names = ["Pre-contrast", "Post-contrast 1", "Post-contrast 2", "Post-contrast 3", "Post 1 − pre"]
    axes = []
    for i in range(5):
        ax = fig.add_subplot(gs[i])
        if i < 4:
            ax.imshow(show(phases[i]), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        else:
            d = show(phases[1] - pre)
            ax.imshow(d, cmap="gray", vmin=0, vmax=np.percentile(d, 99.5), interpolation="nearest")
        # box rectangle in display coordinates after rot90 (array axis 0 = column, axis 1 = row)
        n0, n1 = pre.shape[0], pre.shape[1]
        corners = np.array([[c0, r0], [c1 + 1, r1 + 1]], dtype=float)
        k = rot90 % 4
        if k == 0:
            xy = corners[:, [1, 0]]
        elif k == 1:
            xy = np.column_stack([corners[:, 0], n1 - corners[:, 1]])
        elif k == 2:
            xy = np.column_stack([n1 - corners[:, 1], n0 - corners[:, 0]])
        else:
            xy = np.column_stack([n0 - corners[:, 0], corners[:, 1]])
        (xa, ya), (xb, yb) = xy.min(0) - 0.5, xy.max(0) - 0.5
        ax.add_patch(mpatches.Rectangle((xa, ya), xb - xa, yb - ya, fill=False, edgecolor="#eda100", lw=0.9))
        ax.set_title(names[i], fontsize=6.5, color=INK, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        axes.append(ax)
    if synthetic:
        for ax in axes:
            ax.text(0.5, 0.06, "SYNTHETIC", transform=ax.transAxes, ha="center", va="bottom", fontsize=6,
                    color="#d1352b", fontweight="bold")
    # caption-free annotation below the strip: what is known about this case
    if preds:
        lab = int(float(next(iter(preds.values()))["label"]))
        part = []
        for b, nm in (("image", "p$_{MRI}$"), ("tabular", "p$_{tab}$"), ("fusion", "p$_{fused}$")):
            if b in preds:
                part.append("%s = %.2f" % (nm, float(preds[b]["prob_1"])))
        dec = int(float(preds["fusion"]["decision"])) if "fusion" in preds else None
        txt = "%s (fold %s, out-of-fold):  %s;  decision: %s;  true group: %s" % (
            patient, next(iter(preds.values()))["fold"], ",  ".join(part),
            {0: "low RS", 1: "high RS", None: "–"}[dec], {0: "RS ≤ 18", 1: "RS > 18"}[lab])
    elif synthetic:
        txt = ("Synthetic phantom (layout only). Replace with a Duke case: make_fig2.py --phases … --workbook_box … "
               "--image_root … --series_uid … --patient … --predictions …")
    else:
        txt = "%s; slice %d of the lesion box" % (patient or "Example case", s)
    axes[0].annotate(txt, xy=(0, 0), xycoords=axes[0].transAxes, xytext=(0, -9), textcoords="offset points",
                     ha="left", va="top", fontsize=6.3, color="#d1352b" if synthetic and not preds else INK)
    return axes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--phases", nargs=4, metavar="NIFTI", help="pre, post1, post2, post3 volumes of one study")
    ap.add_argument("--box", nargs=6, type=int, metavar=("C0", "C1", "R0", "R1", "S0", "S1"),
                    help="lesion box already in ARRAY indices, 0-based inclusive (axes 0, 1, 2)")
    ap.add_argument("--workbook_box", nargs=6, type=int, metavar=("SR", "ER", "SC", "EC", "SS", "ES"),
                    help="Annotation_Boxes.xlsx row as written (Start/End Row, Column, Slice); read with the "
                         "pipeline's box_convention=tcia")
    ap.add_argument("--image_root", help="Duke NIfTI root with _conversion/<uid>.json sidecars (slice order)")
    ap.add_argument("--series_uid", help="series whose sidecar gives the slice order (with --image_root)")
    ap.add_argument("--slice_order", choices=("ascending", "descending"),
                    help="slice order of the series, instead of --image_root/--series_uid (only for images on "
                         "the DICOM rows and columns, not converted to LPS)")
    ap.add_argument("--n_patients", type=int, help="analysed Duke patients, shown in panel a (from Figure 1)")
    ap.add_argument("--patient", help="patient id, e.g. Breast_MRI_123")
    ap.add_argument("--predictions", help="predictions_validation.csv of the reference evaluation (B1, alpha 0.5)")
    ap.add_argument("--rot90", type=int, default=1, help="quarter turns applied to the axial slice for display")
    ap.add_argument("--out", default=os.path.join(HERE, "fig2_pipeline"), help="output path without extension")
    args = ap.parse_args(argv)

    if args.phases:
        if bool(args.box) == bool(args.workbook_box):
            ap.error("--phases needs exactly one of --box (array indices) and --workbook_box (workbook numbers)")
        phases, synthetic = load_case(args.phases), False
        if args.box:
            box = tuple(args.box)
        else:
            order, flipped = args.slice_order, ()
            if order is None:
                if not (args.image_root and args.series_uid):
                    ap.error("--workbook_box needs --slice_order or --image_root with --series_uid")
                from mribreast.imaging.annotations import series_flipped_axes, series_slice_order
                order = series_slice_order(args.image_root, args.series_uid)
                flipped = series_flipped_axes(args.image_root, args.series_uid)
                if order not in ("ascending", "descending"):
                    ap.error(f"slice order of {args.series_uid} is {order!r} (sidecar missing or unordered): "
                             "re-run the Duke conversion or pass --slice_order")
            box = workbook_to_array_box(args.workbook_box, phases[0].shape, order == "descending", flipped)
    else:
        phases, box = synthetic_case()
        synthetic = True
    preds = case_predictions(args.predictions, args.patient) if args.predictions and args.patient else None
    if preds and synthetic:
        ap.error("--predictions belongs to a real case: give --phases and --box too")

    plt = _plt()
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(DOUBLE, 150 * MM))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[2.15, 1.0], hspace=0.13, left=0.02, right=0.98, top=0.975,
                     bottom=0.06)
    ax_a = fig.add_subplot(outer[0])
    draw_pipeline(ax_a, args.n_patients)
    strip = outer[1].subgridspec(1, 5, wspace=0.06)
    axes_b = draw_case(fig, strip, phases, box, synthetic, preds, args.patient, args.rot90)
    fig.text(0.004, 0.985, "a", fontsize=9, fontweight="bold", va="top")
    fig.text(0.012, axes_b[0].get_position().y1 + 0.035, "b", fontsize=9, fontweight="bold", va="top")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out + ".pdf")
    fig.savefig(args.out + ".png", dpi=600)
    plt.close(fig)
    print("wrote %s.pdf and %s.png (%s case)" % (args.out, args.out, "synthetic" if synthetic else "real"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
