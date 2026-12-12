#!/usr/bin/env python3
"""
Two-panel academic CDF of per-window session-sticky load imbalance, one panel
per production trace (Trace 1 and Trace 2). Both replay a 2-hour window under
session-sticky, input-only routing and score the busiest instance's total tokens
divided by the mean across instances (max/mean) per 60s window (CDF over 120
one-minute windows).

Combines workload-token-imbalance-cdf (Trace 1) and
workload-token-imbalance-cdf-trace2 (Trace 2) on shared axes for side-by-side
comparison. Reads their CSVs from SSCHED_FIG_DATA_DIR and writes
workload-token-imbalance-cdf-two-traces.{pdf,png} into SSCHED_FIG_OUT_DIR.
"""

# -- Section 1: Imports -------------------------------------------------------

import os
import shutil
import tempfile
from pathlib import Path

import tools as T

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ssched-matplotlib"),
)

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False

# -- Section 2: Style Config --------------------------------------------------

FONTSIZE = 10.5
LINEWIDTH = 0.9
YLABEL_SZ = FONTSIZE
XLABEL_SZ = FONTSIZE
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
MARKER_SZ = 2.8

LATEX_COL = 237.13594
WF = 1.1
HF = 0.26
DPI = 1000
LATEX_PREAMBLE = r"\usepackage{times}"

# Use real LaTeX/Times when a tex toolchain is present; otherwise fall back to
# matplotlib's stix-serif so the script still runs (and renders the same layout).
USETEX = shutil.which("latex") is not None

CURVE_STYLE = dict(color="#1f77b4", linestyle="-", marker="o")

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": FONTSIZE,
    "text.usetex": USETEX,
    "text.latex.preamble": LATEX_PREAMBLE,
    "axes.labelsize": FONTSIZE,
    "xtick.labelsize": XTICK_SZ,
    "ytick.labelsize": YTICK_SZ,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

mpl.rcParams.update(RC)

# -- Section 3: Helpers -------------------------------------------------------


def get_figsize(columnwidth, wf=0.5, hf=(5.0**0.5 - 1.0) / 2.0):
    """Convert LaTeX column width in points to matplotlib inches."""
    inches_per_pt = 1.0 / 72.27
    fig_width = columnwidth * wf * inches_per_pt
    fig_height = columnwidth * hf * inches_per_pt
    return [fig_width, fig_height]


def cdf_transform(raw):
    """Return sorted samples and a 0..1 empirical CDF."""
    x = np.sort(np.asarray(raw, dtype=np.float64))
    if len(x) <= 1:
        return x, np.ones_like(x)
    y = np.arange(len(x), dtype=np.float64) / (len(x) - 1)
    return x, y


def adjust_ax_style(ax):
    """Apply publication spine/tick/grid styling to an Axes."""
    ax.tick_params(axis="y", labelsize=YTICK_SZ)
    ax.tick_params(axis="y", which="major", pad=3.0, labelsize=YTICK_SZ)
    ax.yaxis.set_tick_params(width=0.2)

    ax.tick_params(axis="x", labelsize=XTICK_SZ)
    ax.tick_params(which="major", length=0, axis="x", pad=3.0, labelcolor="black")
    ax.tick_params(which="minor", length=0, axis="x")
    ax.tick_params(which="major", length=2, axis="y", pad=3.0, labelcolor="black")
    ax.tick_params(which="minor", length=0, axis="y")

    for spine in ax.spines.values():
        spine.set_linewidth(0.3)
    for side in ("top", "right"):
        ax.spines[side].set_linewidth(0.0)

    ax.minorticks_off()
    ax.yaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)
    ax.xaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)


def load_imbalance(path):
    """Load the per-window max/mean imbalance samples from a CSV."""
    return pd.read_csv(path)["imbalance"].to_numpy()

# -- Section 4: Draw Functions -----------------------------------------------


def draw_load_imbalance_cdf(ax, values, title, show_ylabel=True):
    """Draw one trace's load-imbalance CDF on *ax*."""
    x, y = cdf_transform(values)
    step = max(1, len(x) // 10)
    ax.plot(
        x,
        y,
        linewidth=LINEWIDTH,
        markevery=step,
        markersize=MARKER_SZ,
        zorder=3,
        **CURVE_STYLE,
    )

    ax.text(
        0.06, 0.90, title,
        transform=ax.transAxes, ha="left", va="top", fontsize=FONTSIZE,
    )

    ax.set_xlim(1.0, 2.4)
    ax.set_ylim(0, 1)
    ax.set_xticks([1.0, 1.5, 2.0])
    ax.set_xticklabels(["1", "1.5", "2"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    if show_ylabel:
        ax.set_ylabel("CDF", fontsize=YLABEL_SZ, labelpad=4)
    else:
        ax.set_ylabel("")
    adjust_ax_style(ax)

# -- Section 5: Main ----------------------------------------------------------


if __name__ == "__main__":
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    output_stem = T.out_dir() / script_path.stem
    TRACE_SOURCES = [
        ("Trace 1", data_dir / "workload-token-imbalance-cdf.csv"),
        ("Trace 2", data_dir / "workload-token-imbalance-cdf-trace2.csv"),
    ]

    context = ["science", "high-vis"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(context):
        mpl.rcParams.update(RC)
        fig = plt.figure(constrained_layout=False)
        spec = gridspec.GridSpec(ncols=2, nrows=1, figure=fig, width_ratios=[1, 1])
        fig.set_size_inches(get_figsize(LATEX_COL, wf=WF, hf=HF))
        fig.subplots_adjust(wspace=0.16, bottom=0.32, top=0.97, left=0.13, right=0.98)

        ax_left = fig.add_subplot(spec[0])
        ax_right = fig.add_subplot(spec[1], sharey=ax_left)

        (left_label, left_path), (right_label, right_path) = TRACE_SOURCES
        draw_load_imbalance_cdf(
            ax_left, load_imbalance(left_path), title=left_label, show_ylabel=True,
        )
        draw_load_imbalance_cdf(
            ax_right, load_imbalance(right_path), title=right_label, show_ylabel=False,
        )
        ax_right.tick_params(labelleft=False)

        fig.supxlabel(
            "per-window load imbalance (max/mean)", fontsize=XLABEL_SZ, y=0.02,
        )

        for ext in T.output_formats():
            fig.savefig(f"{output_stem}.{ext}", dpi=DPI, format=ext, bbox_inches="tight")
        print(f"[Saved] {output_stem} ({', '.join(T.output_formats())})")
        plt.close(fig)
