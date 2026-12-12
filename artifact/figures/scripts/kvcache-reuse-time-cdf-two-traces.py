#!/usr/bin/env python3
"""
Two-trace KV-cache reuse-time CDF.

Reads one CSV per trace and writes
kvcache-reuse-time-cdf-two-traces.{pdf,png} in this directory.

The second trace intentionally points to the same CSV as the first trace for
now. Replace only the second path in TRACE_SPECS when the new trace arrives.
"""

# -- Section 1: Imports -------------------------------------------------------

from pathlib import Path

import tools as T

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter, NullFormatter

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False

# -- Section 2: Style Config --------------------------------------------------

FONTSIZE = 8
LINEWIDTH = 0.9
EMPH_LINEWIDTH = 1.1
YLABEL_SZ = FONTSIZE
XLABEL_SZ = FONTSIZE
TITLE_SZ = FONTSIZE
XTICK_SZ = FONTSIZE
YTICK_SZ = FONTSIZE
LEG_FONT = FONTSIZE

LATEX_COL = 237.13594
WF = 1.0
HF = 0.34

X_MIN = 1e-2
REF_X = 100.0
REF_Y = 90.0
P99_Y = 99.0
Y_MIN = 0.0
Y_MAX = 100.0
X_TICKS = (1e-1, 10, 100, 1000)
Y_TICKS = (0, 50, 90)
WSPACE = 0.20
LEFT_MARGIN = 0.12
RIGHT_MARGIN = 0.99
BOTTOM_MARGIN = 0.26
TOP_MARGIN = 0.88
TITLE_PAD = 1
LABEL_PAD = 2
TICK_PAD = 2
GRID_WIDTH = 0.1
REF_WIDTH = 0.35
P99_REF_WIDTH = 0.25
SPINE_WIDTH = 0.3
REF_COLOR = "#777777"
P99_COLOR = "#555555"

SERIES_STYLES = [
    dict(key="all", label="all", color="#222222", linestyle=(0, (4, 2)), linewidth=EMPH_LINEWIDTH),
    dict(key="intra", label="intra-session", color="#0072B2", linestyle="-", linewidth=LINEWIDTH),
    dict(key="content", label="inter-session", color="#009E73", linestyle="-", linewidth=LINEWIDTH),
    dict(key="system", label="system prompt", color="#D55E00", linestyle="-", linewidth=LINEWIDTH),
]

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# -- Section 3: Helpers -------------------------------------------------------


def get_figsize(columnwidth, wf=0.5, hf=(5.0**0.5 - 1.0) / 2.0):
    """Convert LaTeX column width (pt) to matplotlib figure size (inches)."""
    inches_per_pt = 1.0 / 72.27
    fig_width = columnwidth * wf * inches_per_pt
    fig_height = columnwidth * hf * inches_per_pt
    return [fig_width, fig_height]


def cdf(counts):
    """Return a 0-100 CDF from bucket counts."""
    cumulative = np.cumsum(counts)
    total = cumulative[-1]
    if total <= 0:
        return np.zeros_like(cumulative, dtype=float)
    return cumulative / total * 100.0


def percentile_x(edges, counts, finite, percentile):
    """Return the x-value where the CDF reaches percentile."""
    y = cdf(counts)
    return float(np.interp(percentile, y[finite], edges[finite]))


def adjust_ax_style(ax):
    """Apply publication spine/tick/grid styling to an Axes."""
    ax.tick_params(axis="x", labelsize=XTICK_SZ)
    ax.tick_params(axis="y", labelsize=YTICK_SZ)
    ax.tick_params(which="major", length=0, axis="x", pad=TICK_PAD, labelcolor="black")
    ax.tick_params(which="minor", length=0, axis="x")
    ax.tick_params(which="major", length=2, axis="y", pad=TICK_PAD, labelcolor="black")
    ax.tick_params(which="minor", length=0, axis="y")
    ax.xaxis.set_tick_params(width=0.2)
    ax.yaxis.set_tick_params(width=0.2)

    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)
    for name in ("top", "right"):
        ax.spines[name].set_linewidth(0.0)

    ax.minorticks_off()
    ax.yaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=GRID_WIDTH, zorder=0)
    ax.xaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=GRID_WIDTH, zorder=0)


def format_log_seconds(value, _position):
    """Format sparse log-second ticks compactly."""
    if value < 1:
        return f"{value:g}"
    return f"{value:g}"


def format_seconds(value):
    """Format a seconds value for compact in-plot annotations."""
    if value < 1000:
        return f"{value:.0f}s"
    return f"{value / 1000:.1f}ks"


def format_max_duration(value):
    """Format the tail max with human-scale units."""
    if value >= 3600:
        return f"{value / 3600:.1f}h"
    if value >= 60:
        return f"{value / 60:.1f}min"
    return f"{value:.0f}s"


def load_trace(csv_path):
    """Load one reuse-time trace CSV into arrays expected by draw_reuse_cdf."""
    frame = pd.read_csv(csv_path)
    edges = frame["bucket_upper_s"].to_numpy()
    finite = np.isfinite(edges)
    edges_s = edges

    intra = frame["intra"].to_numpy()
    content = frame["content"].to_numpy()
    system = frame["system"].to_numpy()
    all_reuse = intra + content + system
    populated = finite & (all_reuse > 0)
    # The log-bucket upper edge overstates the max (it can exceed the 2 h trace
    # window); the last populated bucket's lower edge is a provable bound.
    last_bucket = int(np.flatnonzero(populated).max())
    max_lower_s = float(edges_s[last_bucket - 1]) if last_bucket > 0 else 0.0

    return {
        "edges_s": edges_s,
        "finite": finite,
        "xmax": float(edges_s[populated].max()),
        "p99_all_s": percentile_x(edges_s, all_reuse, finite, P99_Y),
        "max_all_s": max_lower_s,
        "counts": {
            "all": all_reuse,
            "intra": intra,
            "content": content,
            "system": system,
        },
    }


# -- Section 4: Draw Functions -----------------------------------------------


def draw_reuse_cdf(ax, trace, title, show_y_label):
    """Draw one trace's reuse-time CDF on ax."""
    edges_s = trace["edges_s"]
    finite = trace["finite"]

    for style in SERIES_STYLES:
        y = cdf(trace["counts"][style["key"]])
        ax.plot(
            edges_s[finite],
            y[finite],
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            zorder=3,
        )

    ax.axhline(REF_Y, color=REF_COLOR, linewidth=REF_WIDTH, linestyle=(0, (2, 2)), zorder=1)
    ax.axvline(REF_X, color=REF_COLOR, linewidth=REF_WIDTH, linestyle=(0, (2, 2)), zorder=1)
    ax.axhline(P99_Y, color=P99_COLOR, linewidth=P99_REF_WIDTH, linestyle=(0, (1, 2)), zorder=1)

    ax.set_xscale("log")
    ax.set_xlim(X_MIN, trace["xmax"])
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS)
    ax.xaxis.set_major_formatter(FuncFormatter(format_log_seconds))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("reuse time (s)", fontsize=XLABEL_SZ, labelpad=LABEL_PAD)
    if show_y_label:
        ax.set_ylabel("CDF", fontsize=YLABEL_SZ, labelpad=LABEL_PAD)
    else:
        ax.tick_params(labelleft=False)

    adjust_ax_style(ax)
    ax.text(
        0.08,
        0.88,
        f"P99={format_seconds(trace['p99_all_s'])}\nmax={format_max_duration(trace['max_all_s'])}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=TITLE_SZ,
        color=P99_COLOR,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4),
    )
    ax.text(
        0.96,
        0.08,
        title,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=TITLE_SZ,
        color="black",
    )


# -- Section 5: Main ----------------------------------------------------------

if __name__ == "__main__":
    data_dir = T.data_dir()
    out_stem = T.out_dir() / Path(__file__).stem
    base_trace = data_dir / "kvcache-reuse-time-cdf.csv"

    TRACE_SPECS = [
        ("Trace 1", base_trace),
        ("Trace 2", data_dir / "kvcache-reuse-time-cdf-trace2.csv"),
    ]

    ctx = ["science", "no-latex"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(ctx):
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                "mathtext.fontset": "stix",
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )

        traces = [(title, load_trace(path)) for title, path in TRACE_SPECS]

        fig = plt.figure(constrained_layout=False)
        spec = gridspec.GridSpec(ncols=2, nrows=1, figure=fig, width_ratios=[1, 1])
        fig.set_size_inches(get_figsize(LATEX_COL, wf=WF, hf=HF))
        fig.subplots_adjust(
            left=LEFT_MARGIN,
            right=RIGHT_MARGIN,
            bottom=BOTTOM_MARGIN,
            top=TOP_MARGIN,
            wspace=WSPACE,
        )

        axes = [fig.add_subplot(spec[0]), fig.add_subplot(spec[1])]
        for index, (ax, (title, trace)) in enumerate(zip(axes, traces)):
            draw_reuse_cdf(ax, trace, title=title, show_y_label=(index == 0))

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            fontsize=LEG_FONT,
            frameon=False,
            handlelength=0.95,
            ncol=4,
            facecolor="white",
            edgecolor="white",
            markerscale=2.0,
            handletextpad=0.35,
            labelspacing=0.1,
            columnspacing=0.65,
            borderpad=0.1,
            loc="upper center",
            bbox_to_anchor=(0.54, 1.03),
        )

        for ext in T.output_formats():
            fig.savefig(f"{out_stem}.{ext}", dpi=1000, format=ext, bbox_inches="tight")
        plt.close(fig)
