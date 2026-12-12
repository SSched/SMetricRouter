#!/usr/bin/env python3
"""Side-by-side session input-token-mass skewness plots for two traces."""

# -- Section 1: Imports -------------------------------------------------------

from pathlib import Path

import tools as T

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

FONTSIZE = 8
LINEWIDTH = 0.8
YLABEL_SZ = FONTSIZE
XLABEL_SZ = FONTSIZE
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
LEG_FONT = FONTSIZE
MARKER_SZ = 44

LATEX_COL = 237.13594
WF = 1.1
HF = 0.35

ANNOTATE_PTS = [1.0, 5.0, 10.0, 25.0, 50.0]
LABEL_POS_1 = {
    1.0: (4.5, 40.0),
    5.0: (7.5, 64.0),
    10.0: (12.5, 84.0),
    25.0: (27.0, 86.5),
    50.0: (53.0, 91.5),
}
LABEL_POS_2 = {
    1.0: (4.0, 17.0),
    5.0: (8.0, 47.0),
    10.0: (13.0, 73.0),
    25.0: (28.0, 79.0),
    50.0: (53.0, 88.0),
}

STYLES = [
    dict(color="#DC322F", linestyle="-"),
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
    """Convert LaTeX column width in pt to matplotlib figure size in inches."""
    inches_per_pt = 1.0 / 72.27
    fig_width = columnwidth * wf * inches_per_pt
    fig_height = columnwidth * hf * inches_per_pt
    return [fig_width, fig_height]


def adjust_ax_style(ax):
    """Apply thin-spine, paper-oriented axis styling."""
    ax.tick_params(axis="y", labelsize=YTICK_SZ)
    ax.tick_params(axis="y", which="major", pad=2, labelsize=YTICK_SZ)
    ax.yaxis.set_tick_params(width=0.2)

    ax.tick_params(axis="x", labelsize=XTICK_SZ)
    ax.tick_params(which="major", length=0, axis="x", pad=2, labelcolor="black")
    ax.tick_params(which="minor", length=0, axis="x")
    ax.tick_params(which="major", length=2, axis="y", pad=2, labelcolor="black")
    ax.tick_params(which="minor", length=0, axis="y")

    for spine in ax.spines:
        ax.spines[spine].set_linewidth(0.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_linewidth(0.0)

    ax.minorticks_off()
    ax.yaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)
    ax.xaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)


def load_skewness_csv(path):
    """Load precomputed rank-percentile and cumulative-mass arrays."""
    df = pd.read_csv(path)
    return {
        "rank_pct": df["rank_pct"].to_numpy(),
        "cum_pct": df["cum_pct"].to_numpy(),
    }


def pct_tick(value, _pos):
    """Format percentage ticks without a percent sign."""
    return f"{value:g}"


# -- Section 4: Draw Functions ------------------------------------------------

def draw_session_skewness(ax, data_dict, styles=None, title=None, show_ylabel=True,
                          label_pos=None):
    """Draw the cumulative input-token-mass curve for one trace."""
    if styles is None:
        styles = STYLES
    if label_pos is None:
        label_pos = LABEL_POS_1

    for idx, (_name, data) in enumerate(data_dict.items()):
        xs = data["rank_pct"]
        ys = data["cum_pct"]
        style = styles[idx % len(styles)]

        ax.plot(xs, ys, linewidth=LINEWIDTH, zorder=3, **style)

        for point in ANNOTATE_PTS:
            y_value = float(np.interp(point, xs, ys))
            ax.scatter(
                [point],
                [y_value],
                color=style["color"],
                s=MARKER_SZ,
                marker="*",
                linewidths=0.25,
                edgecolors="white",
                zorder=5,
            )
            ax.annotate(
                f"{point:g}%",
                xy=(point, y_value),
                xytext=label_pos[point],
                textcoords="data",
                ha="left",
                va="center",
                fontsize=FONTSIZE - 3.0,
                color="#7a1d1d",
                zorder=6,
            )

    callout = "\n".join(
        f"{point:g}%: {float(np.interp(point, xs, ys)):.1f}%"
        for point in ANNOTATE_PTS
    )
    ax.text(
        0.98,
        0.04,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=FONTSIZE - 1,
        color="#5b1a16",
        linespacing=1.15,
    )

    if title is not None:
        ax.text(
            0.28,
            0.08,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=FONTSIZE,
            color="black",
        )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("")
    if show_ylabel:
        ax.set_ylabel("CDF", fontsize=YLABEL_SZ, labelpad=3)
    else:
        ax.set_ylabel("")
    adjust_ax_style(ax)


# -- Section 5: Main ----------------------------------------------------------

if __name__ == "__main__":
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    output_stem = T.out_dir() / script_path.stem
    TRACE_SOURCES = [
        ("Trace 1", data_dir / "workload-session-skewness.csv"),
        ("Trace 2", data_dir / "workload-session-skewness-trace2.csv"),
    ]

    trace_data = {
        label: load_skewness_csv(path)
        for label, path in TRACE_SOURCES
    }

    style_context = ["science", "no-latex"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(style_context):
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                "mathtext.fontset": "stix",
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        fig = plt.figure(constrained_layout=False)
        spec = gridspec.GridSpec(ncols=2, nrows=1, figure=fig, width_ratios=[1, 1])
        fig.set_size_inches(get_figsize(LATEX_COL, wf=WF, hf=HF))
        fig.subplots_adjust(wspace=0.18, hspace=0.12, bottom=0.23)

        ax_left = fig.add_subplot(spec[0])
        ax_right = fig.add_subplot(spec[1], sharey=ax_left)

        left_label, _left_path = TRACE_SOURCES[0]
        right_label, _right_path = TRACE_SOURCES[1]
        draw_session_skewness(
            ax_left,
            {left_label: trace_data[left_label]},
            title=left_label,
            show_ylabel=True,
            label_pos=LABEL_POS_1,
        )
        draw_session_skewness(
            ax_right,
            {right_label: trace_data[right_label]},
            title=right_label,
            show_ylabel=False,
            label_pos=LABEL_POS_2,
        )
        ax_right.tick_params(labelleft=False)
        fig.supxlabel(
            "Sessions (%) (sorted by token usage, descending)",
            fontsize=XLABEL_SZ,
            y=0.005,
        )

        for ext in T.output_formats():
            fig.savefig(f"{output_stem}.{ext}", dpi=1000, format=ext, bbox_inches="tight")
        plt.close(fig)
