#!/usr/bin/env python3
"""
Per-request latency CDFs (TTFT and TPOT), each split into a body panel and a
tail panel.

Real experiment: 32 instances (4x8 H20), Qwen3-Coder-30B-A3B, fully provisioned
global tier, at the rate where SSched peaks.  Reads pre-extracted per-request
metrics from qwen30b-32inst-latency-cdf-v3.csv; one row per request with
raw-second values for ttft_s/tpot_s/latency_s (blank = missing).

Why four panels.  Both metrics are heavy-tailed -- TPOT's P90 spans 19-96 ms
while its P99 spans 105-942 ms -- so one linear CDF per metric puts the whole
comparison in a wall at the left edge and the claimed percentiles in the top
tenth of the height, where seven curves overlap.  Each metric is therefore split by
proportion: the fastest 70% of requests on a linear axis, showing the shape
and the median, and the slowest 30% on a log axis, showing P90 and P99.  The
split is exact -- no request appears in both panels and none in neither --
and nothing is truncated.
"""

# Section 1: Imports

from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import policy_style_v3 as PSV
import tools as T

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False


# Section 2: Style Config

FONTSIZE = 8
LINEWIDTH = 0.7
YLABEL_SZ = FONTSIZE
XLABEL_SZ = FONTSIZE
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
LEG_FONT = FONTSIZE
MARKER_SZ = 3.0
N_MARKERS = 8

LATEX_COL = 237.13594
WF = 1.0
# This figure sits on a page with no room to spare, so it runs 10 % shorter
# than it did; the panels give up the height, and HSPACE grows to keep the
# band between the two rows -- x tick labels plus an axis label -- as wide.
HF = 0.380
HSPACE = 0.53

# The two panels of a metric split the requests by proportion: the body
# panel holds the fastest TAIL_FLOOR of them, the tail panel the rest.
TAIL_FLOOR = 0.70

CSV_NAME = "qwen30b-32inst-latency-cdf-v3.csv"
POLICIES = PSV.policies("pd")

# One row per metric: (csv key, unit scale, axis label, body panel, tail panel).
# A panel is (xlim, xticks).  The body panel's x limit holds every policy's
# 70th percentile, the point at which its curve leaves the panel's top edge.
METRICS = [
    ("ttft_s", 1.0, "TTFT (s)",
     ((0, 4.5), [0, 2, 4]),
     ((1, 300), [1, 10, 100])),
    ("tpot_s", 1000.0, "TPOT (ms)",
     ((0, 24), [0, 8, 16, 24]),
     ((10, 10000), [10, 100, 1000])),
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


# Section 3: Helpers

def get_figsize(columnwidth, wf=0.5, hf=(5.0**0.5 - 1.0) / 2.0):
    """Convert LaTeX column width in pt to a matplotlib figure size in inches."""
    inches_per_pt = 1.0 / 72.27
    return [columnwidth * wf * inches_per_pt, columnwidth * hf * inches_per_pt]


def cdf_xy(raw, max_points=2000):
    """Return sorted values and empirical CDF, downsampled for plotting."""
    x = np.sort(np.asarray(raw, dtype=float))
    if len(x) <= 1:
        return x, np.zeros_like(x)
    y = np.arange(len(x)) / (len(x) - 1)
    if len(x) <= max_points:
        return x, y
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return x[idx], y[idx]


def visible(x, y, xlim, ylim):
    """Keep the samples a panel actually shows, so markers land inside it."""
    keep = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    return x[keep], y[keep]


def load_metric(df, key, scale):
    """Return a draw-order dict of arrays for one metric, keyed by policy."""
    out = {}
    for policy, _label in POLICIES:
        values = df.loc[df["policy"] == policy, key].dropna()
        out[policy] = values.to_numpy() * scale
    return out


def adjust_ax_style(ax):
    """Apply thin-spine, compact-grid styling for paper figures."""
    ax.tick_params(axis="x", labelsize=XTICK_SZ)
    ax.tick_params(axis="y", labelsize=YTICK_SZ)
    ax.tick_params(which="major", length=0, axis="x", pad=2, labelcolor="black")
    ax.tick_params(which="major", length=2, axis="y", pad=2, labelcolor="black")
    ax.tick_params(which="minor", length=0)
    ax.xaxis.set_tick_params(width=0.2)
    ax.yaxis.set_tick_params(width=0.2)

    for spine in ax.spines.values():
        spine.set_linewidth(0.3)
    for side in ("top", "right"):
        ax.spines[side].set_linewidth(0.0)

    ax.minorticks_off()
    ax.yaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)
    ax.xaxis.grid(color="grey", linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)


# Section 4: Draw Functions

def draw_cdf_panel(ax, data, xlabel, xlim, ylim, xticks, yticks,
                   logx=False, ylabel=None, mark_p90=False, tag=None,
                   share=None):
    """Draw one CDF panel over the window (xlim, ylim).

    tag is the panel letter and share the fraction of requests it holds
    ("fastest 70%"), which joins the axis label: the two panels of a
    row carry the same axis label, so without it a reader cannot tell
    which one is the zoom.
    """
    for policy, label in POLICIES:
        raw = data.get(policy)
        if raw is None or len(raw) == 0:
            continue
        x, y = visible(*cdf_xy(raw), xlim, ylim)
        if len(x) == 0:
            continue
        is_sched = policy == PSV.SYSTEM
        ax.plot(
            x,
            y,
            label=label,
            linewidth=LINEWIDTH * PSV.emphasis(policy),
            markevery=max(1, len(x) // N_MARKERS),
            markersize=MARKER_SZ * PSV.emphasis(policy),
            markeredgewidth=0.45 if is_sched else 0.25,
            zorder=5 if is_sched else 3,
            **PSV.style(policy),
        )

    if mark_p90:
        ax.axhline(0.9, color="grey", linestyle=(0, (4, 3)), linewidth=0.35,
                   zorder=1)

    if tag:
        ax.text(0.97, 0.05, tag, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FONTSIZE - 1.0, zorder=6)

    if logx:
        ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{t:g}" for t in xticks])
    ax.set_yticks(yticks)
    if share:
        xlabel = f"{xlabel}, {share}"
    ax.set_xlabel(xlabel, fontsize=XLABEL_SZ, labelpad=1)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=YLABEL_SZ, labelpad=3)
    adjust_ax_style(ax)


# Section 5: Main

if __name__ == "__main__":
    fig_name = Path(__file__).stem
    data_dir = T.data_dir()
    outdir = T.out_dir()
    df = pd.read_csv(data_dir / CSV_NAME)

    ctx = ["science", "high-vis", "no-latex"] if HAS_SCIENCEPLOTS else []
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

        fig = plt.figure(constrained_layout=False)
        spec = gridspec.GridSpec(ncols=2, nrows=2, figure=fig,
                                 width_ratios=[1, 1])
        fig.set_size_inches(get_figsize(LATEX_COL, wf=WF, hf=HF))
        fig.subplots_adjust(left=0.12, right=0.985, wspace=0.24, hspace=HSPACE,
                            top=0.975)

        first_ax = None
        tags = [("(a)", "(b)"), ("(c)", "(d)")]
        for row, (key, scale, xlabel, body, tail) in enumerate(METRICS):
            data = load_metric(df, key, scale)
            ax_body = fig.add_subplot(spec[row, 0])
            ax_tail = fig.add_subplot(spec[row, 1])
            first_ax = first_ax or ax_body

            draw_cdf_panel(
                ax_body, data, xlabel,
                xlim=body[0], ylim=(0, TAIL_FLOOR),
                xticks=body[1], yticks=[0.0, 0.5, TAIL_FLOOR],
                ylabel="CDF", tag=tags[row][0], share="fastest 70%",
            )
            draw_cdf_panel(
                ax_tail, data, xlabel,
                xlim=tail[0], ylim=(TAIL_FLOOR, 1.0),
                xticks=tail[1], yticks=[0.7, 0.9, 1.0],
                logx=True, mark_p90=True, tag=tags[row][1],
                share="slowest 30%",
            )

        # One legend for all four panels: on a log-x tail panel the curves run
        # through the corners, so no panel has a free corner to host it.
        # Keyed by label rather than by draw order, so a policy the body
        # panel happens to skip does not shift every entry by one.
        by_label = {line.get_label(): line for line in first_ax.get_lines()}
        handles = [by_label[label] for _policy, label in POLICIES
                   if label in by_label]
        labels = [h.get_label() for h in handles]
        fig.legend(
            handles,
            labels,
            fontsize=LEG_FONT,
            frameon=False,
            # Seven entries in two rows of 4 and 3.  The columns are packed
            # tight so that the widest row still fits one LaTeX column: a
            # wider block would leave the saved PDF wider than the column,
            # and LaTeX would then scale the whole figure -- and its 8 pt
            # labels -- down to fit.
            handlelength=1.7,
            ncol=4,
            columnspacing=0.3,
            markerscale=1.25,
            handletextpad=0.25,
            labelspacing=0.15,
            borderpad=0.0,
            # Anchored by its bottom edge just above the top row of panels,
            # so the block grows upward as rows are added: seven policies at
            # ncol=4 are two rows, and an upper-center anchor would have
            # pushed the second row down onto panel (a).
            loc="lower center",
            bbox_to_anchor=(0.5, 0.995),
        )

        for ext in T.output_formats():
            fig.savefig(outdir / f"{fig_name}.{ext}", dpi=1000, format=ext,
                        bbox_inches="tight")
        print(f"[Saved] {fig_name} ({', '.join(T.output_formats())})")
        plt.close(fig)
