#!/usr/bin/env python3
"""
TTFT CDF per routing policy, drawn as a body panel and a tail panel.

Qwen3-Coder-30B-A3B, 32 prefill instances under PD disaggregation, with a
fully provisioned global-tier KV-cache store.  Reads
qwen30b-32inst-prefill-codex-ttft-cdf-v3.csv and emits matching PDF/PNG.

Why two panels.  TTFT here is heavy-tailed: pooled over the seven policies
the median sits at 1.86 s while the P99 runs to 112.6 s, and the spread
between policies is wider still -- ours is 1.23 / 26.9 s, LMetric 18.8 /
153.1 s.  A single linear CDF spends seven eighths of its width
on the region where the curves already agree, and squeezes the P90 -- the
number the text claims -- into the top tenth of the height, where seven curves
overlap.  The two panels therefore split the requests by proportion.  Panel (a) holds
the fastest 70%, on a linear axis, so the reader sees the shape of the
distribution and which policy wins at the median.  Panel (b) holds the
slowest 30%, on a log-x axis, so the P90 and P99 separate.  The split is
exact: no request appears in both panels and none appears in neither.

Provenance.  Workload: the codex SWE-Bench-Pro agentic-coding trace on the
30B prefill-only setup -- Qwen3-Coder-30B-A3B, 32 prefill-only instances,
the same fleet the paper's other 30B-PO figures use.  The numbers in this
figure's CSVs (and, for the imbalance panel, its sim-tokload-data npz) were
produced by artifact/figures/export_runs.py in the
ssched repo, which reads artifact/benchmark.py run outputs; shipped alongside this script.  Scoring convention:
window [1200, 1800) s, completion horizon 2100 s, SLO 1 + in/16000 s with
no TPOT term (every codex request emits one output token).  This is the
codex family's convention, not the production trace's [300, 1500) / 1800 s.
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
HF = 0.20

# The two panels of a metric split the requests by proportion: the body
# panel holds the fastest TAIL_FLOOR of them, the tail panel the rest.
TAIL_FLOOR = 0.70

POLICIES = PSV.policies("po")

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
        # Lower right: every curve rises from the lower left and leaves
        # through the top, so this is the one corner no curve crosses.
        ax.text(0.97, 0.06, tag, transform=ax.transAxes, ha="right",
                va="bottom", fontsize=FONTSIZE - 1.0, zorder=6)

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

    df = pd.read_csv(data_dir / "qwen30b-32inst-prefill-codex-ttft-cdf-v3.csv")
    data = {p: df.loc[df["policy"] == p, "ttft"].to_numpy()
            for p, _label in POLICIES}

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
        spec = gridspec.GridSpec(ncols=2, nrows=1, figure=fig,
                                 width_ratios=[1, 1])
        fig.set_size_inches(get_figsize(LATEX_COL, wf=WF, hf=HF))
        fig.subplots_adjust(wspace=0.24, top=0.94)

        ax_body = fig.add_subplot(spec[0])
        ax_tail = fig.add_subplot(spec[1])

        draw_cdf_panel(
            ax_body, data, "TTFT (s)",
            xlim=(0, 9), ylim=(0, TAIL_FLOOR),
            xticks=[0, 3, 6, 9], yticks=[0.0, 0.5, TAIL_FLOOR],
            ylabel="CDF", tag="(a)", share="fastest 70%",
        )
        draw_cdf_panel(
            ax_tail, data, "TTFT (s)",
            xlim=(1, 300), ylim=(TAIL_FLOOR, 1.0),
            xticks=[1, 10, 100], yticks=[0.7, 0.9, 1.0],
            logx=True, mark_p90=True, tag="(b)", share="slowest 30%",
        )

        # One legend for both panels: on a log-x tail panel the curves run
        # through the corners, so no panel has a free corner to host it.
        # Keyed by label rather than by draw order, so a policy the body
        # panel happens to skip does not shift every entry by one.
        by_label = {line.get_label(): line for line in ax_body.get_lines()}
        handles = [by_label[label] for _policy, label in POLICIES
                   if label in by_label]
        labels = [h.get_label() for h in handles]
        fig.legend(
            handles,
            labels,
            fontsize=LEG_FONT,
            frameon=False,
            # Seven entries in two rows of 4 and 3.  The columns are set wide
            # enough that the block spans one column and no wider: with the
            # tight bounding box a narrower legend would leave the saved PDF
            # narrower than the column and a wider one would overrun it, and
            # either way LaTeX would rescale the figure -- and its 8 pt
            # labels -- to fit.  240.2 pt against a 241.0 pt column.
            handlelength=1.7,
            ncol=4,
            columnspacing=1.6,
            markerscale=1.25,
            handletextpad=0.25,
            labelspacing=0.15,
            borderpad=0.0,
            # Anchored by its bottom edge just above the panels, so the block
            # grows upward as rows are added: seven policies at ncol=4 are two
            # rows, and an upper-center anchor would have pushed the second
            # row down onto panel (a).
            loc="lower center",
            bbox_to_anchor=(0.5, 0.97),
        )

        for ext in T.output_formats():
            fig.savefig(outdir / f"{fig_name}.{ext}", dpi=1000, format=ext,
                        bbox_inches="tight")
        print(f"[Saved] {fig_name} ({', '.join(T.output_formats())})")
        plt.close(fig)
