#!/usr/bin/env python3
r"""Sensitivity of the two remaining routing hyperparameters.

Everything else the router reads is measured or derived: the instance
prefill rate and the global-tier fetch bandwidth are measured once per
deployment, and the cost model's L_EQ follows from the model's shape.
That leaves SLACK, which scales the TTFT deadline the stick check must
fit inside, and HIT_RATIO, which sets how far below the estimated hit
the local cache may fall before a continuation is treated as evicted.
Each cell moves ONE of them and holds the shipped policy fixed
otherwise.

Data: 32-instance Qwen3-30B-A3B, prefill+decode, fully provisioned
global-tier store, trace multiplier 9 -- the load at which the shipped
policy peaks, so every point is read where the router is working
hardest.  Scoring is the same as the other v4 figures: requests
dispatched in the steady 300--1500 s window, truncated to a common
1800 s completion horizon, good when
latency <= 1 + input_tokens / 16000 + output_tokens * 0.020.
Single runs, so the floor is 1.8 % on good throughput; differences
under it are not read.

  bars  where the prompt tokens of the scored requests were served
        from -- the local KV cache, and the global tier on top of it
        (left axis, %).  The two together are the total reuse.
  line  good throughput (right axis, tok/s), the paper's primary
        metric, on a zero-anchored axis.

What the sweep shows: good throughput is flat everywhere -- the plateau
IS the result, and a flat line on a zero-anchored axis is what shows it;
the value is printed above each point as well, so a reader can check the
spread (1779--1879 tok/s, a 6 % band) without going to the text -- while
SLACK moves where the reuse comes from (local 42.5 % to 67.3 % across
the sweep).  One number the
line cannot show is cited in the text instead: at SLACK = infinity the
gate is always true, every unevicted continuation stays home, local
reuse is the highest in the sweep, and SLO attainment falls from 84.2 %
to 77.7 % -- good throughput hides that damage as a 4.4 % dip because it
is weighted by output tokens.  HIT_RATIO has no such endpoint: eviction
is rare enough in this trace that the guard refuses 0.2--5.1 % of
continuations across its whole range, so it behaves as a safety net
rather than a knob.

The CSV keeps, per cell, the attainment and the gate mix its own router
logged (stick / gate-refused / evicted / unsafe-home shares of
continuations), so every number in the text has provenance.  No two
cells share a mix, which is what makes each of them evidence: a sweep
point that does not change the router's decisions has not tested
anything, whatever it scores.

Layout and style follow the mechanism ladder (Fig. 24) and the hit
breakdown of the capacity sweeps (Fig. 22b), both imported from
capacity_sweep_v3, so the three read as one set:

  - two panels side by side on one row, one legend line above, and the
    panel identity as a corner label that also carries the parameter
    name, so the figure spends no line on a title or an x axis label;
    what each parameter means is in the caption;
  - every bar is the same policy at a different parameter value, so
    they take {\sys}'s identity: the local share is a 45 % white tint of
    its colour with a thin dark edge, the global share is a white
    segment carrying only a hatch, and one dark outline closes the
    stack.  The line takes {\sys}'s line style from policy_style_v3;
  - the left axis is labelled on (a) and the right axis on (b); both
    panels share both scales, which is what lets each be drawn once and
    keeps eight bars and two axes inside one column.
"""

# -- Section 1: Imports -----------------------------------------------------

import os
from pathlib import Path

import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ssched-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import capacity_sweep_v3 as CS
import tools as T
import policy_style_v3 as PSV

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False


# -- Section 2: Style Config ------------------------------------------------

FONTSIZE = CS.FONTSIZE
LEG_FONT = FONTSIZE

# One column wide, inserted at 1:1, so 8 pt here is 8 pt on the page.
LATEX_COL = CS.LATEX_COL
WF = 1.00
HF = 0.29

BAR_WIDTH = 0.46
# The bars are all the same policy, so they carry its identity: the tint
# and hatch of the capacity sweeps' (b) panel.
BAR_COLOR = PSV.LINE_STYLES[PSV.SYSTEM]["color"]
LINE_STYLE = PSV.LINE_STYLES[PSV.SYSTEM]
LINE_EMPH = PSV.emphasis(PSV.SYSTEM)
# Each point's good throughput is printed above its marker: the line is
# flat by design, and the numbers let a reader read the spread off the
# figure.  They are set in a darker shade of the line's colour, one point
# down, so they read as annotation rather than as a second series.
VALUE_DY = 95.0
VALUE_SZ = FONTSIZE - 1
# The default column is banded rather than starred, so the tick labels stay
# the parameter values a reader would set.
DEFAULT_BAND = "#ECECEC"

# Left axis: hit shares in percent, on the ticks of the capacity sweeps'
# (b) panel.  Both ranges are extended past their data so the panel reads
# in three bands from the bottom up: bars, then the line with its printed
# values, then the corner label.  Right axis: good TPS, zero-anchored, so the
# flatness of the line is honest.
PCT_YLIM = (0, 132)
PCT_YTICKS = [0, 25, 50, 75]
TPS_YLIM = (0, 3000)
TPS_YTICKS = [0, 1000, 2000]

# The corner label sits flush with the top of the panel rather than at the
# shared 0.93 of Fig. 22/24: this figure prints a value above every point,
# and the two text rows need the whole top band to stay apart.
PANEL_LABEL_XY = (0.018, 1.0)
# The parameter name rides in the corner label instead of an x axis label:
# one text line saved out of a panel that is only a few lines tall.
PANELS = [
    {"panel": "a", "label": "(a) SLACK"},
    {"panel": "b", "label": "(b) HIT_RATIO"},
]


# -- Section 3: Helpers -----------------------------------------------------

def get_figsize(columnwidth_pt: float, wf: float = WF, hf: float = HF) -> tuple[float, float]:
    inches_per_pt = 1.0 / 72.27
    return columnwidth_pt * wf * inches_per_pt, columnwidth_pt * hf * inches_per_pt


def param_labels(values: pd.Series) -> list[str]:
    return [r"$\infty$" if str(v) == "inf" else str(v) for v in values]


def legend_handles() -> list[object]:
    return [
        Patch(
            facecolor=CS.tint(BAR_COLOR),
            edgecolor=CS.BAR_EDGE,
            linewidth=CS.BAR_EDGE_LW,
            label="Local hit",
        ),
        Patch(
            facecolor="white",
            edgecolor=CS.BAR_EDGE,
            linewidth=CS.BAR_EDGE_LW,
            hatch=CS.HATCH,
            label="Global hit",
        ),
        Line2D(
            [0],
            [0],
            label="TPS",
            color=LINE_STYLE["color"],
            linestyle=LINE_STYLE["linestyle"],
            marker=LINE_STYLE["marker"],
            markerfacecolor=LINE_STYLE["markerfacecolor"],
            markeredgecolor=LINE_STYLE["markeredgecolor"],
            markersize=CS.MARKER_SZ * 1.55,
            linewidth=CS.LINEWIDTH * LINE_EMPH,
        ),
    ]


def style_twin(ax2: mpl.axes.Axes, *, visible: bool) -> None:
    """The twin carries only the TPS line, and its spine on panel (b)."""
    ax2.grid(False)
    ax2.minorticks_off()
    for spine in ax2.spines.values():
        spine.set_linewidth(0.0)
    if not visible:
        ax2.tick_params(axis="y", which="both", left=False, right=False,
                        labelright=False, labelleft=False)
        return
    ax2.spines["right"].set_linewidth(CS.SPINE_WIDTH)
    ax2.tick_params(axis="y", labelsize=CS.YTICK_SZ)
    ax2.tick_params(axis="y", which="major", width=CS.SPINE_WIDTH, length=2, pad=2.6)
    ax2.tick_params(which="minor", width=0, length=0)


# -- Section 4: Draw Functions ----------------------------------------------

def draw_panel(ax: mpl.axes.Axes, frame: pd.DataFrame, panel: dict) -> None:
    frame = frame.sort_values("point_idx")
    xpos = np.arange(len(frame), dtype=float)
    local = frame["gpu_hit_pct"].to_numpy(dtype=float)
    global_hit = frame["store_hit_pct"].to_numpy(dtype=float)
    goodtps = frame["goodtps"].to_numpy(dtype=float)

    for x, is_default in zip(xpos, frame["is_default"]):
        if is_default:
            ax.axvspan(x - 0.5, x + 0.5, color=DEFAULT_BAND, linewidth=0.0, zorder=0)

    # One drop shadow per stack, behind both segments, so the stack lifts
    # off the grid without a seam between them.
    for x, lo, gl in zip(xpos, local, global_hit):
        T.add_bar_shadow(ax, x, lo + gl, BAR_WIDTH)
    # Local-tier share: tinted solid segment with a thin dark edge.
    ax.bar(
        xpos,
        local,
        BAR_WIDTH,
        color=CS.tint(BAR_COLOR),
        edgecolor=CS.BAR_EDGE,
        linewidth=CS.BAR_EDGE_LW,
        zorder=3,
    )
    # Global-tier share: white segment carrying only a hatch in the policy
    # colour, so the stack's ink stays below that of the line.
    ax.bar(
        xpos,
        global_hit,
        BAR_WIDTH,
        bottom=local,
        facecolor="white",
        edgecolor=BAR_COLOR,
        linewidth=0.0,
        hatch=CS.HATCH,
        zorder=3,
    )
    # One dark outline around the whole stack.
    for x, lo, gl in zip(xpos, local, global_hit):
        ax.add_patch(
            Rectangle(
                (x - BAR_WIDTH / 2.0, 0.0),
                BAR_WIDTH,
                lo + gl,
                facecolor="none",
                edgecolor=CS.BAR_EDGE,
                linewidth=CS.BAR_EDGE_LW,
                zorder=4,
            )
        )

    ax2 = ax.twinx()
    ax2.plot(
        xpos,
        goodtps,
        color=LINE_STYLE["color"],
        linestyle=LINE_STYLE["linestyle"],
        marker=LINE_STYLE["marker"],
        markerfacecolor=LINE_STYLE["markerfacecolor"],
        markeredgecolor=LINE_STYLE["markeredgecolor"],
        markersize=CS.MARKER_SZ * LINE_EMPH,
        linewidth=CS.LINEWIDTH * LINE_EMPH,
        zorder=5,
    )
    for x, value in zip(xpos, goodtps):
        ax2.text(
            x,
            value + VALUE_DY,
            f"{value:.0f}",
            color=CS.shade(LINE_STYLE["color"]),
            fontsize=VALUE_SZ,
            ha="center",
            va="bottom",
            zorder=6,
        )

    ax.text(
        *PANEL_LABEL_XY,
        panel["label"],
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=CS.FONTSIZE,
    )
    ax.set_ylim(*PCT_YLIM)
    ax.set_yticks(PCT_YTICKS)
    ax.set_xlim(-0.5, xpos[-1] + 0.5)
    ax.set_xticks(xpos)
    ax.set_xticklabels(param_labels(frame["value"]))
    CS.adjust_ax_style(ax)
    ax.grid(axis="x", visible=False)

    ax2.set_ylim(*TPS_YLIM)
    ax2.set_yticks(TPS_YTICKS)
    style_twin(ax2, visible=panel["panel"] == "b")
    # Both panels share both scales, so each axis is drawn once, on the
    # outside of the pair: the hit ratio on (a), the TPS on (b).
    if panel["panel"] == "a":
        ax.set_ylabel("Hit ratio (%)", fontsize=CS.YLABEL_SZ, labelpad=3.0)
    else:
        ax.tick_params(axis="y", labelleft=False)
        ax2.set_ylabel("TPS", fontsize=CS.YLABEL_SZ, labelpad=3.0)


# -- Section 5: Main --------------------------------------------------------

def main() -> None:
    script_path = Path(__file__).resolve()
    data = pd.read_csv(T.data_dir() / f"{script_path.stem}.csv")

    ctx = ["science", "no-latex"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(ctx):
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                "mathtext.fontset": "stix",
                "font.size": FONTSIZE,
                "xtick.labelsize": CS.XTICK_SZ,
                "ytick.labelsize": CS.YTICK_SZ,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "hatch.linewidth": CS.HATCH_LW,
                "text.usetex": False,
            }
        )
        fig = plt.figure(constrained_layout=False)
        fig.set_size_inches(get_figsize(LATEX_COL))
        # (a) sweeps five values and (b) four, so the columns are widened in
        # proportion and every bar is the same width across the figure.
        spec = gridspec.GridSpec(
            nrows=1, ncols=2, figure=fig, width_ratios=[5, 4], wspace=0.10
        )
        for column, panel in enumerate(PANELS):
            ax = fig.add_subplot(spec[0, column])
            draw_panel(ax, data[data["panel"] == panel["panel"]], panel)

        fig.legend(
            handles=legend_handles(),
            loc="lower center",
            bbox_to_anchor=(0.55, 0.97),
            ncol=3,
            frameon=False,
            fontsize=LEG_FONT,
            handlelength=1.3,
            markerscale=1.0,
            handletextpad=0.4,
            columnspacing=1.0,
            borderpad=0.0,
        )
        fig.subplots_adjust(left=0.115, right=0.895, bottom=0.155, top=0.985)
        CS.save_outputs(fig, T.out_dir() / script_path.stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
