#!/usr/bin/env python3
r"""Mechanism build-up ladder for the routing policy, on both 30B setups.

Two panels drawn in the style of the capacity-sweep figures
(capacity_sweep_v3, Fig. 16/19/22): tinted bars with a thin dark edge and
the rung identities in one legend above the figure.
Panel (a) is the PD-colocated deployment (prefill+decode on the same
instances), panel (b) the prefill instances of the PD-disaggregated one.
Both panels climb the SAME ladder, so the two deployments ablate the same
mechanisms in the same order.  The rungs are the design's own units and
carry its own names (Sec. 4.2), one rung per subsection there:

    basic session-centric   the basic policy: the turn and the local
                            {\kvcache} hit identify the session with no
                            per-session state; follow-ups stick to the
                            instance that served the previous turn, first
                            turns are balanced.  No migration
    +load-aware migration   a follow-up leaves its session's instance when
                            that instance's load exceeds the others' by a
                            margin -- the load-based indicator Sec. 4.2
                            discusses and rejects.  It REPLACES nothing
                            below it; the rung above replaces its trigger
    +SLO-aware migration    the shipped trigger: a follow-up leaves only
                            when sticking would miss the request's own SLO
                            (meets_ttft(), plus the last resort under
                            PD-disaggregation and meets_tpot() under
                            PD-colocation -- the two "SLO checks" regions
                            of Fig. alg:ssched and alg:ssched-coloc)
    +improved load model    both SLO checks and the balance branch price
                            prefill by Eq. prefill-cost instead of counting
                            tokens.  This level is SSched

The (b) -> (c) step swaps the migration trigger rather than stacking on
it, which is the comparison Sec. 4.2 makes when it argues the SLO sets
the threshold that a load margin cannot: load-aware migration is already
worth +8.8 % / +27.9 % over the basic policy, and moving its trigger to
the SLO buys another +7.2 % / +24.7 %.

The deadline check without the placement rule (the old "+conditional
affinity" rung) stays in the CSV as "deadline check alone" and is no
longer drawn: Sec. 4.2 presents meets_ttft() and the placement rule as one
SLO-aware step, so splitting them across two bars named after the same SLO
read as two mechanisms where the design has one.

Only good throughput is drawn.  Attainment moves more than throughput
does, but it is reported in the text and in the clause-ablation table, so
the figure keeps a single axis per panel.

Each panel is read at ITS OWN policy's peak (multiplier 9 / 14); LMetric
peaks one step earlier on both.  Scoring is the paper convention: steady
300--1500 s dispatch window, common 1800 s completion horizon, good when
latency <= 1 + input/16000 + output x 20 ms on prefill+decode, and when
TTFT meets the same bound without the per-output-token term on
prefill-only (outputs capped at one token; the scored quantity is prompt
tokens).  Paired-run noise floor: 1.8 % on good throughput.

What the two panels say together: the basic session-centric policy alone
does not pay -- it trades short requests on prefill+decode and lands
4.2 % BELOW LMetric on prefill-only -- and each further mechanism is what
turns the affinity into a win.  On prefill+decode the cost model is throughput-neutral
(-0.1 %, inside the noise floor) and buys latency instead: long-stream
attainment 79.7 -> 82.5 %, P90 TPOT 20.4 -> 19.1 ms, after which decode
protection adds 9.3 %.  On prefill-only the deadline check is the largest
step (+17.2 % over affinity, +12.3 % over LMetric), the pricing adds
1.4 % and 3.5 points of attainment, and the fetch adds 7.0 %.

The cost-model rung is read at the gate tightness of the rung below it
(drain 9500 work/s on prefill+decode, 7000 on prefill-only, against the
token-priced 2300 tok/s), because the shipped work-unit constant of
21400 also loosens the gate: the queue is 4.1x / 3.0x larger in work
units while the constant is 9.3x larger, which alone admits 12 / 17
points more continuations.  The same rung at the shipped constant is in
the CSV under "a-aux" / "b-aux" (1656.3 tok/s, 231.4 ktok/s).

The tpot_p90_ms column is the per-request P90 TPOT over the scored set
(every scored request one sample, tpot_s as the replayer recorded it),
the same definition as the latency CDF (Fig. 17) and the text of Sec. 5.2;
export_mechanism_ladder.py writes it from ablation_data.tpot_p90_ms.  The
long-tail-only P90 the exporter used to write under this name stays in
ablation_data.py as a diagnostic (long_tpot_p90_ms) and is not this column.

Counterexamples the text cites -- the collapse variant, the globally-priced store -- stay in the CSV
("a-aux"/"b-aux") so every number in the text has provenance; only the
four levels above are drawn.  A row with an empty value still renders as a labelled empty slot,
for a cell not yet run.


Style is imported from capacity_sweep_v3 so this figure and the capacity
sweeps stay a matched set: Times New Roman, pdf.fonttype 42, 0.3 pt
spines, top/right spines dropped, dashed grey grid, and a white tint on
the bar fills.

The y axis is zero-based and unbroken.  The four rungs then sit within
15 % of each other and their bars look alike, so each added rung carries
the gain it makes over the rung below it -- which is what the ladder
claims and what the text quotes.  The panel is one axis high and the
legend two lines, because the figure is a three-number argument and the
column space belongs to the evaluation figures around it.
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
from matplotlib.patches import Patch

import capacity_sweep_v3 as CS
import tools as T

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False


# -- Section 2: Style Config ------------------------------------------------

FONTSIZE = CS.FONTSIZE
# The legend runs at the axis-label size, as in the capacity sweeps: the
# rung names are the panels' x axis, so they must not read smaller than
# the y label beside them.
LEG_FONT = FONTSIZE
# The gain labels are body text of the figure, so they run with the axis
# type (7 pt against the 7.5 pt ticks) rather than shrinking to fit.  A
# full 8 pt is half a point too wide: the labels of the last two bars sit
# one bar-pitch apart and would touch.
GAIN_SZ = FONTSIZE - 1.0
# The bar drop shadow is the paper-wide one (tools.add_bar_shadow), cast
# once behind each bar, so this figure and the other bar figures lift off
# the grid alike.  It is the patch shadow rather than the path effect
# because the path effect tints the shadow with the bar's own fill, which
# on these light fills leaves nothing to see.
GAIN_COLOR = "#333333"

# One column wide, inserted at 1:1, so 8 pt here is 8 pt on the page.
LATEX_COL = CS.LATEX_COL
WF = 1.00
# The page this lands on has no room to spare, so the panels run 20 %
# shorter than they did; the legend above them keeps its two rows, and
# the band that holds the gain labels above the tallest bar stays clear.
HF = 0.160

# Four bars per panel; no x tick labels, the legend carries identity.
# Narrower than the pitch by half a bar, so the gaps read as gaps and the
# drop shadow of one bar stays clear of the next.
BAR_WIDTH = 0.56
XLIM = (-0.62, 3.62)

# The ladder darkens toward SSched as mechanisms are added, on the
# ColorBrewer PuBu ramp: four steps far enough apart to separate at 8 pt
# (#ece7f2 / #a6bddb / #3690c0 / #034e7b), light enough at the bottom and
# dark enough at the top that the rung order reads without the legend.
# One colour per level, both panels alike: a level is one mechanism even
# where its instantiation differs by setup.  LMetric stays in the CSV
# (a-aux / b-aux) as the text's baseline reference.
RUNG_COLORS = {
    "basic session-centric": "#ece7f2",
    "+load-aware migration": "#a6bddb",
    "+SLO-aware migration": "#3690c0",
    "+improved load model": "#034e7b",
}
# The gain labels sit above the bars, so they stay dark grey throughout;
# nothing is written inside a bar, where the two dark fills would swallow it.
# Not drawn: the deadline check without the placement rule -- the design
# ships the two SLO checks as one step (see the docstring) -- and LMetric,
# which the text quotes as the baseline rather than a rung.
DROP_LABELS = {"LMetric", "deadline check alone"}
# "+SLO-aware migration" is one mechanism with two instantiations: under
# PD-colocation it also refuses instances whose live decodes would break;
# under PD-disaggregation it buys the prefix from the global tier when
# nothing meets the deadline cold.  Both are drawn the same, and the
# caption states the difference.
LEGEND_ORDER = list(RUNG_COLORS)

PANELS = [
    {
        "panel": "a",
        "label": "(a)",
        "ylabel": "TPS",
        "ylim": (0, 2250),
        "yticks": [0, 1000, 2000],
        "scale": 1.0,
    },
    {
        "panel": "b",
        "label": "(b)",
        "ylabel": "TPS (k)",
        "ylim": (0, 285),
        "yticks": [0, 100, 200],
        "scale": 1.0,
    },
]


# -- Section 3: Helpers -----------------------------------------------------

def get_figsize(columnwidth_pt: float, wf: float = WF, hf: float = HF) -> tuple[float, float]:
    inches_per_pt = 1.0 / 72.27
    return columnwidth_pt * wf * inches_per_pt, columnwidth_pt * hf * inches_per_pt


def legend_handles() -> list[Patch]:
    return [
        Patch(
            facecolor=RUNG_COLORS[label],
            edgecolor=CS.BAR_EDGE,
            linewidth=CS.BAR_EDGE_LW,
            label=label,
        )
        for label in LEGEND_ORDER
    ]


# -- Section 4: Draw Functions ----------------------------------------------

def draw_ladder(ax: mpl.axes.Axes, frame: pd.DataFrame, panel: dict) -> None:
    """One rung per bar, each labelled with its gain over the rung below."""
    frame = frame[~frame["label"].isin(DROP_LABELS)].sort_values("rung_idx")
    values = frame["value"].to_numpy(dtype=float) * panel["scale"]
    xpos = np.arange(len(frame), dtype=float)

    for x, label, value, previous in zip(
        xpos, frame["label"], values, [np.nan, *values[:-1]]
    ):
        if pd.isna(value):
            # Cell not run yet: keep the slot, mark it, draw no bar.
            ax.text(
                x, panel["ylim"][1] * 0.03, "pending", rotation=90,
                ha="center", va="bottom", fontsize=GAIN_SZ,
                fontstyle="italic", color="#888888", zorder=6,
            )
            continue
        T.add_bar_shadow(ax, x, value, BAR_WIDTH)
        ax.bar(
            x,
            value,
            BAR_WIDTH,
            color=RUNG_COLORS[label],
            edgecolor=CS.BAR_EDGE,
            linewidth=CS.BAR_EDGE_LW,
            zorder=3,
        )
        if np.isnan(previous):
            continue
        ax.text(
            x,
            value + panel["ylim"][1] * 0.03,
            f"+{100.0 * (value / previous - 1.0):.1f}%",
            ha="center",
            va="bottom",
            fontsize=GAIN_SZ,
            color=GAIN_COLOR,
            zorder=6,
        )

    CS.panel_label(ax, panel["label"])
    ax.set_ylabel(panel["ylabel"], fontsize=FONTSIZE, labelpad=2.5)
    ax.set_ylim(*panel["ylim"])
    ax.set_yticks(panel["yticks"])
    ax.set_xticks(xpos)
    ax.set_xticklabels([])
    ax.set_xlim(*XLIM)
    CS.adjust_ax_style(ax)
    ax.grid(axis="x", visible=False)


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
                "ytick.labelsize": FONTSIZE - 0.5,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "text.usetex": False,
            }
        )
        fig = plt.figure(constrained_layout=False)
        fig.set_size_inches(get_figsize(LATEX_COL))
        spec = gridspec.GridSpec(nrows=1, ncols=2, figure=fig, wspace=0.30)
        for column, panel in enumerate(PANELS):
            ax = fig.add_subplot(spec[0, column])
            draw_ladder(ax, data[data["panel"] == panel["panel"]], panel)

        # Four rungs in ladder order, two per row: the design's names are
        # too long for one row at 7 pt, and two short rows above the panels
        # cost less height than shrinking the type to fit one.
        fig.legend(
            handles=legend_handles(),
            loc="lower center",
            bbox_to_anchor=(0.52, 0.99),
            ncol=2,
            frameon=False,
            fontsize=LEG_FONT,
            handlelength=1.9,
            handleheight=0.85,
            handletextpad=0.4,
            columnspacing=2.4,
            labelspacing=0.18,
            borderpad=0.0,
        )
        fig.subplots_adjust(left=0.10, right=0.99, bottom=0.05, top=0.985)
        CS.save_outputs(fig, T.out_dir() / script_path.stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
