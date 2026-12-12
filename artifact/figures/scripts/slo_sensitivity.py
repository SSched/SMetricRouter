"""Shared renderer for the SLO-sensitivity figures (the companions of Fig. 17, 20, 23).

The paper reports one number per setup: each scheduler's peak TPS within
SLO over the request-rate ladder, at one SLO.  That combined end-to-end
latency budget has three constants:

    latency <= a * L + b + output_tokens * P

for a prompt of L tokens, with a = 62.5 ms per 1K prompt tokens (16K tok/s),
b = 1 s, and P = 20 ms on Qwen3-30B and 33 ms on Qwen3-235B.  Both the metric
and the system carry SLO-shaped constants, so the ranking has to be shown to
survive a different choice.  Each figure moves one constant at a time over the
range in common use, holding the other two at their reported values, and
re-reads every scheduler's peak over the same ladder at every point.  One panel
per constant, so a P/D figure has three panels and the prefill-only figure --
whose requests emit one token, so its SLO has no TPOT term -- has two, and
is shorter rather than padded out.

What the reader should take from a panel is an ordering that holds across
the axis and the size of the lead, so the y axis is clipped to the data:
the two TTFT panels share one range and the TPOT panel, whose curves span
more, has its own.  Neither starts at zero; the lead of 5-15 % would
otherwise be a sliver.

Encoding, per panel:
  line + marker   one per policy, the identity of Fig. 15-23
                  (policy_style_v3); the system is the only solid line.
  shaded band     the gap between the system and the upper envelope of the
                  baselines, grey where the system leads and red where it
                  trails.

The CSV also records, per point, the ladder rung the peak sat on and
whether that rung is an end of the measured ladder (`on_ladder_end`, i.e.
the value is a lower bound); neither is drawn.

Every baseline curve is re-scored from its default-SLO ladder runs
(including ``llm-d (SLO)``, which is kept at the setup's nominal
``slo_tpot_s`` configuration; the remaining baselines take no SLO as input).
The system takes the TPOT SLO as a configuration input, so on the TPOT panel a
single frozen run would show the system misconfigured everywhere but at the
value it was run at.  Its TPOT curve is therefore the best of the settings
actually measured (the CSV's ``setting`` column names which); nothing is
interpolated, and the caption states which settings exist.

Nothing here scores requests.  The per-figure scripts name a CSV, the
policy line-up ("pd" or "po"), the y axis and the figure width; the CSV was
exported from run directories by artifact/figures/export_runs.py,
one row per (constant, value, policy).

Layout and style come from capacity_sweep_v3, so these figures are a
matched set with Fig. 15-23: one column wide, inserted at 1:1 so an 8 pt
label here is 8 pt on the page, with the same line identity, grid, spines,
panel labels and legend.  A P/D figure is two rows: the two TTFT panels
side by side on top, sharing the y axis, and the TPOT panel across the
full width below, where its 12-14 points have room.  The prefill-only
figure is the top row alone, the layout of Fig. 21.  Panel widths are
half a column, so the axis labels carry short units and the caption
spells them out.  The legend sits inside the TPOT panel, in the empty
corner under the rising curves; the prefill-only figure, which has no
such corner, keeps it above the panels.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ssched-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import capacity_sweep_v3 as CS
import policy_style_v3 as PSV

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False


# ── Style Config ─────────────────────────────────────────────────────
# Everything visual is inherited from capacity_sweep_v3; only the geometry
# is this figure's own.
WF = 0.95   # the legend overhangs the axes, so the saved PDF is wider than
            # this nominal width; 0.95 lands it just inside one column
HF_PD = 0.72  # two rows of panels; the legend lives inside the lower one
WF_PO = 0.98  # the single-row legend is centred, so nothing overhangs
HF_PO = 0.27  # one row; the curves are flat, so the panels are short

WSPACE = 0.12   # between the two top panels; (b) has no y tick labels
WSPACE_PO = 0.14  # (b) has no y tick labels; just room for (a)'s last x tick
HSPACE = 0.52   # between the rows: room for the top row's x label
                # (a fraction of the axes height, which is small)
MARGINS_PD = dict(left=0.135, right=0.985, bottom=0.165, top=0.985)
HEIGHT_RATIOS_PD = (1.0, 1.7)  # the TPOT panel holds the legend
MARGINS_PO = dict(left=0.115, right=0.995, bottom=0.35, top=0.985)

# Lead band between the system and the best baseline at each point.
LEAD_FILL = {"ahead": "#111111", "behind": "#DC322F"}
LEAD_ALPHA = 0.16
MARKER_EDGE_LW = 0.6

PANEL_LABELS = ["(a)", "(b)", "(c)"]
# The single-row figure puts its panel labels in the lower-right corner:
# every curve rises to the right, so the upper-left corner sits on the
# first points and the lower-right one is empty in both panels.
PANEL_LABEL_XY_LOWRIGHT = (0.965, 0.14)  # clear of the right ticks and the 150 gridline

# One panel per SLO constant, in this order.  The x label names the
# constant and a short unit; the caption spells the unit out.
PANELS = [
    ("ttft-slope", "TTFT budget $a$ (ms/1K tok)", [20, 62.5, 125, 250], True),
    ("ttft-slack", "TTFT budget $b$ (s)", [0, 1, 2, 3, 4], False),
    ("tpot", "TPOT SLO (ms/token)", [10, 20, 33, 50, 67], True),
]


# ── Helpers ──────────────────────────────────────────────────────────
def series(frame: pd.DataFrame, policy: str):
    """(x, goodtps) of one policy, in x order."""
    sub = frame[frame["policy"] == policy].sort_values("x")
    return sub["x"].to_numpy(dtype=float), sub["goodtps"].to_numpy(dtype=float)


def in_columns(handles, col_rows):
    """Lay handles out column-major over columns of the given heights.

    matplotlib fills a legend's columns itself and makes the tall ones the
    leftmost, so a column shorter than one to its right has to be padded:
    every cell it leaves empty gets an invisible entry with a blank label.
    The padding goes on top, so the columns sit on a common bottom edge and
    the block a short column gives up is at the top, the side the curves
    come down to.
    """
    nrows = max(col_rows)
    padded, taken = [], 0
    for rows in col_rows:
        padded.extend(
            mpl.lines.Line2D([], [], linestyle="none", marker="none", label="")
            for _ in range(nrows - rows)
        )
        padded.extend(handles[taken:taken + rows])
        taken += rows
    return padded


# ── Draw Functions ───────────────────────────────────────────────────
def draw_panel(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    policies,
    *,
    xlabel: str,
    xticks: list[float],
    log: bool,
    ylabel: str | None,
    ylim: tuple[float, float],
    yticks: list[float],
    scale: float,
    label: str,
    label_lowright: bool = False,
) -> None:
    """One constant: every policy's peak against the constant's value."""
    baselines = [policy for policy, _label in policies if policy != PSV.SYSTEM]
    xs, ours = series(frame, PSV.SYSTEM)
    per_baseline = [series(frame, policy) for policy in baselines]
    for bx, _y in per_baseline:
        if not np.array_equal(bx, xs):
            raise ValueError("policies were scored on different grids")
    envelope = np.max([y for _x, y in per_baseline], axis=0)

    for key, ahead in (("ahead", True), ("behind", False)):
        ax.fill_between(
            xs, ours * scale, envelope * scale,
            where=[(o >= e) == ahead for o, e in zip(ours, envelope)],
            interpolate=True, color=LEAD_FILL[key], alpha=LEAD_ALPHA,
            linewidth=0, zorder=2,
        )

    for policy, _label in policies:
        x, y = series(frame, policy)
        style = PSV.LINE_STYLES[policy]
        emph = PSV.emphasis(policy)
        system = policy == PSV.SYSTEM
        ax.plot(
            x, y * scale,
            color=style["color"], linestyle=style["linestyle"],
            linewidth=CS.LINEWIDTH * emph,
            marker=style["marker"], markersize=CS.MARKER_SZ * emph,
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style.get("markeredgecolor", style["color"]),
            markeredgewidth=MARKER_EDGE_LW,
            zorder=5 if system else 3,
        )

    if log:
        ax.set_xscale("log")
        xlim = (xs.min() / 1.08, xs.max() * 1.08)
    else:
        pad = 0.05 * (xs.max() - xs.min())
        xlim = (xs.min() - pad, xs.max() + pad)
    ax.set_xlim(*xlim)
    # A tick may sit just outside the data (20 against a first point at
    # 20.8) as long as it is inside the axis.
    ticks = [t for t in xticks if xlim[0] <= t <= xlim[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel, fontsize=CS.XLABEL_SZ, labelpad=2.6)
    if ylabel is None:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel(ylabel, fontsize=CS.YLABEL_SZ, labelpad=3.0)
    CS.adjust_ax_style(ax)
    ax.set_axisbelow(True)
    if label_lowright:
        ax.text(*PANEL_LABEL_XY_LOWRIGHT, label, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=CS.FONTSIZE)
    else:
        CS.panel_label(ax, label)


# ── Main ─────────────────────────────────────────────────────────────
def render(
    *,
    csv_path: Path,
    setup: str,
    ylabel: str,
    ylim: tuple[float, float],
    yticks: list[float],
    ylim_tpot: tuple[float, float] | None = None,
    yticks_tpot: list[float] | None = None,
    scale: float = 1.0,
    output_stem: Path,
    tpot_legend: tuple[str, tuple[float, float]] = ("lower right", (1.0, 0.0)),
    tpot_legend_ncol: int = 2,
    tpot_legend_col_rows: tuple[int, ...] | None = None,
    row_gap_trim: float = 0.0,
) -> None:
    policies = PSV.policies(setup)
    ylim_tpot = ylim if ylim_tpot is None else ylim_tpot
    yticks_tpot = yticks if yticks_tpot is None else yticks_tpot
    frame = pd.read_csv(csv_path)
    panels = [p for p in PANELS if (frame["term"] == p[0]).any()]
    two_rows = len(panels) == 3

    ctx = ["science", "no-latex"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(ctx):
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                "mathtext.fontset": "stix",
            }
        )
        fig = plt.figure(constrained_layout=False)
        # The single-row figure centres its legend, so nothing overhangs
        # and it can take the full column.
        width, height = CS.get_figsize(
            CS.LATEX_COL, wf=WF if two_rows else WF_PO,
            hf=HF_PD if two_rows else HF_PO)
        margins = dict(MARGINS_PD if two_rows else MARGINS_PO)
        hspace = HSPACE
        if two_rows and row_gap_trim:
            # Take `row_gap_trim` inches out of the gap between the rows and
            # out of the figure height, keeping the panels and the top and
            # bottom margins at their size in inches.
            axes_h = (height * (margins["top"] - margins["bottom"])
                      / (1 + HSPACE / 2))
            hspace = 2 * (HSPACE / 2 * axes_h - row_gap_trim) / axes_h
            trimmed = height - row_gap_trim
            margins["bottom"] = margins["bottom"] * height / trimmed
            margins["top"] = 1 - (1 - margins["top"]) * height / trimmed
            height = trimmed
        fig.set_size_inches(width, height)
        if two_rows:
            spec = gridspec.GridSpec(nrows=2, ncols=2, figure=fig,
                                     wspace=WSPACE, hspace=hspace,
                                     height_ratios=HEIGHT_RATIOS_PD)
            axes = [fig.add_subplot(spec[0, 0]), fig.add_subplot(spec[0, 1]),
                    fig.add_subplot(spec[1, :])]
            own_ylabel = [True, False, True]
        else:
            spec = gridspec.GridSpec(nrows=1, ncols=2, figure=fig,
                                     wspace=WSPACE_PO)
            axes = [fig.add_subplot(spec[0, 0]), fig.add_subplot(spec[0, 1])]
            own_ylabel = [True, False]
        for i, (ax, (term, xlabel, xticks, log)) in enumerate(zip(axes, panels)):
            draw_panel(
                ax, frame[frame["term"] == term], policies,
                xlabel=xlabel, xticks=xticks, log=log,
                ylabel=ylabel if own_ylabel[i] else None,
                ylim=ylim_tpot if term == "tpot" else ylim,
                yticks=yticks_tpot if term == "tpot" else yticks,
                scale=scale, label=PANEL_LABELS[i],
                label_lowright=not two_rows,
            )
        if two_rows:
            # The curves of the TPOT panel rise from the lower left, so both
            # its lower-right and its upper-left corner are empty.  Seven
            # policies at ncol=2 are four rows; whichever corner has the room
            # for that block in a given setup is passed in by the caller
            # (235B's curves leave the lower right too tight).  A caller that
            # wants the rows spread unevenly across the columns names the
            # height of each column instead of a column count.
            loc, anchor = tpot_legend
            if loc == "figure":
                # No corner of the TPOT panel is free: when the curves span
                # nearly the panel's whole height (235B), the legend goes
                # above the figure instead, as the latency CDFs do.
                fig.legend(
                    handles=CS.method_handles(policies),
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.0),
                    ncol=tpot_legend_ncol,
                    columnspacing=0.5,  # seven labels: 1.0 overhangs the 237 pt column
                    **CS.LEGEND_KW,
                )
            else:
                handles = CS.method_handles(policies)
                if tpot_legend_col_rows is not None:
                    handles = in_columns(handles, tpot_legend_col_rows)
                axes[2].legend(
                    handles=handles,
                    loc=loc,
                    bbox_to_anchor=anchor,
                    ncol=(len(tpot_legend_col_rows)
                          if tpot_legend_col_rows is not None
                          else tpot_legend_ncol),
                    columnspacing=1.0,
                    labelspacing=0.35,
                    borderaxespad=0.3,
                    **CS.LEGEND_KW,
                )
        else:
            # One legend above the figure, seven policies in two rows of
            # four and three, in the layout of the TTFT CDF it follows
            # (Fig. 24).  Seven in one row overhangs both edges and widens
            # the saved PDF to 280 pt, well past the 237 pt column.
            fig.legend(
                handles=CS.method_handles(policies),
                loc="lower center",
                bbox_to_anchor=(0.5, 1.0),
                ncol=4,
                columnspacing=0.5,
                **{**CS.LEGEND_KW, "handlelength": 1.3, "markerscale": 1.0},
            )
        fig.subplots_adjust(**margins)
        CS.save_outputs(fig, output_stem)
        plt.close(fig)
