"""Shared renderer for the global-tier capacity-sweep figures (Fig. 16, 19, 22).

Each figure has two stacked panels over the same x axis, the global-tier
capacity in GB per node (0 / 128 / 256 / 512):

  (a) one line per policy: TPS within SLO at that provisioning.  The y
      axis is broken: a main axis covers the range where the compared
      policies sit, and a short stub below it runs from zero and holds
      the one or two collapsed baseline points.  The comparison the text
      makes is between the top four or five policies, and an unbroken
      zero-based axis squeezed them into the top quarter of the panel to
      make room for one collapsed baseline.  The stub keeps every
      measurement on the page and keeps the zero on the axis.  Each
      point in the stub carries its value in a darkened policy colour,
      because the stub is too short to read a value off its axis;
  (b) one stacked bar per policy: KV-cache hit ratio, split into the share
      served from the local tier (tinted, solid) and the share served from
      the global tier (white, hatched in the policy colour).

The three figures differ only in their data files, the policy line-up
("pd" or "po", see policy_style_v3), and the (a) y axis.  Everything about
layout and style lives here so the three stay a matched set; the per-figure
scripts pass data paths and axis settings and nothing else.

Style decisions (why they are what they are):
  - Figure width is exactly one column (WF = 1.0) and the paper inserts it
    at 1:1, so an 8 pt label here is 8 pt on the page, as in the latency
    CDF figures.
  - Panel (a) gets about 1.35x the height of (b) and 1.0 pt lines: the
    lines are the figure's claim, the bars are its explanation, and at
    0.7 pt on an equal-height panel the top cluster read as one line.
    The figure is 10 % shorter than it was, and none of that came out of
    (a): the main axis keeps its height, so the lines keep the vertical
    separation they had.  It came out of the space around them -- the
    break gap, the gap between the panels, the legend's row spacing, and
    the band of empty axis above the tallest bar in (b).
  - Panel (b) carries 24 bars.  To keep its ink below that of the six lines
    in (a), the bars use a 45 % white tint of the policy colour and a thin
    dark-grey edge, and the global-tier segment is a white bar carrying only
    a hatch in the policy colour.  No per-bar value labels: the text quotes
    the numbers that matter, and 24 labels would add a fourth font size.
    Each stack instead carries its policy's line marker just above its
    top, so a bar is keyed by the same legend entry as its line in (a);
    without it the reader had to match a 45 % tint to a line colour, and
    the SSched bar (grey) did not match the SSched line (black) at all.
  - One legend above the figure: three columns of policies plus a fourth
    column with the two hit swatches.  Eight 8 pt entries do not fit inside
    either panel, and keeping the hit swatches out of (b) lets its y axis
    stop just above the tallest bar instead of leaving an empty band.
  - legend_inside drops the legend above the figure and keys each panel in
    place, so the figure loses two rows of height and gains no crowded
    block: the (a) entries split across the two axes of its broken y axis
    -- a policy is keyed in the stub when that is where its points land,
    the rest in the upper left of the main axis, two columns by two rows --
    and the two hit swatches go in the upper left of (b), whose y axis
    stretches to make room.  The stub is one text line tall and empty to
    the right of its points, so it takes exactly one row at no cost.  Both
    panel labels move to the bottom left, which the legends have pushed the
    lines and bars away from.  It is on only for the PD-disaggregated
    prefill figure (Fig. 22), whose left half is flat and low: every policy
    sits below 170 k at 0 and 128 GB.  The other two figures cannot take it
    -- their leftmost points reach 55 % (Fig. 16) and 70 % (Fig. 19) of the
    panel height, and a legend row would land on the lines.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

import tools as T
import policy_style_v3 as PSV

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False


# ── Style Config ─────────────────────────────────────────────────────
FONTSIZE = 8.0
LINEWIDTH = 1.00
YLABEL_SZ = FONTSIZE
XLABEL_SZ = FONTSIZE
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
LEG_FONT = FONTSIZE
MARKER_SZ = 3.2

LATEX_COL = 237.13594  # \columnwidth of the paper, in pt
WF = 1.00
# Height is set so that (a)'s main axis keeps the ~53 pt it had; what the
# figure lost is the whitespace around the panels (see the docstring).
HF = 0.569

SPINE_WIDTH = 0.3
# Seven policies per group.  0.124 x 7 = the 0.87 group span the six-policy
# lineup had at 0.145; any wider and adjacent groups touch and the last bar
# runs past XLIM.
BAR_WIDTH = 0.124
BAR_EDGE = "#3A3A3A"
BAR_EDGE_LW = 0.4
BAR_TINT = 0.45  # fraction of the way from the policy colour to white
HATCH = "/////"
HATCH_LW = 0.45
BAR_MARKER_SZ = 3.0   # policy marker drawn above each stack in (b)
BAR_MARKER_DY = 4.0   # hit-ratio points between the stack top and the marker

LEGEND_KW = dict(  # shared by the legend above the figure and the in-panel ones
    frameon=False,
    fontsize=LEG_FONT,
    handlelength=1.3,
    markerscale=1.15,
    handletextpad=0.4,
    borderpad=0.0,
)

PANEL_LABEL_XY = (0.018, 0.93)
PANEL_LABEL_XY_LOW = (0.018, 0.05)  # used when a legend holds the upper left
# Broken y axis in (a): the stub below the main axis is STUB_RATIO of the
# main axis height, separated by STUB_GAP (gridspec hspace units), and the
# break is marked by short diagonals on the left spine of both axes.  The
# stub holds one text line of labels and the gap only has to read as a
# break, so both are sized to that and no larger.
STUB_RATIO = 0.19
STUB_GAP = 0.16
# Height of the (a) group (main axis plus stub) and of (b), in gridspec
# units.  (a) keeps the height it had; (b) gives up the band of empty axis
# above its tallest stack, which costs it no comparison.
PANEL_A = 1.3
PANEL_B = 0.96
STUB_LABEL_SHADE = 0.45  # fraction of the way from the policy colour to black
STUB_LABEL_DX = 0.09     # x offset of the value label from its marker
BREAK_MARK = dict(  # a fixed-size diagonal, so it matches on both axes
    marker=[(-1, -0.5), (1, 0.5)],
    markersize=7,
    linestyle="none",
    color="k",
    markeredgecolor="k",
    markeredgewidth=0.5,
    clip_on=False,
    zorder=6,
)
# Shared x range for both panels so their gridlines align; the left pad
# leaves room for the panel label beside the first group.
XLIM = (-0.72, 3.45)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "axes.titlesize": FONTSIZE,
        "xtick.labelsize": XTICK_SZ,
        "ytick.labelsize": YTICK_SZ,
        "legend.fontsize": LEG_FONT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": HATCH_LW,
        "savefig.bbox": "tight",
    }
)


# ── Helpers ──────────────────────────────────────────────────────────
def get_figsize(columnwidth_pt: float, wf: float = WF, hf: float = HF) -> tuple[float, float]:
    inches_per_pt = 1.0 / 72.27
    return columnwidth_pt * wf * inches_per_pt, columnwidth_pt * hf * inches_per_pt


def adjust_ax_style(ax: mpl.axes.Axes) -> None:
    ax.tick_params(axis="x", labelsize=XTICK_SZ)
    ax.tick_params(axis="y", labelsize=YTICK_SZ)
    ax.tick_params(axis="x", which="major", width=SPINE_WIDTH, length=0, pad=2.6)
    ax.tick_params(axis="y", which="major", width=SPINE_WIDTH, length=2, pad=2.6)
    ax.tick_params(which="minor", width=0, length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)
    ax.spines["top"].set_linewidth(0.0)
    ax.spines["right"].set_linewidth(0.0)
    ax.minorticks_off()
    T.apply_reference_grid(ax, axis="both")


def panel_label(ax: mpl.axes.Axes, text: str, *, low: bool = False) -> None:
    ax.text(
        *(PANEL_LABEL_XY_LOW if low else PANEL_LABEL_XY),
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom" if low else "top",
        fontsize=FONTSIZE,
    )


def tint(hex_color: str, amount: float = BAR_TINT) -> str:
    color = np.array(mpl.colors.to_rgb(hex_color))
    return mpl.colors.to_hex(color + (1.0 - color) * amount)


def shade(hex_color: str, amount: float = STUB_LABEL_SHADE) -> str:
    color = np.array(mpl.colors.to_rgb(hex_color))
    return mpl.colors.to_hex(color * (1.0 - amount))


def capacity_labels(sizes: list[float]) -> list[str]:
    """Global-tier capacity in GB per node (8 ranks per node)."""
    return [f"{int(size)}" for size in sizes]


def method_handles(policies) -> list[Line2D]:
    handles = []
    for policy, label in policies:
        style = PSV.LINE_STYLES[policy]
        emph = PSV.emphasis(policy)
        handles.append(
            Line2D(
                [0],
                [0],
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markerfacecolor=style["markerfacecolor"],
                markeredgecolor=style.get("markeredgecolor", style["color"]),
                markersize=MARKER_SZ * (1.55 if policy == PSV.SYSTEM else 1.15),
                linewidth=LINEWIDTH * emph,
            )
        )
    return handles


def hit_handles() -> list[Patch]:
    grey = "#666666"
    return [
        Patch(
            facecolor=tint(grey),
            edgecolor=BAR_EDGE,
            linewidth=BAR_EDGE_LW,
            label="Local hit",
        ),
        Patch(
            facecolor="white",
            edgecolor="#444444",
            linewidth=0.0,
            hatch=HATCH,
            label="Global hit",
        ),
    ]


def save_outputs(fig: mpl.figure.Figure, stem: Path) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    formats = [f.strip() for f in os.environ.get("SSCHED_FIG_FORMATS", "pdf,png").split(",") if f.strip()]
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", dpi=1000, format=fmt, bbox_inches="tight")


# ── Draw Functions ───────────────────────────────────────────────────
def draw_tps(
    ax_main: mpl.axes.Axes,
    ax_stub: mpl.axes.Axes,
    csv_path: Path,
    policies,
    *,
    ylabel: str,
    ylim: tuple[float, float],
    yticks: list[float],
    stub_ylim: tuple[float, float],
    scale: float = 1.0,
    legend_inside: bool = False,
) -> None:
    """Panel (a): the same lines on a main axis and a zero-based stub."""
    frame = pd.read_csv(csv_path)
    sizes = sorted(frame["point"].unique())
    xpos = np.arange(len(sizes), dtype=float)
    for ax in (ax_main, ax_stub):
        for policy, label in policies:
            sub = frame[frame["policy"] == policy].set_index("point").loc[sizes]
            style = PSV.LINE_STYLES[policy]
            emph = PSV.emphasis(policy)
            ax.plot(
                xpos,
                sub["goodtps"].to_numpy(dtype=float) * scale,
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markerfacecolor=style["markerfacecolor"],
                markeredgecolor=style.get("markeredgecolor", style["color"]),
                markersize=MARKER_SZ * emph,
                linewidth=LINEWIDTH * emph,
                zorder=5 if policy == PSV.SYSTEM else 3,
            )
        ax.set_xticks(xpos)
        ax.set_xticklabels(capacity_labels(sizes))
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlim(*XLIM)

    if legend_inside:
        split_tps_legend(ax_main, ax_stub, frame, policies, floor=ylim[0], scale=scale)
    panel_label(ax_main, "(a)", low=legend_inside)
    ax_main.set_ylabel(ylabel, fontsize=YLABEL_SZ, labelpad=3.0)
    ax_main.set_ylim(*ylim)
    ax_main.set_yticks(yticks)
    adjust_ax_style(ax_main)
    ax_main.spines["bottom"].set_visible(False)

    ax_stub.set_ylim(*stub_ylim)
    ax_stub.set_yticks([stub_ylim[0]])
    adjust_ax_style(ax_stub)
    label_stub_points(ax_stub, frame, sizes, policies, stub_ylim=stub_ylim, scale=scale)

    # Break marks: one diagonal at the bottom of the main axis and one at
    # the top of the stub, both on the left spine.
    ax_main.plot([0], [0], transform=ax_main.transAxes, **BREAK_MARK)
    ax_stub.plot([0], [1], transform=ax_stub.transAxes, **BREAK_MARK)


def split_tps_legend(
    ax_main: mpl.axes.Axes,
    ax_stub: mpl.axes.Axes,
    frame: pd.DataFrame,
    policies,
    *,
    floor: float,
    scale: float,
) -> None:
    """Key the (a) policies on the axis their points sit on.

    A policy whose line drops below the main axis is keyed in the stub,
    beside the points that put it there; the rest are keyed in the upper
    left of the main axis.  Neither block is then more than two rows, and
    the stub carries its row in space it was not using.
    """
    in_stub = [
        (policy, label)
        for policy, label in policies
        if (frame[frame["policy"] == policy]["goodtps"].to_numpy(dtype=float) * scale
            < floor).any()
    ]
    in_main = [pair for pair in policies if pair not in in_stub]
    ax_main.legend(
        handles=method_handles(in_main),
        loc="upper left",
        bbox_to_anchor=(0.12, 1.03),  # clear of the y tick labels, still left of the rise
        ncol=2,
        columnspacing=0.6,
        labelspacing=0.22,
        borderaxespad=0.0,
        **LEGEND_KW,
    )
    if in_stub:
        ax_stub.legend(
            handles=method_handles(in_stub),
            loc="center right",
            bbox_to_anchor=(1.0, 0.5),
            ncol=len(in_stub),
            columnspacing=0.6,
            borderaxespad=0.0,
            **LEGEND_KW,
        )


def label_stub_points(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    sizes,
    policies,
    *,
    stub_ylim: tuple[float, float],
    scale: float,
) -> None:
    """Write the value beside every point that falls inside the stub.

    The stub is about two text lines tall.  A lone label sits above its
    marker in the lower half and below it in the upper half, and goes on
    the left when it is above the marker and the line rises to the right,
    so the line does not cross it.  When several policies share an x, all
    their labels go on the left and split the stub height between them in
    value order, so each label is level with its own marker.
    """
    lo, hi = stub_ylim
    mid = (lo + hi) / 2.0
    for i, size in enumerate(sizes):
        clipped = []
        for policy, _label in policies:
            series = frame[frame["policy"] == policy].set_index("point").loc[sizes]
            values = series["goodtps"].to_numpy(dtype=float) * scale
            if values[i] < hi:
                clipped.append((policy, values))
        if not clipped:
            continue
        if len(clipped) == 1:
            policy, values = clipped[0]
            value = values[i]
            above = value < mid
            rises = i + 1 < len(values) and values[i + 1] > value
            side = "left" if (above and rises) else "right"
            placements = [(policy, value, side, value, "bottom" if above else "top")]
        else:
            clipped.sort(key=lambda item: item[1][i])
            step = (hi - lo) / len(clipped)
            placements = [
                (policy, values[i], "left", lo + j * step, "bottom")
                for j, (policy, values) in enumerate(clipped)
            ]
        for policy, value, side, y, va in placements:
            ax.text(
                i + (STUB_LABEL_DX if side == "right" else -STUB_LABEL_DX),
                y,
                f"{value:.0f}",
                color=shade(PSV.LINE_STYLES[policy]["color"]),
                fontsize=FONTSIZE - 1,
                ha="left" if side == "right" else "right",
                va=va,
                zorder=6,
            )


def draw_hit_breakdown(
    ax: mpl.axes.Axes, csv_path: Path, policies, *, legend_inside: bool = False,
    hit_ylim: tuple[float, float] | None = None,
    hit_yticks: list[float] | None = None,
) -> None:
    frame = pd.read_csv(csv_path)
    frame = frame[frame["policy"].isin([policy for policy, _label in policies])]
    sizes = sorted(frame["store_gb"].unique())
    centers = np.arange(len(sizes), dtype=float)
    offsets = (np.arange(len(policies)) - (len(policies) - 1) / 2.0) * BAR_WIDTH
    width = BAR_WIDTH * 0.92

    for offset, (policy, _label) in zip(offsets, policies):
        color = PSV.LINE_STYLES[policy]["color"]
        sub = frame[frame["policy"] == policy].set_index("store_gb").loc[sizes]
        local = sub["gpu_hit_pct"].to_numpy(dtype=float)
        global_hit = sub["cpu_hit_pct"].to_numpy(dtype=float)
        x = centers + offset

        # Local-tier share: tinted solid segment with a thin dark edge.
        ax.bar(
            x,
            local,
            width,
            color=tint(color),
            edgecolor=BAR_EDGE,
            linewidth=BAR_EDGE_LW,
            zorder=3,
        )
        # Global-tier share: white segment carrying only a hatch in the
        # policy colour (hatch colour comes from edgecolor, so the segment
        # draws no edge of its own).
        ax.bar(
            x,
            global_hit,
            width,
            bottom=local,
            facecolor="white",
            edgecolor=color,
            linewidth=0.0,
            hatch=HATCH,
            zorder=3,
        )
        # The policy's line marker on top of its stack, so a bar can be
        # read off the (a) legend without matching tints by eye.
        style = PSV.LINE_STYLES[policy]
        ax.plot(
            x,
            local + global_hit + BAR_MARKER_DY,
            linestyle="none",
            marker=style["marker"],
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style.get("markeredgecolor", color),
            markersize=BAR_MARKER_SZ * (1.45 if policy == PSV.SYSTEM else 1.0),
            markeredgewidth=0.7,
            clip_on=False,
            zorder=5,
        )
        # One dark outline around the whole stack.
        for xi, lo, gl in zip(x, local, global_hit):
            if gl <= 0:
                continue
            ax.add_patch(
                Rectangle(
                    (xi - width / 2.0, 0.0),
                    width,
                    lo + gl,
                    facecolor="none",
                    edgecolor=BAR_EDGE,
                    linewidth=BAR_EDGE_LW,
                    zorder=4,
                )
            )

    panel_label(ax, "(b)", low=legend_inside)
    if legend_inside:
        ax.legend(
            handles=hit_handles(),
            loc="upper left",
            bbox_to_anchor=(0.015, 1.04),
            ncol=2,
            columnspacing=0.6,
            borderaxespad=0.0,
            **LEGEND_KW,
        )
    ax.set_xlabel("Global-tier capacity (GB per node)", fontsize=XLABEL_SZ, labelpad=3.0)
    ax.set_ylabel("Hit ratio (%)", fontsize=YLABEL_SZ, labelpad=3.0)
    ax.set_xticks(centers)
    ax.set_xticklabels(capacity_labels(sizes))
    ax.set_xlim(*XLIM)
    # The legend (or the policy markers above the tallest stack, about
    # 78 %) needs a clear band above the bars.  That "about 78 %" is the Ali
    # trace's; a workload whose stacks run higher has to say so.  On the
    # codex trace total reuse is 92-96 % at every capacity, so with these
    # limits the bar tops and the clip_on=False policy markers drawn above
    # them overflow the panel into the (a) stub -- hence hit_ylim/hit_yticks.
    # Callers that pass neither keep the original numbers exactly.
    ax.set_ylim(*(hit_ylim if hit_ylim is not None
                  else (0, 96 if legend_inside else 88)))
    ax.set_yticks(hit_yticks if hit_yticks is not None else [0, 25, 50, 75])
    adjust_ax_style(ax)


# ── Main ─────────────────────────────────────────────────────────────
def render(
    *,
    tps_csv: Path,
    hit_csv: Path,
    setup: str,
    tps_ylabel: str,
    tps_ylim: tuple[float, float],
    tps_yticks: list[float],
    tps_stub_ylim: tuple[float, float],
    tps_scale: float = 1.0,
    legend_inside: bool = False,
    # Panel (b)'s y window, for a workload whose reuse stacks run higher than
    # the default limits allow; see draw_hit_breakdown.
    hit_ylim: tuple[float, float] | None = None,
    hit_yticks: list[float] | None = None,
    hf: float = HF,
    output_stem: Path,
) -> None:
    policies = PSV.policies(setup)
    ctx = ["science", "no-latex"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(ctx):
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                "mathtext.fontset": "stix",
                "hatch.linewidth": HATCH_LW,
            }
        )
        fig = plt.figure(constrained_layout=False)
        fig.set_size_inches(get_figsize(LATEX_COL, wf=WF, hf=hf))
        spec = gridspec.GridSpec(
            nrows=2,
            ncols=1,
            figure=fig,
            height_ratios=[PANEL_A * (1.0 + STUB_RATIO), PANEL_B],
            hspace=0.07,
        )
        spec_tps = spec[0, 0].subgridspec(
            nrows=2,
            ncols=1,
            height_ratios=[1.0, STUB_RATIO],
            hspace=STUB_GAP,
        )
        ax_tps = fig.add_subplot(spec_tps[0, 0])
        ax_stub = fig.add_subplot(spec_tps[1, 0])
        ax_hit = fig.add_subplot(spec[1, 0])

        draw_tps(
            ax_tps,
            ax_stub,
            tps_csv,
            policies,
            ylabel=tps_ylabel,
            ylim=tps_ylim,
            yticks=tps_yticks,
            stub_ylim=tps_stub_ylim,
            scale=tps_scale,
            legend_inside=legend_inside,
        )
        draw_hit_breakdown(
            ax_hit,
            hit_csv,
            policies,
            legend_inside=legend_inside,
            hit_ylim=hit_ylim,
            hit_yticks=hit_yticks,
        )
        fig.align_ylabels([ax_tps, ax_stub, ax_hit])

        # One legend for both panels: three columns of policies, then a
        # fourth column with the two hit-ratio swatches.  Matplotlib fills
        # legend columns top-to-bottom, so ncol=4 over 8 handles gives that.
        # The columns are spaced to span the panel width: at the default
        # spacing the three ran together into one block, and the figure is
        # a column wide either way.
        if not legend_inside:
            fig.legend(
                handles=method_handles(policies) + hit_handles(),
                loc="lower center",
                bbox_to_anchor=(0.56, 0.99),
                ncol=3,
                columnspacing=1.2,
                labelspacing=0.2,
                **LEGEND_KW,
            )
        fig.subplots_adjust(left=0.155, right=0.985, bottom=0.135, top=0.985)
        save_outputs(fig, output_stem)
        plt.close(fig)
