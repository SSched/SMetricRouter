"""Shared renderer for the TPS + load-imbalance figures (Fig. 14, 18, 22).

Each figure has two panels side by side, one column wide:

  (a) one line per policy: TPS within SLO over the request-rate ladder;
  (b) one curve per policy: the distribution of the per-window load
      imbalance.  In each 30 s window we take the ratio between the
      busiest instance's load and the mean load across instances, and
      plot the CDF of those per-window ratios.  The load imbalance the
      text quotes (defined in the analysis-methods section) is the mean
      of one of these distributions.

The load an instance carries is the metric the setup schedules against:
the number of running requests on a P/D-colocated instance (Fig. 14, 18),
the running plus waiting requests on a prefill-only one (Fig. 21, 29), whose
token-capped batch leaves an overloaded instance's extra requests waiting.

Panel (b) replaces the six per-policy load heatmaps these figures used to
carry.  The heatmaps shaded the same load matrix the CDF summarizes, but
their shades were too close to compare across policies, and the imbalance
value printed in each panel was easy to miss.  The CDF shows that value's
distribution instead, and the policies separate as curves.

Layout and style come from capacity_sweep_v3, so these three figures are a
matched set with the capacity sweeps (Fig. 15, 19, 23): one column wide,
the same line identity, grid, spines and legend.  The per-figure scripts
pass data paths and axis settings and nothing else.

Panel (b) also marks the tail of each distribution, because that is where
the curves cross: llm-d (session) is the most balanced policy at the median
on the 235B setting yet has a longer tail than ours, and the top 5 % of a
CDF is too thin a band to show it.  A short tick on the panel's top edge
marks every policy's worst window (its curve's end, the max of its
distribution).  For the two policies the text compares on the tail (ours
and llm-d (session)), a dot marks the P95 on the curve, the max is written
beside its tick, and a note in the empty lower-right corner lists both
numbers.  The corner is empty on Fig. 14, 18 and 22: the curves have reached
1 there, and the worst policy's curve passes it above the note.  It need not
be -- on a workload whose imbalance range is wide enough that the collapsed
arms' curves rise through the corner, the note and the panel label move
(imbalance_note_anchor, imbalance_panel_label_lowright in render).

The two panels sit side by side rather than stacked, as in the latency CDFs
(Fig. 16, 20, 24).  Stacking them inside one column halves the height each
panel gets, and (a) is the panel that needs it: its lines separate along y,
and at half height the whole rate ladder collapsed into a band.  Side by
side, (a) keeps its full height and gives up width, which costs it little --
it carries five or six x ticks.  (b) takes 60 % of the width (WIDTH_RATIOS):
its seven max ticks and two number labels sit on one edge, and at equal
widths the labels ran into each other.  The two panels do not share an x axis --
(a) is a request rate, (b) is a ratio -- so both carry their own ticks and
label.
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
# is this figure's own: two panels side by side read as landscape, not as
# two squares, and the legend above takes the rest of the room.
WF = 0.95   # the legend overhangs the axes, so the saved PDF is wider than
            # this nominal width; 0.95 lands it just inside one column
HF = 0.30
MARGINS = dict(left=0.115, right=0.985, bottom=0.36, top=0.985)

# Seven curves in a panel 43 pt tall: the shared line identity is drawn at
# 0.7 of its weight so the curves stay apart where they cross.  The legend
# keeps the full weight, where the identity has to be read.
WEIGHT = 0.7

# (a) : (b).  See the module docstring.
WIDTH_RATIOS = (0.8, 1.2)

# The two policies whose tail the text compares: a P95 dot on the curve, the
# max written beside its top-edge tick, both numbers in the corner note.
HIGHLIGHT = (PSV.SYSTEM, "llmd")
NOTE_FONTSIZE = 5.8
NOTE_ANCHOR = (0.97, 0.06)   # axes fraction; the note grows upward from here
# Where a panel label goes when its upper-left corner is not empty.  The
# lower-right one is slo_sensitivity.py's, so the figures stay a matched set.
PANEL_LABEL_LOWRIGHT = (0.965, 0.04)
NOTE_ROW = 0.12              # axes fraction between the note's rows
MAX_LABEL_Y = 0.905          # axes fraction; the max labels hang from the top edge
MAX_LABEL_DX = 0.03          # data units; gap between a max tick and its label

RAW_BIN_S = 10.0   # bin width of the .npz
BIN_S = 30.0       # bin width of a window


# ── Helpers ──────────────────────────────────────────────────────────
def rebin(matrix: np.ndarray) -> np.ndarray:
    """Average consecutive RAW_BIN_S bins into BIN_S bins ([T, n] in and out)."""
    group = max(1, int(round(BIN_S / RAW_BIN_S)))
    rows = (matrix.shape[0] // group) * group
    return matrix[:rows].reshape(-1, group, matrix.shape[1]).mean(1)


def window_imbalance(data_dir: Path, policy: str, load_key: str) -> np.ndarray:
    """Per-window max-to-mean load ratio across instances, one per window."""
    raw = np.load(Path(data_dir) / f"raw_{policy}.npz")
    matrix = rebin(raw[load_key].astype(np.float64))
    mean = matrix.mean(axis=1)
    live = mean > 0
    return matrix.max(axis=1)[live] / mean[live]


def cdf_transform(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted samples and a 0..1 empirical CDF."""
    x = np.sort(np.asarray(samples, dtype=np.float64))
    if len(x) <= 1:
        return x, np.ones_like(x)
    return x, np.arange(len(x), dtype=np.float64) / (len(x) - 1)


def line_kwargs(policy: str) -> dict:
    """The policy's shared line identity at full weight."""
    style = PSV.LINE_STYLES[policy]
    emph = PSV.emphasis(policy)
    return dict(
        color=style["color"],
        linestyle=style["linestyle"],
        marker=style["marker"],
        markerfacecolor=style["markerfacecolor"],
        markeredgecolor=style.get("markeredgecolor", style["color"]),
        markersize=CS.MARKER_SZ * emph,
        linewidth=CS.LINEWIDTH * emph,
        zorder=5 if policy == PSV.SYSTEM else 3,
    )


def thin_line_kwargs(policy: str) -> dict:
    """line_kwargs thinned to WEIGHT, the weight the panels draw at."""
    kw = line_kwargs(policy)
    kw["linewidth"] *= WEIGHT
    kw["markersize"] *= WEIGHT
    return kw


# ── Draw Functions ───────────────────────────────────────────────────
def draw_tps(ax, csv_path: Path, policies, *, ylabel: str,
             ylim: tuple[float, float], yticks: list[float],
             scale: float = 1.0, xticks: list[float] | None = None,
             rate_max: float | None = None,
             rate_map: dict[float, float] | None = None,
             panel_label_low: bool = False) -> None:
    """Panel (a): TPS within SLO over the request-rate ladder.

    rate_max truncates the ladder: a setup whose ladder was bought past the
    rung where the baselines still serve anything passes the last rung worth
    drawing, and the rungs above it are dropped.

    rate_map rewrites the CSV's rates before drawing: a ladder whose CSV
    holds absolute request rates passes the multiple of its base rate each
    rung is, so the axis stays a normalized request rate like the Ali one.
    """
    frame = pd.read_csv(csv_path)
    if rate_map is not None:
        frame["rate"] = frame["rate"].map(lambda rate: rate_map[rate])
    rates = sorted(frame["rate"].unique())
    if rate_max is not None:
        rates = [rate for rate in rates if rate <= rate_max]

    for policy, label in policies:
        sub = frame[frame["policy"] == policy].set_index("rate").loc[rates]
        ax.plot(rates, sub["goodtps"].to_numpy(dtype=float) * scale,
                label=label, **thin_line_kwargs(policy))

    # Label every rung by default; a dense ladder (235B is eight rungs on a
    # linear axis) passes its own thinned list so the labels do not run
    # together.  1.75 rather than 1.75000 -- the 235B ladder has fractional
    # multipliers and the default float labels crowd the axis.
    ticks = rates if xticks is None else xticks
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick:g}" for tick in ticks])
    ax.set_xlabel("Normalized request rate", fontsize=CS.XLABEL_SZ,
                  labelpad=2.6)
    ax.set_ylabel(ylabel, fontsize=CS.YLABEL_SZ, labelpad=3.0)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    # The label goes to the lower left when the curves fill the upper one:
    # on a ladder whose rungs all serve near the axis top, they do.
    CS.panel_label(ax, "(a)", low=panel_label_low)
    CS.adjust_ax_style(ax)


def draw_max_ticks(ax, values: dict[str, np.ndarray]) -> None:
    """A short tick on the top edge at every policy's worst window."""
    for policy, samples in values.items():
        style = PSV.LINE_STYLES[policy]
        emph = 1.0 if policy == PSV.SYSTEM else 0.8
        ax.plot(samples.max(), 1.0, marker="|", markersize=5.5 * emph,
                markeredgewidth=1.0 * emph, color=style["color"],
                linestyle="none", zorder=8, clip_on=False)


def draw_tail_marks(ax, values: dict[str, np.ndarray], highlight,
                    note_anchor=NOTE_ANCHOR) -> None:
    """P95 dots, max labels and the corner note for the highlighted policies.

    The first highlighted policy's max label sits left of its tick and the
    second's right of it, so the two labels never meet when the ticks are
    close (0.2 apart on Fig. 14).
    """
    sides = ("right", "left")
    for policy, side in zip(highlight, sides):
        samples = values[policy]
        color = PSV.LINE_STYLES[policy]["color"]
        p95, top = np.percentile(samples, 95), samples.max()
        ax.plot(p95, 0.95, marker="o", markersize=2.8, color=color,
                markeredgecolor="white", markeredgewidth=0.4,
                linestyle="none", zorder=9)
        dx = -MAX_LABEL_DX if side == "right" else MAX_LABEL_DX
        ax.text(top + dx, MAX_LABEL_Y, f"{top:.2f}", fontsize=NOTE_FONTSIZE,
                color=color, ha=side, va="top", zorder=9,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white",
                          edgecolor="none", alpha=0.85))

    # The note: a header row, then one row per highlighted policy with its
    # legend marker in place of its name (the names did not fit beside the
    # worst policy's curve).
    x_right, y_base = note_anchor
    rows = [(None, "P95 / max")]
    rows += [(policy, f"{np.percentile(values[policy], 95):.2f} / "
                      f"{values[policy].max():.2f}") for policy in highlight]
    for index, (policy, text) in enumerate(rows):
        y = y_base + NOTE_ROW * (len(rows) - 1 - index)
        color = "black" if policy is None else PSV.LINE_STYLES[policy]["color"]
        ax.text(x_right, y, text, transform=ax.transAxes,
                fontsize=NOTE_FONTSIZE, color=color, ha="right", va="bottom",
                zorder=9)
        if policy is None:
            continue
        style = PSV.LINE_STYLES[policy]
        emph = PSV.emphasis(policy)
        ax.plot(x_right - 0.36, y + 0.035, transform=ax.transAxes,
                marker=style["marker"], color=style["color"],
                markerfacecolor=style["markerfacecolor"],
                markeredgecolor=style.get("markeredgecolor", style["color"]),
                markersize=CS.MARKER_SZ * emph, linestyle="none",
                zorder=9, clip_on=False)


def draw_imbalance_cdf(ax, data_dir: Path, policies, *, load_key: str,
                       xlim: tuple[float, float], xticks: list[float],
                       highlight=HIGHLIGHT,
                       note_anchor=NOTE_ANCHOR,
                       panel_label_lowright: bool = False) -> None:
    """Panel (b): CDF of the per-window load imbalance, one curve per policy,
    with the tail marks the module docstring describes."""
    values = {}
    for policy, label in policies:
        samples = window_imbalance(data_dir, policy, load_key)
        if len(samples) == 0:
            continue
        values[policy] = samples
        x, y = cdf_transform(samples)
        ax.plot(x, y, label=label, markevery=max(1, len(x) // 8),
                **thin_line_kwargs(policy))
    draw_max_ticks(ax, values)
    draw_tail_marks(ax, values, highlight, note_anchor)

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{tick:g}" for tick in xticks])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", ".5", "1"])
    # One label on every figure: the load behind it differs by setup (see
    # the module docstring), the max/mean ratio does not.
    ax.set_xlabel("Load imbalance (max/mean)", fontsize=CS.XLABEL_SZ,
                  labelpad=2.6)
    ax.set_ylabel("CDF", fontsize=CS.YLABEL_SZ, labelpad=3.0)
    if panel_label_lowright:
        # Wide-range workloads leave no empty upper-left corner here: the
        # collapsed arms' curves rise through it.
        ax.text(*PANEL_LABEL_LOWRIGHT, "(b)", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=CS.FONTSIZE)
    else:
        CS.panel_label(ax, "(b)")
    CS.adjust_ax_style(ax)


# ── Figure ───────────────────────────────────────────────────────────
def render(*, tps_csv: Path, load_dir: Path, setup: str, tps_ylabel: str,
           tps_ylim: tuple[float, float], tps_yticks: list[float],
           load_key: str, imbalance_xlim: tuple[float, float],
           imbalance_xticks: list[float],
           output_stem: Path, tps_scale: float = 1.0,
           tps_xticks: list[float] | None = None,
           tps_rate_max: float | None = None,
           # What a ladder that is not the Ali ladder needs: its rates
           # rewritten as multiples of its base rate, and panel labels and a
           # corner note that can be moved off the corners its curves now
           # occupy.  The defaults reproduce Fig. 14, 18 and 22 exactly.
           tps_rate_map: dict[float, float] | None = None,
           tps_panel_label_low: bool = False,
           imbalance_note_anchor=NOTE_ANCHOR,
           imbalance_panel_label_lowright: bool = False) -> None:
    policies = PSV.policies(setup)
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
        fig.set_size_inches(CS.get_figsize(CS.LATEX_COL, wf=WF, hf=HF))
        spec = gridspec.GridSpec(nrows=1, ncols=2, figure=fig,
                                 width_ratios=list(WIDTH_RATIOS), wspace=0.34)
        ax_tps = fig.add_subplot(spec[0, 0])
        ax_cdf = fig.add_subplot(spec[0, 1])

        draw_tps(ax_tps, tps_csv, policies, ylabel=tps_ylabel, ylim=tps_ylim,
                 yticks=tps_yticks, scale=tps_scale, xticks=tps_xticks,
                 rate_max=tps_rate_max, rate_map=tps_rate_map,
                 panel_label_low=tps_panel_label_low)
        draw_imbalance_cdf(ax_cdf, load_dir, policies, load_key=load_key,
                           xlim=imbalance_xlim, xticks=imbalance_xticks,
                           note_anchor=imbalance_note_anchor,
                           panel_label_lowright=imbalance_panel_label_lowright)

        # One legend for both panels, above the figure.  Matplotlib fills
        # columns top-to-bottom, so ncol=4 over seven handles gives 4 + 3,
        # a two-row legend.  It is centred on the figure, not on the axes,
        # because it is as wide as the figure: off centre it overhangs an
        # edge, and bbox_inches="tight" then widens the saved PDF past one
        # column.
        fig.legend(
            handles=CS.method_handles(policies),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=4,
            columnspacing=0.35,
            labelspacing=0.5,
            **{**CS.LEGEND_KW, "handlelength": 1.5, "handletextpad": 0.4},
        )
        fig.subplots_adjust(**MARGINS)
        CS.save_outputs(fig, output_stem)
        plt.close(fig)
