#!/usr/bin/env python3
"""Motivation figure assembled from existing scheduler plots.

The figure keeps the original chart forms: goodput vs. global-tier size,
KV-cache hit breakdown by policy, and the load-imbalance CDF.

All three panels read the v3 measurement round, the same one the evaluation
uses, so the numbers quoted in section 4.1 and section 5.2 agree.  Panels (a)
and (b) sweep the global tier over 0/128/256/512 GB per node against a
160 GB-per-node local tier (20 GB on each of the 8 GPUs), which the x axis
reports as a global/local ratio of 0, 0.8x, 1.6x and 3.2x; the "fully
provisioned" tier of the text is the 256 GB (1.6x) point, the default of
the evaluation, and the 512 GB point is named by its ratio, 3.2x.  Panel
(c) is the 256 GB-per-node run at the 8x request rate, the rate Fig. 12
reads the lineup policies at, so CompanyY's curve is the same curve in
both figures.  Its load is the one Fig. 12 uses: vLLM's
num_requests_running per instance, averaged into 30 s windows over the
steady 300-1500 s dispatch window.  In each window we take the ratio
between the busiest instance's load and the mean load across the 32
instances, and plot the CDF of those per-window ratios, one curve per
method, restricted to the three methods this section compares.  The
three methods carry their policy_style_v3 identity, the one Fig. 12 and
the evaluation figures use, so a line means the same policy in every
figure.  "Load Balance" in all three panels is the request-count
balancer (ssched arm `lbr`, argmin running + waiting requests), captured
2026-09-07 at the lineup's 1800 s replay contract: panels (a)(b) at the
sweep's per-provisioning rates r7/r8/r9/r10, panel (c) at r8/kvs32.  It
is the arm this section's load argument is about, because it balances
the quantity panel (c) plots.  Since 2026-09-09 it is also the arm behind
the paper's "linear" id everywhere -- Fig. 12's held-out curve and the
evaluation figures -- so this script reads "linear" like every other.
The token balancer it replaced (`lbt`) spreads in-flight tokens; on
this workload those are 85-95 % decode context, so its request count
still swings (2.04x mean, 3.13x worst window) against the request
balancer's 1.48x / 1.83x.  Panel (c) replaces
the three per-method load heatmaps this figure used to carry: the heatmaps
shaded the same load matrix the CDF summarizes, but their shades were too
close to compare across methods.  The script prints the mean of each
distribution, the load-imbalance numbers quoted in section 4.1.
"""

# -- Section 1: Imports ------------------------------------------------------

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ssched-matplotlib"))

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import policy_style_v3 as PSV
import tools as T


# -- Section 2: Style Config -------------------------------------------------

FONTSIZE = 10.3
LINEWIDTH = 0.9
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
LEG_FONT = FONTSIZE
MARKER_SZ = 3.6
TOP_PANEL_BOX_ASPECT = 0.51
# Gap above the top panels before the first legend row, and between the two
# rows, both in figure fractions.
LEG_ROW_GAP = 0.06
LEG_ROW_PITCH = 0.082
# Each row is centred on the figure; the entries sit at their natural width
# so neighbouring entries stay closer than the handle-to-label gap.
LEG_ROW_CENTER = 0.49
LEG_COLSPACING = 1.0
LEG_HANDLETEXTPAD = 0.5

LATEX_COL = 237.13594
WF = 1.10
HF = 0.693

SPINE_WIDTH = 0.3
GRID_WIDTH = 0.1
GRID_COLOR = "grey"
BAR_WIDTH = 0.30
# The drop shadow is the paper-wide one (tools.add_bar_shadow), cast once
# per stack rather than once per segment: a shadow on the upper segment
# would land on the lower one and draw a dark seam across the stack.
LOAD_KEY = "num_running"
RAW_BIN_S = 10.0   # bin width of the .npz
BIN_S = 30.0       # bin width of a window
# CompanyY's r8 run reaches 4.9x; the axis is the one Fig. 12 uses, so the
# shared CompanyY curve sits at the same place in both figures.
CDF_XLIM = (1.0, 5.5)
CDF_XTICKS = [1.0, 2.0, 3.0, 4.0, 5.0]
LOCAL_STORE_GB_PER_NODE = 160.0
FULLY_PROVISIONED_STORE_GB = 512

POLICIES = [
    ("linear", "Load Balance"),
    ("lmetric", "LMetric"),
    ("ali", "CompanyY"),
]

# The shared line identities of Fig. 12 and the evaluation figures, so a
# line means the same policy in every figure.
LINE_STYLES = {policy: PSV.style(policy) for policy, _label in POLICIES}

NOKVS_COLOR = "#268BD2"
KVS_COLOR = "#DC322F"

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
        "hatch.linewidth": 0.45,
        "savefig.bbox": "tight",
    }
)


# -- Section 3: Helpers ------------------------------------------------------

def get_figsize(columnwidth_pt: float, wf: float = WF, hf: float = HF) -> tuple[float, float]:
    inches_per_pt = 1.0 / 72.27
    return columnwidth_pt * wf * inches_per_pt, columnwidth_pt * hf * inches_per_pt


def adjust_ax_style(ax: mpl.axes.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)
    ax.spines["top"].set_linewidth(0.0)
    ax.spines["right"].set_linewidth(0.0)
    ax.tick_params(axis="x", which="major", width=SPINE_WIDTH, length=0, pad=2.4)
    ax.tick_params(axis="y", which="major", width=SPINE_WIDTH, length=2, pad=2.4)
    ax.tick_params(which="minor", width=0, length=0)
    ax.minorticks_off()
    T.apply_reference_grid(ax, axis="both")


def rebin(matrix: np.ndarray) -> np.ndarray:
    """Average consecutive RAW_BIN_S bins into BIN_S bins ([T, n] in and out)."""
    g = max(1, int(round(BIN_S / RAW_BIN_S)))
    n = (matrix.shape[0] // g) * g
    return matrix[:n].reshape(-1, g, matrix.shape[1]).mean(1)


def window_imbalance(matrix: np.ndarray) -> np.ndarray:
    """Section 4 statistic on a [T, n] matrix, before it is averaged: the
    per-window max-to-mean load ratio across instances, one per window."""
    mean = matrix.mean(axis=1)
    ok = mean > 0
    return matrix.max(axis=1)[ok] / mean[ok]


def cdf_transform(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted samples and a 0..1 empirical CDF."""
    x = np.sort(np.asarray(samples, dtype=np.float64))
    if len(x) <= 1:
        return x, np.ones_like(x)
    return x, np.arange(len(x), dtype=np.float64) / (len(x) - 1)


def save_outputs(fig: mpl.figure.Figure, stem: Path) -> None:
    for ext in T.output_formats():
        fig.savefig(f"{stem}.{ext}", dpi=1000, format=ext, bbox_inches="tight")


# -- Section 4: Draw Functions ----------------------------------------------

def draw_goodput(ax: mpl.axes.Axes, csv_path: Path) -> None:
    frame = pd.read_csv(csv_path)
    sizes = sorted(frame["point"].unique())
    xpos = np.arange(len(sizes))

    for policy, label in POLICIES:
        sub = frame[frame["policy"] == policy].set_index("point").loc[sizes]
        style = LINE_STYLES[policy]
        yvals = sub["goodtps"].to_numpy()
        ax.plot(
            xpos,
            yvals,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style["markeredgecolor"],
            markersize=MARKER_SZ,
            linewidth=LINEWIDTH,
            zorder=3,
        )

    ax.text(0.985, 0.04, "(a)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=FONTSIZE)
    ax.set_xlabel("Global/Local capacity", labelpad=2.4)
    ax.set_ylabel("TPS", labelpad=2.4)
    ax.set_xticks(xpos)
    ax.set_xticklabels(
        ["0" if size == 0 else f"{size / LOCAL_STORE_GB_PER_NODE:.1f}x" for size in sizes]
    )
    ax.set_xlim(-0.12, xpos[-1] + 0.15)
    # LMetric tops out at 1920.1 at the 3.2x point.
    ax.set_ylim(0, 2100)
    ax.set_yticks([0, 700, 1400, 2100])
    ax.set_box_aspect(TOP_PANEL_BOX_ASPECT)
    adjust_ax_style(ax)
    # The three line identities are shared with panel (c), so the legend is
    # a figure-level row (main); handing back the handles keeps it here.
    return ax.get_legend_handles_labels()[0]


def draw_hit_breakdown(ax: mpl.axes.Axes, csv_path: Path) -> None:
    frame = pd.read_csv(csv_path)
    nokvs = frame[frame["store_gb"] == 0].set_index("policy")
    kvs = frame[frame["store_gb"] == FULLY_PROVISIONED_STORE_GB].set_index("policy")
    xpos = np.arange(len(POLICIES))

    for offset, cond, color, label in [
        (-BAR_WIDTH / 2, nokvs, NOKVS_COLOR, "GPU/no"),
        (BAR_WIDTH / 2, kvs, KVS_COLOR, "GPU/512G"),
    ]:
        gpu = np.array([cond.loc[policy, "gpu_hit_pct"] for policy, _label in POLICIES])
        cpu = np.array([cond.loc[policy, "cpu_hit_pct"] for policy, _label in POLICIES])
        for x, lo, gl in zip(xpos + offset, gpu, cpu):
            T.add_bar_shadow(ax, x, lo + gl, BAR_WIDTH)
        gpu_bars = ax.bar(xpos + offset, gpu, BAR_WIDTH, label=label, zorder=3)
        T.apply_reference_bar_style(gpu_bars, fill=color, alpha=0.85, shadow=False)
        if np.any(cpu > 0):
            cpu_bars = ax.bar(
                xpos + offset,
                cpu,
                BAR_WIDTH,
                bottom=gpu,
                color="#F6B3B3",
                alpha=0.80,
                hatch="////",
                edgecolor=T.REFERENCE_BAR_EDGE,
                linewidth=T.REFERENCE_BAR_LINEWIDTH,
                label="CPU/512G",
                zorder=3,
            )
            T.apply_reference_bar_style(cpu_bars, alpha=0.80, shadow=False)
        # CompanyY's two bars are only 3 points apart, so nudge each label
        # outward and shrink it; otherwise "74" and "77" read as one number.
        for x, total in zip(xpos + offset, gpu + cpu):
            ax.text(
                x + (0.055 if offset > 0 else -0.055),
                total + 1.2,
                f"{total:.0f}",
                ha="center",
                va="bottom",
                fontsize=FONTSIZE - 2.1,
                color="#222222",
            )

    ax.text(0.02, 0.955, "(b)", transform=ax.transAxes,
            ha="left", va="top", fontsize=FONTSIZE)
    ax.set_xlabel("")
    ax.set_ylabel("Hit ratio (%)", labelpad=2.4)
    ax.set_xticks(xpos)
    ax.set_xticklabels(
        ["LB", "LMetric", "CompanyY"],
        rotation=18,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_box_aspect(TOP_PANEL_BOX_ASPECT)
    adjust_ax_style(ax)
    bar_handles = [
        Patch(facecolor=NOKVS_COLOR, alpha=0.85, edgecolor=T.REFERENCE_BAR_EDGE,
              linewidth=T.REFERENCE_BAR_LINEWIDTH, label="No global KVS"),
        Patch(facecolor="#F6B3B3", alpha=0.80, edgecolor=T.REFERENCE_BAR_EDGE,
              linewidth=T.REFERENCE_BAR_LINEWIDTH, hatch="////", label="Global hit"),
        Patch(facecolor=KVS_COLOR, alpha=0.85, edgecolor=T.REFERENCE_BAR_EDGE,
              linewidth=T.REFERENCE_BAR_LINEWIDTH, label="Local hit"),
    ]
    return bar_handles


def draw_imbalance_cdf(ax: mpl.axes.Axes, data_dir: Path) -> None:
    """Panel (c): the distribution of the per-window load imbalance, one
    curve per method, in the line identity panel (a) already gives them.

    The panel spans both columns because the comparison it makes is
    horizontal: the three curves separate along x, the imbalance ratio.
    """
    for policy, label in POLICIES:
        raw = np.load(data_dir / f"raw_{policy}.npz")
        values = window_imbalance(rebin(raw[LOAD_KEY].astype(np.float64)))
        print(f"  Fig 11(c) load imbalance {label}: {values.mean():.2f}")
        x, y = cdf_transform(values)
        style = LINE_STYLES[policy]
        ax.plot(
            x,
            y,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style["markeredgecolor"],
            markersize=MARKER_SZ,
            linewidth=LINEWIDTH,
            markevery=max(1, len(x) // 8),
            zorder=3,
        )

    ax.text(0.995, 0.05, "(c)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=FONTSIZE)
    ax.set_xlabel("Load imbalance (max/mean)", labelpad=2.4)
    ax.set_ylabel("CDF", labelpad=2.4)
    ax.set_xlim(*CDF_XLIM)
    ax.set_xticks(CDF_XTICKS)
    ax.set_xticklabels([f"{tick:g}" for tick in CDF_XTICKS])
    ax.set_ylim(0, 1)
    # Three y ticks, not the five of Fig 15(b): this panel is short, and
    # five labels leave each less than a line of text.
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", ".5", "1"])
    adjust_ax_style(ax)


# -- Section 5: Main ---------------------------------------------------------

def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    output_stem = T.out_dir() / script_path.stem

    fig = plt.figure(figsize=get_figsize(LATEX_COL, wf=WF, hf=HF), constrained_layout=False)
    outer = gridspec.GridSpec(
        nrows=2,
        ncols=2,
        figure=fig,
        height_ratios=[0.78, 0.44],
        hspace=0.56,
        wspace=0.58,
    )

    ax_goodput = fig.add_subplot(outer[0, 0])
    ax_hit = fig.add_subplot(outer[0, 1])
    ax_cdf = fig.add_subplot(outer[1, :])

    line_handles = draw_goodput(ax_goodput, data_dir / "qwen30b-32inst-tps-by-cpu-cache-v3.csv")
    bar_handles = draw_hit_breakdown(ax_hit, data_dir / "qwen30b-32inst-reuse-by-cpu-cache-v3.csv")
    draw_imbalance_cdf(ax_cdf, data_dir / "sim-tokload-data" / "qwen30b_r8_kvs32_v3")

    # Both legends span the whole figure, one row each: the policy lines of
    # panels (a) and (c) on top, the bar breakdown of panel (b) below.  Two
    # legends over the two narrow top panels packed the entries too tightly.
    # box_aspect settles the top panels' height only at draw time, so read
    # their top back and stack the rows directly above it.
    fig.canvas.draw()
    panel_top = max(
        ax.get_window_extent().ymax for ax in (ax_goodput, ax_hit)
    ) / fig.bbox.height

    # The line row keeps the longest handle: its dash patterns only read at
    # length, while a bar patch is already unambiguous at half that.
    for handles, ypos, fontsize, handlelength in [
        (bar_handles, panel_top + LEG_ROW_GAP, LEG_FONT, 1.52),
        (line_handles, panel_top + LEG_ROW_GAP + LEG_ROW_PITCH, LEG_FONT, 2.08),
    ]:
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(LEG_ROW_CENTER, ypos),
            bbox_transform=fig.transFigure,
            ncol=len(handles),
            frameon=False,
            fontsize=fontsize,
            handlelength=handlelength,
            markerscale=1.2,
            handletextpad=LEG_HANDLETEXTPAD,
            columnspacing=LEG_COLSPACING,
            borderpad=0.1,
        )

    fig.subplots_adjust(left=0.13, right=0.95, bottom=0.13, top=0.90)
    save_outputs(fig, output_stem)
    plt.close(fig)


if __name__ == "__main__":
    main()
