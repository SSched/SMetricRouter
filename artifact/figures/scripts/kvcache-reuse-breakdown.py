#!/usr/bin/env python3
"""
KV-cache reuse breakdown: stacked reuse fraction of input demand
(intra-session / inter-session / system prompt). Full 2 h window, which shows the
cache warm-up ramp (the trailing partial bin is dropped during data prep).

Reads kvcache-reuse-breakdown.csv (Trace 1) and kvcache-reuse-breakdown-trace2.csv
(Trace 2) and writes kvcache-reuse-breakdown.{pdf,png} into this dir.

Usage:
    python kvcache-reuse-breakdown.py
"""

# -- Section 1: Imports ------------------------------------------------------
import os
from pathlib import Path

import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ssched-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import tools as T


# -- Section 2: Style Config -------------------------------------------------
FONTSIZE = 8.8
LINEWIDTH = 0.7
AREA_EDGE_WIDTH = 0.25
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
LEG_FONT = FONTSIZE
LATEX_COL = T.COLUMN_SINGLE
WF = 1.0
HF = 0.462
TWO_TRACE_HF = 0.40
GRID_COLOR = "#B8B8B8"
TEXT_COLOR = "#262626"
WARMUP_SKIP_FRAC = 1.0 / 3.0

AREA_STYLES = {
    "intra": "#B7D7E8",
    "content": "#5F7FB4",
    "system": "#DC625B",
}

T.use_paper_style(FONTSIZE)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": XTICK_SZ,
        "ytick.labelsize": YTICK_SZ,
        "legend.fontsize": LEG_FONT,
        "lines.linewidth": LINEWIDTH,
        "savefig.dpi": 1000,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# -- Section 3: Helpers ------------------------------------------------------
def get_figsize(columnwidth_pt: float, wf: float = WF, hf: float = HF) -> tuple[float, float]:
    return T.figsize(columnwidth_pt, wf=wf, hf=hf)


def adjust_ax_style(ax: mpl.axes.Axes, *, right_axis: bool = False) -> None:
    ax.spines["top"].set_linewidth(0.0)
    ax.spines["left"].set_linewidth(0.3)
    ax.spines["bottom"].set_linewidth(0.3)
    ax.spines["right"].set_linewidth(0.3 if right_axis else 0.0)
    ax.tick_params(axis="x", which="major", width=0.3, length=0, pad=2.5, top=False)
    ax.tick_params(
        axis="y",
        which="major",
        width=0.3,
        length=2,
        pad=2.5,
        right=right_axis,
        labelright=right_axis,
    )
    ax.tick_params(which="minor", width=0, length=0)
    ax.minorticks_off()
    ax.grid(color=GRID_COLOR, linestyle=(0, (5, 10)), linewidth=0.1, zorder=0)


def save_outputs(fig: mpl.figure.Figure, stem: str, outdir: Path) -> None:
    for ext in T.output_formats():
        fig.savefig(outdir / f"{stem}.{ext}", dpi=1000, format=ext, bbox_inches="tight")


def load_reuse_breakdown(csv_path: Path) -> dict[str, np.ndarray]:
    frame = pd.read_csv(csv_path).sort_values("bin_start_s").reset_index(drop=True)
    return {
        "time_min": frame["bin_start_s"].to_numpy(dtype=float) / 60.0,
        "intra": frame["intra_pct"].to_numpy(dtype=float),
        "content": frame["content_pct"].to_numpy(dtype=float),
        "system": frame["system_pct"].to_numpy(dtype=float),
    }


# -- Section 4: Draw Functions ----------------------------------------------
def draw_reuse_breakdown(
    ax: mpl.axes.Axes,
    data: dict[str, np.ndarray],
    *,
    trace_label: str,
    show_xlabel: bool = False,
    show_legend: bool = False,
) -> None:
    time_min = data["time_min"]
    reuse = data["intra"] + data["content"] + data["system"]

    ax.stackplot(
        time_min,
        data["intra"],
        data["content"],
        data["system"],
        colors=[AREA_STYLES["intra"], AREA_STYLES["content"], AREA_STYLES["system"]],
        labels=["intra-session", "inter-session", "system prompt"],
        edgecolor="white",
        linewidth=AREA_EDGE_WIDTH,
        alpha=0.96,
        zorder=2,
    )
    x_min = 0.0
    x_max = float(np.ceil(time_min.max() / 30.0) * 30.0)
    if show_xlabel:
        ax.set_xlabel("Elapsed time (min)", labelpad=2.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 105)
    ax.set_xticks(np.arange(0, x_max + 1, 30))
    ax.set_yticks([0, 50, 100])
    adjust_ax_style(ax)

    steady_start = int(len(reuse) * WARMUP_SKIP_FRAC)
    steady_state = reuse[steady_start:].mean()
    ax.text(
        x_max - 1.5,
        104.0,
        f"reuse ratio: {steady_state:.0f}%",
        ha="right",
        va="top",
        fontsize=LEG_FONT,
        color=TEXT_COLOR,
    )
    ax.text(
        x_max - 1.5,
        4.0,
        trace_label,
        ha="right",
        va="bottom",
        fontsize=LEG_FONT,
        color=TEXT_COLOR,
    )

    if show_legend:
        legend_handles = [
            Patch(facecolor=AREA_STYLES["intra"], edgecolor="black", linewidth=0.4),
            Patch(facecolor=AREA_STYLES["content"], edgecolor="black", linewidth=0.4),
            Patch(facecolor=AREA_STYLES["system"], edgecolor="black", linewidth=0.4),
        ]
        ax.legend(
            handles=legend_handles,
            labels=["intra-session", "inter-session", "system prompt"],
            loc="lower center",
            bbox_to_anchor=(0.44, 1.02),
            ncol=3,
            fontsize=LEG_FONT,
            frameon=False,
            handlelength=1.8,
            columnspacing=0.9,
            handletextpad=0.60,
            labelspacing=0.4,
            borderpad=0.2,
        )


# -- Section 5: Main ---------------------------------------------------------
def main() -> None:
    fig_name, outdir = T.auto_figure_name(__file__)
    data_dir = T.data_dir()
    traces = [
        ("Trace 1", data_dir / f"{fig_name}.csv"),
        ("Trace 2", data_dir / f"{fig_name}-trace2.csv"),
    ]
    trace_data = [(label, load_reuse_breakdown(path)) for label, path in traces]

    fig, axes = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=get_figsize(LATEX_COL, wf=WF, hf=TWO_TRACE_HF),
    )
    for idx, (ax, (label, data)) in enumerate(zip(axes, trace_data)):
        draw_reuse_breakdown(
            ax,
            data,
            trace_label=label,
            show_xlabel=idx == len(trace_data) - 1,
            show_legend=idx == 0,
        )

    fig.text(
        0.030,
        0.50,
        "reused prefill (%)",
        rotation="vertical",
        va="center",
        fontsize=FONTSIZE,
    )
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.13, top=0.89, hspace=0.18)
    save_outputs(fig, fig_name, outdir)


if __name__ == "__main__":
    main()
