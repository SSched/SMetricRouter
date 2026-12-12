#!/usr/bin/env python3
"""Side-by-side trigger-share bar charts for two production traces.

Each parent-to-child request transition is labelled by the role that opens its
appended messages (tool / user / assistant / system / compaction).

Reads workload-req-trigger-breakdown.csv (Trace 1) and
workload-req-trigger-breakdown-trace2.csv (Trace 2), and writes
workload-req-trigger-breakdown-side-by-side.{pdf,png} into this dir.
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
from matplotlib.ticker import FuncFormatter
import tools as T


# -- Section 2: Style Config -------------------------------------------------
FONTSIZE = 7.2
BAR_WIDTH = 0.62
XTICK_SZ = FONTSIZE - 0.5
YTICK_SZ = FONTSIZE - 0.5
LABEL_FONT = FONTSIZE
LATEX_COL = T.COLUMN_SINGLE
WF = 1.0
HF = 0.35
WSPACE = 0.10
Y_MAX = 105.0
Y_TICKS = [0, 30, 60, 90]
LABEL_PAD = 1.5
SMALL_LABEL_Y = 1.0
SMALL_LABEL_FONT = FONTSIZE - 0.3
TITLE_UNDERLINE_PAD_PT = 0.7
TITLE_UNDERLINE_LW = 0.35
DISPLAY_LABELS = {"tool": "agent"}
MERGED_LABELS = {"assistant": "others", "system": "others"}
DISPLAY_ORDER = ["tool", "user", "compaction", "others"]

HILITE = T.COLOR_LIST[0]
PLAIN = T.COLOR_LIST[4]
TEXT_COLOR = "#262626"
GRID_COLOR = "#B8B8B8"

T.use_paper_style(FONTSIZE)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": XTICK_SZ,
        "ytick.labelsize": YTICK_SZ,
        "savefig.dpi": 1000,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# -- Section 3: Helpers ------------------------------------------------------
def get_figsize(columnwidth_pt: float, wf: float = WF, hf: float = HF) -> tuple[float, float]:
    return T.figsize(columnwidth_pt, wf=wf, hf=hf)


def adjust_ax_style(ax: mpl.axes.Axes, *, show_ylabels: bool) -> None:
    ax.spines["top"].set_linewidth(0.0)
    ax.spines["right"].set_linewidth(0.0)
    ax.spines["left"].set_linewidth(0.3 if show_ylabels else 0.0)
    ax.spines["bottom"].set_linewidth(0.3)
    ax.tick_params(axis="x", which="major", width=0.3, length=0, pad=2.4, top=False)
    ax.tick_params(
        axis="y",
        which="major",
        width=0.3 if show_ylabels else 0.0,
        length=2 if show_ylabels else 0,
        pad=2.2,
        left=show_ylabels,
        labelleft=show_ylabels,
        right=False,
        labelright=False,
    )
    ax.tick_params(which="minor", width=0, length=0)
    ax.minorticks_off()
    T.apply_reference_grid(ax, axis="both")


def format_percent_axis(value: float, _pos: int) -> str:
    return f"{value:g}"


def format_percent_label(value: float) -> str:
    if value >= 1.0:
        return f"{value:.1f}%"
    return f"{value:.4f}%"


def save_outputs(fig: mpl.figure.Figure, stem: str, outdir: Path) -> None:
    for ext in T.output_formats():
        fig.savefig(outdir / f"{stem}.{ext}", dpi=1000, format=ext, bbox_inches="tight")


def load_trigger_shares(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required = {"trigger", "share"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} missing required columns: {sorted(missing)}")
    frame = frame.assign(trigger=frame["trigger"].replace(MERGED_LABELS))
    frame = frame.groupby("trigger", as_index=False, sort=False)["share"].sum()
    order = {label: idx for idx, label in enumerate(DISPLAY_ORDER)}
    frame = frame.sort_values(
        by="trigger",
        key=lambda col: col.map(lambda label: order.get(label, len(order))),
    )
    return frame.assign(percent=frame["share"] * 100.0)


def draw_title_underlines(fig: mpl.figure.Figure, title_texts: list[mpl.text.Text]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad_px = TITLE_UNDERLINE_PAD_PT * fig.dpi / 72.0
    for title in title_texts:
        ax = title.axes
        bbox = title.get_window_extent(renderer=renderer)
        y_px = bbox.y0 - pad_px
        (x0, y0), (x1, _y1) = ax.transData.inverted().transform(
            [(bbox.x0, y_px), (bbox.x1, y_px)]
        )
        ax.plot(
            [x0, x1],
            [y0, y0],
            color=TEXT_COLOR,
            linewidth=TITLE_UNDERLINE_LW,
            solid_capstyle="butt",
            clip_on=False,
            zorder=6,
        )


# -- Section 4: Draw Functions ----------------------------------------------
def draw_trigger_breakdown(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    *,
    trace_label: str,
    show_ylabel: bool,
) -> mpl.text.Text:
    labels = frame["trigger"].tolist()
    values = frame["percent"].to_numpy()
    xpos = np.arange(len(frame))
    colors = [HILITE if label == "tool" else PLAIN for label in labels]
    bars = ax.bar(xpos, values, width=BAR_WIDTH, color=colors, zorder=3)
    T.apply_reference_bar_style(bars)

    for x, value in zip(xpos, values):
        if value >= 80.0:
            label_y = value + LABEL_PAD
            text_va = "bottom"
            text_color = TEXT_COLOR
            text_rotation = 0
            text_x = x + 0.06
            text_ha = "center"
        else:
            label_y = value + LABEL_PAD if value >= 1.0 else SMALL_LABEL_Y
            text_va = "bottom"
            text_color = TEXT_COLOR
            text_rotation = 45
            text_x = x
            text_ha = "left"
        ax.text(
            text_x,
            label_y,
            format_percent_label(value),
            ha=text_ha,
            va=text_va,
            rotation=text_rotation,
            rotation_mode="anchor",
            fontsize=SMALL_LABEL_FONT if value < 1.0 else LABEL_FONT,
            color=text_color,
        )

    title_text = ax.text(
        xpos[-1] + 0.40,
        values.max() + LABEL_PAD,
        trace_label,
        ha="right",
        va="bottom",
        fontsize=FONTSIZE,
        color=TEXT_COLOR,
    )
    ax.set_xticks(xpos)
    ax.set_xticklabels(
        [DISPLAY_LABELS.get(label, label) for label in labels],
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylim(0.0, Y_MAX)
    ax.yaxis.set_major_formatter(FuncFormatter(format_percent_axis))
    ax.set_yticks(Y_TICKS)
    adjust_ax_style(ax, show_ylabels=show_ylabel)
    return title_text


# -- Section 5: Main ---------------------------------------------------------
def main() -> None:
    fig_name, outdir = T.auto_figure_name(__file__)
    data_dir = T.data_dir()
    trace1_csv = data_dir / "workload-req-trigger-breakdown.csv"
    trace2_csv = data_dir / "workload-req-trigger-breakdown-trace2.csv"
    traces = [
        ("Trace 1", trace1_csv),
        ("Trace 2", trace2_csv),
    ]
    trace_data = [(label, load_trigger_shares(path)) for label, path in traces]

    fig, axes = plt.subplots(
        1,
        2,
        sharey=True,
        figsize=get_figsize(LATEX_COL, wf=WF, hf=HF),
    )
    title_texts = []
    for idx, (ax, (label, frame)) in enumerate(zip(axes, trace_data)):
        title_texts.append(
            draw_trigger_breakdown(
                ax,
                frame,
                trace_label=label,
                show_ylabel=idx == 0,
            )
        )

    fig.text(
        0.005,
        0.665,
        "Ratio",
        rotation="vertical",
        va="center",
        fontsize=FONTSIZE,
        color=TEXT_COLOR,
    )
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.38, top=0.93, wspace=WSPACE)
    draw_title_underlines(fig, title_texts)
    save_outputs(fig, fig_name, outdir)
    plt.close(fig)


if __name__ == "__main__":
    main()
