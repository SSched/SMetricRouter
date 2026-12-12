from __future__ import annotations

import os
import json
import tempfile
from typing import Iterable, Tuple, List, Sequence
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ssched-matplotlib"),
)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patheffects as pe
from numpy.typing import ArrayLike
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Optional but recommended
try:
    import scienceplots  # noqa: F401

    _HAS_SCIENCEPLOTS = True
except ImportError:
    _HAS_SCIENCEPLOTS = False

# ============================================================
# Global constants (explicit & review-friendly)
# ============================================================

INCH_PER_PT = 1 / 72.27

# These should be copied from LaTeX via \showthe\columnwidth
COLUMN_SINGLE = 237.13594
COLUMN_DOUBLE = 506.295

DEFAULT_DPI = 600
DEFAULT_FORMATS = ("pdf",)

SYSTEM_LABEL = "SSched"
SYSTEM_BASIC_LABEL = "SSched (basic)"
COMPANY_LABEL = "CompanyY"
STATIC_POLICY_LABELS = {
    "leastwork": "Load Balance",
    "linear0": "Load Balance",
    "load_balance": "Load Balance",
    "lmetric": "LMetric",
    "sticky_load": "Session Sticky",
    "sticky": "Session Sticky",
    "dynamo": "Dynamo",
}

# ============================================================
# Color palette (colorblind-safe, paper-friendly)
# ============================================================

COLOR_LIST = [
    "#268BD2",  # blue
    "#2AA198",  # cyan
    "#859900",  # green
    "#B58900",  # yellow
    "#CB4B16",  # orange
    "#DC322F",  # red
    "#D33682",  # magenta
    "#6C71C4",  # violet
]

BAR_COLOR_LIST = [
    "#F7FBFF",
    "#DEEBF7",
    "#C6DBEF",
    "#9ECAE1",
    "#6BAED6",
    "#4292C6",
    "#2171B5",
    "#084594",
]

REFERENCE_BAR_FILL = "#7ED3CC"
REFERENCE_BAR_EDGE = "#000000"
REFERENCE_BAR_LINEWIDTH = 0.55
REFERENCE_GRID_COLOR = "#B8B8B8"
REFERENCE_TARGET_COLOR = "#FF0000"
REFERENCE_TARGET_DASH = (0, (5, 3))
# The paper's bars all cast the same drop shadow, right and down, in
# points: enough to read as a block sitting on the grid at 1:1 on the
# page, small enough that it never reads as a second bar.  The axes clip
# it at the baseline, so what shows is the right-hand edge.
REFERENCE_BAR_SHADOW_OFFSET = (1.3, -1.3)
REFERENCE_BAR_SHADOW_ALPHA = 0.22
REFERENCE_BAR_SHADOW_COLOR = "#000000"
# Bars sit at zorder 3 and a stack's outline at 4, so the shadow of a
# stack goes just below the fills.
REFERENCE_BAR_SHADOW_ZORDER = 2.5


def mpl_rgba(color: str):
    return mpl.colors.to_rgba(color)


def figures_root() -> Path:
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Directory holding figure input CSVs and NPZ matrices."""
    env = os.environ.get("SSCHED_FIG_DATA_DIR")
    return Path(env) if env else figures_root() / "data"


def out_dir() -> Path:
    """Directory receiving rendered PDF/PNG outputs."""
    env = os.environ.get("SSCHED_FIG_OUT_DIR")
    path = Path(env) if env else figures_root() / "out"
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_formats() -> list[str]:
    """Output formats requested via SSCHED_FIG_FORMATS (default: pdf, png)."""
    raw = os.environ.get("SSCHED_FIG_FORMATS", "pdf,png")
    return [f.strip() for f in raw.split(",") if f.strip()]


def system_label(variant: str | None = None, **_kwargs) -> str:
    if variant == "basic":
        return SYSTEM_BASIC_LABEL
    if variant is not None:
        raise ValueError(f"unknown system label variant {variant!r}")
    return SYSTEM_LABEL


def company_label(*, short: bool = False, **_kwargs) -> str:
    return COMPANY_LABEL


def policy_label(policy: str, **_kwargs) -> str:
    if policy == "unified":
        return system_label()
    if policy == "ali":
        return company_label()
    return STATIC_POLICY_LABELS.get(policy, policy)

# ============================================================
# Style control (ONE entry point)
# ============================================================


def use_paper_style(font_size: int = 8) -> None:
    """
    Apply a unified SOSP/OSDI-style matplotlib configuration.
    Call ONCE at the beginning of every figure script.
    """
    if _HAS_SCIENCEPLOTS:
        plt.style.use(["science", "no-latex"])

    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.linewidth": 0.3,
            "xtick.major.width": 0.3,
            "ytick.major.width": 0.3,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "legend.frameon": False,
            "legend.fontsize": font_size,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


# ============================================================
# Figure layout helpers
# ============================================================


def figsize(
    columnwidth_pt: float,
    wf: float = 0.9,
    hf: float = 0.618,
) -> Tuple[float, float]:
    """
    Compute figure size in inches from LaTeX column width.
    """
    width = columnwidth_pt * wf * INCH_PER_PT
    height = columnwidth_pt * hf * INCH_PER_PT
    return width, height


def set_axis_style(ax: Axes) -> None:
    """
    Enforce thin spines and ticks (reviewer-friendly).
    """
    for spine in ax.spines.values():
        spine.set_linewidth(0.3)
    ax.tick_params(which="major", width=0.3, length=2)
    ax.tick_params(which="minor", width=0)


def apply_reference_bar_style(
    bars,
    *,
    fill: str | None = None,
    edge: str = REFERENCE_BAR_EDGE,
    linewidth: float = REFERENCE_BAR_LINEWIDTH,
    alpha: float = 1.0,
    shadow: bool = True,
    shadow_offset: tuple[float, float] = REFERENCE_BAR_SHADOW_OFFSET,
    shadow_alpha: float = REFERENCE_BAR_SHADOW_ALPHA,
) -> None:
    for bar in bars:
        if fill is not None:
            bar.set_facecolor(fill)
        bar.set_edgecolor(edge)
        bar.set_linewidth(linewidth)
        bar.set_alpha(alpha)
        bar.set_zorder(3)
        if shadow:
            bar.set_path_effects(
                bar_shadow_effects(offset=shadow_offset, alpha=shadow_alpha)
            )


def bar_shadow_effects(
    *,
    offset: tuple[float, float] = REFERENCE_BAR_SHADOW_OFFSET,
    alpha: float = REFERENCE_BAR_SHADOW_ALPHA,
) -> list:
    """Path effects that give one solid bar the paper's drop shadow.

    Use on bars that are a single opaque patch.  A stacked bar needs
    ``add_bar_shadow`` instead: one shadow per segment would land the
    upper segment's shadow on top of the lower one and draw a dark seam
    across the stack.
    """
    return [pe.SimplePatchShadow(offset=offset, alpha=alpha, rho=1.0), pe.Normal()]


def add_bar_shadow(
    ax: Axes,
    x: float,
    height: float,
    width: float,
    *,
    bottom: float = 0.0,
    offset: tuple[float, float] = REFERENCE_BAR_SHADOW_OFFSET,
    alpha: float = REFERENCE_BAR_SHADOW_ALPHA,
    zorder: float = REFERENCE_BAR_SHADOW_ZORDER,
) -> None:
    """The same drop shadow for a whole stacked bar, drawn behind it.

    ``x`` is the bar's centre and ``height`` the full stack, so the
    shadow follows the stack's outline rather than its segments.  It is
    a patch in an offset transform, not a path effect, so it stays under
    every segment however the stack is layered.
    """
    transform = mpl.transforms.offset_copy(
        ax.transData, fig=ax.figure, x=offset[0], y=offset[1], units="points"
    )
    ax.add_patch(
        mpl.patches.Rectangle(
            (x - width / 2.0, bottom),
            width,
            height,
            facecolor=REFERENCE_BAR_SHADOW_COLOR,
            edgecolor="none",
            alpha=alpha,
            zorder=zorder,
            transform=transform,
        )
    )


def apply_reference_grid(ax: Axes, *, axis: str = "both") -> None:
    ax.grid(
        True,
        axis=axis,
        color=REFERENCE_GRID_COLOR,
        linestyle=(0, (3, 6)),
        linewidth=0.35,
        zorder=0,
    )


def draw_reference_target_line(
    ax: Axes,
    y: float,
    *,
    label: str | None = None,
    linewidth: float = 1.4,
    color: str = REFERENCE_TARGET_COLOR,
):
    return ax.axhline(
        y,
        color=color,
        linestyle=REFERENCE_TARGET_DASH,
        linewidth=linewidth,
        label=label,
        zorder=4,
    )


# ============================================================
# Save figure (single exit)
# ============================================================


def auto_figure_name(
    script_file: str,
) -> tuple[str, Path]:
    """
    Derive figure name and output directory from script path.
    Output goes to SSCHED_FIG_OUT_DIR (default: artifact/figures/out).
    """
    path = Path(script_file).resolve()
    return path.stem, out_dir()


def save_figure(
    fig: Figure,
    name: str,
    outdir: str | Path = "../output",
    formats: Iterable[str] = DEFAULT_FORMATS,
    dpi: int = DEFAULT_DPI,
) -> None:
    """
    Save figure in one or multiple formats.
    """
    os.makedirs(outdir, exist_ok=True)
    for fmt in formats:
        fig.savefig(
            os.path.join(outdir, f"{name}.{fmt}"),
            dpi=dpi,
        )


# ============================================================
# Data loading utilities (minimal & explicit)
# ============================================================


def load_json_or_jsonl(path: str) -> List[dict]:
    if path.endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)
    elif path.endswith(".jsonl"):
        data = []
        with open(path, "r") as f:
            for line in f:
                data.append(json.loads(line))
        return data
    else:
        raise ValueError(f"Unsupported file type: {path}")


def load_feather(path: str) -> List[dict]:
    df = pd.read_feather(path)
    return df.to_dict(orient="records")


def load_data(path: str) -> List[dict]:
    if path.endswith(".feather"):
        return load_feather(path)
    if path.endswith(".json") or path.endswith(".jsonl"):
        return load_json_or_jsonl(path)
    raise ValueError(f"Unsupported data format: {path}")


# ============================================================
# Math / statistics helpers
# ============================================================


def normalize(data: Iterable[float], scale: float) -> List[float]:
    return [x / scale for x in data]


def average(data: Iterable[float]) -> float:
    data = list(data)
    return sum(data) / len(data)


def cdf_transform(data: Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform raw samples to (x, y) for CDF plotting.
    """
    x = np.sort(np.asarray(data))
    y = np.arange(len(x)) / (len(x) - 1)
    return x, y


# ============================================================
# Plot primitives (recommended to use)
# ============================================================


def plot_cdf(
    ax: Axes,
    data: Iterable[float],
    label: str | None = None,
    **kwargs,
) -> None:
    """
    Standard CDF plot.
    """
    x, y = cdf_transform(data)
    ax.plot(x, y, label=label, **kwargs)
    set_axis_style(ax)


def plot_line(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    label: str | None = None,
    **kwargs,
) -> None:
    ax.plot(x, y, label=label, **kwargs)
    set_axis_style(ax)


def plot_bar(
    ax: Axes,
    x: ArrayLike | Sequence[str],
    y: ArrayLike,
    **kwargs,
) -> None:
    bars = ax.bar(x, y, **kwargs)
    apply_reference_bar_style(bars)
    set_axis_style(ax)
