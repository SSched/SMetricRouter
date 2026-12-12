#!/usr/bin/env python3
"""Fig. 12, own-peak: load imbalance and cache hit of the lineup policies and the two ladder rungs.

Two panels over the same four arms: (a) the distribution of the per-window
load imbalance, (b) the prefix-cache hit each arm reaches, split into the
local and the global tier, in the bar form Fig. 11(b) and Fig. 15(b) use.
Panel (b) exists so the imbalance in (a) can be read against what it buys:
the two session-centric arms sit on nearly the same total reuse, and the
SLO-aware migration pays for its lower imbalance by moving hits from the
local tier to the global one, not by giving up reuse.

Load Balance is currently held out of the figure; its entry in CURVES is
commented out.

Same figure as qwen30b-32inst-affinity-imbalance.py, under the own-peak
rate convention: the three lineup policies are read at r8, the two ladder
rungs at r9, all on the 32-instance Qwen3-30B-A3B PD-colocated deployment
with a fully provisioned global tier.

The curves and their sources:

  Load Balance          r8, sim-tokload-data/qwen30b_r8_kvs32_v3 (linear)
  CompanyY              r8, the same directory (ali)
  llm-d                 r8, the same directory (llmd): the session-affinity
                        profile fed the trace's session IDs
  Basic session-centric r9, the "Session-Sticky" rung of
                        ablation-qwen30b-32inst-mechanisms-imbalance.csv:
                        every follow-up returns to its home, no condition
  + SLO-aware           r9, the "+conditional affinity" rung of the same
    session migration   CSV (smetric-budget-gate-lmetric-spill-d5200)

The r8 matrices are exported from live run directories by
artifact/figures/export_runs.py (subcommand ``imbalance``).

Load is vLLM's num_requests_running, averaged into 30 s windows over the
steady 300-1500 s dispatch window; the plotted quantity is the ratio between
the busiest instance's load and the mean over the 32 instances in each
window, the definition section 4.1 gives.

Panel (b) reads qwen30b-32inst-affinity-hit-split.csv, exported at the same
rates the curves are read at.  The split is gpu = cached - external,
store = external, over the scored population -- the convention the mechanism
ladder (Fig. 25) already reports the two rungs under, so all four bars are
measured one way.

Style comes from capacity_sweep_v3 and policy_style_v3, as in Fig. 15-23:
one column wide, inserted at 1:1, so 8 pt here is 8 pt on the page.  llm-d
keeps its lineup identity (light blue, dotted, hollow circle).  The
Session-Sticky rung is not a lineup policy; it takes magenta, a hue no
lineup policy uses, so the two session-centric arms do not read as one
policy in two line styles.
"""

# -- Section 1: Imports ------------------------------------------------------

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
from matplotlib.patches import Rectangle

import capacity_sweep_v3 as CS
import policy_style_v3 as PSV
import tools as T

try:
    import scienceplots  # noqa: F401

    HAS_SCIENCEPLOTS = True
except ImportError:
    HAS_SCIENCEPLOTS = False


# -- Section 2: Style Config -------------------------------------------------

WF = 0.99   # tight bbox adds the tick overhang, so this lands just inside a column
HF = 0.335  # tight PDF height is 30% shorter, including fixed-size text
PANEL_RATIO = [1.2, 1.0]  # give the CDF a little more width than the four-bar panel
PANEL_GAP = 0.30           # compact gap with room for the right y-axis label

NPZ_R9 = "sim-tokload-data/qwen30b_r9_kvs32_v3"
NPZ_R8 = "sim-tokload-data/qwen30b_r8_kvs32_v3"
NPZ_KEY = "num_running"
NPZ_GROUP = 3  # 10 s bins in the npz -> the 30 s windows the ratio is taken on
LADDER_CSV = "ablation-qwen30b-32inst-mechanisms-imbalance.csv"
HIT_CSV = "qwen30b-32inst-affinity-hit-split.csv"
AFFINITY_ROW = "Session-Sticky"
MIGRATION_ROW = "+conditional affinity"

LINE_SCALE = 0.75  # thinner than the shared weight: five CDFs on one flat axes
LEGEND_SZ = CS.LEG_FONT  # the shared 8 pt, as everywhere else
MARKER_PHASE = 2   # first marker at the third sample (see draw)

# CompanyY's r8 run reaches 4.9x; keep a small margin past the final tick.
XLIM = (1.0, 5.05)
XTICKS = [1.0, 2.0, 3.0, 4.0, 5.0]

# Panel (b).  The bars carry no tick labels of their own: each stack wears
# its curve's colour and, above it, its curve's marker, so it is read off
# the shared legend above.  The local/global swatches also sit above
# the panels, leaving the full bar panel for the four stacks.
BAR_WIDTH = 0.56
BAR_XLIM = (-0.65, 3.65)
BAR_YLIM = (0, 88)
BAR_YTICKS = [0, 40, 80]
BAR_LABEL_DY = 2.2          # hit-ratio points between a stack top and its total

# The two ladder rungs are not lineup policies and have no entry in
# policy_style_v3.  The unconditional arm takes magenta with a filled
# marker no policy uses; the rung above it takes the system's black star,
# since it is the placement {sys} ships.  Both are heavier than the
# policies and drawn on top, as is llm-d, its foil.
AFFINITY_STYLE = dict(color="#D33682", linestyle="-", marker="P",
                      markerfacecolor="#D33682", markeredgecolor="#D33682",
                      emphasis=1.35, top=True)
MIGRATION_STYLE = dict(color="#111111", linestyle="-", marker="*",
                       markerfacecolor="#CB4B16", markeredgecolor="#111111",
                       emphasis=1.55, top=True)

# `source` is the npz directory the curve's load matrix is read from, or
# "ladder" for a row of the mechanism ladder's imbalance CSV.  Drawn back
# to front; the same order keys the bars and the shared legend.
CURVES = [
    # Load Balance is held out for now, at the author's request.
#   dict(key="linear", label="Load Balance", source=NPZ_R8),
    dict(key="ali", label=None, source=NPZ_R8),   # label filled in at run time
    dict(key="llmd", label="llm-d", source=NPZ_R8, emphasis=1.35, top=True),
    dict(key=AFFINITY_ROW, label="Basic session-centric", source="ladder",
         style=AFFINITY_STYLE),
    dict(key=MIGRATION_ROW, label="+ SLO-aware\nsession migration",
         source="ladder", style=MIGRATION_STYLE),
]



# -- Section 3: Helpers ------------------------------------------------------

def npz_imbalance(data_dir: Path, policy: str) -> np.ndarray:
    """Per-window max-to-mean load ratio, from the exported load matrices."""
    matrix = np.load(data_dir / f"raw_{policy}.npz")[NPZ_KEY].astype(np.float64)
    rows = (matrix.shape[0] // NPZ_GROUP) * NPZ_GROUP
    matrix = matrix[:rows].reshape(-1, NPZ_GROUP, matrix.shape[1]).mean(1)
    mean = matrix.mean(axis=1)
    live = mean > 0
    return matrix.max(axis=1)[live] / mean[live]


def curve_values(data_dir: Path, curve: dict) -> np.ndarray:
    """The per-window imbalance samples behind one curve."""
    if curve["source"] == "ladder":
        ladder = pd.read_csv(data_dir / LADDER_CSV)
        return ladder[ladder["label"] == curve["key"]]["imbalance"].to_numpy(float)
    return npz_imbalance(data_dir / curve["source"], curve["key"])


def curve_rate(curve: dict) -> str:
    return "r8" if curve["source"] == NPZ_R8 else "r9"


def curve_hit(data_dir: Path, curve: dict) -> tuple[float, float]:
    """The curve's prefix-cache hit as (local tier, global tier), in percent."""
    hits = pd.read_csv(data_dir / HIT_CSV).set_index("key")
    row = hits.loc[curve["key"]]
    return float(row["gpu_hit_pct"]), float(row["store_hit_pct"])


def marker_kwargs(curve: dict) -> dict:
    """The curve's marker alone, for the flag above its bar in panel (b)."""
    line = line_kwargs(curve)
    return dict(
        marker=line["marker"],
        markerfacecolor=line["markerfacecolor"],
        # In (a) a filled marker takes a white edge so it reads through the
        # line under it; standing free above a bar it needs its own colour.
        markeredgecolor=line["color"],
        markersize=line["markersize"],
        markeredgewidth=0.7,
        linestyle="none",
    )


def cdf_transform(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted samples and a 0..1 empirical CDF."""
    x = np.sort(np.asarray(samples, dtype=np.float64))
    if len(x) <= 1:
        return x, np.ones_like(x)
    return x, np.arange(len(x), dtype=np.float64) / (len(x) - 1)


def line_kwargs(curve: dict) -> dict:
    """The curve's line identity at this figure's weights."""
    if "style" in curve:
        style = dict(curve["style"])
        emphasis = style.pop("emphasis", 1.0)
        top = style.pop("top", False)
    else:
        base = PSV.style(curve["key"])
        top = curve.get("top", curve["key"] == PSV.SYSTEM)
        filled = base["markerfacecolor"] != "none"
        style = dict(
            color=base["color"],
            linestyle=base["linestyle"],
            marker=base["marker"],
            markerfacecolor=base["markerfacecolor"],
            # a filled marker gets a white edge, so it reads as a marker
            # and not as a blot on the line
            markeredgecolor="white" if filled
            else base.get("markeredgecolor", base["color"]),
        )
        emphasis = curve.get("emphasis", PSV.emphasis(curve["key"]))
    style.update(
        markersize=CS.MARKER_SZ * emphasis,
        markeredgewidth=0.6,
        linewidth=CS.LINEWIDTH * LINE_SCALE * emphasis,
        zorder=5 if top else 3,
    )
    return style


# -- Section 4: Draw Functions -----------------------------------------------

def draw_cdf(ax: mpl.axes.Axes, data_dir: Path) -> None:
    """One curve per arm: the distribution of the per-window load imbalance."""
    for curve in CURVES:
        values = curve_values(data_dir, curve)
        if len(values) == 0:
            continue
        x, y = cdf_transform(values)
        # Keep the established marker phase, starting from the third sample.
        step = max(1, len(x) // 8)
        ax.plot(x, y, label=curve["label"], markevery=(MARKER_PHASE, step),
                **line_kwargs(curve))

    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels([f"{tick:g}" for tick in XTICKS])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("(a) Load imbalance\n(max/mean)", fontsize=CS.XLABEL_SZ, labelpad=2.5)
    ax.set_ylabel("CDF", fontsize=CS.YLABEL_SZ, labelpad=3.0)
    CS.adjust_ax_style(ax)
    ax.grid(False)  # five curves on a flat axes: the grid only adds texture


def draw_hit(ax: mpl.axes.Axes, data_dir: Path) -> None:
    """One stack per arm: the local and global share of the prompt tokens
    it served from cache, in the bar form of Fig. 11(b) and Fig. 15(b).

    The stacks stand in the CURVES order of panel (a) and carry its
    colours and markers, so no arm is named twice.
    """
    for i, curve in enumerate(CURVES):
        local, global_hit = curve_hit(data_dir, curve)
        color = line_kwargs(curve)["color"]

        # One drop shadow for the whole stack, behind both segments, so
        # the stack lifts off the grid without a seam between them.
        T.add_bar_shadow(ax, i, local + global_hit, BAR_WIDTH)
        # Local tier: the curve's colour, tinted, with a thin dark edge.
        ax.bar(i, local, BAR_WIDTH, color=CS.tint(color),
               edgecolor=CS.BAR_EDGE, linewidth=CS.BAR_EDGE_LW, zorder=3)
        # Global tier: white, carrying only a hatch in the curve's colour
        # (the hatch takes the edge colour, so the segment draws no edge).
        ax.bar(i, global_hit, BAR_WIDTH, bottom=local, facecolor="white",
               edgecolor=color, linewidth=0.0, hatch=CS.HATCH, zorder=3)
        ax.add_patch(
            Rectangle((i - BAR_WIDTH / 2.0, 0.0), BAR_WIDTH,
                      local + global_hit, facecolor="none",
                      edgecolor=CS.BAR_EDGE, linewidth=CS.BAR_EDGE_LW,
                      zorder=4)
        )

        total = local + global_hit
        ax.plot([i], [total + CS.BAR_MARKER_DY], zorder=5,
                **marker_kwargs(curve))
        ax.text(i, total + CS.BAR_MARKER_DY + BAR_LABEL_DY, f"{total:.0f}",
                ha="center", va="bottom", fontsize=CS.FONTSIZE - 1.4,
                color="#222222", zorder=5)

    ax.set_xlim(*BAR_XLIM)
    ax.set_xticks([])
    ax.set_ylim(*BAR_YLIM)
    ax.set_yticks(BAR_YTICKS)
    ax.set_ylabel("Hit ratio (%)", fontsize=CS.YLABEL_SZ, labelpad=3.0)
    ax.set_xlabel("(b) KV$ reuse", fontsize=CS.XLABEL_SZ, labelpad=2.5)
    CS.adjust_ax_style(ax)
    ax.grid(False)


# -- Section 5: Main ---------------------------------------------------------

def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()

    for curve in CURVES:
        if curve["label"] is None:
            curve["label"] = T.company_label()

    ctx = ["science", "no-latex"] if HAS_SCIENCEPLOTS else []
    with plt.style.context(ctx):
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                "mathtext.fontset": "stix",
                "hatch.linewidth": CS.HATCH_LW,
            }
        )
        fig = plt.figure(constrained_layout=False)
        fig.set_size_inches(CS.get_figsize(CS.LATEX_COL, wf=WF, hf=HF))
        spec = gridspec.GridSpec(nrows=1, ncols=2, figure=fig,
                                 width_ratios=PANEL_RATIO, wspace=PANEL_GAP)
        ax = fig.add_subplot(spec[0, 0])
        ax_hit = fig.add_subplot(spec[0, 1])
        draw_cdf(ax, data_dir)
        draw_hit(ax_hit, data_dir)
        fig.align_xlabels([ax, ax_hit])
        # One shared legend, with two aligned rows across three columns.
        # It runs at the shared 8 pt, so tightened column spacing and
        # handles keep the two long rows inside the column width.
        handles, labels = ax.get_legend_handles_labels()
        hit_handles = CS.hit_handles()
        handles.extend(hit_handles)
        labels = [label.replace("\n", " ") for label in labels]
        labels.extend(handle.get_label() for handle in hit_handles)
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.53, 1.00),
            ncol=3,
            columnspacing=0.8,
            labelspacing=0.4,
            borderaxespad=0.0,
            **{**CS.LEGEND_KW, "fontsize": LEGEND_SZ, "handlelength": 1.2},
        )
        fig.subplots_adjust(left=0.12, right=0.99, bottom=0.23, top=0.68)

        for curve in CURVES:
            values = curve_values(data_dir, curve)
            local, global_hit = curve_hit(data_dir, curve)
            name = curve["label"].replace("\n", " ")
            print(f"  {name:24s} {curve_rate(curve)}  mean={values.mean():.2f}  "
                  f"max={values.max():.2f}  >3x={np.mean(values > 3) * 100:.1f}%  "
                  f"hit={local + global_hit:.1f}% "
                  f"(local {local:.1f}, global {global_hit:.1f})")

        CS.save_outputs(fig, T.out_dir() / script_path.stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
