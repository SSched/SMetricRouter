#!/usr/bin/env python3
"""SLO sensitivity of the 8-instance Qwen3-235B-A22B-FP8 result (companion of Fig. 20).

8 instances (2 x TP4 per node), PD colocation, fully provisioned global
tier: the rate ladder of Fig. 18(a), re-read at every SLO point.  Peak TPS
within SLO against (a) the TTFT per-token budget, (b) the TTFT fixed budget and (c) the TPOT
SLO, each moved alone with the other two held at their reported values
(62.5 ms per 1K prompt tokens, 1 s, 33 ms).

The TPOT axis starts at 20 ms: below it no request meets the budget even
with an instance to itself (the TP4 collective chain sets a 16 ms floor per
token), so the point would measure the hardware and no routing policy could
move it.  On that panel the system's curve is the best of its measured
settings -- P = 20, 22, 25, 28, 30, 33, 36, 40, 45, 50, 60 and 67 ms, every
measured cell, no deployment screen -- and the CSV's `setting` column
names the winner per point.  Layout and style live in slo_sensitivity.py.
"""

from pathlib import Path

import tools as T

import slo_sensitivity as SS


def main() -> None:
    script_path = Path(__file__).resolve()
    SS.render(
        csv_path=T.data_dir() / f"{script_path.stem}.csv",
        setup="pd",
        ylabel="Peak TPS",
        ylim=(220, 470),
        yticks=[250, 350, 450],
        # The floor leaves the legend its corner.  With seven policies that
        # corner is four rows tall, and at a floor of 0 the legend's top row
        # ran into Preble and Load Balance around 30 ms; -180 drops the
        # curves' band clear of it.  No tick is drawn below 100, so the
        # floor is whitespace and never reads as a negative rate.
        ylim_tpot=(0, 570),
        yticks_tpot=[100, 300, 500],
        # This panel's curves span nearly its whole height, so no corner can
        # host seven entries without pushing the axis below zero: the legend
        # goes above the figure, as in the latency CDF.
        tpot_legend=("figure", (0.5, 1.0)),
        tpot_legend_ncol=4,
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
