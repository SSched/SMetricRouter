#!/usr/bin/env python3
"""SLO sensitivity of the 32-instance Qwen3-30B-A3B result (companion of Fig. 17).

32 instances (4x8 H20), PD colocation, fully provisioned global tier: the
rate ladder of Fig. 15(a), re-read at every SLO point.  Peak TPS within SLO
against (a) the TTFT per-token budget, (b) the TTFT fixed budget and (c) the TPOT SLO, each
moved alone with the other two held at their reported values (62.5 ms per
1K prompt tokens, 1 s, 20 ms).

On the TPOT panel the system's curve is the best of its measured settings
-- P = 12, 15, 20, 22, 25, 28, 30, 33, 36, 40, 45, 50, 60 and 67 ms, every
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
        ylim=(1250, 2200),  # headroom keeps the panel label off the top curve
        yticks=[1400, 1800, 2200],
        # The floor leaves the legend its corner.  In three columns the
        # legend is nearly the panel's width, so it reaches back to the
        # rising left end of the curves; the floor stays down to keep its
        # top edge clear of them (llm-d (SLO), 1063 at 10 ms), and the two
        # left columns hold two rows, aligned on the legend's bottom edge,
        # so the row that comes closest to the curves -- the top one, under
        # the falling left end -- is there only in the right column.
        ylim_tpot=(200, 2300),
        yticks_tpot=[1000, 1500, 2000],
        tpot_legend_col_rows=(2, 2, 3),
        row_gap_trim=0.08,  # inches: the top row's x label sits close above (c)
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
