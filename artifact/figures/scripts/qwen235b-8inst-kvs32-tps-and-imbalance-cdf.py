#!/usr/bin/env python3
"""TPS and load imbalance for the 8-instance Qwen3-235B-A22B-FP8 run (Fig. 18).

8 instances, PD colocation.
(a) TPS within SLO over the request-rate ladder.
(b) CDF of the per-window (30 s) load imbalance, where an instance's load is
    vLLM's num_requests_running (prefilling plus decoding), the request-count
    load the analysis-methods section defines.  The tail marks (max ticks,
    P95 dots, the corner note) exist for this figure: llm-d (session) is the
    most balanced policy up to P90 here, yet its worst window is 2.32x
    against ours at 2.03x.
Layout and style live in imbalance_cdf.py.
"""

from pathlib import Path

import tools as T

import imbalance_cdf as IC


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    IC.render(
        tps_csv=data_dir / "qwen235b-8inst-kvs32-tps-by-req-rate-v3.csv",
        load_dir=data_dir / "sim-tokload-data" / "qwen235b_r2_kvs32_v3",
        setup="pd",
        tps_ylabel="Good TPS",
        # The ladder was bought to r2.75, but by r2.5 every baseline has
        # already collapsed and the last rung only stretches the axis, so
        # the panel stops at r2.5.
        tps_rate_max=2.5,
        # Clipped to the data; the axis has no zero.  The floor sits below
        # load-balance-only's 138 tok/s at r2.5, the lowest point drawn.
        tps_ylim=(75, 425),
        tps_yticks=[100, 250, 400],
        tps_xticks=[0.75, 1.5, 2, 2.5],
        load_key="num_running",
        # 2.8 holds Preble's worst window (2.74) so all seven max ticks
        # sit on the top edge; 3.0 only stretched the axis.
        imbalance_xlim=(1.0, 2.8),
        imbalance_xticks=[1, 1.5, 2, 2.5],
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
