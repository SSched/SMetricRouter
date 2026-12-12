#!/usr/bin/env python3
"""Prefill TPS and token-level KV-cache hit breakdown at every capacity point.

Qwen3-30B-A3B on 32 prefill-only instances, sweeping the global KV-cache tier
over 0 / 128 / 256 / 512 GB per node.  All 4 x 7 points are measured; neither
CSV carries placeholder rows.

Reading convention: each provisioning is read at ONE request rate, the rate at
which our policy peaks under that provisioning -- 10x for 0 GB and 128 GB, 14x
for 256 GB, 16x for 512 GB.  Every policy in a group is therefore read at the
same rate, so the seven values inside a group are directly comparable, but the
rate differs between groups and the left-to-right rise mixes a larger store
with a higher offered load.  (Reading all four groups at one fixed rate, as an
earlier version of these CSVs did, drives the small-store groups far past their
own peak and reports a collapse that belongs to the rate choice, not the store
size.)


Layout and style are shared with the other capacity-sweep figures; see
capacity_sweep_v3.py.  This script only names the data and the (a) y axis.
The main axis starts at 110 rather than 0: the lowest point it must show
is LMetric at 128 GB (118), and it ends at 300, just above the highest
point (289), so the seven lines use the panel instead of a band in its
middle.  The stub ends at 60 for the same reason: it holds two points,
20 and 49.
"""

from pathlib import Path

import tools as T

import capacity_sweep_v3 as CS


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    CS.render(
        tps_csv=data_dir / "qwen30b-32inst-prefill-tps-by-cpu-cache-v3.csv",
        hit_csv=data_dir / "qwen30b-32inst-prefill-reuse-by-cpu-cache-v3.csv",
        setup="po",
        tps_ylabel="TPS (k)",
        tps_ylim=(110, 300),
        tps_yticks=[150, 200, 250, 300],
        tps_stub_ylim=(0, 60),
        legend_inside=True,
        tps_scale=1.0 / 1000.0,
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
