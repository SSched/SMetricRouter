#!/usr/bin/env python3
"""Goodput and token-level KV-cache hit breakdown at every capacity point.

Four global-tier provisionings (0, 128, 256 and 512 GB per node) times the
seven P/D routing policies; all 28 points are measured, so nothing here is a
placeholder and every marker and bar is real data.

Each provisioning is read at one fixed offered request rate: the normalized
rate at which our own policy peaks under that provisioning, i.e. 0 GB at
r7, 128 GB at r8, 256 GB at r9 and 512 GB at r10.  (An earlier version read
every provisioning at the single rate r9, which only suited 256 GB.)  The
comparison inside a column is therefore rate-matched across the seven
policies, but the rate differs between columns.


Layout and style are shared with the other capacity-sweep figures; see
capacity_sweep_v3.py.  This script only names the data and the (a) y axis.  The stub below the
break holds only Load Balance at 0 and 128 GB (81.1 and 244.8 TPS).
"""

from pathlib import Path

import tools as T

import capacity_sweep_v3 as CS


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    CS.render(
        tps_csv=data_dir / "qwen30b-32inst-tps-by-cpu-cache-v3.csv",
        hit_csv=data_dir / "qwen30b-32inst-reuse-by-cpu-cache-v3.csv",
        setup="pd",
        tps_ylabel="TPS",
        tps_ylim=(600, 2450),
        tps_yticks=[800, 1200, 1600, 2000, 2400],
        tps_stub_ylim=(0, 320),
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
