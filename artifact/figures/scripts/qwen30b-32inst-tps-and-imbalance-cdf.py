#!/usr/bin/env python3
"""TPS and load imbalance for the 32-instance Qwen3-30B-A3B deployment (Fig. 14).

32 instances (4x8 H20), PD colocation.
(a) TPS within SLO over the request-rate ladder.
(b) CDF of the per-window (30 s) load imbalance, where an instance's load is
    vLLM's num_requests_running (prefilling plus decoding), the request-count
    load the analysis-methods section defines.
Layout and style live in imbalance_cdf.py.
"""

from pathlib import Path

import tools as T

import imbalance_cdf as IC


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    IC.render(
        tps_csv=data_dir / "qwen30b-32inst-tps-by-req-rate-v3.csv",
        load_dir=data_dir / "sim-tokload-data" / "qwen30b_r9_kvs32_v3",
        setup="pd",
        tps_ylabel="TPS",
        tps_ylim=(300, 2050),  # clipped to the data; the axis has no zero
        tps_yticks=[500, 1000, 1500, 2000],
        load_key="num_running",
        # llm-d (SLO) reaches 6x, so the axis runs past the band the other
        # six policies sit in rather than cutting its curve off below 1.
        imbalance_xlim=(1.0, 6.0),
        imbalance_xticks=[1, 2, 3, 4, 5, 6],
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
