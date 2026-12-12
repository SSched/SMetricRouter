#!/usr/bin/env python3
"""Prefill TPS and load imbalance under PD disaggregation (Fig. 22).

32 prefill-only instances, Qwen3-30B-A3B.
(a) Prefill TPS within SLO over the request-rate ladder.
(b) CDF of the per-window (30 s) imbalance of the requests running or
    waiting on each instance, the queue the request-count balancer (JSQ)
    balances.  The waiting requests are counted because a prefill instance's
    running batch is capped by its token budget, so the extra requests an
    overloaded instance takes wait rather than run: Preble reads 1.98x on
    running requests alone and 4.26x with its waiting ones.  Fig. 29 draws
    the same load; the P/D-colocated Fig. 14/18 keep running requests.
Layout and style live in imbalance_cdf.py.
"""

from pathlib import Path

import tools as T

import imbalance_cdf as IC


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    IC.render(
        tps_csv=data_dir / "qwen30b-32inst-prefill-tps-by-req-rate-v3.csv",
        load_dir=data_dir / "sim-tokload-data" / "qwen30b_po_r14_kvs32_v3",
        setup="po",
        tps_ylabel="TPS (k)",
        tps_ylim=(0, 300),
        tps_yticks=[0, 100, 200, 300],
        tps_scale=1.0 / 1000.0,
        load_key="num_running_waiting",
        # Preble's worst window is 8.9x, and the axis has to hold it for its
        # curve to close at 1.
        imbalance_xlim=(1.0, 9.0),
        imbalance_xticks=[1, 3, 5, 7, 9],
        # Ours' and LMetric's curves rise through the upper-left corner, and
        # ours' max label sits there; (b)'s label goes to the lower right,
        # which Preble's curve leaves empty, and the note moves up past it.
        imbalance_panel_label_lowright=True,
        imbalance_note_anchor=(0.97, 0.16),
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
