#!/usr/bin/env python3
"""Prefill TPS and load imbalance on the codex trace (analogue of Fig. 21).

32 prefill-only instances, Qwen3-Coder-30B-A3B, SWE-Bench-Pro codex trace,
fully provisioned global tier.
(a) Prefill TPS within SLO over the request-rate ladder, five rungs.
(b) CDF of the per-window (30 s) imbalance of the requests running or
    waiting on each instance.
Layout and style live in imbalance_cdf.py.

Rung for (b): n470 (normalized rate 47), the highest before any policy
collapses -- LMetric keeps 100 % of its peak TPS there and 51 % at n500.
The same rule picks r14 for Fig. 21, where every policy still keeps >= 86 %
of its peak.  Our own peak, n530, is past LMetric's collapse (13 % of its
peak): a collapsed policy's imbalance says nothing about how its router
balances, and at n530 no load signal we tried puts ours and LMetric together
at the balanced end the way Fig. 21 does.

Load: the same as Fig. 21(b), running plus waiting requests.  Queued tokens,
which Fig. 21 drew before, fail worse on this trace: a codex request is 94 %
cache hit and clears fast, our instances hold 0.34 running requests on
average at n470, and a 30 s average of a mostly empty token queue tracks
where the few long cold prefills land (4.3-14.8x at n470).  At n470 the
policies read LMetric 1.65, ours 2.47, Dynamo, the company baseline and
llm-d (SLO) 3.1-3.2, llm-d (session) 3.90, Preble 11.3; ours is below every
policy but LMetric in 3000 of 3000 bootstrap resamples of the 20 windows.

Boundary: n440 gives the same order at the top (LMetric 1.79, ours 2.62,
then 3.2-5.9); at n500, where LMetric and the company baseline are
collapsing, the company baseline passes ours.

Provenance.  Workload: the codex SWE-Bench-Pro agentic-coding trace on the
30B prefill-only setup -- Qwen3-Coder-30B-A3B, 32 prefill-only instances,
the same fleet the paper's other 30B-PO figures use.  The numbers in this
figure's CSVs (and, for the imbalance panel, its sim-tokload-data npz) were
produced by artifact/figures/export_runs.py in the
ssched repo, which reads artifact/benchmark.py run outputs; shipped alongside this script.  Scoring convention:
window [1200, 1800) s, completion horizon 2100 s, SLO 1 + in/16000 s with
no TPOT term (every codex request emits one output token).  This is the
codex family's convention, not the production trace's [300, 1500) / 1800 s.
"""

from pathlib import Path

import tools as T

import imbalance_cdf as IC


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    IC.render(
        tps_csv=data_dir / "qwen30b-32inst-prefill-codex-tps-by-req-rate-v3.csv",
        load_dir=data_dir / "sim-tokload-data" / "qwen30b_po_codex_n470_kvs32_v3",
        setup="po",
        tps_ylabel="TPS (k)",
        # The ladder tops out at 576 k tok/s; 600 is the first round number
        # above it, and the axis keeps its zero because panel (a) is a
        # throughput.
        tps_ylim=(0, 600),
        tps_yticks=[0, 200, 400, 600],
        tps_scale=1.0 / 1000.0,
        load_key="num_running_waiting",
        # The CSV holds each rung's nominal request rate in req/s; the axis
        # shows it as a multiple of a base rate, as Fig. 21 does.  The rungs
        # are the sweep's n440..n560 session counts, and a rung's request
        # rate is proportional to its count (within 0.3 %), so the base is
        # the rate 10 sessions offer and the rungs read 44..56.
        tps_rate_map={6.98: 44, 7.45: 47, 7.92: 50, 8.41: 53, 8.86: 56},
        # Preble's worst window is 13.6x, and the axis has to hold it for
        # its curve to close at 1.
        imbalance_xlim=(1.0, 14.0),
        imbalance_xticks=[1, 4, 7, 10, 13],
        # The upper-left corner holds LMetric's and ours' curves, and the
        # lower right Preble's; (b)'s label goes to the corner Preble leaves
        # empty, and the note to the gap between llm-d (session) and Preble.
        imbalance_panel_label_lowright=True,
        imbalance_note_anchor=(0.62, 0.22),
        # Every rung of (a) serves near the top of its axis, so (a) has no
        # empty upper-left corner for its label.
        tps_panel_label_low=True,
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
