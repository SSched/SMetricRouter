#!/usr/bin/env python3
"""Goodput and token-level KV-cache hit breakdown for Qwen3-235B.

The figure mirrors qwen30b-32inst-reuse-by-cpu-cache-allpoints.py, but uses
the 235B-PD scored SLO: a request passes iff its latency is at most
1 s + input_length/16000 + 0.033 s per output token.

Reading convention: every global-tier provisioning is read at ONE request
rate and all seven policies are replayed at that rate, so a column is a
same-rate comparison rather than peak-against-peak.  The rates are r1.75
(0 GB), r1.75 (128 GB), r2 (256 GB) and r2.25 (512 GB), and the CSV carries
a `rate` column so the reading is visible in the data.  Under the 256 GB
store r2 is where our policy peaks (qwen235b-8inst-kvs32-tps-by-req-rate-v3
.csv); the text quotes that sweep's peak-against-peak lead (398.7 against
LMetric's 346.4 at r1.75, +15 %) separately from this figure's same-rate
leads (+10 % to +25 % across the four columns).

The 512 GB column is read at r2p25 for all seven policies, by decision; our
arm's own peak there is r2p5 (502.9 against 430.8 at r2p25), so the column
understates it.  An earlier
scoring of the same runs read CompanyY at r2 instead, because at r2p25 it
scored below its own 256 GB value; under the current scoring it does not
(344.4 at r2p25 against 338.7 at 256 GB), so the column is single-rate.
Reading 512 GB at a higher rate than 256 GB still mixes a larger store with
a higher offered load, as in the other capacity-sweep figures.

All 4 provisionings x 7 policies are measured; the CSVs carry no placeholder
rows and no status column.  A point missing from a CSV is a hard error here
(the .loc reindex raises), never a silently blank marker or bar.


Layout and style are shared with the other capacity-sweep figures; see
capacity_sweep_v3.py.  This script only names the data and the (a) y axis.
"""

from pathlib import Path

import tools as T

import capacity_sweep_v3 as CS

# This figure sits on a page with no room to spare, so it runs 10 % shorter
# than the shared default; the panels give up height, the gaps do not.
HF = 0.487


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    CS.render(
        tps_csv=data_dir / "qwen235b-8inst-tps-by-cpu-cache-v3.csv",
        hit_csv=data_dir / "qwen235b-8inst-reuse-by-cpu-cache-v3.csv",
        setup="pd",
        tps_ylabel="Good TPS",
        tps_ylim=(120, 480),
        tps_yticks=[150, 250, 350, 450],
        tps_stub_ylim=(0, 50),
        hf=HF,
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
