#!/usr/bin/env python3
"""SLO sensitivity of the codex prefill-only result (companion of Fig. 24).

32 prefill instances, Qwen3-Coder-30B-A3B on the SWE-Bench-Pro codex trace,
fully provisioned global tier: the five-rung rate ladder of the codex
Fig. 21(a), re-read at every SLO point.  Peak prefill TPS within SLO against
(a) the TTFT per-token budget and (b) the TTFT fixed budget, each moved alone
with the other held at its reported value (62.5 ms per 1K prompt tokens,
1 s).  Every request emits one output token, so the SLO has no TPOT term and
the figure has no TPOT row.  Layout and style live in slo_sensitivity.py.

The company baseline peaks on the ladder's lowest rung at every SLO point
(the CSV's `on_ladder_end`), so its curve is a lower bound: the ladder was
not bought below n440.  No policy peaks on the highest rung.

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

import slo_sensitivity as SS


def main() -> None:
    script_path = Path(__file__).resolve()
    SS.render(
        csv_path=T.data_dir() / f"{script_path.stem}.csv",
        setup="po",
        ylabel="Peak TPS (k)",
        ylim=(290, 620),  # clipped to the data (308-605); the axis has no zero
        yticks=[300, 400, 500, 600],
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
