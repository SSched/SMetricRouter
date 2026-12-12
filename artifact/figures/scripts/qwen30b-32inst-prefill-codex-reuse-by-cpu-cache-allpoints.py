#!/usr/bin/env python3
"""Prefill TPS and token-level KV-cache hit breakdown at every capacity point.

Qwen3-30B-A3B on 32 prefill-only instances, codex SWE-Bench-Pro trace,
sweeping the global KV-cache tier over 0 / 128 / 256 / 512 GB per machine
(STORE_GB per rank x 8 ranks).  All 4 x 7 points are measured; neither CSV
carries placeholder rows.

Layout and style are shared with the other capacity-sweep figures; see
capacity_sweep_v3.py.  This script only names the data and the (a) y axis.
The main axis runs 240 to 680: the lowest point it must show is llm-d (SLO)
at 256 GB (253.1) and the highest is LMetric at 512 GB (651.5).  The stub
ends at 220 and holds the seven collapsed points -- LMetric at 0/128/256 GB
(0.0, 8.4, 63.5), CompanyY at 0/128/256 GB (60.7, 139.8, 207.4) and Preble at
0 GB (61.7).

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

import capacity_sweep_v3 as CS


def main() -> None:
    script_path = Path(__file__).resolve()
    data_dir = T.data_dir()
    CS.render(
        tps_csv=data_dir / "qwen30b-32inst-prefill-codex-tps-by-cpu-cache-v3.csv",
        hit_csv=data_dir / "qwen30b-32inst-prefill-codex-reuse-by-cpu-cache-v3.csv",
        setup="po",
        tps_ylabel="TPS (k)",
        tps_ylim=(240, 680),
        tps_yticks=[300, 400, 500, 600],
        tps_stub_ylim=(0, 220),
        legend_inside=False,
        hit_ylim=(0, 112),
        hit_yticks=[0, 25, 50, 75, 100],
        tps_scale=1.0 / 1000.0,
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
