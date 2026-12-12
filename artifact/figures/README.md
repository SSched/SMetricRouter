# Paper Figures

Reproduces all 25 data figures from *SSched: Rethink LLM Scheduling for Serving
Agents with Balanced Session-centric Scheduling* (Figs. 5–9, 11–12, 14–26, and
28–32; architecture/algorithm diagrams and schematics are not plotted from data).

## Quick start (CPU-only, bundled paper data)

Render all 25 figures (PDF + PNG) into `artifact/figures/out/` using the locked
`figures` dependency group (`matplotlib`, `pandas`, `numpy`; not needed by the
core scheduler):

```bash
make -C artifact figures
```

Or invoke `render_all.py` directly to list figures, render a subset, or select
formats:

```bash
uv run --frozen --group figures python artifact/figures/render_all.py --list
uv run --frozen --group figures python artifact/figures/render_all.py fig14 fig15 fig25
uv run --frozen --group figures python artifact/figures/render_all.py --group eval-30b-pd --formats pdf
```

If you prefer an existing Python environment without `uv`, install
`artifact/figures/requirements.txt` there and pass
`make -C artifact figures FIG_PY=/path/to/python`.

## Re-rendering from fresh runs (`export_runs.py`)

Figs. 5–9 summarize the two-hour production trace (§3, see privacy note below)
and are re-rendered from the bundled normalized CSVs. All 20 evaluation and
ablation figures (Figs. 11–12, 14–26, 28–32) correspond to runnable cells in
`artifact/configs/experiments.csv`; when you run cells with `make -C artifact
run CELL=...` (or single `ssched run` invocations), `export_runs.py` converts
live run directories into the exact CSV and NPZ schemas consumed by the
plotting scripts:

```bash
# 1. Summarize good TPS, KV-cache hit split, and 30 s load imbalance for any cell
#    (works for main ladder/sweep cells and ablation cells alike)
uv run --frozen python artifact/figures/export_runs.py cell-summary \
  /path/to/30B-PD-r9_xxxxxxxx --cell 30B-PD-r9 --setup 30B-PD
uv run --frozen python artifact/figures/export_runs.py cell-summary \
  /path/to/ablation-mechanism-30B-PD-r9_xxxxxxxx \
  --cell ablation-mechanism-30B-PD-r9 --setup 30B-PD

# 2. Export 10 s load matrices (.npz) for imbalance CDFs (Figs. 11c, 12a, 14b, 18b, 21b, 29b)
uv run --frozen python artifact/figures/export_runs.py imbalance \
  /path/to/30B-PD-r9_xxxxxxxx/30B-PD-r9-ssched_xxxxxxxx --setup 30B-PD \
  --out /tmp/my-data/sim-tokload-data/qwen30b_r9_kvs32_v3/raw_unified.npz

# 3. Export per-request latency CDF CSV (Figs. 16, 20, 23, 31)
uv run --frozen python artifact/figures/export_runs.py latency-cdf \
  /path/to/30B-PD-r9_xxxxxxxx --cell 30B-PD-r9 --setup 30B-PD \
  --out /tmp/my-data/qwen30b-32inst-latency-cdf-v3.csv

# 4. Re-score a rate ladder across the paper's SLO grids (Figs. 17, 24, 28, 32)
#    For PD TPOT panels (Figs. 17, 28), pass extra measured SSched slo_tpot_s
#    ladders via repeatable --ssched-setting LABEL=DIR to build the best-setting
#    envelope recorded in the `setting` column (baselines, including llm-d (SLO),
#    are re-scored from their default-SLO ladder runs).
uv run --frozen python artifact/figures/export_runs.py slo-sweep \
  /path/to/results_root --cell-prefix 30B-PD --rungs r6 r7 r8 r9 r10 \
  --setup 30B-PD --ssched-setting 15=/path/to/tpot15_root \
  --out /tmp/my-data/qwen30b-32inst-slo-sensitivity.csv

# 5. Render figures from the exported directory
uv run --frozen --group figures python artifact/figures/render_all.py fig16 fig17 --data-dir /tmp/my-data --out-dir /tmp/my-figs
```

For Codex runs (`codex-*` cells), pass `--codex` to `export_runs.py` so the
[1200, 1800) s window and 2100 s completion horizon are applied automatically.
For Fig. 30's 128 GB capacity point (`kvs16`), each scheduler is evaluated at
the highest Codex rung it sustains without overload collapse (`n380` for SSched
and Dynamo; `n320` for the other five baselines).

## Figure index

| Paper Fig. | ID | Group | Script (`scripts/`) | Primary data (`data/`) | `experiments.csv` cells |
|---|---|---|---|---|---|
| Fig. 5 | `fig05` | `workload` | `kvcache-reuse-breakdown.py` | `kvcache-reuse-breakdown{,-trace2}.csv` | Production trace analysis (§3.1) |
| Fig. 6 | `fig06` | `workload` | `kvcache-reuse-time-cdf-two-traces.py` | `kvcache-reuse-time-cdf{,-trace2}.csv` | Production trace analysis (§3.1) |
| Fig. 7 | `fig07` | `workload` | `workload-req-trigger-breakdown-side-by-side.py` | `workload-req-trigger-breakdown{,-trace2}.csv` | Production trace analysis (§3.1) |
| Fig. 8 | `fig08` | `workload` | `workload-session-skewness-two-traces.py` | `workload-session-skewness{,-trace2}.csv` | Production trace analysis (§3.2) |
| Fig. 9 | `fig09` | `workload` | `workload-token-imbalance-cdf-two-traces.py` | `workload-token-imbalance-cdf{,-trace2}.csv` | Production trace analysis (§3.2) |
| Fig. 11 | `fig11` | `motivation` | `motivation-existing-schedulers.py` | `qwen30b-32inst-{tps,reuse}-by-cpu-cache-v3.csv`, `sim-tokload-data/qwen30b_r8_kvs32_v3/` | `30B-PD-r7-kvs0`, `-r8-kvs16`, `-r8`, `-r9`, `-r10-kvs64` |
| Fig. 12 | `fig12` | `motivation` | `qwen30b-32inst-affinity-imbalance-own-peak.py` | `sim-tokload-data/qwen30b_r8_kvs32_v3/`, `ablation-qwen30b-32inst-mechanisms-imbalance.csv`, `qwen30b-32inst-affinity-hit-split.csv` | `30B-PD-r8`, `ablation-mechanism-30B-PD-r9` |
| Fig. 14 | `fig14` | `eval-30b-pd` | `qwen30b-32inst-tps-and-imbalance-cdf.py` | `qwen30b-32inst-tps-by-req-rate-v3.csv`, `sim-tokload-data/qwen30b_r9_kvs32_v3/` | `30B-PD-r{6..10}` |
| Fig. 15 | `fig15` | `eval-30b-pd` | `qwen30b-32inst-reuse-by-cpu-cache-allpoints.py` | `qwen30b-32inst-{tps,reuse}-by-cpu-cache-v3.csv` | `30B-PD-r7-kvs0`, `-r8-kvs16`, `-r9`, `-r10-kvs64` |
| Fig. 16 | `fig16` | `eval-30b-pd` | `qwen30b-32inst-latency-cdf-v1.py` | `qwen30b-32inst-latency-cdf-v3.csv` | `30B-PD-r9` |
| Fig. 17 | `fig17` | `eval-30b-pd` | `qwen30b-32inst-slo-sensitivity.py` | `qwen30b-32inst-slo-sensitivity.csv` | `30B-PD-r{6..10}` (re-scored) |
| Fig. 18 | `fig18` | `eval-235b-pd` | `qwen235b-8inst-kvs32-tps-and-imbalance-cdf.py` | `qwen235b-8inst-kvs32-tps-by-req-rate-v3.csv`, `sim-tokload-data/qwen235b_r2_kvs32_v3/` | `235B-PD-r{0p75..2p75}` |
| Fig. 19 | `fig19` | `eval-235b-pd` | `qwen235b-8inst-reuse-by-cpu-cache-allpoints.py` | `qwen235b-8inst-{tps,reuse}-by-cpu-cache-v3.csv` | `235B-PD-r1p75-kvs0`, `-r1p75-kvs16`, `-r2`, `-r2p25-kvs64` |
| Fig. 20 | `fig20` | `eval-235b-pd` | `qwen235b-8inst-kvs32-latency-cdf-v1.py` | `qwen235b-8inst-kvs32-latency-cdf-v3.csv` | `235B-PD-r2` |
| Fig. 21 | `fig21` | `eval-30b-po` | `qwen30b-32inst-prefill-tps-and-imbalance-cdf.py` | `qwen30b-32inst-prefill-tps-by-req-rate-v3.csv`, `sim-tokload-data/qwen30b_po_r14_kvs32_v3/` | `30B-PO-r{10..15}` |
| Fig. 22 | `fig22` | `eval-30b-po` | `qwen30b-32inst-prefill-reuse-by-cpu-cache-allpoints.py` | `qwen30b-32inst-prefill-{tps,reuse}-by-cpu-cache-v3.csv` | `30B-PO-r10-kvs0`, `-r10-kvs16`, `-r14`, `-r16-kvs64` |
| Fig. 23 | `fig23` | `eval-30b-po` | `qwen30b-32inst-prefill-ttft-cdf-v1.py` | `qwen30b-32inst-prefill-ttft-cdf-v3.csv` | `30B-PO-r14` |
| Fig. 24 | `fig24` | `eval-30b-po` | `qwen30b-32inst-prefill-slo-sensitivity.py` | `qwen30b-32inst-prefill-slo-sensitivity.csv` | `30B-PO-r{10..15}` (re-scored) |
| Fig. 25 | `fig25` | `ablation` | `ablation-qwen30b-32inst-mechanisms.py` | `ablation-qwen30b-32inst-mechanisms.csv` | `ablation-mechanism-30B-{PD-r9,PO-r14}` |
| Fig. 26 | `fig26` | `ablation` | `ablation-qwen30b-32inst-params.py` | `ablation-qwen30b-32inst-params.csv` | `ablation-params-30B-PD-r9` |
| Fig. 28 | `fig28` | `eval-235b-pd` | `qwen235b-8inst-kvs32-slo-sensitivity.py` | `qwen235b-8inst-kvs32-slo-sensitivity.csv` | `235B-PD-r{0p75..2p75}` (re-scored) |
| Fig. 29 | `fig29` | `codex` | `qwen30b-32inst-prefill-codex-tps-and-imbalance-cdf.py` | `qwen30b-32inst-prefill-codex-tps-by-req-rate-v3.csv`, `sim-tokload-data/qwen30b_po_codex_n470_kvs32_v3/` | `codex-n{440..560}` |
| Fig. 30 | `fig30` | `codex` | `qwen30b-32inst-prefill-codex-reuse-by-cpu-cache-allpoints.py` | `qwen30b-32inst-prefill-codex-{tps,reuse}-by-cpu-cache-v3.csv` | `codex-n380-kvs0`, `-n320/-n380-kvs16`, `-n530`, `-n590-kvs64` |
| Fig. 31 | `fig31` | `codex` | `qwen30b-32inst-prefill-codex-ttft-cdf-v1.py` | `qwen30b-32inst-prefill-codex-ttft-cdf-v3.csv` | `codex-n530` |
| Fig. 32 | `fig32` | `codex` | `qwen30b-32inst-prefill-codex-slo-sensitivity.py` | `qwen30b-32inst-prefill-codex-slo-sensitivity.csv` | `codex-n{440..560}` (re-scored) |

## Privacy note on Section 3 workload CSVs

In accordance with §5.1 of the paper, raw production traffic volumes and cluster
capacities from CompanyY are withheld. The Section 3 CSVs bundled here store
only normalized distributions (`kvcache-reuse-breakdown*.csv`: reuse percentages
per 30 s bin; `kvcache-reuse-time-cdf*.csv`: normalized bucket fractions summing
to 1; `workload-session-skewness*.csv`: Lorenz curves on a fixed percentile
grid), which reproduce Figs. 5–9 identically without exposing raw production
QPS, block counts, or session counts.
