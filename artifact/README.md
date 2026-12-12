# Experiments

This directory automates the evaluation experiments in *SSched* (§5 and
Appendices B–D). Each experiment cell is defined in `configs/experiments.csv`
and `configs/policies.yaml`, executed by `benchmark.py` on a fresh patched vLLM
fleet per arm, and scored against the paper's reference numbers.

## Table of Contents

- [Directory Structure](#directory-structure)
- [Paper's Experimental Setup](#papers-experimental-setup)
  - [Hardware Configuration](#hardware-configuration)
  - [Deployment Configurations](#deployment-configurations)
  - [Cluster Configuration](#cluster-configuration)
- [Running Experiments](#running-experiments)
- [Example Output](#example-output)
- [Experiments and Expected Running Time](#experiments-and-expected-running-time)
  - [Recommended Subset](#recommended-subset)
- [Reproducing Paper Figures](#reproducing-paper-figures)
- [Scoring Convention](#scoring-convention)
- [Notes and FAQ](#notes-and-faq)

## Directory Structure

```text
artifact/
├── Makefile                    # Entry points: list, plan, run, score, traces, figures
├── benchmark.py                # Multi-host experiment runner and scorer
├── cluster/
│   ├── cluster.example.env     # Cluster configuration template
│   └── host.sh                 # Per-node service and engine launcher
├── configs/
│   ├── experiments.csv         # Experiment cells and paper reference numbers
│   └── policies.yaml           # Scheduler policy recipes
├── traces/                     # Bundled traces and unpack script
└── figures/                    # Paper figure scripts, data, and exporters
```

## Paper's Experimental Setup

### Hardware Configuration

- **Cluster**: 4 GPU nodes (32 GPUs total)
- **GPUs**: 8 × NVIDIA H20 GPUs per node (96 GB HBM)
- **Host DRAM**: 1280 GB per node
- **Interconnect**: 200 Gbps RDMA NICs

Each node runs 8 engine ranks (`8 × TP=1` for 30B; `2 × TP=4` for 235B). With
the global KV tier enabled, each rank reserves `store_gib_per_rank` for
Mooncake plus an equal pinned local CPU pool in LMCache:

| Setting | Per Rank | Global Tier / Node | Approx. Host DRAM / Node |
|---|---:|---:|---:|
| `kvs0` | 0 GiB | 0 GiB | Base OS + model weights |
| `kvs16` | 16 GiB | 128 GiB | ~256 GiB |
| `kvs32` (default) | 32 GiB | 256 GiB | ~512 GiB |
| `kvs64` | 64 GiB | 512 GiB | ~1 TiB |

On GPUs with >96 GB HBM, set `BLOCKS_30B=17238` in `cluster.env` to match the
paper's 25.25 GiB per-instance KV cache.

### Deployment Configurations

All setups enable vLLM prefix caching and (when `kvs > 0`) LMCache + Mooncake
over RDMA:

| Parameter | `30B-PD` | `30B-PO` | `235B-PD` | `Codex` (`30B-PO`) |
|---|---|---|---|---|
| Model | `Qwen3-Coder-30B-A3B-Instruct` | `Qwen3-Coder-30B-A3B-Instruct` | `Qwen3-235B-A22B-FP8` | `Qwen3-Coder-30B-A3B-Instruct` |
| Instances (total / per node) | 32 / 8 (`TP=1`) | 32 / 8 (`TP=1`) | 8 / 2 (`TP=4`) | 32 / 8 (`TP=1`) |
| `--gpu-memory-utilization` | `0.9` | `0.9` | `0.85` | `0.9` |
| `--max-model-len` | `200000` | `200000` | `131072` (YaRN 4×) | `200000` |
| `--max-num-batched-tokens` | `16384` | `16384` | `8192` | `16384` |
| Replay mode | Prefill + Decode | Prefill-only | Prefill + Decode | Prefill-only + prefix priming |

### Cluster Configuration

Complete the environment setup in [README.md](../README.md#installation), then
create `artifact/cluster/cluster.env`:

```bash
cp artifact/cluster/cluster.example.env artifact/cluster/cluster.env
$EDITOR artifact/cluster/cluster.env
```

All paths must be absolute:

| Variable | Description |
|---|---|
| `HOSTS`, `HOST_IP_<host>` | The 4 GPU hostnames and their inter-node IPs |
| `SCHEDULER_HOST`, `SSH_USER` | Host running scheduler, replayer, Redis, and Mooncake master (plus optional SSH user) |
| `MODEL_30B`, `MODEL_235B` | Local model directory paths readable on all nodes |
| `BLOCKS_30B`, `BLOCKS_235B` | Optional `--num-gpu-blocks-override` (`BLOCKS_30B=17238` on >96 GB HBM GPUs) |
| `ENGINE_VENV`, `REDIS_SERVER` | Paths to patched `engine/.venv` and `redis-server` |
| `OUTPUT_ROOT` | Shared writable output directory across all nodes |
| Port variables | `BASE_PORT`, `REDIS_PORT`, `MOONCAKE_MASTER_PORT`, `LMCACHE_API_PORT_START`, `VLLM_PORT_BASE`, `MASTER_PORT_BASE` (see `cluster.example.env` defaults) |

## Running Experiments

Run from the repository root on `SCHEDULER_HOST`:

```bash
# 1. Unpack evaluation traces (optional; `run` unpacks missing rungs on demand)
make -C artifact traces

# 2. List all cells and inspect a cell's resolved cluster plan
make -C artifact list
make -C artifact plan CELL=30B-PD-r9

# 3. Run all arms of a cell, or a subset of arms
make -C artifact run CELL=30B-PD-r9
make -C artifact run CELL=30B-PD-r9 ARMS="ssched lmetric"

# 4. Re-score a completed cell directory offline
make -C artifact score CELL=30B-PD-r9 RESULTS=/path/to/results/30B-PD-r9_xxxxxxxx
```

For each arm, `benchmark.py run` validates all nodes, starts fresh Redis,
Mooncake master, and patched vLLM engines (empty GPU and global KV caches),
replays the trace, shuts down the fleet, and writes `comparison.csv` after all
arms complete.

To score a single run directory directly:

```bash
uv run --frozen python -m ssched.scoring.ladder <run_dir> --setup 30B-PD
uv run --frozen python -m ssched.scoring.ladder <run_dir> --setup 30B-PO --window 1200 1800 --horizon 2100  # Codex
```

## Example Output

Each `make -C artifact run` creates a timestamped directory under `OUTPUT_ROOT`:

```text
<OUTPUT_ROOT>/30B-PD-r9_xxxxxxxx/
├── comparison.csv                # Measured metrics vs. paper reference numbers
├── 30B-PD-r9-ssched_<timestamp>/ # Per-arm run artifacts (manifest, requests, summary, decisions, engine state)
├── 30B-PD-r9-ssched.runtime/     # Per-host launch configs and engine/service logs
└── ...
```

At completion, the runner prints the per-arm comparison table (reference
numbers shown for `30B-PD-r9`):

```text
ssched                 1860.3 tok/s   reference     1860.3   difference       +0.0
lmetric                1615.1 tok/s   reference     1615.1   difference       +0.0
company-y              1639.6 tok/s   reference     1639.6   difference       +0.0
llmd-session           1535.9 tok/s   reference     1535.9   difference       +0.0
llmd-slo               1306.3 tok/s   reference     1306.3   difference       +0.0
preble                 1255.5 tok/s   reference     1255.5   difference       +0.0
load-balance            972.7 tok/s   reference      972.7   difference       +0.0
```

## Experiments and Expected Running Time

Each arm replays for 30–40 min plus engine startup (~2–3 min for 30B; ~5–7 min
for 235B). The table below maps all 40 cells (268 arms) to the paper figures:

| Paper Figures | Experiment | Cells | Global Tier / Node | Arms (cell / total) | Est. Time (cell / total) |
|---|---|---|---|---:|---:|
| Figs. 14, 16, 17 | 30B PD-colocated ladder | `30B-PD-r{6..10}` | 256 GiB | 7 / 35 | ~4.0 h / ~20 h |
| Fig. 15 | 30B PD-colocated global-tier sweep | `30B-PD-r7-kvs0`, `-r8-kvs16`, `-r10-kvs64` (+ `30B-PD-r9`) | 0 / 128 / 512 GiB | 7 / 21 | ~3.9 h / ~12 h |
| Figs. 18, 20, 28 | 235B PD-colocated ladder | `235B-PD-r{0p75,1,1p5,1p75,2,2p25,2p5,2p75}` | 256 GiB | 7 / 56 | ~4.6 h / ~37 h |
| Fig. 19 | 235B PD-colocated global-tier sweep | `235B-PD-r1p75-kvs0`, `-r1p75-kvs16`, `-r2p25-kvs64` (+ `235B-PD-r2`) | 0 / 128 / 512 GiB | 7 / 21 | ~4.2 h / ~13 h |
| Figs. 21, 23, 24 | 30B PD-disaggregated ladder | `30B-PO-r{10..15}` | 256 GiB | 7 / 42 | ~4.0 h / ~24 h |
| Fig. 22 | 30B PD-disaggregated global-tier sweep | `30B-PO-r10-kvs0`, `-r10-kvs16`, `-r16-kvs64` (+ `30B-PO-r14`) | 0 / 128 / 512 GiB | 7 / 21 | ~3.9 h / ~12 h |
| Fig. 25 | Mechanism ablation | `ablation-mechanism-30B-PD-r9`, `ablation-mechanism-30B-PO-r14` | 256 GiB | 4 / 8 | ~2.4 h / ~4.7 h |
| Fig. 26 | Hyperparameter sensitivity | `ablation-params-30B-PD-r9` | 256 GiB | 8 / 8 | ~5.7 h / ~5.7 h |
| Figs. 29, 31, 32 | Codex SWE-Bench-Pro ladder | `codex-n{440,470,500,530,560}` | 256 GiB | 7 / 35 | ~4.4 h / ~22 h |
| Fig. 30 | Codex SWE-Bench-Pro global-tier sweep | `codex-n380-kvs0`, `codex-n380-kvs16` + `codex-n320-kvs16`, `codex-n590-kvs64` (+ `codex-n530`) | 0 / 128 / 512 GiB | 7 / 21 | ~4.4 h / ~13 h |

- The 256 GiB/node point of each capacity sweep reuses the corresponding ladder
  cell (`30B-PD-r9`, `30B-PO-r14`, `235B-PD-r2`, `codex-n530`).
- In Fig. 30 at 128 GiB/node, SSched and Dynamo run at `n380`
  (`codex-n380-kvs16`) while the other five baselines run at `n320`
  (`codex-n320-kvs16`).
- Figs. 11 and 12 draw from `30B-PD-r7-kvs0`, `-r8-kvs16`, `-r8`, `-r9`,
  `-r10-kvs64`, and `ablation-mechanism-30B-PD-r9`.

### Recommended Subset

To validate the main results across all four setups and the mechanism ablation
without running the full matrix:

```bash
make -C artifact run CELL=30B-PD-r9                    # Figs. 14, 16 (~4.0 h)
make -C artifact run CELL=30B-PO-r14                   # Figs. 21, 23 (~4.0 h)
make -C artifact run CELL=235B-PD-r2                   # Figs. 18, 20 (~4.6 h)
make -C artifact run CELL=codex-n530                   # Figs. 29, 31 (~4.4 h)
make -C artifact run CELL=ablation-mechanism-30B-PD-r9 # Fig. 25      (~2.4 h)
```

Pass `ARMS="ssched lmetric"` (or `ARMS="ssched dynamo"` on PO/Codex) to run a
two-arm comparison in ~1.2 h per cell.

## Reproducing Paper Figures

### From Freshly Executed Runs

Use `artifact/figures/export_runs.py` to export live run directories into the
plotting CSV/NPZ inputs, then pass `--data-dir` to
`artifact/figures/render_all.py`. See [figures/README.md](figures/README.md) for
the export commands and figure-to-script index.

### From Bundled Paper Data

All 25 data figures (Figs. 5–9, 11–12, 14–26, and 28–32) can also be rendered
directly from `artifact/figures/data/` into `artifact/figures/out/`:

```bash
make -C artifact figures
make -C artifact figures FIGS="fig14 fig15 fig25"
```

## Scoring Convention

Implemented in `src/ssched/scoring/slo_convention.py`:

| Setup | End-to-End Latency Budget | Scored Tokens | Scored Window / Horizon |
|---|---|---|---|
| `30B-PD` | `latency <= 1 s + input / 16000 + 0.020 s * output` | Generated output tokens | `[300, 1500) s` / `1800 s` |
| `235B-PD` | `latency <= 1 s + input / 16000 + 0.033 s * output` | Generated output tokens | `[300, 1500) s` / `1800 s` |
| `30B-PO` | `latency <= 1 s + prompt / 16000` | Prompt tokens offered | `[300, 1500) s` / `1800 s` |
| `Codex` (`30B-PO`) | `latency <= 1 s + prompt / 16000` | Prompt tokens offered | `[1200, 1800) s` / `2100 s` |

`goodtps` is the total scored tokens of SLO-passing requests dispatched in the
scored window divided by the window length (`1200 s`, or `600 s` for Codex).
For SLO sensitivity sweeps (Figs. 17, 24, 28, 32), override the budget via
`ladder.py --ttft-base-s --ttft-input-tps --tpot-s`.

## Notes and FAQ

- **Variance and different hardware**: Expect ~3% single-run variance on the
  4 × 8 H20 testbed. On other GPUs, absolute TPS shifts with hardware speed
  while relative scheduler ordering holds.
- **Startup or runtime failures**: Inspect per-host logs under
  `<OUTPUT_ROOT>/<cell>_*/<cell>-<arm>.runtime/<host>/*.log`. Common causes are
  port conflicts in `cluster.env`, `ulimit -n` below `65536`, or RDMA interface
  selection (`device_name` in `cluster/host.sh`).
