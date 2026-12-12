# Artifact Evaluation for SSched

This repository (`SMetricRouter`) contains the code, cluster scripts, traces,
and instructions for reproducing the experiments and figures in *SSched:
Rethink LLM Scheduling for Serving Agents with Balanced Session-centric
Scheduling*.

**SSched** is a session-centric global scheduler for multi-turn agentic LLM
serving clusters backed by a tiered KV-cache hierarchy (local GPU HBM + shared
CPU DRAM global tier).

## Terminology

- **Schedulers**: `smetric` (`ssched` arm) is **SSched**; baselines are
  `company-y` (`ali`), `lmetric`, `load-balance` (`load_balance_requests`),
  `llmd-session` (`llmd_session_load`), `llmd-slo` (`llmd_predicted_latency`),
  `preble` (`aibrix_preble`), and `dynamo` (`dynamo_prefill_router`).
- **Setups**: `30B-PD` (32× Qwen3-30B PD-colocated), `30B-PO` (32× Qwen3-30B
  PD-disaggregated prefill pool), `235B-PD` (8× Qwen3-235B PD-colocated), and
  `codex-*` (Codex SWE-Bench-Pro on `30B-PO`).
- **Global KV tier (`kvs{0,16,32,64}`)**: `kvsN` denotes `N` GiB per engine
  rank across 8 ranks/node — **0 / 128 / 256 / 512 GiB per node** (default
  `kvs32`, 256 GiB/node).

## Table of Contents

- [Project Structure](#project-structure)
- [Paper's Experimental Setup](#papers-experimental-setup)
- [Installation](#installation)
  - [Software Versions](#software-versions)
  - [1. Install Scheduler Environment](#1-install-scheduler-environment)
  - [2. Build Patched vLLM Engine Environment](#2-build-patched-vllm-engine-environment)
  - [3. Configure Models and Cluster](#3-configure-models-and-cluster)
- [Trace Preparation](#trace-preparation)
- [Quick Start](#quick-start)
- [Experiments](#experiments)
- [Reproducing Paper Figures](#reproducing-paper-figures)
- [Additional Documentation](#additional-documentation)
- [License](#license)

## Project Structure

```text
.
├── artifact/           # Paper evaluation scripts, configs, traces, and figures
│   ├── cluster/        # Cluster config template and per-node launcher
│   ├── configs/        # Experiment matrix and scheduler policy recipes
│   ├── traces/         # Bundled traces and unpack script
│   └── figures/        # Paper figure plotting scripts and data
├── engine/             # Pinned vLLM, LMCache, and Mooncake environment
├── src/ssched/         # Scheduler, trace replayer, scorer, and vLLM patches
└── docs/               # Design, baseline, and patch documentation
```

## Paper's Experimental Setup

- **Hardware**: 4 GPU nodes (32 GPUs total), each with 8 × NVIDIA H20 GPUs
  (96 GB HBM), 1280 GB host DRAM, and 200 Gbps RDMA NICs.
- **Models**:
  - `Qwen3-Coder-30B-A3B-Instruct`: 32 instances (`TP=1`, 8/node) for `30B-PD`,
    `30B-PO`, and `Codex`.
  - `Qwen3-235B-A22B-FP8`: 8 instances (`TP=4`, 2/node) for `235B-PD`.
- **Global KV-cache tier**: LMCache + Mooncake over RDMA, default 256 GiB/node
  (~512 GiB DRAM/node for 256 GiB cells; ~1 TiB/node for 512 GiB sweep cells).
- **Different GPUs**: On GPUs with >96 GB HBM, set `BLOCKS_30B=17238` in
  `artifact/cluster/cluster.env` to match the paper's 25.25 GiB per-instance KV
  cache.

## Installation

### Software Versions

- Linux (x86_64) with RDMA drivers
- Python `3.12.3` and [uv](https://docs.astral.sh/uv/)
- PyTorch `2.10.0` (CUDA `12.8`), vLLM `0.18.1` (with SSched patches)
- LMCache `0.4.4`, Mooncake Transfer Engine `0.3.11.post1`
- `redis-server`, password-less `ssh` across all 4 nodes

### 1. Install Scheduler Environment

Clone the repository on the scheduler host and install the Python environment:

```bash
git clone https://github.com/SSched/SMetricRouter.git
cd SMetricRouter
uv sync --frozen --all-groups
```

### 2. Build Patched vLLM Engine Environment

Build `engine/.venv` with pinned vLLM/LMCache/Mooncake and apply the SSched
vLLM patches:

```bash
make engine-venv
```

Ensure `engine/.venv` is accessible at `ENGINE_VENV` on every GPU node (either
via shared storage or by running `make engine-venv` on each node).

### 3. Configure Models and Cluster

1. Place `Qwen3-Coder-30B-A3B-Instruct` (and `Qwen3-235B-A22B-FP8` for 235B
   cells) on storage readable by all nodes.
2. Ensure password-less `ssh` across nodes and a shared writable `OUTPUT_ROOT`.
3. Copy and edit `artifact/cluster/cluster.env` with your hostnames, IPs, model
   paths, `ENGINE_VENV`, `REDIS_SERVER`, and `OUTPUT_ROOT`:

```bash
cp artifact/cluster/cluster.example.env artifact/cluster/cluster.env
$EDITOR artifact/cluster/cluster.env
```

## Trace Preparation

Unpack the 27 evaluation trace rungs from the bundled archives:

```bash
make -C artifact traces
```

See [artifact/traces/README.md](artifact/traces/README.md) for trace details.

## Quick Start

Run on `SCHEDULER_HOST` (e.g., `30B-PD-r9` from Figs. 14 and 16):

```bash
make -C artifact list
make -C artifact plan CELL=30B-PD-r9
make -C artifact run  CELL=30B-PD-r9
make -C artifact run  CELL=30B-PD-r9 ARMS="ssched lmetric"
```

For each arm, the runner starts a fresh engine fleet (Redis, Mooncake master,
and patched vLLM), replays the trace, stops the fleet, scores the run, and
writes `comparison.csv` alongside the paper's reference numbers.

## Experiments

All paper experiments (§5 and Appendices B–D) are defined in
`artifact/configs/experiments.csv` and `artifact/configs/policies.yaml` and
automated via `make -C artifact run`.

See **[artifact/README.md](artifact/README.md)** for the full list of cells,
paper-figure mapping, expected runtimes, recommended evaluation subset, example
output, and scoring convention.

## Reproducing Paper Figures

To plot from newly executed runs, export run directories with
`artifact/figures/export_runs.py` and render with
`artifact/figures/render_all.py --data-dir <dir>` (see
[artifact/figures/README.md](artifact/figures/README.md)).

To re-render all 25 data figures from the bundled paper data into
`artifact/figures/out/`:

```bash
make -C artifact figures
make -C artifact figures FIGS="fig14 fig15 fig25"
```

## Additional Documentation

- [artifact/README.md](artifact/README.md) — experiment execution guide, cluster config, figure-to-cell mapping, and runtimes
- [artifact/traces/README.md](artifact/traces/README.md) — trace format and rung reconstruction
- [artifact/figures/README.md](artifact/figures/README.md) — figure index and exporting live runs
- [docs/routing-policy.md](docs/routing-policy.md) — `smetric` routing policy and parameters
- [docs/external-routing-baselines.md](docs/external-routing-baselines.md) — external baseline implementations
- [docs/patches.md](docs/patches.md) — vLLM 0.18.1 patch series

## License

SSched (`SMetricRouter`) is released under the [Apache License 2.0](LICENSE).
