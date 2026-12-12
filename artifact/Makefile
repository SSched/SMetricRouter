# Artifact entry points.  Run from anywhere; every target cds to the repo root.
#
#   make -C artifact list                  cells and arms of the paper's experiments
#   make -C artifact plan CELL=30B-PD-r9   resolved run specs, no cluster needed
#   make -C artifact run  CELL=30B-PD-r9 [ARMS="ssched lmetric"]
#   make -C artifact score CELL=30B-PD-r9 RESULTS=/path/to/<cell>_xxxx
#   make -C artifact traces [RUNGS="r9"]   unpack and verify bundled traces
#   make -C artifact quick                 CPU-only: four mock engines + scorer
#   make -C artifact figures [FIGS=all]    CPU-only: render paper figures (PDF+PNG)
#
# `run` needs artifact/cluster/cluster.env (copy cluster.example.env); missing
# trace rungs are unpacked on demand from the bundled .xz archives (or unpack
# all 27 upfront with `make -C artifact traces`).  The llm-d (SLO) arm needs
# the `latency-predictor` dependency group, so every target syncs it.

ROOT := $(abspath ..)
PY := uv run --frozen --group latency-predictor python
FIG_PY ?= uv run --frozen --group figures python
TRACE_PY ?= python3
BENCH := $(PY) artifact/benchmark.py
ENV ?= $(ROOT)/artifact/cluster/cluster.env
TRACE_DIR ?= $(ROOT)/artifact/traces
RUNGS ?=
CELL ?= 30B-PD-r9
ARMS ?=
RESULTS ?=
FIGS ?= all
QUICK_OUT := outputs/artifact-quick

.PHONY: list plan run score traces quick figures

list:
	cd $(ROOT) && $(BENCH) list

plan:
	cd $(ROOT) && $(BENCH) plan $(CELL) $(ARMS) --env $(ENV) --trace-dir $(TRACE_DIR)

run:
	cd $(ROOT) && $(BENCH) run $(CELL) $(ARMS) --env $(ENV) --trace-dir $(TRACE_DIR)

score:
	@test -n "$(RESULTS)" || { echo "set RESULTS=<directory benchmark.py run printed>"; exit 2; }
	cd $(ROOT) && $(BENCH) score $(CELL) $(ARMS) --results $(RESULTS)

traces:
	$(TRACE_PY) $(ROOT)/artifact/traces/prepare_traces.py --output-dir $(TRACE_DIR) $(RUNGS)

quick:
	cd $(ROOT) && $(PY) -m ssched.cli run --config examples/smoke.yaml \
	  --output-root $(QUICK_OUT)
	cd $(ROOT) && $(PY) -m ssched.scoring.ladder \
	  "$$(ls -d $(QUICK_OUT)/smoke_* | tail -n 1)" --setup 30B-PD \
	  --window 0 60 --horizon 120

figures:
	cd $(ROOT) && $(FIG_PY) artifact/figures/render_all.py $(FIGS)
