# Traces

Two workload families, both in the `ssched` trace format: one JSON object per
line with `chat_id`, `parent_chat_id`, `timestamp`, `input_length`,
`output_length`, `type`, `turn`, `hash_ids` (512-token block hashes of the
prompt), `session_id`, and `time_to_parent_chat` for non-root rows. No prompt
text, no user identifiers, no absolute timestamps.

| Family | Files | Source |
|---|---|---|
| Production agent trace (Trace 1 in the paper) | `agent_traceA_1800s_r{0p75,1,1p5,1p75,2,2p25,2p5,2p75,6,...,16}.jsonl` | sampled from the two-hour production trace of an agent-dedicated cluster |
| Codex SWE-Bench-Pro | `codex_sharegpt_trace_1800s_n{320,380,440,470,500,530,560,590}.jsonl` | imported from the public `Inferact/codex_swebenchpro_traces` dataset |

`SHA256SUMS` pins every file; `benchmark.py` refuses a trace whose digest
does not match. Per the provider's privacy requirements (§5.1 of the paper),
the base sampling fraction is omitted and per-rung sampling metadata files are
not shipped.

Because both workload ladders are strictly nested (every lower rung is an exact
session prefix of the largest rung in its family under the deterministic hash
order in `ssched.trace.sampler` and `ssched.trace.codex_sharegpt`), the
repository ships only the two largest rungs compressed with `xz` (~2.4 MiB
total):

- `agent_traceA_1800s_r16.jsonl.xz` (0.83 MiB → all 19 production rungs)
- `codex_sharegpt_trace_1800s_n590.jsonl.xz` (1.56 MiB → all 8 Codex rungs)

The unpacked `.jsonl` rungs are ignored by git and materialized locally (no
network access or extra Python packages required) with:

```bash
make -C artifact traces                                      # all 27 rungs (~1 s)
make -C artifact traces RUNGS="r9 n470"                      # specific rungs only
python3 artifact/traces/prepare_traces.py --verify-only      # verify against SHA256SUMS
```

`artifact/benchmark.py run` also materializes a cell's rung automatically if it
is not yet unpacked in `--trace-dir`.

## Which rung belongs to which experiment

`artifact/configs/experiments.csv` names the rung of every cell. In short:

| Experiment | Rungs |
|---|---|
| 30B PD-colocated ladder (Fig. 14, 16, 17) | `r6 r7 r8 r9 r10` |
| 30B PD-colocated global-tier sweep (Fig. 15) | `r7` (0 GB) `r8` (128 GB) `r9` (256 GB) `r10` (512 GB) |
| 30B PD-disaggregated ladder (Fig. 21, 23, 24) | `r10 r11 r12 r13 r14 r15` |
| 30B PD-disaggregated global-tier sweep (Fig. 22) | `r10` (0 and 128 GB) `r14` (256 GB) `r16` (512 GB) |
| 235B ladder (Fig. 18, 20, 28) | `r0p75 r1 r1p5 r1p75 r2 r2p25 r2p5 r2p75` |
| 235B global-tier sweep (Fig. 19) | `r1p75` (0 and 128 GB) `r2` (256 GB) `r2p25` (512 GB) |
| Codex ladder (Fig. 29, 31, 32) | `n440 n470 n500 n530 n560` |
| Codex global-tier sweep (Fig. 30) | `n380` (0 GB) `n320`/`n380` (128 GB) `n530` (256 GB) `n590` (512 GB) |
| Ablations (Fig. 25, 26) | `r9` (PD colocation) and `r14` (PD disaggregation) |

Global-tier capacities are per node; the store is configured per engine rank
as `store_gib_per_rank` in `experiments.csv` (8 ranks per node).

## How the rungs were produced

The production rungs come from `ssched trace sample` with `--admit active`,
`--seed 42`, and `--window-seconds 1800`, one rung per normalized rate
multiplier `r`: it picks one 1800 s window of the source trace with the seed,
keeps the sessions active in that window, thins sessions by `r` times a fixed
base unit, and re-zeroes timestamps to the window start. As stated in §5.1 of
the paper, the base sampling fraction is a small fixed fraction of the full
production trace that cannot be disclosed due to the provider's privacy
requirements. Given a source trace and sampling fraction, a rung is produced
with:

```bash
uv run --frozen ssched trace sample \
  --input <production-trace.jsonl> --output agent_traceA_1800s_r16.jsonl \
  --admit active --window-seconds 1800 --seed 42 \
  --sample-ratio <sample-ratio>
```

`admit=active` keeps every session that is active
in the window but only its in-window turns, so a session that started before
the window replays cold on its first in-window turn. The label `rN` means a
sampling ratio of `N` times that fixed base unit, which is why the paper's
rate axis is a multiple of a base rate rather than raw cluster QPS; a rung at
a lower ratio is a subset of every rung at a higher one.

The Codex rungs come from `ssched trace codex-import` on the dataset's
ShareGPT dump, tokenized with the served model's tokenizer, with session
arrivals spread over a 1200 s warm-up plus 600 s measurement span and think
times drawn from the inter-call gaps the dataset card reports. `nN` admits
`N` sessions over that span. The importer needs the `codex-trace` dependency
group (`tokenizers`). It is deterministic: with the dataset dump
`codex_swebenchpro.json` (sha256 `670f1ae8325fd70aac6ae6bdf4b03bbbd740d6ac8f2b49d8a02daaee3193fbc3`)
and the served model's `tokenizer.json` (sha256
`19564a48c4f71a2a1b937cce34c737a1e662b171c5f5d7edf641a15cd896f07d`), the command
below reproduces `n470` byte for byte; change `--sessions` for the other rungs.

```bash
uv run --frozen --group codex-trace ssched trace codex-import \
  --input codex_swebenchpro.json --tokenizer tokenizer.json \
  --output codex_sharegpt_trace_1800s_n470.jsonl \
  --span-seconds 900 --pre-roll-seconds 1200 --replay-pre-roll \
  --arrival-scheme stratified --sessions 470 \
  --think-median 5.2 --think-p90 23.0 --think-service-offset 0 \
  --shared-system-prefix-tokens 0 --replicas 1 \
  --nominal-ttft 1.0 --nominal-prefill-tps 8000 --nominal-tpot 0 --seed 42
```

The source production trace is not part of this bundle; its release follows
the provider's own schedule. The rungs are self-contained, and every
experiment in the paper replays a rung, never the source trace.
