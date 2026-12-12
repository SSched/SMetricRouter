# vLLM patch series

The patch files under `src/ssched/instances/patches/vllm-0.18.1/` are the
maintained source of truth. `manifest.json` pins the sha256 of each patch and
the pre- and post-patch sha256 of every touched upstream file (nine files).

| Patch | Files | Responsibility |
|---|---|---|
| `0001-external-cached-tokens.patch` | `outputs.py`, `v1/request.py`, `v1/engine/__init__.py`, `v1/engine/output_processor.py`, `entrypoints/openai/{engine/protocol,completion/serving,chat_completion/serving}.py` | Carry the number of prompt tokens served from the external (global-tier) KV store through to the OpenAI `usage.prompt_tokens_details` block, next to vLLM's own local prefix-cache count. The replayer records both per request; the scorer splits KV reuse into local and global hits from them. |
| `0002-engine-state-publisher.patch` | `v1/core/sched/scheduler.py` | Publish an `EngineState` v3 snapshot (`src/ssched/state/schema.py`) to Redis from the scheduler loop: running and waiting counts, remaining prefill tokens of queued and in-progress requests, resident decode context, KV-block occupancy, and global-tier read bytes. Also locks each request's external-hit count at first schedule so preemption cannot erode what `0001` reports. Enabled by `SSCHED_REDIS_URL`; inert without it. |
| `0003-prompt-token-stats-negative-inc-guard.patch` | `v1/metrics/stats.py` | Clamp a negative local prefix-cache counter increment that upstream can emit after a preemption. |

Every patch is independent of the others at the file level; `0002` extends
the per-request field that `0001` introduces, so apply the series in order.
`patch -p1 --fuzz=0` is used, so a context drift fails loudly instead of
landing a hunk in the wrong place.

## Applying and verifying

```bash
make engine-venv                                    # uv sync + apply + check
uv run --frozen ssched instances check --venv engine/.venv
uv run --frozen ssched instances revert --venv engine/.venv
```

`apply` refuses anything but a pristine pinned install (or an already applied
one, which is a no-op), keeps a `.ssched_orig` copy of every touched file,
and rolls back on any hash mismatch. `check` also verifies that the pinned
LMCache and Mooncake wheels are present, because the benchmark launcher
depends on both. `ssched run` records the engine venv's version, patch list
and store versions in each run's `manifest.json` when `engine_venv` is set.

## Engine-side contract

The engines publish state; they never receive routing decisions. The
scheduler reads the feed from Redis every `engine_state_poll_ms` and treats
an entry older than two seconds as absent. The publisher is configured by
environment variables, all set by `artifact/cluster/host.sh`:

| Variable | Meaning |
|---|---|
| `SSCHED_REDIS_URL` | Redis the snapshots go to; unset disables the publisher |
| `SSCHED_ENGINE_ID` | the key under which this engine publishes |
| `SSCHED_STATE_PERIOD_MS` | publish period (50 ms in every reported run) |
| `SSCHED_KV_BYTES_PER_TOKEN` | optional override of the per-token KV size derived from the KV-cache config |

## Rebasing to a new vLLM version

Rebase the three patch files onto the new wheel, then regenerate the manifest
from a pristine install of that version:

```bash
python -m ssched.instances.refresh_manifest --venv /path/to/pristine-venv
```

and run `ssched instances apply` / `check` against it. `tests/unit/test_vllm_instrument.py`
executes the publisher code embedded in `0002` against a fake scheduler, so
a rebase that changes the snapshot semantics fails there.
