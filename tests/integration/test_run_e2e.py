"""Full-pipeline e2e: ssched.run against mock engines.

One execute() call must yield the complete artifact directory: manifest,
per-request metrics with routing fields, summary with GPU/CPU cache
breakdown + SLO goodput, engine-state timeline, and decision log.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from ssched.run import RunSpec, execute

MINI_TRACE = Path(__file__).parent.parent / "data" / "mini_trace.jsonl"


def make_spec(**overrides) -> RunSpec:
    base = dict(
        name="e2e",
        trace=MINI_TRACE,
        policy="llmd_session_load",
        seed=42,
        mode="replay",
        replay={"dispatch_mode": "tracets", "inter_turn_think_s": 0.02,
                "request_timeout_s": 30.0},
        model="mock",
        backends={"type": "mock", "count": 4,
                  "prefill_tokens_per_s": 500_000.0,
                  "decode_tps": 20_000.0,
                  "gpu_blocks_total": 4096,
                  "cpu_tier_blocks": 64},
        scheduler={"retry_delay_s": 0.05},
        state_record_period_s=0.2,
    )
    base.update(overrides)
    return RunSpec(**base)


def test_full_pipeline_artifacts(redis_url, tmp_path):
    run_dir = execute(make_spec(), output_root=tmp_path,
                      redis_url=redis_url)

    # -- manifest ----------------------------------------------------------
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["policy"] == "llmd_session_load"
    assert manifest["vllm_version"] == "mock"
    assert len(manifest["trace_sha256"]) == 64
    assert manifest["finished_at_unix"] is not None
    assert len(manifest["instances"]) == 4
    runtime = manifest["config"]["runtime"]
    assert runtime["nofile_soft"] >= 65_536
    assert runtime["replayer_pid"] != runtime["scheduler_pid"]

    resources = [json.loads(line) for line in
                 (run_dir / "process_resources.jsonl").read_text().splitlines()]
    assert resources
    assert {r["role"] for r in resources} == {"replayer", "scheduler"}
    assert all(r["open_fds"] > 0 for r in resources)
    assert all(r["nofile_soft"] >= 65_536 for r in resources)

    # -- per-request metrics ------------------------------------------------
    rows = [json.loads(line) for line in
            (run_dir / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == 22  # every mini-trace turn accounted for
    ok = [r for r in rows if r["error"] is None]
    assert len(ok) == 22
    assert all(r["routed_instance"] for r in ok)
    assert all(r["policy_decision"] for r in ok)
    # Follow-ups of real chains must hit the prefix cache on their home
    # engine (session "999" is the orphan-parent case: turn 2 with no
    # turn 1 in the trace, so it proves nothing about reuse).
    follow_ups = [r for r in ok
                  if r["turn_id"] > 1 and r["session_id"] != "999"]
    assert follow_ups and all(r["cached_tokens"] > 0 for r in follow_ups)

    # -- summary: latency + cache breakdown + goodput -----------------------
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["success_count"] == 22
    assert summary["latency_stats_s"]["p90"] > 0
    breakdown = summary["request_cache_breakdown"]
    assert breakdown["gpu_hit_tokens"] > 0
    assert set(breakdown) >= {"gpu_hit_tokens", "cpu_hit_tokens",
                              "gpu_hit_ratio", "cpu_hit_ratio"}

    # -- engine-state timeline ----------------------------------------------
    timeline = [json.loads(line) for line in
                (run_dir / "engine_state.jsonl").read_text().splitlines()]
    assert timeline
    engines_seen = {r["engine_id"] for r in timeline}
    assert engines_seen == {f"engine_{i}" for i in range(4)}
    required = {"num_running", "num_waiting", "pending_prefill_tokens",
                "ongoing_decode_tokens", "kvstore_read_bytes_total",
                "kvstore_write_bytes_total", "recorded_at_unix"}
    assert required <= set(timeline[0])

    decisions = [json.loads(line) for line in
                 (run_dir / "scheduler_decisions.jsonl").read_text().splitlines()]
    assert len(decisions) == 22
    by_request = {d["request_id"] for d in decisions}
    assert {r["request_id"] for r in rows} == by_request
    routed_by_id = {r["request_id"]: r["routed_instance"] for r in rows}
    assert all(routed_by_id[d["request_id"]] == d["engine_id"]
               for d in decisions)


def test_priming_uses_shared_session_roots_not_repeated_task_history(redis_url, tmp_path):
    from ssched.trace.schema import TraceRecord

    trace = tmp_path / "shared.jsonl"
    records = [
        TraceRecord(1,-1,0.,1024,1,"coder",1,(1,11),"a"),
        TraceRecord(2,-1,.05,1024,1,"coder",1,(1,22),"b"),
        TraceRecord(3,-1,.1,1024,1,"coder",1,(2,33),"c"),
        TraceRecord(4,3,.2,1536,1,"coder",2,(2,33,44),"c",.02),
    ]
    trace.write_text("\n".join(r.to_line() for r in records))
    run = execute(make_spec(trace=trace, prime_shared_prefix=True,
                            replay={"dispatch_mode":"thinktime", "prefill_only":True}),
                  output_root=tmp_path / "runs", redis_url=redis_url)
    warmup = json.loads((run / "prefix_warmup.json").read_text())
    assert warmup["shared_prefix_count"] == 1
    assert len(warmup["receipts"]) == 4
    rows = [json.loads(line)
            for line in (run / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    assert all(r["cached_tokens"] >= 512 for r in rows if r["session_id"] in ("a","b"))
    cold = next(r for r in rows if r["session_id"]=="c" and r["turn_id"]==1)
    assert cold["cached_tokens"] == 0


def test_cpu_tier_breakdown_surfaces(redis_url, tmp_path):
    """Tiny GPU + CPU tier: evictions spill, refetches count as CPU hits."""
    spec = make_spec(
        name="tiered",
        backends={"type": "mock", "count": 1,
                  "prefill_tokens_per_s": 500_000.0,
                  "decode_tps": 20_000.0,
                  # GPU holds 4 blocks of 512; CPU tier holds 64.
                  "gpu_blocks_total": 128,
                  "cpu_tier_blocks": 64},
    )
    run_dir = execute(spec, output_root=tmp_path, redis_url=redis_url)
    summary = json.loads((run_dir / "summary.json").read_text())

    assert summary["request_cache_breakdown"]["cpu_hit_tokens"] > 0
    # KV-store traffic visible in the timeline for bandwidth analysis.
    timeline = [json.loads(line) for line in
                (run_dir / "engine_state.jsonl").read_text().splitlines()]
    assert max(r["kvstore_write_bytes_total"] for r in timeline) > 0
    assert max(r["kvstore_read_bytes_total"] for r in timeline) > 0


def test_cli_sigterm_reaps_scheduler(redis_url, tmp_path):
    config = {
        "name": "sigterm",
        "trace": str(MINI_TRACE),
        "policy": "llmd_session_load",
        "model": "mock",
        "redis_url": redis_url,
        "backends": {"type": "mock", "count": 1},
        "output_root": str(tmp_path),
    }
    config_path = tmp_path / "sigterm.yaml"
    config_path.write_text(yaml.safe_dump(config))
    proc = subprocess.Popen(
        [sys.executable, "-m", "ssched.cli", "run",
         "--config", str(config_path)])
    scheduler_pid = None
    try:
        deadline = time.time() + 15
        while time.time() < deadline:
            manifests = list(tmp_path.glob("sigterm_*/manifest.json"))
            if manifests:
                manifest = json.loads(manifests[0].read_text())
                scheduler_pid = manifest["config"]["runtime"]["scheduler_pid"]
                break
            time.sleep(0.05)
        assert scheduler_pid is not None

        proc.terminate()
        assert proc.wait(timeout=15) == 143
        with pytest.raises(ProcessLookupError):
            os.kill(scheduler_pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if scheduler_pid is not None:
            try:
                os.kill(scheduler_pid, 15)
            except ProcessLookupError:
                pass


def test_max_duration_persists_identified_skipped_rows(redis_url, tmp_path):
    spec = make_spec(
        name="max_duration",
        replay={"dispatch_mode": "tracets", "request_timeout_s": 30.0,
                "max_duration_s": 0.01},
    )
    run_dir = execute(spec, output_root=tmp_path, redis_url=redis_url)
    rows = [json.loads(line) for line in
            (run_dir / "requests.jsonl").read_text().splitlines()]
    summary = json.loads((run_dir / "summary.json").read_text())

    assert len(rows) == summary["request_count"] == 22
    assert len({r["request_id"] for r in rows}) == 22
    skipped = [r for r in rows if r["error"] == "deadline_skipped"]
    assert skipped
    assert all(r["session_id"] and r["turn_id"] > 0 for r in skipped)
    assert all(r["trace_timestamp_s"] >= 0 for r in skipped)
    assert all(r["input_length"] >= 0 for r in skipped)


def test_mock_backends_satisfy_require_engine_state(redis_url, tmp_path):
    """Mock engines publish initial state at startup, matching real vLLM."""
    spec = make_spec(
        name="require_state",
        policy="smetric",
        scheduler={"retry_delay_s": 0.05, "require_engine_state": True},
    )
    run_dir = execute(spec, output_root=tmp_path, redis_url=redis_url)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["success_count"] == 22
