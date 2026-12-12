"""Mock engine: streaming, prefix cache, state publishing, fault injection."""

import asyncio
import json
from pathlib import Path
import time

import httpx

from ssched.replayer.replay import ReplayConfig, dispatch_request
from ssched.testing.mock_engine import MockEngine, MockEngineConfig
from ssched.trace.schema import TraceRecord


def stream_completion(url: str, prompt: list[int], max_tokens: int) -> dict:
    """POST /v1/completions and collect tokens + usage from the SSE stream."""
    token_ids: list[int] = []
    usage: dict = {}
    ttft = None
    start = time.perf_counter()
    with httpx.Client(timeout=30, trust_env=False) as client:
        with client.stream("POST", f"{url}/v1/completions", json={
            "model": "mock", "prompt": prompt,
            "max_tokens": max_tokens, "min_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
        }) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices", []):
                    ids = choice.get("token_ids") or []
                    if ids and ttft is None:
                        ttft = time.perf_counter() - start
                    token_ids.extend(ids)
                if chunk.get("usage"):
                    usage = chunk["usage"]
    return {"token_ids": token_ids, "usage": usage, "ttft": ttft}


def make_engine(redis_url=None, **overrides) -> MockEngine:
    config = MockEngineConfig(engine_id="mock_0", redis_url=redis_url,
                              **overrides)
    return MockEngine(config)


def test_streams_exact_token_count(run_engine):
    engine = make_engine()
    url = run_engine(engine)
    prompt = list(range(1024))
    out = stream_completion(url, prompt, max_tokens=64)
    assert len(out["token_ids"]) == 64
    assert out["usage"]["completion_tokens"] == 64
    assert out["usage"]["prompt_tokens"] == 1024


def test_dispatch_exposes_first_token_and_token_times(run_engine, tmp_path):
    engine = make_engine(decode_tps=100.0, decode_chunk=1)
    url = run_engine(engine)

    async def exercise():
        event = asyncio.Event()
        config = ReplayConfig(
            trace_path=Path("."),
            output_path=tmp_path / "unused.jsonl",
            endpoint_url=url,
            model_name="mock",
        )
        record = TraceRecord(
            chat_id=1, parent_chat_id=-1, timestamp=0.0,
            input_length=512, output_length=32, type="test", turn=1,
            hash_ids=(), session_id="first-token-test",
        )
        async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
            task = asyncio.create_task(dispatch_request(
                client=client,
                config=config,
                rec=record,
                request_id="first-token-test",
                prompt_token_ids=list(range(512)),
                sem=asyncio.Semaphore(1),
                first_token_event=event,
            ))
            await asyncio.wait_for(event.wait(), timeout=5)
            assert not task.done()
            result = await task
        assert result.metric.error is None
        assert len(result.token_times_s) == 32
        assert list(result.token_times_s) == sorted(result.token_times_s)

    asyncio.run(exercise())


def test_prefix_cache_hits_on_repeat(run_engine):
    engine = make_engine()
    url = run_engine(engine)
    prompt = list(range(2048))  # 4 blocks of 512

    first = stream_completion(url, prompt, max_tokens=8)
    assert first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

    second = stream_completion(url, prompt, max_tokens=8)
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] == 2048

    # Shared prefix, fresh tail -> partial hit on the shared blocks only.
    third = stream_completion(url, prompt[:1024] + list(range(9000, 10024)),
                              max_tokens=8)
    assert third["usage"]["prompt_tokens_details"]["cached_tokens"] == 1024


def test_prefill_latency_scales_with_uncached_tokens(run_engine):
    engine = make_engine(prefill_tokens_per_s=10_000.0, decode_tps=100_000.0)
    url = run_engine(engine)
    prompt = list(range(4096))  # cold: ~0.41s prefill
    cold = stream_completion(url, prompt, max_tokens=4)
    warm = stream_completion(url, prompt, max_tokens=4)
    assert cold["ttft"] > 0.3
    assert warm["ttft"] < 0.15  # fully cached -> no prefill sleep


def test_metrics_counters(run_engine):
    engine = make_engine()
    url = run_engine(engine)
    prompt = list(range(1024))  # 2 blocks
    stream_completion(url, prompt, max_tokens=4)
    stream_completion(url, prompt, max_tokens=4)

    metrics = httpx.get(f"{url}/metrics", trust_env=False).text
    values = {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
              for line in metrics.splitlines() if line}
    assert values["vllm:prefix_cache_queries_total"] == 2048.0
    assert values["vllm:prefix_cache_hits_total"] == 1024.0


def test_publishes_engine_state(redis_url, state_store, run_engine):
    engine = make_engine(redis_url=redis_url,
                         prefill_tokens_per_s=100_000.0, decode_tps=500.0)
    url = run_engine(engine)

    # Initial idle state is published immediately at startup so schedulers
    # with require_engine_state=True see the engine before the first request.
    initial = state_store.read_fresh()
    assert "mock_0" in initial
    assert initial["mock_0"].num_running == 0

    out = stream_completion(url, list(range(1024)), max_tokens=64)
    assert len(out["token_ids"]) == 64

    seen = state_store.read_fresh()
    assert "mock_0" in seen
    final = seen["mock_0"]
    assert final.num_running == 0  # request finished, final publish forced
    assert final.gpu_blocks_total == 40_960
    assert final.gpu_kv_used_frac > 0  # blocks were inserted


def test_fail_before_first_token(run_engine):
    engine = make_engine()
    url = run_engine(engine)
    engine.fail_before_first_token = 1

    resp = httpx.post(f"{url}/v1/completions", json={
        "model": "mock", "prompt": [1, 2, 3], "max_tokens": 2, "stream": True,
    }, timeout=10, trust_env=False)
    assert resp.status_code == 503

    out = stream_completion(url, list(range(512)), max_tokens=2)
    assert len(out["token_ids"]) == 2
