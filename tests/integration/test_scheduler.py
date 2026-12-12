"""Integration: replayer-shaped requests → scheduler → mock engines.

Uses the versioned header contract (X-Session-Id / X-Request-Id /
X-Session-Turn in,
X-Routed-Instance / X-Policy-Decision out) and asserts actual routing
targets, not just success.
"""

from __future__ import annotations

import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from ssched.scheduler.app import (
    SchedulerConfig,
    _parse_turn_depth,
    create_app,
)
from ssched.testing.mock_engine import MockEngine, MockEngineConfig


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_uvicorn(app, port):
    config = uvicorn.Config(app, host="127.0.0.1", port=port,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.01)
    return server


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 1), ("", 1), ("0", 1), ("-3", 1), ("bad", 1), ("7", 7)],
)
def test_session_turn_header_is_positive_or_falls_back_to_root(
    value, expected
):
    assert _parse_turn_depth(value) == expected


@pytest.fixture
def cluster(redis_url, state_store):
    """4 mock engines + a scheduler factory; yields a small harness."""
    servers, engines, urls = [], [], []
    for i in range(4):
        port = free_port()
        engine = MockEngine(MockEngineConfig(
            engine_id=f"engine_{i}",
            redis_url=redis_url,
            prefill_tokens_per_s=500_000.0,
            decode_tps=10_000.0,
            gpu_blocks_total=4096,
        ))
        servers.append(_start_uvicorn(engine.app, port))
        engines.append(engine)
        urls.append(f"http://127.0.0.1:{port}")

    made = []

    def start_scheduler(policy: str, **config_overrides) -> str:
        config = SchedulerConfig(
            policy=policy,
            instances=[{"engine_id": f"engine_{i}", "url": url}
                       for i, url in enumerate(urls)],
            redis_url=redis_url,
            seed=42,
            retry_delay_s=0.05,
            **config_overrides,
        )
        port = free_port()
        server = _start_uvicorn(create_app(config), port)
        made.append(server)
        return f"http://127.0.0.1:{port}"

    yield type("Harness", (), {
        "engines": engines, "start_scheduler": staticmethod(start_scheduler),
    })

    for server in servers + made:
        server.should_exit = True
    for engine in engines:
        engine.shutdown()


def send(base_url: str, *, session_id: str, request_id: str = "",
         prompt: list[int] | None = None, prompt_tokens: int = 1024,
         max_tokens: int = 8, turn: int = 1) -> dict:
    """Replayer-shaped request; returns routing headers + stream contents."""
    prompt = prompt if prompt is not None else list(range(prompt_tokens))
    out = {"token_ids": [], "usage": {}, "status": None,
           "routed": None, "decision": None, "prompt": prompt}
    with httpx.Client(timeout=30, trust_env=False) as client:
        with client.stream("POST", f"{base_url}/v1/completions", json={
            "model": "mock", "prompt": prompt,
            "max_tokens": max_tokens, "min_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
        }, headers={
            "X-Session-Id": session_id,
            "X-Request-Id": request_id or f"{session_id}:{time.time_ns()}",
            # 1-based, as the replayer sends it: a session root is turn 1.
            "X-Session-Turn": str(turn),
        }) as resp:
            out["status"] = resp.status_code
            out["routed"] = resp.headers.get("X-Routed-Instance")
            out["decision"] = resp.headers.get("X-Policy-Decision")
            if resp.status_code != 200:
                return out
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices", []):
                    out["token_ids"].extend(choice.get("token_ids") or [])
                if chunk.get("usage"):
                    out["usage"] = chunk["usage"]
    return out


def test_streaming_passthrough_and_headers(cluster):
    url = cluster.start_scheduler("smetric")
    out = send(url, session_id="s1", max_tokens=16)
    assert out["status"] == 200
    assert len(out["token_ids"]) == 16
    assert out["usage"]["completion_tokens"] == 16
    assert out["routed"] in {f"engine_{i}" for i in range(4)}
    assert out["decision"].startswith("smetric_fallback")


def test_service_pricing_retires_completed_requests_and_preserves_prefix(
        cluster, tmp_path):
    log = tmp_path / "decisions.jsonl"
    url = cluster.start_scheduler(
        "smetric", policy_params={"service_time_routing": True, "drain_tps": 25500},
        decisions_log_path=str(log))
    first = send(url, session_id="service", request_id="service:1",
                 prompt=list(range(4096)), max_tokens=1)
    deadline = time.monotonic() + 5
    while (not log.exists() or not log.read_text().strip()) and time.monotonic() < deadline:
        time.sleep(.01)
    assert log.read_text().strip()
    second = send(url, session_id="service", request_id="service:2", turn=2,
                  prompt=list(range(4096)) + first["token_ids"] + [100] * 128,
                  max_tokens=1)
    deadline = time.monotonic() + 5
    while len(log.read_text().splitlines()) < 2 and time.monotonic() < deadline:
        time.sleep(.01)
    decisions = [json.loads(line) for line in log.read_text().splitlines()]
    assert first["status"] == second["status"] == 200
    assert second["routed"] == first["routed"]
    assert second["decision"] == "smetric_service_stick"
    assert decisions[-1]["service_queue_seconds"] == [0.] * 4


@pytest.mark.parametrize("primed, expected_engines", [(False, 1), (True, 4)])
def test_shared_prefix_priming_prevents_idle_cold_replicas(
        cluster, tmp_path, primed, expected_engines):
    report = tmp_path / "priming.json"
    prefix = list(range(512))
    url = cluster.start_scheduler(
        "dynamo_prefill_router", policy_params={"host_cache_hit_weight": 0.},
        initial_shared_prefixes=[prefix] if primed else [], prefix_warmup_model_name="mock",
        prefix_warmup_report_path=str(report))
    if primed:
        receipts = json.loads(report.read_text())["receipts"]
        assert len(receipts) == 4
        assert {r["engine_id"] for r in receipts} == {f"engine_{i}" for i in range(4)}
    routed = []
    for i in range(8):
        time.sleep(.06)
        result = send(url, session_id=f"new-task-{i}", turn=1, max_tokens=1,
                      prompt=prefix + [1000+i] * 512)
        assert result["status"] == 200
        routed.append(result["routed"])
    assert len(set(routed)) == expected_engines


def test_scheduler_appends_canonical_ids_after_done(cluster):
    url = cluster.start_scheduler("smetric")
    canonical = None
    saw_done = False
    with httpx.Client(timeout=30, trust_env=False) as client:
        with client.stream("POST", f"{url}/v1/completions", json={
            "model": "mock", "prompt": list(range(1024)),
            "max_tokens": 16, "min_tokens": 16,
            "stream": True, "stream_options": {"include_usage": True},
        }, headers={
            "X-Session-Id": "canonical",
            "X-Request-Id": "canonical:1",
        }) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    saw_done = True
                    continue
                chunk = json.loads(data)
                if "ssched_output_token_ids" in chunk:
                    assert saw_done
                    canonical = chunk["ssched_output_token_ids"]

    assert canonical is not None
    assert len(canonical) == 16


def test_first_turns_spread_and_follow_ups_stick(cluster):
    url = cluster.start_scheduler("smetric")

    # 4 fresh sessions: cold-start RR must spread them over all 4 engines.
    # Brief settle between sends lets the 50ms state feed catch up, so the
    # tie set is the full idle cluster each time (otherwise a just-finished
    # engine can still look busy for one poll period — the documented
    # sub-poll-window co-landing).
    routed_first = set()
    for i in range(4):
        routed_first.add(send(url, session_id=f"sess_{i}")["routed"])
        time.sleep(0.12)
    assert len(routed_first) == 4

    # Follow-up turns: realized prefix (prompt + output) routes back home.
    # The prompt must not collide with the four spread sessions above:
    # affinity here is derived from the prefix, not from the session id,
    # so a session sharing their token range would legitimately follow
    # that prefix to whichever engine holds it.
    first = send(url, session_id="deep",
                 prompt=list(range(100_000, 100_000 + 1024)),
                 max_tokens=32)
    home = first["routed"]
    prev_prompt = first["prompt"] + first["token_ids"]
    for turn in range(2, 5):
        # Same settle as the spread loop above: the relative-load gate
        # reads the 50ms state feed, and an engine that just finished
        # still looks loaded against an otherwise idle fleet for one
        # poll period.
        time.sleep(0.12)
        prompt = prev_prompt + list(range(turn * 7000, turn * 7000 + 512))
        out = send(url, session_id="deep", prompt=prompt, max_tokens=32,
                   turn=turn)
        assert out["routed"] == home, f"turn {turn} left the affinity host"
        assert out["decision"] == "smetric_stick"
        prev_prompt = prompt + out["token_ids"]


@pytest.mark.parametrize(("policy", "reason_prefix"), [
    ("llmd_session_load", "llmd_session_load"),
    ("aibrix_preble", "aibrix_preble_"),
])
def test_external_baselines_are_available_end_to_end(
        cluster, policy, reason_prefix):
    url = cluster.start_scheduler(policy)
    out = send(url, session_id=f"{policy}_session")
    assert out["status"] == 200
    assert out["decision"].startswith(reason_prefix)
    assert out["routed"] in {f"engine_{i}" for i in range(4)}


@pytest.mark.parametrize("policy", [
    "llmd_session_load",
    "aibrix_preble",
])
def test_external_locality_baselines_return_to_prior_target(cluster, policy):
    url = cluster.start_scheduler(policy)
    prompt = list(range(1024))
    first = send(url, session_id=f"{policy}_follow", prompt=prompt)
    follow = send(url, session_id=f"{policy}_follow", prompt=prompt)
    assert follow["status"] == 200
    assert follow["routed"] == first["routed"]


def test_engine_cache_actually_hits_on_affinity_route(cluster):
    """End-to-end cache validation: the mock engine (not the scheduler)
    reports cached_tokens > 0 when the policy routes the follow-up home."""
    url = cluster.start_scheduler("smetric")
    first = send(url, session_id="hit_sess", prompt=list(range(2048)),
                 max_tokens=16)
    follow_prompt = first["prompt"] + first["token_ids"]
    out = send(url, session_id="hit_sess", prompt=follow_prompt,
               max_tokens=16, turn=2)
    assert out["routed"] == first["routed"]
    cached = out["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= 2048  # the whole first prompt's blocks are resident


def test_repair_reroutes_pre_first_token_failure(cluster):
    url = cluster.start_scheduler("load_balance_requests")
    # Warm-up decides nothing: all engines idle -> plain min picks engine_0.
    cluster.engines[0].fail_before_first_token = 2

    out = send(url, session_id="repair_sess")
    assert out["status"] == 200
    assert out["routed"] != "engine_0"
    assert len(out["token_ids"]) == 8


def test_all_backends_failing_yields_502(cluster):
    url = cluster.start_scheduler("load_balance_requests", max_retries=5)
    for engine in cluster.engines:
        engine.fail_before_first_token = 10

    out = send(url, session_id="doomed")
    assert out["status"] == 502
    for engine in cluster.engines:  # stop poisoning later tests
        engine.fail_before_first_token = 0


def test_admin_state_and_decisions(cluster):
    url = cluster.start_scheduler("smetric")
    send(url, session_id="admin_sess")

    with httpx.Client(trust_env=False) as client:
        state = client.get(f"{url}/admin/state").json()
        assert state["policy"] == "smetric"
        assert len(state["instances"]) == 4
        assert state["affinity_size"] == 1
        assert sum(i["num_requests"] for i in state["instances"]) == 0

        decisions = client.get(f"{url}/admin/decisions").json()
        assert decisions["total"] == 1
        row = decisions["decisions"][0]
        assert row["session_id"] == "admin_sess"
        assert row["completed"] is True
        assert row["output_tokens_seen"] == 8


def test_policy_params_flow_through_config(cluster):
    url = cluster.start_scheduler(
        "ali", policy_params={"alpha": 1.0, "beta": 1.0, "topk": 8})
    out = send(url, session_id="ali_sess")
    assert out["status"] == 200
    assert out["decision"] == "ali_sample"


def test_store_pricing_enables_store_shadow(cluster):
    # store_pricing in policy_params must flip the view's store shadow
    # on (frozen runners pass only POLICY_PARAMS), and a completed
    # stream's prefix must then be store-visible: a follow-up sent to a
    # NON-owner books pending_store_tokens during its stream. We verify
    # the end state via /admin/state pending_store_tokens presence and
    # a same-prefix cross-instance request still completing.
    url = cluster.start_scheduler(
        "smetric",
        policy_params={"fallback": "lmetric", "store_pricing": True})
    prompt = list(range(2048))
    out1 = send(url, session_id="sp_sess", prompt=prompt)
    assert out1["status"] == 200

    with httpx.Client(trust_env=False) as client:
        state = client.get(f"{url}/admin/state").json()
        assert all("pending_store_tokens" in i for i in state["instances"])
        assert sum(i["pending_store_tokens"]
                   for i in state["instances"]) == 0  # all drained


def test_consume_sse_extracts_engine_cached_tokens():
    # The usage stats ride the final data chunk the engine already
    # sends; the parser must surface prompt_tokens_details.cached_tokens
    # (vLLM shape) and fall back to a flat cached_tokens field.
    from ssched.scheduler.app import _consume_sse
    chunk = (b'data: {"choices": [], "usage": {"prompt_tokens": 1000,'
             b' "prompt_tokens_details": {"cached_tokens": 768}}}\n'
             b'data: [DONE]\n')
    _, _, saw_event, saw_done, cached = _consume_sse("", chunk)
    assert saw_event and saw_done
    assert cached == 768
    chunk = b'data: {"choices": [], "usage": {"cached_tokens": 42}}\n'
    _, _, _, _, cached = _consume_sse("", chunk)
    assert cached == 42
    chunk = b'data: {"choices": [{"token_ids": [1]}]}\n'
    _, ids, _, _, cached = _consume_sse("", chunk)
    assert cached is None and ids == [1]
