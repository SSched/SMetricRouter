import asyncio
import json
from contextlib import suppress

import httpx
import pytest

from ssched.replayer.metrics import IncrementalMetricSink
from ssched.replayer.replay import (
    ReplayConfig,
    _run_session,
    _SessionState,
    dispatch_request,
)
from ssched.trace.schema import TraceRecord


def test_dispatch_recovers_scheduler_canonical_output_ids(tmp_path):
    observed_headers = {}
    chunks = [
        {"choices": [{"text": "ab", "token_ids": [11, 12],
                       "finish_reason": "length"}]},
        {"choices": [], "usage": {"completion_tokens": 3}},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    body += "data: [DONE]\n\n"
    body += "data: {\"ssched_output_token_ids\":[11,12,13]}\n\n"

    def handler(request):
        observed_headers.update(request.headers)
        return httpx.Response(
            200,
            content=body.encode(),
            headers={"X-Routed-Instance": "engine_0",
                     "X-Policy-Decision": "affinity"},
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await dispatch_request(
                client=client,
                config=ReplayConfig(
                    trace_path=tmp_path / "trace.jsonl",
                    output_path=tmp_path / "requests.jsonl",
                    endpoint_url="http://scheduler",
                ),
                rec=TraceRecord(
                    chat_id=1, parent_chat_id=-1, timestamp=0,
                    input_length=3, output_length=3, type="coder", turn=7,
                    hash_ids=(), session_id="s1",
                ),
                request_id="r1",
                prompt_token_ids=[1, 2, 3],
                sem=asyncio.Semaphore(1),
            )

    result = asyncio.run(run())
    assert result.output_token_ids == [11, 12, 13]
    assert result.metric.actual_output_tokens == 3
    assert result.metric.error is None
    assert observed_headers["x-session-turn"] == "7"


def test_dispatch_start_is_durable_before_wait_and_survives_cancel(tmp_path):
    """A max-duration cancellation cannot erase an offered request."""

    async def run():
        started_sink = IncrementalMetricSink(
            tmp_path / "requests.starts.jsonl")
        try:
            transport = httpx.MockTransport(
                lambda _request: httpx.Response(500))
            async with httpx.AsyncClient(transport=transport) as client:
                task = asyncio.create_task(dispatch_request(
                    client=client,
                    config=ReplayConfig(
                        trace_path=tmp_path / "trace.jsonl",
                        output_path=tmp_path / "requests.jsonl",
                        endpoint_url="http://scheduler",
                    ),
                    rec=TraceRecord(
                        chat_id=1, parent_chat_id=-1, timestamp=0,
                        input_length=3, output_length=1, type="coder",
                        turn=1, hash_ids=(), session_id="s1",
                    ),
                    request_id="r-cancelled",
                    prompt_token_ids=[1, 2, 3],
                    # Keep the request after its durable start record but
                    # before transport, exactly like a cutoff under backlog.
                    sem=asyncio.Semaphore(0),
                    started_sink=started_sink,
                ))
                for _ in range(100):
                    await asyncio.sleep(0)
                    if (tmp_path / "requests.starts.jsonl").stat().st_size:
                        break
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        finally:
            started_sink.close()

    asyncio.run(run())
    rows = [json.loads(line) for line in
            (tmp_path / "requests.starts.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["request_id"] == "r-cancelled"
    assert rows[0]["t_dispatch_unix"] is not None
    assert rows[0]["error"] == "awaiting_terminal_record"


@pytest.mark.parametrize("prefill_only", [False, True])
def test_max_model_len_filter_skips_overlong_turn(tmp_path, prefill_only):
    """Turns whose prompt + requested output exceed the filter are recorded
    as overlong_skipped without a dispatch; shorter turns still run."""
    dispatched = []
    chunks = [
        {"choices": [{"text": "a", "token_ids": [11],
                      "finish_reason": "length"}]},
        {"choices": [], "usage": {"completion_tokens": 1}},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    body += "data: [DONE]\n\n"

    def handler(request):
        dispatched.append(json.loads(request.content))
        return httpx.Response(200, content=body.encode())

    overlong = TraceRecord(
        chat_id=1, parent_chat_id=-1, timestamp=0,
        input_length=1000, output_length=200, type="coder", turn=1,
        hash_ids=(), session_id="s1",
    )
    short = TraceRecord(
        chat_id=2, parent_chat_id=1, timestamp=1,
        input_length=100, output_length=1, type="coder", turn=2,
        hash_ids=(), session_id="s1", time_to_parent_chat=0.0,
    )

    async def run():
        sink = IncrementalMetricSink(tmp_path / "requests.jsonl")
        try:
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                state = _SessionState(
                    session_id="s1", turns=[overlong, short])
                return await _run_session(
                    state=state,
                    request_ids={1: "r1", 2: "r2"},
                    config=ReplayConfig(
                        trace_path=tmp_path / "trace.jsonl",
                        output_path=tmp_path / "requests.jsonl",
                        endpoint_url="http://scheduler",
                        max_model_len_filter=1100,
                        prefill_only=prefill_only,
                    ),
                    client=client,
                    request_sem=asyncio.Semaphore(1),
                    earliest_ts=0.0,
                    sweep_start=__import__("time").perf_counter(),
                    sink=sink,
                )
        finally:
            sink.close()

    metrics = asyncio.run(run())
    expected = [None, None] if prefill_only else ["overlong_skipped", None]
    assert [m.error for m in metrics] == expected
    assert metrics[0].effective_input_length == 1000
    assert len(dispatched) == (2 if prefill_only else 1)
    lines = [json.loads(x) for x in
             (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert [x["error"] for x in lines] == expected


def test_replay_cutoff_distinguishes_offered_from_future_turns(tmp_path, monkeypatch):
    import ssched.replayer.replay as replay_module

    trace = tmp_path / "trace.jsonl"
    records = [TraceRecord(
        chat_id=i, parent_chat_id=i-1 if i > 1 else -1, timestamp=i-1,
        input_length=3, output_length=1, type="coder", turn=i,
        hash_ids=(), session_id="s", time_to_parent_chat=0.) for i in (1, 2)]
    trace.write_text("\n".join(r.to_line() for r in records))

    async def blocked_dispatch(**kw):
        await kw["started_sink"].append(replay_module._dispatch_started_metric(
            kw["rec"], kw["request_id"], effective_input_length=3,
            endpoint_url="http://scheduler", t_dispatch_unix=123.,
            request_timeout_s=600.))
        await asyncio.Event().wait()

    monkeypatch.setattr(replay_module, "dispatch_request", blocked_dispatch)
    rows = asyncio.run(replay_module.replay_trace(ReplayConfig(
        trace_path=trace, output_path=tmp_path / "requests.jsonl",
        endpoint_url="http://scheduler", max_duration_s=.02)))
    assert [r.error for r in rows] == ["replay_cancelled", "deadline_skipped"]
    assert rows[0].t_dispatch_unix == 123.
    assert rows[1].t_dispatch_unix is None
