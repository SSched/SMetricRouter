"""RequestMetrics contract: round-trip including new routing fields."""

from ssched.replayer.metrics import RequestMetrics


def make_metric(**overrides) -> RequestMetrics:
    base = dict(
        request_id="42:2:110:9",
        session_id="42",
        turn_id=2,
        trace_timestamp_s=12.5,
        input_length=2048,
        output_length=256,
        request_type="tool",
        effective_input_length=2048,
        cached_tokens=1024,
        external_cached_tokens=512,
        latency_s=3.21,
        ttft_s=0.85,
        tpot_s=0.011,
        actual_output_tokens=256,
        requested_output_tokens=256,
        finish_reason="length",
        error=None,
        t_dispatch_unix=1700000000.0,
        t_first_token_unix=1700000000.85,
        t_finish_unix=1700000003.21,
        endpoint_url="http://localhost:9300",
        request_timeout_s=600.0,
        request_deadline_unix=1700000600.0,
        trace_hash_ids=(1000, 2, 3, 4),
        routed_instance="engine_3",
        policy_decision="affinity",
    )
    base.update(overrides)
    return RequestMetrics(**base)


def test_round_trip():
    metric = make_metric()
    assert RequestMetrics.from_line(metric.to_line()) == metric


def test_hash_ids_serialize_as_list():
    row = make_metric().to_dict()
    assert row["trace_hash_ids"] == [1000, 2, 3, 4]


def test_failure_row_round_trip():
    metric = make_metric(
        latency_s=None, ttft_s=None, tpot_s=None, actual_output_tokens=None,
        finish_reason=None, error="deadline_skipped",
        routed_instance=None, policy_decision=None, trace_hash_ids=(),
    )
    restored = RequestMetrics.from_line(metric.to_line())
    assert restored == metric
    assert restored.trace_hash_ids == ()
