"""EngineState v3 contract: round-trip, version check, staleness."""

import json

import pytest

from ssched.state.schema import (
    DEFAULT_MAX_AGE_S,
    SCHEMA_VERSION,
    EngineState,
    EngineStateSchemaError,
)


def make_state(**overrides) -> EngineState:
    base = dict(
        engine_id="engine_0",
        ts=1000.0,
        num_running=4,
        num_waiting=2,
        gpu_blocks_total=40960,
        gpu_blocks_free=1024,
        gpu_kv_used_frac=0.975,
        pending_prefill_tokens=8192,
        ongoing_decode_tokens=2048,
        num_prefilling=1,
        max_prefill_remaining=4096,
        decode_active_requests=3,
        decode_service_active_gap_max_s=0.12,
        decode_service_gap_ema_s=0.05,
        decode_service_gap_max_s=0.30,
    )
    base.update(overrides)
    return EngineState(**base)


def test_round_trip():
    state = make_state()
    assert EngineState.from_json(state.to_json()) == state
    # bytes input (redis returns bytes)
    assert EngineState.from_json(state.to_json().encode()) == state


def test_json_carries_schema_version():
    payload = json.loads(make_state().to_json())
    assert payload["schema_version"] == SCHEMA_VERSION


def test_version_mismatch_rejected():
    payload = json.loads(make_state().to_json())
    payload["schema_version"] = 2
    with pytest.raises(EngineStateSchemaError):
        EngineState.from_json(json.dumps(payload))
    payload.pop("schema_version")
    with pytest.raises(EngineStateSchemaError):
        EngineState.from_json(json.dumps(payload))


def test_unknown_field_rejected():
    payload = json.loads(make_state().to_json())
    payload["surprise"] = 1
    with pytest.raises(EngineStateSchemaError):
        EngineState.from_json(json.dumps(payload))


def test_invalid_json_rejected():
    with pytest.raises(EngineStateSchemaError):
        EngineState.from_json("{not json")


def test_optional_decode_fields_default():
    payload = json.loads(make_state().to_json())
    for key in ("decode_active_requests", "decode_service_active_gap_max_s",
                "decode_service_gap_ema_s", "decode_service_gap_max_s"):
        payload.pop(key)
    state = EngineState.from_json(json.dumps(payload))
    assert state.decode_active_requests == 0
    assert state.decode_service_gap_max_s == 0.0


def test_staleness():
    state = make_state(ts=1000.0)
    assert state.age_s(now=1001.0) == 1.0
    assert not state.is_stale(now=1000.0 + DEFAULT_MAX_AGE_S)
    assert state.is_stale(now=1000.0 + DEFAULT_MAX_AGE_S + 0.01)
    assert state.redis_key() == "engine_state:engine_0"
