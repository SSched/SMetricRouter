"""State plane: publisher → Redis → store, TTL, throttle, heartbeat."""

import threading
import time

from ssched.state.publisher import EngineStatePublisher
from ssched.state.schema import EngineState


def make_state(engine_id: str = "engine_0", **overrides) -> EngineState:
    base = dict(
        engine_id=engine_id, ts=time.time(),
        num_running=1, num_waiting=0,
        gpu_blocks_total=40960, gpu_blocks_free=40000,
        gpu_kv_used_frac=0.02,
        pending_prefill_tokens=1024, ongoing_decode_tokens=256,
        num_prefilling=1, max_prefill_remaining=1024,
    )
    base.update(overrides)
    return EngineState(**base)


def test_publish_read_roundtrip(redis_url, state_store):
    pub = EngineStatePublisher(redis_url)
    state = make_state()
    assert pub.publish(state, force=True)
    seen = state_store.read_all()
    assert seen == {"engine_0": state}
    pub.stop()


def test_ttl_expiry_removes_dead_engine(redis_url, state_store):
    pub = EngineStatePublisher(redis_url, ttl_s=0.5)
    pub.publish(make_state(), force=True)
    assert "engine_0" in state_store.read_all()
    pub.stop()  # no heartbeat -> key must die with its TTL
    time.sleep(0.7)
    assert state_store.read_all() == {}


def test_throttle(redis_url, state_store):
    pub = EngineStatePublisher(redis_url, period_ms=100)
    assert pub.publish(make_state(), force=True)
    assert not pub.publish(make_state())  # within the window
    time.sleep(0.12)
    assert pub.publish(make_state())
    pub.stop()


def test_heartbeat_keeps_idle_engine_alive(redis_url, state_store):
    pub = EngineStatePublisher(redis_url, ttl_s=0.6, heartbeat_period_s=0.2)
    pub.start_heartbeat()
    original = make_state(ts=time.time())
    pub.publish(original, force=True)
    time.sleep(1.0)  # > TTL: only the heartbeat can keep it alive
    seen = state_store.read_all()
    assert "engine_0" in seen
    assert seen["engine_0"].ts > original.ts  # fresh ts, same counters
    assert seen["engine_0"].num_running == original.num_running
    pub.stop()
    time.sleep(0.8)
    assert state_store.read_all() == {}


def test_read_fresh_filters_stale(redis_url, state_store):
    fresh = make_state("engine_fresh", ts=time.time())
    stale = make_state("engine_stale", ts=time.time() - 10.0)
    state_store.write(fresh)
    state_store.write(stale)
    assert set(state_store.read_all()) == {"engine_fresh", "engine_stale"}
    assert set(state_store.read_fresh(max_age_s=2.0)) == {"engine_fresh"}


def test_corrupt_payload_never_poisons_reads(redis_url, state_store):
    state_store.write(make_state())
    raw = state_store._redis
    raw.set("engine_state:corrupt", b"{not json", px=5000)
    raw.set("engine_state:wrong_version",
            b'{"schema_version": 1, "engine_id": "x"}', px=5000)
    assert set(state_store.read_all()) == {"engine_0"}


def test_publisher_survives_redis_outage():
    pub = EngineStatePublisher("redis://127.0.0.1:1/0")  # nothing listens
    assert not pub.publish(make_state(), force=True)
    assert pub.publish_errors == 1
    pub.stop()


def test_eight_engines_reader_freshness(redis_url, state_store):
    """8 publishers stepping at 50ms: reader sees all 8, age well under 2s."""
    stop = threading.Event()

    def engine_loop(engine_id: str):
        pub = EngineStatePublisher(redis_url, period_ms=50)
        while not stop.is_set():
            pub.publish(make_state(engine_id, ts=time.time()))
            time.sleep(0.01)
        pub.stop()

    threads = [threading.Thread(target=engine_loop, args=(f"engine_{i}",))
               for i in range(8)]
    for t in threads:
        t.start()
    try:
        time.sleep(0.3)
        seen = state_store.read_fresh(max_age_s=2.0)
        now = time.time()
        assert len(seen) == 8
        ages = [st.age_s(now) for st in seen.values()]
        assert max(ages) < 0.5, f"reader too stale: {ages}"
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
