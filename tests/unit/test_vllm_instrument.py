"""Check the patch inventory and execute the shipped engine-state publisher."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from ssched.instances.patcher import PATCHES_ROOT, load_manifest, series_dir
from ssched.state.schema import EngineState

VLLM_PIN = "0.18.1"


def test_series_matches_manifest_hashes():
    manifest = load_manifest(VLLM_PIN)
    assert manifest["vllm_version"] == VLLM_PIN
    assert len(manifest["files"]) == 9
    names = [p["name"] for p in manifest["patches"]]
    assert names == sorted(names) and len(names) == 3
    for entry in manifest["patches"]:
        digest = hashlib.sha256(
            (series_dir(VLLM_PIN) / entry["name"]).read_bytes()).hexdigest()
        assert digest == entry["sha256"], entry["name"]


def test_engine_pyproject_pins_match_series():
    pyproject = (Path(__file__).parents[2] / "engine"
                 / "pyproject.toml").read_text()
    m = re.search(r'vllm==([\d.]+[^\s"\']*)', pyproject)
    assert m and m.group(1) == VLLM_PIN
    assert (PATCHES_ROOT / f"vllm-{m.group(1)}").is_dir()


class _Pool:
    num_gpu_blocks = 100

    def get_num_free_blocks(self):
        return 40


class _KVM:
    block_pool = _Pool()


class _Req:
    def __init__(self, rid, prompt, computed, total):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_computed_tokens = computed
        self.num_tokens = total


class _FakeScheduler:
    kv_cache_manager = _KVM()

    def __init__(self):
        self.running = [
            _Req("r_prefill", 1000, 200, 1000),   # still prefilling: 800 left
            _Req("r_decode", 500, 500, 620),      # decoding, 620 tokens held
        ]
        self.waiting = [_Req("r_wait", 300, 0, 300)]


def _exec_injected_header() -> dict:
    ns: dict = {}
    patch = (series_dir(VLLM_PIN) / "0002-engine-state-publisher.patch").read_text()
    lines = patch.splitlines()
    payload = lines[lines.index("+# SSCHED_ES_START") + 1:lines.index("+# SSCHED_ES_END")]
    exec("\n".join(line[1:] for line in payload), ns)
    return ns


def test_injected_snapshot_matches_engine_state_v3(monkeypatch):
    monkeypatch.setenv("SSCHED_ENGINE_ID", "engine_7")
    ns = _exec_injected_header()
    # Re-exec so the env var is read at module "import" time.
    ns = _exec_injected_header()

    snapshot = ns["_es_snapshot"](_FakeScheduler())
    state = EngineState.from_json(json.dumps(snapshot))  # strict parse

    assert state.engine_id == "engine_7"
    assert state.num_running == 2
    assert state.num_waiting == 1
    assert state.gpu_blocks_total == 100
    assert state.gpu_blocks_free == 40
    assert state.gpu_kv_used_frac == 0.6
    assert state.pending_prefill_tokens == 800 + 300  # running + waiting
    assert state.ongoing_decode_tokens == 620
    assert state.num_prefilling == 1
    assert state.max_prefill_remaining == 800
    assert state.decode_active_requests == 1
    assert state.kvstore_read_bytes_total == 0


def test_scheduled_prefill_remains_prefill_until_gpu_output_returns():
    from types import SimpleNamespace

    ns = _exec_injected_header()
    sched = _FakeScheduler()
    request = _Req("r", 1000, 1000, 1000)
    request.num_output_tokens = 0
    sched.running = [request]
    sched.waiting = []
    ns["_es_note_decode"](sched, 1., {"r":800}, [], [])
    snapshot = ns["_es_snapshot"](sched)
    assert snapshot["pending_prefill_tokens"] == 800
    assert snapshot["num_prefilling"] == 1
    assert snapshot["ongoing_decode_tokens"] == 0
    assert snapshot["decode_active_requests"] == 0

    def update(output, result):
        request.num_output_tokens = 1
        request.num_tokens = 1001
        return result

    wrapped = ns["_es_output_hook"](sched, update)
    assert wrapped(SimpleNamespace(num_scheduled_tokens={"r":800}), "done") == "done"
    snapshot = ns["_es_snapshot"](sched)
    assert snapshot["pending_prefill_tokens"] == 0
    assert snapshot["ongoing_decode_tokens"] == 1001
    assert ns["_es_inflight"](sched) == {}
    request.max_tokens = 1
    assert ns["_es_snapshot"](sched)["ongoing_decode_tokens"] == 0


def test_async_prefill_steps_are_reconciled_individually():
    from types import SimpleNamespace

    ns = _exec_injected_header()
    sched = _FakeScheduler()
    req = _Req("r",1000,1000,1000)
    req.num_output_tokens = 0
    sched.running, sched.waiting = [req], []
    ns["_es_note_decode"](sched,1.,{"r":400},[],[])
    ns["_es_note_decode"](sched,2.,{"r":400},[],[])
    wrapped=ns["_es_output_hook"](sched,lambda output: None)
    wrapped(SimpleNamespace(num_scheduled_tokens={"r":400}))
    state=ns["_es_snapshot"](sched)
    assert state["pending_prefill_tokens"] == 400
    assert state["ongoing_decode_tokens"] == 0


def test_kv_bytes_per_token_derived_from_engine_config():
    ns = _exec_injected_header()

    class _Spec:
        block_size = 16
        page_size_bytes = 32_768  # per 16-token block per layer -> 2 KiB/tok

    class _Group:
        layer_names = [f"layer_{i}" for i in range(48)]
        kv_cache_spec = _Spec()

    class _Config:
        kv_cache_groups = [_Group()]

    sched = _FakeScheduler()
    sched.kv_cache_config = _Config()
    assert ns["_es_kv_bytes_per_token"](sched) == 48 * 2048  # 96 KiB
    # Cached on the scheduler after first derivation.
    assert sched._es_kv_bpt == 98_304


def test_kv_bytes_per_token_env_override(monkeypatch):
    monkeypatch.setenv("SSCHED_KV_BYTES_PER_TOKEN", "12345")
    ns = _exec_injected_header()
    assert ns["_es_kv_bytes_per_token"](_FakeScheduler()) == 12345


def test_injected_kvstore_read_accounting():
    ns = _exec_injected_header()
    sched = _FakeScheduler()
    sched.requests = {}

    class _NewReq:
        def __init__(self, rid, ext):
            self.request_id = rid
            self.num_external_computed_tokens = ext

    # Two admissions with store hits: 512 + 1024 external tokens.
    ns["_es_note_decode"](sched, 1.0, {}, [_NewReq("a", 512)], [])
    ns["_es_note_decode"](sched, 2.0, {}, [_NewReq("b", 1024)], [])
    snapshot = ns["_es_snapshot"](sched)
    state = EngineState.from_json(json.dumps(snapshot))
    assert state.kvstore_read_bytes_total == (512 + 1024) * 98_304
    assert state.kvstore_write_bytes_total == 0  # store-side patch pending


def test_injected_decode_gap_tracking():
    ns = _exec_injected_header()
    sched = _FakeScheduler()

    class _R:
        def __init__(self, rid):
            self.request_id = rid

    # Two decode steps 0.1s apart for r_decode (1 token each, not new).
    ns["_es_note_decode"](sched, 10.0, {"r_decode": 1}, [], [])
    ns["_es_note_decode"](sched, 10.1, {"r_decode": 1}, [], [])
    snapshot = ns["_es_snapshot"](sched)
    state = EngineState.from_json(json.dumps(snapshot))
    assert state.decode_service_gap_max_s == pytest.approx(0.1)
    assert state.decode_service_gap_ema_s > 0
