"""Unit tests for routing policies — pure logic, no I/O."""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import fields, replace


from ssched.scheduler.core import (
    ClusterSnapshot,
    ClusterView,
    InstanceView,
    RequestContext,
    block_hashes_of,
)
from ssched.scheduler.policy import available, create
from ssched.state.schema import EngineState
from ssched.trace.schema import HASH_BLOCK_TOKENS


def _req(input_length=1024, block_hashes=(1, 2),
         session_id="s1", token_ids=(), turn_depth=1,
         request_id="r1") -> RequestContext:
    return RequestContext(
        request_id=request_id,
        session_id=session_id,
        input_length=input_length,
        block_hashes=tuple(block_hashes),
        token_ids=tuple(token_ids),
        turn_depth=turn_depth,
    )


def _instances(loads: list[int], cache_hits: list[int] | None = None,
               pending_prefill: list[int] | None = None,
               ongoing_tokens: list[int] | None = None) -> list[InstanceView]:
    n = len(loads)
    cache_hits = cache_hits or [0] * n
    pending_prefill = pending_prefill or [0] * n
    ongoing_tokens = ongoing_tokens or [0] * n
    return [
        InstanceView(
            engine_id=f"engine_{i}",
            idx=i,
            cache_hit_tokens=cache_hits[i],
            num_requests=loads[i],
            ongoing_tokens=ongoing_tokens[i],
            pending_prefill_tokens=pending_prefill[i],
        )
        for i in range(n)
    ]


def _snap(instances: list[InstanceView], affinity: int | None = None,
          seed: int = 42) -> ClusterSnapshot:
    counter = itertools.count(1)
    return ClusterSnapshot(
        instances=instances,
        affinity_instance=affinity,
        rng=random.Random(seed),
        next_rr=lambda: next(counter),
    )


def test_registry_matches_paper_cells():
    from pathlib import Path

    import yaml

    configs = Path(__file__).resolve().parents[2] / "artifact" / "configs"
    recipes = yaml.safe_load((configs / "policies.yaml").read_text())
    assert sorted({arm["policy"] for arm in recipes.values()}) == available()


def test_policy_api_excludes_output_length_oracle():
    for schema in (RequestContext, InstanceView, ClusterSnapshot):
        oracle_fields = {
            field.name for field in fields(schema)
            if "output" in field.name
        }
        assert oracle_fields == set()


def test_turn_depth_is_dormant_for_lmetric():
    policy = create("lmetric")
    instances = _instances(
        [2, 4, 1],
        cache_hits=[0, 512, 0],
        pending_prefill=[20_000, 5_000, 40_000],
    )
    root = _req(input_length=30_000, turn_depth=1)
    deep = replace(root, turn_depth=37)
    root_decision = policy.route(root, _snap(instances))
    deep_decision = policy.route(deep, _snap(instances))
    assert deep_decision.instance_idx == root_decision.instance_idx
    assert deep_decision.reason == root_decision.reason


# --- eff_* accessors: conservatively blend Redis and shadow state ---

class TestEffAccessors:
    def test_shadow_used_without_feed(self):
        inst = _instances([3])[0]
        assert inst.eff_num_requests() == 3

    def test_real_state_wins_when_higher(self):
        inst = _instances([3])[0]
        inst.real_state = EngineState(
            engine_id="engine_0", ts=time.time(),
            num_running=7, num_waiting=2,
            gpu_blocks_total=1024, gpu_blocks_free=10,
            gpu_kv_used_frac=0.9,
            pending_prefill_tokens=5000, ongoing_decode_tokens=300,
            num_prefilling=1, max_prefill_remaining=100,
        )
        assert inst.eff_num_requests() == 9
        assert inst.eff_pending_prefill() == 5000
        assert inst.eff_ongoing_decode() == 300
        assert inst.eff_ongoing_tokens() == 5300

    def test_shadow_state_wins_during_admission_gap(self):
        inst = _instances(
            [12], pending_prefill=[8_000], ongoing_tokens=[9_000])[0]
        inst.ongoing_decode_tokens = 1_000
        inst.num_decoding_requests = 12
        inst.real_state = EngineState(
            engine_id="engine_0", ts=time.time(),
            num_running=1, num_waiting=0,
            gpu_blocks_total=1024, gpu_blocks_free=512,
            gpu_kv_used_frac=0.5,
            pending_prefill_tokens=100, ongoing_decode_tokens=200,
            num_prefilling=1, max_prefill_remaining=100,
            decode_active_requests=1,
        )
        assert inst.eff_num_requests() == 12
        assert inst.eff_pending_prefill() == 8_000
        assert inst.eff_ongoing_decode() == 1_000
        assert inst.eff_active_decodes() == 12
        assert inst.eff_ongoing_tokens() == 9_000

    def test_policies_route_on_real_state(self):
        # Shadow says instance 0 is idle; real feed says it's slammed.
        policy = create("load_balance_requests")
        insts = _instances([0, 5])
        insts[0].real_state = EngineState(
            engine_id="engine_0", ts=time.time(),
            num_running=50, num_waiting=0,
            gpu_blocks_total=1024, gpu_blocks_free=10,
            gpu_kv_used_frac=0.9, pending_prefill_tokens=0,
            ongoing_decode_tokens=0, num_prefilling=0,
            max_prefill_remaining=0,
        )
        d = policy.route(_req(), _snap(insts))
        assert d.instance_idx == 1


# --- load_balance_requests ---

class TestLoadBalance:
    def test_requests_routes_to_least_loaded(self):
        d = create("load_balance_requests").route(
            _req(), _snap(_instances([5, 2, 8])))
        assert d.instance_idx == 1

    def test_requests_tie_goes_to_first(self):
        d = create("load_balance_requests").route(
            _req(), _snap(_instances([3, 3, 3])))
        assert d.instance_idx == 0

# --- lmetric ---

class TestLMetric:
    @staticmethod
    def _fresh_state(idx: int, *, requests: int,
                     pending_prefill: int) -> EngineState:
        return EngineState(
            engine_id=f"engine_{idx}", ts=time.time(),
            num_running=requests, num_waiting=0,
            gpu_blocks_total=1024, gpu_blocks_free=512,
            gpu_kv_used_frac=0.5,
            pending_prefill_tokens=pending_prefill,
            ongoing_decode_tokens=0, num_prefilling=0,
            max_prefill_remaining=pending_prefill,
        )

    def test_prefers_cached_instance(self):
        # 0: P=(1024-900)=124, BS=2 -> 248;  1: P=1024, BS=1 -> 1024
        insts = _instances([2, 1], cache_hits=[900, 0])
        d = create("lmetric").route(_req(input_length=1024), _snap(insts))
        assert d.instance_idx == 0

    def test_prefers_less_loaded_when_no_cache(self):
        insts = _instances([5, 2])
        d = create("lmetric").route(_req(input_length=1024), _snap(insts))
        assert d.instance_idx == 1

    def test_idle_instance_wins(self):
        # BS=0 zeroes the product — LMetric's known idle-magnet behavior.
        insts = _instances([0, 3], cache_hits=[0, 512])
        d = create("lmetric").route(_req(input_length=1024), _snap(insts))
        assert d.instance_idx == 0

    def test_pending_prefill_matters(self):
        insts = _instances([2, 3], pending_prefill=[5000, 0])
        d = create("lmetric").route(_req(input_length=1024), _snap(insts))
        assert d.instance_idx == 1

    def test_blends_real_and_shadow_pending_prefill(self):
        insts = _instances([1, 2], pending_prefill=[10_000, 100])
        insts[0].real_state = self._fresh_state(
            0, requests=1, pending_prefill=0)
        insts[1].real_state = self._fresh_state(
            1, requests=2, pending_prefill=100)
        d = create("lmetric").route(
            _req(input_length=1_000), _snap(insts))
        assert d.instance_idx == 1

    def test_blends_real_and_shadow_batch_size(self):
        insts = _instances([10, 1])
        insts[0].real_state = self._fresh_state(
            0, requests=0, pending_prefill=0)
        insts[1].real_state = self._fresh_state(
            1, requests=2, pending_prefill=0)
        d = create("lmetric").route(
            _req(input_length=1_000), _snap(insts))
        assert d.instance_idx == 1

    def test_blend_can_be_disabled_for_causal_ablation(self):
        insts = _instances([10, 1])
        insts[0].real_state = self._fresh_state(
            0, requests=0, pending_prefill=0)
        insts[1].real_state = self._fresh_state(
            1, requests=2, pending_prefill=0)
        d = create("lmetric", blend_state=False).route(
            _req(input_length=1_000), _snap(insts))
        assert d.instance_idx == 0


# --- ali ---

class TestAli:
    def test_defaults_are_the_tuned_set(self):
        policy = create("ali")
        assert (policy.alpha, policy.beta, policy.topk) == (50.0, 20.0, 3)

    def test_params_configurable(self):
        policy = create("ali", alpha=1.0, beta=1.0, topk=8)
        assert (policy.alpha, policy.beta, policy.topk) == (1.0, 1.0, 8)

    def test_deterministic_with_seed(self):
        policy = create("ali")
        insts = _instances([3, 5, 2, 4], cache_hits=[512, 0, 0, 256])
        req = _req(input_length=1024)
        d1 = policy.route(req, _snap(insts, seed=999))
        d2 = policy.route(req, _snap(insts, seed=999))
        assert d1.instance_idx == d2.instance_idx

    def test_favors_full_cache_reuse(self):
        # alpha=50 at 100% reuse dominates: 2^50 vs 2^0.
        policy = create("ali")
        insts = _instances([3, 3, 3], cache_hits=[1024, 0, 0])
        req = _req(input_length=1024)
        counts = [0, 0, 0]
        for seed in range(50):
            counts[policy.route(req, _snap(insts, seed=seed)).instance_idx] += 1
        assert counts[0] == 50

    def test_load_term_blends_real_and_shadow_counts(self):
        insts = _instances([20, 1])
        insts[0].real_state = TestLMetric._fresh_state(
            0, requests=0, pending_prefill=0)
        insts[1].real_state = TestLMetric._fresh_state(
            1, requests=2, pending_prefill=0)
        d = create("ali", alpha=0.0, topk=1).route(
            _req(), _snap(insts))
        assert d.instance_idx == 1

    def test_topk_truncation(self):
        policy = create("ali", topk=2)
        insts = _instances([1, 2, 3, 4])
        req = _req(input_length=1024)
        chosen = {policy.route(req, _snap(insts, seed=s)).instance_idx
                  for s in range(200)}
        assert chosen.issubset({0, 1})


class TestLlmdSessionLoad:
    def test_without_session_prefers_idle_instance(self):
        d = create("llmd_session_load").route(
            _req(), _snap(_instances([5, 0]), affinity=None))
        assert d.instance_idx == 1
        assert d.extra["llmd_active_request_scores"] == [0.0, 1.0]
        assert d.extra["llmd_session_scores"] == [0.0, 0.0]

    def test_session_score_combines_with_active_request_score(self):
        d = create("llmd_session_load").route(
            _req(), _snap(_instances([1, 2]), affinity=1))
        assert d.instance_idx == 1
        assert d.extra["llmd_active_request_scores"] == [0.5, 0.0]
        assert d.extra["llmd_session_scores"] == [0.0, 1.0]

    def test_max_loaded_owner_only_ties_idle_alternative(self):
        # owner total = session 1 + load 0; idle total = session 0 + load 1.
        # The official max-score random tie can therefore spill the session.
        insts = _instances([0, 5])
        chosen = {
            create("llmd_session_load").route(
                _req(), _snap(insts, affinity=1, seed=seed)).instance_idx
            for seed in range(20)
        }
        assert chosen == {0, 1}


class TestAibrixPreble:
    @staticmethod
    def _request(tokens: list[int]) -> RequestContext:
        return _req(input_length=len(tokens), block_hashes=(),
                    token_ids=tokens)

    @staticmethod
    def _state(idx: int, running: int) -> EngineState:
        return EngineState(
            engine_id=f"engine_{idx}", ts=time.time(),
            num_running=running, num_waiting=0,
            gpu_blocks_total=1024, gpu_blocks_free=512,
            gpu_kv_used_frac=0.5, pending_prefill_tokens=0,
            ongoing_decode_tokens=0, num_prefilling=0,
            max_prefill_remaining=0,
        )

    def test_frozen_upstream_defaults(self):
        policy = create("aibrix_preble")
        assert policy.decoding_length == 45
        assert policy.history_window_s == 180.0
        assert policy.radix_ttl_s == 300.0
        assert policy.prefix_threshold == 0.5
        assert policy.load_imbalance_threshold == 8

    def test_cold_cost_path_spreads_unrelated_prefixes(self):
        policy = create("aibrix_preble")
        insts = _instances([0, 0])
        first = policy.route(
            self._request(list(range(100))), _snap(insts))
        second = policy.route(
            self._request(list(range(1000, 1100))), _snap(insts))
        assert first.instance_idx == 0
        assert first.reason == "aibrix_preble_cost"
        assert second.instance_idx == 1
        assert second.reason == "aibrix_preble_cost"

    def test_route_time_prefix_update_enables_longest_prefix_route(self):
        policy = create("aibrix_preble")
        insts = _instances([0, 0])
        policy.route(self._request(list(range(100))), _snap(insts))
        follow = list(range(80)) + list(range(1000, 1020))
        d = policy.route(self._request(follow), _snap(insts))
        assert d.instance_idx == 0
        assert d.reason == "aibrix_preble_prefix"
        assert d.extra["aibrix_preble_match_ratio"] == 0.8

    def test_prefix_threshold_is_strictly_greater_than_half(self):
        policy = create("aibrix_preble")
        insts = _instances([0, 0])
        policy.route(self._request(list(range(100))), _snap(insts))
        half = list(range(50)) + list(range(1000, 1050))
        d = policy.route(self._request(half), _snap(insts))
        assert d.instance_idx == 1
        assert d.reason == "aibrix_preble_cost"
        assert d.extra["aibrix_preble_match_ratio"] == 0.5

    def test_running_request_spread_above_eight_overrides_prefix(self):
        policy = create("aibrix_preble")
        insts = _instances([0, 0])
        policy.route(self._request(list(range(100))), _snap(insts))
        insts[0].real_state = self._state(0, running=9)
        insts[1].real_state = self._state(1, running=0)
        follow = list(range(80)) + list(range(2000, 2020))
        d = policy.route(self._request(follow), _snap(insts))
        assert d.instance_idx == 1
        assert d.extra["aibrix_preble_load_imbalanced"]
        assert d.extra["aibrix_preble_candidate_indices"] == [1]


class TestBlockHashes:
    def test_deterministic_and_prefix_stable(self):
        ids = list(range(HASH_BLOCK_TOKENS * 3))
        h1 = block_hashes_of(ids)
        h2 = block_hashes_of(ids)
        assert h1 == h2 and len(h1) == 3
        # Same prefix, different tail -> shared prefix hashes.
        other = ids[:HASH_BLOCK_TOKENS * 2] + [9] * HASH_BLOCK_TOKENS
        assert block_hashes_of(other)[:2] == h1[:2]
        assert block_hashes_of(other)[2] != h1[2]

    def test_short_prompt_has_no_blocks(self):
        assert block_hashes_of(list(range(100))) == ()
        assert block_hashes_of(None) == ()


class TestClusterView:
    def _view(self, n=2, cap=100) -> ClusterView:
        return ClusterView(
            [{"engine_id": f"e{i}", "url": f"http://e{i}"} for i in range(n)],
            default_cache_capacity_blocks=cap)

    def test_two_phase_reservation(self):
        view = self._view()
        req = _req(input_length=512, block_hashes=())
        res = view.reserve(req, 0)
        snap = view.snapshot(req)
        assert snap.instances[0].num_requests == 1
        assert snap.instances[0].pending_prefill_tokens == 512
        assert snap.instances[0].ongoing_tokens == 512
        assert snap.instances[0].num_decoding_requests == 0
        assert snap.instances[1].num_requests == 0

        view.mark_prefill_done(res)
        snap = view.snapshot(req)
        assert snap.instances[0].pending_prefill_tokens == 0
        assert snap.instances[0].ongoing_decode_tokens == 512
        assert snap.instances[0].ongoing_tokens == 512
        assert snap.instances[0].num_decoding_requests == 1

        view.release(res)
        view.release(res)  # idempotent
        snap = view.snapshot(req)
        assert snap.instances[0].num_requests == 0
        assert snap.instances[0].ongoing_decode_tokens == 0
        assert snap.instances[0].ongoing_tokens == 0
        assert snap.instances[0].num_decoding_requests == 0

    def test_decode_age_is_backward_looking_and_released(
            self, monkeypatch):
        now = [100.0]
        monkeypatch.setattr(
            "ssched.scheduler.core.time.time", lambda: now[0])
        view = self._view(n=1)
        req = _req(input_length=512, block_hashes=())
        res = view.reserve(req, 0)
        view.mark_prefill_done(res)
        assert view.snapshot(req).instances[0].decode_age_s == (0.0,)

        now[0] = 104.5
        assert view.snapshot(req).instances[0].decode_age_s == (4.5,)

        view.release(res)
        assert view.snapshot(req).instances[0].decode_age_s == ()

    def test_full_decode_contract_tracks_elapsed_input_and_progress(
            self, monkeypatch):
        now = [100.0]
        monkeypatch.setattr(
            "ssched.scheduler.core.time.time", lambda: now[0])
        view = self._view(n=1)
        req = _req(input_length=4_096, block_hashes=(), turn_depth=7)
        res = view.reserve(req, 0)
        now[0] = 102.0
        view.mark_prefill_done(res)
        view.note_decode_progress(res, 73)
        now[0] = 105.5
        contract = view.snapshot(req).instances[0].decode_contracts[0]
        assert contract.elapsed_s == 5.5
        assert contract.input_length == 4_096
        assert contract.emitted_tokens == 73
        assert contract.turn_depth == 7

        view.release(res)
        assert view.snapshot(req).instances[0].decode_contracts == ()

    def test_reservation_accounts_cache_hit(self):
        view = self._view()
        hashes = (10, 20, 30)
        view.record_prefix(0, hashes)
        req = _req(input_length=3 * HASH_BLOCK_TOKENS, block_hashes=hashes)
        res = view.reserve(req, 0)
        assert res.uncached_tokens == 0  # fully cached -> no prefill debt
        snap = view.snapshot(req)
        assert snap.instances[0].pending_prefill_tokens == 0
        view.release(res)

    def test_shadow_cache_prefix_hit(self):
        view = self._view(n=1)
        view.record_prefix(0, (10, 20, 30))
        snap = view.snapshot(_req(block_hashes=(10, 20, 30, 40)))
        assert snap.instances[0].cache_hit_tokens == 3 * HASH_BLOCK_TOKENS

    def test_shadow_cache_eviction(self):
        view = self._view(n=1, cap=3)
        view.record_prefix(0, (1, 2, 3))
        view.record_prefix(0, (4, 5))  # evicts 1, 2
        snap = view.snapshot(_req(block_hashes=(1, 2, 3)))
        assert snap.instances[0].cache_hit_tokens == 0


class TestStoreShadow:
    def _view(self, n=2, store=True) -> ClusterView:
        return ClusterView(
            [{"engine_id": f"e{i}", "url": f"http://e{i}"} for i in range(n)],
            default_cache_capacity_blocks=100, store_shadow=store)

    def test_disabled_by_default_all_zero(self):
        view = ClusterView(
            [{"engine_id": "e0", "url": "http://e0"}])
        view.record_prefix(0, (1, 2, 3))
        req = _req(input_length=3 * HASH_BLOCK_TOKENS, block_hashes=(1, 2, 3))
        snap = view.snapshot(req)
        assert snap.instances[0].store_hit_tokens == 0
        res = view.reserve(req, 0)
        assert res.store_tokens == 0
        view.release(res)

    def test_completion_on_one_instance_visible_globally(self):
        view = self._view()
        view.record_prefix(0, (1, 2, 3))  # completed on instance 0
        req = _req(input_length=4 * HASH_BLOCK_TOKENS,
                   block_hashes=(1, 2, 3, 4))
        snap = view.snapshot(req)
        # Same global store hit on every instance; GPU hit only on 0.
        assert snap.instances[0].store_hit_tokens == 3 * HASH_BLOCK_TOKENS
        assert snap.instances[1].store_hit_tokens == 3 * HASH_BLOCK_TOKENS
        assert snap.instances[0].cache_hit_tokens == 3 * HASH_BLOCK_TOKENS
        assert snap.instances[1].cache_hit_tokens == 0

    def test_reserve_splits_model_and_store_tokens(self):
        view = self._view()
        view.record_prefix(0, (1, 2, 3))
        req = _req(input_length=4 * HASH_BLOCK_TOKENS,
                   block_hashes=(1, 2, 3, 4))
        # On instance 1 (no GPU hit): 3 blocks load from store, 1 block
        # is model prefill; uncached covers all 4.
        res = view.reserve(req, 1)
        assert res.uncached_tokens == 4 * HASH_BLOCK_TOKENS
        assert res.store_tokens == 3 * HASH_BLOCK_TOKENS
        snap = view.snapshot(req)
        assert (snap.instances[1].pending_store_tokens
                == 3 * HASH_BLOCK_TOKENS)
        assert snap.instances[1].eff_pending_store() == 3 * HASH_BLOCK_TOKENS
        # Owner (GPU hit covers the store hit): no store share.
        res0 = view.reserve(req, 0)
        assert res0.uncached_tokens == HASH_BLOCK_TOKENS
        assert res0.store_tokens == 0
        view.release(res)
        view.release(res0)
        snap = view.snapshot(req)
        assert snap.instances[1].pending_store_tokens == 0

    def test_two_phase_clears_store_debt(self):
        view = self._view()
        view.record_prefix(0, (1, 2))
        req = _req(input_length=2 * HASH_BLOCK_TOKENS, block_hashes=(1, 2))
        res = view.reserve(req, 1)
        assert res.store_tokens == 2 * HASH_BLOCK_TOKENS
        view.mark_prefill_done(res)
        snap = view.snapshot(req)
        assert snap.instances[1].pending_prefill_tokens == 0
        assert snap.instances[1].pending_store_tokens == 0
        view.release(res)
        view.release(res)  # idempotent
        snap = view.snapshot(req)
        assert snap.instances[1].pending_store_tokens == 0

    def test_affinity_and_exclusion(self):
        view = self._view()
        view.set_affinity("s1", 1)
        assert view.snapshot(_req()).affinity_instance == 1
        snap = view.snapshot(_req(), exclude={1})
        assert snap.affinity_instance is None
        assert [i.idx for i in snap.instances] == [0]

    def test_capacity_adopted_from_feed(self):
        view = self._view(n=1)
        state = EngineState(
            engine_id="e0", ts=time.time(),
            num_running=0, num_waiting=0,
            gpu_blocks_total=32_000, gpu_blocks_free=32_000,
            gpu_kv_used_frac=0.0, pending_prefill_tokens=0,
            ongoing_decode_tokens=0, num_prefilling=0,
            max_prefill_remaining=0,
        )
        view.update_engine_states({"e0": state})
        # 32000 vLLM blocks * 16 tok / 512 tok-per-shadow-block = 1000
        assert view._instances[0].cache.capacity == 1000
        assert view.snapshot(_req()).instances[0].real_state == state

    def test_stale_feed_ignored(self):
        view = self._view(n=1)
        stale = EngineState(
            engine_id="e0", ts=time.time() - 60,
            num_running=9, num_waiting=9,
            gpu_blocks_total=1024, gpu_blocks_free=0,
            gpu_kv_used_frac=1.0, pending_prefill_tokens=9,
            ongoing_decode_tokens=9, num_prefilling=9,
            max_prefill_remaining=9,
        )
        view.update_engine_states({"e0": stale})
        assert view.snapshot(_req()).instances[0].real_state is None
