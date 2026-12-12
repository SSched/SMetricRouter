"""Behaviour contracts of the llm-d predicted-latency port.

These pin the parts of the shipped profile that a refactor could silently
change: the order and effect of the two prefix gates and the SLO tier
filter, the latency scorer's bin-packing direction, the documented
cold-start behaviour, and the training feedback loop that makes the
predictor anything other than a constant.
"""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from ssched.scheduler.core import ClusterSnapshot, InstanceView, RequestContext
from ssched.scheduler.policy import create
from ssched.state.schema import EngineState

pytest.importorskip("xgboost")


class _StubModel:
    """Returns a caller-supplied prediction per row, in instance order."""

    def __init__(self, values):
        self.values = list(values)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        return np.array(self.values[:len(rows)], dtype=np.float64)


def _req(input_length=16_000, block_hashes=(1, 2, 3, 4), request_id="r1"):
    return RequestContext(
        request_id=request_id,
        session_id="s1",
        input_length=input_length,
        block_hashes=tuple(block_hashes),
    )


def _state(engine_id, running=0, waiting=0, kv=0.0):
    return EngineState(
        engine_id=engine_id, ts=0.0, num_running=running, num_waiting=waiting,
        gpu_blocks_total=1000, gpu_blocks_free=1000, gpu_kv_used_frac=kv,
        pending_prefill_tokens=0, ongoing_decode_tokens=0, num_prefilling=0,
        max_prefill_remaining=0,
    )


def _instances(cache_hits, running=None, waiting=None, kv=None):
    n = len(cache_hits)
    running = running or [0] * n
    waiting = waiting or [0] * n
    kv = kv or [0.0] * n
    return [
        InstanceView(
            engine_id=f"engine_{i}", idx=i, cache_hit_tokens=cache_hits[i],
            num_requests=running[i],
            real_state=_state(f"engine_{i}", running[i], waiting[i], kv[i]),
        )
        for i in range(n)
    ]


def _snap(instances, seed=7):
    counter = itertools.count(1)
    return ClusterSnapshot(
        instances=instances, rng=random.Random(seed),
        next_rr=lambda: next(counter),
    )


def _policy(**kwargs):
    return create("llmd_predicted_latency", **kwargs)


def test_cold_start_is_uniform_random():
    # The prior model upstream trains on one synthetic row is constant, so
    # every headroom, every score and hence the A-Res draw are identical.
    # llm-d starts out spreading at random; a port that started out sticky
    # would be measuring something else.
    policy = _policy()
    instances = _instances([0, 0, 0, 0])
    picks = {
        policy.route(_req(request_id=f"r{i}"), _snap(instances, seed=i)).instance_idx
        for i in range(40)
    }
    assert len(picks) > 1


def test_strict_prefix_gate_keeps_the_cached_endpoint():
    # 4 indexed blocks x 512 tokens; instance 1 holds all of them, so its
    # prefix score is 1.0 >= the chart's strict 0.99 threshold.
    policy = _policy()
    instances = _instances([0, 4 * 512, 0])
    policy.predictor.ttft_model = _StubModel([100.0, 900.0, 120.0])
    for seed in range(20):
        assert policy.route(_req(), _snap(instances, seed=seed)).instance_idx == 1


def test_prefix_gate_breaks_when_the_cached_endpoint_is_too_slow():
    # Same sticky endpoint, now 6 s slower than the best alternative: past
    # the chart's maxTTFTPenaltyMs=5000 the gate releases every candidate.
    policy = _policy()
    instances = _instances([0, 4 * 512, 0])
    policy.predictor.ttft_model = _StubModel([100.0, 6_200.0, 120.0])
    picks = {
        policy.route(_req(), _snap(instances, seed=seed)).instance_idx
        for seed in range(40)
    }
    assert picks != {1}


def test_tier_filter_drops_slo_violators():
    # SLO = 1 s + 16000/16000 tok = 2000 ms.  Only instance 2 predicts
    # under it, so the positive tier is a single endpoint and the 1%
    # epsilon is the only path to the others.
    policy = _policy(epsilon_explore_neg=0.0)
    instances = _instances([0, 0, 0])
    policy.predictor.ttft_model = _StubModel([3_000.0, 2_500.0, 1_500.0])
    decision = policy.route(_req(), _snap(instances))
    assert decision.instance_idx == 2
    assert decision.extra["llmd_ttft_slo_ms"] == 2000.0


def test_scorer_bin_packs_onto_the_least_headroom():
    # "least" is upstream's default strategy: among endpoints that still
    # meet the SLO, prefer the one closest to its boundary, keeping the
    # roomier ones free for later requests.
    policy = _policy(epsilon_explore_neg=0.0)
    headroom = [1500.0, 200.0, 800.0]
    scores = policy._latency_scores([0, 1, 2], headroom, [0.0] * 3,
                                    [1, 1, 1], [0.0] * 3, [1.0] * 3)
    assert scores[1] > scores[2] > scores[0]


def test_all_violating_prefers_idle_endpoints():
    # When nothing meets the SLO the scorer first hands the traffic to
    # endpoints with no dispatched requests rather than piling onto a
    # struggling one.
    policy = _policy()
    headroom = [-500.0, -100.0, -400.0]
    scores = policy._latency_scores([0, 1, 2], headroom, [0.0] * 3,
                                    [3, 5, 0], [0.0] * 3, [1.0] * 3)
    assert scores[2] > 0
    assert scores[0] == 0 and scores[1] == 0


def test_completion_feedback_trains_a_non_constant_predictor():
    # The feedback hook is what separates this arm from a constant model:
    # without it the predictor never leaves its cold-start prior.
    policy = _policy()
    policy.predictor.retrain_interval_s = 3600.0  # train() called by hand
    instances = _instances([0, 0], running=[0, 4], waiting=[0, 6],
                           kv=[0.05, 0.8])
    rng = random.Random(1)
    for i in range(400):
        req = _req(input_length=rng.randrange(1_000, 40_000),
                   request_id=f"r{i}")
        decision = policy.route(req, _snap(instances, seed=i))
        # A label that actually depends on the features, so a fitted model
        # must differ from the prior to reduce error.
        idx = decision.instance_idx
        policy.note_completion(
            request_id=req.request_id,
            ttft_s=0.05 * (idx + 1) + req.input_length / 20_000.0,
            decode_s=1.0,
            output_tokens=64,
        )
    assert policy.predictor.train() is True

    rows = np.array(
        [[1.0, 0.5, 30_000.0, 4.0, 3.0, 12_000.0, 0.0, 30_000.0, 0.0],
         [0.0, 0.1, 2_000.0, 0.0, 1.0, 0.0, 0.5, 1_000.0, 2.0]],
        dtype=np.float32)
    predicted = policy.predictor.predict_ttft_ms(rows)
    assert predicted[0] != predicted[1]
    assert float(predicted.min()) > 0.0


def test_stale_feed_produces_no_prediction_not_a_fast_one():
    # An instance whose engine feed has gone stale has no model-server
    # metrics, so upstream cannot build a prediction for it.  It must land
    # in the negative tier rather than become an attractive endpoint, and
    # it must not read as the fast alternative that breaks prefix
    # stickiness.
    policy = _policy(epsilon_explore_neg=0.0)
    instances = _instances([0, 0, 0])
    instances[2].real_state = None
    policy.predictor.ttft_model = _StubModel([1_500.0, 1_600.0])
    decision = policy.route(_req(), _snap(instances))
    assert decision.extra["llmd_predicted_ttft_ms"][2] is None
    # Both predicted endpoints meet the 2000 ms SLO, so the positive tier
    # is {0, 1} and the unpredicted one is excluded outright.
    assert decision.instance_idx in (0, 1)
    assert 2 not in decision.extra["llmd_candidates"]


def test_stale_feed_cannot_break_prefix_stickiness():
    # Instance 1 is cached and slow; instance 2 is stale.  A fabricated
    # fast prediction for 2 would push the sticky/non-sticky TTFT gap past
    # maxTTFTPenaltyMs and release the whole candidate set.  With no
    # prediction its TTFT is +inf, so the gate holds.
    policy = _policy(epsilon_explore_neg=0.0)
    instances = _instances([0, 4 * 512, 0])
    instances[0].real_state = None
    instances[2].real_state = None
    policy.predictor.ttft_model = _StubModel([1_900.0])
    for seed in range(20):
        assert policy.route(_req(), _snap(instances, seed=seed)).instance_idx == 1


def test_composite_fallback_when_nothing_is_predicted():
    # Whole feed stale: upstream stops scoring on latency and falls back to
    # free KV + relative queue + prefix.  Instance 1 holds the prompt and
    # carries no dispatched requests, so it wins on two of three terms.
    policy = _policy()
    instances = _instances([0, 4 * 512, 0], running=[3, 0, 5])
    for inst in instances:
        inst.real_state = None
    decision = policy.route(_req(), _snap(instances))
    assert all(v is None for v in decision.extra["llmd_predicted_ttft_ms"])
    assert decision.instance_idx == 1
