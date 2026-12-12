"""Unit tests for the Fig. 13 port — one test per line of the pseudocode.

    c = kvc.hit_len(req.prompt); l = load(); s = instances.argmax(c)
    if req.turn != 0 and not_overloaded(s, l) and session_not_evicted(...):
        stick to s
    else:
        rr_argmin(load_balance(req, c, l))   # == rr_argmin(l)
"""

from __future__ import annotations

import itertools
import random

import pytest

from ssched.scheduler.core import (
    ClusterSnapshot,
    DecodeContract,
    InstanceView,
    RequestContext,
)
from ssched.scheduler.policy import create

BLOCK = 16  # Dynamo's KV block; l is expressed in these units


def _req(input_length=16000, turn_depth=2) -> RequestContext:
    return RequestContext(
        request_id="r",
        session_id="s",
        input_length=input_length,
        block_hashes=(),
        turn_depth=turn_depth,
    )


def _snap(
    *,
    cache_hits,
    pending=None,
    decode=None,
    requests=None,
    store_hit=0,
    affinity=None,
) -> ClusterSnapshot:
    n = len(cache_hits)
    pending = pending or [0] * n
    decode = decode or [0] * n
    requests = requests or [0] * n
    counter = itertools.count(1)
    return ClusterSnapshot(
        instances=[
            InstanceView(
                engine_id=f"engine_{i}",
                idx=i,
                cache_hit_tokens=cache_hits[i],
                num_requests=requests[i],
                pending_prefill_tokens=pending[i],
                ongoing_decode_tokens=decode[i],
                store_hit_tokens=store_hit,
            )
            for i in range(n)
        ],
        affinity_instance=affinity,
        rng=random.Random(42),
        next_rr=lambda: next(counter),
    )


# --- l = load(): Dynamo's parameterisation ---------------------------------

def test_load_is_dynamo_cost_without_this_requests_size():
    """active_prefill/block + decode/block + w * active_requests, and no
    isl term: Dynamo's raw work term adds `cached` back after subtracting
    it, so the only per-instance cache signal in its cost is the credit,
    which a load-only fallback does not carry."""
    policy = create("smetric")
    view = _snap(cache_hits=[0], pending=[32000], decode=[1600], requests=[5])
    assert policy._load(view.instances[0]) == pytest.approx(2000.0 + 100.0)

    weighted = create("smetric", decode_active_request_weight=1.0)
    assert weighted._load(view.instances[0]) == pytest.approx(2105.0)


def test_fallback_is_load_only_and_ignores_the_cache_hit():
    """Fig. 13's load_balance() returns l unchanged: a fully cached but
    busier instance must lose to an idle one."""
    policy = create("smetric")
    view = _snap(cache_hits=[16000, 0], pending=[32000, 0])
    assert policy.route(_req(turn_depth=1), view).instance_idx == 1


def test_first_turn_never_sticks():
    """Line 7: turn 0 (X-Session-Turn == 1) goes to the load balancer even
    with a decisive hit."""
    policy = create("smetric")
    view = _snap(cache_hits=[16000, 0], pending=[8000, 0])
    decision = policy.route(_req(turn_depth=1), view)
    assert decision.instance_idx == 1
    assert decision.extra["smetric_gate"] == "first_turn"


# --- s = argmax(c), statelessly -------------------------------------------

def test_followup_sticks_to_the_highest_hit_not_the_least_loaded():
    policy = create("smetric")
    view = _snap(cache_hits=[16000, 0], pending=[8000, 0])
    decision = policy.route(_req(turn_depth=2), view)
    assert decision.instance_idx == 0
    assert decision.reason == "smetric_stick"
    assert decision.extra["smetric_gate"] == "stick"


def test_stick_target_ignores_the_router_side_affinity_table():
    """The port is stateless: the target is argmax(c), never a remembered
    owner.  A stale affinity entry must not move the decision."""
    policy = create("smetric")
    view = _snap(cache_hits=[16000, 0], pending=[0, 0], affinity=1)
    assert policy.route(_req(turn_depth=2), view).instance_idx == 0


def test_store_hit_neither_picks_the_target_nor_satisfies_the_guard():
    """store_hit_tokens is global (identical everywhere), so crediting it
    would delete the eviction guard rather than inform it."""
    policy = create("smetric", hit_ratio=0.5)
    view = _snap(cache_hits=[0, 0], pending=[8000, 0], store_hit=16000)
    decision = policy.route(_req(turn_depth=2), view)
    assert decision.extra["smetric_gate"] == "evicted"
    assert decision.instance_idx == 1


# --- not_overloaded(s, l): l[s] <= OVERLOAD * mean(l) ---------------------

def test_overload_guard_spills_above_the_mean_multiple():
    policy = create("smetric", overload=2.0)
    # mean = (48000 + 0 + 0)/3 blocks; owner sits at 3x the mean.
    view = _snap(cache_hits=[16000, 0, 0], pending=[48000, 0, 0])
    decision = policy.route(_req(turn_depth=2), view)
    assert decision.extra["smetric_gate"] == "overloaded"
    assert decision.reason.startswith("smetric_fallback_load")
    assert decision.instance_idx in (1, 2)


def test_overload_guard_is_inclusive_at_the_boundary():
    """`<=` in the figure: exactly OVERLOAD x mean still sticks."""
    policy = create("smetric", overload=2.0)
    # owner 32000, others 16000 each -> mean 16000, ratio exactly 2.0.
    view = _snap(cache_hits=[16000, 0, 0], pending=[32000, 8000, 8000])
    decision = policy.route(_req(turn_depth=2), view)
    assert decision.extra["smetric_stick_load_ratio"] == pytest.approx(2.0)
    assert decision.instance_idx == 0


def test_idle_cluster_passes_the_overload_guard():
    policy = create("smetric", overload=2.0)
    view = _snap(cache_hits=[16000, 0], pending=[0, 0])
    assert policy.route(_req(turn_depth=2), view).instance_idx == 0


# --- session_not_evicted(req, s, c): c[s] > HIT_RATIO * est_hit -----------

def test_eviction_guard_spills_when_the_local_hit_is_gone():
    policy = create("smetric", hit_ratio=0.5)
    view = _snap(cache_hits=[4000, 0], pending=[0, 8000])
    decision = policy.route(_req(input_length=16000, turn_depth=2), view)
    assert decision.extra["smetric_gate"] == "evicted"
    assert decision.instance_idx == 0  # spill picks the least-loaded, here 0


def test_eviction_guard_is_strict_at_the_boundary():
    """`>` in the figure: exactly HIT_RATIO x est_hit is not enough."""
    policy = create("smetric", hit_ratio=0.5)
    at = _snap(cache_hits=[8000, 0], pending=[8000, 0])
    above = _snap(cache_hits=[8192, 0], pending=[8000, 0])
    req = _req(input_length=16000, turn_depth=2)
    assert policy.route(req, at).extra["smetric_gate"] == "evicted"
    assert policy.route(req, above).extra["smetric_gate"] == "stick"


def test_est_hit_is_the_input_length():
    policy = create("smetric", hit_ratio=0.5)
    view = _snap(cache_hits=[8192, 0])
    decision = policy.route(_req(input_length=16000, turn_depth=2), view)
    assert decision.extra["smetric_est_hit_tokens"] == pytest.approx(16000.0)
    assert decision.extra["smetric_stick_hit_ratio"] == pytest.approx(0.512)


# --- the pre-filter ablation arm ------------------------------------------

def test_basic_arm_removes_both_guards():
    """SMetric (basic) = the sweep endpoints {overload: inf, hit_ratio: 0}:
    it sticks to any local hit at any load, but a cluster with no hit
    anywhere still spills instead of pinning index 0."""
    basic = create("smetric", overload=float("inf"), hit_ratio=0.0)
    hot = _snap(cache_hits=[512, 0, 0], pending=[480000, 0, 0])
    assert basic.route(_req(turn_depth=2), hot).instance_idx == 0

    cold = _snap(cache_hits=[0, 0, 0], pending=[480000, 0, 0])
    decision = basic.route(_req(turn_depth=2), cold)
    assert decision.extra["smetric_gate"] == "evicted"
    assert decision.instance_idx in (1, 2)


def test_infinite_overload_on_an_idle_cluster_is_not_nan():
    basic = create("smetric", overload="inf", hit_ratio=0.0)
    view = _snap(cache_hits=[512, 0], pending=[0, 0])
    assert basic.route(_req(turn_depth=2), view).instance_idx == 0


# --- rr_argmin ------------------------------------------------------------

def test_load_balance_round_robins_over_exact_ties():
    policy = create("smetric")
    view = _snap(cache_hits=[0, 0, 0, 0])
    picks = [
        policy.route(_req(turn_depth=1), view).instance_idx for _ in range(4)
    ]
    assert sorted(picks) == [0, 1, 2, 3]


def test_load_balance_does_not_round_robin_without_a_tie():
    policy = create("smetric")
    view = _snap(cache_hits=[0, 0], pending=[16, 0])
    decision = policy.route(_req(turn_depth=1), view)
    assert decision.reason == "smetric_fallback_load"
    assert decision.instance_idx == 1


# --- parameter validation ------------------------------------------------

@pytest.mark.parametrize("params", [
    {"fallback": "queue_seconds"},
    {"overload": -1.0},
    {"hit_ratio": -0.1},
    {"block_size": 0},
    {"prefill_load_scale": -1.0},
    {"decode_active_request_weight": -1.0},
])
def test_rejects_out_of_contract_parameters(params):
    with pytest.raises(ValueError):
        create("smetric", **params)


# --- gate="budget": the measured replacement for line 15 ------------------

def _budget_policy(**kw):
    # drain 2300 tok/s, budget = 1 + isl/16000 s.  isl=16000 -> 2.0 s budget,
    # so gamma=1 allows 4600 tokens of prefill work ahead of the request.
    return create("smetric", gate="budget", **kw)


def test_budget_gate_sticks_when_the_queue_fits_the_ttft_budget():
    policy = _budget_policy()
    view = _snap(cache_hits=[16000, 0], pending=[4000, 0])
    decision = policy.route(_req(input_length=16000, turn_depth=2), view)
    assert decision.extra["smetric_gate"] == "stick"
    assert decision.extra["smetric_gate_q_tokens"] == pytest.approx(4000.0)
    assert decision.extra["smetric_gate_budget_s"] == pytest.approx(2.0)
    assert decision.extra["smetric_gate_pred_s"] == pytest.approx(4000 / 2300,
                                                                    abs=5e-4)


def test_budget_gate_spills_when_the_queue_overruns_the_budget():
    policy = _budget_policy()
    view = _snap(cache_hits=[16000, 0], pending=[8000, 0])
    decision = policy.route(_req(input_length=16000, turn_depth=2), view)
    assert decision.extra["smetric_gate"] == "overloaded"
    assert decision.instance_idx == 1


def test_budget_gate_counts_this_requests_own_uncached_work():
    """q = queued prefill + what this placement must still prefill, so a
    half-evicted prefix can overrun the budget on an idle owner."""
    policy = _budget_policy(hit_ratio=0.0)
    view = _snap(cache_hits=[8192, 0], pending=[0, 0])
    decision = policy.route(_req(input_length=16000, turn_depth=2), view)
    assert decision.extra["smetric_gate_q_tokens"] == pytest.approx(7808.0)
    assert decision.extra["smetric_gate"] == "overloaded"


def test_budget_gate_ignores_ongoing_decode_where_the_ratio_gate_spills():
    """The measured point of the mode: decode tokens are anti-predictive of a
    prefill-queue violation (AUC 0.284), so an instance that is busy decoding
    but has an empty prefill queue must still be stuck to."""
    view = _snap(cache_hits=[16000, 0, 0], pending=[0, 0, 0],
                 decode=[400_000, 0, 0])
    req = _req(input_length=16000, turn_depth=2)
    assert _budget_policy().route(req, view).extra["smetric_gate"] == "stick"
    assert create("smetric").route(req, view).extra["smetric_gate"] == "overloaded"


def test_budget_gamma_scales_the_allowance():
    view = _snap(cache_hits=[16000, 0], pending=[8000, 0])
    req = _req(input_length=16000, turn_depth=2)
    assert _budget_policy(budget_gamma=2.0).route(req, view).instance_idx == 0
    assert _budget_policy(budget_gamma=0.5).route(req, view).instance_idx == 1


def test_budget_gamma_endpoints_are_in_contract():
    """The paper's sensitivity sweep runs the gate out to both degenerate
    ends, so both have to be launchable and both have to mean what the
    figure says: gamma=0 never sticks, gamma=inf always does."""
    view = _snap(cache_hits=[16000, 0], pending=[1, 0])
    req = _req(input_length=16000, turn_depth=2)
    never = _budget_policy(budget_gamma=0.0).route(req, view)
    assert never.extra["smetric_gate"] == "overloaded"
    assert never.instance_idx == 1
    always = _budget_policy(budget_gamma=float("inf")).route(req, view)
    assert always.extra["smetric_gate"] == "stick"
    assert always.instance_idx == 0


def test_budget_gamma_accepts_the_campaign_files_spelling_of_infinity():
    """Campaign specs are inline YAML, where a bare `inf` is the STRING
    "inf" -- the spelling the arm files already use for `overload`.  Both
    that and YAML's own `.inf` must land as a float, or the sweep's
    endpoint cell dies at scheduler start."""
    for spelling in ("inf", float("inf")):
        assert _budget_policy(budget_gamma=spelling).budget_gamma == float("inf")


def test_budget_gate_leaves_the_eviction_guard_and_first_turn_intact():
    # A mostly-intact prefix that still fails HIT_RATIO: its uncached work is
    # small enough that the budget gate passes, so the eviction guard is what
    # spills it.  (A badly evicted prefix trips the budget gate first, since
    # its own uncached work enters q -- correct outcome, "overloaded" label.)
    policy = _budget_policy(hit_ratio=0.95)
    evicted = _snap(cache_hits=[14336, 0], pending=[0, 8000])
    assert policy.route(_req(input_length=16000, turn_depth=2),
                        evicted).extra["smetric_gate"] == "evicted"
    fresh = _snap(cache_hits=[16000, 0], pending=[0, 0])
    assert _budget_policy().route(_req(input_length=16000, turn_depth=1),
                                  fresh).extra["smetric_gate"] == "first_turn"


@pytest.mark.parametrize("params", [
    {"gate": "seconds"},
    {"gate": "budget", "budget_gamma": -1.0},
    {"gate": "budget", "budget_gamma": float("nan")},
    {"gate": "budget", "drain_tps": 0.0},
    {"gate": "budget", "budget_base_s": -1.0},
    {"gate": "budget", "budget_input_tokens_per_s": 0.0},
])
def test_rejects_out_of_contract_budget_parameters(params):
    with pytest.raises(ValueError):
        create("smetric", **params)


# --- fallback="prefill_work": the spill uses the gate's statistic ---------


# --- fallback="lmetric": prefill work priced by stream count --------------

def test_lmetric_fallback_avoids_the_instance_that_is_already_decoding():
    """Instance 0 has an empty prefill queue and half the prefix, but it
    is running 8 streams, so landing a prefill there collides with 8 live
    decodes.  lmetric's stream multiplier vetoes it (8000*8 > 20000*1),
    which a work-only score could not do."""
    view = _snap(cache_hits=[8000, 0], pending=[0, 4000],
                 decode=[400_000, 0], requests=[8, 1])
    req = _req(input_length=16000, turn_depth=1)
    assert create("smetric", fallback="lmetric").route(
        req, view).instance_idx == 1


def test_lmetric_fallback_matches_the_lmetric_baseline_ranking():
    policy = create("smetric", fallback="lmetric")
    baseline = create("lmetric")
    req = _req(input_length=16000, turn_depth=1)
    for pending, decode, requests, hits in (
        ([0, 1000, 12000], [50_000, 0, 0], [3, 1, 2], [8000, 0, 16000]),
        ([4000, 0, 900], [0, 9000, 0], [1, 4, 2], [0, 4096, 512]),
        ([700, 700, 700], [0, 0, 0], [2, 5, 9], [512, 0, 1024]),
    ):
        view = _snap(cache_hits=hits, pending=pending, decode=decode,
                     requests=requests)
        assert (policy.route(req, view).instance_idx
                == baseline.route(req, view).instance_idx)


def test_lmetric_fallback_reason_and_stick_path_are_unchanged():
    policy = create("smetric", fallback="lmetric")
    view = _snap(cache_hits=[0, 0, 16000], pending=[2000, 2000, 1000],
                 requests=[1, 1, 1])
    stick = policy.route(_req(input_length=16000, turn_depth=2), view)
    assert stick.instance_idx == 2 and stick.reason == "smetric_stick"
    spill = policy.route(_req(input_length=16000, turn_depth=1), view)
    assert spill.reason.startswith("smetric_fallback_lmetric")


def test_lmetric_fallback_round_robins_over_idle_instances():
    """Every idle instance scores 0 (BS=0), so the tie is the common case
    here; the baseline's first-index tie-break would pile onto engine 0."""
    policy = create("smetric", fallback="lmetric")
    view = _snap(cache_hits=[0, 0, 0, 0])
    picks = [policy.route(_req(turn_depth=1), view).instance_idx
             for _ in range(4)]
    assert sorted(picks) == [0, 1, 2, 3]


# --- attention-weighted prefill cost --------------------------------------

def _att_policy(**kw):
    base = dict(gate="budget_attention", drain_tps=21400.0, budget_gamma=1.0)
    base.update(kw)
    return create("smetric", **base)


def test_attention_moment_is_the_paper_formula():
    from ssched.scheduler.core import prefill_attention_moment as m
    # n new tokens on a cached prefix c: n*c + n^2/2
    assert m(4000, 4000) == pytest.approx(4000 * 0 + 4000 ** 2 / 2)
    assert m(4000, 64000) == pytest.approx(4000 * 60000 + 4000 ** 2 / 2)
    assert m(0, 64000) == 0.0


def test_two_equal_token_queues_are_not_equally_loaded():
    """The user's example: both instances hold 4k queued prefill tokens, but
    one is a cold 4k request and the other appends 4k to a 60k reused prefix.
    The token model calls them equal; the attention model does not."""
    from ssched.scheduler.core import prefill_attention_moment as m
    cold = InstanceView(engine_id="e0", idx=0, pending_prefill_tokens=4000,
                        pending_prefill_attention=m(4000, 4000))
    reuse = InstanceView(engine_id="e1", idx=1, pending_prefill_tokens=4000,
                         pending_prefill_attention=m(4000, 64000))
    assert cold.eff_pending_prefill() == reuse.eff_pending_prefill()
    l_eq = 6923.0
    assert reuse.eff_pending_prefill_work(l_eq) > \
        7 * cold.eff_pending_prefill_work(l_eq)


def test_attention_gate_spills_a_short_append_onto_a_long_context():
    """A 1k-token append looks free to the token gate and is not: it attends
    to 80k of reused prefix."""
    from ssched.scheduler.core import prefill_attention_moment as m
    view = _snap(cache_hits=[79000, 0], pending=[1000, 1000])
    view.instances[0].pending_prefill_attention = m(1000, 80000)
    req = _req(input_length=80000, turn_depth=2)
    # drain 21400/s, budget = 1 + 80000/16000 = 6 s -> allowance 128k units
    assert _att_policy().route(req, view).extra["smetric_gate"] == "stick"
    # a tenth of the drain and the same queue no longer fits
    assert _att_policy(drain_tps=2140.0).route(
        req, view).extra["smetric_gate"] == "overloaded"


def test_own_context_cancels_against_the_budget():
    """A structural property worth pinning: for the request's OWN work the
    context cancels.  Its attention cost grows as n*L/L_EQ while its TTFT
    budget grows as L/16000, so cost/budget -> n*16000/L_EQ, independent of
    L.  The attention model therefore does not punish long sessions per se
    -- its bite is entirely in the QUEUE term, i.e. the contexts of the
    OTHER requests already sitting on that instance."""
    p = _att_policy(hit_ratio=0.0)

    def ratio(L, n):
        return p.route(_req(input_length=L, turn_depth=2),
                       _snap(cache_hits=[L - n])).extra["smetric_gate_ratio"]

    # The limit is n*16000/(L_EQ*drain), here 0.432 for n=4k.  Growing the
    # context 10x moves the ratio by a few percent; it converges, it does
    # not grow.  (At short L the 1 s constant in the budget still dominates,
    # which pulls the ratio DOWN, so the convergence is from below.)
    assert ratio(200_000, 4000) == pytest.approx(0.410, abs=0.005)
    assert ratio(2_000_000, 4000) == pytest.approx(0.430, abs=0.005)
    assert ratio(20_000, 4000) < ratio(200_000, 4000)
    # Ten times the NEW tokens is what actually moves it, near-linearly.
    assert ratio(200_000, 40_000) > 8 * ratio(200_000, 4000)


def test_attention_fallback_prefers_the_cheaper_context():
    """Both candidates hold 4k of queued tokens; instance 1's are cheap."""
    from ssched.scheduler.core import prefill_attention_moment as m
    view = _snap(cache_hits=[0, 0], pending=[4000, 4000])
    view.instances[0].pending_prefill_attention = m(4000, 64000)
    view.instances[1].pending_prefill_attention = m(4000, 4000)
    d = create("smetric", fallback="prefill_work_attention").route(
        _req(input_length=4000, turn_depth=1), view)
    assert d.instance_idx == 1
    assert d.reason.startswith("smetric_fallback_prefill_work_attention")
    # a token-only score cannot tell them apart: both hold 4k queued.
    assert (view.instances[0].eff_pending_prefill()
            == view.instances[1].eff_pending_prefill())


def test_lmetric_attention_keeps_both_factors():
    """The unification candidate: attention-priced work TIMES the stream
    count.  Instance 0 is the trap prefill_work_attention walks into (no
    queued prefill, but 8 live decodes to collide with); instance 2 is the
    trap plain lmetric walks into (few queued tokens, but they sit on a
    64k reused context, so they are 5x the work the token count shows).
    Only the product avoids both, and lands on the genuinely idle 1."""
    from ssched.scheduler.core import prefill_attention_moment as m
    view = _snap(cache_hits=[0, 0, 0], pending=[0, 3000, 1000],
                 decode=[400_000, 0, 0], requests=[8, 1, 1])
    view.instances[2].pending_prefill_attention = m(1000, 64000)
    req = _req(input_length=4000, turn_depth=1)
    d = create("smetric", fallback="lmetric_attention").route(req, view)
    assert d.instance_idx == 1
    assert d.reason.startswith("smetric_fallback_lmetric_attention")
    assert create("smetric", fallback="prefill_work_attention").route(
        req, view).instance_idx == 0
    assert create("smetric", fallback="lmetric").route(
        req, view).instance_idx == 2


def test_lmetric_attention_reduces_to_lmetric_without_context():
    """With no cached context anywhere the attention term is the same
    scalar function of the token count on every candidate, so the
    attention-priced fallback must rank exactly like the token-priced one."""
    policy = create("smetric", fallback="lmetric_attention")
    baseline = create("smetric", fallback="lmetric")
    req = _req(input_length=4000, turn_depth=1)
    for pending, decode, requests in (
        ([0, 1000, 12000], [50_000, 0, 0], [3, 1, 2]),
        ([4000, 0, 900], [0, 9000, 0], [1, 4, 2]),
        ([700, 700, 700], [0, 0, 0], [2, 5, 9]),
    ):
        view = _snap(cache_hits=[0, 0, 0], pending=pending, decode=decode,
                     requests=requests)
        assert (policy.route(req, view).instance_idx
                == baseline.route(req, view).instance_idx)


def test_work_units_helper_agrees_with_the_gate():
    from ssched.scheduler.core import prefill_work_units, QWEN3_30B_L_EQ
    assert QWEN3_30B_L_EQ == 6923.0
    assert prefill_work_units(0, 60000) == 0.0
    # the user's example: 4k cold vs 4k appended to a 60k reused prefix
    cold = prefill_work_units(4000, 4000)
    warm = prefill_work_units(4000, 64000)
    assert warm / cold == pytest.approx(7.7, rel=0.02)
    policy = create("smetric", gate="budget_attention")
    view = _snap(cache_hits=[0])
    assert policy._own_work(_req(input_length=64000, turn_depth=1),
                            view.instances[0]) == pytest.approx(
        prefill_work_units(64000, 64000))


# --- store_pricing: what leaving the owner actually costs ----------------


def test_store_pricing_lets_the_spill_see_an_idle_instance():
    """Instance 0 holds the session prefix and is queued behind a large
    cold prefill; instance 1 is idle and store-blind scoring calls it
    cold.  With the store hit priced in, the idle instance wins."""
    view = _snap(cache_hits=[60000, 0], pending=[200_000, 0],
                 requests=[1, 1], store_hit=58000)
    req = _req(input_length=64000, turn_depth=1)
    blind = create("smetric", fallback="prefill_work_attention")
    aware = create("smetric", fallback="prefill_work_attention",
                   store_pricing=True)
    assert blind.route(req, view).instance_idx == 0
    assert aware.route(req, view).instance_idx == 1


def test_store_pricing_leaves_the_stick_target_alone():
    """The store hit is identical on every instance, so it cannot move
    argmax(c) and must not weaken the eviction guard -- both stay on the
    local GPU hit, which is Fig. 13's Line 20."""
    view = _snap(cache_hits=[0, 4000], pending=[0, 0], store_hit=16000)
    req = _req(input_length=16000, turn_depth=2)
    aware = create("smetric", store_pricing=True)
    d = aware.route(req, view)
    # argmax(c) is still instance 1 on the GPU hit alone, and 4000 is under
    # HIT_RATIO * est_hit, so the eviction guard still fires -- a store hit
    # covering the whole prompt must not make the session look resident.
    assert d.extra["smetric_stick_idx"] == 1
    assert d.extra["smetric_gate"] == "evicted"
    assert aware._hit_tokens(view.instances[0]) == 16000   # but priced


def test_store_pricing_off_by_default_and_logged():
    view = _snap(cache_hits=[8000], pending=[0], store_hit=15000)
    req = _req(input_length=16000, turn_depth=2)
    for pricing, expected in ((False, 8000), (True, 15000)):
        p = create("smetric", gate="budget_attention",
                   store_pricing=pricing)
        assert p._hit_tokens(view.instances[0]) == expected
        # the log carries the store hit either way, so a run whose store
        # shadow never came up is recognisable instead of silently equal
        _, extra = p._queue_fits_budget(req, view.instances[0])
        assert extra["smetric_store_hit_tokens"] == 15000


@pytest.mark.parametrize("params", [
    {"gate": "budget_calories"},
    {"fallback": "prefill_work_attention", "attention_l_eq": 0.0},
    {"attention_l_eq": -1.0},
])
def test_rejects_out_of_contract_attention_parameters(params):
    with pytest.raises(ValueError):
        create("smetric", **params)


def _contracts(*specs):
    """(elapsed_s, input_length, emitted_tokens) per live decode."""
    return tuple(DecodeContract(elapsed_s=e, input_length=i, emitted_tokens=t)
                 for e, i, t in specs)


def _snap_with_contracts(*, cache_hits, pending, contracts, requests=None):
    # lmetric_attention multiplies by the stream count, so a fleet with
    # zero requests everywhere scores every engine 0 and the tie-break
    # decides -- give each engine one stream unless a test says otherwise.
    view = _snap(cache_hits=cache_hits, pending=pending,
                 requests=requests or [1] * len(cache_hits))
    for inst, c in zip(view.instances, contracts):
        inst.decode_contracts = c
    return view


# --- contract_safe: a prefill may not stall a live decode past its -------
# --- budget; the filter removes engines and never attracts traffic --------

def _safe_policy(**kw):
    kw.setdefault("drain_tps", 13100.0)
    return create("smetric", gate="budget_attention",
                  attention_l_eq=13568.0, fallback="lmetric_attention",
                  contract_safe=True, **kw)


# A stream 2s in, 1k prompt, 10 emitted: budget 1 + 1000/8000 + 10*0.03
# = 1.425s, so it has already blown it.  The same stream at 0.5s has not.
BLOWN = (2.0, 1000, 10)
HEALTHY = (0.5, 1000, 10)


def _plain_policy(**kw):
    kw.setdefault("drain_tps", 13100.0)
    return create("smetric", gate="budget_attention",
                  attention_l_eq=13568.0, fallback="lmetric_attention", **kw)


# HEALTHY has 0.925s of balance left; a 40k cold prefill at 13100 work/s
# takes ~7.6s on an idle engine, a 500-token one ~0.04s.

def test_contract_safe_is_off_by_default():
    view = _snap_with_contracts(
        cache_hits=[0, 0], pending=[1000, 90000],
        contracts=(_contracts(HEALTHY), ()))
    req = _req(turn_depth=1, input_length=40000)
    d = _plain_policy().route(req, view)
    assert d.instance_idx == 0, "the ranking alone still chases the empty queue"
    assert "smetric_safe_pool" not in d.extra


def test_a_spill_keeps_a_long_prefill_off_a_live_decode_it_would_stall():
    view = _snap_with_contracts(
        cache_hits=[0, 0], pending=[1000, 90000],
        contracts=(_contracts(HEALTHY), ()))
    req = _req(turn_depth=1, input_length=40000)
    d = _safe_policy().route(req, view)
    assert d.instance_idx == 1, "accept the longer queue to spare the stream"
    assert d.reason.endswith("_contract_safe")
    assert d.extra["smetric_safe_pool"] == 1
    assert d.extra["smetric_safe_redirected"] is True


def test_a_short_prefill_fits_inside_the_streams_balance_and_is_not_moved():
    view = _snap_with_contracts(
        cache_hits=[0, 0], pending=[1000, 90000],
        contracts=(_contracts(HEALTHY), ()))
    req = _req(turn_depth=1, input_length=500)
    d = _safe_policy().route(req, view)
    assert d.instance_idx == 0
    assert "_contract_safe" not in d.reason
    assert d.extra["smetric_safe_pool"] == 2


def test_a_home_that_is_unsafe_for_this_request_spills():
    """150k of the 200k prompt is warm at home, and the 50k of cold work
    that remains would still stall the home's live decode for seconds.
    drain_tps is high enough that the budget gate passes, so the unsafe
    home is the only thing that can move this request."""
    view = _snap_with_contracts(
        cache_hits=[150000, 0], pending=[0, 0],
        contracts=(_contracts(HEALTHY), ()))
    req = _req(turn_depth=2, input_length=200000)
    d = _safe_policy(drain_tps=200000.0).route(req, view)
    assert d.extra["smetric_gate"] == "unsafe_home"
    assert d.extra["smetric_home_safe"] is False
    assert d.instance_idx == 1


def test_a_warm_continuation_sticks_through_a_fragile_home():
    """Cheap at home is the point: 100 cold tokens stall nobody."""
    view = _snap_with_contracts(
        cache_hits=[15900, 0], pending=[0, 0],
        contracts=(_contracts(HEALTHY), ()))
    req = _req(turn_depth=2, input_length=16000)
    d = _safe_policy().route(req, view)
    assert d.extra["smetric_gate"] == "stick"
    assert d.extra["smetric_home_safe"] is True
    assert d.instance_idx == 0


def test_streams_already_past_their_budget_do_not_make_an_engine_unsafe():
    """Exempt, not attractive: the engine is simply not removed.  Whether
    it wins is still the ranking's call, so no dump site forms."""
    view = _snap_with_contracts(
        cache_hits=[0, 0], pending=[1000, 90000],
        contracts=(_contracts(BLOWN), ()))
    req = _req(turn_depth=1, input_length=40000)
    d = _safe_policy().route(req, view)
    assert d.instance_idx == 0
    assert "_contract_safe" not in d.reason
    assert "_no_safe_engine" not in d.reason
    assert d.extra["smetric_safe_pool"] == 2


def test_with_no_safe_engine_the_whole_fleet_stays_in_play():
    view = _snap_with_contracts(
        cache_hits=[0, 0], pending=[1000, 90000],
        contracts=(_contracts(HEALTHY), _contracts(HEALTHY)))
    req = _req(turn_depth=1, input_length=40000)
    d = _safe_policy().route(req, view)
    assert d.instance_idx == 0, "work-conserving: the ranking decides"
    assert d.reason.endswith("_no_safe_engine")
    assert d.extra["smetric_safe_pool"] == 0


def test_without_live_decodes_the_mask_changes_neither_pick_nor_reason():
    """Prefill-only serving has no decode contracts, so the landed
    attention-arm cells stay the control for this switch there."""
    view = _snap_with_contracts(
        cache_hits=[0, 20000, 0], pending=[1000, 5000, 90000],
        contracts=((), (), ()))
    for turn, length in ((1, 40000), (2, 24000), (2, 500)):
        req = _req(turn_depth=turn, input_length=length)
        plain = _plain_policy().route(req, view)
        masked = _safe_policy().route(req, view)
        assert masked.instance_idx == plain.instance_idx
        assert masked.reason == plain.reason
        assert "smetric_safe_redirected" not in masked.extra


# --- contract_safe_queue_budget: contract-safe is not a licence to ------
# --- stack a prefill behind a queue it could never clear -----------------


# --- store_rescue: pay the store onload only where the cold ranking -------
# --- cannot meet the budget anywhere ---------------------------------------

def _rescue_policy(**kw):
    return create("smetric", gate="budget_attention",
                  fallback="prefill_work_attention", drain_tps=21400,
                  store_rescue=True, **kw)


def _blocked_home(store_hit=60000, n=2, pending_others=None):
    """Home (idx 0) holds 60k of a 64k prompt but queues 100k tokens of
    work (4.7 s) ahead of a 5 s budget; the others are GPU-cold, so the
    cold price there is a 64k prefill (~17 s).  The store holds the home's
    prefix: onload 60k at 162k tok/s plus 4k of compute is ~2.2 s."""
    pending = [100000] + (pending_others or [0] * (n - 1))
    return _snap(cache_hits=[60000] + [0] * (n - 1), pending=pending,
                 store_hit=store_hit)


def test_store_rescue_moves_blocked_continuation_to_store_fit():
    view = _blocked_home()
    req = _req(input_length=64000, turn_depth=2)
    d = _rescue_policy().route(req, view)
    assert d.extra["smetric_gate"] == "overloaded"
    assert d.instance_idx == 1
    assert d.reason == "smetric_fallback_prefill_work_attention_store_rescue"
    assert d.extra["smetric_rescue_cold_best_s"] > 5.0
    assert d.extra["smetric_rescue_pool"] == 1
    assert d.extra["smetric_rescue_pred_s"] < 5.0


def test_store_rescue_prefers_the_fastest_fitting_engine():
    view = _blocked_home(n=3, pending_others=[20000, 0])
    req = _req(input_length=64000, turn_depth=2)
    d = _rescue_policy().route(req, view)
    assert d.instance_idx == 2
    assert d.extra["smetric_rescue_pool"] == 2


def test_store_rescue_is_silent_when_the_cold_ranking_fits():
    # An 8k continuation: cold on idx 1 is 0.6 s against a 1.5 s budget,
    # so the ranking already has an answer and the store is not priced.
    view = _snap(cache_hits=[6000, 0], pending=[100000, 0], store_hit=6000)
    req = _req(input_length=8000, turn_depth=2)
    d = _rescue_policy().route(req, view)
    assert d.instance_idx == 1
    assert d.reason == "smetric_fallback_prefill_work_attention"
    assert "smetric_rescue_pool" not in d.extra
    assert d.extra["smetric_rescue_cold_best_s"] <= 1.5


def test_store_rescue_never_fires_on_a_first_turn():
    view = _blocked_home()
    req = _req(input_length=64000, turn_depth=1)
    d = _rescue_policy().route(req, view)
    assert d.reason == "smetric_fallback_prefill_work_attention"
    assert d.instance_idx == 0          # the cold argmin, queue and all
    assert "smetric_rescue_cold_best_s" not in d.extra


def test_store_rescue_declines_when_the_store_cannot_meet_the_budget():
    view = _blocked_home(store_hit=10000)
    req = _req(input_length=64000, turn_depth=2)
    d = _rescue_policy().route(req, view)
    assert d.instance_idx == 0          # stays with the cold argmin: home
    assert d.reason == "smetric_fallback_prefill_work_attention"
    assert d.extra["smetric_rescue_pool"] == 0


def test_store_rescue_off_is_byte_identical_to_the_formal_arm():
    formal = create("smetric", gate="budget_attention",
                    fallback="prefill_work_attention", drain_tps=21400)
    req = _req(input_length=64000, turn_depth=2)
    d = formal.route(req, _blocked_home())
    assert d.instance_idx == 0
    assert d.reason == "smetric_fallback_prefill_work_attention"
    assert not any(k.startswith("smetric_rescue") for k in d.extra)
    # and where the rescue does not fire, the switched-on arm agrees
    small = _req(input_length=8000, turn_depth=2)
    view = _snap(cache_hits=[6000, 0], pending=[100000, 0], store_hit=6000)
    a, b = formal.route(small, view), _rescue_policy().route(small, view)
    assert (a.instance_idx, a.reason) == (b.instance_idx, b.reason)


def test_store_rescue_rejects_nonpositive_onload_rate():
    with pytest.raises(ValueError):
        create("smetric", store_rescue=True, store_load_tps=0.0)
