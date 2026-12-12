from dataclasses import replace

import pytest

from ssched.scheduler.core import InstanceView, RequestContext, ClusterSnapshot
from ssched.scheduler.core import ClusterView
from ssched.scheduler.policy import create
from ssched.scheduler.policy.service_cost import ServiceCostModel


def _request(rid="r", length=100000):
    return RequestContext(rid, "s", length, (), turn_depth=2)


def test_prefill_only_completion_never_reserves_decode_context():
    view = ClusterView([{"engine_id":"e", "url":"http://e"}],prefill_only=True)
    req = _request()
    reservation = view.reserve(req,0)
    view.mark_prefill_done(reservation)
    snapshot = view.snapshot(req).instances[0]
    assert snapshot.eff_ongoing_decode() == 0
    assert snapshot.num_decoding_requests == 0
    assert snapshot.num_requests == 1
    view.release(reservation)
    assert view.snapshot(req).instances[0].num_requests == 0


def test_prefix_loss_feedback_excludes_new_prompt_tokens():
    model = ServiceCostModel(21400, 162000, 6923)
    inst = InstanceView("e", 0, cache_hit_tokens=0, store_hit_tokens=20000)
    req = _request()
    for i in range(40):
        req = replace(req, request_id=str(i))
        model.reserve(req, inst, model.estimate(req, inst), now=float(i))
        # 80% of the prompt is new; recovering the predicted 20k prefix
        # is a complete store success, not an 80% cache failure.
        model.finish(req.request_id, cached_tokens=20000, now=i+.1)
    assert model.estimate(req, inst)[2] < .03


def test_queued_work_does_not_age_before_the_head_completes():
    model = ServiceCostModel(21400, 162000, 6923)
    inst = InstanceView("e", 0)
    req = _request()
    estimate = model.estimate(req, inst)
    model.reserve(req, inst, estimate, now=0)
    head_only = model.queue_seconds(inst, now=1)
    model.reserve(replace(req, request_id="next"), inst, estimate, now=0)
    assert model.queue_seconds(inst, now=1) - head_only == pytest.approx(estimate[0])
    model.finish("r", None, now=100)
    assert model.queue_seconds(inst, now=100) == pytest.approx(estimate[0])
    model.finish("next", None, now=101)
    assert model.queue_seconds(inst, now=101) == 0


def test_unexpectedly_slow_request_keeps_remaining_work():
    model = ServiceCostModel(21400, 162000, 6923)
    inst = InstanceView("e", 0)
    req = _request()
    model.reserve(req, inst, model.estimate(req, inst), now=0)
    assert model.queue_seconds(inst, now=1000) > 0


def test_service_router_keeps_warm_home_but_leaves_real_cold_backlog():
    policy = create("smetric", service_time_routing=True, drain_tps=21400)
    warm = InstanceView("warm", 0, cache_hit_tokens=95000, store_hit_tokens=95000)
    empty = InstanceView("empty", 1, store_hit_tokens=95000)
    view = ClusterSnapshot(instances=[warm, empty])
    first = policy.route(_request(), view)
    assert first.instance_idx == 0
    policy.note_cache_result("r", 95000)
    model = policy._service_cost
    cold = _request("cold", 180000)
    cold_inst = InstanceView("warm", 0)
    import time
    model.reserve(cold, cold_inst, model.estimate(cold, cold_inst), time.monotonic())
    assert policy.route(_request("next"), view).instance_idx == 1
    policy.note_cache_result("cold", None)
    policy.note_cache_result("next", None)
    assert not model.pending
