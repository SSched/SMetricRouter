"""Session-centric routing, with the paper's migration and load-model ablations.

Policy parameters for each workload live in artifact/configs. The proxy supplies
local prefix estimates, pending work, and decode state for each replica.
"""

from __future__ import annotations

import math
import time

from ..core import (
    ClusterSnapshot,
    QWEN3_30B_L_EQ,
    RequestContext,
    prefill_attention_moment,
)
from .base import Decision, register
from .service_cost import ServiceCostModel

# vLLM KV block, Dynamo's cost unit.  Both terms of ``l`` are divided by
# it, so it changes neither the argmin nor the mean-ratio gate; it is
# carried only to keep the numbers in Dynamo's units.
_DYNAMO_BLOCK_TOKENS = 16

# Context at which attention FLOPs equal linear FLOPs for one token; the
# derivation and the 6912-vs-6923 note live on core.QWEN3_30B_L_EQ.  Pass
# ``attention_l_eq`` for a differently shaped model; the shadow stores the
# L_EQ-free moment, so nothing is baked into the recorded state.
_QWEN3_30B_L_EQ = QWEN3_30B_L_EQ


def _lmetric_score(req: RequestContext, inst) -> float:
    """The registered ``lmetric`` baseline's score, f = P_i * BS_i.

    Written out rather than imported so this module stays readable
    against Fig. 13; ``test_smetric.py`` asserts it ranks candidates
    identically to the ``lmetric`` policy.
    """
    new_prefill = max(0, req.input_length - inst.cache_hit_tokens)
    return (inst.eff_pending_prefill() + new_prefill) * inst.eff_num_requests()


@register("smetric")
class SMetric:
    def __init__(
        self,
        overload: float = 2.0,
        hit_ratio: float = 0.5,
        gate: str = "overload",
        budget_gamma: float = 1.0,
        drain_tps: float = 2300.0,
        store_pricing: bool = False,
        service_time_routing: bool = False,
        service_fixed_s: float = .28,
        store_rescue: bool = False,
        store_load_tps: float = 162000.0,
        contract_safe: bool = False,
        slo_base_s: float = 1.0,
        slo_input_tokens_per_s: float = 8000.0,
        slo_tpot_s: float = 0.030,
        budget_base_s: float = 1.0,
        budget_input_tokens_per_s: float = 16000.0,
        fallback: str = "load",
        attention_l_eq: float = _QWEN3_30B_L_EQ,
        block_size: int = _DYNAMO_BLOCK_TOKENS,
        prefill_load_scale: float = 1.0,
        decode_active_request_weight: float = 0.0,
    ):
        if fallback not in (
            "load", "lmetric", "prefill_work_attention", "lmetric_attention",
        ):
            raise ValueError(f"unknown fallback {fallback!r}")
        if gate not in ("overload", "budget", "budget_attention"):
            raise ValueError(f"unknown gate {gate!r}")
        if attention_l_eq <= 0.0:
            raise ValueError("attention_l_eq must be positive")
        # Coerced, not just compared: the campaign spec is inline YAML and
        # PyYAML resolves a bare `inf` to the STRING "inf" (only `.inf` is
        # a float), which the arm files spell the same way for `overload`.
        budget_gamma = float(budget_gamma)
        if math.isnan(budget_gamma) or budget_gamma < 0.0:
            raise ValueError("budget_gamma must be non-negative")
        if drain_tps <= 0.0:
            raise ValueError("drain_tps must be positive")
        if budget_base_s < 0.0:
            raise ValueError("budget_base_s must be non-negative")
        if budget_input_tokens_per_s <= 0.0:
            raise ValueError("budget_input_tokens_per_s must be positive")
        overload = float(overload)
        if math.isnan(overload) or overload < 0.0:
            raise ValueError("overload must be non-negative")
        hit_ratio = float(hit_ratio)
        if hit_ratio < 0.0:
            raise ValueError("hit_ratio must be non-negative")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        for name, value in (
            ("prefill_load_scale", prefill_load_scale),
            ("decode_active_request_weight", decode_active_request_weight),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        self.overload = overload
        self.hit_ratio = hit_ratio
        self.gate = gate
        self.budget_gamma = float(budget_gamma)
        self.drain_tps = float(drain_tps)
        self.store_pricing = bool(store_pricing)
        if store_load_tps <= 0.0:
            raise ValueError("store_load_tps must be positive")
        self.store_rescue = bool(store_rescue)
        self.store_load_tps = float(store_load_tps)
        if slo_input_tokens_per_s <= 0.0:
            raise ValueError("slo_input_tokens_per_s must be positive")
        if slo_base_s < 0.0 or slo_tpot_s < 0.0:
            raise ValueError("slo_base_s and slo_tpot_s must be non-negative")
        self.contract_safe = bool(contract_safe)
        self.slo_base_s = float(slo_base_s)
        self.slo_input_tokens_per_s = float(slo_input_tokens_per_s)
        self.slo_tpot_s = float(slo_tpot_s)
        self.budget_base_s = float(budget_base_s)
        self.budget_input_tokens_per_s = float(budget_input_tokens_per_s)
        self.fallback = fallback
        self.attention_l_eq = float(attention_l_eq)
        self.block_size = int(block_size)
        self.prefill_load_scale = float(prefill_load_scale)
        self.decode_active_request_weight = float(decode_active_request_weight)

        self._service_cost = (ServiceCostModel(
            self.drain_tps, self.store_load_tps, self.attention_l_eq, service_fixed_s)
            if service_time_routing else None)

    def note_cache_result(self, request_id: str, cached_tokens: int | None):
        if self._service_cost is not None:
            self._service_cost.finish(request_id, cached_tokens)

    def _route_service_time(self, req, view):
        model = self._service_cost
        now = time.monotonic()
        insts = view.instances
        estimates = [model.estimate(req, inst) for inst in insts]
        queues = [model.queue_seconds(inst, now) for inst in insts]
        predictions = [q + (1 - e[2]) * e[0] + e[2] * e[1]
                       for q, e in zip(queues, estimates)]
        home = max(range(len(insts)), key=lambda i: (
            insts[i].cache_hit_tokens, -predictions[i]))
        fits = (req.turn_depth > 1
                and insts[home].cache_hit_tokens > self.hit_ratio * req.input_length
                and predictions[home] <= self._budget_s(req))
        if fits:
            selected = home
        else:
            best = min(predictions)
            tied = [i for i, value in enumerate(predictions) if value == best]
            selected = tied[view.next_rr() % len(tied)] if view.next_rr else tied[0]
        model.reserve(req, insts[selected], estimates[selected], now)
        return Decision(insts[selected].idx,
                        "smetric_service_stick" if fits else "smetric_service_move",
                        extra={
                            "service_candidate_seconds": [round(x, 4) for x in predictions],
                            "service_queue_seconds": [round(x, 4) for x in queues],
                            "service_store_loss": [round(e[2], 4) for e in estimates],
                            "service_home_idx": insts[home].idx,
                            "service_store_age_s": round(insts[selected].store_prefix_age_s, 3),
                            "service_budget_s": round(self._budget_s(req), 4),
                        })

    # --- Fig. 13 line 4: l = load(), Dynamo's parameterisation ---------
    def _load(self, inst) -> float:
        block = float(self.block_size)
        return (
            self.prefill_load_scale * max(0.0, inst.eff_pending_prefill()) / block
            + max(0.0, inst.eff_ongoing_decode()) / block
            + self.decode_active_request_weight * max(0.0, inst.eff_num_requests())
        )

    # --- Fig. 13 line 15 ----------------------------------------------
    def _not_overloaded(self, s: int, load: list[float]) -> bool:
        if math.isinf(self.overload):
            # OVERLOAD=inf is the ablation's "guard removed" endpoint;
            # inf * mean would be NaN on a fully idle cluster.
            return True
        mean_load = sum(load) / len(load)
        return load[s] <= self.overload * mean_load

    # --- gate="budget": the absolute replacement for line 15 ----------
    def _hit_tokens(self, inst) -> int:
        """Prefix this instance would not have to prefill.

        The store hit is a GLOBAL quantity -- the same on every instance --
        so it never changes which instance holds the largest hit, and Fig.
        13's argmax and eviction guard both stay GPU-only.  What it does
        change is the price of LEAVING: a spill target is not cold, it
        loads the prefix from the store.  Measured on the 30B-PO r14 cell,
        spilled continuations landed with 90.7% of the prompt already
        cached, 60.5 points of that from the store, while a store-blind
        score assumed they would prefill it all.  That over-pricing is why
        the spill preferred warm-but-queued instances: on the servable
        misses it took a median 5.25s of extra queue and picked the 5th
        emptiest instance out of 32 with 2 sitting idle.
        """
        hit = int(max(0, inst.cache_hit_tokens))
        if self.store_pricing:
            hit = max(hit, int(max(0, inst.store_hit_tokens)))
        return hit

    def _own_work(self, req: RequestContext, inst) -> float:
        """This request's own prefill cost here, in cold-token-equivalents."""
        uncached = int(max(0, req.input_length - self._hit_tokens(inst)))
        return uncached + prefill_attention_moment(
            uncached, req.input_length) / self.attention_l_eq

    # --- store rescue -------------------------------------------------
    def _budget_s(self, req: RequestContext) -> float:
        return self.budget_gamma * (
            self.budget_base_s
            + req.input_length / self.budget_input_tokens_per_s)

    def _predicted_s(self, req: RequestContext, inst, *, store: bool) -> float:
        """TTFT this engine would give: its backlog plus this request.

        ``store=False`` is the ranking's own price (GPU hit only, the
        rest computed cold).  ``store=True`` pays for the store hit beyond
        the GPU hit as an onload at ``store_load_tps`` and computes only
        what neither tier holds.
        """
        pending = inst.eff_pending_prefill_work(self.attention_l_eq)
        drain = self.drain_tps
        if not store:
            return (pending + self._own_work(req, inst)) / drain
        gpu = self._hit_tokens(inst)
        store_hit = int(max(0, min(int(inst.store_hit_tokens),
                                   req.input_length)))
        onload = max(0, store_hit - gpu)
        uncached = int(max(0, req.input_length - max(gpu, store_hit)))
        own = uncached + prefill_attention_moment(
            uncached, req.input_length) / self.attention_l_eq
        return (pending + own) / drain + onload / self.store_load_tps

    def _store_rescue_pick(
        self, req: RequestContext, view: ClusterSnapshot,
        cand: list[int], extra: dict,
    ) -> int | None:
        """The engine to rescue this continuation to, or None.

        Fires only when no candidate meets the budget at the cold price;
        then, among the candidates that meet it once the store hit is paid
        as an onload, the fastest predicted TTFT.  First turns never get
        here: their store hit is the same on every engine, so it cannot
        change the ranking.
        """
        budget = self._budget_s(req)
        cold_best = min(self._predicted_s(req, view.instances[pos], store=False)
                        for pos in cand)
        extra["smetric_rescue_cold_best_s"] = round(cold_best, 3)
        if cold_best <= budget:
            return None
        fits = [(self._predicted_s(req, view.instances[pos], store=True), pos)
                for pos in cand]
        fits = [(s, pos) for s, pos in fits if s <= budget]
        extra["smetric_rescue_pool"] = len(fits)
        if not fits:
            return None
        best = min(fits)
        extra["smetric_rescue_pred_s"] = round(best[0], 3)
        return best[1]

    # --- decode contracts ----------------------------------------------
    def _contract_blown(self, contract) -> bool:
        """Has this live decode already spent its whole E2E budget?

        Every term is backward-looking -- wall time elapsed, the prompt it
        arrived with, and the tokens it has actually emitted -- so this
        asks "has it already lost", never "will it lose".
        """
        budget_s = (
            self.slo_base_s
            + contract.input_length / self.slo_input_tokens_per_s
            + contract.emitted_tokens * self.slo_tpot_s
        )
        return contract.elapsed_s > budget_s


    def _own_seconds(self, req: RequestContext, inst) -> float:
        """The prefill seconds a live decode on ``inst`` would sit through
        before this request's prefill is done: this request's own work
        alone, priced in the gate's units, over the instance's drain.
        """
        if self.gate == "budget_attention":
            own = self._own_work(req, inst)
        else:
            own = max(0.0, float(req.input_length - inst.cache_hit_tokens))
        return own / self.drain_tps

    def _contract_balance_s(self, contract) -> float:
        """Seconds of stall this live decode can still absorb and stay
        inside its E2E budget for what it has emitted so far.  Every term
        is backward-looking (see ``_contract_blown``)."""
        return (
            self.slo_base_s
            + contract.input_length / self.slo_input_tokens_per_s
            + contract.emitted_tokens * self.slo_tpot_s
            - contract.elapsed_s
        )

    def _contract_safe(self, req: RequestContext, inst) -> bool:
        """Would landing this prefill on ``inst`` push no live decode there
        past its budget?  Streams already past it are exempt: the mask
        protects what can still be met, it never hunts for engines where
        everything is lost (that is the dump-site mechanism, and it is not
        this one)."""
        if not inst.decode_contracts:
            return True
        own_s = self._own_seconds(req, inst)
        for contract in inst.decode_contracts:
            balance_s = self._contract_balance_s(contract)
            if balance_s < 0.0:
                continue
            if own_s > balance_s:
                return False
        return True

    def _queue_fits_budget(self, req: RequestContext, inst) -> tuple[bool, dict]:
        """Does the prefill work queued ahead of this request fit its TTFT budget?

        ``eff_pending_prefill`` is max(engine feed, shadow reservations), so
        the online q is at least the value the offline AUC study measured on
        the feed alone -- the gate errs strict, never loose.
        """
        if self.gate == "budget_attention":
            q_tokens = (inst.eff_pending_prefill_work(self.attention_l_eq)
                        + self._own_work(req, inst))
        else:
            uncached = max(
                0.0, float(req.input_length - inst.cache_hit_tokens))
            q_tokens = max(0.0, inst.eff_pending_prefill()) + uncached
        drain = self.drain_tps
        predicted_s = q_tokens / drain
        budget_s = (
            self.budget_base_s
            + req.input_length / self.budget_input_tokens_per_s
        )
        return predicted_s <= self.budget_gamma * budget_s, {
            "smetric_gate_q_tokens": round(q_tokens, 1),
            "smetric_gate_drain_tps": round(drain, 1),
            "smetric_store_hit_tokens": int(max(0, inst.store_hit_tokens)),
            "smetric_gate_pred_s": round(predicted_s, 3),
            "smetric_gate_budget_s": round(budget_s, 3),
            "smetric_gate_ratio": round(predicted_s / budget_s, 3)
            if budget_s > 0 else None,
        }

    # --- Fig. 13 line 20 ----------------------------------------------
    def _session_not_evicted(
        self, req: RequestContext, s: int, hit: list[float]
    ) -> bool:
        return hit[s] > self.hit_ratio * self._est_hit(req)

    @staticmethod
    def _est_hit(req: RequestContext) -> float:
        return float(max(0, req.input_length))

    def route(self, req: RequestContext, view: ClusterSnapshot) -> Decision:
        if self._service_cost is not None:
            return self._route_service_time(req, view)
        insts = view.instances
        hit = [
            float(max(0, min(int(inst.cache_hit_tokens), req.input_length)))
            for inst in insts
        ]
        load = [self._load(inst) for inst in insts]
        s = max(range(len(insts)), key=lambda i: (hit[i], -i))

        est_hit = self._est_hit(req)
        mean_load = sum(load) / len(load)
        extra = {
            "smetric_turn": int(req.turn_depth),
            "smetric_stick_idx": int(insts[s].idx),
            "smetric_stick_hit_tokens": round(hit[s], 1),
            "smetric_est_hit_tokens": round(est_hit, 1),
            "smetric_stick_hit_ratio": (
                round(hit[s] / est_hit, 4) if est_hit > 0 else None
            ),
            "smetric_stick_load": round(load[s], 4),
            "smetric_mean_load": round(mean_load, 4),
            "smetric_stick_load_ratio": (
                round(load[s] / mean_load, 4) if mean_load > 0 else None
            ),
        }

        if self.gate in ("budget", "budget_attention"):
            fits, budget_extra = self._queue_fits_budget(req, insts[s])
            extra.update(budget_extra)
        else:
            fits = self._not_overloaded(s, load)

        # The decode-contract mask is ONE candidate filter, applied to the
        # home and to the spill targets alike: an engine is a legal place
        # for this prefill iff landing it there pushes no live decode past
        # its budget.  The stick test then asks nothing extra about the
        # home -- it asks whether the home is still a legal candidate.
        safe = None
        if self.contract_safe:
            safe = [pos for pos in range(len(insts))
                    if self._contract_safe(req, insts[pos])]
            extra["smetric_home_safe"] = s in safe

        if req.turn_depth == 1:
            extra["smetric_gate"] = "first_turn"
        elif not fits:
            extra["smetric_gate"] = "overloaded"
        elif not self._session_not_evicted(req, s, hit):
            extra["smetric_gate"] = "evicted"
        elif safe is not None and s not in safe:
            # The home's own cache makes this prefill cheap, and it is
            # still too long for a decode living there: the seconds it
            # would stall that stream are worth more than the hit.
            extra["smetric_gate"] = "unsafe_home"
        else:
            extra["smetric_gate"] = "stick"
            return Decision(insts[s].idx, "smetric_stick", extra=extra)

        return self._load_balance(req, view, load, extra, safe)

    # --- Fig. 13 lines 11-12 / 26-28 ----------------------------------
    def _load_balance(
        self,
        req: RequestContext,
        view: ClusterSnapshot,
        load: list[float],
        extra: dict,
        safe: list[int] | None = None,
    ) -> Decision:
        if self.fallback == "prefill_work_attention":
            scores = [inst.eff_pending_prefill_work(self.attention_l_eq)
                      + self._own_work(req, inst)
                      for inst in view.instances]
            reason = "smetric_fallback_prefill_work_attention"
        elif self.fallback == "lmetric":
            scores = [_lmetric_score(req, inst) for inst in view.instances]
            reason = "smetric_fallback_lmetric"
        elif self.fallback == "lmetric_attention":
            # lmetric's two factors, with the prefill factor priced by
            # attention work instead of token count: the unification
            # candidate for the two setups.  On PD the stream count is
            # what prices the prefill-decode collision (dropping it cost
            # 8.5pp); on PO the attention term is what beat Dynamo.  This
            # keeps both.
            scores = [(inst.eff_pending_prefill_work(self.attention_l_eq)
                       + self._own_work(req, inst)) * inst.eff_num_requests()
                      for inst in view.instances]
            reason = "smetric_fallback_lmetric_attention"
        else:
            scores = load
            reason = "smetric_fallback_load"
        cand = list(range(len(scores)))
        if safe is not None:
            extra["smetric_safe_pool"] = len(safe)
            if not safe:
                # Every engine holds a stream this prefill would push past
                # its budget.  Place it anyway (the fleet must keep
                # working) by the configured ranking, and say so.
                reason += "_no_safe_engine"
            elif len(safe) < len(cand):
                unmasked = min((scores[pos], pos) for pos in cand)[1]
                cand = safe
                # Redirected only if the ranking would have picked an
                # engine the mask removed; the readout's binding rate.
                extra["smetric_safe_redirected"] = unmasked not in safe
                reason += "_contract_safe"
        if self.store_rescue and req.turn_depth > 1:
            pos = self._store_rescue_pick(req, view, cand, extra)
            if pos is not None:
                return Decision(view.instances[pos].idx,
                                reason + "_store_rescue", extra=extra)
        keys = [(scores[pos], pos) for pos in cand]
        best = min(keys)
        tied = [key for key in keys if key[0] == best[0]]
        if len(tied) > 1 and view.next_rr is not None:
            pos = tied[view.next_rr() % len(tied)][1]
            reason += "_rr"
        else:
            pos = best[1]
        return Decision(view.instances[pos].idx, reason, extra=extra)
