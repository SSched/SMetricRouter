"""Scheduler core: ClusterView, RequestContext, and routing mechanics.

ClusterView is the mutable state owner; policies receive a read-only
ClusterSnapshot built per decision. It manages:
  - Per-instance shadow load counters with two-phase reservations
    (prefill → decode at first token, released at completion)
  - Per-instance shadow prefix-cache LRU over content-hashed 512-token
    blocks of the *prompt token ids* (same signal the engine caches on)
  - Session affinity table (session_id → instance idx)
  - The real engine-state feed (Redis): views expose eff_* accessors that
    take max(fresh Redis state, shadow reservation state). This preserves
    work dispatched by the scheduler but not yet admitted by the engine.

The router core owns retry/repair, reservation accounting, engine-state
polling, and the shared round-robin tie-break counter. Policies are pure
functions over (RequestContext, ClusterSnapshot).
"""

from __future__ import annotations

import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from ..state.schema import DEFAULT_MAX_AGE_S, EngineState
from ..trace.schema import HASH_BLOCK_TOKENS

# Fallback shadow-LRU capacity (512-token blocks) when the engine-state
# feed has not yet published gpu_blocks_total. Same default as the old
# proxy's SETTINGS.cache_capacity_blocks.
DEFAULT_CACHE_CAPACITY_BLOCKS = 200_000
_VLLM_BLOCK_TOKENS = 16
# Global store-shadow capacity (512-token blocks). Sized far above the
# ~333k realized-prefix blocks a 600s peak run inserts, so within one
# run it behaves as completion-insert-never-evict — the offline replay
# that validated this predictor (0.958 total ratio, 1.5% overestimate)
# used exactly that model. Long-horizon eviction fidelity is out of
# scope (store_aware_tiered_pricing_peak.md, risks).
DEFAULT_STORE_SHADOW_CAPACITY_BLOCKS = 2_000_000


def prefill_attention_moment(uncached_tokens: int, input_length: int) -> float:
    """The context-dependent half of a prefill's cost, in token^2.

    ``input_length`` is the request's TOTAL prompt length L, not the
    cached prefix -- the same quantity written two ways::

        n*c + n^2/2   (c = cached prefix)   ==   n*(L - n/2)   (L = c + n)

    i.e. n new tokens attending to an average context of c + n/2.

    A prefill appends ``n`` uncached tokens to a prompt of total length
    ``L``, so the cached prefix is ``L - n`` and the i-th new token
    attends to ``L - n + i`` keys.  Summed, the attention work is
    ``n * (L - n) + n^2/2 = n * (L - n/2)`` token-pairs, while the linear
    (QKV/proj/MLP) work is ``n`` tokens.  Both scale linearly in the
    model's per-token constants, so a prefill's cost in units of "one
    cold token" is

        n + n * (L - n/2) / L_EQ

    where ``L_EQ`` is the context at which attention FLOPs equal linear
    FLOPs for one token -- a property of the model shape alone.  For
    Qwen3-30B-A3B: linear = 2,717,908,992 MAC/token (per layer, QKV
    2048x5120 + O 4096x2048 + MoE 8 of 128 experts x 3 x 2048x768 =
    56,623,104, times 48 layers), attention = 393,216 MAC per (token,
    token-of-context) (QK^T and AV, 32 heads x 128 dim x 2 x 48 layers).
    Their ratio is 6912 tokens.  The shipped constant is 6923, 0.16%
    above that; see QWEN3_30B_L_EQ.

    This returns only the ``n * (L - n/2)`` moment, WITHOUT dividing by
    ``L_EQ``, so one accumulated shadow number serves models of different
    shape: each caller divides by its own ``L_EQ``.

    Why it matters: every load model in this repo has priced a prefill at
    ``n``.  Two instances each holding 4k queued tokens are NOT equally
    loaded when one is a cold 4k request and the other is 4k appended to
    a 60k reused prefix.  Measured over the 2026-08-19 cells the
    attention term is a x4.3 (30B-PO r14) to x5.1 (30B-PD r8) median
    multiplier on the queue, and it is why the fitted effective drain
    (2300 tok/s) sat 5.2x below the idle-curve peak: in these units the
    same fit lands at ~21.4k/s on BOTH setups.
    """
    n = max(0, int(uncached_tokens))
    if n == 0:
        return 0.0
    return float(n) * max(0.0, float(input_length) - n / 2.0)


# Context at which attention FLOPs equal linear FLOPs for one token of
# Qwen3-30B-A3B; see prefill_attention_moment for the arithmetic.  It lives
# here rather than in a policy because the calibration window measures
# service rates in these units and the policies must share the coordinate
# system.
#
# The shape calculation gives 6912.  6923 is what shipped and what every
# landed cell ran, and the two are 0.16% apart -- the cost ratio of a 4k
# append on a 60k prefix moves 7.732 -> 7.724 -- so the value stays put
# rather than making already-measured cells incomparable for no gain.  The
# empirical bracket below is three orders of magnitude wider than the
# discrepancy.
#
# The shape calculation is not the only evidence for the value.  Fitting
# TTFT = a + work(L_EQ)/rate on the queue-free decile of two landed runs
# (10463 prefills, 1040 in the clean subset) puts the residual minimum at
# L_EQ = 6923 exactly, and the correlation between the implied rate and the
# prompt length at rho = +0.10 there -- against -0.94 for the token-only
# model, +0.94 at L_EQ = 3000, and -0.79 at 10000.  The bracket is tight:
# CV 9.14% at 6923 vs 9.73% at 6000 and 10.08% at 8000.
QWEN3_30B_L_EQ = 6923.0


def prefill_work_units(
    uncached_tokens: int,
    input_length: int,
    l_eq: float = QWEN3_30B_L_EQ,
) -> float:
    """A prefill's cost in cold-token-equivalents: n + n*(L - n/2)/L_EQ."""
    n = max(0, int(uncached_tokens))
    if n == 0:
        return 0.0
    return n + prefill_attention_moment(n, input_length) / max(1.0, l_eq)



def block_hashes_of(token_ids: list[int] | None) -> tuple[int, ...]:
    """Content hashes of full 512-token prompt blocks (tail ignored).

    Uses tuple hashing like the old proxy: deterministic for int tuples
    within and across processes, and cheap enough for the hot path.
    """
    if not token_ids or len(token_ids) < HASH_BLOCK_TOKENS:
        return ()
    return tuple(
        hash(tuple(token_ids[i:i + HASH_BLOCK_TOKENS]))
        for i in range(0, len(token_ids) - HASH_BLOCK_TOKENS + 1,
                       HASH_BLOCK_TOKENS)
    )


@dataclass(frozen=True)
class RequestContext:
    request_id: str
    session_id: str | None
    input_length: int
    block_hashes: tuple[int, ...]  # from block_hashes_of(prompt token ids)
    # Full prompt-token sequence for policies whose upstream algorithm uses a
    # token radix tree (currently the faithful AIBrix Preble baseline).  The
    # existing policies continue to consume only lengths/block hashes.
    token_ids: tuple[int, ...] = ()
    # Current request's already-observed position in its agent conversation.
    # Providers can infer this from conversation state; the benchmark carries
    # the trace's current-turn annotation in a homogeneous request header.
    turn_depth: int = 1


@dataclass(frozen=True)
class DecodeContract:
    """Backward-looking state of one live decode's E2E SLO contract."""

    elapsed_s: float
    input_length: int
    emitted_tokens: int
    turn_depth: int = 1
    request_id: str = ""


@dataclass
class InstanceView:
    """Per-instance snapshot handed to policies. Read-only by convention."""
    engine_id: str
    idx: int
    cache_hit_tokens: int = 0
    num_requests: int = 0          # shadow
    ongoing_tokens: int = 0        # shadow
    pending_prefill_tokens: int = 0  # shadow
    # sum of n*(L - n/2) over the prefills queued here (shadow), i.e. the
    # attention moment of pending_prefill_tokens.  Divide by the model's
    # L_EQ for token-equivalents; see prefill_attention_moment.
    pending_prefill_attention: float = 0.0  # shadow
    # Same moment over the COMPUTE part of that backlog only -- the queued
    # tokens neither tier holds, which the engine must actually prefill.
    # pending_prefill_attention covers every uncached token including the
    # ones the store will hand over; those are an onload, not a prefill,
    # and they do no attention work.  Kept as a second accumulator rather
    # than by scaling the first, because the moment is quadratic in n and
    # a proportional split is wrong by up to 2x.
    pending_prefill_compute_attention: float = 0.0  # shadow
    ongoing_decode_tokens: int = 0   # shadow
    num_decoding_requests: int = 0   # shadow; first token..stream end
    # Wall-clock age of each live decode stream, measured from its first
    # token. This is strictly backward-looking: unlike requested/final
    # output length, it contains no information about future generation.
    decode_age_s: tuple[float, ...] = ()
    # (age_s, output_tokens_streamed) per live decode stream — the raw
    # material for a stream's accumulated TPOT slack
    # (tokens * slo_tpot_s - age).  Both components are proxy
    # observations of what already happened; nothing here predicts
    # future output.  Shadow-only, like decode_age_s.
    decode_streams: tuple[tuple[float, int], ...] = ()
    # Full E2E-contract inputs for each live stream. elapsed_s starts at
    # router reservation, input_length is known at arrival, and emitted_tokens
    # counts only chunks already forwarded to the client.
    decode_contracts: tuple[DecodeContract, ...] = ()
    # Store-tier signals (shadow-only; the engine feed has no store
    # dimension). store_hit_tokens is this request's prefix hit against
    # the GLOBAL store shadow (same value on every instance);
    # pending_store_tokens is the subset of this instance's
    # pending_prefill_tokens expected to be served by store load rather
    # than model prefill. Legacy policies ignore both.
    store_hit_tokens: int = 0
    store_prefix_age_s: float = 0.0
    pending_store_tokens: int = 0
    real_state: EngineState | None = None  # fresh feed only, else None
    prefill_only: bool = False

    # eff_*: max(fresh Redis state, shadow reservation state). Redis can
    # lag scheduler admission, while shadow can lag engine phase changes;
    # max avoids either source making a busy instance look artificially idle.
    def eff_num_requests(self) -> float:
        shadow = max(0, self.num_requests)
        rs = self.real_state
        if rs is None:
            return shadow
        real = max(0, rs.num_running) + max(0, rs.num_waiting)
        return max(real, shadow)

    def eff_pending_prefill(self) -> float:
        shadow = max(0, self.pending_prefill_tokens)
        rs = self.real_state
        if rs is None:
            return shadow
        return max(max(0, rs.pending_prefill_tokens), shadow)

    def eff_pending_prefill_work(self, l_eq: float) -> float:
        """Pending prefill in cold-token-equivalents, attention included.

        The token count keeps the usual max(engine, shadow) authority;
        only the CONTEXT PROFILE of that backlog comes from the shadow,
        because the engine feed publishes a token count with no context
        dimension.  When the engine reports more tokens than the shadow
        knows about, the shadow's measured context profile is scaled onto
        the engine's number rather than assumed context-free.

        Blind spot, stated rather than hidden: with an empty shadow
        ledger and a non-empty engine backlog this degrades to the plain
        token count, i.e. it under-prices.  That is the direction the old
        model was already wrong in, never a new over-estimate.
        """
        tokens = self.eff_pending_prefill()
        att = max(0.0, self.pending_prefill_attention)
        shadow_tokens = max(0, self.pending_prefill_tokens)
        if att > 0.0 and shadow_tokens > 0 and tokens > shadow_tokens:
            att *= tokens / shadow_tokens
        return tokens + att / max(1.0, l_eq)

    def eff_pending_work_split(self, l_eq: float) -> tuple[float, float]:
        """(compute work, store tokens) of the pending backlog.

        The gate charges the whole backlog at the engine's prefill drain.
        That is right only where the backlog IS prefill.  Measured on the
        codex SWE-Bench-Pro trace at the n487 peak rung, 85.6% of
        `uncached` arrives from the global tier as an onload (Ali r14:
        49.4%), and an onload runs at store_load_tps -- measured 148,616
        tok/s against a drain of 24,824 work/s.  Charging it at the drain
        priced an idle instance's backlog at 34 s of work while the engine
        reported `pending_prefill_tokens == 0`, and the gate spilled 54% of
        continuations off homes whose GPU hit was 97%.

        Returns the two halves so a caller can price each at its own rate.
        `_predicted_s` already splits the INCOMING request this way; this
        is the same decomposition for what is already queued.
        """
        tokens = self.eff_pending_prefill()
        store = min(float(self.eff_pending_store()), tokens)
        att = max(0.0, self.pending_prefill_compute_attention)
        shadow_tokens = max(0, self.pending_prefill_tokens)
        if att > 0.0 and shadow_tokens > 0 and tokens > shadow_tokens:
            att *= tokens / shadow_tokens
        return (tokens - store) + att / max(1.0, l_eq), store

    def eff_pending_store(self) -> float:
        """Store-load share of the pending backlog (shadow-only: the
        engine feed cannot distinguish store-hit from model-prefill
        tokens, so there is no real-state counterpart to blend)."""
        return max(0, self.pending_store_tokens)

    def eff_ongoing_decode(self) -> float:
        if self.prefill_only:
            return 0.0
        shadow = max(0, self.ongoing_decode_tokens)
        rs = self.real_state
        if rs is None:
            return shadow
        return max(max(0, rs.ongoing_decode_tokens), shadow)

    def eff_active_decodes(self) -> float:
        """Blend engine-published and reservation-tracked decode counts."""
        shadow = max(0.0, float(self.num_decoding_requests))
        rs = self.real_state
        if rs is None:
            return shadow
        return max(float(max(0, rs.decode_active_requests)), shadow)

    def measured_decode_gap_s(self) -> float | None:
        """Engine-measured decode service cadence (EMA of the interval
        between consecutive single-token steps of the same request) —
        i.e. the TPOT the instance is *actually* delivering right now.
        None when no fresh engine feed is available; shadow state has no
        counterpart, so callers must handle the missing branch rather
        than substitute a modelled value."""
        rs = self.real_state
        if rs is None:
            return None
        gap = float(rs.decode_service_gap_ema_s)
        return gap if gap > 0.0 else None

    def eff_ongoing_tokens(self) -> float:
        shadow = max(0, self.ongoing_tokens)
        rs = self.real_state
        if rs is None:
            return shadow
        real = (max(0, rs.pending_prefill_tokens)
                + max(0, rs.ongoing_decode_tokens))
        return max(real, shadow)


@dataclass
class ClusterSnapshot:
    """Per-decision view passed to policies."""
    instances: list[InstanceView]
    affinity_instance: int | None = None
    rng: random.Random | None = None
    # Shared round-robin tie-break counter (call only on ties; the call
    # sequence, hence the outcome, is deterministic per request order).
    next_rr: Callable[[], int] | None = None


class ShadowCache:
    """Shadow prefix-cache LRU over content-hashed 512-token blocks."""

    def __init__(self, capacity_blocks: int):
        self.capacity = capacity_blocks
        self._blocks: OrderedDict[int, float] = OrderedDict()

    def prefix_hit_len(self, block_hashes: tuple[int, ...]) -> int:
        """Longest prefix match in blocks. Read-only — does NOT mutate LRU."""
        hit = 0
        for bh in block_hashes:
            if bh not in self._blocks:
                break
            hit += 1
        return hit

    def touch(self, block_hashes: tuple[int, ...]) -> None:
        """Promote matched prefix blocks (call for the chosen instance)."""
        for bh in block_hashes:
            if bh not in self._blocks:
                break
            self._blocks.move_to_end(bh)

    def insert(self, block_hashes: tuple[int, ...]) -> None:
        now = time.monotonic()
        for bh in block_hashes:
            self._blocks[bh] = now
            self._blocks.move_to_end(bh)
        while len(self._blocks) > self.capacity:
            self._blocks.popitem(last=False)

    def prefix_age_s(self, block_hashes: tuple[int, ...]) -> float:
        oldest = time.monotonic()
        for bh in block_hashes:
            if bh not in self._blocks:
                break
            oldest = min(oldest, self._blocks[bh])
        return max(0., time.monotonic() - oldest)

    def __len__(self) -> int:
        return len(self._blocks)


@dataclass
class _InstanceEntry:
    """Mutable per-instance state owned by ClusterView."""
    engine_id: str
    url: str
    idx: int
    cache: ShadowCache
    num_requests: int = 0
    ongoing_tokens: int = 0
    pending_prefill_tokens: int = 0
    # Attention moment of the same backlog: sum of n*(L - n/2) over the
    # prefills queued here.  Maintained beside the token count because
    # the engine feed has no context dimension to publish.
    pending_prefill_attention: float = 0.0
    # Same moment restricted to the tokens neither tier holds.
    pending_prefill_compute_attention: float = 0.0
    # Subset of pending_prefill_tokens expected to load from the external
    # store instead of model prefill (store-shadow prefix hit beyond the
    # instance's own GPU shadow hit at reserve time).
    pending_store_tokens: int = 0
    ongoing_decode_tokens: int = 0
    num_decoding_requests: int = 0
    # request_id -> first-token wall clock for streams in decode.
    decode_started_at: dict[str, float] = field(default_factory=dict)
    # request_id -> output tokens streamed so far (proxy-observed).
    decode_tokens_seen: dict[str, int] = field(default_factory=dict)
    # Request-arrival clock and input size needed for the full E2E contract.
    decode_dispatched_at: dict[str, float] = field(default_factory=dict)
    decode_input_lengths: dict[str, int] = field(default_factory=dict)
    decode_turn_depths: dict[str, int] = field(default_factory=dict)
    real_state: EngineState | None = None
    real_state_received_at: float = 0.0

    def clamp(self) -> None:
        self.num_requests = max(0, self.num_requests)
        self.ongoing_tokens = max(0, self.ongoing_tokens)
        self.pending_prefill_tokens = max(0, self.pending_prefill_tokens)
        self.pending_prefill_attention = max(
            0.0, self.pending_prefill_attention)
        self.pending_prefill_compute_attention = min(
            max(0.0, self.pending_prefill_compute_attention),
            self.pending_prefill_attention)
        self.pending_store_tokens = max(
            0, min(self.pending_store_tokens, self.pending_prefill_tokens))
        self.ongoing_decode_tokens = max(0, self.ongoing_decode_tokens)
        self.num_decoding_requests = max(0, self.num_decoding_requests)


_PREFILL = "prefill"
_DECODE = "decode"
_PREFILL_FINISHED = "prefill_finished"
_RELEASED = "released"


@dataclass
class Reservation:
    """Two-phase shadow reservation (old proxy parity):

    reserve:            ongoing_tokens += input, pending_prefill += uncached
                        (store_tokens of which also enter pending_store)
    mark_prefill_done:  pending_prefill -= uncached, ongoing_decode += input
    release:            undo whichever phase is active
    """
    idx: int
    input_length: int
    uncached_tokens: int
    # n*(L - n/2) for this prefill, so the two-phase accounting subtracts
    # exactly what reserve() added (see prefill_attention_moment).
    attention_moment: float = 0.0
    # Same moment over uncached_tokens - store_tokens, so the two-phase
    # accounting subtracts exactly what reserve() added to the compute
    # accumulator.
    compute_attention_moment: float = 0.0
    # Store-load share of uncached_tokens (store-shadow hit beyond the
    # GPU shadow hit). 0 unless store-aware accounting is enabled.
    store_tokens: int = 0
    phase: str = _PREFILL
    request_id: str = ""
    turn_depth: int = 1
    dispatched_at: float = 0.0


class ClusterView:
    """The router core state: shadow counters, caches, affinity, feed."""

    def __init__(
        self,
        instances: list[dict[str, Any]],
        *,
        default_cache_capacity_blocks: int = DEFAULT_CACHE_CAPACITY_BLOCKS,
        store_shadow: bool = False,
        store_shadow_capacity_blocks: int = (
            DEFAULT_STORE_SHADOW_CAPACITY_BLOCKS),
        seed: int = 0,
        prefill_only: bool = False,
    ):
        self._prefill_only = prefill_only
        self._instances: list[_InstanceEntry] = []
        for i, cfg in enumerate(instances):
            cap = cfg.get("cache_capacity_blocks",
                          default_cache_capacity_blocks)
            entry = _InstanceEntry(
                engine_id=cfg["engine_id"],
                url=cfg["url"],
                idx=i,
                cache=ShadowCache(cap),
            )
            self._instances.append(entry)
        # Global store shadow: block hashes whose KV any instance has
        # written to the external store (completion-insert, same event
        # as record_prefix — zero new RPCs). None = store-blind.
        self._store_shadow: ShadowCache | None = (
            ShadowCache(store_shadow_capacity_blocks)
            if store_shadow else None)
        self._affinity: dict[str, int] = {}
        self._rng = random.Random(seed)
        self._rr_counter = 0

    @property
    def n_instances(self) -> int:
        return len(self._instances)

    def url_of(self, idx: int) -> str:
        return self._instances[idx].url

    def engine_id_of(self, idx: int) -> str:
        return self._instances[idx].engine_id

    def _next_rr(self) -> int:
        self._rr_counter += 1
        return self._rr_counter

    def snapshot(
        self,
        req: RequestContext,
        *,
        exclude: set[int] | None = None,
    ) -> ClusterSnapshot:
        """Build the per-decision view; `exclude` drops failed instances."""
        now = time.time()
        store_hit_tokens = (
            self._store_shadow.prefix_hit_len(req.block_hashes)
            * HASH_BLOCK_TOKENS
            if self._store_shadow is not None else 0)
        store_prefix_age = (self._store_shadow.prefix_age_s(req.block_hashes)
                            if self._store_shadow is not None else 0.)
        views: list[InstanceView] = []
        for inst in self._instances:
            if exclude and inst.idx in exclude:
                continue
            pending_prefill = inst.pending_prefill_tokens
            pending_store = inst.pending_store_tokens
            views.append(InstanceView(
                engine_id=inst.engine_id,
                idx=inst.idx,
                prefill_only=self._prefill_only,
                cache_hit_tokens=(inst.cache.prefix_hit_len(req.block_hashes)
                                  * HASH_BLOCK_TOKENS),
                num_requests=inst.num_requests,
                ongoing_tokens=inst.ongoing_tokens,
                pending_prefill_tokens=pending_prefill,
                pending_prefill_attention=inst.pending_prefill_attention,
                pending_prefill_compute_attention=(
                    inst.pending_prefill_compute_attention),
                ongoing_decode_tokens=inst.ongoing_decode_tokens,
                num_decoding_requests=inst.num_decoding_requests,
                decode_age_s=tuple(sorted(
                    max(0.0, now - started)
                    for started in inst.decode_started_at.values())),
                decode_streams=tuple(
                    (max(0.0, now - started),
                     inst.decode_tokens_seen.get(rid, 0))
                    for rid, started in inst.decode_started_at.items()),
                decode_contracts=tuple(
                    DecodeContract(
                        elapsed_s=max(
                            0.0,
                            now - inst.decode_dispatched_at.get(rid, now),
                        ),
                        input_length=inst.decode_input_lengths.get(rid, 0),
                        emitted_tokens=inst.decode_tokens_seen.get(rid, 0),
                        turn_depth=inst.decode_turn_depths.get(rid, 1),
                        request_id=rid,
                    )
                    for rid in sorted(inst.decode_started_at)
                ),
                store_hit_tokens=store_hit_tokens,
                store_prefix_age_s=store_prefix_age,
                pending_store_tokens=pending_store,
                # Adoption nulls stale records only when the poll loop
                # delivers; a frozen feed (poll death or a hung read) leaves
                # the last record in place, so re-check its age on the
                # router's receipt clock here.  A record injected without a
                # receipt stamp (tests) passes through unchanged.
                real_state=(
                    inst.real_state
                    if inst.real_state is not None
                    and (inst.real_state_received_at <= 0.0
                         or now - inst.real_state_received_at
                         <= DEFAULT_MAX_AGE_S)
                    else None),
            ))

        affinity_idx = (self._affinity.get(req.session_id)
                        if req.session_id else None)
        if affinity_idx is not None and (
                affinity_idx >= len(self._instances)
                or (exclude and affinity_idx in exclude)):
            affinity_idx = None

        return ClusterSnapshot(
            instances=views,
            affinity_instance=affinity_idx,
            rng=self._rng,
            next_rr=self._next_rr)

    # --- Two-phase shadow reservations -------------------------------------

    def reserve(self, req: RequestContext, idx: int) -> Reservation:
        inst = self._instances[idx]
        gpu_hit = (inst.cache.prefix_hit_len(req.block_hashes)
                   * HASH_BLOCK_TOKENS)
        uncached = max(0, req.input_length - gpu_hit)
        store_tokens = 0
        if self._store_shadow is not None and uncached > 0:
            store_hit = (self._store_shadow.prefix_hit_len(req.block_hashes)
                         * HASH_BLOCK_TOKENS)
            # Store hit beyond the local GPU hit: expected to be loaded,
            # not model-prefilled. Capped at uncached by construction
            # only when store_hit <= input_length, so clamp anyway.
            store_tokens = min(uncached, max(0, store_hit - gpu_hit))
        inst.num_requests += 1
        inst.ongoing_tokens += req.input_length
        moment = prefill_attention_moment(uncached, req.input_length)
        compute_moment = prefill_attention_moment(
            max(0, uncached - store_tokens), req.input_length)
        inst.pending_prefill_tokens += uncached
        inst.pending_prefill_attention += moment
        inst.pending_prefill_compute_attention += compute_moment
        inst.pending_store_tokens += store_tokens
        inst.cache.touch(req.block_hashes)
        res = Reservation(idx=idx, input_length=req.input_length,
                          uncached_tokens=uncached,
                          attention_moment=moment,
                          compute_attention_moment=compute_moment,
                          store_tokens=store_tokens,
                          request_id=req.request_id,
                          turn_depth=req.turn_depth,
                          dispatched_at=time.time())
        return res

    def mark_prefill_done(
        self,
        res: Reservation,
    ) -> None:
        if res.phase != _PREFILL:
            return
        inst = self._instances[res.idx]
        inst.pending_prefill_tokens -= res.uncached_tokens
        inst.pending_prefill_attention -= res.attention_moment
        inst.pending_prefill_compute_attention -= res.compute_attention_moment
        inst.pending_store_tokens -= res.store_tokens
        if self._prefill_only:
            inst.clamp()
            res.phase = _PREFILL_FINISHED
            return
        inst.ongoing_decode_tokens += res.input_length
        inst.num_decoding_requests += 1
        inst.decode_started_at[res.request_id] = time.time()
        inst.decode_tokens_seen[res.request_id] = 1
        inst.decode_dispatched_at[res.request_id] = res.dispatched_at
        inst.decode_input_lengths[res.request_id] = res.input_length
        inst.decode_turn_depths[res.request_id] = res.turn_depth
        inst.clamp()
        res.phase = _DECODE

    def note_decode_progress(
        self,
        res: Reservation,
        tokens_seen: int,
    ) -> None:
        """Update a live stream's proxy-observed output token count.
        Cheap (dict store); the streaming loop calls it per chunk."""
        if res.phase != _DECODE:
            return
        inst = self._instances[res.idx]
        inst.decode_tokens_seen[res.request_id] = tokens_seen

    def release(self, res: Reservation) -> None:
        if res.phase == _RELEASED:
            return
        inst = self._instances[res.idx]
        if res.phase == _PREFILL:
            inst.pending_prefill_tokens -= res.uncached_tokens
            inst.pending_prefill_attention -= res.attention_moment
            inst.pending_prefill_compute_attention -= (
                res.compute_attention_moment)
            inst.pending_store_tokens -= res.store_tokens
        elif res.phase == _DECODE:
            inst.ongoing_decode_tokens -= res.input_length
            inst.num_decoding_requests -= 1
            inst.decode_started_at.pop(res.request_id, None)
            inst.decode_tokens_seen.pop(res.request_id, None)
            inst.decode_dispatched_at.pop(res.request_id, None)
            inst.decode_input_lengths.pop(res.request_id, None)
            inst.decode_turn_depths.pop(res.request_id, None)
        inst.ongoing_tokens -= res.input_length
        inst.num_requests -= 1
        inst.clamp()
        res.phase = _RELEASED

    def record_prefix(self, idx: int, block_hashes: tuple[int, ...]) -> None:
        """After completion: insert the realized prefix (prompt + output).
        The same receipt feeds the global store shadow — in store mode
        LMCache writes every prefilled block to the external store, so a
        completed stream implies the blocks are store-resident."""
        self._instances[idx].cache.insert(block_hashes)
        if self._store_shadow is not None:
            self._store_shadow.insert(block_hashes)

    # --- Affinity -----------------------------------------------------------

    def set_affinity(self, session_id: str, idx: int) -> None:
        self._affinity[session_id] = idx

    def get_affinity(self, session_id: str | None) -> int | None:
        if session_id is None:
            return None
        return self._affinity.get(session_id)

    @property
    def affinity_size(self) -> int:
        return len(self._affinity)

    # --- Engine-state feed ----------------------------------------------------

    def update_engine_states(self, states: dict[str, EngineState]) -> None:
        """Adopt fresh feed records (stale/missing → None) and, when the
        engine publishes its real KV capacity, size the shadow LRU to it."""
        for inst in self._instances:
            st = states.get(inst.engine_id)
            if st is None or st.is_stale():
                inst.real_state = None
                continue
            inst.real_state = st
            inst.real_state_received_at = time.time()
            if st.gpu_blocks_total > 0:
                inst.cache.capacity = max(
                    1, st.gpu_blocks_total * _VLLM_BLOCK_TOKENS
                    // HASH_BLOCK_TOKENS)

    def debug_state(self) -> list[dict[str, Any]]:
        """Per-instance counters for /admin/state and tests."""
        return [{
            "engine_id": inst.engine_id,
            "url": inst.url,
            "num_requests": inst.num_requests,
            "ongoing_tokens": inst.ongoing_tokens,
            "pending_prefill_tokens": inst.pending_prefill_tokens,
            "pending_store_tokens": inst.pending_store_tokens,
            "ongoing_decode_tokens": inst.ongoing_decode_tokens,
            "num_decoding_requests": inst.num_decoding_requests,
            "decode_ages_s": [
                max(0.0, time.time() - started)
                for started in inst.decode_started_at.values()
            ],
            "shadow_cache_blocks": len(inst.cache),
            "real_state_fresh": inst.real_state is not None,
        } for inst in self._instances]
