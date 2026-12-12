# The routing policy

`smetric` is the session-centric policy this repository ships (SSched in the
paper, Fig. 13 and Fig. 27). It is one class in
`src/ssched/scheduler/policy/smetric.py`; the paper's main arms, the
mechanism ablation and the hyperparameter sweep are parameter settings of
that class, listed in `artifact/configs/policies.yaml`.

## The rule

The replayer marks each request with its session turn in an HTTP header, so
the router knows whether a request is a session root or a follow-up without
keeping per-session state. The candidate home of a follow-up is the instance
with the highest local prefix hit.

A follow-up stays on its home when three tests pass:

1. **the TTFT budget** (`gate`): the prefill work queued there, plus this
   request's own remaining prefill, drains within `budget_gamma` times the
   request's own TTFT SLO (`budget_base_s + input / budget_input_tokens_per_s`);
2. **the eviction guard** (`hit_ratio`): the home's prefix hit still covers
   at least `hit_ratio` of the hit the request's history predicts, so the
   local cache has not been evicted underneath it;
3. **the decode-contract mask** (`contract_safe`, PD colocation only): the
   prefill's service seconds fit inside the remaining end-to-end budget of
   every live decode on that instance.

Anything else is placed by the `fallback` ranking over the candidates the
mask left. Session roots always go through the ranking: there is nothing to
stay with. The mask is a filter, never a reservation: it removes instances,
and when it removes all of them the request is placed anyway by the
configured ranking, with `_no_safe_engine` in the decision reason.

## Parameters

| Parameter | Meaning |
|---|---|
| `gate` | `overload` (stick while the home's load is within `overload` times the cluster mean; the prototype), `budget` (absolute TTFT budget in tokens), `budget_attention` (the same budget priced in attention-weighted work, Eq. 1 of the paper) |
| `fallback` | ranking for everything that does not stick: `load`, `lmetric`, `prefill_work_attention`, `lmetric_attention` |
| `budget_gamma` | SLACK in the paper: slack on the TTFT budget the gate tests against; `0` never sticks, `inf` always does |
| `hit_ratio` | HIT_RATIO in the paper: the eviction guard threshold |
| `drain_tps` | PREFILL_RATE in the paper: the instance's prefill rate in the gate's own units (tokens/s for `budget`, work/s for `budget_attention`), measured once per deployment |
| `attention_l_eq` | the context length at which attention FLOPs equal linear FLOPs for the served model (6923 for Qwen3-30B, 13568 for Qwen3-235B); the unit of `budget_attention` work |
| `contract_safe` | decode-contract mask, with `slo_base_s` / `slo_input_tokens_per_s` / `slo_tpot_s` naming the contract it protects |
| `store_rescue` | re-price a follow-up with the global-tier hit paid as an onload at `store_load_tps`, only when nothing meets the budget at the cold price (prefill-only arms) |
| `service_time_routing`, `service_fixed_s` | route by predicted service seconds from a per-request cost model (the Codex arm) |

`drain_tps`, `store_load_tps` and `attention_l_eq` are measured or derived
per deployment; `budget_gamma` and `hit_ratio` are the two tuned values, and
Fig. 26 of the paper sweeps both.

## The reported configurations

The arms are reproduced verbatim from `artifact/configs/policies.yaml`:

| Setup | Recipe | Parameters |
|---|---|---|
| 30B PD colocation | `ssched-30B-PD` | `gate: budget_attention`, `fallback: lmetric_attention`, `drain_tps: 21400`, `budget_gamma: 1.0`, `contract_safe: true`, `slo_tpot_s: 0.02` |
| 235B PD colocation | `ssched-235B-PD` | as above with `drain_tps: 13100`, `attention_l_eq: 13568`, `slo_tpot_s: 0.033` |
| 30B PD disaggregation | `ssched-30B-PO` | `gate: budget_attention`, `fallback: prefill_work_attention`, `drain_tps: 21400`, `store_rescue: true`, `store_load_tps: 162000` |
| Codex | `ssched-codex` | `gate: budget_attention`, `drain_tps: 25500`, `service_time_routing: true`, `store_load_tps: 150000` |

The mechanism ablation (Fig. 25) walks the class one step at a time, as the
recipes `basic` → `load-aware` → `slo-aware-*` → the full arm; the
sensitivity sweep (Fig. 26) changes `budget_gamma` or `hit_ratio` on the 30B
PD arm and holds everything else fixed.

The contract the mask protects (`slo_input_tokens_per_s: 8000`) is a
policy-side constant chosen per arm; the scored SLO lives in
`src/ssched/scoring/slo_convention.py` and routing never reads it.

## Telemetry

Every decision logs why it went where it did:

- `smetric_gate`: `first_turn`, `stick`, `overloaded` (the gate refused),
  `evicted` (the hit guard refused), `unsafe_home` (the mask refused);
- `smetric_stick_*`: the candidate home's hit, its estimate, and the load
  ratio or budget the gate compared;
- `smetric_safe_pool` and `smetric_safe_redirected`: how many instances the
  mask left, and whether it changed this placement;
- the decision `reason` carries the ranking that was used plus any suffix
  the mask, the rescue or a tie-break round-robin appended.

## Baselines

The registry also carries the three scoring baselines in `baselines.py`
(`lmetric`, `ali`, `load_balance_requests`) and four ports of external
routing systems documented in
[external routing baselines](external-routing-baselines.md). They share the
scheduler's staleness handling, retry, reservation and cache-shadow paths, so
a comparison isolates the routing rule.
