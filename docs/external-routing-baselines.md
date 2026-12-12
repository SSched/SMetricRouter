# External routing baselines

The scheduler includes four policy-level ports for controlled comparisons
with external routing systems.  Their source revisions are frozen to:

- llm-d inference scheduler `08dce7a47a83ffffe83dd03fc522b8bc000647db`;
- AIBrix `e397f9866e19866abd943b93244f3dd03b5873cb`;
- NVIDIA Dynamo `f7de8eb87cf2332c3fc535779ff26eb1f5d438e8`
  (`lib/kv-router/src/scheduling/`, cost-model defaults and selector
  formula re-verified against this commit on 2026-08-25).

These are policy ports inside ssched's single-router system boundary, not
deployments of the upstream Kubernetes gateways.  Retry, request forwarding,
engine polling, and stream accounting remain the common ssched mechanisms.

The llm-d repository is `github.com/llm-d/llm-d-inference-scheduler` (the
project now calls itself "llm-d Router"); every upstream path quoted below is
relative to the frozen commit above and can be read at
`https://github.com/llm-d/llm-d-inference-scheduler/blob/08dce7a47a83ffffe83dd03fc522b8bc000647db/<path>`.
Every llm-d arm ports a profile that upstream ships, with upstream's scorer
weights.

## Load signal

Wherever an upstream policy reads its own in-flight, running, or waiting
counter, the port reads the scheduler's `eff_num_requests`: the maximum of
the engine-published running+waiting count and the router's
dispatch-to-stream-end reservation ledger.  This is one deliberate, uniform
substitution.  It is at least as fresh as any upstream counter (the ledger
sees dispatched work the engine feed has not published yet), and it is the
same quantity `smetric`'s own load terms read, so input parity holds in both
directions.  The one exception is the predicted-latency port, described in
its own section.

## `llmd_session_load`

This is llm-d's `payload-agnostic` well-known profile, shipped in the
upstream Helm chart at
`config/charts/routerlib/templates/_config.yaml` (the `payload-agnostic.yaml`
entry, with a golden test in `test/integration/epp/wellknown_configs_test.go`):
session-affinity scorer weight one plus active-request scorer weight one.
The load term is upstream's, not an ssched addition — a session scorer alone
scores every non-owner zero, so a request whose session has no owner yet would
be placed at random.

The affinity owner gets one and other instances zero
(`pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity/session_affinity.go`).
Idle instances get active-request score one; busy instances get
`(max_count - count) / max_count`, upstream's formula at its default
`idleThreshold: 0` and `maxBusyScore: 1.0`
(`pkg/epp/framework/plugins/scheduling/scorer/activerequest/active_request.go`),
where `count` is the shared load signal above (upstream reads the EPP
in-flight attribute).  Consequently a maximally loaded owner ties, rather
than dominates, an idle alternative.

ssched supplies the affinity owner from its completion-driven session table
instead of llm-d's client-carried, base64-encoded pod token.  The routing score
and selection rule are unchanged once an owner exists.

## `aibrix_preble`

This ports AIBrix `prefix-cache-preble`, including its policy-owned compressed
radix tree, route-time speculative placement update, and sliding-window cost
history.  The following upstream defaults are intentionally not re-profiled:

| Parameter | Value |
|---|---:|
| Cost model | V100 / Mistral-7B coefficients |
| Assumed decode length | 45 tokens |
| Missing decode time | 0.15 seconds/token |
| History window | 3 minutes |
| Radix-node TTL | 5 minutes |
| Prefix branch | strict match ratio `> 0.5` |
| Load-imbalance branch | running-request spread `> 8` |

The source default for the last threshold is eight in the frozen AIBrix
commit, even though some upstream documentation still says sixteen.  The
running-request spread is computed on the shared load signal above
(upstream counts running requests only).

AIBrix receives text and re-tokenizes it with `cl100k_base`.  ssched traces
carry model token ids but not original text, so this port uses the replayed
token-id sequence directly.  This preserves the trace's prefix relationships
but is not byte-for-byte reproduction of AIBrix tokenization.  Results should
therefore be described as the fixed AIBrix policy migrated to the target
workload, not a re-profiled or best-case Preble implementation.

## `dynamo_prefill_router`

This ports NVIDIA Dynamo's prefill-pool KV router cost: a per-candidate
logit combining queued prefill blocks, per-tier cache credit, and decode
cost, taking the argmin (upstream's `router_temperature` defaults to zero,
so the softmax path is off).

The shape of the upstream cost matters and is preserved: the raw prefill
term is cache-INDEPENDENT, and all cache credit is applied once afterwards
in block units with per-tier weights, so a host-tier hit is credited at
0.75 and still costs a quarter of a fresh block.  Tier mapping for this
cluster is `device` = the instance's own GPU prefix cache and `host` = the
shared global-tier store; the deployment has no disk tier, so
`disk_cache_hit_weight` is not carried.  The pinned commit also carries a
`shared_cache_multiplier * shared_beyond_device_blocks` term the port does
not model; it belongs to the host-tier family, and the shipped comparison
runs with `host_cache_hit_weight: 0.0`, which zeroes that whole surface.
Exact score ties use the scheduler's shared seeded round-robin; upstream's
argmin takes Rust map iteration order, which is arbitrary rather than a
fixed rotation.


## `llmd_predicted_latency`

llm-d's other shipped profile, and the only TTFT-based arm in the set: the
`router.latencyPredictor.enabled` branch of the same Helm chart
(`config/charts/routerlib/templates/_config.yaml`) at the same frozen
commit as the two arms above.  Upstream wires it as

```text
predicted-latency-producer
  -> prefix-cache-affinity-filter  (strict 0.99, ttftSource=latencyPredictor)
  -> slo-headroom-tier-filter      (99% positive tier / 1% negative)
  -> prefix-cache-affinity-filter  (loose 0.80, same TTFT gate)
  -> latency-scorer                (headroom = SLO - predicted)
  -> weighted-random-picker        (A-Res sampling on the scores)
```

and the sidecar those predictions come from is open source as well
(`github.com/llm-d/llm-d-latency-predictor`, Apache-2.0): TTFT and TPOT
XGBoost regressors trained continuously on live traffic.  Both halves are
ported.  The sidecar's HTTP boundary is not: a policy port has no reason to
serialize its own state over localhost, so the trainer runs on a daemon
thread inside the router and prediction is a numpy matrix into
`inplace_predict`.

**Upstream ships this profile in two files, and we run both.**  The chart
branch quoted above fixes the plugin pipeline but passes the producer no
parameters, so `StreamingMode` keeps its false default.  That setting
neutralizes TPOT for every endpoint (`TPOTValid=true`, headroom 0): the tier
filter's TPOT clause can never reject, and the scorer's range-based weight
re-normalization drives the TPOT weight to zero because the TPOT range is
zero, which makes the config's 0.8 / 0.2 weights inert and the arm TTFT-only.

The deployment guide pairs the same pipeline with the opposite setting.
`guides/predicted-latency-routing/router/` holds two values files:
`predicted-latency.values.yaml`, four plugins, routing-only, no strict gate
or tier filter; and `predicted-latency-slo.values.yaml`, the six-plugin
pipeline above -- 0.99 / tier / 0.80, `maxTTFTPenaltyMs: 5000`, all matching
the chart -- **with `streamingMode: true`**, driven by per-request
`x-llm-d-slo-ttft-ms` / `x-llm-d-slo-tpot-ms` headers.  Upstream's own
comment says why the two go together: "Enforcing a TPOT SLO means predicting
TPOT, which is trained from streaming samples -- so every request must be
sent with `"stream": true`", and its troubleshooting table lists
`streamingMode: false` as the cause of a high TPOT violation rate.

So the six-plugin pipeline at `streamingMode: false` -- what the chart alone
yields -- is a combination upstream does not publish.  Both are run:

| recipe (`artifact/configs/policies.yaml`) | `streaming_mode` | what it is |
|---|---|---|
| `llmd-slo-30B-PD`, `llmd-slo-235B-PD` | `true` | the guide's own SLO-aware pairing; the arm the PD-colocation figures draw |
| `llmd-slo-30B-PO` | `false` | the prefill-only arm (see below) |

`slo_tpot_s` carries the setup's scored TPOT in place of the
`x-llm-d-slo-tpot-ms` header (0.020 on 30B-PD, 0.033 on 235B-PD).

Measured on the 30B-PD ladder (r6..r10, 2026-09-07), turning it on is a live
mechanism with a load-dependent payoff.  It is live in the sense that
matters: `llmd_predicted_tpot_ms` is populated, so the TPOT regressor trains
and is queried (p50 8.2 ms, p90 41.5 ms at r8), the scorer's 0.2 TPOT weight
stops being inert, and TPOT p90 falls in every rung -- by 8.5% at r6, 0% at
r8, 5.7% at r9, 16.2% at r10.  Good TPS moves -0.8% / +2.6% / +9.9% at r8 /
r9 / r10: noise until the fleet is actually TPOT-stressed, then real.

What does NOT change much is the candidate set.  Mean surviving endpoints
after the tier filter are 12.30 with the flag off and 12.47 with it on, so
the TPOT clause is not doing the work; the ranking is.  The logged verdict
of the un-ported `latency-slo-admitter` moves more -- the chosen endpoint
has non-negative TTFT *and* TPOT headroom in 82.8% of r8 decisions with the
flag off against 75.2% with it on -- but that is a statement about the
winner's predicted headroom becoming a two-term test, not evidence that
routing was rerouted, and the two figures come from separate runs rather
than a controlled replay.

Either way it does not change where the arm places: peak good TPS 1510.9 at
r8, sixth of seven policies, against 1860.3 for ours at r9.

**The prefill-only setups run `streaming_mode: false`, and that is the faithful choice, not a weaker one.**
Every request there emits exactly one output token, so there is no second
token to time: the TPOT regressor trains on nothing and a TPOT budget
constrains nothing.  `streamingMode: true` is undefined for that workload
rather than merely unhelpful, and the file upstream publishes for a
prefill-shaped deployment is `predicted-latency.values.yaml`, where the flag
keeps its false default.

Constants, and where each one comes from:

| Parameter | Value | Source |
|---|---:|---|
| Strict prefix gate | 0.99 | chart |
| Loose prefix gate | 0.80 | chart |
| `maxTTFTPenaltyMs` | 5000 | chart (plugin default is 18000) |
| `epsilonExploreNeg` | 0.01 | plugin default |
| `ttftWeight` / `tpotWeight` | 0.8 / 0.2 | plugin default (inert, see above) |
| `headroomSelectionStrategy` | `least` | plugin default |
| `streamingMode` | false (prefill-only recipe) / true (PD-colocation recipes) | plugin default / `predicted-latency-slo.values.yaml` |
| Retrain interval | 10 s | chart `trainingServer.config` |
| Retrain min samples | 10 | see "retrain threshold" below |
| Per-bucket sample cap | 500 | chart `trainingServer.config` |
| XGBoost objective | mean, not the quantile head | chart `LATENCY_OBJECTIVE_TYPE` |
| XGBoost hyperparameters | 200 x depth 6, eta 0.05, ... | training server, frozen |

The TTFT SLO the profile scores against arrives as arm parameters
(`slo_base_s`, `slo_input_tokens_per_s`), because upstream reads it from
per-request `x-slo-ttft-ms` headers and ssched's replayer sends none.  The
defaults are 1 + input/16000 s, matching the reporting convention; that is
a policy-side constant configured per arm, not a read of
`ssched.scoring.slo_convention`, which routing policies never touch.

### Retrain threshold: 10, not the chart's 100

`load_models` sets `MIN_SAMPLES_FOR_RETRAIN = MIN_SAMPLES_FOR_RETRAIN_FRESH`
when it starts with no persisted `ttft.joblib` on disk, and never restores
the higher value.  Every ssched run is that case, so upstream's effective
threshold is 10 samples for the whole run, not the chart's 100.  The port
uses 10.

### Missing predictions are a defined state, not a fabricated number

Three of the predictor's features are the model server's own scraped
metrics.  When ssched's engine feed is stale (`real_state is None`, i.e.
older than `engine_state_freshness_s`) those columns do not exist, and
zeroing them is not neutral: `num_request_waiting = 0` routes the row to
the queue-gated model's noqueue half, which was fitted only on genuinely
idle instances, so a stale endpoint comes back predicted fast.  Under the
`least` strategy it would rarely be *chosen*, but it would become the
cheap `bestNonStickyTTFT` that releases both prefix gates -- a stale feed
would quietly cost the arm its cache affinity.

Upstream already defines this state everywhere, and the port follows it:

| Stage | Upstream rule for an endpoint with no prediction |
|---|---|
| `prefixcacheaffinity` | `endpointTTFT` returns `MaxFloat64` -- never the fastest |
| `slo-headroom-tier-filter` | appended to the **negative** tier (SLO cannot be confirmed) |
| `latency-scorer`, deficit bucketing | filed under `bothNeg`, the least preferred bucket |
| `latency-scorer`, no endpoint predicted | composite fallback: free KV + relative queue + prefix |

One upstream quirk is reproduced rather than repaired: the scorer's first
split is `info != nil && (ttft < 0 || tpot < 0)`, so a nil-info endpoint
lands in the *positive* bucket carrying Go's zero-value headroom, which
under `least` is the smallest deficit and therefore the highest score.
That path is reachable only through the tier filter's 1% epsilon, because
the filter removes those endpoints first -- the scorer's own comment says
it assumes homogeneous input.  A port that silently fixed it would not be
the policy being compared against.

### Load signal: the one place the blanket substitution does not apply

Upstream deliberately reads two different sources here, and the port keeps
them apart.  The predictor's `kv_cache_percentage`, `num_request_waiting`
and `num_request_running` features come from the model server's own
scraped `/metrics`; `prefill_tokens_in_flight` and
`DispatchedRequestCount` come from the EPP's in-flight ledger.  Collapsing
the first three into one blended counter would destroy the queue-gated
model, whose entire structure is the `num_request_waiting == 0` split.  So
those three read `InstanceView.real_state` (ssched's equivalent of the
scraped metrics) and the two ledger quantities read `eff_pending_prefill`
and `eff_num_requests`.  With no fresh engine feed the three feature
columns fall back to `0 / 0 / eff_num_requests`, the conservative
direction.

### Deviations

* Three feature columns are dropped because upstream feeds them constants
  on a text-only monolithic fleet: `pod_type_cat` (no P/D role labels),
  `encoder_matched_size` / `encoder_input_size` (multimodal only), and
  `decode_tokens_in_flight` (the Go producer never sends it, so the
  training server zero-fills it).  A constant column is a no-op for a tree
  model, so dropping them is an identity rather than a re-specification.
* `prefill_score_bucket` is an ordered four-level categorical upstream and
  an ordinal float here; for an ORDERED categorical a tree's split set is
  the same either way.
* One TPOT training sample per request (the stream's mean inter-token
  time) instead of upstream's sampled per-token observations.  Only
  reachable with `streaming_mode: true`.
* The 10% evaluation holdout is kept but keyed on a deterministic digest:
  upstream's `hash(str(sorted(sample.items())))` is salted per process, and
  a replay harness needs the split to be reproducible.
* `latency-slo-admitter` is **not ported**.  Upstream rejects a request
  when no endpoint can meet its SLO; a `Decision` cannot express a reject,
  so admission control would need a router-side mechanism, and adding one
  would change what the goodput denominator counts for this arm alone.
  Every other external port in this tree is routing-only.  The admitter's
  verdict for the chosen endpoint is logged per decision as
  `llmd_slo_admissible`, so whether to port it can be settled from a
  landed cell instead of by rerunning one.
* Training runs on a router-local daemon thread rather than a separate
  pod.  Measured on a 32-instance fleet: `route()` costs 351 us p50 / 430
  us p99 once a model is fitted (versus 26 us for `lmetric` and 38 us for
  `smetric`), and one retrain costs 0.08 s at 2.7k samples and 1.5 s at
  the 180k the per-bucket caps allow.  XGBoost releases the GIL, so the
  retrain competes for a core rather than for the event loop.

### Cold start is uniform random, on purpose

Before the first fit the predictor is upstream's prior model: a single
tree trained on one synthetic row, i.e. a constant 10 ms for every
endpoint.  Constant predictions make every headroom identical, which makes
the scorer's ranges zero, which makes the A-Res picker uniform.  llm-d
starts a run by spreading at random and stops doing so at the first
retrain (10 s and 100 samples on the chart's settings).  A port that
started out sticky would be measuring something else.

### Dependency

This is the only arm that needs a gradient-boosting library.  It is an
extra, not a core dependency: `uv pip install --group latency-predictor`
(or `uv sync --group latency-predictor`).  The constructor raises if
xgboost is missing, so a misconfigured environment fails at arm
construction instead of silently running the whole cell on the
cold-start constant.
