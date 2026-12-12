"""Paper metrics computed offline from terminal request records.

PD scores actual output tokens against a combined latency budget.
PO scores effective prompt tokens using the prefill budget. Both exclude
trace generations above 16,384 tokens before counting passes and failures.
Routing parameters are independent of these reporting constants.
"""
from __future__ import annotations

import json
import os

SLO = {
    "235B-PD": dict(base_s=1.0, input_tps=16000.0, tpot_s=0.033),
    "30B-PD": dict(base_s=1.0, input_tps=16000.0, tpot_s=0.020),
    # One output token per request: the TPOT term is structurally absent.
    "30B-PO": dict(base_s=1.0, input_tps=16000.0, tpot_s=0.0),
}

# "PD" -- scored set needs a first token; budget carries a TPOT term; the
#         headline metric is delivered OUTPUT tokens.
# "PO" -- prefill-only; no first-token requirement; TTFT term alone; the
#         headline metric is delivered PROMPT tokens.  The PO windowing
#         details are stated in inwindow_dispatched_po() below; the
#         po30b_lib.py that earlier comments pointed at no longer exists.
CONVENTION = {"235B-PD": "PD", "30B-PD": "PD", "30B-PO": "PO"}

SETUPS = tuple(SLO)

WINDOW = (300.0, 1500.0)
SPAN = WINDOW[1] - WINDOW[0]
HORIZON_S = 1800.0

# Trace-keyed long-generation trim; see the module docstring.  Pass
# trim=None to any loader to score the untrimmed set (sensitivity checks).
TRIM_OUT_TOKENS = 16384


def over_trim(r, trim: int | None = TRIM_OUT_TOKENS) -> bool:
    """True iff the TRACE asked this request for more than `trim` tokens.

    Reads output_length -- what the trace requested -- and never
    actual_output_tokens, so the removed set does not depend on the arm.
    """
    return trim is not None and int(r.get("output_length") or 0) > trim


def eff_in(r) -> int:
    """Prompt tokens actually offered to the engine."""
    return max(0, int(r.get("effective_input_length")
                      or r.get("input_length") or 0))


def budget_pd(r, slo) -> float:
    return (slo["base_s"] + r["input_length"] / slo["input_tps"]
            + r["actual_output_tokens"] * slo["tpot_s"])


def met_slo_pd(r, slo) -> bool:
    return r["latency_s"] <= budget_pd(r, slo)


def budget_po(r, slo) -> float:
    return slo["base_s"] + eff_in(r) / slo["input_tps"]


def met_slo_po(r, slo) -> bool:
    return r["latency_s"] <= budget_po(r, slo)


def met_slo(r, setup: str) -> bool:
    slo = SLO[setup]
    return (met_slo_po(r, slo) if CONVENTION[setup] == "PO"
            else met_slo_pd(r, slo))


def scored_tokens(r, setup: str) -> int:
    """The tokens a passing request contributes to the headline metric."""
    return eff_in(r) if CONVENTION[setup] == "PO" else r["actual_output_tokens"]


def within_horizon(rows, t0: float, horizon_s: float | None = HORIZON_S):
    """Rows a replay stopping at horizon_s would have seen finish."""
    if horizon_s is None:
        return list(rows)
    return [r for r in rows
            if (r["t_dispatch_unix"] - t0) + r["latency_s"] <= horizon_s]


# -- The official scored set of a run ---------------------------------------
#
# One loader per convention, shared by the ladder scorer and the ad-hoc
# tools so "in-window" and "horizon" can never drift apart between them.


def load_inwindow_pd(run_dir, horizon_s: float | None = HORIZON_S,
                     trim: int | None = TRIM_OUT_TOKENS, *, window=WINDOW):
    """PD scored set: error-free rows with a first token, dispatch-windowed.

    t0 is taken before the trim so the window origin cannot move with it.
    """
    rows = []
    with open(f"{run_dir}/requests.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("error") is not None or not r.get("t_first_token_unix"):
                continue
            if r.get("t_dispatch_unix") is None or r.get("latency_s") is None:
                continue
            rows.append(r)
    if not rows:
        return []
    t0 = min(r["t_dispatch_unix"] for r in rows)
    inwin = [r for r in rows
             if window[0] <= r["t_dispatch_unix"] - t0 < window[1]
             and not over_trim(r, trim)]
    return within_horizon(inwin, t0, horizon_s)


def inwindow_dispatched_po(run_dir, horizon_s: float | None = HORIZON_S,
                           trim: int | None = TRIM_OUT_TOKENS,
                           *, window: tuple[float, float] = WINDOW):
    """In-window dispatched rows of a PO run, ERRORED ONES INCLUDED.

    t0 is the earliest dispatch over all dispatched rows: a PO run's errors
    are almost all deadline_skipped, and excluding them would move the
    origin.  An errored row has no latency_s to compare against the horizon;
    it was already not delivered, so it stays in the denominator either way.
    The trim is applied after t0 is fixed, for the same reason.
    """
    with open(f"{run_dir}/requests.jsonl") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    by_id = {r["request_id"]: r for r in rows}
    starts_path = os.path.join(run_dir, "requests.starts.jsonl")
    if os.path.isfile(starts_path):
        with open(starts_path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                start = json.loads(line)
                terminal = by_id.get(start["request_id"])
                if terminal is None or terminal.get("t_dispatch_unix") is None:
                    by_id[start["request_id"]] = {
                        **start, "error": "missing_terminal_record"}
    dispatched = [r for r in by_id.values() if r.get("t_dispatch_unix")]
    if not dispatched:
        return []
    t0 = min(r["t_dispatch_unix"] for r in dispatched)
    inwin = [r for r in dispatched
             if window[0] <= r["t_dispatch_unix"] - t0 < window[1]
             and not over_trim(r, trim)]
    return [
        {**r, "error": "completion_horizon"}
        if (horizon_s is not None and r.get("latency_s") is not None
            and r["t_dispatch_unix"] - t0 + r["latency_s"] > horizon_s)
        else r
        for r in inwin
    ]


def scored_po(rows):
    return [r for r in rows
            if r.get("error") is None and r.get("latency_s") is not None]


def load_inwindow_po(run_dir, horizon_s: float | None = HORIZON_S,
                     trim: int | None = TRIM_OUT_TOKENS):
    """PO scored set: t0 over ALL dispatched rows, no first-token stamp."""
    return scored_po(inwindow_dispatched_po(run_dir, horizon_s, trim))


def load_scored(run_dir, setup: str, horizon_s: float | None = HORIZON_S,
                trim: int | None = TRIM_OUT_TOKENS):
    if CONVENTION[setup] == "PO":
        return load_inwindow_po(run_dir, horizon_s, trim)
    return load_inwindow_pd(run_dir, horizon_s, trim)


def describe(setup: str) -> str:
    slo = SLO[setup]
    tpot = ("no TPOT term" if CONVENTION[setup] == "PO"
            else f"{slo['tpot_s'] * 1000:.0f}ms/tok")
    return (f"{setup}: pass iff latency <= {slo['base_s']:.0f}"
            f"+in/{slo['input_tps']:.0f}+{tpot}; window {WINDOW}; "
            f"horizon {HORIZON_S:.0f}s; trace output > "
            f"{TRIM_OUT_TOKENS} tokens trimmed")
