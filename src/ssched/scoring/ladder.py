#!/usr/bin/env python3
"""Score one run directory under a cell config's reporting convention.

Everything here delegates to `ssched.scoring.slo_convention`, which is the
single authority for the SLO constants, the scored window, the completion
horizon and the long-generation trim.  This module only composes the loaders
for a non-default window (the Codex family) and adds the auxiliary columns
the figures read.

Usage:
    python -m ssched.scoring.ladder <run_dir> --setup 30B-PD
    python -m ssched.scoring.ladder <run_dir> --setup 30B-PO \
        --window 1200 1800 --horizon 2100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ssched.scoring import slo_convention as C


def offered_set(run_dir: Path, setup: str, window=None, horizon_s=None,
                trim=C.TRIM_OUT_TOKENS):
    """In-window offered requests for attainment denominators.

    On PO setups this retains errored, missing-terminal, and post-horizon
    requests (``inwindow_dispatched_po``); on PD setups it matches
    ``load_inwindow_pd``.  Pass an explicit ``window`` and ``horizon_s`` when
    scoring non-default windows (the Codex family uses [1200, 1800) over a
    2100 s horizon; the production-trace family uses [300, 1500) over 1800 s).
    """
    horizon_s = C.HORIZON_S if horizon_s is None else horizon_s
    if C.CONVENTION[setup] == "PO":
        return C.inwindow_dispatched_po(
            run_dir, horizon_s, trim, window=tuple(window or C.WINDOW))
    return C.load_inwindow_pd(run_dir, horizon_s, trim, window=window or C.WINDOW)


def scored_set(run_dir: Path, setup: str, window=None, horizon_s=None,
               trim=C.TRIM_OUT_TOKENS):
    """Completed in-window requests used for passing counts, latencies,
    and token totals."""
    offered = offered_set(run_dir, setup, window=window,
                          horizon_s=horizon_s, trim=trim)
    if C.CONVENTION[setup] == "PO":
        return C.scored_po(offered)
    return offered


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))]


def score(
    run_dir: Path,
    setup: str,
    window=None,
    horizon_s=None,
    *,
    slo_override: dict[str, float] | None = None,
) -> dict:
    offered = offered_set(run_dir, setup, window, horizon_s)
    rows = C.scored_po(offered) if C.CONVENTION[setup] == "PO" else offered
    span = (window[1] - window[0]) if window else C.SPAN
    slo = {**C.SLO[setup], **(slo_override or {})}
    met = (C.met_slo_po if C.CONVENTION[setup] == "PO" else C.met_slo_pd)
    passers = [r for r in rows if met(r, slo)]
    in_tokens = sum(C.eff_in(r) for r in rows)
    out = {
        "run_dir": str(run_dir),
        "setup": setup,
        "window": list(window) if window else list(C.WINDOW),
        "horizon_s": C.HORIZON_S if horizon_s is None else horizon_s,
        "window_req": len(offered),
        "completed_req": len(rows),
        "good_req": len(passers),
        "attainment_pct": (100.0 * len(passers) / len(offered)) if offered else None,
        "goodtps": (sum(C.scored_tokens(r, setup) for r in passers) / span
                    if offered else None),
        "rawtps": (sum(C.scored_tokens(r, setup) for r in rows) / span
                   if offered else None),
        "gpu_hit_pct": (100.0 * sum((r.get("cached_tokens") or 0)
                                    - (r.get("external_cached_tokens") or 0)
                                    for r in rows) / in_tokens
                        if in_tokens else None),
        "store_hit_pct": (100.0 * sum((r.get("external_cached_tokens") or 0)
                                      for r in rows) / in_tokens
                          if in_tokens else None),
        "ttft_p50_s": percentile([r["ttft_s"] for r in rows
                                  if r.get("ttft_s") is not None], 0.50),
        "ttft_p90_s": percentile([r["ttft_s"] for r in rows
                                  if r.get("ttft_s") is not None], 0.90),
    }
    if C.CONVENTION[setup] == "PD":
        tpot = [r["tpot_s"] * 1000 for r in rows
                if r.get("tpot_s") and (r.get("actual_output_tokens") or 0) >= 8]
        out["tpot_p50_ms"] = percentile(tpot, 0.50)
        out["tpot_p90_ms"] = percentile(tpot, 0.90)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--setup", choices=C.SETUPS, required=True)
    ap.add_argument("--window", nargs=2, type=float, default=None)
    ap.add_argument("--horizon", type=float, default=None)
    ap.add_argument("--ttft-base-s", type=float, default=None,
                    help="override TTFT fixed budget b (seconds)")
    ap.add_argument("--ttft-input-tps", type=float, default=None,
                    help="override TTFT per-token budget rate 1/a (tokens/s)")
    ap.add_argument("--tpot-s", type=float, default=None,
                    help="override TPOT budget (seconds/token, PD setups)")
    args = ap.parse_args()
    slo_override = {}
    if args.ttft_base_s is not None:
        slo_override["base_s"] = args.ttft_base_s
    if args.ttft_input_tps is not None:
        slo_override["input_tps"] = args.ttft_input_tps
    if args.tpot_s is not None:
        slo_override["tpot_s"] = args.tpot_s
    print(json.dumps(
        score(args.run_dir, args.setup, args.window, args.horizon,
              slo_override=slo_override or None),
        indent=2))


if __name__ == "__main__":
    main()
