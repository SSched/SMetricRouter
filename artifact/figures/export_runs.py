#!/usr/bin/env python3
"""Extract paper figure inputs (imbalance, latency CDF, SLO sweep) from ssched runs.

Bridges freshly executed ``ssched run`` / ``artifact/benchmark.py run`` result
directories to the exact CSV and NPZ formats consumed by ``artifact/figures/scripts/``.

Subcommands:
    imbalance     Build 10 s per-instance load matrices (.npz) from engine_state.jsonl
                  and report 30 s window max/mean imbalance (mean, P95, max).
    latency-cdf   Export per-request TTFT / TPOT / latency CDF rows for one cell.
    slo-sweep     Re-score a directory of ladder cells across the paper's SLO grids.
    cell-summary  Summarize TPS, hit split, and load imbalance for all arms in a cell.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ssched.scoring import ladder
from ssched.scoring import slo_convention as C

ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_CSV = ARTIFACT_ROOT / "configs" / "experiments.csv"

# Map artifact arm names (experiments.csv) -> plotting CSV policy IDs (policy_style_v3).
ARM_TO_POLICY_ID = {
    "ssched": "unified",
    "lmetric": "lmetric",
    "company-y": "ali",
    "llmd-session": "llmd",
    "llmd-slo": "llmd_slo",
    "preble": "preble",
    "load-balance": "linear",
    "dynamo": "dynamo",
}

# Paper SLO-sensitivity grids (Figs. 17, 24, 28, 32).
SLOPE_TPS_GRID = [4000, 6000, 8000, 10000, 12000, 16000, 20000, 24000, 32000, 48000]
SLACK_S_GRID = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
TPOT_MS_GRID = {
    "30B-PD": [10, 15, 20, 22, 25, 28, 30, 33, 36, 40, 45, 50, 60, 67],
    "235B-PD": [20, 22, 25, 28, 30, 33, 36, 40, 45, 50, 60, 67],
}


def default_window_horizon(
    setup: str,
    *,
    codex: bool = False,
    window: tuple[float, float] | None = None,
    horizon_s: float | None = None,
) -> tuple[tuple[float, float], float]:
    w = tuple(window) if window is not None else ((1200.0, 1800.0) if codex else C.WINDOW)
    h = horizon_s if horizon_s is not None else (2100.0 if codex else C.HORIZON_S)
    return (float(w[0]), float(w[1])), float(h)


def _earliest_dispatch_unix(run_dir: Path, setup: str) -> float:
    starts = run_dir / "requests.starts.jsonl"
    src = starts if (C.CONVENTION[setup] == "PO" and starts.is_file()) else run_dir / "requests.jsonl"
    t0: float | None = None
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if C.CONVENTION[setup] == "PD":
                if r.get("error") is not None or not r.get("t_first_token_unix"):
                    continue
            t = r.get("t_dispatch_unix")
            if t is not None and (t0 is None or t < t0):
                t0 = float(t)
    if t0 is None:
        raise ValueError(f"no dispatched requests in {run_dir}")
    return t0


def compute_load_matrix(
    run_dir: Path,
    setup: str,
    *,
    window: tuple[float, float] = C.WINDOW,
    bin_s: float = 10.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    """Aggregate ``engine_state.jsonl`` into 10 s per-instance load matrices.

    Returns ``(t_centers, matrices, engine_ids)`` with keys ``inflight_tokens``,
    ``num_running``, ``num_running_waiting``, and ``processed_tps``, matching
    the NPZ schema read by ``artifact/figures/scripts/imbalance_cdf.py``.
    """
    t0 = _earliest_dispatch_unix(run_dir, setup)
    span = window[1] - window[0]
    n_bins = max(1, int(round(span / bin_s)))

    state_path = run_dir / "engine_state.jsonl"
    raw_rows: list[tuple[int, str, float, float, float]] = []
    engine_set: set[str] = set()
    with state_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rel = float(r["ts"]) - t0
            if not (window[0] <= rel < window[1]):
                continue
            eid = str(r["engine_id"])
            engine_set.add(eid)
            i = min(n_bins - 1, max(0, int((rel - window[0]) // bin_s)))
            inflight = float(
                max(0, int(r.get("pending_prefill_tokens") or 0))
                + max(0, int(r.get("ongoing_decode_tokens") or 0))
            )
            running = float(r.get("num_running") or 0)
            waiting = float(r.get("num_waiting") or 0)
            raw_rows.append((i, eid, inflight, running, running + waiting))

    engine_ids = sorted(engine_set)
    n_inst = len(engine_ids)
    if n_inst == 0:
        raise ValueError(f"no engine_state samples inside window {window} in {run_dir}")
    col_of = {eid: j for j, eid in enumerate(engine_ids)}

    acc = {
        "inflight_tokens": np.zeros((n_bins, n_inst), dtype=np.float64),
        "num_running": np.zeros((n_bins, n_inst), dtype=np.float64),
        "num_running_waiting": np.zeros((n_bins, n_inst), dtype=np.float64),
    }
    cnt = np.zeros((n_bins, n_inst), dtype=np.float64)
    for i, eid, inflight, running, run_wait in raw_rows:
        j = col_of[eid]
        acc["inflight_tokens"][i, j] += inflight
        acc["num_running"][i, j] += running
        acc["num_running_waiting"][i, j] += run_wait
        cnt[i, j] += 1.0

    matrices = {
        k: np.divide(v, cnt, out=np.zeros_like(v), where=cnt > 0)
        for k, v in acc.items()
    }

    processed = np.zeros((n_bins, n_inst), dtype=np.float64)

    def _spread(j: int, a: float, b: float, amount: float) -> None:
        if b - a < 1e-3:
            a = b - 1e-3
        lo, hi = max(a, window[0]), min(b, window[1])
        if hi <= lo:
            return
        rate = amount / (b - a)
        i0 = int((lo - window[0]) // bin_s)
        i1 = min(int((hi - window[0] - 1e-9) // bin_s), n_bins - 1)
        for i in range(i0, i1 + 1):
            s = max(lo, window[0] + i * bin_s)
            e = min(hi, window[0] + (i + 1) * bin_s)
            processed[i, j] += rate * (e - s)

    with (run_dir / "requests.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            td, te = r.get("t_dispatch_unix"), r.get("t_finish_unix")
            j = col_of.get(str(r.get("routed_instance")))
            if td is None or te is None or r.get("error") is not None or j is None:
                continue
            tf = r.get("t_first_token_unix") or te
            cold = (
                int(r.get("effective_input_length") or r["input_length"])
                - int(r.get("cached_tokens") or 0)
            )
            if cold > 0:
                _spread(j, float(td) - t0, float(tf) - t0, float(cold))
            n_out = int(r.get("actual_output_tokens") or 0)
            if n_out > 0:
                _spread(j, float(tf) - t0, float(te) - t0, float(n_out))

    matrices["processed_tps"] = processed / bin_s
    t_centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * bin_s
    return t_centers, matrices, engine_ids


def summarize_imbalance(
    matrices: dict[str, np.ndarray],
    load_key: str,
    *,
    raw_bin_s: float = 10.0,
    window_bin_s: float = 30.0,
) -> dict[str, float]:
    """Compute per-window max/mean imbalance stats (matching Fig. 14b/18b/21b/29b)."""
    matrix = matrices[load_key].astype(np.float64)
    group = max(1, int(round(window_bin_s / raw_bin_s)))
    rows = (matrix.shape[0] // group) * group
    rebinned = matrix[:rows].reshape(-1, group, matrix.shape[1]).mean(axis=1)
    mean = rebinned.mean(axis=1)
    live = mean > 0
    if not live.any():
        return {"windows": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ratios = rebinned.max(axis=1)[live] / mean[live]
    return {
        "windows": int(len(ratios)),
        "mean": round(float(ratios.mean()), 4),
        "p50": round(float(np.percentile(ratios, 50)), 4),
        "p95": round(float(np.percentile(ratios, 95)), 4),
        "max": round(float(ratios.max()), 4),
    }


def _load_cell_arms() -> dict[str, list[str]]:
    cell_arms: dict[str, list[str]] = {}
    if not EXPERIMENTS_CSV.is_file():
        return cell_arms
    with EXPERIMENTS_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cell_arms.setdefault(row["cell"], []).append(row["arm"])
    return cell_arms


def _arm_from_run_dir(run_dir: Path, cell: str) -> str:
    prefix = f"{cell}-"
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            name = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("name") or "")
            if name.startswith(prefix) and len(name) > len(prefix):
                return name[len(prefix):]
        except (OSError, ValueError):
            pass
    stem = run_dir.name[len(prefix):] if run_dir.name.startswith(prefix) else run_dir.name
    # Strip trailing _YYYYMMDD_HHMMSS (or _<suffix>) run timestamp when present.
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return "_".join(parts[:-2])
    return parts[0]


def _find_cell_runs(results_dir: Path, cell: str) -> list[tuple[str, Path]]:
    known_arms = _load_cell_arms().get(cell)
    ordered_arms = known_arms if known_arms is not None else list(ARM_TO_POLICY_ID)
    found: list[tuple[str, Path]] = []
    seen_dirs: set[Path] = set()
    for arm in ordered_arms:
        matches = sorted(results_dir.glob(f"{cell}-{arm}_*/manifest.json"))
        if len(matches) == 1:
            run_dir = matches[0].parent
            found.append((arm, run_dir))
            seen_dirs.add(run_dir)
    if known_arms is None:
        # Also discover custom / non-catalog arms under <cell>-<arm>_*/.
        for manifest_path in sorted(results_dir.glob(f"{cell}-*/manifest.json")):
            run_dir = manifest_path.parent
            if run_dir in seen_dirs:
                continue
            found.append((_arm_from_run_dir(run_dir, cell), run_dir))
            seen_dirs.add(run_dir)
    return found


def _infer_tpot_setting(run_dir: Path, default_ms: float) -> str:
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            params = data.get("scheduler_args", {}).get("policy_params", {})
            if params.get("slo_tpot_s") is not None:
                return f"{float(params['slo_tpot_s']) * 1000.0:g}"
        except (OSError, ValueError, TypeError):
            pass
    return f"{default_ms:g}"


def export_latency_cdf(
    arm_runs: list[tuple[str, Path]],
    setup: str,
    out_csv: Path,
    *,
    window: tuple[float, float] = C.WINDOW,
    horizon_s: float = C.HORIZON_S,
) -> int:
    """Export per-request TTFT / TPOT / latency rows in the paper CDF schema."""
    is_po = C.CONVENTION[setup] == "PO"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["policy", "ttft"] if is_po else ["policy", "ttft_s", "tpot_s", "latency_s"])
        for arm, run_dir in arm_runs:
            pid = ARM_TO_POLICY_ID.get(arm, arm)
            rows = ladder.scored_set(run_dir, setup, window=window, horizon_s=horizon_s)
            for r in rows:
                ttft = r.get("ttft_s")
                if is_po:
                    if ttft is not None:
                        writer.writerow([pid, f"{float(ttft):.6f}"])
                        n_rows += 1
                else:
                    tpot = r.get("tpot_s")
                    if tpot is not None and (r.get("actual_output_tokens") or 0) < 8:
                        tpot = None
                    lat = r.get("latency_s")
                    writer.writerow([
                        pid,
                        "" if ttft is None else f"{float(ttft):.6f}",
                        "" if tpot is None else f"{float(tpot):.8f}",
                        "" if lat is None else f"{float(lat):.6f}",
                    ])
                    n_rows += 1
    return n_rows


def export_slo_sweep(
    ladder_runs: list[tuple[str, str, Path]],
    setup: str,
    out_csv: Path,
    *,
    window: tuple[float, float] = C.WINDOW,
    horizon_s: float = C.HORIZON_S,
    extra_ssched_settings: dict[str, list[tuple[str, Path]]] | None = None,
) -> list[dict[str, Any]]:
    """Re-score a ladder of ``(rung_label, arm, run_dir)`` across SLO grids.

    Writes the exact CSV schema read by ``artifact/figures/scripts/slo_sensitivity.py``.
    On PD setups, ``extra_ssched_settings`` may supply additional SSched ladders run
    under alternative ``slo_tpot_s`` settings (``setting_label -> [(rung, run_dir)]``);
    the TPOT panel takes the best measured setting per TPOT point and records it in
    the ``setting`` column.
    """
    is_po = C.CONVENTION[setup] == "PO"
    span = window[1] - window[0]
    default_slo = C.SLO[setup]
    scale = 1.0 / 1000.0 if is_po else 1.0

    # Cache scored rows per (rung, policy) so every grid point is fast in memory.
    rungs = list(dict.fromkeys(rung for rung, _arm, _d in ladder_runs))
    policies = list(dict.fromkeys(ARM_TO_POLICY_ID.get(arm, arm) for _r, arm, _d in ladder_runs))
    cached: dict[tuple[str, str], list[dict]] = {}
    ssched_base_setting: str | None = None
    for rung, arm, run_dir in ladder_runs:
        pid = ARM_TO_POLICY_ID.get(arm, arm)
        cached[(rung, pid)] = ladder.scored_set(run_dir, setup, window=window, horizon_s=horizon_s)
        if pid == "unified" and ssched_base_setting is None and not is_po:
            ssched_base_setting = _infer_tpot_setting(run_dir, default_slo["tpot_s"] * 1000.0)

    # Candidate SSched settings for the PD TPOT panel: default ladder + any extra settings.
    tpot_ssched_candidates: list[tuple[str, list[str], dict[str, list[dict]]]] = []
    if not is_po and "unified" in policies:
        base_rungs = [r for r in rungs if (r, "unified") in cached]
        base_map = {r: cached[(r, "unified")] for r in base_rungs}
        tpot_ssched_candidates.append(
            (ssched_base_setting or f"{default_slo['tpot_s'] * 1000.0:g}", base_rungs, base_map)
        )
        for label, setting_runs in (extra_ssched_settings or {}).items():
            s_rungs = list(dict.fromkeys(r for r, _d in setting_runs))
            s_map = {
                r: ladder.scored_set(d, setup, window=window, horizon_s=horizon_s)
                for r, d in setting_runs
            }
            if s_rungs:
                tpot_ssched_candidates.append((label, s_rungs, s_map))

    def _peak_from(
        rung_order: list[str],
        rows_by_rung: dict[str, list[dict]],
        slo: dict[str, float],
    ) -> tuple[float, str, int]:
        met = C.met_slo_po if is_po else C.met_slo_pd
        best: tuple[float, str, int] | None = None
        for idx, rung in enumerate(rung_order):
            rows = rows_by_rung.get(rung)
            if rows is None:
                continue
            good_toks = sum(C.scored_tokens(r, setup) for r in rows if met(r, slo))
            good = (good_toks / span) * scale
            end = int(idx in (0, len(rung_order) - 1))
            if best is None or good > best[0]:
                best = (good, rung, end)
        assert best is not None
        return best

    def _peak(pid: str, slo: dict[str, float]) -> tuple[float, str, int]:
        rows_by_rung = {r: cached[(r, pid)] for r in rungs if (r, pid) in cached}
        return _peak_from(rungs, rows_by_rung, slo)

    out_rows: list[dict[str, Any]] = []
    base_tpot_ms = "" if is_po else f"{default_slo['tpot_s'] * 1000.0:g}"
    for pid in policies:
        for tps in SLOPE_TPS_GRID:
            slo = {**default_slo, "input_tps": float(tps)}
            good, rung, end = _peak(pid, slo)
            out_rows.append({
                "term": "ttft-slope",
                "x": f"{round(1e6 / tps, 4):g}",
                "ttft_slack_s": f"{default_slo['base_s']:g}",
                "ttft_slope_tok_per_s": tps,
                "tpot_ms": base_tpot_ms,
                "policy": pid,
                "goodtps": f"{good:.4f}",
                "rate": rung,
                "on_ladder_end": end,
                "setting": "",
            })
        for slack in SLACK_S_GRID:
            slo = {**default_slo, "base_s": float(slack)}
            good, rung, end = _peak(pid, slo)
            out_rows.append({
                "term": "ttft-slack",
                "x": f"{slack:g}",
                "ttft_slack_s": f"{slack:g}",
                "ttft_slope_tok_per_s": int(default_slo["input_tps"]),
                "tpot_ms": base_tpot_ms,
                "policy": pid,
                "goodtps": f"{good:.4f}",
                "rate": rung,
                "on_ladder_end": end,
                "setting": "",
            })
        if not is_po:
            for tpot_ms in TPOT_MS_GRID[setup]:
                slo = {**default_slo, "tpot_s": tpot_ms / 1000.0}
                setting = ""
                if pid == "unified" and tpot_ssched_candidates:
                    best_entry: tuple[float, str, int, str] | None = None
                    for label, s_rungs, s_map in tpot_ssched_candidates:
                        cand_good, cand_rung, cand_end = _peak_from(s_rungs, s_map, slo)
                        if best_entry is None or cand_good > best_entry[0]:
                            best_entry = (cand_good, cand_rung, cand_end, label)
                    assert best_entry is not None
                    good, rung, end, setting = best_entry
                else:
                    good, rung, end = _peak(pid, slo)
                out_rows.append({
                    "term": "tpot",
                    "x": f"{tpot_ms:g}",
                    "ttft_slack_s": f"{default_slo['base_s']:g}",
                    "ttft_slope_tok_per_s": int(default_slo["input_tps"]),
                    "tpot_ms": tpot_ms,
                    "policy": pid,
                    "goodtps": f"{good:.4f}",
                    "rate": rung,
                    "on_ladder_end": end,
                    "setting": setting,
                })

    fieldnames = [
        "term", "x", "ttft_slack_s", "ttft_slope_tok_per_s", "tpot_ms",
        "policy", "goodtps", "rate", "on_ladder_end", "setting",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return out_rows


def _add_window_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--setup", choices=C.SETUPS, required=True)
    parser.add_argument("--codex", action="store_true",
                        help="use Codex window [1200, 1800) s and 2100 s horizon")
    parser.add_argument("--window", nargs=2, type=float, default=None)
    parser.add_argument("--horizon", type=float, default=None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_imb = sub.add_parser("imbalance", help="build 10 s load matrix NPZ and 30 s imbalance stats")
    p_imb.add_argument("run_dir", type=Path)
    _add_window_args(p_imb)
    p_imb.add_argument("--out", type=Path, default=None, help="optional output .npz path")

    p_cdf = sub.add_parser("latency-cdf", help="export per-request TTFT/TPOT CDF CSV for a cell")
    p_cdf.add_argument("results_dir", type=Path, help="directory created by benchmark.py run")
    p_cdf.add_argument("--cell", required=True, help="cell name (e.g. 30B-PD-r9)")
    _add_window_args(p_cdf)
    p_cdf.add_argument("--out", type=Path, required=True)

    p_slo = sub.add_parser("slo-sweep", help="re-score ladder runs across the paper's SLO grids")
    p_slo.add_argument("results_root", type=Path,
                       help="directory containing <cell>_*/<cell>-<arm>_*/ runs")
    p_slo.add_argument("--cell-prefix", required=True,
                       help="cell prefix before the rung (e.g. 30B-PD, 30B-PO, 235B-PD, codex)")
    p_slo.add_argument("--rungs", nargs="+", required=True,
                       help="ordered rung tags (e.g. r6 r7 r8 r9 r10)")
    p_slo.add_argument(
        "--ssched-setting", action="append", default=[], metavar="LABEL=DIR",
        help="additional SSched ladder root run at an alternative slo_tpot_s "
             "setting for the PD TPOT panel (repeatable, e.g. 15=/path/to/runs)",
    )
    _add_window_args(p_slo)
    p_slo.add_argument("--out", type=Path, required=True)

    p_sum = sub.add_parser("cell-summary", help="summarize TPS, hits, and imbalance for a cell")
    p_sum.add_argument("results_dir", type=Path)
    p_sum.add_argument("--cell", required=True)
    _add_window_args(p_sum)

    args = ap.parse_args(argv)
    window, horizon = default_window_horizon(
        args.setup, codex=args.codex, window=args.window, horizon_s=args.horizon,
    )
    load_key = "num_running_waiting" if C.CONVENTION[args.setup] == "PO" else "num_running"

    if args.cmd == "imbalance":
        t, matrices, engine_ids = compute_load_matrix(args.run_dir, args.setup, window=window)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out, t=t, **matrices)
        stats = summarize_imbalance(matrices, load_key)
        print(json.dumps({
            "run_dir": str(args.run_dir),
            "engines": len(engine_ids),
            "load_key": load_key,
            "imbalance_30s": stats,
            "npz": str(args.out) if args.out else None,
        }, indent=2))
        return

    if args.cmd == "latency-cdf":
        arm_runs = _find_cell_runs(args.results_dir, args.cell)
        if not arm_runs:
            raise SystemExit(f"no runs matching {args.cell}-<arm>_* in {args.results_dir}")
        n = export_latency_cdf(arm_runs, args.setup, args.out, window=window, horizon_s=horizon)
        print(f"wrote {args.out} ({n} rows across {len(arm_runs)} arms)")
        return

    if args.cmd == "slo-sweep":
        ladder_runs: list[tuple[str, str, Path]] = []
        for rung in args.rungs:
            cell = f"{args.cell_prefix}-{rung}"
            for arm in ARM_TO_POLICY_ID:
                matches = sorted(args.results_root.glob(f"**/{cell}-{arm}_*/manifest.json"))
                if len(matches) == 1:
                    ladder_runs.append((rung, arm, matches[0].parent))
        if not ladder_runs:
            raise SystemExit(f"no matching ladder runs found under {args.results_root}")
        extra_settings: dict[str, list[tuple[str, Path]]] = {}
        for spec in args.ssched_setting:
            if "=" not in spec:
                raise SystemExit(f"invalid --ssched-setting {spec!r}; expected LABEL=DIR")
            label, root_str = spec.split("=", 1)
            s_root = Path(root_str)
            s_runs: list[tuple[str, Path]] = []
            for rung in args.rungs:
                cell = f"{args.cell_prefix}-{rung}"
                matches = sorted(s_root.glob(f"**/{cell}-ssched_*/manifest.json"))
                if len(matches) == 1:
                    s_runs.append((rung, matches[0].parent))
            if not s_runs:
                raise SystemExit(f"no matching ssched runs for setting {label!r} under {s_root}")
            extra_settings[label] = s_runs
        rows = export_slo_sweep(
            ladder_runs, args.setup, args.out,
            window=window, horizon_s=horizon,
            extra_ssched_settings=extra_settings or None,
        )
        print(f"wrote {args.out} ({len(rows)} rows from {len(ladder_runs)} runs)")
        return

    if args.cmd == "cell-summary":
        arm_runs = _find_cell_runs(args.results_dir, args.cell)
        if not arm_runs:
            raise SystemExit(f"no runs matching {args.cell}-<arm>_* in {args.results_dir}")
        summary = []
        for arm, run_dir in arm_runs:
            metrics = ladder.score(run_dir, args.setup, window=window, horizon_s=horizon)
            if (run_dir / "engine_state.jsonl").is_file():
                _t, matrices, _eids = compute_load_matrix(run_dir, args.setup, window=window)
                metrics["imbalance_30s"] = summarize_imbalance(matrices, load_key)
            summary.append({"arm": arm, **metrics})
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
