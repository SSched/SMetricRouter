"""Unit tests for custom SLO scoring overrides and figure data extraction."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from ssched.scoring import ladder

ROOT = Path(__file__).parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_pd_run(run_dir: Path, *, latency_s: float, n_req: int = 10) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_700_000_000.0
    reqs = []
    for i in range(n_req):
        td = t0 + 350.0 + i * 5.0
        reqs.append({
            "request_id": f"r{i}",
            "session_id": f"s{i}",
            "turn_id": 1,
            "trace_timestamp_s": float(i),
            "input_length": 16000,
            "output_length": 100,
            "request_type": "coder",
            "effective_input_length": 16000,
            "cached_tokens": 12000,
            "external_cached_tokens": 2000,
            "latency_s": latency_s,
            "ttft_s": min(latency_s * 0.3, 1.0),
            "tpot_s": 0.015,
            "actual_output_tokens": 100,
            "requested_output_tokens": 100,
            "error": None,
            "t_dispatch_unix": td,
            "t_first_token_unix": td + 0.5,
            "t_finish_unix": td + latency_s,
            "routed_instance": f"engine_{i % 2}",
        })
    # Include an anchor dispatch at t0 so [300, 1500) covers our rows.
    anchor = dict(reqs[0], request_id="anchor", t_dispatch_unix=t0,
                  t_first_token_unix=t0 + 0.1, t_finish_unix=t0 + 1.0)
    with (run_dir / "requests.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(anchor) + "\n")
        for r in reqs:
            fh.write(json.dumps(r) + "\n")

    with (run_dir / "engine_state.jsonl").open("w", encoding="utf-8") as fh:
        for step in range(0, 60, 5):
            ts = t0 + 300.0 + step
            fh.write(json.dumps({
                "engine_id": "engine_0", "ts": ts,
                "num_running": 6, "num_waiting": 1,
                "pending_prefill_tokens": 1000, "ongoing_decode_tokens": 500,
            }) + "\n")
            fh.write(json.dumps({
                "engine_id": "engine_1", "ts": ts,
                "num_running": 2, "num_waiting": 0,
                "pending_prefill_tokens": 200, "ongoing_decode_tokens": 100,
            }) + "\n")


def test_ladder_slo_override(tmp_path: Path):
    run_dir = tmp_path / "run"
    # Budget under default 30B-PD: 1.0 + 16000/16000 + 100*0.02 = 4.0 s
    _write_synthetic_pd_run(run_dir, latency_s=3.5)
    default = ladder.score(run_dir, "30B-PD")
    assert default["good_req"] == 10
    tight = ladder.score(run_dir, "30B-PD", slo_override={"base_s": 0.0, "tpot_s": 0.01})
    # Tight budget: 0 + 1.0 + 1.0 = 2.0 s < 3.5 s -> 0 passers
    assert tight["good_req"] == 0


def test_export_runs_imbalance_cdf_and_slo_sweep(tmp_path: Path):
    export = _load_module("export_runs", ROOT / "artifact/figures/export_runs.py")
    r_fast = tmp_path / "30B-PD-r9-ssched_20260101_000000"
    r_slow = tmp_path / "30B-PD-r9-lmetric_20260101_000000"
    _write_synthetic_pd_run(r_fast, latency_s=3.0)
    _write_synthetic_pd_run(r_slow, latency_s=5.0)

    t, matrices, eids = export.compute_load_matrix(r_fast, "30B-PD", window=(300.0, 360.0))
    assert len(eids) == 2
    assert matrices["num_running"].shape == (6, 2)
    assert np.allclose(t[0], 5.0)
    stats = export.summarize_imbalance(matrices, "num_running")
    # engine_0 has 6 running, engine_1 has 2 -> mean=4, max/mean=1.5
    assert stats["windows"] == 2
    assert stats["mean"] == 1.5
    assert stats["max"] == 1.5

    cdf_csv = tmp_path / "latency.csv"
    n = export.export_latency_cdf([("ssched", r_fast), ("lmetric", r_slow)], "30B-PD", cdf_csv)
    assert n == 20
    with cdf_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["policy"] for r in rows} == {"unified", "lmetric"}

    slo_csv = tmp_path / "slo.csv"
    out_rows = export.export_slo_sweep(
        [("r9", "ssched", r_fast), ("r9", "lmetric", r_slow)],
        "30B-PD",
        slo_csv,
    )
    assert slo_csv.is_file()
    assert {r["term"] for r in out_rows} == {"ttft-slope", "ttft-slack", "tpot"}
    unified_tpot = [r for r in out_rows if r["term"] == "tpot" and r["policy"] == "unified"]
    assert unified_tpot and all(r["setting"] == "20" for r in unified_tpot)


def test_export_slo_sweep_matches_paper_tpot_grids_and_multi_settings(tmp_path: Path):
    export = _load_module("export_runs", ROOT / "artifact/figures/export_runs.py")
    data_dir = ROOT / "artifact/figures/data"
    for setup, fname in (
        ("30B-PD", "qwen30b-32inst-slo-sensitivity.csv"),
        ("235B-PD", "qwen235b-8inst-kvs32-slo-sensitivity.csv"),
    ):
        with (data_dir / fname).open(encoding="utf-8") as fh:
            paper_tpot = sorted({
                int(round(float(r["x"])))
                for r in csv.DictReader(fh)
                if r["term"] == "tpot"
            })
        assert export.TPOT_MS_GRID[setup] == paper_tpot

    # Multi-setting TPOT envelope: default (20 ms) fails at 10 ms (budget 3.0 s)
    # when latency=3.2 s, whereas setting "15" with latency=2.8 s passes.
    r_default = tmp_path / "default" / "30B-PD-r9-ssched_20260101_000000"
    r_tight = tmp_path / "tpot15" / "30B-PD-r9-ssched_20260101_000000"
    _write_synthetic_pd_run(r_default, latency_s=3.2)
    _write_synthetic_pd_run(r_tight, latency_s=2.8)
    (r_default / "manifest.json").write_text(
        json.dumps({"scheduler_args": {"policy_params": {"slo_tpot_s": 0.02}}}),
        encoding="utf-8",
    )
    (r_tight / "manifest.json").write_text(
        json.dumps({"scheduler_args": {"policy_params": {"slo_tpot_s": 0.015}}}),
        encoding="utf-8",
    )

    out_csv = tmp_path / "slo_multi.csv"
    rows = export.export_slo_sweep(
        [("r9", "ssched", r_default)],
        "30B-PD",
        out_csv,
        extra_ssched_settings={"15": [("r9", r_tight)]},
    )
    tpot_10 = next(r for r in rows if r["term"] == "tpot" and int(r["tpot_ms"]) == 10)
    assert tpot_10["setting"] == "15"
    assert float(tpot_10["goodtps"]) > 0


def test_find_cell_runs_discovers_ablation_arms(tmp_path: Path):
    export = _load_module("export_runs", ROOT / "artifact/figures/export_runs.py")
    cell = "ablation-mechanism-30B-PD-r9"
    for arm in ("basic", "load-aware", "slo-aware", "full"):
        run_dir = tmp_path / f"{cell}-{arm}_20260101_000000"
        _write_synthetic_pd_run(run_dir, latency_s=3.0)
        (run_dir / "manifest.json").write_text(
            json.dumps({"name": f"{cell}-{arm}"}),
            encoding="utf-8",
        )
    found = export._find_cell_runs(tmp_path, cell)
    assert [arm for arm, _d in found] == ["basic", "load-aware", "slo-aware", "full"]


def test_render_all_registry_points_to_existing_scripts():
    render = _load_module("render_all", ROOT / "artifact/figures/render_all.py")
    assert len(render.FIGURES) == 25
    for _fid, _grp, script, _desc in render.FIGURES:
        assert (render.SCRIPTS / script).is_file(), script
