"""Unit tests for materializing artifact trace rungs from bundled .xz archives."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
TRACES_DIR = ROOT / "artifact" / "traces"


def _load_prepare_traces():
    path = TRACES_DIR / "prepare_traces.py"
    spec = importlib.util.spec_from_file_location("prepare_traces", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_target_name():
    mod = _load_prepare_traces()
    checksums = mod.load_checksums(TRACES_DIR)
    assert mod.resolve_target_name("r9", checksums) == "agent_traceA_1800s_r9.jsonl"
    assert mod.resolve_target_name("r1p75", checksums) == "agent_traceA_1800s_r1p75.jsonl"
    assert mod.resolve_target_name("n470", checksums) == "codex_sharegpt_trace_1800s_n470.jsonl"
    assert (
        mod.resolve_target_name("agent_traceA_1800s_r16.jsonl", checksums)
        == "agent_traceA_1800s_r16.jsonl"
    )
    with pytest.raises(ValueError, match="unknown trace rung"):
        mod.resolve_target_name("r999", checksums)


def test_materialize_all_rungs_matches_sha256sums(tmp_path: Path):
    mod = _load_prepare_traces()
    checksums = mod.load_checksums(TRACES_DIR)

    paths, materialized, cached = mod.materialize_traces(
        output_dir=tmp_path, source_dir=TRACES_DIR, quiet=True
    )
    assert len(paths) == len(checksums) == 27
    assert materialized == 27
    assert cached == 0
    for path in paths:
        assert path.is_file()
        assert mod.sha256_file(path) == checksums[path.name]

    # Second call is a fast idempotent cache hit.
    paths2, materialized2, cached2 = mod.materialize_traces(
        output_dir=tmp_path, source_dir=TRACES_DIR, quiet=True
    )
    assert paths2 == paths
    assert materialized2 == 0
    assert cached2 == 27

    # --verify-only passes on the materialized directory.
    verified, mat3, cached3 = mod.materialize_traces(
        output_dir=tmp_path, verify_only=True, source_dir=TRACES_DIR, quiet=True
    )
    assert len(verified) == 27
    assert mat3 == 0
    assert cached3 == 27


def test_materialize_subset_and_corrupt_handling(tmp_path: Path):
    mod = _load_prepare_traces()
    checksums = mod.load_checksums(TRACES_DIR)

    paths, materialized, cached = mod.materialize_traces(
        output_dir=tmp_path, targets=["r0p75", "n320"], source_dir=TRACES_DIR, quiet=True
    )
    assert materialized == 2
    assert cached == 0
    assert [p.name for p in paths] == [
        "agent_traceA_1800s_r0p75.jsonl",
        "codex_sharegpt_trace_1800s_n320.jsonl",
    ]

    # Corrupting an existing trace must fail without --force and recover with --force.
    target = paths[0]
    target.write_text("corrupted\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected sha256"):
        mod.materialize_traces(
            output_dir=tmp_path, targets=["r0p75"], source_dir=TRACES_DIR, quiet=True
        )
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        mod.materialize_traces(
            output_dir=tmp_path,
            targets=["r0p75"],
            verify_only=True,
            source_dir=TRACES_DIR,
            quiet=True,
        )

    repaired, mat_fix, _ = mod.materialize_traces(
        output_dir=tmp_path,
        targets=["r0p75"],
        force=True,
        source_dir=TRACES_DIR,
        quiet=True,
    )
    assert mat_fix == 1
    assert mod.sha256_file(repaired[0]) == checksums[target.name]


def test_benchmark_ensure_traces_auto_materializes(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("benchmark", ROOT / "artifact/benchmark.py")
    assert spec and spec.loader
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    target = tmp_path / bench.trace_name("r9")
    assert not target.exists()
    bench.ensure_traces([target])
    assert target.is_file()
    assert bench.sha256_of(target) == bench.CHECKSUMS[target.name]

    # Corrupted existing trace is rejected rather than silently overwritten.
    target.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trace digest mismatch"):
        bench.ensure_traces([target])
