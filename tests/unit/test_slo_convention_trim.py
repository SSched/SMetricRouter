"""The reporting convention's scored set must stay trimmed BY DEFAULT.

A request whose TRACE asked for more than TRIM_OUT_TOKENS output tokens
leaves the metric -- numerator and denominator, every arm.  Every scorer
reaches that rule through the default argument of the loaders below, so a
loader that quietly stops trimming does not raise anything; it silently
prints pre-trim numbers next to a header claiming the trim.

These tests are cheap and pin the contract, not an implementation.
"""
import json

from pathlib import Path

import pytest

from ssched.scoring import ladder, slo_convention as C


def _run_dir(tmp_path, rows):
    (tmp_path / "requests.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    return str(tmp_path)


def _row(rid, *, out_len, t_off=600.0, lat=1.0, in_len=1000, out_tok=None):
    """One replay row, in-window and inside the horizon by construction."""
    return {
        "request_id": rid,
        "output_length": out_len,                      # what the TRACE asked
        "actual_output_tokens": out_len if out_tok is None else out_tok,
        "input_length": in_len,
        "effective_input_length": in_len,
        "latency_s": lat,
        "t_dispatch_unix": 1_000_000.0 + t_off,
        "t_first_token_unix": 1_000_000.0 + t_off + 0.1,
        "error": None,
    }


def test_threshold_is_the_published_one():
    assert C.TRIM_OUT_TOKENS == 16384


def test_over_trim_reads_the_trace_not_the_run():
    """Keying on actual_output_tokens would make the removed set arm-dependent."""
    assert C.over_trim(_row("a", out_len=16385, out_tok=10))
    assert not C.over_trim(_row("b", out_len=16384, out_tok=99999))
    assert not C.over_trim(_row("c", out_len=16385), trim=None)


# t0 is the earliest dispatch over the run, and the window is measured from
# it, so every fixture needs a row at offset 0 to anchor the clock.  That
# anchor is itself outside [300, 1500) and never appears in a scored set.
ANCHOR = ("t0_anchor", 0.0)


@pytest.mark.parametrize("setup", ["30B-PD", "235B-PD", "30B-PO"])
def test_loaders_trim_by_default(tmp_path, setup):
    d = _run_dir(tmp_path, [_row(ANCHOR[0], out_len=10, t_off=ANCHOR[1]),
                            _row("keep", out_len=100, t_off=600.0),
                            _row("drop", out_len=40000, t_off=700.0)])
    kept = C.load_scored(d, setup)
    assert [r["request_id"] for r in kept] == ["keep"], (
        f"{setup}: load_scored must trim without being asked")
    assert len(C.load_scored(d, setup, trim=None)) == 2


def test_trim_is_opt_out_not_opt_in(tmp_path):
    """A caller must be able to get the untrimmed set, explicitly."""
    d = _run_dir(tmp_path, [_row(ANCHOR[0], out_len=10, t_off=ANCHOR[1]),
                            _row("a", out_len=40000, t_off=600.0)])
    assert C.load_scored(d, "30B-PD") == []
    assert len(C.load_scored(d, "30B-PD", trim=None)) == 1


def test_window_origin_does_not_move_with_the_trim(tmp_path):
    """t0 is taken before the trim; otherwise dropping an early long request
    would shift every other row's in-window test."""
    d = _run_dir(tmp_path, [_row("early_long", out_len=40000, t_off=0.0),
                            _row("in", out_len=10, t_off=600.0),
                            _row("late", out_len=10, t_off=1600.0)])
    assert [r["request_id"] for r in C.load_scored(d, "30B-PD")] == ["in"]


def test_describe_states_the_trim():
    """describe() is printed by the comparison tools as their provenance
    line; it must not claim a trim the loaders are not applying."""
    for setup in C.SETUPS:
        assert str(C.TRIM_OUT_TOKENS) in C.describe(setup)


def test_po_counts_offered_requests_without_a_terminal(tmp_path):
    d = _run_dir(tmp_path, [_row("anchor", out_len=1, t_off=0),
                            _row("completed", out_len=1, t_off=1300)])
    start = _row("cancelled", out_len=1, t_off=1400)
    start.update(error="awaiting_terminal_record", latency_s=None)
    (tmp_path / "requests.starts.jsonl").write_text(json.dumps(start) + "\n")
    rows = C.inwindow_dispatched_po(d, window=(1200, 1800))
    assert {r["request_id"] for r in rows} == {"completed", "cancelled"}
    assert len(C.scored_po(rows)) == 1


def test_po_horizon_miss_remains_in_attainment_denominator(tmp_path):
    d = _run_dir(tmp_path, [_row("anchor", out_len=1, t_off=0),
                            _row("late", out_len=1, t_off=1400, lat=500)])
    rows = C.inwindow_dispatched_po(d)
    assert len(rows) == 1
    assert rows[0]["error"] == "completion_horizon"
    assert C.scored_po(rows) == []


@pytest.mark.parametrize("failure_kind", ["horizon", "missing_terminal", "error"])
def test_ladder_po_attainment_keeps_failed_requests_in_denominator(
    tmp_path: Path, failure_kind: str
):
    """PO attainment_pct must use offered in-window requests as denominator."""
    ok_row = _row("ok", out_len=1, t_off=600.0, lat=0.5, in_len=16000)
    rows = [_row("anchor", out_len=1, t_off=0.0, lat=0.5, in_len=1000), ok_row]
    if failure_kind == "horizon":
        rows.append(_row("fail", out_len=1, t_off=1400.0, lat=500.0, in_len=16000))
    elif failure_kind == "error":
        err = _row("fail", out_len=1, t_off=700.0, lat=0.5, in_len=16000)
        err.update(error="request_timeout", latency_s=None)
        rows.append(err)
    elif failure_kind == "missing_terminal":
        start = _row("fail", out_len=1, t_off=700.0, lat=0.5, in_len=16000)
        start.update(error="awaiting_terminal_record", latency_s=None)
        (tmp_path / "requests.starts.jsonl").write_text(json.dumps(start) + "\n")

    _run_dir(tmp_path, rows)
    metrics = ladder.score(tmp_path, "30B-PO")
    assert metrics["window_req"] == 2
    assert metrics["completed_req"] == 1
    assert metrics["good_req"] == 1
    assert metrics["attainment_pct"] == pytest.approx(50.0)
    assert metrics["goodtps"] == pytest.approx(16000.0 / 1200.0)
