"""Annotator: byte-level raw scan + time_to_parent_chat join."""

import json
from pathlib import Path

from ssched.trace.annotate import (
    annotate_records, annotate_trace, needed_chat_ids, parse_int_after,
    scan_timing,
)
from ssched.trace.loader import load_trace

MINI_TRACE = Path(__file__).parent.parent / "data" / "mini_trace.jsonl"


def test_parse_int_after():
    line = b'{"chat_id": 110, "meta": {"request_ready_time_ms": 123456}}'
    assert parse_int_after(line, b'"chat_id":') == 110
    assert parse_int_after(line, b'"request_ready_time_ms":') == 123456
    assert parse_int_after(line, b'"missing":') is None
    assert parse_int_after(b'{"x": -42}', b'"x":') == -42
    assert parse_int_after(b'{"x": -}', b'"x":') is None


def _write_raw(tmp_path: Path, timing: dict[int, tuple[int, int]]) -> Path:
    raw = tmp_path / "raw.jsonl"
    with raw.open("w") as fh:
        for cid, (ready, end) in timing.items():
            fh.write(json.dumps({
                "chat_id": cid, "payload": "x" * 8,
                "meta": {"request_ready_time_ms": ready,
                         "request_end_time_ms": end},
            }) + "\n")
    return raw


def test_scan_timing_finds_needed_only(tmp_path):
    timing = {101: (1000, 2000), 102: (1500, 2500), 110: (9000, 9900)}
    raw = _write_raw(tmp_path, timing)
    found = scan_timing({101, 110}, raw)
    assert found == {101: (1000, 2000), 110: (9000, 9900)}


def test_annotate_records_joins_parent_gap():
    records = load_trace(MINI_TRACE)
    # 102 ends at 10_000ms; 110 ready at 14_200ms -> ttp 4.2s
    # 110 ends at 20_000ms; 118 ready at 19_000ms -> negative, clamp to 0
    timing = {
        102: (500, 10_000),
        110: (14_200, 20_000),
        118: (19_000, 30_000),
    }
    annotated, stats = annotate_records(records, timing)
    by_chat = {r.chat_id: r for r in annotated}

    assert by_chat[110].time_to_parent_chat == 4.2
    assert by_chat[118].time_to_parent_chat == 0.0
    assert by_chat[102].time_to_parent_chat is None  # turn-1 stays bare
    # Rows without timing keep their original annotation state.
    assert by_chat[112].time_to_parent_chat == 1.0  # pre-annotated in trace
    assert stats.n_annotated == 2
    assert stats.n_negative_clamped == 1


def test_needed_chat_ids_excludes_no_parent_markers():
    records = load_trace(MINI_TRACE)
    needed = needed_chat_ids(records)
    assert -1 not in needed
    assert 999 in needed  # orphan parent still looked up
    assert 101 in needed


def test_annotate_trace_end_to_end(tmp_path):
    timing = {
        102: (500, 10_000),
        110: (14_200, 20_000),
    }
    raw = _write_raw(tmp_path, timing)
    out = tmp_path / "annotated.jsonl"
    stats = annotate_trace(MINI_TRACE, out, raw)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 22
    turn2 = next(r for r in rows if r["chat_id"] == 110)
    assert turn2["time_to_parent_chat"] == 4.2
    # Unknown fields survive the annotate rewrite.
    tagged = next(r for r in rows if r["chat_id"] == 108)
    assert tagged["custom_tag"] == "golden"
    assert stats.n_annotated == 1
