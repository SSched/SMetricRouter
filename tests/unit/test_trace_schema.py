"""TraceRecord contract: lossless round-trip over the golden mini trace."""

import json
from pathlib import Path

import pytest

from ssched.trace.schema import HASH_BLOCK_TOKENS, TraceRecord, TraceSchemaError

MINI_TRACE = Path(__file__).parent.parent / "data" / "mini_trace.jsonl"


def _rows() -> list[dict]:
    return [json.loads(line) for line in MINI_TRACE.read_text().splitlines()]


def test_mini_trace_shape():
    rows = _rows()
    assert len(rows) == 22
    roots = [r for r in rows if r["parent_chat_id"] == -1]
    assert len(roots) == 13  # 14 sessions incl. one orphan-parent follow-up


def test_round_trip_is_lossless():
    for row in _rows():
        rec = TraceRecord.from_dict(row)
        assert rec.to_dict() == row
        # And through the line form too.
        assert TraceRecord.from_line(rec.to_line()).to_dict() == row


def test_unknown_keys_preserved_in_extra():
    row = next(r for r in _rows() if r["chat_id"] == 108)
    rec = TraceRecord.from_dict(row)
    assert rec.extra == {"custom_tag": "golden"}
    assert rec.to_dict()["custom_tag"] == "golden"


def test_optional_fields():
    rows = {r["chat_id"]: TraceRecord.from_dict(r) for r in _rows()}
    assert rows[106].session_id == "sess-explicit-6"
    assert rows[101].session_id is None
    assert rows[110].time_to_parent_chat == 4.2
    assert rows[121].time_to_parent_chat is None  # turn-2 without annotation
    assert rows[101].is_session_root
    assert not rows[107].is_session_root  # orphan parent, still not a root


def test_hash_block_geometry():
    # Most rows: input_length == len(hash_ids) * 512; keep the deliberate
    # exceptions (padding session: 104/111, truncation: 105) as contract
    # examples.
    for row in _rows():
        rec = TraceRecord.from_dict(row)
        block_tokens = len(rec.hash_ids) * HASH_BLOCK_TOKENS
        if rec.chat_id in (104, 111):
            assert rec.input_length > block_tokens
        elif rec.chat_id == 105:
            assert rec.input_length < block_tokens
        else:
            assert rec.input_length == block_tokens


def test_validation_rejects_bad_rows():
    good = _rows()[0]
    with pytest.raises(TraceSchemaError):
        TraceRecord.from_dict({k: v for k, v in good.items() if k != "chat_id"})
    with pytest.raises(TraceSchemaError):
        TraceRecord.from_dict({**good, "input_length": -1})
    with pytest.raises(TraceSchemaError):
        TraceRecord.from_dict({**good, "turn": -2})
    with pytest.raises(TraceSchemaError):
        TraceRecord.from_dict({**good, "hash_ids": ["not-an-int"]})
    with pytest.raises(TraceSchemaError):
        TraceRecord.from_dict({**good, "time_to_parent_chat": -0.5})
