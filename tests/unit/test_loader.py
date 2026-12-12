"""Loader: session resolution over the golden mini trace."""

from pathlib import Path

from ssched.trace.loader import group_by_session, load_trace

MINI_TRACE = Path(__file__).parent.parent / "data" / "mini_trace.jsonl"


def test_every_record_gets_a_session_id():
    records = load_trace(MINI_TRACE)
    assert len(records) == 22
    assert all(r.session_id is not None for r in records)


def test_session_count_and_chains():
    by_session = group_by_session(load_trace(MINI_TRACE))
    assert len(by_session) == 14

    # Deep chain 109 -> 112 -> 114 -> 116 -> 120 is one session.
    deep = by_session["109"]
    assert [r.chat_id for r in deep] == [109, 112, 114, 116, 120]
    assert [r.turn for r in deep] == [1, 2, 3, 4, 5]

    # 3-turn chain rooted at 102; file order had turn 3 (ts 33.0) *after*
    # a later root — grouping must still sort turns correctly.
    assert [r.chat_id for r in by_session["102"]] == [102, 110, 118]


def test_explicit_session_id_wins():
    by_session = group_by_session(load_trace(MINI_TRACE))
    assert [r.chat_id for r in by_session["sess-explicit-6"]] == [106]
    assert "106" not in by_session


def test_orphan_parent_falls_back_to_parent_id():
    by_session = group_by_session(load_trace(MINI_TRACE))
    assert [r.chat_id for r in by_session["999"]] == [107]


def test_request_limit():
    records = load_trace(MINI_TRACE, request_limit=5)
    assert len(records) == 5
    assert [r.chat_id for r in records] == [101, 102, 103, 104, 105]
