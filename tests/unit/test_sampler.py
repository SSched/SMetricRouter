"""Sampler properties: determinism, session integrity, timing, nesting."""

import itertools
import json
import random
from pathlib import Path

from ssched.trace.loader import group_by_session, load_trace
from ssched.trace.sampler import (
    build_output, sample_sessions, summarize, write_jsonl,
)
from ssched.trace.schema import TraceRecord

MINI_TRACE = Path(__file__).parent.parent / "data" / "mini_trace.jsonl"


def synthetic_sessions(n_sessions: int = 200, seed: int = 7):
    """Deterministic synthetic trace: ~30% multi-turn, shared block 1000."""
    rng = random.Random(seed)
    records = []
    chat_id = 1
    next_block = 2000
    for _ in range(n_sessions):
        ts = rng.uniform(0, 3600)
        n_turns = rng.choice([1] * 7 + [2, 3, 5])
        blocks = [1000, next_block]
        next_block += 1
        parent = -1
        for turn in range(1, n_turns + 1):
            records.append(TraceRecord(
                chat_id=chat_id, parent_chat_id=parent, timestamp=ts,
                input_length=len(blocks) * 512, output_length=64,
                type="chat", turn=turn, hash_ids=tuple(blocks),
            ))
            parent = chat_id
            chat_id += 1
            ts += rng.uniform(1, 60)
            blocks = blocks + [next_block]
            next_block += 1
    records.sort(key=lambda r: r.timestamp)
    # Re-resolve sessions through the loader path (records lack session_id).
    from ssched.trace.loader import resolve_session_id
    from dataclasses import replace
    chat_to_session: dict[int, str] = {}
    resolved = [
        replace(r, session_id=resolve_session_id(
            r.chat_id, r.parent_chat_id, chat_to_session))
        for r in records
    ]
    return group_by_session(resolved)


def test_deterministic_given_seed():
    sessions = synthetic_sessions()
    a = sample_sessions(sessions, sample_ratio=0.2, seed=42)
    b = sample_sessions(sessions, sample_ratio=0.2, seed=42)
    c = sample_sessions(sessions, sample_ratio=0.2, seed=43)
    assert a.session_ids == b.session_ids
    assert a.session_ids != c.session_ids


def test_session_integrity_never_split():
    sessions = synthetic_sessions()
    selected = sample_sessions(sessions, sample_ratio=0.3, seed=1).session_ids
    rows = build_output(sessions, selected)
    by_sid: dict[str, int] = {}
    for row in rows:
        by_sid[row["session_id"]] = by_sid.get(row["session_id"], 0) + 1
    for sid, count in by_sid.items():
        assert count == len(sessions[sid]), f"session {sid} was split"


def test_output_rezeroed_and_sorted():
    sessions = synthetic_sessions()
    selected = sample_sessions(sessions, sample_ratio=0.2, seed=5).session_ids
    rows = build_output(sessions, selected)
    assert rows[0]["timestamp"] == 0.0
    timestamps = [row["timestamp"] for row in rows]
    assert timestamps == sorted(timestamps)
    assert all(t >= 0 for t in timestamps)


def test_target_requests_mode():
    sessions = synthetic_sessions()
    selected = sample_sessions(sessions, target_requests=50, seed=9).session_ids
    total = sum(len(sessions[s]) for s in selected)
    assert total >= 50
    # Overshoot is at most one session's worth of turns.
    assert total - len(sessions[selected[-1]]) < 50


def test_load_ladder_is_nested():
    """A heavier rung must contain every session of a lighter one.

    Load sweeps read good-TPS across rungs, so a session dropped on the
    way up would show as a load effect that is really a re-drawn
    workload.  Checks every pair, not just neighbours, since the useful
    property is transitive.
    """
    sessions = synthetic_sessions(n_sessions=1500)
    ratios = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3]
    drawn = {
        ratio: set(sample_sessions(
            sessions, sample_ratio=ratio,
            window_seconds=1200, seed=42).session_ids)
        for ratio in ratios
    }
    for light, heavy in itertools.combinations(ratios, 2):
        missing = drawn[light] - drawn[heavy]
        assert not missing, (
            f"r={light} kept {len(missing)} session(s) that r={heavy} "
            f"dropped, e.g. {sorted(missing)[:3]}")
    # A ladder that nested by collapsing to one set would pass the above.
    assert all(len(drawn[a]) < len(drawn[b])
               for a, b in zip(ratios, ratios[1:]))


def test_extras_and_fields_pass_through(tmp_path):
    sessions = group_by_session(load_trace(MINI_TRACE))
    selected = list(sessions)  # keep everything
    rows = build_output(sessions, selected)
    out = tmp_path / "sampled.jsonl"
    write_jsonl(rows, out)

    reloaded = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(reloaded) == 22
    tagged = next(r for r in reloaded if r["chat_id"] == 108)
    assert tagged["custom_tag"] == "golden"
    assert all("session_id" in r for r in reloaded)
    # Sampling must preserve the ttp annotation untouched.
    turn2 = next(r for r in reloaded if r["chat_id"] == 110)
    assert turn2["time_to_parent_chat"] == 4.2


def test_active_admission_is_the_exact_window_slice():
    """At ratio 1.0 with no cap, admit='active' must reproduce the source
    window verbatim: every request inside [start, end), none outside,
    timestamps re-zeroed to the window START (not the first request).
    Left-censoring (dropping mid-flight sessions) is exactly the bug this
    mode exists to fix, so exactness here is the load-bearing contract.
    """
    sessions = synthetic_sessions(n_sessions=800)
    selection = sample_sessions(
        sessions, sample_ratio=1.0, window_seconds=600, admit="active",
        seed=42)
    start, end = selection.window
    rows = build_output(sessions, selection.session_ids,
                        window=selection.window)

    expected = sum(
        1 for turns in sessions.values() for r in turns
        if start <= r.timestamp < end)
    assert len(rows) == expected
    assert all(0 <= row["timestamp"] < 600 for row in rows)

    # Some admitted session must be mid-flight (born before the window).
    born_before = [
        sid for sid in selection.session_ids
        if min(r.timestamp for r in sessions[sid]) < start]
    assert born_before, "window placement left no mid-flight sessions"


def test_active_admission_ladder_is_nested():
    sessions = synthetic_sessions(n_sessions=1500)
    ratios = [0.05, 0.1, 0.2, 0.3]
    drawn = {
        ratio: set(sample_sessions(
            sessions, sample_ratio=ratio,
            window_seconds=1200, admit="active", seed=42).session_ids)
        for ratio in ratios
    }
    for light, heavy in itertools.combinations(ratios, 2):
        assert drawn[light] <= drawn[heavy]
    assert all(len(drawn[a]) < len(drawn[b])
               for a, b in zip(ratios, ratios[1:]))


def test_summary_counts():
    sessions = group_by_session(load_trace(MINI_TRACE))
    selected = list(sessions)
    rows = build_output(sessions, selected)
    summary = summarize(sessions, selected, rows)
    assert summary.n_sessions == 14
    assert summary.n_requests == 22
    assert summary.n_multi_turn_sessions == 4  # 102, 104, 109, 117 chains
    assert summary.shared_hash_blocks >= 1  # block 1000 at minimum
