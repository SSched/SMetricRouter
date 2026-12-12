"""Contract tests for the codex SWE-Bench-Pro trace importer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ssched.trace.codex_sharegpt import (
    ImportParams,
    NominalService,
    ThinkTimeModel,
    _block_hashes,
    import_codex_traces,
)
from ssched.trace.loader import group_by_session, load_trace
from ssched.trace.schema import HASH_BLOCK_TOKENS

pytest.importorskip("tokenizers")


def _write_source(path: Path, trials: list[list[str]]) -> Path:
    path.write_text(json.dumps([
        {"conversations": [
            {"from": "human" if i % 2 == 0 else "gpt", "value": value}
            for i, value in enumerate(messages)
        ]}
        for messages in trials
    ]), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {str(i): i for i in range(4096)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(str(path))
    return path


def _words(n: int, offset: int = 0) -> str:
    return " ".join(str((offset + i) % 4096) for i in range(n))


def test_prompt_grows_and_session_chain_is_linear(tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600), _words(20), _words(600, 600), _words(20)],
    ])
    out = tmp_path / "trace.jsonl"
    import_codex_traces(source, tokenizer_path, out, ImportParams(seed=1))

    rows = load_trace(out)
    assert [r.turn for r in rows] == [1, 2]
    assert rows[0].parent_chat_id == -1
    assert rows[1].parent_chat_id == rows[0].chat_id
    assert rows[0].session_id == rows[1].session_id
    # turn 2 prompt = turn 1 prompt + its output + the new message
    assert rows[1].input_length == (
        rows[0].input_length + rows[0].output_length + 600)
    assert rows[0].time_to_parent_chat is None
    assert rows[1].time_to_parent_chat is not None


def test_shared_prefix_blocks_are_identical_across_sessions(
        tmp_path, tokenizer_path):
    shared = _words(1200)
    source = _write_source(tmp_path / "src.json", [
        [shared + " " + _words(600, 2000), _words(10)],
        [shared + " " + _words(600, 3000), _words(10)],
    ])
    out = tmp_path / "trace.jsonl"
    import_codex_traces(source, tokenizer_path, out, ImportParams(seed=1))

    rows = load_trace(out)
    assert len(rows) == 2
    # 1200 shared tokens = two whole blocks, and the third diverges.
    assert rows[0].hash_ids[:2] == rows[1].hash_ids[:2]
    assert rows[0].hash_ids[2] != rows[1].hash_ids[2]


def test_reconstructed_head_pins_blocks_the_text_does_not_share(
        tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(2200, 100), _words(10)],
        [_words(2200, 900), _words(10)],
    ])
    out = tmp_path / "trace.jsonl"
    import_codex_traces(source, tokenizer_path, out, ImportParams(
        seed=1, shared_system_prefix_tokens=3 * HASH_BLOCK_TOKENS))

    rows = load_trace(out)
    assert rows[0].hash_ids[:3] == rows[1].hash_ids[:3]
    assert rows[0].hash_ids[3] != rows[1].hash_ids[3]


def test_replicas_do_not_hand_each_other_cache_hits(tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(1200), _words(10)],
    ])
    out = tmp_path / "trace.jsonl"
    import_codex_traces(source, tokenizer_path, out,
                        ImportParams(seed=1, replicas=2))

    rows = load_trace(out)
    assert len(rows) == 2
    assert rows[0].session_id != rows[1].session_id
    assert rows[0].chat_id != rows[1].chat_id
    assert rows[0].input_length == rows[1].input_length
    assert set(rows[0].hash_ids).isdisjoint(rows[1].hash_ids)


def test_session_admission_nests_as_the_count_rises(tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10)] for i in range(20)
    ])
    kept = {}
    for n in (5, 10, 20):
        out = tmp_path / f"trace_{n}.jsonl"
        import_codex_traces(source, tokenizer_path, out,
                            ImportParams(seed=7, sessions=n))
        kept[n] = set(group_by_session(load_trace(out)))
        assert len(kept[n]) == n
    assert kept[5] < kept[10] < kept[20]


def test_replicated_rungs_nest_onto_the_unreplicated_ones(
        tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10)] for i in range(8)
    ])

    def sessions_at(n: int, replicas: int) -> set[str]:
        out = tmp_path / f"trace_{n}_{replicas}.jsonl"
        import_codex_traces(source, tokenizer_path, out, ImportParams(
            seed=11, sessions=n, replicas=replicas))
        return set(group_by_session(load_trace(out)))

    # Replica 0 is admitted before replica 1, so a rung inside the source
    # pool is the same session set with or without replicas, and raising
    # either knob only adds sessions.
    assert sessions_at(5, 1) == sessions_at(5, 2)
    assert sessions_at(8, 1) == sessions_at(8, 2)
    assert sessions_at(5, 2) < sessions_at(8, 2) < sessions_at(12, 2)
    assert len(sessions_at(12, 2)) == 12


def test_arrivals_and_think_times_do_not_move_with_the_population(
        tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10), _words(600, 900 + i), _words(10)]
        for i in range(12)
    ])
    small = tmp_path / "small.jsonl"
    big = tmp_path / "big.jsonl"
    import_codex_traces(source, tokenizer_path, small,
                        ImportParams(seed=3, sessions=4))
    import_codex_traces(source, tokenizer_path, big,
                        ImportParams(seed=3, sessions=12))

    by_small = group_by_session(load_trace(small))
    by_big = group_by_session(load_trace(big))
    for sid, turns in by_small.items():
        assert [r.timestamp for r in turns] == [
            r.timestamp for r in by_big[sid]]
        assert [r.time_to_parent_chat for r in turns] == [
            r.time_to_parent_chat for r in by_big[sid]]


def test_pre_roll_opens_the_trace_with_sessions_mid_flight(
        tmp_path, tokenizer_path):
    # Six-turn sessions with a constant 100 s gap, so a session lives
    # ~600 s; with a 600 s pre-roll ahead of a 600 s span, sessions born
    # in the pre-roll enter cropped and the earliest never appear.
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10)] * 6 for i in range(40)
    ])
    think = ThinkTimeModel(median_s=100.0, p90_s=100.0)
    flat = tmp_path / "flat.jsonl"
    rolled = tmp_path / "rolled.jsonl"
    import_codex_traces(source, tokenizer_path, flat,
                        ImportParams(seed=5, span_seconds=600.0, think=think))
    stats = import_codex_traces(
        source, tokenizer_path, rolled,
        ImportParams(seed=5, span_seconds=600.0, pre_roll_seconds=600.0,
                     think=think))

    rows = load_trace(rolled)
    assert all(r.timestamp >= 0.0 for r in rows)
    by_session = group_by_session(rows)
    assert stats.sessions_emitted == 40
    assert stats.sessions_in_trace == len(by_session) < 40
    mid_flight = [turns for turns in by_session.values()
                  if turns[0].turn > 1]
    assert mid_flight, "some session must enter after its first turn"
    for turns in mid_flight:
        assert turns[0].parent_chat_id >= 0
        assert turns[0].time_to_parent_chat is not None
        assert [r.turn for r in turns] == list(
            range(turns[0].turn, turns[0].turn + len(turns)))
    # Without a pre-roll every session opens on turn 1.
    assert all(turns[0].turn == 1
               for turns in group_by_session(load_trace(flat)).values())
    meta = json.loads(rolled.with_suffix(".jsonl.meta.json").read_text())
    assert meta["pre_roll_seconds"] == 600.0
    assert meta["arrival_span_seconds"] == 1200.0


def test_pre_roll_rungs_nest_and_keep_their_timestamps(
        tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10)] * 4 for i in range(24)
    ])
    traces = {}
    for n in (8, 16, 24):
        out = tmp_path / f"trace_{n}.jsonl"
        import_codex_traces(source, tokenizer_path, out, ImportParams(
            seed=9, sessions=n, span_seconds=300.0, pre_roll_seconds=300.0))
        traces[n] = group_by_session(load_trace(out))
    assert set(traces[8]) <= set(traces[16]) <= set(traces[24])
    for sid, turns in traces[8].items():
        assert [(r.turn, r.timestamp) for r in turns] == [
            (r.turn, r.timestamp) for r in traces[24][sid]]


def test_think_time_matches_the_dataset_card_percentiles():
    import random

    model = ThinkTimeModel()
    rng = random.Random(0)
    draws = sorted(model.draw(rng) for _ in range(200_000))
    p50 = draws[len(draws) // 2]
    p90 = draws[int(0.90 * len(draws))]
    assert p50 == pytest.approx(5.2, rel=0.05)
    assert p90 == pytest.approx(23.0, rel=0.05)
    assert sum(draws) / len(draws) == pytest.approx(10.5, rel=0.10)


def test_nominal_arrival_waits_for_parent_service():
    from ssched.trace.codex_sharegpt import _trial_rows, ImportStats

    rows = list(_trial_rows(
        trial_index=0, replica=0,
        messages=[[1] * 800, [2], [3] * 8000, [4]], arrival_s=0,
        params=ImportParams(
            think=ThinkTimeModel(median_s=1, p90_s=1),
            service=NominalService(tpot_s=0)),
        seen_blocks=set(), stats=ImportStats()))
    assert rows[1].timestamp == pytest.approx(2.1)


def test_replayed_preroll_preserves_complete_session_history(
        tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10)] * 4 for i in range(12)])
    out = tmp_path / "trace.jsonl"
    import_codex_traces(source, tokenizer_path, out, ImportParams(
        span_seconds=600, pre_roll_seconds=600, replay_pre_roll=True,
        arrival_scheme="stratified"))
    rows = load_trace(out)
    assert min(r.timestamp for r in rows) == -600
    assert len(rows) == 48
    for turns in group_by_session(rows).values():
        assert turns[0].turn == 1
        assert turns[0].parent_chat_id == -1
        assert [r.turn for r in turns] == [1, 2, 3, 4]


def test_stratified_arrivals_nest_and_cover_the_span(
        tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [
        [_words(600, 10 * i), _words(10)] for i in range(16)])
    traces = []
    for n in (8, 16):
        out = tmp_path / f"trace{n}.jsonl"
        import_codex_traces(source, tokenizer_path, out, ImportParams(
            sessions=n, span_seconds=800, arrival_scheme="stratified"))
        rows = load_trace(out)
        assert sorted(int(r.timestamp // 100) for r in rows) == [
            b for b in range(8) for _ in range(n // 8)]
        traces.append({r.chat_id: r.timestamp for r in rows})
    assert all(traces[1][k] == v for k, v in traces[0].items())


def test_only_whole_blocks_get_ids():
    assert _block_hashes(list(range(HASH_BLOCK_TOKENS - 1))) == []
    assert len(_block_hashes(list(range(2 * HASH_BLOCK_TOKENS + 5)))) == 2


def test_sidecar_records_provenance(tmp_path, tokenizer_path):
    source = _write_source(tmp_path / "src.json", [[_words(600), _words(10)]])
    out = tmp_path / "trace.jsonl"
    import_codex_traces(source, tokenizer_path, out, ImportParams(
        seed=5, replicas=1, shared_system_prefix_tokens=1024,
        think=ThinkTimeModel(service_offset_s=2.0),
        service=NominalService(tpot_s=0.0)))

    meta = json.loads((out.parent / (out.name + ".meta.json")).read_text())
    assert meta["seed"] == 5
    assert meta["shared_system_prefix_tokens"] == 1024
    assert meta["think_service_offset_s"] == 2.0
    assert len(meta["source_sha256"]) == 64
    assert len(meta["tokenizer_sha256"]) == 64
