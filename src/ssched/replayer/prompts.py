"""Prompt construction: trace hash_ids → deterministic token blocks.

Same hash_id → same 512 token ids → prefix-cache hit in the engine;
ported verbatim from the old replayer for parity. The realized-prefix
substitution keeps turn k's prompt prefix equal to what the engine
actually cached for turns 1..k-1 (their prompts + generated tokens),
preserving intra-session reuse when the model's outputs differ from the
recorded trace.
"""

from __future__ import annotations

import random

from ..trace.schema import HASH_BLOCK_TOKENS, TraceRecord

VOCAB_SIZE = 151936  # Qwen3-Coder vocab
TOKEN_RANGE_START = 100
TOKEN_RANGE_END = VOCAB_SIZE - 100

_block_cache: dict[int, list[int]] = {}


def hash_id_to_token_ids(hash_id: int) -> list[int]:
    """Deterministically map a hash_id to HASH_BLOCK_TOKENS token IDs."""
    if hash_id in _block_cache:
        return _block_cache[hash_id]
    rng = random.Random(hash_id)
    ids = [rng.randint(TOKEN_RANGE_START, TOKEN_RANGE_END)
           for _ in range(HASH_BLOCK_TOKENS)]
    _block_cache[hash_id] = ids
    return ids


def build_prompt_token_ids(rec: TraceRecord) -> list[int]:
    """Expand hash_ids to token ids, pad/truncate to input_length."""
    ids: list[int] = []
    for hid in rec.hash_ids:
        ids.extend(hash_id_to_token_ids(hid))
    pad_rng = random.Random(rec.chat_id)
    while len(ids) < rec.input_length:
        ids.append(pad_rng.randint(TOKEN_RANGE_START, TOKEN_RANGE_END))
    return ids[:rec.input_length]


def apply_realized_prefix(
    prompt_token_ids: list[int],
    realized_context: list[int],
) -> list[int]:
    """Replace the reusable session prefix with engine-realized tokens.

    A shorter trace prompt may represent context compaction. In that case,
    retain the complete realized context instead of truncating it to the
    compacted trace length.

    Retaining it is a deliberate replay choice with a measured cost to
    trace fidelity.  In production a compaction is a shorter, mostly NEW
    prompt -- a cold prefill; the trace's hash_ids change -- while this
    branch re-sends the full pre-compaction context as a near-100%
    cache-hit continuation, and replay.py rolls the substitution into every
    later turn, so the inflation compounds within the session (worst landed
    case: 33.6k trace tokens replayed as 139k by turn 8).  Measured across
    the landed v4 cells (2026-08-25): about 2% of rows on the 30B traces
    and <= 0.1% of input tokens at 235B are inflated; excluding those rows
    changes no ladder ranking, moves no attainment by more than 0.4pp, and
    leaves the 235B worst-instance screen failures in place -- but on 30B-PO,
    where the headline credits delivered PROMPT tokens, inflated rows carry
    1.7-3.3% of good prompt ktok/s uniformly across arms.  Relative
    comparisons are unaffected; absolute PO throughput and any "the replay
    is the recorded workload" claim need this caveat.
    """
    if not realized_context:
        return prompt_token_ids
    if len(prompt_token_ids) < len(realized_context):
        return realized_context.copy()
    out = prompt_token_ids.copy()
    out[:len(realized_context)] = realized_context
    return out
