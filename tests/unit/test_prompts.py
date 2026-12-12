from ssched.replayer.prompts import apply_realized_prefix


def test_apply_realized_prefix_preserves_longer_trace_suffix():
    prompt = [1, 2, 3, 4, 5]
    realized = [10, 11, 12]

    assert apply_realized_prefix(prompt, realized) == [10, 11, 12, 4, 5]


def test_apply_realized_prefix_keeps_full_realized_context_after_compaction():
    prompt = [1, 2]
    realized = [10, 11, 12]

    result = apply_realized_prefix(prompt, realized)

    assert result == realized
    assert result is not realized


def test_apply_realized_prefix_without_realized_context_is_unchanged():
    prompt = [1, 2, 3]

    assert apply_realized_prefix(prompt, []) == prompt
