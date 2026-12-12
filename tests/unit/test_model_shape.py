"""The prefill constants must come from the model, not from 30B."""
import pytest

from ssched.scheduler import model_shape
from ssched.scheduler.app import (SchedulerConfig, _accepts_kwarg,
                                  _prefill_constants)
from ssched.scheduler.core import QWEN3_30B_L_EQ

QWEN3_30B = dict(
    hidden_size=2048, num_hidden_layers=48, num_attention_heads=32,
    num_key_value_heads=4, head_dim=128, intermediate_size=6144,
    moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8,
    decoder_sparse_step=1, mlp_only_layers=[])
QWEN3_235B = dict(
    hidden_size=4096, num_hidden_layers=94, num_attention_heads=64,
    num_key_value_heads=4, head_dim=128, intermediate_size=12288,
    moe_intermediate_size=1536, num_experts=128, num_experts_per_tok=8,
    decoder_sparse_step=1, mlp_only_layers=[])


def test_break_even_context_matches_the_hand_derivation():
    # The values the load model has been running on, from the shape alone.
    assert model_shape.from_hf_config(
        QWEN3_30B).shape_break_even_context == pytest.approx(6912.0)
    assert model_shape.from_hf_config(
        QWEN3_235B).shape_break_even_context == pytest.approx(13568.0)


def test_break_even_context_is_independent_of_depth():
    """L_EQ cancels layer count; only a shape change may move it."""
    deep = dict(QWEN3_235B, num_hidden_layers=2)
    assert (model_shape.from_hf_config(deep).shape_break_even_context
            == pytest.approx(
                model_shape.from_hf_config(
                    QWEN3_235B).shape_break_even_context))


def test_hf_config_reproduces_the_registry():
    for key, cfg in (("Qwen3-30B-A3B", QWEN3_30B),
                     ("Qwen3-235B-A22B", QWEN3_235B)):
        derived = model_shape.from_hf_config(cfg)
        known = model_shape.KNOWN_SHAPES[key]
        assert derived.active_params_per_layer == known.active_params_per_layer
        assert derived.flops_per_work_unit == known.flops_per_work_unit


def test_one_hardware_constant_predicts_both_measured_rates():
    """The point of the FLOP model: no per-model rate constant.

    Measured 23248 work/s for 30B on TP1 and 13100 for 235B on TP4.
    """
    got30 = model_shape.KNOWN_SHAPES["Qwen3-30B-A3B"].prefill_work_tps(1)
    got235 = model_shape.KNOWN_SHAPES["Qwen3-235B-A22B"].prefill_work_tps(4)
    assert got30 == pytest.approx(23248, rel=0.10)
    assert got235 == pytest.approx(13100, rel=0.10)


def test_dense_model_sizes_its_mlp():
    dense = dict(hidden_size=4096, num_hidden_layers=32,
                 num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                 intermediate_size=14336)
    shape = model_shape.from_hf_config(dense)
    assert shape.ffn_params_per_layer == 3 * 4096 * 14336
    assert shape.shape_break_even_context > 0


def test_resolve_matches_a_quantised_directory_name():
    got = model_shape.resolve("/models/Qwen/Qwen3-235B-A22B-FP8")
    assert got is not None and got.name == "Qwen3-235B-A22B"
    assert model_shape.resolve("/models/some-unknown-model") is None
    assert model_shape.resolve(None) is None


def test_resolve_prefers_the_config_on_disk(tmp_path):
    import json
    d = tmp_path / "Qwen3-235B-A22B"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(QWEN3_235B))
    got = model_shape.resolve(str(d))
    # Read, not matched by name: the on-disk config carries no override.
    assert got.attention_break_even_context == pytest.approx(13568.0)


class TestSchedulerWiring:
    def test_no_model_keeps_the_landed_constants(self):
        l_eq, tps = _prefill_constants(SchedulerConfig(), None)
        assert l_eq == QWEN3_30B_L_EQ
        assert tps is None, "must not inject a rate the arms never ran"

    def test_model_derives_both(self):
        cfg = SchedulerConfig(
            model="/models/Qwen3-235B-A22B-FP8", model_tp_size=4)
        l_eq, tps = _prefill_constants(cfg, model_shape.resolve(cfg.model))
        assert l_eq == pytest.approx(13568.0)
        assert tps == pytest.approx(13100, rel=0.10)

    def test_thirty_b_keeps_its_fitted_value(self):
        """6923 is a TTFT fit; the shape says 6912.  Cells ran 6923."""
        cfg = SchedulerConfig(model="/models/Qwen3-30B-A3B")
        l_eq, _ = _prefill_constants(cfg, model_shape.resolve(cfg.model))
        assert l_eq == QWEN3_30B_L_EQ

    def test_explicit_config_overrides_the_shape(self):
        cfg = SchedulerConfig(
            model="/models/Qwen3-235B-A22B", model_tp_size=4,
            attention_l_eq=999.0, prefill_work_tps=123.0)
        l_eq, tps = _prefill_constants(cfg, model_shape.resolve(cfg.model))
        assert (l_eq, tps) == (999.0, 123.0)

    def test_tensor_parallel_width_scales_the_rate(self):
        shape = model_shape.KNOWN_SHAPES["Qwen3-235B-A22B"]
        assert (shape.prefill_work_tps(4)
                == pytest.approx(4 * shape.prefill_work_tps(1)))

    def test_only_policies_that_ask_are_given_the_constants(self):
        assert _accepts_kwarg("smetric", "attention_l_eq")
        assert _accepts_kwarg("smetric", "drain_tps")
        # Baselines reject unknown kwargs, so they must never be offered.
        assert not _accepts_kwarg("lmetric", "attention_l_eq")
        assert not _accepts_kwarg("no-such-policy", "attention_l_eq")
