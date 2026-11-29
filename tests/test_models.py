import numpy as np
import pytest

from tsbench.models import (
    build_lstm_forecaster,
    build_mlp_classifier,
    build_transformer_classifier,
    encoder_offset,
)
from tsbench.utils import apply_overrides, load_config


def test_lstm_default_is_the_keras_example():
    m = build_lstm_forecaster((120, 7), units=[32])
    # LSTM: 4 * (32 * (7 + 32) + 32) = 5120, Dense: 33
    assert m.count_params() == 5153
    assert m.output_shape == (None, 1)


def test_lstm_stacked_and_dropout():
    m = build_lstm_forecaster((120, 7), units=[64, 32], dropout=0.2)
    kinds = [type(l).__name__ for l in m.layers]
    assert kinds.count("LSTM") == 2 and kinds.count("Dropout") == 2
    assert m.output_shape == (None, 1)


def test_transformer_example_config_builds():
    cfg = load_config("configs/transformer/baseline.json")
    m = build_transformer_classifier((500, 1), 2, **cfg["model"])
    assert m.output_shape == (None, 2)
    assert m.count_params() == 29_258  # what the example's current code builds


def test_channels_first_matches_the_published_model_summary():
    """The output on the Keras page shows 93,130 parameters: channels_first, not channels_last."""
    base = load_config("configs/transformer/baseline.json")
    cfg = load_config("configs/transformer/channels_first.json")
    m = build_transformer_classifier((500, 1), 2, **cfg["model"])
    assert m.count_params() == 93_130
    # pooling is the only difference from the baseline config
    assert cfg["train"] == base["train"]
    assert {k: v for k, v in cfg["model"].items() if k != "pooling_data_format"} == base["model"]


def test_mlp_is_the_transformer_head_without_the_encoder():
    cfg = load_config("configs/mlp/baseline.json")
    ref = load_config("configs/transformer/channels_first.json")
    m = build_mlp_classifier((500, 1), 2, **cfg["model"])
    assert m.count_params() == 500 * 128 + 128 + 128 * 2 + 2  # 64,386
    assert cfg["train"] == ref["train"]
    assert all(ref["model"][k] == v for k, v in cfg["model"].items())


@pytest.mark.parametrize("pooling", ["channels_last", "channels_first"])
def test_encoder_blocks_cannot_use_attention_on_univariate_input(pooling):
    """LayerNorm over one channel maps every value to a constant, so attention has no effect."""
    import keras
    import tensorflow as tf

    x = np.random.default_rng(0).normal(size=(8, 50, 1)).astype("float32")
    m = build_transformer_classifier((50, 1), 2, head_size=8, num_heads=2, ff_dim=4, num_transformer_blocks=2,
                                     mlp_units=[8], pooling_data_format=pooling)
    norms = [l.output for l in m.layers if isinstance(l, keras.layers.LayerNormalization)]
    assert all(np.abs(o).max() < 1e-3 for o in keras.Model(m.input, norms).predict(x, verbose=0))
    off = encoder_offset(m, x)
    assert abs(off["mean"]) < 1e-3 and off["std"] < 1e-3

    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(np.arange(8) % 2, m(x)))
    grads = tape.gradient(loss, m.trainable_weights)
    attention = [g for g, w in zip(grads, m.trainable_weights) if "multi_head" in w.path]
    assert attention and all(g is None or float(tf.reduce_max(tf.abs(g))) < 1e-3 for g in attention)


def test_channels_last_pooling_leaves_only_the_mean_of_a_series():
    """FordA series have mean 0, so this single value carries no class information."""
    import keras

    x = np.random.default_rng(1).normal(size=(8, 50, 1)).astype("float32")
    m = build_transformer_classifier((50, 1), 2, head_size=8, num_heads=2, ff_dim=4, num_transformer_blocks=1,
                                     mlp_units=[8])
    pool = next(l for l in m.layers if isinstance(l, keras.layers.GlobalAveragePooling1D))
    pooled = keras.Model(m.input, pool.output).predict(x, verbose=0)
    assert pooled.shape == (8, 1)
    np.testing.assert_allclose(pooled[:, 0], x.mean(axis=(1, 2)), atol=1e-3)


def test_overrides():
    cfg = {"model": {"units": [32], "dropout": 0.0}}
    assert apply_overrides(cfg, {"model.units": [64]})["model"]["units"] == [64]
    assert cfg["model"]["units"] == [32]  # original untouched
    with pytest.raises(KeyError):
        apply_overrides(cfg, {"model.unit": [64]})  # typo is caught, not silently added
