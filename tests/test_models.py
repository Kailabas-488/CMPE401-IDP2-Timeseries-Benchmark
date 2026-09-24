from tsbench.models import build_lstm_forecaster, build_transformer_classifier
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
    assert m.count_params() < 100_000  # the example states "< 100k parameters"


def test_overrides():
    cfg = {"model": {"units": [32], "dropout": 0.0}}
    assert apply_overrides(cfg, {"model.units": [64]})["model"]["units"] == [64]
    assert cfg["model"]["units"] == [32]  # original untouched
    import pytest
    with pytest.raises(KeyError):
        apply_overrides(cfg, {"model.unit": [64]})  # typo is caught, not silently added
