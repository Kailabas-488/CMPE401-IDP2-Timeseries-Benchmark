"""The data pipeline is where silent bugs hide, so it gets the most tests."""

import numpy as np
import pandas as pd
import keras

from tsbench import jena as J
from tsbench.utils import load_config

CFG = load_config("configs/lstm/baseline_original.json")


def keras_example_datasets(df):
    """Verbatim data code from the official example (only `keras.utils` path differs)."""
    split_fraction, step, past, future, batch_size = 0.715, 6, 720, 72, 256
    train_split = int(split_fraction * int(df.shape[0]))

    def normalize(data, train_split):
        data_mean = data[:train_split].mean(axis=0)
        data_std = data[:train_split].std(axis=0)
        return (data - data_mean) / data_std

    selected_features = [J.FEATURE_KEYS[i] for i in [0, 1, 5, 7, 8, 10, 11]]
    features = df[selected_features]
    features.index = df[J.DATE_TIME_KEY]
    features = normalize(features.values, train_split)
    features = pd.DataFrame(features)
    train_data = features.loc[0 : train_split - 1]
    val_data = features.loc[train_split:]
    start = past + future
    end = start + train_split
    x_train = train_data[[i for i in range(7)]].values
    y_train = features.iloc[start:end][[1]]
    sequence_length = int(past / step)
    dataset_train = keras.utils.timeseries_dataset_from_array(
        x_train, y_train, sequence_length=sequence_length, sampling_rate=step, batch_size=batch_size)
    x_end = len(val_data) - past - future
    label_start = train_split + past + future
    x_val = val_data.iloc[:x_end][[i for i in range(7)]].values
    y_val = features.iloc[label_start:][[1]]
    dataset_val = keras.utils.timeseries_dataset_from_array(
        x_val, y_val, sequence_length=sequence_length, sampling_rate=step, batch_size=batch_size)
    return dataset_train, dataset_val


def _as_arrays(ds):
    xs, ys = zip(*[(x.numpy(), y.numpy()) for x, y in ds])
    return np.concatenate(xs), np.concatenate(ys)


def test_original_protocol_matches_keras_example(jena_df):
    ref_train, ref_val = keras_example_datasets(jena_df)
    ours = J.make_jena_datasets(jena_df, CFG["data"], batch_size=256)
    for ref, mine in [(ref_train, ours.train), (ref_val, ours.val)]:
        rx, ry = _as_arrays(ref)
        mx, my = _as_arrays(mine)
        assert rx.shape == mx.shape and ry.shape == my.shape
        np.testing.assert_allclose(rx, mx)
        np.testing.assert_allclose(ry, my)
    assert ours.test is None


def test_label_is_13h_after_last_input(jena_df):
    # The example text says "12 hours", but the label comes 78 rows (13 h) after
    # the last input row, because the window's last row is at start + 714.
    data = J.make_jena_datasets(jena_df, CFG["data"], batch_size=256)
    assert data.sequence_length == 120
    assert data.label_lead_rows == 78


def _index_df(n):
    """Every feature column equals the row index, so each value tells us which row it came from."""
    df = pd.DataFrame({k: np.arange(n, dtype=float) for k in J.FEATURE_KEYS})
    df[J.DATE_TIME_KEY] = ""
    return df


def _rows(ds, data):
    x, y = _as_arrays(ds)
    to_row = lambda v: np.rint(v * data.std[data.target_col] + data.mean[data.target_col]).astype(int)
    return to_row(x[:, :, data.target_col]), to_row(y[:, 0])


def test_holdout_windows_never_cross_splits():
    n = 8000
    cfg = {**CFG["data"], "protocol": "holdout", "val_fraction": 0.1425}
    data = J.make_jena_datasets(_index_df(n), cfg, batch_size=512)
    for name, ds in [("train", data.train), ("val", data.val), ("test", data.test)]:
        s, e = data.split_rows[name]
        x_rows, y_rows = _rows(ds, data)
        assert x_rows.min() >= s and x_rows.max() < e, name
        assert y_rows.min() >= s and y_rows.max() < e, name
        np.testing.assert_array_equal(y_rows, x_rows[:, 0] + data.offset)
        np.testing.assert_array_equal(y_rows, x_rows[:, -1] + data.label_lead_rows)


def test_original_protocol_train_labels_spill_into_val():
    # Documents a quirk of the example: the last training labels come from
    # rows after train_split (i.e. from the validation period).
    n = 8000
    data = J.make_jena_datasets(_index_df(n), CFG["data"], batch_size=512)
    _, y_rows = _rows(data.train, data)
    assert y_rows.max() >= data.split_rows["train"][1]


def test_normalization_uses_training_rows_only():
    n = 8000
    data = J.make_jena_datasets(_index_df(n), CFG["data"], batch_size=512)
    train_split = data.split_rows["train"][1]
    np.testing.assert_allclose(data.mean[0], (train_split - 1) / 2)


def test_clean_wind_and_quality_report(jena_df):
    df = jena_df.copy()
    df.loc[[5, 50], "wv (m/s)"] = -9999.0
    report = J.data_quality_report(df)
    assert report.loc["wv (m/s)", "n_sentinel"] == 2
    assert (J.clean_wind(df)["wv (m/s)"] > -9000).all()


def test_naive_baselines_perfect_on_constant_series():
    n = 6000
    df = pd.DataFrame({k: np.random.default_rng(0).normal(size=n) for k in J.FEATURE_KEYS})
    df["T (degC)"] = 5.0 + 1e-9 * np.arange(n)  # (almost) constant target
    data = J.make_jena_datasets(df, CFG["data"], batch_size=256)
    base = J.naive_baselines(data.val, data)
    assert base["persistence"]["mae_degC"] < 1e-6
    assert "daily" in base  # 792 - 144 = 648 = 108 * 6, so the 24 h lag is a sampled input step


def test_shuffled_training_windows_keep_their_labels():
    # shuffle_train changes the ORDER of the training windows, never which label belongs to which window
    n = 8000
    cfg = {**CFG["data"], "protocol": "holdout", "val_fraction": 0.1425, "shuffle_train": True}
    data = J.make_jena_datasets(_index_df(n), cfg, batch_size=512, seed=0)
    x_rows, y_rows = _rows(data.train, data)
    np.testing.assert_array_equal(y_rows, x_rows[:, 0] + data.offset)
    assert not np.all(np.diff(x_rows[:, 0]) > 0)                 # really shuffled
    s, e = data.split_rows["train"]
    assert x_rows.min() >= s and y_rows.max() < e
    plain = J.make_jena_datasets(_index_df(n), {**cfg, "shuffle_train": False}, batch_size=512)
    assert sorted(x_rows[:, 0]) == sorted(_rows(plain.train, plain)[0][:, 0])   # same set of windows
    vx, _ = _rows(data.val, data)
    assert np.all(np.diff(vx[:, 0]) > 0)                          # validation stays in time order


def test_shorter_history_keeps_the_same_forecast_horizon():
    # past = 288 rows (2 days) instead of 720 (5 days): fewer input steps, same 13 h lead
    n = 8000
    cfg = {**CFG["data"], "protocol": "holdout", "val_fraction": 0.1425, "past": 288}
    data = J.make_jena_datasets(_index_df(n), cfg, batch_size=512)
    assert data.sequence_length == 48 and data.label_lead_rows == 78
    x_rows, y_rows = _rows(data.test, data)
    np.testing.assert_array_equal(y_rows, x_rows[:, -1] + 78)
    s, e = data.split_rows["test"]
    assert x_rows.min() >= s and y_rows.max() < e
