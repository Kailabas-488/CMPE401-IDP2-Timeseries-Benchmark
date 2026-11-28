"""Jena Climate data pipeline for the LSTM forecasting example.

Two evaluation protocols are supported:

* ``"original"`` reproduces the official Keras example exactly: the first
  71.5 % of rows are used for training and the rest for validation. There is
  no test set, and the validation windows are built the same way as in the
  example, down to the array slicing.
* ``"holdout"`` splits the data chronologically into train/val/test, keeps
  every window's inputs *and* label inside its own split, and keeps the test
  set untouched until final reporting. Use this for the improvement study.

In both protocols, normalization statistics come from the training rows only.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

JENA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
CSV_NAME = "jena_climate_2009_2016.csv"
DATE_TIME_KEY = "Date Time"

TITLES = [
    "Pressure",
    "Temperature",
    "Temperature in Kelvin",
    "Temperature (dew point)",
    "Relative Humidity",
    "Saturation vapor pressure",
    "Vapor pressure",
    "Vapor pressure deficit",
    "Specific humidity",
    "Water vapor concentration",
    "Airtight",
    "Wind speed",
    "Maximum wind speed",
    "Wind direction in degrees",
]

FEATURE_KEYS = [
    "p (mbar)",
    "T (degC)",
    "Tpot (K)",
    "Tdew (degC)",
    "rh (%)",
    "VPmax (mbar)",
    "VPact (mbar)",
    "VPdef (mbar)",
    "sh (g/kg)",
    "H2OC (mmol/mol)",
    "rho (g/m**3)",
    "wv (m/s)",
    "max. wv (m/s)",
    "wd (deg)",
]

# Feature subset used by the official example (pressure, temperature, VPmax,
# VPdef, specific humidity, air density, wind speed).
EXAMPLE_FEATURE_INDICES = [0, 1, 5, 7, 8, 10, 11]
TARGET_KEY = "T (degC)"
WIND_KEYS = ["wv (m/s)", "max. wv (m/s)"]
ROWS_PER_DAY = 144  # one row every 10 minutes


def load_jena(cache_dir: str | None = None) -> pd.DataFrame:
    """Download (once, cached by Keras) and read the Jena Climate CSV."""
    import keras

    zip_path = keras.utils.get_file(
        origin=JENA_URL, fname="jena_climate_2009_2016.csv.zip", cache_dir=cache_dir
    )
    with zipfile.ZipFile(zip_path) as zf, zf.open(CSV_NAME) as f:
        return pd.read_csv(f)


def clean_wind(df: pd.DataFrame, sentinel: float = -9999.0) -> pd.DataFrame:
    """Replace the dataset's -9999 wind-speed sentinel values with 0.

    The original example does not do this. Run `data_quality_report` first to
    see whether it matters for your data.
    """
    out = df.copy()
    for key in WIND_KEYS:
        out.loc[out[key] == sentinel, key] = 0.0
    return out


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-feature min/max/mean/std plus a count of values <= -9000 (sentinels)."""
    stats = df[FEATURE_KEYS].agg(["min", "max", "mean", "std"]).T
    stats["n_sentinel"] = (df[FEATURE_KEYS] <= -9000).sum()
    return stats


@dataclass
class JenaData:
    train: object  # tf.data.Dataset
    val: object
    test: object | None
    protocol: str
    feature_names: list[str]
    target_col: int
    mean: np.ndarray
    std: np.ndarray
    split_rows: dict = field(default_factory=dict)
    sequence_length: int = 0
    step: int = 0
    offset: int = 0  # rows between window start and label (past + future)

    @property
    def target_std(self) -> float:
        """Std of the target in original units, used to convert errors to degC."""
        return float(self.std[self.target_col])

    @property
    def label_lead_rows(self) -> int:
        """Rows between the *last input observation* and the label."""
        return self.offset - (self.sequence_length - 1) * self.step


def make_jena_datasets(
    df: pd.DataFrame, data_cfg: dict, batch_size: int, seed: int | None = None
) -> JenaData:
    """Build tf.data pipelines from the raw dataframe.

    data_cfg keys: protocol, split_fraction, val_fraction (holdout only), step,
    past, future, feature_indices, clean_wind, shuffle_train.
    """
    import keras

    protocol = data_cfg.get("protocol", "original")
    step = int(data_cfg["step"])
    past = int(data_cfg["past"])
    future = int(data_cfg["future"])
    feature_idx = data_cfg.get("feature_indices", EXAMPLE_FEATURE_INDICES)
    shuffle_train = bool(data_cfg.get("shuffle_train", False))

    if data_cfg.get("clean_wind", False):
        df = clean_wind(df)

    names = [FEATURE_KEYS[i] for i in feature_idx]
    if TARGET_KEY not in names:
        raise ValueError("The target 'T (degC)' must be one of the selected features.")
    target_col = names.index(TARGET_KEY)

    values = df[names].values
    n = len(values)
    train_split = int(data_cfg["split_fraction"] * int(n))

    mean = values[:train_split].mean(axis=0)
    std = values[:train_split].std(axis=0)
    features = (values - mean) / std

    offset = past + future
    seq_len = int(past / step)

    def build(x, y, shuffle=False):
        return keras.utils.timeseries_dataset_from_array(
            x,
            y,
            sequence_length=seq_len,
            sampling_rate=step,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
        )

    tgt = features[:, [target_col]]

    if protocol == "original":
        # Identical slicing to the Keras example.
        x_train = features[:train_split]
        y_train = tgt[offset : offset + train_split]
        x_val = features[train_split : n - offset]
        y_val = tgt[train_split + offset :]
        train = build(x_train, y_train, shuffle=shuffle_train)
        val = build(x_val, y_val)
        test = None
        splits = {"train": [0, train_split], "val": [train_split, n]}
    elif protocol == "holdout":
        val_end = int((data_cfg["split_fraction"] + data_cfg["val_fraction"]) * n)
        if not train_split < val_end < n:
            raise ValueError("split_fraction + val_fraction must be < 1")

        def segment(s, e, shuffle=False):
            # Inputs come from rows [s, e). Targets are shorter than the
            # inputs, so Keras only creates windows whose label also lies in
            # [s, e). No window crosses a split boundary.
            return build(features[s:e], tgt[s + offset : e], shuffle=shuffle)

        train = segment(0, train_split, shuffle=shuffle_train)
        val = segment(train_split, val_end)
        test = segment(val_end, n)
        splits = {"train": [0, train_split], "val": [train_split, val_end], "test": [val_end, n]}
    else:
        raise ValueError(f"Unknown protocol '{protocol}'")

    return JenaData(
        train=train,
        val=val,
        test=test,
        protocol=protocol,
        feature_names=names,
        target_col=target_col,
        mean=mean,
        std=std,
        split_rows=splits,
        sequence_length=seq_len,
        step=step,
        offset=offset,
    )


def naive_baselines(dataset, data: JenaData) -> dict:
    """Errors of two no-learning forecasts, in normalized units and degC.

    * persistence: predict the last observed temperature in the window.
    * daily: predict the temperature observed 24 h before the label time
      (only if that row is one of the sampled input steps).

    A learned model is only useful if it beats these.
    """
    lag_idx = None
    back = data.offset - ROWS_PER_DAY
    if back >= 0 and back % data.step == 0 and back // data.step < data.sequence_length:
        lag_idx = back // data.step

    ys, persist, daily = [], [], []
    for x, y in dataset:
        x = x.numpy()
        ys.append(y.numpy()[:, 0])
        persist.append(x[:, -1, data.target_col])
        if lag_idx is not None:
            daily.append(x[:, lag_idx, data.target_col])
    y = np.concatenate(ys)
    out = {"persistence": _errors(y, np.concatenate(persist), data.target_std)}
    if lag_idx is not None:
        out["daily"] = _errors(y, np.concatenate(daily), data.target_std)
    return out


def _errors(y_true: np.ndarray, y_pred: np.ndarray, target_std: float) -> dict:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    return {
        "mse_norm": mse,
        "rmse_degC": float(np.sqrt(mse) * target_std),
        "mae_degC": float(np.mean(np.abs(err)) * target_std),
    }


def predict_with_targets(model, dataset) -> tuple[np.ndarray, np.ndarray]:
    ys, ps = [], []
    for x, y in dataset:
        ys.append(y.numpy()[:, 0])
        ps.append(np.asarray(model.predict_on_batch(x))[:, 0])  # compiled, so much faster than model(x)
    return np.concatenate(ys), np.concatenate(ps)


def forecast_errors(model, dataset, data: JenaData) -> dict:
    y, p = predict_with_targets(model, dataset)
    return _errors(y, p, data.target_std)
