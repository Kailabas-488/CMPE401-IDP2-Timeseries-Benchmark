"""FordA data loading for the Transformer classification example.

FordA (UCR archive): 500-step readings from an automotive engine sensor.
The label says whether the engine has a certain fault (1) or not (-1, mapped
to 0). The official split has 3601 training series and 1320 test series.
"""

from __future__ import annotations

import numpy as np

ROOT_URL = "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/"


def readucr(path: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, delimiter="\t")
    y = data[:, 0]
    x = data[:, 1:]
    return x, y.astype(int)


def load_forda(cache_dir: str | None = None, seed: int | None = None):
    """Return (x_train, y_train, x_test, y_test), prepared as in the example.

    One change from the example: the files are cached with
    `keras.utils.get_file` instead of being streamed from the URL on every run.
    The training set is shuffled with a seeded RNG (the example used an
    unseeded `np.random.permutation`).
    """
    import keras

    paths = {
        split: keras.utils.get_file(
            fname=f"FordA_{split}.tsv", origin=ROOT_URL + f"FordA_{split}.tsv", cache_dir=cache_dir
        )
        for split in ("TRAIN", "TEST")
    }
    x_train, y_train = readucr(paths["TRAIN"])
    x_test, y_test = readucr(paths["TEST"])

    # (samples, timesteps) -> (samples, timesteps, 1 feature)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x_train))
    x_train, y_train = x_train[idx], y_train[idx]

    y_train[y_train == -1] = 0
    y_test[y_test == -1] = 0
    return x_train, y_train, x_test, y_test
