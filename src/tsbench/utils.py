"""Small helpers: seeding, config handling, environment capture, JSON I/O."""

from __future__ import annotations

import copy
import json
import os
import platform
import time
from pathlib import Path
from typing import Any


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and the Keras backend.

    `deterministic=True` also turns on TensorFlow op determinism. That makes
    GPU runs repeatable but noticeably slower, so it is off by default; we
    handle run-to-run noise by repeating each experiment over several seeds.
    """
    import keras

    keras.utils.set_random_seed(seed)
    if deterministic:
        import tensorflow as tf

        tf.config.experimental.enable_op_determinism()


def load_config(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return json.load(f)


def apply_overrides(config: dict, overrides: dict | None) -> dict:
    """Return a copy of `config` with dotted-key overrides applied.

    >>> apply_overrides({"model": {"units": [32]}}, {"model.units": [64]})
    {'model': {'units': [64]}}
    """
    cfg = copy.deepcopy(config)
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for key in parents:
            if key not in node:
                raise KeyError(f"Unknown config section '{key}' in override '{dotted}'")
            node = node[key]
        if leaf not in node:
            raise KeyError(f"Unknown config key '{leaf}' in override '{dotted}'")
        node[leaf] = value
    return cfg


def environment_info() -> dict:
    """Versions and hardware, saved next to every run for reproducibility."""
    import keras
    import numpy as np
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    gpu_name = None
    if gpus:
        try:
            gpu_name = tf.config.experimental.get_device_details(gpus[0]).get("device_name")
        except Exception:  # pragma: no cover - depends on driver
            gpu_name = gpus[0].name
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "gpu": gpu_name,
        "on_colab": "COLAB_RELEASE_TAG" in os.environ,
        "code_commit": _code_commit(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _code_commit() -> str | None:
    """Git hash of the code that produced a run (None outside a git checkout)."""
    try:
        from .session import code_commit

        return code_commit(Path(__file__).resolve().parents[2])
    except Exception:
        return None


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def _to_builtin(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serializable: {type(o)}")
