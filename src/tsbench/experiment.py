"""Experiment runners. One call = one (config, seed) run, saved to its own folder.

Folder layout for each run:

    <output_root>/<task>/<experiment name>/seed<k>/
        config.json    fully resolved config (including the seed)
        env.json       library versions and GPU
        history.csv    per-epoch losses/metrics
        metrics.json   final numbers used in the README tables
        model.keras    the trained model that was evaluated

If `metrics.json` already exists, the run is skipped. A Colab session that
disconnects halfway through a sweep can simply rerun the sweep cell: finished
runs come back with the repository and are not trained again.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import jena as J
from .forda import load_forda
from .models import build_lstm_forecaster, build_mlp_classifier, build_transformer_classifier
from .utils import apply_overrides, environment_info, save_json, set_seed


def run_dir(output_root, task: str, name: str, seed: int) -> Path:
    return Path(output_root) / task / name / f"seed{seed}"


def _finish(out: Path, model, history, cfg: dict, metrics: dict, save_model: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history.history).rename_axis("epoch").to_csv(out / "history.csv")
    save_json(cfg, out / "config.json")
    save_json(environment_info(), out / "env.json")
    if save_model:
        model.save(out / "model.keras")
    save_json(metrics, out / "metrics.json")  # written last = run is complete
    return metrics


# --------------------------------------------------------------------------- LSTM


def run_lstm(config: dict, seed: int, output_root, df: pd.DataFrame | None = None,
             verbose: int = 1, save_model: bool = True, force: bool = False) -> dict:
    """Train and evaluate one LSTM forecasting run on Jena Climate."""
    import keras

    out = run_dir(output_root, "lstm", config["name"], seed)
    if (out / "metrics.json").exists() and not force:
        if verbose:
            print(f"[skip] {out} already has metrics.json")
        return pd.read_json(out / "metrics.json", typ="series").to_dict()

    cfg = {**config, "seed": seed}
    tr = cfg["train"]
    set_seed(seed, deterministic=tr.get("deterministic", False))

    if df is None:
        df = J.load_jena()
    data = J.make_jena_datasets(df, cfg["data"], batch_size=tr["batch_size"], seed=seed)

    x0, _ = next(iter(data.train))
    model = build_lstm_forecaster(x0.shape[1:], **cfg["model"])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=tr["learning_rate"]), loss="mse")

    out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=0,
            patience=tr["patience"],
            restore_best_weights=tr.get("restore_best_weights", False),
        ),
        # Same checkpoint as the example. The file is git-ignored; model.keras is the artifact.
        keras.callbacks.ModelCheckpoint(
            monitor="val_loss",
            filepath=str(out / "best.weights.h5"),
            verbose=0,
            save_weights_only=True,
            save_best_only=True,
        ),
    ]

    t0 = time.time()
    history = model.fit(data.train, epochs=tr["epochs"], validation_data=data.val,
                        callbacks=callbacks, verbose=verbose)
    train_time = time.time() - t0

    val_losses = history.history["val_loss"]
    metrics = {
        "task": "lstm_forecasting",
        "experiment": cfg["name"],
        "seed": seed,
        "protocol": data.protocol,
        "params": int(model.count_params()),
        "epochs_run": len(val_losses),
        "best_epoch": int(np.argmin(val_losses)) + 1,
        "train_time_s": round(train_time, 1),
        "sec_per_epoch": round(train_time / len(val_losses), 2),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(val_losses[-1]),
        "best_val_loss": float(np.min(val_losses)),
        "evaluated_weights": "best" if tr.get("restore_best_weights") else "final",
        "label_lead_hours": data.label_lead_rows / 6,
        "target_std_degC": data.target_std,
        "val": J.forecast_errors(model, data.val, data),
        "val_naive": J.naive_baselines(data.val, data),
    }
    if data.test is not None:
        metrics["test"] = J.forecast_errors(model, data.test, data)
        metrics["test_naive"] = J.naive_baselines(data.test, data)
    return _finish(out, model, history, cfg, metrics, save_model)


def run_lstm_sweep(base_config: dict, experiments: dict, seeds, output_root,
                   df: pd.DataFrame | None = None, verbose: int = 1,
                   on_run_done=None) -> list[dict]:
    """Run every experiment (name -> dotted-key overrides) for every seed.

    Change ONE thing per experiment relative to `base_config`, so that any
    difference in the results can be attributed to that change.

    on_run_done(name, seed) is called after each run that actually trained (not
    for runs that were skipped). The notebooks use it to push each finished run
    to GitHub straight away, so a lost connection costs one run at most.
    """
    if df is None:
        df = J.load_jena()
    results = []
    for name, overrides in experiments.items():
        cfg = apply_overrides(base_config, overrides)
        cfg["name"] = name
        cfg["overrides"] = overrides
        for seed in seeds:
            print(f"=== {name} | seed {seed} ===")
            fresh = not (run_dir(output_root, "lstm", name, seed) / "metrics.json").exists()
            results.append(run_lstm(cfg, seed, output_root, df=df, verbose=verbose))
            if fresh and on_run_done is not None:
                on_run_done(name, seed)
    return results


# ------------------------------------------------------- FordA classifiers (Transformer, MLP)


def run_transformer(config: dict, seed: int, output_root, verbose: int = 1,
                    save_model: bool = True, force: bool = False, data=None) -> dict:
    """Train and evaluate one Transformer classification run on FordA."""
    return _run_classifier("transformer", build_transformer_classifier, config, seed, output_root,
                           verbose, save_model, force, data)


def run_mlp(config: dict, seed: int, output_root, verbose: int = 1,
            save_model: bool = True, force: bool = False, data=None) -> dict:
    """Train and evaluate the attention-free MLP reference on FordA (same protocol)."""
    return _run_classifier("mlp", build_mlp_classifier, config, seed, output_root,
                           verbose, save_model, force, data)


def _run_classifier(task: str, build, config: dict, seed: int, output_root, verbose: int,
                    save_model: bool, force: bool, data) -> dict:
    import keras

    out = run_dir(output_root, task, config["name"], seed)
    if (out / "metrics.json").exists() and not force:
        if verbose:
            print(f"[skip] {out} already has metrics.json")
        return pd.read_json(out / "metrics.json", typ="series").to_dict()

    cfg = {**config, "seed": seed}
    tr = cfg["train"]
    set_seed(seed, deterministic=tr.get("deterministic", False))

    x_train, y_train, x_test, y_test = data if data is not None else load_forda(seed=seed)
    n_classes = len(np.unique(y_train))

    model = build(x_train.shape[1:], n_classes, **cfg["model"])
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=tr["learning_rate"]),
        metrics=["sparse_categorical_accuracy"],
    )
    callbacks = [keras.callbacks.EarlyStopping(patience=tr["patience"], restore_best_weights=True)]

    t0 = time.time()
    history = model.fit(x_train, y_train, validation_split=tr["validation_split"],
                        epochs=tr["epochs"], batch_size=tr["batch_size"],
                        callbacks=callbacks, verbose=verbose)
    train_time = time.time() - t0

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_test, y_pred):
        confusion[t, p] += 1

    val_losses = history.history["val_loss"]
    best = int(np.argmin(val_losses))
    metrics = {
        "task": f"{task}_classification",
        "experiment": cfg["name"],
        "seed": seed,
        "params": int(model.count_params()),
        "epochs_run": len(val_losses),
        "best_epoch": best + 1,
        "train_time_s": round(train_time, 1),
        "sec_per_epoch": round(train_time / len(val_losses), 2),
        "train_acc_at_best": float(history.history["sparse_categorical_accuracy"][best]),
        "val_acc_at_best": float(history.history["val_sparse_categorical_accuracy"][best]),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "confusion_matrix": confusion.tolist(),  # rows = true class, cols = predicted
    }
    return _finish(out, model, history, cfg, metrics, save_model)
