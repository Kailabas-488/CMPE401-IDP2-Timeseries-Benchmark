"""End-to-end runs on tiny synthetic data: checks the plumbing, not the accuracy."""

import json

import numpy as np

from tsbench import results
from tsbench.experiment import run_lstm, run_lstm_sweep, run_mlp, run_transformer
from tsbench.utils import load_config


def test_lstm_run_and_resume(jena_df, tmp_path):
    cfg = load_config("configs/lstm/baseline_holdout.json")
    cfg["train"]["epochs"] = 1
    m = run_lstm(cfg, seed=0, output_root=tmp_path, df=jena_df, verbose=0)
    out = tmp_path / "lstm" / "baseline" / "seed0"
    for f in ["config.json", "env.json", "history.csv", "metrics.json", "model.keras"]:
        assert (out / f).exists(), f
    assert m["test"]["rmse_degC"] > 0 and "persistence" in m["test_naive"]
    assert json.loads((out / "config.json").read_text())["seed"] == 0
    assert "code_commit" in json.loads((out / "env.json").read_text())
    # second call is skipped and returns the saved metrics
    assert run_lstm(cfg, seed=0, output_root=tmp_path, df=jena_df, verbose=0)["params"] == m["params"]


def test_sweep_and_summary(jena_df, tmp_path):
    cfg = load_config("configs/lstm/baseline_holdout.json")
    cfg["train"]["epochs"] = 1
    exps = {"baseline": {}, "units_16": {"model.units": [16]}}
    done = []
    run_lstm_sweep(cfg, exps, seeds=[0, 1], output_root=tmp_path, df=jena_df, verbose=0,
                   on_run_done=lambda name, seed: done.append((name, seed)))
    assert done == [("baseline", 0), ("baseline", 1), ("units_16", 0), ("units_16", 1)]
    run_lstm_sweep(cfg, exps, seeds=[0, 1], output_root=tmp_path, df=jena_df, verbose=0,
                   on_run_done=lambda name, seed: done.append((name, seed)))
    assert len(done) == 4                      # finished runs are skipped and not reported again
    runs = results.collect(tmp_path / "lstm")
    assert len(runs) == 4
    table = results.summarize(runs, ["val.rmse_degC", "test.rmse_degC"], order=list(exps))
    assert list(table.index) == ["baseline", "units_16"]
    md = results.to_markdown(table)
    assert "±" in md and md.count("\n") == 3


def test_original_protocol_run(jena_df, tmp_path):
    cfg = load_config("configs/lstm/baseline_original.json")
    cfg["train"]["epochs"] = 1
    m = run_lstm(cfg, seed=0, output_root=tmp_path, df=jena_df, verbose=0)
    assert "test" not in m and m["evaluated_weights"] == "final"
    assert m["label_lead_hours"] == 13.0


def test_transformer_run(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 50, 1)).astype("float32")
    y = (x.mean(axis=(1, 2)) > 0).astype(int)
    cfg = load_config("configs/transformer/baseline.json")
    cfg["model"].update(head_size=8, num_transformer_blocks=1, mlp_units=[8])
    cfg["train"]["epochs"] = 2
    m = run_transformer(cfg, 0, tmp_path, verbose=0, data=(x, y, x[:16], y[:16]))
    assert 0 <= m["test_acc"] <= 1
    assert np.array(m["confusion_matrix"]).sum() == 16
    assert m["task"] == "transformer_classification"


def test_mlp_run(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 50, 1)).astype("float32")
    y = (x[:, 0, 0] > 0).astype(int)
    cfg = load_config("configs/mlp/baseline.json")
    cfg["train"]["epochs"] = 2
    m = run_mlp(cfg, 0, tmp_path, verbose=0, data=(x, y, x[:16], y[:16]))
    assert m["task"] == "mlp_classification" and 0 <= m["test_acc"] <= 1
    assert (tmp_path / "mlp" / "mlp_baseline" / "seed0" / "model.keras").exists()
