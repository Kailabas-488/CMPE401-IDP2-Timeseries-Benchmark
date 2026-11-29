#!/usr/bin/env python3
"""Command-line runner (for when you are not in a notebook).

Examples
--------
# Exact reproduction of the Keras LSTM example, one seed
python scripts/run.py lstm configs/lstm/baseline_original.json --seeds 0

# One controlled change over three seeds
python scripts/run.py lstm configs/lstm/baseline_holdout.json --seeds 0 1 2 \
    --name units_64 --set model.units=[64]

# Transformer baseline (the example's current code), and the pooling the published output used
python scripts/run.py transformer configs/transformer/baseline.json --seeds 0
python scripts/run.py transformer configs/transformer/channels_first.json --seeds 0

# MLP reference on FordA (no attention; runs on a CPU)
python scripts/run.py mlp configs/mlp/baseline.json --seeds 0 1 2
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsbench.experiment import run_lstm, run_mlp, run_transformer  # noqa: E402
from tsbench.utils import apply_overrides, load_config  # noqa: E402


def parse_set(items):
    overrides = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        try:
            overrides[key] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key] = raw
    return overrides


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["lstm", "transformer", "mlp"])
    p.add_argument("config")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--output", default=str(ROOT / "results"))
    p.add_argument("--name", help="experiment name (defaults to the config's name)")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="dotted-key overrides, values parsed as JSON")
    p.add_argument("--force", action="store_true", help="rerun even if metrics.json exists")
    args = p.parse_args()

    overrides = parse_set(args.set)
    cfg = apply_overrides(load_config(args.config), overrides)
    if args.name:
        cfg["name"] = args.name
    if overrides:
        cfg["overrides"] = overrides

    runner = {"lstm": run_lstm, "transformer": run_transformer, "mlp": run_mlp}[args.task]
    for seed in args.seeds:
        m = runner(cfg, seed, args.output, force=args.force)
        print(json.dumps({k: m[k] for k in m if not isinstance(m[k], (dict, list))}, indent=2))


if __name__ == "__main__":
    main()
