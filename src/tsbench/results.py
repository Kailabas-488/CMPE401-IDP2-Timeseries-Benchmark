"""Collect per-run metrics.json files into tables for the README."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif not isinstance(v, list):
            out[key] = v
    return out


def collect(task_dir) -> pd.DataFrame:
    """One row per completed run under <output_root>/<task>/."""
    rows = []
    for path in sorted(Path(task_dir).glob("*/seed*/metrics.json")):
        with open(path) as f:
            rows.append(_flatten(json.load(f)))
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame, columns: list[str], order: list[str] | None = None) -> pd.DataFrame:
    """Mean and std over seeds for each experiment, plus the number of seeds."""
    g = runs.groupby("experiment")[columns]
    table = g.mean().add_suffix(" (mean)").join(g.std(ddof=1).add_suffix(" (std)"))
    table.insert(0, "n_seeds", runs.groupby("experiment").size())
    table = table[["n_seeds"] + [c for col in columns for c in (f"{col} (mean)", f"{col} (std)")]]
    if order:
        table = table.reindex([o for o in order if o in table.index])
    return table


def to_markdown(table: pd.DataFrame, digits: int = 4) -> str:
    """Markdown table that shows each metric as mean ± std. Paste it into the README."""
    metrics = [c[: -len(" (mean)")] for c in table.columns if c.endswith(" (mean)")]
    header = ["experiment", "seeds"] + metrics
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, row in table.iterrows():
        cells = [str(name), str(int(row["n_seeds"]))]
        for m in metrics:
            mean, std = row[f"{m} (mean)"], row[f"{m} (std)"]
            if float(mean).is_integer() and (pd.isna(std) or std == 0):
                cells.append(f"{int(mean):,}")          # counts such as params, epochs
            else:
                cells.append(f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
