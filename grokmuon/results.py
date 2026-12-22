"""Load JSON run logs into pandas DataFrames."""

from __future__ import annotations

import glob
import json
import os

import pandas as pd

LABEL_ORDER = ["adamw", "power1", "power0.75", "power0.5", "power0.25", "power0", "ns5",
               "power-0.5", "power-1", "random", "reversed"]
PRETTY = {
    "adamw": "AdamW",
    "power1": r"$\alpha$=1 (norm. SGD-M)",
    "power0.75": r"$\alpha$=0.75",
    "power0.5": r"$\alpha$=0.5",
    "power0.25": r"$\alpha$=0.25",
    "power0": r"$\alpha$=0 (exact Muon)",
    "ns5": "Muon (NS-5)",
    "power-0.5": r"$\alpha$=-0.5",
    "power-1": r"$\alpha$=-1 (inverted)",
    "random": "random spectrum",
    "reversed": "reversed spectrum",
}


def label_of(cfg: dict) -> str:
    if cfg["opt"] == "adamw":
        return "adamw"
    if cfg["mode"] == "power":
        return f"power{cfg['alpha']:g}"
    if cfg["mode"] == "ns":
        return f"ns{cfg['ns_steps']}"
    return cfg["mode"]


def time_averaged(hist: dict, key: str, max_steps: int, start: int = 0) -> float:
    """Mean of ``hist[key]`` over steps [start, max_steps] (area under the curve / length).

    The value at each logged step is held until the next one; a run that stopped early
    (it had been above 99% validation accuracy for ``patience`` steps) is extended at its
    final value.  Averaged validation accuracy rewards grokking early *and* staying
    grokked, which is why it is the tuning criterion.
    """
    steps = list(hist["step"]) + [max_steps]
    vals = hist[key]
    total = 0.0
    for s0, s1, v in zip(steps[:-1], steps[1:], vals):
        lo, hi = max(s0, start), min(s1, max_steps)
        if hi > lo and v is not None:
            total += v * (hi - lo)
    return total / (max_steps - start)


def load_runs(pattern: str, with_history: bool = False) -> pd.DataFrame:
    """One row per run: config fields, summary metrics and (optionally) the history.

    Adds ``auc_val`` / ``auc_test`` (time-averaged accuracy over the whole budget) and
    ``late_test`` (time-averaged test accuracy over the last 20% of the budget).
    """
    rows = []
    for path in sorted(glob.glob(pattern)):
        if not path.endswith(".json"):
            continue
        with open(path) as f:
            r = json.load(f)
        if not isinstance(r, dict) or "config" not in r:  # e.g. best_lr.json
            continue
        row = {"name": r["name"], "path": os.path.normpath(path), "label": label_of(r["config"])}
        row |= {k: r["config"][k] for k in ("op", "train_frac", "seed", "lr", "wd", "opt", "mode", "alpha", "max_steps")}
        row |= r["summary"]
        T = r["config"]["max_steps"]
        row["auc_val"] = time_averaged(r["history"], "val_acc", T)
        row["auc_test"] = time_averaged(r["history"], "test_acc", T)
        row["late_test"] = time_averaged(r["history"], "test_acc", T, start=int(0.8 * T))
        if with_history:
            row["history"] = r["history"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["label"] = pd.Categorical(df["label"], [l for l in LABEL_ORDER if l in set(df["label"])], ordered=True)
    return df


def censored(df: pd.DataFrame, col: str = "t_grok_sustained") -> pd.Series:
    """Grokking time with runs that never grokked set to their step budget (censored)."""
    return df[col].astype(float).fillna(df["max_steps"].astype(float))
