"""Named experiment grids used in the report.

Each sweep is a list of *jobs*; a job is a dict of :class:`grokmuon.train.Config`
overrides and trains one ensemble (seeds x lrs x wds) in one process.

Protocol
--------
1. ``tune``     learning-rate x weight-decay grid on tuning seeds {0, 1}.  The best
                (lr, wd) per optimizer is chosen on the validation split (median
                sustained grokking step) and written to ``results/tune/best_lr.json``
                by ``scripts/select_lr.py``.
2. ``main``     every optimizer at its tuned (lr, wd) on fresh seeds 10-14 (study 1).
3. ``wd_frac``  weight decay x training fraction (study 2).
4. ``tasks``    other modular operations (generalisation of the finding).
5. ``long``     long runs without early stopping, for post-grokking stability.
6. ``edge``     lr = 0.3 for optimizers whose tuned lr is the edge of the grid (robustness).

Reported numbers always come from fresh seeds and the held-out test split.
"""

from __future__ import annotations

import json
import os

# label -> Config overrides selecting the hidden-matrix update rule
OPTIMIZERS: dict[str, dict] = {
    "adamw": {"opt": "adamw"},
    "ns5": {"opt": "spectral", "mode": "ns", "ns_steps": 5},
    "power0": {"opt": "spectral", "mode": "power", "alpha": 0.0},
    "power0.25": {"opt": "spectral", "mode": "power", "alpha": 0.25},
    "power0.5": {"opt": "spectral", "mode": "power", "alpha": 0.5},
    "power0.75": {"opt": "spectral", "mode": "power", "alpha": 0.75},
    "power1": {"opt": "spectral", "mode": "power", "alpha": 1.0},
    "power-0.5": {"opt": "spectral", "mode": "power", "alpha": -0.5},
    "power-1": {"opt": "spectral", "mode": "power", "alpha": -1.0},
    "random": {"opt": "spectral", "mode": "random"},
    "reversed": {"opt": "spectral", "mode": "reversed"},
}

TUNE_SEEDS = [0, 1]
EVAL_SEEDS = [10, 11, 12, 13, 14]
LR_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
WD_GRID = [1.0, 0.1]
# The wd = 1 grid was first run without lr = 0.1 (added when several optimizers chose
# the edge of the grid), so it is split into two jobs; the members are the same.
TUNE_JOBS = [(1.0, LR_GRID[:4]), (1.0, LR_GRID[4:]), (0.1, LR_GRID)]
BEST_LR_PATH = os.path.join("results", "tune", "best_lr.json")


def best_lrs() -> dict[str, dict]:
    """label -> {"lr": ..., "wd": ...} selected by scripts/select_lr.py."""
    if not os.path.exists(BEST_LR_PATH):
        raise FileNotFoundError(f"{BEST_LR_PATH} missing: run the 'tune' sweep and scripts/select_lr.py first")
    with open(BEST_LR_PATH) as f:
        return json.load(f)


def _job(label: str, **overrides) -> dict:
    return OPTIMIZERS[label] | overrides


def sweep(name: str) -> list[dict]:
    if name == "tune":
        return [
            _job(o, op="add", train_frac=0.4, seeds=TUNE_SEEDS, lrs=lrs, wds=[wd], max_steps=10000,
                 out_dir="results/tune")
            for wd, lrs in TUNE_JOBS
            for o in OPTIMIZERS
        ]
    if name == "main":
        lr = best_lrs()
        return [
            _job(o, op="add", train_frac=0.4, seeds=EVAL_SEEDS, lrs=[lr[o]["lr"]], wds=[lr[o]["wd"]], max_steps=10000,
                 save_model=True, out_dir="results/main")
            for o in OPTIMIZERS
        ]
    if name == "wd_frac":
        lr = best_lrs()
        return [
            _job(o, op="add", train_frac=f, seeds=EVAL_SEEDS[:3], lrs=[lr[o]["lr"]], wds=[0.0, 0.1, 1.0],
                 max_steps=15000, out_dir="results/wd_frac")
            for f in (0.3, 0.5)
            for o in ("adamw", "ns5", "power0", "power0.5", "power1", "random")
        ]
    if name == "tasks":
        lr = best_lrs()
        return [
            _job(o, op=op, train_frac=0.4, seeds=EVAL_SEEDS[:3], lrs=[lr[o]["lr"]], wds=[lr[o]["wd"]], max_steps=10000,
                 out_dir="results/tasks")
            for op in ("sub", "mul", "div")
            for o in ("adamw", "ns5", "power0", "power0.5", "power1", "random")
        ]
    if name == "long":
        lr = best_lrs()
        return [
            _job(o, op="add", train_frac=0.4, seeds=EVAL_SEEDS[:3], lrs=sorted({lr[o]["lr"], 3 * lr[o]["lr"]}), wds=[lr[o]["wd"]],
                 max_steps=30000, patience=0, out_dir="results/long")
            for o in ("adamw", "ns5", "power0", "random")
        ]
    if name == "edge":
        # robustness check: optimizers whose tuned lr is the largest in the grid, one step beyond it
        lr = best_lrs()
        return [
            _job(o, op="add", train_frac=0.4, seeds=TUNE_SEEDS, lrs=[0.3], wds=[lr[o]["wd"]], max_steps=10000,
                 out_dir="results/edge")
            for o in OPTIMIZERS if lr[o]["lr"] == max(LR_GRID)
        ]
    raise KeyError(f"unknown sweep {name!r}")


SWEEPS = ("tune", "main", "wd_frac", "tasks", "long", "edge")
