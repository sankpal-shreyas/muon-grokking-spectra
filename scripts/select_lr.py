"""Pick the learning rate and weight decay of every optimizer from the 'tune' sweep.

Criterion: the highest median (over the two tuning seeds) *time-averaged validation
accuracy* over the 10k-step budget, i.e. the area under the validation-accuracy curve.
It rewards grokking early and staying grokked.  The alternatives are both brittle:
first-crossing ignores whether the solution survives, and the sustained-grokking step
is set by the last random dip below 95% when a run hovers near the threshold.  Ties are
broken by the earlier median first-crossing step.  Runs of the "edge" sweep (lr = 0.3 for
optimizers whose best lr was the largest in the grid) are included when present.  Writes results/tune/best_lr.json and
prints the full table.

    python scripts/select_lr.py
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from grokmuon.results import censored, load_runs  # noqa: E402
from grokmuon.sweeps import BEST_LR_PATH  # noqa: E402


def main() -> None:
    # the grid-edge runs (lr one step beyond the grid, for optimizers whose best lr was at the
    # edge; sweep "edge") are part of the tuning pool when they exist
    df = pd.concat([load_runs(os.path.join(ROOT, "results", d, "*.json")) for d in ("tune", "edge")
                    if os.path.isdir(os.path.join(ROOT, "results", d))], ignore_index=True)
    df["t_first"] = censored(df, "t_grok")
    df["t_sust"] = censored(df, "t_grok_sustained")
    table = (
        df.groupby(["label", "wd", "lr"], observed=True)
        .agg(auc_val=("auc_val", "median"), t_first=("t_first", "median"), t_sust=("t_sust", "median"),
             final_val=("final_val_acc", "median"), grokked=("grokked", "sum"), n=("auc_val", "size"))
        .reset_index()
    )
    with pd.option_context("display.width", 200):
        print(table.round(3).to_string(index=False))
    best = {}
    for label, g in table.groupby("label", observed=True):
        g = g.sort_values(["auc_val", "t_first"], ascending=[False, True])
        best[str(label)] = {"lr": float(g.iloc[0]["lr"]), "wd": float(g.iloc[0]["wd"]),
                            "auc_val": float(g.iloc[0]["auc_val"])}
    print("\nbest:", json.dumps(best, indent=1))
    with open(os.path.join(ROOT, BEST_LR_PATH), "w") as f:
        json.dump(best, f, indent=1)


if __name__ == "__main__":
    main()
