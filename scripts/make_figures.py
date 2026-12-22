"""Make every figure and table in the report from the JSON logs in results/.

    python scripts/make_figures.py            # -> figures/*.png, results/summary/*.{csv,md,json}

Each figure is produced only if the sweep it needs has been run.

Statistics: runs with the same seed share their initialisation and data split under
every optimizer, so optimizer comparisons are *paired*.  The tables report the geometric-mean
speed-up over AdamW (ratio of grokking steps) with a 95% t-interval on the paired log
ratio, and a paired t-test on log steps.  Runs that never grokked are censored at the
step budget (which can only understate their grokking time).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from grokmuon import plots  # noqa: E402
from grokmuon.results import PRETTY, censored, load_runs  # noqa: E402

FIG = os.path.join(ROOT, "figures")
SUM = os.path.join(ROOT, "results", "summary")
CURVE_LABELS = ["adamw", "power1", "power0.5", "power0", "ns5", "random"]


def R(*parts):
    return os.path.join(ROOT, "results", *parts)


def exists(sweep: str) -> bool:
    d = R(sweep)
    return os.path.isdir(d) and any(f.endswith(".json") for f in os.listdir(d))


def value_at(hist: dict, key: str, step) -> float | None:
    """Diagnostic `key` at the diagnostic step closest to `step`."""
    if step is None or pd.isna(step) or key not in hist:  # pandas stores a missing step as NaN
        return None
    ds = np.asarray(hist["diag_step"])
    i = int(np.argmin(np.abs(ds - step)))
    return hist[key][i]


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _paired(d: pd.Series) -> tuple[float, float, float, float]:
    """Mean of paired differences, 95% t-interval and two-sided p-value (H0: mean 0)."""
    d = d.dropna()
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float(d.mean()), float("nan"), float("nan"), float("nan")
    se = d.std(ddof=1) / np.sqrt(len(d))
    tcrit = stats.t.ppf(0.975, len(d) - 1)
    p = stats.ttest_1samp(d, 0.0).pvalue
    return float(d.mean()), float(d.mean() - tcrit * se), float(d.mean() + tcrit * se), float(p)


def paired_vs_baseline(df: pd.DataFrame, base: str = "adamw") -> pd.DataFrame:
    """Per optimizer: summary metrics and paired comparisons with the baseline.

    * ``d_auc``: paired difference in time-averaged test accuracy (optimizer - AdamW).
    * ``speedup_first``: geometric-mean ratio AdamW / optimizer of the first step at 95%
      test accuracy (censored at the budget); > 1 means the optimizer is faster.
    """
    df = df.assign(t_first=censored(df, "t_grok_test"), t_sust=censored(df, "t_grok_sustained"))
    auc = df.pivot_table(index="seed", columns="label", values="auc_test", observed=True)
    tf = df.pivot_table(index="seed", columns="label", values="t_first", observed=True)
    rows = []
    for lab in auc.columns:
        g = df[df["label"] == lab]
        row = {
            "optimizer": str(lab), "lr": float(g["lr"].iloc[0]), "wd": float(g["wd"].iloc[0]), "n": len(g),
            "grokked": int(g["grokked"].sum()),
            "auc_test": g["auc_test"].mean(), "auc_test_sd": g["auc_test"].std(),
            "late_test": g["late_test"].mean(), "late_test_sd": g["late_test"].std(),
            "t_first": g["t_first"].mean(), "t_first_sd": g["t_first"].std(),
            "t_sust": g["t_sust"].mean(), "t_sust_sd": g["t_sust"].std(),
            "final_test_acc": g["final_test_acc"].mean(),
            "max_drop": g["max_drop_after_grok"].mean(), "collapses": g["n_collapses"].mean(),
        }
        if base in auc.columns and lab != base:
            m, lo, hi, p = _paired(auc[lab] - auc[base])
            row |= {"d_auc": m, "d_auc_lo": lo, "d_auc_hi": hi, "p_auc": p}
            m, lo, hi, p = _paired(np.log(tf[base]) - np.log(tf[lab]))
            row |= {"speedup_first": np.exp(m), "speedup_lo": np.exp(lo), "speedup_hi": np.exp(hi), "p_first": p}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    plots.setup()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(SUM, exist_ok=True)
    numbers: dict = {}

    # ---------------------------------------------------------------- LR tuning
    if exists("tune"):
        tune = load_runs(R("tune", "*.json"))
        best = json.load(open(R("tune", "best_lr.json"))) if os.path.exists(R("tune", "best_lr.json")) else None
        plots.lr_plot(tune, os.path.join(FIG, "lr_sensitivity.png"), best)
        tab = (tune.assign(t=censored(tune)).groupby(["label", "lr"], observed=True)
               .agg(t_median=("t", "median"), grokked=("grokked", "sum"), n=("t", "size"),
                    max_drop=("max_drop_after_grok", "max")).reset_index())
        tab.to_csv(os.path.join(SUM, "tune.csv"), index=False)
        print("tune: figure + table")

    # ---------------------------------------------------------------- main study
    if exists("main"):
        main_df = load_runs(R("main", "*.json"), with_history=True)
        plots.grokking_curves(main_df, CURVE_LABELS, os.path.join(FIG, "grokking_curves.png"))
        plots.alpha_plot(main_df, os.path.join(FIG, "alpha_sweep.png"))
        plots.mechanism_plot(main_df, ["adamw", "power1", "power0", "ns5", "random"], os.path.join(FIG, "mechanism.png"))

        tab = paired_vs_baseline(main_df)
        # norms at the moment of grokking (cf. Wang 2026: orthogonalisers generalise at lower norm)
        main_df["spec_at_grok"] = [value_at(h, "hidden_spec_mean", t) for h, t in zip(main_df["history"], main_df["t_grok"])]
        main_df["pnorm_at_grok"] = [value_at(h, "param_norm", t) for h, t in zip(main_df["history"], main_df["t_grok"])]
        main_df["fourier_at_grok"] = [value_at(h, "fourier_topk", t) for h, t in zip(main_df["history"], main_df["t_grok"])]
        main_df["fourier_ov_at_grok"] = [value_at(h, "fourier_ov_topk", t) for h, t in zip(main_df["history"], main_df["t_grok"])]
        main_df["fourier_final"] = [h["fourier_topk"][-1] for h in main_df["history"]]
        main_df["fourier_ov_final"] = [h.get("fourier_ov_topk", [None])[-1] for h in main_df["history"]]
        main_df["sc_final"] = [h["sc_frac"][-1] for h in main_df["history"]]
        main_df["align_mean"] = [np.nanmean([a for a in h.get("alignment", []) if a is not None] or [np.nan])
                                 for h in main_df["history"]]
        main_df["delay"] = main_df["grok_delay"]
        extra = main_df.groupby("label", observed=True)[["spec_at_grok", "pnorm_at_grok", "fourier_at_grok",
                                                         "fourier_ov_at_grok", "fourier_final", "fourier_ov_final",
                                                         "sc_final", "align_mean", "t_fit", "delay"]].mean().reset_index()
        extra = extra.rename(columns={"label": "optimizer"})
        extra["optimizer"] = extra["optimizer"].astype(str)
        tab = tab.merge(extra, on="optimizer", how="left")
        tab.to_csv(os.path.join(SUM, "main.csv"), index=False)
        with open(os.path.join(SUM, "main.md"), "w", encoding="utf-8") as f:
            f.write(to_markdown(tab.round(3)))
        numbers["main"] = tab.to_dict(orient="records")
        print(tab.round(3).to_string(index=False))

        # neuron-level Fourier analysis of the saved final models
        if os.path.exists(R("main", "add_f0.4_adamw_model.pt")):
            import fourier_analysis

            fourier_analysis.main()

    # ---------------------------------------------------------- weight decay x data
    if exists("wd_frac"):
        wf = load_runs(R("wd_frac", "*.json"))
        wf["t"] = censored(wf, "t_grok_test")
        piv = wf.groupby(["label", "train_frac", "wd"], observed=True)["t"].median().unstack(["train_frac", "wd"])
        piv.columns = [f"f={f:g}\nwd={w:g}" for f, w in piv.columns]
        plots.heatmap(piv, os.path.join(FIG, "wd_frac.png"), "(a) Median first step at 95% test accuracy",
                      budget=float(wf["max_steps"].max()), figsize=(4.2, 2.2))
        acc = wf.groupby(["label", "train_frac", "wd"], observed=True)["final_test_acc"].mean().unstack(["train_frac", "wd"])
        piv.to_csv(os.path.join(SUM, "wd_frac_steps.csv"))
        acc.to_csv(os.path.join(SUM, "wd_frac_testacc.csv"))
        numbers["wd_frac_grokked"] = wf.groupby(["label", "train_frac", "wd"], observed=True)["grokked"].sum().reset_index().astype(str).to_dict(orient="records")
        print("wd_frac:\n", piv.round(0).to_string())

    # ------------------------------------------------------------------- tasks
    if exists("tasks"):
        tk = load_runs(R("tasks", "*.json"))
        if exists("main"):
            m = load_runs(R("main", "*.json"))
            m = m[m["label"].isin(tk["label"].unique()) & m["seed"].isin(tk["seed"].unique())]
            tk = pd.concat([m, tk], ignore_index=True)
        tk["label"] = pd.Categorical(tk["label"].astype(str), [l for l in plots.COLORS if l in set(tk["label"].astype(str))], ordered=True)
        tk["t"] = censored(tk, "t_grok_test")
        piv = tk.groupby(["label", "op"], observed=True)["t"].median().unstack("op")
        piv = piv[[c for c in ["add", "sub", "mul", "div"] if c in piv.columns]]
        plots.heatmap(piv, os.path.join(FIG, "tasks.png"), "(b) Same, other operations",
                      budget=float(tk["max_steps"].max()), figsize=(3.0, 2.2))
        tk.groupby(["label", "op"], observed=True)[["auc_test", "final_test_acc"]].mean().unstack("op").to_csv(
            os.path.join(SUM, "tasks_acc.csv"))
        piv.to_csv(os.path.join(SUM, "tasks_steps.csv"))
        print("tasks:\n", piv.round(0).to_string())

    # ----------------------------------------------------------- long / stability
    if exists("long"):
        lg = load_runs(R("long", "*.json"), with_history=True)
        plots.stability_plot(lg, os.path.join(FIG, "stability.png"), [l for l in ["adamw", "ns5", "power0", "random"] if l in set(lg["label"])])
        st = lg.groupby(["label", "lr"], observed=True)[["max_drop_after_grok", "n_collapses", "final_test_acc", "grokked"]].mean()
        st.to_csv(os.path.join(SUM, "long.csv"))
        print("long:\n", st.round(3).to_string())

    with open(os.path.join(SUM, "numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1, default=float)


if __name__ == "__main__":
    main()
