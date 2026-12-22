"""Write the LaTeX tables of the report from results/summary/*.csv.

    python scripts/make_tables.py      # -> report/table_main.tex
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUM = os.path.join(ROOT, "results", "summary")

NAMES = {
    "adamw": "AdamW (baseline)",
    "power1": r"$\alpha=1$ (normalised SGD-M)",
    "power0.75": r"$\alpha=0.75$",
    "power0.5": r"$\alpha=0.5$",
    "power0.25": r"$\alpha=0.25$",
    "power0": r"$\alpha=0$ (exact Muon)",
    "ns5": r"Muon, Newton--Schulz-5",
    "random": r"random spectrum",
    "power-0.5": r"$\alpha=-0.5$",
    "power-1": r"$\alpha=-1$ (inverted)",
    "reversed": r"reversed spectrum",
}
ORDER = list(NAMES)


def pm(m, s, fmt="{:.3f}"):
    if pd.isna(m):
        return "--"
    if pd.isna(s):
        return fmt.format(m)
    return fmt.format(m) + r"{\scriptsize$\pm$" + fmt.format(s) + "}"


def lr_str(x: float) -> str:
    return {1e-3: r"$10^{-3}$", 3e-3: r"$3{\cdot}10^{-3}$", 1e-2: r"$10^{-2}$", 3e-2: r"$3{\cdot}10^{-2}$",
            1e-1: r"$10^{-1}$", 3e-1: r"$3{\cdot}10^{-1}$"}.get(round(x, 6), f"{x:g}")


def main_table() -> None:
    m = pd.read_csv(os.path.join(SUM, "main.csv")).set_index("optimizer")
    f = pd.read_csv(os.path.join(SUM, "fourier_neurons.csv")).groupby("optimizer").mean(numeric_only=True)
    lines = [
        r"\begin{tabular}{lcc ccc cc}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{test accuracy} & spectral & effective \\",
        r"\cmidrule(lr){4-6}",
        r"optimizer (hidden matrices) & $\eta$ & $\lambda$ & time-averaged & first step $\ge$95\% & speed-up vs.\ AdamW"
        r" & norm at grok & \# freq. \\",
        r"\midrule",
    ]
    for lab in ORDER:
        if lab not in m.index:
            continue
        r = m.loc[lab]
        ngrok = int(r["grokked"])
        first = pm(r["t_first"], r["t_first_sd"], "{:.0f}") if ngrok == r["n"] else (
            pm(r["t_first"], r["t_first_sd"], "{:.0f}") + rf"$^{{{ngrok}/{int(r['n'])}}}$")
        if lab == "adamw":
            sp = "1"
        else:
            sp = rf"{r['speedup_first']:.1f}{{\scriptsize\,[{r['speedup_lo']:.1f}, {r['speedup_hi']:.1f}]}}"
            if r["p_first"] < 0.05:
                sp += r"$^{*}$"
        spec = f"{r['spec_at_grok']:.1f}" if not pd.isna(r["spec_at_grok"]) else "--"
        fr = f.loc[lab] if lab in f.index else None
        freqs = (f"{fr['eff_n_freqs']:.1f}" if fr is not None and fr["frac_single_freq"] >= 0.5 else "none")
        auc = pm(r["auc_test"], r["auc_test_sd"])
        if lab != "adamw" and r["p_auc"] < 0.05:
            auc += r"$^{*}$"
        lines.append(f"{NAMES[lab]} & {lr_str(r['lr'])} & {r['wd']:g} & {auc} & {first} & {sp} & {spec} & {freqs} \\\\")
        if lab in ("adamw", "power0", "ns5", "random"):
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(ROOT, "report", "table_main.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote report/table_main.tex")


if __name__ == "__main__":
    main_table()
