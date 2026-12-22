"""Figures for the report (static matplotlib, white background).

Colour encoding (validated with the dataviz palette checker):
* the spectral-exponent family alpha = 1 -> 0 is *ordinal*: one blue ramp, light
  (alpha = 1, plain normalised momentum) to dark (alpha = 0, exact orthogonalisation);
* AdamW, the baseline, is a neutral dark grey reference;
* Muon (Newton-Schulz), random and reversed spectra take categorical slots 2-4
  (orange, aqua, yellow); the inverted family alpha < 0 is a short violet ramp.  These sit below 3:1 contrast on white, so every figure
  carries a legend or direct labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .results import PRETTY, censored  # noqa: E402

COLORS = {
    "adamw": "#4d4d4d",
    "power1": "#84b9f3",
    "power0.75": "#519ced",
    "power0.5": "#257de0",
    "power0.25": "#1b64be",
    "power0": "#0e3d7e",
    "ns5": "#f47230",
    "power-0.5": "#9887ef",
    "power-1": "#6a4ce2",
    "random": "#00b894",
    "reversed": "#f2a600",
}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.5, "legend.frameon": False, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    })


def _curve(df: pd.DataFrame, key: str, step_key: str = "step", grid: np.ndarray | None = None):
    """Mean and std of a history column across runs, forward-filling early-stopped runs."""
    series = []
    for h in df["history"]:
        s = pd.Series(h[key], index=h[step_key], dtype=float)
        series.append(s)
    if grid is None:
        grid = np.array(sorted(set().union(*[s.index for s in series])))
    M = np.stack([s.reindex(grid).ffill().to_numpy() for s in series])
    return grid, np.nanmean(M, 0), np.nanstd(M, 0)


def grokking_curves(df: pd.DataFrame, labels: list[str], path: str) -> None:
    """Train (dashed) and validation (solid) accuracy, mean over seeds, log-step axis."""
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    for ax, (split, title) in zip(axes, [("train_acc", "Training accuracy"), ("val_acc", "Validation accuracy")]):
        for lab in labels:
            g = df[df["label"] == lab]
            if not len(g):
                continue
            x, m, s = _curve(g, split)
            x = np.maximum(x, 1)
            ax.plot(x, m, color=COLORS[lab], label=PRETTY[lab])
            ax.fill_between(x, m - s, m + s, color=COLORS[lab], alpha=0.12, linewidth=0)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("optimizer step")
        ax.set_title(title)
    axes[0].set_ylabel("accuracy (mean ± sd over seeds)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


ALPHA_PANELS = [
    ("t_grok_test", "first step at 95% test acc.", True, "(a) Speed: first crossing"),
    ("late_test", "test accuracy, last 20% of steps", False, "(b) Stability: late accuracy"),
    ("auc_test", "time-averaged test accuracy", False, "(c) Overall: area under curve"),
]
EXTRAS = ["ns5", "random", "reversed"]


def alpha_plot(df: pd.DataFrame, path: str, panels=ALPHA_PANELS) -> None:
    """Metrics against the spectral exponent alpha (left: alpha = 1, right: alpha < 0).

    Dots are seeds, the line is the mean over seeds.  AdamW is the grey dashed band
    (mean +- sd); Muon-NS5, random and reversed spectra sit to the right of the axis
    break as mean +- sd.
    """
    fam = df[df["mode"].eq("power") & df["opt"].eq("spectral")]
    alphas = sorted(fam["alpha"].unique(), reverse=True)
    lo = min(alphas)
    xs_extra = {lab: lo - 0.45 - 0.3 * i for i, lab in enumerate(EXTRAS)}
    fig, axes = plt.subplots(1, len(panels), figsize=(6.9, 2.35))
    rng = np.random.default_rng(0)
    for ax, (col, ylab, logy, title) in zip(axes, panels):
        vals = censored(df, col) if col.startswith("t_") else df[col].astype(float)
        d = df.assign(v=vals)
        f = d.loc[fam.index]
        means = f.groupby("alpha")["v"].mean()
        ax.plot(means.index, means.values, color="#257de0", zorder=2, linewidth=1.3)
        for _, r in f.iterrows():
            ax.scatter(r["alpha"] + rng.uniform(-0.03, 0.03), r["v"], s=11, color=COLORS[f"power{r['alpha']:g}"],
                       edgecolor="white", linewidth=0.5, zorder=3)
        g = d[d["label"] == "adamw"]
        if len(g):
            m, s = g["v"].mean(), g["v"].std()
            ax.axhspan(m - s, m + s, color=COLORS["adamw"], alpha=0.10, linewidth=0)
            ax.axhline(m, color=COLORS["adamw"], linewidth=1.0, linestyle="--")
        for lab, x in xs_extra.items():
            g = d[d["label"] == lab]
            if len(g):
                ax.errorbar([x], [g["v"].mean()], yerr=[g["v"].std()], fmt="o", color=COLORS[lab], markersize=4,
                            capsize=2, linewidth=1.1, zorder=3)
        ax.axvline(lo - 0.22, color="#b3b3b3", linewidth=0.6)
        major = [a for a in alphas if a in (1.0, 0.5, 0.0, -0.5, -1.0)]
        ax.set_xticks(major + list(xs_extra.values()), [f"{a:g}" for a in major] + ["NS-5", "rand.", "rev."],
                      fontsize=6)
        ax.set_xticks([a for a in alphas if a not in major], minor=True)
        for lbl in ax.get_xticklabels()[len(major):]:
            lbl.set_rotation(45)
        ax.set_xlim(max(alphas) + 0.15, min(xs_extra.values()) - 0.2)
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(ylab, fontsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(r"spectral exponent $\alpha$", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def lr_plot(df: pd.DataFrame, path: str, best: dict | None = None) -> None:
    """Tuning criterion (median time-averaged validation accuracy over the 2 tuning seeds)
    against learning rate; one panel per weight decay.  Rings mark the selected setting."""
    wds = sorted(df["wd"].unique(), reverse=True)
    fig, axes = plt.subplots(1, len(wds), figsize=(2.9 * len(wds) + 1.3, 2.5), sharey=True, squeeze=False)
    for ax, wd in zip(axes[0], wds):
        sub = df[df["wd"] == wd]
        for lab in df["label"].cat.categories:
            g = sub[sub["label"] == lab].groupby("lr")["auc_val"].median()
            if not len(g):
                continue
            ax.plot(g.index, g.values, marker="o", markersize=3.0, color=COLORS[lab], label=PRETTY[lab],
                    linewidth=1.2)
            if best and str(lab) in best and best[str(lab)]["wd"] == wd and best[str(lab)]["lr"] in g.index:
                ax.scatter([best[str(lab)]["lr"]], [g[best[str(lab)]["lr"]]], s=55, facecolor="none",
                           edgecolor=COLORS[lab], linewidth=1.2, zorder=4)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("learning rate (hidden matrices)")
        ax.set_title(f"weight decay {wd:g}")
    axes[0][0].set_ylabel("time-averaged val. accuracy\n(median of 2 tuning seeds)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mechanism_plot(df: pd.DataFrame, labels: list[str], path: str) -> None:
    """Fourier sparsity of the embedding, hidden spectral norm, and update alignment."""
    panels = [
        ("fourier_topk", "(a) Embedding $E$", "energy share of top-8 freq."),
        ("fourier_ov_topk", r"(b) OV circuit $E W_V W_O$", "energy share of top-8 freq."),
        ("hidden_spec_mean", "(c) Hidden matrices", r"mean spectral norm $\|W\|_2$"),
        ("alignment", "(d) Update vs. momentum", "cosine similarity"),
    ]
    panels = [p for p in panels if all(p[0] in h for h in df["history"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.9, 2.1))
    for ax, (key, title, ylab) in zip(axes, panels):
        for lab in labels:
            g = df[df["label"] == lab]
            if not len(g) or (key == "alignment" and lab == "adamw"):
                continue
            x, m, s = _curve(g, key, step_key="diag_step")
            x = np.maximum(x, 1)
            ax.plot(x, m, color=COLORS[lab], label=PRETTY[lab])
            ax.fill_between(x, m - s, m + s, color=COLORS[lab], alpha=0.12, linewidth=0)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("optimizer step")
        ax.set_ylabel(ylab, fontsize=6.5)
    axes[0].legend(loc="upper left", fontsize=5.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def heatmap(table: pd.DataFrame, path: str, title: str, budget: float, fmt=lambda v: f"{v / 1000:.1f}k",
            figsize=(4.6, 2.4)) -> None:
    """Median grokking step: rows = optimizers, columns = settings; 'x' = never grokked."""
    fig, ax = plt.subplots(figsize=figsize)
    vals = np.log10(table.to_numpy(dtype=float))
    im = ax.imshow(vals, cmap=SEQ_BLUE, aspect="auto", vmin=np.nanmin(vals), vmax=np.log10(budget))
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            dark = np.isfinite(vals[i, j]) and vals[i, j] > (np.nanmin(vals) + np.log10(budget)) / 2
            txt = "never" if (not np.isfinite(v) or v >= budget) else fmt(v)
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="white" if dark else TEXT)
    ax.set_xticks(range(table.shape[1]), [str(c) for c in table.columns], fontsize=6.5)
    ax.set_yticks(range(table.shape[0]), [PRETTY.get(str(r), str(r)) for r in table.index], fontsize=6.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("log10 median steps", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stability_plot(df: pd.DataFrame, path: str, labels: list[str]) -> None:
    """Validation accuracy of individual long runs (no early stopping)."""
    n = len(labels)
    fig, axes = plt.subplots(1, n, figsize=(1.75 * n, 2.0), sharey=True)
    for ax, lab in zip(np.atleast_1d(axes), labels):
        g = df[df["label"] == lab].sort_values(["lr", "seed"])
        lrs = sorted(g["lr"].unique())
        for _, r in g.iterrows():
            h = r["history"]
            hi = r["lr"] == lrs[-1] and len(lrs) > 1
            ax.plot(np.maximum(h["step"], 1), h["val_acc"], color=COLORS[lab], alpha=0.95 if hi else 0.45,
                    linewidth=1.0, linestyle="-" if hi else "--")
        ax.set_xscale("log")
        ax.set_title(PRETTY[lab], fontsize=7)
        ax.set_xlabel("step")
    np.atleast_1d(axes)[0].set_ylabel("validation accuracy")
    fig.text(0.99, 0.01, "solid: 3x tuned lr, dashed: tuned lr", ha="right", fontsize=6, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fourier_spectrum_plot(spectra: dict[str, np.ndarray], path: str) -> None:
    """Energy per frequency of the final embedding, one small panel per optimizer."""
    n = len(spectra)
    fig, axes = plt.subplots(1, n, figsize=(1.75 * n, 1.8), sharey=True)
    for ax, (lab, e) in zip(np.atleast_1d(axes), spectra.items()):
        k = np.arange(1, len(e) + 1)
        ax.bar(k, e / e.sum(), width=0.8, color=COLORS[lab], linewidth=0)
        ax.set_title(PRETTY[lab], fontsize=7)
        ax.set_xlabel("frequency k")
    np.atleast_1d(axes)[0].set_ylabel("share of energy")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
