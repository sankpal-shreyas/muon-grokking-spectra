"""Neuron-level Fourier analysis of the final models of the main study.

For every optimizer the saved ensemble (5 seeds) is loaded and evaluated on all p^2
inputs, and each neuron is tested whether its activation over the (a, b) grid is
explained by a single Fourier frequency (Nanda et al., 2023; see
grokmuon.analysis.neuron_frequency_selectivity).  The script then counts how many
distinct frequencies the network uses.

Outputs: results/summary/fourier.csv and figures/fourier.png

    python scripts/fourier_analysis.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from grokmuon import plots  # noqa: E402
from grokmuon.analysis import neuron_frequency_selectivity  # noqa: E402
from grokmuon.model import EnsembleTransformer  # noqa: E402
from grokmuon.results import PRETTY  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

P = 97
LABELS = ["adamw", "power1", "power0.75", "power0.5", "power0.25", "power0", "ns5", "random",
          "power-0.5", "power-1", "reversed"]
SEL_THR = 0.5  # a neuron is "single-frequency" if > 50% of its energy is on one frequency's cross
MIN_NEURONS = 5  # a frequency is "used" if at least this many single-frequency neurons pick it


def analyse(label: str) -> tuple[list[dict], dict]:
    ck = torch.load(os.path.join(ROOT, "results", "main", f"add_f0.4_{label}_model.pt"), map_location="cpu")
    seeds = [m[0] for m in ck["members"]]
    model = EnsembleTransformer(seeds, P + 1, P)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    a = torch.arange(P).repeat_interleave(P)
    b = torch.arange(P).repeat(P)
    x = torch.stack([a, b, torch.full_like(a, P)], 1)
    with torch.no_grad():
        logits, acts = model(x.expand(len(seeds), -1, -1).contiguous(), return_mlp=True)
    acc = (logits.argmax(-1) == (a + b) % P).float().mean(1)
    rows, example = [], {}
    for e, seed in enumerate(seeds):
        A = acts[e].view(P, P, -1)
        r = neuron_frequency_selectivity(A, P)
        sel, freq = r["selectivity"], r["freq"]
        good = sel > SEL_THR
        counts = np.bincount(freq[good], minlength=P // 2 + 1)[1:]
        # effective number of frequencies: exp(entropy) of the activation-energy-weighted
        # distribution of single-frequency neurons over their frequency (threshold-free
        # in the count; neurons that are not single-frequency are excluded)
        energy = A.double().var(dim=(0, 1)).numpy()
        energy = energy[energy > 1e-12 * energy.max()]
        w = np.bincount(freq[good], weights=energy[good], minlength=P // 2 + 1)[1:]
        eff = float(np.exp(-(w[w > 0] / w.sum() * np.log(w[w > 0] / w.sum())).sum())) if w.sum() > 0 else 0.0
        rows.append({"optimizer": label, "seed": seed, "acc_all_pairs": float(acc[e]),
                     "median_selectivity": float(np.median(sel)), "frac_single_freq": float(good.mean()),
                     "n_freqs_used": int((counts >= MIN_NEURONS).sum()), "eff_n_freqs": eff,
                     "alive_neurons": r["n_alive"]})
        if e == 0:  # keep seed-0 details for the figure
            alive = A.double().var(dim=(0, 1)) > 1e-12 * A.double().var(dim=(0, 1)).max()
            idx_alive = torch.nonzero(alive).squeeze(1)
            top = idx_alive[int(np.argmax(sel))] if len(sel) else 0
            example = {"counts": counts, "neuron": A[:, :, top].numpy(), "k": int(freq[int(np.argmax(sel))])}
    return rows, example


def main() -> None:
    plots.setup()
    rows, examples = [], {}
    for lab in LABELS:
        path = os.path.join(ROOT, "results", "main", f"add_f0.4_{lab}_model.pt")
        if not os.path.exists(path):
            continue
        r, ex = analyse(lab)
        rows += r
        examples[lab] = ex
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", "summary"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "summary", "fourier_neurons.csv"), index=False)
    agg = df.groupby("optimizer", sort=False).agg(["mean", "std"]).round(3)
    agg.to_csv(os.path.join(ROOT, "results", "summary", "fourier.csv"))
    print(df.groupby("optimizer", sort=False)[["acc_all_pairs", "median_selectivity", "frac_single_freq",
                                                "n_freqs_used", "eff_n_freqs"]].mean().round(3).to_string())

    # ------------------------------------------------------------------ figure
    fig = plt.figure(figsize=(6.9, 2.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.7, 1.45, 0.72, 0.72], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    order = [l for l in LABELS if l in set(df["optimizer"])]
    rng = np.random.default_rng(0)
    for i, lab in enumerate(order):
        g = df[df["optimizer"] == lab]
        fourier = g["frac_single_freq"].mean() >= 0.5
        if fourier:
            ax.bar(i, g["eff_n_freqs"].mean(), color=plots.COLORS[lab], width=0.7, linewidth=0)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(g)), g["eff_n_freqs"], s=5, color=plots.TEXT, zorder=3)
        else:  # most neurons are not single-frequency: no Fourier circuit to count
            ax.bar(i, 2.5, color="white", edgecolor=plots.COLORS[lab], width=0.7, linewidth=1.0, hatch="////")
            ax.text(i, 3.5, "none", ha="center", va="bottom", fontsize=5, color=plots.TEXT2, rotation=90)
    short = {"adamw": "AdamW", "power1": r"$\alpha$=1", "power0.75": ".75", "power0.5": ".5", "power0.25": ".25",
             "power0": r"$\alpha$=0", "ns5": "NS-5", "random": "rand.", "power-0.5": "-.5", "power-1": "-1",
             "reversed": "rev."}
    ax.set_xticks(range(len(order)), [short[l] for l in order], fontsize=5.5, rotation=60)
    ax.set_ylabel("effective # frequencies", fontsize=7)
    ax.set_title("(a) Frequencies used", fontsize=7)

    ax = fig.add_subplot(gs[1])
    for lab in ["adamw", "power0"]:
        if lab in examples:
            c = examples[lab]["counts"]
            ax.bar(np.arange(1, len(c) + 1), c, color=plots.COLORS[lab], width=0.9, alpha=0.85, linewidth=0,
                   label=PRETTY[lab])
    ax.set_xlabel("frequency k", fontsize=6.5)
    ax.set_ylabel("# single-frequency neurons", fontsize=7)
    ax.set_title("(b) Neurons per frequency, seed 10", fontsize=7)
    ax.legend(fontsize=5.5, loc="upper left")

    for j, lab in enumerate(["adamw", "power0"]):
        if lab not in examples:
            continue
        ax = fig.add_subplot(gs[2 + j])
        ax.imshow(examples[lab]["neuron"], cmap=plots.SEQ_BLUE, origin="lower")
        name = "AdamW" if lab == "adamw" else "exact Muon"
        ax.set_title(f"(c) {name}\none neuron, k={examples[lab]['k']}", fontsize=6.5)
        ax.set_xlabel("b", fontsize=6.5)
        ax.set_ylabel("a", fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.savefig(os.path.join(ROOT, "figures", "fourier.png"))
    plt.close(fig)
    print("wrote figures/fourier.png")


if __name__ == "__main__":
    main()
