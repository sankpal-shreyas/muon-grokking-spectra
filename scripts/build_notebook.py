"""Generate notebooks/analysis.ipynb (then execute it with nbconvert).

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
"""

from __future__ import annotations

import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# What makes Muon grok faster? Analysis notebook

This notebook loads the JSON logs in `results/` and walks through every result in the report.
It trains nothing: run the sweeps first (see the README), then `python scripts/make_figures.py`.

**Question.** Muon's update is the polar factor $UV^\\top$ of the momentum, a *flat* spectrum.
Is that flat spectrum what speeds up grokking, or would any spectrum do? Only the spectral
map $f$ in $D = U f(S) V^\\top$ is varied, and every update is rescaled to the same RMS.
""")

code("""
import os, sys, json
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import Image, display
from grokmuon.results import load_runs, censored, PRETTY
from grokmuon.optim import spectral_transform
from grokmuon import plots
plots.setup(); plt.rcParams["figure.dpi"] = 110
R = lambda *p: os.path.join(ROOT, "results", *p)
F = lambda name: display(Image(os.path.join(ROOT, "figures", name), width=760))
pd.set_option("display.precision", 3)
""")

md("""
## 1. The spectral maps

On a random 128 x 512 "gradient", each variant keeps the singular vectors and changes only
the singular values. All of them are then rescaled to the same RMS.
""")

code("""
torch.manual_seed(0)
G = torch.randn(512, 128) @ torch.diag(torch.logspace(0, -2, 128)) @ torch.linalg.qr(torch.randn(128, 128))[0]
variants = [("power", 1.0, "power1"), ("power", 0.5, "power0.5"), ("power", 0.0, "power0"), ("ns", 0.0, "ns5"),
            ("power", -1.0, "power-1"), ("random", 0.0, "random"), ("reversed", 0.0, "reversed")]
fig, ax = plt.subplots(figsize=(6, 2.6))
s_in = torch.linalg.svdvals(G)
for mode, a, lab in variants:
    D = spectral_transform(G[None], mode, a)[0]
    D = D * 0.2 / D.pow(2).mean().sqrt()
    s = torch.linalg.svdvals(D)
    ax.plot(s_in.numpy(), s.numpy() if mode != "random" else np.sort(s.numpy())[::-1], ".", ms=3,
            color=plots.COLORS[lab], label=PRETTY[lab])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("singular value of momentum update")
ax.set_ylabel("singular value of applied update"); ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1, .5))
plt.show()
""")

md("""
## 2. Learning-rate and weight-decay tuning (tuning seeds, validation split)

Each optimizer is tuned on its own over lr x wd. The selected setting is the one with the
smallest median *sustained* grokking step.
""")

code("""
tune = load_runs(R("tune", "*.json"))
tune["t"] = censored(tune)
display(tune.pivot_table(index="label", columns=["wd", "lr"], values="t", aggfunc="median", observed=True))
print(json.dumps(json.load(open(R("tune", "best_lr.json"))), indent=1))
F("lr_sensitivity.png")
""")

md("""
## 3. Study 1: does the spectral shape matter? (5 fresh seeds, test split)

`auc_test` is the time-averaged test accuracy, the primary metric. `t_first` is the first step
at 95% test accuracy. `speedup_first` is the geometric-mean ratio of AdamW's first-crossing step
to the optimizer's on the same seeds (95% CI in `speedup_lo`/`speedup_hi`, paired t-test on log
steps in `p_first`). `d_auc` / `p_auc` are the paired difference in `auc_test` against AdamW.
""")

code("""
main = pd.read_csv(R("summary", "main.csv"))
cols = ["optimizer", "lr", "wd", "grokked", "n", "auc_test", "auc_test_sd", "t_first", "t_first_sd",
        "speedup_first", "speedup_lo", "speedup_hi", "p_first", "d_auc", "p_auc", "late_test", "final_test_acc"]
display(main[[c for c in cols if c in main.columns]])
F("grokking_curves.png"); F("alpha_sweep.png")
""")

md("""
## 4. Mechanism: Fourier features, weight norms, alignment

Nanda et al. (2023) show that the generalising circuit for modular addition uses a few Fourier
frequencies. The panels below track how concentrated the embedding (and the OV circuit `embed @ W_V @ W_O`)
is in frequency space, together with the spectral norm of the hidden matrices. The neuron-level
analysis below shows that AdamW uses about 3 frequencies, while exact Muon and the random spectrum
use all 48. This is why the top-8 energy share of their embedding stays near 8/48.
""")

code("""
cols = ["optimizer", "spec_at_grok", "pnorm_at_grok", "fourier_final", "fourier_ov_final", "sc_final",
        "align_mean", "t_fit", "delay"]
display(main[[c for c in cols if c in main.columns]])
F("mechanism.png")
# neuron-level analysis (scripts/fourier_analysis.py): single-frequency neurons and frequencies used
fn = pd.read_csv(R("summary", "fourier_neurons.csv"))
display(fn.groupby("optimizer", sort=False)[["acc_all_pairs", "median_selectivity", "frac_single_freq",
                                             "n_freqs_used", "eff_n_freqs"]].agg(["mean", "std"]).round(3))
F("fourier.png")
""")

md("## 5. Study 2: weight decay x amount of training data")

code("""
if os.path.exists(R("summary", "wd_frac_steps.csv")):
    display(pd.read_csv(R("summary", "wd_frac_steps.csv"), index_col=0))
    display(pd.read_csv(R("summary", "wd_frac_testacc.csv"), index_col=0, header=[0, 1]))
    F("wd_frac.png")
""")

md("## 6. Other operations (subtraction, multiplication, division)")

code("""
if os.path.exists(R("summary", "tasks_steps.csv")):
    display(pd.read_csv(R("summary", "tasks_steps.csv"), index_col=0))
    F("tasks.png")
""")

md("""
## 7. Failure cases: post-grokking stability in long runs

These runs train for 30k steps with no early stopping, at the tuned learning rate and at 3x
the tuned rate.
""")

code("""
if os.path.exists(R("summary", "long.csv")):
    display(pd.read_csv(R("summary", "long.csv")))
    F("stability.png")
""")

md("## 8. Inspect a single run")

code("""
runs = load_runs(R("main", "*.json"), with_history=True)
r = runs[runs["label"] == "power0"].iloc[0]
h = r["history"]
fig, axes = plt.subplots(1, 3, figsize=(8, 2.3))
axes[0].plot(h["step"], h["train_acc"], label="train"); axes[0].plot(h["step"], h["val_acc"], label="val")
axes[0].plot(h["step"], h["test_acc"], label="test", ls="--"); axes[0].legend(); axes[0].set_title(r["name"], fontsize=7)
axes[1].plot(h["diag_step"], h["fourier_topk"], label="embedding")
if "fourier_ov_topk" in h: axes[1].plot(h["diag_step"], h["fourier_ov_topk"], label="OV circuit")
axes[1].legend(); axes[1].set_title("Fourier top-8 energy share", fontsize=7)
axes[2].plot(h["diag_step"], h["sc_frac"]); axes[2].set_title("softmax-collapse fraction", fontsize=7)
for a in axes: a.set_xscale("symlog", linthresh=100)
plt.tight_layout(); plt.show()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "notebooks", "analysis.ipynb"))
print("wrote notebooks/analysis.ipynb")
