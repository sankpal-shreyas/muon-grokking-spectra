"""Measurements used during training and in the analysis notebook."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- Fourier
def fourier_energy(embed: torch.Tensor, p: int) -> torch.Tensor:
    """Energy of the token embedding at each frequency k = 1 .. p // 2.

    Nanda et al. (2023) show that networks that grok modular addition represent each
    residue a through cos(2 pi k a / p) and sin(2 pi k a / p) for a handful of "key
    frequencies" k.  This function takes the DFT of the embedding matrix along the token
    axis (rows 0..p-1, the residues) and sums the power over the model dimension; the
    frequencies k and p - k are combined.  The DC component (k = 0) is dropped.
    """
    E = embed[:p].detach().float()
    E = E - E.mean(dim=0, keepdim=True)
    power = torch.fft.rfft(E, dim=0).abs().pow(2).sum(dim=1)  # (p // 2 + 1,)
    return power[1:]


def fourier_sparsity(embed: torch.Tensor, p: int, top_k: int = 8) -> dict[str, float]:
    """Summary statistics of how concentrated the embedding is in frequency space.

    ``topk_frac``: fraction of (non-DC) energy in the ``top_k`` strongest frequencies.
    A random embedding gives about top_k / (p // 2) (about 0.17 for p = 97, k = 8);
    a grokked modular-addition network approaches 1.
    ``gini``: Gini coefficient of the energy distribution over frequencies.
    """
    e = fourier_energy(embed, p).cpu().numpy()
    e_sorted = np.sort(e)
    n = len(e)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(e_sorted) / (n * e_sorted.sum() + 1e-30))
    return {"topk_frac": float(e_sorted[-top_k:].sum() / (e.sum() + 1e-30)), "gini": gini}


def neuron_frequency_selectivity(acts: torch.Tensor, p: int) -> dict[str, np.ndarray]:
    """How well each MLP neuron is explained by a single Fourier frequency.

    ``acts``: post-ReLU activations on the full input grid, shape (p, p, n_neurons), indexed
    by (a, b).  In the generalising modular-addition circuit of Nanda et al. (2023), each
    neuron's activation is (approximately) a function of cos/sin(w_k a), cos/sin(w_k b)
    and their products for a single key frequency k.  Its 2-D power spectrum then sits on
    the "cross" {0, +-k} x {0, +-k}.  For every neuron the function computes

        selectivity = max_k  energy on the cross of k  /  total non-constant energy,

    plus the frequency k that attains it.  A neuron with random structure scores about
    8 / (p^2 - 1) per k (about 0.004 after the max over k); a pure single-frequency
    neuron scores close to 1.  Neurons that are dead (no variance) are dropped.
    """
    A = acts.double()
    A = A - A.mean(dim=(0, 1), keepdim=True)
    P = torch.fft.fft2(A, dim=(0, 1)).abs().pow(2)  # (p, p, N)
    total = P.sum(dim=(0, 1))
    alive = total > 1e-12 * total.max()
    P, total = P[..., alive], total[alive]
    scores = []
    for k in range(1, p // 2 + 1):
        idx = torch.tensor([0, k, p - k])
        cross = P[idx][:, idx].sum(dim=(0, 1))  # (0, 0) is ~0 after centring
        scores.append(cross / total)
    S = torch.stack(scores)  # (p // 2, N_alive)
    best, kbest = S.max(dim=0)
    return {"selectivity": best.cpu().numpy(), "freq": (kbest + 1).cpu().numpy(),
            "n_alive": int(alive.sum()), "n_total": int(alive.numel())}


# ------------------------------------------------------------------ softmax collapse
def softmax_collapse_fraction(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of examples whose float32 cross-entropy is exactly zero.

    Prieto et al. (2025) call this Softmax Collapse: once the correct logit dominates
    by more than ~ 16-17 nats (in float32), log-sum-exp rounds to the correct logit,
    the loss is exactly 0 and that example stops contributing gradient.
    """
    with torch.no_grad():
        per_example = F.cross_entropy(logits.float(), y, reduction="none")
        return (per_example == 0).float().mean().item()


# ----------------------------------------------------------------------- grok times
def first_crossing(steps: list[int], values: list[float], thr: float) -> int | None:
    for s, v in zip(steps, values):
        if v >= thr:
            return s
    return None


def sustained_crossing(steps: list[int], values: list[float], thr: float) -> int | None:
    """First step after which ``values`` never drops below ``thr`` again (in this run)."""
    t = None
    for s, v in zip(steps, values):
        if v >= thr:
            if t is None:
                t = s
        else:
            t = None
    return t


def grok_summary(hist: dict, thr: float = 0.95) -> dict:
    """Derive grokking-time and stability metrics from a training history."""
    steps = hist["step"]
    t_fit = first_crossing(steps, hist["train_acc"], 0.99)
    t_grok = first_crossing(steps, hist["val_acc"], thr)
    t_sust = sustained_crossing(steps, hist["val_acc"], thr)
    t_grok_test = first_crossing(steps, hist["test_acc"], thr)

    # Post-grokking fragility: the largest fall of validation accuracy below thr after
    # first crossing it, and how many separate times it fell below 0.5.
    max_drop, collapses, below = 0.0, 0, False
    if t_grok is not None:
        for s, v in zip(steps, hist["val_acc"]):
            if s < t_grok:
                continue
            max_drop = max(max_drop, thr - v)
            if v < 0.5 and not below:
                collapses += 1
            below = v < 0.5

    return {
        "t_fit": t_fit,
        "t_grok": t_grok,
        "t_grok_sustained": t_sust,
        "t_grok_test": t_grok_test,
        "grok_delay": (t_grok - t_fit) if (t_grok is not None and t_fit is not None) else None,
        "grokked": t_grok is not None,
        "final_val_acc": hist["val_acc"][-1],
        "final_test_acc": hist["test_acc"][-1],
        "best_val_acc": max(hist["val_acc"]),
        "max_drop_after_grok": max(0.0, max_drop),
        "n_collapses": collapses,
        "steps_run": steps[-1],
    }


def nan_to_none(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x
