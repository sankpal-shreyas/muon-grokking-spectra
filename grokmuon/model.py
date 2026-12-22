"""One-layer transformer for modular arithmetic, batched over an ensemble of models.

Architecture (Nanda et al., 2023, "Progress measures for grokking via mechanistic
interpretability"): token + learned positional embeddings, one 4-head attention
block, one ReLU MLP block, residual connections, no LayerNorm, untied unembedding;
the answer is read out at the final ("=") position.

Two implementation details make sweeps cheap on a single GPU:

* **Ensembling.**  Every parameter carries a leading dimension ``E``: member ``e`` is
  an independent model with its own initialisation, data split, learning rate and
  weight decay.  All members are trained with the same batched kernels, so a sweep
  over seeds x learning rates costs little more than a single run (small models are
  bound by kernel-launch overhead, not FLOPs).
* **Last-position readout.**  With one layer and the prediction read only at the last
  position, the query, attention output, and MLP are only needed at that position
  (keys and values are needed at all three).  Only those are computed, which is
  mathematically identical to running the full block at every position and ~2x
  cheaper.

Each member is initialised from ``torch.Generator().manual_seed(seed)`` on the CPU, so
a given seed produces the same initial weights no matter which ensemble (optimizer,
learning rate, ...) it is part of: comparisons between optimizers are paired.

Weights are stored as (in, out) so that activations are multiplied as ``h @ W``.
Spectral transforms are equivariant to transposition, so this orientation does not
affect the optimizer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = ("W_Q", "W_K", "W_V", "W_O", "W_in", "W_out")


def _init_member(seed: int, vocab: int, n_out: int, d: int, d_mlp: int, n_ctx: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def unif(fan_in: int, *shape: int) -> torch.Tensor:  # nn.Linear default init
        bound = 1.0 / math.sqrt(fan_in)
        return (torch.rand(*shape, generator=g) * 2 - 1) * bound

    return {
        "embed": torch.randn(vocab, d, generator=g) / math.sqrt(d),
        "pos": torch.randn(n_ctx, d, generator=g) / math.sqrt(d),
        "W_Q": unif(d, d, d),
        "W_K": unif(d, d, d),
        "W_V": unif(d, d, d),
        "W_O": unif(d, d, d),
        "W_in": unif(d, d, d_mlp),
        "b_in": unif(d, d_mlp),
        "W_out": unif(d_mlp, d_mlp, d),
        "b_out": unif(d_mlp, d),
        "unembed": torch.randn(d, n_out, generator=g) / math.sqrt(d),
    }


class EnsembleTransformer(nn.Module):
    def __init__(
        self,
        seeds: list[int],
        vocab_size: int,
        n_out: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 512,
        n_ctx: int = 3,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.E = len(seeds)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        members = [_init_member(s, vocab_size, n_out, d_model, d_mlp, n_ctx) for s in seeds]
        for name in members[0]:
            self.register_parameter(name, nn.Parameter(torch.stack([m[name] for m in members])))

    def hidden_params(self) -> list[nn.Parameter]:
        return [getattr(self, n) for n in HIDDEN]

    def other_params(self) -> list[nn.Parameter]:
        hidden = {id(p) for p in self.hidden_params()}
        return [p for p in self.parameters() if id(p) not in hidden]

    def forward(self, x: torch.Tensor, return_mlp: bool = False):
        """x: (E, B, n_ctx) token ids -> logits (E, B, n_out) at the last position.

        With ``return_mlp=True`` also returns the post-ReLU MLP activations (E, B, d_mlp),
        used for the neuron-level Fourier analysis.
        """
        E, B, T = x.shape
        H, dh = self.n_heads, self.d_head
        V, d = self.embed.shape[1:]
        # Embedding lookup as a one-hot matmul: its backward is a GEMM, which is much
        # faster on GPU than the scatter-add backward of fancy indexing.
        onehot = F.one_hot(x.reshape(E, B * T), V).to(self.embed.dtype)
        h = torch.bmm(onehot, self.embed).view(E, B, T, d) + self.pos[:, None, :T]
        h_last = h[:, :, -1]  # (E, B, d)

        flat = h.reshape(E, B * T, d)
        k = torch.bmm(flat, self.W_K).view(E, B, T, H, dh)
        v = torch.bmm(flat, self.W_V).view(E, B, T, H, dh)
        q = torch.bmm(h_last, self.W_Q).view(E, B, 1, H, dh)
        # T = 3 keys per query: broadcast-multiply-and-sum beats tiny batched GEMMs.
        scores = (q * k).sum(-1) / math.sqrt(dh)  # (E, B, T, H)
        attn = (scores.softmax(dim=2).unsqueeze(-1) * v).sum(2).reshape(E, B, d)
        r = h_last + torch.bmm(attn, self.W_O)

        mlp = F.relu(torch.baddbmm(self.b_in[:, None], r, self.W_in))
        r = r + torch.baddbmm(self.b_out[:, None], mlp, self.W_out)
        logits = torch.bmm(r, self.unembed)
        return (logits, mlp) if return_mlp else logits
