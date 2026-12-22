"""SpectralMomentum: one optimizer, many spectral shapes (plus a batched AdamW).

For every 2-D weight matrix W with gradient G the update is

    M   <- beta * M + G                          (heavy-ball momentum buffer)
    Ut  <- G + beta * M   (Nesterov)  or  M
    Ut   = U diag(S) V^T                         (thin SVD)
    D   <- U diag(f(S)) V^T                      (spectral transform -- the variable)
    D   <- D * target_rms / rms(D)               (fix the update size)
    W   <- (1 - lr * wd) * W - lr * D            (decoupled weight decay)

Because every variant is rescaled to the same RMS (and hence the same Frobenius
norm), variants differ *only* in the direction of the update.  ``target_rms = 0.2``
reproduces the Moonshot / Kimi scaling that makes Muon's step size comparable to
AdamW's (Liu et al., 2025).

Spectral transforms ``f`` (``mode``):

* ``power``    f(s) = s ** alpha.  alpha = 1 is normalised SGD-momentum (no change
               of direction); alpha = 0 is exact orthogonalisation (exact Muon,
               the polar factor U V^T); intermediate alpha interpolates; alpha < 0
               inverts the spectrum (alpha = -1 is the "inverted spectrum" of
               Shumaylov et al., 2026, i.e. Freon at c = 1).
* ``ns``       Muon's quintic Newton-Schulz iteration (Jordan et al., 2024), which
               approximately maps every singular value into ~[0.7, 1.2].
* ``random``   f(s) = r,  r ~ Uniform(0, 1) drawn fresh each step: keeps the singular
               vectors, throws the singular values away and replaces them with noise
               (in the spirit of "Kaon", arXiv 2605.11181).
* ``reversed`` f(s_i) = s_{n+1-i}: the same multiset of singular values, but assigned
               in reverse order, so the strongest gradient direction gets the
               smallest step.  An adversarial control.

All optimizers here work on *ensembles*: a parameter of shape (E, m, n) holds E
independent matrices, and ``lr`` / ``weight_decay`` may be per-member tensors (E,).
"""

from __future__ import annotations

from collections import defaultdict

import torch

MODES = ("power", "ns", "random", "reversed")

# Quintic Newton-Schulz coefficients from Keller Jordan's Muon reference implementation.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


# ------------------------------------------------------------------ spectral maths
def newton_schulz(X: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate polar factor of a batch of tall matrices X (b, m, n) with m >= n."""
    a, b, c = _NS_COEFFS
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X.mT @ X  # (b, n, n), the smaller Gram matrix for tall X
        X = a * X + X @ (b * A + c * (A @ A))
    return X


def _gram_svd(X: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Given eigenvectors V of X^T X, return (U, S) with U_i = X v_i / ||X v_i||."""
    XV = X @ V
    S = XV.norm(dim=-2)
    return XV / S.clamp_min(1e-30).unsqueeze(-2), S


def thin_svd(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Thin SVD of a batch of tall matrices X (b, m, n), m >= n, via the Gram matrix.

    cuSOLVER's batched SVD costs ~25 ms per optimizer step for this model's matrices, while a
    batched eigendecomposition of the n x n Gram matrix X^T X = V diag(S^2) V^T costs
    ~1-4 ms.  The eigendecomposition is done in float64 (forming X^T X squares the
    condition number), and U is recovered column-by-column as U_i = X v_i / ||X v_i||, which
    keeps every column unit-norm even when S_i is tiny.  Singular values are returned
    in ascending order.  ``tests/test_optim.py`` checks this against torch.linalg.svd.
    """
    Xd = X.double()
    _, V = torch.linalg.eigh(Xd.mT @ Xd)
    U, S = _gram_svd(Xd, V)
    return U.to(X.dtype), S.to(X.dtype), V.mT.to(X.dtype)


INV_FLOOR = 1e-3  # for alpha < 0, singular values are floored at INV_FLOOR * max(S)


def _spectrum(S: torch.Tensor, mode: str, alpha: float) -> torch.Tensor:
    """f(S) for the SVD-based modes; S is sorted ascending along the last dim.

    For alpha < 0 (the "inverted spectrum" of Shumaylov et al., 2026, is alpha = -1)
    the map s -> s**alpha diverges as s -> 0, so singular values are first floored at
    ``INV_FLOOR`` times the largest one: directions with essentially no gradient
    signal receive at most 1/INV_FLOOR times the weight of the strongest direction.
    """
    if mode == "power":
        if alpha == 0.0:
            return torch.ones_like(S)
        if alpha < 0:
            S = S.clamp_min(INV_FLOOR * S.amax(-1, keepdim=True))
        return S.pow(alpha)
    if mode == "random":
        return torch.rand_like(S)
    if mode == "reversed":
        return S.flip(-1)
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")


def spectral_transform(X: torch.Tensor, mode: str, alpha: float = 0.0, ns_steps: int = 5) -> torch.Tensor:
    """Apply the spectral transform to a batch of tall matrices X (b, m, n), m >= n."""
    if mode == "power" and alpha == 1.0:
        return X
    if mode == "ns":
        return newton_schulz(X, ns_steps)
    U, S, Vh = thin_svd(X)
    return (U * _spectrum(S, mode, alpha).unsqueeze(-2)) @ Vh


def _per_member(x, like: torch.Tensor):
    """Broadcast a float or an (E,) tensor against a parameter of shape (E, ...)."""
    if isinstance(x, torch.Tensor):
        return x.to(like.device, like.dtype).view(-1, *([1] * (like.ndim - 1)))
    return x


# ------------------------------------------------------------------- optimizers
class SpectralMomentum:
    """Momentum + spectral transform for ensembles of 2-D matrices.

    ``params``: tensors of shape (E, m, n) or (m, n) (treated as E = 1).
    ``lr`` / ``weight_decay``: float, or tensor (E,) for a per-member value.
    After each ``step()``, ``last_alignment`` is a tensor (E,) with the cosine
    similarity between the applied direction and the raw momentum update (mean over
    matrices).  It stays on the device, so stepping never forces a host sync.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay=0.0,
        mode: str = "power",
        alpha: float = 0.0,
        ns_steps: int = 5,
        target_rms: float = 0.2,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        self.params = list(params)
        if any(p.ndim not in (2, 3) for p in self.params):
            raise ValueError("SpectralMomentum handles (E, m, n) or (m, n) parameters only")
        self.lr, self.weight_decay = lr, weight_decay
        self.momentum, self.nesterov = momentum, nesterov
        self.mode, self.alpha, self.ns_steps, self.target_rms = mode, alpha, ns_steps, target_rms
        self.buf = [torch.zeros_like(p) for p in self.params]
        self.last_alignment: torch.Tensor | None = None

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @staticmethod
    def _as3d(t: torch.Tensor) -> torch.Tensor:
        return t if t.ndim == 3 else t.unsqueeze(0)

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        P = [self._as3d(p) for p in self.params]
        updates = []
        for p, buf in zip(self.params, self.buf):
            g, b = self._as3d(p.grad), self._as3d(buf)
            b.mul_(self.momentum).add_(g)
            updates.append(g.add(b, alpha=self.momentum) if self.nesterov else b.clone())

        directions = self._directions(updates)
        aligns = []
        for p, u, d in zip(P, updates, directions):
            lr = _per_member(self.lr, p) * lr_scale
            wd = _per_member(self.weight_decay, p)
            d = d * (self.target_rms / (d.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-12))
            num = (d * u).sum(dim=(-2, -1))
            aligns.append(num / (d.norm(dim=(-2, -1)) * u.norm(dim=(-2, -1)) + 1e-12))
            p.mul_(1.0 - lr * wd).sub_(lr * d)
        self.last_alignment = torch.stack(aligns).mean(0)

    def _directions(self, mats: list[torch.Tensor]) -> list[torch.Tensor]:
        """Transform every (E, m, n) update, batching across parameters and members.

        Each matrix is viewed as tall (m >= n).  Newton-Schulz batches identical
        shapes; the SVD-based modes batch by the small dimension n so that all Gram
        matrices go through one batched eigh call (the expensive part).
        """
        if self.mode == "power" and self.alpha == 1.0:
            return mats
        wide = [m.shape[-2] < m.shape[-1] for m in mats]
        tall = [m.mT if w else m for m, w in zip(mats, wide)]
        key = (lambda t: tuple(t.shape[1:])) if self.mode == "ns" else (lambda t: t.shape[-1])
        buckets: dict = defaultdict(list)
        for i, t in enumerate(tall):
            buckets[key(t)].append(i)

        out: list[torch.Tensor | None] = [None] * len(mats)
        for idxs in buckets.values():
            sizes = [tall[i].shape[0] for i in idxs]
            if self.mode == "ns":
                Ds = list(newton_schulz(torch.cat([tall[i] for i in idxs]), self.ns_steps).split(sizes))
            else:
                Xd = [tall[i].double() for i in idxs]
                _, V = torch.linalg.eigh(torch.cat([x.mT @ x for x in Xd]))
                Ds = []
                for x, v in zip(Xd, V.split(sizes)):
                    U, S = _gram_svd(x, v)
                    fS = _spectrum(S, self.mode, self.alpha)
                    Ds.append(((U * fS.unsqueeze(-2)) @ v.mT).to(mats[0].dtype))
            for i, d in zip(idxs, Ds):
                out[i] = d.mT if wide[i] else d
        return out  # type: ignore[return-value]


class AdamW:
    """AdamW (Loshchilov & Hutter, 2019) with optional per-ensemble-member lr / wd.

    Same update as ``torch.optim.AdamW``: decoupled decay ``p <- p (1 - lr wd)``, then
    ``p <- p - lr * m_hat / (sqrt(v_hat) + eps)``.  ``tests/test_optim.py`` checks it
    against ``torch.optim.AdamW``.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.98), eps: float = 1e-8, weight_decay=0.0) -> None:
        self.params = list(params)
        self.lr, self.weight_decay, self.betas, self.eps = lr, weight_decay, betas, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1 - b1**self.t, 1 - b2**self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            lr = _per_member(self.lr, p) * lr_scale
            wd = _per_member(self.weight_decay, p)
            p.mul_(1.0 - lr * wd)
            p.sub_(lr * (m / bc1) / ((v / bc2).sqrt() + self.eps))
