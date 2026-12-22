"""Correctness checks for the spectral transforms and the optimizer.

Run with:  python -m pytest tests -q   (or  python tests/test_optim.py)
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grokmuon.data import make_data  # noqa: E402
from grokmuon.optim import SpectralMomentum, spectral_transform, thin_svd  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _rand(b=3, m=96, n=40, cond=1e3):
    """Random tall matrices with a controlled spread of singular values."""
    U, _ = torch.linalg.qr(torch.randn(b, m, n, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(b, n, n, dtype=torch.float64))
    S = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), n, dtype=torch.float64).expand(b, n)
    return ((U * S.unsqueeze(-2)) @ V.mT).float().to(DEV)


def test_thin_svd_matches_torch():
    X = _rand()
    U, S, Vh = thin_svd(X)
    assert torch.allclose(S.sort(-1).values, torch.linalg.svdvals(X.double()).float().sort(-1).values, rtol=1e-4, atol=1e-6)
    assert torch.allclose((U * S.unsqueeze(-2)) @ Vh, X, atol=1e-5)


def test_power_alpha0_is_polar_factor():
    X = _rand()
    D = spectral_transform(X, "power", 0.0)
    eye = torch.eye(X.shape[-1], device=DEV)
    assert (D.mT @ D - eye).abs().max() < 1e-3
    # polar factor = argmax_{O orthogonal} <O, X>; compare with float64 SVD reference
    U, _, Vh = torch.linalg.svd(X.double(), full_matrices=False)
    assert torch.allclose(D.double(), U @ Vh, atol=1e-3)


def test_power_interpolates_and_alpha1_is_identity():
    X = _rand(cond=10)
    assert torch.equal(spectral_transform(X, "power", 1.0), X)
    S = torch.linalg.svdvals(X.double())
    S_half = torch.linalg.svdvals(spectral_transform(X, "power", 0.5).double())
    assert torch.allclose(S_half, S.sqrt(), rtol=1e-3)


def test_negative_alpha_inverts_spectrum():
    X = _rand(cond=10)  # condition number below 1/INV_FLOOR, so no flooring happens
    S = torch.linalg.svdvals(X.double())
    S_inv = torch.linalg.svdvals(spectral_transform(X, "power", -1.0).double())
    assert torch.allclose(S_inv.sort(-1).values, (1 / S).sort(-1).values, rtol=1e-3)
    Y = _rand(cond=1e6)  # extreme spread: flooring caps the amplification at 1/INV_FLOOR
    s = torch.linalg.svdvals(spectral_transform(Y, "power", -1.0).double())
    assert (s.amax(-1) / s.amin(-1)).max() <= 1e3 * 1.01


def test_reversed_and_random_keep_singular_vectors():
    X = _rand(cond=10)
    S = torch.linalg.svdvals(X.double())
    R = spectral_transform(X, "reversed")
    assert torch.allclose(torch.linalg.svdvals(R.double()), S, rtol=1e-3)
    # reversed spectrum anti-aligns with the input: <R, X> is smaller than <X, X>
    assert (R * X).sum() < (X * X).sum()
    Z = spectral_transform(X, "random")
    assert torch.linalg.svdvals(Z.double()).max() <= 1.0 + 1e-3


def test_newton_schulz_range():
    X = _rand(cond=100)
    s = torch.linalg.svdvals(spectral_transform(X, "ns").double())
    assert s.min() > 0.6 and s.max() < 1.25


def test_update_rms_is_fixed():
    """Every mode applies an update of the same RMS (lr * target_rms)."""
    for mode, alpha in [("power", 1.0), ("power", 0.0), ("power", 0.5), ("ns", 0.0), ("random", 0.0), ("reversed", 0.0)]:
        W = torch.nn.Parameter(torch.randn(64, 32, device=DEV))
        W.grad = torch.randn_like(W)
        before = W.detach().clone()
        opt = SpectralMomentum([W], lr=0.1, mode=mode, alpha=alpha, target_rms=0.2, weight_decay=0.0)
        opt.step()
        rms = ((W.detach() - before) / 0.1).pow(2).mean().sqrt().item()
        assert abs(rms - 0.2) < 1e-3, (mode, alpha, rms)


def _reference_forward(model, x, e):
    """Plain full-sequence transformer for member e (no last-position shortcut)."""
    import math

    import torch.nn.functional as F

    P = {n: p[e] for n, p in model.named_parameters()}
    B, T = x.shape
    H, dh = model.n_heads, model.d_head
    h = P["embed"][x] + P["pos"][:T]
    q = (h @ P["W_Q"]).view(B, T, H, dh).transpose(1, 2)
    k = (h @ P["W_K"]).view(B, T, H, dh).transpose(1, 2)
    v = (h @ P["W_V"]).view(B, T, H, dh).transpose(1, 2)
    att = torch.softmax(q @ k.mT / math.sqrt(dh), -1) @ v
    h = h + att.transpose(1, 2).reshape(B, T, -1) @ P["W_O"]
    h = h + F.relu(h @ P["W_in"] + P["b_in"]) @ P["W_out"] + P["b_out"]
    return h[:, -1] @ P["unembed"]


def test_ensemble_model_matches_reference_and_single_member():
    from grokmuon.model import EnsembleTransformer

    torch.manual_seed(0)
    x = torch.randint(0, 23, (2, 50, 3))
    x[..., 2] = 23
    ens = EnsembleTransformer([3, 7], 24, 23, d_model=32, n_heads=4, d_mlp=64).double()
    out = ens(x)
    for e in range(2):
        assert torch.allclose(out[e], _reference_forward(ens, x[e], e), atol=1e-10)
    single = EnsembleTransformer([7], 24, 23, d_model=32, n_heads=4, d_mlp=64).double()
    assert torch.allclose(single(x[1:2])[0], out[1], atol=1e-10)  # same seed -> same init


def test_adamw_matches_torch():
    from grokmuon.optim import AdamW

    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(3, 5, 4, dtype=torch.float64))
    b = torch.nn.Parameter(a.detach().clone())
    impl = AdamW([a], lr=torch.tensor([1e-2, 1e-2, 1e-2]), betas=(0.9, 0.98), weight_decay=torch.tensor([1.0] * 3))
    ref = torch.optim.AdamW([b], lr=1e-2, betas=(0.9, 0.98), weight_decay=1.0)
    for _ in range(5):
        g = torch.randn_like(a)
        a.grad, b.grad = g.clone(), g.clone()
        impl.step()
        ref.step()
    assert torch.allclose(a, b, atol=1e-12)


def test_spectral_ensemble_members_are_independent():
    """Transforming a batch of members equals transforming each member separately."""
    for mode, alpha in [("power", 0.0), ("power", 0.5), ("ns", 0.0), ("reversed", 0.0)]:
        Ws = [torch.nn.Parameter(torch.randn(3, 16, 40, device=DEV)) for _ in range(2)]
        grads = [torch.randn_like(W) for W in Ws]
        lr = torch.tensor([0.1, 0.2, 0.3], device=DEV)
        batched = [W.detach().clone() for W in Ws]
        for W, g in zip(Ws, grads):
            W.grad = g
        SpectralMomentum(Ws, lr=lr, mode=mode, alpha=alpha, weight_decay=0.5).step()
        for e in range(3):
            singles = [torch.nn.Parameter(b[e].clone()) for b in batched]
            for s, g in zip(singles, grads):
                s.grad = g[e].clone()
            SpectralMomentum(singles, lr=lr[e].item(), mode=mode, alpha=alpha, weight_decay=0.5).step()
            for W, s in zip(Ws, singles):
                assert torch.allclose(W[e], s, atol=1e-5), (mode, alpha, e)


def test_data_splits_are_disjoint_and_complete():
    d = make_data(p=23, op="div", train_frac=0.4, seed=1)
    rows = torch.cat([d.train.x, d.val.x, d.test.x])
    assert len(rows) == 23 * 22
    assert len({tuple(r.tolist()) for r in rows}) == len(rows)
    a, b, y = d.train.x[:, 0], d.train.x[:, 1], d.train.y
    assert torch.all((y * b) % 23 == a)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
