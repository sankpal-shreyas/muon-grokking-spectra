"""Train an ensemble of models (seeds x learning rates x weight decays) in one process.

Example
-------
    python -m grokmuon.train --opt adamw --lrs 1e-3,3e-3 --seeds 0,1,2 --out-dir results/demo
    python -m grokmuon.train --opt spectral --mode power --alpha 0 --lrs 1e-3 --out-dir results/demo

Every command-line flag corresponds to a field of :class:`Config`; list-valued fields
take comma-separated values.  The ensemble contains one member per element of
``seeds x lrs x wds``; each member is an independent model with its own data split
and initialisation (determined by its seed) and writes its own JSON log to
``out_dir/<run name>.json``.

Optimizers
----------
``--opt adamw``     AdamW on every parameter (the baseline).
``--opt spectral``  SpectralMomentum (``--mode`` / ``--alpha``) on the six hidden weight
                    matrices; AdamW on embeddings / unembedding / biases.

The learning rates in ``lrs`` apply to the hidden matrices; ``lr_other`` (fixed across
all variants) applies to the AdamW-trained remainder, so that the only thing that
changes between variants is the update rule of the hidden matrices.

Training is full-batch.  Each JSON log holds the member's config, a columnar history
(one row every ``eval_every`` steps, heavier diagnostics every ``diag_every`` steps)
and a summary from :func:`grokmuon.analysis.grok_summary`.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .analysis import fourier_sparsity, grok_summary, nan_to_none
from .data import make_ensemble_data
from .model import EnsembleTransformer
from .optim import AdamW, SpectralMomentum


@dataclass
class Config:
    # task
    p: int = 97
    op: str = "add"
    train_frac: float = 0.4
    # ensemble axes (one member per element of seeds x lrs x wds)
    seeds: list[int] = field(default_factory=lambda: [0])
    lrs: list[float] = field(default_factory=lambda: [1e-3])
    wds: list[float] = field(default_factory=lambda: [1.0])
    # model
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    # optimizer
    opt: str = "adamw"  # adamw | spectral
    mode: str = "power"  # spectral modes: power | ns | random | reversed
    alpha: float = 0.0
    ns_steps: int = 5
    lr_other: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.98
    momentum: float = 0.95
    nesterov: bool = True
    target_rms: float = 0.2
    # schedule
    max_steps: int = 20000
    warmup: int = 10
    eval_every: int = 50
    diag_every: int = 250
    grok_thr: float = 0.95
    patience: int = 2000  # stop when every member has had val acc >= 0.99 this long (0 = never)
    # io
    out_dir: str = "results/scratch"
    save_model: bool = False
    skip_existing: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def optimizer_tag(self) -> str:
        if self.opt == "adamw":
            return "adamw"
        if self.mode == "power":
            return f"power{self.alpha:g}"
        if self.mode == "ns":
            return f"ns{self.ns_steps}"
        return self.mode

    def members(self) -> list[tuple[int, float, float]]:
        return list(itertools.product(self.seeds, self.lrs, self.wds))

    def run_name(self, seed: int, lr: float, wd: float) -> str:
        return f"{self.op}_f{self.train_frac:g}_{self.optimizer_tag()}_lr{lr:g}_wd{wd:g}_s{seed}"


def build_optimizers(model: EnsembleTransformer, cfg: Config, lr: torch.Tensor, wd: torch.Tensor):
    betas = (cfg.beta1, cfg.beta2)
    other = AdamW(model.other_params(), lr=cfg.lr_other, betas=betas, weight_decay=wd)
    if cfg.opt == "adamw":
        hidden = AdamW(model.hidden_params(), lr=lr, betas=betas, weight_decay=wd)
    elif cfg.opt == "spectral":
        hidden = SpectralMomentum(
            model.hidden_params(), lr=lr, momentum=cfg.momentum, nesterov=cfg.nesterov, weight_decay=wd,
            mode=cfg.mode, alpha=cfg.alpha, ns_steps=cfg.ns_steps, target_rms=cfg.target_rms,
        )
    else:
        raise ValueError(f"unknown optimizer {cfg.opt!r}")
    return hidden, other


@torch.no_grad()
def evaluate(model, split) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-member (loss, accuracy), each a tensor of shape (E,)."""
    logits = model(split.x)
    loss = F.cross_entropy(logits.transpose(1, 2), split.y, reduction="none").mean(1)
    acc = (logits.argmax(-1) == split.y).float().mean(1)
    return loss, acc


@torch.no_grad()
def diagnostics(model, logits, y, p, hidden_opt) -> dict[str, list]:
    """Heavier per-member measurements, each returned as a list of length E."""
    E = logits.shape[0]
    spec = torch.stack([torch.linalg.matrix_norm(w, ord=2) for w in model.hidden_params()], dim=1)  # (E, 6)
    param_norm = torch.sqrt(sum(q.pow(2).flatten(1).sum(1) for q in model.parameters()))
    correct = logits.gather(2, y[..., None]).squeeze(2)
    others = logits.scatter(2, y[..., None], float("-inf")).amax(2)
    per_ex = F.cross_entropy(logits.transpose(1, 2).float(), y, reduction="none")
    align = hidden_opt.last_alignment if isinstance(hidden_opt, SpectralMomentum) else None
    fs = [fourier_sparsity(model.embed[e], p) for e in range(E)]
    # Effective embedding along the OV circuit: tokens a and b reach the readout
    # position only through attention, as embed[a] @ W_V @ W_O.  Hidden matrices that
    # learn faster than the embedding can create Fourier structure here even when the
    # raw embedding stays random.
    ov = torch.bmm(torch.bmm(model.embed, model.W_V), model.W_O)
    fs_ov = [fourier_sparsity(ov[e], p) for e in range(E)]
    return {
        "fourier_topk": [f["topk_frac"] for f in fs],
        "fourier_gini": [f["gini"] for f in fs],
        "fourier_ov_topk": [f["topk_frac"] for f in fs_ov],
        "param_norm": param_norm.tolist(),
        "hidden_spec_mean": spec.mean(1).tolist(),
        "hidden_spec_max": spec.amax(1).tolist(),
        "embed_norm": model.embed.flatten(1).norm(dim=1).tolist(),
        "unembed_norm": model.unembed.flatten(1).norm(dim=1).tolist(),
        # Softmax Collapse (Prieto et al., 2025): float32 per-example loss exactly 0
        "sc_frac": (per_ex == 0).float().mean(1).tolist(),
        "logit_margin": (correct - others).mean(1).tolist(),
        "alignment": align.tolist() if align is not None else [None] * E,
    }


def train(cfg: Config) -> list[dict]:
    members = cfg.members()
    names = [cfg.run_name(*m) for m in members]
    paths = [os.path.join(cfg.out_dir, n + ".json") for n in names]
    if cfg.skip_existing and all(os.path.exists(pth) for pth in paths):
        print(f"skip (all {len(paths)} members exist): {names[0]} ...")
        return []

    dev = cfg.device
    seeds = [m[0] for m in members]
    lr = torch.tensor([m[1] for m in members], device=dev)
    wd = torch.tensor([m[2] for m in members], device=dev)
    E = len(members)

    data = make_ensemble_data(cfg.p, cfg.op, cfg.train_frac, seeds, dev)
    model = EnsembleTransformer(seeds, data.vocab_size, cfg.p, cfg.d_model, cfg.n_heads, cfg.d_mlp).to(dev)
    hidden_opt, other_opt = build_optimizers(model, cfg, lr, wd)

    keys = ["step", "train_loss", "train_acc", "val_loss", "val_acc", "test_loss", "test_acc"]
    hists: list[dict[str, list]] = [{k: [] for k in keys} | {"diag_step": []} for _ in range(E)]
    x, y = data.train.x, data.train.y
    stable_since = torch.full((E,), -1, dtype=torch.long)
    t0 = time.time()

    for step in range(cfg.max_steps + 1):
        logits = model(x)
        per_member_loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)  # (E,)

        if step % cfg.eval_every == 0:
            tr_acc = (logits.argmax(-1) == y).float().mean(1)
            va_loss, va_acc = evaluate(model, data.val)
            te_loss, te_acc = evaluate(model, data.test)
            rows = torch.stack([per_member_loss.detach(), tr_acc, va_loss, va_acc, te_loss, te_acc], 1).tolist()
            for h, r in zip(hists, rows):
                h["step"].append(step)
                for k, v in zip(keys[1:], r):
                    h[k].append(nan_to_none(v))
            if step % cfg.diag_every == 0:
                diag = diagnostics(model, logits.detach(), y, cfg.p, hidden_opt)
                for e, h in enumerate(hists):
                    h["diag_step"].append(step)
                    for k, vals in diag.items():
                        h.setdefault(k, []).append(nan_to_none(vals[e]))

            va = va_acc.cpu()
            stable_since = torch.where(va >= 0.99, torch.where(stable_since < 0, step, stable_since), -1)
            done = (stable_since >= 0) & (step - stable_since >= cfg.patience)
            if cfg.patience and bool(done.all()):
                break
            if not torch.isfinite(per_member_loss).any():
                print("all members diverged; stopping")
                break

        if step == cfg.max_steps:
            break
        hidden_opt.zero_grad()
        other_opt.zero_grad()
        # Sum over members: each member's gradient is that of its own mean loss.
        per_member_loss.sum().backward()
        scale = min(1.0, (step + 1) / max(1, cfg.warmup))
        hidden_opt.step(scale)
        other_opt.step(scale)

    wall = time.time() - t0
    os.makedirs(cfg.out_dir, exist_ok=True)
    results = []
    for e, ((seed, lr_e, wd_e), name, path) in enumerate(zip(members, names, paths)):
        conf = dataclasses.asdict(cfg) | {"seed": seed, "lr": lr_e, "wd": wd_e, "ensemble_size": E}
        for k in ("seeds", "lrs", "wds"):
            conf.pop(k)
        res = {
            "name": name,
            "config": conf,
            "summary": grok_summary(hists[e], cfg.grok_thr) | {"wall_time_s": wall / E},
            "history": hists[e],
        }
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, path)  # atomic: a partially written log never looks finished
        results.append(res)
    if cfg.save_model:
        torch.save({"members": members, "state_dict": model.state_dict(), "config": dataclasses.asdict(cfg)},
                   os.path.join(cfg.out_dir, f"{cfg.op}_f{cfg.train_frac:g}_{cfg.optimizer_tag()}_model.pt"))
    return results


def parse_args(argv=None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        flag = "--" + f.name.replace("_", "-")
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if isinstance(default, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        elif isinstance(default, list):
            elem = type(default[0])
            parser.add_argument(flag, type=lambda s, t=elem: [t(v) for v in s.split(",")], default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return Config(**vars(parser.parse_args(argv)))


def main(argv=None) -> None:
    cfg = parse_args(argv)
    for res in train(cfg):
        s = res["summary"]
        print(f"[{res['name']}] t_fit={s['t_fit']} t_grok={s['t_grok']} sustained={s['t_grok_sustained']} "
              f"final_val={s['final_val_acc']:.3f} final_test={s['final_test_acc']:.3f} steps={s['steps_run']}")


if __name__ == "__main__":
    main()
