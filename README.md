# What makes Muon grok faster? Orthogonalisation vs. spectral shape

NYU Deep Learning (Fall 2026), Project 3: open-ended research project.
Shreyas Sankpal (individual project). The report is in [`report/main.pdf`](report/main.pdf).

Muon updates each weight matrix with the polar factor `U Vᵀ` of its momentum, setting every
singular value of the update to 1. Muon is known to make small transformers *grok* modular
arithmetic sooner than AdamW does, and recent work credits orthogonalisation for that
(Wang, 2026). Another line of work argues that the flat spectrum is not special, because random
or inverted spectra train GPT-2 just as well (Shumaylov et al., 2026). **This repository tests
which spectral shapes actually speed up grokking.** It uses a one-parameter family of
optimizers, `D = U diag(S^α) Vᵀ`, in which α = 1 is the raw gradient direction, α = 0 is exact
Muon and α = −1 is the inverted spectrum. Random-spectrum and reversed-spectrum controls are
added. Every update is rescaled to the same RMS, so the variants differ only in direction.

![Spectral exponent sweep](figures/alpha_sweep.png)

## Main findings

1. **A flat spectrum speeds up grokking, but its exact shape doesn't matter.** Exact
   orthogonalisation (α = 0) first reaches 95% test accuracy **4.1× sooner** than tuned AdamW.
   A *random* spectrum, which is flat only in expectation, is **5.1× faster**. Normalised SGD
   with momentum (α = 1) is no faster than AdamW.
2. **Spectra that tie the step size inversely to gradient strength hurt.** α = −0.5 groks
   1.7× *slower* than AdamW. The inverted spectrum (α = −1) and the reversed spectrum leave the
   update almost orthogonal to the gradient (cosine < 0.01), and they fail to generalise. This
   contradicts Shumaylov et al.'s GPT-2 result for this setting.
3. **Mechanism: flat updates learn all Fourier frequencies at once.** With weight decay 1,
   every optimiser that groks builds single-frequency MLP neurons (Nanda et al., 2023), but the
   number of frequencies differs. AdamW uses about 3 frequencies,
   while exact Muon and the random spectrum use **all 48**. As a result they generalise almost
   as soon as they fit the training set (a 60–150-step delay against 750 for AdamW), and with
   a 2.4× lower spectral norm.
4. **Spectral optimisers grok without weight decay; AdamW does not within 15k steps.** The
   ranking of the optimisers is the same at 30% and 50% training data and on subtraction,
   multiplication and division.
5. **The speed has a price.** The flat-spectrum solutions end at 99.6–99.8% rather than 100%,
   and Muon's practical Newton–Schulz iteration plateaus at 97.6%.

### Study 1: spectral shape

Modular addition mod 97, 40% training data. Each row is one optimizer at its own tuned
learning rate and weight decay, run on 5 fresh seeds and scored on the held-out test split. The
speed-up is the geometric mean of the paired ratios of AdamW's first-crossing step to the
optimizer's, with a 95% confidence interval.

| Hidden-matrix optimizer | lr | wd | Time-averaged test acc. | First step at 95% test acc. | Speed-up vs AdamW | Fourier frequencies used |
|---|---|---|---|---|---|---|
| AdamW (baseline) | 1e-2 | 1 | 0.940 ± 0.028 | 850 ± 283 | 1 | 2.9 |
| α = 1 (normalised SGD-M) | 1e-2 | 1 | 0.943 ± 0.028 | 790 ± 319 | 1.1 [0.9, 1.4] | 4.0 |
| α = 0.5 | 3e-2 | 0.1 | 0.959 ± 0.006 | 580 ± 91 | 1.4 [1.1, 1.9] | 6.9 |
| α = 0.25 | 1e-1 | 1 | 0.968 ± 0.002 | 660 ± 42 | 1.2 [0.8, 1.9] | 9.0 |
| **α = 0 (exact Muon)** | 1e-1 | 1 | **0.989 ± 0.000** | **200 ± 0** | **4.1 [2.8, 6.0]** | **47.9** |
| Muon (Newton–Schulz, 5 steps) | 1e-1 | 0.1 | 0.963 ± 0.004 | 460 ± 114 | 1.8 [1.3, 2.6] | none* |
| **random spectrum** | 1e-1 | 1 | **0.987 ± 0.000** | **160 ± 22** | **5.1 [3.5, 7.5]** | **47.4** |
| α = −0.5 | 3e-1 | 0.1 | 0.953 ± 0.003 | 1420 ± 205 | 0.6 [0.3, 1.0] (slower) | none* |
| α = −1 (inverted) | 3e-2 | 0.1 | 0.484 ± 0.087 | 3 of 5 runs reach 95% | n/a | none* |
| reversed spectrum | 1e-1 | 0.1 | 0.341 ± 0.007 | no run reaches 95% | n/a | none* |

\* Fewer than half of the MLP neurons are single-frequency. The full table, including α = 0.75,
is in `results/summary/main.csv` and in the report.

![Fourier analysis](figures/fourier.png)

### Other results

* **Weight decay × data** (`figures/wd_frac.png`): with no weight decay, AdamW never reaches 95%
  test accuracy within 15k steps (final accuracy 9% at 30% data, 77% at 50%). Exact Muon gets
  there in 850 / 200 steps and the random spectrum in 900 / 250.
* **Other operations** (`figures/tasks.png`): on subtraction, multiplication and division, exact
  Muon first reaches 95% after 200–400 steps and AdamW after 700–1450. The ranking of the
  optimizers is unchanged.
* **Stability over 30k steps** (`figures/stability.png`): at the tuned learning rate, the
  validation accuracy of exact Muon never falls below 97% after grokking and AdamW's dips to
  59–81%. At 3× the tuned rate every optimizer becomes fragile: AdamW collapses repeatedly, exact
  Muon oscillates, and NS-5 does not train at all.
* **Tuning** (`figures/lr_sensitivity.png`): AdamW's best learning rate lies inside the grid. The
  flat-spectrum optimizers saturate near the ceiling at the largest rates. One step beyond the
  grid (lr = 0.3) makes all of them worse except α = −0.5, which is therefore evaluated at 0.3
  (see `results/edge`).

## Repository layout

```
grokmuon/            the library
  data.py            modular-arithmetic datasets with seeded train / val / test splits
  model.py           one-layer transformer, batched as an ensemble of independent models
  optim.py           SpectralMomentum (power / Newton-Schulz / random / reversed) and AdamW
  analysis.py        Fourier sparsity, grokking-time and stability metrics
  train.py           trains one ensemble (seeds x lrs x wds) and writes one JSON per run
  sweeps.py          the experiment grids used in the report
  results.py         loads JSON logs into pandas
  plots.py           report figures
scripts/
  run_all.sh         the whole pipeline: tune -> select -> studies -> figures
  run_sweep.py       runs a named sweep (resumable: finished runs are skipped)
  select_lr.py       picks each optimizer's (lr, wd) on the validation split
  make_figures.py    all figures and summary tables from results/
  fourier_analysis.py  neuron-level Fourier analysis of the saved final models
  make_tables.py     LaTeX tables of the report
  build_notebook.py  regenerates notebooks/analysis.ipynb
tests/test_optim.py  correctness tests (SVD, optimizers, model equivalence, data splits)
notebooks/analysis.ipynb   executed notebook walking through the results
results/             JSON logs of every run (config, per-step history, summary)
figures/             figures used in the report
report/              LaTeX source and PDF of the report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # choose the build for your CUDA driver
pip install -r requirements.txt
python tests/test_optim.py                          # 11 correctness tests, under 1 minute (or: python -m pytest tests -q)
```

Tested with Python 3.12 and torch 2.14.1+cu130 on a single laptop RTX 5080 (16 GB). Everything
also runs on CPU, only much more slowly.

## Reproducing the results

```bash
# 1. tune lr x wd for every optimizer on tuning seeds {0, 1} (validation split)
python scripts/run_sweep.py tune --workers 2
python scripts/select_lr.py                 # -> results/tune/best_lr.json

# 2. the studies, on fresh seeds and the held-out test split
python scripts/run_sweep.py main wd_frac tasks long --workers 2

# 3. figures and tables (figures/, results/summary/, report/table_main.tex)
python scripts/make_figures.py
python scripts/make_tables.py

# optional: robustness check one step beyond the learning-rate grid
python scripts/run_sweep.py edge
```

Or run everything with `bash scripts/run_all.sh`. The full pipeline (473 runs) takes about 5.5
hours on one laptop RTX 5080.

`python scripts/run_sweep.py <sweep> --dry-run` prints every training command. A single
configuration can be trained directly, for example exact Muon (α = 0) on three seeds:

```bash
python -m grokmuon.train --opt spectral --mode power --alpha 0 --lrs 0.01 --wds 1 \
    --seeds 0,1,2 --out-dir results/demo
```

All runs of one configuration (seeds × learning rates × weight decays) are trained as one
batched ensemble. Members share no parameters or data, but they share GPU kernels, which makes
a sweep almost as cheap as a single run. Each run writes `results/<sweep>/<run>.json` with its
config, a history (accuracy and loss every 50 steps, diagnostics every 250 steps) and a summary
(first-crossing and sustained grokking steps, post-grokking drops).

## Method in brief

| | |
|---|---|
| Task | `a ∘ b mod 97`, ∘ ∈ {+, −, ×, ÷}; tokens `[a, b, =]`, label read at the last position |
| Splits | fraction *f* (default 0.4) of all pairs for training; the rest split evenly into validation (tuning only) and test (all reported numbers) |
| Model | one layer, d_model = 128, 4 heads, ReLU MLP of width 512, no LayerNorm (Nanda et al., 2023); 222,592 parameters |
| Hidden matrices | W_Q, W_K, W_V, W_O, W_in, W_out: the update rule under study |
| Everything else | embeddings, unembedding and biases use AdamW(β = (0.9, 0.98), lr 1e-3) in every variant |
| Update | Nesterov momentum 0.95, then `D = U f(S) Vᵀ`, rescaled to RMS 0.2, decoupled weight decay |
| Training | full batch, 10 steps of warm-up, 10k steps (15k for the weight-decay study, 30k for the stability study) |
| Tuning | lr ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} × wd ∈ {1, 0.1} per optimizer (plus lr 0.3 where 0.1 was best), on 2 tuning seeds, choosing the highest time-averaged validation accuracy |
| Evaluation | 5 fresh seeds (3 in the secondary studies); a seed fixes both the initialisation and the data split, so comparisons are paired |
| Metrics | time-averaged test accuracy (area under the curve); first-crossing and sustained (never falls back below) 95% accuracy; Fourier sparsity of the embedding and of the OV circuit; spectral norms; logit margin; softmax-collapse rate; alignment between update and gradient |

Spectral maps `f`: `power` (s^α, with s floored at 1e-3·max s for α < 0), `ns` (Muon's quintic
Newton–Schulz, 5 iterations), `random` (fresh U(0, 1) values each step) and `reversed` (the
singular values assigned in reverse order).

## Author

**Shreyas Sankpal**: individual project (code implementation and testing, experiment design and
analysis, verification of the results, report).

## Acknowledgements

This project was built with substantial help from Claude Code (Anthropic), an AI coding
assistant, which wrote most of the code and helped design the experiments. I reviewed the code
and analysis and ran the tests in `tests/`. The reference papers are listed in the report: Power et al.
(2022), Nanda et al. (2023), Prieto et al. (2025), Jordan et al. (2024), Liu et al. (2025),
Tveit et al. (2025), Wang (2026), Janati et al. (2026) and Shumaylov et al. (2026).
