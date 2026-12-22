"""grokmuon: which part of Muon's update accelerates grokking?

Modules
-------
data      modular-arithmetic datasets with train / val / test splits
model     one-layer transformer (Nanda et al., 2023 style, no LayerNorm)
optim     SpectralMomentum: a family of matrix optimizers U diag(f(S)) V^T
analysis  Fourier sparsity, softmax-collapse rate, grokking-time metrics
train     single training run -> JSON log
sweeps    named experiment grids used in the report
"""
