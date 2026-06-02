"""Monte Carlo estimator for the RIP constant δ̂_k.

For a linear operator Φ ∈ ℝ^{C × Z}:
    δ_k = sup_{‖x‖₀ ≤ k, ‖x‖₂ = 1} | ‖Φx‖² − 1 |   (after gain-normalization)

For a non-linear operator (Max), we report a *proxy*: pass random k-sparse
inputs through the actual module and apply the same max-deviation formula.

In both cases we normalize ratios by their mean so the result is insensitive
to a global gain factor of Φ — only the geometry of sparse-signal preservation
matters.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import torch


def sample_k_sparse(k: int, z_dim: int, n_samples: int,
                    rng: np.random.Generator) -> np.ndarray:
    """N samples of unit-norm k-sparse vectors in ℝ^{z_dim}."""
    X = np.zeros((n_samples, z_dim), dtype=np.float32)
    for i in range(n_samples):
        support = rng.choice(z_dim, size=k, replace=False)
        vals = rng.standard_normal(k).astype(np.float32)
        X[i, support] = vals
        norm = np.linalg.norm(X[i]) + 1e-12
        X[i] /= norm
    return X


def delta_k_linear(phi: np.ndarray, k: int,
                   n_samples: int = 10000,
                   rng: Optional[np.random.Generator] = None) -> float:
    """δ̂_k for a linear Φ: max relative deviation of ‖Φx‖² from its mean
    across random unit-norm k-sparse vectors.

    Args:
        phi: (C, Z) numpy array.
        k:   sparsity level.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    X = sample_k_sparse(k, phi.shape[1], n_samples, rng)
    Y = X @ phi.T                                       # (N, C)
    ratios = (Y ** 2).sum(axis=1) / ((X ** 2).sum(axis=1) + 1e-12)
    ratios = ratios / (ratios.mean() + 1e-12)
    return float(np.max(np.abs(ratios - 1.0)))


@torch.no_grad()
def delta_k_nonlinear_proxy(agg_module: torch.nn.Module, k: int,
                            z_dim: int,
                            n_samples: int = 2000,
                            rng: Optional[np.random.Generator] = None,
                            device: str = "cuda") -> float:
    """Proxy δ̂_k for a non-linear aggregation module (e.g. Max).

    NOT a formal RIP constant. We report it under the same sampling
    distribution as the linear case so the *relative ordering* across
    variants is meaningful.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    X = sample_k_sparse(k, z_dim, n_samples, rng)
    ratios = np.zeros(n_samples, dtype=np.float32)
    agg_module.eval()
    for i in range(n_samples):
        x = torch.from_numpy(X[i]).view(1, 1, z_dim, 1, 1).to(device)
        out = agg_module(x).squeeze()                   # (C,)
        ratios[i] = float((out ** 2).sum().item()) / (float((X[i] ** 2).sum()) + 1e-12)
    ratios = ratios / (ratios.mean() + 1e-12)
    return float(np.max(np.abs(ratios - 1.0)))


def compute_delta_curve(model, variant: str, k_range, z_dim: int,
                        n_samples_linear: int, n_samples_nonlinear: int,
                        seed: int = 42, device: str = "cuda"):
    """Return {'k': [...], 'delta': [...]} for a trained model."""
    deltas = []
    phi = model.agg.get_phi()
    for k in k_range:
        rng = np.random.default_rng(seed + k)
        if phi is not None:
            d = delta_k_linear(phi.numpy(), k, n_samples_linear, rng)
        else:
            d = delta_k_nonlinear_proxy(model.agg, k, z_dim,
                                        n_samples_nonlinear, rng, device)
        deltas.append(d)
    return {"k": list(k_range), "delta": deltas, "variant": variant,
            "is_proxy": phi is None}
