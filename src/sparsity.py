"""Empirically verify that ink-bearing Z-columns are approximately k-sparse.

This is the prerequisite for applying CS / RIP theory. We sample Z-columns
at ink-positive pixel locations, subtract the DC component, and look at the
cumulative energy curve sorted by descending magnitude.
"""
from __future__ import annotations
import json
from pathlib import Path
import argparse
import numpy as np
import yaml

from data import DataConfig, load_segment_arrays


def measure_sparsity(vol: np.ndarray, label: np.ndarray,
                     n_samples: int = 3000, seed: int = 42) -> np.ndarray:
    """Return cumulative-energy curves of shape (N, Z) for N sampled
    ink-positive pixels."""
    rng = np.random.default_rng(seed)
    ink_yx = np.argwhere(label > 0.5)
    if len(ink_yx) > n_samples:
        idx = rng.choice(len(ink_yx), n_samples, replace=False)
        ink_yx = ink_yx[idx]
    Z = vol.shape[0]
    curves = np.zeros((len(ink_yx), Z), dtype=np.float32)
    for i, (y, x) in enumerate(ink_yx):
        col = vol[:, y, x].astype(np.float32)
        col -= col.mean()
        sq = col ** 2
        sq_sorted = np.sort(sq)[::-1]
        denom = sq_sorted.sum() + 1e-12
        curves[i] = np.cumsum(sq_sorted) / denom
    return curves


def find_k_for_energy(mean_curve: np.ndarray, target: float = 0.90) -> int:
    """Smallest k such that the mean cumulative-energy curve exceeds target."""
    above = np.where(mean_curve >= target)[0]
    return int(above[0] + 1) if len(above) else len(mean_curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n_samples", type=int, default=3000)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    dcfg = DataConfig(**cfg["data"])

    print("Loading segment ...")
    vol, label = load_segment_arrays(dcfg)
    print(f"Volume: {vol.shape}, Label: {label.shape}")

    print(f"Sampling {args.n_samples} ink-positive Z-columns ...")
    curves = measure_sparsity(vol, label, n_samples=args.n_samples)
    mean_curve = curves.mean(axis=0)

    k_90 = find_k_for_energy(mean_curve, 0.90)
    k_95 = find_k_for_energy(mean_curve, 0.95)
    print(f"k for 90% energy: {k_90} / {vol.shape[0]}")
    print(f"k for 95% energy: {k_95} / {vol.shape[0]}")

    out_dir = Path(f"results/{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "sparsity_curves.npy", curves)
    with open(out_dir / "sparsity_summary.json", "w") as f:
        json.dump({
            "mean_curve": mean_curve.tolist(),
            "k_90pct_energy": k_90,
            "k_95pct_energy": k_95,
            "z_depth": int(vol.shape[0]),
            "n_samples": int(curves.shape[0]),
        }, f, indent=2)
    print(f"Wrote {out_dir}/sparsity_summary.json")


if __name__ == "__main__":
    main()
