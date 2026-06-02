"""Render poster figures from the JSON outputs of analyze.py / sparsity.py.

Outputs go to results/{tag}/figures/ as both PDF (for poster) and PNG (preview).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# Poster-ready style — large fonts, clean lines
mpl.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Same palette used in the poster skeleton (poster-friendly, color-blind safe)
COLOR = {
    "max":           "#D85A30",
    "mean":          "#185FA5",
    "learnedlinear": "#0F6E56",
}
LABEL = {
    "max":           "Max (baseline)",
    "mean":          "Mean",
    "learnedlinear": "LearnedLinear",
}


def fig_sparsity(tag: str, out_dir: Path):
    summary = json.load(open(f"results/{tag}/sparsity_summary.json"))
    curve = np.array(summary["mean_curve"])
    Z = summary["z_depth"]
    k90 = summary["k_90pct_energy"]

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(range(1, Z + 1), curve, marker='o', color="#2C2C2A", lw=2)
    ax.axhline(0.90, ls='--', color='gray', alpha=0.7, label='90% energy')
    ax.axvline(k90, ls='--', color="#A32D2D", alpha=0.7, label=f'k = {k90}')
    ax.set_xlabel('Number of top components (k)')
    ax.set_ylabel('Cumulative fraction of energy')
    ax.set_title('Ink-bearing Z-columns are k-sparse')
    ax.legend(); ax.grid(alpha=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_sparsity.{ext}")
    plt.close(fig)


def fig_delta_curves(tag: str, out_dir: Path):
    res = json.load(open(f"results/{tag}/rip_results.json"))
    fig, ax = plt.subplots(figsize=(6, 4))
    for variant, data in res["variants"].items():
        marker = 's' if data["is_proxy"] else 'o'
        ls = '--' if data["is_proxy"] else '-'
        ax.plot(data["k"], data["delta"],
                marker=marker, linestyle=ls,
                color=COLOR[variant], label=LABEL[variant], lw=2, ms=8)
    ax.set_xlabel('Sparsity level k')
    ax.set_ylabel(r'$\hat\delta_k$  (smaller = better RIP)')
    ax.set_title('RIP constant vs sparsity level')
    ax.legend(); ax.grid(alpha=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_delta_curves.{ext}")
    plt.close(fig)


def fig_delta_vs_iou(tag: str, out_dir: Path):
    res = json.load(open(f"results/{tag}/rip_results.json"))
    k_main = res["config"]["k_for_main_result"]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for variant, data in res["variants"].items():
        if data.get("best_iou") is None:
            continue
        idx = data["k"].index(k_main)
        ax.scatter(data["delta"][idx], data["best_iou"],
                   s=200, color=COLOR[variant], label=LABEL[variant],
                   edgecolors='black', linewidths=0.5, zorder=3)
        ax.annotate(LABEL[variant],
                    (data["delta"][idx], data["best_iou"]),
                    xytext=(10, 6), textcoords='offset points', fontsize=11)

    title = f'RIP predicts ink-detection performance'
    if "pearson" in res:
        title += f"\nPearson r = {res['pearson']['r']:.3f}, " \
                 f"p = {res['pearson']['p']:.3f}"
    ax.set_xlabel(rf'$\hat\delta_{{k={k_main}}}$')
    ax.set_ylabel('Validation IoU')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_delta_vs_iou.{ext}")
    plt.close(fig)


def fig_predictions(tag: str, out_dir: Path):
    pred_dir = Path(f"results/{tag}/predictions")
    if not pred_dir.exists():
        print("[skip] predictions/ not found — run evaluate.py first")
        return
    gt = np.load(pred_dir / "ground_truth.npy")

    # Use the validation rectangle from the config
    import yaml
    cfg = yaml.safe_load(open("configs/default.yaml"))
    y0, y1, x0, x1 = cfg["data"]["validation_rect"]

    variants = ["max", "mean", "learnedlinear"]
    available = [v for v in variants if (pred_dir / f"pred_{v}.npy").exists()]

    fig, axes = plt.subplots(1, 1 + len(available),
                              figsize=(4 * (1 + len(available)), 4))
    axes[0].imshow(gt[y0:y1, x0:x1], cmap='gray')
    axes[0].set_title('Ground truth'); axes[0].axis('off')
    for ax, v in zip(axes[1:], available):
        pred = np.load(pred_dir / f"pred_{v}.npy")
        ax.imshow(pred[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=1)
        ax.set_title(LABEL[v]); ax.axis('off')
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_predictions.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    out_dir = Path(f"results/{args.tag}/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    if Path(f"results/{args.tag}/sparsity_summary.json").exists():
        fig_sparsity(args.tag, out_dir)
        print(f"fig_sparsity -> {out_dir}")
    if Path(f"results/{args.tag}/rip_results.json").exists():
        fig_delta_curves(args.tag, out_dir)
        fig_delta_vs_iou(args.tag, out_dir)
        print(f"fig_delta_curves, fig_delta_vs_iou -> {out_dir}")
    fig_predictions(args.tag, out_dir)


if __name__ == "__main__":
    main()
