"""Generate Fig 1 of the poster: schematic of the three Z-aggregation operators.

Each panel shows: 16-dim Z-vector (input bars) -> operator -> scalar output.
- Max:           bar heights vary, only the tallest survives (highlighted).
- Mean:          all bars equal weight 1/Z, fixed weights shown above.
- LearnedLinear: softmax weights concentrated near the recto surface,
                 emulating what we expect the learned model to do.

This is a *schematic* — the weights for LearnedLinear are illustrative,
not the actual learned values. Replace with real values after training if
you want a "before/after" figure.

Usage:
    python src/fig1_operators.py --out results/figures/
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

mpl.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})

# Palette matches plot.py
COLOR = {
    "max":           "#D85A30",
    "mean":          "#185FA5",
    "learnedlinear": "#0F6E56",
}
NEUTRAL  = "#888780"
NEUTRAL2 = "#D3D1C7"
TEXT_DK  = "#2C2C2A"

Z_DEPTH = 16
RECTO   = 7  # central slice index (0-indexed; z=32 corresponds to ~idx 7 in our [26,42) range -> 32-26=6)


# ----------------------- Synthetic Z-vector (shared across panels) -----------------------

def synthetic_z_vector(seed: int = 0):
    """A plausible Z-vector for an ink-bearing pixel: peak near recto,
    decaying away. Adds mild noise so it doesn't look fake."""
    rng = np.random.default_rng(seed)
    z = np.arange(Z_DEPTH)
    signal = np.exp(-((z - RECTO) ** 2) / 4.0)      # gaussian peak near recto
    noise = 0.08 * rng.standard_normal(Z_DEPTH)
    x = signal + noise
    x = np.clip(x, 0.02, None)                       # nonneg for cleaner bars
    return x


# ----------------------- Per-operator drawing helpers -----------------------

def draw_input_bars(ax, x: np.ndarray, highlight=None,
                    weights=None, weight_color=None):
    """Draw 16 vertical bars for the Z-vector, optionally with weight indicators
    above. `highlight` (int idx) draws an outline around that bar.

    weights: array of 16 floats. If provided, draws a faint colored
    bar above each input bar with height ∝ weight.
    """
    z_pos = np.arange(Z_DEPTH)
    # Input bars
    bars = ax.bar(z_pos, x, width=0.7, color=NEUTRAL2,
                  edgecolor=NEUTRAL, linewidth=0.5, zorder=2)
    if highlight is not None:
        bars[highlight].set_color(COLOR["max"])
        bars[highlight].set_edgecolor(COLOR["max"])
        bars[highlight].set_zorder(3)

    # Weight indicators above the bars (on the LEFT side of the panel)
    if weights is not None:
        w_norm = weights / max(weights.max(), 1e-9)
        for i, w in enumerate(w_norm):
            ax.add_patch(Rectangle(
                (i - 0.35, 1.30), 0.7, 0.20 * w,
                facecolor=weight_color, edgecolor='none', alpha=0.85))
        # Place label on the LEFT to avoid overlap with the right-side formula box
        ax.text(-0.5, 1.40, "weights $w_d$",
                ha='left', va='center', fontsize=10,
                color=weight_color, fontweight='bold')

    ax.set_xticks([0, RECTO, Z_DEPTH - 1])
    ax.set_xticklabels(['z=26', 'z=32 (recto)', 'z=41'], fontsize=9)
    ax.set_yticks([])
    ax.set_xlim(-1.5, Z_DEPTH)
    # Keep all three panels the same height so they read as a uniform comparison
    ax.set_ylim(0, 1.75)
    ax.tick_params(bottom=False)
    ax.spines['bottom'].set_visible(False)


def draw_output_box(ax, value: float, label_text: str, color: str,
                    x_pos: float = Z_DEPTH + 1.5):
    """Draw the scalar output (1 bar) to the right of the input bars."""
    ax.add_patch(Rectangle((x_pos, 0), 0.9, value,
                            facecolor=color, edgecolor=color, linewidth=1.0))
    # Place value label BELOW the bar so it doesn't collide with the formula box
    ax.text(x_pos + 0.45, -0.08, label_text,
            ha='center', va='top', fontsize=11, color=color, fontweight='bold')
    ax.set_xlim(-1.5, x_pos + 3.0)


def draw_arrow(ax, label: str, color: str):
    """Big arrow + operator label between inputs and output."""
    arr = FancyArrowPatch((Z_DEPTH - 0.3, 0.55), (Z_DEPTH + 1.2, 0.55),
                          arrowstyle='-|>', mutation_scale=18,
                          color=color, lw=2)
    ax.add_patch(arr)
    ax.text(Z_DEPTH + 0.4, 0.78, label,
            ha='center', va='bottom', fontsize=11, color=color,
            fontweight='bold')


# ----------------------- Three panels -----------------------

def panel_max(ax, x):
    peak = int(np.argmax(x))
    draw_input_bars(ax, x, highlight=peak)
    draw_arrow(ax, r'$\max_d$', COLOR["max"])
    draw_output_box(ax, x[peak], f"{x[peak]:.2f}", COLOR["max"])
    ax.set_title("(A) Max  —  non-linear baseline",
                 fontsize=13, color=COLOR["max"], pad=10, loc='left')
    ax.text(0.99, 0.05,
            r"$z = \max_d \, \phi(x)_d$" + "\n" +
            "RIP: proxy only",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, color=TEXT_DK,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor=COLOR["max"], linewidth=0.5))


def panel_mean(ax, x):
    w = np.ones(Z_DEPTH) / Z_DEPTH
    draw_input_bars(ax, x, weights=w, weight_color=COLOR["mean"])
    draw_arrow(ax, r'$\frac{1}{D}\sum_d$', COLOR["mean"])
    out = x.mean()
    draw_output_box(ax, out, f"{out:.2f}", COLOR["mean"])
    ax.set_title("(B) Mean  —  fixed linear",
                 fontsize=13, color=COLOR["mean"], pad=10, loc='left')
    ax.text(0.99, 0.05,
            r"$z = \frac{1}{D}\sum_d \phi(x)_d$" + "\n" +
            r"RIP: $\hat\delta_k$ analytic",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, color=TEXT_DK,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor=COLOR["mean"], linewidth=0.5))


def panel_learnedlinear(ax, x):
    # Illustrative softmax weights peaked at recto
    z = np.arange(Z_DEPTH)
    logits = -((z - RECTO) ** 2) / 4.0
    w = np.exp(logits) / np.exp(logits).sum()
    draw_input_bars(ax, x, weights=w, weight_color=COLOR["learnedlinear"])
    draw_arrow(ax, r'$\sum_d w_d \cdot$', COLOR["learnedlinear"])
    out = float(np.sum(w * x))
    draw_output_box(ax, out, f"{out:.2f}", COLOR["learnedlinear"])
    ax.set_title("(C) LearnedLinear  —  learned linear",
                 fontsize=13, color=COLOR["learnedlinear"], pad=10, loc='left')
    ax.text(0.99, 0.05,
            r"$z = \sum_d w_d\,\phi(x)_d$" + "\n" +
            r"RIP: $\hat\delta_k$ analytic",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, color=TEXT_DK,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor=COLOR["learnedlinear"], linewidth=0.5))


# ----------------------- Main -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures",
                    help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    x = synthetic_z_vector(seed=args.seed)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8.2))
    panel_max(axes[0], x)
    panel_mean(axes[1], x)
    panel_learnedlinear(axes[2], x)

    # Shared y-label
    fig.text(0.015, 0.5, "μCT intensity along Z  (recto-centered window)",
             rotation=90, ha='center', va='center',
             fontsize=11, color=TEXT_DK)

    fig.suptitle(
        "Fig. 1  Three Z-axis aggregation operators compared in this work",
        fontsize=14, y=0.995, color=TEXT_DK, fontweight='bold')

    plt.tight_layout(rect=[0.03, 0, 1, 0.97])

    for ext in ("pdf", "png"):
        path = out_dir / f"fig1_operators.{ext}"
        fig.savefig(path)
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
