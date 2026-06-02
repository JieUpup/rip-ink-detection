"""Compute δ̂_k curves for all trained variants and emit a JSON summary.

Reads checkpoints from results/{tag}/{variant}/best.pt and writes
    results/{tag}/rip_results.json
ready for plot.py.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml

from models import build_model
from rip import compute_delta_curve


def load_model_for_analysis(variant, ckpt_path, z_depth, n_channels, device):
    model = build_model(variant, z_depth, n_channels).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variants", nargs="+",
                    default=["max", "mean", "learnedlinear"])
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_depth = cfg["data"]["z_depth"]
    n_channels = cfg["model"]["n_channels"]

    results = {"variants": {}, "config": cfg["rip"]}
    for variant in args.variants:
        ckpt = Path(f"results/{args.tag}/{variant}/best.pt")
        history_path = Path(f"results/{args.tag}/{variant}/history.json")
        if not ckpt.exists():
            print(f"[skip] {ckpt} not found")
            continue

        model = load_model_for_analysis(variant, ckpt, z_depth, n_channels, device)
        curve = compute_delta_curve(
            model, variant,
            k_range=cfg["rip"]["k_range"],
            z_dim=z_depth,
            n_samples_linear=cfg["rip"]["n_samples_linear"],
            n_samples_nonlinear=cfg["rip"]["n_samples_nonlinear"],
            seed=cfg["train"]["seed"],
            device=str(device),
        )

        final_iou = None
        if history_path.exists():
            with open(history_path) as f:
                hist = json.load(f)
            if hist["val_iou"]:
                final_iou = float(max(hist["val_iou"]))

        results["variants"][variant] = {
            **curve,
            "best_iou": final_iou,
        }
        print(f"{variant:14s}  is_proxy={curve['is_proxy']}  "
              f"δ̂_k=3={curve['delta'][cfg['rip']['k_range'].index(3)]:.3f}  "
              f"best_IoU={final_iou}")

    # Pearson correlation at the chosen k
    k_main = cfg["rip"]["k_for_main_result"]
    xs, ys, names = [], [], []
    for v, r in results["variants"].items():
        if r.get("best_iou") is None:
            continue
        idx = r["k"].index(k_main)
        xs.append(r["delta"][idx]); ys.append(r["best_iou"]); names.append(v)

    if len(xs) >= 2:
        from scipy.stats import pearsonr
        r_val, p_val = pearsonr(xs, ys)
        results["pearson"] = {"k": k_main, "r": float(r_val), "p": float(p_val),
                              "points": list(zip(names, xs, ys))}
        print(f"\nPearson r({k_main}) = {r_val:.3f}, p = {p_val:.3f}")

    out_path = Path(f"results/{args.tag}/rip_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
