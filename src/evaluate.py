"""Stitched validation predictions for trained checkpoints."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.amp import autocast

from data import DataConfig, load_segment_arrays, VolumetricDataset
from models import build_model


@torch.no_grad()
def predict_full_roi(model, loader, label_shape, tile_size, device):
    """Stitch tile predictions back into a full-size map (mean over overlaps)."""
    pred = np.zeros(label_shape, dtype=np.float32)
    count = np.zeros(label_shape, dtype=np.float32)
    model.eval()
    for tiles, _, corners in loader:
        tiles = tiles.to(device)
        with autocast(device_type=device.type):
            out = model(tiles)
        probs = torch.sigmoid(out).cpu().numpy()
        corners = corners.cpu().numpy()
        for i in range(corners.shape[0]):
            y, x = corners[i]
            pred[y:y+tile_size, x:x+tile_size] += probs[i, 0]
            count[y:y+tile_size, x:x+tile_size] += 1
    count[count == 0] = 1
    return pred / count


def load_model(variant: str, ckpt_path: Path, z_depth: int, n_channels: int, device):
    model = build_model(variant, z_depth, n_channels).to(device)
    state = torch.load(ckpt_path, map_location=device)
    # Accept either bare state_dict (best.pt) or full ckpt dict (last.pt)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variants", nargs="+",
                    default=["max", "mean", "learnedlinear"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--which", choices=["best", "last"], default="best")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    dcfg = DataConfig(**cfg["data"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vol, label = load_segment_arrays(dcfg)
    valid_ds = VolumetricDataset(
        vol, label,
        tile_size=cfg["dataset"]["tile_size"],
        stride=cfg["dataset"]["stride"],
        validation_rect=dcfg.validation_rect,
        valid=True,
    )
    loader = DataLoader(valid_ds, batch_size=cfg["train"]["batch_size"],
                        shuffle=False, num_workers=cfg["train"]["num_workers"])

    out_dir = Path(f"results/{args.tag}/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always save ground truth for downstream plotting
    np.save(out_dir / "ground_truth.npy", label)

    for variant in args.variants:
        ckpt = Path(f"results/{args.tag}/{variant}/{args.which}.pt")
        if not ckpt.exists():
            print(f"[skip] {ckpt} not found")
            continue
        model = load_model(variant, ckpt, dcfg.z_depth,
                           cfg["model"]["n_channels"], device)
        pred = predict_full_roi(model, loader, label.shape,
                                cfg["dataset"]["tile_size"], device)
        np.save(out_dir / f"pred_{variant}.npy", pred)
        print(f"saved {out_dir}/pred_{variant}.npy")


if __name__ == "__main__":
    main()
