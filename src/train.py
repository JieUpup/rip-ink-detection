"""Train one Z-aggregation variant.

Usage:
    python src/train.py --variant max           --epochs 40 --tag run1
    python src/train.py --variant mean          --epochs 40 --tag run1
    python src/train.py --variant learnedlinear --epochs 40 --tag run1

Each run writes a checkpoint + a JSON history to results/{tag}/{variant}/.
"""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_

from data import DataConfig, load_segment_arrays, VolumetricDataset
from models import build_model, init_weights


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def iou_score(logits: torch.Tensor, target: torch.Tensor,
              threshold: float = 0.5) -> float:
    pred = (torch.sigmoid(logits) > threshold).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return float((inter / (union + 1e-7)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["max", "mean", "learnedlinear"])
    ap.add_argument("--tag", required=True, help="experiment label, e.g. 'run1'")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="resume from results/{tag}/{variant}/last.pt if present")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg["train"]["num_epochs"] = args.epochs

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Data ----
    dcfg = DataConfig(**cfg["data"])
    print("Loading segment ...")
    vol, label = load_segment_arrays(dcfg)
    print(f"Volume: {vol.shape}  Label: {label.shape}")

    train_ds = VolumetricDataset(
        vol, label,
        tile_size=cfg["dataset"]["tile_size"],
        stride=cfg["dataset"]["stride"],
        validation_rect=dcfg.validation_rect,
        valid=False,
        min_ink_fraction=cfg["dataset"]["min_ink_fraction"],
    )
    valid_ds = VolumetricDataset(
        vol, label,
        tile_size=cfg["dataset"]["tile_size"],
        stride=cfg["dataset"]["stride"],
        validation_rect=dcfg.validation_rect,
        valid=True,
    )
    print(f"Train tiles: {len(train_ds)}  Valid tiles: {len(valid_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                              shuffle=True, num_workers=cfg["train"]["num_workers"],
                              pin_memory=True, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=cfg["train"]["batch_size"],
                              shuffle=False, num_workers=cfg["train"]["num_workers"],
                              pin_memory=True)

    # ---- Model ----
    set_seed(cfg["train"]["seed"])  # reset so all variants share init RNG
    model = build_model(args.variant, dcfg.z_depth, cfg["model"]["n_channels"]).to(device)
    init_weights(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Variant: {args.variant}   Params: {n_params/1e6:.2f}M")

    criterion = nn.BCEWithLogitsLoss().to(device)
    optimizer = AdamW(model.parameters(), lr=cfg["train"]["lr"],
                      weight_decay=cfg["train"]["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["train"]["num_epochs"])
    scaler = GradScaler()

    out_dir = Path(f"results/{args.tag}/{args.variant}")
    out_dir.mkdir(parents=True, exist_ok=True)

    history = {"epoch": [], "train_loss": [], "val_iou": []}
    start_epoch = 0
    ckpt_path = out_dir / "last.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        history = ck["history"]
        print(f"Resumed from epoch {start_epoch}")

    # ---- Train ----
    grad_clip = cfg["train"]["grad_clip"]
    log_every = cfg["train"]["log_every"]
    best_iou = max(history["val_iou"]) if history["val_iou"] else 0.0

    for epoch in range(start_epoch, cfg["train"]["num_epochs"]):
        model.train()
        t0 = time.time()
        running = 0.0
        for tiles, labels, _ in train_loader:
            tiles, labels = tiles.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type):
                out = model(tiles)
                loss = criterion(out, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer); scaler.update()
            running += loss.item()
        scheduler.step()
        train_loss = running / max(len(train_loader), 1)

        is_log_epoch = ((epoch + 1) % log_every == 0
                        or epoch == cfg["train"]["num_epochs"] - 1)
        if is_log_epoch:
            model.eval()
            ious = []
            with torch.no_grad():
                for tiles, labels, _ in valid_loader:
                    tiles, labels = tiles.to(device), labels.to(device)
                    with autocast(device_type=device.type):
                        out = model(tiles)
                    ious.append(iou_score(out, labels))
            val_iou = float(np.mean(ious)) if ious else 0.0
            history["epoch"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["val_iou"].append(val_iou)
            dt = time.time() - t0
            print(f"  epoch {epoch+1:3d}  loss={train_loss:.4f}  "
                  f"val_IoU={val_iou:.4f}  [{dt:.1f}s]")

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "history": history,
                "variant": args.variant,
                "config": cfg,
            }, ckpt_path)

            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(model.state_dict(), out_dir / "best.pt")

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nDone. Best val IoU: {best_iou:.4f}")
    print(f"Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
