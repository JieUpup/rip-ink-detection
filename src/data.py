"""Vesuvius segment loader and tile-based volumetric dataset.

Inklabel loading is done directly from a local PNG file (the vesuvius
package's heuristic URL is correct, but its download path is broken in
the current API version, so we sidestep it).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class DataConfig:
    segment_id: int
    z_start: int
    z_depth: int
    crop_y: Tuple[int, int]
    crop_x: Tuple[int, int]
    validation_rect: Tuple[int, int, int, int]


def _fetch_with_retry(fn, what, max_attempts=8):
    delay = 5.0
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            is_429 = "429" in msg or "Too Many Requests" in msg
            if attempt == max_attempts or not is_429:
                raise
            print(f"  [{what}] 429 throttled (attempt {attempt}/{max_attempts}), sleeping {delay:.0f}s ...", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120.0)


def _load_inklabel_local(segment_id: int) -> np.ndarray:
    """Load the PNG ink-label from the local data/ folder."""
    candidates = [
        Path(f"data/{segment_id}_inklabels.png"),
        Path(f"../data/{segment_id}_inklabels.png"),
    ]
    for p in candidates:
        if p.exists():
            from PIL import Image
            arr = np.array(Image.open(p))
            # PIL may give (H, W) grayscale or (H, W, C); keep first channel
            if arr.ndim == 3:
                arr = arr[..., 0]
            return arr
    raise FileNotFoundError(
        f"Ink label not found. Download it with:\n"
        f"  wget -O data/{segment_id}_inklabels.png "
        f"https://dl.ash2txt.org/other/dev/scrolls/1/segments/54keV_7.91um/"
        f"{segment_id}_inklabels.png"
    )


def load_segment_arrays(cfg: DataConfig):
    from vesuvius import Volume
    seg = Volume(type="segment", scroll_id=1, segment_id=cfg.segment_id,
                 energy=54, resolution=7.91)
    y0, y1 = cfg.crop_y
    x0, x1 = cfg.crop_x
    z0 = cfg.z_start
    z1 = z0 + cfg.z_depth

    print(f"  Fetching volume [z={z0}:{z1}, y={y0}:{y1}, x={x0}:{x1}] ...", flush=True)
    vol = _fetch_with_retry(
        lambda: np.asarray(seg[z0:z1, y0:y1, x0:x1, 0]).astype(np.float32),
        what="volume",
    )
    print(f"  Volume OK: {vol.shape}", flush=True)

    print("  Loading ink labels from local PNG ...", flush=True)
    label_full = _load_inklabel_local(cfg.segment_id).astype(np.float32) / 255.0
    label = label_full[y0:y1, x0:x1]
    print(f"  Label OK: {label.shape}  nonzero fraction: {(label > 0.5).mean():.4f}", flush=True)
    return vol, label


class VolumetricDataset(Dataset):
    def __init__(self, volume, label, tile_size, stride,
                 validation_rect, valid=False, min_ink_fraction=0.05):
        self.vol = volume
        self.label = label
        self.tile_size = tile_size
        y0, y1, x0, x1 = validation_rect

        self.tiles = []
        _, H, W = volume.shape
        for y in range(0, H - tile_size + 1, stride):
            for x in range(0, W - tile_size + 1, stride):
                in_val = (y >= y0 and y + tile_size <= y1
                          and x >= x0 and x + tile_size <= x1)
                if valid:
                    if in_val:
                        self.tiles.append((y, x))
                else:
                    outside = (y + tile_size <= y0 or y >= y1
                               or x + tile_size <= x0 or x >= x1)
                    if outside:
                        lbl = label[y:y+tile_size, x:x+tile_size]
                        if lbl.mean() > min_ink_fraction:
                            self.tiles.append((y, x))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        y, x = self.tiles[idx]
        t = self.tile_size
        tile = self.vol[:, y:y+t, x:x+t]
        lbl  = self.label[y:y+t, x:x+t]
        tile = torch.from_numpy(tile).float().unsqueeze(0)
        lbl  = torch.from_numpy(lbl).float().unsqueeze(0)
        return tile, lbl, torch.tensor([y, x], dtype=torch.long)
