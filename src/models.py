"""Three Z-axis aggregation operators + downstream 2D UNet.

The contribution lives here. All three aggregation modules expose:
    forward(x: [B, 1, Z, H, W]) -> [B, C, H, W]
    get_phi() -> Optional[torch.Tensor] of shape (C, Z), or None for non-linear ops

The downstream UNet is identical across variants, so IoU differences are
attributable to the aggregation operator alone.
"""
from __future__ import annotations
from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F


# -------------------- Z-axis aggregation operators --------------------

class _ZBlock(nn.Module):
    """Shared 3D conv (kernel 3 along Z) used by all variants."""
    def __init__(self, in_ch: int = 1, out_ch: int = 64):
        super().__init__()
        self.conv_z = nn.Conv3d(in_ch, out_ch,
                                kernel_size=(3, 1, 1), padding=(1, 0, 0))

    def conv(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_z(x)


class MaxAggregation(_ZBlock):
    """Original baseline: max-pool along Z. Non-linear."""
    def forward(self, x):
        return torch.max(self.conv(x), dim=2).values

    def get_phi(self) -> Optional[torch.Tensor]:
        return None  # not a linear operator


class MeanAggregation(_ZBlock):
    """Mean-pool along Z. Linear, fixed."""
    def forward(self, x):
        return self.conv(x).mean(dim=2)

    def get_phi(self) -> Optional[torch.Tensor]:
        return _materialize_linear_phi(self)


class LearnedLinearAggregation(_ZBlock):
    """Softmax-weighted sum along Z. Linear, learnable convex combination."""
    def __init__(self, in_ch: int = 1, out_ch: int = 64, z_depth: int = 16):
        super().__init__(in_ch, out_ch)
        # Initialize uniform; softmax keeps weights in the simplex.
        self.z_logits = nn.Parameter(torch.zeros(z_depth))

    def forward(self, x):
        y = self.conv(x)                            # [B, C, Z, H, W]
        w = F.softmax(self.z_logits, dim=0)         # convex combination
        w = w.view(1, 1, -1, 1, 1)
        return (y * w).sum(dim=2)                   # [B, C, H, W]

    def get_phi(self) -> Optional[torch.Tensor]:
        return _materialize_linear_phi(self)


@torch.no_grad()
def _materialize_linear_phi(agg: nn.Module) -> torch.Tensor:
    """Numerically extract the linear operator Φ: ℝ^Z -> ℝ^C by passing the
    standard basis vectors {e_z}_{z=1..Z} through the aggregation module.

    Works for any module whose forward is linear in the Z-axis input.
    Returns Φ of shape (C, Z) — the bias is excluded.
    """
    agg.eval()
    device = next(agg.parameters()).device
    # Infer Z and C from the conv weight
    z_depth = _infer_z_depth(agg)
    n_ch = agg.conv_z.out_channels

    e = torch.eye(z_depth, device=device).view(z_depth, 1, z_depth, 1, 1)
    # Pass zero input to capture the bias offset
    zero = torch.zeros(1, 1, z_depth, 1, 1, device=device)
    out_zero = agg(zero).view(n_ch)                 # bias contribution
    out_e = agg(e).view(z_depth, n_ch)              # (z_depth, C) for each basis
    phi = (out_e - out_zero).t().cpu()              # (C, z_depth)
    return phi


def _infer_z_depth(agg: nn.Module) -> int:
    if isinstance(agg, LearnedLinearAggregation):
        return agg.z_logits.numel()
    # Default for Mean / Max: read from the registered hyperparameter.
    # We keep a static attribute when available.
    if hasattr(agg, "_z_depth"):
        return agg._z_depth
    # Last resort: assume 16 (config default). Caller should set explicitly.
    return 16


# -------------------- 2D UNet --------------------

class _DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    def __init__(self, in_ch: int = 64):
        super().__init__()
        self.e1 = _DoubleConv(in_ch, 64)
        self.e2 = _DoubleConv(64, 128)
        self.e3 = _DoubleConv(128, 256)
        self.e4 = _DoubleConv(256, 512)
        self.e5 = _DoubleConv(512, 1024)
        self.u1 = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.d1 = _DoubleConv(1024, 512)
        self.u2 = nn.ConvTranspose2d(512,  256, 2, stride=2); self.d2 = _DoubleConv(512,  256)
        self.u3 = nn.ConvTranspose2d(256,  128, 2, stride=2); self.d3 = _DoubleConv(256,  128)
        self.u4 = nn.ConvTranspose2d(128,  64,  2, stride=2); self.d4 = _DoubleConv(128,  64)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        x4 = self.e4(F.max_pool2d(x3, 2))
        x5 = self.e5(F.max_pool2d(x4, 2))
        x = self.d1(torch.cat([self.u1(x5), x4], dim=1))
        x = self.d2(torch.cat([self.u2(x),  x3], dim=1))
        x = self.d3(torch.cat([self.u3(x),  x2], dim=1))
        x = self.d4(torch.cat([self.u4(x),  x1], dim=1))
        return self.out(x)


# -------------------- Full pipeline --------------------

class InkDetector(nn.Module):
    def __init__(self, aggregation: nn.Module, n_channels: int = 64):
        super().__init__()
        self.agg = aggregation
        self.unet = UNet2D(in_ch=n_channels)

    def forward(self, x):
        return self.unet(self.agg(x))


# -------------------- Factory & init --------------------

VARIANTS = {
    "max":            lambda z, c: MaxAggregation(in_ch=1, out_ch=c),
    "mean":           lambda z, c: MeanAggregation(in_ch=1, out_ch=c),
    "learnedlinear":  lambda z, c: LearnedLinearAggregation(in_ch=1, out_ch=c, z_depth=z),
}


def build_model(variant: str, z_depth: int, n_channels: int) -> InkDetector:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}. Choose from {list(VARIANTS)}")
    agg = VARIANTS[variant](z_depth, n_channels)
    agg._z_depth = z_depth  # stash for Φ extraction
    return InkDetector(agg, n_channels=n_channels)


def init_weights(model: nn.Module):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
