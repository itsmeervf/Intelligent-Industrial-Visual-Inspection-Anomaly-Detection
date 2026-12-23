"""U-Net architectures and the SSIM map used by the reconstruction autoencoder."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            _norm(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            _norm(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    """U-Net for supervised defect segmentation. Outputs raw logits."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32, depth: int = 4) -> None:
        super().__init__()
        chs = [base * (2**i) for i in range(depth + 1)]
        self.inc = ConvBlock(in_channels, chs[0])
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([Up(chs[i + 1], chs[i], chs[i]) for i in reversed(range(depth))])
        self.outc = nn.Conv2d(chs[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        x = self.inc(x)
        for down in self.downs:
            skips.append(x)
            x = down(x)
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.outc(x)


class UpNoSkip(nn.Module):
    """Decoder block without skip concatenation (bottleneck autoencoder)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(x)


class UNetAutoencoder(nn.Module):
    """U-Net shaped reconstruction network trained on defect-free images only.

    With ``skip=False`` the decoder is a pure bottleneck (no skip connections): the input has to pass
    through the compressed representation, so defects cannot be copied through and reconstruct worse
    than normal texture (the standard self-supervised anomaly-detection design).
    """

    def __init__(self, in_channels: int = 3, base: int = 32, depth: int = 4, skip: bool = True) -> None:
        super().__init__()
        self.skip = bool(skip)
        chs = [base * (2**i) for i in range(depth + 1)]
        self.inc = ConvBlock(in_channels, chs[0])
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(depth)])
        if self.skip:
            self.ups = nn.ModuleList([Up(chs[i + 1], chs[i], chs[i]) for i in reversed(range(depth))])
        else:
            self.ups = nn.ModuleList([UpNoSkip(chs[i + 1], chs[i]) for i in reversed(range(depth))])
        self.outc = nn.Conv2d(chs[0], in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        x = self.inc(x)
        for down in self.downs:
            skips.append(x)
            x = down(x)
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return torch.sigmoid(self.outc(x))


# --------------------------------------------------------------------------- #
# SSIM (structural similarity) — differentiable map for anomaly localisation
# --------------------------------------------------------------------------- #

def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    return window


def ssim_map(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM between two [0, 1] image batches. Returns (B, 1, H, W) in [-1, 1]."""
    if x.shape[1] != 3 and x.shape[1] < 1:
        raise ValueError("expected at least one channel")
    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    def filt(t: torch.Tensor) -> torch.Tensor:
        t = F.pad(t, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(t, window, groups=channels)

    mu_x, mu_y = filt(x), filt(y)
    sigma_x = filt(x * x) - mu_x * mu_x
    sigma_y = filt(y * y) - mu_y * mu_y
    sigma_xy = filt(x * y) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return ssim.mean(dim=1, keepdim=True).clamp(-1.0, 1.0)


def ssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 1.0 - ssim_map(x, y).mean()


def reconstruction_anomaly_map(
    x: torch.Tensor, recon: torch.Tensor, ssim_weight: float = 0.6, window_size: int = 11, sigma: float = 1.5
) -> torch.Tensor:
    """Raw anomaly map (B, H, W) from an input batch and its reconstruction.

    ``ssim_weight`` mixes the structural dissimilarity ``(1 - SSIM) / 2`` with
    the per-pixel L1 residual. SSIM catches texture / structural defects,
    the residual catches localised intensity changes.
    """
    x = x.float()
    recon = recon.float()
    struct = (1.0 - ssim_map(x, recon, window_size=window_size, sigma=sigma)) / 2.0
    resid = (x - recon).abs().mean(dim=1, keepdim=True)
    raw = ssim_weight * struct.clamp(0.0, 1.0) + (1.0 - ssim_weight) * resid
    return raw[:, 0]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
