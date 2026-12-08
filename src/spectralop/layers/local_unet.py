"""Periodic two-dimensional U-Net for a local field correction.

The encoder uses circular 3x3 convolutions, GELU and average pooling. The decoder
uses nearest upsampling and concatenated encoder skips. Widths double at each
level. Odd axes are padded periodically before pooling and cropped after
upsampling. No normalization or dropout is used.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..utils import _check_integer

__all__ = ["UNet2d"]


def _convolutions(in_channels, out_channels):
    """Build one encoder or decoder stage with periodic spatial boundaries."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3,
            padding=1,
            padding_mode="circular",
            dtype=torch.float32,
        ),
        nn.GELU(),
        nn.Conv2d(
            out_channels,
            out_channels,
            3,
            padding=1,
            padding_mode="circular",
            dtype=torch.float32,
        ),
        nn.GELU(),
    )


class UNet2d(nn.Module):
    """Map a finite float32 BCHW field to the same shape through a local U-Net.

    channels is the input and output width. hidden_channels defaults to channels;
    the encoder uses widths b, 2b, ..., and the bottleneck uses b*2**levels.
    Counts are positive Python integers. Each spatial axis must be at least
    2**levels; arbitrary odd axes above that limit are supported. A final biased
    1x1 convolution restores channels without an output activation.

    Pool 2x2 blocks after adding one periodic right/bottom cell on odd axes.
    Decode by nearest 2x upsampling, cropping to the encoder shape, concatenating
    (upsampled, skip) channels and applying two circular convolutions with GELU.
    Pooling does not guarantee equivariance under arbitrary one-pixel shifts.

    Construction uses PyTorch's current RNG and ordinary Conv2d initialization.
    Forward neither changes the input nor mixes batches. Parameters and inputs
    must share a device and float32 precision. CPU float32 is verified; other
    devices require separate validation. Reconstruct the same settings before
    loading state_dict; fixed configuration is checked as plain extra state.
    """

    def __init__(self, channels, *, hidden_channels=None, levels=2):
        super().__init__()
        _check_integer(channels, "channels")
        if hidden_channels is None:
            hidden_channels = channels
        _check_integer(hidden_channels, "hidden_channels")
        _check_integer(levels, "levels")
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.levels = levels
        widths = [hidden_channels * 2**level for level in range(levels)]
        self.encoders = nn.ModuleList()
        previous = channels
        for width in widths:
            self.encoders.append(_convolutions(previous, width))
            previous = width
        self.bottleneck = _convolutions(previous, previous * 2)
        self.decoders = nn.ModuleList()
        previous *= 2
        for width in reversed(widths):
            self.decoders.append(_convolutions(previous + width, width))
            previous = width
        self.projection = nn.Conv2d(hidden_channels, channels, 1, dtype=torch.float32)

    def get_extra_state(self):
        return {
            "version": 1,
            "channels": self.channels,
            "hidden_channels": self.hidden_channels,
            "levels": self.levels,
        }

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("U-Net checkpoint configuration and version must match")

    def forward(self, x):
        """Encode and decode one field, preserving its spatial shape."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a PyTorch tensor")
        if x.ndim != 4 or any(size == 0 for size in x.shape):
            raise ValueError(
                "x must have nonempty shape (batch, channels, height, width)"
            )
        if x.dtype != torch.float32:
            raise TypeError("x must have float32 dtype")
        if x.shape[1] != self.channels:
            raise ValueError(f"x must have {self.channels} channels")
        if min(x.shape[-2:]) < 2**self.levels:
            raise ValueError(f"x height and width must be at least {2**self.levels}")
        if x.device != self.projection.weight.device:
            raise ValueError("x and U-Net parameters must share a device")
        if self.projection.weight.dtype != torch.float32:
            raise TypeError("U-Net parameters must have float32 dtype")
        if not torch.isfinite(x).all():
            raise ValueError("x values must be finite")
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            height, width = x.shape[-2:]
            if height % 2 or width % 2:
                x = F.pad(x, (0, width % 2, 0, height % 2), mode="circular")
            x = F.avg_pool2d(x, 2)
        x = self.bottleneck(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = x[..., : skip.shape[-2], : skip.shape[-1]]
            x = decoder(torch.cat((x, skip), dim=1))
        result = self.projection(x)
        if not torch.isfinite(result).all():
            raise ValueError("U-Net output values must be finite")
        return result
