"""Add a periodic two-dimensional U-Net to a spectral operator.

For hidden field v, spectral layer K, pointwise linear map W and local U-Net U,
the modified U update is GELU(W(v) + K(v) + U(v - K(v))). Each layer has its
own parameters. The IU update is v + delta*GELU(W(v) + K(v) + U(v - K(v)));
all iterations reuse one K, W and U. These are equations 10--14 of
https://arxiv.org/html/2305.10215. "Implicit" names the recurrent architecture;
forward evaluation performs no nonlinear solve. The learned spectral residual
v-K(v) need not be a high-pass field, and recurrence does not ensure stability.

The local branch is an explicit 2D adaptation: circular 3x3 convolutions,
GELU, average pooling, nearest upsampling and concatenated encoder skips.
Widths double at each level. Odd axes are padded periodically before pooling
and cropped after upsampling. No normalization or dropout is used. The paper's
3D turbulence results do not establish accuracy for these 2D model variants.
"""

from copy import deepcopy
import math
from numbers import Real

from neuralop.layers.spectral_convolution import SpectralConv
import torch
from torch import nn
from torch.nn import functional as F

from ..utils import _check_integer
from ..layers.local_unet import UNet2d
from .backbone import _Operator2d
from .lagrangian import _LagrangianOperator2d
from ..layers.sno_convolution import SNOConv2d

__all__ = ["with_unet"]


class _UNetBlocks(nn.Module):
    """Apply U or IU hidden updates through neuralop's block-call interface."""

    def __init__(self, core, *, variant, channels, levels, iterations, delta):
        super().__init__()
        self.convs = core.fno_blocks.convs
        self.fno_skips = core.fno_blocks.fno_skips
        self.unets = nn.ModuleList(
            UNet2d(core.hidden_channels, hidden_channels=channels, levels=levels)
            for _ in range(len(self.convs))
        )
        self.variant = variant
        self.delta = delta
        self.n_layers = core.n_layers if variant == "u" else iterations
        self._n_modes = tuple(core.n_modes)
        self._configuration = {
            "version": 1,
            "variant": variant,
            "n_layers": self.n_layers,
            "delta": delta,
            "hidden_channels": core.hidden_channels,
            "unet_channels": channels,
            "unet_levels": levels,
            "n_modes": self._n_modes,
            "spectral_layer": "sno" if isinstance(self.convs[0], SNOConv2d) else "fno",
        }

    @property
    def n_modes(self):
        return self._n_modes

    @n_modes.setter
    def n_modes(self, value):
        if tuple(value) != self._n_modes:
            raise ValueError("enhanced block n_modes must remain fixed")

    def get_extra_state(self):
        return dict(self._configuration)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(
                "U-Net block checkpoint configuration and version must match"
            )

    def forward(self, x, index=0, output_shape=None):
        if output_shape is not None:
            raise ValueError("U-Net blocks do not resize the output grid")
        _check_integer(index, "index", minimum=0)
        if index >= self.n_layers:
            raise ValueError(f"index must be less than {self.n_layers}")
        layer = index if self.variant == "u" else 0
        spectral = self.convs[layer](x)
        local = self.unets[layer](x - spectral)
        update = F.gelu(self.fno_skips[layer](x) + spectral + local)
        if self.variant == "iu":
            update = x + self.delta * update
        if not torch.isfinite(update).all():
            raise ValueError("U-Net block output values must be finite")
        return update


def with_unet(
    model,
    *,
    variant="u",
    unet_channels=None,
    unet_levels=2,
    iterations=None,
    delta=None,
):
    """Return an independent U- or IU-enhanced FNO, SNO, LSNO or LFNO.

    Accept models made by the spectralop builders, with native SpectralConv or
    SNOConv2d layers. Deep-copy weights and buffers; do not mutate the source or
    share parameter storage. Keep lifting, projection, coordinates and spectral
    and linear skip weights. Replace hidden normalization and channel MLPs with
    the U/IU equations. For Lagrangian models change only core.fno_blocks;
    predictor, transport and residual-channel selection remain unchanged.

    variant="u" keeps the source depth, with independent K, W and U per layer.
    iterations and delta must be None. variant="iu" requires a one-layer source
    spectral/correction core and an explicit positive integer iterations;
    transport predictor depth is unchanged. It reuses that one K, W and U
    at every step. delta defaults to 1/iterations; an explicit value must be a
    finite positive real representable in float32. Requiring one source layer
    avoids discarding learned layers silently. GELU applies on every step.

    unet_channels defaults to the core's hidden width; unet_levels defaults to
    two. Both are positive Python integers. Reference grids are checked against
    2**unet_levels at construction; runtime grids are checked in forward.
    Existing even-height and reference-or-finer model restrictions still apply.

    Call before creating an optimizer: the result has independent parameters and
    a changed hidden update. Preserve train/eval mode, dtype and device; require
    float32 real and complex64 Fourier state on one device. New U-Net weights
    consume the current RNG without seeding it. The Lagrangian zero final
    projection remains zero, initially blocking gradients to earlier correction
    weights until it learns. This function does not activate that projection.

    Reconstruct the same base and enhancement settings before loading state.
    Enhanced block configuration is checked, including iterations and delta.
    Standalone models retain native construction metadata for the BASE model;
    native factory reconstruction does not restore the enhancement. Use trusted
    torch.load(weights_only=False) for that native state and pass a mapping copy
    to load_state_dict. Nested Lagrangian state uses plain configuration and
    supports weights_only=True. Loading is not transactional. Repeated conversion
    is rejected. CPU float32 is verified; no training or stability guarantee is
    inferred from a successful forward pass.
    """
    if not isinstance(model, (_Operator2d, _LagrangianOperator2d)):
        raise TypeError("model must be a spectralop FNO, SNO, LSNO or LFNO")
    core = model.core if isinstance(model, _LagrangianOperator2d) else model
    if isinstance(core.fno_blocks, _UNetBlocks):
        raise ValueError("model already has U-Net blocks")
    if not isinstance(variant, str):
        raise TypeError("variant must be 'u' or 'iu'")
    if variant not in ("u", "iu"):
        raise ValueError("variant must be 'u' or 'iu'")
    if unet_channels is None:
        unet_channels = core.hidden_channels
    _check_integer(unet_channels, "unet_channels")
    _check_integer(unet_levels, "unet_levels")
    if variant == "u":
        if iterations is not None or delta is not None:
            raise ValueError("iterations and delta are only used with variant='iu'")
    else:
        if core.n_layers != 1:
            raise ValueError("variant='iu' requires a source with n_layers=1")
        _check_integer(iterations, "iterations")
        if delta is None:
            delta = 1 / iterations
        if isinstance(delta, bool) or not isinstance(delta, Real):
            raise TypeError("delta must be a positive real number")
        try:
            delta = float(delta)
        except OverflowError as error:
            raise ValueError("delta must be positive and finite in float32") from error
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be finite and positive")
        represented = torch.tensor(delta, dtype=torch.float32)
        if not torch.isfinite(represented) or represented <= 0:
            raise ValueError("delta must be positive and finite in float32")
    for conv in core.fno_blocks.convs:
        if not isinstance(conv, (SpectralConv, SNOConv2d)):
            raise TypeError("model must use native Fourier or SNO spectral layers")
        if isinstance(conv, SNOConv2d) and min(conv.size) < 2**unet_levels:
            raise ValueError("model size must be at least 2**unet_levels on each axis")
    if isinstance(model, _LagrangianOperator2d) and min(model.size) < 2**unet_levels:
        raise ValueError("model size must be at least 2**unet_levels on each axis")
    tensors = list(model.parameters()) + list(model.buffers())
    device = tensors[0].device
    for value in tensors:
        if (
            value.is_floating_point()
            and value.dtype != torch.float32
            or value.is_complex()
            and value.dtype != torch.complex64
        ):
            raise TypeError("model must have float32 real and complex64 Fourier state")
        if value.device != device:
            raise ValueError("model parameters and buffers must share a device")
    result = deepcopy(model)
    target = result.core if isinstance(result, _LagrangianOperator2d) else result
    blocks = _UNetBlocks(
        target,
        variant=variant,
        channels=unet_channels,
        levels=unet_levels,
        iterations=iterations,
        delta=delta,
    )
    blocks.to(device=device)
    blocks.train(target.training)
    target.fno_blocks = blocks
    target.n_layers = blocks.n_layers
    return result
