"""SNO spectral channel mixing with a fixed training-reference frequency basis.

On the full unshifted rFFT grid of a periodic unit domain, use the fixed basis
Q_m = (P_m, P_m*delta_log_radius, P_m*delta_angle, i*P_m*direction),
where P_m is a squared log-radius shearlet window. The layer learns four real
input-to-output channel matrices per band:

    K_io(k) = sum_m sum_b Q_mb(k) * weight_mbio
    y_o = irfft2(sum_i K_io * rfft2(x_i), s=(height, width)).

Both transforms use norm="forward". The first spatial frequency is ky and the
last is kx. The reference grid uses every sampled frequency. On a finer even
grid, retain only |ky|<reference_height/2 and kx<reference_width/2, setting the
remaining spectral output to zero. Integer frequencies have the same physical
meaning on the same periodic domain. Reference Nyquist lines are excluded on
transfer because their real-grid aliasing differs on a finer grid. Basis
statistics, retained bands and learned weights remain those of the reference
grid. No bias, scale gates or coordinate warp is used.
The basis need not satisfy conjugate symmetry on the zero/Nyquist columns.
irfft2 applies the real projection there: K_eff(ky) equals the average of
K(ky) and conjugate(K(-ky)); imaginary values at self-paired bins disappear.
This behavior is part of the layer, not a claim of individual real filters.

The reference grid may be rectangular, odd or even. Transfer requires even
reference and runtime axes, with neither runtime axis coarser than its reference.
The output always has the input's spatial shape; no input interpolation occurs.
CPU float32 is verified; other devices need separate validation.
"""

import math

from neuralop.layers.base_spectral_conv import BaseSpectralConv
import torch
from torch import nn

from ..utils import _check_integer, _check_resolution
from .shearlet_bank import _resolve_shears, _validate_size, build_shearlet_bank

__all__ = ["SNOConv2d"]


def _multiply_reference_modes(spectrum, multiplier, reference_size):
    """Mix shared signed modes and leave untrained finer-grid frequencies zero."""
    height, width = reference_size
    output = spectrum.new_zeros(
        spectrum.shape[0], multiplier.shape[1], *spectrum.shape[-2:]
    )
    columns = width // 2
    rows = height // 2
    output[:, :, :rows, :columns] = torch.einsum(
        "bihw,iohw->bohw", spectrum[:, :, :rows, :columns],
        multiplier[:, :, :rows, :columns],
    )
    negative_rows = rows - 1
    if negative_rows:
        output[:, :, -negative_rows:, :columns] = torch.einsum(
            "bihw,iohw->bohw", spectrum[:, :, -negative_rows:, :columns],
            multiplier[:, :, -negative_rows:, :columns],
        )
    return output


def _check_backend_options(
    resolution_scaling_factor,
    max_n_modes,
    fno_block_precision,
    rank,
    fixed_rank_modes,
    implementation,
    separable,
    factorization,
    decomposition_kwargs,
    complex_data,
    bias,
):
    """Accept dense real layers whose output resolution equals their input."""
    if resolution_scaling_factor is not None:
        raise ValueError(
            "resolution_scaling_factor must be None; resizing is unsupported"
        )
    if max_n_modes is not None:
        raise ValueError("max_n_modes must be None; the complete fixed grid is used")
    if fno_block_precision != "full":
        raise ValueError("fno_block_precision must be 'full'")
    if isinstance(rank, bool) or not isinstance(rank, (int, float)) or rank != 1:
        raise ValueError("rank must be 1.0 for dense SNO weights")
    if fixed_rank_modes is not False:
        raise ValueError("fixed_rank_modes must be False")
    if implementation not in ("factorized", "reconstructed"):
        raise ValueError("implementation must be 'factorized' or 'reconstructed'")
    if separable is not False:
        raise ValueError("separable must be False; all channels are mixed")
    if factorization is not None:
        raise ValueError("factorization must be None; SNO weights are dense")
    if decomposition_kwargs is not None and (
        not isinstance(decomposition_kwargs, dict) or decomposition_kwargs
    ):
        raise ValueError("decomposition_kwargs must be None or an empty dictionary")
    if complex_data is not False:
        raise ValueError("complex_data must be False; the spatial input is real")
    if bias is not False:
        raise ValueError("bias must be False; the SNO spectral layer has no bias")


class SNOConv2d(BaseSpectralConv):
    """Learn an SNO multiplier relative to one training grid.

    ``size=(height, width)`` fixes the reference grid. ``shears`` specifies the
    positive shear count at each directional radial level; an empty tuple uses
    one full-band window. Omission uses (1,1,2,2,4,4) up to size 128 on both axes,
    and (1,1,2,2,4,4,8) otherwise. Exactly empty windows are pruned before their
    statistics are computed. Each retained band has four real matrices stored
    as ``weight[bands, 4, in_channels, out_channels]``.

    ``n_modes`` must equal size in full-spectrum counts. Its writable property
    accepts that same pair only; it does not silently change learned bands. Forward
    accepts a nonempty float32 BCHW tensor on the layer's device, either on size
    or on a finer even grid with even reference axes. On transfer, keep signed
    modes strictly below each reference Nyquist frequency and retain the
    reference basis statistics. Coarser grids are rejected. An optional
    output_shape must equal the input shape. The skip transform preserves its tensor
    and allows any positive channel count, since neuralop projects skip channels
    before calling it.

    Weights are initialized on CPU in float32 with standard deviation
    1/(2*in_channels), consuming the current PyTorch RNG without reseeding.
    This preserves the square-channel initialization and extends its input
    scaling to unequal channel counts. Bank construction consumes no RNG.

    Real and imaginary basis components are persistent float32 buffers. Keeping
    them separate prevents a real dtype conversion from discarding imaginary
    data. Use float32 parameters and move the entire module together. State
    dictionaries include the reference size and shear schedule; loading a different
    configuration raises even when parameter shapes happen to agree. Load only
    compatible checkpoints; a failed load is not transactional.

    The explicit backend options accept only the dense reference-grid profile.
    With factorization=None, both neuralop implementation labels denote the
    same dense contraction; rank=1 and empty decomposition settings are the
    required compatibility values. Other precisions and output resizing are rejected.
    Evaluation on a finer grid neither replaces weights nor changes buffers.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes: tuple[int, int] | list[int],
        *,
        size: tuple[int, int] | list[int],
        shears: tuple[int, ...] | list[int] | None = None,
        resolution_scaling_factor=None,
        max_n_modes=None,
        fno_block_precision="full",
        rank=1.0,
        fixed_rank_modes=False,
        implementation="factorized",
        separable=False,
        factorization=None,
        decomposition_kwargs=None,
        complex_data=False,
        bias=False,
    ):
        super().__init__()
        _check_integer(in_channels, "in_channels")
        _check_integer(out_channels, "out_channels")
        self.size = _validate_size(size)
        self.shears = _resolve_shears(self.size, shears)
        self.n_modes = n_modes
        _check_backend_options(
            resolution_scaling_factor,
            max_n_modes,
            fno_block_precision,
            rank,
            fixed_rank_modes,
            implementation,
            separable,
            factorization,
            decomposition_kwargs,
            complex_data,
            bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        bank = build_shearlet_bank(self.size, self.shears)
        self.register_buffer("basis_real", bank.basis.real.contiguous())
        self.register_buffer("basis_imag", bank.basis.imag.contiguous())
        self.weight = nn.Parameter(
            torch.randn(
                len(bank.windows),
                4,
                in_channels,
                out_channels,
                dtype=torch.float32,
                device="cpu",
            )
            / (in_channels * math.sqrt(4))
        )

    @property
    def n_modes(self):
        """Return the immutable full-spectrum reference-grid counts."""
        return self.size

    @n_modes.setter
    def n_modes(self, value):
        modes = _validate_size(value, label="n_modes")
        if modes != self.size:
            raise ValueError(
                "n_modes must equal size; SNO uses the complete fixed grid"
            )

    def get_extra_state(self):
        """Record the configuration that gives the stored basis its meaning."""
        return {"version": 1, "size": self.size, "shears": self.shears}

    def set_extra_state(self, state):
        """Reject a checkpoint from a different grid or band configuration."""
        if state != self.get_extra_state():
            raise ValueError(
                "SNO checkpoint size, shears and version must match the layer"
            )

    def _check_input(self, x, output_shape):
        """Validate the spatial contract shared by convolution and skip paths."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a PyTorch tensor")
        if x.ndim != 4:
            raise ValueError("x must have shape (batch, channels, height, width)")
        if any(length == 0 for length in x.shape):
            raise ValueError("x dimensions must be nonempty")
        if x.dtype != torch.float32:
            raise TypeError("x must have float32 dtype")
        _check_resolution(x.shape[-2:], self.size)
        if output_shape is not None:
            requested = _validate_size(output_shape, label="output_shape")
            if requested != tuple(x.shape[-2:]):
                raise ValueError(
                    "output_shape must equal the input spatial size; resizing is unsupported"
                )

    def transform(self, x, output_shape=None):
        """Return the same tensor for a skip connection on the runtime grid."""
        self._check_input(x, output_shape)
        return x

    def forward(self, x, output_shape=None):
        """Mix the full real spectrum without modifying the caller's tensor."""
        self._check_input(x, output_shape)
        if x.shape[1] != self.in_channels:
            raise ValueError(f"x must have {self.in_channels} channels")
        for tensor in (self.weight, self.basis_real, self.basis_imag):
            if tensor.dtype != torch.float32:
                raise TypeError(
                    "SNO parameters and basis buffers must have float32 dtype"
                )
            if tensor.device != x.device:
                raise ValueError(
                    "x, SNO parameters and basis buffers must share a device"
                )
        real = torch.einsum("mkhw,mkio->iohw", self.basis_real, self.weight)
        imaginary = torch.einsum("mkhw,mkio->iohw", self.basis_imag, self.weight)
        spectrum = torch.fft.rfft2(x, norm="forward")
        multiplier = torch.complex(real, imaginary)
        size = tuple(x.shape[-2:])
        if size == self.size:
            mixed = torch.einsum("bihw,iohw->bohw", spectrum, multiplier)
        else:
            mixed = _multiply_reference_modes(spectrum, multiplier, self.size)
        return torch.fft.irfft2(mixed, s=size, norm="forward")
