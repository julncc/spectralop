"""Construct a shared two-dimensional neuralop backbone.

The default spectral layer is neuralop's Fourier convolution. A compatible
layer factory can replace it while keeping the surrounding architecture fixed.
This module defines construction and forward-input validation. It does not
implement another Fourier transform, shearlet layer, transport map, data adapter
or training loop.
"""

from collections.abc import Callable
from copy import copy

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

from ..utils import _check_integer

__all__ = ["build_operator"]


class _Operator2d(FNO, name="spectralop_operator2d"):
    """Keep the native FNO computation inside the verified input contract."""

    def get_extra_state(self):
        """Save the base normalization choice even when it has no tensor state."""
        return {"version": 1, "norm": self._init_kwargs["norm"]}

    def set_extra_state(self, state):
        """Reject weights saved for a different base normalization choice."""
        if (
            not isinstance(state, dict)
            or type(state.get("version")) is not int
            or state != self.get_extra_state()
        ):
            raise ValueError("backbone checkpoint normalization and version must match")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Import explicit native FNO normalization metadata before strict loading."""
        metadata = state_dict.get("_metadata")
        if (
            "_extra_state" not in state_dict
            and isinstance(metadata, dict)
            and metadata.get("_name") == "FNO"
        ):
            if "norm" not in metadata:
                raise ValueError("native FNO checkpoint must declare norm")
            state_dict = copy(state_dict)
            state_dict["_extra_state"] = {"version": 1, "norm": metadata["norm"]}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Keep native standalone metadata and ordinary prefixed child state.

        Nested modules are loaded through PyTorch's recursive loader, which
        does not consume neuralop's unprefixed construction-metadata key.
        PyTorch's separate per-module version metadata remains intact.
        """
        if prefix:
            return nn.Module.state_dict(
                self,
                destination=destination,
                prefix=prefix,
                keep_vars=keep_vars,
            )
        return super().state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a PyTorch tensor")
        if x.ndim != 4:
            raise ValueError("x must have shape (batch, channels, height, width)")
        if x.dtype != torch.float32:
            raise TypeError("x must have float32 dtype")
        if any(size == 0 for size in x.shape):
            raise ValueError("x dimensions must be nonempty")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"x must have {self.in_channels} channels")
        if x.shape[-2] % 2:
            raise ValueError(
                "height must be even: neuraloperator 2.0.0 shifts odd-height "
                "Fourier spectra incorrectly on the inverse path"
            )
        return super().forward(x)


def build_operator(
    *,
    in_channels: int,
    out_channels: int,
    hidden_channels: int,
    n_modes: tuple[int, int] | list[int],
    n_layers: int = 4,
    norm: str | None = None,
    positional_embedding: str | None = "grid",
    conv_module: Callable[..., nn.Module] = SpectralConv,
) -> FNO:
    """Build a real 2D operator with one explicit, shared architecture.

    Input and output tensors use (batch, channels, height, width), with float32
    values and nonempty dimensions. Height must be even; width may be odd.
    neuraloperator 2.0.0 uses fftshift instead of ifftshift on its inverse path,
    which changes Fourier modes on odd heights. Reject these grids explicitly.
    The backend's full-precision Fourier path uses complex64 internally, so
    float64 inputs are also rejected. Output resolution equals input resolution.

    Counts are positive Python integers; hidden_channels must be at least two because the
    channel MLP has expansion 0.5. n_modes is a two-item tuple or list using
    neuralop's full-spectrum convention: the last axis retains m//2+1 rFFT
    bins. Copy mode declarations so later list edits do not change the model.

    positional_embedding="grid" appends grid coordinates on [0,1)^2;
    None appends no coordinates, allowing explicitly supplied coordinate
    channels. in_channels always counts channels in the supplied input.
    Lift each spatial point with one biased affine map from the augmented input
    channels directly to hidden_channels, without an activation. Use two-layer
    projection with intermediate width 2*hidden_channels and GELU. Hidden blocks
    use GELU, a linear spectral skip and a soft-gated channel-MLP skip. There is no dropout,
    padding, resolution scaling, factorization or preactivation. These choices
    specify a comparison architecture, not a parameter-matching procedure.

    norm=None disables hidden normalization by default. norm="instance_norm"
    applies native spatial instance normalization separately to each sample and
    channel, with epsilon 1e-5, no affine parameters and no running statistics.
    Each block normalizes its spectral output before the spectral skip addition,
    then normalizes the channel-MLP output plus its skip. This does not fit or
    apply a dataset scaler. Other normalization choices are rejected.

    conv_module is a class or callable factory, including functools.partial,
    accepting the neuralop 2.0.0 convolution-constructor arguments. It must
    return an nn.Module with forward(x, output_shape=None), transform with the
    same arguments, and a writable n_modes attribute. Each block constructs a
    separate layer. An already constructed module is not a factory. Custom
    layer errors propagate; this factory does not certify arbitrary plugins.

    Return a neuralop.models.FNO subclass that validates forward inputs and
    otherwise delegates computation unchanged. It accepts model(x), without
    output resizing or extra forward keywords. Parameters, gradients and state
    tensor keys retain the native layout. A small extra-state dictionary records
    the base norm choice and rejects mismatches, including through parent modules.
    Rebuild with the same choice before loading. Explicit native FNO construction
    metadata permits importing a matching native state; missing norm metadata is
    rejected. Checkpoints with two-layer lifting have incompatible tensor shapes
    and cannot be loaded into this architecture. Standalone state dictionaries retain native
    construction metadata; when nested in another module, save ordinary
    prefixed PyTorch state so the parent's strict loader can restore it.
    Native standalone load_state_dict removes its metadata key from the
    supplied mapping; pass a copy when retaining that mapping.
    Use float32 model parameters. Initialization consumes PyTorch's
    current RNG; this function neither seeds it nor trains the model. Numerical
    behavior belongs to the backend and selected layer. CPU float32
    is the initial validation target; accelerator support needs separate checks.
    """
    _check_integer(in_channels, "in_channels")
    _check_integer(out_channels, "out_channels")
    _check_integer(hidden_channels, "hidden_channels", minimum=2)
    _check_integer(n_layers, "n_layers")
    if not isinstance(n_modes, (tuple, list)):
        raise TypeError("n_modes must be a tuple or list of two integers")
    if len(n_modes) != 2:
        raise ValueError("n_modes must contain exactly two integers")
    for index, value in enumerate(n_modes):
        _check_integer(value, f"n_modes[{index}]")
    if norm is not None:
        if not isinstance(norm, str):
            raise TypeError("norm must be 'instance_norm' or None")
        if norm != "instance_norm":
            raise ValueError("norm must be 'instance_norm' or None")
    if positional_embedding is not None:
        if not isinstance(positional_embedding, str):
            raise TypeError("positional_embedding must be 'grid' or None")
        if positional_embedding != "grid":
            raise ValueError("positional_embedding must be 'grid' or None")
    if isinstance(conv_module, nn.Module) or not callable(conv_module):
        raise TypeError("conv_module must be a layer factory, not a module instance")

    return _Operator2d(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        n_modes=tuple(n_modes),
        n_layers=n_layers,
        conv_module=conv_module,
        lifting_channel_ratio=0,
        projection_channel_ratio=2,
        positional_embedding=positional_embedding,
        non_linearity=F.gelu,
        norm=norm,
        complex_data=False,
        use_channel_mlp=True,
        channel_mlp_dropout=0.0,
        channel_mlp_expansion=0.5,
        channel_mlp_skip="soft-gating",
        fno_skip="linear",
        resolution_scaling_factor=None,
        domain_padding=None,
        fno_block_precision="full",
        stabilizer=None,
        max_n_modes=None,
        factorization=None,
        rank=1.0,
        fixed_rank_modes=False,
        implementation="factorized",
        decomposition_kwargs=None,
        separable=False,
        preactivation=False,
    )
