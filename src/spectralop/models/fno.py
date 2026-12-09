"""Construct a 2D Fourier neural operator using neuralop's spectral layers.

Each spectral layer uses a real FFT over the last two axes, mixes channels with
learned complex weights on the retained modes, and inverse-transforms the result
before adding its learned, spatially constant bias. Both transforms use
norm="forward". The backbone supplies lifting, projection, normalization and skips.
"""

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import FNO

from .backbone import build_operator

__all__ = ["build_fno"]


def build_fno(
    *,
    in_channels: int,
    out_channels: int,
    hidden_channels: int,
    n_modes: tuple[int, int] | list[int],
    n_layers: int = 4,
) -> FNO:
    """Build a Fourier operator with the shared 2D architecture.

    Counts are positive Python integers; hidden_channels must be at least two.
    n_modes contains two full-spectrum counts; the last axis retains m//2+1
    real-FFT bins. The Fourier layer clips modes to the available grid.

    Accept nonempty float32 tensors shaped (batch, in_channels, height, width)
    and return (batch, out_channels, height, width). Height must be even because
    of the pinned backend's inverse-shift behavior; width may be odd. The model
    accepts model(x) without output resizing. Keep its parameters in float32.

    Use native SpectralConv layers with grid coordinates on [0,1)^2, one biased
    linear lifting without activation, and two-layer projection with intermediate
    width 2*hidden_channels and GELU. Hidden blocks use GELU, no hidden
    normalization, a linear spectral skip and a soft-gated channel MLP with
    expansion 0.5. Padding, dropout, resolution scaling, factorization and
    preactivation are disabled. Construction uses the current PyTorch RNG and does
    not seed it. Caller inputs and mode declarations are not mutated.

    Return the guarded native FNO directly, preserving parameter names and
    gradients. Pass a copy to load_state_dict if retaining its input mapping:
    the backend removes its metadata entry. CPU float32 behavior is verified;
    other devices and precisions require separate checks.
    """
    return build_operator(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        n_modes=n_modes,
        n_layers=n_layers,
        conv_module=SpectralConv,
    )
