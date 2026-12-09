"""Construct a neuralop model with a full-grid SNO layer in each block."""

from functools import partial

from neuralop.models import FNO

from ..layers.shearlet_bank import _resolve_shears, _validate_size
from ..layers.sno_convolution import SNOConv2d
from .backbone import build_operator

__all__ = ["build_sno"]


def build_sno(
    *,
    in_channels: int,
    out_channels: int,
    hidden_channels: int,
    size: tuple[int, int] | list[int],
    shears: tuple[int, ...] | list[int] | None = None,
    n_layers: int = 4,
) -> FNO:
    """Build the shared neuralop architecture with SNO in every spectral block.

    Use the complete spectrum at the supplied training-reference size. On finer
    even input grids, retain the same bank statistics and coefficients at shared
    integer modes strictly below the reference Nyquist frequencies; zero the
    remaining spectral contribution. Both reference axes must be even for
    transfer, and neither runtime axis may be coarser. No variant selector or
    independent n_modes budget is exposed. Input is float32 BCHW on the same
    periodic domain. The shared backbone retains its even-height restriction; the standalone
    SNOConv2d also supports odd heights. Output has out_channels channels
    and the input spatial size, without interpolation. Channels, depth and hidden width follow the
    shared builder contract, including hidden_channels >= 2.

    Each block has independent weights and basis storage. Lifting, projection,
    GELU, channel MLPs and skips are provided by neuralop, without hidden normalization.
    The caller owns seeding, device placement and training. Native model state
    metadata includes the layer factory; use trusted serialized model states
    and pass a copy to native load_state_dict if retaining that dictionary.
    """
    size = _validate_size(size)
    if size[0] % 2:
        raise ValueError("height must be even for the shared neuralop model backbone")
    shears = _resolve_shears(size, shears)
    return build_operator(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        n_modes=size,
        n_layers=n_layers,
        conv_module=partial(SNOConv2d, size=size, shears=shears),
    )
