"""Compose learned periodic transport with a spectral correction.

For a field x on [-1,1)^2, predict K stationary stream-function velocities,
integrate their time-one maps and compose phi = exp(v_0) o ... o exp(v_{K-1}).
The rightmost map acts first. Scaling and squaring and map composition use
bilinear displacement interpolation. Sample the original field exactly once,
bicubically, to obtain z(q) = x(phi(q)). Every scientific channel uses this map.
The prediction is y = z[:, residual_channels] + C(z, p), where p consists of
four sine/cosine coordinates on the fixed OUTPUT grid. With residual_channels
set to None, y = C(z, p). C is a neuralop backbone with SNO spectral layers
for LSNO or native Fourier spectral layers for LFNO. The transport and all
surrounding network operations use the same implementation for both models.

Coordinates have period two, pixel spacings (2/W,2/H) and component order
(x,y). Velocities parameterize a learned backward lookup, not physical PDE
time. The discrete flow need not preserve area exactly or avoid folded maps.
Bicubic sampling may overshoot. There are no losses or training stages here.

The model declares a training-reference grid, even height, H,W >= 2 and finite
float32 BCHW inputs. It also accepts finer grids when both reference and runtime
axes are even. The periodic domain is unchanged. SNO keeps the reference basis
statistics and bands, masking frequencies at and above reference Nyquist on
transfer; FNO retains its declared mode counts. Explicit Gaussian pixel widths
scale with runtime/reference resolution. Parameters remain float32 on the input
device. CPU is verified; accelerators and mixed precision need separate checks.
Construction consumes the current PyTorch RNG without seeding it. Forward
draws no randomness and does not change the input. All constructor settings
that define fixed computation are saved with ordinary PyTorch state.
"""

from functools import partial

from neuralop.layers.spectral_convolution import SpectralConv
import torch
from torch import nn

from ..utils import _check_integer, _check_resolution
from .backbone import build_operator
from ..layers.shearlet_bank import _resolve_shears, _validate_size
from ..layers.sno_convolution import SNOConv2d
from ..layers.transport import (
    _check_field,
    _require_finite,
    compose_displacements,
    exp_velocity,
    identity_grid,
    periodic_sample,
)
from .transport_predictor import StreamFunctionPredictor, periodic_coordinates

__all__ = ["build_lsno", "build_lfno"]


def _residual_channels(channels, in_channels, out_channels):
    """Copy an explicit output-to-input channel mapping, or disable the skip."""
    if channels is None:
        return None
    if not isinstance(channels, (tuple, list)):
        raise TypeError("residual_channels must be a tuple or list of indices or None")
    if len(channels) != out_channels:
        raise ValueError("residual_channels must contain one index per output channel")
    for channel in channels:
        _check_integer(channel, "residual_channels index", minimum=0)
        if channel >= in_channels:
            raise ValueError(f"residual_channels index must be less than {in_channels}")
    return tuple(channels)


class _LagrangianOperator2d(nn.Module):
    """Assemble a predictor and correction core without tying transport to a basis.

    Construction belongs to the public builder. predictor(x) returns BK2HW
    velocities; core takes the warped field plus four periodic coordinates and
    returns the correction. Both children own their parameters. The assembly
    keeps no parameters outside these children and does not detach diagnostics.
    """

    def __init__(self, predictor, core, configuration):
        super().__init__()
        self.predictor = predictor
        self.core = core
        self._configuration = dict(configuration)
        self.in_channels = configuration["in_channels"]
        self.out_channels = configuration["out_channels"]
        self.size = configuration["size"]
        self.residual_channels = configuration["residual_channels"]
        self.steps = configuration["steps"]

    def get_extra_state(self):
        """Save fixed assembly and correction settings, separate from weights."""
        return dict(self._configuration)

    def set_extra_state(self, state):
        """Reject a checkpoint whose settings would change the computation."""
        if state != self.get_extra_state():
            raise ValueError(
                "Lagrangian checkpoint configuration and version must match"
            )

    def _transport(self, x):
        """Validate the field and compute its shared differentiable transport."""
        _check_field(x, "x")
        if x.dtype != torch.float32:
            raise TypeError("x must have float32 dtype")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"x must have {self.in_channels} channels")
        _check_resolution(x.shape[-2:], self.size)
        _require_finite(x, "x")

        velocities = self.predictor(x)
        displacement = exp_velocity(velocities[:, -1], steps=self.steps)
        for index in range(velocities.shape[1] - 2, -1, -1):
            outer = exp_velocity(velocities[:, index], steps=self.steps)
            displacement = compose_displacements(outer, displacement)
        grid = identity_grid(x) + displacement.permute(0, 2, 3, 1)
        warped = periodic_sample(x, grid, mode="bicubic")
        return {
            "velocities": velocities,
            "displacement": displacement,
            "grid": grid,
            "warped": warped,
        }

    def transport(self, x):
        """Return selected transported channels and diagnostics without the core.

        Return (warped[:, residual_channels], aux), requiring an explicit
        residual_channels mapping. The predictor uses every input channel,
        including all supplied history frames; only the selected channels form
        the returned prediction. aux contains velocities (B,K,2,H,W),
        displacement (B,2,H,W), unwrapped grid (B,H,W,2) and warped (B,Cin,H,W).
        All outputs retain their computation graphs. No correction parameters
        or buffers are read or changed. This operation imposes no optimizer,
        loss, parameter freezing or training schedule.
        """
        if self.residual_channels is None:
            raise ValueError("transport requires explicit residual_channels")
        auxiliary = self._transport(x)
        prediction = auxiliary["warped"][:, self.residual_channels]
        _require_finite(prediction, "prediction")
        return prediction, auxiliary

    def forward(self, x, *, return_aux=False):
        """Predict a BCHW field, optionally returning differentiable diagnostics.

        return_aux=True returns (prediction, aux). aux has velocities (B,K,2,H,W),
        displacement (B,2,H,W), grid (B,H,W,2), warped (B,Cin,H,W) and correction
        (B,Cout,H,W). The absolute grid is unwrapped; periodicity is applied when
        looking up values. These tensors retain their computation graph for
        caller-defined losses; retaining them retains that graph's storage.
        """
        if not isinstance(return_aux, bool):
            raise TypeError("return_aux must be a boolean")
        auxiliary = self._transport(x)
        warped = auxiliary["warped"]
        coordinates = periodic_coordinates(x)
        correction = self.core(torch.cat((warped, coordinates), dim=1))
        prediction = correction
        if self.residual_channels is not None:
            prediction = warped[:, self.residual_channels] + correction
        _require_finite(prediction, "prediction")
        if return_aux:
            auxiliary["correction"] = correction
            return prediction, auxiliary
        return prediction


def _build_lagrangian(
    *,
    in_channels,
    out_channels,
    hidden_channels,
    size,
    residual_channels,
    n_layers,
    predictor_hidden_channels,
    predictor_n_modes,
    predictor_n_layers,
    n_streams,
    sigma,
    scale,
    steps,
    core_kind,
    n_modes=None,
    shears=None,
):
    """Construct the common predictor and backbone with the builder's core.

    Public builders fix core_kind and expose only that core's spectral settings.
    Construct the predictor first so an equal seed gives equal predictor state
    independently of the correction core's parameter count and initialization.
    """
    _check_integer(in_channels, "in_channels")
    _check_integer(out_channels, "out_channels")
    size = _validate_size(size)
    if min(size) < 2:
        raise ValueError("size height and width must each be at least two")
    if size[0] % 2:
        raise ValueError("height must be even for the shared neuralop model backbone")
    if core_kind == "sno":
        shears = _resolve_shears(size, shears)
        n_modes = size
        conv_module = partial(SNOConv2d, size=size, shears=shears)
    elif core_kind == "fno":
        conv_module = SpectralConv
    else:
        raise ValueError("core_kind must be 'sno' or 'fno'")
    channels = _residual_channels(residual_channels, in_channels, out_channels)
    _check_integer(steps, "steps", minimum=0)
    if steps > 126:
        raise ValueError("steps must not exceed 126 for float32 transport")

    predictor = StreamFunctionPredictor(
        in_channels=in_channels,
        hidden_channels=predictor_hidden_channels,
        n_modes=predictor_n_modes,
        n_layers=predictor_n_layers,
        n_streams=n_streams,
        sigma=sigma,
        scale=scale,
        reference_size=size,
    )
    core = build_operator(
        in_channels=in_channels + 4,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        n_modes=n_modes,
        n_layers=n_layers,
        positional_embedding=None,
        conv_module=conv_module,
    )
    nn.init.zeros_(core.projection.fcs[-1].weight)
    nn.init.zeros_(core.projection.fcs[-1].bias)
    configuration = {
        "version": 1,
        "core": core_kind,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "hidden_channels": hidden_channels,
        "size": size,
        "n_layers": n_layers,
        "residual_channels": channels,
        "steps": steps,
    }
    if core_kind == "sno":
        configuration["shears"] = shears
    else:
        configuration["n_modes"] = tuple(n_modes)
    return _LagrangianOperator2d(predictor, core, configuration)


def build_lsno(
    *,
    in_channels: int,
    out_channels: int,
    hidden_channels: int,
    size: tuple[int, int] | list[int],
    residual_channels: tuple[int, ...] | list[int] | None,
    shears: tuple[int, ...] | list[int] | None = None,
    n_layers: int = 4,
    predictor_hidden_channels: int = 8,
    predictor_n_modes: tuple[int, int] | list[int] = (8, 8),
    predictor_n_layers: int = 3,
    n_streams: int = 2,
    sigma: float | tuple[float, float] | list[float] | None = None,
    scale: float = 20.0,
    steps: int = 7,
) -> nn.Module:
    """Build a full LSNO with explicit residual channels and a reference SNO grid.

    residual_channels must be supplied: (2,0), for example, adds warped input
    channel 2 to output 0 and warped input channel 0 to output 1. Its length
    equals out_channels; indices are nonnegative Python integers below
    in_channels. Repeated indices are allowed. None disables the residual.
    Lists are copied; no time-history layout or variable ordering is inferred.

    hidden_channels and n_layers set the correction core's width and depth.
    Each block owns an SNOConv2d using the complete spectrum on size=(H,W).
    Forward also accepts finer even grids with even reference axes, preserving
    the same periodic domain, learned coefficients and reference-bank statistics.
    Transfer excludes both reference Nyquist lines and untrained higher modes.
    Output resolution equals input resolution; inputs are not interpolated.
    shears selects the directional schedule; None uses (1,1,2,2,4,4) up to
    128 on both axes, otherwise (1,1,2,2,4,4,8). Empty shears gives one band.
    Both predictor and correction append four periodic sine/cosine channels,
    with native automatic grid embedding disabled. Native lifting, projection,
    GELU, channel MLPs and skips surround spectral layers, without hidden normalization.

    predictor_* settings configure the native FNO stream predictor. Mode counts
    use the full-spectrum neuralop convention; the final rFFT axis retains
    m//2+1 bins. n_streams sets the number of independently integrated flows.
    sigma is a nonnegative Gaussian width in reference-grid pixels, scalar or
    (y,x), scaled by runtime/reference resolution on each axis; None chooses
    (H/64,W/64) on the runtime grid. A three-sigma radius must fit each axis. scale sets a
    learned signed amplitude shared by streams. steps is the scaling-and-squaring
    count, a Python integer from 0 to 126, not a physical time-step count or an
    accuracy guarantee. Counts and depths are positive; widths are at least two.

    The predictor and correction final projection weights and biases start at
    zero. Initial prediction is the selected input channels up to interpolation
    roundoff, or zero with residual_channels=None. With a residual and nonzero
    scale, both final projections can receive gradients immediately; their
    earlier weights initially receive zero gradients. Without a residual, the
    zero correction initially blocks the predictor's gradients. Zero scale also
    blocks learning of the zero-initialized velocity path. No staged training
    policy or loss is imposed.

    Use model(x) for predictions or model(x, return_aux=True) for predictions
    and differentiable velocities, displacement, grid, warped and correction.
    model.transport(x) returns only the selected transported channels and
    transport diagnostics, bypassing the correction core entirely. It requires
    explicit residual_channels and leaves training policy to the caller.
    Reconstruct the same settings before loading an ordinary state_dict;
    fixed configuration is checked, while learned scale is restored regardless
    of its constructor value. State uses tensors and plain extra configuration,
    compatible with torch.load(weights_only=True). Loading is not transactional.
    """
    return _build_lagrangian(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        size=size,
        residual_channels=residual_channels,
        n_layers=n_layers,
        predictor_hidden_channels=predictor_hidden_channels,
        predictor_n_modes=predictor_n_modes,
        predictor_n_layers=predictor_n_layers,
        n_streams=n_streams,
        sigma=sigma,
        scale=scale,
        steps=steps,
        core_kind="sno",
        shears=shears,
    )


def build_lfno(
    *,
    in_channels: int,
    out_channels: int,
    hidden_channels: int,
    size: tuple[int, int] | list[int],
    n_modes: tuple[int, int] | list[int],
    residual_channels: tuple[int, ...] | list[int] | None,
    n_layers: int = 4,
    predictor_hidden_channels: int = 8,
    predictor_n_modes: tuple[int, int] | list[int] = (8, 8),
    predictor_n_layers: int = 3,
    n_streams: int = 2,
    sigma: float | tuple[float, float] | list[float] | None = None,
    scale: float = 20.0,
    steps: int = 7,
) -> nn.Module:
    """Build a Lagrangian operator with native Fourier correction layers.

    Predict stream-function velocities, compose their time-one maps, sample all
    input channels once bicubically and add the correction to explicitly chosen
    transported channels. The correction consumes the warped field plus four
    periodic coordinates on the output grid. Automatic raw-grid embedding is
    disabled. Transport, residuals, lifting, projection, normalization, channel
    MLPs and skips have the same construction as LSNO; only the correction's
    spectral layer changes to neuralop SpectralConv.

    n_modes declares the correction's two positive full-spectrum counts. The
    final axis retains m//2+1 rFFT bins, clipped to the available grid. Each
    spectral layer mixes retained modes with learned complex matrices and
    adds a learned spatially constant bias; both FFTs use norm="forward".
    predictor_n_modes independently sets the native FNO predictor's bandwidth.
    Equal hidden widths do not imply matched parameter counts or bandwidth
    between a Fourier and a shearlet correction. Lists are copied.

    size=(H,W) declares the training-reference grid. Forward accepts this grid
    or finer even grids with even reference axes on the same periodic domain,
    retaining the same Fourier weights and declared mode counts. Require finite
    float32 (B,in_channels,H,W), even H and H,W >= 2. Output has the input spatial
    shape and out_channels channels. Counts and depths are positive
    Python integers; hidden widths are at least two. residual_channels is a
    required ordered tuple/list of out_channels input indices in [0,in_channels),
    allowing repeats. None explicitly disables the residual. No channel packing
    or physical time meaning is inferred.

    n_streams is the number of stationary flows. sigma is a nonnegative Gaussian
    width in reference-grid pixels, scalar or (y,x), scaled by runtime/reference
    resolution on each axis; None gives (H/64,W/64) on the runtime grid. Its three-sigma
    radius must fit each axis. scale initializes a learned shared signed
    amplitude. steps is a Python integer in [0,126], controlling scaling and
    squaring, not physical time or an accuracy guarantee. Numerical flow maps
    need not preserve area exactly or avoid folds; bicubic sampling may overshoot.

    Predictor and correction final projections start at zero. Initial output
    equals the selected input up to interpolation roundoff, or zero when the
    residual is disabled. With a nonconstant residual and nonzero scale, both
    projections can learn first; their earlier weights initially receive zero
    gradients. Without a residual the zero correction initially blocks predictor
    learning. Zero scale blocks the zero-initialized velocity path's learning.
    Gradients depend on the supplied input and loss.

    model(x) returns predictions. With return_aux=True it returns (prediction,
    aux), where velocities, displacement, grid, warped and correction retain
    their computation graphs. model.transport(x) returns selected transported
    channels and transport diagnostics without evaluating the correction core;
    it requires explicit residual_channels. No losses or training schedule are
    computed.
    Construction uses the current PyTorch RNG without seeding; input tensors
    are not mutated. CPU float32 is verified; accelerator execution and mixed
    precision need separate checks.

    Reconstruct the same configuration before loading state_dict. Checkpoints
    record the Fourier core kind and original n_modes declaration, plus the
    reference grid, residuals, architecture and transport settings. They reject
    changed declarations even if rFFT weight shapes coincide. Learned scale is
    restored independently of its constructor value. State supports
    torch.load(weights_only=True); loading failures are not transactional.
    """
    return _build_lagrangian(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=hidden_channels,
        size=size,
        residual_channels=residual_channels,
        n_layers=n_layers,
        predictor_hidden_channels=predictor_hidden_channels,
        predictor_n_modes=predictor_n_modes,
        predictor_n_layers=predictor_n_layers,
        n_streams=n_streams,
        sigma=sigma,
        scale=scale,
        steps=steps,
        core_kind="fno",
        n_modes=n_modes,
    )
