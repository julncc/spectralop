"""Predict stationary transport velocities from periodic stream functions.

For a real field u on [-1,1)^2, a native Fourier neural operator predicts K
scalar streams s. Its only coordinate features are sin(2*pi*j/W), cos(2*pi*j/W),
sin(2*pi*i/H), cos(2*pi*i/H). Smooth each stream with a normalized separable
periodic Gaussian G, multiply by a learned scalar a, then return
v_k = (D_y(a*G*s_k), -D_x(a*G*s_k)). Centered differences use spacings 2/W
and 2/H. Their discrete divergence cancels because D_x and D_y commute.

These are velocities for an artificial time-one sampling flow, not identified
physical PDE velocities. No field is transported here. Each centered derivative
annihilates constants and its own even-axis Nyquist mode. Periodic curls have
zero spatial mean and cannot supply constant drift. Discrete divergence does
not guarantee that a subsequently integrated map preserves area or avoids folds.

The numerical helpers accept finite float32/float64 BCHW tensors with both
spatial axes at least two. The predictor uses the verified native float32,
even-height backbone. Inputs are not mutated. Construction consumes the current
PyTorch RNG; forward and the numerical helpers draw no random values. CPU is
tested; accelerator behavior and mixed precision require separate validation.
"""

import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from ..utils import _check_integer, _check_resolution
from .backbone import build_operator
from ..layers.transport import _check_field, _require_finite

__all__ = [
    "periodic_coordinates",
    "smooth_periodic",
    "stream_velocity",
    "StreamFunctionPredictor",
]


def _finite_real(value, label):
    """Read an explicit finite real setting without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _sigma_pair(sigma):
    """Own two nonnegative pixel widths, or keep the grid-scaled default."""
    if sigma is None:
        return None
    if not isinstance(sigma, (tuple, list)):
        sigma = (sigma, sigma)
    if len(sigma) != 2:
        raise ValueError("sigma must contain two pixel widths in (y, x) order")
    widths = tuple(
        _finite_real(value, f"sigma[{axis}]") for axis, value in enumerate(sigma)
    )
    for axis, width in enumerate(widths):
        if width < 0:
            raise ValueError(f"sigma[{axis}] must be nonnegative")
    return widths


def periodic_coordinates(field):
    """Return four periodic coordinate channels matching a finite BCHW field.

    The owned result has shape (B,4,H,W), in order (sin x, cos x, sin y, cos y).
    Phases are 2*pi*j/W horizontally and 2*pi*i/H vertically, without a repeated
    endpoint. Values of field do not affect the coordinates. Dtype and device
    match field; separate batch items have independent storage.
    """
    _check_field(field, "field")
    _require_finite(field, "field")
    batch, _, height, width = field.shape
    ax = (
        2
        * math.pi
        * torch.arange(width, dtype=field.dtype, device=field.device)
        / width
    )
    ay = (
        2
        * math.pi
        * torch.arange(height, dtype=field.dtype, device=field.device)
        / height
    )
    ax = ax[None, :].expand(height, width)
    ay = ay[:, None].expand(height, width)
    coordinates = torch.stack((ax.sin(), ax.cos(), ay.sin(), ay.cos()))
    return coordinates.unsqueeze(0).repeat(batch, 1, 1, 1)


def smooth_periodic(field, *, sigma=None):
    """Smooth each channel independently with a separable periodic Gaussian.

    sigma is a nonnegative finite scalar in pixels, or two widths (sigma_y,
    sigma_x). A scalar gives the same pixel width on both axes. None chooses
    (H/64,W/64), giving Gaussian width parameter 1/32 on both period-two axes
    in coordinate units. Zero skips an axis; (0,0) returns an owned copy. This finite kernel
    approximates Gaussian smoothing; truncation and sampling affect its moments.

    On each axis, use integer offsets r from -ceil(3*sigma) to +ceil(3*sigma),
    normalize exp(-0.5*(r/sigma)**2), then apply circular convolution. The radius
    must not exceed that axis's length, the supported circular-padding range.
    Kernels are calculated in float64 then cast to the field dtype; convolution
    uses that dtype. Return the same BCHW shape, preserving autograd and device.
    """
    _check_field(field, "field")
    _require_finite(field, "field")
    height, width = field.shape[-2:]
    widths = _sigma_pair(sigma)
    if widths is None:
        widths = (height / 64, width / 64)
    for axis, (length, value) in enumerate(zip((height, width), widths)):
        if value > length / 3:
            raise ValueError(
                f"sigma[{axis}] three-sigma radius must not exceed axis length {length}"
            )

    result = field
    channels = field.shape[1]
    for axis, value in enumerate(widths):
        if value == 0:
            continue
        radius = math.ceil(3 * value)
        offsets = torch.arange(
            -radius, radius + 1, dtype=torch.float64, device=field.device
        )
        kernel = torch.exp(-0.5 * (offsets / value).square())
        kernel = (kernel / kernel.sum()).to(field.dtype)
        if axis == 0:
            padding = (0, 0, radius, radius)
            weights = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        else:
            padding = (radius, radius, 0, 0)
            weights = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        result = F.conv2d(
            F.pad(result, padding, mode="circular"), weights, groups=channels
        )
    if result is field:
        result = field.clone()
    _require_finite(result, "smoothed field")
    return result


def stream_velocity(streams):
    """Return the periodic centered curl of each scalar stream in a BKHW tensor.

    Output shape is (B,K,2,H,W); the component axis is (x,y). On [-1,1)^2,
    D_x s = W/4 * (s[i,j+1]-s[i,j-1]) and
    D_y s = H/4 * (s[i+1,j]-s[i-1,j]), with periodic indices. Return (D_y,-D_x).
    The output has the input dtype and device, owns its storage and retains
    autograd. Each centered derivative annihilates constants and its own
    even-axis Nyquist mode. A two-pixel axis has zero
    centered derivative because its two neighbors coincide.
    """
    _check_field(streams, "streams")
    _require_finite(streams, "streams")
    height, width = streams.shape[-2:]
    dx = (torch.roll(streams, -1, -1) - torch.roll(streams, 1, -1)) * (width / 4)
    dy = (torch.roll(streams, -1, -2) - torch.roll(streams, 1, -2)) * (height / 4)
    velocity = torch.stack((dy, -dx), dim=2)
    _require_finite(velocity, "stream velocity")
    return velocity


class StreamFunctionPredictor(nn.Module):
    """Predict K stationary velocities with a native FNO and periodic curls.

    Input is finite float32 (B,in_channels,H,W), with even H and H,W >= 2.
    Return (B,n_streams,2,H,W); velocity[:,k] can be passed to exp_velocity.
    Keep model parameters in float32 on the input's device. A model may accept
    several supported grid sizes; no resolution-transfer accuracy is asserted.

    The FNO has in_channels+4 inputs and n_streams scalar outputs. Append only
    periodic_coordinates; disable native automatic grid embedding. Use the
    shared single biased linear lifting without activation, two-layer projection
    with GELU, and hidden blocks with GELU, no normalization, spectral skips and
    channel MLPs. n_modes uses native full-spectrum counts, with
    m//2+1 retained rFFT bins on the last axis. Default width is 8, mode counts
    are (8,8), depth is 3 and n_streams is 2. Counts are positive Python ints;
    hidden_channels is at least two.

    sigma follows smooth_periodic and is copied at construction. If reference_size
    is supplied, explicit pixel widths refer to that grid and scale independently
    by runtime_height/reference_height and runtime_width/reference_width. Accept
    the reference grid or finer even grids with even reference axes. Without
    reference_size, explicit sigma retains its pixel width on each input grid.
    None always chooses (H/64,W/64) on the runtime grid. scale initializes
    one learned scalar shared by all streams; it may be any finite float32 real.
    Initialize the final stream projection's weight and bias to zero. Initial
    velocities are zero, so later exponentiation starts at identity. The final
    projection weights can learn immediately with nonzero scale and a suitable
    loss derivative; upstream/input/scale gradients initially vanish through the
    zero weights. Setting initial scale to zero also blocks projection learning
    until a parameter is changed. Constant stream bias is removed by curl. No
    map integration, resampling, correction core or loss is included.

    State dictionaries include constructor configuration and reject mismatched
    architecture or smoothing settings. Reconstruct the same configuration to
    load a checkpoint; learned scale is restored as a parameter, independently
    of its constructor value. Checkpoint loading follows ordinary PyTorch state
    semantics and is not transactional on failure.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        hidden_channels: int = 8,
        n_modes: tuple[int, int] | list[int] = (8, 8),
        n_layers: int = 3,
        n_streams: int = 2,
        sigma: float | tuple[float, float] | list[float] | None = None,
        scale: float = 20.0,
        reference_size: tuple[int, int] | list[int] | None = None,
    ):
        super().__init__()
        _check_integer(in_channels, "in_channels")
        _check_integer(n_streams, "n_streams")
        self.in_channels = in_channels
        self.n_streams = n_streams
        self.sigma = _sigma_pair(sigma)
        if reference_size is not None:
            if not isinstance(reference_size, (tuple, list)):
                raise TypeError("reference_size must be a tuple or list of two integers")
            if len(reference_size) != 2:
                raise ValueError("reference_size must contain two integers")
            for index, length in enumerate(reference_size):
                _check_integer(length, f"reference_size[{index}]", minimum=2)
            reference_size = tuple(reference_size)
            if reference_size[0] % 2:
                raise ValueError("reference_size height must be even")
        self.reference_size = reference_size
        scale = _finite_real(scale, "scale")
        if abs(scale) > torch.finfo(torch.float32).max:
            raise ValueError("scale must be finite in float32")
        self.operator = build_operator(
            in_channels=in_channels + 4,
            out_channels=n_streams,
            hidden_channels=hidden_channels,
            n_modes=n_modes,
            n_layers=n_layers,
            positional_embedding=None,
        )
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))
        nn.init.zeros_(self.operator.projection.fcs[-1].weight)
        nn.init.zeros_(self.operator.projection.fcs[-1].bias)
        self._configuration = {
            "version": 1,
            "in_channels": in_channels,
            "hidden_channels": hidden_channels,
            "n_modes": tuple(n_modes),
            "n_layers": n_layers,
            "n_streams": n_streams,
            "reference_size": reference_size,
        }

    def get_extra_state(self):
        """Record settings that give the predictor parameters their meaning."""
        return {**self._configuration, "sigma": self.sigma}

    def set_extra_state(self, state):
        """Reject checkpoint configurations that would change the computation."""
        if state != self.get_extra_state():
            raise ValueError(
                "predictor checkpoint configuration, sigma and version must match"
            )

    def sigma_at(self, size):
        """Return resolved (y,x) Gaussian widths in pixels on a supported grid."""
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            raise ValueError("size must contain two spatial integers")
        for index, length in enumerate(size):
            _check_integer(length, f"size[{index}]", minimum=2)
        if self.reference_size is not None:
            _check_resolution(size, self.reference_size)
        if self.sigma is None:
            return tuple(length / 64 for length in size)
        if self.reference_size is None or tuple(size) == self.reference_size:
            return self.sigma
        return tuple(
            width * (actual / reference)
            for width, actual, reference in zip(self.sigma, size, self.reference_size)
        )

    def forward(self, x):
        """Predict finite velocities without modifying or transporting x."""
        _check_field(x, "x", channels=self.in_channels)
        if x.dtype != torch.float32 or self.scale.dtype != torch.float32:
            raise TypeError("predictor input and parameters must have float32 dtype")
        if x.device != self.scale.device:
            raise ValueError("predictor input and parameters must share a device")
        sigma = self.sigma_at(x.shape[-2:])
        coordinates = periodic_coordinates(x)
        streams = self.operator(torch.cat((x, coordinates), dim=1))
        streams = smooth_periodic(streams, sigma=sigma) * self.scale
        return stream_velocity(streams)
