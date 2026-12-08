"""Differentiable sampling and transport maps on a doubly periodic 2D grid.

Fields use (batch, channels, height, width); maps use (batch, height, width, 2)
with components (x, y). Coordinates lie on the periodic domain [-1,1)^2:
column j has x=-1+2*j/width and row i has y=-1+2*i/height. Pixel spacings
are hx=2/width and hy=2/height; each axis has period two at every resolution.
The endpoint +1 is the same periodic location as -1 and is not stored twice.

A displacement has shape (batch, 2, height, width), in these same coordinate
units. Sampling is a pullback: a positive x displacement reads from the right
and moves a visible feature left. To compose an outer map id+a with an inner
map id+b, use c=b+a(id+b). Interpolate displacements bilinearly, without
wrapping the displacement values themselves. A final field may be sampled
bicubically once after all maps have been composed.

For a stationary velocity v, scaling and squaring approximates its time-one
flow: d_0=v/2**steps, d_{j+1}=d_j+d_j(id+d_j). The starting map is an Euler
step. There is no adaptive accuracy estimate, exact volume-preservation
guarantee or guarantee against folded maps. Velocities and displacements use
coordinate units; physical PDE time and domain-length conversions belong to
the caller.

Inputs are finite float32 or float64 tensors with both spatial axes at least
two. No resizing or batch broadcasting is performed. Operations preserve dtype,
device and autograd without changing caller tensors. CPU is tested; accelerator
execution and its reproducibility require separate verification. Bicubic
interpolation can overshoot the supplied values. Derivatives are those of the
discrete interpolation; bilinear knots need not have a unique derivative.
"""

import math

import torch
from torch.nn import functional as F

__all__ = [
    "identity_grid",
    "periodic_sample",
    "compose_displacements",
    "exp_velocity",
]


def _check_field(field, label, *, channels=None):
    """Check layout and precision without inspecting device-dependent values."""
    if not isinstance(field, torch.Tensor):
        raise TypeError(f"{label} must be a PyTorch tensor")
    if field.ndim != 4:
        raise ValueError(f"{label} must have shape (batch, channels, height, width)")
    if field.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{label} must have float32 or float64 dtype")
    if any(length == 0 for length in field.shape):
        raise ValueError(f"{label} dimensions must be nonempty")
    if min(field.shape[-2:]) < 2:
        raise ValueError(f"{label} height and width must each be at least two")
    if channels is not None and field.shape[1] != channels:
        raise ValueError(f"{label} must have {channels} channels in (x, y) order")


def _require_finite(value, label):
    """Reject nonfinite inputs or arithmetic results rather than sampling them."""
    if not torch.isfinite(value).all():
        raise ValueError(f"{label} values must be finite")


def _identity_grid(field):
    """Create an identity map for an already validated field."""
    batch, _, height, width = field.shape
    y = 2 * torch.arange(height, dtype=field.dtype, device=field.device) / height - 1
    x = 2 * torch.arange(width, dtype=field.dtype, device=field.device) / width - 1
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((gx, gy), dim=-1).repeat(batch, 1, 1, 1)


def identity_grid(field):
    """Return the identity sampling grid for a finite BCHW field.

    The result has shape (B,H,W,2), with x before y. Coordinates are -1+2*j/W
    and -1+2*i/H, excluding the repeated endpoint +1. Its dtype and device
    match field. Values of field do not determine the grid; its channel count
    may be any positive integer.
    Return fresh storage, including independent storage for each batch item.
    """
    _check_field(field, "field")
    _require_finite(field, "field")
    return _identity_grid(field)


def _periodic_sample(field, grid, mode):
    """Sample validated tensors, checking coordinate arithmetic for overflow."""
    height, width = field.shape[-2:]
    px = torch.remainder((grid[..., 0] + 1) * (width / 2), width)
    py = torch.remainder((grid[..., 1] + 1) * (height / 2), height)
    pixels = torch.stack((px, py), dim=-1)
    _require_finite(pixels, "sampling coordinates")
    if mode == "bilinear":
        padded = F.pad(field, (0, 1, 0, 1), mode="circular")
        gx = 2 * px / width - 1
        gy = 2 * py / height - 1
    else:
        padded = F.pad(field, (1, 2, 1, 2), mode="circular")
        gx = 2 * (px + 1) / (width + 2) - 1
        gy = 2 * (py + 1) / (height + 2) - 1
    # These coordinates address the padded array's pixel centers. The public
    # periodic coordinates have already been converted to wrapped pixel indices.
    wrapped = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(
        padded,
        wrapped,
        mode=mode,
        padding_mode="border",
        align_corners=True,
    )


def periodic_sample(field, grid, *, mode="bilinear"):
    """Sample every field channel at the same periodic (x,y) grid.

    grid must have shape (B,H,W,2) matching the field, with the same dtype
    and device. Coordinates may cross any periodic seam. Convert x to pixel
    index ((x+1)*W/2) modulo W, and similarly for y. The supported modes
    are bilinear and bicubic; bicubic uses PyTorch's cubic coefficient -0.75.
    Circular padding supplies the entire interpolation stencil at the seams.

    Return a new BCHW tensor. A horizontal displacement 2/W samples one
    pixel to the right; a displacement of two makes one complete wrap on
    either axis, independent of resolution.
    Identity and integer-shift answers are subject to floating-point roundoff.
    Reject nonfinite coordinates, fields or results, including overflow during
    conversion from coordinate units to pixel indices.
    """
    _check_field(field, "field")
    if not isinstance(grid, torch.Tensor):
        raise TypeError("grid must be a PyTorch tensor")
    expected = (field.shape[0], *field.shape[-2:], 2)
    if tuple(grid.shape) != expected:
        raise ValueError(f"grid must have shape {expected}")
    if grid.dtype != field.dtype:
        raise TypeError("grid and field must have the same dtype")
    if grid.device != field.device:
        raise ValueError("grid and field must share a device")
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    if mode not in ("bilinear", "bicubic"):
        raise ValueError("mode must be 'bilinear' or 'bicubic'")
    _require_finite(field, "field")
    _require_finite(grid, "grid")
    result = _periodic_sample(field, grid, mode)
    _require_finite(result, "sampled field")
    return result


def _compose_displacements(outer, inner, identity):
    """Compose validated displacements on a reusable identity grid."""
    grid = identity + inner.permute(0, 2, 3, 1)
    result = inner + _periodic_sample(outer, grid, "bilinear")
    _require_finite(result, "composed displacement")
    return result


def compose_displacements(outer, inner):
    """Return the displacement of (id+outer) composed after (id+inner).

    Both inputs must have identical (B,2,H,W) shapes, dtype and device. They
    contain (x,y) displacements, not absolute coordinates. The answer is
    inner + outer(id+inner), with periodic bilinear interpolation of outer.
    Displacement values remain unwrapped so translations larger than one
    period retain their meaning. Inputs are not modified.
    """
    _check_field(outer, "outer", channels=2)
    _check_field(inner, "inner", channels=2)
    if outer.shape != inner.shape:
        raise ValueError("outer and inner must have the same shape")
    if outer.dtype != inner.dtype:
        raise TypeError("outer and inner must have the same dtype")
    if outer.device != inner.device:
        raise ValueError("outer and inner must share a device")
    _require_finite(outer, "outer")
    _require_finite(inner, "inner")
    return _compose_displacements(outer, inner, _identity_grid(inner))


def exp_velocity(velocity, *, steps=7):
    """Approximate a stationary velocity's time-one displacement.

    velocity is (B,2,H,W), ordered (x,y), in coordinate units on [-1,1)^2.
    Begin with velocity/2**steps, then square the map steps times using
    periodic bilinear interpolation. steps=0 returns a copy of the velocity
    (one Euler step). A zero velocity gives identity displacement; a constant
    velocity gives translation. No field is warped by this function.

    steps must be a nonnegative Python integer, at most 126 for float32 or
    1022 for float64, so the scaling factor remains a normal value in that
    dtype. This representability bound is not an accuracy or stability bound;
    individual tiny velocity entries can still underflow during scaling.
    Finite inputs do not guarantee finite intermediate displacements; overflow
    raises ValueError. The result retains autograd and owns new storage.
    """
    _check_field(velocity, "velocity", channels=2)
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    maximum = -int(math.log2(torch.finfo(velocity.dtype).tiny))
    if steps > maximum:
        raise ValueError(f"steps must be at most {maximum} for {velocity.dtype}")
    _require_finite(velocity, "velocity")
    displacement = velocity * (0.5**steps)
    identity = _identity_grid(velocity)
    for _ in range(steps):
        displacement = _compose_displacements(displacement, displacement, identity)
    return displacement
