"""Construct fixed log-radius windows and the four SNO frequency basis terms.

The unit periodic domain has array axes (y, x). Frequencies are integer
cycles per domain: ky=fftfreq(H, d=1/H), kx=rfftfreq(W, d=1/W), with no
shift or mode cropping. The full spatial size is explicit because an rFFT
width alone cannot distinguish odd and even spatial widths.

Let b(t)=cos(pi*t/2) for |t|<1 and zero otherwise. Radial windows are
b(log2(r)-j), j=0,...,J. The first is one at r<=1; the last is one at
r>=2**J. At each positive level j, m=shears[j-1] sets directional bumps
b(m*slope-k). The horizontal cone |ky|<=|kx| includes the diagonal;
the vertical cone is its complement. Endpoint shears k=+-m join the two
cones in a single window. Other horizontal and vertical windows remain
separate. Divide every window by the pointwise square root of their summed
squares, giving sum_l psi_l**2=1 to float32 precision.

Each band uses P=psi**2 as its frequency weight. Set t=log2(max(r, 0.5))
and theta=atan2(ky,kx). Normalize P over the stored half-plane to compute
its mean tc, doubled-angle mean (c2,s2), and direction
theta_c=atan2(s2,c2)/2. Radial offset dt=(t-tc)/(weighted_std(t)+1e-6).
Angular offset is theta-theta_c wrapped to [-pi/2,pi/2), divided by its
weighted root-mean-square plus 1e-6. If hypot(c2,s2)<0.3, the band is
isotropic: its angular term is zero and its direction is (1,0).
Otherwise its direction is (cos(theta_c),sin(theta_c)). Define
s=(kx*d_x+ky*d_y)/(r+1). The four complex basis terms, in order, are
(P, P*dt, P*dtheta, i*P*s).

Exactly empty sampled windows are removed before computing statistics.
Statistics use the stored rFFT points without full-plane multiplicity
weights. No conjugate-pair repair is applied at the zero or Nyquist
columns. A later real inverse FFT projects its spectrum onto real-compatible
boundary values; these basis tensors alone are not real-filter guarantees.
Everything is constructed on CPU in float32/complex64 without RNG or
trainable state. Changing the grid changes the band statistics and may
change the retained bands; cross-resolution parameter transfer is not
defined here.
"""

import math
from typing import NamedTuple

import torch

__all__ = ["ShearletBank", "build_shearlet_bank"]

_MAX_STORAGE_ELEMENTS = 128_000_000


class ShearletBank(NamedTuple):
    """Owned CPU windows, basis terms, and original candidate band indices.

    windows is float32 with shape (bands,H,W//2+1). basis is complex64
    with shape (bands,4,H,W//2+1). band_indices is an aligned int64 vector
    preserving candidate order after empty bands are removed. Each call
    returns fresh writable storage, independent of the input containers.
    """

    windows: torch.Tensor
    basis: torch.Tensor
    band_indices: torch.Tensor


def _validate_size(size, label="size"):
    """Validate and copy the explicit two-dimensional spatial grid."""
    if not isinstance(size, (tuple, list)):
        raise TypeError(f"{label} must be a tuple or list of two integers")
    if len(size) != 2:
        raise ValueError(f"{label} must contain exactly two integers")
    for index, value in enumerate(size):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label}[{index}] must be an integer")
        if value < 1:
            raise ValueError(f"{label}[{index}] must be positive")
    return tuple(size)


def _resolve_shears(size, shears):
    """Validate and copy the directional schedule for an already validated size."""
    if shears is None:
        shears = (1, 1, 2, 2, 4, 4) if max(size) <= 128 else (1, 1, 2, 2, 4, 4, 8)
    if not isinstance(shears, (tuple, list)):
        raise TypeError("shears must be a tuple or list of positive integers or None")
    for index, value in enumerate(shears):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"shears[{index}] must be an integer")
        if value < 1:
            raise ValueError(f"shears[{index}] must be positive")
    return tuple(shears)


def _cosine_bump(offset):
    """A cosine window with exact zeros at and outside its endpoints."""
    return torch.where(
        offset.abs() < 1,
        torch.cos((math.pi / 2) * offset),
        torch.zeros_like(offset),
    )


def _raw_windows(kx, ky, shears):
    """Order candidates by lowpass, then radial level and increasing shear."""
    if not shears:
        return torch.ones((1, *kx.shape), dtype=torch.float32, device="cpu")
    log_radius = torch.log2((kx.square() + ky.square()).sqrt().clamp_min(1e-9))
    lowpass = torch.where(log_radius <= 0, 1.0, _cosine_bump(log_radius))
    horizontal = (ky.abs() <= kx.abs()).to(torch.float32)
    vertical = 1.0 - horizontal
    slope_h = ky / kx.abs().clamp_min(1e-9) * torch.sign(kx + 1e-12)
    slope_v = kx / ky.abs().clamp_min(1e-9) * torch.sign(ky + 1e-12)
    windows = [lowpass]
    for level, count in enumerate(shears, start=1):
        radial = _cosine_bump(log_radius - level)
        if level == len(shears):
            radial = torch.where(log_radius >= level, 1.0, radial)
        for shear in range(-count, count + 1):
            angular = horizontal * _cosine_bump(count * slope_h - shear)
            if abs(shear) == count:
                angular = angular + vertical * _cosine_bump(count * slope_v - shear)
            windows.append(radial * angular)
        for shear in range(-count + 1, count):
            angular = vertical * _cosine_bump(count * slope_v - shear)
            windows.append(radial * angular)
    return torch.stack(windows)


def _band_basis(windows, kx, ky):
    """Compute four terms from each nonempty normalized window's statistics."""
    radius = (kx.square() + ky.square()).sqrt()
    log_radius = torch.log2(radius.clamp_min(0.5))
    angle = torch.atan2(ky, kx)
    squared = windows.square()
    basis = torch.empty(
        (len(windows), 4, *kx.shape), dtype=torch.complex64, device="cpu"
    )
    for index, power in enumerate(squared):
        weights = power / power.sum()
        center = (weights * log_radius).sum()
        cosine = (weights * torch.cos(2 * angle)).sum()
        sine = (weights * torch.sin(2 * angle)).sum()
        isotropic = math.hypot(cosine.item(), sine.item()) < 0.3
        direction = 0.5 * torch.atan2(sine, cosine)
        radial = log_radius - center
        radial = radial / ((weights * radial.square()).sum().sqrt() + 1e-6)
        angular = (
            torch.remainder(angle - direction + math.pi / 2, math.pi) - math.pi / 2
        )
        if isotropic:
            angular = torch.zeros_like(angle)
            directed = kx / (radius + 1.0)
        else:
            angular = angular / ((weights * angular.square()).sum().sqrt() + 1e-6)
            directed = (kx * torch.cos(direction) + ky * torch.sin(direction)) / (
                radius + 1.0
            )
        basis[index, 0] = power
        basis[index, 1] = power * radial
        basis[index, 2] = power * angular
        basis[index, 3] = 1j * power * directed
    return basis


def build_shearlet_bank(
    size: tuple[int, int] | list[int],
    shears: tuple[int, ...] | list[int] | None = None,
) -> ShearletBank:
    """Return SNO windows and basis terms for a fixed positive (height,width).

    shears contains one positive Python integer per directional radial level;
    an empty tuple or list produces one fullband window.
    Its default is (1,1,2,2,4,4) when max(size)<=128, otherwise
    (1,1,2,2,4,4,8). Each level with m shears contributes 4*m candidates;
    the lowpass is candidate zero. Horizontal candidates run from -m to m,
    followed by vertical interior candidates from -m+1 to m-1. Empty
    windows are pruned without renumbering band_indices.

    Singleton, odd, even and rectangular grids are supported on the same
    unit periodic domain. A conservative allocation guard bounds candidate
    windows plus four complex basis terms to 128,000,000 float32 storage
    elements (512 MB); this is an output bound, not a peak-memory bound.
    Checks occur before allocating frequency grids. Inputs are not modified.
    """
    size = _validate_size(size)
    shears = _resolve_shears(size, shears)
    height, width = size
    candidates = 1 + 4 * sum(shears)
    if candidates * height * (width // 2 + 1) * 9 > _MAX_STORAGE_ELEMENTS:
        raise ValueError(
            "size and shears exceed the 128,000,000-element bank-and-basis budget"
        )
    ky = torch.fft.fftfreq(height, d=1.0 / height, dtype=torch.float32, device="cpu")
    kx = torch.fft.rfftfreq(width, d=1.0 / width, dtype=torch.float32, device="cpu")
    ky, kx = torch.meshgrid(ky, kx, indexing="ij")
    raw = _raw_windows(kx, ky, shears)
    coverage = raw.square().sum(dim=0)
    if not torch.isfinite(coverage).all() or not (coverage > 0).all():
        raise RuntimeError("SNO windows must have finite positive frequency coverage")
    retained = raw.flatten(1).ne(0).any(dim=1)
    indices = retained.nonzero(as_tuple=False).flatten()
    windows = raw[retained] / coverage.sqrt()
    basis = _band_basis(windows, kx, ky)
    if not torch.isfinite(basis).all():
        raise RuntimeError("SNO basis terms must be finite")
    return ShearletBank(windows, basis, indices)
