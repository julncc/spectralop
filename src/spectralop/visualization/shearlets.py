"""Inspect fixed shearlet windows on the discrete frequency grid.

These figures show the stored windows, not spatial wavelets or a learned SNO
multiplier. Missing negative-kx interior frequencies are mirrored with ky also
reversed. Stored zero and Nyquist columns remain unchanged; no inverse-FFT
projection repairs their possible asymmetry. Matplotlib loads only when a
figure is requested. Rendering never shows, saves or changes a bank implicitly.
"""

import math

import torch

from ..layers.shearlet_bank import ShearletBank, _validate_size

__all__ = ["plot_shearlet_bank"]


def _checked_windows(bank, size, bands):
    """Validate the display inputs without requiring normalized coverage."""
    if not isinstance(bank, ShearletBank):
        raise TypeError("bank must be a ShearletBank")
    windows = bank.windows
    if not isinstance(windows, torch.Tensor):
        raise TypeError("bank.windows must be a PyTorch tensor")
    if windows.dtype not in (torch.float32, torch.float64):
        raise TypeError("bank.windows must have float32 or float64 dtype")
    height, width = size
    if (
        windows.ndim != 3
        or windows.shape[0] == 0
        or tuple(windows.shape[1:]) != (height, width // 2 + 1)
    ):
        raise ValueError(
            "bank.windows must have shape (bands, height, width//2+1) matching size"
        )
    if not torch.isfinite(windows).all() or (windows < 0).any():
        raise ValueError("bank.windows must contain finite nonnegative values")
    indices = bank.band_indices
    if not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64:
        raise TypeError("bank.band_indices must be an int64 tensor")
    if indices.ndim != 1 or len(indices) != len(windows):
        raise ValueError("bank.band_indices must have one ID per window")
    identifiers = indices.detach().cpu().tolist()
    if any(index < 0 for index in identifiers) or len(set(identifiers)) != len(
        identifiers
    ):
        raise ValueError("bank.band_indices must contain unique nonnegative IDs")
    if not isinstance(bands, (tuple, list)):
        raise TypeError("bands must be a tuple or list of candidate band IDs")
    for index in bands:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("bands must contain Python integer candidate IDs")
        if index not in identifiers:
            raise ValueError(f"band {index} is not present; choose from {identifiers}")
    return windows.detach().to(device="cpu", dtype=torch.float64), identifiers


def _centered_plane(half, width):
    """Mirror missing rFFT columns, preserving stored boundary values exactly."""
    rows = (-torch.arange(half.shape[0], device="cpu")) % half.shape[0]
    negative = half[rows, 1 : (width + 1) // 2].flip(-1)
    full = torch.cat((half, negative), dim=-1)
    return torch.fft.fftshift(full, dim=(-2, -1)).numpy()


def plot_shearlet_bank(bank, *, size, bands=()):
    """Return (figure, axes) showing a bank's actual frequency-space coverage.

    size=(height,width) is the original spatial size, required because the
    stored rFFT width cannot distinguish an odd width from an even one. bank
    is a ShearletBank; only windows and band_indices are read. Windows must be
    finite nonnegative float32/float64 tensors with the matching half-grid.
    Candidate IDs must be unique nonnegative int64 values, one per window.

    axes is a flat list in this order:
    1. The strongest squared window at each frequency. Colors identify retained
       bands, with original candidate IDs on the colorbar. Ties select the first
       stored band. Uncovered pixels are white rather than assigned to a band.
    2. The raw sum of squared windows, whose normalization target is one. Its
       title reports the largest absolute deviation from one.
    3. One squared-window image per requested bands entry, in the given order.
       bands is a tuple/list of original candidate IDs, not retained positions.

    Frequencies are centered integer cycles per domain, with kx horizontal and
    ky increasing upward. Complete only the missing negative-kx interior by
    psi(ky,-kx)=psi(-ky,kx), then fftshift both axes. For even width, the displayed
    -width/2 column aliases the stored +width/2 column; keep its values verbatim.
    This is a raw-window display, not a claim of real-filter symmetry at zero
    or Nyquist. Do not recompute, symmetrize or renormalize the supplied bank.
    The strongest-band panel hides overlap; selected powers show the actual
    taper, and the summed power diagnoses gaps or excess coverage.

    Detach and inspect on CPU in float64 without changing tensors, gradients or
    RNG state. Allow nonunit and zero coverage for debugging. Squared powers and
    their sum must remain finite in float64. Color limits start at zero and end
    at max(1, displayed maximum), so excess values are not clipped. Matplotlib
    is optional: install spectralop[visualization]. No show/save call or backend
    change occurs here. Use figure.savefig(...) or pyplot.show() explicitly,
    and close the returned figure when finished. CPU rendering is verified.
    """
    size = _validate_size(size)
    windows, identifiers = _checked_windows(bank, size, bands)
    powers = windows.square()
    coverage = powers.sum(dim=0)
    if not torch.isfinite(coverage).all():
        raise ValueError("squared window coverage must be finite in float64")

    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    import numpy as np

    height, width = size
    extent = (
        -(width // 2) - 0.5,
        (width - 1) // 2 + 0.5,
        -(height // 2) - 0.5,
        (height - 1) // 2 + 0.5,
    )
    count = 2 + len(bands)
    columns = min(count, 3)
    rows = math.ceil(count / columns)
    figure = plt.figure(figsize=(5 * columns, 4.5 * rows), layout="constrained")
    axes = [figure.add_subplot(rows, columns, index + 1) for index in range(count)]
    figure.suptitle(
        f"Shearlet frequency coverage — {height} × {width}\n"
        "Stored rFFT windows with mirrored missing frequencies"
    )
    for axis in axes:
        axis.set_xlabel(r"$k_x$ (cycles/domain)")
        axis.set_ylabel(r"$k_y$ (cycles/domain)")

    total = _centered_plane(coverage, width)
    strongest = _centered_plane(powers.argmax(dim=0), width)
    strongest = np.ma.masked_where(total == 0, strongest)
    colors = plt.get_cmap("turbo", len(identifiers)).with_extremes(bad="white")
    boundaries = np.arange(len(identifiers) + 1) - 0.5
    image = axes[0].imshow(
        strongest,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=colors,
        norm=BoundaryNorm(boundaries, colors.N),
    )
    ticks = np.linspace(0, len(identifiers) - 1, min(len(identifiers), 12), dtype=int)
    colorbar = figure.colorbar(image, ax=axes[0], ticks=ticks)
    colorbar.ax.set_yticklabels([str(identifiers[index]) for index in ticks])
    colorbar.set_label("Candidate band ID")
    axes[0].set_title(f"Strongest band ({len(identifiers)} retained)")

    error = float((coverage - 1).abs().max())
    panels = [(total, f"Total squared coverage\nmax |sum − 1| = {error:.2e}")]
    for identifier in bands:
        position = identifiers.index(identifier)
        panels.append(
            (
                _centered_plane(powers[position], width),
                f"Band {identifier}: squared window",
            )
        )
    for axis, (values, title) in zip(axes[1:], panels):
        image = axis.imshow(
            values,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=max(1.0, float(values.max())),
        )
        axis.set_title(title)
        figure.colorbar(image, ax=axis, label="Squared-window weight")
    return figure, axes
