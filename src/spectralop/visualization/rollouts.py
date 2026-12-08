"""Compare numerical solutions and autoregressive predictions on a common grid."""

from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

import numpy as np


def _series(values, label):
    array = np.asarray(values)
    if array.ndim != 3 or min(array.shape) < 1 or array.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a nonempty real array with axes (time, x, y)")
    return array


def _limits(reference, models):
    """Inspect every frame once to fix both color scales before rendering."""
    low = float(reference.min())
    high = float(reference.max())
    if not np.isfinite([low, high]).all():
        raise ValueError("reference contains nonfinite fields")
    error_limit = 0.0
    for name, model in models.items():
        if model.shape != reference.shape:
            raise ValueError(f"{name} must match the reference shape {reference.shape}")
        model_low, model_high = float(model.min()), float(model.max())
        if not np.isfinite([model_low, model_high]).all():
            raise ValueError(f"{name} contains nonfinite fields")
        low, high = min(low, model_low), max(high, model_high)
        for predicted, numerical in zip(model, reference):
            error = np.subtract(predicted, numerical, dtype=np.float64)
            error_limit = max(error_limit, float(np.abs(error).max()))
    if not np.isfinite(error_limit):
        raise ValueError("prediction minus reference exceeds the display range")
    return low, high, error_limit


def _grid(reference, models, indices, frame_numbers, title, channel_label, limits):
    """Build both export layouts using identical scales and x-horizontal orientation."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    low, high, error_limit = limits
    field_cmap = "viridis"
    if low < 0 < high:
        field_cmap = "RdBu_r"
        bound = max(abs(low), abs(high))
        field_scale = (-bound, bound)
    elif low == high:
        margin = abs(low) * 0.05 or 1.0
        field_scale = (low - margin, high + margin)
    else:
        field_scale = (low, high)
    error_bound = error_limit or 1.0
    rows = [("Numerical solution", reference), *models.items()]
    ncols = 2 * len(indices)
    figure = Figure(figsize=(max(6.2, 2.05 * ncols + 0.8), 1.95 * len(rows) + 1.6),
                    dpi=100, layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(len(rows) + 1, ncols,
                               height_ratios=[1] * len(rows) + [0.06])
    figure.suptitle(fill(title, width=15 * ncols + 12), fontsize=12)
    images = []
    headers = []
    zero = np.zeros(reference.shape[1:], dtype=np.float32)
    for row_index, (name, fields) in enumerate(rows):
        row_images = []
        for col_index, index in enumerate(indices):
            field_axis = figure.add_subplot(grid[row_index, 2 * col_index])
            error_axis = figure.add_subplot(grid[row_index, 2 * col_index + 1])
            if col_index == 0:
                field_axis.set_ylabel(fill(name, width=22), fontsize=9)
            for axis in (field_axis, error_axis):
                axis.set_xticks([])
                axis.set_yticks([])
            error = zero if row_index == 0 else np.subtract(
                fields[index], reference[index], dtype=np.float64
            )
            field_image = field_axis.imshow(fields[index].T, origin="lower", cmap=field_cmap,
                                            vmin=field_scale[0], vmax=field_scale[1],
                                            interpolation="nearest")
            error_image = error_axis.imshow(error.T, origin="lower", cmap="PuOr_r",
                                            vmin=-error_bound, vmax=error_bound,
                                            interpolation="nearest")
            if row_index == 0:
                number = frame_numbers[index]
                headers.append((field_axis.set_title(f"Field · step {index + 1}\nframe {number}", fontsize=9),
                                error_axis.set_title(f"Error · step {index + 1}\nframe {number}", fontsize=9)))
            row_images.append((field_image, error_image))
        images.append(row_images)

    field_image, error_image = images[0][0]
    for image, columns, label, ticks in (
        (field_image, slice(0, ncols // 2), channel_label, [low] if low == high else None),
        (error_image, slice(ncols // 2, ncols), "Prediction − reference", [0] if error_limit == 0 else None),
    ):
        color_axis = figure.add_subplot(grid[-1, columns])
        bar = figure.colorbar(image, cax=color_axis, orientation="horizontal", ticks=ticks)
        bar.set_label(label, fontsize=9)
        bar.ax.tick_params(labelsize=8)
    return figure, images, headers


def _gif(path, reference, models, frame_numbers, title, channel_label, limits, fps):
    """Stream indexed frames with one shared palette and a centisecond frame delay."""
    from PIL import GifImagePlugin, Image

    figure, images, headers = _grid(reference, models, [0], frame_numbers,
                                    title, channel_label, limits)
    field_cmap, error_cmap = (image.get_cmap() for image in images[0][0])
    positions = np.linspace(0, 1, 119)
    grays = np.linspace(0, 255, 18, dtype=np.uint8)[:, None].repeat(3, axis=1)
    colors = np.concatenate((field_cmap(positions, bytes=True)[:, :3],
                             error_cmap(positions, bytes=True)[:, :3], grays))
    duration = 10 * round(100 / fps)
    with Image.new("P", (1, 1)) as palette, path.open("wb") as stream:
        palette.putpalette(colors.tobytes())
        for index, number in enumerate(frame_numbers):
            if index:
                headers[0][0].set_text(f"Field · step {index + 1}\nframe {number}")
                headers[0][1].set_text(f"Error · step {index + 1}\nframe {number}")
                images[0][0][0].set_data(reference[index].T)
                for row, fields in enumerate(models.values(), start=1):
                    predicted = fields[index]
                    images[row][0][0].set_data(predicted.T)
                    error = np.subtract(predicted, reference[index], dtype=np.float64)
                    images[row][0][1].set_data(error.T)
            figure.canvas.draw()
            # Freeze the initial axes positions throughout the animation.
            if index == 0:
                figure.set_layout_engine("none")
            with Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB") as rgb:
                with rgb.quantize(palette=palette, dither=Image.Dither.NONE) as indexed:
                    if index == 0:
                        header, _ = GifImagePlugin.getheader(indexed, info={"loop": 0})
                        stream.writelines(header)
                    stream.writelines(GifImagePlugin.getdata(indexed, duration=duration))
        stream.write(b";")  # GIF trailer.
    figure.clear()


def plot_rollouts(output_stem, reference, predictions, *, steps, frame_numbers,
                  title, channel_label, fps=8):
    """Write a snapshot PNG and synchronized GIF and return both paths.

    Supply one channel as an array with axes (time, x, y) for the numerical
    reference and each model label. Every row must refer to the same trajectory,
    time interval, physical quantity and grid. The PNG shows indices in
    `steps` and the GIF shows every supplied frame. Both label frames with
    `frame_numbers`, and use one field scale and one symmetric, signed error
    scale across the entire comparison. `channel_label` can include units.
    FPS is rounded to a 10 ms GIF delay. Encoding uses one rendered frame at
    a time, with a fixed palette for the complete animation.
    """
    reference = _series(reference, "reference")
    if not predictions:
        raise ValueError("predictions must include at least one labeled model")
    models = {name: _series(values, name) for name, values in predictions.items()}
    limits = _limits(reference, models)
    steps = tuple(steps)
    if not steps or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                        or not 0 <= i < len(reference) for i in steps):
        raise ValueError("steps must contain valid integer indices into the rollout")
    frame_numbers = tuple(frame_numbers)
    if len(frame_numbers) != len(reference):
        raise ValueError("frame_numbers must label every rollout frame")
    if isinstance(fps, (bool, np.bool_)) or not np.isfinite(fps) or not 1 <= fps <= 100:
        raise ValueError("fps must be between 1 and 100")

    stem = Path(output_stem)
    png, gif = Path(f"{stem}.png"), Path(f"{stem}.gif")
    stem.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stem.parent, prefix=".rollout-") as staging:
        staged = Path(staging)
        figure, _, _ = _grid(reference, models, steps, frame_numbers, title, channel_label, limits)
        figure.savefig(staged / "snapshot.png")
        figure.clear()
        _gif(staged / "animation.gif", reference, models, frame_numbers, title, channel_label, limits, fps)
        (staged / "snapshot.png").replace(png)
        (staged / "animation.gif").replace(gif)
    return png, gif
