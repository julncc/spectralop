"""Plot the observed epoch losses saved by Lightning's CSV logger.

Training and optional validation can occupy separate sparse rows. Each metric must have
at most one observation per nonnegative integer epoch. Missing observations are
left missing; no smoothing, interpolation or loss recomputation is performed.
"""

import csv
import math
from pathlib import Path

__all__ = ["plot_training_losses"]

_COLUMNS = ("epoch", "train_loss", "val_loss")


def _check_header(columns, required):
    """Require unambiguous epoch and loss columns, allowing other logged metrics."""
    if columns is None or not set(required).issubset(columns):
        names = ", ".join(required[:-1]) + " and " + required[-1]
        raise ValueError(f"metrics CSV requires {names} columns")
    if len(columns) != len(set(columns)):
        raise ValueError("metrics CSV column names must be unique")


def _epoch(value, row):
    """Parse one explicit nonnegative integer epoch."""
    try:
        epoch = int(value)
    except ValueError as error:
        raise ValueError(f"metrics CSV row {row}: epoch must be an integer") from error
    if epoch < 0:
        raise ValueError(f"metrics CSV row {row}: epoch must be nonnegative")
    return epoch


def _loss(value, metric, row):
    """Parse one finite nonnegative observed loss without changing its scale."""
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"metrics CSV row {row}: {metric} must be numeric") from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"metrics CSV row {row}: {metric} must be finite and nonnegative")
    return result


def _read_losses(path, *, validation=True):
    """Collect unique observations from each metric's sparse CSV rows."""
    if not isinstance(validation, bool):
        raise TypeError("validation must be a boolean")
    required = _COLUMNS if validation else _COLUMNS[:2]
    series = {metric: {} for metric in required[1:]}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        _check_header(reader.fieldnames, required)
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"metrics CSV row {line} does not match its header")
            observed = [metric for metric in series if row[metric].strip()]
            if not observed:
                continue
            epoch = _epoch(row["epoch"], line)
            for metric in observed:
                if epoch in series[metric]:
                    raise ValueError(f"duplicate {metric} observation at epoch {epoch}")
                series[metric][epoch] = _loss(row[metric], metric, line)
    for metric, observations in series.items():
        if not observations:
            raise ValueError(f"metrics CSV needs at least one {metric} observation")
    return series


def plot_training_losses(path, *, loss="mse", validation=True):
    """Return a headless Figure and Axes showing the saved epoch losses.

    ``path`` is a Lightning metrics CSV with epoch, train_loss and val_loss
    columns. Nonblank losses must be finite and nonnegative. Plot each series
    at its observed zero-based epochs in ascending order, without filling gaps.
    ``loss`` is ``"mse"``, ``"mae"`` or ``"relative_l2"`` and controls only
    the y-axis label.
    Set ``validation=False`` for training-only stages: require only epoch and
    train_loss columns and ignore any validation observations. The default
    requires at least one observation for both training and validation.

    Import Matplotlib lazily. Do not change its global backend, open a window,
    save files or register a pyplot figure. The caller owns the returned figure
    and can save it explicitly with ``figure.savefig(...)``.
    """
    labels_by_loss = {
        "mse": "Mean squared error", "mae": "Mean absolute error",
        "relative_l2": "Relative L2 error",
    }
    if not isinstance(loss, str) or loss not in labels_by_loss:
        raise ValueError("loss must be mse, mae or relative_l2")
    series = _read_losses(path, validation=validation)
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    labels = {"train_loss": "Train", "val_loss": "Validation"}
    for metric in series:
        observations = sorted(series[metric].items())
        epochs, values = zip(*observations)
        axes.plot(epochs, values, marker="o", label=labels[metric])
    axes.set_xlabel("Epoch")
    axes.set_ylabel(labels_by_loss[loss])
    axes.set_title("Training and validation loss" if validation else "Training loss")
    axes.grid(True, alpha=0.3)
    axes.legend()
    return figure, axes
