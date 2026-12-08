"""Autoregressive next-frame forecasts and numerical field errors."""

import numpy as np
import torch

from ..utils import _check_integer


def _real_array(value, name, ndim):
    array = np.asarray(value)
    if array.ndim != ndim or 0 in array.shape:
        raise ValueError(f"{name} must have {ndim} nonempty axes")
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numbers")
    return array


def autoregressive_rollout(model, history_frames, steps, *, device):
    """Yield independent float32 (C,X,Y) forecasts after the supplied (H,C,X,Y) history.

    The model is placed in evaluation mode on the requested device. Its inputs
    use the same oldest-first (1,H*C,X,Y) packing as trajectory_pairs. Each
    complete predicted state becomes the newest input to the next forecast.
    """
    _check_integer(steps, "steps")
    history = _real_array(history_frames, "history_frames", 4)
    history = np.array(history, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(history).all():
        raise ValueError("history_frames must contain finite float32 values")
    model.to(device).eval()
    window = torch.from_numpy(history).to(device)
    channels, nx, ny = history.shape[1:]
    for step in range(1, steps + 1):
        with torch.inference_mode():
            forecast = model(window.reshape(1, -1, nx, ny))
            if not isinstance(forecast, torch.Tensor) or not forecast.is_floating_point():
                raise TypeError("model must return a real floating-point tensor")
            if forecast.shape != (1, channels, nx, ny):
                raise ValueError(f"model output must have shape {(1, channels, nx, ny)}")
            forecast = forecast.to(dtype=torch.float32)
            frame = forecast[0].to("cpu", copy=True).numpy()
            if not np.isfinite(frame).all():
                raise ValueError(f"nonfinite rollout prediction at forecast step {step}")
            window = torch.cat((window[1:], forecast), dim=0)
        yield frame


def _window_mean(values, width):
    """Box means on valid spatial windows from a padded summed-area table."""
    if width == 1:
        return values
    size = values.shape
    sums = np.zeros((size[0], size[1] + 1, size[2] + 1), dtype=np.float64)
    interior = sums[:, 1:, 1:]
    np.cumsum(values, axis=2, out=interior)
    np.cumsum(interior, axis=1, out=interior)
    total = sums[:, width:, width:] - sums[:, :-width, width:]
    total -= sums[:, width:, :-width] - sums[:, :-width, :-width]
    return total / (width * width)


def _ssim(prediction, reference, ranges):
    width = min(7, *reference.shape[1:])
    if width % 2 == 0:
        width -= 1
    # Subtract a fixed channel offset before differencing second moments.
    # This retains small spatial variations around large physical means.
    p_offset = prediction[:, :1, :1]
    r_offset = reference[:, :1, :1]
    p, r = prediction - p_offset, reference - r_offset
    p_mean, r_mean = _window_mean(p, width), _window_mean(r, width)
    n = width * width
    correction = n / (n - 1) if n > 1 else 1.0
    p_var = np.maximum(_window_mean(p * p, width) - p_mean**2, 0) * correction
    r_var = np.maximum(_window_mean(r * r, width) - r_mean**2, 0) * correction
    covariance = (_window_mean(p * r, width) - p_mean * r_mean) * correction
    p_mean, r_mean = p_mean + p_offset, r_mean + r_offset
    c1 = (0.01 * ranges[:, None, None]) ** 2
    c2 = (0.03 * ranges[:, None, None]) ** 2
    mean_denominator = p_mean**2 + r_mean**2 + c1
    variance_denominator = p_var + r_var + c2
    # For zero reference range, the continuous C1,C2 -> 0 limits are 1
    # when both local means vanish or both local variances vanish.
    luminance = np.divide(2 * p_mean * r_mean + c1, mean_denominator,
                          out=np.ones_like(p_mean), where=mean_denominator != 0)
    structure = np.divide(2 * covariance + c2, variance_denominator,
                          out=np.ones_like(p_mean), where=variance_denominator != 0)
    return float(np.mean(luminance * structure))


def frame_metrics(prediction, reference, *, data_ranges):
    """Score two real (C,X,Y) frames with discrete L2, relative L2, MAE and SSIM.

    L2 is the Euclidean norm of all channel/grid errors. Relative L2 divides
    by the reference norm. Two zero fields have relative error zero. Any error
    against a zero reference has undefined relative L2, returned as None.
    MAE averages absolute errors over all channel/grid entries.

    SSIM averages local scores over channels and valid spatial windows. It
    uses uniform 7x7 windows, sample covariance and K1=0.01, K2=0.03. Supply
    one fixed numerical-reference range (max minus min) per channel, e.g. over
    the whole trajectory. Smaller images use the largest fitting odd window.
    One-pixel windows use zero local variances. A zero range requires a
    constant reference channel and uses the limit as the range tends to zero.
    """
    p = _real_array(prediction, "prediction", 3).astype(np.float64, copy=False)
    r = _real_array(reference, "reference", 3).astype(np.float64, copy=False)
    if p.shape != r.shape:
        raise ValueError("prediction and reference must have the same (C,X,Y) shape")
    ranges = _real_array(data_ranges, "data_ranges", 1).astype(np.float64, copy=False)
    if ranges.shape != (r.shape[0],) or not np.isfinite(ranges).all() or np.any(ranges < 0):
        raise ValueError("data_ranges must give one finite nonnegative range per channel")
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError("prediction and reference must be finite")
    if np.any(ranges == 0) and np.any(np.ptp(r[ranges == 0], axis=(1, 2)) != 0):
        raise ValueError("zero data_ranges require constant reference channels")
    error = p - r
    l2 = float(np.sqrt(np.sum(error**2)))
    norm = float(np.sqrt(np.sum(r**2)))
    relative = l2 / norm if norm else None
    if l2 == 0:
        relative = 0.0
    return {
        "l2": l2,
        "relative_l2": relative,
        "mae": float(np.mean(np.abs(error))),
        "ssim": _ssim(p, r, ranges),
    }
