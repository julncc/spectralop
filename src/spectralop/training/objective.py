"""Scalar supervised losses for explicit float32 field predictions."""

import torch
from torch import nn
from torch.nn import functional as F


def _check_field(value, name):
    """Check tensor declarations without casting, reshaping or reading values."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a PyTorch tensor")
    if value.ndim != 4 or any(size == 0 for size in value.shape):
        raise ValueError(
            f"{name} must have nonempty shape (batch, channels, height, width)"
        )
    if value.dtype != torch.float32:
        raise TypeError(f"{name} must have float32 dtype")


def _check_finite(value, name):
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def _relative_l2(prediction, targets):
    """Average per-example norm ratios, rejecting undefined zero targets."""
    prediction = prediction.flatten(1).to(torch.float64)
    targets = targets.flatten(1).to(torch.float64)
    target_norm = torch.linalg.vector_norm(targets, dim=1)
    if (target_norm == 0).any():
        raise ValueError("relative_l2 requires a nonzero target norm for every example")
    error_norm = torch.linalg.vector_norm(prediction - targets, dim=1)
    return (error_norm / target_norm).mean().to(torch.float32)


class Objective(nn.Module):
    """Compute a scalar supervised loss for equal-shaped BCHW fields.

    ``loss="mse"`` averages squared errors over every element; ``loss="mae"``
    averages absolute errors. ``loss="relative_l2"`` computes
    mean_b(||prediction[b] - targets[b]||_2 / ||targets[b]||_2), taking each
    unsquared norm jointly over channels, height and width. Examples have equal
    weight; this is not a single ratio of norms over the entire batch.

    Relative L2 requires a nonzero target norm for every example, even for an
    exact zero prediction. There is no epsilon, denominator floor or skipped
    example. Subtraction and norms use float64 to avoid intermediate overflow
    or underflow for finite float32 fields; the scalar result is float32.
    At exact agreement with a nonzero target, autograd uses a zero subgradient.

    Predictions and targets must be finite float32 tensors with exactly equal
    nonempty BCHW shapes and devices. No broadcasting, input conversion, data
    normalization or channel insertion is inferred. Reject a loss not finite
    in float32. This does not guarantee representable float32 gradients for
    extremely small target norms or for arbitrary upstream models.
    """

    def __init__(self, loss="mse"):
        super().__init__()
        if not isinstance(loss, str) or loss not in ("mse", "mae", "relative_l2"):
            raise ValueError("loss must be 'mse', 'mae' or 'relative_l2'")
        self.loss = loss

    def forward(self, prediction, targets):
        _check_field(prediction, "prediction")
        _check_field(targets, "targets")
        if prediction.shape != targets.shape:
            raise ValueError(
                "prediction shape must exactly match targets; broadcasting is unsupported"
            )
        if prediction.device != targets.device:
            raise ValueError("prediction and targets must be on the same device")
        _check_finite(prediction, "prediction")
        _check_finite(targets, "targets")
        if self.loss == "relative_l2":
            loss = _relative_l2(prediction, targets)
        else:
            loss_function = F.mse_loss if self.loss == "mse" else F.l1_loss
            loss = loss_function(prediction, targets)
        if not torch.isfinite(loss):
            raise ValueError("loss must be finite in float32")
        return loss
