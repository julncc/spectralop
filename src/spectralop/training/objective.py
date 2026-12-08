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


class Objective(nn.Module):
    """Average squared or absolute errors over every BCHW element equally.

    ``loss="mse"`` computes mean squared error; ``loss="mae"`` computes mean
    absolute error. Predictions and targets must be finite float32 tensors with
    exactly equal nonempty BCHW shapes and devices. No broadcasting, conversion,
    normalization or channel insertion is inferred. A finite input can still
    overflow its loss; reject a nonfinite reduction before returning it.
    """

    def __init__(self, loss="mse"):
        super().__init__()
        if not isinstance(loss, str) or loss not in ("mse", "mae"):
            raise ValueError("loss must be 'mse' or 'mae'")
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
        loss_function = F.mse_loss if self.loss == "mse" else F.l1_loss
        loss = loss_function(prediction, targets)
        if not torch.isfinite(loss):
            raise ValueError("loss must be finite in float32")
        return loss
