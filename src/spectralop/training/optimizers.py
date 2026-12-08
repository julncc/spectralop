"""Adam, selective AdamW decay and optional validation-loss plateau scheduling."""

from copy import deepcopy

import torch
from torch import nn

from ..utils import _check_integer, _finite_number


def _options(values, allowed, label):
    """Own one settings dictionary and reject unrecognized keys."""
    if not isinstance(values, dict):
        raise TypeError(f"{label} must be a dictionary")
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {label} settings: {sorted(unknown)}")
    return deepcopy(values)


def _scheduler_config(options, learning_rate):
    options = _options(options, ("name", "factor", "patience", "min_lr"), "scheduler")
    options = {"factor": 0.5, "patience": 20, "min_lr": 1e-6, **options}
    if options.get("name") != "plateau":
        raise ValueError("scheduler.name must be plateau")
    options["factor"] = _finite_number(
        options["factor"], "scheduler.factor", positive=True
    )
    if options["factor"] >= 1:
        raise ValueError("scheduler.factor must be less than one")
    _check_integer(options["patience"], "scheduler.patience", minimum=0)
    options["min_lr"] = _finite_number(
        options["min_lr"], "scheduler.min_lr", positive=False
    )
    if options["min_lr"] > learning_rate:
        raise ValueError("scheduler.min_lr cannot exceed optimizer.lr")
    return options


def optimizer_config(options=None):
    """Validate and copy Adam/AdamW settings, filling explicit defaults.

    AdamW defaults to learning rate 1e-3 and weight decay zero. Adam accepts no
    weight_decay setting. An optional scheduler dictionary must name ``plateau``;
    it defaults to factor 0.5, patience 20 and minimum learning rate 1e-6.
    Gradient clipping and accumulation belong to the Lightning Trainer.
    """
    options = {} if options is None else options
    options = _options(
        options, ("name", "lr", "weight_decay", "scheduler"), "optimizer"
    )
    options = {"name": "adamw", "lr": 1e-3, **options}
    if options["name"] not in ("adam", "adamw"):
        raise ValueError("optimizer.name must be adam or adamw")
    options["lr"] = _finite_number(options["lr"], "optimizer.lr", positive=True)
    if options["name"] == "adamw":
        options["weight_decay"] = _finite_number(
            options.get("weight_decay", 0.0), "optimizer.weight_decay", positive=False
        )
    elif "weight_decay" in options:
        raise ValueError("optimizer.weight_decay requires optimizer.name='adamw'")
    if "scheduler" in options:
        options["scheduler"] = _scheduler_config(options["scheduler"], options["lr"])
    return options


def _decay_groups(model, weight_decay):
    """Exclude biases, normalization parameters and scalar/vector gates from decay."""
    norm_types = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.RMSNorm,
        nn.modules.batchnorm._BatchNorm,
        nn.modules.instancenorm._InstanceNorm,
    )
    norm_parameters = {
        id(parameter)
        for layer in model.modules()
        if isinstance(layer, norm_types)
        for parameter in layer.parameters(recurse=False)
    }
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        excluded = (
            parameter.ndim < 2
            or name.rsplit(".", 1)[-1].endswith("bias")
            or id(parameter) in norm_parameters
        )
        if excluded:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": parameters, "weight_decay": decay_value}
        for parameters, decay_value in ((decay, weight_decay), (no_decay, 0.0))
        if parameters
    ]


def _build_optimizer(model, options):
    if options["name"] == "adam":
        parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("model must have at least one trainable parameter")
        return torch.optim.Adam(parameters, lr=options["lr"])
    groups = _decay_groups(model, options["weight_decay"])
    if not groups:
        raise ValueError("model must have at least one trainable parameter")
    return torch.optim.AdamW(groups, lr=options["lr"], weight_decay=0.0)


def configure_optimizer(model, options=None):
    """Build an optimizer or Lightning optimizer/scheduler dictionary for model.

    Each unique trainable parameter is registered once. AdamW decay applies to
    matrix/kernel weights, including complex Fourier weights, but excludes
    normalization parameters, bias-named parameters and rank-zero/rank-one gates.
    Plateau scheduling monitors ``val_loss`` with absolute threshold zero.
    The caller must run validation and preserve pending observations on resume.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module")
    options = optimizer_config(options)
    optimizer = _build_optimizer(model, options)
    if "scheduler" not in options:
        return optimizer
    settings = options["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=settings["factor"],
        patience=settings["patience"],
        min_lr=settings["min_lr"],
        threshold=0.0,
        threshold_mode="abs",
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
    }
