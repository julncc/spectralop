"""Adam/AdamW with explicit decay groups and optional epoch/plateau scheduling."""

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


def _plateau_config(options, learning_rate):
    """Validate validation-loss reductions with an explicit minimum rate."""
    options = _options(options, ("name", "factor", "patience", "min_lr"), "scheduler")
    options = {"factor": 0.5, "patience": 20, "min_lr": 1e-6, **options}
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


def _step_config(options):
    """Require an explicit epoch interval and a finite multiplicative decay."""
    options = _options(options, ("name", "step_size", "gamma"), "scheduler")
    if "step_size" not in options:
        raise ValueError("scheduler.step_size is required for step scheduling")
    _check_integer(options["step_size"], "scheduler.step_size")
    options["gamma"] = _finite_number(
        options.get("gamma", 0.5), "scheduler.gamma", positive=True,
    )
    if options["gamma"] >= 1:
        raise ValueError("scheduler.gamma must be less than one")
    return options


def _scheduler_config(options, learning_rate):
    """Select one scheduling policy without mixing its numerical controls."""
    if not isinstance(options, dict):
        raise TypeError("scheduler must be a dictionary")
    if options.get("name") == "step":
        return _step_config(options)
    if options.get("name") == "plateau":
        return _plateau_config(options, learning_rate)
    raise ValueError("scheduler.name must be step or plateau")


def optimizer_config(options=None):
    """Validate and copy Adam/AdamW settings, filling explicit defaults.

    Defaults are AdamW, learning rate 1e-3 and weight decay zero. Both optimizers
    accept a finite nonnegative weight_decay. Adam adds decay to the gradient
    before updating its moments; AdamW applies decay separately from the gradient.
    decay_policy selects ``all`` trainable parameters or ``selective`` decay,
    which exempts biases, normalization parameters and scalars/vectors.
    Adam defaults to ``all``; AdamW defaults to ``selective``. Zero weight_decay
    disables regularization under either policy. Resolved settings record the
    policy even when decay is zero.

    An optional scheduler dictionary names ``step`` or ``plateau``.
    Step scheduling requires a positive integer step_size measured
    in completed joint-training epochs; gamma defaults to 0.5 and must lie
    strictly between zero and one. Its interval is independent of the epoch
    budget and is never rescaled implicitly. Plateau defaults to factor 0.5,
    patience 20 and minimum learning rate 1e-6. Omission disables scheduling.
    Gradient clipping and accumulation belong to the Lightning Trainer.
    """
    options = {} if options is None else options
    options = _options(
        options, ("name", "lr", "weight_decay", "decay_policy", "scheduler"), "optimizer"
    )
    options = {"name": "adamw", "lr": 1e-3, **options}
    if options["name"] not in ("adam", "adamw"):
        raise ValueError("optimizer.name must be adam or adamw")
    options["lr"] = _finite_number(options["lr"], "optimizer.lr", positive=True)
    options["weight_decay"] = _finite_number(
        options.get("weight_decay", 0.0), "optimizer.weight_decay", positive=False
    )
    default_policy = "all" if options["name"] == "adam" else "selective"
    options["decay_policy"] = options.get("decay_policy", default_policy)
    if options["decay_policy"] not in ("all", "selective"):
        raise ValueError("optimizer.decay_policy must be all or selective")
    if "scheduler" in options:
        options["scheduler"] = _scheduler_config(options["scheduler"], options["lr"])
    return options


def _selective_decay_groups(model, weight_decay):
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
    """Apply the selected grouping independently of the optimizer's decay rule."""
    if options["decay_policy"] == "all":
        parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        groups = []
        if parameters:
            groups.append({"params": parameters, "weight_decay": options["weight_decay"]})
    else:
        groups = _selective_decay_groups(model, options["weight_decay"])
    if not groups:
        raise ValueError("model must have at least one trainable parameter")
    optimizer = torch.optim.Adam if options["name"] == "adam" else torch.optim.AdamW
    return optimizer(groups, lr=options["lr"], weight_decay=0.0)


def configure_optimizer(model, options=None):
    """Build an optimizer or Lightning optimizer/scheduler dictionary for model.

    Each unique trainable parameter is registered once; frozen parameters are
    excluded. ``all`` applies weight_decay to every such parameter. ``selective``
    applies it to matrix/kernel weights, including complex Fourier weights, but
    exempts normalization parameters, names ending in bias and scalars/vectors.
    Group selection is independent of the optimizer: Adam uses coupled L2 decay,
    while AdamW uses decoupled weight decay. A parameter without a gradient is
    skipped by either optimizer, including its decay update.
    Plateau scheduling monitors ``val_loss`` with absolute threshold zero.
    The caller must run validation and preserve pending observations on resume.
    StepLR needs no validation metric: after each step_size completed epochs,
    multiply all group rates by gamma. For zero-based training epoch e, its
    rate is initial_lr * gamma**floor(e / step_size). Lightning steps once per
    epoch, independently of batch count or gradient accumulation, and restores
    scheduler progress from checkpoints. There is no minimum rate for StepLR.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module")
    options = optimizer_config(options)
    optimizer = _build_optimizer(model, options)
    if "scheduler" not in options:
        return optimizer
    settings = options["scheduler"]
    if settings["name"] == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=settings["step_size"], gamma=settings["gamma"],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
        }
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
