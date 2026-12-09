"""Construct callbacks and save runtime and resolved architecture metadata."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from neuralop.layers.fno_block import FNOBlocks
from neuralop.layers.spectral_convolution import SpectralConv
import torch

from ..layers.sno_convolution import SNOConv2d
from ..models.backbone import _Operator2d
from ..models.lagrangian import _LagrangianOperator2d
from ..models.unet import _UNetBlocks
from ..utils import write_json
from .configuration import saved_experiment_config


_LAUNCH_VARIABLES = (
    "CUDA_VISIBLE_DEVICES", "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE",
    "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK", "GROUP_RANK",
    "SLURM_NTASKS", "SLURM_NNODES", "SLURM_NTASKS_PER_NODE", "SLURM_PROCID",
    "SLURM_LOCALID", "SLURM_NODEID", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME",
    "OMP_NUM_THREADS", "MKL_NUM_THREADS",
)


def _package_versions():
    """Record installed versions; direct source imports may have no metadata."""
    versions = {
        name: version(name)
        for name in ("torch", "neuraloperator", "lightning", "numpy")
    }
    for name in ("datum", "spectralop"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _execution_info(trainer):
    """Describe the active worker layout and a fixed list of launch variables."""
    environment = getattr(trainer.strategy, "cluster_environment", None)
    backend = None
    if torch.distributed.is_initialized():
        backend = str(torch.distributed.get_backend())
    return {
        "strategy": type(trainer.strategy).__name__,
        "cluster_environment": type(environment).__name__ if environment else None,
        "backend": backend,
        "num_nodes": trainer.num_nodes,
        "devices_per_node": trainer.num_devices,
        "world_size": trainer.world_size,
        "root_device": str(trainer.strategy.root_device),
        "launch_environment": {name: os.environ.get(name) for name in _LAUNCH_VARIABLES},
    }


def _class_name(module):
    """Identify the implementation without including its device or weights."""
    return f"{type(module).__module__}.{type(module).__qualname__}"


def _parameter_counts(module):
    """Count unique real scalar degrees of freedom, including frozen weights."""
    total = 0
    trainable = 0
    for parameter in module.parameters():
        count = parameter.numel() * (2 if parameter.is_complex() else 1)
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "current_trainable": trainable}


def _mlp_description(mlp):
    """Read channel widths, biases, applied activation and dropout probabilities."""
    return {
        "channels": [mlp.fcs[0].in_channels] + [fc.out_channels for fc in mlp.fcs],
        "bias": [fc.bias is not None for fc in mlp.fcs],
        "activation": mlp.non_linearity.__name__ if len(mlp.fcs) > 1 else None,
        "dropout": [layer.p for layer in mlp.dropout] if mlp.dropout else None,
    }


def _skip_description(skip):
    """Describe a pointwise skip by its implementation and parameter shapes."""
    return {
        "class": _class_name(skip),
        "parameters": {name: list(value.shape) for name, value in skip.named_parameters()},
    }


def _spectral_description(layer, spatial_shape):
    """Describe frequency support at the observed grid and its reference grid."""
    if not isinstance(layer, (SNOConv2d, SpectralConv)):
        raise TypeError(f"architecture metadata does not support {_class_name(layer)}")
    height, width = spatial_shape
    description = {
        "class": _class_name(layer),
        "in_channels": layer.in_channels,
        "out_channels": layer.out_channels,
        "weight_shape": list(layer.weight.shape),
    }
    if isinstance(layer, SNOConv2d):
        transfer = tuple(spatial_shape) != layer.size
        bins = ([layer.size[0] - 1, layer.size[1] // 2] if transfer
                else [height, width // 2 + 1])
        description.update({
            "kind": "sno",
            "size": list(layer.size),
            "shears": list(layer.shears),
            "retained_bands": layer.weight.shape[0],
            "basis_terms": ["P", "P * radial", "P * angular", "i * P * directed"],
            "basis_power": "P = window squared",
            "effective_rfft_bins": bins,
            "resolution_transfer": {
                "reference_size": list(layer.size),
                "normalization": "fixed training-grid band statistics",
                "frequency_mapping": "same signed integer modes; zero outside reference support",
                "transferred_cutoff": "abs(ky) < reference_height/2, kx < reference_width/2",
                "active": transfer,
            },
            "bias": False,
            "fft_norm": "forward",
        })
    elif isinstance(layer, SpectralConv):
        description.update({
            "kind": "fno",
            "stored_rfft_modes": list(layer.n_modes),
            "max_rfft_modes": list(layer.max_n_modes),
            "effective_rfft_bins": [min(height, layer.n_modes[0]),
                                    min(width // 2 + 1, layer.n_modes[1])],
            "bias": layer.bias is not None,
            "fft_norm": layer.fft_norm,
            "precision": layer.fno_block_precision,
            "factorization": layer.factorization,
            "implementation": layer.implementation,
            "separable": layer.separable,
        })
    return description


def _blocks_description(blocks):
    """Describe the executing blocks, including replacements and shared steps."""
    if not isinstance(blocks, (_UNetBlocks, FNOBlocks)):
        raise TypeError(f"architecture metadata does not support {_class_name(blocks)}")
    description = {
        "class": _class_name(blocks),
        "execution_steps": blocks.n_layers,
        "unique_blocks": len(blocks.convs),
        "spectral_skips": [_skip_description(skip) for skip in blocks.fno_skips],
    }
    if isinstance(blocks, _UNetBlocks):
        description.update({
            "kind": blocks.variant,
            "activation": "gelu",
            "outer_activation_on_final_step": True,
            "normalization": None,
            "channel_mlps": None,
            "channel_mlp_skips": None,
            "delta": blocks.delta,
            "shared_parameters": blocks.variant == "iu",
            "update": ("x + delta * gelu(W(x) + K(x) + U(x - K(x)))"
                       if blocks.variant == "iu" else "gelu(W(x) + K(x) + U(x - K(x)))"),
            "local_branches": [local.get_extra_state() for local in blocks.unets],
            "local_operations": {
                "convolution": "periodic 3x3", "activation": "gelu",
                "downsample": "average_pool", "upsample": "nearest",
                "encoder_skip": "concatenation", "normalization": None,
                "dropout": None,
            },
        })
    elif isinstance(blocks, FNOBlocks):
        normalization = None
        if blocks.norm is not None:
            normalization = [
                {"class": _class_name(norm), "options": {
                    "eps": 1e-5, "affine": False, "track_running_stats": False,
                    **norm.kwargs,
                }}
                for norm in blocks.norm
            ]
        description.update({
            "kind": "native_fno_blocks",
            "activation": blocks.non_linearity.__name__,
            "outer_activation_on_final_step": False,
            "preactivation": blocks.preactivation,
            "normalization": normalization,
            "channel_mlps": [_mlp_description(mlp) for mlp in blocks.channel_mlp],
            "channel_mlp_skips": [_skip_description(skip) for skip in blocks.channel_mlp_skips],
            "shared_parameters": False,
            "stabilizer": blocks.stabilizer,
            "update": "spectral + linear skip; channel MLP + gated original input",
        })
    return description


def _operator_description(operator, spatial_shape):
    """Read a backbone's effective modules rather than its base factory metadata."""
    embedding = operator.positional_embedding
    coordinates = None
    if embedding is not None:
        coordinates = {
            "class": _class_name(embedding), "channels": embedding.dim,
            "boundaries": [list(bounds) for bounds in embedding.grid_boundaries],
            "endpoint": False,
        }
    return {
        "class": _class_name(operator),
        "in_channels": operator.in_channels,
        "out_channels": operator.out_channels,
        "hidden_channels": operator.hidden_channels,
        "full_spectrum_modes": list(operator.n_modes),
        "automatic_coordinates": coordinates,
        "lifting": _mlp_description(operator.lifting),
        "projection": _mlp_description(operator.projection),
        "blocks": _blocks_description(operator.fno_blocks),
        "spectral_layers": [_spectral_description(layer, spatial_shape)
                            for layer in operator.fno_blocks.convs],
    }


def _transport_description(model, spatial_shape, initial_scale):
    """Record fixed transport semantics without treating learned scale as a default."""
    predictor = model.predictor
    sigma = predictor.sigma
    resolved_sigma = list(predictor.sigma_at(spatial_shape))
    return {
        "streams": predictor.n_streams,
        "scaling_squaring_steps": model.steps,
        "period": 2,
        "pixel_spacing_xy": [2 / spatial_shape[1], 2 / spatial_shape[0]],
        "composition": "exp(v_0) o ... o exp(v_K-1); rightmost acts first",
        "velocity": "periodic centered curl of Gaussian-smoothed streams",
        "map_interpolation": "bilinear",
        "field_interpolation": "bicubic",
        "coordinate_features": ["sin(x)", "cos(x)", "sin(y)", "cos(y)"],
        "coordinate_phases": "2*pi*j/W, 2*pi*i/H; appended to predictor and core inputs",
        "residual_channels": list(model.residual_channels) if model.residual_channels is not None else None,
        "smoothing": {"declared_sigma_pixels": list(sigma) if sigma is not None else None,
                      "resolved_sigma_pixels": resolved_sigma},
        "scale": {"learned": True, "shared_across_streams": True,
                  "declared_constructor_value": initial_scale},
        "predictor": _operator_description(predictor.operator, spatial_shape),
    }


def _resolved_architecture(model, spatial_shape, *, stage, initial_scale=None):
    """Describe supported builders without running them or inspecting weight values.

    config.json remains the reconstruction recipe. This report records effective
    modules at fit start; constructor initialization policies describe construction,
    not the current tensors after pretraining or checkpoint loading. An unavailable
    constructor scale remains None. Counts deduplicate shared parameters and count
    complex elements twice. Buffers are excluded and reported separately in bytes.
    """
    if not isinstance(model, (_Operator2d, _LagrangianOperator2d)):
        raise TypeError("architecture metadata requires a Spectralop model")
    lagrangian = isinstance(model, _LagrangianOperator2d)
    core = model.core if lagrangian else model
    core_description = _operator_description(core, spatial_shape)
    family = core_description["spectral_layers"][0]["kind"]
    has_gates = isinstance(core.fno_blocks, FNOBlocks) or lagrangian
    counts = _parameter_counts(model)
    counts.update({
        "convention": "unique real scalars; each complex element counts twice; excludes buffers",
        "core": _parameter_counts(core),
        "predictor": _parameter_counts(model.predictor) if lagrangian else None,
    })
    return {
        "version": 1,
        "stage": stage,
        "family": "l" + family if lagrangian else family,
        "class": _class_name(model),
        "spatial_shape": list(spatial_shape),
        "input_channels": model.in_channels,
        "output_channels": model.out_channels,
        "core": core_description,
        "transport": _transport_description(model, spatial_shape, initial_scale) if lagrangian else None,
        "initialization_policy": {
            "scope": "constructor policy, not current parameter values",
            "pointwise_and_local_convolutions": "PyTorch Conv reset_parameters",
            "native_fourier": ("normal weights and bias; std=sqrt(2/(Cin+Cout))"
                               if family == "fno" or lagrangian else None),
            "sno": "real normal weights; std=1/(2*Cin); no spectral bias" if family == "sno" else None,
            "soft_gates": "ones" if has_gates else None,
            "core_final_projection": "zeros" if lagrangian else "PyTorch Conv reset_parameters",
            "predictor_final_projection": "zeros" if lagrangian else None,
        },
        "parameter_counts": counts,
        "parameter_dtypes": sorted({str(parameter.dtype) for parameter in model.parameters()}),
        "buffer_bytes": sum(buffer.numel() * buffer.element_size() for buffer in model.buffers()),
        "backend": {"neuraloperator": version("neuraloperator"), "torch": version("torch")},
    }


class ArchitectureMetadata(pl.Callback):
    """Save one resolved report as JSON and embed it in each stage checkpoint.

    Read structure on every rank; only rank zero creates the JSON file. Checkpoint
    hooks use the same snapshot, so later updates to weights do not change it.
    This is an inspection artifact, not a model factory or a new loading guard.
    """

    def __init__(self, config, *, stage="joint_training"):
        self.config = config
        self.stage = stage
        self.report = None

    def on_fit_start(self, trainer, module):
        data = trainer.datamodule.summary
        shape = data["field_description"]["input_shape"][-2:]
        self.report = _resolved_architecture(
            module.model, shape, stage=self.stage,
            initial_scale=self.config["model"]["parameters"].get("scale"),
        )
        self.report["data_grids"] = {
            "source": data["source_field_description"]["shape"][-2:],
            "roles": {role: description["shape"][-2:]
                      for role, description in data["field_descriptions"].items()},
            "spatial_stride": data["spatial_stride"],
            "sampling": "point sampling from the saved source grid after role selection",
        }
        if not trainer.is_global_zero:
            return
        output = Path(self.config["output_dir"])
        if self.stage == "transport_pretraining":
            output = output / "pretraining"
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "architecture.json", self.report)

    def on_save_checkpoint(self, trainer, module, checkpoint):
        if self.report is None:
            raise RuntimeError("architecture metadata requires on_fit_start before checkpoint saving")
        checkpoint["resolved_architecture"] = self.report


class RunMetadata(pl.Callback):
    """Write provenance after data setup, once on global rank zero."""

    def __init__(self, config):
        self.config = config

    def on_fit_start(self, trainer, module):
        if not trainer.is_global_zero:
            return
        write_json(Path(self.config["output_dir"]) / "run.json", {
            "configuration": saved_experiment_config(self.config),
            "data": trainer.datamodule.summary,
            "world_size": trainer.world_size,
            "execution": _execution_info(trainer),
            "precision": "32-true",
            "versions": _package_versions(),
            "python": platform.python_version(),
        })


class PretrainingMetadata(ArchitectureMetadata):
    """Record transport settings and training-pair lineage before optimization."""

    def __init__(self, config):
        super().__init__(config, stage="transport_pretraining")

    def on_fit_start(self, trainer, module):
        super().on_fit_start(trainer, module)
        if not trainer.is_global_zero:
            return
        output = Path(self.config["output_dir"]) / "pretraining"
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "run.json", {
            "stage": "transport_pretraining",
            "epochs": self.config["pretraining"]["epochs"],
            "loss": module.hparams.loss,
            "field_weight": 1.0,
            "velocity_weight": module.hparams.velocity_weight,
            "optimizer": {"name": "adam", "lr": module.hparams.lr, "weight_decay": 0.0},
            "data": trainer.datamodule.summary,
            "world_size": trainer.world_size,
            "execution": _execution_info(trainer),
            "precision": "32-true",
            "versions": _package_versions(),
            "python": platform.python_version(),
        })


def training_callbacks(config):
    """Build metadata, best/last checkpoint and optional early-stop callbacks."""
    checkpoint = ModelCheckpoint(
        dirpath=Path(config["output_dir"]) / "checkpoints",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        filename="best-{epoch:03d}",
    )
    callbacks = [RunMetadata(config), ArchitectureMetadata(config), checkpoint]
    if config["early_stopping"] is not None:
        callbacks.append(EarlyStopping(
            monitor="val_loss",
            mode="min",
            check_on_train_epoch_end=False,
            **config["early_stopping"],
        ))
    return callbacks, checkpoint
