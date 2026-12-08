"""Construct training callbacks and record rank-zero run metadata."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import torch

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
    callbacks = [RunMetadata(config), checkpoint]
    if config["early_stopping"] is not None:
        callbacks.append(EarlyStopping(
            monitor="val_loss",
            mode="min",
            check_on_train_epoch_end=False,
            **config["early_stopping"],
        ))
    return callbacks, checkpoint
