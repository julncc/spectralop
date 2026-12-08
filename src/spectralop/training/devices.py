"""Map explicit devices and launcher environments to Lightning settings.

Device counts are per node, while GPU indices address the visible CUDA list.
An explicit GPU request never falls back to CPU. Multi-node runs use DDP even
with one device per node. Automatic environment selection remains Lightning's
responsibility; an explicit override selects LightningEnvironment without
rewriting scheduler variables. External world sizes and ranks are checked
before preparing data or creating output files.
"""

import os

from lightning.fabric.plugins.environments import (
    LightningEnvironment,
    SLURMEnvironment,
    TorchElasticEnvironment,
)
from lightning.pytorch.strategies import DDPStrategy
import torch

from ..utils import _check_integer

__all__ = ["check_devices", "trainer_options"]


def check_devices(devices, accelerator):
    """Validate a count or visible GPU indices without inspecting hardware."""
    if isinstance(devices, list):
        if accelerator != "gpu":
            raise ValueError("a trainer.devices index list requires accelerator='gpu'")
        if not devices:
            raise ValueError("trainer.devices must not be empty")
        for index in devices:
            _check_integer(index, "trainer.devices index", minimum=0)
        if len(set(devices)) != len(devices):
            raise ValueError("trainer.devices indices must be unique")
        return
    _check_integer(devices, "trainer.devices", minimum=-1)
    if devices == -1 and accelerator == "gpu":
        return
    if devices < 1:
        raise ValueError(
            "trainer.devices must be positive; -1 requires accelerator='gpu'"
        )


def _cuda_devices(devices):
    """Resolve all-visible selection and reject unavailable CUDA devices."""
    if not torch.cuda.is_available():
        raise ValueError("requested GPU devices, but CUDA is unavailable")
    available = torch.cuda.device_count()
    if devices == -1:
        devices = available
    if isinstance(devices, list):
        if any(index >= available for index in devices):
            raise ValueError(
                f"trainer.devices index exceeds {available} visible CUDA devices"
            )
        return list(devices)
    if not 1 <= devices <= available:
        raise ValueError(
            f"trainer.devices count exceeds {available} visible CUDA devices"
        )
    return devices


def _environment_integers():
    """Read the standard launcher counts and ranks without changing them."""
    values = {}
    for name in (
        "WORLD_SIZE", "LOCAL_WORLD_SIZE", "LOCAL_RANK",
        "NODE_RANK", "GROUP_RANK", "RANK",
    ):
        if name not in os.environ:
            continue
        try:
            values[name] = int(os.environ[name])
        except ValueError as error:
            raise ValueError(f"{name} must be an integer") from error
    return values


def _check_worker_counts(values, devices, num_nodes):
    """Require declared external worker counts to match the request."""
    for name, expected in (
        ("WORLD_SIZE", devices * num_nodes), ("LOCAL_WORLD_SIZE", devices),
    ):
        if name in values and values[name] != expected:
            raise ValueError(
                f"{name} must equal configured {expected}, got {values[name]}"
            )


def _check_rank_bounds(local_rank, node_rank, rank, devices, num_nodes):
    """Require each process identity to fall within the configured world."""
    if not 0 <= local_rank < devices:
        raise ValueError("local rank must index the configured devices per node")
    if not 0 <= node_rank < num_nodes:
        raise ValueError("node rank must be less than configured num_nodes")
    if not 0 <= rank < devices * num_nodes:
        raise ValueError("global rank must be less than configured total world size")


def _check_slurm_environment(devices, num_nodes):
    """Validate scheduler counts and bounds, allowing cyclic task placement."""
    environment = SLURMEnvironment()
    environment.validate_settings(num_devices=devices, num_nodes=num_nodes)
    if environment.world_size() != devices * num_nodes:
        raise ValueError("SLURM_NTASKS must equal devices per node times num_nodes")
    _check_rank_bounds(
        environment.local_rank(), environment.node_rank(),
        environment.global_rank(), devices, num_nodes,
    )


def _check_external_environment(devices, num_nodes, *, elastic):
    """Validate contiguous ranks supplied to TorchElastic or Lightning."""
    values = _environment_integers()
    _check_worker_counts(values, devices, num_nodes)
    local_rank = values.get("LOCAL_RANK", 0)
    node_rank = values.get("GROUP_RANK", 0)
    if not elastic:
        node_rank = values.get("NODE_RANK", node_rank)
    rank = values.get("RANK", node_rank * devices + local_rank)
    _check_rank_bounds(local_rank, node_rank, rank, devices, num_nodes)
    if rank != node_rank * devices + local_rank:
        raise ValueError("global rank must equal node rank times devices plus local rank")


def _check_launch_environment(devices, num_nodes, lightning_launcher):
    """Check ranks using the same environment precedence as Lightning."""
    elastic = TorchElasticEnvironment.detect()
    if not elastic and not lightning_launcher and SLURMEnvironment.detect():
        _check_slurm_environment(devices, num_nodes)
    elif elastic or any(
        name in os.environ for name in ("LOCAL_RANK", "NODE_RANK", "GROUP_RANK")
    ):
        _check_external_environment(
            devices, num_nodes, elastic=elastic and not lightning_launcher,
        )


def _strategy(distributed, lightning_launcher):
    """Select ordinary DDP or an explicitly owned Lightning launcher."""
    if lightning_launcher:
        if not distributed:
            raise ValueError("trainer.lightning_launcher requires distributed training")
        return DDPStrategy(
            cluster_environment=LightningEnvironment(),
            find_unused_parameters=False,
        )
    return "ddp" if distributed else "auto"


def trainer_options(trainer):
    """Resolve a validated Trainer request without mutating it or the environment.

    This operation probes CUDA only for GPU requests. It does not launch workers,
    load data or create files. Ordinary Trainer controls pass through unchanged.
    """
    options = dict(trainer)
    lightning_launcher = options.pop("lightning_launcher")
    devices = options["devices"]
    if options["accelerator"] == "gpu":
        devices = _cuda_devices(devices)
    count = len(devices) if isinstance(devices, list) else devices
    _check_launch_environment(count, options["num_nodes"], lightning_launcher)
    distributed = count * options["num_nodes"] > 1
    options["devices"] = devices
    options["strategy"] = _strategy(distributed, lightning_launcher)
    return options
