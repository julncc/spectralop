"""Prepare saved scientific folds and load their configured sequence datasets.

Saved roles are selected before slicing. Joint training chooses all next-frame
windows or one initial-history rollout per trajectory, without normalization.
Validation independently chooses next-frame windows or one initial-history
rollout per trajectory. The pairing module snapshots each selected trajectory
view once and copies windows only when accessed. Each saved role has an explicit
spatial stride; source coordinates must agree before different views are sampled.
Test fields supply no fitting pairs. Metadata describes all configured views
from the verified selected source geometry without reading unselected fields.
Lightning's distributed sampler may repeat samples to give every rank the same
sample count. Validation loss includes these repetitions; it is not necessarily
the mean over unique validation samples. Padding never changes saved fold roles.

Each fresh experiment owns a complete Datum preparation at its root. An existing
source is verified and copied independently; a missing source is generated
directly into the experiment when a recipe is supplied. Existing sources must
match the requested source and split exactly; generation workers may differ.
Lightning prepares these files on global rank zero before every rank loads the
experiment's saved memberships. Datum eagerly verifies all saved arrays.
"""

import hashlib
import json
from pathlib import Path
import shutil

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader

from datum.config import GeneratedSourceConfig
from datum.preparation import load_prepared, prepare_generated
from ..utils import _check_resolution, read_json, write_json
from .configuration import saved_experiment_config, split_config
from .trajectory_pairs import (
    _check_description, _spatial_description, trajectory_pairs, trajectory_rollout,
)

__all__ = ["TrajectoryData"]


def _generate_preparation(generate, output):
    """Generate scientific arrays and saved roles directly into the experiment."""
    prepare_generated(
        GeneratedSourceConfig(**generate["source"]),
        output,
        split=split_config(generate["split"]),
        workers=generate["workers"],
    )


def _preparation_checksum(root):
    """Identify the manifest that binds the preparation's scientific artifacts."""
    return hashlib.sha256((root / "preparation.json").read_bytes()).hexdigest()


def _copy_preparation(source, output, requested):
    """Copy only verified scientific artifacts into independent experiment files."""
    load_prepared(source)
    _check_generation_request(read_json(source / "preparation.json"), requested)
    expected = _preparation_checksum(source)
    output.mkdir()
    shutil.copytree(source / "data", output / "data")
    for name in ("split.csv", "folds.csv", "preparation.json"):
        shutil.copy2(source / name, output / name)
    load_prepared(output)
    if _preparation_checksum(output) != expected:
        raise ValueError("copied preparation differs from the verified source")
    _check_generation_request(read_json(output / "preparation.json"), requested)


def _prepare_source(data, output):
    """Import existing scientific data or generate it at the experiment root."""
    source = Path(data["path"])
    if not source.exists() and data["generate"] is None:
        raise FileNotFoundError(
            f"data.path does not exist and data.generate is absent: {source}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        _copy_preparation(source, output, data["generate"])
    else:
        _generate_preparation(data["generate"], output)


def _check_generation_request(preparation, requested):
    """Require exact typed source/split matches while allowing different workers."""
    if requested is None:
        return
    for name in ("source", "split"):
        # JSON comparison distinguishes booleans from numeric settings.
        saved = json.dumps(preparation[name], sort_keys=True, allow_nan=False)
        expected = json.dumps(requested[name], sort_keys=True, allow_nan=False)
        if saved != expected:
            raise ValueError(
                f"existing data {name} does not match data.generate.{name}"
            )


def _select_fold(plan, index):
    """Select the authoritative saved roles without creating new partitions."""
    if index >= len(plan.folds):
        raise ValueError("data.fold exceeds the saved fold count")
    return plan.folds[index]


def _check_model_dimensions(parameters, description):
    """Require model channels and any reference grid to match the training view."""
    channels, height, width = description["shape"]
    if parameters["in_channels"] != description["input_shape"][0]:
        raise ValueError(
            "model in_channels must equal history times the channels of data.field"
        )
    if parameters["out_channels"] != channels:
        raise ValueError("model out_channels must match all channels of data.field")
    if "size" in parameters and parameters["size"] != [height, width]:
        raise ValueError("model size must match the selected field grid")


def _check_model_grids(parameters, source_description, spatial_stride):
    """Validate every declared role grid without accessing held-out fields."""
    if "size" not in parameters:
        return
    reference = tuple(parameters["size"])
    for role in ("train", "val", "test"):
        description = _spatial_description(source_description, spatial_stride[role])
        size = tuple(description["shape"][-2:])
        try:
            _check_resolution(size, reference)
        except ValueError as error:
            raise ValueError(f"{role} spatial view {size}: {error}") from error


def _fold_memberships(fold):
    """Record all saved roles using explicit record and scientific group IDs."""
    memberships = {}
    for role in ("train", "val", "test"):
        memberships[role] = [
            {"record_id": reference.record_id, "group_id": reference.group_id}
            for reference in getattr(fold, role)
        ]
    return memberships


def _sample_manifest(datasets):
    """Record each pair's source identity, frame indices and physical times."""
    return {
        role: [dataset.sample_info(index) for index in range(len(dataset))]
        for role, dataset in datasets.items()
    }


def _sampling_policy(training, role):
    """Select a role's forecast policy independently of other roles."""
    if role == "train":
        mode, horizon = training["mode"], training["horizon"]
    else:
        mode, horizon = training["validation_mode"], training["validation_horizon"]
    return mode, horizon if mode == "rollout" else 1


def _selected_datasets(records, fold, data, training, roles):
    """Build role views and return their verified common source description."""
    records = tuple(records)
    datasets, source_description = {}, None
    for role in roles:
        options = dict(
            field=data["field"], history=data["history"], roles=(role,),
            spatial_stride=data["spatial_stride"][role],
        )
        mode, horizon = _sampling_policy(training, role)
        if mode == "rollout":
            selected, _ = trajectory_rollout(
                records, fold, horizon=horizon, **options,
            )
        else:
            selected, _ = trajectory_pairs(records, fold, **options)
        current = selected[role].source_field_description
        if source_description is not None:
            _check_description(current, source_description, f"{role} role")
        source_description = current
        datasets.update(selected)
    return datasets, source_description


def _sampling_summary(data, training, source_description, datasets):
    """Name each role's sampling unit, temporal extent and unbatched tensor axes."""
    sampling = {}
    for role in datasets:
        description = _spatial_description(source_description, data["spatial_stride"][role])
        mode, horizon = _sampling_policy(training, role)
        rollout = mode == "rollout"
        sampling[role] = {
            "mode": mode,
            "sample_unit": "trajectory" if rollout else "window",
            "origins": "initial_history" if rollout else "all_consecutive_windows",
            "history": data["history"], "horizon": horizon,
            "input_shape": description["input_shape"],
            "target_shape": [horizon, *description["shape"]] if rollout else description["shape"],
            "input_axes": ["channel", "x", "y"],
            "target_axes": ["time", "channel", "x", "y"] if rollout else ["channel", "x", "y"],
        }
    return sampling


def _data_summary(root, preparation, fold, data, training, source_description, datasets):
    """Describe the preparation identity, selected tensors and authoritative roles."""
    descriptions = {
        role: _spatial_description(source_description, data["spatial_stride"][role])
        for role in ("train", "val", "test")
    }
    return {
        "preparation": preparation,
        "preparation_sha256": _preparation_checksum(root),
        "fold": fold.index,
        "field": data["field"],
        "pairing": {
            "history": data["history"], "stride": 1, "target_offset": 1,
            "input_order": "time_then_channel",
        },
        "sample_counts": {role: len(dataset) for role, dataset in datasets.items()},
        "sampling": _sampling_summary(data, training, source_description, datasets),
        "samples": _sample_manifest(datasets),
        "input_tensor_axes": ["batch", "channel", "x", "y"],
        "field_description": descriptions["train"],
        "field_descriptions": descriptions,
        "source_field_description": source_description,
        "spatial_stride": dict(data["spatial_stride"]),
        "memberships": _fold_memberships(fold),
    }


class TrajectoryData(pl.LightningDataModule):
    """Prepare shared files once, then load the same saved fold on every rank.

    ``config`` is the resolved experiment configuration. The output directory
    must be new; every node must see the same experiment path.
    ``prepare_data`` runs on global rank zero, and ``setup`` materializes arrays
    separately on each rank after Lightning's preparation barrier.
    The same instance prepares files once across transport and joint stages;
    a new instance still refuses an existing run. ``roles`` selects the saved
    memberships to slice, defaulting to train and validation. Pretraining uses
    train alone with ``training_mode="one_step"``. Otherwise training_mode
    follows the configured joint mode. Validation uses its independent configured
    policy, with the initial history as its fixed origin for recursive forecasts.
    All declared role grids must satisfy the model's resolution contract before
    either training stage, using source metadata without held-out field access.
    Loading still verifies the complete scientific preparation.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.prepare_data_per_node = False
        self.roles = ("train", "val")
        self.training_mode = config["training"]["mode"]
        self._prepared = False

    def prepare_data(self):
        """Own the scientific preparation and save original/portable settings."""
        if self._prepared:
            return
        output = Path(self.config["output_dir"])
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output directory already exists: {output}")
        _prepare_source(self.config["data"], output)
        write_json(output / "request.json", self.config)
        write_json(output / "config.json", saved_experiment_config(self.config))
        self._prepared = True

    def setup(self, stage):
        """Verify saved roles before constructing this rank's configured samples."""
        data = self.config["data"]
        root = Path(self.config["output_dir"])
        records, plan = load_prepared(root)
        preparation = read_json(root / "preparation.json")
        _check_generation_request(preparation, data["generate"])
        fold = _select_fold(plan, data["fold"])
        training = {**self.config["training"], "mode": self.training_mode}
        self.datasets, source_description = _selected_datasets(
            records, fold, data, training, self.roles,
        )
        description = _spatial_description(source_description, data["spatial_stride"]["train"])
        _check_model_dimensions(self.config["model"]["parameters"], description)
        _check_model_grids(
            self.config["model"]["parameters"], source_description, data["spatial_stride"],
        )
        self.summary = _data_summary(
            root, preparation, fold, data, training, source_description, self.datasets,
        )

    def _loader(self, role):
        """Build a reproducible loader; Lightning supplies any distributed sampler."""
        return DataLoader(
            self.datasets[role],
            **self.config["loader"],
            shuffle=role == "train",
            pin_memory=self.config["trainer"]["accelerator"] == "gpu",
            generator=torch.Generator().manual_seed(
                self.config["seed"] + (role == "val")
            ),
        )

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")
