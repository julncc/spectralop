"""Resolve strict JSON experiment settings without preparing data or hardware.

Paths resolve relative to the configuration file. Each section rejects unknown
keys and fills explicit defaults. Model argument names follow the public
builders; numerical model constraints are checked during construction, before
data generation. Parsing neither seeds RNGs nor constructs a model.
"""

from copy import deepcopy
from dataclasses import asdict
import inspect
import json
from pathlib import Path

from datum.config import GeneratedSourceConfig
from datum.preparation import GroupKFoldConfig, RepeatedHoldoutConfig

from ..models import build_fno, build_sno, build_lsno, build_lfno, with_unet
from ..utils import _check_integer, _finite_number, read_json
from .devices import check_devices
from .optimizers import optimizer_config

__all__ = [
    "load_experiment_config", "saved_experiment_config", "model_factory", "split_config",
]


def _settings(value, required, defaults, label):
    """Require known keys and fill section defaults in a fresh dictionary."""
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    unknown = set(value) - set(required) - set(defaults)
    missing = set(required) - set(value)
    if unknown:
        raise ValueError(f"unknown {label} settings: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing {label} settings: {sorted(missing)}")
    return {**defaults, **value}


def _path(value, base, label):
    """Resolve an explicitly supplied path relative to the JSON file."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonblank path string")
    return str((base / value).resolve())


def model_factory(name):
    """Select a public model builder from its configured name."""
    if name == "fno":
        return build_fno
    if name == "sno":
        return build_sno
    if name == "lsno":
        return build_lsno
    if name == "lfno":
        return build_lfno
    raise ValueError("model.name must be fno, sno, lsno or lfno")


def _arguments(factory, values, label, *args):
    """Resolve argument names and defaults from the public callable itself."""
    if not isinstance(values, dict):
        raise TypeError(f"{label} must be a JSON object")
    try:
        bound = inspect.signature(factory).bind(*args, **values)
    except TypeError as error:
        raise ValueError(f"{label}: {error}") from error
    bound.apply_defaults()
    result = dict(bound.arguments)
    if args:
        result.pop("model")
    return result


def split_config(values):
    """Construct the explicitly selected whole-record partition policy."""
    options = dict(values)
    policy = options.pop("policy", None)
    if policy == "group_kfold":
        return GroupKFoldConfig(**options)
    if policy == "repeated_holdout":
        return RepeatedHoldoutConfig(**options)
    raise ValueError(
        "data.generate.split.policy must be group_kfold or repeated_holdout"
    )


def _source_settings(values):
    """Validate a Datum generation request without running its problem."""
    source = _settings(
        values,
        ("source_id", "provider", "problem", "n_records", "generation_seed"),
        {"parameters": {}},
        "data.generate.source",
    )
    if source["parameters"] is None:
        source["parameters"] = {}
    GeneratedSourceConfig(**source)
    if source["provider"] != "datum":
        raise ValueError("generated data requires provider='datum'")
    return source


def _generation_settings(values):
    """Resolve the optional source, split and worker settings for Datum."""
    if values is None:
        return None
    generate = _settings(values, ("source", "split"), {"workers": 1}, "data.generate")
    generate["source"] = _source_settings(generate["source"])
    if not isinstance(generate["split"], dict):
        raise TypeError("data.generate.split must be a JSON object")
    generate["split"] = asdict(split_config(generate["split"]))
    _check_integer(generate["workers"], "data.generate.workers")
    return generate


def _data_settings(values, base, output_dir):
    """Resolve an optional import source and the saved fold/pairing selection."""
    data = _settings(
        values, ("fold", "field"),
        {"path": output_dir, "history": 1, "generate": None}, "data",
    )
    data["path"] = _path(data["path"], base, "data.path")
    _check_integer(data["fold"], "data.fold", minimum=0)
    _check_integer(data["history"], "data.history")
    if not isinstance(data["field"], str) or not data["field"].strip():
        raise ValueError("data.field must be a nonblank string")
    data["generate"] = _generation_settings(data["generate"])
    return data


def _model_settings(values):
    """Resolve constructor arguments and an optional U/IU model enhancement."""
    model = _settings(values, ("name", "parameters"), {"unet": None}, "model")
    model["parameters"] = _arguments(
        model_factory(model["name"]), model["parameters"], "model.parameters"
    )
    if model["unet"] is not None:
        model["unet"] = _arguments(with_unet, model["unet"], "model.unet", None)
    return model


def _training_settings(values):
    """Resolve the supervised loss and optimizer configuration."""
    training = _settings(
        values, (), {"loss": "mse", "optimizer": {}}, "training",
    )
    if training["loss"] not in ("mse", "mae"):
        raise ValueError("training.loss must be mse or mae")
    training["optimizer"] = optimizer_config(training["optimizer"])
    return training


def _loader_settings(values):
    """Validate the per-worker batch size and local data-loader worker count."""
    loader = _settings(values, (), {"batch_size": 4, "num_workers": 0}, "loader")
    _check_integer(loader["batch_size"], "loader.batch_size")
    _check_integer(loader["num_workers"], "loader.num_workers", minimum=0)
    return loader


def _trainer_settings(values):
    """Validate Lightning execution controls without inspecting hardware."""
    trainer = _settings(
        values, ("max_epochs",),
        {
            "accelerator": "cpu", "devices": 1, "num_nodes": 1,
            "lightning_launcher": False, "deterministic": False,
            "accumulate_grad_batches": 1, "gradient_clip_val": 0.0,
        },
        "trainer",
    )
    for name in ("max_epochs", "num_nodes", "accumulate_grad_batches"):
        _check_integer(trainer[name], f"trainer.{name}")
    if trainer["accelerator"] not in ("cpu", "gpu"):
        raise ValueError("trainer.accelerator must be cpu or gpu")
    check_devices(trainer["devices"], trainer["accelerator"])
    for name in ("lightning_launcher", "deterministic"):
        if not isinstance(trainer[name], bool):
            raise TypeError(f"trainer.{name} must be a boolean")
    trainer["gradient_clip_val"] = _finite_number(
        trainer["gradient_clip_val"], "trainer.gradient_clip_val", positive=False
    )
    return trainer


def _stopping_settings(values):
    """Validate optional early stopping against validation loss."""
    if values is None:
        return None
    stopping = _settings(values, ("patience",), {"min_delta": 0.0}, "early_stopping")
    _check_integer(stopping["patience"], "early_stopping.patience", minimum=0)
    stopping["min_delta"] = _finite_number(
        stopping["min_delta"], "min_delta", positive=False
    )
    return stopping


def _experiment_settings(values, base):
    """Validate experiment identity and resolve its output directory."""
    config = _settings(
        values, ("version", "seed", "output_dir", "data", "model", "trainer"),
        {"training": {}, "loader": {}, "early_stopping": None}, "experiment",
    )
    if type(config["version"]) is not int or config["version"] != 1:
        raise ValueError("experiment version must be integer 1")
    _check_integer(config["seed"], "seed", minimum=0)
    if config["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    output_dir = _path(config["output_dir"], base, "output_dir")
    requested = base / config["output_dir"]
    if requested.is_symlink() and not requested.exists():
        raise FileExistsError(f"output directory already exists: {requested}")
    config["output_dir"] = output_dir
    return config


def _check_source_location(output_dir, data_path):
    """Allow the experiment itself or a disjoint import source, never nesting."""
    output, prepared = Path(output_dir), Path(data_path)
    if output == prepared:
        return
    if output.is_relative_to(prepared) or prepared.is_relative_to(output):
        raise ValueError("distinct output_dir and data.path must not overlap")


def saved_experiment_config(config):
    """Copy resolved settings with paths relative to their owned experiment.

    The experiment root is also its Datum preparation root. Original absolute
    import/output paths belong to request.json; neither is needed to load the
    saved data and model after moving the complete experiment folder.
    """
    saved = deepcopy(config)
    saved["output_dir"] = "."
    saved["data"]["path"] = "."
    return saved


def load_experiment_config(path):
    """Read JSON and return fresh resolved settings without creating artifacts.

    Model parameters receive their public builder defaults, and relative paths
    resolve against the JSON file. The result contains only JSON-compatible
    values. data.path is an optional import source; it defaults to output_dir.
    Generation, model construction and hardware discovery occur later.
    """
    path = Path(path).resolve()
    config = _experiment_settings(read_json(path), path.parent)
    config["data"] = _data_settings(config["data"], path.parent, config["output_dir"])
    _check_source_location(config["output_dir"], config["data"]["path"])
    config["model"] = _model_settings(config["model"])
    config["training"] = _training_settings(config["training"])
    config["loader"] = _loader_settings(config["loader"])
    config["trainer"] = _trainer_settings(config["trainer"])
    config["early_stopping"] = _stopping_settings(config["early_stopping"])
    return json.loads(json.dumps(config, allow_nan=False))
