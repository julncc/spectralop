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


def _spatial_stride_settings(values):
    """Require an explicit positive sampling stride for every scientific role."""
    strides = _settings(values, ("train", "val", "test"), {}, "data.spatial_stride")
    for role, stride in strides.items():
        _check_integer(stride, f"data.spatial_stride.{role}")
    return strides


def _check_spatial_divisibility(size, strides):
    """Keep each role's periodic grid evenly spaced over the source domain."""
    _check_integer(size, "source grid size")
    for role, stride in strides.items():
        if size % stride:
            raise ValueError(
                f"data.spatial_stride.{role}={stride} must divide source grid size {size}"
            )


def _data_settings(values, base, output_dir):
    """Resolve an optional import source and the saved fold/pairing selection."""
    data = _settings(
        values, ("fold", "field"),
        {
            "path": output_dir, "history": 10, "generate": None,
            "spatial_stride": {"train": 1, "val": 1, "test": 1},
        }, "data",
    )
    data["path"] = _path(data["path"], base, "data.path")
    _check_integer(data["fold"], "data.fold", minimum=0)
    _check_integer(data["history"], "data.history")
    if not isinstance(data["field"], str) or not data["field"].strip():
        raise ValueError("data.field must be a nonblank string")
    data["generate"] = _generation_settings(data["generate"])
    data["spatial_stride"] = _spatial_stride_settings(data["spatial_stride"])
    if data["generate"] is not None:
        parameters = data["generate"]["source"]["parameters"]
        if "N" in parameters:
            _check_spatial_divisibility(parameters["N"], data["spatial_stride"])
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


def _check_forecast_settings(training, mode_key, horizon_key):
    """Require a named sampling policy and a horizon only for recursive forecasts."""
    mode = training[mode_key]
    horizon = training[horizon_key]
    if mode not in ("one_step", "rollout"):
        raise ValueError(f"training.{mode_key} must be one_step or rollout")
    if mode == "rollout":
        if type(horizon) is not int:
            raise TypeError(f"training.{horizon_key} must be an integer for rollout")
        _check_integer(horizon, f"training.{horizon_key}")
    elif horizon is not None:
        raise ValueError(f"training.{horizon_key} requires training.{mode_key}='rollout'")


def _training_settings(values, model):
    """Resolve optimizer, task loss and model-specific transport coefficients.

    LSNO/LFNO default to alignment_weight=0.2 and velocity_weight=0.001,
    including U/IU enhancements. Other models default to zero and reject
    positive transport weights. Explicit zero disables the corresponding term.
    Alignment requires an explicit output-to-input residual channel mapping;
    this configuration resolver never infers it from channel counts or history.
    Rollout requires a positive explicit horizon and uses activation
    checkpointing by default. One-step mode has no horizon. These settings
    affect joint training. Validation independently chooses one_step or rollout
    through validation_mode and validation_horizon; it defaults to one_step.
    Transport pretraining always uses training-only one-step windows.
    """
    lagrangian = model["name"] in ("lsno", "lfno")
    training = _settings(
        values, (),
        {
            "loss": "mse", "optimizer": {},
            "mode": "one_step", "horizon": None, "checkpoint_steps": True,
            "validation_mode": "one_step", "validation_horizon": None,
            "alignment_weight": 0.2 if lagrangian else 0.0,
            "velocity_weight": 0.001 if lagrangian else 0.0,
        },
        "training",
    )
    if training["loss"] not in ("mse", "mae", "relative_l2"):
        raise ValueError("training.loss must be mse, mae or relative_l2")
    _check_forecast_settings(training, "mode", "horizon")
    _check_forecast_settings(training, "validation_mode", "validation_horizon")
    if not isinstance(training["checkpoint_steps"], bool):
        raise TypeError("training.checkpoint_steps must be a boolean")
    training["optimizer"] = optimizer_config(training["optimizer"])
    for name in ("alignment_weight", "velocity_weight"):
        training[name] = _finite_number(
            training[name], f"training.{name}", positive=False,
        )
        if training[name] > 0 and not lagrangian:
            raise ValueError(f"training.{name} requires model.name lsno or lfno")
    if (
        training["alignment_weight"] > 0
        and model["parameters"]["residual_channels"] is None
    ):
        raise ValueError(
            "training.alignment_weight requires model.parameters.residual_channels"
        )
    return training


def _loader_settings(values):
    """Validate the per-worker batch size and local data-loader worker count."""
    loader = _settings(values, (), {"batch_size": 4, "num_workers": 0}, "loader")
    _check_integer(loader["batch_size"], "loader.batch_size")
    _check_integer(loader["num_workers"], "loader.num_workers", minimum=0)
    return loader


def _check_rollout_length(data, training):
    """Reject an impossible forecast before generating a declared frame count."""
    if data["generate"] is None:
        return
    frames = data["generate"]["source"]["parameters"].get("T")
    for mode_key, horizon_key in (("mode", "horizon"), ("validation_mode", "validation_horizon")):
        if training[mode_key] != "rollout":
            continue
        required = data["history"] + training[horizon_key]
        if type(frames) is int and frames < required:
            raise ValueError(
                f"data.generate.source.parameters.T must be at least {required} "
                f"frames for the requested history and rollout horizon (training.{horizon_key})"
            )


def _pretraining_settings(values, model, trainer):
    """Resolve additional transport-only epochs before joint optimization.

    LSNO/LFNO default to one tenth of the joint epoch budget, rounded down
    with a minimum of one. FNO/SNO default to zero. Explicit zero disables
    the stage. Enabled pretraining requires an explicit residual channel
    mapping for comparing a warped input field with the next-frame target.
    The stage reuses the task loss, learning rate and velocity weight from
    training; its Adam optimizer has no weight decay, scheduler or clipping.
    """
    lagrangian = model["name"] in ("lsno", "lfno")
    epochs = max(1, trainer["max_epochs"] // 10) if lagrangian else 0
    pretraining = _settings(values, (), {"epochs": epochs}, "pretraining")
    if type(pretraining["epochs"]) is not int:
        raise TypeError("pretraining.epochs must be an integer")
    _check_integer(pretraining["epochs"], "pretraining.epochs", minimum=0)
    if pretraining["epochs"] > 0:
        if not lagrangian:
            raise ValueError("pretraining.epochs requires model.name lsno or lfno")
        if model["parameters"]["residual_channels"] is None:
            raise ValueError(
                "pretraining.epochs requires model.parameters.residual_channels"
            )
    return pretraining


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
        {"training": {}, "pretraining": {}, "loader": {}, "early_stopping": None}, "experiment",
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
    Resolved training settings include transport weights: LSNO/LFNO default to
    alignment 0.2 and velocity 0.001; FNO/SNO default to zero. Explicit settings
    override each coefficient independently and are retained for saved replay.
    The input history defaults to ten frames. LSNO/LFNO additionally default to
    max(1, max_epochs // 10) transport-only pretraining epochs; FNO/SNO use zero.
    Explicit pretraining.epochs=0 disables this additional stage.
    training.mode defaults to one_step. Rollout requires an explicit positive
    training.horizon; checkpoint_steps defaults to True. Validation independently
    selects training.validation_mode, defaulting to one_step. Rollout validation
    requires training.validation_horizon. Transport pretraining remains one-step.
    data.spatial_stride defaults to one for train, val and test. When supplied,
    the mapping must name all three roles with positive integer strides. Each
    stride samples both spatial axes without averaging; it must divide the
    generated grid size when that size is explicitly declared. Saved array
    dimensions are checked when the data is loaded.
    Generation, model construction and hardware discovery occur later.
    """
    path = Path(path).resolve()
    config = _experiment_settings(read_json(path), path.parent)
    config["data"] = _data_settings(config["data"], path.parent, config["output_dir"])
    _check_source_location(config["output_dir"], config["data"]["path"])
    config["model"] = _model_settings(config["model"])
    config["training"] = _training_settings(config["training"], config["model"])
    _check_rollout_length(config["data"], config["training"])
    config["loader"] = _loader_settings(config["loader"])
    config["trainer"] = _trainer_settings(config["trainer"])
    config["pretraining"] = _pretraining_settings(
        config["pretraining"], config["model"], config["trainer"],
    )
    config["early_stopping"] = _stopping_settings(config["early_stopping"])
    return json.loads(json.dumps(config, allow_nan=False))
