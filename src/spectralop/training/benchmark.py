"""Train a matrix of models and input histories on shared generated experiments.

Each case owns one Datum preparation. For each saved fold, all model/history
combinations use the same whole-trajectory memberships. Each fit has its own
settings, model, metrics and plots in the case's runs directory. The coordinator
launches configurations sequentially in separate processes so Lightning workers
enter one configured run, including its optional transport-pretraining stage.
Use --dry-run to inspect the matrix, or --prepare-only before launching individual
run configurations with --worker through an external distributed launcher.
"""

import argparse
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from datum.preparation import load_prepared
import lightning.pytorch as pl

from ..utils import _check_integer, _finite_number, read_json, write_json
from .callbacks import (
    RunMetadata, _execution_info, _package_versions, training_callbacks,
)
from .configuration import (
    _check_rollout_length, _check_spatial_divisibility, _data_settings,
    _experiment_settings, _generation_settings, _loader_settings,
    _model_settings, _pretraining_settings, _settings, _stopping_settings,
    _spatial_stride_settings, _trainer_settings, _training_settings,
)
from .devices import trainer_options
from .module import OperatorModule
from .runner import _build_model, _build_trainer, _fit_pretraining, _save_result
from .trajectory_data import (
    TrajectoryData, _check_generation_request, _generate_preparation,
)


def _resolve_run(values, base):
    """Reuse training section contracts while allowing shared preparation paths."""
    config = _experiment_settings(values, base)
    config["data"] = _data_settings(config["data"], base, config["output_dir"])
    config["model"] = _model_settings(config["model"])
    config["training"] = _training_settings(config["training"], config["model"])
    _check_rollout_length(config["data"], config["training"])
    config["loader"] = _loader_settings(config["loader"])
    config["trainer"] = _trainer_settings(config["trainer"])
    config["pretraining"] = _pretraining_settings(
        config["pretraining"], config["model"], config["trainer"],
    )
    config["early_stopping"] = _stopping_settings(config["early_stopping"])
    output = Path(config["output_dir"])
    if output.parent.name != "runs" or output.parent.parent != Path(config["data"]["path"]):
        raise ValueError("benchmark output_dir must be data.path/runs/<run-name>")
    return json.loads(json.dumps(config, allow_nan=False))


def _case_settings(values):
    """Validate names used as directory components and declared field channels."""
    case = _settings(
        values, ("name", "problem", "channels", "parameters"),
        {"spatial_stride": None}, "case",
    )
    if not isinstance(case["name"], str) or not re.fullmatch(r"[a-z][a-z0-9_]*", case["name"]):
        raise ValueError("case.name must start with a lowercase letter and use letters, digits or _")
    _check_integer(case["channels"], "case.channels")
    if not isinstance(case["parameters"], dict):
        raise TypeError("case.parameters must be a JSON object")
    if "spatial_stride" in values:
        case["spatial_stride"] = _spatial_stride_settings(case["spatial_stride"])
    return case


def _benchmark_settings(values):
    """Require an explicit, nonempty matrix of cases, models and histories."""
    config = _settings(
        values,
        ("version", "output_dir", "seed", "data", "histories", "models", "cases", "trainer"),
        {"training": {}, "pretraining": {}, "loader": {}, "early_stopping": None}, "benchmark",
    )
    data = _settings(
        config["data"], ("n_records", "generation_seed", "parameters", "split"),
        {"workers": 1, "spatial_stride": {"train": 1, "val": 1, "test": 1}},
        "benchmark.data",
    )
    parameters = data["parameters"]
    if not isinstance(parameters, dict) or not {"N", "T", "dt"} <= parameters.keys():
        raise ValueError("benchmark.data.parameters must specify N, T and dt")
    for key in ("N", "T"):
        _check_integer(parameters[key], f"data.parameters.{key}")
    _finite_number(parameters["dt"], "data.parameters.dt", positive=True)
    data["spatial_stride"] = _spatial_stride_settings(data["spatial_stride"])
    _check_spatial_divisibility(parameters["N"], data["spatial_stride"])
    histories = config["histories"]
    if not isinstance(histories, list) or not histories:
        raise ValueError("histories must be a nonempty list")
    for history in histories:
        _check_integer(history, "history")
        if history >= parameters["T"]:
            raise ValueError("each history must be smaller than T")
    if len(set(histories)) != len(histories):
        raise ValueError("histories must be unique")
    if not isinstance(config["models"], dict) or not config["models"]:
        raise ValueError("models must be a nonempty JSON object")
    if not isinstance(config["cases"], list) or not config["cases"]:
        raise ValueError("cases must be a nonempty list")
    cases = [_case_settings(value) for value in config["cases"]]
    if len({case["name"] for case in cases}) != len(cases):
        raise ValueError("case names must be unique")
    return {**config, "data": data, "cases": cases}


def _model_parameters(name, values, *, channels, history, size):
    """Derive channel packing and select the newest frame for residual models."""
    if not isinstance(values, dict):
        raise TypeError(f"models.{name} must be a JSON object")
    derived = {"in_channels", "out_channels", "size", "residual_channels"}
    if derived & values.keys():
        raise ValueError(f"models.{name} must not set derived parameters: {sorted(derived & values.keys())}")
    parameters = {**values, "in_channels": history * channels, "out_channels": channels}
    if name in ("sno", "lsno", "lfno"):
        parameters["size"] = [size, size]
    if name in ("lsno", "lfno"):
        parameters["residual_channels"] = list(range((history - 1) * channels, history * channels))
    return parameters


def _benchmark_fold_count(generate):
    """Return the number of fits per model and history for a validated recipe."""
    split = generate["split"]
    n_records = generate["source"]["n_records"]
    if split["policy"] == "group_kfold":
        if split["n_splits"] > n_records:
            raise ValueError("n_splits exceeds the requested number of records")
        return split["n_splits"]
    if split["n_repeats"] != 1:
        raise ValueError("benchmark repeated_holdout requires n_repeats=1")
    if split["n_val_groups"] + split["n_test_groups"] >= n_records:
        raise ValueError("benchmark requires at least one trajectory in each role")
    return 1


def _case_runs(config, case, base):
    """Resolve a case's source grid and role sampling, retaining shared time and split settings."""
    data = config["data"]
    overlap = (data["parameters"].keys() & case["parameters"].keys()) - {"N"}
    if overlap:
        raise ValueError(f"case parameters must not override common parameters: {sorted(overlap)}")
    root = base / config["output_dir"] / case["name"]
    source = {
        "source_id": case["name"], "provider": "datum", "problem": case["problem"],
        "n_records": data["n_records"], "generation_seed": data["generation_seed"],
        "parameters": {**data["parameters"], **case["parameters"]},
    }
    strides = data["spatial_stride"] if case["spatial_stride"] is None else case["spatial_stride"]
    _check_spatial_divisibility(source["parameters"]["N"], strides)
    generate = _generation_settings({
        "source": source, "split": data["split"], "workers": data["workers"],
    })
    folds = range(_benchmark_fold_count(generate))
    training_size = source["parameters"]["N"] // strides["train"]
    runs = []
    for name, parameters in config["models"].items():
        for history, fold in product(config["histories"], folds):
            run = {
                key: config[key] for key in (
                    "version", "seed", "training", "pretraining", "loader", "trainer", "early_stopping",
                )
            }
            run_name = f"{name}-history-{history}"
            if len(folds) > 1:
                run_name += f"-fold-{fold}"
            run["output_dir"] = str(root / "runs" / run_name)
            run["data"] = {
                "path": str(root), "fold": fold, "field": "state", "history": history,
                "generate": generate, "spatial_stride": strides,
            }
            run["model"] = {"name": name, "parameters": _model_parameters(
                name, parameters, channels=case["channels"], history=history,
                size=training_size,
            )}
            runs.append(_resolve_run(run, base))
    return runs


def _indexed_case(config, case_index):
    """Select a case by its position in the validated benchmark configuration."""
    _check_integer(case_index, "case_index", minimum=0)
    cases = config["cases"]
    if case_index >= len(cases):
        raise ValueError(f"case_index must be between 0 and {len(cases) - 1}")
    return cases[case_index]


def expand_benchmark(path, *, cases=None, case_index=None):
    """Return resolved per-run configurations without I/O beyond reading JSON.

    Common numerical parameters apply to every case. A case may explicitly
    override N and its complete spatial_stride mapping when its source needs a
    denser grid. Other common numerical parameters cannot be overridden.
    Declared channels determine model shapes and are checked against the
    actual saved fields before fitting. All models reuse each case's source and
    split seeds. One-step mode creates T-H windows per trajectory; rollout mode
    creates one training sequence per trajectory with the configured horizon.
    Validation independently selects one-step windows or initial-history
    rollouts. Transport pretraining retains training-only one-step windows.
    Each role samples its configured spatial stride from the same canonical
    generated grid. Fixed model sizes describe the training grid N/train_stride;
    validation and test retain their own role grids without changing the source.
    case_index selects one case by its zero-based position in the JSON cases list.
    """
    path = Path(path).resolve()
    config = _benchmark_settings(read_json(path))
    if not isinstance(config["output_dir"], str) or not config["output_dir"].strip():
        raise ValueError("output_dir must be a nonblank path string")
    if case_index is not None:
        if cases is not None:
            raise ValueError("choose either cases or case_index")
        return _case_runs(config, _indexed_case(config, case_index), path.parent)
    selected = {case["name"] for case in config["cases"]} if cases is None else set(cases)
    unknown = selected - {case["name"] for case in config["cases"]}
    if unknown or not selected:
        raise ValueError(f"select known case names; unknown: {sorted(unknown)}")
    runs = []
    for case in config["cases"]:
        if case["name"] in selected:
            runs.extend(_case_runs(config, case, path.parent))
    return runs


def _portable_run(config):
    """Keep a run reloadable after moving its complete problem directory."""
    saved = deepcopy(config)
    saved["output_dir"] = "."
    saved["data"]["path"] = "../.."
    return saved


def _write_matching(path, value):
    """Reuse identical settings, but never replace a different configuration."""
    if path.exists():
        actual = json.dumps(read_json(path), sort_keys=True, allow_nan=False)
        expected = json.dumps(value, sort_keys=True, allow_nan=False)
        if actual != expected:
            raise ValueError(f"existing configuration differs: {path}")
    else:
        write_json(path, value)


def prepare_benchmark(runs):
    """Prepare each case once and publish the portable settings for every fit.

    Existing preparations must pass Datum's array checks and match the requested
    source and split exactly. Neither their folds nor scientific files change.
    This operation does not probe GPUs or launch training.
    """
    prepared = set()
    for config in runs:
        root = Path(config["data"]["path"])
        generate = config["data"]["generate"]
        if root not in prepared:
            if root.exists():
                load_prepared(root)
            else:
                root.parent.mkdir(parents=True, exist_ok=True)
                _generate_preparation(generate, root)
            prepared.add(root)
        _check_generation_request(read_json(root / "preparation.json"), generate)
        output = Path(config["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        _write_matching(output / "config.json", _portable_run(config))


class _SharedTrajectoryData(TrajectoryData):
    """Reuse trajectory validation and pairing while keeping one preparation."""

    def __init__(self, config):
        self.run_config = deepcopy(config)
        prepared = deepcopy(config)
        prepared["output_dir"] = config["data"]["path"]
        super().__init__(prepared)

    def prepare_data(self):
        """Reserve this fit on rank zero; completed or partial fits cannot rerun."""
        if self._prepared:
            return
        write_json(Path(self.run_config["output_dir"]) / "request.json", self.run_config)
        self._prepared = True


class _SharedRunMetadata(pl.Callback):
    """Record shared-data paths alongside the ordinary runtime and pair lineage."""

    def __init__(self, config):
        self.config = config

    def on_fit_start(self, trainer, module):
        if trainer.is_global_zero:
            write_json(Path(self.config["output_dir"]) / "run.json", {
                "configuration": _portable_run(self.config),
                "data": trainer.datamodule.summary,
                "world_size": trainer.world_size,
                "execution": _execution_info(trainer),
                "precision": "32-true",
                "versions": _package_versions(),
                "python": platform.python_version(),
            })


def train_benchmark_run(path):
    """Fit one published run; external launchers may invoke this on every rank."""
    path = Path(path).resolve()
    config = _resolve_run(read_json(path), path.parent)
    data = config["data"]
    if data["fold"] >= _benchmark_fold_count(data["generate"]):
        raise ValueError("data.fold exceeds the configured fold count")
    trainer_options(config["trainer"])
    pl.seed_everything(config["seed"], workers=True)
    model = _build_model(config["model"])
    datamodule = _SharedTrajectoryData(config)
    _fit_pretraining(model, datamodule, config)
    module = OperatorModule(model, **config["training"])
    callbacks, checkpoint = training_callbacks(config)
    callbacks = [callback for callback in callbacks if not isinstance(callback, RunMetadata)]
    callbacks.insert(0, _SharedRunMetadata(config))
    output = Path(config["output_dir"])
    trainer = _build_trainer(output, trainer_options(config["trainer"]), callbacks)
    trainer.fit(module, datamodule=datamodule)
    _save_result(output, trainer, checkpoint, config["training"]["loss"], config["pretraining"])
    return output


def _check_coordinator(*, lightning_launcher):
    """Require one parent, honoring explicit Lightning ownership of its workers.

    With lightning_launcher=True, a notebook may inherit Slurm task counts and
    SLURM_PROCID=0 while Lightning launches the configured GPU/CPU workers.
    Nonzero Slurm ranks and PyTorch worker identities still cannot coordinate
    the matrix. Read the environment without clearing scheduler information.
    """
    worker_names = ("LOCAL_RANK", "RANK")
    count_names = ("WORLD_SIZE",)
    if not lightning_launcher:
        worker_names += ("SLURM_PROCID",)
        count_names += ("SLURM_NTASKS",)
    guidance = (
        "launch the coordinator once; use --worker with a published run config "
        "for external distributed launches"
    )
    for name in worker_names:
        if name in os.environ:
            raise ValueError(f"{name}={os.environ[name]!r}: {guidance}")
    for name in count_names:
        if int(os.environ.get(name, "1")) != 1:
            raise ValueError(f"{name}={os.environ[name]!r}: {guidance}")
    if lightning_launcher and int(os.environ.get("SLURM_PROCID", "0")) != 0:
        raise ValueError(f"SLURM_PROCID={os.environ['SLURM_PROCID']!r}: {guidance}")


def run_benchmark(path, *, cases=None, case_index=None, prepare_only=False):
    """Prepare cases and launch sequential fits, stopping at the first failure.

    There is no automatic resume or overwrite. Existing untrained settings and
    matching data can be reused. Use --prepare-only and run each published
    configuration with --worker when scheduling multi-node or separate jobs.
    """
    runs = expand_benchmark(path, cases=cases, case_index=case_index)
    _check_coordinator(lightning_launcher=runs[0]["trainer"]["lightning_launcher"])
    if not prepare_only:
        if runs[0]["trainer"]["num_nodes"] != 1:
            raise ValueError("multi-node training requires --prepare-only then an external --worker launch")
        trainer_options(runs[0]["trainer"])
    # Check numerical model arguments before spending time on simulation.
    checked = set()
    for config in runs:
        identity = json.dumps(config["model"], sort_keys=True)
        if identity not in checked:
            _build_model(config["model"])
            checked.add(identity)
    for root in dict.fromkeys(config["data"]["path"] for config in runs):
        selected = [config for config in runs if config["data"]["path"] == root]
        print(f"Preparing {root}", flush=True)
        prepare_benchmark(selected)
        if not prepare_only:
            for config in selected:
                print(f"Training {config['output_dir']}", flush=True)
                subprocess.run([
                    sys.executable, "-m", "spectralop.training.benchmark",
                    str(Path(config["output_dir"]) / "config.json"), "--worker",
                ], check=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="benchmark JSON, or a published run JSON with --worker")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print resolved runs without generating or training")
    mode.add_argument("--prepare-only", action="store_true", help="prepare shared data and publish run configurations")
    mode.add_argument("--worker", action="store_true", help="fit one published run configuration")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="select a case name; may be repeated")
    selection.add_argument("--case-index", type=int, help="select one case by its zero-based index in the JSON cases list")
    args = parser.parse_args()
    if args.worker:
        if args.case or args.case_index is not None:
            parser.error("case selection applies to the benchmark coordinator, not --worker")
        train_benchmark_run(args.config)
    elif args.dry_run:
        runs = expand_benchmark(args.config, cases=args.case, case_index=args.case_index)
        print(json.dumps(runs, indent=2, allow_nan=False))
    else:
        run_benchmark(args.config, cases=args.case, case_index=args.case_index, prepare_only=args.prepare_only)


if __name__ == "__main__":
    main()
