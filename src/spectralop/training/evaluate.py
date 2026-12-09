"""Evaluate finished Spectralop fits by rolling forward from observed history.

Run with a benchmark JSON, campaign directory, case directory or finished fit
directory. Each case publishes held-out metrics and field/error PNGs and GIFs.
The comparison uses the lowest saved validation loss per model family, requiring
the same validation protocol and objective within that family. Test forecasts
use a fixed first forecast frame and horizon, defaulting to frame 10 and 30
predicted frames. Neither setting depends on the discovered fits.
"""

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from datum.config import GeneratedSourceConfig
from datum.preparation import load_prepared
from datum.sources.generated import generate
import numpy as np
import torch

from ..utils import _check_integer, read_json, write_json
from ..visualization.rollouts import plot_rollouts
from .benchmark import _benchmark_settings, _indexed_case
from .module import OperatorModule
from .rollout import autoregressive_rollout, frame_metrics
from .runner import _build_model
from .trajectory_data import _fold_memberships, _preparation_checksum, _select_fold
from .trajectory_pairs import (
    _check_description, _field_description, _spatial_description, _time_step, _trajectory_field,
)


_METRICS = ("l2", "relative_l2", "mae", "ssim")
_COLUMNS = ("run", "model", "fold", "history", "record_id", "group_id", "first_forecast_frame",
            "forecast_horizon", "step", "frame", "time", *_METRICS)


@dataclass
class _Fit:
    path: Path
    family: str
    model_config: dict
    fold: int
    history: int
    field: str
    description: dict
    source_description: dict
    checkpoint: Path
    validation_criterion: dict
    validation_loss: float
    spatial_stride: int = 1


def _validation_criterion(training, history, description, spatial_stride):
    """Describe the saved score used to select checkpoints and rank fits."""
    mode = training["validation_mode"]
    return {
        "metric": "val_loss",
        "mode": mode,
        "horizon": training["validation_horizon"],
        "first_forecast_frame": history if mode == "rollout" else None,
        "loss": training["loss"],
        "alignment_weight": training["alignment_weight"],
        "velocity_weight": training["velocity_weight"],
        "temporal_reduction": "mean",
        "spatial_shape": description["shape"][-2:],
        "spatial_stride": spatial_stride,
    }


def _case_paths(root):
    """Find published fits using the layouts written by benchmark and runner."""
    if (root / "preparation.json").is_file():
        paths = sorted(path.parent for path in (root / "runs").glob("*/config.json"))
        if (root / "config.json").is_file():
            paths.append(root)
        return {root: paths}
    if (root / "config.json").is_file() and root.parent.name == "runs":
        return {root.parent.parent: [root]}
    cases = {}
    for manifest in sorted(root.glob("*/preparation.json")):
        cases.update(_case_paths(manifest.parent))
    return cases


def _read_fit(path, case, plan, checksum):
    config = read_json(path / "config.json")
    result = read_json(path / "result.json")
    if result["status"] != "completed":
        return None
    saved = read_json(path / "run.json")
    data = config["data"]
    fold = _select_fold(plan, data["fold"])
    if ((path / data["path"]).resolve() != case or
            saved["configuration"] != config or saved["data"]["preparation_sha256"] != checksum or
            saved["data"]["fold"] != fold.index or saved["data"]["memberships"] != _fold_memberships(fold)):
        raise ValueError(f"{path}: saved training configuration or fold differs from the preparation")
    checkpoint = (path / result["best_checkpoint"]).resolve()
    if not checkpoint.is_relative_to(path) or not checkpoint.is_file():
        raise ValueError(f"{path}: missing or invalid best_checkpoint {checkpoint}")
    loss = float(result["best_validation_loss"])
    if not math.isfinite(loss):
        raise ValueError(f"{path}: best_validation_loss must be finite")
    model = config["model"]
    family = model["name"]
    if model.get("unet"):
        family = f"{model['unet']['variant']}-{family}"
    descriptions = saved["data"]["field_descriptions"]
    strides = data["spatial_stride"]
    if saved["data"]["spatial_stride"] != strides:
        raise ValueError(f"{path}: saved spatial sampling differs from the configuration")
    criterion = _validation_criterion(
        config["training"], data["history"], descriptions["val"], strides["val"],
    )
    return _Fit(path, family, model, fold.index, data["history"], data["field"],
                descriptions["test"], saved["data"]["source_field_description"],
                checkpoint, criterion, loss, strides["test"])


def _select_winners(fits, case):
    """Rank validation scores only when each family's criterion agrees."""
    winners = {}
    for fit in sorted(fits, key=lambda item: (item.validation_loss, item.path.name)):
        winner = winners.setdefault(fit.family, fit)
        if fit.validation_criterion != winner.validation_criterion:
            raise ValueError(
                f"{case}: validation criteria for {fit.family} differ between "
                f"{winner.path.name} and {fit.path.name}; mode, origin, horizon, loss "
                "transport coefficients and validation grid must match"
            )
    return winners


def _load_model(fit, device):
    module = OperatorModule.load_from_checkpoint(
        fit.checkpoint, model=_build_model(fit.model_config), map_location="cpu", weights_only=True,
    )
    return module.model.to(device).eval()


def _comparison_reference(winners, folds, catalog, source):
    common = set.intersection(*(
        {ref.record_id for ref in folds[fit.fold].test} for fit in winners.values()
    ))
    seed = source["generation_seed"]
    if common:
        record = catalog[min(common)]
        kind = "saved_test"
    else:
        seed += 1
        recipe = GeneratedSourceConfig(**{**source, "generation_seed": seed, "n_records": 1})
        record, = generate(recipe)
        if record.record_id in catalog or record.group_id in {item.group_id for item in catalog.values()}:
            raise ValueError("comparison simulation overlaps a prepared record or group")
        kind = "independent_simulation"
    return record, {"kind": kind, "generation_seed": seed, "record_id": record.record_id,
                    "group_id": record.group_id}


def _checked_forecast_field(fit, record, start, horizon):
    """Require the requested history and future interval in a compatible field."""
    if start < fit.history:
        raise ValueError(
            f"{fit.path}: first_forecast_frame {start} must be at least history {fit.history}"
        )
    field = _trajectory_field(record, fit.field, fit.history)
    if start + horizon > len(field.values):
        raise ValueError(
            f"{record.record_id}: first_forecast_frame {start} plus horizon {horizon} "
            f"exceeds {len(field.values)} trajectory frames"
        )
    source = _field_description(field, fit.history, _time_step(field, record.record_id))
    _check_description(source, fit.source_description, record.record_id)
    description = _spatial_description(source, fit.spatial_stride)
    _check_description(description, fit.description, record.record_id)
    return field


def _forecast(fit, model, record, start, horizon, writer, *, device, keep):
    """Write every forecast metric and retain fields only for illustrated trajectories."""
    field = _checked_forecast_field(fit, record, start, horizon)
    values = field.values[..., ::fit.spatial_stride, ::fit.spatial_stride]
    reference = values[start:start + horizon]
    # One physical intensity range per channel, shared by every frame/model on this record.
    ranges = np.max(values, axis=(0, 2, 3)).astype(np.float64) - np.min(values, axis=(0, 2, 3))
    predictions = np.empty(reference.shape, dtype=np.float32) if keep else None
    metrics = []
    frames = autoregressive_rollout(model, values[start - fit.history:start], horizon, device=device)
    try:
        for step, prediction in enumerate(frames, start=1):
            index = start + step - 1
            scores = frame_metrics(prediction, reference[step - 1], data_ranges=ranges)
            writer.writerow((fit.path.name, fit.family, fit.fold, fit.history, record.record_id,
                             record.group_id, start, horizon, step, index, float(field.times[index]),
                             *(scores[key] for key in _METRICS)))
            metrics.append([scores[key] for key in _METRICS])
            if keep:
                predictions[step - 1] = prediction
    except (ValueError, FloatingPointError) as error:
        raise ValueError(f"{fit.path}: record {record.record_id}, step {len(metrics) + 1}: {error}") from error
    return metrics, predictions


def _figures(directory, record, field_name, predictions, start, steps, title, fps, spatial_stride=1):
    field = record.fields[field_name]
    count = len(next(iter(predictions.values())))
    if steps is None:
        leads = [10, 40, 95] if count >= 95 else sorted({math.ceil(count / 10), math.ceil(count * 0.4), count})
    else:
        leads = steps
    if max(leads) > count:
        raise ValueError(f"requested snapshot step {max(leads)} exceeds the rollout length {count}")
    for channel, name in enumerate(field.channel_names):
        unit = field.channel_units[channel] if field.channel_units else field.unit
        label = f"{name} ({unit})" if unit else name
        plot_rollouts(
            directory / f"channel-{channel}",
            field.values[start:start + count, channel, ::spatial_stride, ::spatial_stride],
            {key: value[:, channel] for key, value in predictions.items()},
            steps=[lead - 1 for lead in leads], frame_numbers=range(start, start + count),
            title=title, channel_label=label, fps=fps,
        )


def _evaluate_fit(directory, fit, test, catalog, start, horizon, steps, fps, device):
    directory.mkdir(parents=True)
    model = _load_model(fit, device)
    metrics = []
    # The illustrated trajectory is fixed by identity, independent of model error.
    exemplar = min(ref.record_id for ref in test)
    with (directory / "metrics.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_COLUMNS)
        for ref in test:
            record = catalog[ref.record_id]
            scores, prediction = _forecast(fit, model, record, start, horizon, writer,
                                          device=device, keep=ref.record_id == exemplar)
            metrics.extend(scores)
            if prediction is not None:
                label = f"{fit.family.upper()}  H={fit.history}"
                number = record.provenance.get("record_index", record.record_id)
                _figures(directory, record, fit.field, {label: prediction}, start, steps,
                         f"{record.source_id.replace('_', ' ')} · fold {fit.fold} · held-out trajectory {number}",
                         fps, fit.spatial_stride)
    result = {"run": fit.path.name, "model": fit.family, "history": fit.history, "fold": fit.fold,
              "best_validation_loss": fit.validation_loss, "test_records": len(test),
              "first_forecast_frame": start, "forecast_horizon": horizon,
              "forecast_frames": len(metrics), "illustrated_record": exemplar,
              "spatial_shape": fit.description["shape"][-2:], "spatial_stride": fit.spatial_stride}
    result.update({f"validation_{name}": value for name, value in fit.validation_criterion.items()})
    for key, values in zip(_METRICS, zip(*metrics)):
        valid = [value for value in values if value is not None]
        result[key] = math.fsum(valid) / len(valid) if valid else None
        if key == "relative_l2":
            result["relative_l2_defined_frames"] = len(valid)
    return result


def _evaluate_case(case, paths, destination, device, start, horizon, steps, fps):
    completed = [path for path in paths if (path / "result.json").is_file()]
    if not completed:
        return False
    if destination.exists():
        raise FileExistsError(f"evaluation already exists: {destination}. Choose a new --output.")
    records, plan = load_prepared(case)
    checksum = _preparation_checksum(case)
    fits = []
    for path in completed:
        fit = _read_fit(path, case, plan, checksum)
        if fit is not None:
            fits.append(fit)
    if not fits:
        return False
    if len({fit.field for fit in fits}) != 1:
        raise ValueError(f"{case}: comparison requires the same scientific field")
    if len({fit.spatial_stride for fit in fits}) != 1:
        raise ValueError(f"{case}: comparison requires the same test spatial_stride")
    catalog = {record.record_id: record for record in records}
    folds = plan.folds
    winners = _select_winners(fits, case)
    for fit in fits:
        for ref in folds[fit.fold].test:
            _checked_forecast_field(fit, catalog[ref.record_id], start, horizon)
    source = read_json(case / "preparation.json")["source"]
    comparison, identity = _comparison_reference(winners, folds, catalog, source)
    for fit in winners.values():
        _checked_forecast_field(fit, comparison, start, horizon)
    with TemporaryDirectory(dir=destination.parent, prefix=".rollout-") as staging:
        staged = Path(staging) / destination.name
        staged.mkdir()
        summary = []
        for fit in fits:
            print(f"Evaluating {case.name}/{fit.path.name}", flush=True)
            summary.append(_evaluate_fit(staged / "runs" / fit.path.name, fit, folds[fit.fold].test,
                                         catalog, start, horizon, steps, fps, device))
        with (staged / "summary.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)

        general = staged / "comparison"
        general.mkdir()
        predictions = {}
        selection = {}
        with (general / "metrics.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(_COLUMNS)
            for family, fit in sorted(winners.items()):
                model = _load_model(fit, device)
                _, values = _forecast(fit, model, comparison, start, horizon, writer, device=device, keep=True)
                del model
                predictions[f"{family.upper()}  H={fit.history}  fold {fit.fold}"] = values
                selection[family] = {"run": fit.path.name, "fold": fit.fold, "history": fit.history,
                                     "checkpoint": str(fit.checkpoint.relative_to(fit.path)),
                                     "best_validation_loss": fit.validation_loss,
                                     "validation_criterion": fit.validation_criterion}
        number = comparison.provenance.get("record_index", comparison.record_id)
        role = (f"held-out trajectory {number}" if identity["kind"] == "saved_test"
                else f"independent trajectory {number} · seed {identity['generation_seed']}")
        _figures(general, comparison, fits[0].field, predictions, start, steps,
                 f"{source['source_id'].replace('_', ' ')} · {role}", fps, fits[0].spatial_stride)
        write_json(general / "selection.json", {
            "criterion": "minimum best_validation_loss per model family, ties by run directory name",
            "first_forecast_frame": start, "forecast_horizon": horizon,
            "spatial_shape": fits[0].description["shape"][-2:],
            "spatial_stride": fits[0].spatial_stride,
            "reference": identity, "models": selection,
            "unfinished_runs": sorted(path.name for path in set(paths) - {fit.path for fit in fits}),
        })
        staged.rename(destination)
    return True


def evaluate(root, *, output=None, device="auto", first_forecast_frame=10, horizon=30,
             steps=None, fps=8, cases=None, case_index=None):
    """Publish one evaluation directory per case and return its path list.

    Step 1 predicts first_forecast_frame, a zero-based index (default 10).
    Each model receives its configured number of history frames immediately
    before that index. All models predict horizon consecutive frames (default
    30), independently of which fits have completed. Reject insufficient history
    or future frames before loading any model. Different validation criteria
    within a family cannot be ranked. Summary and selection files record the
    forecast origin, horizon and checkpoint-selection criterion; per-frame
    metrics retain the saved physical observation times.
    The default inference device is the first visible CUDA GPU when available,
    otherwise CPU. An explicit PyTorch device overrides automatic selection.
    With a benchmark JSON, case_index selects the same zero-based case as training.
    """
    root = Path(root).resolve()
    case_name = None
    if root.is_file():
        config = read_json(root)
        if case_index is not None:
            if cases is not None:
                raise ValueError("choose either cases or case_index")
            case_name = _indexed_case(_benchmark_settings(config), case_index)["name"]
        root = (root.parent / config["output_dir"]).resolve()
    elif case_index is not None:
        raise ValueError("case_index requires the benchmark JSON containing the ordered cases list")
    if not root.is_dir():
        raise FileNotFoundError(f"missing benchmark or experiment directory: {root}")
    _check_integer(first_forecast_frame, "first_forecast_frame", minimum=0)
    _check_integer(horizon, "horizon")
    _check_integer(fps, "fps")
    if fps > 100:
        raise ValueError("fps must be between 1 and 100")
    if steps is not None:
        steps = list(steps)
        for step in steps:
            _check_integer(step, "steps")
        if not steps or steps != sorted(set(steps)):
            raise ValueError("steps must be a nonempty list of increasing, distinct forecast leads")
        if steps[-1] > horizon:
            raise ValueError("snapshot steps must fit the requested horizon")
    search_root = root / case_name if case_name is not None else root
    if case_name is not None and not (search_root / "preparation.json").is_file():
        raise ValueError(f"no prepared data for case index {case_index} ({case_name}) at {search_root}")
    available = _case_paths(search_root)
    if cases is not None:
        selected = set(cases)
        if selected - {path.name for path in available}:
            raise ValueError(f"unknown case selection: {sorted(selected - {path.name for path in available})}")
        available = {case: paths for case, paths in available.items() if case.name in selected}
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    inference_device = torch.device(device)
    print(f"Rollout inference device: {inference_device}", flush=True)
    output = Path(output).resolve() if output is not None else root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    published = []
    for case, paths in available.items():
        destination = output / case.name
        if _evaluate_case(case, paths, destination, inference_device, first_forecast_frame, horizon, steps, fps):
            published.append(destination)
    if not published:
        raise ValueError(f"no completed Spectralop fits found under {search_root}")
    return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="benchmark JSON or campaign, case, or fit directory")
    parser.add_argument("--output", type=Path, help="parent of evaluation outputs (default: ROOT/evaluation)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="case directory name; may be repeated")
    selection.add_argument("--case-index", type=int, help="zero-based case index in the input benchmark JSON")
    parser.add_argument("--device", default="auto",
                        help="inference device (default: auto selects cuda:0 when available, otherwise cpu)")
    parser.add_argument("--first-forecast-frame", type=int, default=10,
                        help="zero-based index of the first predicted frame (default: 10)")
    parser.add_argument("--horizon", type=int, default=30, help="number of predicted frames (default: 30)")
    parser.add_argument("--steps", type=int, nargs="+", help="one-based forecast leads to show in the PNG")
    parser.add_argument("--fps", type=int, default=8, help="GIF frames per second")
    args = parser.parse_args()
    for path in evaluate(args.root, output=args.output, device=args.device,
                         first_forecast_frame=args.first_forecast_frame, horizon=args.horizon,
                         steps=args.steps, fps=args.fps, cases=args.case, case_index=args.case_index):
        print(path)


if __name__ == "__main__":
    main()
