"""Evaluate finished Spectralop fits by rolling forward from observed history.

Run with a benchmark JSON, campaign directory, case directory or finished fit
directory. Each case publishes held-out metrics and field/error PNGs and GIFs.
The comparison uses the lowest saved validation loss per model family.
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
from .trajectory_pairs import _check_description, _field_description, _time_step, _trajectory_field


_METRICS = ("l2", "relative_l2", "mae", "ssim")
_COLUMNS = ("run", "model", "fold", "history", "record_id", "group_id", "step", "frame", "time", *_METRICS)


@dataclass
class _Fit:
    path: Path
    family: str
    model_config: dict
    fold: int
    history: int
    field: str
    description: dict
    checkpoint: Path
    loss_name: str
    validation_loss: float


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
    return _Fit(path, family, model, fold.index, data["history"], data["field"],
                saved["data"]["field_description"], checkpoint, config["training"]["loss"], loss)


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


def _forecast(fit, model, record, start, horizon, writer, *, device, keep):
    """Write every forecast metric and retain fields only for illustrated trajectories."""
    field = _trajectory_field(record, fit.field, start)
    description = _field_description(field, fit.history, _time_step(field, record.record_id))
    _check_description(description, fit.description, record.record_id)
    values = field.values
    count = len(values) - start if horizon is None else horizon
    if start + count > len(values):
        raise ValueError(f"{record.record_id}: horizon {count} exceeds {len(values) - start} forecast frames")
    reference = values[start:start + count]
    # One physical intensity range per channel, shared by every frame/model on this record.
    ranges = np.max(values, axis=(0, 2, 3)).astype(np.float64) - np.min(values, axis=(0, 2, 3))
    predictions = np.empty(reference.shape, dtype=np.float32) if keep else None
    metrics = []
    frames = autoregressive_rollout(model, values[start - fit.history:start], count, device=device)
    try:
        for step, prediction in enumerate(frames, start=1):
            index = start + step - 1
            scores = frame_metrics(prediction, reference[step - 1], data_ranges=ranges)
            writer.writerow((fit.path.name, fit.family, fit.fold, fit.history, record.record_id,
                             record.group_id, step, index, float(field.times[index]),
                             *(scores[key] for key in _METRICS)))
            metrics.append([scores[key] for key in _METRICS])
            if keep:
                predictions[step - 1] = prediction
    except (ValueError, FloatingPointError) as error:
        raise ValueError(f"{fit.path}: record {record.record_id}, step {len(metrics) + 1}: {error}") from error
    return metrics, predictions


def _figures(directory, record, field_name, predictions, start, steps, title, fps):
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
            directory / f"channel-{channel}", field.values[start:start + count, channel],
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
                         f"{record.source_id.replace('_', ' ')} · fold {fit.fold} · held-out trajectory {number}", fps)
    result = {"run": fit.path.name, "model": fit.family, "history": fit.history, "fold": fit.fold,
              "best_validation_loss": fit.validation_loss, "test_records": len(test),
              "forecast_frames": len(metrics), "illustrated_record": exemplar}
    for key, values in zip(_METRICS, zip(*metrics)):
        valid = [value for value in values if value is not None]
        result[key] = math.fsum(valid) / len(valid) if valid else None
        if key == "relative_l2":
            result["relative_l2_defined_frames"] = len(valid)
    return result


def _evaluate_case(case, paths, destination, device, horizon, steps, fps):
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
    catalog = {record.record_id: record for record in records}
    folds = plan.folds
    start = max(fit.history for fit in fits)
    winners = {}
    for fit in sorted(fits, key=lambda item: (item.validation_loss, item.path.name)):
        winner = winners.setdefault(fit.family, fit)
        if fit.loss_name != winner.loss_name:
            raise ValueError(f"{case}: validation losses for {fit.family} use different objectives")
    source = read_json(case / "preparation.json")["source"]
    comparison, identity = _comparison_reference(winners, folds, catalog, source)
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
                                     "best_validation_loss": fit.validation_loss}
        number = comparison.provenance.get("record_index", comparison.record_id)
        role = (f"held-out trajectory {number}" if identity["kind"] == "saved_test"
                else f"independent trajectory {number} · seed {identity['generation_seed']}")
        _figures(general, comparison, fits[0].field, predictions, start, steps,
                 f"{source['source_id'].replace('_', ' ')} · {role}", fps)
        write_json(general / "selection.json", {
            "criterion": "minimum best_validation_loss per model family, ties by run directory name",
            "first_forecast_frame": start, "reference": identity, "models": selection,
            "unfinished_runs": sorted(path.name for path in set(paths) - {fit.path for fit in fits}),
        })
        staged.rename(destination)
    return True


def evaluate(root, *, output=None, device="auto", horizon=None, steps=None, fps=8, cases=None, case_index=None):
    """Publish one evaluation directory per case and return its path list.

    Step 1 forecasts the first frame after the common observed prefix. Each
    model gets its configured history ending at that same origin. Test scores
    cover every record and every forecast frame through the requested horizon.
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
    if horizon is not None:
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
        if horizon is not None and steps[-1] > horizon:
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
        if _evaluate_case(case, paths, destination, inference_device, horizon, steps, fps):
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
    parser.add_argument("--horizon", type=int, help="forecast steps (default: to end of trajectory)")
    parser.add_argument("--steps", type=int, nargs="+", help="one-based forecast leads to show in the PNG")
    parser.add_argument("--fps", type=int, default=8, help="GIF frames per second")
    args = parser.parse_args()
    for path in evaluate(args.root, output=args.output, device=args.device, horizon=args.horizon,
                         steps=args.steps, fps=args.fps, cases=args.case, case_index=args.case_index):
        print(path)


if __name__ == "__main__":
    main()
