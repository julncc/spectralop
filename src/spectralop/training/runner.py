"""Train one saved Datum fold from a JSON experiment configuration.

An optional generation request creates data inside the new experiment root.
Existing data is verified and copied there with its saved memberships intact.
Joint training uses one-step windows or differentiable trajectory rollouts.
Validation independently selects one-step windows or recursive trajectories.
Transport pretraining uses one-step windows from training trajectories only.
After joint fitting, the best checkpoint illustrates one train and one validation
sample using each role's configured forecast length. These are visual diagnostics,
not aggregate scores or a replacement for held-out evaluation.
The output path must be new. Every node must see the same configuration,
preparation and output paths. Distributed launchers create remote workers;
the runner only coordinates their preparation, fitting and output artifacts.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from ..models import with_unet
from ..utils import write_json
from ..visualization.loss_curves import plot_training_losses
from ..visualization.rollouts import plot_rollouts
from .callbacks import PretrainingMetadata, training_callbacks
from .configuration import load_experiment_config, model_factory
from .devices import trainer_options
from .module import OperatorModule
from .pretraining import TransportPretrainingModule
from .rollout import autoregressive_rollout
from .trajectory_data import TrajectoryData

__all__ = ["run_training"]


def _build_model(config):
    """Construct the requested operator and optional U/IU enhancement."""
    model = model_factory(config["name"])(**config["parameters"])
    if config["unet"] is not None:
        model = with_unet(model, **config["unet"])
    return model


def _build_trainer(output, options, callbacks):
    """Construct Lightning with explicit execution, logging and callback settings."""
    return pl.Trainer(
        **options,
        precision="32-true",
        benchmark=False,
        logger=CSVLogger(output, name="metrics", version="", flush_logs_every_n_steps=1),
        callbacks=callbacks,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=output,
    )


def _save_loss_plot(
    output, loss, *, pretraining=False, rollout=False, validation_rollout=False,
):
    """Render the actual saved CSV observations without changing their values."""
    figure, axes = plot_training_losses(
        output / "metrics" / "metrics.csv", loss=loss, validation=not pretraining,
    )
    if pretraining:
        axes.set_title("Transport pretraining loss")
        axes.set_ylabel("Alignment loss + weighted velocity penalty")
    elif rollout or validation_rollout:
        axes.set_title("Training and validation objectives")
        axes.set_ylabel("Configured objective")
        train_label = "sum over forecast steps" if rollout else "one-step mean"
        val_label = "mean over forecast steps" if validation_rollout else "one-step mean"
        axes.lines[0].set_label(f"Train: {train_label}")
        axes.lines[1].set_label(f"Validation: {val_label}")
        axes.legend()
    path = output / "plots" / "loss.png"
    path.parent.mkdir()
    try:
        figure.savefig(path, dpi=150)
    finally:
        figure.clear()


def _prediction_sample(data, role):
    """Read the earliest window of the smallest saved record ID in one role."""
    samples = data.summary["samples"][role]
    index = min(
        range(len(samples)),
        key=lambda index: (samples[index]["record_id"], samples[index]["input_frames"][0]),
    )
    inputs, targets = data.datasets[role][index]
    info = dict(samples[index])
    mode = data.summary["sampling"][role]["mode"]
    if mode == "one_step":
        targets = targets.unsqueeze(0)
        info["target_frames"] = [info.pop("target_frame")]
        info["target_times"] = [info.pop("target_time")]
    info.update(mode=mode, horizon=len(targets))
    history = inputs.reshape(len(info["input_frames"]), *targets.shape[1:])
    return history.numpy(), targets.numpy(), info


def _load_prediction_model(config, checkpoint_path):
    """Restore the selected weights without mutating the fitted model or CPU RNG."""
    with torch.random.fork_rng(devices=[]):
        module = OperatorModule.load_from_checkpoint(
            checkpoint_path, model=_build_model(config), map_location="cpu",
            weights_only=True,
        )
    return module.model


def _plot_prediction_channels(output, role, reference, prediction, info, description):
    """Save truth, prediction and signed error with original observation labels."""
    count = len(reference)
    steps = sorted({0, (count - 1) // 2, count - 1})
    frame_labels = [
        f"{frame} · t={time:g}"
        for frame, time in zip(info["target_frames"], info["target_times"])
    ]
    channels = []
    role_label = "Training" if role == "train" else "Validation"
    for channel, name in enumerate(description["channel_names"]):
        units = description["channel_units"]
        unit = units[channel] if units else description["unit"]
        label = f"{name} ({unit})" if unit else name
        png, gif = plot_rollouts(
            output / "plots" / "predictions" / role / f"channel-{channel}",
            reference[:, channel], {"Best checkpoint": prediction[:, channel]},
            steps=steps, frame_numbers=frame_labels,
            title=f"{role_label} · {info['record_id']} · best validation checkpoint",
            channel_label=label, fps=8,
        )
        channels.append({
            "name": name, "png": str(png.relative_to(output)),
            "gif": str(gif.relative_to(output)),
        })
    return channels


def _save_prediction_plots(output, trainer, checkpoint):
    """Inspect validated role samples on one device, without reading test data."""
    data = trainer.datamodule
    model = _load_prediction_model(data.config["model"], checkpoint.best_model_path)
    manifest = {
        "checkpoint": str(Path(checkpoint.best_model_path).relative_to(output)),
        "field": data.summary["field"],
        "selection": "first_window_of_smallest_record_id",
    }
    for role in ("train", "val"):
        history, reference, info = _prediction_sample(data, role)
        prediction = np.stack(list(autoregressive_rollout(
            model, history, len(reference), device=trainer.strategy.root_device,
        )))
        info["channels"] = _plot_prediction_channels(
            output, role, reference, prediction, info, data.summary["field_descriptions"][role],
        )
        info["spatial_shape"] = list(reference.shape[-2:])
        info["spatial_stride"] = data.summary["spatial_stride"][role]
        manifest[role] = info
    return manifest


def _save_result(output, trainer, checkpoint, loss, pretraining):
    """Publish losses and prediction plots before declaring the run complete."""
    if not trainer.is_global_zero:
        return
    trainer.logger.save()
    settings = trainer.lightning_module.hparams
    _save_loss_plot(
        output, loss, rollout=settings.mode == "rollout",
        validation_rollout=settings.validation_mode == "rollout",
    )
    prediction_plots = _save_prediction_plots(output, trainer, checkpoint)
    write_json(output / "result.json", {
        "status": "completed",
        "global_step": trainer.global_step,
        "best_validation_loss": float(checkpoint.best_model_score),
        "validation": {
            "mode": settings.validation_mode,
            "horizon": settings.validation_horizon,
            "metric": "val_loss",
            "temporal_reduction": "mean",
            "spatial_shape": trainer.datamodule.summary["field_descriptions"]["val"]["shape"][-2:],
            "spatial_stride": trainer.datamodule.summary["spatial_stride"]["val"],
        },
        "best_checkpoint": str(Path(checkpoint.best_model_path).relative_to(output)),
        "last_checkpoint": str(Path(checkpoint.last_model_path).relative_to(output)),
        "metrics_csv": "metrics/metrics.csv",
        "loss_plot": "plots/loss.png",
        "prediction_plots": prediction_plots,
        "pretraining": {
            "epochs": pretraining["epochs"],
            "result": "pretraining/result.json" if pretraining["epochs"] else None,
        },
    })


@contextmanager
def _frozen_core(model):
    """Exclude the correction core from DDP gradients and restore every flag."""
    flags = [(parameter, parameter.requires_grad) for parameter in model.core.parameters()]
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, trainable in flags:
            parameter.requires_grad_(trainable)


def _pretraining_trainer(config):
    """Use the configured devices with a fixed train-only Adam stage budget."""
    options = trainer_options(config["trainer"])
    options.update(
        max_epochs=config["pretraining"]["epochs"], accumulate_grad_batches=1,
        gradient_clip_val=0.0, limit_val_batches=0,
    )
    output = Path(config["output_dir"]) / "pretraining"
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints", save_top_k=0, save_last=True,
        save_on_train_epoch_end=True,
    )
    return _build_trainer(output, options, [PretrainingMetadata(config), checkpoint])


def _save_pretraining_result(config, trainer):
    """Publish the completed stage separately from joint-training artifacts."""
    if not trainer.is_global_zero:
        return
    output = Path(config["output_dir"]) / "pretraining"
    trainer.logger.save()
    _save_loss_plot(output, config["training"]["loss"], pretraining=True)
    write_json(output / "result.json", {
        "stage": "transport_pretraining",
        "status": "completed",
        "epochs": config["pretraining"]["epochs"],
        "global_step": trainer.global_step,
        "last_checkpoint": "checkpoints/last.ckpt",
        "metrics_csv": "metrics/metrics.csv",
        "loss_plot": "plots/loss.png",
    })


def _fit_pretraining(model, data, config):
    """Fit transport on train windows, then release the core for a fresh optimizer."""
    if config["pretraining"]["epochs"] == 0:
        return
    training = config["training"]
    module = TransportPretrainingModule(
        model, loss=training["loss"], lr=training["optimizer"]["lr"],
        velocity_weight=training["velocity_weight"],
    )
    roles = data.roles
    training_mode = data.training_mode
    data.roles = ("train",)
    data.training_mode = "one_step"
    try:
        with _frozen_core(model):
            trainer = _pretraining_trainer(config)
            trainer.fit(module, datamodule=data)
        _save_pretraining_result(config, trainer)
    finally:
        data.roles = roles
        data.training_mode = training_mode


def run_training(config_path):
    """Compose one configured fit and return its new output directory.

    Validate execution and model settings before generation. Lightning prepares
    shared data and output files on global rank zero, then loads each rank's
    pairs. The new output directory owns the Datum data and folds, portable
    settings, data/runtime provenance, CSV losses, their plot and best/last
    checkpoints. The best checkpoint saves one deterministic train and validation
    prediction comparison per channel under plots/predictions/. PNGs show the
    first, middle and last forecasts; GIFs show the complete configured horizon
    (one frame for one-step samples). The saved result identifies each source
    record, group, frame and physical time. Only global rank zero renders them.
    Failed runs may retain partial artifacts; result.json is
    written only after fitting and plotting succeed. Resume and held-out
    evaluation are separate operations.

    Enabled transport pretraining uses only saved training windows and writes
    its own metrics, checkpoint and result under pretraining/. Joint fitting
    reuses the prepared data and learned predictor, with a fresh optimizer.
    """
    config = load_experiment_config(config_path)
    trainer_options(config["trainer"])
    pl.seed_everything(config["seed"], workers=True)
    model = _build_model(config["model"])
    data = TrajectoryData(config)
    _fit_pretraining(model, data, config)
    module = OperatorModule(model, **config["training"])
    output = Path(config["output_dir"])
    callbacks, checkpoint = training_callbacks(config)
    trainer = _build_trainer(output, trainer_options(config["trainer"]), callbacks)
    trainer.fit(module, datamodule=data)
    _save_result(output, trainer, checkpoint, config["training"]["loss"], config["pretraining"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON experiment configuration")
    run_training(parser.parse_args().config)


if __name__ == "__main__":
    main()
