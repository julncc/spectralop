"""Train one saved Datum fold from a JSON experiment configuration.

An optional generation request creates data inside the new experiment root.
Existing data is verified and copied there with its saved memberships intact.
Training uses adjacent trajectory frames or history windows with all channels.
The output path must be new. Every node must see the same configuration,
preparation and output paths. Distributed launchers create remote workers;
the runner only coordinates their preparation, fitting and output artifacts.
"""

import argparse
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger

from ..models import with_unet
from ..utils import write_json
from ..visualization.loss_curves import plot_training_losses
from .callbacks import training_callbacks
from .configuration import load_experiment_config, model_factory
from .devices import trainer_options
from .module import OperatorModule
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


def _save_loss_plot(output, loss):
    """Render the actual saved CSV observations without changing their values."""
    figure, _ = plot_training_losses(output / "metrics" / "metrics.csv", loss=loss)
    path = output / "plots" / "loss.png"
    path.parent.mkdir()
    try:
        figure.savefig(path, dpi=150)
    finally:
        figure.clear()


def _save_result(output, trainer, checkpoint, loss):
    """Publish metrics and their plot before declaring the rank-zero run complete."""
    if not trainer.is_global_zero:
        return
    trainer.logger.save()
    _save_loss_plot(output, loss)
    write_json(output / "result.json", {
        "status": "completed",
        "global_step": trainer.global_step,
        "best_validation_loss": float(checkpoint.best_model_score),
        "best_checkpoint": str(Path(checkpoint.best_model_path).relative_to(output)),
        "last_checkpoint": str(Path(checkpoint.last_model_path).relative_to(output)),
        "metrics_csv": "metrics/metrics.csv",
        "loss_plot": "plots/loss.png",
    })


def run_training(config_path):
    """Compose one configured fit and return its new output directory.

    Validate execution and model settings before generation. Lightning prepares
    shared data and output files on global rank zero, then loads each rank's
    pairs. The new output directory owns the Datum data and folds, portable
    settings, data/runtime provenance, CSV losses, their plot and best/last
    checkpoints. Failed runs may retain partial artifacts; result.json is
    written only after fitting and plotting succeed. Resume and held-out
    evaluation are separate operations.
    """
    config = load_experiment_config(config_path)
    options = trainer_options(config["trainer"])
    pl.seed_everything(config["seed"], workers=True)
    model = _build_model(config["model"])
    module = OperatorModule(model, **config["training"])
    data = TrajectoryData(config)
    output = Path(config["output_dir"])
    callbacks, checkpoint = training_callbacks(config)
    trainer = _build_trainer(output, options, callbacks)
    trainer.fit(module, datamodule=data)
    _save_result(output, trainer, checkpoint, config["training"]["loss"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON experiment configuration")
    run_training(parser.parse_args().config)


if __name__ == "__main__":
    main()
