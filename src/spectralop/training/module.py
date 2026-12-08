"""Optional Lightning adapter for explicit supervised operator training.

Models receive prepared tensors. Scientific records, fold selection, generation,
frame packing and normalization remain separate from the optimization step.
Lightning owns backward, distributed synchronization and automatic stepping.
"""

from copy import deepcopy

from lightning.pytorch import LightningModule
from lightning.pytorch.trainer.states import TrainerFn
import torch
from torch import nn

from .objective import Objective, _check_field, _check_finite
from .optimizers import configure_optimizer, optimizer_config

__all__ = ["OperatorModule"]


def _check_model(model):
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch nn.Module")
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("model must have at least one trainable parameter")
    for name, parameter in model.named_parameters():
        if parameter.dtype not in (torch.float32, torch.complex64):
            raise TypeError(
                f"model parameter {name!r} must have float32 or complex64 dtype"
            )


def _check_batch(batch):
    """Validate an explicit pair before the model can read its input."""
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError("batch must be an (inputs, targets) tuple or list")
    inputs, targets = batch
    _check_field(inputs, "inputs")
    _check_field(targets, "targets")
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("inputs and targets must have the same batch size")
    if inputs.device != targets.device:
        raise ValueError("inputs and targets must be on the same device")
    _check_finite(inputs, "inputs")
    _check_finite(targets, "targets")
    return inputs, targets


class OperatorModule(LightningModule):
    """Train a supplied operator with MSE/MAE and configured Adam or AdamW.

    The model is retained without copying, casting or reseeding. Its trainable
    parameters remain float32 or native complex64. Use Trainer precision
    ``32-true`` and PyTorch 2.10 or newer for native complex-parameter DDP.

    Batches are finite float32 BCHW (inputs, targets) pairs. Prediction shape
    must exactly equal target shape. Losses average all elements equally and
    log sample-weighted epoch means synchronized across ranks. Padded samplers
    repeat examples; callers requiring exact means must avoid padding. DDP
    training requires equal local batch counts and sizes at synchronized steps.

    Optimizer settings are owned copies. AdamW defaults to lr=1e-3 and zero
    weight decay; its decay excludes biases, normalization and scalar/vector
    parameters. Optional plateau scheduling reads validation loss. Checkpoints
    preserve any validation observation awaiting a scheduler step, so full
    resume applies it once before training continues. Gradient clipping and
    accumulation are Trainer settings.

    Checkpoints contain model state and training configuration, not an
    architecture factory. Rebuild the model explicitly when loading. Full
    resume requires matching loss/optimizer settings and Trainer.fit with
    ckpt_path. RNG, scientific provenance and exact accelerator replay are
    not inferred by this adapter.
    """

    def __init__(self, model: nn.Module, *, loss="mse", optimizer=None):
        super().__init__()
        _check_model(model)
        self.model = model
        self.objective = Objective(loss)
        self.save_hyperparameters(
            {"loss": loss, "optimizer": optimizer_config(optimizer)}
        )
        self._pending_scheduler_metric = None
        self._resume_scheduler_metric = None

    def setup(self, stage):
        if self.trainer.precision != "32-true":
            raise ValueError('OperatorModule requires Trainer precision="32-true"')

    def forward(self, inputs):
        return self.model(inputs)

    def _log_loss(self, loss, stage, batch_size):
        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

    def _step(self, batch, stage):
        inputs, targets = _check_batch(batch)
        loss = self.objective(self(inputs), targets)
        self._log_loss(loss, stage, inputs.shape[0])
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return configure_optimizer(self.model, self.hparams.optimizer)

    def on_train_epoch_start(self):
        self.log(
            "lr",
            self.trainer.optimizers[0].param_groups[0]["lr"],
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

    def on_validation_epoch_end(self):
        if (
            "scheduler" in self.hparams.optimizer
            and self.trainer.state.fn == TrainerFn.FITTING
            and not self.trainer.sanity_checking
        ):
            # Both validation-end and train-epoch-end checkpoints precede the step.
            self._pending_scheduler_metric = float(
                self.trainer.callback_metrics["val_loss"]
            )

    def lr_scheduler_step(self, scheduler, metric):
        super().lr_scheduler_step(scheduler, metric)
        self._pending_scheduler_metric = None

    def on_save_checkpoint(self, checkpoint):
        """Save independent settings and any observation awaiting a scheduler step."""
        checkpoint["training_configuration"] = deepcopy({"version": 1, **self.hparams})
        if self._pending_scheduler_metric is not None:
            checkpoint["pending_scheduler_metric"] = self._pending_scheduler_metric

    def on_load_checkpoint(self, checkpoint):
        """Reject changed training settings and retain the pending observation."""
        saved = checkpoint.get("training_configuration")
        if not isinstance(saved, dict):
            raise ValueError(
                "checkpoint must contain a training_configuration dictionary"
            )
        if type(saved.get("version")) is not int or saved["version"] != 1:
            raise ValueError("checkpoint training_configuration version must be 1")
        for name in ("loss", "optimizer"):
            if saved.get(name) != self.hparams[name]:
                raise ValueError(
                    f"checkpoint {name} must match the training configuration"
                )
        self._resume_scheduler_metric = checkpoint.get("pending_scheduler_metric")

    def on_train_start(self):
        if (
            "scheduler" in self.hparams.optimizer
            and self._resume_scheduler_metric is not None
            and self.trainer.ckpt_path is not None
        ):
            self.lr_schedulers().step(self._resume_scheduler_metric)
        self._resume_scheduler_metric = None
        self._pending_scheduler_metric = None
