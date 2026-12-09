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
from torch.utils.checkpoint import checkpoint

from ..utils import _check_integer, _finite_number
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


def _check_rollout_targets(targets):
    """Require a nonempty target sequence with explicit batch and time axes."""
    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a PyTorch tensor")
    if targets.ndim != 5 or any(size == 0 for size in targets.shape):
        raise ValueError(
            "targets must have nonempty shape (batch, horizon, channels, height, width)"
        )


def _check_rollout_batch(inputs, targets):
    """Require packed observed history and a complete consecutive target sequence."""
    _check_rollout_targets(targets)
    _check_batch((inputs, targets[:, 0]))
    if inputs.shape[-2:] != targets.shape[-2:]:
        raise ValueError("inputs and targets must have the same spatial shape")
    if inputs.shape[1] % targets.shape[2] != 0:
        raise ValueError("input channels must be a multiple of target channels")
    _check_finite(targets, "targets")


def _check_forecast_mode(mode, horizon, *, prefix=""):
    """Require an explicit forecast length only for an autoregressive stage."""
    if mode not in ("one_step", "rollout"):
        raise ValueError(f"{prefix}mode must be one_step or rollout")
    if mode == "rollout":
        _check_integer(horizon, f"{prefix}horizon")
    elif horizon is not None:
        raise ValueError(f"{prefix}horizon requires {prefix}mode='rollout'")


def _check_transport_model(model, alignment_weight, velocity_weight):
    """Require Lagrangian diagnostics only when a transport term is enabled."""
    if alignment_weight == 0 and velocity_weight == 0:
        return
    from ..models.lagrangian import _LagrangianOperator2d

    if not isinstance(model, _LagrangianOperator2d):
        raise ValueError("transport penalties require an LSNO or LFNO model")
    if alignment_weight > 0 and model.residual_channels is None:
        raise ValueError("alignment_weight requires explicit model.residual_channels")


def _velocity_penalty(velocities, targets):
    """Sum stream-wise means of squared components in normalized map units."""
    if not isinstance(velocities, torch.Tensor):
        raise TypeError("velocities must be a PyTorch tensor")
    if velocities.ndim != 5 or velocities.shape[1] == 0 or velocities.shape[2] != 2:
        raise ValueError("velocities must have shape (batch, streams, 2, height, width)")
    if (
        velocities.shape[0] != targets.shape[0]
        or velocities.shape[-2:] != targets.shape[-2:]
    ):
        raise ValueError("velocities must match targets in batch and spatial shape")
    if velocities.dtype != torch.float32:
        raise TypeError("velocities must have float32 dtype")
    if velocities.device != targets.device:
        raise ValueError("velocities and targets must be on the same device")
    _check_finite(velocities, "velocities")
    penalty = velocities.to(torch.float64).square().mean(dim=(0, 2, 3, 4)).sum()
    penalty = penalty.to(torch.float32)
    _check_finite(penalty, "velocity penalty")
    return penalty


class OperatorModule(LightningModule):
    """Train an operator with a supervised loss and optional transport penalties.

    The model is retained without copying, casting or reseeding. Its trainable
    parameters remain float32 or native complex64. Use Trainer precision
    ``32-true`` and PyTorch 2.10 or newer for native complex-parameter DDP.

    With mode='one_step' (the default), batches are finite float32 BCHW
    (inputs, targets) pairs. Prediction shape must exactly equal target shape.
    loss selects MSE, MAE or relative L2.
    MSE/MAE average every element; relative L2 averages per-example norm ratios.
    Zero-norm relative-L2 targets are errors. Metrics log sample-weighted epoch
    means synchronized across ranks. Padded samplers repeat examples; callers
    requiring exact means must avoid padding. DDP training requires equal local
    batch counts and sizes at synchronized steps.

    alignment_weight and velocity_weight are finite nonnegative real numbers,
    both defaulting to zero. Positive values require LSNO/LFNO, including their
    U/IU variants. Alignment additionally requires model.residual_channels:
    compare those ordered channels of the warped input with targets using the
    same supervised loss. Select latest-frame channels in that mapping when
    training history-to-next-frame predictions; the adapter does not infer them.

    For velocities v of shape (B,K,2,H,W), the raw velocity penalty is
    sum_k mean_(b,c,h,w)(v[b,k,c,h,w]**2), with no average over K and no extra
    factor 1/2. Velocities use normalized map coordinates, not physical PDE
    units. The total is task_loss + alignment_weight*alignment_loss +
    velocity_weight*velocity_penalty. Each enabled term retains its gradients.
    Velocity reduction uses float64 internally and returns finite float32.
    Weighted addition uses float64 then returns finite float32; gradients need
    not be representable for arbitrary field magnitudes or coefficients.

    Log raw task_loss, alignment_loss and velocity_penalty with train_/val_
    prefixes; train_loss/val_loss contain the weighted total. Disabled terms
    are not evaluated and log zero, not a measured diagnostic. Both zero weights
    retain the exact supervised loss/gradients and ordinary model forward call.
    Validation uses the same total, so checkpointing and scheduling on val_loss
    observe that configured objective. Forward inference remains model(x).

    mode='rollout' requires a positive integer horizon. Training batches contain
    packed history inputs (B,history*C,H,W) and targets (B,horizon,C,H,W).
    training_step calls rollout_objective with checkpoint_steps (default True):
    predictions feed back with full gradients, and the four loss components sum
    over forecast time. train_loss is this summed optimization objective;
    train_*_per_step metrics divide each sum by horizon. Batch-size weighting
    counts trajectory sequences.
    The explicit rollout_objective method still performs no logging or backward.

    validation_mode is independent of the training mode. Its default one_step
    uses BCHW pairs. With validation_mode='rollout', validation_horizon is a
    positive integer and validation batches contain the same five-axis targets
    as rollout training. Forecasts feed back without reading future targets.
    Validation never records gradients; Lightning sets evaluation mode. Log
    val_loss and its raw components as means over forecast steps, weighted by
    trajectory batch size across the epoch. val_rollout_loss explicitly names
    the same total. Checkpoint selection, early stopping and plateau scheduling
    use val_loss; its meaning is fixed by the saved validation settings.

    Optimizer settings are owned copies. AdamW defaults to lr=1e-3 and zero
    weight decay. Both Adam and AdamW accept weight_decay and decay_policy.
    The default AdamW policy excludes biases, normalization and scalar/vector
    parameters; Adam defaults to all trainable parameters. Optional StepLR
    scheduling decays once per configured epoch
    interval without reading validation loss. Its saved scheduler state already
    includes the step at a completed training epoch. Optional plateau scheduling
    reads validation loss; checkpoints preserve any observation awaiting its
    step, so full resume applies it once before training continues. Gradient
    clipping and accumulation are Trainer settings.

    Checkpoints contain model state and training configuration, not an
    architecture factory. Rebuild the model explicitly when loading. Full
    resume requires matching loss, optimizer, transport and rollout settings, plus
    Trainer.fit with ckpt_path. RNG, scientific provenance and exact accelerator
    replay are not inferred by this adapter.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        loss="mse",
        optimizer=None,
        alignment_weight=0.0,
        velocity_weight=0.0,
        mode="one_step",
        horizon=None,
        checkpoint_steps=True,
        validation_mode="one_step",
        validation_horizon=None,
    ):
        super().__init__()
        _check_model(model)
        _check_forecast_mode(mode, horizon)
        _check_forecast_mode(validation_mode, validation_horizon, prefix="validation_")
        if not isinstance(checkpoint_steps, bool):
            raise TypeError("checkpoint_steps must be a boolean")
        self.alignment_weight = _finite_number(
            alignment_weight, "alignment_weight", positive=False,
        )
        self.velocity_weight = _finite_number(
            velocity_weight, "velocity_weight", positive=False,
        )
        _check_transport_model(model, self.alignment_weight, self.velocity_weight)
        self.model = model
        self.objective = Objective(loss)
        self.save_hyperparameters(
            {
                "loss": loss,
                "optimizer": optimizer_config(optimizer),
                "alignment_weight": self.alignment_weight,
                "velocity_weight": self.velocity_weight,
                "mode": mode,
                "horizon": horizon,
                "checkpoint_steps": checkpoint_steps,
                "validation_mode": validation_mode,
                "validation_horizon": validation_horizon,
            }
        )
        self._pending_scheduler_metric = None
        self._resume_scheduler_metric = None

    def setup(self, stage):
        if self.trainer.precision != "32-true":
            raise ValueError('OperatorModule requires Trainer precision="32-true"')

    def forward(self, inputs):
        return self.model(inputs)

    def _log_loss(self, loss, name, batch_size):
        self.log(
            name,
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

    def _prediction_and_loss_terms(self, inputs, targets):
        """Evaluate once and return prediction, total and raw differentiable terms."""
        enabled = self.alignment_weight > 0 or self.velocity_weight > 0
        if enabled:
            prediction, auxiliary = self.model(inputs, return_aux=True)
        else:
            prediction = self(inputs)
        task = self.objective(prediction, targets)
        alignment = task.new_zeros(())
        velocity = task.new_zeros(())
        total = task
        if self.alignment_weight > 0:
            warped = auxiliary["warped"]
            _check_field(warped, "warped")
            alignment = self.objective(warped[:, self.model.residual_channels], targets)
            total = (
                total.to(torch.float64)
                + self.alignment_weight * alignment.to(torch.float64)
            )
        if self.velocity_weight > 0:
            velocity = _velocity_penalty(auxiliary["velocities"], targets)
            total = (
                total.to(torch.float64)
                + self.velocity_weight * velocity.to(torch.float64)
            )
        total = total.to(torch.float32)
        _check_finite(total, "total loss")
        return prediction, {
            "loss": total,
            "task_loss": task,
            "alignment_loss": alignment,
            "velocity_penalty": velocity,
        }

    def rollout_objective(self, inputs, targets, *, checkpoint_steps=True, reduction="sum"):
        """Predict a consecutive future and reduce its differentiable loss terms.

        inputs is finite float32 (B,history*C,X,Y), packed oldest frame first;
        targets is finite float32 (B,horizon,C,X,Y). All axes are nonempty.
        Both tensors share batch size, spatial grid and device. Input channels
        must be a multiple of C; history is their quotient. Horizon is the
        explicit target-time length. Validate the entire batch before forward.

        At each step, predict one frame, remove the oldest C input channels and
        append the prediction. Never feed targets into the history or detach
        predictions. The model must return a frame matching the current target.
        For step s, L_s = task_s + alignment_weight*alignment_s
        + velocity_weight*velocity_s, using the same reductions as one-step
        training. With reduction='sum' (the default), each raw component and
        the weighted total are summed over time. reduction='mean' divides the
        float64 accumulators by horizon before their checked float32 conversion,
        so a representable mean does not overflow its temporary temporal sum. The task
        objective averages over the batch independently at each step; relative
        L2 therefore uses each frame's target norm, not a whole-trajectory norm.

        Return (predictions, terms), where predictions is (B,horizon,C,X,Y)
        and terms has scalar loss, task_loss, alignment_loss, velocity_penalty.
        All enabled paths retain their graphs. Backward on terms['loss'] uses
        the selected temporal reduction; joint training always selects the sum.

        checkpoint_steps is a boolean, default True. When gradients are enabled,
        nonreentrant activation checkpointing recomputes each prediction and its
        loss terms during backward, preserving PyTorch RNG state. It also works
        when observed inputs do not require gradients. Model forwards must not
        mutate inputs or persistent state: recomputation must implement the same
        function. Disable checkpointing for models with such side effects. In a
        no-grad context, steps run directly. This method does not change model
        mode or grad mode, mutate caller tensors, call backward, or update weights.
        It cannot validate scientific fold identities; those belong to data slicing.
        """
        if not isinstance(checkpoint_steps, bool):
            raise TypeError("checkpoint_steps must be a boolean")
        if reduction not in ("sum", "mean"):
            raise ValueError("reduction must be sum or mean")
        _check_rollout_batch(inputs, targets)
        channels = targets.shape[2]
        window = inputs
        predictions = []
        totals = {
            name: inputs.new_zeros((), dtype=torch.float64)
            for name in ("loss", "task_loss", "alignment_loss", "velocity_penalty")
        }
        for step in range(targets.shape[1]):
            if checkpoint_steps and torch.is_grad_enabled():
                prediction, terms = checkpoint(
                    self._prediction_and_loss_terms, window, targets[:, step],
                    use_reentrant=False, preserve_rng_state=True,
                )
            else:
                prediction, terms = self._prediction_and_loss_terms(window, targets[:, step])
            predictions.append(prediction)
            for name, value in terms.items():
                totals[name] = totals[name] + value.to(torch.float64)
            window = torch.cat((window[:, channels:], prediction), dim=1)
        for name, value in totals.items():
            if reduction == "mean":
                value = value / targets.shape[1]
            totals[name] = value.to(torch.float32)
            _check_finite(totals[name], f"rollout {name}")
        return torch.stack(predictions, dim=1), totals

    def _step(self, batch, stage):
        inputs, targets = _check_batch(batch)
        _, terms = self._prediction_and_loss_terms(inputs, targets)
        for name, value in terms.items():
            self._log_loss(value, f"{stage}_{name}", inputs.shape[0])
        return terms["loss"]

    def training_step(self, batch, batch_idx):
        if self.hparams.mode == "rollout":
            return self._rollout_step(batch)
        return self._step(batch, "train")

    def _rollout_step(self, batch):
        """Optimize the summed forecast objective and log its per-step scale."""
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("batch must be an (inputs, targets) tuple or list")
        inputs, targets = batch
        _check_rollout_targets(targets)
        if targets.shape[1] != self.hparams.horizon:
            raise ValueError("target horizon must match the training configuration")
        _, terms = self.rollout_objective(
            inputs, targets, checkpoint_steps=self.hparams.checkpoint_steps,
        )
        for name, value in terms.items():
            self._log_loss(value, f"train_{name}", inputs.shape[0])
            self._log_loss(
                value / self.hparams.horizon, f"train_{name}_per_step", inputs.shape[0],
            )
        return terms["loss"]

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        if self.hparams.validation_mode == "rollout":
            return self._rollout_validation_step(batch)
        return self._step(batch, "val")

    def _rollout_validation_step(self, batch):
        """Score recursive forecasts by their mean per-step configured loss."""
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("batch must be an (inputs, targets) tuple or list")
        inputs, targets = batch
        _check_rollout_targets(targets)
        horizon = self.hparams.validation_horizon
        if targets.shape[1] != horizon:
            raise ValueError("target horizon must match the validation configuration")
        _, means = self.rollout_objective(
            inputs, targets, checkpoint_steps=False, reduction="mean",
        )
        for name, value in means.items():
            self._log_loss(value, f"val_{name}", inputs.shape[0])
        self._log_loss(means["loss"], "val_rollout_loss", inputs.shape[0])
        return means["loss"]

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
            self.hparams.optimizer.get("scheduler", {}).get("name") == "plateau"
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
        for name in (
            "loss", "optimizer", "alignment_weight", "velocity_weight",
            "mode", "horizon", "checkpoint_steps",
            "validation_mode", "validation_horizon",
        ):
            if name not in saved or saved[name] != self.hparams[name]:
                raise ValueError(
                    f"checkpoint {name} must match the training configuration"
                )
        self._resume_scheduler_metric = checkpoint.get("pending_scheduler_metric")

    def on_train_start(self):
        if (
            self.hparams.optimizer.get("scheduler", {}).get("name") == "plateau"
            and self._resume_scheduler_metric is not None
            and self.trainer.ckpt_path is not None
        ):
            self.lr_schedulers().step(self._resume_scheduler_metric)
        self._resume_scheduler_metric = None
        self._pending_scheduler_metric = None
