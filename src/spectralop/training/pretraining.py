"""Train only a Lagrangian operator's transport predictor on prepared pairs.

The caller supplies batches exclusively from its training trajectories. This
adapter does not select folds, construct windows, normalize fields or run a
validation loop. History packing and the selected latest-frame channels belong
to the model/data configuration; transport sees every packed input channel.
"""

from lightning.pytorch import LightningModule
import torch

from ..utils import _finite_number
from .module import (
    _check_batch,
    _check_model,
    _check_transport_model,
    _velocity_penalty,
)
from .objective import Objective, _check_finite

__all__ = ["TransportPretrainingModule"]


class TransportPretrainingModule(LightningModule):
    """Optimize transported selected channels without evaluating the core.

    Require an LSNO/LFNO model with explicit residual_channels. The predictor
    uses the entire input history; the returned warped selected channels are
    compared with the next-frame target. loss is MSE, MAE or relative L2 with
    exactly the same reductions and finite-value contract as Objective.

    The objective is alignment_loss + velocity_weight*velocity_penalty. The
    field coefficient is always one, independent of any later joint-training
    alignment coefficient. For velocities (B,K,2,H,W), the penalty is
    sum_k mean_(b,c,h,w)(v[b,k,c,h,w]**2); streams are summed, not averaged.
    velocity_weight defaults to 0.001 and must be finite and nonnegative.
    With zero weight, omit velocity evaluation and log its penalty as zero.
    Weighted addition uses float64 then returns a finite float32 scalar.

    Adam optimizes only predictor parameters at a fixed positive finite lr,
    default 0.001, with zero weight decay and no scheduler. This adapter does
    not change parameter requires_grad flags or module train/eval modes. The
    caller freezes unused correction parameters for distributed pretraining
    and restores its intended flags before joint training. The correction
    core is never evaluated, so its buffers are not updated.

    Batches must be finite float32 BCHW (inputs, targets) pairs. Use Trainer
    precision="32-true". Lightning owns backward and distributed stepping.
    Log raw train_alignment_loss and train_velocity_penalty separately from
    train_loss, plus lr; epoch losses are sample weighted and synchronized
    across ranks. Distributed sampler padding repeats examples. There is no
    validation step: the caller supplies the training loader only.

    Checkpoints identify this stage and preserve loss, lr and velocity_weight.
    Resume requires matching settings and an explicitly reconstructed model.
    Start a new joint-training optimizer after this stage; its state is not a
    continuation of the pretraining Adam state.
    """

    def __init__(self, model, *, loss="mse", lr=1e-3, velocity_weight=0.001):
        super().__init__()
        _check_model(model)
        _check_transport_model(model, alignment_weight=1.0, velocity_weight=0.0)
        if not any(parameter.requires_grad for parameter in model.predictor.parameters()):
            raise ValueError("model.predictor must have at least one trainable parameter")
        learning_rate = _finite_number(lr, "lr", positive=True)
        self.velocity_weight = _finite_number(
            velocity_weight, "velocity_weight", positive=False,
        )
        self.model = model
        self.objective = Objective(loss)
        self.save_hyperparameters({
            "loss": loss,
            "lr": learning_rate,
            "velocity_weight": self.velocity_weight,
        })

    def setup(self, stage):
        if self.trainer.precision != "32-true":
            raise ValueError(
                'TransportPretrainingModule requires Trainer precision="32-true"'
            )

    def forward(self, inputs):
        return self.model.transport(inputs)[0]

    def _loss_terms(self, inputs, targets):
        """Compute the selected warped-field loss and raw velocity penalty once."""
        prediction, auxiliary = self.model.transport(inputs)
        alignment = self.objective(prediction, targets)
        velocity = alignment.new_zeros(())
        total = alignment
        if self.velocity_weight > 0:
            velocity = _velocity_penalty(auxiliary["velocities"], targets)
            total = (
                alignment.to(torch.float64)
                + self.velocity_weight * velocity.to(torch.float64)
            )
        total = total.to(torch.float32)
        _check_finite(total, "pretraining loss")
        return {
            "loss": total,
            "alignment_loss": alignment,
            "velocity_penalty": velocity,
        }

    def training_step(self, batch, batch_idx):
        inputs, targets = _check_batch(batch)
        terms = self._loss_terms(inputs, targets)
        for name, value in terms.items():
            self.log(
                f"train_{name}", value,
                on_step=False, on_epoch=True, sync_dist=True,
                batch_size=inputs.shape[0],
            )
        return terms["loss"]

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.model.predictor.parameters(), lr=self.hparams.lr, weight_decay=0.0,
        )

    def on_train_epoch_start(self):
        self.log(
            "lr", self.trainer.optimizers[0].param_groups[0]["lr"],
            on_step=False, on_epoch=True, sync_dist=True,
        )

    def on_save_checkpoint(self, checkpoint):
        checkpoint["stage"] = "transport_pretraining"
        checkpoint["pretraining_configuration"] = {"version": 1, **self.hparams}

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("stage") != "transport_pretraining":
            raise ValueError("checkpoint stage must be transport_pretraining")
        saved = checkpoint.get("pretraining_configuration")
        if not isinstance(saved, dict):
            raise ValueError("checkpoint must contain a pretraining_configuration dictionary")
        if type(saved.get("version")) is not int or saved["version"] != 1:
            raise ValueError("checkpoint pretraining_configuration version must be 1")
        for name in ("loss", "lr", "velocity_weight"):
            if saved.get(name) != self.hparams[name]:
                raise ValueError(f"checkpoint {name} must match the pretraining configuration")
