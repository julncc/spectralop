"""Check supervised loss mathematics, Lightning optimization and exact CPU replay."""

import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.fno import build_fno
from spectralop.models.lagrangian import build_lfno, build_lsno
from spectralop.models.sno import build_sno
from spectralop.training import OperatorModule
from spectralop.models.unet import with_unet


class LearnedScale(nn.Module):
    """Make loss values, gradients and optimization independently calculable."""

    def __init__(self, value=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=torch.float32))

    def forward(self, values):
        return self.weight * values


class PrescribedOutput(LearnedScale):
    """Return an intentionally invalid prediction while retaining a valid trainable parameter."""

    def __init__(self, output):
        super().__init__()
        self.output = output

    def forward(self, values):
        return self.output


def small_operator(kind):
    """Construct each public family on one small, supported grid."""
    options = dict(in_channels=1, out_channels=1, hidden_channels=4, n_layers=1)
    if kind == "fno":
        return build_fno(**options, n_modes=(4, 4))
    if kind == "sno":
        return build_sno(**options, size=(8, 8), shears=(1,))
    options.update(
        size=(8, 8),
        residual_channels=(0,),
        predictor_hidden_channels=4,
        predictor_n_modes=(4, 4),
        predictor_n_layers=1,
        n_streams=1,
        sigma=0.3,
        scale=0.2,
        steps=2,
    )
    if kind == "lsno":
        return build_lsno(**options, shears=(1,))
    if kind == "lfno":
        return build_lfno(**options, n_modes=(4, 4))
    raise ValueError(kind)


class TrainingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, original)
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)
        directory = tempfile.TemporaryDirectory(prefix="spectralop-training-test-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.inputs = torch.arange(1, 5, dtype=torch.float32).reshape(1, 1, 2, 2)
        self.targets = torch.zeros_like(self.inputs)

    def trainer(self, *, epochs=1):
        return pl.Trainer(
            accelerator="cpu",
            devices=1,
            precision="32-true",
            max_epochs=epochs,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            default_root_dir=self.directory,
        )

    def assert_optimizer_states_equal(self, actual, expected):
        self.assertEqual(actual["param_groups"], expected["param_groups"])
        self.assertEqual(actual["state"].keys(), expected["state"].keys())
        for key, values in actual["state"].items():
            self.assertEqual(values.keys(), expected["state"][key].keys())
            for name, value in values.items():
                other = expected["state"][key][name]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, other, rtol=0, atol=0)
                else:
                    self.assertEqual(value, other)


class TrainingConfigurationTests(TrainingTestCase):
    def test_model_requires_torch_module(self):
        """This test aims to verify that OperatorModule rejects objects that are not nn.Module instances.

        Test ID: TR01a
        Given: None, a dictionary or a callable function in place of model.
        When: Construct the training adapter.
        Expect: TypeError for every value.
        Why: Parameter ownership and checkpoint state require a registered PyTorch model.
        """
        for model in (None, {}, lambda values: values):
            with self.subTest(model=model), self.assertRaises(TypeError):
                OperatorModule(model)

    def test_loss_name_must_be_supported(self):
        """This test aims to verify that OperatorModule rejects unknown loss choices.

        Test ID: TR01b
        Given: Loss names "relative", "MSE", an empty string or None.
        When: Construct an adapter around LearnedScale.
        Expect: ValueError.
        Why: A misspelled objective must not silently select a different optimization problem.
        """
        for loss in ("relative", "MSE", "", None):
            with self.subTest(loss=loss), self.assertRaises(ValueError):
                OperatorModule(LearnedScale(), loss=loss)

    def test_optimizer_settings_require_real_numbers(self):
        """This test aims to verify that OperatorModule rejects ambiguous optimizer-setting types.

        Test ID: TR01c
        Given: optimizer.lr or optimizer.weight_decay receives True, a string, None or a complex value.
        When: Construct each adapter.
        Expect: TypeError.
        Why: Optimizer settings must not be inferred through implicit boolean or string conversion.
        """
        for name in ("lr", "weight_decay"):
            for value in (True, "0.1", None, 1 + 0j):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    OperatorModule(LearnedScale(), optimizer={name: value})

    def test_learning_rate_must_be_positive_and_finite(self):
        """This test aims to verify that OperatorModule requires a positive finite learning rate.

        Test ID: TR01d
        Given: Learning rates zero, -0.1, NaN or either infinity.
        When: Construct each adapter.
        Expect: ValueError.
        Why: The declared optimizer must have a usable finite update scale.
        """
        for value in (0, -0.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OperatorModule(LearnedScale(), optimizer={"lr": value})

    def test_weight_decay_must_be_nonnegative_and_finite(self):
        """This test aims to verify that OperatorModule requires nonnegative finite weight decay.

        Test ID: TR01e
        Given: Weight decays -0.1, NaN or either infinity.
        When: Construct each adapter.
        Expect: ValueError.
        Why: An invalid regularization setting must fail before training begins.
        """
        for value in (-0.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OperatorModule(LearnedScale(), optimizer={"weight_decay": value})

    def test_model_must_have_a_trainable_parameter(self):
        """This test aims to verify that OperatorModule rejects models without trainable parameters.

        Test ID: TR01f
        Given: nn.Identity and a LearnedScale whose only parameter is frozen.
        When: Construct each adapter.
        Expect: ValueError.
        Why: Creating an optimizer for a model that cannot update is an invalid training request.
        """
        frozen = LearnedScale().requires_grad_(False)
        for model in (nn.Identity(), frozen):
            with self.subTest(model=model), self.assertRaises(ValueError):
                OperatorModule(model)

    def test_model_parameter_dtype_must_be_supported(self):
        """This test aims to verify that OperatorModule rejects unsupported parameter precision.

        Test ID: TR01g
        Given: A trainable scalar parameter stored as float16, float64 or complex128.
        When: Construct the adapter.
        Expect: TypeError rather than a silent parameter cast.
        Why: The adapter's verified training contract uses float32 and native complex64 parameters.
        """
        for dtype in (torch.float16, torch.float64, torch.complex128):
            model = LearnedScale()
            model.weight = nn.Parameter(torch.ones((), dtype=dtype))
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                OperatorModule(model)

    def test_setup_rejects_unsupported_trainer_precision(self):
        """This test aims to verify that OperatorModule.setup requires Trainer precision 32-true.

        Test ID: TR01h
        Given: Trainer declarations for 16-mixed, bf16-mixed or 64-true.
        When: Call setup for fitting.
        Expect: ValueError before training proceeds.
        Why: Automatic precision changes can violate the operator's real and complex parameter contract.
        """
        module = OperatorModule(LearnedScale())
        for precision in ("16-mixed", "bf16-mixed", "64-true"):
            with self.subTest(precision=precision):
                module._trainer = SimpleNamespace(precision=precision)
                with self.assertRaises(ValueError):
                    module.setup("fit")


class TrainingOwnershipAndLossTests(TrainingTestCase):
    def test_adapter_keeps_the_supplied_model_and_parameters(self):
        """This test aims to verify that OperatorModule owns the supplied model object without copying or casting it.

        Test ID: TR02a
        Given: An evaluation-mode FNO containing real and native complex parameters.
        When: Wrap it in OperatorModule.
        Expect: The model, parameter identities, parameter values, dtypes and evaluation mode are unchanged.
        Why: Training must update the user's existing operator and preserve its Fourier representation.
        """
        model = small_operator("fno").eval()
        parameters = tuple(model.parameters())
        before = [parameter.detach().clone() for parameter in parameters]
        self.assertTrue(
            any(parameter.dtype == torch.complex64 for parameter in parameters)
        )
        module = OperatorModule(model)
        self.assertIs(module.model, model)
        self.assertFalse(module.model.training)
        self.assertEqual(
            [id(value) for value in module.parameters()],
            [id(value) for value in parameters],
        )
        for value, original in zip(module.parameters(), before):
            self.assertEqual(value.dtype, original.dtype)
            torch.testing.assert_close(value, original, rtol=0, atol=0)

    def test_forward_delegates_without_preprocessing(self):
        """This test aims to verify that OperatorModule.forward passes the original tensor directly to the model.

        Test ID: TR02b
        Given: A model returning three times its input and an input tensor containing negative and positive values.
        When: Call the adapter's forward while observing the model input.
        Expect: The model receives the same tensor object and the result equals exactly three times that tensor.
        Why: Wrapping a model must not introduce normalization, reshaping or copying during inference.
        """
        model = LearnedScale(3)
        module = OperatorModule(model)
        inputs = torch.tensor([-2.0, 1.0, 4.0])
        seen = []
        handle = model.register_forward_pre_hook(
            lambda model, args: seen.append(args[0])
        )
        try:
            output = module(inputs)
        finally:
            handle.remove()
        self.assertIs(seen[0], inputs)
        torch.testing.assert_close(output, 3 * inputs, rtol=0, atol=0)

    def test_construction_does_not_change_torch_rng_state(self):
        """This test aims to verify that OperatorModule construction neither reseeds nor consumes the PyTorch RNG.

        Test ID: TR02c
        Given: A previously constructed operator and a saved RNG state.
        When: Wrap the operator.
        Expect: The RNG state remains exactly equal to the saved state.
        Why: Adding a training adapter must not change later stochastic initialization or sampling.
        """
        model = small_operator("fno")
        before = torch.get_rng_state()
        OperatorModule(model)
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)

    def test_training_step_does_not_modify_batch_tensors(self):
        """This test aims to verify that OperatorModule.training_step leaves inputs and targets unchanged.

        Test ID: TR02d
        Given: Distinct input and target tensors and copies of their original values.
        When: Calculate and backpropagate a training loss.
        Expect: Both original batch tensors retain their values exactly.
        Why: Reusing examples across batches or evaluations must not expose hidden preprocessing mutation.
        """
        inputs, targets = self.inputs.clone(), (self.inputs + 2).clone()
        before = inputs.clone(), targets.clone()
        module = OperatorModule(LearnedScale(2))
        with patch.object(module, "log"):
            module.training_step((inputs, targets), 0).backward()
        torch.testing.assert_close(inputs, before[0], rtol=0, atol=0)
        torch.testing.assert_close(targets, before[1], rtol=0, atol=0)

    def test_mse_loss_and_parameter_gradient_match_manual_answer(self):
        """This test aims to verify that OperatorModule computes the mean squared error and its correct gradient.

        Test ID: TR02e
        Given: Inputs [1, 2, 3, 4], zero targets and a learned multiplier w=2.
        When: Calculate MSE and backpropagate to w.
        Expect: Loss equals (4+16+36+64)/4=30 and dL/dw=2*w*(1+4+9+16)/4=30 exactly.
        Why: A correct training objective must average all elements and preserve its analytical derivative.
        """
        model = LearnedScale(2)
        module = OperatorModule(model, loss="mse")
        with patch.object(module, "log"):
            loss = module.training_step((self.inputs, self.targets), 0)
        loss.backward()
        self.assertEqual(loss.item(), 30)
        self.assertEqual(model.weight.grad.item(), 30)

    def test_mae_loss_and_parameter_gradient_match_manual_answer(self):
        """This test aims to verify that OperatorModule computes mean absolute error and its correct gradient.

        Test ID: TR02f
        Given: Inputs [1, 2, 3, 4], zero targets and a positive learned multiplier w=2.
        When: Calculate MAE and backpropagate to w.
        Expect: Loss equals (2+4+6+8)/4=5 and dL/dw=(1+2+3+4)/4=2.5 exactly.
        Why: Configurable loss selection must change both the objective and its derivative as declared.
        """
        model = LearnedScale(2)
        module = OperatorModule(model, loss="mae")
        with patch.object(module, "log"):
            loss = module.training_step((self.inputs, self.targets), 0)
        loss.backward()
        self.assertEqual(loss.item(), 5)
        self.assertEqual(model.weight.grad.item(), 2.5)

    def test_relative_l2_is_used_by_the_training_step(self):
        """This test aims to verify that OperatorModule delegates training to the selected relative-L2 objective.

        Test ID: TR02i
        Given: Inputs [1,2,3,4], identical targets and a learned multiplier of two.
        When: Call training_step with loss='relative_l2'.
        Expect: Exactly 1, the norm of the error divided by the target norm.
        Why: Exposing a standalone loss is insufficient if the training adapter uses a different objective.
        """
        module = OperatorModule(LearnedScale(2), loss="relative_l2")
        with patch.object(module, "log"):
            loss = module.training_step((self.inputs, self.inputs.clone()), 0)
        self.assertEqual(loss.item(), 1)

    def test_train_and_validation_logs_request_sample_weighted_distributed_epoch_means(
        self,
    ):
        """This test aims to verify that OperatorModule logs each stage with explicit epoch aggregation settings.

        Test ID: TR02g
        Given: A batch containing two examples.
        When: Run a training step and a validation step while capturing log calls.
        Expect: Each stage logs total, task, alignment and velocity with on_step=False,
        on_epoch=True, sync_dist=True and batch_size=2.
        Why: Correct distributed and final-short-batch aggregation requires an explicit example count.
        """
        module = OperatorModule(LearnedScale())
        batch = (self.inputs.repeat(2, 1, 1, 1), self.targets.repeat(2, 1, 1, 1))
        for stage, step in (
            ("train", module.training_step),
            ("val", module.validation_step),
        ):
            with self.subTest(stage=stage), patch.object(module, "log") as log:
                step(batch, 0)
                self.assertEqual(log.call_count, 4)
                self.assertEqual(
                    {call.args[0] for call in log.call_args_list},
                    {f"{stage}_{name}" for name in (
                        "loss", "task_loss", "alignment_loss", "velocity_penalty",
                    )},
                )
                for call in log.call_args_list:
                    self.assertEqual(call.kwargs, {
                        "on_step": False, "on_epoch": True,
                        "sync_dist": True, "batch_size": 2,
                    })

    def test_saved_hyperparameters_exclude_model_objects(self):
        """This test aims to verify that OperatorModule saves explicit training settings without model objects.

        Test ID: TR02h
        Given: An operator with loss="mae" and AdamW options lr=0.03 and weight_decay=0.2.
        When: Inspect the adapter's saved hyperparameters.
        Expect: Loss, resolved optimizer settings, zero transport coefficients and one-step
        training settings are present, with no model or architecture factory.
        Why: Checkpoints should restore into an explicitly rebuilt model rather than pickle an architecture object.
        """
        module = OperatorModule(
            LearnedScale(), loss="mae", optimizer={"lr": 0.03, "weight_decay": 0.2}
        )
        self.assertEqual(
            dict(module.hparams),
            {
                "loss": "mae",
                "optimizer": {
                    "name": "adamw", "lr": 0.03, "weight_decay": 0.2,
                    "decay_policy": "selective",
                },
                "alignment_weight": 0.0,
                "velocity_weight": 0.0,
                "mode": "one_step",
                "horizon": None,
                "checkpoint_steps": True,
                "validation_mode": "one_step",
                "validation_horizon": None,
            },
        )


class TrainingBatchValidationTests(TrainingTestCase):
    def test_batch_requires_exactly_two_ordered_entries(self):
        """This test aims to verify that OperatorModule requires a two-item tuple or list batch.

        Test ID: TR03a
        Given: A dictionary, a bare tensor, a one-item tuple or a three-item tuple.
        When: Run a training step.
        Expect: ValueError for each batch.
        Why: Inputs and targets must be explicit rather than inferred from arbitrary loader output.
        """
        module = OperatorModule(LearnedScale())
        batches = (
            {"x": self.inputs, "y": self.targets},
            self.inputs,
            (self.inputs,),
            (self.inputs, self.targets, self.targets),
        )
        for batch in batches:
            with self.subTest(kind=type(batch).__name__), self.assertRaises(ValueError):
                module.training_step(batch, 0)

    def test_batch_fields_must_be_tensors(self):
        """This test aims to verify that OperatorModule rejects non-tensor inputs or targets.

        Test ID: TR03b
        Given: Either batch entry is a Python list rather than a tensor.
        When: Run a training step.
        Expect: TypeError.
        Why: Implicit array construction could change dtype, device or shape.
        """
        module = OperatorModule(LearnedScale())
        for batch in (([], self.targets), (self.inputs, [])):
            with self.subTest(batch=batch), self.assertRaises(TypeError):
                module.training_step(batch, 0)

    def test_batch_fields_require_bchw_rank(self):
        """This test aims to verify that OperatorModule rejects batch fields that do not have four axes.

        Test ID: TR03c
        Given: Either inputs or targets has shape (1, 2, 2), omitting its channel axis.
        When: Run a training step.
        Expect: ValueError.
        Why: Channel insertion and model-specific shape packing must happen explicitly before training.
        """
        module = OperatorModule(LearnedScale())
        for batch in (
            (self.inputs[:, 0], self.targets),
            (self.inputs, self.targets[:, 0]),
        ):
            with self.subTest(
                shapes=[value.shape for value in batch]
            ), self.assertRaises(ValueError):
                module.training_step(batch, 0)

    def test_batch_fields_must_have_nonempty_dimensions(self):
        """This test aims to verify that OperatorModule rejects tensors with empty BCHW dimensions.

        Test ID: TR03d
        Given: Shapes with zero examples, zero channels, zero height or zero width.
        When: Run training with each empty input and target pair.
        Expect: ValueError rather than a NaN reduction or empty optimizer update.
        Why: A training batch must contain actual numerical observations.
        """
        module = OperatorModule(LearnedScale())
        for shape in ((0, 1, 2, 2), (1, 0, 2, 2), (1, 1, 0, 2), (1, 1, 2, 0)):
            values = torch.empty(shape)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                module.training_step((values, values), 0)

    def test_batch_fields_require_float32_without_casting(self):
        """This test aims to verify that OperatorModule rejects non-float32 batch fields.

        Test ID: TR03e
        Given: Either inputs or targets uses float64, float16 or integer values.
        When: Run a training step.
        Expect: TypeError.
        Why: The adapter must not silently cast scientific values into its supported precision.
        """
        module = OperatorModule(LearnedScale())
        for dtype in (torch.float64, torch.float16, torch.int64):
            for batch in (
                (self.inputs.to(dtype), self.targets),
                (self.inputs, self.targets.to(dtype)),
            ):
                with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                    module.training_step(batch, 0)

    def test_batch_fields_must_contain_finite_values(self):
        """This test aims to verify that OperatorModule rejects nonfinite inputs and targets.

        Test ID: TR03f
        Given: Either batch field contains NaN, positive infinity or negative infinity.
        When: Run a training step.
        Expect: ValueError before a loss can be logged or optimized.
        Why: Invalid observations must not silently contaminate parameters or reported metrics.
        """
        module = OperatorModule(LearnedScale())
        for value in (float("nan"), float("inf"), -float("inf")):
            invalid = torch.full_like(self.inputs, value)
            for batch in ((invalid, self.targets), (self.inputs, invalid)):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    module.training_step(batch, 0)

    def test_input_and_target_batch_counts_must_match(self):
        """This test aims to verify that OperatorModule rejects different input and target example counts.

        Test ID: TR03g
        Given: Two input examples and one target example.
        When: Run a training step.
        Expect: ValueError rather than broadcasting the single target over the batch.
        Why: Every input example needs its own explicitly paired target.
        """
        module = OperatorModule(LearnedScale())
        with self.assertRaises(ValueError):
            module.training_step((self.inputs.repeat(2, 1, 1, 1), self.targets), 0)

    def test_input_and_target_devices_must_match(self):
        """This test aims to verify that OperatorModule rejects mismatched batch devices before reading tensor values.

        Test ID: TR03h
        Given: CPU inputs and a same-shaped target tensor on the metadata-only meta device.
        When: Run a training step.
        Expect: ValueError identifying the same-device requirement.
        Why: Device validation should precede numerical reduction and must not silently transfer targets.
        """
        module = OperatorModule(LearnedScale())
        with self.assertRaisesRegex(ValueError, "same device"):
            module.training_step(
                (self.inputs, torch.empty_like(self.targets, device="meta")), 0
            )

    def test_prediction_shape_must_match_targets_without_broadcasting(self):
        """This test aims to verify that OperatorModule rejects a broadcastable prediction-target shape mismatch.

        Test ID: TR03i
        Given: A (1,1,2,2) prediction and a target of shape (1,1,1,1).
        When: Run a training step.
        Expect: ValueError requiring an exact shape match.
        Why: Broadcasting a scalar spatial target would silently change the supervised task.
        """
        module = OperatorModule(LearnedScale())
        with self.assertRaisesRegex(ValueError, "exactly match"):
            module.training_step((self.inputs, torch.zeros(1, 1, 1, 1)), 0)

    def test_prediction_requires_float32_tensor(self):
        """This test aims to verify that OperatorModule rejects predictions outside the float32 tensor contract.

        Test ID: TR03j
        Given: A model deliberately returning a dictionary or a float64 tensor.
        When: Run a training step with otherwise valid inputs and targets.
        Expect: TypeError.
        Why: Auxiliary objects and unsupported precision must not be implicitly converted into predictions.
        """
        for output in ({"prediction": self.inputs}, self.inputs.double()):
            module = OperatorModule(PrescribedOutput(output))
            with self.subTest(output=type(output).__name__), self.assertRaises(
                TypeError
            ):
                module.training_step((self.inputs, self.targets), 0)

    def test_prediction_must_be_finite(self):
        """This test aims to verify that OperatorModule rejects nonfinite model predictions.

        Test ID: TR03k
        Given: A model deliberately returning same-shaped float32 NaN predictions.
        When: Run a training step on finite data.
        Expect: ValueError identifying prediction values.
        Why: Finite inputs do not guarantee a numerically valid model output.
        """
        module = OperatorModule(
            PrescribedOutput(torch.full_like(self.inputs, float("nan")))
        )
        with self.assertRaisesRegex(ValueError, "prediction"):
            module.training_step((self.inputs, self.targets), 0)

    def test_loss_overflow_is_rejected_even_with_finite_predictions(self):
        """This test aims to verify that OperatorModule rejects a reduced loss that overflows float32.

        Test ID: TR03l
        Given: Finite predictions of 1e20 and zero targets under MSE.
        When: Square and reduce the prediction errors during training.
        Expect: ValueError identifying the nonfinite loss.
        Why: Squaring a finite error can overflow before any optimizer step occurs.
        """
        module = OperatorModule(LearnedScale())
        with self.assertRaisesRegex(ValueError, "loss"):
            module.training_step((torch.full_like(self.inputs, 1e20), self.targets), 0)


class TrainingIntegrationTests(TrainingTestCase):
    def test_adamw_uses_requested_settings_and_only_trainable_parameters(self):
        """This test aims to verify that configure_optimizers builds AdamW over exactly the trainable model parameters.

        Test ID: TR04a
        Given: One trainable scalar, one frozen scalar and AdamW settings lr=0.03 and weight_decay=0.2.
        When: Configure the optimizer.
        Expect: AdamW contains only the trainable scalar at lr=0.03 and exempts it from weight decay.
        Why: Frozen parameters must not be optimized, and scalar gates must follow the declared decay exclusion.
        """
        model = LearnedScale()
        model.register_parameter(
            "frozen", nn.Parameter(torch.tensor(4.0), requires_grad=False)
        )
        module = OperatorModule(model, optimizer={"lr": 0.03, "weight_decay": 0.2})
        optimizer = module.configure_optimizers()
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(len(optimizer.param_groups), 1)
        group = optimizer.param_groups[0]
        self.assertEqual([id(value) for value in group["params"]], [id(model.weight)])
        self.assertEqual(group["lr"], 0.03)
        self.assertEqual(group["weight_decay"], 0.0)

    def test_unet_variants_register_each_trainable_parameter_once(self):
        """This test aims to verify that configure_optimizers includes each U/IU parameter exactly once.

        Test ID: TR04b
        Given: U and three-iteration IU enhancements for FNO, SNO, LSNO and LFNO.
        When: Wrap each model and inspect its AdamW parameter groups.
        Expect: Parameter identities have no duplicates and exactly equal the trainable model parameter set.
        Why: Recurrent IU sharing must not multiply optimizer updates to a shared weight.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    settings = dict(variant=variant, unet_channels=2, unet_levels=1)
                    if variant == "iu":
                        settings["iterations"] = 3
                    model = with_unet(small_operator(kind), **settings)
                    optimizer = OperatorModule(model).configure_optimizers()
                    actual = [
                        id(value)
                        for group in optimizer.param_groups
                        for value in group["params"]
                    ]
                    expected = {
                        id(value) for value in model.parameters() if value.requires_grad
                    }
                    self.assertEqual(len(actual), len(set(actual)))
                    self.assertEqual(set(actual), expected)

    def test_real_trainer_reduces_loss_on_tiny_deterministic_problem(self):
        """This test aims to verify that OperatorModule can learn a known mapping through a real Lightning Trainer.

        Test ID: TR04c
        Given: Four examples of the mapping y=2*x, a learned scalar initialized at zero and AdamW learning rate 0.1.
        When: Fit twenty deterministic full-batch epochs on CPU.
        Expect: Final MSE is less than one tenth of its initial value and the parameter remains finite.
        Why: Correct loss tensors alone do not prove that automatic backward and optimizer stepping are connected.
        """
        inputs = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1, 1)
        targets = 2 * inputs
        module = OperatorModule(LearnedScale(0), optimizer={"lr": 0.1})
        before = (module(inputs) - targets).square().mean().item()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)
        self.trainer(epochs=20).fit(module, train_dataloaders=loader)
        after = (module(inputs) - targets).square().mean().item()
        self.assertLess(after, before / 10)
        self.assertTrue(torch.isfinite(module.model.weight))

    def test_real_trainer_reduces_relative_l2(self):
        """This test aims to verify that relative-L2 gradients drive learning through a real Lightning fit.

        Test ID: TR04m
        Given: Four nonzero examples of y=2*x and a learned scalar initialized at zero with learning rate 0.1.
        When: Fit twenty full-batch CPU epochs using relative_l2.
        Expect: The independently calculated error abs(weight/2 - 1) falls below 0.1 from its initial value 1.
        Why: The norm and precision conversions must remain connected to automatic backward and optimizer updates.
        """
        inputs = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1, 1)
        loader = DataLoader(TensorDataset(inputs, 2 * inputs), batch_size=4, shuffle=False)
        module = OperatorModule(LearnedScale(0), loss="relative_l2", optimizer={"lr": 0.1})
        self.trainer(epochs=20).fit(module, train_dataloaders=loader)
        self.assertLess(abs(module.model.weight.item() / 2 - 1), 0.1)

    def test_checkpoint_restores_relative_l2_selection(self):
        """This test aims to verify that loading a Lightning checkpoint retains relative-L2 loss selection.

        Test ID: TR04n
        Given: A one-epoch relative_l2 fit of a scalar on nonzero targets, saved to a checkpoint.
        When: Load that checkpoint with a fresh scalar model and evaluate its objective.
        Expect: The restored loss name is relative_l2 and predictions twice their targets give loss 1.
        Why: Evaluation or continued training must not silently revert the saved objective to default MSE.
        """
        loader = DataLoader(TensorDataset(self.inputs, self.inputs), batch_size=1)
        module = OperatorModule(LearnedScale(2), loss="relative_l2")
        trainer = self.trainer()
        trainer.fit(module, train_dataloaders=loader)
        checkpoint = self.directory / "relative.ckpt"
        trainer.save_checkpoint(checkpoint)
        restored = OperatorModule.load_from_checkpoint(checkpoint, model=LearnedScale())
        self.assertEqual(restored.hparams.loss, "relative_l2")
        self.assertEqual(restored.objective(2 * self.inputs, self.inputs).item(), 1)

    def test_all_operator_families_learn_during_short_cpu_fits(self):
        """This test aims to verify that the same OperatorModule trains each supported operator family.

        Test ID: TR04d
        Given: Small FNO, SNO, LSNO and LFNO models and two fixed 8-by-8 examples with shifted targets.
        When: Fit each model for eight full-batch AdamW updates on CPU.
        Expect: Each model reduces its MSE and retains finite parameters and connected finite gradients.
        Why: Native complex Fourier weights and zero-initialized Lagrangian projections need actual optimization coverage.
        """
        inputs = torch.sin(torch.arange(128, dtype=torch.float32) / 7).reshape(
            2, 1, 8, 8
        )
        targets = 0.7 * torch.roll(inputs, 1, dims=-1) + 0.1
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)
        for kind in ("fno", "sno", "lsno", "lfno"):
            with self.subTest(kind=kind):
                torch.manual_seed(17)
                module = OperatorModule(small_operator(kind), optimizer={"lr": 0.01})
                before = (module(inputs) - targets).square().mean().item()
                self.trainer(epochs=8).fit(module, train_dataloaders=loader)
                after = (module(inputs) - targets).square().mean().item()
                self.assertLess(after, before)
                for parameter in module.parameters():
                    self.assertTrue(torch.isfinite(parameter).all())
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_validation_epoch_loss_weights_unequal_batches_by_sample_count(self):
        """This test aims to verify that Lightning reports the sample-weighted validation loss across unequal batches.

        Test ID: TR04e
        Given: Three examples with individual MSE values 1, 1 and 9, loaded in batches of two and one.
        When: Validate with a real single-device Trainer.
        Expect: val_loss equals 11/3 within float32 rounding, rather than the unweighted batch mean of 5.
        Why: A smaller final batch must not receive the same total weight as a larger batch.
        """
        inputs = torch.ones(3, 1, 2, 2)
        targets = torch.zeros_like(inputs)
        targets[2] = -2
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)
        result = self.trainer().validate(
            OperatorModule(LearnedScale()), dataloaders=loader, verbose=False
        )
        self.assertAlmostEqual(result[0]["val_loss"], 11 / 3, places=6)

    def test_lightning_checkpoint_restores_predictions_into_explicit_model(self):
        """This test aims to verify that OperatorModule checkpoints restore trained predictions into a rebuilt architecture.

        Test ID: TR04f
        Given: An FNO trained for two updates and saved through Lightning.
        When: Load its checkpoint while explicitly supplying a newly constructed matching FNO.
        Expect: Restored predictions exactly equal the trained model's predictions on CPU.
        Why: Checkpoint reuse must preserve learned real and complex weights without relying on a pickled model object.
        """
        inputs = torch.sin(torch.arange(128, dtype=torch.float32) / 11).reshape(
            2, 1, 8, 8
        )
        loader = DataLoader(
            TensorDataset(inputs, 0.5 * inputs), batch_size=2, shuffle=False
        )
        module = OperatorModule(small_operator("fno"), optimizer={"lr": 0.01})
        trainer = self.trainer(epochs=2)
        trainer.fit(module, train_dataloaders=loader)
        path = self.directory / "model.ckpt"
        trainer.save_checkpoint(path)
        restored = OperatorModule.load_from_checkpoint(
            path, model=small_operator("fno")
        )
        torch.testing.assert_close(restored(inputs), module(inputs), rtol=0, atol=0)

    def test_full_resume_restores_optimizer_state_and_matches_uninterrupted_fit(self):
        """This test aims to verify that resuming OperatorModule restores AdamW state and training progress exactly.

        Test ID: TR04g
        Given: Deterministic two-batch epochs for a learned scalar and identical optimizer settings.
        When: Compare four uninterrupted epochs with two epochs, a checkpoint, and two resumed epochs.
        Expect: Final weights, optimizer moments, optimizer step counts and Trainer global_step match exactly.
        Why: Restoring weights alone changes AdamW's next updates and does not resume the same optimization run.
        """
        inputs = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1, 1)
        loader = DataLoader(
            TensorDataset(inputs, 2 * inputs), batch_size=2, shuffle=False
        )
        settings = {"optimizer": {"lr": 0.03, "weight_decay": 0.1}}
        uninterrupted = OperatorModule(LearnedScale(0.25), **settings)
        complete = self.trainer(epochs=4)
        complete.fit(uninterrupted, train_dataloaders=loader)
        partial = OperatorModule(LearnedScale(0.25), **settings)
        first = self.trainer(epochs=2)
        first.fit(partial, train_dataloaders=loader)
        path = self.directory / "resume.ckpt"
        first.save_checkpoint(path)
        resumed = OperatorModule(LearnedScale(-3), **settings)
        final = self.trainer(epochs=4)
        final.fit(resumed, train_dataloaders=loader, ckpt_path=path)
        torch.testing.assert_close(
            resumed.model.weight, uninterrupted.model.weight, rtol=0, atol=0
        )
        self.assertEqual(final.global_step, complete.global_step)
        self.assertEqual(final.global_step, 8)
        self.assert_optimizer_states_equal(
            final.optimizers[0].state_dict(), complete.optimizers[0].state_dict()
        )

    def test_checkpoint_training_configuration_cannot_silently_change(self):
        """This test aims to verify that OperatorModule rejects checkpoint training settings that disagree with its configuration.

        Test ID: TR04h
        Given: A version-one checkpoint with a changed loss, optimizer setting or transport coefficient, or missing loss/optimizer settings.
        When: Invoke the checkpoint-load hook on the requested adapter.
        Expect: ValueError for every inconsistent declaration.
        Why: Resuming under a different objective or optimizer configuration must not happen silently.
        """
        module = OperatorModule(
            LearnedScale(), optimizer={"lr": 0.03, "weight_decay": 0.1}
        )
        original = copy.deepcopy(dict(version=1, **module.hparams))
        checkpoints = [dict(original, loss="mae")]
        for name, value in (("name", "adam"), ("lr", 0.04), ("weight_decay", 0.2)):
            changed = copy.deepcopy(original)
            changed["optimizer"][name] = value
            checkpoints.append(changed)
        for name in ("alignment_weight", "velocity_weight"):
            checkpoints.append(dict(original, **{name: 0.2}))
        for name in ("loss", "optimizer"):
            missing = copy.deepcopy(original)
            del missing[name]
            checkpoints.append(missing)
        for saved in checkpoints:
            with self.subTest(saved=saved), self.assertRaises(ValueError):
                module.on_load_checkpoint({"training_configuration": saved})

    def test_saved_checkpoint_training_configuration_is_an_independent_snapshot(self):
        """This test aims to verify that on_save_checkpoint preserves an independent training configuration.

        Test ID: TR04i
        Given: An adapter using MAE, learning rate 0.03 and weight decay 0.2.
        When: Save checkpoint metadata, then change the live loss and Lightning's hyperparameter dictionary.
        Expect: The saved version-one configuration retains the original loss, optimizer,
        zero transport coefficients and default one-step training settings.
        Why: Lightning merges load-time overrides into hyper_parameters before the checkpoint-load hook runs.
        """
        module = OperatorModule(
            LearnedScale(), loss="mae", optimizer={"lr": 0.03, "weight_decay": 0.2}
        )
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        module.hparams.loss = "mse"
        checkpoint["hyper_parameters"]["optimizer"]["lr"] = 0.7
        self.assertEqual(
            checkpoint["training_configuration"],
            {
                "version": 1,
                "loss": "mae",
                "optimizer": {
                    "name": "adamw", "lr": 0.03, "weight_decay": 0.2,
                    "decay_policy": "selective",
                },
                "alignment_weight": 0.0,
                "velocity_weight": 0.0,
                "mode": "one_step",
                "horizon": None,
                "checkpoint_steps": True,
                "validation_mode": "one_step",
                "validation_horizon": None,
            },
        )

    def test_load_from_checkpoint_rejects_training_configuration_overrides(self):
        """This test aims to verify that load_from_checkpoint rejects changes to saved training settings.

        Test ID: TR04j
        Given: A trained scalar checkpoint using MSE, learning rate 0.03 and weight decay 0.1.
        When: Load that checkpoint with a changed loss, learning rate or weight decay keyword argument.
        Expect: ValueError naming the changed setting for every override.
        Why: Lightning's hyperparameter merge must not bypass the original saved-configuration check.
        """
        module = OperatorModule(
            LearnedScale(), optimizer={"lr": 0.03, "weight_decay": 0.1}
        )
        loader = DataLoader(TensorDataset(self.inputs, self.targets), batch_size=1)
        trainer = self.trainer()
        trainer.fit(module, train_dataloaders=loader)
        path = self.directory / "configuration.ckpt"
        trainer.save_checkpoint(path)
        for name, value in (
            ("loss", "mae"),
            ("optimizer", {"lr": 0.04, "weight_decay": 0.1}),
            ("optimizer", {"lr": 0.03, "weight_decay": 0.2}),
        ):
            with self.subTest(setting=name), self.assertRaisesRegex(ValueError, name):
                OperatorModule.load_from_checkpoint(
                    path, model=LearnedScale(), **{name: value}
                )

    def test_checkpoint_requires_saved_training_configuration(self):
        """This test aims to verify that on_load_checkpoint requires the independent configuration dictionary.

        Test ID: TR04k
        Given: A checkpoint with matching Lightning hyperparameters but no training_configuration dictionary.
        When: Invoke the checkpoint-load hook with the field absent, None, a list or a string.
        Expect: ValueError identifying training_configuration for every malformed checkpoint.
        Why: Falling back to Lightning's mutable hyperparameters would reintroduce the override bypass.
        """
        module = OperatorModule(LearnedScale())
        checkpoints = [{"hyper_parameters": dict(module.hparams)}]
        for value in (None, [], "version 1"):
            checkpoints.append(
                {
                    "hyper_parameters": dict(module.hparams),
                    "training_configuration": value,
                }
            )
        for checkpoint in checkpoints:
            with self.subTest(checkpoint=checkpoint), self.assertRaisesRegex(
                ValueError, "training_configuration"
            ):
                module.on_load_checkpoint(checkpoint)

    def test_checkpoint_requires_supported_training_configuration_version(self):
        """This test aims to verify that on_load_checkpoint requires training configuration schema version one.

        Test ID: TR04l
        Given: Matching training settings with an absent, zero, two, boolean or string version declaration.
        When: Invoke the checkpoint-load hook for each declaration.
        Expect: ValueError identifying the unsupported version.
        Why: Unknown schemas must not be interpreted as the currently supported saved-configuration contract.
        """
        module = OperatorModule(LearnedScale())
        configurations = [dict(module.hparams)]
        for version in (0, 2, True, "1"):
            configurations.append(dict(version=version, **module.hparams))
        for saved in configurations:
            with self.subTest(saved=saved), self.assertRaisesRegex(
                ValueError, "version"
            ):
                module.on_load_checkpoint({"training_configuration": saved})


class TrainingSchedulerTests(TrainingTestCase):
    def plateau_module(self):
        return OperatorModule(
            LearnedScale(0.25),
            optimizer={
                "lr": 0.1,
                "scheduler": {
                    "name": "plateau",
                    "patience": 0,
                    "factor": 0.5,
                    "min_lr": 0.0,
                },
            },
        )

    def plateau_fit(
        self, module, *, epochs, root, save_on_train_epoch_end, ckpt_path=None
    ):
        checkpoint = ModelCheckpoint(
            dirpath=root,
            save_last=True,
            save_top_k=-1,
            save_on_train_epoch_end=save_on_train_epoch_end,
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            precision="32-true",
            max_epochs=epochs,
            logger=False,
            callbacks=[checkpoint],
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            default_root_dir=root,
        )
        inputs = torch.ones(2, 1, 1, 1)
        training = DataLoader(
            TensorDataset(inputs, torch.zeros_like(inputs)), batch_size=1
        )
        validation = DataLoader(
            TensorDataset(torch.zeros_like(inputs), inputs), batch_size=2
        )
        trainer.fit(module, training, validation, ckpt_path=ckpt_path)
        return trainer, checkpoint

    def check_plateau_resume(self, save_on_train_epoch_end):
        complete = self.plateau_module()
        complete_trainer, _ = self.plateau_fit(
            complete,
            epochs=4,
            root=self.directory / "complete",
            save_on_train_epoch_end=save_on_train_epoch_end,
        )
        partial = self.plateau_module()
        _, checkpoint = self.plateau_fit(
            partial,
            epochs=2,
            root=self.directory / "partial",
            save_on_train_epoch_end=save_on_train_epoch_end,
        )
        resumed = self.plateau_module()
        resumed_trainer, _ = self.plateau_fit(
            resumed,
            epochs=4,
            root=self.directory / "resumed",
            save_on_train_epoch_end=save_on_train_epoch_end,
            ckpt_path=checkpoint.last_model_path,
        )
        torch.testing.assert_close(
            resumed.model.weight, complete.model.weight, rtol=0, atol=0
        )
        self.assertEqual(resumed_trainer.global_step, complete_trainer.global_step)
        self.assert_optimizer_states_equal(
            resumed_trainer.optimizers[0].state_dict(),
            complete_trainer.optimizers[0].state_dict(),
        )
        actual = resumed_trainer.lr_scheduler_configs[0].scheduler.state_dict()
        expected = complete_trainer.lr_scheduler_configs[0].scheduler.state_dict()
        self.assertEqual(actual, expected)

    def test_plateau_resume_from_train_epoch_checkpoint_matches_uninterrupted_fit(self):
        """This test aims to verify that OperatorModule resumes plateau scheduling from a train-epoch-end checkpoint exactly.

        Test ID: TR05a
        Given: A learned scalar, lr=0.1, factor=0.5, patience=0 and validation loss fixed at one.
        When: Compare four uninterrupted epochs with two epochs and two resumed from the automatic epoch-end checkpoint.
        Expect: Final weights, AdamW state, scheduler state and global step match exactly on CPU.
        Why: Epoch-end checkpointing precedes scheduler updates, so one pending validation observation must be replayed.
        """
        self.check_plateau_resume(save_on_train_epoch_end=True)

    def test_plateau_resume_from_validation_checkpoint_matches_uninterrupted_fit(self):
        """This test aims to verify that OperatorModule resumes plateau scheduling from a validation-end checkpoint exactly.

        Test ID: TR05b
        Given: A learned scalar, a constant validation loss and ModelCheckpoint(save_on_train_epoch_end=False).
        When: Compare four uninterrupted epochs with two epochs and two resumed from its automatic validation-end checkpoint.
        Expect: Final weights, AdamW state, scheduler state and global step match exactly on CPU.
        Why: Validation-end saving happens before the train-epoch-end hook and must still preserve the pending scheduler observation.
        """
        self.check_plateau_resume(save_on_train_epoch_end=False)

    def test_module_owns_nested_optimizer_settings(self):
        """This test aims to verify that OperatorModule copies the caller's nested optimizer settings.

        Test ID: TR05c
        Given: A caller dictionary declaring plateau patience=2.
        When: Construct the module, then change the caller's nested patience to 9.
        Expect: The module's saved optimizer retains patience=2.
        Why: Reusing a settings dictionary for another run must not change this module's checkpoint configuration.
        """
        requested = {"scheduler": {"name": "plateau", "patience": 2}}
        module = OperatorModule(LearnedScale(), optimizer=requested)
        requested["scheduler"]["patience"] = 9
        self.assertEqual(module.hparams.optimizer["scheduler"]["patience"], 2)

    def test_checkpoint_rejects_changed_scheduler_settings(self):
        """This test aims to verify that OperatorModule rejects a changed nested scheduler configuration when loading a checkpoint.

        Test ID: TR05d
        Given: Matching loss and optimizer values except a saved plateau patience changed from zero to three.
        When: Load the checkpoint training configuration.
        Expect: ValueError identifying optimizer configuration.
        Why: Restoring weights under a different scheduler must not be mistaken for continuation of the same training run.
        """
        module = self.plateau_module()
        checkpoint = {}
        module.on_save_checkpoint(checkpoint)
        checkpoint["training_configuration"]["optimizer"]["scheduler"]["patience"] = 3
        with self.assertRaisesRegex(ValueError, "optimizer"):
            module.on_load_checkpoint(checkpoint)

    def test_epoch_learning_rate_log_uses_current_optimizer_value(self):
        """This test aims to verify that OperatorModule logs the current optimizer learning rate at the start of an epoch.

        Test ID: TR05e
        Given: A module configured at lr=0.1 whose live optimizer has already been reduced to 0.025.
        When: Call on_train_epoch_start while observing its log call.
        Expect: The logged lr is 0.025 with epoch-only distributed synchronization.
        Why: Reporting the initial configuration would conceal reductions made by the scheduler.
        """
        module = self.plateau_module()
        optimizer = module.configure_optimizers()["optimizer"]
        optimizer.param_groups[0]["lr"] = 0.025
        module._trainer = SimpleNamespace(optimizers=[optimizer])
        with patch.object(module, "log") as log:
            module.on_train_epoch_start()
        log.assert_called_once_with(
            "lr", 0.025, on_step=False, on_epoch=True, sync_dist=True
        )


if __name__ == "__main__":
    unittest.main()
