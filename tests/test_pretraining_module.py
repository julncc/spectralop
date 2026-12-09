"""Check the transport-only Lightning objective, optimizer and stage contract."""

from copy import deepcopy
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.fno import build_fno
from spectralop.models.lagrangian import build_lfno, build_lsno
from spectralop.training.pretraining import TransportPretrainingModule


def build(kind="lsno", **changes):
    """Build a genuine ten-frame scalar model with a small correction core."""
    settings = dict(
        in_channels=10, out_channels=1, hidden_channels=4, size=(8, 8),
        residual_channels=(9,), n_layers=1, predictor_hidden_channels=4,
        predictor_n_modes=(4, 4), predictor_n_layers=1, n_streams=2,
        sigma=0.3, scale=0.2, steps=2,
    )
    settings.update(changes)
    if kind == "lsno":
        return build_lsno(**settings, shears=(1,))
    return build_lfno(**settings, n_modes=(4, 4))


def fields():
    """Return deterministic packed histories and nonzero next-frame targets."""
    inputs = torch.sin(torch.arange(2 * 10 * 8 * 8) / 11).reshape(2, 10, 8, 8)
    return inputs, inputs[:, (9,)] + 0.2


class PretrainingModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)

    def fixture(self, **settings):
        """Return controlled predictions whose MSE is four and velocity term 51."""
        module = TransportPretrainingModule(build(), **settings)
        inputs = torch.zeros(2, 10, 1, 1)
        targets = torch.ones(2, 1, 1, 1)
        prediction = torch.full_like(targets, 3, requires_grad=True)
        velocity = torch.arange(1, 9, dtype=torch.float32).reshape(2, 2, 2, 1, 1)
        return module, inputs, targets, prediction, velocity.requires_grad_()

    def test_defaults_save_the_explicit_pretraining_recipe(self):
        """This test aims to verify that TransportPretrainingModule records its default recipe.

        Test ID: PTP01a
        Given: A valid LSNO without optional adapter arguments.
        When: Construct TransportPretrainingModule and inspect its saved hyperparameters.
        Expect: loss='mse', lr=0.001 and velocity_weight=0.001, without a joint alignment coefficient.
        Why: A recorded default must unambiguously describe the stage that produced the predictor.
        """
        module = TransportPretrainingModule(build())
        self.assertEqual(dict(module.hparams), {
            "loss": "mse", "lr": 0.001, "velocity_weight": 0.001,
        })

    def test_pretraining_rejects_a_model_without_transport(self):
        """This test aims to verify that transport pretraining requires a Lagrangian model.

        Test ID: PTP01b
        Given: A plain FNO with trainable float32 parameters.
        When: Construct TransportPretrainingModule.
        Expect: ValueError requires LSNO or LFNO.
        Why: A correction-only model has no transport predictor to pretrain.
        """
        model = build_fno(in_channels=10, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=1)
        with self.assertRaisesRegex(ValueError, "LSNO or LFNO"):
            TransportPretrainingModule(model)

    def test_pretraining_requires_explicit_selected_channels(self):
        """This test aims to verify that pretraining requires a declared supervised input frame.

        Test ID: PTP01c
        Given: LSNO or LFNO configured with residual_channels=None.
        When: Construct TransportPretrainingModule, even with zero velocity weight.
        Expect: ValueError identifies explicit residual_channels.
        Why: The stage must not guess which packed channels represent the latest field.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "explicit model.residual_channels"):
                    TransportPretrainingModule(build(kind, residual_channels=None), velocity_weight=0)

    def test_pretraining_requires_a_trainable_predictor(self):
        """This test aims to verify that pretraining rejects an entirely frozen predictor.

        Test ID: PTP01d
        Given: An LSNO whose predictor parameters are frozen while its core remains trainable.
        When: Construct TransportPretrainingModule.
        Expect: ValueError names the trainable predictor requirement.
        Why: Trainable correction parameters cannot supply a learning path for this stage.
        """
        model = build()
        model.predictor.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "predictor.*trainable"):
            TransportPretrainingModule(model)

    def test_construction_preserves_model_modes_and_gradient_flags(self):
        """This test aims to verify that constructing the adapter preserves model training state.

        Test ID: PTP01e
        Given: An evaluation-mode model with one predictor parameter and its entire core frozen.
        When: Retain that model in TransportPretrainingModule.
        Expect: The same object, each module mode and every parameter requires_grad flag are unchanged.
        Why: The orchestration layer owns temporary stage freezing and must be able to restore the caller's state.
        """
        model = build().eval()
        model.core.requires_grad_(False)
        next(model.predictor.parameters()).requires_grad_(False)
        modes = [part.training for part in model.modules()]
        flags = [parameter.requires_grad for parameter in model.parameters()]
        module = TransportPretrainingModule(model)
        self.assertIs(module.model, model)
        self.assertEqual([part.training for part in model.modules()], modes)
        self.assertEqual([parameter.requires_grad for parameter in model.parameters()], flags)

    def test_numeric_settings_reject_nonreal_values(self):
        """This test aims to verify that pretraining settings reject nonreal declarations.

        Test ID: PTP01f
        Given: Either lr or velocity_weight set to True, a string, None or a complex value.
        When: Construct the adapter.
        Expect: TypeError names the offending setting.
        Why: Numeric-looking values must not silently configure optimization through coercion.
        """
        model = build()
        for name in ("lr", "velocity_weight"):
            for value in (True, "0.001", None, 0.001 + 0j):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(TypeError, name):
                        TransportPretrainingModule(model, **{name: value})

    def test_numeric_settings_reject_nonfinite_values(self):
        """This test aims to verify that pretraining settings require finite numbers.

        Test ID: PTP01g
        Given: Either lr or velocity_weight set to NaN or either infinity.
        When: Construct the adapter.
        Expect: ValueError names the setting and its finite requirement.
        Why: A nonfinite recipe cannot produce a valid optimizer step or weighted objective.
        """
        model = build()
        for name in ("lr", "velocity_weight"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name + ".*finite"):
                        TransportPretrainingModule(model, **{name: value})

    def test_learning_rate_must_be_positive(self):
        """This test aims to verify that pretraining rejects nonpositive learning rates.

        Test ID: PTP01h
        Given: lr equal to zero or -0.001.
        When: Construct the adapter.
        Expect: ValueError requires positive lr.
        Why: A configured training stage must not silently perform no updates or reverse the optimizer direction.
        """
        model = build()
        for value in (0, -0.001):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "lr.*positive"):
                    TransportPretrainingModule(model, lr=value)

    def test_velocity_weight_cannot_be_negative(self):
        """This test aims to verify that pretraining rejects a negative velocity coefficient.

        Test ID: PTP01i
        Given: velocity_weight=-0.001.
        When: Construct the adapter.
        Expect: ValueError requires a nonnegative velocity_weight.
        Why: A negative value would reward larger transport velocities.
        """
        with self.assertRaisesRegex(ValueError, "velocity_weight.*nonnegative"):
            TransportPretrainingModule(build(), velocity_weight=-0.001)

    def test_field_coefficient_is_one_and_velocity_streams_are_summed(self):
        """This test aims to verify that pretraining uses its explicit weighted objective.

        Test ID: PTP02a
        Given: Two scalar predictions equal to three, unit targets and two velocity streams containing values one through eight.
        When: Compute losses with velocity_weight=0.001.
        Expect: Alignment loss four, raw velocity penalty 51 and total 4.051 within 1e-6 float32 rounding.
        Why: Pretraining uses a field coefficient of one, not joint training's 0.2, and sums rather than averages stream penalties.
        """
        module, inputs, targets, prediction, velocity = self.fixture()
        with patch.object(module.model, "transport", return_value=(prediction, {"velocities": velocity})):
            terms = module._loss_terms(inputs, targets)
        self.assertEqual(terms["alignment_loss"].item(), 4)
        self.assertEqual(terms["velocity_penalty"].item(), 51)
        self.assertAlmostEqual(terms["loss"].item(), 4.051, delta=1e-6)

    def test_pretraining_uses_the_selected_field_objective(self):
        """This test aims to verify that pretraining honors the selected field-loss reduction.

        Test ID: PTP02b
        Given: Predictions three and targets one with velocity regularization disabled.
        When: Select MSE, MAE or relative L2.
        Expect: Total losses four, two and two respectively.
        Why: Transport initialization must use the configured supervised objective instead of a hard-coded MSE.
        """
        for loss, expected in (("mse", 4), ("mae", 2), ("relative_l2", 2)):
            with self.subTest(loss=loss):
                module, inputs, targets, prediction, _ = self.fixture(loss=loss, velocity_weight=0)
                with patch.object(module.model, "transport", return_value=(prediction, {})):
                    self.assertEqual(module._loss_terms(inputs, targets)["loss"].item(), expected)

    def test_loss_gradients_include_both_enabled_terms(self):
        """This test aims to verify that both pretraining terms retain the declared gradients.

        Test ID: PTP02c
        Given: Leaf predictions three, unit targets and leaf velocities one through eight with coefficient 0.001.
        When: Backpropagate the total objective.
        Expect: Each prediction derivative is two; each velocity derivative equals 0.0005 times its value within float32 rounding.
        Why: Correct scalar logs alone would not reveal accidentally detached penalties or wrong stream normalization during learning.
        """
        module, inputs, targets, prediction, velocity = self.fixture()
        with patch.object(module.model, "transport", return_value=(prediction, {"velocities": velocity})):
            module._loss_terms(inputs, targets)["loss"].backward()
        torch.testing.assert_close(prediction.grad, torch.full_like(prediction, 2), rtol=0, atol=0)
        torch.testing.assert_close(velocity.grad, velocity.detach() * 0.0005, rtol=1e-6, atol=0)

    def test_zero_weight_skips_velocity_diagnostics(self):
        """This test aims to verify that zero velocity weight avoids reading velocity diagnostics.

        Test ID: PTP02d
        Given: A transport response with no velocities entry and velocity_weight=0.
        When: Compute the pretraining losses.
        Expect: The total is the exact alignment tensor and the raw velocity penalty is zero.
        Why: Disabled terms must not create unnecessary numerical failures or suggest a measured diagnostic.
        """
        module, inputs, targets, prediction, _ = self.fixture(velocity_weight=0)
        with patch.object(module.model, "transport", return_value=(prediction, {})):
            terms = module._loss_terms(inputs, targets)
        self.assertIs(terms["loss"], terms["alignment_loss"])
        self.assertEqual(terms["velocity_penalty"].item(), 0)

    def test_pretraining_never_calls_the_complete_model_forward(self):
        """This test aims to verify that pretraining bypasses joint prediction and correction.

        Test ID: PTP02e
        Given: LSNO and LFNO whose complete forward and correction forward deliberately raise AssertionError.
        When: Evaluate _loss_terms on real ten-frame histories.
        Expect: A finite loss without either poisoned method being called.
        Why: Pretraining must not spend work on a discarded correction or update that network's buffers.
        """
        inputs, targets = fields()
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                module = TransportPretrainingModule(build(kind))
                with (
                    patch.object(module.model, "forward", side_effect=AssertionError("joint forward")),
                    patch.object(module.model.core, "forward", side_effect=AssertionError("core forward")),
                ):
                    self.assertTrue(torch.isfinite(module._loss_terms(inputs, targets)["loss"]))

    def test_training_step_evaluates_transport_once(self):
        """This test aims to verify that each pretraining step computes one transport prediction.

        Test ID: PTP02f
        Given: A counted transport method returning controlled predictions and velocities.
        When: Run training_step with logging replaced by a recorder.
        Expect: Exactly one transport call with the batch inputs.
        Why: Separate component logging must not duplicate the expensive flow computation.
        """
        module, inputs, targets, prediction, velocity = self.fixture()
        with (
            patch.object(module.model, "transport", return_value=(prediction, {"velocities": velocity})) as transport,
            patch.object(module, "log"),
        ):
            module.training_step((inputs, targets), 0)
        transport.assert_called_once_with(inputs)

    def test_training_logs_raw_components_and_weighted_total_separately(self):
        """This test aims to verify that pretraining logs separate sample-weighted loss components.

        Test ID: PTP02g
        Given: Two examples with alignment four, raw velocity 51 and coefficient 0.001.
        When: Capture calls to log during training_step.
        Expect: Only train_loss=4.051, train_alignment_loss=4 and train_velocity_penalty=51, all epoch-only, synchronized and weighted by batch_size=2.
        Why: Auditing coefficients and unequal final batches requires raw terms and an explicitly weighted total.
        """
        module, inputs, targets, prediction, velocity = self.fixture()
        with (
            patch.object(module.model, "transport", return_value=(prediction, {"velocities": velocity})),
            patch.object(module, "log") as log,
        ):
            module.training_step((inputs, targets), 0)
        expected = {"train_loss": 4.051, "train_alignment_loss": 4, "train_velocity_penalty": 51}
        self.assertEqual(len(log.call_args_list), 3)
        for call in log.call_args_list:
            name, value = call.args
            self.assertAlmostEqual(value.item(), expected.pop(name), delta=1e-6)
            self.assertEqual(call.kwargs, {
                "on_step": False, "on_epoch": True, "sync_dist": True, "batch_size": 2,
            })
        self.assertFalse(expected)

    def test_total_rejects_float32_overflow(self):
        """This test aims to verify that pretraining rejects an unrepresentable total loss.

        Test ID: PTP02h
        Given: Finite predictions and velocities with velocity_weight=1e38.
        When: Combine the field loss with raw velocity penalty 51.
        Expect: ValueError identifies nonfinite pretraining loss.
        Why: A finite configuration and finite components do not guarantee a finite float32 weighted sum.
        """
        module, inputs, targets, prediction, velocity = self.fixture(velocity_weight=1e38)
        with patch.object(module.model, "transport", return_value=(prediction, {"velocities": velocity})):
            with self.assertRaisesRegex(ValueError, "pretraining loss.*finite"):
                module._loss_terms(inputs, targets)

    def test_forward_returns_the_transport_prediction(self):
        """This test aims to verify that pretraining forward returns only selected transported fields.

        Test ID: PTP02i
        Given: A transport method returning a known prediction and auxiliary dictionary.
        When: Call the adapter directly on input fields.
        Expect: The exact prediction tensor, with one transport call and no auxiliary tuple.
        Why: Forward inference for this stage must expose the trained transport output rather than joint correction.
        """
        module, inputs, _, prediction, velocity = self.fixture()
        with patch.object(
            module.model, "transport", return_value=(prediction, {"velocities": velocity})
        ) as transport:
            result = module(inputs)
        self.assertIs(result, prediction)
        transport.assert_called_once_with(inputs)

    def test_training_rejects_malformed_batch_pairs_before_transport(self):
        """This test aims to verify that pretraining validates the explicit batch-pair structure.

        Test ID: PTP02j
        Given: A bare tensor, a one-item tuple or a three-item tuple instead of an input/target pair.
        When: Call training_step with the transport method deliberately poisoned.
        Expect: ValueError identifies the batch pair before any model computation.
        Why: The pretraining path must retain supervised training's data-contract guard.
        """
        module = TransportPretrainingModule(build())
        inputs, targets = fields()
        for batch in (inputs, (inputs,), (inputs, targets, targets)):
            with self.subTest(batch_type=type(batch).__name__):
                with (
                    patch.object(module.model, "transport", side_effect=AssertionError("model used")),
                    self.assertRaisesRegex(ValueError, "batch must be an"),
                ):
                    module.training_step(batch, 0)

    def test_optimizer_contains_only_predictor_parameters(self):
        """This test aims to verify that pretraining Adam owns only transport predictor parameters.

        Test ID: PTP03a
        Given: LSNO and LFNO with trainable predictor and correction parameters.
        When: Call configure_optimizers.
        Expect: Optimizer parameter identities exactly equal predictor parameter identities and exclude every core parameter.
        Why: Parameter selection must protect the correction core even before distributed orchestration freezes it.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                module = TransportPretrainingModule(build(kind))
                optimizer = module.configure_optimizers()
                optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
                self.assertEqual(optimized, {id(parameter) for parameter in module.model.predictor.parameters()})
                self.assertTrue(optimized.isdisjoint(id(parameter) for parameter in module.model.core.parameters()))

    def test_optimizer_uses_fixed_rate_adam_without_weight_decay(self):
        """This test aims to verify that pretraining follows its fixed-rate Adam recipe.

        Test ID: PTP03b
        Given: lr=0.004 and a valid transport model.
        When: Call configure_optimizers.
        Expect: An Adam optimizer directly, with lr=0.004, weight_decay=0 and no returned scheduler.
        Why: Joint AdamW or scheduling settings must not silently change the transport initialization recipe.
        """
        optimizer = TransportPretrainingModule(build(), lr=0.004).configure_optimizers()
        self.assertIs(type(optimizer), torch.optim.Adam)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.004)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0)

    def test_setup_rejects_non_float32_trainer_precision(self):
        """This test aims to verify that pretraining requires true float32 Lightning precision.

        Test ID: PTP03c
        Given: Attached trainer declarations for mixed float16 or true float64.
        When: Run setup('fit').
        Expect: ValueError requires precision='32-true'.
        Why: The model's FFT and transport contracts have not authorized mixed or float64 execution.
        """
        module = TransportPretrainingModule(build())
        for precision in ("16-mixed", "64-true"):
            with self.subTest(precision=precision):
                module.trainer = SimpleNamespace(precision=precision)
                with self.assertRaisesRegex(ValueError, "32-true"):
                    module.setup("fit")

    def test_epoch_start_logs_the_actual_optimizer_rate(self):
        """This test aims to verify that pretraining records the optimizer's current learning rate.

        Test ID: PTP03d
        Given: An attached optimizer whose actual learning rate is 0.004.
        When: Run on_train_epoch_start with log captured.
        Expect: lr=0.004 logged per epoch with distributed synchronization.
        Why: Saved metrics must show the optimization rate actually used by the stage.
        """
        module = TransportPretrainingModule(build())
        optimizer = module.configure_optimizers()
        optimizer.param_groups[0]["lr"] = 0.004
        module.trainer = SimpleNamespace(optimizers=[optimizer])
        with patch.object(module, "log") as log:
            module.on_train_epoch_start()
        log.assert_called_once_with("lr", 0.004, on_step=False, on_epoch=True, sync_dist=True)

    def test_checkpoint_records_the_pretraining_stage_and_recipe(self):
        """This test aims to verify that pretraining checkpoints identify their stage and recipe.

        Test ID: PTP04a
        Given: Relative-L2 pretraining with lr=0.004 and velocity_weight=0.002.
        When: Run on_save_checkpoint on an empty dictionary.
        Expect: stage='transport_pretraining' and version-one loss, lr and velocity_weight metadata.
        Why: A transport initialization checkpoint must not be mistaken for a completed joint-training model.
        """
        module = TransportPretrainingModule(build(), loss="relative_l2", lr=0.004, velocity_weight=0.002)
        checkpoint = {}
        module.on_save_checkpoint(checkpoint)
        self.assertEqual(checkpoint, {
            "stage": "transport_pretraining",
            "pretraining_configuration": {
                "version": 1, "loss": "relative_l2", "lr": 0.004, "velocity_weight": 0.002,
            },
        })

    def test_checkpoint_rejects_another_or_missing_stage(self):
        """This test aims to verify that pretraining resume rejects other checkpoint stages.

        Test ID: PTP04b
        Given: Checkpoints with matching recipe but stage='joint' or no stage.
        When: Run on_load_checkpoint.
        Expect: ValueError requires stage='transport_pretraining'.
        Why: Optimizer state from joint training cannot resume a predictor-only stage.
        """
        module = TransportPretrainingModule(build())
        saved = {}
        module.on_save_checkpoint(saved)
        for stage in ("joint", None):
            checkpoint = deepcopy(saved)
            if stage is None:
                checkpoint.pop("stage")
            else:
                checkpoint["stage"] = stage
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(ValueError, "stage.*transport_pretraining"):
                    module.on_load_checkpoint(checkpoint)

    def test_checkpoint_rejects_missing_configuration(self):
        """This test aims to verify that pretraining resume requires explicit recipe metadata.

        Test ID: PTP04c
        Given: A transport-pretraining checkpoint whose configuration is absent or a list.
        When: Run on_load_checkpoint.
        Expect: ValueError requires a pretraining_configuration dictionary.
        Why: Resume must not infer an unknown loss or optimizer recipe from defaults.
        """
        module = TransportPretrainingModule(build())
        for saved in (None, []):
            checkpoint = {"stage": "transport_pretraining"}
            if saved is not None:
                checkpoint["pretraining_configuration"] = saved
            with self.subTest(saved=saved):
                with self.assertRaisesRegex(ValueError, "pretraining_configuration dictionary"):
                    module.on_load_checkpoint(checkpoint)

    def test_checkpoint_rejects_unsupported_configuration_versions(self):
        """This test aims to verify that pretraining resume requires integer schema version one.

        Test ID: PTP04d
        Given: Matching checkpoints with version missing, True, 1.0 or two.
        When: Run on_load_checkpoint.
        Expect: ValueError names version one.
        Why: Similar-looking values must not bypass the explicit checkpoint schema contract.
        """
        module = TransportPretrainingModule(build())
        saved = {}
        module.on_save_checkpoint(saved)
        for version in (None, True, 1.0, 2):
            checkpoint = deepcopy(saved)
            checkpoint["pretraining_configuration"]["version"] = version
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "version must be 1"):
                    module.on_load_checkpoint(checkpoint)

    def test_checkpoint_rejects_changed_or_missing_recipe_settings(self):
        """This test aims to verify that pretraining resume rejects a changed recipe.

        Test ID: PTP04e
        Given: A checkpoint with loss, lr or velocity_weight changed or removed.
        When: Run on_load_checkpoint on the original configured adapter.
        Expect: ValueError names the mismatched setting.
        Why: Continuing Adam state under a different objective or rate must be an explicit new stage.
        """
        module = TransportPretrainingModule(build())
        saved = {}
        module.on_save_checkpoint(saved)
        for name, replacement in (("loss", "mae"), ("lr", 0.002), ("velocity_weight", 0)):
            for missing in (False, True):
                checkpoint = deepcopy(saved)
                if missing:
                    checkpoint["pretraining_configuration"].pop(name)
                else:
                    checkpoint["pretraining_configuration"][name] = replacement
                with self.subTest(name=name, missing=missing):
                    with self.assertRaisesRegex(ValueError, "checkpoint " + name):
                        module.on_load_checkpoint(checkpoint)

    def test_matching_checkpoint_recipe_can_be_loaded(self):
        """This test aims to verify that an identical pretraining recipe is accepted on resume.

        Test ID: PTP04f
        Given: A checkpoint produced by an adapter and a new adapter with identical settings.
        When: Run the replacement adapter's on_load_checkpoint hook.
        Expect: No error and no mutation of checkpoint metadata.
        Why: Strict mismatch checks must still permit an intentional continuation of the same stage.
        """
        module = TransportPretrainingModule(build(), loss="relative_l2")
        checkpoint = {}
        module.on_save_checkpoint(checkpoint)
        original = deepcopy(checkpoint)
        TransportPretrainingModule(build(), loss="relative_l2").on_load_checkpoint(checkpoint)
        self.assertEqual(checkpoint, original)

    def test_real_cpu_training_saves_separate_loss_columns(self):
        """This test aims to verify that actual Lightning pretraining writes separate component metrics.

        Test ID: PTP05a
        Given: A real LFNO, two ten-frame training histories, and a CPU Trainer with CSVLogger and no validation loader.
        When: Fit one epoch over the supplied training loader.
        Expect: CSV contains lr and the three finite train loss columns, with total equal to alignment plus 0.001 times velocity within 1e-6.
        Why: Mocked log calls alone do not establish that saved experiment metrics expose the intended objective.
        """
        module = TransportPretrainingModule(build("lfno"))
        loader = DataLoader(TensorDataset(*fields()), batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            logger = CSVLogger(directory, name="pretraining")
            trainer = pl.Trainer(
                accelerator="cpu", devices=1, precision="32-true", max_epochs=1,
                logger=logger, enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, num_sanity_val_steps=0,
            )
            trainer.fit(module, train_dataloaders=loader)
            with open(Path(logger.log_dir) / "metrics.csv", newline="") as file:
                rows = list(csv.DictReader(file))
        metrics = {key: float(value) for row in rows for key, value in row.items() if value}
        for name in ("lr", "train_loss", "train_alignment_loss", "train_velocity_penalty"):
            self.assertTrue(torch.isfinite(torch.tensor(metrics[name])))
        self.assertAlmostEqual(
            metrics["train_loss"],
            metrics["train_alignment_loss"] + 0.001 * metrics["train_velocity_penalty"],
            delta=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
