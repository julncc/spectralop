"""Check explicit rollout training, unchanged validation and checkpoint replay."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training import OperatorModule
from test_training import LearnedScale, small_operator


class RolloutTrainingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)
        directory = tempfile.TemporaryDirectory(prefix="spectralop-rollout-fit-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.inputs = torch.ones(1, 1, 1, 1)
        self.targets = torch.zeros(1, 3, 1, 1, 1)

    def module(self, **settings):
        return OperatorModule(
            LearnedScale(2), **{"mode": "rollout", "horizon": 3, **settings},
        )

    def trainer(self, epochs=1):
        return pl.Trainer(
            accelerator="cpu", devices=1, precision="32-true", max_epochs=epochs,
            logger=False, enable_checkpointing=False, enable_progress_bar=False,
            enable_model_summary=False, num_sanity_val_steps=0,
            default_root_dir=self.directory,
        )

    def loaders(self):
        training = DataLoader(TensorDataset(self.inputs, self.targets), batch_size=1)
        validation = DataLoader(
            TensorDataset(self.inputs, torch.zeros_like(self.inputs)), batch_size=1,
        )
        return training, validation

    def save_trained_module(self):
        module = self.module(checkpoint_steps=False)
        trainer = self.trainer()
        trainer.fit(module, *self.loaders())
        path = self.directory / "rollout.ckpt"
        trainer.save_checkpoint(path)
        return module, path


class RolloutModeConfigurationTests(RolloutTrainingTestCase):
    def test_default_mode_preserves_one_step_training(self):
        """This test aims to verify that OperatorModule still defaults to one-step training.

        Test ID: RLT01a
        Given: A scalar model and no rollout settings.
        When: Construct OperatorModule.
        Expect: mode is one_step, horizon is None and checkpoint_steps is True.
        Why: Existing paired-frame callers must not silently become sequence trainers.
        """
        module = OperatorModule(LearnedScale())
        self.assertEqual(module.hparams.mode, "one_step")
        self.assertIsNone(module.hparams.horizon)
        self.assertIs(module.hparams.checkpoint_steps, True)

    def test_mode_requires_an_explicit_supported_name(self):
        """This test aims to verify that OperatorModule rejects unsupported training mode names.

        Test ID: RLT01b
        Given: Modes None, True, rollout_training, an empty string or a list.
        When: Construct OperatorModule.
        Expect: ValueError identifies mode.
        Why: An ambiguous mode must not silently choose a different optimization task.
        """
        for mode in (None, True, "rollout_training", "", []):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "mode"):
                OperatorModule(LearnedScale(), mode=mode)

    def test_rollout_horizon_requires_an_explicit_integer(self):
        """This test aims to verify that rollout mode requires an integer horizon.

        Test ID: RLT01c
        Given: Horizons None, True, 3.0 or the string 3.
        When: Construct a rollout OperatorModule.
        Expect: TypeError identifies horizon.
        Why: Forecast length must be explicit and cannot be guessed from each batch.
        """
        for horizon in (None, True, 3.0, "3"):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(TypeError, "horizon"):
                self.module(horizon=horizon)

    def test_rollout_horizon_must_be_positive(self):
        """This test aims to verify that rollout mode rejects nonpositive horizons.

        Test ID: RLT01d
        Given: Horizons zero and minus one.
        When: Construct a rollout OperatorModule.
        Expect: ValueError identifies horizon.
        Why: Every rollout training sample must contribute at least one forecast loss.
        """
        for horizon in (0, -1):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "horizon"):
                self.module(horizon=horizon)

    def test_one_step_mode_rejects_a_rollout_horizon(self):
        """This test aims to verify that one-step mode rejects a supplied horizon.

        Test ID: RLT01e
        Given: One-step mode with horizon three.
        When: Construct OperatorModule.
        Expect: ValueError explains that horizon requires rollout mode.
        Why: An ignored horizon would misrepresent the requested training objective.
        """
        with self.assertRaisesRegex(ValueError, "horizon requires"):
            OperatorModule(LearnedScale(), horizon=3)

    def test_checkpoint_setting_requires_a_boolean(self):
        """This test aims to verify that OperatorModule requires a boolean checkpoint setting.

        Test ID: RLT01f
        Given: checkpoint_steps set to None, zero, one or a string.
        When: Construct a rollout OperatorModule.
        Expect: TypeError identifies checkpoint_steps.
        Why: Saving an implicitly coerced switch would obscure memory and recomputation behavior.
        """
        for value in (None, 0, 1, "false"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "checkpoint_steps"):
                self.module(checkpoint_steps=value)


class RolloutTrainingDispatchTests(RolloutTrainingTestCase):
    def test_training_step_returns_the_temporal_sum(self):
        """This test aims to verify that training_step optimizes summed forecast losses.

        Test ID: RLT02a
        Given: A model doubling one through three steps against zero targets.
        When: Call training_step in rollout mode.
        Expect: The returned MSE is 4 + 16 + 64 = 84, not its time average.
        Why: Lightning must optimize the declared rollout objective rather than one final frame.
        """
        module = self.module()
        with patch.object(module, "log"):
            loss = module.training_step((self.inputs, self.targets), 0)
        self.assertEqual(loss.item(), 84)

    def test_training_step_keeps_gradients_through_feedback(self):
        """This test aims to verify that training_step preserves the entire rollout graph.

        Test ID: RLT02b
        Given: Scale a=2, input one, three zero targets and loss a^2+a^4+a^6.
        When: Backpropagate the loss returned by rollout training_step.
        Expect: The scalar derivative is 2a+4a^3+6a^5 = 228.
        Why: Detaching earlier forecasts would silently change the training recipe.
        """
        module = self.module()
        with patch.object(module, "log"):
            module.training_step((self.inputs, self.targets), 0).backward()
        self.assertEqual(module.model.weight.grad.item(), 228)

    def test_training_step_rejects_a_mismatched_horizon_before_forward(self):
        """This test aims to verify that training_step rejects a changed sequence length.

        Test ID: RLT02c
        Given: Configured horizon three but only two future targets.
        When: Call training_step with a mocked model that must not run.
        Expect: ValueError identifies horizon and the model is never called.
        Why: Varying the forecast sum would change loss scale and invalidate saved settings.
        """
        module = self.module()
        with patch.object(module.model, "forward") as forward:
            with self.assertRaisesRegex(ValueError, "horizon"):
                module.training_step((self.inputs, self.targets[:, :2]), 0)
        forward.assert_not_called()

    def test_training_step_requires_an_input_target_pair(self):
        """This test aims to verify that rollout training_step requires a two-item batch.

        Test ID: RLT02d
        Given: None, an empty list, a one-item tuple or a dictionary as batch.
        When: Call training_step with a model that must not run.
        Expect: ValueError identifies the batch pair before model execution.
        Why: Incorrect loader output must not reach an operator with guessed fields.
        """
        module = self.module()
        for batch in (None, [], (self.inputs,), {"inputs": self.inputs}):
            with self.subTest(batch=type(batch)), patch.object(module.model, "forward") as forward:
                with self.assertRaisesRegex(ValueError, "batch"):
                    module.training_step(batch, 0)
                forward.assert_not_called()

    def test_training_step_rejects_one_frame_targets_in_rollout_mode(self):
        """This test aims to verify that rollout training_step requires a target time axis.

        Test ID: RLT02e
        Given: A BCHW target tensor instead of (batch, horizon, channels, height, width).
        When: Call rollout training_step with a model that must not run.
        Expect: ValueError describes the five-axis target shape before forward.
        Why: A spatial dimension must never be mistaken for the forecast horizon.
        """
        module = self.module()
        with patch.object(module.model, "forward") as forward:
            with self.assertRaisesRegex(ValueError, "targets must have"):
                module.training_step((self.inputs, self.targets[:, 0]), 0)
        forward.assert_not_called()

    def test_training_step_passes_the_saved_checkpoint_policy(self):
        """This test aims to verify that training_step uses its saved checkpoint_steps setting.

        Test ID: RLT02f
        Given: Rollout modules configured with checkpoint_steps False and True.
        When: Call training_step while observing rollout_objective's arguments.
        Expect: Each call receives exactly its configured boolean.
        Why: Configuration must control the actual activation-memory policy.
        """
        for enabled in (False, True):
            module = self.module(checkpoint_steps=enabled)
            with self.subTest(enabled=enabled), patch.object(module, "log"):
                with patch.object(module, "rollout_objective", wraps=module.rollout_objective) as objective:
                    module.training_step((self.inputs, self.targets), 0)
                self.assertIs(objective.call_args.kwargs["checkpoint_steps"], enabled)

    def test_training_step_logs_summed_and_per_step_components(self):
        """This test aims to verify that rollout training logs every raw term and its time mean.

        Test ID: RLT02g
        Given: Two forecasts whose task, alignment and velocity sums are 20, 45 and 80,
        with weights 0.2 and 0.001; the weighted total is 29.08.
        When: Call training_step on an LFNO diagnostic forward with mocked logging.
        Expect: Four train metrics retain those sums and four *_per_step metrics divide by two.
        Why: Task and transport behavior must remain inspectable independently of forecast length.
        """
        module = OperatorModule(
            small_operator("lfno"), alignment_weight=0.2, velocity_weight=0.001,
            mode="rollout", horizon=2, checkpoint_steps=False,
        )

        def forward(inputs, *, return_aux):
            velocities = (4 * inputs).unsqueeze(1).expand(-1, 1, 2, -1, -1)
            return 2 * inputs, {"warped": 3 * inputs, "velocities": velocities}

        with patch.object(module.model, "forward", side_effect=forward):
            with patch.object(module, "log") as log:
                module.training_step((self.inputs, self.targets[:, :2]), 0)
        metrics = {call.args[0]: call.args[1].item() for call in log.call_args_list}
        expected = {"loss": 29.08, "task_loss": 20, "alignment_loss": 45, "velocity_penalty": 80}
        self.assertEqual(len(metrics), 8)
        for name, value in expected.items():
            self.assertAlmostEqual(metrics[f"train_{name}"], value, places=5)
            self.assertAlmostEqual(metrics[f"train_{name}_per_step"], value / 2, places=5)

    def test_rollout_logs_use_trajectory_weighting_and_rank_synchronization(self):
        """This test aims to verify that rollout epoch logs count trajectories and synchronize ranks.

        Test ID: RLT02h
        Given: Two trajectories with three future frames each.
        When: Call rollout training_step while recording log options.
        Expect: Every metric uses batch_size=2, on_epoch=True, on_step=False and sync_dist=True.
        Why: Counting six frames as six independent samples would distort partial-batch epoch means.
        """
        module = self.module()
        with patch.object(module, "log") as log:
            module.training_step((self.inputs.expand(2, -1, -1, -1), self.targets.expand(2, -1, -1, -1, -1)), 0)
        for call in log.call_args_list:
            self.assertEqual(call.kwargs, {
                "on_step": False, "on_epoch": True, "sync_dist": True, "batch_size": 2,
            })

    def test_rollout_mode_keeps_validation_one_step(self):
        """This test aims to verify that rollout mode preserves the one-step validation objective.

        Test ID: RLT02i
        Given: A scale-two rollout module with horizon three and one-frame zero targets.
        When: Call validation_step with input one.
        Expect: val_loss is 4 with four one-step metrics and no per-step rollout metrics.
        Why: Checkpoint selection and validation scheduling must retain their established meaning.
        """
        module = self.module()
        with patch.object(module, "log") as log:
            loss = module.validation_step((self.inputs, self.targets[:, 0]), 0)
        self.assertEqual(loss.item(), 4)
        self.assertEqual({call.args[0] for call in log.call_args_list}, {
            "val_loss", "val_task_loss", "val_alignment_loss", "val_velocity_penalty",
        })

    def test_validation_rejects_rollout_targets(self):
        """This test aims to verify that validation_step rejects sequence targets.

        Test ID: RLT02j
        Given: A rollout module and five-axis future-sequence targets.
        When: Call validation_step with a model that must not run.
        Expect: ValueError before model execution.
        Why: Accidentally routing the training sequence loader into validation must fail visibly.
        """
        module = self.module()
        with patch.object(module.model, "forward") as forward:
            with self.assertRaises(ValueError):
                module.validation_step((self.inputs, self.targets), 0)
        forward.assert_not_called()


class RolloutLightningFitTests(RolloutTrainingTestCase):
    def test_lightning_applies_the_analytical_rollout_gradient(self):
        """This test aims to verify that Lightning updates parameters from the full rollout derivative.

        Test ID: RLT03a
        Given: Scale two, three zero targets, and an SGD optimizer with learning rate 0.001.
        When: Fit one batch for one epoch with activation checkpointing enabled.
        Expect: The scalar becomes 2 - 0.001*228 = 1.772 within float32 rounding.
        Why: A correct standalone objective must also reach Lightning's automatic backward and step.
        """
        module = self.module()
        optimizer = torch.optim.SGD(module.parameters(), lr=0.001)
        with patch("spectralop.training.module.configure_optimizer", return_value=optimizer):
            self.trainer().fit(module, *self.loaders())
        torch.testing.assert_close(module.model.weight, torch.tensor(1.772), rtol=0, atol=2e-7)

    def test_lightning_weights_rollout_epoch_metrics_by_trajectory_count(self):
        """This test aims to verify that Lightning computes trajectory-weighted rollout epoch means.

        Test ID: RLT03b
        Given: Three trajectories starting at 1, 2 and 3, scale one, three zero targets,
        batches of two and one, and a zero-learning-rate optimizer to hold predictions fixed.
        When: Fit one epoch and read train_loss.
        Expect: The epoch mean is 3*(1+4+9)/3 = 14 rather than the unweighted batch mean 17.25.
        Why: The final short trajectory batch must not receive the same weight as a full batch.
        """
        inputs = torch.arange(1, 4, dtype=torch.float32).reshape(3, 1, 1, 1)
        targets = torch.zeros(3, 3, 1, 1, 1)
        module = OperatorModule(LearnedScale(1), mode="rollout", horizon=3)
        training = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        optimizer = torch.optim.SGD(module.parameters(), lr=0)
        trainer = self.trainer()
        with patch("spectralop.training.module.configure_optimizer", return_value=optimizer):
            trainer.fit(module, training, self.loaders()[1])
        self.assertEqual(trainer.callback_metrics["train_loss"].item(), 14)

    def test_lightning_fits_each_operator_family_with_rollout(self):
        """This test aims to verify that Lightning can optimize every operator family through feedback.

        Test ID: RLT03c
        Given: Tiny FNO, SNO, LSNO and LFNO models; two-frame forecasts; nonzero transport
        coefficients for Lagrangian models; and independent one-step validation pairs.
        When: Fit each model for one CPU epoch with checkpointed rollout training.
        Expect: At least one parameter changes and both train_loss and val_loss stay finite.
        Why: Native complex spectral parameters and transport diagnostics must work in the actual loop.
        """
        inputs = torch.randn(1, 1, 8, 8)
        targets = torch.randn(1, 2, 1, 8, 8)
        training = DataLoader(TensorDataset(inputs, targets), batch_size=1)
        validation = DataLoader(TensorDataset(inputs, targets[:, 0]), batch_size=1)
        for kind in ("fno", "sno", "lsno", "lfno"):
            with self.subTest(kind=kind):
                weights = {"alignment_weight": 0.2, "velocity_weight": 0.001} if kind in ("lsno", "lfno") else {}
                module = OperatorModule(small_operator(kind), mode="rollout", horizon=2, **weights)
                before = [value.detach().clone() for value in module.parameters()]
                trainer = self.trainer()
                trainer.fit(module, training, validation)
                self.assertTrue(any(not torch.equal(first, second) for first, second in zip(before, module.parameters())))
                self.assertTrue(torch.isfinite(trainer.callback_metrics["train_loss"]))
                self.assertTrue(torch.isfinite(trainer.callback_metrics["val_loss"]))


class RolloutCheckpointTests(RolloutTrainingTestCase):
    def test_checkpoint_restores_rollout_settings(self):
        """This test aims to verify that checkpoint loading restores the rollout training declaration.

        Test ID: RLT04a
        Given: A trained rollout checkpoint with horizon three and activation checkpointing disabled.
        When: Load it into a newly supplied scalar model without setting overrides.
        Expect: mode, horizon and checkpoint_steps retain their saved values.
        Why: Reconstructed training must use the same sequence length and memory policy.
        """
        _, path = self.save_trained_module()
        module = OperatorModule.load_from_checkpoint(path, model=LearnedScale())
        self.assertEqual(module.hparams.mode, "rollout")
        self.assertEqual(module.hparams.horizon, 3)
        self.assertIs(module.hparams.checkpoint_steps, False)

    def test_checkpoint_rejects_a_changed_mode(self):
        """This test aims to verify that checkpoint loading rejects a changed training mode.

        Test ID: RLT04b
        Given: Saved rollout settings and a new one-step module.
        When: Call the checkpoint-load hook.
        Expect: ValueError identifies mode.
        Why: Full resume must not silently replace sequence optimization with paired-frame training.
        """
        checkpoint = {}
        self.module().on_save_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "checkpoint mode"):
            OperatorModule(LearnedScale()).on_load_checkpoint(checkpoint)

    def test_checkpoint_rejects_a_changed_horizon(self):
        """This test aims to verify that full Lightning resume rejects a changed horizon.

        Test ID: RLT04c
        Given: A trained horizon-three checkpoint and a new rollout module with horizon two.
        When: Resume Trainer.fit from that checkpoint.
        Expect: ValueError identifies horizon before training continues.
        Why: Full resume must retain the accumulated forecast objective's length and scale.
        """
        _, path = self.save_trained_module()
        with self.assertRaisesRegex(ValueError, "checkpoint horizon"):
            self.trainer(2).fit(self.module(horizon=2, checkpoint_steps=False), *self.loaders(), ckpt_path=path)

    def test_checkpoint_rejects_a_changed_activation_checkpoint_policy(self):
        """This test aims to verify that checkpoint loading rejects changed activation checkpointing.

        Test ID: RLT04d
        Given: Saved checkpoint_steps=False and a new module with checkpoint_steps=True.
        When: Call the checkpoint-load hook.
        Expect: ValueError identifies checkpoint_steps.
        Why: Full resume must not silently change the recorded execution policy.
        """
        checkpoint = {}
        self.module(checkpoint_steps=False).on_save_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "checkpoint checkpoint_steps"):
            self.module().on_load_checkpoint(checkpoint)

    def test_checkpoint_requires_each_saved_rollout_setting(self):
        """This test aims to verify that checkpoint loading requires explicit saved rollout settings.

        Test ID: RLT04e
        Given: A one-step checkpoint missing mode, horizon or checkpoint_steps.
        When: Call the checkpoint-load hook for each missing setting.
        Expect: ValueError identifies that setting, including a missing None-valued horizon.
        Why: Missing provenance must not be silently treated as an explicitly chosen default.
        """
        module = OperatorModule(LearnedScale())
        original = {}
        module.on_save_checkpoint(original)
        for name in ("mode", "horizon", "checkpoint_steps"):
            checkpoint = deepcopy(original)
            del checkpoint["training_configuration"][name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"checkpoint {name}"):
                module.on_load_checkpoint(checkpoint)

    def test_full_rollout_resume_matches_uninterrupted_optimization(self):
        """This test aims to verify that full rollout resume reproduces uninterrupted CPU updates.

        Test ID: RLT04f
        Given: Identical scale-two modules, fixed sequence loaders and AdamW at learning rate 0.001.
        When: Compare three uninterrupted epochs with one epoch followed by a checkpoint resume to three.
        Expect: Final scalar weights match exactly and the optimizer step count is three.
        Why: Saving only model weights would lose the optimizer moments needed for training replay.
        """
        uninterrupted = self.module()
        self.trainer(3).fit(uninterrupted, *self.loaders())
        first = self.module()
        trainer = self.trainer()
        trainer.fit(first, *self.loaders())
        path = self.directory / "resume.ckpt"
        trainer.save_checkpoint(path)
        resumed = self.module()
        trainer = self.trainer(3)
        trainer.fit(resumed, *self.loaders(), ckpt_path=path)
        torch.testing.assert_close(resumed.model.weight, uninterrupted.model.weight, rtol=0, atol=0)
        self.assertEqual(trainer.optimizers[0].state[resumed.model.weight]["step"].item(), 3)


if __name__ == "__main__":
    unittest.main()
