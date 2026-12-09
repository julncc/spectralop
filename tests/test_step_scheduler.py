"""Check epoch-based learning rates, saved settings and exact CPU continuation."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spectralop.training import benchmark, runner
from spectralop.training.configuration import load_experiment_config
from spectralop.training.module import OperatorModule
from spectralop.training.optimizers import configure_optimizer, optimizer_config
from test_benchmark import small_benchmark, write_request
from test_experiment import configuration
from test_experiment_run import write_config
from test_pretraining_run import pretraining_config, read_rows
from test_training import LearnedScale, TrainingTestCase


def step_settings(*, step_size=2, gamma=0.5):
    """Use explicit settings with exactly representable rate reductions."""
    return {
        "name": "adam", "lr": 0.1,
        "scheduler": {"name": "step", "step_size": step_size, "gamma": gamma},
    }


class LearningRates(pl.Callback):
    """Observe the optimizer rate used at each epoch, before its first batch."""

    def __init__(self):
        self.values = []

    def on_train_epoch_start(self, trainer, module):
        self.values.append(trainer.optimizers[0].param_groups[0]["lr"])


class StepConfigurationTests(TrainingTestCase):
    def test_step_gamma_default_is_explicit(self):
        """This test aims to verify that optimizer_config records gamma=0.5 when omitted.

        Test ID: ST01a
        Given: A step scheduler with step_size=20 and no gamma.
        When: Resolve the optimizer settings.
        Expect: The scheduler contains name='step', step_size=20 and gamma=0.5.
        Why: Saved runs must record the multiplier even when callers use its default.
        """
        actual = optimizer_config({"scheduler": {"name": "step", "step_size": 20}})
        self.assertEqual(actual["scheduler"], {
            "name": "step", "step_size": 20, "gamma": 0.5,
        })

    def test_step_period_must_be_explicit(self):
        """This test aims to verify that optimizer_config rejects a missing step_size.

        Test ID: ST01b
        Given: A step scheduler without a period.
        When: Resolve the optimizer settings.
        Expect: ValueError naming step_size.
        Why: The optimizer API has no epoch budget from which to infer a period.
        """
        with self.assertRaisesRegex(ValueError, "step_size"):
            optimizer_config({"scheduler": {"name": "step"}})

    def test_step_period_requires_integer(self):
        """This test aims to verify that optimizer_config rejects noninteger step periods.

        Test ID: ST01c
        Given: step_size is True, 2.0, '2' or None.
        When: Resolve each step scheduler.
        Expect: TypeError naming step_size.
        Why: Epoch counts must not depend on implicit type conversion.
        """
        for value in (True, 2.0, "2", None):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "step_size"):
                optimizer_config(step_settings(step_size=value))

    def test_step_period_requires_positive_value(self):
        """This test aims to verify that optimizer_config rejects zero or negative periods.

        Test ID: ST01d
        Given: step_size is zero or minus one.
        When: Resolve each step scheduler.
        Expect: ValueError naming step_size.
        Why: A reduction interval must count at least one completed epoch.
        """
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "step_size"):
                optimizer_config(step_settings(step_size=value))

    def test_step_gamma_requires_real_number(self):
        """This test aims to verify that optimizer_config rejects ambiguous gamma types.

        Test ID: ST01e
        Given: gamma is True, '0.5', None or a complex number.
        When: Resolve each step scheduler.
        Expect: TypeError naming gamma.
        Why: The learning-rate multiplier must be an explicit real number.
        """
        for value in (True, "0.5", None, 0.5 + 0j):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "gamma"):
                optimizer_config(step_settings(gamma=value))

    def test_step_gamma_requires_finite_reduction(self):
        """This test aims to verify that optimizer_config limits gamma to finite values between zero and one.

        Test ID: ST01f
        Given: gamma is zero, negative, one, above one, NaN or infinity.
        When: Resolve each step scheduler.
        Expect: ValueError naming gamma.
        Why: This scheduler is a decay policy and must not zero or increase the rate.
        """
        for value in (0, -0.1, 1, 2, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "gamma"):
                optimizer_config(step_settings(gamma=value))

    def test_step_rejects_plateau_options(self):
        """This test aims to verify that optimizer_config rejects plateau keys in a step policy.

        Test ID: ST01g
        Given: A step scheduler also declares patience=3, factor=0.5 or min_lr=0.
        When: Resolve each declaration.
        Expect: ValueError naming the unsupported key.
        Why: A mixed policy must not silently ignore settings belonging to another scheduler.
        """
        for name, value in (("patience", 3), ("factor", 0.5), ("min_lr", 0.0)):
            settings = step_settings()
            settings["scheduler"][name] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                optimizer_config(settings)

    def test_resolved_step_settings_own_caller_data(self):
        """This test aims to verify that optimizer_config owns the nested step settings.

        Test ID: ST01h
        Given: A caller dictionary containing step_size=2 and gamma=0.5.
        When: Resolve it, then change the caller's nested step_size to nine.
        Expect: Resolution leaves the caller unchanged and the result retains period two.
        Why: Reusing configuration dictionaries must not alter a previously configured run.
        """
        settings = step_settings()
        original = deepcopy(settings)
        actual = optimizer_config(settings)
        self.assertEqual(settings, original)
        settings["scheduler"]["step_size"] = 9
        self.assertEqual(actual["scheduler"], original["scheduler"])

    def test_configure_optimizer_builds_epoch_step_scheduler(self):
        """This test aims to verify that configure_optimizer selects PyTorch StepLR at epoch frequency.

        Test ID: ST01i
        Given: A linear model and an explicit step scheduler with period two.
        When: Build its Lightning optimizer declaration.
        Expect: StepLR is selected with interval='epoch', frequency=1 and no monitored metric.
        Why: The same period interpreted as batches or validation observations changes the training recipe.
        """
        configured = configure_optimizer(nn.Linear(2, 1), step_settings())
        schedule = configured["lr_scheduler"]
        self.assertIsInstance(schedule["scheduler"], torch.optim.lr_scheduler.StepLR)
        self.assertEqual(schedule["interval"], "epoch")
        self.assertEqual(schedule["frequency"], 1)
        self.assertNotIn("monitor", schedule)

    def test_json_loading_preserves_explicit_step_settings(self):
        """This test aims to verify that load_experiment_config retains the requested step policy.

        Test ID: ST01j
        Given: An FNO JSON request with step_size=7 and gamma=0.25.
        When: Load and resolve the experiment configuration.
        Expect: The training optimizer contains those exact scheduler settings.
        Why: The file-based workflow must configure the same numerical policy as the Python API.
        """
        values = configuration()
        values["training"] = {"optimizer": step_settings(step_size=7, gamma=0.25)}
        path = write_config(self.directory, values)
        actual = load_experiment_config(path)
        self.assertEqual(actual["training"]["optimizer"]["scheduler"], {
            "name": "step", "step_size": 7, "gamma": 0.25,
        })

    def test_benchmark_expansion_preserves_step_policy(self):
        """This test aims to verify that benchmark expansion copies the step policy to every run.

        Test ID: ST01k
        Given: One diffusion case with two input-history lengths and a period-seven scheduler.
        When: Expand its JSON benchmark without generating data.
        Expect: Both resolved run configurations retain step_size=7 and gamma=0.25.
        Why: Campaign expansion must not drop the common learning-rate recipe.
        """
        values = small_benchmark()
        values["training"] = {"optimizer": step_settings(step_size=7, gamma=0.25)}
        runs = benchmark.expand_benchmark(write_request(self.directory, values))
        self.assertEqual(len(runs), 2)
        for run in runs:
            self.assertEqual(run["training"]["optimizer"]["scheduler"], {
                "name": "step", "step_size": 7, "gamma": 0.25,
            })

    def test_all_problems_example_preserves_five_learning_rate_intervals(self):
        """This test aims to verify that the campaign retains five learning-rate intervals across its epoch budget.

        Test ID: ST01l
        Given: The checked-in all_problems.json configuration.
        When: Read its joint epoch budget and optimizer policy.
        Expect: Five hundred joint epochs and a step scheduler with step_size=100 and gamma=0.5.
        Why: The runnable campaign must select the documented five-interval decay recipe explicitly.
        """
        path = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"
        values = json.loads(path.read_text())
        self.assertEqual(values["trainer"]["max_epochs"], 500)
        self.assertEqual(values["training"]["optimizer"]["scheduler"], {
            "name": "step", "step_size": 100, "gamma": 0.5,
        })


class StepTrainingTests(TrainingTestCase):
    def fit_step(
        self, module, *, epochs, directory, validation=True,
        accumulate=1, save_on_train_epoch_end=True, ckpt_path=None,
    ):
        """Fit a deterministic scalar and observe rates and checkpoint state."""
        rates = LearningRates()
        checkpoint = ModelCheckpoint(
            dirpath=directory, save_last=True, save_top_k=-1,
            save_on_train_epoch_end=save_on_train_epoch_end,
        )
        trainer = pl.Trainer(
            accelerator="cpu", devices=1, precision="32-true", max_epochs=epochs,
            logger=False, callbacks=[rates, checkpoint],
            accumulate_grad_batches=accumulate,
            enable_progress_bar=False, enable_model_summary=False,
            num_sanity_val_steps=0, default_root_dir=directory,
        )
        inputs = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1, 1)
        training = DataLoader(TensorDataset(inputs, torch.zeros_like(inputs)), batch_size=1)
        held_out = None
        if validation:
            held_out = DataLoader(TensorDataset(torch.zeros_like(inputs), inputs), batch_size=2)
        trainer.fit(module, training, held_out, ckpt_path=ckpt_path)
        return trainer, checkpoint, rates.values

    def step_module(self):
        return OperatorModule(LearnedScale(0.25), optimizer=step_settings())

    def check_resume(self, save_on_train_epoch_end, *, validation=True):
        """Compare resumed numerical state with an uninterrupted five-epoch fit."""
        complete = self.step_module()
        expected, _, expected_rates = self.fit_step(
            complete, epochs=5, directory=self.directory / "complete",
            validation=validation, save_on_train_epoch_end=save_on_train_epoch_end,
        )
        _, checkpoint, first_rates = self.fit_step(
            self.step_module(), epochs=2, directory=self.directory / "first",
            validation=validation, save_on_train_epoch_end=save_on_train_epoch_end,
        )
        resumed = self.step_module()
        actual, _, later_rates = self.fit_step(
            resumed, epochs=5, directory=self.directory / "resumed",
            validation=validation, save_on_train_epoch_end=save_on_train_epoch_end,
            ckpt_path=checkpoint.last_model_path,
        )
        self.assertEqual(first_rates + later_rates, expected_rates)
        torch.testing.assert_close(resumed.model.weight, complete.model.weight, rtol=0, atol=0)
        self.assert_optimizer_states_equal(
            actual.optimizers[0].state_dict(), expected.optimizers[0].state_dict(),
        )
        self.assertEqual(actual.global_step, expected.global_step)
        self.assertEqual(
            actual.lr_scheduler_configs[0].scheduler.state_dict(),
            expected.lr_scheduler_configs[0].scheduler.state_dict(),
        )

    def test_step_rate_changes_after_completed_epoch_period(self):
        """This test aims to verify that OperatorModule uses the initial rate for the first complete period.

        Test ID: ST02a
        Given: Initial learning rate 0.1, step_size=2 and gamma=0.5.
        When: Fit five epochs with a real CPU Lightning Trainer.
        Expect: Epoch-start rates are exactly [0.1, 0.1, 0.05, 0.05, 0.025].
        Why: Advancing before epoch zero or after individual batches introduces an off-by-one decay.
        """
        _, _, actual = self.fit_step(self.step_module(), epochs=5, directory=self.directory)
        self.assertEqual(actual, [0.1, 0.1, 0.05, 0.05, 0.025])

    def test_step_schedule_does_not_require_validation_loss(self):
        """This test aims to verify that OperatorModule runs StepLR without a validation loader.

        Test ID: ST02b
        Given: A train-only fit with period two and no val_loss observation.
        When: Complete five epochs.
        Expect: The fit succeeds with rates [0.1, 0.1, 0.05, 0.05, 0.025].
        Why: An epoch-count policy must not inherit the validation dependency of plateau scheduling.
        """
        _, _, actual = self.fit_step(
            self.step_module(), epochs=5, directory=self.directory, validation=False,
        )
        self.assertEqual(actual, [0.1, 0.1, 0.05, 0.05, 0.025])

    def test_accumulation_does_not_change_epoch_decay_period(self):
        """This test aims to verify that gradient accumulation does not change StepLR's epoch clock.

        Test ID: ST02c
        Given: Four batches per epoch accumulated in groups of two, with period two.
        When: Complete five CPU training epochs.
        Expect: Rates are [0.1, 0.1, 0.05, 0.05, 0.025] despite two updates per epoch.
        Why: The decay period counts completed epochs rather than optimizer updates or batches.
        """
        _, _, actual = self.fit_step(
            self.step_module(), epochs=5, directory=self.directory, accumulate=2,
        )
        self.assertEqual(actual, [0.1, 0.1, 0.05, 0.05, 0.025])

    def test_resume_from_validation_checkpoint_matches_full_fit(self):
        """This test aims to verify that StepLR resumes exactly from validation-end checkpoints.

        Test ID: ST02d
        Given: A period-two fit checkpointed at validation end after two epochs.
        When: Resume through epoch five and compare with five uninterrupted epochs.
        Expect: Rates, final model weights, optimizer state, scheduler state and global step match exactly.
        Why: Replaying a validation metric into StepLR would corrupt its completed-epoch count.
        """
        self.check_resume(save_on_train_epoch_end=False)

    def test_resume_from_train_epoch_checkpoint_matches_full_fit(self):
        """This test aims to verify that StepLR resumes exactly from train-epoch-end checkpoints.

        Test ID: ST02e
        Given: A period-two fit checkpointed after its second training epoch.
        When: Resume through epoch five and compare with five uninterrupted epochs.
        Expect: Rates, final model weights, optimizer state, scheduler state and global step match exactly.
        Why: A completed scheduler update must neither be lost nor repeated during continuation.
        """
        self.check_resume(save_on_train_epoch_end=True)

    def test_train_only_resume_matches_full_fit(self):
        """This test aims to verify that train-only StepLR checkpoint continuation needs no validation metric.

        Test ID: ST02f
        Given: A train-only period-two run saved after two epochs.
        When: Resume through epoch five and compare with five uninterrupted train-only epochs.
        Expect: Rates, model weights, optimizer state, scheduler state and global step match exactly.
        Why: Scheduler restoration must remain independent of a val_loss key that was never produced.
        """
        self.check_resume(save_on_train_epoch_end=True, validation=False)

    def test_checkpoint_rejects_changed_step_period(self):
        """This test aims to verify that checkpoint loading rejects a changed StepLR period.

        Test ID: ST02g
        Given: A saved training configuration using step_size=2 and a module requesting three.
        When: Load the saved configuration into that module.
        Expect: ValueError naming optimizer configuration.
        Why: Continuing under a different decay timetable must not be mistaken for exact resume.
        """
        checkpoint = {}
        self.step_module().on_save_checkpoint(checkpoint)
        changed = OperatorModule(LearnedScale(), optimizer=step_settings(step_size=3))
        with self.assertRaisesRegex(ValueError, "optimizer"):
            changed.on_load_checkpoint(checkpoint)

    def test_pretraining_does_not_advance_joint_step_schedule(self):
        """This test aims to verify that transport epochs do not consume joint StepLR epochs.

        Test ID: ST02h
        Given: A generated LFNO run with two transport epochs, three joint epochs and step_size=2.
        When: Run the complete file-based training workflow and read each stage's logged rates.
        Expect: Transport rates stay [0.005, 0.005] and joint rates are [0.005, 0.005, 0.0025].
        Why: Transport uses a fixed-rate Adam optimizer; the joint decay clock must start at zero afterward.
        """
        values = pretraining_config(self.directory, family="lfno")
        values["trainer"]["max_epochs"] = 3
        values["training"]["optimizer"]["scheduler"] = {
            "name": "step", "step_size": 2, "gamma": 0.5,
        }
        output = runner.run_training(write_config(self.directory, values))
        pretraining_rows = read_rows(output / "pretraining" / "metrics" / "metrics.csv")
        joint_rows = read_rows(output / "metrics" / "metrics.csv")
        pretraining_rates = [float(row["lr"]) for row in pretraining_rows if row.get("lr")]
        joint_rates = [float(row["lr"]) for row in joint_rows if row.get("lr")]
        torch.testing.assert_close(torch.tensor(pretraining_rates), torch.tensor([0.005, 0.005]))
        torch.testing.assert_close(torch.tensor(joint_rates), torch.tensor([0.005, 0.005, 0.0025]))


if __name__ == "__main__":
    unittest.main()
