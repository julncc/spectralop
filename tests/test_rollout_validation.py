"""Check recursive validation scores, feedback, isolation and checkpoint settings."""

from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spectralop.training import OperatorModule
from test_training import LearnedScale, small_operator


class AffineForecast(nn.Module):
    def __init__(self, scale, bias):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.bias = float(bias)

    def forward(self, inputs):
        return self.scale * inputs + self.bias


class RolloutValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.inputs = torch.ones(1, 1, 1, 1)
        self.targets = torch.ones(1, 3, 1, 1, 1)

    def module(self, **settings):
        return OperatorModule(LearnedScale(2), **{
            "validation_mode": "rollout", "validation_horizon": 3, **settings,
        })

    def score(self, module, targets=None):
        with patch.object(module, "log"):
            return module.validation_step(
                (self.inputs, self.targets if targets is None else targets), 0,
            )

    def test_validation_mode_rejects_unknown_names(self):
        """This test aims to verify that OperatorModule rejects unknown validation modes.

        Test ID: RV01a
        Given: None, True, an empty string, a list or teacher as validation_mode.
        When: Construct the adapter.
        Expect: ValueError names validation_mode.
        Why: A misspelling must not silently change the checkpoint criterion.
        """
        for mode in (None, True, "", [], "teacher"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "validation_mode"):
                self.module(validation_mode=mode)

    def test_validation_horizon_requires_an_integer(self):
        """This test aims to verify that rollout validation requires an integer horizon.

        Test ID: RV01b
        Given: None, True, 3.0 or a string as validation_horizon.
        When: Construct the adapter with rollout validation.
        Expect: TypeError names validation_horizon.
        Why: Validation duration must be explicitly reproducible across checkpoints.
        """
        for horizon in (None, True, 3.0, "3"):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(TypeError, "validation_horizon"):
                self.module(validation_horizon=horizon)

    def test_validation_horizon_requires_a_positive_count(self):
        """This test aims to verify that rollout validation rejects nonpositive horizons.

        Test ID: RV01c
        Given: Zero or minus one forecast frames.
        When: Construct the adapter.
        Expect: ValueError names validation_horizon.
        Why: Empty forecasts cannot define an epoch selection score.
        """
        for horizon in (0, -1):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "validation_horizon"):
                self.module(validation_horizon=horizon)

    def test_one_step_validation_rejects_a_horizon(self):
        """This test aims to verify that one-step validation rejects an unused horizon.

        Test ID: RV01d
        Given: validation_mode one_step and validation_horizon three.
        When: Construct the adapter.
        Expect: ValueError explains that the horizon requires rollout validation.
        Why: Saving an ignored forecast length would misdescribe checkpoint selection.
        """
        with self.assertRaisesRegex(ValueError, "validation_horizon requires"):
            self.module(validation_mode="one_step")

    def test_one_step_training_can_use_rollout_validation(self):
        """This test aims to verify that validation mode is independent of training mode.

        Test ID: RV01e
        Given: Default one-step training and a three-step validation forecast.
        When: Score a doubling model against ones from initial value one.
        Expect: The mean MSE is (1 + 9 + 49) / 3 within float32 rounding.
        Why: Recursive checkpoint selection must also work for one-step-trained models.
        """
        self.assertAlmostEqual(self.score(self.module()).item(), 59 / 3, places=5)

    def test_validation_can_use_a_different_training_horizon(self):
        """This test aims to verify that validation uses its own forecast length.

        Test ID: RV01f
        Given: Training horizon two and validation horizon three.
        When: Validate a doubling model on three future frames.
        Expect: The returned mean includes all three errors, (1 + 9 + 49) / 3.
        Why: Evaluation duration must not be silently truncated to the training horizon.
        """
        module = self.module(mode="rollout", horizon=2)
        self.assertAlmostEqual(self.score(module).item(), 59 / 3, places=5)

    def test_validation_requires_an_input_target_pair(self):
        """This test aims to verify that rollout validation rejects malformed batches.

        Test ID: RV02a
        Given: None, an empty list or a tuple containing only inputs.
        When: Call validation_step with a model that must not run.
        Expect: ValueError names the pair and no forward executes.
        Why: Missing targets must fail before numerical evaluation.
        """
        module = self.module()
        for batch in (None, [], (self.inputs,)):
            with self.subTest(batch=type(batch)), patch.object(module.model, "forward") as forward:
                with self.assertRaisesRegex(ValueError, "batch"):
                    module.validation_step(batch, 0)
                forward.assert_not_called()

    def test_validation_requires_a_target_time_axis(self):
        """This test aims to verify that rollout validation rejects single-frame targets.

        Test ID: RV02b
        Given: BCHW targets where a three-step sequence is configured.
        When: Call validation_step with a model that must not run.
        Expect: ValueError describes the five-axis target shape before forward.
        Why: A spatial axis must not be interpreted as forecast time.
        """
        module = self.module()
        with patch.object(module.model, "forward") as forward:
            with self.assertRaisesRegex(ValueError, "targets must have"):
                self.score(module, self.targets[:, 0])
            forward.assert_not_called()

    def test_validation_rejects_a_changed_horizon_before_forward(self):
        """This test aims to verify that rollout validation rejects an unexpected horizon.

        Test ID: RV02c
        Given: Two target frames with validation_horizon three.
        When: Call validation_step with a model that must not run.
        Expect: ValueError names the validation configuration before forward.
        Why: Validation scores at different horizons must not be mixed across epochs.
        """
        module = self.module()
        with patch.object(module.model, "forward") as forward:
            with self.assertRaisesRegex(ValueError, "validation configuration"):
                self.score(module, self.targets[:, :2])
            forward.assert_not_called()

    def test_validation_checks_all_future_values_before_forward(self):
        """This test aims to verify that rollout validation checks even its final target frame.

        Test ID: RV02d
        Given: A NaN only in the third target frame.
        When: Call validation_step with a model that must not run.
        Expect: ValueError identifies nonfinite targets before any forward.
        Why: A partly evaluated invalid trajectory must not contaminate epoch metrics.
        """
        targets = self.targets.clone()
        targets[:, -1] = float("nan")
        module = self.module()
        with patch.object(module.model, "forward") as forward:
            with self.assertRaisesRegex(ValueError, "targets.*finite"):
                self.score(module, targets)
            forward.assert_not_called()

    def test_validation_means_the_configured_task_loss_per_frame(self):
        """This test aims to verify that validation averages each configured task loss over time.

        Test ID: RV03a
        Given: Recursive predictions two, four and eight against targets one, two and four.
        When: Validate with MSE, MAE and relative L2.
        Expect: Scores seven, seven thirds and one respectively within float32 rounding.
        Why: Relative L2 must use each frame's norm, not a whole-trajectory denominator.
        """
        targets = torch.tensor([1., 2., 4.]).reshape_as(self.targets)
        for loss, expected in (("mse", 7), ("mae", 7 / 3), ("relative_l2", 1)):
            with self.subTest(loss=loss):
                self.assertAlmostEqual(self.score(self.module(loss=loss), targets).item(), expected, places=6)

    def test_future_truth_never_enters_validation_history(self):
        """This test aims to verify that validation feeds predictions back independently of targets.

        Test ID: RV03b
        Given: Initial one, a doubling model and target sequences filled with 100 or 200.
        When: Record each model input during validation for both sequences.
        Expect: Inputs are one, two and four in both runs.
        Why: Teacher forcing would conceal accumulated forecast errors and leak future truth.
        """
        module = self.module()
        for value in (100, 200):
            inputs = []
            def record_input(model, args):
                inputs.append(args[0].clone())
            handle = module.model.register_forward_pre_hook(record_input)
            try:
                self.score(module, torch.full_like(self.targets, value))
            finally:
                handle.remove()
            with self.subTest(value=value):
                self.assertEqual([item.item() for item in inputs], [1, 2, 4])

    def test_validation_builds_no_gradient_graph(self):
        """This test aims to verify that direct validation disables gradient recording.

        Test ID: RV03c
        Given: Trainable parameters and initial history requiring gradients.
        When: Call validation_step while the surrounding context enables gradients.
        Expect: All model calls run without gradients and the returned loss has no graph.
        Why: Recursive validation must not retain an entire training-sized computation graph.
        """
        self.inputs.requires_grad_(True)
        module = self.module()
        enabled = []
        handle = module.model.register_forward_pre_hook(
            lambda model, args: enabled.append(torch.is_grad_enabled())
        )
        try:
            loss = self.score(module)
        finally:
            handle.remove()
        self.assertEqual(enabled, [False, False, False])
        self.assertFalse(loss.requires_grad)
        self.assertIsNone(loss.grad_fn)

    def test_validation_preserves_parameters_and_existing_gradients(self):
        """This test aims to verify that validation leaves weights and existing gradients untouched.

        Test ID: RV03d
        Given: A doubling parameter with an existing gradient of seven.
        When: Score a three-step validation rollout.
        Expect: The parameter remains two and its gradient remains seven exactly.
        Why: Validation must not perform an optimizer step or accumulate training gradients.
        """
        module = self.module()
        module.model.weight.grad = torch.tensor(7.)
        self.score(module)
        self.assertEqual(module.model.weight.item(), 2)
        self.assertEqual(module.model.weight.grad.item(), 7)

    def test_validation_logs_the_mean_and_explicit_rollout_metric(self):
        """This test aims to verify that rollout validation logs its mean with trajectory weighting.

        Test ID: RV03e
        Given: Two trajectories with doubling forecasts and three future frames.
        When: Capture validation_step logging calls.
        Expect: val_loss and val_rollout_loss equal 59/3 and both request batch_size two with distributed epoch reduction.
        Why: Checkpoint selection must see the same declared score as the rollout diagnostic.
        """
        module = self.module()
        with patch.object(module, "log") as log:
            module.validation_step((self.inputs.repeat(2, 1, 1, 1), self.targets.repeat(2, 1, 1, 1, 1)), 0)
        calls = {call.args[0]: call for call in log.call_args_list}
        for name in ("val_loss", "val_rollout_loss"):
            with self.subTest(metric=name):
                self.assertAlmostEqual(calls[name].args[1].item(), 59 / 3, places=5)
                self.assertEqual(calls[name].kwargs, {
                    "on_step": False, "on_epoch": True, "sync_dist": True, "batch_size": 2,
                })

    def test_transport_components_are_time_means(self):
        """This test aims to verify that validation reports each transport term as a time mean.

        Test ID: RV03f
        Given: Two doubling steps from one against zero, warped=3*input and two velocity components=4*input.
        When: Validate LFNO with alignment weight 0.2 and velocity weight 0.001.
        Expect: Task mean ten, alignment mean22.5 and velocity mean40.
        Why: Auxiliary diagnostics must use the same temporal scale as validation loss.
        """
        module = OperatorModule(small_operator("lfno"), alignment_weight=0.2,
                                velocity_weight=0.001, validation_mode="rollout", validation_horizon=2)
        def forward(inputs, *, return_aux):
            return 2 * inputs, {"warped": 3 * inputs,
                                "velocities": (4 * inputs).unsqueeze(1).expand(-1, 1, 2, -1, -1)}
        with patch.object(module.model, "forward", side_effect=forward), patch.object(module, "log") as log:
            module.validation_step((self.inputs, torch.zeros_like(self.targets[:, :2])), 0)
        terms = {call.args[0]: call.args[1].item() for call in log.call_args_list}
        self.assertEqual(terms["val_task_loss"], 10)
        self.assertEqual(terms["val_alignment_loss"], 22.5)
        self.assertEqual(terms["val_velocity_penalty"], 40)

    def test_validation_total_preserves_transport_coefficients(self):
        """This test aims to verify that validation retains explicit transport weights in its total.

        Test ID: RV03g
        Given: Task mean ten, alignment mean22.5, velocity mean40 and weights 0.2 and 0.001.
        When: Score the two-step LFNO validation rollout.
        Expect: Mean total equals 10 + 0.2*22.5 + 0.001*40 =14.54 within float32 rounding.
        Why: Changing from one-step to rollout must not silently drop or rescale penalties.
        """
        module = OperatorModule(small_operator("lfno"), alignment_weight=0.2,
                                velocity_weight=0.001, validation_mode="rollout", validation_horizon=2)
        def forward(inputs, *, return_aux):
            return 2 * inputs, {"warped": 3 * inputs,
                                "velocities": (4 * inputs).unsqueeze(1).expand(-1, 1, 2, -1, -1)}
        with patch.object(module.model, "forward", side_effect=forward):
            loss = self.score(module, torch.zeros_like(self.targets[:, :2]))
        self.assertAlmostEqual(loss.item(), 14.54, places=5)

    def test_rollout_score_can_reverse_one_step_model_ranking(self):
        """This test aims to verify that validation ranks recursive accuracy rather than teacher-forced accuracy.

        Test ID: RV04a
        Given: Targets one; model A predicts 2*x-0.9 and model B always predicts1.2.
        When: Compare their one-step and three-step validation scores.
        Expect: A wins one-step (0.01 versus0.04); B wins rollout (0.04 versus59/300).
        Why: A model with accumulating errors must not win using deceptively low teacher-forced error.
        """
        models = (AffineForecast(2, -0.9), AffineForecast(0, 1.2))
        one_step = []
        rollout = []
        for model in models:
            one_step.append(self.score(OperatorModule(model), self.targets[:, 0]).item())
            rollout.append(self.score(OperatorModule(model, validation_mode="rollout", validation_horizon=3)).item())
        self.assertLess(one_step[0], one_step[1])
        self.assertLess(rollout[1], rollout[0])
        self.assertAlmostEqual(rollout[0], 59 / 300, places=6)
        self.assertAlmostEqual(rollout[1], 0.04, places=6)

    def test_epoch_validation_weights_unequal_trajectory_batches(self):
        """This test aims to verify that Lightning weights validation by trajectories across unequal batches.

        Test ID: RV04b
        Given: Three constant forecasts one, one and three against zero, two steps each, batches of two and one.
        When: Run a real CPU validation epoch with an identity model.
        Expect: val_loss is (1+1+9)/3 within float32 rounding.
        Why: The short final batch must not carry the same weight as the larger batch.
        """
        inputs = torch.tensor([1., 1., 3.]).reshape(3, 1, 1, 1)
        targets = torch.zeros(3, 2, 1, 1, 1)
        module = OperatorModule(LearnedScale(), validation_mode="rollout", validation_horizon=2)
        with tempfile.TemporaryDirectory() as root:
            trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                                 enable_checkpointing=False, enable_progress_bar=False,
                                 enable_model_summary=False, default_root_dir=root)
            result, = trainer.validate(module, DataLoader(TensorDataset(inputs, targets), batch_size=2), verbose=False)
        self.assertAlmostEqual(result["val_loss"], 11 / 3, places=6)

    def test_checkpoint_saves_validation_protocol(self):
        """This test aims to verify that checkpoints preserve the validation mode and forecast horizon.

        Test ID: RV05a
        Given: Rollout validation configured for three steps.
        When: Save checkpoint metadata and mutate the live hyperparameters.
        Expect: The saved independent configuration retains rollout and three.
        Why: Later selection and continuation need the protocol that produced the saved score.
        """
        module = self.module()
        saved = {}
        module.on_save_checkpoint(saved)
        module.hparams.validation_mode = "one_step"
        module.hparams.validation_horizon = None
        self.assertEqual(saved["training_configuration"]["validation_mode"], "rollout")
        self.assertEqual(saved["training_configuration"]["validation_horizon"], 3)

    def test_validation_mean_does_not_overflow_a_temporary_sum(self):
        """This test aims to verify that validation divides before narrowing a temporal sum to float32.

        Test ID: RV04c
        Given: Four identity forecasts near 1e19 against zero, each with finite MSE near 1e38.
        When: Validate the four-frame sequence.
        Expect: A finite mean near 1e38 within float32 roundoff, despite a sum exceeding float32 range.
        Why: A finite requested validation score must not fail because an unused sum overflows.
        """
        module = OperatorModule(LearnedScale(), validation_mode="rollout", validation_horizon=4)
        inputs = torch.full_like(self.inputs, 1e19)
        with patch.object(module, "log"):
            loss = module.validation_step((inputs, torch.zeros(1, 4, 1, 1, 1)), 0)
        torch.testing.assert_close(loss, torch.tensor(1e38), rtol=2e-7, atol=0)

    def test_rollout_objective_mean_preserves_feedback_gradients(self):
        """This test aims to verify that mean reduction preserves differentiable predicted feedback.

        Test ID: RV04d
        Given: Scalar a=2, initial one and three zero targets, with objective (a^2+a^4+a^6)/3.
        When: Backpropagate rollout_objective with reduction mean.
        Expect: The scalar gradient is (2a+4a^3+6a^5)/3 =76 exactly.
        Why: Sharing validation's reduction must not detach the reusable rollout computation.
        """
        module = self.module()
        _, terms = module.rollout_objective(self.inputs, torch.zeros_like(self.targets), reduction="mean")
        terms["loss"].backward()
        self.assertEqual(module.model.weight.grad.item(), 76)

    def test_rollout_objective_rejects_unknown_reductions(self):
        """This test aims to verify that rollout_objective rejects ambiguous temporal reductions.

        Test ID: RV04e
        Given: Reduction None, True, final or a list and a model that must not run.
        When: Evaluate a rollout with each unsupported reduction.
        Expect: ValueError names reduction before any forward.
        Why: Ignoring a reduction would silently change the scale or meaning of the loss.
        """
        module = self.module()
        for reduction in (None, True, "final", []):
            with self.subTest(reduction=reduction), patch.object(module.model, "forward") as forward:
                with self.assertRaisesRegex(ValueError, "reduction"):
                    module.rollout_objective(self.inputs, self.targets, reduction=reduction)
                forward.assert_not_called()

    def test_checkpoint_rejects_a_changed_validation_mode(self):
        """This test aims to verify that checkpoint loading rejects a changed validation mode.

        Test ID: RV05b
        Given: A saved rollout configuration with its validation_mode changed to one_step.
        When: Load metadata into the original rollout adapter.
        Expect: ValueError names validation_mode.
        Why: Resume must not mix incomparable scores from different validation tasks.
        """
        module = self.module()
        saved = deepcopy(dict(version=1, **module.hparams))
        saved["validation_mode"] = "one_step"
        with self.assertRaisesRegex(ValueError, "validation_mode"):
            module.on_load_checkpoint({"training_configuration": saved})

    def test_checkpoint_rejects_a_changed_validation_horizon(self):
        """This test aims to verify that checkpoint loading rejects a changed validation horizon.

        Test ID: RV05c
        Given: A saved rollout configuration declaring two steps instead of three.
        When: Load metadata into the three-step validation adapter.
        Expect: ValueError names validation_horizon.
        Why: Changing the forecast duration invalidates the saved best-score comparison.
        """
        module = self.module()
        saved = deepcopy(dict(version=1, **module.hparams))
        saved["validation_horizon"] = 2
        with self.assertRaisesRegex(ValueError, "validation_horizon"):
            module.on_load_checkpoint({"training_configuration": saved})


if __name__ == "__main__":
    unittest.main()
