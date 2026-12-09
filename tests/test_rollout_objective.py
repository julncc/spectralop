"""Check autoregressive frame ordering, loss sums and uninterrupted gradients."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.unet import with_unet
from spectralop.training import OperatorModule
from test_training import LearnedScale, PrescribedOutput, small_operator
from test_transport_training import activate_predictor


_MODEL_CASES = (
    ("fno", None), ("sno", None), ("lsno", None), ("lfno", None),
    ("fno", "u"), ("lsno", "iu"),
)


def rollout_module(kind, variant):
    """Build one small operator with nonzero transport diagnostics where present."""
    model = small_operator(kind)
    if variant:
        settings = {"iterations": 2} if variant == "iu" else {}
        model = with_unet(
            model, variant=variant, unet_channels=2, unet_levels=1, **settings,
        )
    weights = {}
    if kind in ("lsno", "lfno"):
        activate_predictor(model)
        weights = {"alignment_weight": 0.2, "velocity_weight": 0.001}
    return OperatorModule(model, **weights)


class LatestFrame(nn.Module):
    """Predict from the final frame while retaining a trainable scalar."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, inputs):
        return self.weight * inputs[:, -self.channels:]


class DropoutScale(LearnedScale):
    """Exercise stochastic recomputation without another model dependency."""

    def forward(self, inputs):
        return nn.functional.dropout(inputs * self.weight, p=0.25, training=self.training)


class RolloutTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)
        self.inputs = torch.ones(1, 1, 1, 1)
        self.targets = torch.zeros(1, 3, 1, 1, 1)
        self.module = OperatorModule(LearnedScale(2))

    def assert_rejected_before_forward(self, inputs, targets, error, label):
        with (
            patch.object(self.module.model, "forward") as forward,
            self.assertRaisesRegex(error, label),
        ):
            self.module.rollout_objective(inputs, targets)
        forward.assert_not_called()

    def transport_terms(self):
        module = OperatorModule(
            small_operator("lfno"), alignment_weight=0.2, velocity_weight=0.001,
        )

        def forward(inputs, *, return_aux):
            velocities = (4 * inputs).unsqueeze(1).expand(-1, 1, 2, -1, -1)
            return 2 * inputs, {"warped": 3 * inputs, "velocities": velocities}

        with patch.object(module.model, "forward", side_effect=forward):
            return module.rollout_objective(
                self.inputs, self.targets[:, :2], checkpoint_steps=False,
            )[1]

    def assert_parameter_gradients_equal(self, first, second):
        first_parameters = dict(first.named_parameters())
        second_parameters = dict(second.named_parameters())
        self.assertEqual(first_parameters.keys(), second_parameters.keys())
        for name, parameter in first_parameters.items():
            actual = parameter.grad
            expected = second_parameters[name].grad
            if actual is None or expected is None:
                self.assertIs(actual, expected, name)
            else:
                self.assertTrue(torch.isfinite(actual).all(), name)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


class RolloutValidationTests(RolloutTestCase):
    def test_inputs_must_be_tensors(self):
        """This test aims to verify that rollout_objective rejects nontensor histories.

        Test ID: RLO01a
        Given: A list, scalar or None instead of the initial history tensor.
        When: Evaluate a rollout with valid targets.
        Expect: TypeError names inputs before the model runs.
        Why: Implicit conversions would hide unsupported data preparation.
        """
        for value in (None, 1, [[1]]):
            with self.subTest(value=value):
                self.assert_rejected_before_forward(value, self.targets, TypeError, "inputs")

    def test_targets_must_be_tensors(self):
        """This test aims to verify that rollout_objective rejects nontensor future frames.

        Test ID: RLO01b
        Given: A list, scalar or None instead of the target sequence tensor.
        When: Evaluate a rollout with a valid history.
        Expect: TypeError names targets before the model runs.
        Why: Future-frame axes must be declared explicitly by the caller.
        """
        for value in (None, 1, [[1]]):
            with self.subTest(value=value):
                self.assert_rejected_before_forward(self.inputs, value, TypeError, "targets")

    def test_input_shape_requires_nonempty_bchw(self):
        """This test aims to verify that rollout_objective requires nonempty BCHW histories.

        Test ID: RLO01c
        Given: Rank-three or rank-five inputs, or a zero-length BCHW axis.
        When: Evaluate each rollout.
        Expect: ValueError names inputs before the model runs.
        Why: A misread history axis changes which frames are fed back.
        """
        shapes = [(1, 1, 1), (1, 1, 1, 1, 1)]
        shapes += [tuple(0 if index == axis else 1 for index in range(4)) for axis in range(4)]
        for shape in shapes:
            with self.subTest(shape=shape):
                self.assert_rejected_before_forward(torch.empty(shape), self.targets, ValueError, "inputs")

    def test_target_shape_requires_nonempty_btchw(self):
        """This test aims to verify that rollout_objective requires nonempty BTCHW targets.

        Test ID: RLO01d
        Given: Rank-four or rank-six targets, or a zero-length BTCHW axis.
        When: Evaluate each rollout.
        Expect: ValueError names targets before the model runs.
        Why: An empty horizon or ambiguous frame axis cannot define a rollout objective.
        """
        shapes = [(1, 1, 1, 1), (1, 1, 1, 1, 1, 1)]
        shapes += [tuple(0 if index == axis else 1 for index in range(5)) for axis in range(5)]
        for shape in shapes:
            with self.subTest(shape=shape):
                self.assert_rejected_before_forward(self.inputs, torch.empty(shape), ValueError, "targets")

    def test_input_dtype_must_be_float32(self):
        """This test aims to verify that rollout_objective refuses unsupported history precision.

        Test ID: RLO01e
        Given: Float64, float16, integer or complex initial histories.
        When: Evaluate the rollout.
        Expect: TypeError names the inputs float32 requirement before model execution.
        Why: Silent casts would conceal a mismatch with the training precision contract.
        """
        for dtype in (torch.float64, torch.float16, torch.int64, torch.complex64):
            with self.subTest(dtype=dtype):
                self.assert_rejected_before_forward(self.inputs.to(dtype), self.targets, TypeError, "inputs.*float32")

    def test_target_dtype_must_be_float32(self):
        """This test aims to verify that rollout_objective refuses unsupported target precision.

        Test ID: RLO01f
        Given: Float64, float16, integer or complex future frames.
        When: Evaluate the rollout.
        Expect: TypeError names the targets float32 requirement before model execution.
        Why: The objective must not silently reinterpret saved target values.
        """
        for dtype in (torch.float64, torch.float16, torch.int64, torch.complex64):
            with self.subTest(dtype=dtype):
                self.assert_rejected_before_forward(self.inputs, self.targets.to(dtype), TypeError, "targets.*float32")

    def test_batch_sizes_must_agree(self):
        """This test aims to verify that rollout_objective rejects mismatched example counts.

        Test ID: RLO01g
        Given: One history and targets for two examples.
        When: Evaluate the rollout.
        Expect: ValueError names the batch mismatch before the model runs.
        Why: Broadcasting cannot establish which trajectory a future frame belongs to.
        """
        self.assert_rejected_before_forward(self.inputs, self.targets.expand(2, -1, -1, -1, -1), ValueError, "batch")

    def test_spatial_grids_must_agree(self):
        """This test aims to verify that rollout_objective rejects mismatched spatial grids.

        Test ID: RLO01h
        Given: A one-by-one history and targets with height or width two.
        When: Evaluate the rollout.
        Expect: ValueError identifies spatial shape before model execution.
        Why: A prediction must fit the existing history without implicit resampling.
        """
        for shape in ((1, 3, 1, 2, 1), (1, 3, 1, 1, 2)):
            with self.subTest(shape=shape):
                self.assert_rejected_before_forward(self.inputs, torch.zeros(shape), ValueError, "spatial")

    def test_input_channels_must_hold_complete_frames(self):
        """This test aims to verify that rollout_objective rejects incomplete packed frames.

        Test ID: RLO01i
        Given: Three packed input channels and two target channels per frame.
        When: Evaluate the rollout.
        Expect: ValueError identifies the incompatible channel counts before model execution.
        Why: Dropping one frame must remove exactly its complete physical-channel block.
        """
        self.assert_rejected_before_forward(torch.ones(1, 3, 1, 1), torch.zeros(1, 3, 2, 1, 1), ValueError, "channel")

    def test_devices_must_agree_before_values_are_read(self):
        """This test aims to verify that rollout_objective rejects targets on another device.

        Test ID: RLO01j
        Given: A CPU history and a shape-valid meta target tensor.
        When: Evaluate the rollout.
        Expect: ValueError identifies the device mismatch before attempting tensor arithmetic.
        Why: Metadata-only values expose an incorrect order of validation checks.
        """
        self.assert_rejected_before_forward(self.inputs, self.targets.to("meta"), ValueError, "device")

    def test_initial_values_must_be_finite(self):
        """This test aims to verify that rollout_objective rejects nonfinite initial values.

        Test ID: RLO01k
        Given: A history containing NaN or either infinity.
        When: Evaluate the rollout.
        Expect: ValueError names finite inputs before the model runs.
        Why: Invalid observed values must not enter any recurrent model call.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.assert_rejected_before_forward(torch.full_like(self.inputs, value), self.targets, ValueError, "inputs.*finite")

    def test_every_future_target_is_checked_before_forward(self):
        """This test aims to verify that rollout_objective checks late targets before predicting.

        Test ID: RLO01l
        Given: Valid targets except NaN or infinity in the final future frame.
        When: Evaluate the rollout.
        Expect: ValueError names finite targets and no model call occurs.
        Why: A malformed sequence must not partially execute before its error is discovered.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            targets = self.targets.clone()
            targets[:, -1] = value
            with self.subTest(value=value):
                self.assert_rejected_before_forward(self.inputs, targets, ValueError, "targets.*finite")

    def test_checkpoint_switch_requires_a_boolean(self):
        """This test aims to verify that rollout_objective requires an explicit checkpoint boolean.

        Test ID: RLO01m
        Given: checkpoint_steps set to None, an integer or a string.
        When: Evaluate the rollout.
        Expect: TypeError identifies checkpoint_steps before model execution.
        Why: Truthiness must not silently change the memory and recomputation policy.
        """
        for value in (None, 0, 1, "true"):
            with (
                self.subTest(value=value),
                patch.object(self.module.model, "forward") as forward,
                self.assertRaisesRegex(TypeError, "checkpoint_steps"),
            ):
                self.module.rollout_objective(self.inputs, self.targets, checkpoint_steps=value)
            forward.assert_not_called()

    def test_invalid_prediction_shapes_are_rejected(self):
        """This test aims to verify that rollout_objective rejects incorrectly shaped predictions.

        Test ID: RLO01n
        Given: A model returns two output channels for a one-channel future frame.
        When: Evaluate the rollout.
        Expect: ValueError identifies prediction shape instead of appending it to history.
        Why: Future windows must retain the same physical-channel layout.
        """
        module = OperatorModule(PrescribedOutput(torch.ones(1, 2, 1, 1)))
        with self.assertRaisesRegex(ValueError, "prediction shape"):
            module.rollout_objective(self.inputs, self.targets)

    def test_nonfinite_predictions_are_rejected(self):
        """This test aims to verify that rollout_objective rejects nonfinite model predictions.

        Test ID: RLO01o
        Given: A model emits NaN or infinity with otherwise valid output shape.
        When: Evaluate the rollout.
        Expect: ValueError identifies finite predictions before feedback can continue.
        Why: An invalid predicted frame must not corrupt subsequent histories silently.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            module = OperatorModule(PrescribedOutput(torch.full_like(self.inputs, value)))
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "prediction.*finite"):
                module.rollout_objective(self.inputs, self.targets)

    def test_temporal_loss_sum_must_fit_float32(self):
        """This test aims to verify that rollout_objective rejects overflow in the time sum.

        Test ID: RLO01p
        Given: Three individually finite MAE losses of 2e38 from an identity recurrence.
        When: Sum the future-frame losses.
        Expect: ValueError reports a nonfinite sum instead of returning infinity.
        Why: Finite individual losses do not guarantee a representable training objective.
        """
        module = OperatorModule(LearnedScale(1), loss="mae")
        with self.assertRaisesRegex(ValueError, "finite"):
            module.rollout_objective(torch.full_like(self.inputs, 2e38), self.targets)


class RolloutMeaningTests(RolloutTestCase):
    def test_predictions_feed_back_one_frame_at_a_time(self):
        """This test aims to verify that rollout_objective returns recursively predicted frames.

        Test ID: RLO02a
        Given: The recurrence next=2*current, initial value one and horizon three.
        When: Evaluate the rollout.
        Expect: BTCHW predictions contain exactly 2, 4 and 8.
        Why: Independent predictions from the original input would all equal two.
        """
        prediction, _ = self.module.rollout_objective(self.inputs, self.targets)
        torch.testing.assert_close(prediction, torch.tensor([2, 4, 8.0]).reshape_as(self.targets), rtol=0, atol=0)

    def test_task_loss_is_a_sum_over_forecast_frames(self):
        """This test aims to verify that rollout_objective sums the per-frame supervised losses.

        Test ID: RLO02b
        Given: Predictions 2, 4 and 8 against three zero targets with MSE.
        When: Evaluate the rollout objective.
        Expect: Both loss and task_loss equal 4+16+64=84, not 28.
        Why: Averaging over forecast length changes the specified optimization scale.
        """
        _, terms = self.module.rollout_objective(self.inputs, self.targets)
        self.assertEqual(terms["task_loss"].item(), 84)
        self.assertEqual(terms["loss"].item(), 84)

    def test_relative_l2_is_normalized_separately_per_frame(self):
        """This test aims to verify that rollout_objective keeps each frame's relative-L2 denominator.

        Test ID: RLO02c
        Given: Predictions 2 and 4 against targets 1 and 4 from a scalar recurrence.
        When: Evaluate a relative-L2 rollout.
        Expect: Task loss is abs(2-1)/1+abs(4-4)/4=1.
        Why: Flattening time into a single norm would incorrectly produce 1/sqrt(17).
        """
        module = OperatorModule(LearnedScale(2), loss="relative_l2")
        targets = torch.tensor([1, 4.0]).reshape(1, 2, 1, 1, 1)
        _, terms = module.rollout_objective(self.inputs, targets)
        self.assertEqual(terms["task_loss"].item(), 1)

    def test_history_shift_preserves_frame_and_channel_order(self):
        """This test aims to verify that rollout_objective shifts whole multichannel frames.

        Test ID: RLO02d
        Given: Three two-channel frames packed as (1,10,2,20,3,30).
        When: Predict three times, doubling the latest two-channel frame each time.
        Expect: Successive inputs are (1,10,2,20,3,30), (2,20,3,30,6,60), (3,30,6,60,12,120).
        Why: Dropping one scalar channel or changing packing order mixes physical fields and times.
        """
        module = OperatorModule(LatestFrame(2))
        inputs = torch.tensor([1, 10, 2, 20, 3, 30.0]).reshape(1, 6, 1, 1)
        seen = []
        hook = module.model.register_forward_pre_hook(lambda model, args: seen.append(args[0].detach().clone()))
        try:
            module.rollout_objective(inputs, torch.zeros(1, 3, 2, 1, 1), checkpoint_steps=False)
        finally:
            hook.remove()
        expected = [[1, 10, 2, 20, 3, 30], [2, 20, 3, 30, 6, 60], [3, 30, 6, 60, 12, 120]]
        self.assertEqual(len(seen), 3)
        for actual, values in zip(seen, expected):
            torch.testing.assert_close(actual, torch.tensor(values, dtype=torch.float32).reshape_as(inputs), rtol=0, atol=0)

    def test_future_targets_do_not_enter_prediction_history(self):
        """This test aims to verify that rollout_objective never feeds future targets to the model.

        Test ID: RLO02e
        Given: The same initial history with all-zero or all-100 future targets.
        When: Evaluate both rollouts with an identical deterministic model.
        Expect: Every predicted frame is exactly identical.
        Why: Teacher forcing would leak future observations into later forecast inputs.
        """
        first, _ = self.module.rollout_objective(self.inputs, self.targets)
        second, _ = self.module.rollout_objective(self.inputs, self.targets + 100)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_alignment_term_is_summed_over_time(self):
        """This test aims to verify that rollout_objective sums raw alignment errors.

        Test ID: RLO02f
        Given: Predicted states double and warped states triple inputs one then two.
        When: Compare warped values 3 and 6 with zero targets over two steps.
        Expect: alignment_loss is 9+36=45 without coefficient scaling.
        Why: The logged component must retain its raw value across the whole rollout.
        """
        self.assertEqual(self.transport_terms()["alignment_loss"].item(), 45)

    def test_velocity_term_is_summed_over_time(self):
        """This test aims to verify that rollout_objective sums raw stream velocity penalties.

        Test ID: RLO02g
        Given: One stream has both velocity components equal to 4 then 8.
        When: Evaluate its two-step rollout.
        Expect: velocity_penalty is 16+64=80 without coefficient scaling.
        Why: Averaging time or vector components a second time would change regularization.
        """
        self.assertEqual(self.transport_terms()["velocity_penalty"].item(), 80)

    def test_transport_coefficients_weight_each_step_once(self):
        """This test aims to verify that rollout_objective applies declared transport coefficients once.

        Test ID: RLO02h
        Given: Two-step task=20, alignment=45 and velocity=80 with weights 0.2 and 0.001.
        When: Evaluate the combined rollout objective.
        Expect: loss is 20+0.2*45+0.001*80=29.08 within float32 rounding.
        Why: Raw component reporting must not accidentally apply coefficients twice.
        """
        self.assertAlmostEqual(self.transport_terms()["loss"].item(), 29.08, places=5)

    def test_disabled_transport_terms_return_zero(self):
        """This test aims to verify that rollout_objective reports zero for disabled transport terms.

        Test ID: RLO02i
        Given: A scalar model with no transport diagnostics and both weights zero.
        When: Evaluate three forecast frames.
        Expect: alignment_loss and velocity_penalty are exactly zero float32 scalars.
        Why: Disabled penalties must not require unavailable auxiliary outputs.
        """
        _, terms = self.module.rollout_objective(self.inputs, self.targets)
        for name in ("alignment_loss", "velocity_penalty"):
            self.assertEqual(terms[name].shape, torch.Size([]))
            self.assertEqual(terms[name].dtype, torch.float32)
            self.assertEqual(terms[name].item(), 0)

    def test_rollout_does_not_mutate_caller_tensors(self):
        """This test aims to verify that rollout_objective preserves caller-owned tensor values.

        Test ID: RLO02j
        Given: Initial history and target tensors retained by the caller.
        When: Evaluate the rollout and then backpropagate its objective.
        Expect: Both supplied tensors remain exactly equal to their saved values.
        Why: Sliding the history must not overwrite scientific observations or future labels.
        """
        inputs, targets = self.inputs.clone(), self.targets.clone()
        _, terms = self.module.rollout_objective(self.inputs, self.targets)
        terms["loss"].backward()
        torch.testing.assert_close(self.inputs, inputs, rtol=0, atol=0)
        torch.testing.assert_close(self.targets, targets, rtol=0, atol=0)

    def test_rollout_does_not_change_model_mode(self):
        """This test aims to verify that rollout_objective preserves training or evaluation mode.

        Test ID: RLO02k
        Given: The adapter and model explicitly placed in training or evaluation mode.
        When: Evaluate the rollout.
        Expect: Every module retains its original mode.
        Why: Loss evaluation must not silently change dropout or other model behavior.
        """
        for training in (True, False):
            self.module.train(training)
            with self.subTest(training=training):
                self.module.rollout_objective(self.inputs, self.targets)
                self.assertTrue(all(item.training == training for item in self.module.modules()))

    def test_rollout_does_not_run_backward_or_update_parameters(self):
        """This test aims to verify that rollout_objective only constructs the differentiable objective.

        Test ID: RLO02l
        Given: A scalar model with no accumulated parameter gradient.
        When: Evaluate the rollout without calling backward.
        Expect: Its weight remains two and its gradient remains None.
        Why: Lightning must retain sole control of accumulation and optimizer updates.
        """
        self.module.rollout_objective(self.inputs, self.targets)
        self.assertEqual(self.module.model.weight.item(), 2)
        self.assertIsNone(self.module.model.weight.grad)


class RolloutGradientTests(RolloutTestCase):
    def test_parameter_gradient_reaches_every_feedback_step(self):
        """This test aims to verify that rollout_objective differentiates through earlier predictions.

        Test ID: RLO03a
        Given: x0=1, prediction recurrence x_next=a*x and a=2 against three zero targets.
        When: Backpropagate the summed MSE a^2+a^4+a^6.
        Expect: Parameter gradient 2a+4a^3+6a^5=228 exactly.
        Why: Detaching feedback would remove the indirect dependence of later frames on a.
        """
        _, terms = self.module.rollout_objective(self.inputs, self.targets)
        terms["loss"].backward()
        self.assertEqual(self.module.model.weight.grad.item(), 228)

    def test_input_gradient_reaches_the_initial_history(self):
        """This test aims to verify that rollout_objective retains the initial history's derivative.

        Test ID: RLO03b
        Given: Initial scalar x=1 requires gradients and recurrence multiplies by two.
        When: Backpropagate x^2*(4+16+64).
        Expect: The initial-input gradient is 168 exactly.
        Why: Repacking or checkpointing must not detach the observed context from the graph.
        """
        self.inputs.requires_grad_()
        _, terms = self.module.rollout_objective(self.inputs, self.targets)
        terms["loss"].backward()
        self.assertEqual(self.inputs.grad.item(), 168)

    def test_one_step_matches_existing_loss_terms(self):
        """This test aims to verify that a one-frame rollout preserves the existing objective values.

        Test ID: RLO03c
        Given: An LFNO with active transport and both nonzero penalty weights.
        When: Compare horizon-one rollout with the ordinary prediction-and-loss calculation.
        Expect: Predictions and all four component scalars agree exactly.
        Why: Adding a temporal loop must not change the existing per-frame mathematical objective.
        """
        model = small_operator("lfno")
        activate_predictor(model)
        module = OperatorModule(model, alignment_weight=0.2, velocity_weight=0.001)
        inputs, targets = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
        expected, expected_terms = module._prediction_and_loss_terms(inputs, targets)
        actual, actual_terms = module.rollout_objective(inputs, targets.unsqueeze(1))
        torch.testing.assert_close(actual[:, 0], expected, rtol=0, atol=0)
        self.assertEqual(actual_terms.keys(), expected_terms.keys())
        for name in expected_terms:
            torch.testing.assert_close(actual_terms[name], expected_terms[name], rtol=0, atol=0)

    def test_one_step_matches_existing_parameter_gradients(self):
        """This test aims to verify that a one-frame rollout preserves existing parameter gradients.

        Test ID: RLO03d
        Given: Identical LFNO models with active transport and weights 0.2 and 0.001.
        When: Differentiate the ordinary objective and the horizon-one rollout separately.
        Expect: Every corresponding parameter gradient agrees within float32 rounding.
        Why: Numerical loss agreement alone does not establish an equivalent learning signal.
        """
        model = small_operator("lfno")
        activate_predictor(model)
        first = OperatorModule(model, alignment_weight=0.2, velocity_weight=0.001)
        second = deepcopy(first)
        inputs, targets = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
        first._prediction_and_loss_terms(inputs, targets)[1]["loss"].backward()
        second.rollout_objective(inputs, targets.unsqueeze(1))[1]["loss"].backward()
        self.assert_parameter_gradients_equal(first, second)

    def test_checkpointing_preserves_real_model_predictions(self):
        """This test aims to verify that activation checkpointing preserves actual operator predictions.

        Test ID: RLO03e
        Given: Identical FNO, SNO, LSNO and LFNO models, including representative U and IU variants.
        When: Forecast three frames with and without per-step checkpointing.
        Expect: Every returned prediction and objective scalar agrees exactly.
        Why: The memory-saving execution path must implement the same autoregressive model.
        """
        for kind, variant in _MODEL_CASES:
            with self.subTest(kind=kind, variant=variant):
                module = rollout_module(kind, variant)
                inputs, targets = torch.randn(1, 1, 8, 8), torch.randn(1, 3, 1, 8, 8)
                expected, expected_terms = module.rollout_objective(inputs, targets, checkpoint_steps=False)
                actual, actual_terms = module.rollout_objective(inputs, targets)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name in expected_terms:
                    torch.testing.assert_close(actual_terms[name], expected_terms[name], rtol=0, atol=0)

    def test_checkpointing_preserves_real_model_parameter_gradients(self):
        """This test aims to verify that checkpoint recomputation preserves actual operator gradients.

        Test ID: RLO03f
        Given: Identical FNO, SNO, LSNO and LFNO models, including U-FNO and IU-LSNO.
        When: Differentiate three-frame objectives with checkpointing enabled or disabled.
        Expect: Every corresponding parameter gradient agrees at rtol 1e-5 and atol 1e-7.
        Why: FFTs, transport sampling and shared IU parameters must all survive recomputation correctly.
        """
        for kind, variant in _MODEL_CASES:
            with self.subTest(kind=kind, variant=variant):
                first = rollout_module(kind, variant)
                second = deepcopy(first)
                inputs, targets = torch.randn(1, 1, 8, 8), torch.randn(1, 3, 1, 8, 8)
                first.rollout_objective(inputs, targets, checkpoint_steps=False)[1]["loss"].backward()
                second.rollout_objective(inputs, targets)[1]["loss"].backward()
                self.assert_parameter_gradients_equal(first, second)

    def test_checkpointing_preserves_stochastic_gradients_and_rng(self):
        """This test aims to verify that checkpoint recomputation preserves dropout masks and RNG state.

        Test ID: RLO03g
        Given: Identical dropout models and a shared RNG state before each three-frame rollout.
        When: Backpropagate with checkpointing disabled and enabled.
        Expect: Predictions, parameter gradients and final RNG states agree exactly.
        Why: New masks during recomputation would differentiate another model and consume extra randomness.
        """
        first, second = OperatorModule(DropoutScale(0.7)), OperatorModule(DropoutScale(0.7))
        inputs, targets = torch.ones(2, 1, 2, 4), torch.zeros(2, 3, 1, 2, 4)
        state = torch.get_rng_state()
        expected, terms = first.rollout_objective(inputs, targets, checkpoint_steps=False)
        terms["loss"].backward()
        expected_state = torch.get_rng_state()
        torch.set_rng_state(state)
        actual, terms = second.rollout_objective(inputs, targets)
        terms["loss"].backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(first.model.weight.grad, second.model.weight.grad, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), expected_state, rtol=0, atol=0)

    def test_no_grad_context_returns_nondifferentiable_outputs(self):
        """This test aims to verify that rollout_objective respects an outer no-grad context.

        Test ID: RLO03h
        Given: A model with trainable parameters and a caller using torch.no_grad.
        When: Evaluate a rollout with the default checkpoint setting.
        Expect: Predictions and all terms have no gradient graph and retain their analytical values.
        Why: Validation callers must control gradient recording without changing the objective API.
        """
        with torch.no_grad():
            prediction, terms = self.module.rollout_objective(self.inputs, self.targets)
        self.assertFalse(prediction.requires_grad)
        self.assertTrue(all(not value.requires_grad for value in terms.values()))
        self.assertEqual(terms["loss"].item(), 84)

    def test_default_checkpointing_recomputes_during_backward(self):
        """This test aims to verify that rollout_objective enables recomputation by default.

        Test ID: RLO03i
        Given: A three-step scalar recurrence with model forward calls counted.
        When: Evaluate the default rollout and backpropagate its loss.
        Expect: Three forwards predict the frames and backward invokes additional forwards.
        Why: Equality with ordinary autograd alone would not prove activation checkpointing is used.
        """
        with patch.object(
            self.module.model, "forward", wraps=self.module.model.forward,
        ) as forward:
            _, terms = self.module.rollout_objective(self.inputs, self.targets)
            self.assertEqual(forward.call_count, 3)
            terms["loss"].backward()
            self.assertGreater(forward.call_count, 3)

    def test_disabled_checkpointing_does_not_recompute(self):
        """This test aims to verify that checkpoint_steps=False avoids model recomputation.

        Test ID: RLO03j
        Given: A three-step scalar recurrence with model forward calls counted.
        When: Evaluate an uncheckpointed rollout and backpropagate its loss.
        Expect: The total number of model forwards remains exactly three.
        Why: The explicit setting must let callers trade memory for recomputation cost.
        """
        with patch.object(
            self.module.model, "forward", wraps=self.module.model.forward,
        ) as forward:
            _, terms = self.module.rollout_objective(
                self.inputs, self.targets, checkpoint_steps=False,
            )
            terms["loss"].backward()
            self.assertEqual(forward.call_count, 3)


if __name__ == "__main__":
    unittest.main()
