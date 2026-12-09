"""Independent transport-loss reductions, logging and real-model learning paths."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.fno import build_fno
from spectralop.models.lagrangian import build_lfno, build_lsno
from spectralop.models.sno import build_sno
from spectralop.training import OperatorModule
from spectralop.training.module import _velocity_penalty


def transport_model(kind="lsno", *, residual_channels=(0, 1)):
    """Build either real transport family with three inputs and two outputs."""
    settings = dict(
        in_channels=3,
        out_channels=2,
        hidden_channels=4,
        size=(8, 8),
        residual_channels=residual_channels,
        n_layers=1,
        predictor_hidden_channels=4,
        predictor_n_modes=(4, 4),
        predictor_n_layers=1,
        n_streams=2,
        sigma=0.3,
        scale=0.2,
        steps=2,
    )
    if kind == "lsno":
        return build_lsno(**settings, shears=(1,))
    return build_lfno(**settings, n_modes=(4, 4))


def field_values():
    """Create distinct periodic-looking channels without another RNG draw."""
    values = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32)
    return torch.sin(values / 11).reshape(2, 3, 8, 8)


def activate_predictor(model):
    """Set nonzero output weights so the kinetic penalty has a learning signal."""
    with torch.no_grad():
        weight = model.predictor.operator.projection.fcs[-1].weight
        weight.copy_(torch.linspace(-0.03, 0.04, weight.numel()).reshape_as(weight))


class TransportTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)

    def fixture(self, **settings):
        """Return analytically specified tensors for a two-example loss."""
        module = OperatorModule(transport_model(), **settings)
        inputs = torch.zeros(2, 3, 1, 1)
        targets = torch.ones(2, 2, 1, 1)
        prediction = torch.full_like(targets, 3)
        warped = torch.tensor([2, 4, 99, 2, 4, 99], dtype=torch.float32).reshape(
            2, 3, 1, 1
        )
        velocities = torch.arange(1, 9, dtype=torch.float32).reshape(2, 2, 2, 1, 1)
        return module, inputs, targets, prediction, warped, velocities

    def terms(self, module, inputs, targets, prediction, auxiliary):
        """Supply controlled diagnostics while retaining the genuine model type."""
        with patch.object(
            module.model, "forward", return_value=(prediction, auxiliary)
        ):
            return module._prediction_and_loss_terms(inputs, targets)[1]

    def assert_learning_gradient(self, parameter):
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_coefficients_reject_nonreal_declarations(self):
        """This test aims to verify that OperatorModule requires real transport coefficients.

        Test ID: TT01a
        Given: Either coefficient is a boolean, string, complex number or None.
        When: Construct the adapter around a real LSNO.
        Expect: TypeError names the offending coefficient.
        Why: Booleans and coercible strings must not silently configure optimization.
        """
        model = transport_model()
        for name in ("alignment_weight", "velocity_weight"):
            for value in (True, "0.2", 1 + 0j, None):
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaisesRegex(TypeError, name),
                ):
                    OperatorModule(model, **{name: value})

    def test_coefficients_reject_nonfinite_values(self):
        """This test aims to verify that OperatorModule rejects nonfinite transport coefficients.

        Test ID: TT01b
        Given: Either coefficient is NaN or either infinity.
        When: Construct the adapter.
        Expect: ValueError names the coefficient and its finite requirement.
        Why: A nonfinite coefficient invalidates every weighted loss and saved setting.
        """
        model = transport_model()
        for name in ("alignment_weight", "velocity_weight"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaisesRegex(ValueError, name + ".*finite"),
                ):
                    OperatorModule(model, **{name: value})

    def test_coefficients_reject_negative_values(self):
        """This test aims to verify that OperatorModule rejects negative transport coefficients.

        Test ID: TT01c
        Given: Either coefficient is -0.1.
        When: Construct the adapter.
        Expect: ValueError names the nonnegative coefficient requirement.
        Why: A negative penalty would reward the error or velocity magnitude it describes.
        """
        model = transport_model()
        for name in ("alignment_weight", "velocity_weight"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, name + ".*nonnegative"),
            ):
                OperatorModule(model, **{name: -0.1})

    def test_enabled_penalties_reject_plain_spectral_models(self):
        """This test aims to verify that OperatorModule requires transport diagnostics for enabled penalties.

        Test ID: TT01d
        Given: Plain FNO and SNO models with either transport coefficient positive.
        When: Construct the adapter.
        Expect: ValueError requires LSNO or LFNO.
        Why: Spectral prediction alone does not define warped fields or map velocities.
        """
        settings = dict(in_channels=1, out_channels=1, hidden_channels=4, n_layers=1)
        models = (
            build_fno(**settings, n_modes=(4, 4)),
            build_sno(**settings, size=(8, 8), shears=(1,)),
        )
        for model in models:
            for name in ("alignment_weight", "velocity_weight"):
                with (
                    self.subTest(model=type(model).__name__, name=name),
                    self.assertRaisesRegex(ValueError, "LSNO or LFNO"),
                ):
                    OperatorModule(model, **{name: 0.2})

    def test_alignment_requires_explicit_residual_channels(self):
        """This test aims to verify that OperatorModule refuses alignment without an output-to-input mapping.

        Test ID: TT01e
        Given: LSNO or LFNO constructed with residual_channels=None.
        When: Enable alignment_weight=0.2.
        Expect: ValueError identifies residual_channels.
        Why: Choosing the final history channels would guess an undeclared scientific layout.
        """
        for kind in ("lsno", "lfno"):
            with (
                self.subTest(kind=kind),
                self.assertRaisesRegex(ValueError, "residual_channels"),
            ):
                OperatorModule(
                    transport_model(kind, residual_channels=None), alignment_weight=0.2
                )

    def test_velocity_penalty_does_not_require_a_residual(self):
        """This test aims to verify that OperatorModule permits velocity regularization without residual channels.

        Test ID: TT01f
        Given: LSNO and LFNO with residual_channels=None and positive velocity_weight.
        When: Evaluate the real initialized model on nonzero input and unit targets.
        Expect: Finite total loss and a zero initial velocity penalty.
        Why: Kinetic regularization depends on predicted maps, not an output-to-input skip.
        """
        inputs = field_values()
        targets = torch.ones(2, 2, 8, 8)
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                module = OperatorModule(
                    transport_model(kind, residual_channels=None), velocity_weight=0.2
                )
                terms = module._prediction_and_loss_terms(inputs, targets)[1]
                self.assertTrue(torch.isfinite(terms["loss"]))
                self.assertEqual(terms["velocity_penalty"].item(), 0)

    def test_velocity_values_must_be_tensors(self):
        """This test aims to verify that _velocity_penalty rejects nontensor diagnostics.

        Test ID: TT01g
        Given: None, a scalar or a nested list as velocities.
        When: Evaluate the velocity reduction against a valid target.
        Expect: TypeError identifies velocities as a PyTorch tensor requirement.
        Why: Converting caller diagnostics would hide a broken differentiable model contract.
        """
        targets = torch.zeros(2, 2, 1, 1)
        for value in (None, 0.2, [[1, 2]]):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(TypeError, "velocities.*tensor"),
            ):
                _velocity_penalty(value, targets)

    def test_velocity_axes_require_nonempty_streams_and_two_components(self):
        """This test aims to verify that _velocity_penalty requires the declared BK2HW axes.

        Test ID: TT01h
        Given: A rank-four tensor, zero streams or three vector components.
        When: Evaluate the velocity reduction.
        Expect: ValueError identifies the velocity shape contract.
        Why: Misinterpreting streams as components changes the mathematical reduction.
        """
        targets = torch.zeros(2, 2, 1, 1)
        for shape in ((2, 2, 1, 1), (2, 0, 2, 1, 1), (2, 2, 3, 1, 1)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "velocities.*shape"),
            ):
                _velocity_penalty(torch.zeros(shape), targets)

    def test_velocity_batch_and_spatial_axes_must_match_targets(self):
        """This test aims to verify that _velocity_penalty rejects diagnostics for another batch or grid.

        Test ID: TT01i
        Given: Velocities with a different batch count, height or width from targets.
        When: Evaluate the reduction.
        Expect: ValueError requires matching batch and spatial shapes.
        Why: A valid scalar reduction alone cannot establish correspondence to this supervised batch.
        """
        targets = torch.zeros(2, 2, 1, 1)
        for shape in ((1, 2, 2, 1, 1), (2, 2, 2, 2, 1), (2, 2, 2, 1, 2)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "match targets"),
            ):
                _velocity_penalty(torch.zeros(shape), targets)

    def test_velocity_dtype_must_be_float32(self):
        """This test aims to verify that _velocity_penalty requires float32 model diagnostics.

        Test ID: TT01j
        Given: Float64, float16, integer or complex velocities of valid shape.
        When: Evaluate the reduction.
        Expect: TypeError identifies the float32 requirement.
        Why: Silent precision conversion would conceal an unsupported model execution mode.
        """
        targets = torch.zeros(2, 2, 1, 1)
        for dtype in (torch.float64, torch.float16, torch.int64, torch.complex64):
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(TypeError, "velocities.*float32"),
            ):
                _velocity_penalty(torch.zeros(2, 2, 2, 1, 1, dtype=dtype), targets)

    def test_velocity_device_is_checked_before_reading_values(self):
        """This test aims to verify that _velocity_penalty rejects device mismatch before reducing diagnostics.

        Test ID: TT01k
        Given: Metadata-only velocities on meta and ordinary CPU targets.
        When: Evaluate the reduction.
        Expect: ValueError explicitly identifies the same-device requirement.
        Why: Reading values from meta would raise an unrelated error instead of the contract failure.
        """
        velocities = torch.empty(2, 2, 2, 1, 1, device="meta")
        with self.assertRaisesRegex(ValueError, "same device"):
            _velocity_penalty(velocities, torch.zeros(2, 2, 1, 1))

    def test_velocity_values_must_be_finite(self):
        """This test aims to verify that _velocity_penalty rejects nonfinite individual velocities.

        Test ID: TT01l
        Given: One velocity component replaced by NaN or either infinity.
        When: Evaluate the reduction.
        Expect: ValueError names finite velocities.
        Why: A nonfinite map value must not silently propagate into optimization or logging.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            velocities = torch.zeros(2, 2, 2, 1, 1)
            velocities[0, 0, 0, 0, 0] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "velocities.*finite"),
            ):
                _velocity_penalty(velocities, torch.zeros(2, 2, 1, 1))

    def test_velocity_penalty_must_fit_float32(self):
        """This test aims to verify that _velocity_penalty rejects an unrepresentable training scalar.

        Test ID: TT01m
        Given: Finite velocities uniformly equal to 1e20.
        When: Reduce their squares and return float32.
        Expect: ValueError names a nonfinite velocity penalty.
        Why: Finite inputs can still produce a squared objective outside output precision.
        """
        with self.assertRaisesRegex(ValueError, "velocity penalty.*finite"):
            _velocity_penalty(
                torch.full((2, 2, 2, 1, 1), 1e20), torch.zeros(2, 2, 1, 1)
            )

    def test_weighted_total_must_fit_float32(self):
        """This test aims to verify that OperatorModule rejects overflow introduced by penalty weighting.

        Test ID: TT01n
        Given: Finite unit velocities and a finite velocity coefficient of 1e39.
        When: Combine their finite raw penalty with a finite task loss.
        Expect: ValueError identifies a nonfinite total loss.
        Why: Checking each raw component does not establish that its weighted sum is representable.
        """
        module, inputs, targets, prediction, _, velocities = self.fixture(
            velocity_weight=1e39
        )
        velocities = torch.ones_like(velocities)
        with self.assertRaisesRegex(ValueError, "total loss.*finite"):
            self.terms(module, inputs, targets, prediction, {"velocities": velocities})

    def test_weighted_total_and_raw_logs_match_independent_arithmetic(self):
        """This test aims to verify that OperatorModule logs raw components and their weighted total separately.

        Test ID: TT02a
        Given: Task MSE=4, alignment MSE=5, stream penalty=51, and coefficients 0.5 and 0.2.
        When: Execute training and validation steps while capturing log calls.
        Expect: Total 16.7 and raw logs 4, 5 and 51, with epoch/sample/distributed aggregation flags.
        Why: Raw diagnostics and weighted optimization must remain distinguishable in both stages.
        """
        module, inputs, targets, prediction, warped, velocities = self.fixture(
            alignment_weight=0.5, velocity_weight=0.2
        )
        expected = {
            "loss": 16.7,
            "task_loss": 4,
            "alignment_loss": 5,
            "velocity_penalty": 51,
        }
        for stage, step in (
            ("train", module.training_step),
            ("val", module.validation_step),
        ):
            with (
                self.subTest(stage=stage),
                patch.object(
                    module.model,
                    "forward",
                    return_value=(
                        prediction,
                        {"warped": warped, "velocities": velocities},
                    ),
                ),
                patch.object(module, "log") as log,
            ):
                total = step((inputs, targets), 0)
            self.assertAlmostEqual(total.item(), 16.7, places=5)
            calls = {call.args[0]: call for call in log.call_args_list}
            self.assertEqual(set(calls), {f"{stage}_{name}" for name in expected})
            for name, value in expected.items():
                call = calls[f"{stage}_{name}"]
                self.assertAlmostEqual(call.args[1].item(), value, places=5)
                self.assertEqual(
                    call.kwargs,
                    dict(
                        on_step=False, on_epoch=True, sync_dist=True, batch_size=2
                    ),
                )

    def test_alignment_uses_the_selected_supervised_loss(self):
        """This test aims to verify that OperatorModule applies the chosen field objective to alignment.

        Test ID: TT02b
        Given: Unit targets, prediction 3, and selected warped values 2 and 4.
        When: Evaluate MSE, MAE and relative L2 with alignment coefficient 0.5.
        Expect: Task/alignment pairs (4,5), (2,2) and (2,sqrt(5)), within float32 rounding.
        Why: Alignment must not silently remain MSE when task training selects another norm.
        """
        for loss, task, alignment in (
            ("mse", 4, 5),
            ("mae", 2, 2),
            ("relative_l2", 2, 5 ** 0.5),
        ):
            with self.subTest(loss=loss):
                module, inputs, targets, prediction, warped, _ = self.fixture(
                    loss=loss, alignment_weight=0.5
                )
                terms = self.terms(
                    module, inputs, targets, prediction, {"warped": warped}
                )
                self.assertAlmostEqual(terms["task_loss"].item(), task, places=6)
                self.assertAlmostEqual(
                    terms["alignment_loss"].item(), alignment, places=6
                )
                self.assertAlmostEqual(
                    terms["loss"].item(), task + 0.5 * alignment, places=6
                )

    def test_alignment_respects_ordered_nonlast_channel_mapping(self):
        """This test aims to verify that OperatorModule selects ordered explicit channels for alignment.

        Test ID: TT02c
        Given: Mapping (1,0), warped channels (2,4,99), and targets (4,2).
        When: Evaluate the alignment term.
        Expect: Exactly zero alignment loss for either Lagrangian family.
        Why: Selecting final channels or discarding mapping order would produce a nonzero error.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                module = OperatorModule(
                    transport_model(kind, residual_channels=(1, 0)), alignment_weight=1
                )
                warped = torch.tensor([2, 4, 99], dtype=torch.float32).reshape(
                    1, 3, 1, 1
                )
                targets = torch.tensor([4, 2], dtype=torch.float32).reshape(1, 2, 1, 1)
                terms = self.terms(module, warped, targets, targets, {"warped": warped})
                self.assertEqual(terms["alignment_loss"].item(), 0)

    def test_repeated_alignment_channels_accumulate_their_gradients(self):
        """This test aims to verify that OperatorModule retains repeated explicit channel contributions.

        Test ID: TT02d
        Given: Mapping (0,0), warped channel zero=2, targets (0,1), and alignment weight 0.5.
        When: Backpropagate the total with an exact task prediction.
        Expect: Warped gradient (1.5,0,0) exactly.
        Why: Selecting the same scientific channel twice must accumulate both analytical MSE derivatives.
        """
        module = OperatorModule(
            transport_model(residual_channels=(0, 0)), alignment_weight=0.5
        )
        warped = (
            torch.tensor([2, 7, 99], dtype=torch.float32)
            .reshape(1, 3, 1, 1)
            .requires_grad_()
        )
        targets = torch.tensor([0, 1], dtype=torch.float32).reshape(1, 2, 1, 1)
        terms = self.terms(
            module, warped.detach(), targets, targets, {"warped": warped}
        )
        terms["loss"].backward()
        torch.testing.assert_close(
            warped.grad, torch.tensor([1.5, 0, 0]).reshape_as(warped), rtol=0, atol=0
        )

    def test_velocity_sum_and_weighted_gradient_match_manual_derivative(self):
        """This test aims to verify that OperatorModule sums stream means without averaging the stream count.

        Test ID: TT02e
        Given: BK2HW velocities 1 through 8 with B=K=2, H=W=1 and velocity weight 0.2.
        When: Evaluate and differentiate the total with an exact task prediction.
        Expect: Raw penalty 16.5+34.5=51 and gradient v/10 within float32 rounding.
        Why: A global tensor mean divides value and derivative by an unintended extra factor of two.
        """
        module, inputs, targets, _, _, velocities = self.fixture(velocity_weight=0.2)
        velocities.requires_grad_()
        terms = self.terms(module, inputs, targets, targets, {"velocities": velocities})
        self.assertEqual(terms["velocity_penalty"].item(), 51)
        terms["loss"].backward()
        torch.testing.assert_close(
            velocities.grad, velocities.detach() / 10, rtol=1e-6, atol=0
        )

    def test_zero_weights_preserve_the_exact_supervised_path(self):
        """This test aims to verify that OperatorModule leaves prediction loss and gradients unchanged at zero weights.

        Test ID: TT02f
        Given: Both default coefficients zero and a trainable prediction filled with three against unit targets.
        When: Evaluate and differentiate with an ordinary tensor-only model forward.
        Expect: Exact MSE=4, gradient=1 per entry, and both disabled terms exactly zero.
        Why: Opting out must preserve supervised optimization without requesting unavailable auxiliaries.
        """
        module, inputs, targets, prediction, _, _ = self.fixture()
        prediction.requires_grad_()
        with patch.object(module.model, "forward", return_value=prediction) as forward:
            terms = module._prediction_and_loss_terms(inputs, targets)[1]
        forward.assert_called_once_with(inputs)
        self.assertEqual(terms["loss"].item(), 4)
        self.assertIs(terms["loss"], terms["task_loss"])
        self.assertEqual(terms["alignment_loss"].item(), 0)
        self.assertEqual(terms["velocity_penalty"].item(), 0)
        terms["loss"].backward()
        torch.testing.assert_close(
            prediction.grad, torch.ones_like(prediction), rtol=0, atol=0
        )

    def test_each_enabled_term_requires_only_its_own_diagnostic(self):
        """This test aims to verify that OperatorModule skips diagnostics belonging to disabled penalties.

        Test ID: TT02g
        Given: An alignment-only aux dictionary or a velocity-only aux dictionary.
        When: Evaluate with only the corresponding coefficient enabled.
        Expect: Finite total and exactly zero for the absent disabled component.
        Why: A zero coefficient must disable computation rather than multiply a potentially invalid result by zero.
        """
        for enabled, diagnostic, disabled in (
            ("alignment_weight", "warped", "velocity_penalty"),
            ("velocity_weight", "velocities", "alignment_loss"),
        ):
            with self.subTest(enabled=enabled):
                module, inputs, targets, prediction, warped, velocities = self.fixture(
                    **{enabled: 0.2}
                )
                value = warped if diagnostic == "warped" else velocities
                terms = self.terms(
                    module, inputs, targets, prediction, {diagnostic: value}
                )
                self.assertTrue(torch.isfinite(terms["loss"]))
                self.assertEqual(terms[disabled].item(), 0)

    def test_velocity_mean_avoids_intermediate_square_overflow(self):
        """This test aims to verify that _velocity_penalty reduces large finite values before its float32 result.

        Test ID: TT02h
        Given: One component of 1e20 among 100 entries, with all remaining velocities zero.
        When: Compute the single-stream mean square.
        Expect: A finite penalty near 1e38 within 2e-6 relative input-rounding tolerance.
        Why: Squaring directly in float32 overflows although the final mean is representable.
        """
        velocities = torch.zeros(1, 1, 2, 5, 10)
        velocities[0, 0, 0, 0, 0] = 1e20
        penalty = _velocity_penalty(velocities, torch.zeros(1, 2, 5, 10))
        torch.testing.assert_close(penalty, torch.tensor(1e38), rtol=2e-6, atol=0)

    def test_enabled_penalties_share_one_model_forward(self):
        """This test aims to verify that OperatorModule obtains all active terms from one diagnostic forward.

        Test ID: TT02i
        Given: Both transport coefficients positive and a prescribed prediction with both auxiliaries.
        When: Evaluate all loss terms.
        Expect: Exactly one model call with the original input and return_aux=True.
        Why: Repeated forwards waste transport computation and could optimize inconsistent predictions.
        """
        module, inputs, targets, prediction, warped, velocities = self.fixture(
            alignment_weight=0.5, velocity_weight=0.2
        )
        with patch.object(
            module.model,
            "forward",
            return_value=(prediction, {"warped": warped, "velocities": velocities}),
        ) as forward:
            module._prediction_and_loss_terms(inputs, targets)[1]
        forward.assert_called_once_with(inputs, return_aux=True)

    def test_alignment_trains_real_lsno_and_lfno_predictors(self):
        """This test aims to verify that alignment retains the real transport predictor's gradient path.

        Test ID: TT03a
        Given: Initialized LSNO and LFNO, nonconstant input, and spatially shifted selected-channel targets.
        When: Backpropagate each raw alignment loss.
        Expect: Finite nonzero gradient on the predictor's final projection weight.
        Why: Correct scalar arithmetic is insufficient if sampling or diagnostics detach the learned map.
        """
        inputs = field_values()
        targets = torch.roll(inputs[:, :2], shifts=1, dims=-1)
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = transport_model(kind)
                module = OperatorModule(model, alignment_weight=0.2)
                module._prediction_and_loss_terms(inputs, targets)[1]["alignment_loss"].backward()
                self.assert_learning_gradient(
                    model.predictor.operator.projection.fcs[-1].weight
                )

    def test_velocity_penalty_trains_real_lsno_and_lfno_predictors(self):
        """This test aims to verify that the kinetic penalty retains the real velocity predictor's learning path.

        Test ID: TT03b
        Given: LSNO and LFNO with activated predictor output projections and nonconstant input.
        When: Backpropagate the raw velocity penalty.
        Expect: Finite nonzero gradient on each predictor's final projection weight.
        Why: Zero-initialized velocities have zero quadratic gradient, so an activated map is needed to test connectivity.
        """
        inputs = field_values()
        targets = torch.ones(2, 2, 8, 8)
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = transport_model(kind)
                activate_predictor(model)
                module = OperatorModule(model, velocity_weight=0.2)
                module._prediction_and_loss_terms(inputs, targets)[1]["velocity_penalty"].backward()
                self.assert_learning_gradient(
                    model.predictor.operator.projection.fcs[-1].weight
                )

    def test_transport_terms_do_not_train_correction_parameters(self):
        """This test aims to verify that auxiliary transport objectives exclude the correction network.

        Test ID: TT03c
        Given: Real LSNO and LFNO with both transport penalties enabled and an activated predictor.
        When: Backpropagate the sum of raw alignment and velocity terms alone.
        Expect: Every correction parameter has no gradient.
        Why: Transport diagnostics must not accidentally include the final corrected prediction.
        """
        inputs = field_values()
        targets = torch.roll(inputs[:, :2], shifts=1, dims=-1)
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = transport_model(kind)
                activate_predictor(model)
                module = OperatorModule(
                    model, alignment_weight=0.2, velocity_weight=0.1
                )
                terms = module._prediction_and_loss_terms(inputs, targets)[1]
                (terms["alignment_loss"] + terms["velocity_penalty"]).backward()
                self.assertTrue(
                    all(parameter.grad is None for parameter in model.core.parameters())
                )

    def test_inference_keeps_the_ordinary_tensor_forward(self):
        """This test aims to verify that configured transport penalties do not alter inference.

        Test ID: TT03d
        Given: Real LSNO and LFNO adapters with both coefficients positive.
        When: Call module(inputs) while observing the real model forward.
        Expect: One ordinary input-only call and exactly the model's tensor prediction.
        Why: Training configuration must not change the public inference return type or request diagnostics.
        """
        inputs = field_values()
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = transport_model(kind)
                module = OperatorModule(
                    model, alignment_weight=0.2, velocity_weight=0.1
                )
                expected = model(inputs)
                with patch.object(model, "forward", wraps=model.forward) as forward:
                    actual = module(inputs)
                forward.assert_called_once_with(inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_restores_coefficients_and_loss_terms(self):
        """This test aims to verify that Lightning checkpoint loading restores the configured transport objective.

        Test ID: TT03e
        Given: An activated LFNO with MAE, alignment weight 0.3 and velocity weight 0.02.
        When: Serialize its checkpoint and load it with a freshly constructed matching model.
        Expect: Both coefficients and every computed loss term match exactly on CPU.
        Why: Restored weights alone do not reproduce training when auxiliary coefficients are lost.
        """
        model = transport_model("lfno")
        activate_predictor(model)
        module = OperatorModule(
            model, loss="mae", alignment_weight=0.3, velocity_weight=0.02
        )
        checkpoint = {
            "state_dict": module.state_dict(),
            "hyper_parameters": dict(module.hparams),
            "pytorch-lightning_version": pl.__version__,
        }
        module.on_save_checkpoint(checkpoint)
        with tempfile.TemporaryDirectory(
            prefix="spectralop-transport-checkpoint-"
        ) as directory:
            path = Path(directory) / "model.ckpt"
            torch.save(checkpoint, path)
            restored = OperatorModule.load_from_checkpoint(
                path, model=transport_model("lfno")
            )
        self.assertEqual(restored.alignment_weight, 0.3)
        self.assertEqual(restored.velocity_weight, 0.02)
        inputs = field_values()
        targets = torch.ones(2, 2, 8, 8)
        expected = module._prediction_and_loss_terms(inputs, targets)[1]
        actual = restored._prediction_and_loss_terms(inputs, targets)[1]
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)

    def test_checkpoint_rejects_changed_transport_coefficients(self):
        """This test aims to verify that Lightning load-time overrides cannot change transport coefficients silently.

        Test ID: TT03f
        Given: A checkpoint with alignment weight 0.3 and velocity weight 0.02.
        When: Load it while overriding either coefficient with 0.4.
        Expect: ValueError names the mismatching coefficient.
        Why: Lightning merges hyperparameter overrides before the hook, so the independent saved configuration must protect the objective.
        """
        module = OperatorModule(
            transport_model(), alignment_weight=0.3, velocity_weight=0.02
        )
        checkpoint = {
            "state_dict": module.state_dict(),
            "hyper_parameters": dict(module.hparams),
            "pytorch-lightning_version": pl.__version__,
        }
        module.on_save_checkpoint(checkpoint)
        with tempfile.TemporaryDirectory(
            prefix="spectralop-transport-checkpoint-"
        ) as directory:
            path = Path(directory) / "model.ckpt"
            torch.save(checkpoint, path)
            for name in ("alignment_weight", "velocity_weight"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    OperatorModule.load_from_checkpoint(
                        path, model=transport_model(), **{name: 0.4}
                    )

    def test_checkpoint_rejects_missing_transport_coefficients(self):
        """This test aims to verify that OperatorModule does not infer missing saved transport coefficients.

        Test ID: TT03g
        Given: A saved zero-weight training configuration with either coefficient removed.
        When: Invoke the checkpoint-load validation hook.
        Expect: ValueError names the missing coefficient.
        Why: Missing provenance must not silently become an assumed zero penalty during resume.
        """
        module = OperatorModule(transport_model())
        for name in ("alignment_weight", "velocity_weight"):
            checkpoint = {}
            module.on_save_checkpoint(checkpoint)
            del checkpoint["training_configuration"][name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                module.on_load_checkpoint(checkpoint)

    def test_lightning_csv_persists_separate_transport_components(self):
        """This test aims to verify that Lightning writes each configured objective component to its CSV log.

        Test ID: TT03h
        Given: Real LSNO and LFNO with active predictors, both coefficients positive and one train/validation batch.
        When: Fit one CPU epoch using CSVLogger and read its persisted metrics.
        Expect: Nonzero raw task, alignment and velocity columns for both stages, with total equal to their weighted sum within float32 rounding.
        Why: Mock log calls alone do not establish that Lightning aggregates and persists separately inspectable losses.
        """
        inputs = field_values()
        loader = DataLoader(TensorDataset(inputs, torch.ones(2, 2, 8, 8)), batch_size=2)
        for kind in ("lsno", "lfno"):
            with (
                self.subTest(kind=kind),
                tempfile.TemporaryDirectory(
                    prefix="spectralop-transport-logging-"
                ) as directory,
            ):
                model = transport_model(kind)
                activate_predictor(model)
                module = OperatorModule(
                    model, alignment_weight=0.3, velocity_weight=0.02
                )
                logger = CSVLogger(directory, name="transport", version=0)
                trainer = pl.Trainer(
                    accelerator="cpu",
                    devices=1,
                    precision="32-true",
                    max_epochs=1,
                    logger=logger,
                    enable_checkpointing=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    num_sanity_val_steps=0,
                    log_every_n_steps=1,
                    default_root_dir=directory,
                )
                trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
                with (Path(logger.log_dir) / "metrics.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                metrics = {}
                for row in rows:
                    for name, value in row.items():
                        if value:
                            metrics[name] = float(value)
                for stage in ("train", "val"):
                    task = metrics[f"{stage}_task_loss"]
                    alignment = metrics[f"{stage}_alignment_loss"]
                    velocity = metrics[f"{stage}_velocity_penalty"]
                    self.assertGreater(task, 0)
                    self.assertGreater(alignment, 0)
                    self.assertGreater(velocity, 0)
                    expected = task + 0.3 * alignment + 0.02 * velocity
                    self.assertAlmostEqual(metrics[f"{stage}_loss"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
