"""Check the model operation that bypasses correction during transport training."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.lagrangian import build_lfno, build_lsno


def build(kind, **changes):
    """Construct small genuine models with two composed velocity streams."""
    settings = dict(
        in_channels=3, out_channels=2, hidden_channels=4, size=(8, 10),
        residual_channels=(2, 0), n_layers=1, predictor_hidden_channels=4,
        predictor_n_modes=(4, 4), predictor_n_layers=1, n_streams=2,
        sigma=0.3, scale=0.2, steps=2,
    )
    settings.update(changes)
    if kind == "lsno":
        return build_lsno(**settings, shears=(1,))
    return build_lfno(**settings, n_modes=(4, 4))


def values(channels=3):
    """Return nonconstant history channels without drawing random numbers."""
    return torch.sin(torch.arange(2 * channels * 8 * 10) / 11).reshape(
        2, channels, 8, 10
    )


def activate(model):
    """Make predictor output nonzero so transport cannot pass as an identity."""
    weight = model.predictor.operator.projection.fcs[-1].weight
    with torch.no_grad():
        weight.copy_(torch.linspace(-0.03, 0.04, weight.numel()).reshape_as(weight))


class TransportModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)

    def test_transport_equals_the_complete_models_transport_branch(self):
        """This test aims to verify that transport uses the same maps as the full model.

        Test ID: PTM01a
        Given: LSNO and LFNO with activated predictors and channel mapping (2,0).
        When: Compare transport(x) with diagnostics from model(x, return_aux=True).
        Expect: Exact equality of velocities, displacement, grid and warped fields; the prediction equals warped channels (2,0).
        Why: Pretraining must optimize the same transport operation later used during joint training.
        """
        field = values()
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind)
                activate(model)
                _, expected = model(field, return_aux=True)
                prediction, auxiliary = model.transport(field)
                self.assertEqual(set(auxiliary), set(expected) - {"correction"})
                for name, tensor in auxiliary.items():
                    torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
                torch.testing.assert_close(
                    prediction, expected["warped"][:, (2, 0)], rtol=0, atol=0
                )

    def test_transport_does_not_evaluate_the_correction_core(self):
        """This test aims to verify that transport bypasses correction computation.

        Test ID: PTM01b
        Given: LSNO and LFNO whose core.forward raises an intentional AssertionError.
        When: Call transport on finite fields.
        Expect: A finite prediction without invoking the poisoned core.
        Why: Discarding a computed correction would waste work and could update core buffers during pretraining.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind)
                with patch.object(model.core, "forward", side_effect=AssertionError("core used")):
                    prediction, _ = model.transport(values())
                self.assertTrue(torch.isfinite(prediction).all())

    def test_transport_prediction_backpropagates_into_the_predictor(self):
        """This test aims to verify that transport predictions can train the predictor.

        Test ID: PTM01c
        Given: Fresh LSNO and LFNO models with nonconstant fields and nonzero scale.
        When: Backpropagate a spatially weighted mean of transport(x)'s prediction.
        Expect: Finite, nonzero gradients on the predictor's final projection weights.
        Why: A detached transport prediction would prevent the proposed pretraining stage from learning.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind)
                prediction, _ = model.transport(values())
                weights = torch.cos(torch.arange(prediction.numel()) / 7).reshape_as(prediction)
                (prediction * weights).mean().backward()
                gradient = model.predictor.operator.projection.fcs[-1].weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().max().item(), 0)

    def test_transport_step_leaves_correction_parameters_and_buffers_unchanged(self):
        """This test aims to verify that a transport-only optimizer step leaves the core unchanged.

        Test ID: PTM01d
        Given: Training-mode LSNO and LFNO with a copied core state and Adam over predictor parameters only.
        When: Backpropagate transport prediction error and update the predictor.
        Expect: Every core parameter and buffer retains its exact saved value, and core gradients remain absent.
        Why: Pretraining must not accidentally initialize or update the correction network through optimization or forward side effects.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind).train()
                core_tensors = dict(model.core.named_parameters())
                core_tensors.update(model.core.named_buffers())
                original = {
                    name: tensor.detach().clone()
                    for name, tensor in core_tensors.items()
                }
                optimizer = torch.optim.Adam(model.predictor.parameters(), lr=0.001)
                prediction, _ = model.transport(values())
                prediction.square().mean().backward()
                optimizer.step()
                self.assertTrue(all(parameter.grad is None for parameter in model.core.parameters()))
                for name, saved in original.items():
                    torch.testing.assert_close(core_tensors[name], saved, rtol=0, atol=0)

    def test_ten_frame_history_selects_only_the_declared_latest_frame(self):
        """This test aims to verify that transport returns the declared frame from a ten-frame history.

        Test ID: PTM01e
        Given: LSNO and LFNO with ten distinct scalar history channels and residual_channels=(9,).
        When: Transport the fields using each model's zero-initialized predictor.
        Expect: One output channel equal to input channel nine within 3e-6 interpolation roundoff.
        Why: History provides context for velocity prediction, but pretraining compares the latest warped frame with the next target.
        """
        field = values(10)
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind, in_channels=10, out_channels=1, residual_channels=(9,))
                prediction, _ = model.transport(field)
                torch.testing.assert_close(prediction, field[:, (9,)], rtol=0, atol=3e-6)

    def test_transport_predictor_receives_every_history_channel(self):
        """This test aims to verify that transport passes the complete history into its predictor.

        Test ID: PTM01f
        Given: Ten-channel LSNO and LFNO models that return only residual channel nine.
        When: Capture the predictor input during transport(x).
        Expect: The captured field exactly equals all ten original channels.
        Why: Selecting the supervised frame must not discard older frames before estimating motion.
        """
        field = values(10)
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind, in_channels=10, out_channels=1, residual_channels=(9,))
                captured = []
                handle = model.predictor.register_forward_pre_hook(
                    lambda module, arguments: captured.append(arguments[0])
                )
                try:
                    model.transport(field)
                finally:
                    handle.remove()
                self.assertEqual(len(captured), 1)
                torch.testing.assert_close(captured[0], field, rtol=0, atol=0)

    def test_transport_requires_an_explicit_output_channel_mapping(self):
        """This test aims to verify that transport rejects an absent residual-channel mapping.

        Test ID: PTM01g
        Given: LSNO and LFNO with residual_channels=None.
        When: Call transport on valid input fields.
        Expect: ValueError names the required explicit residual_channels.
        Why: Guessing the latest channels would hide an undeclared history or variable layout.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind, residual_channels=None)
                with self.assertRaisesRegex(ValueError, "explicit residual_channels"):
                    model.transport(values())

    def test_transport_rejects_incorrect_input_channel_counts(self):
        """This test aims to verify that transport preserves the model's input-channel guard.

        Test ID: PTM01h
        Given: Models configured for three channels and fields with two or four.
        When: Call transport.
        Expect: ValueError requires exactly three input channels.
        Why: A wrong history length must fail before the predictor interprets the data.
        """
        for kind in ("lsno", "lfno"):
            model = build(kind)
            for channels in (2, 4):
                with self.subTest(kind=kind, channels=channels):
                    with self.assertRaisesRegex(ValueError, "x must have 3 channels"):
                        model.transport(values(channels))

    def test_transport_rejects_a_coarser_spatial_grid(self):
        """This test aims to verify that transport rejects input grids coarser than its reference.

        Test ID: PTM01i
        Given: Models configured for an 8 by 10 grid and an 8 by 8 input.
        When: Call transport.
        Expect: ValueError identifies a grid coarser than the reference size.
        Why: The supported transfer rule permits the reference or finer grids, not missing reference frequencies.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "coarser than reference size"):
                    build(kind).transport(values()[..., :8])

    def test_transport_rejects_float64_model_inputs(self):
        """This test aims to verify that transport preserves the model's float32 contract.

        Test ID: PTM01j
        Given: LSNO and LFNO with a correctly shaped float64 field.
        When: Call transport.
        Expect: TypeError requires float32 input.
        Why: The shared float32 neural operator must not silently convert precision during pretraining.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(TypeError, "x must have float32 dtype"):
                    build(kind).transport(values().double())

    def test_transport_rejects_nonfinite_inputs(self):
        """This test aims to verify that transport rejects nonfinite input fields before prediction.

        Test ID: PTM01k
        Given: Correctly shaped fields containing NaN or either infinity.
        When: Call LSNO.transport or LFNO.transport.
        Expect: ValueError states that x values must be finite.
        Why: A malformed training history must not propagate through flow integration.
        """
        for kind in ("lsno", "lfno"):
            model = build(kind)
            for invalid in (float("nan"), float("inf"), -float("inf")):
                field = values()
                field[0, 0, 0, 0] = invalid
                with self.subTest(kind=kind, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, "x values must be finite"):
                        model.transport(field)

    def test_transport_does_not_mutate_input_values(self):
        """This test aims to verify that transport leaves the caller's input values unchanged.

        Test ID: PTM01l
        Given: Activated LSNO and LFNO predictors and a saved copy of each input.
        When: Compute transport and backpropagate its squared output mean.
        Expect: Input values exactly equal the saved copy.
        Why: Reused trajectory windows must not be changed by a previous training step.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind)
                activate(model)
                field = values().requires_grad_()
                original = field.detach().clone()
                model.transport(field)[0].square().mean().backward()
                torch.testing.assert_close(field, original, rtol=0, atol=0)

    def test_transport_does_not_consume_random_numbers(self):
        """This test aims to verify that transport does not advance the PyTorch random stream.

        Test ID: PTM01m
        Given: Constructed LSNO and LFNO models and saved CPU RNG state.
        When: Call transport on deterministic input fields.
        Expect: The CPU RNG state remains exactly unchanged.
        Why: Adding pretraining inference must not perturb later reproducible shuffling through hidden sampling.
        """
        for kind in ("lsno", "lfno"):
            with self.subTest(kind=kind):
                model = build(kind)
                original = torch.get_rng_state()
                model.transport(values())
                self.assertTrue(torch.equal(torch.get_rng_state(), original))


if __name__ == "__main__":
    unittest.main()
