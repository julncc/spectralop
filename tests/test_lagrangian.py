"""Check complete LSNO transport, residual correction and checkpoint behavior."""

import io
import math
from pathlib import Path
import sys
import unittest

from neuralop.layers.spectral_convolution import SpectralConv
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.lagrangian import build_lsno
from spectralop.layers.sno_convolution import SNOConv2d


def values(shape=(2, 3, 8, 10)):
    """Create bounded, distinct input channels without drawing random values."""
    return torch.sin(torch.arange(math.prod(shape), dtype=torch.float32) / 11).reshape(
        shape
    )


def build(**changes):
    """Keep full-model tests small while retaining two transport maps and blocks."""
    options = dict(
        in_channels=3,
        out_channels=2,
        hidden_channels=4,
        size=(8, 10),
        residual_channels=(2, 0),
        n_layers=2,
        shears=(1,),
        predictor_hidden_channels=4,
        predictor_n_modes=(4, 4),
        predictor_n_layers=2,
        n_streams=2,
        sigma=0.5,
        scale=0.2,
        steps=3,
    )
    options.update(changes)
    return build_lsno(**options)


class FixedVelocities(nn.Module):
    """Supply prescribed maps independently of the learned predictor."""

    def __init__(self, velocities):
        super().__init__()
        self.register_buffer("velocities", velocities)

    def forward(self, field):
        return self.velocities.expand(field.shape[0], -1, -1, -1, -1)


def translated_model(dx, dy=0.0):
    """Give the first of two maps a constant coordinate displacement."""
    model = build()
    velocity = torch.zeros(1, 2, 2, 8, 10)
    velocity[:, 0, 0] = dx
    velocity[:, 0, 1] = dy
    model.predictor = FixedVelocities(velocity)
    return model


def shear_and_translation():
    """Prescribe a horizontal row shear followed by a vertical lookup shift."""
    model = build()
    shifts = torch.tensor([0, 1, 2, 1, 0, -1, -2, -1])
    velocity = torch.zeros(1, 2, 2, 8, 10)
    velocity[:, 0, 0] = shifts[:, None] * (2 / 10)
    velocity[:, 1, 1] = 2 / 8
    model.predictor = FixedVelocities(velocity)
    return model, shifts


def activate(model):
    """Move both final projections away from their zero initialization."""
    with torch.no_grad():
        for operator, amplitude in (
            (model.predictor.operator, 0.03),
            (model.core, 0.2),
        ):
            weight = operator.projection.fcs[-1].weight
            weight.copy_(
                torch.linspace(-amplitude, amplitude * 1.3, weight.numel()).reshape_as(
                    weight
                )
            )


def probe(output):
    """Use a spatially varying loss derivative to avoid cancellation of curls."""
    weights = torch.cos(
        torch.arange(output.numel(), dtype=output.dtype) / 7
    ).reshape_as(output)
    return (output * weights).mean()


class LagrangianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.original_rng = torch.get_rng_state()
        torch.manual_seed(17)

    def tearDown(self):
        torch.set_rng_state(self.original_rng)

    def assert_finite_nonzero_gradient(self, parameter):
        """Require an actual differentiable learning path for one parameter."""
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(parameter.grad.abs().max().item(), 0)


class AssemblyTests(LagrangianTests):
    def test_predictor_uses_fourier_layers_and_correction_uses_sno_layers(self):
        """This test aims to verify that build_lsno assigns the intended spectral layers to its two networks.

        Test ID: L01a
        Given: A model with two predictor blocks and two correction blocks.
        When: Inspect the spectral convolutions constructed in each network.
        Expect: Both predictor blocks use native SpectralConv and both correction blocks use SNOConv2d.
        Why: The learned transport predictor and the SNO correction have different spectral responsibilities.
        """
        model = build()
        self.assertEqual(len(model.predictor.operator.fno_blocks.convs), 2)
        self.assertEqual(len(model.core.fno_blocks.convs), 2)
        for convolution in model.predictor.operator.fno_blocks.convs:
            self.assertIsInstance(convolution, SpectralConv)
        for convolution in model.core.fno_blocks.convs:
            self.assertIsInstance(convolution, SNOConv2d)

    def test_correction_receives_warped_fields_and_fixed_periodic_coordinates(self):
        """This test aims to verify that LSNO appends four coordinates on the output grid after transporting the input.

        Test ID: L01b
        Given: Three input channels and a one-column horizontal lookup translation.
        When: Capture the correction network's input during a forward pass.
        Expect: Its first three channels equal the shifted fields; its remaining channels equal sin(x), cos(x), sin(y), cos(y) on the unchanged output grid, with automatic embedding disabled.
        Why: Warping coordinates or appending another coordinate convention changes the correction network's location information.
        """
        model = translated_model(2 / 10)
        captured = []
        handle = model.core.register_forward_pre_hook(
            lambda module, arguments: captured.append(arguments[0].detach())
        )
        field = values()
        try:
            model(field)
        finally:
            handle.remove()
        ax = 2 * math.pi * torch.arange(10) / 10
        ay = 2 * math.pi * torch.arange(8) / 8
        coordinates = torch.stack(
            (
                ax.sin().expand(8, 10),
                ax.cos().expand(8, 10),
                ay.sin()[:, None].expand(8, 10),
                ay.cos()[:, None].expand(8, 10),
            )
        )
        expected = torch.cat(
            (torch.roll(field, -1, -1), coordinates[None].repeat(2, 1, 1, 1)), dim=1
        )
        self.assertIsNone(model.core.positional_embedding)
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=3e-6)

    def test_initial_prediction_selects_residual_channels_in_declared_order(self):
        """This test aims to verify that an initialized LSNO returns the explicitly selected input channels.

        Test ID: L01c
        Given: Three distinct input channels and residual_channels=(2,0).
        When: Evaluate the model before changing its zero-initialized projections.
        Expect: The two output channels equal input channels two and zero in that order within interpolation roundoff.
        Why: Residual selection must not infer a time-history layout or assume the final channels are the targets.
        """
        field = values()
        torch.testing.assert_close(build()(field), field[:, [2, 0]], rtol=0, atol=3e-6)

    def test_repeated_residual_indices_repeat_the_requested_channel(self):
        """This test aims to verify that LSNO preserves repeated residual channel indices.

        Test ID: L01d
        Given: residual_channels=(1,1) and three distinct input channels.
        When: Evaluate the initialized model.
        Expect: Both output channels equal input channel one within interpolation roundoff.
        Why: Explicit output selection may intentionally reuse one observed field and must not silently deduplicate it.
        """
        field = values()
        torch.testing.assert_close(
            build(residual_channels=(1, 1))(field), field[:, [1, 1]], rtol=0, atol=3e-6
        )

    def test_disabled_residual_initializes_the_prediction_to_zero(self):
        """This test aims to verify that residual_channels=None disables the direct transported-field contribution.

        Test ID: L01e
        Given: Nonzero input fields and a model built with residual_channels=None.
        When: Evaluate its zero-initialized correction network.
        Expect: Every prediction value is exactly zero.
        Why: A correction-only model must not silently add an automatically chosen input field.
        """
        prediction = build(residual_channels=None)(values())
        torch.testing.assert_close(
            prediction, torch.zeros_like(prediction), rtol=0, atol=0
        )

    def test_learned_correction_is_added_to_the_selected_transported_channels(self):
        """This test aims to verify that LSNO adds the correction to the residual without changing either channel ordering.

        Test ID: L01f
        Given: A one-column transport, residual_channels=(2,0), zero correction weights and correction biases (0.5,-0.25).
        When: Evaluate the model.
        Expect: The prediction is the selected shifted input plus the corresponding constant bias in each output channel.
        Why: This independent additive answer catches a replaced residual, misplaced correction or incorrect output channel association.
        """
        model = translated_model(2 / 10)
        bias = torch.tensor([0.5, -0.25])
        with torch.no_grad():
            model.core.projection.fcs[-1].bias.copy_(bias)
        field = values()
        expected = torch.roll(field[:, [2, 0]], -1, -1) + bias[None, :, None, None]
        torch.testing.assert_close(model(field), expected, rtol=0, atol=3e-6)

    def test_auxiliary_outputs_use_the_declared_field_and_map_layouts(self):
        """This test aims to verify that LSNO exposes each transport stage with an unambiguous tensor layout.

        Test ID: L01g
        Given: A batch of two three-channel 8 by 10 fields and a model with two streams and two outputs.
        When: Request return_aux=True.
        Expect: Velocities have shape (2,2,2,8,10), displacement (2,2,8,10), grid (2,8,10,2), warped (2,3,8,10), and correction (2,2,8,10).
        Why: Training diagnostics need to distinguish stream, vector-component, field-channel and spatial axes correctly.
        """
        prediction, auxiliary = build()(values(), return_aux=True)
        shapes = dict(
            velocities=(2, 2, 2, 8, 10),
            displacement=(2, 2, 8, 10),
            grid=(2, 8, 10, 2),
            warped=(2, 3, 8, 10),
            correction=(2, 2, 8, 10),
        )
        self.assertEqual(set(auxiliary), set(shapes))
        for name, shape in shapes.items():
            with self.subTest(name=name):
                self.assertEqual(tuple(auxiliary[name].shape), shape)
        self.assertEqual(tuple(prediction.shape), (2, 2, 8, 10))

    def test_requesting_auxiliary_outputs_does_not_change_the_prediction(self):
        """This test aims to verify that LSNO diagnostics leave the prediction unchanged.

        Test ID: L01h
        Given: A model with both final projections set to nonzero weights and a fixed input.
        When: Evaluate once normally and once with return_aux=True.
        Expect: Both predictions are exactly equal.
        Why: Enabling diagnostics must not change model computation or introduce another transport pass.
        """
        model = build()
        activate(model)
        field = values()
        ordinary = model(field)
        diagnostic, _ = model(field, return_aux=True)
        torch.testing.assert_close(ordinary, diagnostic, rtol=0, atol=0)

    def test_auxiliary_tensors_retain_their_learning_paths(self):
        """This test aims to verify that LSNO returns differentiable transport and correction diagnostics.

        Test ID: L01i
        Given: A model with nonzero predictor and correction projections.
        When: Backpropagate a spatially varying loss from each auxiliary tensor separately.
        Expect: Velocities, displacement, grid and warped fields yield finite nonzero predictor-projection gradients; correction yields a finite nonzero correction-projection gradient.
        Why: Callers must be able to define transport and correction objectives without reimplementing the model or receiving detached diagnostics.
        """
        model = build()
        activate(model)
        for name in ("velocities", "displacement", "grid", "warped", "correction"):
            with self.subTest(name=name):
                model.zero_grad(set_to_none=True)
                _, auxiliary = model(values(), return_aux=True)
                probe(auxiliary[name]).backward()
                operator = (
                    model.core if name == "correction" else model.predictor.operator
                )
                self.assert_finite_nonzero_gradient(operator.projection.fcs[-1].weight)


class TransportAssemblyTests(LagrangianTests):
    def test_positive_lookup_translation_reads_the_same_next_pixel_in_every_channel(
        self,
    ):
        """This test aims to verify that LSNO transports all input channels with the same backward lookup map.

        Test ID: L02a
        Given: Three distinct fields and a prescribed positive horizontal velocity of one pixel per artificial time unit.
        When: Inspect the warped fields after the time-one transport.
        Expect: Every channel equals its circular shift by minus one column within 3e-6 absolute tolerance.
        Why: A backward lookup reads the next pixel and moves visible features left; its direction and shared-channel application must be consistent.
        """
        field = values()
        _, auxiliary = translated_model(2 / 10)(field, return_aux=True)
        torch.testing.assert_close(
            auxiliary["warped"], torch.roll(field, -1, -1), rtol=0, atol=3e-6
        )

    def test_two_half_pixel_maps_resample_the_original_field_only_after_composition(
        self,
    ):
        """This test aims to verify that LSNO samples the scientific field once after combining its maps.

        Test ID: L02b
        Given: Two maps each translating half a column and an alternating-column field.
        When: Apply the complete transport.
        Expect: The result is the original field shifted by exactly one column within 1e-5 absolute tolerance.
        Why: Resampling the field after each half-pixel step would smooth this alternating pattern instead of preserving its integer translation.
        """
        model = build()
        velocity = torch.zeros(1, 2, 2, 8, 10)
        velocity[:, :, 0] = 1 / 10
        model.predictor = FixedVelocities(velocity)
        field = (
            (2 * (torch.arange(10) % 2) - 1)
            .float()[None, None, None]
            .expand(2, 3, 8, 10)
        )
        _, auxiliary = model(field, return_aux=True)
        torch.testing.assert_close(
            auxiliary["warped"], torch.roll(field, -1, -1), rtol=0, atol=1e-5
        )

    def test_noncommuting_maps_apply_the_rightmost_map_first(self):
        """This test aims to verify that LSNO composes its stream maps in the declared order.

        Test ID: L02c
        Given: Map zero shifts x by a row-dependent integer-pixel shear and map one shifts y by one row.
        When: Inspect the combined displacement for exp(v0) composed after exp(v1).
        Expect: The x displacement uses the shear from the next row and the y displacement equals one row.
        Why: These maps do not commute; applying the shear before the vertical shift would use the wrong row's displacement.
        """
        model, shifts = shear_and_translation()
        _, auxiliary = model(values(), return_aux=True)
        expected = torch.zeros(2, 2, 8, 10)
        expected[:, 0] = torch.roll(shifts, -1)[:, None] * (2 / 10)
        expected[:, 1] = 2 / 8
        torch.testing.assert_close(
            auxiliary["displacement"], expected, rtol=0, atol=2e-6
        )

    def test_noncommuting_transport_reads_the_analytical_source_pixel(self):
        """This test aims to verify that LSNO's composed grid reads the correct original pixel.

        Test ID: L02d
        Given: A horizontal row-dependent integer shear followed in the composition by a one-row vertical lookup shift.
        When: Transport distinct multichannel fields.
        Expect: Output (i,j) reads input row i+1 and column j+shear(i+1), with both indices wrapped periodically.
        Why: Checking source pixels independently connects map composition, coordinate order and the final field sampler.
        """
        model, shifts = shear_and_translation()
        field = values()
        rows = (torch.arange(8) + 1) % 8
        columns = (torch.arange(10)[None] + shifts[rows, None]) % 10
        expected = field[:, :, rows[:, None], columns]
        _, auxiliary = model(field, return_aux=True)
        torch.testing.assert_close(auxiliary["warped"], expected, rtol=0, atol=6e-6)

    def test_displacements_retain_complete_wraps_while_field_lookups_are_periodic(self):
        """This test aims to verify that LSNO keeps unwrapped displacement values in its diagnostics.

        Test ID: L02e
        Given: A constant x velocity of 2.2 on a period-two grid with ten columns.
        When: Inspect the displacement and transported field.
        Expect: The displacement remains 2.2, while the field is shifted by one column because the complete period wraps.
        Why: Wrapping displacement values would erase the meaning of the composed map even though a periodic field lookup can hide that mistake.
        """
        field = values()
        _, auxiliary = translated_model(2.2)(field, return_aux=True)
        torch.testing.assert_close(
            auxiliary["displacement"][:, 0],
            torch.full((2, 8, 10), 2.2),
            rtol=0,
            atol=2e-6,
        )
        torch.testing.assert_close(
            auxiliary["warped"], torch.roll(field, -1, -1), rtol=0, atol=1e-5
        )

    def test_each_batch_item_uses_its_own_transport_map(self):
        """This test aims to verify that LSNO does not share the first sample's map across a batch.

        Test ID: L02f
        Given: Two copies of one field, with zero velocity for the first sample and one-column positive velocity for the second.
        When: Transport the batch together.
        Expect: The first field remains unchanged and the second is circularly shifted by minus one column.
        Why: Batched transport must preserve per-sample learned motion rather than broadcasting one predicted map.
        """
        model = build()
        velocity = torch.zeros(2, 2, 2, 8, 10)
        velocity[1, 0, 0] = 2 / 10
        model.predictor = FixedVelocities(velocity)
        field = values((1, 3, 8, 10)).repeat(2, 1, 1, 1)
        expected = torch.cat((field[:1], torch.roll(field[1:], -1, -1)))
        _, auxiliary = model(field, return_aux=True)
        torch.testing.assert_close(auxiliary["warped"], expected, rtol=0, atol=3e-6)

    def test_one_stream_transports_without_an_additional_map(self):
        """This test aims to verify that LSNO supports a single predicted transport map.

        Test ID: L02g
        Given: A model with n_streams=1 and a prescribed one-column positive lookup velocity.
        When: Evaluate the complete model before changing its zero correction.
        Expect: The prediction equals the selected input channels circularly shifted by minus one column.
        Why: A single stream has no inter-map composition loop and must not require an artificial second identity map.
        """
        model = build(n_streams=1)
        velocity = torch.zeros(1, 1, 2, 8, 10)
        velocity[:, 0, 0] = 2 / 10
        model.predictor = FixedVelocities(velocity)
        field = values()
        torch.testing.assert_close(
            model(field), torch.roll(field[:, [2, 0]], -1, -1), rtol=0, atol=3e-6
        )

    def test_fractional_field_lookup_uses_bicubic_interpolation(self):
        """This test aims to verify that LSNO samples its final scientific field bicubically.

        Test ID: L02h
        Given: An alternating-column field and a prescribed positive quarter-column lookup translation.
        When: Inspect the transported field after composing the maps.
        Expect: Each original value is multiplied by 0.6875 within 1e-5 absolute tolerance, the cubic coefficient -0.75 response at one quarter pixel.
        Why: Integer translations cannot distinguish interpolation modes; bilinear interpolation would give the incorrect multiplier 0.5 here.
        """
        model = translated_model(0.25 * 2 / 10)
        field = (
            (2 * (torch.arange(10) % 2) - 1)
            .float()[None, None, None]
            .expand(2, 3, 8, 10)
        )
        _, auxiliary = model(field, return_aux=True)
        torch.testing.assert_close(
            auxiliary["warped"], 0.6875 * field, rtol=0, atol=1e-5
        )


class LearningAndCheckpointTests(LagrangianTests):
    def test_correction_projection_can_learn_from_its_zero_initialization(self):
        """This test aims to verify that LSNO's initially zero correction has a trainable output projection.

        Test ID: L03a
        Given: An initialized model and a spatially varying linear loss on its prediction.
        When: Backpropagate once.
        Expect: The final correction weight receives a finite nonzero gradient.
        Why: Starting as a transported residual must not prevent the correction branch from beginning to learn.
        """
        model = build()
        probe(model(values())).backward()
        self.assert_finite_nonzero_gradient(model.core.projection.fcs[-1].weight)

    def test_transport_projection_can_learn_through_the_residual_at_initialization(
        self,
    ):
        """This test aims to verify that the initially stationary LSNO transport can learn through its residual branch.

        Test ID: L03b
        Given: Zero initial stream projections, nonzero scale, nonconstant fields and a spatially varying prediction loss.
        When: Backpropagate through the complete model.
        Expect: The predictor's final projection weight receives a finite nonzero gradient.
        Why: The derivative must cross the final field sampler and map composition even when the current map is identity.
        """
        model = build()
        probe(model(values())).backward()
        self.assert_finite_nonzero_gradient(
            model.predictor.operator.projection.fcs[-1].weight
        )

    def test_nonzero_projection_allows_learning_in_the_predictor_fourier_layers(self):
        """This test aims to verify that LSNO backpropagates through the full learned transport predictor.

        Test ID: L03c
        Given: Both output projections changed to nonzero weights.
        When: Backpropagate a spatially varying loss through prediction.
        Expect: The first native Fourier convolution in the predictor receives a finite nonzero gradient.
        Why: Differentiable curl, integration, composition and field interpolation must connect the final task to the predictor's internal weights.
        """
        model = build()
        activate(model)
        probe(model(values())).backward()
        self.assert_finite_nonzero_gradient(
            model.predictor.operator.fno_blocks.convs[0].weight.tensor
        )

    def test_nonzero_projection_allows_learning_in_the_sno_correction_layers(self):
        """This test aims to verify that LSNO backpropagates into its SNO spectral weights.

        Test ID: L03d
        Given: Both output projections changed to nonzero weights.
        When: Backpropagate a spatially varying loss through prediction.
        Expect: The first correction SNO convolution receives a finite nonzero gradient.
        Why: The correction must use trainable shearlet multipliers rather than a detached or bypassed spectral path.
        """
        model = build()
        activate(model)
        probe(model(values())).backward()
        self.assert_finite_nonzero_gradient(model.core.fno_blocks.convs[0].weight)

    def test_full_nonzero_model_preserves_input_autograd(self):
        """This test aims to verify that LSNO preserves differentiation with respect to its scientific input.

        Test ID: L03e
        Given: A requires_grad input and nonzero predictor and correction projections.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The input receives a finite nonzero gradient.
        Why: End-to-end objectives and composed models require the transport and correction to retain the input's computation graph.
        """
        model = build()
        activate(model)
        field = values().requires_grad_()
        probe(model(field)).backward()
        self.assert_finite_nonzero_gradient(field)

    def test_saved_checkpoint_replays_nonzero_transport_and_correction_exactly(self):
        """This test aims to verify that an ordinary LSNO state dictionary restores its complete nonzero prediction.

        Test ID: L03f
        Given: A model with nonzero final projections and a fixed input.
        When: Save its state, load with weights_only=True into an identically configured fresh model, and evaluate both.
        Expect: Predictions and diagnostic displacements are exactly equal in the same CPU environment.
        Why: Nested neuralop metadata, shearlet buffers and predictor state must all survive the parent module's checkpoint path.
        """
        original = build()
        activate(original)
        field = values()
        expected, expected_aux = original(field, return_aux=True)
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        restored = build()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        actual, actual_aux = restored(field, return_aux=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            actual_aux["displacement"], expected_aux["displacement"], rtol=0, atol=0
        )

    def test_checkpoint_rejects_changed_residual_channel_meaning(self):
        """This test aims to verify that LSNO checkpoints reject a different residual channel selection.

        Test ID: L03g
        Given: State saved with residual_channels=(2,0) and a fresh model using (0,2) or None.
        When: Load the saved state.
        Expect: ValueError identifies a configuration mismatch despite compatible learned tensor shapes.
        Why: The same weights can mean a different prediction when the direct input contribution changes.
        """
        state = build().state_dict()
        for residual in ((0, 2), None):
            with self.subTest(residual=residual):
                with self.assertRaisesRegex(ValueError, "configuration|residual"):
                    build(residual_channels=residual).load_state_dict(state)

    def test_checkpoint_rejects_a_changed_integration_depth(self):
        """This test aims to verify that LSNO checkpoints reject a different scaling-and-squaring depth.

        Test ID: L03h
        Given: State saved with steps=3 and a fresh model with steps=4.
        When: Load the saved state.
        Expect: ValueError identifies the configuration mismatch.
        Why: Integration depth changes the transported prediction without changing parameter shapes.
        """
        with self.assertRaisesRegex(ValueError, "configuration|steps"):
            build(steps=4).load_state_dict(build().state_dict())

    def test_checkpoint_rejects_changed_predictor_smoothing(self):
        """This test aims to verify that the full LSNO loader preserves the predictor's smoothing contract.

        Test ID: L03i
        Given: State saved with sigma=0.5 and a fresh model with sigma=0.75.
        When: Load the state through the full LSNO module.
        Expect: ValueError identifies a predictor configuration or sigma mismatch.
        Why: Parent checkpoint loading must not bypass child settings that alter the generated transport velocity.
        """
        with self.assertRaisesRegex(ValueError, "configuration|sigma"):
            build(sigma=0.75).load_state_dict(build().state_dict())

    def test_checkpoint_rejects_changed_correction_depth(self):
        """This test aims to verify that LSNO checkpoints require the saved correction architecture.

        Test ID: L03j
        Given: State saved from two correction blocks and a fresh model containing one correction block.
        When: Load the state.
        Expect: ValueError identifies the configuration mismatch.
        Why: Saved parameters must not be silently reinterpreted as a different correction network.
        """
        with self.assertRaisesRegex(ValueError, "configuration|layers"):
            build(n_layers=1).load_state_dict(build().state_dict())

    def test_disabled_residual_initially_blocks_predictor_projection_learning(self):
        """This test aims to verify that a correction-only LSNO initially blocks learning in its transport predictor.

        Test ID: L03k
        Given: residual_channels=None and the default zero correction projection.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The predictor's final projection weight receives an exactly zero gradient.
        Why: Without a residual, all prediction gradients reach transport through the zero correction weights, so this initialization needs the correction to start learning first.
        """
        model = build(residual_channels=None)
        probe(model(values())).backward()
        gradient = model.predictor.operator.projection.fcs[-1].weight.grad
        self.assertIsNotNone(gradient)
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


class ContractTests(LagrangianTests):
    def test_residual_indices_require_an_ordered_list_or_tuple(self):
        """This test aims to verify that build_lsno rejects ambiguous residual index containers.

        Test ID: L04a
        Given: residual_channels supplied as a scalar, a string, a set or an iterator.
        When: Build the model.
        Expect: TypeError identifies residual_channels.
        Why: Output channel meaning requires an explicit, reproducible order rather than implicit conversion.
        """
        for residual in (0, "2,0", {2, 0}, iter((2, 0))):
            with self.subTest(residual=repr(residual)):
                with self.assertRaisesRegex(TypeError, "residual_channels"):
                    build(residual_channels=residual)

    def test_residual_count_must_match_output_count(self):
        """This test aims to verify that build_lsno requires one residual index per output channel.

        Test ID: L04b
        Given: Two output channels and residual_channels equal to (), (0,) or (0,1,2).
        When: Build the model.
        Expect: ValueError identifies residual_channels.
        Why: A residual channel must never be broadcast or dropped to make an incompatible output declaration fit.
        """
        for residual in ((), (0,), (0, 1, 2)):
            with self.subTest(residual=residual):
                with self.assertRaisesRegex(ValueError, "residual_channels"):
                    build(residual_channels=residual)

    def test_residual_indices_require_python_integers(self):
        """This test aims to verify that build_lsno refuses noninteger residual channel indices.

        Test ID: L04c
        Given: An index replaced by True, 1.0, a string or None.
        When: Build the model.
        Expect: TypeError identifies residual_channels.
        Why: Boolean and coerced numeric indexing can silently select the wrong scientific input channel.
        """
        for index in (True, 1.0, "1", None):
            with self.subTest(index=index):
                with self.assertRaisesRegex(TypeError, "residual_channels"):
                    build(residual_channels=(index, 0))

    def test_residual_indices_must_name_existing_nonnegative_input_channels(self):
        """This test aims to verify that build_lsno rejects residual indices outside the input channel range.

        Test ID: L04d
        Given: Three input channels and a residual index equal to -1 or 3.
        When: Build the model.
        Expect: ValueError identifies residual_channels.
        Why: Negative indexing would reintroduce an implicit last-channel convention and out-of-range indices have no input meaning.
        """
        for index in (-1, 3):
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "residual_channels"):
                    build(residual_channels=(index, 0))

    def test_integration_depth_requires_a_python_integer(self):
        """This test aims to verify that build_lsno refuses noninteger integration depths.

        Test ID: L04e
        Given: steps supplied as True, 3.0, a string or None.
        When: Build the model.
        Expect: TypeError identifies steps.
        Why: The number of scaling-and-squaring stages must be an explicit count.
        """
        for steps in (True, 3.0, "3", None):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(TypeError, "steps"):
                    build(steps=steps)

    def test_integration_depth_stays_in_the_float32_normal_scaling_range(self):
        """This test aims to verify that build_lsno rejects integration depths outside zero through 126.

        Test ID: L04f
        Given: steps equal to -1 or 127.
        When: Build the float32 model.
        Expect: ValueError identifies steps.
        Why: Negative counts are meaningless and larger counts make the initial float32 scaling factor subnormal.
        """
        for steps in (-1, 127):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(ValueError, "steps"):
                    build(steps=steps)

    def test_spatial_axes_require_at_least_two_samples(self):
        """This test aims to verify that build_lsno rejects spatial axes with only one sample.

        Test ID: L04g
        Given: size=(1,10) or size=(8,1).
        When: Build the model.
        Expect: ValueError identifies the grid size or spatial axis.
        Why: The transport sampler requires two-dimensional periodic grids with at least two points per axis.
        """
        for size in ((1, 10), (8, 1)):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "size|height|width|axis"):
                    build(size=size)

    def test_model_height_must_be_even(self):
        """This test aims to verify that build_lsno rejects odd model heights.

        Test ID: L04h
        Given: A requested 7 by 10 grid.
        When: Build the complete model.
        Expect: ValueError identifies the even-height requirement.
        Why: The verified native Fourier predictor contract excludes odd-height inverse transforms.
        """
        with self.assertRaisesRegex(ValueError, "even"):
            build(size=(7, 10))

    def test_forward_requires_the_declared_fixed_grid(self):
        """This test aims to verify that LSNO rejects inputs whose grid differs from its fixed shearlet bank.

        Test ID: L04i
        Given: A model built for 8 by 10 and inputs sized 6 by 10 or 8 by 12.
        When: Evaluate the model.
        Expect: ValueError identifies size or spatial shape.
        Why: A fixed bank and its transport configuration must not be silently reused on a different grid.
        """
        model = build()
        for shape in ((2, 3, 6, 10), (2, 3, 8, 12)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "size|spatial|shape"):
                    model(values(shape))

    def test_forward_requires_the_declared_input_channel_count(self):
        """This test aims to verify that LSNO rejects a different number of scientific input channels.

        Test ID: L04j
        Given: A model built for three input channels and a two-channel field.
        When: Evaluate the model.
        Expect: ValueError identifies the required channel count.
        Why: Residual indices and both networks depend on the declared input channel meaning.
        """
        with self.assertRaisesRegex(ValueError, "channels"):
            build()(values((2, 2, 8, 10)))

    def test_forward_rejects_nonfinite_scientific_inputs(self):
        """This test aims to verify that LSNO rejects nonfinite input values before transport.

        Test ID: L04k
        Given: A field with one NaN, positive infinity or negative infinity.
        When: Evaluate the model.
        Expect: ValueError identifies finite values as required.
        Why: Invalid observations must not silently propagate through map prediction and resampling.
        """
        model = build()
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(invalid=invalid):
                field = values()
                field[0, 0, 0, 0] = invalid
                with self.assertRaisesRegex(ValueError, "finite"):
                    model(field)

    def test_forward_requires_float32_scientific_inputs(self):
        """This test aims to verify that LSNO rejects input precision outside its verified float32 contract.

        Test ID: L04l
        Given: Valid-shaped inputs converted to float64, float16 or integer values.
        When: Evaluate the model.
        Expect: TypeError identifies the required dtype.
        Why: Generic transport precision support must not imply that the native neuralop model supports the same precision modes.
        """
        model = build()
        for dtype in (torch.float64, torch.float16, torch.int64):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(TypeError, "float32|dtype"):
                    model(values().to(dtype))

    def test_builder_owns_the_mutable_residual_declaration(self):
        """This test aims to verify that build_lsno copies the caller's mutable residual declaration.

        Test ID: L04m
        Given: residual_channels=[2,0] passed to model construction.
        When: Change the caller list to [0,2] after construction.
        Expect: The model still reports residual_channels=(2,0).
        Why: Editing a caller's configuration container must not silently change an already constructed model's channel meaning.
        """
        residual = [2, 0]
        model = build(residual_channels=residual)
        residual[:] = [0, 2]
        self.assertEqual(model.residual_channels, (2, 0))

    def test_forward_does_not_modify_the_caller_input(self):
        """This test aims to verify that LSNO leaves its caller's scientific input unchanged.

        Test ID: L04n
        Given: Nonconstant input fields and nonzero predictor and correction projections.
        When: Run the complete forward pass with diagnostics.
        Expect: The input retains exactly its original values.
        Why: Reusing one observation across models or objectives requires transport to own its intermediate tensors.
        """
        model = build()
        activate(model)
        field = values()
        original = field.clone()
        model(field, return_aux=True)
        torch.testing.assert_close(field, original, rtol=0, atol=0)

    def test_forward_does_not_draw_from_the_global_random_stream(self):
        """This test aims to verify that LSNO forward evaluation consumes no random numbers.

        Test ID: L04o
        Given: A constructed model with nonzero projections and a saved PyTorch RNG state.
        When: Run its forward pass.
        Expect: The global RNG state remains exactly unchanged.
        Why: Repeated evaluation must not alter later experiment sampling or depend on hidden stochastic transport.
        """
        model = build()
        activate(model)
        state = torch.get_rng_state()
        model(values())
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)

    def test_builder_owns_the_mutable_grid_declaration(self):
        """This test aims to verify that build_lsno copies the caller's mutable grid declaration.

        Test ID: L04p
        Given: size=[8,10] passed to model construction.
        When: Change the caller list to [6,12] after construction.
        Expect: The model still reports size=(8,10).
        Why: Editing a caller's grid settings must not silently change the spatial contract of an already constructed model.
        """
        size = [8, 10]
        model = build(size=size)
        size[:] = [6, 12]
        self.assertEqual(model.size, (8, 10))

    def test_auxiliary_output_selection_requires_an_explicit_boolean(self):
        """This test aims to verify that LSNO refuses nonboolean return_aux settings.

        Test ID: L04q
        Given: return_aux supplied as zero, one, a string or None.
        When: Evaluate the model.
        Expect: TypeError identifies return_aux.
        Why: The forward return type must not depend on Python's implicit truth-value conversion of an unrelated object.
        """
        model = build()
        for setting in (0, 1, "yes", None):
            with self.subTest(return_aux=setting):
                with self.assertRaisesRegex(TypeError, "return_aux"):
                    model(values(), return_aux=setting)

    def test_forward_rejects_nonfinite_predictions(self):
        """This test aims to verify that LSNO rejects a nonfinite learned prediction even when its input is finite.

        Test ID: L04r
        Given: Finite scientific inputs and a correction output bias deliberately changed to positive infinity.
        When: Evaluate the complete model.
        Expect: ValueError identifies prediction values as requiring finiteness.
        Why: Valid observations do not guarantee valid learned parameters, so numerical failure must not be returned as a usable prediction.
        """
        model = build()
        with torch.no_grad():
            model.core.projection.fcs[-1].bias[0] = float("inf")
        with self.assertRaisesRegex(ValueError, "prediction.*finite"):
            model(values())


if __name__ == "__main__":
    unittest.main()
