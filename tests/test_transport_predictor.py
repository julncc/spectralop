"""Check periodic stream prediction and its independent numerical building blocks."""

import io
import math
from pathlib import Path
import sys
import unittest

from neuralop.layers.spectral_convolution import SpectralConv
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.transport_predictor import (
    StreamFunctionPredictor,
    periodic_coordinates,
    smooth_periodic,
    stream_velocity,
)


def values(shape=(2, 2, 8, 10), dtype=torch.float32):
    """Create deterministic bounded fields without drawing random values."""
    return torch.sin(torch.arange(math.prod(shape), dtype=dtype) / 11).reshape(shape)


def predictor(**changes):
    """Keep neuralop integration tests small while retaining multiple streams."""
    options = dict(
        in_channels=2,
        hidden_channels=4,
        n_modes=(4, 4),
        n_layers=2,
        n_streams=2,
        sigma=0.5,
        scale=2.0,
    )
    options.update(changes)
    return StreamFunctionPredictor(**options)


def phase(height, width, ky=1, kx=2, dtype=torch.float64):
    """Evaluate one explicitly prescribed discrete Fourier phase."""
    y = torch.arange(height, dtype=dtype)[:, None]
    x = torch.arange(width, dtype=dtype)[None, :]
    return 2 * math.pi * (ky * y / height + kx * x / width)


def gaussian_gain(length, mode, sigma):
    """Evaluate the scalar Fourier response of a normalized discrete Gaussian."""
    radius = math.ceil(3 * sigma)
    weights = [
        math.exp(-0.5 * (offset / sigma) ** 2) for offset in range(-radius, radius + 1)
    ]
    numerator = sum(
        weight * math.cos(2 * math.pi * mode * offset / length)
        for offset, weight in zip(range(-radius, radius + 1), weights)
    )
    return numerator / sum(weights)


def linear_probe(output):
    """Use a nonconstant probe so a curl does not cancel under spatial averaging."""
    probe = torch.sin(torch.arange(output.numel(), dtype=output.dtype) / 7).reshape_as(
        output
    )
    return (output * probe).mean()


def activate_projection(model):
    """Assign deterministic nonzero output weights without changing any other parameters."""
    weight = model.operator.projection.fcs[-1].weight
    with torch.no_grad():
        weight.copy_(
            torch.linspace(-0.3, 0.4, weight.numel(), dtype=weight.dtype).reshape_as(
                weight
            )
        )


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.original_rng = torch.get_rng_state()

    def tearDown(self):
        torch.set_rng_state(self.original_rng)


class CoordinateAndSmoothingTests(PredictorTests):
    def test_periodic_coordinate_channels_match_rectangular_trigonometric_landmarks(
        self,
    ):
        """This test aims to verify that periodic_coordinates orders its four periodic features correctly.

        Test ID: V01a
        Given: A two-batch field on a 6 by 4 grid.
        When: Construct its periodic coordinate channels.
        Expect: Channels contain sin(x phase), cos(x phase), sin(y phase), cos(y phase) with exact quarter-turn and sixth-turn landmarks.
        Why: Rectangular grids expose swapped axes, swapped channels and a duplicated periodic endpoint.
        """
        actual = periodic_coordinates(values((2, 3, 6, 4), torch.float64))
        sx = torch.tensor([0.0, 1.0, 0.0, -1.0], dtype=torch.float64)
        cx = torch.tensor([1.0, 0.0, -1.0, 0.0], dtype=torch.float64)
        sy = torch.tensor(
            [
                0.0,
                math.sqrt(3) / 2,
                math.sqrt(3) / 2,
                0.0,
                -math.sqrt(3) / 2,
                -math.sqrt(3) / 2,
            ],
            dtype=torch.float64,
        )
        cy = torch.tensor([1.0, 0.5, -0.5, -1.0, -0.5, 0.5], dtype=torch.float64)
        expected = torch.stack(
            (
                sx.expand(6, 4),
                cx.expand(6, 4),
                sy[:, None].expand(6, 4),
                cy[:, None].expand(6, 4),
            )
        )[None].expand(2, 4, 6, 4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-15)

    def test_coordinate_features_preserve_reference_precision_and_device(self):
        """This test aims to verify that periodic_coordinates inherits its reference field's dtype and device.

        Test ID: V01b
        Given: CPU fields in float32 and float64.
        When: Construct their coordinate features.
        Expect: Each result has the corresponding dtype and device.
        Why: Coordinate generation must not silently lower precision or move model inputs.
        """
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                field = values(dtype=dtype)
                coordinates = periodic_coordinates(field)
                self.assertEqual(coordinates.dtype, dtype)
                self.assertEqual(coordinates.device, field.device)

    def test_anisotropic_gaussian_impulse_wraps_across_both_seams(self):
        """This test aims to verify that smooth_periodic applies the normalized Gaussian with the declared axis widths.

        Test ID: V01c
        Given: An impulse at row zero, column zero on an 8 by 10 grid and sigma=(0.5,1.0).
        When: Smooth the impulse.
        Expect: Wrapped offsets receive the product of normalized exp(-r*r/(2*sigma*sigma)) weights with radii two and three.
        Why: An independent impulse response exposes wrong normalization, reversed axis widths and missing periodic padding.
        """
        field = torch.zeros(1, 1, 8, 10, dtype=torch.float64)
        field[0, 0, 0, 0] = 1
        offsets_y, offsets_x = range(-2, 3), range(-3, 4)
        wy = [math.exp(-0.5 * (offset / 0.5) ** 2) for offset in offsets_y]
        wx = [math.exp(-0.5 * offset**2) for offset in offsets_x]
        expected = torch.zeros_like(field)
        for row, py in zip(offsets_y, wy):
            for column, px in zip(offsets_x, wx):
                expected[0, 0, row % 8, column % 10] += py * px / (sum(wy) * sum(wx))
        torch.testing.assert_close(
            smooth_periodic(field, sigma=(0.5, 1.0)), expected, rtol=2e-14, atol=2e-15
        )

    def test_gaussian_smoothing_preserves_each_channel_constant(self):
        """This test aims to verify that smooth_periodic preserves the DC value in every batch and channel.

        Test ID: V01d
        Given: Six different constant fields across two batches and three channels.
        When: Smooth with sigma=1 in float32 and float64.
        Expect: Each constant survives within the dtype's floating-point roundoff.
        Why: A normalized smoothing kernel must neither change the mean of constants nor mix channels.
        """
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                field = (
                    torch.arange(1, 7, dtype=dtype)
                    .reshape(2, 3, 1, 1)
                    .expand(2, 3, 8, 10)
                )
                tolerance = 3e-6 if dtype == torch.float32 else 2e-14
                torch.testing.assert_close(
                    smooth_periodic(field, sigma=1.0), field, rtol=0, atol=tolerance
                )

    def test_sinusoidal_amplitude_matches_the_gaussian_frequency_response(self):
        """This test aims to verify that smooth_periodic attenuates a Fourier mode by the declared discrete kernel response.

        Test ID: V01e
        Given: A cosine with row mode two and column mode three on a 12 by 14 grid, with sigma=(0.75,1.25).
        When: Smooth the field.
        Expect: Its amplitude is multiplied by the product of independently summed one-dimensional cosine responses.
        Why: The complete spatial operation must agree with the analytical frequency response of its finite kernels.
        """
        field = phase(12, 14, ky=2, kx=3).cos()[None, None]
        gain = gaussian_gain(12, 2, 0.75) * gaussian_gain(14, 3, 1.25)
        torch.testing.assert_close(
            smooth_periodic(field, sigma=(0.75, 1.25)),
            gain * field,
            rtol=2e-13,
            atol=2e-14,
        )

    def test_default_smoothing_width_scales_with_each_grid_axis(self):
        """This test aims to verify that smooth_periodic resolves its default sigma from both spatial dimensions.

        Test ID: V01f
        Given: A nonconstant field on an 8 by 12 grid.
        When: Compare omitted sigma with the explicit pair (8/64,12/64).
        Expect: Both smoothed tensors are exactly equal.
        Why: The default physical smoothing width must remain consistent when rectangular grids are used.
        """
        field = values((2, 2, 8, 12), torch.float64)
        torch.testing.assert_close(
            smooth_periodic(field),
            smooth_periodic(field, sigma=(8 / 64, 12 / 64)),
            rtol=0,
            atol=0,
        )

    def test_zero_vertical_width_skips_vertical_smoothing(self):
        """This test aims to verify that smooth_periodic treats a zero axis width as an identity on that axis.

        Test ID: V01g
        Given: An 8 by 10 field equal to one along row two and zero elsewhere.
        When: Smooth with sigma=(0,1).
        Expect: The field remains unchanged within float64 roundoff.
        Why: A disabled vertical filter must not spread a row into its neighbors.
        """
        field = torch.zeros(1, 1, 8, 10, dtype=torch.float64)
        field[..., 2, :] = 1
        torch.testing.assert_close(
            smooth_periodic(field, sigma=(0.0, 1.0)), field, rtol=0, atol=2e-14
        )

    def test_periodic_coordinate_batches_have_independent_storage(self):
        """This test aims to verify that periodic_coordinates returns independently writable features for each batch item.

        Test ID: V01h
        Given: Coordinate features constructed for two input samples.
        When: Overwrite every feature value in the first sample.
        Expect: The second sample retains its original features exactly.
        Why: A shared expanded view would allow one sample's feature edit to corrupt another sample.
        """
        coordinates = periodic_coordinates(values())
        second = coordinates[1].clone()
        coordinates[0].zero_()
        torch.testing.assert_close(coordinates[1], second, rtol=0, atol=0)


class CurlTests(PredictorTests):
    def test_sinusoidal_stream_has_the_correct_discrete_curl_amplitudes(self):
        """This test aims to verify that stream_velocity uses the correct curl signs and period-two finite-difference scales.

        Test ID: V02a
        Given: sin(2*pi*(row/10+2*column/14)) as one stream on a 10 by 14 grid.
        When: Compute its velocity.
        Expect: v_x=5*sin(2*pi/10)*cos(phase) and v_y=-7*sin(4*pi/14)*cos(phase).
        Why: Reversing x/y, changing the curl sign or using an endpoint-inclusive spacing changes these amplitudes.
        """
        angle = phase(10, 14)
        expected = torch.stack(
            (
                5 * math.sin(2 * math.pi / 10) * angle.cos(),
                -7 * math.sin(4 * math.pi / 14) * angle.cos(),
            )
        )[None, None]
        torch.testing.assert_close(
            stream_velocity(angle.sin()[None, None]), expected, rtol=3e-14, atol=3e-14
        )

    def test_discrete_divergence_of_the_stream_curl_is_zero(self):
        """This test aims to verify that stream_velocity produces zero divergence under the same centered periodic derivatives.

        Test ID: V02b
        Given: Nonconstant streams across two batches and three stream channels on a 9 by 10 grid.
        When: Differentiate the resulting x velocity in x and y velocity in y, then add.
        Expect: Every discrete divergence value is zero within 3e-14 absolute tolerance.
        Why: The centered derivative operators commute, which is the discrete incompressibility guarantee of this construction.
        """
        velocity = stream_velocity(values((2, 3, 9, 10), torch.float64))
        vx, vy = velocity[:, :, 0], velocity[:, :, 1]
        divergence = (torch.roll(vx, -1, -1) - torch.roll(vx, 1, -1)) * 10 / 4
        divergence += (torch.roll(vy, -1, -2) - torch.roll(vy, 1, -2)) * 9 / 4
        torch.testing.assert_close(
            divergence, torch.zeros_like(divergence), rtol=0, atol=3e-14
        )

    def test_stream_channels_produce_independent_velocities(self):
        """This test aims to verify that stream_velocity keeps each stream channel independent.

        Test ID: V02c
        Given: Three streams containing f, 2*f and zero in each of two batches.
        When: Compute all velocities together.
        Expect: Shape (2,3,2,8,10), the second velocity is twice the first, and the third is zero.
        Why: Multiple predicted stream functions represent distinct maps rather than channels to be summed.
        """
        field = values((2, 1, 8, 10), torch.float64)
        streams = torch.cat((field, 2 * field, torch.zeros_like(field)), dim=1)
        velocity = stream_velocity(streams)
        self.assertEqual(tuple(velocity.shape), (2, 3, 2, 8, 10))
        torch.testing.assert_close(velocity[:, 1], 2 * velocity[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(
            velocity[:, 2], torch.zeros_like(velocity[:, 2]), rtol=0, atol=0
        )

    def test_constant_stream_offsets_have_zero_velocity(self):
        """This test aims to verify that stream_velocity removes spatially constant stream offsets.

        Test ID: V02d
        Given: Distinct constant stream values in each batch and channel.
        When: Compute the curl.
        Expect: Every velocity component is exactly zero.
        Why: Stream-function offsets have no physical effect and a projection bias cannot create transport by itself.
        """
        streams = (
            torch.arange(6, dtype=torch.float64).reshape(2, 3, 1, 1).expand(2, 3, 8, 10)
        )
        velocity = stream_velocity(streams)
        torch.testing.assert_close(velocity, torch.zeros_like(velocity), rtol=0, atol=0)

    def test_periodic_stream_velocities_have_zero_spatial_mean(self):
        """This test aims to verify that stream_velocity cannot produce a uniform drift component.

        Test ID: V02e
        Given: Nonconstant periodic streams across two batches and three channels on a 9 by 10 grid.
        When: Compute each velocity component's mean over both spatial axes.
        Expect: Every mean equals zero within 3e-15 absolute tolerance.
        Why: Periodic centered derivatives telescope to zero, which limits the motions a pure stream-function predictor can represent.
        """
        velocity = stream_velocity(values((2, 3, 9, 10), torch.float64))
        means = velocity.mean((-2, -1))
        torch.testing.assert_close(means, torch.zeros_like(means), rtol=0, atol=3e-15)

    def test_even_axis_nyquist_streams_have_zero_centered_derivative(self):
        """This test aims to verify that stream_velocity annihilates the Nyquist checkerboard of either even spatial axis.

        Test ID: V02f
        Given: One stream alternates -1,+1 across columns and another across rows on an 8 by 10 grid.
        When: Compute their velocities.
        Expect: Every velocity value is exactly zero.
        Why: Opposite centered neighbors coincide for Nyquist modes; this finite-difference nullspace differs from a general continuous derivative.
        """
        horizontal = (2 * (torch.arange(10) % 2) - 1).to(torch.float64).expand(8, 10)
        vertical = (
            (2 * (torch.arange(8) % 2) - 1).to(torch.float64)[:, None].expand(8, 10)
        )
        velocity = stream_velocity(torch.stack((horizontal, vertical))[None])
        torch.testing.assert_close(velocity, torch.zeros_like(velocity), rtol=0, atol=0)


class HelperContractTests(PredictorTests):
    def test_helpers_reject_nonfinite_reference_fields(self):
        """This test aims to verify that the stream helpers reject nonfinite field values explicitly.

        Test ID: V03a
        Given: A field containing NaN or either infinity at one location.
        When: Call periodic_coordinates, smooth_periodic or stream_velocity.
        Expect: ValueError identifies nonfinite values.
        Why: Invalid data must not enter feature construction, smoothing or differentiation silently.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            field = values(dtype=torch.float64)
            field[0, 0, 0, 0] = value
            for function in (periodic_coordinates, smooth_periodic, stream_velocity):
                with self.subTest(value=value, function=function.__name__):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        function(field)

    def test_smoothing_widths_require_real_numbers(self):
        """This test aims to verify that smooth_periodic rejects nonnumeric smoothing widths.

        Test ID: V03b
        Given: Sigma supplied as True, a string, a mapping or a pair containing a complex number.
        When: Smooth a valid field.
        Expect: TypeError identifies sigma.
        Why: Kernel widths must not depend on implicit conversion or ambiguous containers.
        """
        for sigma in (True, "1", {}, (1.0, 1j)):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(TypeError, "sigma"):
                    smooth_periodic(values(dtype=torch.float64), sigma=sigma)

    def test_smoothing_widths_must_be_nonnegative_and_finite(self):
        """This test aims to verify that smooth_periodic rejects widths outside the finite nonnegative range.

        Test ID: V03c
        Given: Scalar or axis-specific sigma values containing a negative number, NaN or infinity.
        When: Smooth a valid field.
        Expect: ValueError identifies sigma.
        Why: Invalid widths cannot define the finite normalized Gaussian kernel.
        """
        for sigma in (
            -1.0,
            float("nan"),
            float("inf"),
            (-0.5, 1.0),
            (1.0, float("inf")),
        ):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(ValueError, "sigma"):
                    smooth_periodic(values(dtype=torch.float64), sigma=sigma)

    def test_axis_specific_smoothing_requires_exactly_two_widths(self):
        """This test aims to verify that smooth_periodic rejects incomplete or extra axis widths.

        Test ID: V03d
        Given: Sigma declared as (), (1,) or (1,1,1).
        When: Smooth a two-dimensional field.
        Expect: ValueError identifies sigma.
        Why: Each spatial axis needs exactly one declared width.
        """
        for sigma in ((), (1.0,), (1.0, 1.0, 1.0)):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(ValueError, "sigma"):
                    smooth_periodic(values(dtype=torch.float64), sigma=sigma)

    def test_smoothing_rejects_a_radius_larger_than_its_axis(self):
        """This test aims to verify that smooth_periodic rejects a kernel exceeding its supported circular-padding radius.

        Test ID: V03e
        Given: A 4 by 6 field with sigma=(2,0) or sigma=(0,3).
        When: Construct the smoothing stencil.
        Expect: ValueError identifies the excessive radius or sigma before padding executes.
        Why: The requested radii six and nine exceed their respective axis lengths.
        """
        for sigma in ((2.0, 0.0), (0.0, 3.0)):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(ValueError, "radius|sigma|axis"):
                    smooth_periodic(values((1, 1, 4, 6), torch.float64), sigma=sigma)

    def test_zero_smoothing_returns_an_owned_copy(self):
        """This test aims to verify that smooth_periodic with zero widths returns independent storage.

        Test ID: V03f
        Given: A nonconstant field and sigma=0.
        When: Smooth, verify equal values, then clear the returned tensor.
        Expect: Smoothing initially equals the field exactly and clearing the result leaves the input unchanged.
        Why: Disabling smoothing must not expose caller-owned data through a mutable alias.
        """
        field = values(dtype=torch.float64)
        expected = field.clone()
        result = smooth_periodic(field, sigma=0.0)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        result.zero_()
        torch.testing.assert_close(field, expected, rtol=0, atol=0)

    def test_smoothing_gradient_matches_finite_differences(self):
        """This test aims to verify that smooth_periodic differentiates its input through periodic filtering.

        Test ID: V03g
        Given: A float64 4 by 5 field requiring gradients and sigma=(0.5,0.5).
        When: Run centered-difference gradcheck with step 1e-6.
        Expect: Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
        Why: The smoothing stage must preserve the learning path from velocity to predicted streams.
        """
        field = values((1, 1, 4, 5), torch.float64).requires_grad_()
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: smooth_periodic(x, sigma=(0.5, 0.5)),
                (field,),
                eps=1e-6,
                atol=1e-7,
                rtol=1e-5,
                fast_mode=True,
            )
        )

    def test_stream_curl_gradient_matches_finite_differences(self):
        """This test aims to verify that stream_velocity differentiates each stream field correctly.

        Test ID: V03h
        Given: Two float64 stream channels on a 4 by 5 grid requiring gradients.
        When: Run centered-difference gradcheck with step 1e-6.
        Expect: Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
        Why: Predicting differentiable velocities requires retaining gradients through both centered derivatives.
        """
        streams = values((1, 2, 4, 5), torch.float64).requires_grad_()
        self.assertTrue(
            torch.autograd.gradcheck(
                stream_velocity,
                (streams,),
                eps=1e-6,
                atol=1e-7,
                rtol=1e-5,
                fast_mode=True,
            )
        )

    def test_helpers_leave_their_input_fields_unchanged(self):
        """This test aims to verify that the stream helpers do not overwrite caller-owned fields.

        Test ID: V03i
        Given: A field and an exact copy of its values.
        When: Construct coordinates, smooth the field and compute its curl.
        Expect: The original field still equals the copy exactly.
        Why: The same tensors may be reused in model branches and regularization calculations.
        """
        field = values(dtype=torch.float64)
        before = field.clone()
        periodic_coordinates(field)
        smooth_periodic(field, sigma=0.5)
        stream_velocity(field)
        torch.testing.assert_close(field, before, rtol=0, atol=0)

    def test_stream_velocity_rejects_overflow_from_finite_stream_values(self):
        """This test aims to verify that stream_velocity rejects nonfinite derivative arithmetic even for finite inputs.

        Test ID: V03j
        Given: A four-column stream with the dtype maximum in column zero and its negative in column two.
        When: Compute the centered derivative at column one in float32 and float64.
        Expect: ValueError identifies a nonfinite velocity rather than returning the overflowing difference.
        Why: Subtracting two finite stream values can exceed the output dtype's range.
        """
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                streams = torch.zeros(1, 1, 4, 4, dtype=dtype)
                streams[..., 0] = torch.finfo(dtype).max
                streams[..., 2] = -torch.finfo(dtype).max
                with self.assertRaisesRegex(ValueError, "finite"):
                    stream_velocity(streams)


class PredictorComputationTests(PredictorTests):
    def test_initial_prediction_is_zero_for_every_stream(self):
        """This test aims to verify that StreamFunctionPredictor initially produces identity-generating velocities.

        Test ID: V04a
        Given: A fresh predictor requesting three streams and a two-batch 8 by 10 input.
        When: Predict velocities.
        Expect: A float32 tensor of shape (2,3,2,8,10) containing only zeros.
        Why: A zero-initialized predictor should begin without moving any input field.
        """
        result = predictor(n_streams=3)(values())
        self.assertEqual(tuple(result.shape), (2, 3, 2, 8, 10))
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)

    def test_last_projection_weights_and_bias_are_zero_at_initialization(self):
        """This test aims to verify that StreamFunctionPredictor explicitly zeros both final projection tensors.

        Test ID: V04b
        Given: A freshly initialized predictor.
        When: Inspect its final native projection layer.
        Expect: Both weight and bias contain only zeros.
        Why: Zero velocities alone would not detect a nonzero constant stream bias, which the curl removes.
        """
        output_layer = predictor().operator.projection.fcs[-1]
        self.assertTrue(
            torch.equal(output_layer.weight, torch.zeros_like(output_layer.weight))
        )
        self.assertTrue(
            torch.equal(output_layer.bias, torch.zeros_like(output_layer.bias))
        )

    def test_final_projection_weight_can_learn_from_the_initial_zero_velocity(self):
        """This test aims to verify that StreamFunctionPredictor can start learning despite its zero initial output.

        Test ID: V04c
        Given: A fresh predictor and a nonconstant linear probe of its velocity output.
        When: Backpropagate that probe.
        Expect: The final projection weight receives a finite nonzero gradient.
        Why: A squared norm of zero output has zero derivative and would be an invalid learnability test.
        """
        torch.manual_seed(17)
        model = predictor()
        linear_probe(model(values())).backward()
        gradient = model.operator.projection.fcs[-1].weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 1e-8)

    def test_zero_output_weight_initially_blocks_input_and_earlier_gradients(self):
        """This test aims to verify that StreamFunctionPredictor has the expected upstream gradient behavior at zero initialization.

        Test ID: V04d
        Given: A fresh predictor, an input requiring gradients and a nonconstant linear output probe.
        When: Backpropagate the probe before changing the zero output weight.
        Expect: Input and first spectral-layer gradients are exactly zero.
        Why: The final zero matrix blocks those paths initially; this must not be mistaken for a permanently detached graph.
        """
        model = predictor()
        field = values().requires_grad_()
        linear_probe(model(field)).backward()
        self.assertIsNotNone(field.grad)
        self.assertTrue(torch.equal(field.grad, torch.zeros_like(field.grad)))
        spectral = model.operator.fno_blocks.convs[0].weight.tensor
        self.assertIsNotNone(spectral.grad)
        self.assertTrue(torch.equal(spectral.grad, torch.zeros_like(spectral.grad)))

    def test_nonzero_output_weight_enables_upstream_and_scale_gradients(self):
        """This test aims to verify that StreamFunctionPredictor retains trainable input, spectral and scale paths after activation.

        Test ID: V04e
        Given: A predictor whose final projection weights are changed to deterministic nonzero values.
        When: Backpropagate a nonconstant linear output probe.
        Expect: Input, first spectral-weight and scale gradients are finite and nonzero.
        Why: The model must remain trainable beyond its initial output projection, while constant stream biases remain a curl nullspace.
        """
        torch.manual_seed(17)
        model = predictor()
        activate_projection(model)
        field = values().requires_grad_()
        linear_probe(model(field)).backward()
        gradients = (
            field.grad,
            model.operator.fno_blocks.convs[0].weight.tensor.grad,
            model.scale.grad,
        )
        for index, gradient in enumerate(gradients):
            with self.subTest(path=index):
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 1e-9)

    def test_native_lifting_receives_only_fields_and_four_periodic_features(self):
        """This test aims to verify that StreamFunctionPredictor supplies exactly four periodic coordinate channels to native neuralop.

        Test ID: V04f
        Given: A two-input-channel predictor and an 8 by 10 field.
        When: Capture the tensor entering the native lifting layer during prediction.
        Expect: It contains the two original channels followed by four periodic features, with no additional positional embedding.
        Why: An extra raw coordinate grid would change the requested periodic architecture.
        """
        model = predictor()
        field = values()
        captured = []
        hook = model.operator.lifting.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone())
        )
        try:
            model(field)
        finally:
            hook.remove()
        self.assertIsNone(model.operator.positional_embedding)
        self.assertEqual(len(captured), 1)
        expected = torch.cat((field, periodic_coordinates(field)), dim=1)
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)

    def test_predictor_scales_and_smooths_prescribed_streams_before_their_curl(self):
        """This test aims to verify that StreamFunctionPredictor combines its scale, Gaussian and curl with the declared signs.

        Test ID: V04g
        Given: A predictor whose operator returns one known sine stream, with scale=-2 and sigma=(0.5,1).
        When: Predict velocity on an 8 by 10 grid.
        Expect: The analytical discrete curl is multiplied by -2 and the independently computed Gaussian frequency gain.
        Why: Individually correct helpers must also be connected with the correct scaling and axis conventions.
        """
        angle = phase(8, 10, ky=1, kx=1, dtype=torch.float32)

        class PrescribedStream(nn.Module):
            def forward(self, field):
                return angle.sin()[None, None].expand(field.shape[0], 1, 8, 10)

        model = predictor(n_streams=1, sigma=(0.5, 1.0), scale=-2.0)
        model.operator = PrescribedStream()
        gain = -2 * gaussian_gain(8, 1, 0.5) * gaussian_gain(10, 1, 1.0)
        expected = gain * torch.stack(
            (
                4 * math.sin(2 * math.pi / 8) * angle.cos(),
                -5 * math.sin(2 * math.pi / 10) * angle.cos(),
            )
        )[None, None].expand(2, 1, 2, 8, 10)
        torch.testing.assert_close(model(values()), expected, rtol=2e-5, atol=3e-6)

    def test_predictor_uses_native_fourier_layers_in_every_block(self):
        """This test aims to verify that StreamFunctionPredictor uses neuralop's native Fourier convolution throughout its operator.

        Test ID: V04h
        Given: A predictor requested with two Fourier blocks.
        When: Inspect the two spectral layers inside its native operator.
        Expect: Both have exactly the SpectralConv type supplied by neuralop.
        Why: The velocity predictor must reuse the selected backend rather than silently substitute a custom spectral layer.
        """
        layers = predictor().operator.fno_blocks.convs
        self.assertEqual(len(layers), 2)
        self.assertTrue(all(type(layer) is SpectralConv for layer in layers))

    def test_zero_initial_scale_blocks_learning_through_the_zero_projection(self):
        """This test aims to verify that StreamFunctionPredictor documents the blocked learning path when both scale and projection start at zero.

        Test ID: V04i
        Given: A fresh predictor with scale=0 and its default zero final projection.
        When: Backpropagate a nonconstant linear probe of its velocity output.
        Expect: Every model parameter receives an exactly zero gradient.
        Why: Zero scale blocks projection updates while zero streams block scale updates, so this initialization cannot learn from velocity loss alone.
        """
        model = predictor(scale=0.0)
        linear_probe(model(values())).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(
                    torch.equal(parameter.grad, torch.zeros_like(parameter.grad))
                )

    def test_prediction_does_not_consume_random_values(self):
        """This test aims to verify that StreamFunctionPredictor evaluation leaves the CPU RNG stream unchanged.

        Test ID: V04j
        Given: An already constructed predictor with nonzero output weights and the current RNG state.
        When: Predict velocities from deterministic fields.
        Expect: The RNG state is exactly unchanged.
        Why: Forward evaluation and its numerical helpers have no stochastic policy.
        """
        model = predictor()
        activate_projection(model)
        before = torch.get_rng_state()
        model(values())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


class PredictorStateAndValidationTests(PredictorTests):
    def test_serialized_checkpoint_restores_nonzero_predictions(self):
        """This test aims to verify that StreamFunctionPredictor preserves learned predictions through serialization.

        Test ID: V05a
        Given: A predictor with activated output weights saved to an in-memory checkpoint.
        When: Deserialize with weights_only=True and load into a matching fresh predictor.
        Expect: Predictions on the same input are exactly equal.
        Why: The nested native model, learned scale and plain configuration must replay without executable checkpoint metadata.
        """
        original = predictor()
        activate_projection(original)
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        saved = torch.load(stream, weights_only=True)
        restored = predictor()
        restored.load_state_dict(saved.copy(), strict=True)
        torch.testing.assert_close(
            restored(values()), original(values()), rtol=0, atol=0
        )

    def test_checkpoint_rejects_a_different_smoothing_configuration(self):
        """This test aims to verify that StreamFunctionPredictor rejects checkpoints with a different smoothing policy.

        Test ID: V05b
        Given: Equal-shaped predictors constructed with sigma=0.5 and sigma=1.
        When: Load the first state into the second.
        Expect: An error identifies incompatible configuration or sigma.
        Why: Equal parameter shapes do not establish equal velocity construction.
        """
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "configuration|sigma|match"
        ):
            predictor(sigma=1.0).load_state_dict(
                predictor(sigma=0.5).state_dict(), strict=True
            )

    def test_checkpoint_restores_learned_scale_independently_of_its_initial_value(self):
        """This test aims to verify that StreamFunctionPredictor treats scale as learned state rather than fixed configuration.

        Test ID: V05c
        Given: A saved predictor whose scale was changed to 3.5 and a fresh predictor initialized with scale=-7.
        When: Load the saved state.
        Expect: The restored learned scale equals 3.5 exactly without a configuration error.
        Why: Training updates the scalar parameter, so its initialization must not prohibit checkpoint reuse.
        """
        original = predictor(scale=2.0)
        with torch.no_grad():
            original.scale.fill_(3.5)
        restored = predictor(scale=-7.0)
        restored.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(float(restored.scale.detach()), 3.5)

    def test_predictor_copies_the_caller_sigma_list(self):
        """This test aims to verify that StreamFunctionPredictor owns its smoothing declaration.

        Test ID: V05d
        Given: A caller-owned sigma=[0.5,0.75] used to construct an activated predictor.
        When: Replace the list's contents after recording a prediction.
        Expect: Sigma remains the immutable pair (0.5,0.75) and the prediction remains exactly unchanged.
        Why: Later experiment-configuration edits must not silently change an existing predictor.
        """
        sigma = [0.5, 0.75]
        model = predictor(sigma=sigma)
        activate_projection(model)
        expected = model(values())
        sigma[:] = [1.0, 1.0]
        self.assertEqual(model.sigma, (0.5, 0.75))
        torch.testing.assert_close(model(values()), expected, rtol=0, atol=0)

    def test_predictor_rejects_an_undeclared_input_channel_count(self):
        """This test aims to verify that StreamFunctionPredictor rejects inputs with the wrong number of channels.

        Test ID: V05e
        Given: A two-channel predictor and a three-channel field.
        When: Predict velocities.
        Expect: ValueError identifies the channel mismatch.
        Why: Coordinate augmentation must not conceal a mismatch in the supplied scientific fields.
        """
        with self.assertRaisesRegex(ValueError, "channel"):
            predictor()(values((2, 3, 8, 10)))

    def test_predictor_rejects_float64_model_inputs(self):
        """This test aims to verify that StreamFunctionPredictor enforces its native backbone's float32 input contract.

        Test ID: V05f
        Given: A valid float64 field supplied to the model.
        When: Predict velocities.
        Expect: TypeError identifies float32.
        Why: Float64 numerical helper support does not imply float64 support in the pinned neuralop backbone.
        """
        with self.assertRaisesRegex(TypeError, "float32"):
            predictor()(values(dtype=torch.float64))

    def test_predictor_rejects_odd_heights(self):
        """This test aims to verify that StreamFunctionPredictor retains the native backbone's even-height restriction.

        Test ID: V05g
        Given: An otherwise valid field with height seven and width ten.
        When: Predict velocities.
        Expect: ValueError identifies the even-height requirement.
        Why: The pinned backend's odd-height inverse-spectrum shift is outside the verified model contract.
        """
        with self.assertRaisesRegex(ValueError, "even"):
            predictor()(values((2, 2, 7, 10)))

    def test_predictor_rejects_nonfinite_input_fields(self):
        """This test aims to verify that StreamFunctionPredictor rejects nonfinite input data before prediction.

        Test ID: V05h
        Given: A field with NaN or infinity at one point.
        When: Predict velocities.
        Expect: ValueError identifies nonfinite values.
        Why: Invalid scientific fields must not propagate into learned maps silently.
        """
        model = predictor()
        for bad in (float("nan"), float("inf")):
            field = values()
            field[0, 0, 0, 0] = bad
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "finite"):
                    model(field)

    def test_predictor_rejects_nonfinite_learned_scale(self):
        """This test aims to verify that StreamFunctionPredictor detects a nonfinite learned scale during evaluation.

        Test ID: V05i
        Given: A predictor whose scalar parameter is overwritten with infinity.
        When: Predict velocities from a finite field.
        Expect: ValueError identifies nonfinite state or output.
        Why: Finite initialization does not guarantee that later training updates remain finite.
        """
        model = predictor()
        with torch.no_grad():
            model.scale.fill_(float("inf"))
        with self.assertRaisesRegex(ValueError, "finite"):
            model(values())

    def test_predictor_rejects_module_conversion_to_float64(self):
        """This test aims to verify that StreamFunctionPredictor rejects unsupported parameter precision explicitly.

        Test ID: V05j
        Given: A predictor converted with double() and a valid float32 input.
        When: Predict velocities.
        Expect: TypeError identifies the float32 model-state requirement.
        Why: A low-level convolution dtype error would obscure the model's supported precision contract.
        """
        with self.assertRaisesRegex(TypeError, "float32"):
            predictor().double()(values())

    def test_initial_scale_requires_a_real_number(self):
        """This test aims to verify that StreamFunctionPredictor rejects ambiguous initial scale types.

        Test ID: V05k
        Given: Scale supplied as True, a string, a complex number or None.
        When: Construct the predictor.
        Expect: TypeError identifies scale.
        Why: The learned scalar's initialization must not depend on implicit coercion.
        """
        for scale in (True, "2", 2j, None):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(TypeError, "scale"):
                    predictor(scale=scale)

    def test_initial_scale_must_be_finite_and_representable(self):
        """This test aims to verify that StreamFunctionPredictor rejects nonfinite float32 scale initialization.

        Test ID: V05l
        Given: Scale supplied as NaN, infinity or the finite real value 1e100.
        When: Construct the predictor's float32 scalar parameter.
        Expect: ValueError identifies scale or nonfinite values.
        Why: A finite Python number may still overflow when stored in the model's precision.
        """
        for scale in (float("nan"), float("inf"), 1e100):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "scale|finite"):
                    predictor(scale=scale)

    def test_default_constructor_uses_the_declared_predictor_profile(self):
        """This test aims to verify that StreamFunctionPredictor constructs its documented default profile.

        Test ID: V05m
        Given: Only in_channels=2 supplied to the constructor.
        When: Inspect the native operator and predictor settings.
        Expect: Width eight, three Fourier blocks, modes (8,8), two streams, sigma=None and learned scale initialized to 20.
        Why: A minimal constructor call must select the declared reproducible architecture and numerical defaults.
        """
        model = StreamFunctionPredictor(in_channels=2)
        self.assertEqual(model.operator.hidden_channels, 8)
        self.assertEqual(len(model.operator.fno_blocks.convs), 3)
        self.assertEqual(tuple(model.operator.n_modes), (8, 8))
        self.assertEqual(model.n_streams, 2)
        self.assertIsNone(model.sigma)
        self.assertEqual(float(model.scale.detach()), 20.0)

    def test_input_and_stream_counts_require_python_integers(self):
        """This test aims to verify that StreamFunctionPredictor rejects noninteger input and stream counts before augmentation.

        Test ID: V05n
        Given: in_channels or n_streams supplied as True, 2.0, "2" or None.
        When: Construct the predictor.
        Expect: TypeError identifies the offending count.
        Why: Adding four coordinate channels must not turn a boolean input count into an apparently valid architecture.
        """
        for name in ("in_channels", "n_streams"):
            for value in (True, 2.0, "2", None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(TypeError, name):
                        predictor(**{name: value})

    def test_stream_count_must_be_positive(self):
        """This test aims to verify that StreamFunctionPredictor requires at least one stream function.

        Test ID: V05o
        Given: n_streams=0 or n_streams=-1.
        When: Construct the predictor.
        Expect: ValueError identifies n_streams.
        Why: An empty or negative collection cannot define the requested velocity maps.
        """
        for count in (0, -1):
            with self.subTest(n_streams=count):
                with self.assertRaisesRegex(ValueError, "n_streams"):
                    predictor(n_streams=count)


if __name__ == "__main__":
    unittest.main()
