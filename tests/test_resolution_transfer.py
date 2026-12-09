"""Check reference-frequency transfer and physical transport smoothing."""

from copy import deepcopy
import io
import math
import unittest
from unittest.mock import patch

import torch

from spectralop.layers.sno_convolution import SNOConv2d
from spectralop.models.lagrangian import build_lfno, build_lsno
from spectralop.models.sno import build_sno
from spectralop.models.transport_predictor import StreamFunctionPredictor, smooth_periodic, stream_velocity


def mode(size, ky=1, kx=2):
    """Sample one physical cosine without including a periodic endpoint."""
    y = torch.arange(size[0], dtype=torch.float32) / size[0]
    x = torch.arange(size[1], dtype=torch.float32) / size[1]
    return torch.cos(2 * math.pi * (ky * y[:, None] + kx * x[None, :]))[None, None]


def convolution(size=(8, 10), shears=()):
    """Create a scalar SNO whose constant basis coefficient is one."""
    layer = SNOConv2d(1, 1, n_modes=size, size=size, shears=shears)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, 0].fill_(1)
    return layer


def lagrangian(family, **changes):
    """Keep transfer tests small while exercising native predictor and core."""
    options = dict(
        in_channels=2, out_channels=1, hidden_channels=4, size=(8, 10),
        residual_channels=(1,), n_layers=1, predictor_hidden_channels=4,
        predictor_n_modes=(4, 4), predictor_n_layers=1, n_streams=1,
        sigma=0.5, scale=0.2, steps=2,
    )
    options.update(changes)
    if family == "lsno":
        return build_lsno(**options, shears=(1,))
    return build_lfno(**options, n_modes=(4, 4))


class ResolutionTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)

    def test_reference_grid_retains_its_nyquist_mode(self):
        """This test aims to verify that SNOConv2d leaves reference-grid behavior unchanged.

        Test ID: RST01a
        Given: An identity fullband layer on 8 by 10 and its column Nyquist cosine.
        When: Evaluate on the declared reference grid.
        Expect: The alternating field is reconstructed within float32 FFT rounding.
        Why: The transfer cutoff must not remove frequencies during ordinary training.
        """
        field = mode((8, 10), ky=0, kx=5)
        torch.testing.assert_close(convolution()(field), field, rtol=1e-6, atol=1e-6)

    def test_finer_grid_preserves_shared_signed_modes(self):
        """This test aims to verify that SNOConv2d maps signed physical frequencies correctly.

        Test ID: RST01b
        Given: An 8 by 10 fullband identity and cosine modes with row indices -3 and 3.
        When: Evaluate their samples on an 18 by 24 grid.
        Expect: Each cosine is preserved within 3e-6 absolute float32 FFT error.
        Why: Negative rows need signed-frequency placement, not a leading-array crop.
        """
        layer = convolution()
        for ky in (-3, 3):
            with self.subTest(ky=ky):
                field = mode((18, 24), ky=ky, kx=4)
                torch.testing.assert_close(layer(field), field, rtol=1e-6, atol=3e-6)

    def test_transfer_removes_reference_nyquist_and_higher_modes(self):
        """This test aims to verify that SNOConv2d applies the strict reference cutoff.

        Test ID: RST01c
        Given: An 8 by 10 reference layer and finer-grid modes at or above either cutoff.
        When: Evaluate modes (4,1), (-4,1), (0,5), (6,1) and (0,7) on 16 by 20.
        Expect: Every output is zero within 2e-6 absolute sampling/FFT error.
        Why: Transferred spectra must not invent trained Nyquist interpretations or new bandwidth.
        """
        layer = convolution()
        for ky, kx in ((4, 1), (-4, 1), (0, 5), (6, 1), (0, 7)):
            with self.subTest(ky=ky, kx=kx):
                output = layer(mode((16, 20), ky=ky, kx=kx))
                torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=2e-6)

    def test_finer_mode_uses_reference_bank_statistics(self):
        """This test aims to verify that SNOConv2d preserves learned reference-frequency responses.

        Test ID: RST01d
        Given: A 16 by 20 directional layer with nonzero coefficients in all four basis terms.
        When: Evaluate the same mode on 16 by 20 and 32 by 40, then sample every second output pixel.
        Expect: Responses agree within 3e-6 absolute and 2e-5 relative FFT rounding.
        Why: Recomputing basis normalization at the evaluation grid changes a learned multiplier.
        """
        layer = SNOConv2d(1, 1, (16, 20), size=(16, 20), shears=(1, 2))
        expected = layer(mode((16, 20), ky=-3, kx=4))
        actual = layer(mode((32, 40), ky=-3, kx=4))[:, :, ::2, ::2]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)

    def test_transfer_keeps_reference_band_count(self):
        """This test aims to verify that SNOConv2d does not add untrained finer-grid bands.

        Test ID: RST01e
        Given: A 64 reference layer with seven radial levels, retaining 57 sampled bands.
        When: Evaluate a 128 by 128 input with the same layer.
        Expect: The learned coefficient tensor still has exactly 57 bands.
        Why: A fresh 128 bank would contain 89 bands and introduce untrained parameters.
        """
        layer = convolution((64, 64), (1, 1, 2, 2, 4, 4, 8))
        layer(mode((128, 128)))
        self.assertEqual(layer.weight.shape, (57, 4, 1, 1))

    def test_transfer_preserves_parameter_and_buffer_objects(self):
        """This test aims to verify that SNOConv2d reuses its registered state during transfer.

        Test ID: RST01f
        Given: References and value copies of every parameter and buffer in an 8 by 10 layer.
        When: Evaluate on 16 by 20.
        Expect: Every registered object and value remains unchanged.
        Why: Validation must not invalidate optimizer parameter references or change checkpoint state.
        """
        layer = convolution()
        before = {**dict(layer.named_parameters()), **dict(layer.named_buffers())}
        values = {name: value.clone() for name, value in before.items()}
        layer(mode((16, 20)))
        after = {**dict(layer.named_parameters()), **dict(layer.named_buffers())}
        for name, value in before.items():
            with self.subTest(name=name):
                self.assertIs(after[name], value)
                torch.testing.assert_close(after[name], values[name], rtol=0, atol=0)

    def test_transferred_weight_receives_the_analytical_gradient(self):
        """This test aims to verify that SNOConv2d keeps gradients to shared coefficients.

        Test ID: RST01g
        Given: A fullband multiplier a=1 and one unit-amplitude cosine on 16 by 20.
        When: Differentiate the mean squared output through the 8 by 10 reference layer.
        Expect: The constant coefficient derivative is 2*a*mean(cosine^2)=1.
        Why: Frequency gathering and output scattering must retain the learned coefficient graph.
        """
        layer = convolution()
        layer(mode((16, 20))).square().mean().backward()
        torch.testing.assert_close(layer.weight.grad[0, 0, 0, 0], torch.tensor(1.0), rtol=1e-6, atol=1e-6)

    def test_transferred_input_receives_the_analytical_gradient(self):
        """This test aims to verify that SNOConv2d keeps gradients to a supported input mode.

        Test ID: RST01h
        Given: A unit-gain shared cosine on 16 by 20 with requires_grad=True.
        When: Differentiate the mean squared output through an 8 by 10 layer.
        Expect: The input derivative equals 2*input/320 within 2e-8 absolute rounding.
        Why: Recursive predictions must remain differentiable when evaluated on finer grids.
        """
        field = mode((16, 20)).requires_grad_()
        convolution()(field).square().mean().backward()
        torch.testing.assert_close(field.grad, 2 * field.detach() / field.numel(), rtol=2e-5, atol=2e-8)

    def test_finer_skip_transform_preserves_storage(self):
        """This test aims to verify that SNOConv2d.transform preserves a finer-grid skip tensor.

        Test ID: RST01i
        Given: A 16 by 20 tensor and an 8 by 10 reference layer.
        When: Transform the skip path with output_shape=(16,20).
        Expect: The exact supplied tensor object is returned.
        Why: Resolution transfer must not interpolate or copy native pointwise skip paths.
        """
        field = mode((16, 20))
        self.assertIs(convolution().transform(field, output_shape=(16, 20)), field)

    def test_transfer_rejects_coarser_axes(self):
        """This test aims to verify that SNOConv2d rejects unsupported spatial downsampling.

        Test ID: RST01j
        Given: An 8 by 10 reference and runtime shapes (6,20) and (16,8).
        When: Evaluate each grid.
        Expect: ValueError identifies the coarser spatial size.
        Why: This transfer rule defines extension to finer grids, not a restriction policy.
        """
        for size in ((6, 20), (16, 8)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "coarser"):
                convolution()(mode(size))

    def test_transfer_requires_even_reference_and_runtime_axes(self):
        """This test aims to verify that SNOConv2d rejects unsupported odd-grid transfers.

        Test ID: RST01k
        Given: Reference/runtime pairs (8,10)/(16,21) and (8,9)/(16,20).
        When: Evaluate the differing resolution.
        Expect: ValueError identifies the even-grid transfer requirement.
        Why: Nyquist treatment for odd/even transfer is not silently inferred.
        """
        for reference, size in (((8, 10), (16, 21)), ((8, 9), (16, 20))):
            with self.subTest(reference=reference, size=size), self.assertRaisesRegex(ValueError, "even"):
                convolution(reference)(mode(size))

    def test_minimum_even_reference_has_no_negative_row_slice(self):
        """This test aims to verify that SNOConv2d handles a two-row reference cutoff.

        Test ID: RST01l
        Given: A 2 by 4 identity reference layer and a row-constant mode on 4 by 8.
        When: Evaluate the finer grid.
        Expect: The field is preserved within 1e-6 absolute float32 rounding.
        Why: With no retained negative rows, an empty slice must not become the whole spectrum.
        """
        field = mode((4, 8), ky=0, kx=1)
        torch.testing.assert_close(convolution((2, 4))(field), field, rtol=1e-6, atol=1e-6)

    def test_native_sno_blocks_accept_finer_inputs(self):
        """This test aims to verify that build_sno integrates transfer with native blocks.

        Test ID: RST02a
        Given: A two-layer SNO with reference size 8 by 10 and two input channels.
        When: Evaluate a batch of three inputs on 16 by 20.
        Expect: A finite tensor with shape (3,1,16,20).
        Why: Spectral layers, native skip transforms and projection must agree on runtime resolution.
        """
        model = build_sno(in_channels=2, out_channels=1, hidden_channels=4, size=(8, 10), shears=(1,), n_layers=2)
        output = model(mode((16, 20)).expand(3, 2, -1, -1))
        self.assertEqual(output.shape, (3, 1, 16, 20))
        self.assertTrue(torch.isfinite(output).all())

    def test_lagrangian_identity_prediction_transfers_to_finer_grid(self):
        """This test aims to verify that initialized LSNO and LFNO preserve the selected finer-grid field.

        Test ID: RST02b
        Given: Zero-output-projection models with reference 8 by 10 and a 16 by 20 two-channel history.
        When: Evaluate each Lagrangian family on the finer grid.
        Expect: The prediction equals the last channel within 2e-6 interpolation rounding.
        Why: Reference-size guards and transport smoothing must support the common runtime grid.
        """
        field = torch.cat((mode((16, 20), kx=1), mode((16, 20), kx=2)), dim=1)
        for family in ("lsno", "lfno"):
            with self.subTest(family=family):
                torch.testing.assert_close(lagrangian(family)(field), field[:, 1:], rtol=1e-6, atol=2e-6)

    def test_lagrangian_reference_output_is_unchanged_after_transfer(self):
        """This test aims to verify that finer-grid evaluation leaves subsequent reference predictions unchanged.

        Test ID: RST02c
        Given: An LSNO with a nonzero correction projection and an 8 by 10 reference input.
        When: Evaluate on reference, finer, then reference grids without updating parameters.
        Expect: The two reference predictions agree exactly.
        Why: Validation must not replace a training bank or mutate model resolution state.
        """
        model = lagrangian("lsno")
        with torch.no_grad():
            model.core.projection.fcs[-1].weight.fill_(0.03)
        field = mode((8, 10)).expand(1, 2, -1, -1)
        expected = model(field)
        model(mode((16, 20)).expand(1, 2, -1, -1))
        torch.testing.assert_close(model(field), expected, rtol=0, atol=0)

    def test_checkpoint_after_transfer_replays_both_grids(self):
        """This test aims to verify that Lagrangian checkpoints retain their training-reference meaning.

        Test ID: RST02d
        Given: An LSNO evaluated at 16 by 20 after construction for 8 by 10.
        When: Save its state, load with weights_only=True, and restore the same reference constructor.
        Expect: Predictions replay exactly on both grids.
        Why: A validation pass must not require constructing the checkpoint at the validation grid.
        """
        model = lagrangian("lsno")
        with torch.no_grad():
            model.core.projection.fcs[-1].weight.fill_(0.03)
        model(mode((16, 20)).expand(1, 2, -1, -1))
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = lagrangian("lsno")
        restored.load_state_dict(torch.load(stream, weights_only=True))
        for size in ((8, 10), (16, 20)):
            with self.subTest(size=size):
                field = mode(size).expand(1, 2, -1, -1)
                torch.testing.assert_close(restored(field), model(field), rtol=0, atol=0)

    def test_explicit_smoothing_scales_by_each_reference_axis(self):
        """This test aims to verify that Lagrangian explicit sigma preserves its physical width.

        Test ID: RST03a
        Given: Reference size 8 by 10, sigma=(0.5,1) and runtime size 16 by 30.
        When: Resolve the predictor smoothing widths.
        Expect: Pixel widths (1,3), independently scaled by each axis.
        Why: Holding pixels constant would change the transport predictor's physical smoothing.
        """
        predictor = lagrangian("lsno", sigma=(0.5, 1)).predictor
        self.assertEqual(predictor.sigma_at((16, 30)), (1.0, 3.0))

    def test_default_smoothing_uses_runtime_resolution(self):
        """This test aims to verify that Lagrangian default sigma uses the runtime grid.

        Test ID: RST03b
        Given: A reference 8 by 10 predictor with sigma=None.
        When: Resolve smoothing on 16 by 30.
        Expect: Pixel widths (16/64,30/64).
        Why: Default physical smoothing must remain the same on reference and finer grids.
        """
        predictor = lagrangian("lsno", sigma=None).predictor
        self.assertEqual(predictor.sigma_at((16, 30)), (16 / 64, 30 / 64))

    def test_standalone_sigma_retains_pixel_semantics_without_reference(self):
        """This test aims to verify that standalone StreamFunctionPredictor keeps explicit pixel widths.

        Test ID: RST03c
        Given: A standalone predictor with sigma=(0.5,1) and no reference_size.
        When: Resolve smoothing on 16 by 30.
        Expect: The original widths (0.5,1).
        Why: Reference-based scaling must be explicit rather than inferred from the first input.
        """
        predictor = StreamFunctionPredictor(in_channels=1, sigma=(0.5, 1))
        self.assertEqual(predictor.sigma_at((16, 30)), (0.5, 1.0))

    def test_forward_applies_resolved_smoothing(self):
        """This test aims to verify that StreamFunctionPredictor uses scaled sigma in its computation.

        Test ID: RST03d
        Given: Reference 8 by 10, sigma=(0.5,1), scale=0.2 and a prescribed 16 by 20 sine stream.
        When: Run the predictor with only its neural stream output replaced by that known field.
        Expect: The curl of explicit smoothing with sigma=(1,2), multiplied by 0.2.
        Why: Correct metadata alone would not establish that the velocity uses physical smoothing.
        """
        predictor = lagrangian("lsno", sigma=(0.5, 1)).predictor
        stream = mode((16, 20))
        expected = stream_velocity(0.2 * smooth_periodic(stream, sigma=(1, 2)))
        with patch.object(predictor.operator, "forward", return_value=stream):
            actual = predictor(stream.expand(1, 2, -1, -1))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_reference_size_is_copied(self):
        """This test aims to verify that StreamFunctionPredictor owns its smoothing reference declaration.

        Test ID: RST03e
        Given: A predictor constructed with caller-owned reference_size=[8,10].
        When: Mutate that list to [16,20].
        Expect: The predictor retains (8,10) and resolves sigma=1 to (2,2) at 16 by 20.
        Why: Configuration edits must not silently change an existing model's physical smoothing.
        """
        size = [8, 10]
        predictor = StreamFunctionPredictor(in_channels=1, sigma=1, reference_size=size)
        size[:] = [16, 20]
        self.assertEqual(predictor.reference_size, (8, 10))
        self.assertEqual(predictor.sigma_at((16, 20)), (2.0, 2.0))

    def test_predictor_checkpoint_rejects_different_smoothing_reference(self):
        """This test aims to verify that predictor checkpoints reject changed reference-grid semantics.

        Test ID: RST03f
        Given: Equal-shaped predictors with reference sizes 8 by 10 and 16 by 20.
        When: Load the first predictor's state into the second.
        Expect: ValueError identifies a configuration mismatch.
        Why: Equal parameter shapes do not imply equal physical Gaussian widths.
        """
        first = StreamFunctionPredictor(in_channels=1, sigma=1, reference_size=(8, 10))
        second = StreamFunctionPredictor(in_channels=1, sigma=1, reference_size=(16, 20))
        with self.assertRaisesRegex(ValueError, "configuration"):
            second.load_state_dict(deepcopy(first.state_dict()))

    def test_predictor_reference_requires_a_sequence(self):
        """This test aims to verify that StreamFunctionPredictor rejects scalar reference grids.

        Test ID: RST03g
        Given: reference_size set to an integer, string or dictionary.
        When: Construct a predictor.
        Expect: TypeError identifies reference_size.
        Why: One number must not silently imply an undeclared pair of spatial axes.
        """
        for size in (8, "8,10", {}):
            with self.subTest(size=size), self.assertRaisesRegex(TypeError, "reference_size"):
                StreamFunctionPredictor(in_channels=1, reference_size=size)

    def test_predictor_reference_requires_two_axes(self):
        """This test aims to verify that StreamFunctionPredictor requires two reference dimensions.

        Test ID: RST03h
        Given: Empty, one-element and three-element reference_size sequences.
        When: Construct a predictor.
        Expect: ValueError identifies reference_size.
        Why: Physical smoothing scaling needs exactly one declared spacing per spatial axis.
        """
        for size in ((), (8,), (8, 10, 12)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "reference_size"):
                StreamFunctionPredictor(in_channels=1, reference_size=size)

    def test_predictor_reference_axes_require_integers(self):
        """This test aims to verify that StreamFunctionPredictor rejects noninteger reference dimensions.

        Test ID: RST03i
        Given: Boolean, float and string values in a two-axis reference_size.
        When: Construct a predictor.
        Expect: TypeError identifies the offending reference_size axis.
        Why: Grid counts must not be coerced or mistaken for numerical scale factors.
        """
        for size in ((True, 10), (8, 10.0), (8, "10")):
            with self.subTest(size=size), self.assertRaisesRegex(TypeError, "reference_size"):
                StreamFunctionPredictor(in_channels=1, reference_size=size)

    def test_predictor_reference_axes_require_two_pixels(self):
        """This test aims to verify that StreamFunctionPredictor rejects degenerate reference axes.

        Test ID: RST03j
        Given: A zero, negative or one-pixel axis in reference_size.
        When: Construct a predictor.
        Expect: ValueError identifies the offending reference_size axis.
        Why: Periodic curl and sampling require at least two points on each declared axis.
        """
        for size in ((0, 10), (8, -2), (8, 1)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "reference_size"):
                StreamFunctionPredictor(in_channels=1, reference_size=size)

    def test_predictor_reference_requires_even_height(self):
        """This test aims to verify that StreamFunctionPredictor rejects an unsupported odd reference height.

        Test ID: RST03k
        Given: reference_size=(7,10).
        When: Construct a predictor.
        Expect: ValueError identifies the even-height requirement.
        Why: A declared reference grid must itself satisfy the native Fourier predictor contract.
        """
        with self.assertRaisesRegex(ValueError, "even"):
            StreamFunctionPredictor(in_channels=1, reference_size=(7, 10))


if __name__ == "__main__":
    unittest.main()
