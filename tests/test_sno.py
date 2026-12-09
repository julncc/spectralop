"""Check SNO Fourier multipliers, training derivatives and native integration."""

from functools import partial
import io
import math
from pathlib import Path
import sys
import unittest

from neuralop.models import FNO
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.layers.sno_convolution import SNOConv2d
from spectralop.models.sno import build_sno


def layer(**changes):
    """Construct a small rectangular layer with two explicit radial levels."""
    options = dict(
        in_channels=1, out_channels=1, n_modes=(12, 10), size=(12, 10), shears=(1, 1)
    )
    options.update(changes)
    return SNOConv2d(**options)


def build(**changes):
    """Give the model unequal external channels and a rectangular spatial grid."""
    options = dict(
        in_channels=2,
        out_channels=3,
        hidden_channels=4,
        size=(8, 9),
        shears=(1, 1),
        n_layers=2,
    )
    options.update(changes)
    return build_sno(**options)


def native():
    """State the expected native architecture without using a package builder."""
    return FNO(
        in_channels=2,
        out_channels=3,
        hidden_channels=4,
        n_modes=(8, 9),
        n_layers=2,
        conv_module=partial(SNOConv2d, size=(8, 9), shears=(1, 1)),
        lifting_channel_ratio=0,
        projection_channel_ratio=2,
        positional_embedding="grid",
        non_linearity=F.gelu,
        norm=None,
        complex_data=False,
        use_channel_mlp=True,
        channel_mlp_dropout=0.0,
        channel_mlp_expansion=0.5,
        channel_mlp_skip="soft-gating",
        fno_skip="linear",
        resolution_scaling_factor=None,
        domain_padding=None,
        fno_block_precision="full",
        stabilizer=None,
        max_n_modes=None,
        factorization=None,
        rank=1.0,
        fixed_rank_modes=False,
        implementation="factorized",
        decomposition_kwargs=None,
        separable=False,
        preactivation=False,
    )


def phase(size=(12, 10), mode=(1, 2)):
    """Return the phase of an independently specified periodic Fourier mode."""
    height, width = size
    ky, kx = mode
    rows = torch.arange(height, dtype=torch.float64)[:, None]
    columns = torch.arange(width, dtype=torch.float64)[None, :]
    return 2 * math.pi * (ky * rows / height + kx * columns / width)


def values(shape=(2, 1, 12, 10)):
    """Return deterministic fields without consuming the random stream."""
    return torch.sin(torch.arange(math.prod(shape), dtype=torch.float32) / 7).reshape(
        shape
    )


def basis(convolution):
    """Read the declared complex basis from its two persistent real buffers."""
    return torch.complex(convolution.basis_real, convolution.basis_imag)


def set_identity(convolution):
    """Use the squared-window partition of unity as a channel identity map."""
    with torch.no_grad():
        convolution.weight.zero_()
        for channel in range(convolution.in_channels):
            convolution.weight[:, 0, channel, channel] = 1


class TorchTests(unittest.TestCase):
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


class LayerValidationTests(TorchTests):
    def test_channel_counts_require_python_integers(self):
        """This test aims to verify that SNOConv2d refuses noninteger channel counts.

        Test ID: C01a
        Given: Either channel count supplied as True, 1.0, "1" or None.
        When: Construct the layer.
        Expect: TypeError identifies that channel argument.
        Why: Implicit conversion would hide a malformed architecture declaration.
        """
        for name in ("in_channels", "out_channels"):
            for value in (True, 1.0, "1", None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(TypeError, name):
                        layer(**{name: value})

    def test_channel_counts_must_be_positive(self):
        """This test aims to verify that SNOConv2d refuses empty channel axes.

        Test ID: C01b
        Given: Either channel count supplied as zero or minus one.
        When: Construct the layer.
        Expect: ValueError identifies that channel argument.
        Why: A convolution must have at least one input and one output channel.
        """
        for name in ("in_channels", "out_channels"):
            for value in (0, -1):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        layer(**{name: value})

    def test_truncated_mode_counts_are_rejected(self):
        """This test aims to verify that SNOConv2d rejects spectral truncation requests.

        Test ID: C01c
        Given: A 12 by 10 bank and n_modes=(6, 10) or (12, 6).
        When: Construct the layer.
        Expect: ValueError identifies n_modes instead of silently using the whole bank.
        Why: The first SNO API promises full-grid multiplication only.
        """
        for counts in ((6, 10), (12, 6)):
            with self.subTest(n_modes=counts):
                with self.assertRaisesRegex(ValueError, "n_modes"):
                    layer(n_modes=counts)

    def test_modes_require_an_ordered_two_item_declaration(self):
        """This test aims to verify that SNOConv2d rejects unordered or scalar mode declarations.

        Test ID: C01d
        Given: n_modes supplied as 12, a string, a set, an iterator or None.
        When: Construct the layer.
        Expect: TypeError identifies n_modes.
        Why: Axis counts must have an explicit and reproducible order.
        """
        for counts in (12, "12,10", {12, 10}, iter((12, 10)), None):
            with self.subTest(n_modes=repr(counts)):
                with self.assertRaisesRegex(TypeError, "n_modes"):
                    layer(n_modes=counts)

    def test_modes_require_exactly_two_axes(self):
        """This test aims to verify that SNOConv2d refuses one-dimensional or three-dimensional modes.

        Test ID: C01e
        Given: n_modes supplied as (), (12,) or (12, 10, 8).
        When: Construct the two-dimensional layer.
        Expect: ValueError identifies n_modes.
        Why: The layer must not reinterpret an incompatible spatial dimension.
        """
        for counts in ((), (12,), (12, 10, 8)):
            with self.subTest(n_modes=counts):
                with self.assertRaisesRegex(ValueError, "n_modes"):
                    layer(n_modes=counts)

    def test_mode_counts_require_python_integers(self):
        """This test aims to verify that SNOConv2d refuses noninteger mode counts.

        Test ID: C01f
        Given: Either n_modes entry replaced by True, a float, a string or None.
        When: Construct the layer.
        Expect: TypeError identifies n_modes.
        Why: Equality with a grid count must not accidentally accept 12.0 as a count.
        """
        for axis in range(2):
            for value in (True, 12.0, "12", None):
                counts = [12, 10]
                counts[axis] = value
                with self.subTest(axis=axis, value=value):
                    with self.assertRaisesRegex(TypeError, "n_modes"):
                        layer(n_modes=counts)

    def test_mode_setter_refuses_a_different_grid(self):
        """This test aims to verify that SNOConv2d cannot change its fixed bank through n_modes.

        Test ID: C01g
        Given: A layer constructed for 12 by 10 samples.
        When: Assign n_modes=(6, 10).
        Expect: ValueError identifies n_modes and the original full counts remain available.
        Why: Native mode scheduling must not silently disagree with the stored bank.
        """
        convolution = layer()
        with self.assertRaisesRegex(ValueError, "n_modes"):
            convolution.n_modes = (6, 10)
        self.assertEqual(tuple(convolution.n_modes), (12, 10))

    def test_unchanged_modes_can_be_assigned(self):
        """This test aims to verify that SNOConv2d accepts a native reassignment of its full counts.

        Test ID: C01h
        Given: A layer with n_modes=(12, 10).
        When: Assign the equivalent list [12, 10].
        Expect: n_modes still reports exactly (12, 10).
        Why: Neuralop exposes a writable n_modes property even for a fixed-grid layer.
        """
        convolution = layer()
        convolution.n_modes = [12, 10]
        self.assertEqual(tuple(convolution.n_modes), (12, 10))

    def test_resolution_scaling_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects requested resolution scaling.

        Test ID: C01i
        Given: resolution_scaling_factor=2.0 or [1.0, 1.0].
        When: Construct the fixed-grid layer.
        Expect: ValueError identifies resolution_scaling_factor.
        Why: An unsupported backend option must not be silently ignored, even at unit scale.
        """
        for setting in (2.0, [1.0, 1.0]):
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(ValueError, "resolution_scaling_factor"):
                    layer(resolution_scaling_factor=setting)

    def test_factorization_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects tensor factorization requests.

        Test ID: C01j
        Given: factorization="Tucker".
        When: Construct the layer.
        Expect: ValueError identifies factorization.
        Why: Its four dense matrices per band must not pretend to implement a compressed model.
        """
        with self.assertRaisesRegex(ValueError, "factorization"):
            layer(factorization="Tucker")

    def test_nondefault_rank_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects an unused factorization rank.

        Test ID: C01k
        Given: rank=0.5.
        When: Construct the dense layer.
        Expect: ValueError identifies rank.
        Why: A rank setting must not suggest that it changes this dense parameterization.
        """
        with self.assertRaisesRegex(ValueError, "rank"):
            layer(rank=0.5)

    def test_fixed_rank_modes_are_rejected(self):
        """This test aims to verify that SNOConv2d rejects fixed-rank mode settings.

        Test ID: C01l
        Given: fixed_rank_modes=True.
        When: Construct the layer.
        Expect: ValueError identifies fixed_rank_modes.
        Why: The dense shearlet parameterization has no factorized modes to fix.
        """
        with self.assertRaisesRegex(ValueError, "fixed_rank_modes"):
            layer(fixed_rank_modes=True)

    def test_separable_channel_mixing_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects separable channel mixing.

        Test ID: C01m
        Given: separable=True.
        When: Construct the layer.
        Expect: ValueError identifies separable.
        Why: The layer implements full input-to-output channel matrices.
        """
        with self.assertRaisesRegex(ValueError, "separable"):
            layer(separable=True)

    def test_complex_spatial_data_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects a complex spatial-data contract.

        Test ID: C01n
        Given: complex_data=True.
        When: Construct the layer.
        Expect: ValueError identifies complex_data.
        Why: A real FFT cannot represent an arbitrary complex input field.
        """
        with self.assertRaisesRegex(ValueError, "complex_data"):
            layer(complex_data=True)

    def test_reduced_precision_modes_are_rejected(self):
        """This test aims to verify that SNOConv2d rejects half and mixed precision policies.

        Test ID: C01o
        Given: fno_block_precision="half" or "mixed".
        When: Construct the layer.
        Expect: ValueError identifies fno_block_precision.
        Why: The verified multiplier uses float32 parameters and complex64 transforms.
        """
        for precision in ("half", "mixed"):
            with self.subTest(precision=precision):
                with self.assertRaisesRegex(ValueError, "fno_block_precision"):
                    layer(fno_block_precision=precision)

    def test_maximum_mode_schedule_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects a maximum-mode schedule.

        Test ID: C01p
        Given: max_n_modes=(12, 10).
        When: Construct the fixed-grid layer.
        Expect: ValueError identifies max_n_modes.
        Why: This API has no dynamic truncation schedule.
        """
        with self.assertRaisesRegex(ValueError, "max_n_modes"):
            layer(max_n_modes=(12, 10))

    def test_decomposition_options_are_rejected(self):
        """This test aims to verify that SNOConv2d rejects unused decomposition options.

        Test ID: C01q
        Given: decomposition_kwargs contains a tolerance setting.
        When: Construct the dense layer.
        Expect: ValueError identifies decomposition_kwargs.
        Why: Numerical decomposition arguments must not appear effective when no decomposition occurs.
        """
        with self.assertRaisesRegex(ValueError, "decomposition_kwargs"):
            layer(decomposition_kwargs={"tol": 0.1})

    def test_alternate_implementation_selection_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects alternate backend contraction selections.

        Test ID: C01r
        Given: implementation="unknown".
        When: Construct the layer.
        Expect: ValueError identifies implementation.
        Why: Unknown contraction selections must not be silently accepted.
        """
        with self.assertRaisesRegex(ValueError, "implementation"):
            layer(implementation="unknown")

    def test_input_must_be_a_tensor(self):
        """This test aims to verify that SNOConv2d refuses Python sequences as field inputs.

        Test ID: C01s
        Given: A nested list instead of a tensor.
        When: Evaluate the layer.
        Expect: TypeError identifies x.
        Why: Implicit tensor conversion would hide dtype and device decisions.
        """
        with self.assertRaisesRegex(TypeError, "x"):
            layer()([[1.0]])

    def test_input_must_have_batch_channel_and_two_spatial_axes(self):
        """This test aims to verify that SNOConv2d rejects tensors without four axes.

        Test ID: C01t
        Given: A 12 by 10 matrix or a tensor with five axes.
        When: Evaluate the layer.
        Expect: ValueError identifies the required input shape.
        Why: The FFT and channel contraction require unambiguous BCHW axes.
        """
        convolution = layer()
        for shape in ((12, 10), (1, 1, 1, 12, 10)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "shape"):
                    convolution(torch.zeros(shape))

    def test_empty_input_dimensions_are_rejected(self):
        """This test aims to verify that SNOConv2d refuses any empty input dimension.

        Test ID: C01u
        Given: A BCHW tensor with batch, channel, height or width set to zero.
        When: Evaluate the layer.
        Expect: ValueError reports an empty or nonempty dimension requirement.
        Why: Empty FFTs and empty batches must not pass through as valid fields.
        """
        convolution = layer()
        for axis in range(4):
            shape = [1, 1, 12, 10]
            shape[axis] = 0
            with self.subTest(axis=axis):
                with self.assertRaisesRegex(ValueError, "empty"):
                    convolution(torch.zeros(shape))

    def test_input_channel_count_must_match(self):
        """This test aims to verify that SNOConv2d rejects an undeclared input channel count.

        Test ID: C01v
        Given: A one-input-channel layer and a two-channel 12 by 10 tensor.
        When: Evaluate the layer.
        Expect: ValueError identifies the channel mismatch.
        Why: Channel matrices must be applied to the channels declared at construction.
        """
        with self.assertRaisesRegex(ValueError, "channel"):
            layer()(torch.zeros(1, 2, 12, 10))

    def test_input_grid_must_not_be_coarser_than_the_bank(self):
        """This test aims to verify that SNOConv2d refuses a coarser spatial grid.

        Test ID: C01w
        Given: A 12 by 10 layer and inputs shaped 10 by 10 or 12 by 8.
        When: Evaluate the layer.
        Expect: ValueError identifies the grid or spatial size mismatch.
        Why: The defined transfer extends reference frequencies to finer grids only.
        """
        convolution = layer()
        for shape in ((1, 1, 10, 10), (1, 1, 12, 8)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "size|grid|spatial"):
                    convolution(torch.zeros(shape))

    def test_input_requires_float32(self):
        """This test aims to verify that SNOConv2d rejects unverified input precisions.

        Test ID: C01x
        Given: Integer, float16, float64 or complex64 input tensors.
        When: Evaluate the layer.
        Expect: TypeError identifies float32.
        Why: Dtype conversion must be explicit rather than occurring silently inside the layer.
        """
        convolution = layer()
        for dtype in (torch.int64, torch.float16, torch.float64, torch.complex64):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(TypeError, "float32"):
                    convolution(torch.zeros(1, 1, 12, 10, dtype=dtype))

    def test_forward_refuses_output_resizing(self):
        """This test aims to verify that SNOConv2d refuses an output shape unlike its grid.

        Test ID: C01y
        Given: A 12 by 10 input and output_shape=(24, 20).
        When: Evaluate the layer.
        Expect: ValueError identifies output_shape.
        Why: The adapter must not pretend to support spectral resizing.
        """
        with self.assertRaisesRegex(ValueError, "output_shape"):
            layer()(values(), output_shape=(24, 20))

    def test_transform_refuses_output_resizing(self):
        """This test aims to verify that SNOConv2d.transform refuses resized skip connections.

        Test ID: C01z
        Given: A 12 by 10 skip tensor and output_shape=(24, 20).
        When: Transform the skip connection.
        Expect: ValueError identifies output_shape.
        Why: A resized skip must not silently disagree with the spectral branch.
        """
        with self.assertRaisesRegex(ValueError, "output_shape"):
            layer().transform(values(), output_shape=(24, 20))

    def test_float64_module_conversion_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects parameters converted outside float32.

        Test ID: C01aa
        Given: A layer converted with double() and a float32 field.
        When: Evaluate the layer.
        Expect: TypeError identifies the required float32 module state.
        Why: Unsupported parameter precision should fail explicitly before contraction.
        """
        with self.assertRaisesRegex(TypeError, "float32"):
            layer().double()(values())

    def test_spectral_bias_is_rejected(self):
        """This test aims to verify that SNOConv2d rejects a requested additive bias.

        Test ID: C01ab
        Given: bias=True at construction.
        When: Construct the spectral layer.
        Expect: ValueError identifies bias.
        Why: This SNO contract is a homogeneous Fourier multiplier with no learned offset.
        """
        with self.assertRaisesRegex(ValueError, "bias"):
            layer(bias=True)

    def test_input_and_module_must_share_a_device(self):
        """This test aims to verify that SNOConv2d rejects device mismatches before computing an FFT.

        Test ID: C01ac
        Given: A CPU layer and a shape-only meta-device input with the matching dtype and dimensions.
        When: Evaluate the layer.
        Expect: ValueError identifies the device mismatch.
        Why: The entire module and its input must move together; the meta tensor tests this without a GPU.
        """
        convolution = layer()
        with self.assertRaisesRegex(ValueError, "device"):
            convolution(torch.empty(1, 1, 12, 10, device="meta"))


class LayerNumericalTests(TorchTests):
    def check_single_term(self, term):
        """Compare a selected basis coefficient to the analytic cosine response."""
        convolution = layer()
        coefficients = basis(convolution)[:, term, 1, 2]
        band = int(coefficients.abs().argmax())
        coefficient = coefficients[band]
        self.assertGreater(float(coefficient.abs()), 0.01)
        with torch.no_grad():
            convolution.weight.zero_()
            convolution.weight[band, term, 0, 0] = 1.75
        angle = phase()
        field = angle.cos().float()[None, None]
        expected = 1.75 * (
            coefficient.real * angle.cos() - coefficient.imag * angle.sin()
        )
        # A float32 FFT and real-space mode evaluation allow a few units in the last place.
        torch.testing.assert_close(
            convolution(field)[0, 0], expected.float(), rtol=2e-5, atol=2e-6
        )

    def test_constant_basis_scales_one_fourier_mode(self):
        """This test aims to verify that SNOConv2d applies the constant basis coefficient to a cosine.

        Test ID: C02a
        Given: The (ky=1, kx=2) cosine on a 12 by 10 grid and one nonzero constant-term weight.
        When: Evaluate the layer.
        Expect: The cosine is multiplied by 1.75 times that band's squared-window value.
        Why: The layer must use the squared window once, without adding another analysis window.
        """
        self.check_single_term(0)

    def test_radial_basis_scales_one_fourier_mode(self):
        """This test aims to verify that SNOConv2d applies its radial basis term.

        Test ID: C02b
        Given: The (1, 2) cosine and one nonzero radial-term weight equal to 1.75.
        When: Evaluate the layer.
        Expect: The cosine is scaled by its declared radial coefficient times 1.75.
        Why: Omitting or swapping the radial matrix would remove the intended within-band variation.
        """
        self.check_single_term(1)

    def test_angular_basis_scales_one_fourier_mode(self):
        """This test aims to verify that SNOConv2d applies its angular basis term.

        Test ID: C02c
        Given: The (1, 2) cosine and one nonzero angular-term weight equal to 1.75.
        When: Evaluate the layer.
        Expect: The cosine is scaled by its declared angular coefficient times 1.75.
        Why: Omitting or swapping the angular matrix would remove directional variation.
        """
        self.check_single_term(2)

    def test_imaginary_basis_rotates_cosine_to_negative_sine(self):
        """This test aims to verify that SNOConv2d preserves the sign of its imaginary directional term.

        Test ID: C02d
        Given: The (1, 2) cosine and one nonzero imaginary-term weight equal to 1.75.
        When: Evaluate the layer.
        Expect: A negative sine with amplitude 1.75 times the basis coefficient's imaginary part.
        Why: Discarding the imaginary buffer or reversing the FFT sign changes the directional response.
        """
        self.check_single_term(3)

    def test_identity_matrices_reconstruct_rectangular_even_and_odd_grids(self):
        """This test aims to verify that SNOConv2d can represent an identity on every grid parity.

        Test ID: C02e
        Given: Two-channel fields on rectangular grids with every parity and on singleton axes.
        When: Set each band's constant matrix to the identity and all other matrices to zero.
        Expect: Output equals input within 2e-6 absolute and 2e-5 relative float32 tolerance.
        Why: Correct inverse FFT sizes and a squared-window partition must preserve all modes.
        """
        for size in ((12, 10), (11, 10), (12, 9), (11, 9), (1, 1), (1, 3), (3, 1)):
            with self.subTest(size=size):
                convolution = layer(
                    in_channels=2, out_channels=2, size=size, n_modes=size
                )
                set_identity(convolution)
                field = values((2, 2, *size))
                torch.testing.assert_close(
                    convolution(field), field, rtol=2e-5, atol=2e-6
                )

    def test_unequal_channel_matrices_have_input_then_output_axis_order(self):
        """This test aims to verify that SNOConv2d mixes unequal channel counts in the declared order.

        Test ID: C02f
        Given: Two input fields a and b and three requested output channels.
        When: Give every constant matrix columns (2, -1), (0, 3) and (4, 2), with other terms zero.
        Expect: The output fields are 2a-b, 3b and 4a+2b.
        Why: Transposing matrix axes can go unnoticed when input and output widths happen to match.
        """
        convolution = layer(in_channels=2, out_channels=3)
        with torch.no_grad():
            convolution.weight.zero_()
            convolution.weight[:, 0] = torch.tensor([[2.0, 0.0, 4.0], [-1.0, 3.0, 2.0]])
        field = values((2, 2, 12, 10))
        a, b = field.unbind(1)
        expected = torch.stack((2 * a - b, 3 * b, 4 * a + 2 * b), 1)
        torch.testing.assert_close(convolution(field), expected, rtol=2e-5, atol=3e-6)

    def test_zero_matrices_produce_zero_without_a_bias(self):
        """This test aims to verify that SNOConv2d has no additive spectral bias.

        Test ID: C02g
        Given: Nonzero input fields and all learned matrices set to zero.
        When: Evaluate the layer.
        Expect: Every output element equals zero exactly.
        Why: An added bias would change the specified homogeneous linear operation.
        """
        convolution = layer()
        with torch.no_grad():
            convolution.weight.zero_()
        self.assertTrue(torch.equal(convolution(values()), torch.zeros_like(values())))

    def test_mean_depends_only_on_the_dc_multiplier(self):
        """This test aims to verify that SNOConv2d changes the spatial mean only through its DC coefficient.

        Test ID: C02h
        Given: A seeded scalar layer and a field with mean 2 plus a nonzero cosine mode.
        When: Evaluate the layer.
        Expect: Its output mean equals 2 times the real learned multiplier at zero frequency.
        Why: Off-zero bands must not leak into the constant mode through shifting or axis mistakes.
        """
        torch.manual_seed(13)
        convolution = layer()
        field = (2 + phase().cos()).float()[None, None]
        dc = (
            (basis(convolution)[:, :, 0, 0] * convolution.weight[:, :, 0, 0]).sum().real
        )
        torch.testing.assert_close(
            convolution(field).mean(), 2 * dc, rtol=2e-5, atol=2e-6
        )

    def test_self_conjugate_columns_use_the_real_inverse_projection(self):
        """This test aims to verify that SNOConv2d preserves real-inverse behavior on rFFT boundary columns.

        Test ID: C02i
        Given: A seeded scalar layer and cosines at (ky=1, kx=0) and (ky=1, kx=5).
        When: Evaluate each cosine on a 12 by 10 grid.
        Expect: The effective coefficient is half of K(1,kx) plus conjugate(K(-1,kx)).
        Why: Boundary rows form conjugate pairs; using only one stored coefficient gives the wrong real output.
        """
        torch.manual_seed(19)
        convolution = layer()
        coefficients = basis(convolution)
        weight = convolution.weight[:, :, 0, 0]
        for kx in (0, 5):
            with self.subTest(kx=kx):
                positive = (coefficients[:, :, 1, kx] * weight).sum()
                negative = (coefficients[:, :, -1, kx] * weight).sum()
                effective = (positive + negative.conj()) / 2
                angle = phase(mode=(1, kx))
                field = angle.cos().float()[None, None]
                expected = effective.real * angle.cos() - effective.imag * angle.sin()
                torch.testing.assert_close(
                    convolution(field)[0, 0], expected.float(), rtol=2e-5, atol=2e-6
                )

    def test_fully_self_conjugate_mode_discards_the_imaginary_multiplier(self):
        """This test aims to verify that SNOConv2d gives no imaginary response at a self-conjugate corner.

        Test ID: C02j
        Given: A width-Nyquist checkerboard and nonzero weights only on imaginary basis terms.
        When: Evaluate the 12 by 10 layer.
        Expect: The real output is zero within 2e-6 absolute tolerance.
        Why: A real field cannot carry an independent sine component at this Nyquist corner.
        """
        convolution = layer()
        with torch.no_grad():
            convolution.weight.zero_()
            convolution.weight[:, 3] = 1
        field = phase(mode=(0, 5)).cos().float()[None, None]
        torch.testing.assert_close(
            convolution(field), torch.zeros_like(field), rtol=0, atol=2e-6
        )

    def test_layer_commutes_with_periodic_integer_translation(self):
        """This test aims to verify that SNOConv2d is equivariant to periodic grid translations.

        Test ID: C02k
        Given: A seeded layer and a field translated by three rows and minus two columns.
        When: Compare convolution after translation with translation after convolution.
        Expect: Both results agree within 3e-6 absolute and 2e-5 relative tolerance.
        Why: A position-independent Fourier multiplier must not introduce location-dependent behavior.
        """
        torch.manual_seed(7)
        convolution = layer()
        field = values()
        actual = convolution(torch.roll(field, (3, -2), (-2, -1)))
        expected = torch.roll(convolution(field), (3, -2), (-2, -1))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)

    def test_layer_is_linear_in_the_input(self):
        """This test aims to verify that SNOConv2d is linear before the surrounding model's activations.

        Test ID: C02l
        Given: Two deterministic fields a and b and a seeded layer.
        When: Compare the output for 2a-0.5b with 2*layer(a)-0.5*layer(b).
        Expect: Both tensors agree within float32 FFT tolerance.
        Why: Nonlinear operations belong to surrounding blocks rather than this spectral multiplier.
        """
        torch.manual_seed(11)
        convolution = layer()
        a = values()
        b = torch.cos(3 * a)
        torch.testing.assert_close(
            convolution(2 * a - 0.5 * b),
            2 * convolution(a) - 0.5 * convolution(b),
            rtol=3e-5,
            atol=4e-6,
        )

    def test_input_gradient_agrees_with_a_directional_finite_difference(self):
        """This test aims to verify that SNOConv2d differentiates its input through both FFTs.

        Test ID: C02m
        Given: A seeded layer, a deterministic input and an independent perturbation direction.
        When: Compare the autograd directional derivative of mean squared output to a centered difference.
        Expect: Derivatives agree within 0.5 percent relative and 2e-5 absolute tolerance at step 0.002.
        Why: A correct forward pass alone does not establish that training can differentiate through it.
        """
        torch.manual_seed(3)
        convolution = layer()
        field = values().requires_grad_()
        direction = torch.cos(2 * field.detach())
        loss = convolution(field).square().mean()
        gradient = torch.autograd.grad(loss, field)[0]
        analytic = (gradient * direction).sum()
        step = 0.002
        plus = convolution(field.detach() + step * direction).square().mean()
        minus = convolution(field.detach() - step * direction).square().mean()
        numerical = (plus - minus) / (2 * step)
        self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(analytic, numerical, rtol=0.005, atol=2e-5)

    def test_weight_gradient_agrees_with_a_directional_finite_difference(self):
        """This test aims to verify that SNOConv2d differentiates all four learned matrix terms.

        Test ID: C02n
        Given: A seeded two-input, three-output layer and a direction spanning every weight.
        When: Compare the autograd directional derivative of mean squared output to a centered difference.
        Expect: Derivatives agree within 0.5 percent relative and 2e-5 absolute tolerance at step 0.002.
        Why: Dropped, detached or misindexed basis terms can prevent the intended parameters from training.
        """
        torch.manual_seed(5)
        convolution = layer(in_channels=2, out_channels=3)
        field = values((2, 2, 12, 10))
        direction = torch.sin(
            torch.arange(convolution.weight.numel(), dtype=torch.float32) / 3
        )
        direction = direction.reshape_as(convolution.weight)
        gradient = torch.autograd.grad(
            convolution(field).square().mean(), convolution.weight
        )[0]
        analytic = (gradient * direction).sum()
        original = convolution.weight.detach().clone()
        step = 0.002
        with torch.no_grad():
            convolution.weight.copy_(original + step * direction)
            plus = convolution(field).square().mean()
            convolution.weight.copy_(original - step * direction)
            minus = convolution(field).square().mean()
            convolution.weight.copy_(original)
        self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(
            analytic, (plus - minus) / (2 * step), rtol=0.005, atol=2e-5
        )

    def test_noncontiguous_input_has_the_same_result_as_its_copy(self):
        """This test aims to verify that SNOConv2d accepts noncontiguous BCHW inputs.

        Test ID: C02o
        Given: A 12 by 20 field sliced to every second column, leaving a 12 by 10 view.
        When: Evaluate that view and its contiguous copy.
        Expect: Both output tensors are exactly equal.
        Why: Ordinary dataset slicing must not require an undocumented contiguous-memory restriction.
        """
        convolution = layer()
        field = values((2, 1, 12, 20))[..., ::2]
        self.assertFalse(field.is_contiguous())
        torch.testing.assert_close(
            convolution(field), convolution(field.contiguous()), rtol=0, atol=0
        )

    def test_matching_explicit_output_shape_preserves_the_prediction(self):
        """This test aims to verify that SNOConv2d accepts its own grid as an explicit output shape.

        Test ID: C02p
        Given: A 12 by 10 layer and the same input for both evaluations.
        When: Evaluate once without output_shape and once with output_shape=[12, 10].
        Expect: Both predictions are exactly equal.
        Why: Native callers may explicitly pass the unchanged resolution.
        """
        convolution = layer()
        field = values()
        torch.testing.assert_close(
            convolution(field, output_shape=[12, 10]),
            convolution(field),
            rtol=0,
            atol=0,
        )


class LayerStateTests(TorchTests):
    def test_only_four_real_channel_matrices_per_band_are_learned(self):
        """This test aims to verify that SNOConv2d learns only its four real matrices per band.

        Test ID: C03a
        Given: A two-input, three-output layer with an explicit shear schedule.
        When: Inspect its named parameters.
        Expect: Only weight exists, with shape (bands, 4, 2, 3) and float32 dtype.
        Why: Gates, complex matrices or a bias would change the chosen SNO parameterization.
        """
        convolution = layer(in_channels=2, out_channels=3)
        self.assertEqual(tuple(dict(convolution.named_parameters())), ("weight",))
        self.assertEqual(
            tuple(convolution.weight.shape), (convolution.basis_real.shape[0], 4, 2, 3)
        )
        self.assertEqual(convolution.weight.dtype, torch.float32)

    def test_initialization_matches_the_declared_normal_scale(self):
        """This test aims to verify that SNOConv2d initializes weights with its declared channel scale.

        Test ID: C03b
        Given: A two-input, three-output layer constructed from PyTorch seed 23.
        When: Independently draw a normal tensor of the same shape from seed 23 and divide by four.
        Expect: The independently drawn tensor exactly equals weight.
        Why: Initialization must preserve the specified four-term and input-channel normalization.
        """
        torch.manual_seed(23)
        convolution = layer(in_channels=2, out_channels=3)
        torch.manual_seed(23)
        expected = torch.randn(convolution.weight.shape, dtype=torch.float32) / 4
        torch.testing.assert_close(convolution.weight, expected, rtol=0, atol=0)

    def test_initialization_advances_only_the_declared_random_draw(self):
        """This test aims to verify that SNOConv2d consumes only the weight initialization RNG draw.

        Test ID: C03c
        Given: Layer construction and an independent normal draw both start at seed 23.
        When: Compare the CPU RNG states after those operations.
        Expect: The RNG states are exactly equal.
        Why: Building deterministic windows must not reseed or consume additional random values.
        """
        torch.manual_seed(23)
        convolution = layer()
        actual = torch.get_rng_state()
        torch.manual_seed(23)
        torch.randn(convolution.weight.shape)
        self.assertTrue(torch.equal(actual, torch.get_rng_state()))

    def test_forward_leaves_the_input_unchanged(self):
        """This test aims to verify that SNOConv2d does not overwrite caller-owned input data.

        Test ID: C03d
        Given: A deterministic input and an exact copy of its values.
        When: Evaluate the layer.
        Expect: The original input still equals the copy exactly.
        Why: Reusing a field in another model or residual path must remain safe.
        """
        convolution = layer()
        field = values()
        before = field.clone()
        convolution(field)
        torch.testing.assert_close(field, before, rtol=0, atol=0)

    def test_forward_does_not_consume_random_values(self):
        """This test aims to verify that SNOConv2d evaluation leaves the RNG state unchanged.

        Test ID: C03e
        Given: An already initialized layer and the current CPU RNG state.
        When: Evaluate a deterministic input.
        Expect: The RNG state is exactly unchanged.
        Why: This spectral operation has no stochastic forward behavior.
        """
        convolution = layer()
        before = torch.get_rng_state()
        convolution(values())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_transform_is_identity_for_projected_skip_channels(self):
        """This test aims to verify that SNOConv2d.transform returns fixed-grid skip tensors unchanged.

        Test ID: C03f
        Given: A two-input, three-output layer and an already projected three-channel skip tensor.
        When: Call transform with no output shape or the matching shape (12, 10).
        Expect: Both calls return the same tensor object.
        Why: Neuralop calls transform after its skip projection, whose channels can differ from input channels.
        """
        convolution = layer(in_channels=2, out_channels=3)
        field = values((2, 3, 12, 10))
        self.assertIs(convolution.transform(field), field)
        self.assertIs(convolution.transform(field, output_shape=(12, 10)), field)

    def test_mutating_configuration_lists_does_not_change_the_layer(self):
        """This test aims to verify that SNOConv2d owns its grid and shear declarations.

        Test ID: C03g
        Given: Caller-owned size, n_modes and shear lists used to construct a layer.
        When: Replace the contents of those lists after construction.
        Expect: Evaluation on the original grid gives exactly the original prediction.
        Why: Later experiment-configuration edits must not silently alter an existing model.
        """
        size, modes, shears = [12, 10], [12, 10], [1, 1]
        convolution = layer(size=size, n_modes=modes, shears=shears)
        field = values()
        expected = convolution(field)
        size[:] = [24, 20]
        modes[:] = [24, 20]
        shears[:] = [2, 2]
        torch.testing.assert_close(convolution(field), expected, rtol=0, atol=0)

    def test_layers_own_independent_basis_buffers(self):
        """This test aims to verify that SNOConv2d does not share writable basis storage between instances.

        Test ID: C03h
        Given: Two separately constructed layers with the same grid and shears.
        When: Clear the first layer's real and imaginary basis buffers.
        Expect: Both buffers in the second layer retain their exact original values.
        Why: Shared mutable buffers would allow one model to corrupt another model's operator.
        """
        first, second = layer(), layer()
        expected_real = second.basis_real.clone()
        expected_imag = second.basis_imag.clone()
        first.basis_real.zero_()
        first.basis_imag.zero_()
        torch.testing.assert_close(second.basis_real, expected_real, rtol=0, atol=0)
        torch.testing.assert_close(second.basis_imag, expected_imag, rtol=0, atol=0)

    def test_checkpoint_round_trip_preserves_predictions(self):
        """This test aims to verify that SNOConv2d predictions survive a serialized state round trip.

        Test ID: C03i
        Given: A seeded layer saved to an in-memory checkpoint and a newly initialized matching layer.
        When: Deserialize the checkpoint and load it with strict checking.
        Expect: Both layers predict exactly the same output for a fixed input.
        Why: Learned matrices, basis buffers and construction metadata must remain reusable together.
        """
        torch.manual_seed(29)
        original = layer()
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        saved = torch.load(stream, weights_only=True)
        restored = layer()
        restored.load_state_dict(saved, strict=True)
        torch.testing.assert_close(
            restored(values()), original(values()), rtol=0, atol=0
        )

    def test_checkpoint_rejects_same_shaped_but_different_shear_layout(self):
        """This test aims to verify that SNOConv2d rejects a checkpoint whose band meaning differs.

        Test ID: C03j
        Given: Two 12 by 10 layers using shears (1, 2) and (2, 1), which have equal band counts.
        When: Load the first layer's state into the second.
        Expect: An error names the incompatible configuration or shear declaration.
        Why: Matching parameter shapes cannot establish matching radial and angular band identities.
        """
        original = layer(shears=(1, 2))
        restored = layer(shears=(2, 1))
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "configuration|shears|match"
        ):
            restored.load_state_dict(original.state_dict(), strict=True)

    def test_checkpoint_rejects_an_unknown_metadata_version(self):
        """This test aims to verify that SNOConv2d refuses an unknown checkpoint schema version.

        Test ID: C03k
        Given: A saved layer state whose extra-state version is changed from one to 999.
        When: Load that state into a matching layer.
        Expect: An error identifies the incompatible version or configuration.
        Why: Future parameter interpretations must not be silently accepted as today's contract.
        """
        convolution = layer()
        saved = convolution.state_dict()
        saved["_extra_state"] = {**saved["_extra_state"], "version": 999}
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "version|configuration|match"
        ):
            layer().load_state_dict(saved, strict=True)

    def test_constructor_ignores_global_default_dtype_and_device(self):
        """This test aims to verify that SNOConv2d explicitly creates float32 CPU state.

        Test ID: C03l
        Given: PyTorch's default dtype is float64 inside a default meta-device context.
        When: Construct a layer and inspect its parameters and buffers.
        Expect: Every tensor is float32 on CPU.
        Why: Global settings must not silently alter the declared initialization precision or placement.
        """
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with torch.device("meta"):
                convolution = layer()
        finally:
            torch.set_default_dtype(original_dtype)
        for name, tensor in (
            *convolution.named_parameters(),
            *convolution.named_buffers(),
        ):
            with self.subTest(name=name):
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertEqual(tensor.device.type, "cpu")

    def test_real_module_conversion_preserves_the_imaginary_basis(self):
        """This test aims to verify that SNOConv2d.float keeps its directional imaginary basis intact.

        Test ID: C03m
        Given: A layer with a nonzero imaginary basis buffer and its original prediction.
        When: Apply float() to the module and evaluate the same input.
        Expect: The imaginary buffer and prediction are exactly unchanged.
        Why: Storing a complex buffer directly could silently discard its imaginary part during real conversion.
        """
        convolution = layer()
        field = values()
        expected = convolution(field)
        imaginary = convolution.basis_imag.clone()
        self.assertGreater(float(imaginary.abs().max()), 0)
        convolution.float()
        torch.testing.assert_close(convolution.basis_imag, imaginary, rtol=0, atol=0)
        torch.testing.assert_close(convolution(field), expected, rtol=0, atol=0)

    def test_dense_backend_implementation_labels_are_equivalent(self):
        """This test aims to verify that SNOConv2d treats both supported dense implementation labels identically.

        Test ID: C03n
        Given: Two layers initialized from seed 47 with implementation factorized and reconstructed.
        When: Evaluate both on the same input with factorization=None.
        Expect: Their predictions are exactly equal.
        Why: Both backend labels denote the same contraction when there is no tensor factorization.
        """
        torch.manual_seed(47)
        factorized = layer(implementation="factorized")
        torch.manual_seed(47)
        reconstructed = layer(implementation="reconstructed")
        torch.testing.assert_close(
            factorized(values()), reconstructed(values()), rtol=0, atol=0
        )

    def test_empty_decomposition_dictionary_matches_omission(self):
        """This test aims to verify that SNOConv2d accepts neuralop's empty decomposition dictionary.

        Test ID: C03o
        Given: Two equally seeded dense layers, one with decomposition_kwargs={} and one with None.
        When: Evaluate the same input.
        Expect: Their predictions are exactly equal.
        Why: The two empty native declarations carry no decomposition instructions.
        """
        torch.manual_seed(53)
        empty = layer(decomposition_kwargs={})
        torch.manual_seed(53)
        omitted = layer()
        torch.testing.assert_close(empty(values()), omitted(values()), rtol=0, atol=0)

    def test_checkpoint_rejects_equal_rfft_shapes_with_different_spatial_widths(self):
        """This test aims to verify that SNOConv2d checks spatial size rather than only stored spectral shape.

        Test ID: C03p
        Given: Full-band layers for widths 10 and 11, both with height 12 and six rFFT columns.
        When: Load the even-width layer's state into the odd-width layer.
        Expect: An error identifies the incompatible size or configuration.
        Why: Equal parameter and buffer shapes cannot distinguish different inverse-FFT widths.
        """
        original = layer(size=(12, 10), n_modes=(12, 10), shears=())
        restored = layer(size=(12, 11), n_modes=(12, 11), shears=())
        self.assertEqual(original.basis_real.shape, restored.basis_real.shape)
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "size|configuration|match"
        ):
            restored.load_state_dict(original.state_dict(), strict=True)


class ModelTests(TorchTests):
    def test_every_native_block_uses_an_independent_sno_layer(self):
        """This test aims to verify that build_sno installs one independent SNOConv2d in each native block.

        Test ID: N02a
        Given: A model requested with two blocks and hidden width four.
        When: Inspect its native spectral layers and their parameter storage.
        Expect: Both layers are SNOConv2d instances with distinct weight storage.
        Why: Reusing one layer instance would unintentionally tie the learned operators across depth.
        """
        model = build()
        layers = model.fno_blocks.convs
        self.assertEqual(len(layers), 2)
        self.assertTrue(all(type(item) is SNOConv2d for item in layers))
        self.assertEqual(len({item.weight.data_ptr() for item in layers}), 2)

    def test_default_depth_is_four(self):
        """This test aims to verify that build_sno uses four layers when depth is omitted.

        Test ID: N02b
        Given: Explicit channel counts, size and shear schedule, with no n_layers argument.
        When: Construct the model.
        Expect: Exactly four spectral layers are present.
        Why: The convenience entry point must give its documented default depth a stable meaning.
        """
        model = build_sno(
            in_channels=2, out_channels=3, hidden_channels=4, size=(8, 9), shears=(1, 1)
        )
        self.assertEqual(len(model.fno_blocks.convs), 4)

    def test_prediction_matches_an_explicit_native_architecture(self):
        """This test aims to verify that build_sno preserves the explicitly specified native backbone computation.

        Test ID: N02c
        Given: The public builder and an independent native FNO declaration both use one biased affine lift and each start from seed 31.
        When: Evaluate both on two-channel 8 by 9 fields.
        Expect: Their three-channel predictions are exactly equal.
        Why: A custom spectral method must not silently alter surrounding lifts, skips, normalization or projection.
        """
        torch.manual_seed(31)
        actual = build()
        torch.manual_seed(31)
        expected = native()
        field = values((2, 2, 8, 9))
        result = actual(field)
        self.assertEqual(tuple(result.shape), (2, 3, 8, 9))
        torch.testing.assert_close(result, expected(field), rtol=0, atol=0)

    def test_input_gradient_matches_the_explicit_native_model(self):
        """This test aims to verify that build_sno preserves the native derivative with respect to input fields.

        Test ID: N02d
        Given: Equally seeded public and explicit native models and separate copies of one input.
        When: Differentiate each mean squared prediction with respect to its input.
        Expect: The finite input gradients are exactly equal.
        Why: Backend integration must retain differentiability through skips, normalization and custom convolutions.
        """
        torch.manual_seed(31)
        actual = build()
        torch.manual_seed(31)
        expected = native()
        field = values((2, 2, 8, 9)).requires_grad_()
        reference = field.detach().clone().requires_grad_()
        gradient = torch.autograd.grad(actual(field).square().mean(), field)[0]
        reference_gradient = torch.autograd.grad(
            expected(reference).square().mean(), reference
        )[0]
        self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0)

    def test_all_model_parameters_receive_native_gradients(self):
        """This test aims to verify that build_sno preserves gradients for every native model parameter.

        Test ID: N02e
        Given: Equally seeded public and explicit native models and a fixed input field.
        When: Backpropagate mean squared predictions through each model.
        Expect: Corresponding parameters all receive finite and exactly equal gradient tensors.
        Why: Correct outputs alone cannot rule out detached spectral weights or missing training paths.
        """
        torch.manual_seed(31)
        actual = build()
        torch.manual_seed(31)
        expected = native()
        field = values((2, 2, 8, 9))
        actual(field).square().mean().backward()
        expected(field).square().mean().backward()
        actual_parameters = dict(actual.named_parameters())
        expected_parameters = dict(expected.named_parameters())
        self.assertEqual(actual_parameters.keys(), expected_parameters.keys())
        for name, parameter in actual_parameters.items():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                torch.testing.assert_close(
                    parameter.grad, expected_parameters[name].grad, rtol=0, atol=0
                )

    def test_full_model_checkpoint_restores_predictions(self):
        """This test aims to verify that build_sno predictions survive native model serialization.

        Test ID: N02f
        Given: A seeded model saved to an in-memory checkpoint and a freshly initialized matching model.
        When: Load the trusted serialized state using a copy of its mapping.
        Expect: Both models produce exactly the same prediction.
        Why: Native callable metadata and layer-specific bank state must coexist in a reusable checkpoint.
        """
        torch.manual_seed(37)
        original = build()
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        # This trusted stream was created above; native metadata contains a factory callable.
        saved = torch.load(stream, weights_only=False)
        restored = build()
        restored.load_state_dict(saved.copy(), strict=True)
        field = values((2, 2, 8, 9))
        torch.testing.assert_close(restored(field), original(field), rtol=0, atol=0)

    def test_builder_consumes_the_same_rng_as_native_construction(self):
        """This test aims to verify that build_sno uses the same initialization stream as its native declaration.

        Test ID: N02g
        Given: Both construction paths start at seed 41.
        When: Read their resulting CPU RNG states.
        Expect: The states are exactly equal.
        Why: A convenience builder must not reseed experiments or add hidden random draws.
        """
        torch.manual_seed(41)
        build()
        actual = torch.get_rng_state()
        torch.manual_seed(41)
        native()
        self.assertTrue(torch.equal(actual, torch.get_rng_state()))

    def test_builder_rejects_unexposed_architecture_options(self):
        """This test aims to verify that build_sno rejects settings outside its declared model API.

        Test ID: N02h
        Given: An attempted padding override, alternative convolution factory or n_modes override.
        When: Call build_sno with that extra keyword.
        Expect: TypeError identifies the unexpected keyword.
        Why: The common comparison architecture and full-grid spectral contract must remain explicit.
        """
        for name, value in (
            ("domain_padding", 0.1),
            ("conv_module", object),
            ("n_modes", (4, 4)),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(TypeError, name):
                    build(**{name: value})

    def test_builder_keeps_the_native_even_height_requirement(self):
        """This test aims to verify that build_sno retains its shared backbone's documented even-height restriction.

        Test ID: N02i
        Given: A requested model grid with height seven and width nine.
        When: Construct and attempt to evaluate that model.
        Expect: ValueError identifies the even-height requirement before a prediction is returned.
        Why: Standalone-layer parity support must not be confused with the current shared model contract.
        """
        with self.assertRaisesRegex(ValueError, "even"):
            model = build(size=(7, 9))
            model(values((2, 2, 7, 9)))

    def test_builder_copies_caller_grid_and_shear_lists(self):
        """This test aims to verify that build_sno predictions do not follow later caller-list edits.

        Test ID: N02j
        Given: A model built from caller-owned size=[8, 9] and shears=[1, 1].
        When: Replace those lists with [16, 18] and [2, 2] after construction.
        Expect: The original 8 by 9 prediction remains exactly unchanged.
        Why: A model's spectral meaning must not depend on mutable experiment configuration.
        """
        size, shears = [8, 9], [1, 1]
        model = build(size=size, shears=shears)
        field = values((2, 2, 8, 9))
        expected = model(field)
        size[:] = [16, 18]
        shears[:] = [2, 2]
        torch.testing.assert_close(model(field), expected, rtol=0, atol=0)

    def test_model_rejects_a_different_input_grid(self):
        """This test aims to verify that build_sno enforces its fixed spatial size during model evaluation.

        Test ID: N02k
        Given: A model built for 8 by 9 samples and an 8 by 11 input.
        When: Evaluate the model.
        Expect: ValueError identifies the spatial size mismatch.
        Why: The native backbone must not bypass the custom layer's bank-grid contract.
        """
        with self.assertRaisesRegex(ValueError, "size|spatial|grid"):
            build()(values((2, 2, 8, 11)))

    def test_model_blocks_have_independent_basis_storage(self):
        """This test aims to verify that build_sno gives each spectral block its own basis buffers.

        Test ID: N02l
        Given: A two-block model with the same grid and shear schedule in both blocks.
        When: Inspect the storage addresses of their real and imaginary bases.
        Expect: The two real buffers differ in address, as do the two imaginary buffers.
        Why: An explicit buffer edit in one block must not unexpectedly affect another block.
        """
        first, second = build().fno_blocks.convs
        self.assertNotEqual(first.basis_real.data_ptr(), second.basis_real.data_ptr())
        self.assertNotEqual(first.basis_imag.data_ptr(), second.basis_imag.data_ptr())


if __name__ == "__main__":
    unittest.main()
