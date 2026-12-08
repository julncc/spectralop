"""Check periodic U-Net branches and U/IU spectral operator equations."""

import copy
import io
import math
from pathlib import Path
import pickle
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.fno import build_fno
from spectralop.models.lagrangian import build_lfno, build_lsno
from spectralop.models.sno import build_sno
from spectralop.layers.local_unet import UNet2d
from spectralop.models.unet import with_unet


def values(shape=(2, 2, 8, 10)):
    """Return bounded nonconstant fields without drawing random values."""
    return torch.sin(torch.arange(math.prod(shape), dtype=torch.float32) / 11).reshape(
        shape
    )


def source(kind="fno", *, n_layers=2, n_modes=(4, 5), size=(8, 10)):
    """Keep all four families small while retaining their distinct spectral cores."""
    options = dict(in_channels=2, out_channels=2, hidden_channels=4, n_layers=n_layers)
    if kind == "fno":
        return build_fno(**options, n_modes=n_modes)
    if kind == "sno":
        return build_sno(**options, size=size, shears=(1,))
    options.update(
        size=size,
        residual_channels=(1, 0),
        predictor_hidden_channels=4,
        predictor_n_modes=(4, 4),
        predictor_n_layers=1,
        n_streams=2,
        sigma=0.3,
        scale=0.2,
        steps=2,
    )
    if kind == "lsno":
        return build_lsno(**options, shears=(1,))
    if kind == "lfno":
        return build_lfno(**options, n_modes=n_modes)
    raise ValueError(f"unknown test family {kind}")


def correction(model):
    """Select the field operator, leaving a Lagrangian predictor separate."""
    return model.core if hasattr(model, "core") else model


def enhanced(kind="fno", variant="u", **changes):
    """Construct one small model using the public enhancement API."""
    base = source(kind, n_layers=1 if variant == "iu" else 2)
    options = dict(variant=variant, unet_channels=2, unet_levels=1)
    if variant == "iu":
        options["iterations"] = 3
    options.update(changes)
    return with_unet(base, **options)


def activate(model):
    """Activate final projections so branch gradients cannot be hidden by zeros."""
    operators = [(correction(model), 0.2)]
    if hasattr(model, "predictor"):
        operators.append((model.predictor.operator, 0.03))
    with torch.no_grad():
        for operator, amplitude in operators:
            weight = operator.projection.fcs[-1].weight
            weight.copy_(
                torch.linspace(-amplitude, amplitude * 1.3, weight.numel()).reshape_as(
                    weight
                )
            )


def probe(output):
    """Use a spatially varying loss derivative to expose learned motion."""
    weights = torch.cos(
        torch.arange(output.numel(), dtype=output.dtype) / 7
    ).reshape_as(output)
    return (output * weights).mean()


class Scale(nn.Module):
    """Supply an exactly known linear block and count its evaluations."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.calls = 0

    def forward(self, field, output_shape=None):
        self.calls += 1
        return self.factor * field


class LearnedScale(nn.Module):
    """Use one trainable scalar for an independent recurrent-gradient oracle."""

    def __init__(self, factor):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(factor, dtype=torch.float32))

    def forward(self, field):
        return self.weight * field


def prescribe_equation(blocks):
    """Choose K=2I, W=3I and U=4I, giving Wv+Kv+U(v-Kv)=v."""
    blocks.convs[0] = Scale(2)
    blocks.fno_skips[0] = Scale(3)
    blocks.unets[0] = Scale(4)


class PixelPattern(nn.Module):
    """Return two distinguishable coarse-grid channels for an upsampling oracle."""

    def forward(self, field):
        batch, _, height, width = field.shape
        pattern = torch.arange(height * width, dtype=field.dtype).reshape(
            1, 1, height, width
        )
        return torch.cat((pattern, pattern + 100), dim=1).repeat(batch, 1, 1, 1)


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
        torch.manual_seed(17)

    def tearDown(self):
        torch.set_rng_state(self.original_rng)

    def assert_learning_gradient(self, parameter):
        """Require a connected, finite and nonzero derivative."""
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(parameter.grad.abs().max().item(), 0)

    def assert_same_state(self, actual, expected):
        """Compare tensors exactly and preserve plain checkpoint settings."""
        self.assertEqual(actual.keys(), expected.keys())
        for name, value in actual.items():
            with self.subTest(state=name):
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
                elif name == "_metadata":
                    # Native metadata contains partial factories whose copies
                    # compare by identity despite equal constructor settings.
                    self.assertEqual(pickle.dumps(value), pickle.dumps(expected[name]))
                else:
                    self.assertEqual(value, expected[name])


class PeriodicUNetTests(TorchTests):
    def test_local_unet_preserves_even_and_odd_spatial_shapes(self):
        """This test aims to verify that UNet2d returns the input channel count and spatial shape for both even and odd grids.

        Test ID: U01a
        Given: Three-channel fields on 8 by 10 and 9 by 11 grids and a two-level U-Net.
        When: Evaluate the local network.
        Expect: Each finite output has exactly its corresponding input shape.
        Why: Pooling and decoder skip connections must not lose the final row or column on odd grids.
        """
        network = UNet2d(3, hidden_channels=2, levels=2)
        for shape in ((2, 3, 8, 10), (2, 3, 9, 11)):
            with self.subTest(shape=shape):
                result = network(values(shape))
                self.assertEqual(tuple(result.shape), shape)
                self.assertTrue(torch.isfinite(result).all())

    def test_first_convolution_wraps_an_impulse_across_both_periodic_seams(self):
        """This test aims to verify that UNet2d applies circular boundary conditions in its spatial convolutions.

        Test ID: U01b
        Given: A unit impulse at the upper-left corner of a 5 by 7 field and an all-ones first 3 by 3 kernel.
        When: Capture the first convolution's output before activation.
        Expect: Exactly the nine periodic neighbors at rows (4,0,1) and columns (6,0,1) equal one.
        Why: Zero or reflected padding would change information transfer across the periodic boundary.
        """
        network = UNet2d(1, hidden_channels=1, levels=1)
        convolution = next(
            module
            for module in network.encoders[0].modules()
            if isinstance(module, nn.Conv2d)
        )
        with torch.no_grad():
            convolution.weight.fill_(1)
            convolution.bias.zero_()
        captured = []
        handle = convolution.register_forward_hook(
            lambda module, args, output: captured.append(output)
        )
        field = torch.zeros(1, 1, 5, 7)
        field[..., 0, 0] = 1
        try:
            network(field)
        finally:
            handle.remove()
        expected = torch.zeros_like(field)
        for row in (4, 0, 1):
            for column in (6, 0, 1):
                expected[..., row, column] = 1
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)

    def test_odd_grid_pooling_averages_wrapped_two_by_two_cells(self):
        """This test aims to verify that UNet2d pads odd grid edges periodically before average pooling.

        Test ID: U01c
        Given: A 5 by 7 integer-valued field, one level and an identity encoder.
        When: Capture the bottleneck input after pooling.
        Expect: Each of the 3 by 4 coarse pixels equals the mean of its four source pixels with row and column indices wrapped modulo 5 and 7.
        Why: Dropping an odd edge or padding it with zeros would change the coarse field's boundary information.
        """
        network = UNet2d(1, hidden_channels=1, levels=1)
        network.encoders[0] = nn.Identity()
        captured = []
        handle = network.bottleneck.register_forward_pre_hook(
            lambda module, args: captured.append(args[0])
        )
        field = torch.arange(35, dtype=torch.float32).reshape(1, 1, 5, 7)
        try:
            network(field)
        finally:
            handle.remove()
        expected = torch.empty(1, 1, 3, 4)
        for row in range(3):
            for column in range(4):
                expected[..., row, column] = (
                    sum(
                        field[..., (2 * row + dy) % 5, (2 * column + dx) % 7]
                        for dy in (0, 1)
                        for dx in (0, 1)
                    )
                    / 4
                )
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)

    def test_decoder_uses_nearest_upsampling_cropped_to_the_odd_skip_grid(self):
        """This test aims to verify that UNet2d aligns an upsampled coarse field with its odd-shaped skip connection.

        Test ID: U01d
        Given: A 5 by 7 field, an identity encoder and two prescribed 3 by 4 bottleneck channels.
        When: Capture the first decoder input.
        Expect: The coarse channels are repeated twice per axis, cropped to 5 by 7, and followed by the unchanged encoder skip channel.
        Why: Interpolation, crop position and concatenation order define which spatial features the decoder receives.
        """
        network = UNet2d(1, hidden_channels=1, levels=1)
        network.encoders[0] = nn.Identity()
        network.bottleneck = PixelPattern()
        captured = []
        handle = network.decoders[0].register_forward_pre_hook(
            lambda module, args: captured.append(args[0])
        )
        field = torch.arange(35, dtype=torch.float32).reshape(1, 1, 5, 7)
        try:
            network(field)
        finally:
            handle.remove()
        coarse = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        coarse = torch.cat((coarse, coarse + 100), dim=1)
        upsampled = coarse.repeat_interleave(2, -2).repeat_interleave(2, -1)[
            ..., :5, :7
        ]
        torch.testing.assert_close(
            captured[0], torch.cat((upsampled, field), dim=1), rtol=0, atol=0
        )

    def test_local_unet_preserves_input_autograd(self):
        """This test aims to verify that UNet2d remains differentiable through pooling, skip concatenation and upsampling.

        Test ID: U01e
        Given: A requires_grad three-channel field on an odd 9 by 11 grid.
        When: Backpropagate a spatially varying output loss through a two-level U-Net.
        Expect: The input receives a finite nonzero gradient.
        Why: The added local branch must connect its scientific input to downstream optimization.
        """
        field = values((2, 3, 9, 11)).requires_grad_()
        probe(UNet2d(3, hidden_channels=2, levels=2)(field)).backward()
        self.assert_learning_gradient(field)

    def test_local_unet_leaves_its_input_unchanged(self):
        """This test aims to verify that UNet2d does not modify caller-owned field values.

        Test ID: U01f
        Given: A saved copy of a nonconstant three-channel 9 by 11 input.
        When: Run the local network and then overwrite its returned output.
        Expect: The original input still equals its saved copy exactly.
        Why: Encoder operations and returned tensors must not alias mutable scientific input storage.
        """
        field = values((2, 3, 9, 11))
        original = field.clone()
        output = UNet2d(3, hidden_channels=2, levels=2)(field)
        with torch.no_grad():
            output.zero_()
        torch.testing.assert_close(field, original, rtol=0, atol=0)

    def test_local_unet_rejects_axes_smaller_than_its_declared_depth(self):
        """This test aims to verify that UNet2d enforces its minimum input resolution.

        Test ID: U01g
        Given: A two-level network and inputs with height three or width three.
        When: Evaluate the network.
        Expect: ValueError identifies the minimum size or level constraint.
        Why: Each declared pooling level requires an input axis of at least 2**levels samples.
        """
        network = UNet2d(2, levels=2)
        for shape in ((1, 2, 3, 8), (1, 2, 8, 3)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(
                    ValueError, "size|height|width|level|least"
                ):
                    network(values(shape))

    def test_local_unet_rejects_nonfinite_input_values(self):
        """This test aims to verify that UNet2d refuses nonfinite scientific inputs.

        Test ID: U01h
        Given: A field containing one NaN, positive infinity or negative infinity.
        When: Evaluate the local network.
        Expect: ValueError identifies the required finite values.
        Why: Convolutions must not silently spread invalid observations through the multiscale branch.
        """
        network = UNet2d(2, levels=1)
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=invalid):
                field = values()
                field[0, 0, 0, 0] = invalid
                with self.assertRaisesRegex(ValueError, "finite"):
                    network(field)

    def test_local_unet_requires_float32_inputs(self):
        """This test aims to verify that UNet2d rejects input precision outside its float32 contract.

        Test ID: U01i
        Given: Otherwise valid fields converted to float64, float16 or integer dtype.
        When: Evaluate the network.
        Expect: TypeError identifies the dtype requirement.
        Why: The reusable branch must not imply unverified mixed-precision or float64 support.
        """
        network = UNet2d(2, levels=1)
        for dtype in (torch.float64, torch.float16, torch.int64):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(TypeError, "float32|dtype"):
                    network(values().to(dtype))

    def test_local_unet_counts_require_python_integers(self):
        """This test aims to verify that UNet2d rejects noninteger channel and level counts.

        Test ID: U01j
        Given: channels, hidden_channels or levels replaced by True, 2.0 or a string.
        When: Construct the network.
        Expect: TypeError identifies the offending count.
        Why: Architecture dimensions must not depend on implicit numeric conversion.
        """
        for name in ("channels", "hidden_channels", "levels"):
            for count in (True, 2.0, "2"):
                options = dict(channels=2, hidden_channels=2, levels=1)
                options[name] = count
                with self.subTest(name=name, count=count):
                    with self.assertRaisesRegex(TypeError, name):
                        UNet2d(**options)

    def test_local_unet_counts_must_be_positive(self):
        """This test aims to verify that UNet2d rejects empty channel axes and zero pooling depth.

        Test ID: U01k
        Given: channels, hidden_channels or levels replaced by zero or minus one.
        When: Construct the network.
        Expect: ValueError identifies the offending count.
        Why: The public local architecture requires positive widths and at least one encoder-decoder level.
        """
        for name in ("channels", "hidden_channels", "levels"):
            for count in (0, -1):
                options = dict(channels=2, hidden_channels=2, levels=1)
                options[name] = count
                with self.subTest(name=name, count=count):
                    with self.assertRaisesRegex(ValueError, name):
                        UNet2d(**options)

    def test_local_unet_initializes_float32_under_a_float64_default(self):
        """This test aims to verify that UNet2d explicitly constructs its declared float32 parameters.

        Test ID: U01l
        Given: PyTorch's ambient default dtype temporarily changed to float64.
        When: Construct a U-Net, restore the default and evaluate a float32 field.
        Expect: Every parameter and the prediction have float32 dtype.
        Why: A global dtype preference must not silently create an unsupported local branch precision.
        """
        original = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            network = UNet2d(2, hidden_channels=2, levels=1)
        finally:
            torch.set_default_dtype(original)
        self.assertTrue(
            all(parameter.dtype == torch.float32 for parameter in network.parameters())
        )
        self.assertEqual(network(values()).dtype, torch.float32)

    def test_local_unet_stages_use_the_declared_doubling_widths_and_two_convolutions(
        self,
    ):
        """This test aims to verify that UNet2d constructs its declared encoder, bottleneck and decoder stages.

        Test ID: U01m
        Given: Three scientific channels, hidden_channels=2 and levels=2.
        When: Inspect the local stage architecture.
        Expect: Two circular 3 by 3 Conv2d-plus-GELU pairs per stage, encoder widths 2 and 4, bottleneck width 8, decoder widths 4 and 2, and a final 2-to-3 channel 1 by 1 projection.
        Why: Width scheduling and concatenated skip dimensions determine the advertised local capacity and reusable tensor interface.
        """
        network = UNet2d(3, hidden_channels=2, levels=2)
        stages = [*network.encoders, network.bottleneck, *network.decoders]
        dimensions = ((3, 2), (2, 4), (4, 8), (12, 4), (6, 2))
        for stage, (incoming, outgoing) in zip(stages, dimensions):
            self.assertEqual(
                [type(module) for module in stage],
                [nn.Conv2d, nn.GELU, nn.Conv2d, nn.GELU],
            )
            self.assertEqual(
                (stage[0].in_channels, stage[0].out_channels), (incoming, outgoing)
            )
            self.assertEqual(
                (stage[2].in_channels, stage[2].out_channels), (outgoing, outgoing)
            )
            for convolution in (stage[0], stage[2]):
                self.assertEqual(convolution.kernel_size, (3, 3))
                self.assertEqual(convolution.padding_mode, "circular")
        self.assertEqual(
            (network.projection.in_channels, network.projection.out_channels), (2, 3)
        )
        self.assertEqual(network.projection.kernel_size, (1, 1))

    def test_local_unet_final_projection_has_no_output_activation(self):
        """This test aims to verify that UNet2d returns the signed result of its final linear projection.

        Test ID: U01n
        Given: Final projection weights set to zero and every final bias set to minus two.
        When: Evaluate the local network on a nonconstant input.
        Expect: Every output value is exactly minus two.
        Why: Adding a final GELU or positivity constraint would change the local correction's mathematical range.
        """
        network = UNet2d(2, hidden_channels=2, levels=1)
        with torch.no_grad():
            network.projection.weight.zero_()
            network.projection.bias.fill_(-2)
        torch.testing.assert_close(
            network(values()), torch.full_like(values(), -2), rtol=0, atol=0
        )

    def test_standalone_local_unet_replays_a_weights_only_checkpoint(self):
        """This test aims to verify that the reusable UNet2d restores its own plain state dictionary.

        Test ID: U01o
        Given: A standalone two-level U-Net with nonzero initialized weights and a 9 by 11 input.
        When: Save its state, deserialize with weights_only=True and load into an equivalent fresh U-Net.
        Expect: Predictions are exactly equal in the same CPU environment.
        Why: Reusing the local branch outside an operator must not require native model metadata or custom deserialization.
        """
        original = UNet2d(3, hidden_channels=2, levels=2)
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        restored = UNet2d(3, hidden_channels=2, levels=2)
        restored.load_state_dict(torch.load(stream, weights_only=True))
        field = values((2, 3, 9, 11))
        torch.testing.assert_close(restored(field), original(field), rtol=0, atol=0)


class UpdateEquationTests(TorchTests):
    def test_u_update_applies_the_unet_to_the_spectral_residual(self):
        """This test aims to verify that a U block computes GELU(Wv+Kv+U(v-Kv)).

        Test ID: U02a
        Given: Prescribed maps K(v)=2v, W(v)=3v and U(r)=4r on exactly representable dyadic input values.
        When: Apply one enhanced block to a signed nonconstant field.
        Expect: The result equals GELU(v), since the preactivation is 3v+2v+4(v-2v)=v.
        Why: Applying U to v, changing the residual sign or retaining extra normalization changes this independent algebraic answer.
        """
        blocks = correction(enhanced()).fno_blocks
        prescribe_equation(blocks)
        field = (torch.arange(320, dtype=torch.float32) / 512 - 0.25).reshape(
            1, 4, 8, 10
        )
        torch.testing.assert_close(
            blocks(field, index=0), F.gelu(field), rtol=0, atol=0
        )

    def test_u_update_evaluates_the_spectral_layer_once(self):
        """This test aims to verify that a U block reuses one spectral evaluation in its main and residual branches.

        Test ID: U02b
        Given: A counting spectral map K(v)=2v and prescribed W and U maps.
        When: Evaluate one enhanced block.
        Expect: The spectral map has been called exactly once.
        Why: Recomputing Kv for v-Kv wastes work and can disagree for stateful spectral modules.
        """
        blocks = correction(enhanced()).fno_blocks
        prescribe_equation(blocks)
        blocks(values((1, 4, 8, 10)), index=0)
        self.assertEqual(blocks.convs[0].calls, 1)

    def test_iu_updates_follow_the_shared_residual_recurrence(self):
        """This test aims to verify that IU repeatedly applies v_next=v+delta*GELU(Wv+Kv+U(v-Kv)).

        Test ID: U02c
        Given: Three shared updates, delta=0.2 and prescribed K=2I, W=3I, U=4I.
        When: Apply block indices zero, one and two successively.
        Expect: The result equals three independent scalar updates v_next=v+0.2*GELU(v), and the operator advertises three forward iterations.
        Why: IU uses a residual time-like update with shared weights, not three ordinary U blocks.
        """
        model = enhanced(variant="iu", iterations=3, delta=0.2)
        blocks = correction(model).fno_blocks
        prescribe_equation(blocks)
        actual = values((1, 4, 8, 10))
        expected = actual.clone()
        for index in range(3):
            actual = blocks(actual, index=index)
            expected = expected + 0.2 * F.gelu(expected)
        self.assertEqual(correction(model).n_layers, 3)
        torch.testing.assert_close(actual, expected, rtol=0, atol=5e-7)

    def test_iu_default_delta_is_the_inverse_iteration_count(self):
        """This test aims to verify that IU defaults to delta=1/iterations.

        Test ID: U02d
        Given: Four IU iterations, omitted delta and prescribed K=2I, W=3I, U=4I.
        When: Apply the first shared update.
        Expect: The result equals v+0.25*GELU(v).
        Why: The default update size must track the declared iteration count rather than a fixed hidden constant.
        """
        blocks = correction(enhanced(variant="iu", iterations=4)).fno_blocks
        prescribe_equation(blocks)
        field = values((1, 4, 8, 10))
        torch.testing.assert_close(
            blocks(field, index=0), field + 0.25 * F.gelu(field), rtol=0, atol=3e-7
        )

    def test_iu_parameter_count_does_not_grow_with_iteration_count(self):
        """This test aims to verify that IU shares exactly one spectral, linear and local branch across iterations.

        Test ID: U02e
        Given: Equivalent one-layer sources enhanced with two and five IU iterations.
        When: Count trainable parameters and branch modules.
        Expect: Both models have equal parameter counts and exactly one K, W and U module.
        Why: Creating one parameter set per iteration would turn the shared iterative architecture into a deeper independent network.
        """
        first = enhanced(variant="iu", iterations=2)
        second = enhanced(variant="iu", iterations=5)
        self.assertEqual(
            sum(p.numel() for p in first.parameters()),
            sum(p.numel() for p in second.parameters()),
        )
        for model in (first, second):
            blocks = correction(model).fno_blocks
            self.assertEqual(
                (len(blocks.convs), len(blocks.fno_skips), len(blocks.unets)), (1, 1, 1)
            )

    def test_u_layers_own_independent_branch_parameters(self):
        """This test aims to verify that ordinary U layers keep independent spectral, linear and local weights.

        Test ID: U02f
        Given: A two-layer source enhanced with variant='u'.
        When: Compare parameter storage between the two layers of each branch.
        Expect: Both layers exist and no parameter storage is shared between them.
        Why: Ordinary U and shared IU are different architectures; accidental aliasing would tie weights in the ordinary variant.
        """
        blocks = correction(enhanced()).fno_blocks
        for branches in (blocks.convs, blocks.fno_skips, blocks.unets):
            self.assertEqual(len(branches), 2)
            first = {parameter.data_ptr() for parameter in branches[0].parameters()}
            second = {parameter.data_ptr() for parameter in branches[1].parameters()}
            self.assertTrue(first)
            self.assertTrue(second)
            self.assertFalse(first & second)

    def test_iu_shared_parameter_gradient_matches_the_analytical_chain_rule(self):
        """This test aims to verify that IU accumulates one shared parameter's derivative through every recurrent update.

        Test ID: U02g
        Given: K=0, W=0, U(v)=a*v with learned a=0.5, three updates of size 0.25 and constant input v0=0.375.
        When: Differentiate the mean final state with respect to a.
        Expect: The gradient matches d_next=d+0.25*GELU'(a*v)*(v+a*d), starting at d=0, within 2e-7 absolute tolerance.
        Why: A nonzero gradient alone cannot reveal omitted recurrent contributions or unintended parameter detachment between iterations.
        """
        blocks = correction(enhanced(variant="iu", iterations=3, delta=0.25)).fno_blocks
        blocks.convs[0] = Scale(0)
        blocks.fno_skips[0] = Scale(0)
        blocks.unets[0] = LearnedScale(0.5)
        actual = torch.full((1, 4, 4, 4), 0.375)
        value, derivative = 0.375, 0.0
        for index in range(3):
            actual = blocks(actual, index=index)
            z = 0.5 * value
            probability = 0.5 * (1 + math.erf(z / math.sqrt(2)))
            density = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            derivative += (
                0.25 * (probability + z * density) * (value + 0.5 * derivative)
            )
            value += 0.25 * z * probability
        actual.mean().backward()
        self.assertAlmostEqual(
            blocks.unets[0].weight.grad.item(), derivative, delta=2e-7
        )


class ModelIntegrationTests(TorchTests):
    def test_both_variants_run_on_all_four_model_families(self):
        """This test aims to verify that U and IU preserve each supported model family's prediction interface.

        Test ID: U03a
        Given: FNO, SNO, LSNO and LFNO sources enhanced with each variant.
        When: Evaluate their finite two-channel 8 by 10 inputs.
        Expect: Every prediction is finite with shape (2,2,8,10), and every result has its source model's type.
        Why: A shared enhancement must integrate with both spectral bases and both transported and direct model assemblies.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    model = enhanced(kind, variant)
                    self.assertIs(type(model), type(source(kind)))
                    prediction = model(values())
                    self.assertEqual(tuple(prediction.shape), (2, 2, 8, 10))
                    self.assertTrue(torch.isfinite(prediction).all())

    def test_enhancement_does_not_modify_the_source_model(self):
        """This test aims to verify that with_unet leaves the source model's saved state unchanged.

        Test ID: U03b
        Given: A saved state copy for each supported source model family.
        When: Create its U enhancement.
        Expect: The source still has exactly its original parameters, buffers and checkpoint settings.
        Why: A caller must be able to retain the unmodified baseline for an architecture comparison.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            with self.subTest(kind=kind):
                base = source(kind)
                saved = copy.deepcopy(base.state_dict())
                with_unet(base, unet_channels=2, unet_levels=1)
                self.assert_same_state(base.state_dict(), saved)

    def test_enhanced_parameters_do_not_alias_the_source_model(self):
        """This test aims to verify that with_unet deep-copies the source model's retained parameters.

        Test ID: U03c
        Given: One source and its enhanced copy for each supported family.
        When: Add one to a retained lifting weight in the enhanced model.
        Expect: The source lifting weight remains exactly unchanged and uses different storage.
        Why: Independent training of an enhanced model must not silently update its baseline.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            with self.subTest(kind=kind):
                base = source(kind)
                model = with_unet(base, unet_channels=2, unet_levels=1)
                original = correction(base).lifting.fcs[0].weight
                copied = correction(model).lifting.fcs[0].weight
                before = original.detach().clone()
                with torch.no_grad():
                    copied.add_(1)
                self.assertNotEqual(original.data_ptr(), copied.data_ptr())
                torch.testing.assert_close(original, before, rtol=0, atol=0)

    def test_new_local_branches_preserve_the_source_evaluation_mode(self):
        """This test aims to verify that with_unet preserves evaluation mode for newly added modules.

        Test ID: U03d
        Given: Each supported source model has been switched to eval mode.
        When: Add U branches.
        Expect: Every module in the copied model, including the new U-Nets, remains in evaluation mode.
        Why: Constructing fresh local branches must not leave part of an evaluation model unexpectedly in training mode.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            with self.subTest(kind=kind):
                model = with_unet(source(kind).eval(), unet_channels=2, unet_levels=1)
                self.assertTrue(all(not module.training for module in model.modules()))

    def test_lagrangian_enhancement_preserves_nonzero_transport_exactly(self):
        """This test aims to verify that U and IU enhance only the correction core of Lagrangian models.

        Test ID: U03e
        Given: LSNO and LFNO with activated nonzero transport predictors.
        When: Compare each source with its U or IU enhancement on the same input.
        Expect: Velocities are nonzero and velocities, displacement, grid and warped fields are exactly equal before and after enhancement.
        Why: Changing the local correction architecture must not modify learned map prediction or field transport.
        """
        for kind in ("lsno", "lfno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    base = source(kind, n_layers=1 if variant == "iu" else 2)
                    activate(base)
                    options = dict(variant=variant, unet_channels=2, unet_levels=1)
                    if variant == "iu":
                        options["iterations"] = 3
                    model = with_unet(base, **options)
                    _, expected = base(values(), return_aux=True)
                    _, actual = model(values(), return_aux=True)
                    self.assertGreater(expected["velocities"].abs().max().item(), 0)
                    for name in ("velocities", "displacement", "grid", "warped"):
                        torch.testing.assert_close(
                            actual[name], expected[name], rtol=0, atol=0
                        )

    def test_active_predictions_train_the_new_local_branch(self):
        """This test aims to verify that each enhanced model can train its U-Net branch from a prediction loss.

        Test ID: U03f
        Given: Both variants of all four model families with nonzero final projections.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The first convolution weight in the first U-Net receives a finite nonzero gradient.
        Why: A local branch that is registered but disconnected would change parameter counts without learning from data.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    model = enhanced(kind, variant)
                    activate(model)
                    probe(model(values())).backward()
                    parameter = next(correction(model).fno_blocks.unets[0].parameters())
                    self.assert_learning_gradient(parameter)

    def test_active_predictions_still_train_the_spectral_branch(self):
        """This test aims to verify that the U/IU equations preserve learning in their spectral branch.

        Test ID: U03g
        Given: FNO and SNO enhanced with each variant and nonzero final projections.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The first spectral layer's weight receives a finite nonzero gradient.
        Why: Reusing Kv inside the local residual must not accidentally detach or cancel the trainable spectral path.
        """
        for kind in ("fno", "sno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    model = enhanced(kind, variant)
                    activate(model)
                    probe(model(values())).backward()
                    self.assert_learning_gradient(
                        next(correction(model).fno_blocks.convs[0].parameters())
                    )

    def test_saved_enhanced_models_replay_nonzero_predictions(self):
        """This test aims to verify that U and IU checkpoints restore their complete learned prediction.

        Test ID: U03h
        Given: Both variants of every family with active nonzero projections and state saved to an in-memory stream.
        When: Reload into the same enhanced architecture, using weights_only=True for Lagrangian states and trusted native metadata loading for standalone states.
        Expect: Restored predictions exactly equal the originals in the same CPU environment.
        Why: New local weights and update settings must survive alongside native spectral parameters and transport state.
        """
        for kind in ("fno", "sno", "lsno", "lfno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    original = enhanced(kind, variant)
                    activate(original)
                    stream = io.BytesIO()
                    torch.save(original.state_dict(), stream)
                    stream.seek(0)
                    restored = enhanced(kind, variant)
                    state = torch.load(stream, weights_only=kind in ("lsno", "lfno"))
                    restored.load_state_dict(state.copy())
                    torch.testing.assert_close(
                        restored(values()), original(values()), rtol=0, atol=0
                    )

    def test_converter_adds_float32_branches_under_a_float64_default(self):
        """This test aims to verify that with_unet preserves a float32 source when the ambient dtype is float64.

        Test ID: U03i
        Given: A float32 source constructed before changing PyTorch's default dtype to float64.
        When: Enhance the source while that alternate default is active, then restore it.
        Expect: Every new U-Net parameter and the resulting prediction retain float32 precision.
        Why: Conversion must follow the existing model's verified precision rather than an unrelated global default.
        """
        base = source()
        original = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            model = with_unet(base, unet_channels=2, unet_levels=1)
        finally:
            torch.set_default_dtype(original)
        for network in correction(model).fno_blocks.unets:
            self.assertTrue(
                all(
                    parameter.dtype == torch.float32
                    for parameter in network.parameters()
                )
            )
        self.assertEqual(model(values()).dtype, torch.float32)

    def test_lagrangian_enhancement_preserves_the_zero_correction_initialization(self):
        """This test aims to verify that adding U or IU branches leaves an initialized Lagrangian model's residual prediction unchanged.

        Test ID: U03j
        Given: Newly initialized LSNO and LFNO sources with residual_channels=(1,0).
        When: Enhance each with U or IU and evaluate before training.
        Expect: Predictions remain the input channels in order (1,0) within 3e-6 interpolation roundoff.
        Why: New random local weights must not overwrite the zero correction projection or introduce an unintended initial correction.
        """
        field = values()
        for kind in ("lsno", "lfno"):
            for variant in ("u", "iu"):
                with self.subTest(kind=kind, variant=variant):
                    torch.testing.assert_close(
                        enhanced(kind, variant)(field),
                        field[:, (1, 0)],
                        rtol=0,
                        atol=3e-6,
                    )


class CheckpointContractTests(TorchTests):
    def test_checkpoint_rejects_a_different_update_variant(self):
        """This test aims to verify that enhanced checkpoints distinguish ordinary U from shared IU updates.

        Test ID: U04a
        Given: A one-layer source enhanced once as U and once as one-iteration IU.
        When: Load the U state into the IU model.
        Expect: ValueError identifies the enhanced configuration mismatch.
        Why: Compatible branch shapes do not make GELU(g(v)) and v+delta*GELU(g(v)) the same update.
        """
        base = source(n_layers=1)
        ordinary = with_unet(base, variant="u", unet_channels=2, unet_levels=1)
        iterative = with_unet(
            base, variant="iu", iterations=1, unet_channels=2, unet_levels=1
        )
        with self.assertRaisesRegex(ValueError, "configuration|variant"):
            iterative.load_state_dict(ordinary.state_dict().copy())

    def test_checkpoint_rejects_a_different_iteration_count(self):
        """This test aims to verify that IU checkpoints retain their iteration count.

        Test ID: U04b
        Given: Shared IU models with two and three iterations and the same explicit delta=0.2.
        When: Load the two-iteration state into the three-iteration model.
        Expect: ValueError identifies the configuration mismatch despite identical parameter shapes.
        Why: Sharing parameters does not make the number of repeated updates irrelevant to prediction.
        """
        with self.assertRaisesRegex(ValueError, "configuration|iterations"):
            enhanced(variant="iu", iterations=3, delta=0.2).load_state_dict(
                enhanced(variant="iu", iterations=2, delta=0.2).state_dict().copy()
            )

    def test_checkpoint_rejects_a_different_iu_step(self):
        """This test aims to verify that IU checkpoints retain their explicit residual step size.

        Test ID: U04c
        Given: Equivalent IU models using delta=0.2 and delta=0.4.
        When: Load the first model's state into the second.
        Expect: ValueError identifies the configuration mismatch.
        Why: Delta changes the repeated update even though it is not a learned parameter.
        """
        with self.assertRaisesRegex(ValueError, "configuration|delta"):
            enhanced(variant="iu", delta=0.4).load_state_dict(
                enhanced(variant="iu", delta=0.2).state_dict().copy()
            )

    def test_checkpoint_rejects_a_different_local_width(self):
        """This test aims to verify that enhanced checkpoints require the saved U-Net width.

        Test ID: U04d
        Given: Models using unet_channels=2 and unet_channels=3.
        When: Load the narrower model's state into the wider one.
        Expect: ValueError identifies the enhanced configuration mismatch.
        Why: Local branch capacity is part of the declared model architecture.
        """
        with self.assertRaisesRegex(ValueError, "configuration|channels"):
            enhanced(unet_channels=3).load_state_dict(
                enhanced(unet_channels=2).state_dict().copy()
            )

    def test_checkpoint_rejects_a_different_local_depth(self):
        """This test aims to verify that enhanced checkpoints require the saved number of U-Net levels.

        Test ID: U04e
        Given: Models using one and two local encoder-decoder levels.
        When: Load the shallower model's state into the deeper one.
        Expect: ValueError identifies the enhanced configuration mismatch.
        Why: Changing multiscale depth changes the local computation and its skip structure.
        """
        with self.assertRaisesRegex(ValueError, "configuration|levels"):
            enhanced(unet_levels=2).load_state_dict(
                enhanced(unet_levels=1).state_dict().copy()
            )

    def test_checkpoint_rejects_different_original_fourier_mode_counts(self):
        """This test aims to verify that enhanced checkpoints retain the original full-spectrum Fourier mode declaration.

        Test ID: U04f
        Given: U-FNO models built from n_modes=(4,4) and (4,5), which both retain three final-axis rFFT bins.
        When: Load one enhanced model's state into the other.
        Expect: ValueError identifies the configuration mismatch despite matching spectral parameter shapes.
        Why: Rounded native bin counts must not erase the declared Fourier bandwidth from model replay.
        """
        first = with_unet(source(n_modes=(4, 4)), unet_channels=2, unet_levels=1)
        second = with_unet(source(n_modes=(4, 5)), unet_channels=2, unet_levels=1)
        with self.assertRaisesRegex(ValueError, "configuration|n_modes"):
            second.load_state_dict(first.state_dict().copy())

    def test_checkpoint_rejects_a_different_fixed_sno_grid(self):
        """This test aims to verify that U-SNO checkpoints retain their fixed spectral grid.

        Test ID: U04g
        Given: Enhanced SNO models on 8 by 10 and 8 by 12 grids with the same directional schedule.
        When: Load the first model's state into the second.
        Expect: ValueError identifies incompatible grid or configuration settings.
        Why: Adding a local branch must not allow fixed shearlet bank state to be reinterpreted on another grid.
        """
        first = with_unet(source("sno", size=(8, 10)), unet_channels=2, unet_levels=1)
        second = with_unet(source("sno", size=(8, 12)), unet_channels=2, unet_levels=1)
        with self.assertRaisesRegex(ValueError, "configuration|size|grid"):
            second.load_state_dict(first.state_dict().copy())


class EnhancementContractTests(TorchTests):
    def test_enhancement_rejects_an_unknown_variant(self):
        """This test aims to verify that with_unet rejects undeclared update variants.

        Test ID: U05a
        Given: variant='unknown'.
        When: Enhance a supported Fourier model.
        Expect: ValueError identifies variant.
        Why: Misspelled architecture names must not silently select an ordinary or iterative model.
        """
        with self.assertRaisesRegex(ValueError, "variant"):
            with_unet(source(), variant="unknown")

    def test_ordinary_u_rejects_iterative_only_settings(self):
        """This test aims to verify that ordinary U rejects settings that only have meaning for IU.

        Test ID: U05b
        Given: variant='u' with iterations=2 or delta=0.2 supplied separately.
        When: Enhance the source model.
        Expect: ValueError identifies the incompatible setting or variant.
        Why: Silently ignored iterative options would misrepresent the architecture being trained.
        """
        for name, value in (("iterations", 2), ("delta", 0.2)):
            with self.subTest(setting=name):
                with self.assertRaisesRegex(ValueError, f"{name}|variant|iu"):
                    with_unet(source(), variant="u", **{name: value})

    def test_iu_requires_a_single_source_spectral_layer(self):
        """This test aims to verify that IU refuses to choose one layer implicitly from a deeper source.

        Test ID: U05c
        Given: A two-layer source and variant='iu' with three iterations.
        When: Enhance the model.
        Expect: ValueError identifies the one-layer requirement.
        Why: Selecting or merging independently initialized source layers would make shared IU weights ambiguous.
        """
        with self.assertRaisesRegex(ValueError, "layer|n_layers"):
            with_unet(source(n_layers=2), variant="iu", iterations=3)

    def test_iu_iteration_count_requires_an_explicit_integer(self):
        """This test aims to verify that IU rejects missing or noninteger iteration counts.

        Test ID: U05d
        Given: iterations equal to None, True, 3.0 or a string.
        When: Enhance a one-layer source as IU.
        Expect: TypeError identifies iterations.
        Why: Repetition count must be explicitly chosen rather than guessed or silently converted.
        """
        for count in (None, True, 3.0, "3"):
            with self.subTest(iterations=count):
                with self.assertRaisesRegex(TypeError, "iterations"):
                    with_unet(source(n_layers=1), variant="iu", iterations=count)

    def test_iu_iteration_count_must_be_positive(self):
        """This test aims to verify that IU rejects zero or negative iteration counts.

        Test ID: U05e
        Given: iterations equal to zero or minus one.
        When: Enhance a one-layer source as IU.
        Expect: ValueError identifies iterations.
        Why: A shared iterative model must apply at least one declared update.
        """
        for count in (0, -1):
            with self.subTest(iterations=count):
                with self.assertRaisesRegex(ValueError, "iterations"):
                    with_unet(source(n_layers=1), variant="iu", iterations=count)

    def test_iu_delta_must_be_positive_finite_and_representable_in_float32(self):
        """This test aims to verify that IU rejects step sizes outside its positive finite float32 contract.

        Test ID: U05f
        Given: delta equal to zero, a negative number, NaN, infinity, 1e100, the integer 10**1000 or the underflowing value 1e-50.
        When: Enhance a one-layer source as IU.
        Expect: ValueError identifies delta.
        Why: Invalid update sizes must not silently disable iteration, reverse its sign or overflow its arithmetic.
        """
        for delta in (0, -0.2, float("nan"), float("inf"), 1e100, 10**1000, 1e-50):
            with self.subTest(delta=delta):
                with self.assertRaisesRegex(ValueError, "delta"):
                    with_unet(
                        source(n_layers=1), variant="iu", iterations=3, delta=delta
                    )

    def test_iu_delta_requires_a_real_number(self):
        """This test aims to verify that IU rejects nonnumeric or boolean delta settings.

        Test ID: U05g
        Given: delta equal to True, a string or a complex number.
        When: Enhance a one-layer source as IU.
        Expect: TypeError identifies delta.
        Why: Implicit conversion would hide a malformed numerical update declaration.
        """
        for delta in (True, "0.2", 0.2j):
            with self.subTest(delta=delta):
                with self.assertRaisesRegex(TypeError, "delta"):
                    with_unet(
                        source(n_layers=1), variant="iu", iterations=3, delta=delta
                    )

    def test_enhancement_rejects_an_unsupported_module(self):
        """This test aims to verify that with_unet refuses modules outside its supported operator factories.

        Test ID: U05h
        Given: An arbitrary Conv2d instead of an FNO, SNO, LSNO or LFNO model.
        When: Request enhancement.
        Expect: TypeError identifies the model or supported factory contract.
        Why: An unrelated module has no defined spectral block interface for this transformation.
        """
        with self.assertRaisesRegex(TypeError, "model|supported|build_"):
            with_unet(nn.Conv2d(2, 2, 1))

    def test_enhancement_rejects_an_already_enhanced_model(self):
        """This test aims to verify that with_unet refuses to enhance the same architecture twice.

        Test ID: U05i
        Given: A model already enhanced with U.
        When: Pass it to with_unet again.
        Expect: ValueError identifies the existing enhancement.
        Why: Replacing an existing local branch would discard or ambiguously reuse learned architecture state.
        """
        with self.assertRaisesRegex(ValueError, "already|enhanc"):
            with_unet(enhanced())

    def test_enhancement_rejects_a_base_converted_to_float64(self):
        """This test aims to verify that with_unet requires the source model's real parameters to remain float32.

        Test ID: U05j
        Given: A supported Fourier source converted to float64.
        When: Add local branches.
        Expect: TypeError identifies the float32 requirement.
        Why: Combining a float64 source with newly initialized float32 local convolutions would violate the declared model precision.
        """
        with self.assertRaisesRegex(TypeError, "float32|dtype"):
            with_unet(source().double())

    def test_converter_rejects_fixed_grids_too_small_for_the_local_depth(self):
        """This test aims to verify that with_unet validates known fixed grids against the requested pooling depth.

        Test ID: U05k
        Given: SNO, LSNO and LFNO fixed to 8 by 10 samples and unet_levels=4, which requires at least 16 samples per axis.
        When: Request enhancement.
        Expect: ValueError identifies the model size or local level requirement during construction.
        Why: A known incompatible fixed grid should fail before training or the first forward pass.
        """
        for kind in ("sno", "lsno", "lfno"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "size|level|least"):
                    with_unet(source(kind), unet_channels=2, unet_levels=4)


if __name__ == "__main__":
    unittest.main()
