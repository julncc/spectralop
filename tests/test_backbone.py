"""Construction, native-computation and plugin tests for the shared backbone."""

import io
from functools import partial
from pathlib import Path
import sys
import unittest
import warnings

import torch
from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import FNO
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.backbone import build_operator


def build(**changes):
    """Use a small network so each independent numerical check stays cheap."""
    options = dict(
        in_channels=2,
        out_channels=3,
        hidden_channels=4,
        n_modes=(4, 4),
        n_layers=2,
    )
    options.update(changes)
    return build_operator(**options)


def native(*, conv_module=SpectralConv, positional_embedding="grid", norm=None):
    """State the documented architecture independently using neuralop's API."""
    return FNO(
        in_channels=2,
        out_channels=3,
        hidden_channels=4,
        n_modes=(4, 4),
        n_layers=2,
        conv_module=conv_module,
        lifting_channel_ratio=0,
        projection_channel_ratio=2,
        positional_embedding=positional_embedding,
        non_linearity=F.gelu,
        norm=norm,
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


def matched_models():
    """Construct both public APIs from the same explicit random state."""
    torch.manual_seed(17)
    actual = build()
    torch.manual_seed(17)
    expected = native()
    return actual, expected


class BackboneTests(unittest.TestCase):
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

    def test_channel_and_layer_counts_require_python_integers(self):
        """This test aims to verify that build_operator rejects noninteger counts.

        Test ID: B01a
        Given: Each channel or layer count supplied as True, 2.0, "2" or None.
        When: Construct an operator with that count.
        Expect: TypeError names the count instead of coercing its value.
        Why: An explicit architecture must not depend on implicit conversion.
        """
        for name in ("in_channels", "out_channels", "hidden_channels", "n_layers"):
            for value in (True, 2.0, "2", None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(TypeError, name):
                        build(**{name: value})

    def test_channel_and_layer_counts_enforce_their_lower_bounds(self):
        """This test aims to verify that build_operator rejects counts below their minimum.

        Test ID: B01b
        Given: Nonpositive channel/layer counts, or hidden_channels=1.
        When: Construct an operator with each count.
        Expect: ValueError names the count that is too small.
        Why: Empty layers and a zero-width channel MLP cannot implement the contract.
        """
        for name in ("in_channels", "out_channels", "hidden_channels", "n_layers"):
            values = (-1, 0, 1) if name == "hidden_channels" else (-1, 0)
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        build(**{name: value})

    def test_mode_declaration_requires_a_tuple_or_list(self):
        """This test aims to verify that build_operator rejects other mode containers.

        Test ID: B01c
        Given: n_modes supplied as an integer, string, set, iterator or None.
        When: Construct the operator.
        Expect: TypeError identifies n_modes.
        Why: The two spatial axes need an explicit ordered mode declaration.
        """
        for value in (4, "44", {4, 6}, iter((4, 4)), None):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(TypeError, "n_modes"):
                    build(n_modes=value)

    def test_mode_declaration_requires_exactly_two_axes(self):
        """This test aims to verify that build_operator rejects a mode count for other ranks.

        Test ID: B01d
        Given: Empty, one-item and three-item mode declarations.
        When: Construct the two-dimensional operator.
        Expect: ValueError reports that exactly two integers are required.
        Why: A 1D or 3D declaration must not silently change the model dimension.
        """
        for modes in ((), [4], (4, 4, 4)):
            with self.subTest(modes=modes):
                with self.assertRaisesRegex(ValueError, "exactly two"):
                    build(n_modes=modes)

    def test_each_mode_count_requires_a_python_integer(self):
        """This test aims to verify that build_operator rejects noninteger mode counts.

        Test ID: B01e
        Given: Either axis count supplied as True, 4.0, "4" or None.
        When: Construct the operator.
        Expect: TypeError names the offending n_modes index.
        Why: Fourier truncation must not rely on an implicit numeric conversion.
        """
        for axis in range(2):
            for value in (True, 4.0, "4", None):
                modes = [4, 4]
                modes[axis] = value
                with self.subTest(axis=axis, value=value):
                    with self.assertRaisesRegex(TypeError, rf"n_modes\[{axis}\]"):
                        build(n_modes=modes)

    def test_each_mode_count_must_be_positive(self):
        """This test aims to verify that build_operator rejects nonpositive mode counts.

        Test ID: B01f
        Given: Either axis count set to zero or minus one.
        When: Construct the operator.
        Expect: ValueError names the offending n_modes index.
        Why: Each spatial axis must retain a positive declared mode count.
        """
        for axis in range(2):
            for value in (0, -1):
                modes = [4, 4]
                modes[axis] = value
                with self.subTest(axis=axis, value=value):
                    with self.assertRaisesRegex(ValueError, rf"n_modes\[{axis}\]"):
                        build(n_modes=modes)

    def test_constructed_modules_are_not_accepted_as_layer_factories(self):
        """This test aims to verify that build_operator rejects a module instance as a factory.

        Test ID: B01g
        Given: conv_module is an already constructed nn.Identity module.
        When: Construct the operator.
        Expect: TypeError explains that a layer factory is required.
        Why: Calling a module instance would run forward instead of constructing layers.
        """
        with self.assertRaisesRegex(TypeError, "layer factory"):
            build(conv_module=nn.Identity())

    def test_layer_factory_must_be_callable(self):
        """This test aims to verify that build_operator rejects a noncallable layer factory.

        Test ID: B01h
        Given: conv_module supplied as None, an integer or a string.
        When: Construct the operator.
        Expect: TypeError identifies the required layer factory.
        Why: Invalid plugins should fail before backend layer construction.
        """
        for value in (None, 7, "SpectralConv"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "layer factory"):
                    build(conv_module=value)

    def test_unexposed_architecture_options_are_rejected(self):
        """This test aims to verify that build_operator rejects unsupported architecture options.

        Test ID: B01i
        Given: Extra keyword arguments for padding or resolution scaling.
        When: Call build_operator with each keyword.
        Expect: TypeError names the unsupported argument.
        Why: A comparison backbone must not silently ignore architectural differences.
        """
        for name in ("domain_padding", "resolution_scaling_factor"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(TypeError, name):
                    build(**{name: None})

    def test_later_edits_to_the_callers_mode_list_do_not_change_the_model(self):
        """This test aims to verify that build_operator owns its mode declaration.

        Test ID: B01j
        Given: An operator constructed from the caller's list [4, 4].
        When: Replace both list entries with 8 after construction.
        Expect: Model and convolution mode counts retain their original values.
        Why: Editing a configuration list must not silently alter a built model.
        """
        modes = [4, 4]
        model = build(n_modes=modes)
        original = tuple(model.n_modes)
        original_layers = [tuple(layer.n_modes) for layer in model.fno_blocks.convs]
        modes[:] = [8, 8]
        self.assertEqual(tuple(model.n_modes), original)
        self.assertEqual(
            [tuple(layer.n_modes) for layer in model.fno_blocks.convs], original_layers
        )

    def test_omitting_the_layer_count_builds_four_blocks(self):
        """This test aims to verify that build_operator defaults to four operator blocks.

        Test ID: B01k
        Given: Valid channel and mode counts without an n_layers argument.
        When: Construct the operator.
        Expect: Its backbone contains exactly four spectral convolution layers.
        Why: An omitted layer count must have one documented and reproducible meaning.
        """
        model = build_operator(
            in_channels=2,
            out_channels=3,
            hidden_channels=4,
            n_modes=(4, 4),
        )
        self.assertEqual(len(model.fno_blocks.convs), 4)

    def test_positional_embedding_rejects_nonstring_values_other_than_none(self):
        """This test aims to verify that build_operator rejects nonstring embedding selectors.

        Test ID: B01l
        Given: True, an integer, a list, a tensor or a module instead of an embedding selector.
        When: Construct an operator with each positional_embedding value.
        Expect: TypeError names positional_embedding and its supported choices.
        Why: An arbitrary object must not silently enable, disable or replace coordinate channels.
        """
        for value in (True, 1, ["grid"], torch.tensor(1), nn.Identity()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    TypeError, "positional_embedding.*'grid' or None"
                ):
                    build(positional_embedding=value)

    def test_positional_embedding_rejects_unknown_strings(self):
        """This test aims to verify that build_operator rejects unknown coordinate constructions.

        Test ID: B01m
        Given: Empty, differently capitalized and unsupported embedding strings.
        When: Construct an operator with each positional_embedding value.
        Expect: ValueError names positional_embedding and its supported choices.
        Why: A misspelled coordinate choice must not change the architecture through a fallback.
        """
        for value in ("", "Grid", "periodic", "none"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "positional_embedding.*'grid' or None"
                ):
                    build(positional_embedding=value)

    def test_no_embedding_lifts_only_the_supplied_channels(self):
        """This test aims to verify that build_operator with no embedding adds no input channels.

        Test ID: B01n
        Given: in_channels=6 and positional_embedding=None.
        When: Construct the operator and inspect its lifting input.
        Expect: No positional embedding and exactly six lifting input channels.
        Why: Caller-supplied periodic features must not acquire two extra raw coordinate channels.
        """
        model = build(in_channels=6, positional_embedding=None)
        self.assertIsNone(model.positional_embedding)
        self.assertEqual(model.lifting.fcs[0].in_channels, 6)

    def test_seeded_parameters_equal_the_native_fno_parameters(self):
        """This test aims to verify that build_operator initializes the native architecture unchanged.

        Test ID: B02a
        Given: The wrapper and an explicitly configured native FNO with one biased affine lifting layer, both seeded with 17.
        When: Compare their named parameters.
        Expect: Parameter names, shapes and numerical values are exactly equal.
        Why: The wrapper must preserve the backend's trainable architecture and initialization.
        """
        actual, expected = matched_models()
        actual_parameters = dict(actual.named_parameters())
        expected_parameters = dict(expected.named_parameters())
        self.assertEqual(actual_parameters.keys(), expected_parameters.keys())
        for name, parameter in actual_parameters.items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(
                    parameter, expected_parameters[name], rtol=0, atol=0
                )

    def test_forward_equals_an_explicitly_configured_native_fno(self):
        """This test aims to verify that model forward preserves native FNO computation.

        Test ID: B02b
        Given: Equally seeded wrapper/native models with one affine lift and a shared float32 input on an 8 by 6 grid.
        When: Evaluate both models.
        Expect: Their output tensors are exactly equal.
        Why: Input validation must not change the Fourier or surrounding block computation.
        """
        actual, expected = matched_models()
        values = torch.randn(2, 2, 8, 6)
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_input_gradients_equal_the_native_fno_gradients(self):
        """This test aims to verify that model forward preserves native input gradients.

        Test ID: B02c
        Given: Equally seeded wrapper/native models and independent copies of one input.
        When: Differentiate the same squared-output objective with respect to each input.
        Expect: Both input-gradient tensors are exactly equal and finite.
        Why: Reusing the layer in differentiable scientific computations requires the same derivative.
        """
        actual, expected = matched_models()
        values = torch.randn(2, 2, 8, 6, requires_grad=True)
        reference = values.detach().clone().requires_grad_()
        actual_gradient = torch.autograd.grad(actual(values).square().mean(), values)[0]
        expected_gradient = torch.autograd.grad(
            expected(reference).square().mean(), reference
        )[0]
        self.assertTrue(torch.isfinite(actual_gradient).all())
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)

    def test_parameter_gradients_equal_the_native_fno_gradients(self):
        """This test aims to verify that model forward preserves native parameter gradients.

        Test ID: B02d
        Given: Equally seeded wrapper/native models and a shared input.
        When: Backpropagate the same squared-output objective through each model.
        Expect: Every named parameter receives the same finite gradient in both models.
        Why: Training the wrapper must optimize the same network as the explicit backend model.
        """
        actual, expected = matched_models()
        values = torch.randn(2, 2, 8, 6)
        actual(values).square().mean().backward()
        expected(values).square().mean().backward()
        expected_parameters = dict(expected.named_parameters())
        for name, parameter in actual.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                torch.testing.assert_close(
                    parameter.grad, expected_parameters[name].grad, rtol=0, atol=0
                )

    def test_construction_consumes_the_same_rng_stream_as_native_fno(self):
        """This test aims to verify that build_operator preserves native RNG consumption.

        Test ID: B02e
        Given: Wrapper and native construction each begin from PyTorch seed 17.
        When: Read the RNG state immediately after each construction.
        Expect: The two RNG states are exactly equal.
        Why: The wrapper must neither reseed nor add hidden random draws to an experiment.
        """
        torch.manual_seed(17)
        build()
        actual = torch.get_rng_state()
        torch.manual_seed(17)
        native()
        self.assertTrue(torch.equal(actual, torch.get_rng_state()))

    def test_serialized_state_dict_restores_the_same_predictions(self):
        """This test aims to verify that a serialized model state restores its predictions.

        Test ID: B02f
        Given: A constructed model and its state dictionary saved to an in-memory byte stream.
        When: Deserialize that trusted stream and load a copy into a fresh model.
        Expect: Predictions exactly match the original model's predictions.
        Why: Checkpoint reuse must preserve numerical behavior, including backend metadata.
        """
        torch.manual_seed(17)
        original = build()
        values = torch.randn(2, 2, 8, 6)
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        # This stream was created immediately above; backend metadata contains callables.
        saved = torch.load(stream, weights_only=False)
        restored = build()
        restored.load_state_dict(saved.copy())
        torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_a_native_state_dict_loads_without_parameter_key_translation(self):
        """This test aims to verify that native FNO states load directly into the wrapper.

        Test ID: B02g
        Given: An explicit native FNO state and a separately initialized wrapper.
        When: Load a copy of the native state into the wrapper with strict checking.
        Expect: The wrapper produces exactly the native model's predictions.
        Why: Reuse of backend parameter layouts must not require hidden checkpoint conversion.
        """
        torch.manual_seed(17)
        expected = native()
        actual = build()
        actual.load_state_dict(expected.state_dict().copy(), strict=True)
        values = torch.randn(2, 2, 8, 6)
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_forward_does_not_mutate_the_callers_input(self):
        """This test aims to verify that model forward leaves the caller's tensor unchanged.

        Test ID: B02h
        Given: A float32 input tensor and a saved clone of its values.
        When: Run model forward on the input.
        Expect: The input remains exactly equal to its saved clone.
        Why: One scientific input may be reused by several model comparisons.
        """
        model = build()
        values = torch.randn(2, 2, 8, 6)
        before = values.clone()
        model(values)
        torch.testing.assert_close(values, before, rtol=0, atol=0)

    def test_no_embedding_forward_equals_explicit_native_fno(self):
        """This test aims to verify that build_operator without coordinates retains native FNO computation.

        Test ID: B02i
        Given: Wrapper and explicit native FNO both use positional_embedding=None and seed 17.
        When: Evaluate the same two-channel float32 input on an 8 by 6 grid.
        Expect: Exactly equal output tensors.
        Why: Disabling automatic coordinates should select the native architecture without custom computation.
        """
        torch.manual_seed(17)
        actual = build(positional_embedding=None)
        torch.manual_seed(17)
        expected = native(positional_embedding=None)
        values = torch.randn(2, 2, 8, 6)
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_no_embedding_checkpoint_restores_predictions(self):
        """This test aims to verify that an operator without coordinates preserves predictions through serialization.

        Test ID: B02j
        Given: An operator with positional_embedding=None and its state saved to an in-memory stream.
        When: Deserialize that trusted stream and strictly load a copy into another no-embedding operator.
        Expect: Exactly equal predictions on the same 8 by 6 input.
        Why: Checkpoint replay must preserve the different lifting shape used by caller-supplied coordinate features.
        """
        torch.manual_seed(17)
        original = build(positional_embedding=None)
        values = torch.randn(2, 2, 8, 6)
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        # This stream was created immediately above; backend metadata contains callables.
        saved = torch.load(stream, weights_only=False)
        restored = build(positional_embedding=None)
        restored.load_state_dict(saved.copy(), strict=True)
        torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_nested_operator_state_restores_through_a_plain_module(self):
        """This test aims to verify that a parent PyTorch module can strictly restore an operator child.

        Test ID: B02k
        Given: A plain nn.Sequential containing an operator with no automatic coordinates.
        When: Save its state and strictly load that state into a separately initialized parent.
        Expect: The restored parent's predictions exactly equal the original predictions.
        Why: Recursive PyTorch loading must not encounter an unexpected unprefixed backend metadata key.
        """
        original = nn.Sequential(build(positional_embedding=None))
        saved = original.state_dict()
        restored = nn.Sequential(build(positional_embedding=None))
        restored.load_state_dict(saved, strict=True)
        values = torch.randn(2, 2, 8, 6)
        torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_two_operator_children_save_without_metadata_collisions(self):
        """This test aims to verify that two operator children keep their checkpoint keys separate.

        Test ID: B02l
        Given: A ModuleDict with a grid-coordinate operator and a no-coordinate operator.
        When: Save both children through their parent while recording warnings.
        Expect: No warnings and every dictionary key starts with its child's name.
        Why: Multiple operator children must not overwrite one shared construction-metadata entry.
        """
        parent = nn.ModuleDict(
            {
                "grid": build(),
                "supplied": build(positional_embedding=None),
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            saved = parent.state_dict()
        self.assertEqual(caught, [])
        self.assertTrue(any(name.startswith("grid.") for name in saved))
        self.assertTrue(any(name.startswith("supplied.") for name in saved))
        self.assertTrue(all(name.startswith(("grid.", "supplied.")) for name in saved))

    def test_nested_operator_preserves_pytorch_version_metadata(self):
        """This test aims to verify that a nested operator retains PyTorch's module-version metadata.

        Test ID: B02m
        Given: A plain Sequential containing an operator.
        When: Save the parent state dictionary.
        Expect: Its separate metadata attribute contains version entries for the child and its lifting module.
        Why: Removing incompatible backend construction metadata must not remove PyTorch's recursive version tracking.
        """
        parent = nn.Sequential(build())
        saved = parent.state_dict()
        self.assertEqual(saved._metadata["0"]["version"], parent[0]._version)
        self.assertEqual(
            saved._metadata["0.lifting"]["version"], parent[0].lifting._version
        )

    def test_standalone_operator_retains_native_construction_metadata(self):
        """This test aims to verify that a standalone operator still saves native construction metadata.

        Test ID: B02n
        Given: An operator with two input channels and positional_embedding=None.
        When: Save its state directly rather than through a parent module.
        Expect: The backend metadata dictionary records those constructor arguments.
        Why: Supporting nested checkpoints must preserve the standalone native checkpoint convention.
        """
        saved = build(positional_embedding=None).state_dict()
        self.assertEqual(saved["_metadata"]["in_channels"], 2)
        self.assertIsNone(saved["_metadata"]["positional_embedding"])

    def test_forward_requires_a_pytorch_tensor(self):
        """This test aims to verify that model forward rejects non-tensor input.

        Test ID: B03a
        Given: Input supplied as a nested list or None.
        When: Call the model.
        Expect: TypeError states that a PyTorch tensor is required.
        Why: Array conversion and data adaptation belong outside the model boundary.
        """
        model = build()
        for value in ([[1.0]], None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "PyTorch tensor"):
                    model(value)

    def test_forward_requires_batch_channel_height_width_rank(self):
        """This test aims to verify that model forward rejects tensors without four axes.

        Test ID: B03b
        Given: Tensors with zero, three or five dimensions.
        When: Call the model.
        Expect: ValueError states the required batch/channel/height/width shape.
        Why: Unmarked axes must not be interpreted as scientific channels or spatial dimensions.
        """
        model = build()
        for shape in ((), (2, 8, 6), (1, 2, 3, 8, 6)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(
                    ValueError, "batch, channels, height, width"
                ):
                    model(torch.zeros(shape))

    def test_forward_requires_float32_values(self):
        """This test aims to verify that model forward rejects unverified input dtypes.

        Test ID: B03c
        Given: BCHW inputs with float64, float16, bfloat16, integer, boolean or complex values.
        When: Call the model.
        Expect: TypeError requires float32 instead of silently changing precision.
        Why: The native full-precision FFT path currently computes with complex64.
        """
        model = build()
        for dtype in (
            torch.float64,
            torch.float16,
            torch.bfloat16,
            torch.int64,
            torch.bool,
            torch.complex64,
        ):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(TypeError, "float32"):
                    model(torch.zeros(1, 2, 8, 6, dtype=dtype))

    def test_forward_rejects_each_empty_dimension(self):
        """This test aims to verify that model forward rejects empty tensor dimensions.

        Test ID: B03d
        Given: A BCHW tensor with one axis set to length zero.
        When: Call the model for each axis.
        Expect: ValueError reports that dimensions must be nonempty.
        Why: Empty batches, fields and spatial grids have no defined result in this contract.
        """
        model = build()
        for axis in range(4):
            shape = [1, 2, 8, 6]
            shape[axis] = 0
            with self.subTest(axis=axis):
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    model(torch.zeros(shape))

    def test_forward_requires_the_declared_input_channel_count(self):
        """This test aims to verify that model forward rejects a different input channel count.

        Test ID: B03e
        Given: A model with in_channels=2 and a tensor containing three channels.
        When: Call the model.
        Expect: ValueError reports that two channels are required.
        Why: Channel packing must be explicit rather than guessed inside a spectral layer.
        """
        with self.assertRaisesRegex(ValueError, "2 channels"):
            build()(torch.zeros(1, 3, 8, 6))

    def test_forward_rejects_odd_heights(self):
        """This test aims to verify that model forward rejects odd grid heights.

        Test ID: B03f
        Given: Float32 BCHW inputs with heights one, five and seven.
        When: Call the model.
        Expect: ValueError explains that height must be even.
        Why: The pinned backend's inverse Fourier shift is incorrect for odd heights.
        """
        model = build()
        for height in (1, 5, 7):
            with self.subTest(height=height):
                with self.assertRaisesRegex(ValueError, "height must be even"):
                    model(torch.zeros(1, 2, height, 6))

    def test_forward_preserves_spatial_shape_when_width_is_odd(self):
        """This test aims to verify that model forward accepts odd widths without resizing.

        Test ID: B03g
        Given: A two-channel input with shape (2, 2, 8, 7) and out_channels=3.
        When: Call the model.
        Expect: A finite float32 output with shape (2, 3, 8, 7).
        Why: The odd-height restriction must not unnecessarily exclude odd real-FFT widths.
        """
        result = build()(torch.randn(2, 2, 8, 7))
        self.assertEqual(result.shape, (2, 3, 8, 7))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())

    def test_forward_rejects_extra_keywords_including_resizing(self):
        """This test aims to verify that model forward rejects unsupported keyword arguments.

        Test ID: B03h
        Given: An extra output_shape or output_features keyword.
        When: Call the model with that keyword.
        Expect: TypeError names the unsupported argument.
        Why: The verified public operation returns one tensor on the original spatial grid.
        """
        model = build()
        values = torch.zeros(1, 2, 8, 6)
        for name in ("output_shape", "output_features"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(TypeError, name):
                    model(values, **{name: None})

    def test_partial_layer_configuration_reaches_the_native_backbone(self):
        """This test aims to verify that a partial convolution factory retains its configuration.

        Test ID: B03i
        Given: A functools.partial factory constructing native SpectralConv layers without bias.
        When: Build wrapper/native models with that factory from the same seed and evaluate them.
        Expect: All wrapper spectral biases are absent and predictions equal the native oracle.
        Why: Future reusable spectral layers need a configuration seam that does not reset options.
        """
        factory = partial(SpectralConv, bias=False)
        torch.manual_seed(17)
        actual = build(conv_module=factory)
        torch.manual_seed(17)
        expected = native(conv_module=factory)
        self.assertTrue(all(layer.bias is None for layer in actual.fno_blocks.convs))
        values = torch.randn(2, 2, 8, 6)
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_each_block_constructs_an_independent_plugin_instance(self):
        """This test aims to verify that the layer factory constructs a separate module per block.

        Test ID: B03j
        Given: A convolution factory that records each native SpectralConv it constructs.
        When: Build a three-block operator.
        Expect: Its three convolution objects are the three distinct recorded instances.
        Why: Reusing one module would unintentionally tie parameters between operator blocks.
        """
        constructed = []

        def factory(*args, **kwargs):
            layer = SpectralConv(*args, **kwargs)
            constructed.append(layer)
            return layer

        model = build(n_layers=3, conv_module=factory)
        self.assertEqual(len(constructed), 3)
        self.assertEqual(len({id(layer) for layer in constructed}), 3)
        for actual, expected in zip(model.fno_blocks.convs, constructed):
            self.assertIs(actual, expected)

    def test_plugin_construction_errors_propagate_unchanged(self):
        """This test aims to verify that build_operator propagates a layer factory's exception.

        Test ID: B03k
        Given: A deliberately failing convolution factory with a specific RuntimeError object.
        When: Build the operator.
        Expect: That same exception reaches the caller.
        Why: Plugin programming failures must not be hidden by a fallback Fourier implementation.
        """
        failure = RuntimeError("deliberate plugin construction failure")

        def factory(*args, **kwargs):
            raise failure

        with self.assertRaises(RuntimeError) as caught:
            build(conv_module=factory)
        self.assertIs(caught.exception, failure)

    def test_plugin_forward_and_transform_are_used_by_the_backbone(self):
        """This test aims to verify that the backbone calls the convolution plugin's two operations.

        Test ID: B03l
        Given: A native SpectralConv subclass recording forward and transform calls.
        When: Evaluate a two-block operator using that subclass.
        Expect: Each plugin receives a forward call and at least one transform call.
        Why: Replacement layers must participate in both spectral computation and skip alignment.
        """

        class ObservedConv(SpectralConv):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.forward_calls = 0
                self.transform_calls = 0

            def forward(self, x, output_shape=None):
                self.forward_calls += 1
                return super().forward(x, output_shape=output_shape)

            def transform(self, x, output_shape=None):
                self.transform_calls += 1
                return super().transform(x, output_shape=output_shape)

        model = build(conv_module=ObservedConv)
        model(torch.randn(2, 2, 8, 6))
        for layer in model.fno_blocks.convs:
            self.assertEqual(layer.forward_calls, 1)
            self.assertGreaterEqual(layer.transform_calls, 1)

    def test_smallest_accepted_configuration_produces_a_finite_field(self):
        """This test aims to verify that the smallest accepted operator and grid can run.

        Test ID: B03m
        Given: One input/output channel, two hidden channels, one layer, modes (1, 1),
            and a float32 input with shape (1, 1, 2, 1).
        When: Construct and evaluate the operator.
        Expect: A finite float32 tensor with the same shape as the input.
        Why: Accepted lower bounds must avoid an empty channel MLP or an unusable spatial grid.
        """
        model = build(
            in_channels=1,
            out_channels=1,
            hidden_channels=2,
            n_layers=1,
            n_modes=(1, 1),
        )
        result = model(torch.tensor([[[[0.25], [0.75]]]], dtype=torch.float32))
        self.assertEqual(result.shape, (1, 1, 2, 1))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
