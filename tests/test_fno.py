"""Check the Fourier-specific builder against an independent native FNO."""

import io
from pathlib import Path
import sys
import unittest

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import FNO
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.fno import build_fno


def build(**changes):
    """Use unequal channel and mode counts to expose omitted arguments."""
    options = dict(
        in_channels=3,
        out_channels=2,
        hidden_channels=6,
        n_modes=(5, 7),
        n_layers=3,
    )
    options.update(changes)
    return build_fno(**options)


def native():
    """Declare the expected architecture without calling a package builder."""
    return FNO(
        in_channels=3,
        out_channels=2,
        hidden_channels=6,
        n_modes=(5, 7),
        n_layers=3,
        conv_module=SpectralConv,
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


def matched_models():
    """Initialize the public builder and native model from the same seed."""
    torch.manual_seed(17)
    actual = build()
    torch.manual_seed(17)
    expected = native()
    return actual, expected


def input_values():
    """Give each batch, channel and grid location deterministic field values."""
    indices = torch.arange(2 * 3 * 8 * 9, dtype=torch.float32)
    return torch.sin(indices / 11).reshape(2, 3, 8, 9)


class FNOTests(unittest.TestCase):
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

    def test_every_block_uses_the_native_fourier_layer(self):
        """This test aims to verify that build_fno selects native SpectralConv layers.

        Test ID: N01a
        Given: Three requested blocks, six hidden channels and modes (5, 7).
        When: Construct the model and inspect each spectral layer.
        Expect: Every layer has exactly the native SpectralConv type.
        Why: The Fourier-specific builder must not select a replacement spectral method.
        """
        model = build()
        self.assertTrue(model.fno_blocks.convs)
        for layer in model.fno_blocks.convs:
            self.assertIs(type(layer), SpectralConv)

    def test_omitting_the_layer_count_builds_four_blocks(self):
        """This test aims to verify that build_fno uses four blocks when n_layers is omitted.

        Test ID: N01b
        Given: Three input channels, two output channels, width six and modes (5, 7).
        When: Construct the model without passing n_layers.
        Expect: The model contains exactly four spectral layers.
        Why: The convenience API must give its default depth the documented meaning.
        """
        model = build_fno(
            in_channels=3,
            out_channels=2,
            hidden_channels=6,
            n_modes=(5, 7),
        )
        self.assertEqual(len(model.fno_blocks.convs), 4)

    def test_predictions_equal_the_explicit_native_architecture(self):
        """This test aims to verify that build_fno preserves the requested native prediction.

        Test ID: N01c
        Given: Public and native models seeded with 17, three input channels, two output
            channels, width six, modes (5, 7), one biased affine lift, three blocks
            and a shared 8 by 9 input.
        When: Evaluate both models on the deterministic sine-valued input.
        Expect: Their output tensors are exactly equal without a numerical tolerance.
        Why: Missing constructor arguments or changed surrounding blocks would alter the result.
        """
        actual, expected = matched_models()
        values = input_values()
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_input_gradients_equal_the_native_gradients(self):
        """This test aims to verify that build_fno preserves the native derivative with respect to its input.

        Test ID: N01d
        Given: Equally seeded public and native models and independent copies of one 8 by 9 input.
        When: Differentiate each model's mean squared output with respect to its input.
        Expect: Both input-gradient arrays are finite and exactly equal.
        Why: A reusable model must remain differentiable with the same numerical derivative.
        """
        actual, expected = matched_models()
        values = input_values().requires_grad_()
        reference = values.detach().clone().requires_grad_()
        actual_gradient = torch.autograd.grad(actual(values).square().mean(), values)[0]
        expected_gradient = torch.autograd.grad(
            expected(reference).square().mean(), reference
        )[0]
        self.assertTrue(torch.isfinite(actual_gradient).all())
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)

    def test_parameter_gradients_equal_the_native_gradients(self):
        """This test aims to verify that build_fno preserves each native parameter's gradient.

        Test ID: N01e
        Given: Equally seeded public and native models and the same sine-valued input.
        When: Backpropagate the mean squared output through each model.
        Expect: Corresponding named parameters receive finite, exactly equal gradients.
        Why: Matching forward values alone does not verify that training updates the same parameters.
        """
        actual, expected = matched_models()
        values = input_values()
        actual(values).square().mean().backward()
        expected(values).square().mean().backward()
        actual_parameters = dict(actual.named_parameters())
        expected_parameters = dict(expected.named_parameters())
        self.assertEqual(actual_parameters.keys(), expected_parameters.keys())
        for name, parameter in actual_parameters.items():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                torch.testing.assert_close(
                    parameter.grad,
                    expected_parameters[name].grad,
                    rtol=0,
                    atol=0,
                )

    def test_construction_advances_the_rng_like_native_construction(self):
        """This test aims to verify that build_fno consumes the same RNG stream as native FNO.

        Test ID: N01f
        Given: Public and native construction each start from PyTorch seed 17.
        When: Read the CPU RNG state immediately after each construction.
        Expect: Both resulting RNG states are exactly equal.
        Why: The wrapper must not reseed the experiment or add hidden random draws.
        """
        torch.manual_seed(17)
        build()
        actual = torch.get_rng_state()
        torch.manual_seed(17)
        native()
        self.assertTrue(torch.equal(actual, torch.get_rng_state()))

    def test_serialized_state_restores_the_same_prediction(self):
        """This test aims to verify that build_fno predictions survive a serialized state round trip.

        Test ID: N01g
        Given: A model initialized with seed 17 and its state saved in an in-memory byte stream.
        When: Deserialize the trusted stream and load a copy into a freshly initialized model.
        Expect: Predictions on the fixed input exactly match the original model's predictions.
        Why: The reusable entry point must preserve the backend's checkpoint behavior.
        """
        torch.manual_seed(17)
        original = build()
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        # This stream was created above; native metadata contains Python callables.
        saved = torch.load(stream, weights_only=False)
        restored = build()
        restored.load_state_dict(saved.copy(), strict=True)
        values = input_values()
        torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_native_state_loads_without_translating_parameter_names(self):
        """This test aims to verify that build_fno directly accepts an equivalent native FNO state.

        Test ID: N01h
        Given: A native model initialized with seed 17 and a separately initialized public model.
        When: Load a copy of the native state into the public model with strict checking.
        Expect: No keys are missing or unexpected, and both models make exactly the same prediction.
        Why: Adding a container or renaming parameters would obstruct native checkpoint reuse.
        """
        torch.manual_seed(17)
        expected = native()
        actual = build()
        result = actual.load_state_dict(expected.state_dict().copy(), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        values = input_values()
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_unexposed_architecture_options_are_rejected(self):
        """This test aims to verify that build_fno rejects keywords outside its declared architecture API.

        Test ID: N01i
        Given: An extra conv_module, norm or domain_padding keyword.
        When: Construct the model with each extra keyword separately.
        Expect: TypeError names the unsupported keyword.
        Why: A Fourier baseline must not silently become another model or accept ignored settings.
        """
        for name, value in (
            ("conv_module", SpectralConv),
            ("norm", None),
            ("domain_padding", 0.2),
        ):
            with self.subTest(option=name):
                with self.assertRaisesRegex(TypeError, name):
                    build(**{name: value})

    def test_width_one_is_rejected_by_the_shared_constructor_contract(self):
        """This test aims to verify that build_fno preserves the minimum hidden width requirement.

        Test ID: N01j
        Given: hidden_channels=1 with otherwise valid channel, mode and layer counts.
        When: Construct the model.
        Expect: ValueError states that hidden_channels must be at least two.
        Why: Bypassing shared validation would permit an empty channel-MLP hidden layer.
        """
        with self.assertRaisesRegex(ValueError, "hidden_channels must be at least 2"):
            build(hidden_channels=1)

    def test_odd_height_is_rejected_by_the_guarded_forward_contract(self):
        """This test aims to verify that build_fno preserves the forward guard for odd heights.

        Test ID: N01k
        Given: A float32 tensor with shape (2, 3, 7, 9) and the matching input channel count.
        When: Evaluate the public model on that tensor.
        Expect: ValueError explains that height must be even.
        Why: Returning an unguarded native model would allow the pinned backend's odd-height shift error.
        """
        with self.assertRaisesRegex(ValueError, "height must be even"):
            build()(torch.zeros(2, 3, 7, 9))


if __name__ == "__main__":
    unittest.main()
