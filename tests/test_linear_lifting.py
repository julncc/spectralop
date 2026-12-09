"""Check the single affine channel lift independently of spectral computation."""

from pathlib import Path
import sys
import unittest

from neuralop.layers.fno_block import FNOBlocks
from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models import build_fno, build_lfno, build_lsno, build_sno, with_unet
from spectralop.models.backbone import build_operator
from spectralop.models.transport_predictor import StreamFunctionPredictor


def family_model(family, *, n_layers=1):
    """Construct small operators with three physical inputs and width four."""
    options = dict(in_channels=3, out_channels=1, hidden_channels=4, n_layers=n_layers)
    if family in ("fno", "lfno"):
        options["n_modes"] = (4, 4)
    if family != "fno":
        options["size"] = (8, 8)
    if family in ("sno", "lsno"):
        options["shears"] = (1,)
    if family in ("lfno", "lsno"):
        options.update(
            residual_channels=(2,), predictor_hidden_channels=2,
            predictor_n_layers=1, predictor_n_modes=(4, 4), sigma=0.0,
        )
    return {"fno": build_fno, "sno": build_sno,
            "lfno": build_lfno, "lsno": build_lsno}[family](**options)


def affine_lift():
    """Set the two-output map to (2a-b+1/2, -a+3b-1/4)."""
    model = build_operator(
        in_channels=2, out_channels=1, hidden_channels=2,
        n_modes=(4, 4), n_layers=1, positional_embedding=None,
    )
    with torch.no_grad():
        model.lifting.fcs[0].weight.copy_(torch.tensor([[2.0, -1.0], [-1.0, 3.0]])[..., None])
        model.lifting.fcs[0].bias.copy_(torch.tensor([0.5, -0.25]))
    return model.lifting


class LinearLiftingTests(unittest.TestCase):
    def test_lift_matches_hand_computed_affine_values_including_negative_outputs(self):
        """This test aims to verify that the shared lifting layer applies one affine map without a following activation.

        Test ID: BL01a
        Given: Two input channels a=(-2,-1,0,1), b=(1,0,-1,-2), and a lift set to (2a-b+1/2, -a+3b-1/4).
        When: Apply the lift to the 2x2 field.
        Expect: Output channels are (-4.5,-1.5,1.5,4.5) and (4.75,0.75,-3.25,-7.25), exactly.
        Why: Negative values expose an unintended GELU or other hidden nonlinearity after the affine transformation.
        """
        inputs = torch.tensor([[[[-2.0, -1.0], [0.0, 1.0]],
                                [[1.0, 0.0], [-1.0, -2.0]]]])
        expected = torch.tensor([[[[-4.5, -1.5], [1.5, 4.5]],
                                  [[4.75, 0.75], [-3.25, -7.25]]]])
        torch.testing.assert_close(affine_lift()(inputs), expected, rtol=0, atol=0)

    def test_flattened_native_lift_equals_a_biased_one_by_one_conv2d(self):
        """This test aims to verify that the native affine lift is equivalent to a pointwise Conv2d on a spatial field.

        Test ID: BL01b
        Given: A two-channel affine lift and an independent Conv2d with the same 2x2 weights and biases.
        When: Apply both to a rectangular two-sample field.
        Expect: Outputs agree within float32 convolution roundoff, with rtol and atol 1e-6.
        Why: Flattening the spatial axes for the native Conv1d must preserve the intended per-pixel channel transformation.
        """
        lift = affine_lift()
        convolution = nn.Conv2d(2, 2, kernel_size=1, bias=True)
        with torch.no_grad():
            convolution.weight.copy_(torch.tensor([[2.0, -1.0], [-1.0, 3.0]])[..., None, None])
            convolution.bias.copy_(torch.tensor([0.5, -0.25]))
        inputs = torch.linspace(-2, 3, 60).reshape(2, 2, 3, 5)
        torch.testing.assert_close(lift(inputs), convolution(inputs), rtol=1e-6, atol=1e-6)

    def test_affine_lift_input_gradient_equals_the_sum_of_matrix_rows(self):
        """This test aims to verify that the affine lifting derivative is the declared channel matrix without an activation factor.

        Test ID: BL01c
        Given: A lift with matrix rows (2,-1) and (-1,3), evaluated on inputs containing negative and positive values.
        When: Differentiate the sum of all lifted outputs with respect to the input.
        Expect: Every channel-zero gradient is one and every channel-one gradient is two, exactly.
        Why: A hidden activation or detached input would change this analytical derivative.
        """
        inputs = torch.linspace(-3, 4, 16).reshape(2, 2, 2, 2).requires_grad_()
        gradient, = torch.autograd.grad(affine_lift()(inputs).sum(), inputs)
        expected = torch.tensor([1.0, 2.0])[None, :, None, None].expand_as(inputs)
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)

    def test_every_model_family_uses_one_biased_core_lift(self):
        """This test aims to verify that all four public model families use one biased affine correction or operator lift.

        Test ID: BL01d
        Given: FNO, SNO, LFNO and LSNO models with three physical input channels and hidden width four.
        When: Inspect each operator core's lifting layer.
        Expect: One biased channel convolution maps five inputs to four for FNO/SNO, or seven inputs to four for LFNO/LSNO.
        Why: The shared lifting choice must apply consistently while retaining each family's coordinate features.
        """
        for family in ("fno", "sno", "lfno", "lsno"):
            with self.subTest(family=family):
                model = family_model(family)
                core = model.core if family.startswith("l") else model
                self.assertEqual(len(core.lifting.fcs), 1)
                layer = core.lifting.fcs[0]
                self.assertEqual(layer.in_channels, 7 if family.startswith("l") else 5)
                self.assertEqual(layer.out_channels, 4)
                self.assertIsNotNone(layer.bias)

    def test_transport_predictor_uses_one_biased_lift_with_periodic_coordinates(self):
        """This test aims to verify that StreamFunctionPredictor uses the same affine lifting architecture.

        Test ID: BL01e
        Given: A standalone predictor with three physical inputs and hidden width two.
        When: Inspect the predictor operator's lifting layer.
        Expect: One biased convolution maps seven channels, including four periodic coordinates, directly to width two.
        Why: Changing only the correction core would leave the transport network on a different lifting architecture.
        """
        predictor = StreamFunctionPredictor(in_channels=3, hidden_channels=2,
                                            n_modes=(4, 4), n_layers=1)
        self.assertEqual(len(predictor.operator.lifting.fcs), 1)
        layer = predictor.operator.lifting.fcs[0]
        self.assertEqual((layer.in_channels, layer.out_channels), (7, 2))
        self.assertIsNotNone(layer.bias)

    def test_unet_and_iterative_unet_preserve_the_single_lift_and_its_weights(self):
        """This test aims to verify that U and IU enhancement preserve the source model's affine lift.

        Test ID: BL01f
        Given: Each of the four model families with one affine lift, using two core blocks for U or one for a three-step IU.
        When: Apply the requested enhancement and compare its lift with the source.
        Expect: The enhanced core still has one lifting convolution with exactly the same weights and bias.
        Why: Replacing operator blocks must not silently reintroduce a nonlinear lift or reset its learned parameters.
        """
        for family in ("fno", "sno", "lfno", "lsno"):
            for variant in ("u", "iu"):
                with self.subTest(family=family, variant=variant):
                    base = family_model(family, n_layers=2 if variant == "u" else 1)
                    options = {"iterations": 3} if variant == "iu" else {}
                    enhanced = with_unet(base, variant=variant, unet_levels=1, **options)
                    before = base.core if family.startswith("l") else base
                    after = enhanced.core if family.startswith("l") else enhanced
                    self.assertEqual(len(after.lifting.fcs), 1)
                    for name, value in before.lifting.named_parameters():
                        torch.testing.assert_close(
                            dict(after.lifting.named_parameters())[name], value, rtol=0, atol=0,
                        )

    def test_projection_retains_two_layers_and_gelu(self):
        """This test aims to verify that simplifying lifting leaves the output projection architecture unchanged.

        Test ID: BL01g
        Given: A shared operator with hidden width four and one output channel.
        When: Inspect its projection rather than its lifting layer.
        Expect: Two biased layers map 4 to 8 to 1 with GELU between them and no dropout.
        Why: The requested affine input lift must not accidentally remove the output projection's hidden nonlinear layer.
        """
        projection = family_model("fno").projection
        self.assertEqual(len(projection.fcs), 2)
        self.assertEqual([(layer.in_channels, layer.out_channels) for layer in projection.fcs],
                         [(4, 8), (8, 1)])
        self.assertTrue(all(layer.bias is not None for layer in projection.fcs))
        self.assertIs(projection.non_linearity, F.gelu)
        self.assertIsNone(projection.dropout)

    def test_hidden_blocks_retain_the_native_spectral_skip_and_channel_mlp_structure(self):
        """This test aims to verify that simplifying lifting leaves the native hidden block structure unchanged.

        Test ID: BL01h
        Given: A width-four shared operator with two Fourier blocks.
        When: Inspect its spectral paths, skip paths and channel MLPs.
        Expect: Two native FNO blocks each retain a linear spectral skip, a 4-to-2-to-4 channel MLP and a soft-gated MLP skip, without normalization.
        Why: A focused lifting change must not also change the hidden update equation or model depth.
        """
        blocks = family_model("fno", n_layers=2).fno_blocks
        self.assertIsInstance(blocks, FNOBlocks)
        self.assertEqual(len(blocks.convs), 2)
        self.assertEqual(len(blocks.fno_skips), 2)
        self.assertEqual(len(blocks.channel_mlp), 2)
        self.assertEqual(len(blocks.channel_mlp_skips), 2)
        for index in range(2):
            self.assertEqual(type(blocks.fno_skips[index]).__name__, "Flattened1dConv")
            self.assertEqual(type(blocks.channel_mlp_skips[index]).__name__, "SoftGating")
            self.assertEqual([(layer.in_channels, layer.out_channels)
                              for layer in blocks.channel_mlp[index].fcs], [(4, 2), (2, 4)])
        self.assertIsNone(blocks.norm)

    def test_two_layer_native_lifting_checkpoint_is_rejected(self):
        """This test aims to verify that a checkpoint containing a two-layer lift cannot load into the new affine lift.

        Test ID: BL01i
        Given: A native FNO state with lifting ratio two and a matching Spectralop operator whose lift has one layer.
        When: Strictly load the native state into the Spectralop operator.
        Expect: RuntimeError identifies incompatible lifting tensors.
        Why: Earlier nonlinear lifting weights must not be silently reinterpreted as the new affine architecture.
        """
        options = dict(in_channels=2, out_channels=1, hidden_channels=2,
                       n_modes=(4, 4), n_layers=1, norm=None)
        original = FNO(**options, lifting_channel_ratio=2)
        target = build_operator(**options)
        with self.assertRaisesRegex(RuntimeError, "lifting"):
            target.load_state_dict(original.state_dict())


if __name__ == "__main__":
    unittest.main()
