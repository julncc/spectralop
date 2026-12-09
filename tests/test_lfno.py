"""Check the Fourier correction ablation of learned periodic transport."""

import io
import math
from pathlib import Path
import sys
import unittest

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models.lagrangian import build_lfno, build_lsno
from spectralop.layers.sno_convolution import SNOConv2d


def settings():
    """Declare the shared scientific and transport profile for small models."""
    return dict(
        in_channels=3,
        out_channels=2,
        hidden_channels=4,
        size=(8, 10),
        residual_channels=(2, 0),
        n_layers=2,
        predictor_hidden_channels=4,
        predictor_n_modes=(4, 4),
        predictor_n_layers=2,
        n_streams=2,
        sigma=0.5,
        scale=0.2,
        steps=3,
    )


def build(**changes):
    """Give the correction more modes than the transport predictor."""
    options = dict(settings(), n_modes=(6, 7))
    options.update(changes)
    return build_lfno(**options)


def values():
    """Create deterministic fields without consuming model initialization RNG."""
    return torch.sin(torch.arange(2 * 3 * 8 * 10, dtype=torch.float32) / 11).reshape(
        2, 3, 8, 10
    )


def coordinates():
    """Independently construct the four declared periodic coordinate channels."""
    x = 2 * math.pi * torch.arange(10) / 10
    y = 2 * math.pi * torch.arange(8) / 8
    return torch.stack(
        (
            x.sin().expand(8, 10),
            x.cos().expand(8, 10),
            y.sin()[:, None].expand(8, 10),
            y.cos()[:, None].expand(8, 10),
        )
    )[None].repeat(2, 1, 1, 1)


def activate_projection(operator, amplitude):
    """Make the final projection nonzero without altering the rest of a network."""
    weight = operator.projection.fcs[-1].weight
    with torch.no_grad():
        weight.copy_(
            torch.linspace(-amplitude, amplitude * 1.3, weight.numel()).reshape_as(
                weight
            )
        )


def activate(model):
    """Exercise learned transport and correction beyond their zero initialization."""
    activate_projection(model.predictor.operator, 0.03)
    activate_projection(model.core, 0.2)


def probe(output):
    """Choose nonconstant loss derivatives so periodic curls do not cancel."""
    weights = torch.cos(
        torch.arange(output.numel(), dtype=output.dtype) / 7
    ).reshape_as(output)
    return (output * weights).mean()


def native_correction():
    """Declare the expected Fourier core independently of package builders."""
    return FNO(
        in_channels=7,
        out_channels=2,
        hidden_channels=4,
        n_modes=(6, 7),
        n_layers=2,
        conv_module=SpectralConv,
        lifting_channel_ratio=0,
        projection_channel_ratio=2,
        positional_embedding=None,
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


class LFNOTests(unittest.TestCase):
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
        """Require a connected, finite and nonzero derivative for one parameter."""
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(parameter.grad.abs().max().item(), 0)


class FourierAblationTests(LFNOTests):
    def test_both_networks_use_native_fourier_layers_without_sno_layers(self):
        """This test aims to verify that build_lfno replaces every correction spectral layer with native Fourier convolution.

        Test ID: A01a
        Given: Two predictor blocks and two correction blocks.
        When: Inspect the constructed model's spectral layers.
        Expect: All four convolutions have exactly the native SpectralConv type and no SNOConv2d exists anywhere in the model.
        Why: The LFNO ablation must remove the shearlet correction while preserving the Fourier transport predictor.
        """
        model = build()
        for operator in (model.predictor.operator, model.core):
            self.assertEqual(len(operator.fno_blocks.convs), 2)
            for layer in operator.fno_blocks.convs:
                self.assertIs(type(layer), SpectralConv)
        self.assertFalse(
            any(isinstance(module, SNOConv2d) for module in model.modules())
        )

    def test_predictor_and_correction_use_independent_native_mode_counts(self):
        """This test aims to verify that build_lfno keeps its correction modes separate from predictor_n_modes.

        Test ID: A01b
        Given: Correction full-spectrum counts (6,7) and predictor full-spectrum counts (4,4).
        When: Inspect the native convolutions' retained frequency counts.
        Expect: Correction layers retain (6,4) bins and predictor layers retain (4,3) bins.
        Why: Neuralop converts the final axis to m//2+1 rFFT bins; swapping these two declarations changes the intended ablation.
        """
        model = build()
        for layer in model.core.fno_blocks.convs:
            self.assertEqual(tuple(layer.n_modes), (6, 4))
        for layer in model.predictor.operator.fno_blocks.convs:
            self.assertEqual(tuple(layer.n_modes), (4, 3))

    def test_fourier_correction_receives_only_warped_fields_and_periodic_coordinates(
        self,
    ):
        """This test aims to verify that LFNO supplies the same explicit periodic features to its Fourier correction.

        Test ID: A01c
        Given: Three scientific channels and an activated nonzero transport predictor.
        When: Capture the correction input during a complete forward pass.
        Expect: It contains exactly the three warped channels followed by four fixed output-grid sine/cosine channels, with native automatic embedding disabled.
        Why: Changing the correction basis must not introduce raw coordinates, duplicate coordinates or warp the output location features.
        """
        model = build()
        activate(model)
        captured = []
        handle = model.core.register_forward_pre_hook(
            lambda module, args: captured.append(args[0])
        )
        try:
            _, auxiliary = model(values(), return_aux=True)
        finally:
            handle.remove()
        self.assertIsNone(model.core.positional_embedding)
        expected = torch.cat((auxiliary["warped"], coordinates()), dim=1)
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)

    def test_nonzero_correction_matches_an_independently_declared_native_fno(self):
        """This test aims to verify that LFNO computes the declared native Fourier correction beyond zero initialization.

        Test ID: A01d
        Given: Nonzero transport and correction projections and an independently constructed native FNO with one biased affine lift and the declared blocks, skips and projection.
        When: Copy the correction parameters into that native model and evaluate both on the warped fields plus explicit periodic coordinates.
        Expect: The correction tensors are nonzero and exactly equal.
        Why: Zero outputs cannot expose missing architecture options; this comparison verifies the complete active correction computation.
        """
        model = build()
        activate(model)
        expected = native_correction()
        state = {
            name: value
            for name, value in model.core.state_dict().items()
            if isinstance(value, torch.Tensor)
        }
        nn.Module.load_state_dict(expected, state)
        _, auxiliary = model(values(), return_aux=True)
        reference = expected(torch.cat((auxiliary["warped"], coordinates()), dim=1))
        self.assertGreater(reference.abs().max().item(), 0)
        torch.testing.assert_close(auxiliary["correction"], reference, rtol=0, atol=0)

    def test_nonzero_transport_matches_lsno_when_predictor_state_matches(self):
        """This test aims to verify that replacing the SNO correction with Fourier layers leaves learned transport unchanged.

        Test ID: A01e
        Given: LSNO and LFNO with identical transport settings and explicitly copied nonzero predictor state.
        When: Evaluate both models with diagnostics on the same fields.
        Expect: Velocities are nonzero, and velocities, displacement, grid and warped fields are exactly equal between models.
        Why: A controlled spectral correction ablation must not alter map prediction, map integration, composition or final field resampling.
        """
        fourier = build()
        shearlet = build_lsno(**settings(), shears=(1,))
        activate_projection(fourier.predictor.operator, 0.03)
        shearlet.predictor.load_state_dict(fourier.predictor.state_dict())
        _, actual = fourier(values(), return_aux=True)
        _, expected = shearlet(values(), return_aux=True)
        self.assertGreater(actual["velocities"].abs().max().item(), 0)
        for name in ("velocities", "displacement", "grid", "warped"):
            with self.subTest(stage=name):
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)

    def test_initial_prediction_respects_explicit_residual_channel_order(self):
        """This test aims to verify that initialized LFNO predictions use the requested input channels.

        Test ID: A01f
        Given: Distinct input channels and residual_channels=(2,0) or (1,1).
        When: Evaluate the model before changing its zero final projections.
        Expect: Predictions equal the selected input channels in the requested order within 3e-6 interpolation roundoff.
        Why: The Fourier ablation must preserve explicit residual selection, including intentional repeated indices.
        """
        field = values()
        for residual in ((2, 0), (1, 1)):
            with self.subTest(residual=residual):
                torch.testing.assert_close(
                    build(residual_channels=residual)(field),
                    field[:, residual],
                    rtol=0,
                    atol=3e-6,
                )

    def test_disabling_the_residual_gives_a_zero_initial_prediction(self):
        """This test aims to verify that residual_channels=None disables LFNO's direct transported-input contribution.

        Test ID: A01g
        Given: Nonzero scientific input and an LFNO constructed with no residual.
        When: Evaluate the initialized model.
        Expect: The two-channel prediction is exactly zero.
        Why: A correction-only ablation must not silently select a default input channel for its output.
        """
        prediction = build(residual_channels=None)(values())
        self.assertEqual(tuple(prediction.shape), (2, 2, 8, 10))
        torch.testing.assert_close(
            prediction, torch.zeros_like(prediction), rtol=0, atol=0
        )

    def test_fourier_correction_final_projection_starts_at_zero(self):
        """This test aims to verify that build_lfno initializes its final correction projection weight and bias to zero.

        Test ID: A01h
        Given: A newly constructed LFNO.
        When: Inspect the final Fourier correction projection.
        Expect: Every weight and bias value is exactly zero.
        Why: Initial predictions must begin as the selected transported residual rather than an arbitrary randomly initialized correction.
        """
        projection = build().core.projection.fcs[-1]
        torch.testing.assert_close(
            projection.weight, torch.zeros_like(projection.weight), rtol=0, atol=0
        )
        torch.testing.assert_close(
            projection.bias, torch.zeros_like(projection.bias), rtol=0, atol=0
        )

    def test_equal_construction_seeds_initialize_equal_transport_predictors(self):
        """This test aims to verify that LSNO and LFNO consume initialization randomness identically for their shared predictor.

        Test ID: A01i
        Given: Both model constructions start from PyTorch seed 17 and use identical predictor settings.
        When: Compare their predictor state dictionaries without copying weights between models.
        Expect: Every predictor parameter and fixed setting is exactly equal.
        Why: Constructing the predictor before the differing correction cores permits controlled ablations to start from the same transport state.
        """
        torch.manual_seed(17)
        fourier = build()
        torch.manual_seed(17)
        shearlet = build_lsno(**settings(), shears=(1,))
        actual = fourier.predictor.state_dict()
        expected = shearlet.predictor.state_dict()
        self.assertEqual(actual.keys(), expected.keys())
        for name, value in actual.items():
            with self.subTest(state=name):
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
                else:
                    self.assertEqual(value, expected[name])


class LearningAndCheckpointTests(LFNOTests):
    def test_nonzero_model_survives_an_ordinary_weights_only_checkpoint_round_trip(
        self,
    ):
        """This test aims to verify that LFNO restores nonzero predictions through an ordinary parent state dictionary.

        Test ID: A02a
        Given: Nonzero predictor and correction projections and a fixed scientific input.
        When: Save the model state, load with weights_only=True into a fresh equivalent model and evaluate both.
        Expect: Predictions and transport displacements are exactly equal in the same CPU environment.
        Why: Both nested neuralop networks and the fixed transport configuration must survive serialization together.
        """
        original = build()
        activate(original)
        stream = io.BytesIO()
        torch.save(original.state_dict(), stream)
        stream.seek(0)
        restored = build()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        expected, expected_aux = original(values(), return_aux=True)
        actual, actual_aux = restored(values(), return_aux=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            actual_aux["displacement"], expected_aux["displacement"], rtol=0, atol=0
        )

    def test_checkpoint_rejects_different_full_counts_with_the_same_rfft_shape(self):
        """This test aims to verify that LFNO checkpoints retain the original full-spectrum mode declaration.

        Test ID: A02b
        Given: State saved with correction n_modes=(6,7) and a target constructed with (6,6); both retain four final-axis rFFT bins.
        When: Load the saved state into the target.
        Expect: ValueError identifies a configuration mismatch despite identical parameter shapes.
        Why: Rounded retained-bin counts must not erase the declared experiment settings from checkpoint validation.
        """
        with self.assertRaisesRegex(ValueError, "configuration|n_modes"):
            build(n_modes=(6, 6)).load_state_dict(build().state_dict())

    def test_checkpoint_rejects_interchanging_fourier_and_shearlet_model_kinds(self):
        """This test aims to verify that LFNO and LSNO checkpoints cannot be silently exchanged.

        Test ID: A02c
        Given: One Fourier-correction model and one shearlet-correction model with equal external channels and transport settings.
        When: Attempt to load either model's state into the other.
        Expect: ValueError identifies the fixed model configuration mismatch in both directions.
        Why: Shared transport and module names do not give different spectral correction weights the same mathematical meaning.
        """
        fourier = build()
        shearlet = build_lsno(**settings(), shears=(1,))
        for target, state in (
            (fourier, shearlet.state_dict()),
            (shearlet, fourier.state_dict()),
        ):
            with self.subTest(target=target.get_extra_state()["core"]):
                with self.assertRaisesRegex(ValueError, "configuration|core"):
                    target.load_state_dict(state)

    def test_checkpoint_rejects_a_changed_fixed_grid(self):
        """This test aims to verify that LFNO checkpoints require their original fixed spatial grid.

        Test ID: A02d
        Given: State saved for size=(8,10) and a target with size=(8,12) but the same Fourier mode counts.
        When: Load the saved state.
        Expect: ValueError identifies the configuration mismatch.
        Why: Native Fourier parameter shapes can fit both grids, but the fixed-grid transport ablation declares one spatial contract.
        """
        with self.assertRaisesRegex(ValueError, "configuration|size"):
            build(size=(8, 12)).load_state_dict(build().state_dict())

    def test_checkpoint_rejects_a_changed_correction_depth(self):
        """This test aims to verify that LFNO checkpoints require the declared number of correction blocks.

        Test ID: A02e
        Given: State saved with two Fourier correction blocks and a target with one block.
        When: Load the saved state.
        Expect: ValueError identifies the fixed configuration mismatch.
        Why: Checkpoint loading must reject a changed correction architecture explicitly.
        """
        with self.assertRaisesRegex(ValueError, "configuration|layers"):
            build(n_layers=1).load_state_dict(build().state_dict())

    def test_checkpoint_rejects_a_changed_residual_selection(self):
        """This test aims to verify that LFNO records the residual channel selection in checkpoint configuration.

        Test ID: A02f
        Given: State saved with residual_channels=(2,0) and a target with (0,2).
        When: Load the saved state.
        Expect: ValueError identifies the configuration mismatch despite compatible learned tensor shapes.
        Why: Swapping the directly added input fields changes the prediction even if every learned weight can be loaded.
        """
        with self.assertRaisesRegex(ValueError, "configuration|residual"):
            build(residual_channels=(0, 2)).load_state_dict(build().state_dict())

    def test_zero_correction_projection_can_start_learning(self):
        """This test aims to verify that LFNO's zero-initialized correction projection can receive a learning signal.

        Test ID: A02g
        Given: A freshly initialized LFNO and a spatially varying linear prediction loss.
        When: Backpropagate once.
        Expect: The final correction projection weight has a finite nonzero gradient.
        Why: Zero correction initialization must preserve the first optimization step's ability to change the prediction.
        """
        model = build()
        probe(model(values())).backward()
        self.assert_learning_gradient(model.core.projection.fcs[-1].weight)

    def test_activated_correction_backpropagates_into_fourier_spectral_weights(self):
        """This test aims to verify that LFNO trains the native Fourier correction layers through its complete forward path.

        Test ID: A02h
        Given: Nonzero predictor and correction output projections.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The first correction SpectralConv weight receives a finite nonzero gradient.
        Why: The active correction must be a differentiable Fourier operator rather than a detached diagnostic or bypassed branch.
        """
        model = build()
        activate(model)
        probe(model(values())).backward()
        self.assert_learning_gradient(model.core.fno_blocks.convs[0].weight.tensor)

    def test_activated_model_backpropagates_into_the_transport_predictor(self):
        """This test aims to verify that LFNO preserves the transport predictor's end-to-end learning path.

        Test ID: A02i
        Given: Nonzero predictor and correction output projections.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The predictor's first Fourier spectral weight receives a finite nonzero gradient.
        Why: Replacing the correction basis must leave learned map prediction connected to the final task objective.
        """
        model = build()
        activate(model)
        probe(model(values())).backward()
        self.assert_learning_gradient(
            model.predictor.operator.fno_blocks.convs[0].weight.tensor
        )

    def test_activated_model_preserves_input_gradients(self):
        """This test aims to verify that LFNO preserves differentiation with respect to the scientific input.

        Test ID: A02j
        Given: A requires_grad input and nonzero predictor and correction projections.
        When: Backpropagate a spatially varying prediction loss.
        Expect: The input receives a finite nonzero gradient.
        Why: The full Fourier transport model must remain usable inside larger differentiable computations.
        """
        model = build()
        activate(model)
        field = values().requires_grad_()
        probe(model(field)).backward()
        self.assert_learning_gradient(field)


class FourierFactoryContractTests(LFNOTests):
    def test_correction_mode_declaration_requires_a_tuple_or_list(self):
        """This test aims to verify that build_lfno rejects unordered or scalar correction mode declarations.

        Test ID: A03a
        Given: n_modes supplied as 6, a string, a set, an iterator or None.
        When: Build the model.
        Expect: TypeError identifies n_modes.
        Why: Fourier axis bandwidths require the explicit ordered declaration accepted by the shared native backbone.
        """
        for modes in (6, "6,7", {6, 7}, iter((6, 7)), None):
            with self.subTest(n_modes=repr(modes)):
                with self.assertRaisesRegex(TypeError, "n_modes"):
                    build(n_modes=modes)

    def test_correction_modes_require_exactly_two_axes(self):
        """This test aims to verify that build_lfno rejects correction mode declarations with the wrong spatial rank.

        Test ID: A03b
        Given: n_modes equal to (), (6,) or (6,7,8).
        When: Build the two-dimensional model.
        Expect: ValueError identifies n_modes.
        Why: A one-axis or three-axis bandwidth must not be reinterpreted as a valid two-dimensional correction.
        """
        for modes in ((), (6,), (6, 7, 8)):
            with self.subTest(n_modes=modes):
                with self.assertRaisesRegex(ValueError, "n_modes"):
                    build(n_modes=modes)

    def test_correction_mode_counts_require_python_integers(self):
        """This test aims to verify that build_lfno rejects noninteger correction frequency counts.

        Test ID: A03c
        Given: One n_modes entry replaced by True, 6.0, a string or None.
        When: Build the model.
        Expect: TypeError identifies n_modes.
        Why: Silent numeric conversion would hide an ambiguous bandwidth specification.
        """
        for count in (True, 6.0, "6", None):
            with self.subTest(count=count):
                with self.assertRaisesRegex(TypeError, "n_modes"):
                    build(n_modes=(count, 7))

    def test_correction_mode_counts_must_be_positive(self):
        """This test aims to verify that build_lfno rejects nonpositive correction bandwidths.

        Test ID: A03d
        Given: Either correction mode count replaced by zero or minus one.
        When: Build the model.
        Expect: ValueError identifies n_modes.
        Why: An empty or negative frequency axis is not a meaningful native Fourier correction.
        """
        for axis in (0, 1):
            for count in (0, -1):
                modes = [6, 7]
                modes[axis] = count
                with self.subTest(axis=axis, count=count):
                    with self.assertRaisesRegex(ValueError, "n_modes"):
                        build(n_modes=modes)

    def test_builder_copies_the_original_full_spectrum_mode_list(self):
        """This test aims to verify that build_lfno owns its correction mode declaration independently of the caller's list.

        Test ID: A03e
        Given: n_modes=[6,7] passed to construction.
        When: Change that caller list to [2,2].
        Expect: Saved model configuration still records (6,7) and every correction convolution still retains (6,4) rFFT bins.
        Why: Later configuration edits must not mutate either the experiment metadata or the already constructed Fourier bandwidth.
        """
        modes = [6, 7]
        model = build(n_modes=modes)
        modes[:] = [2, 2]
        self.assertEqual(model.get_extra_state()["n_modes"], (6, 7))
        for layer in model.core.fno_blocks.convs:
            self.assertEqual(tuple(layer.n_modes), (6, 4))

    def test_fourier_transport_model_retains_the_declared_fixed_grid(self):
        """This test aims to verify that LFNO rejects a changed input resolution despite using native Fourier layers.

        Test ID: A03f
        Given: A model built for 8 by 10 and inputs with shape (2,3,8,12).
        When: Evaluate the complete model.
        Expect: ValueError identifies the spatial shape or size mismatch.
        Why: Native FNO resolution flexibility must not silently change the fixed-grid LSNO/LFNO comparison contract.
        """
        with self.assertRaisesRegex(ValueError, "spatial|shape|size"):
            build()(torch.zeros(2, 3, 8, 12))

    def test_fourier_builder_rejects_a_shearlet_schedule(self):
        """This test aims to verify that build_lfno rejects a shearlet-specific configuration argument.

        Test ID: A03g
        Given: shears=(1,) supplied with otherwise valid LFNO arguments.
        When: Build the model.
        Expect: TypeError identifies the unsupported shears keyword.
        Why: The Fourier ablation has no directional bank and must not silently ignore a setting that implies one.
        """
        with self.assertRaisesRegex(TypeError, "shears"):
            build(shears=(1,))

    def test_fourier_correction_requires_an_explicit_mode_declaration(self):
        """This test aims to verify that build_lfno requires the caller to choose correction Fourier modes.

        Test ID: A03h
        Given: All required scientific and residual settings but no n_modes argument.
        When: Build the model.
        Expect: TypeError identifies the missing n_modes argument.
        Why: A Fourier bandwidth must be explicit rather than inferred from the grid or copied from the transport predictor.
        """
        with self.assertRaisesRegex(TypeError, "n_modes"):
            build_lfno(**settings())


if __name__ == "__main__":
    unittest.main()
