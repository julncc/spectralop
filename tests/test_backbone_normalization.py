"""Hidden normalization choices and their checkpoint meaning."""

import io
import unittest
from unittest.mock import Mock

import torch
from torch import nn

from test_backbone import build, native
from spectralop.models import build_fno, build_lfno, build_lsno, build_sno
from spectralop.models.transport_predictor import StreamFunctionPredictor


def matched_models(norm):
    """Construct the wrapper and explicit native model from the same RNG state."""
    torch.manual_seed(17)
    actual = build(norm=norm)
    torch.manual_seed(17)
    expected = native(norm=norm)
    return actual, expected


class BackboneNormalizationTests(unittest.TestCase):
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

    def test_default_has_no_hidden_normalization(self):
        """This test aims to verify that build_operator omits hidden normalization by default.

        Test ID: BN01a
        Given: A two-block operator constructed without a norm argument.
        When: Inspect its hidden block normalization.
        Expect: The normalization collection is None.
        Why: The default architecture must preserve hidden amplitudes without normalizing them.
        """
        self.assertIsNone(build().fno_blocks.norm)

    def test_instance_norm_supplies_two_normalizations_per_block(self):
        """This test aims to verify that build_operator enables both native normalization locations.

        Test ID: BN01b
        Given: A two-block operator with norm="instance_norm".
        When: Count its hidden normalization modules.
        Expect: Four modules, corresponding to the spectral and channel-MLP paths in each block.
        Why: Enabling only one location would implement a different architecture.
        """
        self.assertEqual(len(build(norm="instance_norm").fno_blocks.norm), 4)

    def test_norm_rejects_nonstring_selectors_before_constructing_layers(self):
        """This test aims to verify that build_operator rejects nonstring normalization selectors before allocating layers.

        Test ID: BN01c
        Given: Numeric, boolean, list and dictionary selectors plus a factory that fails if called.
        When: Build an operator with each selector.
        Expect: TypeError naming norm, and the factory is never called.
        Why: Invalid configuration must fail at the public boundary without side effects.
        """
        for norm in (0, False, 1.0, [], {}):
            with self.subTest(norm=norm):
                factory = Mock(side_effect=AssertionError("factory must not run"))
                with self.assertRaisesRegex(TypeError, "norm"):
                    build(norm=norm, conv_module=factory)
                factory.assert_not_called()

    def test_norm_rejects_unsupported_names_before_constructing_layers(self):
        """This test aims to verify that build_operator rejects normalization names outside its supported pair.

        Test ID: BN01d
        Given: Empty, none, batch_norm and group_norm strings plus a factory that fails if called.
        When: Build an operator with each selector.
        Expect: ValueError naming norm, and the factory is never called.
        Why: Backend options must not become untested public behavior through unchecked forwarding.
        """
        for norm in ("", "none", "batch_norm", "group_norm"):
            with self.subTest(norm=norm):
                factory = Mock(side_effect=AssertionError("factory must not run"))
                with self.assertRaisesRegex(ValueError, "norm"):
                    build(norm=norm, conv_module=factory)
                factory.assert_not_called()

    def test_each_norm_initializes_the_native_parameters_exactly(self):
        """This test aims to verify that build_operator preserves native parameter initialization for either normalization choice.

        Test ID: BN01e
        Given: Wrapper and explicit native models initialized from seed 17 for each supported norm.
        When: Compare named parameters.
        Expect: Identical parameter names and exactly equal values.
        Why: Selecting normalization must not introduce new learned affine terms or alter initialization.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                actual, expected = matched_models(norm)
                actual_parameters = dict(actual.named_parameters())
                expected_parameters = dict(expected.named_parameters())
                self.assertEqual(actual_parameters.keys(), expected_parameters.keys())
                for name, value in actual_parameters.items():
                    torch.testing.assert_close(value, expected_parameters[name], rtol=0, atol=0)

    def test_each_norm_matches_native_forward(self):
        """This test aims to verify that build_operator computes the native forward result for either normalization choice.

        Test ID: BN01f
        Given: Equally initialized wrapper and native models and the same two-channel 8 by 6 input.
        When: Evaluate each supported norm.
        Expect: Exactly equal output fields.
        Why: The option must select native block computation without adding input or output normalization.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                actual, expected = matched_models(norm)
                values = torch.randn(2, 2, 8, 6)
                torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)

    def test_each_norm_matches_native_input_gradients(self):
        """This test aims to verify that build_operator preserves native input gradients for either normalization choice.

        Test ID: BN01g
        Given: Equally initialized models and independent differentiable copies of one input.
        When: Differentiate the mean squared output for each supported norm.
        Expect: Exactly equal finite input gradients.
        Why: Hidden normalization must remain connected to differentiable rollout feedback.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                actual, expected = matched_models(norm)
                values = torch.randn(2, 2, 8, 6, requires_grad=True)
                reference = values.detach().clone().requires_grad_()
                actual_gradient = torch.autograd.grad(actual(values).square().mean(), values)[0]
                expected_gradient = torch.autograd.grad(expected(reference).square().mean(), reference)[0]
                self.assertTrue(torch.isfinite(actual_gradient).all())
                torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)

    def test_each_norm_matches_native_parameter_gradients(self):
        """This test aims to verify that build_operator preserves native parameter gradients for either normalization choice.

        Test ID: BN01h
        Given: Equally initialized models and the same input for each supported norm.
        When: Backpropagate the mean squared output.
        Expect: Every named parameter receives the same finite gradient as the native model.
        Why: Forward agreement alone does not prove that training optimizes the same architecture.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                actual, expected = matched_models(norm)
                values = torch.randn(2, 2, 8, 6)
                actual(values).square().mean().backward()
                expected(values).square().mean().backward()
                expected_parameters = dict(expected.named_parameters())
                for name, value in actual.named_parameters():
                    self.assertIsNotNone(value.grad)
                    self.assertTrue(torch.isfinite(value.grad).all())
                    torch.testing.assert_close(value.grad, expected_parameters[name].grad, rtol=0, atol=0)

    def test_instance_norm_uses_each_sample_channel_spatial_statistics(self):
        """This test aims to verify that the selected instance normalization uses separate spatial statistics for each sample and channel.

        Test ID: BN01i
        Given: Eight spatial fields with distinct offsets and scales in a two-sample, four-channel tensor.
        When: Apply a hidden normalization module.
        Expect: (x-spatial_mean)/sqrt(spatial_population_variance+1e-5) for each field.
        Why: Mixing samples or channels would change the scientific meaning; float32 reduction order allows rtol=1e-5 and atol=1e-6.
        """
        norm = build(norm="instance_norm").fno_blocks.norm[0]
        spatial = torch.arange(48, dtype=torch.float32).reshape(1, 1, 8, 6)
        scales = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4, 1, 1)
        values = spatial * scales + 11 * scales.square()
        mean = values.mean(dim=(-2, -1), keepdim=True)
        variance = (values - mean).square().mean(dim=(-2, -1), keepdim=True)
        expected = (values - mean) / torch.sqrt(variance + 1e-5)
        torch.testing.assert_close(norm(values), expected, rtol=1e-5, atol=1e-6)

    def test_instance_norm_has_no_affine_or_running_state(self):
        """This test aims to verify that the selected instance normalization owns no learned affine or running-statistic state.

        Test ID: BN01j
        Given: An instance-normalized operator.
        When: Inspect all normalization parameters and buffers.
        Expect: Both collections are empty.
        Why: A state-free normalization choice cannot be identified reliably from tensor checkpoint keys alone.
        """
        norms = build(norm="instance_norm").fno_blocks.norm
        self.assertEqual(list(norms.parameters()), [])
        self.assertEqual(list(norms.buffers()), [])

    def test_model_builders_inherit_the_unnormalized_default(self):
        """This test aims to verify that the existing model builders and transport predictor inherit no hidden normalization.

        Test ID: BN01k
        Given: Small FNO, SNO, LSNO, LFNO and standalone transport-predictor models constructed through their existing APIs.
        When: Inspect every standard correction and transport operator's hidden normalization.
        Expect: Every normalization collection is None.
        Why: The shared default must reach each model family and both Lagrangian branches consistently.
        """
        options = dict(in_channels=2, out_channels=1, hidden_channels=2, n_layers=1)
        lagrangian = dict(
            **options,
            size=(8, 6),
            residual_channels=(1,),
            predictor_hidden_channels=2,
            predictor_n_modes=(4, 4),
            predictor_n_layers=1,
        )
        lsno = build_lsno(**lagrangian, shears=())
        lfno = build_lfno(**lagrangian, n_modes=(4, 4))
        predictor = StreamFunctionPredictor(
            in_channels=2, hidden_channels=2, n_modes=(4, 4), n_layers=1,
        )
        operators = {
            "fno": build_fno(**options, n_modes=(4, 4)),
            "sno": build_sno(**options, size=(8, 6), shears=()),
            "lsno correction": lsno.core,
            "lsno predictor": lsno.predictor.operator,
            "lfno correction": lfno.core,
            "lfno predictor": lfno.predictor.operator,
            "standalone predictor": predictor.operator,
        }
        for name, operator in operators.items():
            with self.subTest(operator=name):
                self.assertIsNone(operator.fno_blocks.norm)

    def test_standalone_checkpoint_restores_both_norm_choices(self):
        """This test aims to verify that serialized standalone operators restore predictions for either normalization choice.

        Test ID: BN02a
        Given: An operator state serialized to an in-memory stream for each supported norm.
        When: Load that trusted state into a fresh operator with the same norm.
        Expect: Exactly equal predictions on the same input.
        Why: Saved experiments must reproduce the normalization used during training.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                original = build(norm=norm)
                stream = io.BytesIO()
                torch.save(original.state_dict(), stream)
                stream.seek(0)
                restored = build(norm=norm)
                restored.load_state_dict(torch.load(stream, weights_only=False))
                values = torch.randn(2, 2, 8, 6)
                torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_nested_checkpoint_restores_both_norm_choices(self):
        """This test aims to verify that serialized parent modules restore each operator child's normalization.

        Test ID: BN02b
        Given: A Sequential parent containing one operator for each supported norm.
        When: Serialize its ordinary state and strictly restore a matching parent with weights_only=True.
        Expect: Exactly equal parent predictions.
        Why: Recursive loading bypasses the child's public load_state_dict method.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                original = nn.Sequential(build(norm=norm))
                stream = io.BytesIO()
                torch.save(original.state_dict(), stream)
                stream.seek(0)
                restored = nn.Sequential(build(norm=norm))
                restored.load_state_dict(torch.load(stream, weights_only=True))
                values = torch.randn(2, 2, 8, 6)
                torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_standalone_checkpoint_rejects_a_changed_norm(self):
        """This test aims to verify that operator loading rejects a different normalization even with nonstrict tensor loading.

        Test ID: BN02c
        Given: A saved operator and a destination using the other supported norm.
        When: Load with strict=True or strict=False in both directions.
        Expect: ValueError naming norm or normalization.
        Why: Identical tensor keys must not hide a changed forward computation.
        """
        for source_norm, target_norm in ((None, "instance_norm"), ("instance_norm", None)):
            for strict in (True, False):
                with self.subTest(source=source_norm, strict=strict):
                    saved = build(norm=source_norm).state_dict()
                    with self.assertRaisesRegex(ValueError, "norm"):
                        build(norm=target_norm).load_state_dict(saved, strict=strict)

    def test_nested_checkpoint_rejects_a_changed_norm(self):
        """This test aims to verify that parent loading rejects a child's changed normalization.

        Test ID: BN02d
        Given: Sequential parents whose operator children use different norms.
        When: Load one parent's state into the other in both directions and strict modes.
        Expect: ValueError naming norm or normalization.
        Why: Nested models need the same architecture protection as standalone models.
        """
        for source_norm, target_norm in ((None, "instance_norm"), ("instance_norm", None)):
            for strict in (True, False):
                with self.subTest(source=source_norm, strict=strict):
                    saved = nn.Sequential(build(norm=source_norm)).state_dict()
                    restored = nn.Sequential(build(norm=target_norm))
                    with self.assertRaisesRegex(ValueError, "norm"):
                        restored.load_state_dict(saved, strict=strict)

    def test_own_checkpoint_requires_its_normalization_extra_state(self):
        """This test aims to verify that strict operator loading rejects a missing normalization declaration.

        Test ID: BN02e
        Given: A Spectralop state with its _extra_state removed but native construction metadata retained.
        When: Strictly load it into the same architecture for either norm.
        Expect: RuntimeError identifying the missing _extra_state key.
        Why: Old or incomplete own states must not receive an inferred normalization policy.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                saved = build(norm=norm).state_dict()
                del saved["_extra_state"]
                with self.assertRaisesRegex(RuntimeError, "_extra_state"):
                    build(norm=norm).load_state_dict(saved, strict=True)

    def test_native_checkpoint_imports_both_explicit_norm_choices(self):
        """This test aims to verify that operator loading accepts native FNO states with a matching explicit normalization.

        Test ID: BN02f
        Given: Native FNO states whose construction metadata identifies FNO and declares either supported norm.
        When: Strictly load each state into an independently initialized matching operator.
        Expect: Exactly equal predictions to the native source.
        Why: Reusing native tensor layouts must retain checked backend checkpoint interoperability.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                original = native(norm=norm)
                restored = build(norm=norm)
                restored.load_state_dict(original.state_dict(), strict=True)
                values = torch.randn(2, 2, 8, 6)
                torch.testing.assert_close(restored(values), original(values), rtol=0, atol=0)

    def test_native_checkpoint_rejects_a_different_norm(self):
        """This test aims to verify that native FNO import rejects a normalization mismatch.

        Test ID: BN02g
        Given: A native FNO state and a destination using the other supported norm.
        When: Import the native state in both directions.
        Expect: ValueError naming norm or normalization.
        Why: Native provenance must be checked before assigning meaning to otherwise identical tensor keys.
        """
        for source_norm, target_norm in ((None, "instance_norm"), ("instance_norm", None)):
            with self.subTest(source=source_norm):
                with self.assertRaisesRegex(ValueError, "norm"):
                    build(norm=target_norm).load_state_dict(native(norm=source_norm).state_dict())

    def test_native_checkpoint_requires_an_explicit_norm(self):
        """This test aims to verify that native FNO import refuses an unknown normalization choice.

        Test ID: BN02h
        Given: A native state whose construction metadata has no norm key.
        When: Import it into an unnormalized operator.
        Expect: ValueError naming norm or normalization.
        Why: Missing provenance does not establish that the source used the current default.
        """
        saved = native(norm=None).state_dict()
        del saved["_metadata"]["norm"]
        with self.assertRaisesRegex(ValueError, "norm"):
            build(norm=None).load_state_dict(saved)

    def test_checkpoint_metadata_records_the_selected_norm(self):
        """This test aims to verify that operator checkpoints explicitly record their normalization choice.

        Test ID: BN02i
        Given: An operator for each supported norm.
        When: Save standalone state.
        Expect: Version-one extra state and native construction metadata both contain the selected norm.
        Why: Both Spectralop replay and native reconstruction need an explicit architecture declaration.
        """
        for norm in (None, "instance_norm"):
            with self.subTest(norm=norm):
                saved = build(norm=norm).state_dict()
                self.assertEqual(saved["_extra_state"], {"version": 1, "norm": norm})
                self.assertIn("norm", saved["_metadata"])
                self.assertEqual(saved["_metadata"]["norm"], norm)

    def test_extra_state_is_an_owned_snapshot(self):
        """This test aims to verify that changing returned normalization metadata does not change an operator's configuration.

        Test ID: BN02j
        Given: An instance-normalized operator and its returned extra-state dictionary.
        When: Replace norm in that dictionary with None.
        Expect: A fresh extra-state dictionary still declares instance_norm.
        Why: Callers inspecting or editing saved metadata must not mutate the live model.
        """
        model = build(norm="instance_norm")
        saved = model.get_extra_state()
        saved["norm"] = None
        self.assertEqual(model.get_extra_state(), {"version": 1, "norm": "instance_norm"})

    def test_checkpoint_rejects_an_unknown_normalization_state_version(self):
        """This test aims to verify that operator loading rejects an unknown normalization-state schema.

        Test ID: BN02k
        Given: An operator state with extra-state version changed from one to two.
        When: Load it into an otherwise matching model.
        Expect: ValueError naming the configuration or version.
        Why: Future schema meanings must not be interpreted silently as the current declaration.
        """
        saved = build().state_dict()
        saved["_extra_state"]["version"] = 2
        with self.assertRaisesRegex(ValueError, "configuration|version"):
            build().load_state_dict(saved)

    def test_native_checkpoint_import_preserves_the_callers_mapping(self):
        """This test aims to verify that importing a native state does not insert Spectralop metadata into the caller's mapping.

        Test ID: BN02l
        Given: A native FNO state with saved keys and a copy of its construction metadata.
        When: Import that state directly into a matching operator.
        Expect: The caller retains exactly its original keys and metadata.
        Why: The same native state may be reused for independent model comparisons.
        """
        saved = native(norm=None).state_dict()
        original_keys = tuple(saved)
        metadata = dict(saved["_metadata"])
        build(norm=None).load_state_dict(saved)
        self.assertEqual(tuple(saved), original_keys)
        self.assertEqual(saved["_metadata"], metadata)

    def test_nested_checkpoint_requires_the_child_normalization_declaration(self):
        """This test aims to verify that strict parent loading requires its operator child's normalization declaration.

        Test ID: BN02m
        Given: A parent state with the operator child's 0._extra_state entry removed.
        When: Strictly load it into a matching parent.
        Expect: RuntimeError identifying the missing 0._extra_state key.
        Why: Recursive restoration must not infer a child's unknown normalization from tensor shapes.
        """
        saved = nn.Sequential(build()).state_dict()
        del saved["0._extra_state"]
        with self.assertRaisesRegex(RuntimeError, "0._extra_state"):
            nn.Sequential(build()).load_state_dict(saved, strict=True)


if __name__ == "__main__":
    unittest.main()
