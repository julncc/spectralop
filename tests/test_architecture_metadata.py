"""Resolved architecture reports describe live modules without running the model."""

from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models import build_fno, build_lfno, build_lsno, build_sno, with_unet
from spectralop.models.backbone import build_operator
from spectralop.training.callbacks import (
    ArchitectureMetadata, _parameter_counts, _resolved_architecture,
)


def small_model(family="fno", *, n_layers=1):
    """Build a small three-input, one-output operator through its public API."""
    settings = dict(in_channels=3, out_channels=1, hidden_channels=4, n_layers=n_layers)
    if family in ("fno", "lfno"):
        settings["n_modes"] = (4, 4)
    if family != "fno":
        settings["size"] = (8, 8)
    if family in ("sno", "lsno"):
        settings["shears"] = (1,)
    if family in ("lfno", "lsno"):
        settings.update(
            residual_channels=(2,), predictor_hidden_channels=2,
            predictor_n_modes=(4, 4), predictor_n_layers=1, n_streams=2,
            sigma=0.0, steps=2,
        )
    return {"fno": build_fno, "sno": build_sno,
            "lfno": build_lfno, "lsno": build_lsno}[family](**settings)


def report(model, spatial_shape=(8, 8), **kwargs):
    return _resolved_architecture(model, spatial_shape, stage="joint_training", **kwargs)


class ResolvedArchitectureTests(unittest.TestCase):
    def test_lifting_and_projection_report_actual_channel_widths(self):
        """This test aims to verify that _resolved_architecture records the actual lifting and projection widths.

        Test ID: ARM01a
        Given: An FNO with three input channels, two outputs, hidden width four and a single linear lifting layer.
        When: Describe the model after its automatic two coordinate channels are installed.
        Expect: Lifting widths are 5,4 and projection widths are 4,8,2.
        Why: The report must distinguish direct input lifting from the projection's intermediate pointwise layer.
        """
        model = build_fno(in_channels=3, out_channels=2, hidden_channels=4,
                          n_modes=(4, 4), n_layers=1)
        core = report(model)["core"]
        self.assertEqual(core["lifting"]["channels"], [5, 4])
        self.assertEqual(core["projection"]["channels"], [4, 8, 2])

    def test_single_layer_lifting_reports_no_activation(self):
        """This test aims to verify that _resolved_architecture reports no activation for the single linear lifting layer.

        Test ID: ARM01x
        Given: An FNO whose lifting consists of one pointwise linear layer.
        When: Describe the lifting operation in its architecture report.
        Expect: The lifting activation is null.
        Why: A configured GELU callable is not applied when the pointwise network has only one layer.
        """
        lifting = report(small_model())["core"]["lifting"]
        self.assertIsNone(lifting["activation"])

    def test_multilayer_projection_still_reports_gelu(self):
        """This test aims to verify that _resolved_architecture preserves the activation applied between the projection's two linear layers.

        Test ID: ARM01y
        Given: An FNO with a two-layer pointwise projection and GELU between its layers.
        When: Describe the projection operation in its architecture report.
        Expect: The projection activation is gelu.
        Why: Removing an unused activation from single-layer lifting must not hide the projection's executed nonlinearity.
        """
        projection = report(small_model())["core"]["projection"]
        self.assertEqual(projection["activation"], "gelu")

    def test_channel_mlp_reports_half_width_bottleneck(self):
        """This test aims to verify that _resolved_architecture exposes the channel MLP bottleneck.

        Test ID: ARM01b
        Given: An FNO block with hidden width four and channel MLP expansion one half.
        When: Describe its executed channel MLP.
        Expect: The channel widths are 4,2,4.
        Why: This extra bottleneck changes the architecture beyond the spectral layer and its local skip.
        """
        blocks = report(small_model())["core"]["blocks"]
        self.assertEqual(blocks["channel_mlps"][0]["channels"], [4, 2, 4])

    def test_dropout_comes_from_live_layers(self):
        """This test aims to verify that _resolved_architecture reads current dropout probabilities.

        Test ID: ARM01c
        Given: A constructed FNO whose channel MLP dropout layers are explicitly replaced by probabilities 0.25 and 0.5.
        When: Describe the model without changing its original constructor settings.
        Expect: The report contains probabilities 0.25 and 0.5.
        Why: Factory metadata can become stale after a module is changed.
        """
        model = small_model()
        model.fno_blocks.channel_mlp[0].dropout = nn.ModuleList([
            nn.Dropout(0.25), nn.Dropout(0.5),
        ])
        mlp = report(model)["core"]["blocks"]["channel_mlps"][0]
        self.assertEqual(mlp["dropout"], [0.25, 0.5])

    def test_skip_report_distinguishes_linear_and_gated_branches(self):
        """This test aims to verify that _resolved_architecture distinguishes the two executed skip mechanisms.

        Test ID: ARM01d
        Given: A width-four FNO with a pointwise spectral skip and a channel MLP soft gate.
        When: Describe its block skips.
        Expect: The spectral skip is Flattened1dConv with a 4x4x1 weight, while the MLP skip is SoftGating with a 1x4x1x1 weight.
        Why: Calling both paths residual connections would hide their different parameterization.
        """
        blocks = report(small_model())["core"]["blocks"]
        spectral = blocks["spectral_skips"][0]
        channel = blocks["channel_mlp_skips"][0]
        self.assertTrue(spectral["class"].endswith(".Flattened1dConv"))
        self.assertEqual(spectral["parameters"], {"conv.weight": [4, 4, 1]})
        self.assertTrue(channel["class"].endswith(".SoftGating"))
        self.assertEqual(channel["parameters"], {"weight": [1, 4, 1, 1]})

    def test_fourier_modes_distinguish_requested_stored_and_available_bins(self):
        """This test aims to verify that _resolved_architecture distinguishes mode conversion from grid clipping.

        Test ID: ARM01e
        Given: An FNO requesting full-spectrum modes 10,12 for an 8x6 data grid.
        When: Describe its Fourier layer.
        Expect: Full-spectrum counts are 10,12, stored rFFT counts are 10,7, and available retained bins are 8,4.
        Why: Equal-looking mode counts do not represent equal bandwidth after a real FFT or on smaller grids.
        """
        model = build_fno(in_channels=1, out_channels=1, hidden_channels=2,
                          n_modes=(10, 12), n_layers=1)
        core = report(model, (8, 6))["core"]
        self.assertEqual(core["full_spectrum_modes"], [10, 12])
        self.assertEqual(core["spectral_layers"][0]["stored_rfft_modes"], [10, 7])
        self.assertEqual(core["spectral_layers"][0]["effective_rfft_bins"], [8, 4])

    def test_sno_reports_resolved_default_shears(self):
        """This test aims to verify that _resolved_architecture replaces omitted shear settings with the constructed schedule.

        Test ID: ARM01f
        Given: An 8x8 SNO built without a shears argument.
        When: Describe its spectral layer.
        Expect: The recorded shear schedule is 1,1,2,2,4,4, rather than null.
        Why: The saved report must expose implicit architecture defaults used for this run.
        """
        model = build_sno(in_channels=1, out_channels=1, hidden_channels=2,
                          size=(8, 8), n_layers=1)
        layer = report(model)["core"]["spectral_layers"][0]
        self.assertEqual(layer["shears"], [1, 1, 2, 2, 4, 4])

    def test_sno_reports_retained_bands_after_empty_band_pruning(self):
        """This test aims to verify that _resolved_architecture counts retained shearlet bands rather than requested candidates.

        Test ID: ARM01g
        Given: A 2x2 SNO with shears 1,2, where only lowpass and the negative seam contain sampled frequencies.
        When: Describe the spectral weights after construction.
        Expect: Two retained bands, four basis terms per band and weight shape 2x4x2x2.
        Why: Empty frequency windows must not inflate the reported number of learned band matrices.
        """
        model = build_sno(in_channels=1, out_channels=1, hidden_channels=2,
                          size=(2, 2), shears=(1, 2), n_layers=1)
        layer = report(model, (2, 2))["core"]["spectral_layers"][0]
        self.assertEqual(layer["retained_bands"], 2)
        self.assertEqual(len(layer["basis_terms"]), 4)
        self.assertEqual(layer["weight_shape"], [2, 4, 2, 2])

    def test_lagrangian_report_separates_predictor_and_correction(self):
        """This test aims to verify that _resolved_architecture distinguishes the Fourier predictor from the SNO correction.

        Test ID: ARM01h
        Given: An LSNO with predictor width two and correction width four.
        When: Describe its two neural networks.
        Expect: A width-two FNO predictor and a width-four SNO core appear separately.
        Why: One family label cannot describe both networks or their independently chosen capacities.
        """
        architecture = report(small_model("lsno"))
        self.assertEqual(architecture["family"], "lsno")
        self.assertEqual(architecture["core"]["hidden_channels"], 4)
        self.assertEqual(architecture["core"]["spectral_layers"][0]["kind"], "sno")
        predictor = architecture["transport"]["predictor"]
        self.assertEqual(predictor["hidden_channels"], 2)
        self.assertEqual(predictor["spectral_layers"][0]["kind"], "fno")

    def test_lagrangian_coordinates_are_explicit_and_not_duplicated(self):
        """This test aims to verify that _resolved_architecture describes the four explicitly appended Lagrangian coordinates.

        Test ID: ARM01i
        Given: An LFNO supplied with three physical input channels.
        When: Describe predictor and correction lifting inputs.
        Expect: Both receive seven channels, automatic coordinates are disabled, and four periodic features are declared.
        Why: Adding native grid embedding again would change both input widths and coordinate semantics.
        """
        architecture = report(small_model("lfno"))
        transport = architecture["transport"]
        self.assertEqual(transport["coordinate_features"], ["sin(x)", "cos(x)", "sin(y)", "cos(y)"])
        for operator in (architecture["core"], transport["predictor"]):
            with self.subTest(operator=operator["hidden_channels"]):
                self.assertEqual(operator["lifting"]["channels"][0], 7)
                self.assertIsNone(operator["automatic_coordinates"])

    def test_default_smoothing_is_resolved_for_each_grid_axis(self):
        """This test aims to verify that _resolved_architecture resolves omitted smoothing separately for height and width.

        Test ID: ARM01j
        Given: An LFNO on an 8x16 grid with sigma omitted.
        When: Describe its transport smoothing.
        Expect: Declared sigma remains null and resolved pixel widths are 0.125 and 0.25 in y,x order.
        Why: A single unresolved null would conceal the grid-dependent filter actually used.
        """
        model = build_lfno(in_channels=1, out_channels=1, hidden_channels=2,
                           n_modes=(4, 4), n_layers=1, size=(8, 16),
                           residual_channels=(0,), predictor_hidden_channels=2,
                           predictor_n_layers=1)
        smoothing = report(model, (8, 16))["transport"]["smoothing"]
        self.assertEqual(smoothing, {
            "declared_sigma_pixels": None, "resolved_sigma_pixels": [0.125, 0.25],
        })

    def test_unet_report_uses_replaced_blocks_instead_of_stale_factory_settings(self):
        """This test aims to verify that _resolved_architecture describes the executed U blocks after replacement.

        Test ID: ARM01k
        Given: A two-layer FNO with instance normalization converted to U blocks, while its base factory metadata still requests normalization and channel MLPs.
        When: Describe the enhanced model.
        Expect: Two independent U blocks with local branches, no hidden normalization and no channel MLPs.
        Why: Reusing base constructor metadata would report layers that the enhancement removed.
        """
        base = build_operator(in_channels=1, out_channels=1, hidden_channels=2,
                              n_modes=(4, 4), n_layers=2, norm="instance_norm")
        model = with_unet(base, unet_levels=1)
        self.assertEqual(model._init_kwargs["norm"], "instance_norm")
        blocks = report(model)["core"]["blocks"]
        self.assertEqual(blocks["kind"], "u")
        self.assertEqual(blocks["execution_steps"], 2)
        self.assertEqual(blocks["unique_blocks"], 2)
        self.assertEqual(len(blocks["local_branches"]), 2)
        self.assertFalse(blocks["shared_parameters"])
        self.assertIsNone(blocks["normalization"])
        self.assertIsNone(blocks["channel_mlps"])

    def test_iu_reports_iterations_separately_from_unique_blocks(self):
        """This test aims to verify that _resolved_architecture distinguishes repeated IU execution from independent layers.

        Test ID: ARM01l
        Given: A one-layer FNO converted to three IU iterations with the default delta.
        When: Describe its executed blocks.
        Expect: Three execution steps, one unique block, shared parameters and delta one third.
        Why: Treating each iteration as a new block would overstate model depth with independent parameters.
        """
        model = with_unet(small_model(), variant="iu", iterations=3, unet_levels=1)
        blocks = report(model)["core"]["blocks"]
        self.assertEqual(blocks["execution_steps"], 3)
        self.assertEqual(blocks["unique_blocks"], 1)
        self.assertTrue(blocks["shared_parameters"])
        self.assertEqual(blocks["delta"], 1 / 3)

    def test_learned_scale_is_not_reported_as_constructor_value(self):
        """This test aims to verify that _resolved_architecture keeps a declared initial scale separate from learned weights.

        Test ID: ARM01m
        Given: An LFNO whose declared initial scale is seven and whose live scale parameter has since changed to eleven.
        When: Describe it with initial_scale=7.
        Expect: Scale is identified as learned and the constructor value remains seven.
        Why: A report made after pretraining must not relabel a learned parameter as its initialization.
        """
        model = build_lfno(in_channels=3, out_channels=1, hidden_channels=2,
                           size=(8, 8), residual_channels=(2,), n_modes=(4, 4),
                           n_layers=1, predictor_hidden_channels=2,
                           predictor_n_layers=1, scale=7)
        with torch.no_grad():
            model.predictor.scale.fill_(11)
        scale = report(model, initial_scale=7)["transport"]["scale"]
        self.assertTrue(scale["learned"])
        self.assertEqual(scale["declared_constructor_value"], 7)

    def test_unknown_initial_scale_stays_unknown(self):
        """This test aims to verify that _resolved_architecture does not infer unavailable constructor scale from current weights.

        Test ID: ARM01n
        Given: An LFNO with a live scale parameter but no initial_scale argument to the reporter.
        When: Describe its transport settings.
        Expect: The declared constructor scale is null.
        Why: Current parameter values cannot establish how a previously trained model was initialized.
        """
        scale = report(small_model("lfno"))["transport"]["scale"]
        self.assertIsNone(scale["declared_constructor_value"])

    def test_all_families_and_enhancements_round_trip_through_plain_json(self):
        """This test aims to verify that _resolved_architecture produces finite plain JSON for every supported model family and enhancement.

        Test ID: ARM01o
        Given: Small FNO, SNO, LFNO and LSNO models in base, U and IU forms.
        When: Encode each report with nonfinite numbers forbidden, then decode it.
        Expect: Every decoded report equals its original Python value.
        Why: Persisted architecture inspection must not depend on pickled tensors, classes or constructor factories.
        """
        for family in ("fno", "sno", "lfno", "lsno"):
            for variant in (None, "u", "iu"):
                with self.subTest(family=family, variant=variant):
                    model = small_model(family)
                    if variant is not None:
                        options = {"iterations": 2} if variant == "iu" else {}
                        model = with_unet(model, variant=variant, unet_levels=1, **options)
                    architecture = report(model)
                    self.assertEqual(json.loads(json.dumps(architecture, allow_nan=False)), architecture)

    def test_changed_iu_delta_is_visible_despite_identical_parameter_shapes(self):
        """This test aims to verify that _resolved_architecture distinguishes IU updates with different delta values.

        Test ID: ARM01p
        Given: Two IU models with two iterations and identical parameter shapes, but delta 0.25 versus 0.5.
        When: Compare their architecture reports.
        Expect: Parameter shapes match while reported deltas differ.
        Why: Tensor shape checks alone cannot identify a changed iterative update equation.
        """
        base = small_model()
        first = with_unet(base, variant="iu", iterations=2, delta=0.25, unet_levels=1)
        second = with_unet(base, variant="iu", iterations=2, delta=0.5, unet_levels=1)
        self.assertEqual([p.shape for p in first.parameters()], [p.shape for p in second.parameters()])
        self.assertEqual(report(first)["core"]["blocks"]["delta"], 0.25)
        self.assertEqual(report(second)["core"]["blocks"]["delta"], 0.5)
        self.assertNotEqual(report(first), report(second))

    def test_changed_residual_channel_is_visible_despite_identical_parameter_shapes(self):
        """This test aims to verify that _resolved_architecture distinguishes which warped channel supplies the residual.

        Test ID: ARM01q
        Given: Two LFNO models with identical parameter shapes, selecting input channel two or zero for the output residual.
        When: Compare their architecture reports.
        Expect: The recorded residual mappings are [2] and [0], and the reports differ.
        Why: Selecting a different history frame changes predictions without changing any learned tensor shape.
        """
        first = small_model("lfno")
        second = small_model("lfno")
        second.residual_channels = (0,)
        self.assertEqual([p.shape for p in first.parameters()], [p.shape for p in second.parameters()])
        self.assertEqual(report(first)["transport"]["residual_channels"], [2])
        self.assertEqual(report(second)["transport"]["residual_channels"], [0])
        self.assertNotEqual(report(first), report(second))

    def test_reporting_does_not_execute_any_forward_method(self):
        """This test aims to verify that _resolved_architecture describes modules without executing their forward methods.

        Test ID: ARM01r
        Given: An LSNO whose model and every child forward method deliberately raise AssertionError.
        When: Describe the architecture.
        Expect: Reporting succeeds and identifies LSNO without invoking any poisoned method.
        Why: Inspection must not require a sample batch or trigger computation and module side effects.
        """
        model = small_model("lsno")
        with ExitStack() as stack:
            for child in model.modules():
                stack.enter_context(patch.object(child, "forward", side_effect=AssertionError("forward executed")))
            self.assertEqual(report(model)["family"], "lsno")

    def test_reporting_preserves_parameters_and_buffers(self):
        """This test aims to verify that _resolved_architecture leaves all parameter and buffer values unchanged.

        Test ID: ARM01s
        Given: An LSNO containing learned weights and fixed shearlet basis buffers.
        When: Describe it between exact tensor snapshots.
        Expect: Every parameter and buffer retains the same name, shape, dtype and values.
        Why: Saving inspection artifacts must not initialize, normalize or rewrite model state.
        """
        model = small_model("lsno")
        before = {name: value.detach().clone() for name, value in
                  [*model.named_parameters(), *model.named_buffers()]}
        report(model)
        after = dict([*model.named_parameters(), *model.named_buffers()])
        self.assertEqual(before.keys(), after.keys())
        for name in before:
            with self.subTest(name=name):
                torch.testing.assert_close(after[name], before[name], rtol=0, atol=0)

    def test_reporting_preserves_torch_rng_state(self):
        """This test aims to verify that _resolved_architecture consumes no PyTorch random numbers.

        Test ID: ARM01t
        Given: An already constructed LFNO and a snapshot of the CPU random generator.
        When: Describe the model.
        Expect: The random generator state remains exactly equal to the snapshot.
        Why: Metadata collection must not change later initialization or training randomness.
        """
        model = small_model("lfno")
        before = torch.random.get_rng_state().clone()
        report(model)
        torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)

    def test_reporting_preserves_train_eval_modes(self):
        """This test aims to verify that _resolved_architecture preserves each module's train or eval mode.

        Test ID: ARM01u
        Given: An LFNO in train mode with only its correction core switched to eval mode.
        When: Describe the model.
        Expect: Every module retains its original training flag, including the mixed predictor/core modes.
        Why: Temporarily evaluating a model for inspection must not alter subsequent training behavior.
        """
        model = small_model("lfno")
        model.train()
        model.core.eval()
        before = {name: child.training for name, child in model.named_modules()}
        report(model)
        self.assertEqual({name: child.training for name, child in model.named_modules()}, before)

    def test_initialization_policy_omits_layers_absent_from_the_model(self):
        """This test aims to verify that _resolved_architecture declares initialization only for layer families present in the model.

        Test ID: ARM01v
        Given: Plain FNO, SNO and LFNO models, plus U-enhanced FNO, SNO and LSNO models.
        When: Inspect the Fourier, shearlet and soft-gate initialization policies.
        Expect: Absent layer families have null policies; an enhanced LSNO still reports its predictor's Fourier layers and gates.
        Why: A generic list of initialization rules would incorrectly imply that every model contains every layer type.
        """
        cases = (
            ("fno", False, (True, False, True)),
            ("sno", False, (False, True, True)),
            ("lfno", False, (True, False, True)),
            ("fno", True, (True, False, False)),
            ("sno", True, (False, True, False)),
            ("lsno", True, (True, True, True)),
        )
        for family, enhanced, expected in cases:
            with self.subTest(family=family, enhanced=enhanced):
                model = small_model(family)
                if enhanced:
                    model = with_unet(model, unet_levels=1)
                policy = report(model)["initialization_policy"]
                present = tuple(policy[name] is not None for name in
                                ("native_fourier", "sno", "soft_gates"))
                self.assertEqual(present, expected)

    def test_native_normalization_reports_active_instance_norm_options(self):
        """This test aims to verify that _resolved_architecture distinguishes disabled normalization from active instance normalization.

        Test ID: ARM01w
        Given: One native FNO without normalization and another with instance normalization in its single block.
        When: Describe their hidden normalization layers.
        Expect: The first reports null; the second reports two InstanceNorm operations with epsilon 1e-5, no affine parameters and no running statistics.
        Why: Parameter shapes alone cannot reveal this normalization, which has no learned affine state.
        """
        self.assertIsNone(report(small_model())["core"]["blocks"]["normalization"])
        model = build_operator(in_channels=3, out_channels=1, hidden_channels=4,
                               n_modes=(4, 4), n_layers=1, norm="instance_norm")
        normalization = report(model)["core"]["blocks"]["normalization"]
        self.assertEqual(len(normalization), 2)
        for operation in normalization:
            self.assertTrue(operation["class"].endswith(".InstanceNorm"))
            self.assertEqual(operation["options"], {
                "eps": 1e-5, "affine": False, "track_running_stats": False,
            })


class ParameterCountTests(unittest.TestCase):
    def test_complex_weights_count_two_real_scalars_each(self):
        """This test aims to verify that _parameter_counts measures complex parameters in real scalar degrees of freedom.

        Test ID: ARM03a
        Given: Three real parameters and two complex parameters in one module.
        When: Count total and trainable parameters.
        Expect: Both counts are seven, from three plus twice two.
        Why: Counting each complex Fourier coefficient as one would understate its independent real and imaginary components.
        """
        model = nn.Module()
        model.real = nn.Parameter(torch.ones(3))
        model.complex = nn.Parameter(torch.ones(2, dtype=torch.complex64))
        self.assertEqual(_parameter_counts(model), {"total": 7, "current_trainable": 7})

    def test_shared_parameters_are_counted_once(self):
        """This test aims to verify that _parameter_counts counts one shared tensor once despite multiple module paths.

        Test ID: ARM03b
        Given: Two child modules reference the same three-element parameter.
        When: Count their parent module's parameters.
        Expect: Total and trainable counts are three, not six.
        Why: Repeated IU execution or shared modules must not inflate model capacity.
        """
        shared = nn.Parameter(torch.ones(3))
        model = nn.ModuleList([nn.Module(), nn.Module()])
        model[0].weight = shared
        model[1].weight = shared
        self.assertEqual(_parameter_counts(model), {"total": 3, "current_trainable": 3})

    def test_frozen_parameters_remain_in_total_and_buffers_are_excluded(self):
        """This test aims to verify that _parameter_counts separates trainable weights from frozen weights and fixed buffers.

        Test ID: ARM03c
        Given: Three trainable real weights, five frozen real weights and a seven-element buffer.
        When: Count model parameters.
        Expect: Total is eight and currently trainable is three; the buffer contributes to neither.
        Why: Transport pretraining freezes the core without deleting its parameters from the model.
        """
        model = nn.Module()
        model.active = nn.Parameter(torch.ones(3))
        model.frozen = nn.Parameter(torch.ones(5), requires_grad=False)
        model.register_buffer("fixed", torch.ones(7))
        self.assertEqual(_parameter_counts(model), {"total": 8, "current_trainable": 3})


class ArchitectureCallbackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-architecture-")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "run"
        self.config = {"output_dir": str(self.output), "model": {"parameters": {}}}
        self.module = SimpleNamespace(model=small_model())
        self.trainer = SimpleNamespace(
            is_global_zero=True,
            datamodule=SimpleNamespace(summary={
                "field_description": {"input_shape": [3, 8, 8]},
                "source_field_description": {"shape": [1, 8, 8]},
                "field_descriptions": {role: {"shape": [1, 8, 8]} for role in ("train", "val", "test")},
                "spatial_stride": {role: 1 for role in ("train", "val", "test")},
            }),
        )

    def test_global_zero_creates_architecture_json(self):
        """This test aims to verify that ArchitectureMetadata creates the resolved report on global rank zero.

        Test ID: ARM04a
        Given: A missing run directory and a rank-zero trainer describing 8x8 FNO data.
        When: Invoke the fit-start callback.
        Expect: architecture.json contains the callback's complete plain JSON report.
        Why: Each fit needs a persistent architecture artifact alongside its settings and results.
        """
        callback = ArchitectureMetadata(self.config)
        callback.on_fit_start(self.trainer, self.module)
        saved = json.loads((self.output / "architecture.json").read_text())
        self.assertEqual(saved, callback.report)

    def test_other_ranks_keep_checkpoint_report_without_writing_files(self):
        """This test aims to verify that ArchitectureMetadata leaves filesystem publication to global rank zero.

        Test ID: ARM04b
        Given: A nonzero-rank trainer and a missing output directory.
        When: Invoke the fit-start callback.
        Expect: An in-memory FNO report is available but the output directory remains absent.
        Why: Distributed workers need consistent checkpoint metadata without racing to create the same JSON file.
        """
        self.trainer.is_global_zero = False
        callback = ArchitectureMetadata(self.config)
        callback.on_fit_start(self.trainer, self.module)
        self.assertEqual(callback.report["family"], "fno")
        self.assertFalse(self.output.exists())

    def test_existing_architecture_file_is_not_overwritten(self):
        """This test aims to verify that ArchitectureMetadata refuses to replace an existing architecture artifact.

        Test ID: ARM04c
        Given: architecture.json already contains a deliberately recognizable earlier report.
        When: Invoke the rank-zero fit-start callback for that output directory.
        Expect: FileExistsError and the original file bytes remain unchanged.
        Why: Reusing an output path must not silently rewrite the architecture associated with earlier results.
        """
        self.output.mkdir()
        path = self.output / "architecture.json"
        original = b'{"earlier_run": true}\n'
        path.write_bytes(original)
        with self.assertRaises(FileExistsError):
            ArchitectureMetadata(self.config).on_fit_start(self.trainer, self.module)
        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
