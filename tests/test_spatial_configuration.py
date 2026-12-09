"""Check explicit role grids without generating data or constructing networks."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from spectralop.training import benchmark
from spectralop.training.configuration import (
    _spatial_stride_settings, load_experiment_config, saved_experiment_config,
)
from test_benchmark import EXAMPLE, small_benchmark, write_request
from test_experiment_run import run_config, write_config


class SpatialConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-spatial-config-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.strides = {"train": 2, "val": 1, "test": 1}

    def load(self, request):
        return load_experiment_config(write_config(self.root, request))

    def test_omitted_strides_keep_every_source_point(self):
        """This test aims to verify that load_experiment_config defaults every role to stride one.

        Test ID: SRC01a
        Given: An experiment whose data section omits spatial_stride.
        When: Resolve the JSON configuration.
        Expect: train, val and test each explicitly contain stride one.
        Why: A configuration without spatial sampling must retain its full source grid.
        """
        self.assertEqual(self.load(run_config(self.root))["data"]["spatial_stride"],
                         {"train": 1, "val": 1, "test": 1})

    def test_explicit_role_strides_are_preserved(self):
        """This test aims to verify that load_experiment_config preserves different train and evaluation strides.

        Test ID: SRC01b
        Given: An eight-point source with train stride two and validation/test stride one.
        When: Resolve the JSON configuration.
        Expect: The saved mapping remains train=2, val=1 and test=1.
        Why: Resolving one role must not silently apply its resolution to the other roles.
        """
        request = run_config(self.root)
        request["data"]["spatial_stride"] = self.strides
        self.assertEqual(self.load(request)["data"]["spatial_stride"], self.strides)

    def test_stride_mapping_is_owned(self):
        """This test aims to verify that _spatial_stride_settings owns the resolved role mapping.

        Test ID: SRC01c
        Given: A caller dictionary with train stride two and both evaluation strides one.
        When: Resolve it and then change the caller's training stride to four.
        Expect: The resolved training stride stays two.
        Why: Later request edits must not silently change the data used by an existing fit.
        """
        resolved = _spatial_stride_settings(self.strides)
        self.strides["train"] = 4
        self.assertEqual(resolved["train"], 2)

    def test_supplied_mapping_requires_every_role(self):
        """This test aims to verify that load_experiment_config rejects an omitted role in a supplied stride mapping.

        Test ID: SRC01d
        Given: The explicit mapping is missing train, val or test.
        When: Resolve each JSON configuration.
        Expect: ValueError names the missing data.spatial_stride setting.
        Why: An explicitly configured transfer must declare the resolution of every role.
        """
        for role in self.strides:
            request = run_config(self.root)
            request["data"]["spatial_stride"] = {k: v for k, v in self.strides.items() if k != role}
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "missing data.spatial_stride"):
                self.load(request)

    def test_unknown_stride_role_is_rejected(self):
        """This test aims to verify that load_experiment_config rejects misspelled spatial roles.

        Test ID: SRC01e
        Given: A complete stride mapping also contains validation=1.
        When: Resolve the JSON configuration.
        Expect: ValueError identifies the unknown data.spatial_stride setting.
        Why: Ignoring a misspelled role could evaluate on an unintended grid.
        """
        request = run_config(self.root)
        request["data"]["spatial_stride"] = {**self.strides, "validation": 1}
        with self.assertRaisesRegex(ValueError, "unknown data.spatial_stride"):
            self.load(request)

    def test_stride_section_requires_an_object(self):
        """This test aims to verify that load_experiment_config refuses nonmapping spatial strides.

        Test ID: SRC01f
        Given: spatial_stride is null, two, a string or a three-item list.
        When: Resolve each JSON configuration.
        Expect: TypeError requires data.spatial_stride to be a JSON object.
        Why: A scalar or positional list cannot explicitly identify each scientific role.
        """
        for value in (None, 2, "2", [2, 1, 1]):
            request = run_config(self.root)
            request["data"]["spatial_stride"] = value
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "data.spatial_stride"):
                self.load(request)

    def test_each_stride_requires_an_integer(self):
        """This test aims to verify that load_experiment_config does not coerce role strides into integers.

        Test ID: SRC01g
        Given: Each role in turn receives True, 2.0, '2' or null.
        When: Resolve each JSON configuration.
        Expect: TypeError names that role's stride.
        Why: Sampling indices must have an explicit integer interpretation.
        """
        for role in self.strides:
            for value in (True, 2.0, "2", None):
                request = run_config(self.root)
                request["data"]["spatial_stride"] = {**self.strides, role: value}
                with self.subTest(role=role, value=value), self.assertRaisesRegex(TypeError, f"spatial_stride.{role}"):
                    self.load(request)

    def test_each_stride_must_be_positive(self):
        """This test aims to verify that load_experiment_config refuses zero or negative spatial strides.

        Test ID: SRC01h
        Given: Each role in turn receives zero or minus one.
        When: Resolve each JSON configuration.
        Expect: ValueError names that role's stride.
        Why: Empty or reversed spatial sampling is not a supported role grid.
        """
        for role in self.strides:
            for value in (0, -1):
                request = run_config(self.root)
                request["data"]["spatial_stride"] = {**self.strides, role: value}
                with self.subTest(role=role, value=value), self.assertRaisesRegex(ValueError, f"spatial_stride.{role}"):
                    self.load(request)

    def test_generated_grid_must_be_divisible_for_every_role(self):
        """This test aims to verify that load_experiment_config rejects uneven sampling before simulation.

        Test ID: SRC01i
        Given: An eight-point generated grid with stride three for one role.
        When: Resolve each role's request without preparing data.
        Expect: ValueError identifies the stride that does not divide grid size eight.
        Why: Periodic subsampling must have equal spacing across its wrap boundary.
        """
        for role in self.strides:
            request = run_config(self.root)
            request["data"]["spatial_stride"] = {**self.strides, role: 3}
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, f"spatial_stride.{role}=3 must divide"):
                self.load(request)

    def test_existing_source_can_defer_dimension_checks_until_loading(self):
        """This test aims to verify that load_experiment_config accepts strides before an imported grid is read.

        Test ID: SRC01j
        Given: A data path without a generation request and explicit strides 2/1/1.
        When: Resolve the JSON configuration.
        Expect: The role mapping is preserved without reading or creating the source.
        Why: Imported field dimensions are unavailable to the configuration-only API.
        """
        request = run_config(self.root)
        request["data"].update(generate=None, spatial_stride=self.strides)
        resolved = self.load(request)
        self.assertEqual(resolved["data"]["spatial_stride"], self.strides)
        self.assertFalse(Path(resolved["data"]["path"]).exists())

    def test_portable_settings_preserve_role_strides(self):
        """This test aims to verify that saved_experiment_config retains every role's sampling declaration.

        Test ID: SRC01k
        Given: A resolved experiment with strides 2/1/1.
        When: Save portable settings and load them again from the temporary directory.
        Expect: All three strides equal their original values.
        Why: Moving an experiment must not change the resolution of its saved training or evaluation task.
        """
        request = run_config(self.root)
        request["data"]["spatial_stride"] = self.strides
        resolved = self.load(request)
        portable = self.load(saved_experiment_config(resolved))
        self.assertEqual(portable["data"]["spatial_stride"], self.strides)


class SpatialBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-spatial-benchmark-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def expand(self, request):
        return benchmark.expand_benchmark(write_request(self.root, request))

    def test_campaign_declares_training_and_evaluation_resolutions(self):
        """This test aims to verify that expand_benchmark retains the campaign's 64-to-128 role grid declaration.

        Test ID: SRC02a
        Given: Canonical size 128 with strides 2/1/1, or narrow-ridge size 256 with strides 4/2/2.
        When: Expand every case, family and fold.
        Expect: Each run retains its declared strides, giving grids 64/128/128 for train/val/test.
        Why: Fine-grid evaluation must not silently reuse the training stride.
        """
        for run in benchmark.expand_benchmark(EXAMPLE):
            with self.subTest(output=run["output_dir"]):
                source = run["data"]["generate"]["source"]
                ridge = source["source_id"] in ("advection_bent_ridge", "advection_anisotropic_ridge")
                expected = {"train": 4, "val": 2, "test": 2} if ridge else {"train": 2, "val": 1, "test": 1}
                self.assertEqual(run["data"]["spatial_stride"], expected)
                self.assertEqual(
                    [source["parameters"]["N"] // expected[role] for role in ("train", "val", "test")],
                    [64, 128, 128],
                )

    def test_campaign_fixed_models_use_the_training_grid(self):
        """This test aims to verify that expand_benchmark builds fixed spectral banks at the training resolution.

        Test ID: SRC02b
        Given: Source size 128 with training stride two, or ridge size 256 with training stride four.
        When: Inspect every expanded fixed-grid model declaration.
        Expect: Each size is [64,64], independently of the fine validation and test grids.
        Why: A training reference bank must not be constructed at an unseen evaluation resolution.
        """
        for run in benchmark.expand_benchmark(EXAMPLE):
            if run["model"]["name"] != "fno":
                with self.subTest(output=run["output_dir"]):
                    self.assertEqual(run["model"]["parameters"]["size"], [64, 64])

    def test_campaign_fno_does_not_receive_a_fixed_size(self):
        """This test aims to verify that expand_benchmark leaves native FNO resolution handling explicit.

        Test ID: SRC02c
        Given: The campaign's FNO fits train on spatially sampled 64-by-64 fields.
        When: Inspect their public constructor settings.
        Expect: No size argument is passed to FNO.
        Why: Deriving a reference bank for other families must not invent an unsupported native FNO argument.
        """
        for run in benchmark.expand_benchmark(EXAMPLE):
            if run["model"]["name"] == "fno":
                self.assertNotIn("size", run["model"]["parameters"])

    def test_omitted_benchmark_strides_preserve_source_resolution(self):
        """This test aims to verify that expand_benchmark defaults an omitted role stride declaration to one.

        Test ID: SRC02d
        Given: A small benchmark with an eight-point source and no spatial_stride setting.
        When: Expand its two history configurations.
        Expect: Both runs explicitly retain train=val=test=1.
        Why: Existing explicit source grids must not be reduced by an unrelated campaign example's defaults.
        """
        for run in self.expand(small_benchmark()):
            self.assertEqual(run["data"]["spatial_stride"], {"train": 1, "val": 1, "test": 1})

    def test_benchmark_strides_must_divide_the_canonical_grid(self):
        """This test aims to verify that expand_benchmark rejects a nondividing role stride before creating runs.

        Test ID: SRC02e
        Given: Source size eight and stride three assigned to each role in turn.
        When: Expand the benchmark without preparing arrays.
        Expect: ValueError identifies the offending role and grid size.
        Why: A campaign dry run should reject inconsistent sampling before expensive generation begins.
        """
        for role in ("train", "val", "test"):
            request = small_benchmark()
            request["data"]["spatial_stride"] = {"train": 1, "val": 1, "test": 1, role: 3}
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, f"spatial_stride.{role}=3 must divide"):
                self.expand(request)

    def test_benchmark_rejects_an_incomplete_role_mapping(self):
        """This test aims to verify that expand_benchmark applies the explicit three-role stride contract.

        Test ID: SRC02f
        Given: A benchmark provides only train stride two.
        When: Expand its configuration.
        Expect: ValueError reports missing data.spatial_stride roles.
        Why: A campaign must not silently choose evaluation resolutions omitted from an explicit mapping.
        """
        request = small_benchmark()
        request["data"]["spatial_stride"] = {"train": 2}
        with self.assertRaisesRegex(ValueError, "missing data.spatial_stride"):
            self.expand(request)

    def test_role_strides_do_not_change_the_canonical_source(self):
        """This test aims to verify that expand_benchmark keeps spatial sampling outside scientific generation.

        Test ID: SRC02g
        Given: Identical small requests with no stride declaration or explicit strides 2/1/1.
        When: Compare their expanded Datum generation settings.
        Expect: Source parameters, scientific population and fold request are identical.
        Why: Coarse training must slice one canonical experiment instead of generating another physical dataset.
        """
        request = small_benchmark()
        original = self.expand(request)[0]["data"]["generate"]
        request["data"]["spatial_stride"] = {"train": 2, "val": 1, "test": 1}
        self.assertEqual(self.expand(request)[0]["data"]["generate"], original)

    def test_expanded_stride_mappings_do_not_share_mutable_state(self):
        """This test aims to verify that expand_benchmark gives each fit its own stride mapping.

        Test ID: SRC02h
        Given: Two histories expanded from a request with strides 2/1/1.
        When: Change the first fit's training stride to four.
        Expect: The second fit's data settings remain unchanged.
        Why: A per-fit override must not alter another model's scientific sampling.
        """
        request = small_benchmark()
        request["data"]["spatial_stride"] = {"train": 2, "val": 1, "test": 1}
        first, second = self.expand(request)
        expected = deepcopy(second["data"])
        first["data"]["spatial_stride"]["train"] = 4
        self.assertEqual(second["data"], expected)

    def test_dry_run_prints_resolved_training_grid_without_execution(self):
        """This test aims to verify that the benchmark dry-run CLI exposes resolved multiresolution settings.

        Test ID: SRC02i
        Given: The checked-in campaign and a selected anisotropic-diffusion case; execution fails if called.
        When: Invoke main with --dry-run and capture its JSON output.
        Expect: Sixteen fits contain canonical size 128, role strides 2/1/1 and fixed model size 64.
        Why: Users must be able to inspect the coarse-to-fine workflow without launching simulation or GPUs.
        """
        output = io.StringIO()
        arguments = ["benchmark", str(EXAMPLE), "--dry-run", "--case", "diffusion_anisotropic"]
        with patch.object(sys, "argv", arguments), redirect_stdout(output), \
             patch.object(benchmark, "run_benchmark", side_effect=AssertionError("dry run executed")):
            benchmark.main()
        runs = json.loads(output.getvalue())
        self.assertEqual(len(runs), 16)
        for run in runs:
            self.assertEqual(run["data"]["generate"]["source"]["parameters"]["N"], 128)
            self.assertEqual(run["data"]["spatial_stride"], {"train": 2, "val": 1, "test": 1})
            if run["model"]["name"] != "fno":
                self.assertEqual(run["model"]["parameters"]["size"], [64, 64])

    def test_campaign_dense_ridge_sources_retain_their_required_grid(self):
        """This test aims to verify that expand_benchmark keeps the two narrow-ridge sources at size 256.

        Test ID: SRC03a
        Given: The campaign's bent-ridge and anisotropic-ridge cases declare a denser canonical source.
        When: Expand those cases without generating fields.
        Expect: Every source has N=256 while its resolved model training size remains 64.
        Why: Meeting the samplers' minimum width resolution must not change the declared model comparison grid.
        """
        names = ["advection_bent_ridge", "advection_anisotropic_ridge"]
        for run in benchmark.expand_benchmark(EXAMPLE, cases=names):
            self.assertEqual(run["data"]["generate"]["source"]["parameters"]["N"], 256)
            if run["model"]["name"] != "fno":
                self.assertEqual(run["model"]["parameters"]["size"], [64, 64])

    def test_other_campaign_sources_retain_the_common_grid(self):
        """This test aims to verify that expand_benchmark leaves all other campaign sources at size 128.

        Test ID: SRC03b
        Given: Thirteen campaign cases do not request a denser source grid.
        When: Inspect their expanded Datum requests.
        Expect: Each source retains N=128.
        Why: A ridge-specific sampling exception must not silently increase every simulation's cost.
        """
        for run in benchmark.expand_benchmark(EXAMPLE):
            source = run["data"]["generate"]["source"]
            if source["source_id"] not in ("advection_bent_ridge", "advection_anisotropic_ridge"):
                self.assertEqual(source["parameters"]["N"], 128)

    def test_case_grid_override_uses_its_own_stride_mapping(self):
        """This test aims to verify that expand_benchmark resolves a case's grid and sampling together.

        Test ID: SRC03c
        Given: Common N=8, but one case requests N=16 with train/val/test strides 4/2/2.
        When: Expand the case with a fixed-grid SNO model.
        Expect: The saved source stays size 16, role strides stay 4/2/2, and the model size is [4,4].
        Why: Deriving model size from the common grid would construct a different training operator.
        """
        request = small_benchmark()
        request["models"] = {"sno": {"hidden_channels": 4, "n_layers": 1, "shears": [1]}}
        request["cases"][0]["parameters"]["N"] = 16
        request["cases"][0]["spatial_stride"] = {"train": 4, "val": 2, "test": 2}
        for run in self.expand(request):
            self.assertEqual(run["data"]["generate"]["source"]["parameters"]["N"], 16)
            self.assertEqual(run["data"]["spatial_stride"], {"train": 4, "val": 2, "test": 2})
            self.assertEqual(run["model"]["parameters"]["size"], [4, 4])

    def test_case_grid_override_inherits_shared_strides_when_omitted(self):
        """This test aims to verify that expand_benchmark inherits the common sampling mapping for a source-size override.

        Test ID: SRC03d
        Given: Common strides 2/1/1 and one case overriding N=8 with N=16 without its own mapping.
        When: Expand the case with a fixed-grid SNO model.
        Expect: The model uses size [8,8] and the run retains strides 2/1/1.
        Why: A source-size override must still derive the training grid from the resolved role sampling.
        """
        request = small_benchmark()
        request["models"] = {"sno": {"hidden_channels": 4, "n_layers": 1, "shears": [1]}}
        request["data"]["spatial_stride"] = {"train": 2, "val": 1, "test": 1}
        request["cases"][0]["parameters"]["N"] = 16
        for run in self.expand(request):
            self.assertEqual(run["data"]["spatial_stride"], {"train": 2, "val": 1, "test": 1})
            self.assertEqual(run["model"]["parameters"]["size"], [8, 8])

    def test_case_strides_must_divide_the_overridden_source_grid(self):
        """This test aims to verify that expand_benchmark checks divisibility against the actual case source.

        Test ID: SRC03e
        Given: A case overrides N=8 with N=10 and declares training stride four.
        When: Expand its configuration.
        Expect: ValueError reports that stride four does not divide source size ten.
        Why: Validating only the common grid would accept uneven sampling of the actual generated field.
        """
        request = small_benchmark()
        request["cases"][0]["parameters"]["N"] = 10
        request["cases"][0]["spatial_stride"] = {"train": 4, "val": 1, "test": 1}
        with self.assertRaisesRegex(ValueError, "train=4 must divide source grid size 10"):
            self.expand(request)

    def test_case_stride_override_requires_all_roles(self):
        """This test aims to verify that expand_benchmark rejects a partial case-specific sampling mapping.

        Test ID: SRC03f
        Given: A case overrides only its train stride and omits val and test.
        When: Expand the configuration.
        Expect: ValueError identifies the missing data.spatial_stride roles.
        Why: An exception must declare its complete sampling contract instead of mixing implicit role resolutions.
        """
        request = small_benchmark()
        request["cases"][0]["spatial_stride"] = {"train": 2}
        with self.assertRaisesRegex(ValueError, "missing data.spatial_stride"):
            self.expand(request)

    def test_explicit_null_case_stride_is_rejected(self):
        """This test aims to verify that expand_benchmark rejects null as an explicit case sampling mapping.

        Test ID: SRC03g
        Given: A case includes spatial_stride=null.
        When: Expand the JSON configuration.
        Expect: TypeError requires a data.spatial_stride object.
        Why: Omitting an optional mapping and supplying an invalid mapping must have distinct meanings.
        """
        request = small_benchmark()
        request["cases"][0]["spatial_stride"] = None
        with self.assertRaisesRegex(TypeError, "data.spatial_stride must be a JSON object"):
            self.expand(request)

    def test_campaign_uses_a_new_resolution_named_output_root(self):
        """This test aims to verify that expand_benchmark places the changed campaign in its own output tree.

        Test ID: SRC03h
        Given: The checked-in campaign changes population, source grids and role sampling.
        When: Resolve its run output paths.
        Expect: Every path belongs to all-problems-rollout-kfold-64-to-128.
        Why: Changed scientific settings must not collide with an existing campaign's data or checkpoints.
        """
        for run in benchmark.expand_benchmark(EXAMPLE):
            self.assertEqual(Path(run["output_dir"]).parents[2].name,
                             "all-problems-rollout-kfold-64-to-128")


if __name__ == "__main__":
    unittest.main()
