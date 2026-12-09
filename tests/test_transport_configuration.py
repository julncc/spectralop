"""Verify transport coefficients from JSON through saved real training runs."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training import benchmark, runner
from spectralop.training.configuration import (
    _training_settings, load_experiment_config, saved_experiment_config,
)
from test_experiment_run import run_config, write_config


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"


class TransportConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-transport-config-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def load(self, config):
        return load_experiment_config(write_config(self.root, config))

    def test_lagrangian_families_receive_transport_defaults(self):
        """This test aims to verify that load_experiment_config enables the declared transport defaults for LSNO and LFNO.

        Test ID: TC01a
        Given: Either family has explicit residual channels and omits both coefficients.
        When: Resolve its JSON training section.
        Expect: alignment_weight is 0.2 and velocity_weight is 0.001.
        Why: Every saved transport run must record the actual default penalties used in optimization.
        """
        for family in ("lsno", "lfno"):
            with self.subTest(family=family):
                training = self.load(run_config(self.root, family=family))["training"]
                self.assertEqual(training["alignment_weight"], 0.2)
                self.assertEqual(training["velocity_weight"], 0.001)

    def test_nonlagrangian_families_receive_zero_defaults(self):
        """This test aims to verify that load_experiment_config disables transport penalties for FNO and SNO.

        Test ID: TC01b
        Given: Either ordinary spectral family omits both coefficients.
        When: Resolve its JSON training section.
        Expect: Both saved coefficients are exactly zero.
        Why: Models without transport outputs must remain valid in a mixed benchmark.
        """
        for family in ("fno", "sno"):
            with self.subTest(family=family):
                training = self.load(run_config(self.root, family=family))["training"]
                self.assertEqual(training["alignment_weight"], 0.0)
                self.assertEqual(training["velocity_weight"], 0.0)

    def test_unet_wrappers_preserve_transport_defaults(self):
        """This test aims to verify that load_experiment_config retains transport defaults when LSNO or LFNO uses a U-Net enhancement.

        Test ID: TC01c
        Given: Each transport family requests either the u or iu wrapper.
        When: Resolve each JSON request without constructing its network.
        Expect: Every wrapper retains alignment 0.2 and velocity 0.001.
        Why: A core enhancement does not remove the outer transport map or its penalties.
        """
        for family in ("lsno", "lfno"):
            for variant in ("u", "iu"):
                config = run_config(self.root, family=family, unet={"variant": variant})
                with self.subTest(family=family, variant=variant):
                    training = self.load(config)["training"]
                    self.assertEqual(training["alignment_weight"], 0.2)
                    self.assertEqual(training["velocity_weight"], 0.001)

    def test_alignment_override_keeps_velocity_default(self):
        """This test aims to verify that load_experiment_config honors an alignment override independently of velocity.

        Test ID: TC01d
        Given: An LSNO request sets alignment_weight to 0.7 and omits velocity_weight.
        When: Resolve the JSON training section.
        Expect: Alignment is 0.7 and velocity remains 0.001.
        Why: Changing one coefficient must not silently disable or alter the other penalty.
        """
        config = run_config(self.root, family="lsno")
        config["training"]["alignment_weight"] = 0.7
        training = self.load(config)["training"]
        self.assertEqual(training["alignment_weight"], 0.7)
        self.assertEqual(training["velocity_weight"], 0.001)

    def test_velocity_override_keeps_alignment_default(self):
        """This test aims to verify that load_experiment_config honors a velocity override independently of alignment.

        Test ID: TC01e
        Given: An LFNO request sets velocity_weight to 0.03 and omits alignment_weight.
        When: Resolve the JSON training section.
        Expect: Velocity is 0.03 and alignment remains 0.2.
        Why: A kinetic-penalty experiment must retain its separately configured alignment term.
        """
        config = run_config(self.root, family="lfno")
        config["training"]["velocity_weight"] = 0.03
        training = self.load(config)["training"]
        self.assertEqual(training["alignment_weight"], 0.2)
        self.assertEqual(training["velocity_weight"], 0.03)

    def test_explicit_zero_disables_only_the_selected_penalty(self):
        """This test aims to verify that load_experiment_config preserves explicit zero coefficients instead of replacing them with defaults.

        Test ID: TC01f
        Given: An LSNO request sets either alignment_weight or velocity_weight to zero.
        When: Resolve the JSON training section.
        Expect: That coefficient stays zero and the other keeps its documented default.
        Why: Setting zero must provide an unambiguous ablation of one auxiliary term.
        """
        defaults = {"alignment_weight": 0.2, "velocity_weight": 0.001}
        for name in defaults:
            config = run_config(self.root, family="lsno")
            config["training"][name] = 0
            expected = {**defaults, name: 0.0}
            with self.subTest(coefficient=name):
                training = self.load(config)["training"]
                for key, value in expected.items():
                    self.assertEqual(training[key], value)

    def test_negative_coefficients_fail(self):
        """This test aims to verify that load_experiment_config refuses negative transport weights.

        Test ID: TC01g
        Given: An LSNO request sets either coefficient to -0.1.
        When: Resolve its JSON configuration.
        Expect: ValueError names the negative coefficient.
        Why: A negative weight would reward alignment error or larger transport velocities.
        """
        for name in ("alignment_weight", "velocity_weight"):
            config = run_config(self.root, family="lsno")
            config["training"][name] = -0.1
            with self.subTest(coefficient=name), self.assertRaisesRegex(ValueError, name):
                self.load(config)

    def test_nonreal_coefficients_fail(self):
        """This test aims to verify that load_experiment_config refuses coefficients that are not real numbers.

        Test ID: TC01h
        Given: Either coefficient is true, false, a numeric string, null or a list.
        When: Resolve each otherwise valid LSNO JSON request.
        Expect: TypeError names the offending coefficient.
        Why: Boolean flags and coercible text must not silently become optimization weights.
        """
        for name in ("alignment_weight", "velocity_weight"):
            for value in (True, False, "0.2", None, []):
                config = run_config(self.root, family="lsno")
                config["training"][name] = value
                with self.subTest(coefficient=name, value=value):
                    with self.assertRaisesRegex(TypeError, name):
                        self.load(config)

    def test_nonfinite_coefficients_fail_during_training_resolution(self):
        """This test aims to verify that _training_settings independently rejects nonfinite transport coefficients.

        Test ID: TC01i
        Given: A resolved LSNO model and either coefficient equal to NaN or positive or negative infinity.
        When: Resolve the training section directly, without a JSON parser rejecting the number first.
        Expect: ValueError names the nonfinite coefficient.
        Why: The shared section resolver must enforce finite weights for every caller.
        """
        model = self.load(run_config(self.root, family="lsno"))["model"]
        for name in ("alignment_weight", "velocity_weight"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(coefficient=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        _training_settings({name: value}, model)

    def test_positive_weights_require_a_lagrangian_family(self):
        """This test aims to verify that load_experiment_config refuses enabled transport penalties on FNO or SNO.

        Test ID: TC01j
        Given: Either ordinary family explicitly sets one coefficient to 0.1.
        When: Resolve its JSON configuration.
        Expect: ValueError reports that transport penalties require LSNO or LFNO.
        Why: An unsupported auxiliary output must fail before data generation or a training batch.
        """
        for family in ("fno", "sno"):
            for name in ("alignment_weight", "velocity_weight"):
                config = run_config(self.root, family=family)
                config["training"][name] = 0.1
                with self.subTest(family=family, coefficient=name):
                    with self.assertRaisesRegex(ValueError, "LSNO|LFNO|lsno|lfno"):
                        self.load(config)

    def test_enabled_alignment_requires_residual_channel_mapping(self):
        """This test aims to verify that load_experiment_config refuses alignment without an explicit warped-channel selection.

        Test ID: TC01k
        Given: An LSNO or LFNO request sets residual_channels to null and retains default alignment.
        When: Resolve its JSON configuration.
        Expect: ValueError names residual_channels.
        Why: The parser must not guess which input history channels correspond to the target.
        """
        for family in ("lsno", "lfno"):
            config = run_config(self.root, family=family)
            config["model"]["parameters"]["residual_channels"] = None
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "residual_channels"):
                self.load(config)

    def test_velocity_only_allows_no_residual_channel_mapping(self):
        """This test aims to verify that load_experiment_config allows velocity regularization without a residual-field mapping.

        Test ID: TC01l
        Given: Either transport family disables pretraining and sets residual_channels to null and alignment_weight to zero.
        When: Resolve its JSON configuration.
        Expect: The mapping remains None and velocity_weight remains 0.001.
        Why: Penalizing the velocity field does not require selecting an input channel to compare with the target.
        """
        for family in ("lsno", "lfno"):
            config = run_config(self.root, family=family)
            config["model"]["parameters"]["residual_channels"] = None
            config["training"]["alignment_weight"] = 0.0
            config["pretraining"] = {"epochs": 0}
            with self.subTest(family=family):
                resolved = self.load(config)
                self.assertIsNone(resolved["model"]["parameters"]["residual_channels"])
                self.assertEqual(resolved["training"]["velocity_weight"], 0.001)

    def test_portable_config_reloads_resolved_transport_weights(self):
        """This test aims to verify that saved_experiment_config preserves explicit transport coefficients when reloaded.

        Test ID: TC01m
        Given: An LFNO request resolves alignment zero and velocity 0.03.
        When: Save its portable configuration and load that JSON from a new directory.
        Expect: The complete training section remains equal to the original resolved section.
        Why: Moving a saved experiment must not replace an ablation with current default penalties.
        """
        config = run_config(self.root, family="lfno")
        config["training"].update(alignment_weight=0.0, velocity_weight=0.03)
        resolved = self.load(config)
        destination = self.root / "moved"
        destination.mkdir()
        path = write_config(destination, saved_experiment_config(resolved))
        self.assertEqual(load_experiment_config(path)["training"], resolved["training"])

    def test_resolving_defaults_does_not_mutate_shared_training_settings(self):
        """This test aims to verify that _training_settings leaves a shared caller-owned section unchanged.

        Test ID: TC01n
        Given: One training dictionary is reused first for LSNO and then for FNO.
        When: Resolve the dictionary against both already resolved model descriptions.
        Expect: The original dictionary equals its independent copy and FNO receives two zero weights.
        Why: Inserting transport defaults into shared state would contaminate later benchmark models.
        """
        settings = {"optimizer": {"lr": 0.005}}
        before = deepcopy(settings)
        lsno = self.load(run_config(self.root, family="lsno"))["model"]
        fno = self.load(run_config(self.root, family="fno"))["model"]
        _training_settings(settings, lsno)
        ordinary = _training_settings(settings, fno)
        self.assertEqual(settings, before)
        self.assertEqual(ordinary["alignment_weight"], 0.0)
        self.assertEqual(ordinary["velocity_weight"], 0.0)

    def test_checked_in_benchmark_resolves_weights_for_each_model(self):
        """This test aims to verify that expand_benchmark assigns transport weights by model family in the checked-in matrix.

        Test ID: TC01o
        Given: The all-problems benchmark mixes FNO, SNO, LSNO and LFNO with ten-frame histories.
        When: Expand every configured run without generating data or constructing models.
        Expect: Every LSNO/LFNO run records 0.2 and 0.001; every FNO/SNO run records two zeros.
        Why: The shared benchmark training section must produce executable and explicit settings for all families.
        """
        runs = benchmark.expand_benchmark(EXAMPLE)
        self.assertTrue(runs)
        for run in runs:
            family = run["model"]["name"]
            expected = (0.2, 0.001) if family in ("lsno", "lfno") else (0.0, 0.0)
            with self.subTest(output=run["output_dir"]):
                actual = tuple(run["training"][name] for name in (
                    "alignment_weight", "velocity_weight",
                ))
                self.assertEqual(actual, expected)

    def test_benchmark_expansion_does_not_mutate_its_shared_request(self):
        """This test aims to verify that expand_benchmark leaves a caller-owned benchmark request unchanged while resolving model-specific defaults.

        Test ID: TC01p
        Given: read_json returns the same checked-in request dictionary whose training section is shared across all runs.
        When: Expand only its first case with this controlled reader.
        Expect: The original nested request still equals its independent deep copy.
        Why: Expanding one model must not rewrite weights or model parameters used by another model.
        """
        request = json.loads(EXAMPLE.read_text())
        before = deepcopy(request)
        with patch.object(benchmark, "read_json", return_value=request):
            benchmark.expand_benchmark(EXAMPLE, case_index=0)
        self.assertEqual(request, before)


class ConfiguredTransportRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-transport-runs-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.saved = {}
        for family in ("lsno", "lfno"):
            for penalties in ("defaults", "disabled"):
                name = f"{family}-{penalties}"
                config = run_config(cls.root, family=family, output=name)
                if penalties == "disabled":
                    config["training"].update(alignment_weight=0.0, velocity_weight=0.0)
                path = write_config(cls.root, config, name=f"{name}.json")
                output = runner.run_training(path)
                checkpoint = torch.load(
                    output / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False,
                )
                with (output / "metrics" / "metrics.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                cls.saved[family, penalties] = {
                    "output": output, "checkpoint": checkpoint, "rows": rows,
                }

    def test_real_checkpoint_records_resolved_coefficients(self):
        """This test aims to verify that run_training carries configured transport coefficients into real Lightning checkpoints.

        Test ID: TC02a
        Given: LSNO and LFNO each train one CPU epoch with default penalties and again with both weights zero.
        When: Read hyper_parameters and training_configuration from each last checkpoint.
        Expect: Both checkpoint sections contain 0.2/0.001 for defaults and 0/0 for the disabled runs.
        Why: Reloaded models must recover the actual objective that produced their learned parameters.
        """
        for (family, penalties), saved in self.saved.items():
            expected = (0.2, 0.001) if penalties == "defaults" else (0.0, 0.0)
            with self.subTest(family=family, penalties=penalties):
                for section in ("hyper_parameters", "training_configuration"):
                    configuration = saved["checkpoint"][section]
                    actual = tuple(configuration[name] for name in (
                        "alignment_weight", "velocity_weight",
                    ))
                    self.assertEqual(actual, expected)

    def test_real_csv_total_uses_configured_coefficients(self):
        """This test aims to verify that run_training logs the configured weighted objective during real optimization and validation.

        Test ID: TC02b
        Given: Completed LSNO/LFNO runs with default or disabled transport weights and separate raw CSV components.
        When: Compare each observed train_loss and val_loss with task plus the two weighted auxiliary terms.
        Expect: All totals agree within 2e-6 relative tolerance and 1e-7 absolute tolerance for float32 epoch reductions.
        Why: Correct parser output alone would not prove that JSON coefficients reach the actual loss calculation.
        """
        for (family, penalties), saved in self.saved.items():
            alignment, velocity = (0.2, 0.001) if penalties == "defaults" else (0.0, 0.0)
            for stage in ("train", "val"):
                rows = [row for row in saved["rows"] if row.get(f"{stage}_loss", "")]
                with self.subTest(family=family, penalties=penalties, stage=stage):
                    self.assertEqual(len(rows), 1)
                    row = rows[0]
                    expected = (
                        float(row[f"{stage}_task_loss"])
                        + alignment * float(row[f"{stage}_alignment_loss"])
                        + velocity * float(row[f"{stage}_velocity_penalty"])
                    )
                    actual = float(row[f"{stage}_loss"])
                    self.assertAlmostEqual(actual, expected, delta=1e-7 + 2e-6 * abs(expected))

    def test_real_default_runs_evaluate_transport_terms(self):
        """This test aims to verify that default LSNO/LFNO configuration actually evaluates both auxiliary penalties.

        Test ID: TC02c
        Given: Each default-weight model completes two training batches before validation on changing diffusion fields.
        When: Read its validation alignment_loss and velocity_penalty from CSV.
        Expect: Both raw terms are strictly positive for both model families.
        Why: Recording nonzero coefficients must not leave an auxiliary computation disconnected from the real training path.
        """
        for family in ("lsno", "lfno"):
            rows = self.saved[family, "defaults"]["rows"]
            observed = [row for row in rows if row.get("val_loss", "")]
            with self.subTest(family=family):
                self.assertEqual(len(observed), 1)
                self.assertGreater(float(observed[0]["val_alignment_loss"]), 0)
                self.assertGreater(float(observed[0]["val_velocity_penalty"]), 0)

    def test_real_zero_weight_runs_log_zero_auxiliary_terms(self):
        """This test aims to verify that explicit zero JSON coefficients disable the auxiliary terms in real LSNO/LFNO runs.

        Test ID: TC02d
        Given: Each transport family completes a CPU epoch with both configured weights zero.
        When: Read observed train and validation component columns from CSV.
        Expect: All alignment_loss and velocity_penalty entries are exactly zero.
        Why: A requested transport-loss ablation must not compute or report enabled auxiliary penalties.
        """
        for family in ("lsno", "lfno"):
            for stage in ("train", "val"):
                rows = self.saved[family, "disabled"]["rows"]
                observed = [row for row in rows if row.get(f"{stage}_loss", "")]
                with self.subTest(family=family, stage=stage):
                    self.assertEqual(len(observed), 1)
                    for term in ("alignment_loss", "velocity_penalty"):
                        self.assertEqual(float(observed[0][f"{stage}_{term}"]), 0.0)

    def test_real_run_metadata_preserves_resolved_weights(self):
        """This test aims to verify that run_training records resolved transport weights in its portable experiment artifacts.

        Test ID: TC02e
        Given: Completed default and disabled LSNO/LFNO experiments.
        When: Read config.json, request.json and run.json from each output directory.
        Expect: Every artifact's training section records the same requested coefficient pair.
        Why: Reproducibility requires the objective settings alongside the data and model rather than only inside a checkpoint.
        """
        for (family, penalties), saved in self.saved.items():
            expected = (0.2, 0.001) if penalties == "defaults" else (0.0, 0.0)
            for filename in ("config.json", "request.json", "run.json"):
                document = json.loads((saved["output"] / filename).read_text())
                if filename == "run.json":
                    document = document["configuration"]
                actual = tuple(document["training"][name] for name in (
                    "alignment_weight", "velocity_weight",
                ))
                with self.subTest(family=family, penalties=penalties, artifact=filename):
                    self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
