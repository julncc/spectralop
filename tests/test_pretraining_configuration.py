"""Verify explicit transport-only epoch budgets and history-ten examples."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training.configuration import (
    _pretraining_settings, load_experiment_config, saved_experiment_config,
)
from spectralop.training import benchmark
from test_experiment_run import run_config, write_config


class PretrainingConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="spectralop-pretraining-config-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def load(self, values):
        return load_experiment_config(write_config(self.root, values))

    def test_lagrangian_default_is_one_tenth_of_joint_epochs(self):
        """This test aims to verify that load_experiment_config assigns additional transport epochs from the joint budget.

        Test ID: PC01a
        Given: LSNO and LFNO each request 100 joint epochs without a pretraining section.
        When: Resolve each experiment configuration.
        Expect: pretraining.epochs is ten and trainer.max_epochs remains 100.
        Why: The warmup must add training time instead of silently consuming the joint-training budget.
        """
        for family in ("lsno", "lfno"):
            values = run_config(self.root, family=family)
            values["trainer"]["max_epochs"] = 100
            with self.subTest(family=family):
                resolved = self.load(values)
                self.assertEqual(resolved["pretraining"], {"epochs": 10})
                self.assertEqual(resolved["trainer"]["max_epochs"], 100)

    def test_default_epoch_count_rounds_down_with_minimum_one(self):
        """This test aims to verify that load_experiment_config rounds the default warmup budget down with a minimum of one.

        Test ID: PC01b
        Given: LFNO joint budgets of one, nine, nineteen and twenty epochs.
        When: Resolve each request without an explicit pretraining budget.
        Expect: Pretraining budgets are one, one, one and two respectively.
        Why: Small experiments still need a warmup while fractional epochs cannot be executed.
        """
        for epochs, expected in ((1, 1), (9, 1), (19, 1), (20, 2)):
            values = run_config(self.root, family="lfno")
            values["trainer"]["max_epochs"] = epochs
            with self.subTest(epochs=epochs):
                self.assertEqual(self.load(values)["pretraining"]["epochs"], expected)

    def test_nonlagrangian_default_disables_pretraining(self):
        """This test aims to verify that load_experiment_config skips transport warmup for ordinary spectral models.

        Test ID: PC01c
        Given: FNO and SNO requests omit the pretraining section.
        When: Resolve each experiment.
        Expect: pretraining.epochs is zero.
        Why: Networks without a transport predictor cannot execute a transport-only stage.
        """
        for family in ("fno", "sno"):
            with self.subTest(family=family):
                self.assertEqual(self.load(run_config(self.root, family=family))["pretraining"], {"epochs": 0})

    def test_explicit_epoch_count_overrides_default(self):
        """This test aims to verify that load_experiment_config preserves a requested warmup length including zero.

        Test ID: PC01d
        Given: LSNO requests pretraining.epochs equal to zero or seven with 100 joint epochs.
        When: Resolve both configurations.
        Expect: Each explicit value remains unchanged.
        Why: Zero is an intentional ablation and a positive override must not be replaced by a default.
        """
        for epochs in (0, 7):
            values = run_config(self.root, family="lsno")
            values["trainer"]["max_epochs"] = 100
            values["pretraining"] = {"epochs": epochs}
            with self.subTest(epochs=epochs):
                self.assertEqual(self.load(values)["pretraining"], {"epochs": epochs})

    def test_epoch_count_requires_a_python_integer(self):
        """This test aims to verify that _pretraining_settings rejects noninteger warmup lengths.

        Test ID: PC01e
        Given: A resolved LFNO model and epochs true, false, 1.0, a numeric string, null or a NumPy integer.
        When: Resolve each pretraining section directly.
        Expect: TypeError names pretraining.epochs.
        Why: Coercion must not turn flags, fractions or external scalar types into training duration.
        """
        resolved = self.load(run_config(self.root, family="lfno"))
        for value in (True, False, 1.0, "1", None, np.int64(1)):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "pretraining.epochs"):
                _pretraining_settings({"epochs": value}, resolved["model"], resolved["trainer"])

    def test_negative_epoch_count_is_rejected(self):
        """This test aims to verify that load_experiment_config refuses a negative warmup duration.

        Test ID: PC01f
        Given: An LFNO request declares pretraining.epochs=-1.
        When: Resolve the JSON request.
        Expect: ValueError names pretraining.epochs.
        Why: A negative duration must not silently disable a requested training stage.
        """
        values = run_config(self.root, family="lfno")
        values["pretraining"] = {"epochs": -1}
        with self.assertRaisesRegex(ValueError, "pretraining.epochs"):
            self.load(values)

    def test_positive_budget_requires_a_lagrangian_model(self):
        """This test aims to verify that load_experiment_config refuses enabled transport warmup on FNO or SNO.

        Test ID: PC01g
        Given: Either ordinary spectral family explicitly requests one pretraining epoch.
        When: Resolve its configuration.
        Expect: ValueError states that pretraining.epochs requires lsno or lfno.
        Why: Unsupported stages must fail before expensive generation or model allocation.
        """
        for family in ("fno", "sno"):
            values = run_config(self.root, family=family)
            values["pretraining"] = {"epochs": 1}
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "pretraining.epochs requires model.name"):
                self.load(values)

    def test_enabled_pretraining_requires_residual_mapping(self):
        """This test aims to verify that load_experiment_config requires an explicit target-channel mapping for transport warmup.

        Test ID: PC01h
        Given: LSNO or LFNO disables joint alignment and sets residual_channels to null.
        When: Resolve its default enabled pretraining stage.
        Expect: ValueError identifies pretraining.epochs and residual_channels.
        Why: The transport-only target cannot be inferred safely from history channel counts.
        """
        for family in ("lsno", "lfno"):
            values = run_config(self.root, family=family)
            values["training"]["alignment_weight"] = 0
            values["model"]["parameters"]["residual_channels"] = None
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "pretraining.epochs.*residual_channels"):
                self.load(values)

    def test_unknown_pretraining_keys_are_rejected(self):
        """This test aims to verify that load_experiment_config rejects undeclared warmup settings.

        Test ID: PC01i
        Given: The pretraining object adds lr, loss, velocity_weight, optimizer or a misspelled epohs key.
        When: Resolve each otherwise valid LSNO request.
        Expect: ValueError names the unknown pretraining setting.
        Why: Learning rate, task loss and velocity weight must have one authoritative training declaration.
        """
        for key in ("lr", "loss", "velocity_weight", "optimizer", "epohs"):
            values = run_config(self.root, family="lsno")
            values["pretraining"] = {key: 1}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "unknown pretraining settings"):
                self.load(values)

    def test_pretraining_section_requires_an_object(self):
        """This test aims to verify that load_experiment_config rejects nonobject pretraining declarations.

        Test ID: PC01j
        Given: The pretraining section is null, a list, a number or a boolean.
        When: Resolve each JSON request.
        Expect: TypeError names the pretraining object contract.
        Why: A malformed section must not be silently interpreted as disabled or default pretraining.
        """
        for value in (None, [], 1, True):
            values = run_config(self.root, family="lsno")
            values["pretraining"] = value
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "pretraining must be a JSON object"):
                self.load(values)

    def test_pretraining_resolution_does_not_mutate_caller(self):
        """This test aims to verify that _pretraining_settings owns its resolved epoch declaration.

        Test ID: PC01k
        Given: A caller-owned empty pretraining dictionary and a resolved LSNO request.
        When: Resolve the dictionary and then change the returned epoch count.
        Expect: The original caller dictionary remains empty.
        Why: Defaults for one benchmark model must not leak through shared configuration containers.
        """
        resolved = self.load(run_config(self.root, family="lsno"))
        values = {}
        before = deepcopy(values)
        result = _pretraining_settings(values, resolved["model"], resolved["trainer"])
        result["epochs"] = 99
        self.assertEqual(values, before)

    def test_saved_config_preserves_explicit_pretraining_budget(self):
        """This test aims to verify that saved_experiment_config retains the resolved warmup budget after relocation.

        Test ID: PC01l
        Given: An LFNO request resolves seven pretraining epochs.
        When: Save its portable configuration into another directory and reload it.
        Expect: The pretraining section still contains exactly epochs seven.
        Why: Replaying an artifact must not substitute a future default training duration.
        """
        values = run_config(self.root, family="lfno")
        values["pretraining"] = {"epochs": 7}
        resolved = self.load(values)
        destination = self.root / "moved"
        destination.mkdir()
        path = write_config(destination, saved_experiment_config(resolved))
        self.assertEqual(load_experiment_config(path)["pretraining"], {"epochs": 7})

    def test_diffusion_example_has_a_complete_ten_frame_pair(self):
        """This test aims to verify that the checked-in diffusion example consistently requests a ten-frame history.

        Test ID: PC01m
        Given: The example declares a scalar generated trajectory and an FNO input shape.
        When: Resolve the example configuration and inspect its generation and model dimensions.
        Expect: History and input channels are ten, the target has one channel, and twelve frames leave two complete pairs per trajectory.
        Why: Changing a history default must not leave the runnable example with incompatible channels or no target frame.
        """
        path = Path(__file__).resolve().parents[1] / "examples" / "diffusion_fno.json"
        resolved = load_experiment_config(path)
        self.assertEqual(resolved["data"]["history"], 10)
        self.assertEqual(resolved["model"]["parameters"]["in_channels"], 10)
        self.assertEqual(resolved["model"]["parameters"]["out_channels"], 1)
        self.assertEqual(resolved["data"]["generate"]["source"]["parameters"]["T"], 12)

    def test_unet_enhancements_keep_transport_pretraining_enabled(self):
        """This test aims to verify that load_experiment_config retains transport warmup for U-Net enhanced Lagrangian models.

        Test ID: PC01n
        Given: LSNO and LFNO each request either a u or iu enhancement and 100 joint epochs.
        When: Resolve each model request without an explicit pretraining section.
        Expect: All four models receive ten pretraining epochs.
        Why: Enhancing the correction core must not remove the separate transport predictor's warmup.
        """
        for family in ("lsno", "lfno"):
            for variant in ("u", "iu"):
                values = run_config(self.root, family=family, unet={"variant": variant})
                values["trainer"]["max_epochs"] = 100
                with self.subTest(family=family, variant=variant):
                    self.assertEqual(self.load(values)["pretraining"], {"epochs": 10})

    def test_benchmark_resolves_pretraining_by_model_family(self):
        """This test aims to verify that expand_benchmark resolves the declared warmup defaults for each model family.

        Test ID: PC01o
        Given: The checked-in benchmark has an empty pretraining section, four model families and 500 joint epochs.
        When: Expand its first scientific case without constructing models or data.
        Expect: Every LSNO/LFNO run has fifty pretraining epochs and every FNO/SNO run has zero.
        Why: A shared campaign setting must not apply an unsupported transport stage to ordinary spectral models.
        """
        path = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"
        runs = benchmark.expand_benchmark(path, case_index=0)
        self.assertTrue(runs)
        for run in runs:
            family = run["model"]["name"]
            expected = 50 if family in ("lsno", "lfno") else 0
            with self.subTest(model=family, fold=run["data"]["fold"]):
                self.assertEqual(run["pretraining"], {"epochs": expected})


if __name__ == "__main__":
    unittest.main()
