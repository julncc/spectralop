"""Verify strict experiment requests independently of generation and training."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training.configuration import load_experiment_config, saved_experiment_config
from spectralop.training import trajectory_data


def configuration():
    """Declare a minimal request without accessing data or creating a model."""
    return {
        "version": 1,
        "seed": 17,
        "output_dir": "runs/one",
        "data": {
            "path": "prepared",
            "fold": 0,
            "field": "state",
            "history": 1,
        },
        "model": {
            "name": "fno",
            "parameters": {
                "in_channels": 2,
                "out_channels": 2,
                "hidden_channels": 4,
                "n_modes": [2, 2],
            },
        },
        "trainer": {"max_epochs": 2},
    }


def generation_request():
    """Supply structural source and holdout declarations, without generation."""
    return {
        "source": {
            "source_id": "example",
            "provider": "datum",
            "problem": "controlled_diffusion",
            "n_records": 8,
            "generation_seed": 13,
            "parameters": None,
        },
        "split": {
            "policy": "repeated_holdout",
            "n_repeats": 2,
            "n_val_groups": 2,
            "n_test_groups": 1,
            "test_policy": "fixed",
            "seed": 23,
        },
    }


def set_option(config, names, value):
    """Set one explicit nested test option while retaining the valid control."""
    parent = config
    for name in names[:-1]:
        parent = parent.setdefault(name, {})
    parent[names[-1]] = value


class ExperimentConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="spectralop-config-test-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "request.json"

    def load(self, config):
        self.path.write_text(json.dumps(config), encoding="utf-8")
        return load_experiment_config(self.path)

    def test_resolves_declared_defaults(self):
        """This test aims to verify that load_experiment_config fills explicit run defaults.

        Test ID: EX01a
        Given: A two-channel FNO request omitting optional training and loader settings.
        When: Read its JSON configuration.
        Expect: One-step MSE, no horizon, checkpointing enabled, zero transport weights, AdamW settings, batch size four, CPU, one device and no early stop.
        Why: Replaying a resolved request must not depend on hidden Trainer defaults.
        """
        result = self.load(configuration())
        self.assertEqual(
            result["training"],
            {
                "loss": "mse",
                "mode": "one_step", "horizon": None, "checkpoint_steps": True,
                "validation_mode": "one_step", "validation_horizon": None,
                "optimizer": {
                    "name": "adamw", "lr": 0.001, "weight_decay": 0.0,
                    "decay_policy": "selective",
                },
                "alignment_weight": 0.0,
                "velocity_weight": 0.0,
            },
        )
        self.assertEqual(result["loader"], {"batch_size": 4, "num_workers": 0})
        self.assertEqual(
            result["trainer"],
            {
                "max_epochs": 2,
                "accelerator": "cpu",
                "devices": 1,
                "num_nodes": 1,
                "lightning_launcher": False,
                "deterministic": False,
                "accumulate_grad_batches": 1,
                "gradient_clip_val": 0.0,
            },
        )
        self.assertIsNone(result["early_stopping"])
        self.assertIsNone(result["data"]["generate"])
        self.assertIsNone(result["model"]["unet"])
        self.assertEqual(result["model"]["parameters"]["n_layers"], 4)

    def test_paths_resolve_against_configuration_directory(self):
        """This test aims to verify that load_experiment_config anchors paths to its file.

        Test ID: EX01b
        Given: Relative prepared/run paths in a temporary JSON file outside the cwd.
        When: Read relative and then absolute path declarations.
        Expect: Both identify the same absolute locations beside that JSON file.
        Why: Launching a run from another directory must not change its artifacts.
        """
        config = configuration()
        result = self.load(config)
        expected_output = str(self.directory / "runs" / "one")
        expected_data = str(self.directory / "prepared")
        self.assertEqual(result["output_dir"], expected_output)
        self.assertEqual(result["data"]["path"], expected_data)
        config["output_dir"] = expected_output
        config["data"]["path"] = expected_data
        self.assertEqual(self.load(config), result)

    def test_schema_version_requires_integer_one(self):
        """This test aims to verify that load_experiment_config accepts only schema integer 1.

        Test ID: EX01c
        Given: Version True, 1.0, "1", zero or two in otherwise valid JSON.
        When: Read each request.
        Expect: ValueError identifying the experiment version.
        Why: Similar-looking values must not silently select a different schema.
        """
        for value in (True, 1.0, "1", 0, 2):
            config = configuration()
            config["version"] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "version"
            ):
                self.load(config)

    def test_unknown_settings_are_rejected_in_every_section(self):
        """This test aims to verify that load_experiment_config rejects unrecognized settings.

        Test ID: EX01d
        Given: An invented spelling in each declared non-model configuration section.
        When: Read each otherwise valid request.
        Expect: ValueError naming the unknown setting.
        Why: Typographical errors must not leave the requested behavior unapplied.
        """
        sections = (
            (),
            ("data",),
            ("model",),
            ("training",),
            ("training", "optimizer"),
            ("loader",),
            ("trainer",),
            ("early_stopping",),
            ("data", "generate"),
            ("data", "generate", "source"),
        )
        for section in sections:
            config = configuration()
            config["early_stopping"] = {"patience": 2}
            config["data"]["generate"] = generation_request()
            set_option(config, (*section, "invented_option"), 1)
            with self.subTest(section=section), self.assertRaisesRegex(
                ValueError, "invented_option"
            ):
                self.load(config)

    def test_required_settings_cannot_be_omitted(self):
        """This test aims to verify that load_experiment_config rejects missing required declarations.

        Test ID: EX01e
        Given: Requests lacking seed, data.field, model name or max_epochs.
        When: Read each request.
        Expect: ValueError identifying the missing key.
        Why: Scientific selections and training duration must be explicitly declared.
        """
        for section, name in (
            (None, "seed"),
            ("data", "field"),
            ("model", "name"),
            ("trainer", "max_epochs"),
        ):
            config = configuration()
            del (config if section is None else config[section])[name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.load(config)

    def test_configuration_sections_require_objects(self):
        """This test aims to verify that load_experiment_config rejects non-object sections.

        Test ID: EX01f
        Given: A list replacing the root, data, model, training, loader or trainer object.
        When: Read each request.
        Expect: TypeError identifying the JSON-object requirement.
        Why: Ordered sequences cannot provide named configuration contracts.
        """
        for section in (None, "data", "model", "training", "loader", "trainer"):
            config = configuration()
            if section is None:
                config = []
            else:
                config[section] = []
            with self.subTest(section=section), self.assertRaisesRegex(
                TypeError, "JSON object"
            ):
                self.load(config)

    def test_duplicate_json_keys_are_rejected(self):
        """This test aims to verify that load_experiment_config rejects duplicate JSON keys.

        Test ID: EX01g
        Given: A request containing seed twice with values 17 and 99.
        When: Read the literal JSON text.
        Expect: ValueError naming duplicate key seed.
        Why: A parser must not silently discard the first experiment declaration.
        """
        text = json.dumps(configuration()).replace(
            '"seed": 17', '"seed": 17, "seed": 99'
        )
        self.path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key 'seed'"):
            load_experiment_config(self.path)

    def test_nonfinite_json_numbers_are_rejected(self):
        """This test aims to verify that load_experiment_config rejects nonfinite JSON numbers.

        Test ID: EX01h
        Given: NaN, Infinity, -Infinity or overflowing exponent 1e999 as optimizer.lr.
        When: Read each literal JSON number.
        Expect: ValueError before model construction or training.
        Why: JSON extension tokens and exponent overflow must obey the same finite contract.
        """
        config = configuration()
        config["training"] = {"optimizer": {"lr": "TOKEN"}}
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            self.path.write_text(
                json.dumps(config).replace('"TOKEN"', token), encoding="utf-8"
            )
            with self.subTest(token=token), self.assertRaises(ValueError):
                load_experiment_config(self.path)

    def test_seed_requires_an_integer(self):
        """This test aims to verify that load_experiment_config rejects noninteger run seeds.

        Test ID: EX01i
        Given: Run seed True, 1.5 or "17".
        When: Read each request.
        Expect: TypeError naming seed.
        Why: RNG identity must not be inferred by coercing booleans or strings.
        """
        for value in (True, 1.5, "17"):
            config = configuration()
            config["seed"] = value
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "seed"):
                self.load(config)

    def test_seed_stays_within_lightning_range(self):
        """This test aims to verify that load_experiment_config bounds the run seed.

        Test ID: EX01j
        Given: Run seeds -1 and 2**32, alongside boundary control 2**32-1.
        When: Read the configurations.
        Expect: The two out-of-range seeds fail and the upper valid seed is preserved.
        Why: Lightning must not replace an unsupported requested seed with another value.
        """
        for value in (-1, 2**32):
            config = configuration()
            config["seed"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "seed"):
                self.load(config)
        config["seed"] = 2**32 - 1
        self.assertEqual(self.load(config)["seed"], 2**32 - 1)

    def test_fold_requires_an_integer(self):
        """This test aims to verify that load_experiment_config rejects noninteger fold indices.

        Test ID: EX01k
        Given: data.fold is True, 1.5 or "1".
        When: Read each configuration.
        Expect: TypeError naming data.fold.
        Why: Coercing a boolean or fractional value must not select another saved fold.
        """
        for value in (True, 1.5, "1"):
            config = configuration()
            config["data"]["fold"] = value
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "data.fold"):
                self.load(config)

    def test_field_name_must_be_explicit(self):
        """This test aims to verify that load_experiment_config requires a named scientific field.

        Test ID: EX01m
        Given: Empty, whitespace-only or numeric data.field declarations.
        When: Read each request.
        Expect: ValueError naming data.field.
        Why: The consumer must not choose an arbitrary field from a record.
        """
        for value in ("", "  ", 1):
            config = configuration()
            config["data"]["field"] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "data.field"
            ):
                self.load(config)

    def test_distinct_source_and_output_paths_cannot_be_nested(self):
        """This test aims to verify that load_experiment_config rejects nested import and experiment directories.

        Test ID: EX01n
        Given: An experiment inside its import source or an import source inside the experiment.
        When: Read each request.
        Expect: ValueError describing overlap.
        Why: Importing nested trees could recursively copy outputs or overwrite the source.
        """
        for output, prepared in (
            ("data/run", "data"),
            ("run", "run/data"),
        ):
            config = configuration()
            config["output_dir"], config["data"]["path"] = output, prepared
            with self.subTest(output=output, prepared=prepared), self.assertRaisesRegex(
                ValueError, "overlap"
            ):
                self.load(config)

    def test_paths_require_nonblank_strings(self):
        """This test aims to verify that load_experiment_config rejects ambiguous path values.

        Test ID: EX01o
        Given: output_dir or data.path is whitespace, empty or numeric.
        When: Read each request.
        Expect: ValueError naming the path-string requirement.
        Why: Missing paths must not resolve silently to the configuration directory.
        """
        for names in (("output_dir",), ("data", "path")):
            for value in ("", "  ", 1):
                config = configuration()
                set_option(config, names, value)
                with self.subTest(names=names, value=value), self.assertRaisesRegex(
                    ValueError, "path string"
                ):
                    self.load(config)

    def test_factory_parameter_names_follow_public_builders(self):
        """This test aims to verify that load_experiment_config preserves public factory arguments.

        Test ID: EX01p
        Given: FNO, SNO, LSNO and LFNO requests with their own spectral/grid arguments.
        When: Resolve model parameters and the IU-Net wrapper's public options.
        Expect: Explicit parameters survive and omitted builder/wrapper defaults are recorded.
        Why: Configuration must use the same names and meanings as direct model construction.
        """
        variants = {
            "fno": {"n_modes": [2, 4]},
            "sno": {"size": [8, 8], "shears": [1]},
            "lsno": {"size": [8, 8], "shears": [1], "residual_channels": [0, 1]},
            "lfno": {"size": [8, 8], "n_modes": [2, 4], "residual_channels": [0, 1]},
        }
        for name, options in variants.items():
            config = configuration()
            parameters = {
                "in_channels": 2,
                "out_channels": 2,
                "hidden_channels": 4,
                "n_layers": 1,
                **options,
            }
            config["model"] = {
                "name": name,
                "parameters": parameters,
                "unet": {"variant": "iu", "iterations": 3, "delta": 0.2},
            }
            with self.subTest(name=name):
                result = self.load(config)["model"]
                for key, value in parameters.items():
                    self.assertEqual(result["parameters"][key], value)
                self.assertEqual(
                    result["unet"],
                    {
                        "variant": "iu",
                        "unet_channels": None,
                        "unet_levels": 2,
                        "iterations": 3,
                        "delta": 0.2,
                    },
                )

    def test_unknown_factory_parameter_names_fail(self):
        """This test aims to verify that load_experiment_config rejects invented factory arguments.

        Test ID: EX01q
        Given: modes replacing no public option in the model or wrapper arguments.
        When: Resolve either factory signature.
        Expect: ValueError naming modes.
        Why: Arbitrary keyword forwarding must not bypass the public model contract.
        """
        for section in ("parameters", "unet"):
            config = configuration()
            config["model"].setdefault(section, {})["modes"] = [2, 2]
            with self.subTest(section=section), self.assertRaisesRegex(
                ValueError, "modes"
            ):
                self.load(config)

    def test_required_factory_arguments_are_not_inferred(self):
        """This test aims to verify that load_experiment_config requires public model arguments.

        Test ID: EX01r
        Given: An FNO request without in_channels or n_modes.
        When: Resolve its builder signature.
        Expect: ValueError naming the omitted argument.
        Why: Channel counts and spectral budgets must not be guessed from future data.
        """
        for name in ("in_channels", "n_modes"):
            config = configuration()
            del config["model"]["parameters"][name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.load(config)

    def test_unknown_model_family_is_rejected(self):
        """This test aims to verify that load_experiment_config rejects unsupported model families.

        Test ID: EX01s
        Given: model.name is FNO, unknown or an import-style dotted path.
        When: Read each request.
        Expect: ValueError naming the supported model names.
        Why: Selecting a model must not execute arbitrary Python or hide spelling errors.
        """
        for name in ("FNO", "unknown", "custom.module.factory"):
            config = configuration()
            config["model"]["name"] = name
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "model.name"
            ):
                self.load(config)

    def test_training_loss_must_be_supported(self):
        """This test aims to verify that load_experiment_config rejects unsupported objectives.

        Test ID: EX01t
        Given: training.loss is relative, MSE or None.
        When: Read each request.
        Expect: ValueError naming training.loss.
        Why: A requested objective must never silently fall back to mean squared error.
        """
        for value in ("relative", "MSE", None):
            config = configuration()
            config["training"] = {"loss": value}
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "training.loss"
            ):
                self.load(config)

    def test_scalar_optimization_settings_require_real_numbers(self):
        """This test aims to verify that load_experiment_config rejects coerced optimization scalars.

        Test ID: EX01u
        Given: Learning rate, weight decay, clipping or stopping delta is True or "0.1".
        When: Read each request.
        Expect: TypeError identifying the changed setting.
        Why: Numeric policy must be explicit rather than inferred from strings or booleans.
        """
        options = (
            ("training", "optimizer", "lr"),
            ("training", "optimizer", "weight_decay"),
            ("trainer", "gradient_clip_val"),
            ("early_stopping", "min_delta"),
        )
        for names in options:
            for value in (True, "0.1"):
                config = configuration()
                config["early_stopping"] = {"patience": 2}
                set_option(config, names, value)
                with self.subTest(names=names, value=value), self.assertRaisesRegex(
                    TypeError, names[-1]
                ):
                    self.load(config)

    def test_learning_rate_must_be_positive(self):
        """This test aims to verify that load_experiment_config requires a positive learning rate.

        Test ID: EX01v
        Given: training.optimizer.lr is zero or -0.1.
        When: Read each request.
        Expect: ValueError naming lr.
        Why: A disabled or negative update scale is outside this runner's optimizer contract.
        """
        for value in (0, -0.1):
            config = configuration()
            config["training"] = {"optimizer": {"lr": value}}
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "lr"
            ):
                self.load(config)

    def test_nonnegative_optimization_scalars_reject_negative_values(self):
        """This test aims to verify that load_experiment_config bounds nonnegative optimization scalars.

        Test ID: EX01w
        Given: Weight decay, gradient clipping or stopping delta is -0.1.
        When: Read each request.
        Expect: ValueError naming the changed setting.
        Why: Negative regularization and stopping thresholds would change their declared meanings.
        """
        for names in (
            ("training", "optimizer", "weight_decay"),
            ("trainer", "gradient_clip_val"),
            ("early_stopping", "min_delta"),
        ):
            config = configuration()
            config["early_stopping"] = {"patience": 2}
            set_option(config, names, -0.1)
            with self.subTest(names=names), self.assertRaisesRegex(
                ValueError, names[-1]
            ):
                self.load(config)

    def test_execution_counts_require_integers(self):
        """This test aims to verify that load_experiment_config rejects noninteger execution counts.

        Test ID: EX01x
        Given: Batch, epoch, device, accumulation, worker or patience counts are True, 1.5 or "2".
        When: Read each request.
        Expect: TypeError naming the changed count.
        Why: The runner must not infer execution capacity from fractional values, booleans or strings.
        """
        names_list = (
            ("loader", "batch_size"),
            ("trainer", "max_epochs"),
            ("trainer", "devices"),
            ("trainer", "accumulate_grad_batches"),
            ("data", "generate", "workers"),
            ("loader", "num_workers"),
            ("early_stopping", "patience"),
        )
        for names in names_list:
            for value in (True, 1.5, "2"):
                config = configuration()
                config["data"]["generate"] = generation_request()
                set_option(config, names, value)
                with self.subTest(names=names, value=value), self.assertRaisesRegex(
                    TypeError, names[-1]
                ):
                    self.load(config)

    def test_zero_permitted_execution_counts_reject_negative_values(self):
        """This test aims to verify that load_experiment_config bounds worker and patience counts.

        Test ID: EX01y
        Given: num_workers or early-stopping patience is -1, with zero as a valid control.
        When: Read each request.
        Expect: Negative counts fail and zero is retained.
        Why: Synchronous loading and immediate stopping are valid explicit choices.
        """
        for names in (("loader", "num_workers"), ("early_stopping", "patience")):
            config = configuration()
            set_option(config, names, -1)
            with self.subTest(names=names), self.assertRaisesRegex(
                ValueError, names[-1]
            ):
                self.load(config)
            set_option(config, names, 0)
            self.assertEqual(self.load(config)[names[0]][names[1]], 0)

    def test_accelerator_must_be_explicit_cpu_or_gpu(self):
        """This test aims to verify that load_experiment_config rejects other accelerator policies.

        Test ID: EX01z
        Given: trainer.accelerator is auto, mps or None.
        When: Read each request.
        Expect: ValueError naming trainer.accelerator.
        Why: Hardware inference would weaken the runner's explicit device contract.
        """
        for value in ("auto", "mps", None):
            config = configuration()
            config["trainer"]["accelerator"] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "accelerator"
            ):
                self.load(config)

    def test_repeated_holdout_request_is_normalized_without_resampling(self):
        """This test aims to verify that load_experiment_config normalizes saved generation declarations.

        Test ID: EX01aa
        Given: A fixed repeated holdout, omitted workers and source parameters None.
        When: Resolve the JSON while generation raises if invoked.
        Expect: Unchanged explicit split roles policy, parameters {}, and workers one.
        Why: Parsing must record defaults without generating arrays or redrawing membership.
        """
        config = configuration()
        config["data"]["generate"] = generation_request()
        expected = copy.deepcopy(config["data"]["generate"])
        expected["source"]["parameters"] = {}
        expected["workers"] = 1
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("generation during parsing"),
        ):
            result = self.load(config)
        self.assertEqual(result["data"]["generate"], expected)

    def test_generated_provider_must_be_datum(self):
        """This test aims to verify that load_experiment_config rejects unsupported generation providers.

        Test ID: EX01ab
        Given: An otherwise valid source declares provider external.
        When: Resolve the generation request.
        Expect: ValueError requiring provider datum.
        Why: This runner only composes the implemented Datum preparation operation.
        """
        config = configuration()
        config["data"]["generate"] = generation_request()
        config["data"]["generate"]["source"]["provider"] = "external"
        with self.assertRaisesRegex(ValueError, "provider"):
            self.load(config)

    def test_generated_split_policy_must_be_supported(self):
        """This test aims to verify that load_experiment_config rejects unsupported split policies.

        Test ID: EX01ac
        Given: Generation requests a random_frames policy.
        When: Resolve the split declaration.
        Expect: ValueError naming the two supported whole-group policies.
        Why: A misspelled policy must not silently weaken scientific group ownership.
        """
        config = configuration()
        config["data"]["generate"] = generation_request()
        config["data"]["generate"]["split"]["policy"] = "random_frames"
        with self.assertRaisesRegex(ValueError, "split.policy"):
            self.load(config)

    def test_fold_must_be_nonnegative(self):
        """This test aims to verify that load_experiment_config rejects negative fold indices.

        Test ID: EX01ad
        Given: data.fold is -1.
        When: Read the otherwise valid request.
        Expect: ValueError naming data.fold.
        Why: Python's reverse indexing must not silently select a different saved fold.
        """
        config = configuration()
        config["data"]["fold"] = -1
        with self.assertRaisesRegex(ValueError, "data.fold"):
            self.load(config)

    def test_positive_execution_counts_reject_zero_and_negative_values(self):
        """This test aims to verify that load_experiment_config bounds positive execution counts.

        Test ID: EX01ae
        Given: Batch size, epochs, devices, accumulation or generation workers is zero or -1.
        When: Read each otherwise valid request.
        Expect: ValueError naming the changed count.
        Why: Required execution resources cannot be empty or negatively sized.
        """
        options = (
            ("loader", "batch_size"),
            ("trainer", "max_epochs"),
            ("trainer", "devices"),
            ("trainer", "accumulate_grad_batches"),
            ("data", "generate", "workers"),
        )
        for names in options:
            for value in (0, -1):
                config = configuration()
                config["data"]["generate"] = generation_request()
                set_option(config, names, value)
                with self.subTest(names=names, value=value), self.assertRaisesRegex(
                    ValueError, names[-1]
                ):
                    self.load(config)

    def test_history_defaults_to_ten_input_frames(self):
        """This test aims to verify that load_experiment_config defaults history to ten frames.

        Test ID: EX01af
        Given: A data request with path, fold and field, omitting history.
        When: Resolve its JSON configuration.
        Expect: data.history equals ten.
        Why: The default request must explicitly record its temporal context for replay.
        """
        config = configuration()
        del config["data"]["history"]
        self.assertEqual(self.load(config)["data"]["history"], 10)

    def test_history_preserves_the_requested_input_frame_count(self):
        """This test aims to verify that load_experiment_config preserves the requested history.

        Test ID: EX01ag
        Given: data.history is three.
        When: Resolve the request without reading its trajectories.
        Expect: data.history equals three.
        Why: A three-frame input window must not be interpreted as three preceding frames plus one.
        """
        config = configuration()
        config["data"]["history"] = 3
        self.assertEqual(self.load(config)["data"]["history"], 3)

    def test_history_requires_an_integer(self):
        """This test aims to verify that load_experiment_config rejects noninteger history counts.

        Test ID: EX01ah
        Given: data.history is True, False, 1.0, 1.5, "3" or null.
        When: Read each otherwise valid request.
        Expect: TypeError naming data.history.
        Why: Booleans, floats and strings must not silently change how many input frames are used.
        """
        for value in (True, False, 1.0, 1.5, "3", None):
            config = configuration()
            config["data"]["history"] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                TypeError, "data.history"
            ):
                self.load(config)

    def test_history_must_be_positive(self):
        """This test aims to verify that load_experiment_config rejects empty or negative histories.

        Test ID: EX01ai
        Given: data.history is zero or -1.
        When: Read each otherwise valid request.
        Expect: ValueError naming data.history.
        Why: Every next-frame prediction must receive at least one observed input frame.
        """
        for value in (0, -1):
            config = configuration()
            config["data"]["history"] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "data.history"
            ):
                self.load(config)

    def test_fixed_frame_settings_are_not_accepted(self):
        """This test aims to verify that load_experiment_config rejects obsolete fixed-frame settings.

        Test ID: EX01aj
        Given: A data request adds input_frame or target_frame to its history declaration.
        When: Read each request.
        Expect: ValueError identifying the unknown fixed-frame key.
        Why: All adjacent windows must be selected without a second conflicting frame-selection API.
        """
        for name in ("input_frame", "target_frame"):
            config = configuration()
            config["data"][name] = 1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.load(config)

    def test_omitted_data_path_uses_the_experiment_root(self):
        """This test aims to verify that load_experiment_config defaults data.path to output_dir.

        Test ID: EX01ak
        Given: A generation request with output_dir runs/one and no data.path.
        When: Resolve the JSON configuration.
        Expect: The resolved data.path equals the absolute experiment directory.
        Why: Generated experiments should not require a separate storage destination.
        """
        config = configuration()
        del config["data"]["path"]
        config["data"]["generate"] = generation_request()
        resolved = self.load(config)
        self.assertEqual(resolved["data"]["path"], resolved["output_dir"])

    def test_saved_configuration_resolves_inside_its_current_folder(self):
        """This test aims to verify that load_experiment_config resolves portable settings within a moved experiment.

        Test ID: EX01al
        Given: Resolved settings converted with saved_experiment_config and written in a different directory.
        When: Read the relocated config.json.
        Expect: Both output_dir and data.path identify the new parent directory.
        Why: Moving an experiment must not leave its operational data path pointing to its old location.
        """
        saved = saved_experiment_config(self.load(configuration()))
        moved = self.directory / "moved"
        moved.mkdir()
        path = moved / "config.json"
        path.write_text(json.dumps(saved), encoding="utf-8")
        resolved = load_experiment_config(path)
        self.assertEqual(resolved["output_dir"], str(moved))
        self.assertEqual(resolved["data"]["path"], str(moved))

    def test_saved_configuration_changes_only_operational_paths(self):
        """This test aims to verify that saved_experiment_config preserves scientific and training settings.

        Test ID: EX01am
        Given: A fully resolved experiment with model, generation, split and training settings.
        When: Construct the configuration for its saved experiment folder.
        Expect: Its only changed values are output_dir and data.path, both equal to a single dot.
        Why: Making paths portable must not change the model or the scientific experiment.
        """
        config = configuration()
        config["data"]["generate"] = generation_request()
        resolved = self.load(config)
        expected = copy.deepcopy(resolved)
        expected["output_dir"] = "."
        expected["data"]["path"] = "."
        self.assertEqual(saved_experiment_config(resolved), expected)

    def test_saved_configuration_owns_nested_settings(self):
        """This test aims to verify that saved_experiment_config leaves its caller's settings independent.

        Test ID: EX01an
        Given: Resolved settings with a mutable Fourier mode list.
        When: Create saved settings and change their first Fourier mode.
        Expect: Every original setting remains equal to the snapshot taken before conversion.
        Why: Saving portable metadata must not alter the live model configuration or later runs.
        """
        resolved = self.load(configuration())
        before = copy.deepcopy(resolved)
        saved = saved_experiment_config(resolved)
        saved["model"]["parameters"]["n_modes"][0] = 99
        self.assertEqual(resolved, before)

    def test_dangling_output_symlink_is_refused_before_resolution(self):
        """This test aims to verify that load_experiment_config refuses an existing dangling output symlink.

        Test ID: EX01ao
        Given: The requested experiment path is a symlink pointing to a nonexistent directory.
        When: Resolve the request.
        Expect: FileExistsError naming output directory, with the link retained and its target still absent.
        Why: Resolving the link first would conceal an existing destination and allow generation at an unintended target.
        """
        config = configuration()
        config["output_dir"] = "existing-link"
        target = self.directory / "missing-target"
        link = self.directory / "existing-link"
        link.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(FileExistsError, "output directory already exists"):
            self.load(config)
        self.assertTrue(link.is_symlink())
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
