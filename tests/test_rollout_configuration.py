"""Check explicit rollout settings and the declared eight-device campaign."""

import json
from pathlib import Path
import tempfile
import unittest

from spectralop.training.configuration import load_experiment_config, saved_experiment_config
from spectralop.training.benchmark import expand_benchmark, prepare_benchmark
from spectralop.visualization.loss_curves import plot_training_losses
from datum.preparation import load_prepared
from test_experiment import configuration


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"


class RolloutConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-rollout-config-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def load(self, training):
        request = configuration()
        request["training"] = training
        path = self.root / "config.json"
        path.write_text(json.dumps(request))
        return load_experiment_config(path)

    def test_default_training_remains_one_step(self):
        """This test aims to verify that absent rollout settings preserve one-step training.

        Test ID: RLC01a
        Given: An experiment without training mode or horizon.
        When: Resolve its JSON configuration.
        Expect: mode is one_step and horizon is None.
        Why: Existing pair-based experiments must not silently become trajectory training.
        """
        training = self.load({})["training"]
        self.assertEqual((training["mode"], training["horizon"]), ("one_step", None))

    def test_rollout_requires_an_explicit_integer_horizon(self):
        """This test aims to verify that rollout configuration rejects an absent or coerced horizon.

        Test ID: RLC01b
        Given: Rollout mode with horizon None, True, 3.0 or '3'.
        When: Resolve each experiment.
        Expect: TypeError naming training.horizon.
        Why: The number of forecast steps must be an explicit integer rather than guessed.
        """
        for value in (None, True, 3.0, "3"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "training.horizon"):
                self.load({"mode": "rollout", "horizon": value})

    def test_rollout_rejects_nonpositive_horizon(self):
        """This test aims to verify that rollout configuration requires at least one forecast step.

        Test ID: RLC01c
        Given: Rollout horizons zero and minus one.
        When: Resolve the experiment settings.
        Expect: ValueError naming training.horizon.
        Why: An empty training objective would permit a fit without predictions.
        """
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "training.horizon"):
                self.load({"mode": "rollout", "horizon": value})

    def test_one_step_rejects_unused_horizon(self):
        """This test aims to verify that one-step configuration refuses an unused forecast horizon.

        Test ID: RLC01d
        Given: One-step mode with horizon three.
        When: Resolve the configuration.
        Expect: ValueError explaining that horizon requires rollout mode.
        Why: Silently ignoring a requested sequence length would train another task.
        """
        with self.assertRaisesRegex(ValueError, "requires training.mode"):
            self.load({"mode": "one_step", "horizon": 3})

    def test_unknown_mode_is_rejected(self):
        """This test aims to verify that configuration refuses unknown training modes.

        Test ID: RLC01e
        Given: Modes teacher, Rollout and None.
        When: Resolve each request.
        Expect: ValueError naming training.mode.
        Why: A typo must not choose an implicit training policy.
        """
        for value in ("teacher", "Rollout", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "training.mode"):
                self.load({"mode": value})

    def test_checkpoint_setting_requires_boolean(self):
        """This test aims to verify that configuration rejects nonboolean checkpoint switches.

        Test ID: RLC01f
        Given: checkpoint_steps values 0, 1, 'false' and None.
        When: Resolve each request.
        Expect: TypeError naming training.checkpoint_steps.
        Why: A string or numeric flag must not silently change memory and recomputation behavior.
        """
        for value in (0, 1, "false", None):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "training.checkpoint_steps"):
                self.load({"checkpoint_steps": value})

    def test_portable_config_retains_rollout_settings(self):
        """This test aims to verify that portable experiment settings retain the complete rollout recipe.

        Test ID: RLC01g
        Given: Rollout horizon three with checkpointing explicitly disabled.
        When: Save portable settings and resolve them again from another directory.
        Expect: All training settings exactly match the original resolved request.
        Why: Moving an experiment must not change its objective or activation-memory policy.
        """
        config = self.load({"mode": "rollout", "horizon": 3, "checkpoint_steps": False})
        path = self.root / "portable.json"
        path.write_text(json.dumps(saved_experiment_config(config)))
        self.assertEqual(load_experiment_config(path)["training"], config["training"])

    def test_checkpointing_defaults_to_enabled(self):
        """This test aims to verify that configured rollout enables activation checkpointing by default.

        Test ID: RLC01h
        Given: Rollout mode and horizon three without a checkpoint switch.
        When: Resolve the training settings.
        Expect: checkpoint_steps is True.
        Why: Long differentiable forecasts need the declared default recomputation policy.
        """
        self.assertIs(self.load({"mode": "rollout", "horizon": 3})["training"]["checkpoint_steps"], True)

    def test_relative_l2_can_be_selected_from_json(self):
        """This test aims to verify that JSON can select the implemented relative-L2 objective.

        Test ID: RLC01i
        Given: Rollout mode, horizon three and loss relative_l2.
        When: Resolve the configuration.
        Expect: The resolved loss remains relative_l2.
        Why: The configuration path must expose the same task objective as the Python adapter.
        """
        self.assertEqual(self.load({"mode": "rollout", "horizon": 3, "loss": "relative_l2"})["training"]["loss"], "relative_l2")

    def test_relative_l2_plot_keeps_saved_values(self):
        """This test aims to verify that relative-L2 plots preserve their recorded values and label.

        Test ID: RLC01j
        Given: CSV train loss 0.5 and validation loss 0.75 at epoch zero.
        When: Plot with loss relative_l2.
        Expect: The same numerical values and the axis label Relative L2 error.
        Why: Enabling the objective in JSON must not fail during final artifact rendering.
        """
        path = self.root / "metrics.csv"
        path.write_text("epoch,train_loss,val_loss\n0,0.5,0.75\n")
        figure, axes = plot_training_losses(path, loss="relative_l2")
        self.addCleanup(figure.clear)
        self.assertEqual(axes.get_ylabel(), "Relative L2 error")
        self.assertEqual([line.get_ydata().tolist() for line in axes.lines], [[0.5], [0.75]])

    def test_campaign_propagates_rollout_recipe(self):
        """This test aims to verify that every campaign fit uses the explicit 30-frame rollout recipe.

        Test ID: RLC02a
        Given: The checked-in 15-case four-model campaign with ten-frame histories.
        When: Expand its run configurations.
        Expect: Every run has rollout mode, horizon 30, checkpointing enabled and batch size four.
        Why: Model comparisons must use the same training sequence and batch interpretation.
        """
        runs = expand_benchmark(EXAMPLE)
        self.assertEqual({(r["training"]["mode"], r["training"]["horizon"],
                          r["training"]["checkpoint_steps"], r["loader"]["batch_size"]) for r in runs},
                         {("rollout", 30, True, 4)})

    def test_campaign_rejects_forecast_beyond_declared_frames(self):
        """This test aims to verify that benchmark expansion rejects an impossible rollout before generation.

        Test ID: RLC02c
        Given: The 50-frame example with history ten and requested horizon 41.
        When: Expand the benchmark without executing simulations.
        Expect: ValueError identifying the need for at least 51 frames.
        Why: Dry-run validation must catch a costly campaign's impossible temporal request.
        """
        config = json.loads(EXAMPLE.read_text())
        config["training"]["horizon"] = 41
        path = self.root / "impossible.json"
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "at least 51 frames"):
            expand_benchmark(path)


class PreparedCampaignFoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-campaign-folds-")
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        config = json.loads(EXAMPLE.read_text())
        config["output_dir"] = str(root / "campaign")
        config["data"]["workers"] = 1
        config["data"]["parameters"].update(N=8, T=4)
        config["histories"] = [1]
        config["training"]["horizon"] = 3
        config["training"]["validation_horizon"] = 3
        config["models"] = {"fno": {"hidden_channels": 4, "n_layers": 1, "n_modes": [2, 2]}}
        config["cases"] = [{
            "name": "diffusion", "problem": "controlled_diffusion", "channels": 1,
            "parameters": {"ic_max_mode": 2},
        }]
        path = root / "campaign.json"
        path.write_text(json.dumps(config))
        cls.runs = expand_benchmark(path)
        prepare_benchmark(cls.runs)
        cls.records, cls.plan = load_prepared(cls.runs[0]["data"]["path"])

    def test_prepared_campaign_has_exact_role_counts_in_every_fold(self):
        """This test aims to verify that the campaign saves 512/256/256 whole-trajectory roles in all four folds.

        Test ID: RLC02b
        Given: The example's 1,024-record group K-fold configuration, reduced to one small diffusion case.
        When: Prepare its actual Datum arrays and reload every saved fold.
        Expect: Four folds, each with 512 training, 256 validation and 256 test groups.
        Why: Every fit needs the declared population sizes, not only the fit using fold zero.
        """
        self.assertEqual(len(self.plan.folds), 4)
        for fold in self.plan.folds:
            with self.subTest(fold=fold.index):
                counts = [len({ref.group_id for ref in getattr(fold, role)})
                          for role in ("train", "val", "test")]
                self.assertEqual(counts, [512, 256, 256])

    def test_prepared_campaign_roles_are_disjoint_in_every_fold(self):
        """This test aims to verify that each saved campaign fold separates scientific groups between roles.

        Test ID: RLC02d
        Given: Four saved folds over the campaign's 1,024 trajectories.
        When: Compare training, validation and test group sets within each fold.
        Expect: Every pair of role sets has an empty intersection.
        Why: Frames from a training trajectory must never enter that fit's validation or test set.
        """
        for fold in self.plan.folds:
            with self.subTest(fold=fold.index):
                train, val, test = [{ref.group_id for ref in getattr(fold, role)}
                                    for role in ("train", "val", "test")]
                self.assertTrue(train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test))

    def test_prepared_campaign_tests_each_group_once(self):
        """This test aims to verify that the campaign rotates every scientific group through test exactly once.

        Test ID: RLC02e
        Given: The prepared four-fold campaign and its complete scientific catalog.
        When: Collect test group memberships across all saved folds.
        Expect: Each of the 1,024 catalog group IDs occurs exactly once.
        Why: Repeating a fixed holdout would leave most trajectories without an out-of-training forecast.
        """
        tested = [ref.group_id for fold in self.plan.folds for ref in fold.test]
        self.assertCountEqual(tested, {record.group_id for record in self.records})

    def test_prepared_campaign_validates_each_group_once(self):
        """This test aims to verify that the campaign rotates every scientific group through validation exactly once.

        Test ID: RLC02f
        Given: The prepared four-fold campaign and its complete scientific catalog.
        When: Collect validation group memberships across all saved folds.
        Expect: Each of the 1,024 catalog group IDs occurs exactly once.
        Why: Cyclic validation should not silently reuse the same checkpoint-selection trajectories in every fold.
        """
        validated = [ref.group_id for fold in self.plan.folds for ref in fold.val]
        self.assertCountEqual(validated, {record.group_id for record in self.records})

    def test_published_campaign_workers_select_all_saved_folds(self):
        """This test aims to verify that published campaign worker configurations select their own saved fold.

        Test ID: RLC02g
        Given: Four FNO worker configurations published alongside one shared preparation.
        When: Read the fold selection from each published worker's config.json.
        Expect: Worker names end in fold-0 through fold-3 and resolve to those four respective fold indices.
        Why: Correct split files alone are insufficient if every worker trains against fold zero.
        """
        for index, run in enumerate(self.runs):
            with self.subTest(fold=index):
                output = Path(run["output_dir"])
                self.assertEqual(output.name, f"fno-history-1-fold-{index}")
                saved = json.loads((output / "config.json").read_text())
                self.assertEqual(saved["data"]["fold"], index)


if __name__ == "__main__":
    unittest.main()
