"""Verify saved-role slicing and real configured rollout training stages."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from datum import FoldMembership, RecordRef
from datum.preparation import load_prepared
from spectralop.training import benchmark, runner, trajectory_data
from spectralop.training.configuration import load_experiment_config
from spectralop.training.module import OperatorModule
from spectralop.training.trajectory_pairs import trajectory_pairs
from test_benchmark_run import tiny_benchmark, save_benchmark
from test_experiment_distributed import _cli_context, _run_cli_processes
from test_experiment_run import run_config, write_config, public_model
from test_pretraining_run import _JOINT_PROBE
from test_trajectory_pairs import UnreadableRecord, scientific_record


def rollout_config(root, family="fno"):
    """Use two observed frames and three future frames per training trajectory."""
    config = run_config(root, family=family, history=2)
    config["data"]["generate"]["source"]["parameters"]["T"] = 5
    config["training"].update(mode="rollout", horizon=3, checkpoint_steps=True, loss="relative_l2")
    config["pretraining"] = {"epochs": 1 if family == "lfno" else 0}
    return config


def read_json(path):
    return json.loads(path.read_text())


class RolloutDataWiringTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = [scientific_record(name) for name in ("a", "b", "c")]
        self.records = [self.a, self.b, self.c]
        self.fold = FoldMembership(0, (self.a.ref,), (self.b.ref,), (self.c.ref,))
        self.data = {"field": "state", "history": 2,
                     "spatial_stride": {"train": 1, "val": 1, "test": 1}}
        self.training = {
            "mode": "rollout", "horizon": 2,
            "validation_mode": "one_step", "validation_horizon": None,
        }

    def select(self, records=None, roles=("train", "val")):
        return trajectory_data._selected_datasets(
            self.records if records is None else records, self.fold,
            self.data, self.training, roles,
        )[0]

    def test_joint_roles_have_different_sample_units(self):
        """This test aims to verify that configured rollout selects one train sequence and all validation windows.

        Test ID: RLR01a
        Given: One four-frame trajectory in each role, history two and horizon two.
        When: Construct joint datasets.
        Expect: One training sequence targets frames two and three; two validation windows target them separately.
        Why: Enabling rollout must not silently replace the existing validation task.
        """
        datasets = self.select()
        self.assertEqual({role: len(dataset) for role, dataset in datasets.items()}, {"train": 1, "val": 2})
        self.assertEqual(datasets["train"].sample_info(0)["target_frames"], [2, 3])
        self.assertEqual([datasets["val"].sample_info(i)["target_frame"] for i in range(2)], [2, 3])

    def test_test_fields_are_never_sliced_for_joint_training(self):
        """This test aims to verify that joint data construction never reads test fields.

        Test ID: RLR01b
        Given: A test record whose fields raise immediately on access.
        When: Construct training and validation datasets.
        Expect: Both datasets are created without triggering the test sentinel.
        Why: Held-out test observations must not enter either fitting or checkpoint selection.
        """
        self.assertEqual(set(self.select([self.a, self.b, UnreadableRecord(self.c)])), {"train", "val"})

    def test_changing_validation_values_cannot_change_train_sequences(self):
        """This test aims to verify that validation values cannot influence training sequences.

        Test ID: RLR01c
        Given: Two catalogs differing only by adding 10000 to every validation value.
        When: Build the joint datasets from each catalog.
        Expect: Training inputs and targets are exactly equal.
        Why: Mixing roles before constructing sequences would leak held-out observations.
        """
        expected = self.select()["train"][0]
        actual = self.select([self.a, scientific_record("b", 10000), self.c])["train"][0]
        for before, after in zip(expected, actual):
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_group_conflict_fails_before_any_field_access(self):
        """This test aims to verify that joint data construction rechecks saved group separation before fields.

        Test ID: RLR01d
        Given: A saved fold whose validation references were deliberately mutated to include a training group.
        When: Construct datasets from unreadable record fields.
        Expect: ValueError for group overlap rather than any sentinel field access.
        Why: Rollout wiring must retain the existing defense against related trajectories crossing roles.
        """
        object.__setattr__(self.fold, "val", (RecordRef("b", self.a.group_id),))
        with self.assertRaises(ValueError):
            self.select([UnreadableRecord(record) for record in self.records])

    def test_validation_physical_units_must_match_training(self):
        """This test aims to verify that separately sliced roles must agree on physical units.

        Test ID: RLR01e
        Given: Training uses unit 1 and validation uses unit m.
        When: Build rollout training and one-step validation datasets.
        Expect: ValueError identifying different channels, grid or units.
        Why: Separate slicing calls must not bypass cross-role scientific-field consistency.
        """
        changed = scientific_record("b", field_options={"unit": "m"})
        with self.assertRaisesRegex(ValueError, "units"):
            self.select([self.a, changed, self.c])

    def test_train_only_selection_does_not_read_validation_fields(self):
        """This test aims to verify that train-only data selection does not read either held-out role.

        Test ID: RLR01f
        Given: Both validation and test fields deliberately raise on access.
        When: Select only training sequences.
        Expect: One training sample is constructed without field access failures.
        Why: Train-only stages must not require held-out observations for slicing.
        """
        datasets = self.select([self.a, UnreadableRecord(self.b), UnreadableRecord(self.c)], roles=("train",))
        self.assertEqual(len(datasets["train"]), 1)


class ConfiguredRolloutRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-rollout-run-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        state = torch.get_rng_state()
        cls.addClassCleanup(torch.set_rng_state, state)
        cls.runs = {}
        for family in ("fno", "lfno"):
            root = cls.root / family
            root.mkdir()
            config = rollout_config(root, family)
            output = runner.run_training(write_config(root, config))
            cls.runs[family] = {
                "output": output, "result": read_json(output / "result.json"),
                "metadata": read_json(output / "run.json"),
                "config": load_experiment_config(output / "config.json"),
            }

    def test_joint_optimizer_steps_count_trajectory_batches(self):
        """This test aims to verify that configured rollout updates once for a two-trajectory batch.

        Test ID: RLR02a
        Given: Two training trajectories, three forecast frames each and batch size two.
        When: Complete one joint epoch for FNO and LFNO.
        Expect: Each result reports global_step one, rather than three window updates.
        Why: Rollout batch size must count complete sequences, not flattened target frames.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                self.assertEqual(run["result"]["global_step"], 1)

    def test_metadata_distinguishes_sequence_and_window_shapes(self):
        """This test aims to verify that run metadata records role-specific sample units and shapes.

        Test ID: RLR02b
        Given: Joint rollout history two and horizon three on scalar 8-by-8 fields.
        When: Read the actual run.json data summary.
        Expect: Train has two trajectory samples with targets (3,1,8,8); validation has six windows with targets (1,8,8).
        Why: Saved provenance must make differing train and validation batch semantics explicit.
        """
        for run in self.runs.values():
            data = run["metadata"]["data"]
            self.assertEqual(data["sample_counts"], {"train": 2, "val": 6})
            self.assertEqual(data["sampling"]["train"]["sample_unit"], "trajectory")
            self.assertEqual(data["sampling"]["train"]["target_shape"], [3, 1, 8, 8])
            self.assertEqual(data["sampling"]["val"]["sample_unit"], "window")
            self.assertEqual(data["sampling"]["val"]["target_shape"], [1, 8, 8])

    def test_saved_sample_identities_match_only_their_roles(self):
        """This test aims to verify that every saved rollout sample belongs exclusively to its declared role.

        Test ID: RLR02c
        Given: Real generated preparations with distinct train, validation and test memberships.
        When: Compare the recorded sample manifest with each saved fold role.
        Expect: Sample record and group IDs exactly cover their own role and never a different role.
        Why: Complete run wiring must retain the slicer's scientific identity protection.
        """
        for run in self.runs.values():
            _, plan = load_prepared(run["output"])
            data = run["metadata"]["data"]
            for role in ("train", "val"):
                expected = {(ref.record_id, ref.group_id) for ref in getattr(plan.folds[0], role)}
                actual = {(item["record_id"], item["group_id"]) for item in data["samples"][role]}
                self.assertEqual(actual, expected)
            self.assertNotIn("test", data["samples"])

    def test_csv_saves_sums_and_per_step_training_components(self):
        """This test aims to verify that configured rollout persists explicitly reduced loss components.

        Test ID: RLR02d
        Given: Three-step FNO and LFNO fits with saved CSV metrics.
        When: Read each epoch's summed and per-step training values.
        Expect: Every summed component equals three times its per-step mean within float32 tolerance.
        Why: Logged means must not silently change the summed objective used for optimization.
        """
        for run in self.runs.values():
            with (run["output"] / "metrics" / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            row = next(row for row in rows if row.get("train_loss"))
            for component in ("loss", "task_loss", "alignment_loss", "velocity_penalty"):
                total = float(row[f"train_{component}"])
                mean = float(row[f"train_{component}_per_step"])
                self.assertAlmostEqual(total, 3 * mean, delta=max(1e-7, abs(total) * 2e-6))

    def test_selected_checkpoint_uses_independent_one_step_validation(self):
        """This test aims to verify that checkpoint selection still uses all one-step validation windows.

        Test ID: RLR02e
        Given: Completed FNO and LFNO rollout experiments with saved best checkpoints.
        When: Reload each checkpoint and independently average its one-step objective on validation windows.
        Expect: The result equals best_validation_loss within float32 reduction tolerance.
        Why: Wiring rollout must not replace or contaminate the requested validation criterion.
        """
        for run in self.runs.values():
            module = OperatorModule.load_from_checkpoint(
                run["output"] / run["result"]["best_checkpoint"],
                model=public_model(run["config"]), weights_only=False,
            ).eval()
            records, plan = load_prepared(run["output"])
            datasets, _ = trajectory_pairs(records, plan.folds[0], field="state", history=2, roles=("val",))
            with torch.no_grad():
                losses = [module._prediction_and_loss_terms(x[None], y[None])[1]["loss"].item()
                          for x, y in datasets["val"]]
            self.assertAlmostEqual(sum(losses) / len(losses), run["result"]["best_validation_loss"], delta=2e-6)

    def test_pretraining_remains_train_only_one_step(self):
        """This test aims to verify that transport pretraining keeps all train windows despite joint rollout mode.

        Test ID: RLR02f
        Given: LFNO with one transport epoch before a three-frame joint rollout.
        When: Read pretraining's actual sample manifest and completed result.
        Expect: Only train exists, it has six one-step windows, and pretraining performs three batch updates.
        Why: Warm-up must not consume validation data or silently adopt the joint rollout objective.
        """
        root = self.runs["lfno"]["output"] / "pretraining"
        data = read_json(root / "run.json")["data"]
        self.assertEqual(data["sample_counts"], {"train": 6})
        self.assertEqual(data["sampling"]["train"]["mode"], "one_step")
        self.assertEqual(read_json(root / "result.json")["global_step"], 3)

    def test_checkpoints_retain_training_rollout_settings(self):
        """This test aims to verify that saved model checkpoints retain the exact rollout policy.

        Test ID: RLR02g
        Given: Real configured FNO and LFNO training checkpoints.
        When: Inspect training_configuration in each saved checkpoint.
        Expect: mode rollout, horizon three and checkpoint_steps True agree with the portable JSON.
        Why: Later model reconstruction and resume must know the sequence objective that produced weights.
        """
        for run in self.runs.values():
            checkpoint = torch.load(run["output"] / run["result"]["last_checkpoint"], weights_only=False)
            saved = checkpoint["training_configuration"]
            for name in ("mode", "horizon", "checkpoint_steps"):
                self.assertEqual(saved[name], run["config"]["training"][name])

    def test_rollout_plot_names_different_temporal_reductions(self):
        """This test aims to verify that saved rollout plots identify the distinct train and validation reductions.

        Test ID: RLR02h
        Given: Real metrics from a completed three-frame rollout fit.
        When: Render the plot with figure saving intercepted to inspect its labels.
        Expect: Train is labeled a forecast-step sum and validation a one-step mean.
        Why: Presenting both curves as comparable mean errors would misstate their scales.
        """
        run = self.runs["fno"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "metrics").mkdir()
            (output / "metrics" / "metrics.csv").write_bytes((run["output"] / "metrics" / "metrics.csv").read_bytes())
            labels = []

            def capture(figure, *args, **kwargs):
                labels.extend(line.get_label() for line in figure.axes[0].lines)

            with patch("matplotlib.figure.Figure.savefig", autospec=True, side_effect=capture):
                runner._save_loss_plot(output, "relative_l2", rollout=True)
            self.assertEqual(labels, ["Train: sum over forecast steps", "Validation: one-step mean"])
        self.assertTrue((run["output"] / "plots" / "loss.png").is_file())


class RolloutFailureTests(unittest.TestCase):
    def test_failed_pretraining_restores_rollout_mode(self):
        """This test aims to verify that a failed transport stage restores the requested joint data mode.

        Test ID: RLR03a
        Given: A rollout data module and a pretraining Trainer deliberately failing in fit.
        When: Execute transport pretraining and propagate the intentional failure.
        Expect: The data module returns to rollout mode.
        Why: A failure must not leave later reuse silently slicing one-step training windows.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = load_experiment_config(write_config(root, rollout_config(root, "lfno")))
            data = trajectory_data.TrajectoryData(config)
            with patch.object(runner, "_pretraining_trainer") as factory:
                factory.return_value.fit.side_effect = RuntimeError("intentional failure")
                with self.assertRaisesRegex(RuntimeError, "intentional failure"):
                    runner._fit_pretraining(public_model(config), data, config)
            self.assertEqual(data.training_mode, "rollout")

    def test_insufficient_training_frames_fail_before_fit(self):
        """This test aims to verify that configured rollout refuses an impossible horizon before generation.

        Test ID: RLR03b
        Given: Five-frame trajectories, history two and requested horizon four.
        When: Run the experiment.
        Expect: ValueError describing six required frames and no output directory.
        Why: The runner must not spend simulation time on an impossible sequence request.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = rollout_config(root)
            config["training"]["horizon"] = 4
            with self.assertRaisesRegex(ValueError, "at least 6 frames"):
                runner.run_training(write_config(root, config))
            self.assertFalse((root / "run").exists())


class SharedRolloutBenchmarkTests(unittest.TestCase):
    def test_shared_worker_uses_configured_rollout(self):
        """This test aims to verify that the shared-data benchmark worker fits trajectory rollouts.

        Test ID: RLR04a
        Given: One small shared diffusion preparation and FNO with history two and horizon three.
        When: Publish the benchmark config and train its worker.
        Expect: One update from two trajectory samples and an owned completed result referencing the shared data.
        Why: Standalone runner support alone would leave the all-problems campaign on the old path.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = tiny_benchmark(root)
            config["models"] = {"fno": config["models"]["fno"]}
            config["histories"] = [2]
            config["training"].update(mode="rollout", horizon=3)
            runs = benchmark.expand_benchmark(save_benchmark(root, config))
            benchmark.prepare_benchmark(runs)
            output = benchmark.train_benchmark_run(Path(runs[0]["output_dir"]) / "config.json")
            self.assertEqual(read_json(output / "result.json")["global_step"], 1)
            self.assertEqual(read_json(output / "run.json")["data"]["sample_counts"]["train"], 2)


class DistributedRolloutRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-rollout-ddp-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.runs = {}
        for launcher in ("lightning", "torchrun"):
            root = cls.root / launcher
            root.mkdir()
            config = rollout_config(root, "lfno")
            config["loader"]["batch_size"] = 1
            config["trainer"].update(devices=2, lightning_launcher=launcher == "lightning")
            path, environment = _cli_context(root, config)
            with (root / "probe" / "sitecustomize.py").open("a") as stream:
                stream.write(_JOINT_PROBE)
            environment["SPECTRALOP_PRETRAINING_RANK_REPORTS"] = str(root)
            command = [sys.executable, "-B", "-m"]
            if launcher == "torchrun":
                command += ["torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0", "-m"]
            command += ["spectralop.training.runner", str(path)]
            result = _run_cli_processes(root, [command], [environment])[0]
            if result.returncode:
                raise AssertionError(f"{launcher}:\n{result.stdout}")
            cls.runs[launcher] = root

    def test_distributed_rollout_counts_synchronized_updates(self):
        """This test aims to verify that two distributed launch paths perform the intended rollout update count.

        Test ID: RLR05a
        Given: Two training trajectories, two CPU ranks, batch size one and three forecast frames.
        When: Fit LFNO through transport pretraining and one joint epoch with activation checkpointing.
        Expect: Both launchers report one joint update and world size two.
        Why: Forecast steps must not become separate optimizer updates or unsynchronized local fits.
        """
        for launcher, root in self.runs.items():
            with self.subTest(launcher=launcher):
                self.assertEqual(read_json(root / "run" / "result.json")["global_step"], 1)
                self.assertEqual(read_json(root / "run" / "run.json")["world_size"], 2)

    def test_distributed_rollout_replicas_remain_equal(self):
        """This test aims to verify that checkpointed rollout backward synchronizes all model replicas.

        Test ID: RLR05b
        Given: Two ranks process different trajectory sequences after transport pretraining.
        When: Compare final parameter digests recorded by actual callbacks for both launchers.
        Expect: Every rank has exactly the same complete parameter digest.
        Why: Successful process completion alone does not establish correct DDP gradient synchronization.
        """
        for root in self.runs.values():
            ranks = [read_json(root / f"joint-rank-{rank}.json") for rank in range(2)]
            self.assertEqual(ranks[0]["parameters"], ranks[1]["parameters"])

    def test_distributed_two_stage_run_prepares_data_once(self):
        """This test aims to verify that distributed rollout and pretraining share one rank-zero preparation.

        Test ID: RLR05c
        Given: Both stages run under Lightning-owned or external torchrun workers.
        When: Inspect the instrumented actual generation calls.
        Expect: Exactly one preparation call, from global rank zero, per experiment.
        Why: The new training mode must not regenerate data for each stage or rank.
        """
        for root in self.runs.values():
            calls = [json.loads(line) for line in (root / "preparation-calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["rank"], 0)


if __name__ == "__main__":
    unittest.main()
