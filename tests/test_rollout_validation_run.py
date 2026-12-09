"""Check recursive validation, saved selection scores and held-out role boundaries."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import torch

from datum.preparation import load_prepared
from spectralop.training import runner, trajectory_data
from spectralop.training.configuration import load_experiment_config
from spectralop.training.module import OperatorModule
from spectralop.training.trajectory_pairs import trajectory_rollout
from test_experiment_distributed import invoke_distributed_cli
from test_experiment_run import public_model, write_config
from test_rollout_run import read_json, rollout_config
from test_trajectory_pairs import UnreadableRecord


def validation_config(root, family):
    """Keep validation's two-step forecast distinct from three-step training."""
    config = rollout_config(root, family)
    config["training"].update(validation_mode="rollout", validation_horizon=2)
    config["training"]["optimizer"]["scheduler"] = {
        "name": "plateau", "factor": 0.5, "patience": 0, "min_lr": 0,
    }
    config["early_stopping"] = {"patience": 1, "min_delta": 0.0}
    return config


def relative_l2(prediction, target):
    """Independently average complete-field norm ratios across examples."""
    error = (prediction.double() - target.double()).flatten(1)
    scale = target.double().flatten(1)
    return (torch.linalg.vector_norm(error, dim=1)
            / torch.linalg.vector_norm(scale, dim=1)).mean()


def independent_validation_components(module, dataset):
    """Forecast from each initial history using only public model outputs."""
    values = {name: [] for name in (
        "loss", "task_loss", "alignment_loss", "velocity_penalty",
    )}
    for initial, targets in dataset:
        history = initial[None]
        for target in targets:
            target = target[None]
            if module.alignment_weight or module.velocity_weight:
                prediction, auxiliary = module.model(history, return_aux=True)
            else:
                prediction = module.model(history)
            task = relative_l2(prediction, target)
            alignment = task.new_zeros(())
            velocity = task.new_zeros(())
            if module.alignment_weight:
                warped = auxiliary["warped"][:, module.model.residual_channels]
                alignment = relative_l2(warped, target)
            if module.velocity_weight:
                streams = auxiliary["velocities"].double().unbind(dim=1)
                velocity = sum(stream.square().mean() for stream in streams)
            total = task + module.alignment_weight * alignment + module.velocity_weight * velocity
            for name, value in (
                ("loss", total), ("task_loss", task),
                ("alignment_loss", alignment), ("velocity_penalty", velocity),
            ):
                values[name].append(value.item())
            history = torch.cat((history[:, target.shape[1]:], prediction), dim=1)
    return {name: sum(items) / len(items) for name, items in values.items()}


class RolloutValidationRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-rollout-validation-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.runs = {}
        for family in ("fno", "lfno"):
            root = cls.root / family
            root.mkdir()
            config = validation_config(root, family)
            selections = []
            trainers = []
            original_selection = trajectory_data._selected_datasets
            original_build = runner._build_trainer

            def guarded_selection(records, fold, data, training, roles):
                allowed = {
                    reference.record_id
                    for role in roles for reference in getattr(fold, role)
                }
                guarded = [
                    record if record.record_id in allowed else UnreadableRecord(record)
                    for record in records
                ]
                selections.append({
                    "roles": tuple(roles),
                    "guarded_ids": {record.record_id for record in records} - allowed,
                })
                return original_selection(guarded, fold, data, training, roles)

            def capture_trainer(*args, **kwargs):
                trainer = original_build(*args, **kwargs)
                trainers.append(trainer)
                return trainer

            with (
                patch.object(trajectory_data, "_selected_datasets", side_effect=guarded_selection),
                patch.object(runner, "_build_trainer", side_effect=capture_trainer),
            ):
                output = runner.run_training(write_config(root, config))
            result = read_json(output / "result.json")
            with (output / "metrics" / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            cls.runs[family] = {
                "output": output,
                "result": result,
                "metadata": read_json(output / "run.json"),
                "config": load_experiment_config(output / "config.json"),
                "checkpoint": torch.load(
                    output / result["best_checkpoint"], map_location="cpu", weights_only=False,
                ),
                "rows": rows,
                "trainer": trainers[-1],
                "selections": selections,
            }

    def expected_components(self, run):
        """Reload the saved best model and forecast validation independently."""
        module = OperatorModule.load_from_checkpoint(
            run["output"] / run["result"]["best_checkpoint"],
            model=public_model(run["config"]), weights_only=False,
        ).eval()
        records, plan = load_prepared(run["output"])
        datasets, _ = trajectory_rollout(
            records, plan.folds[0], field="state", history=2, horizon=2, roles=("val",),
        )
        with torch.no_grad():
            return independent_validation_components(module, datasets["val"])

    def test_metadata_records_validation_as_initial_history_trajectories(self):
        """This test aims to verify that actual run metadata describes recursive validation samples.

        Test ID: RVI01a
        Given: FNO and LFNO experiments with two validation trajectories, history two and validation horizon two.
        When: Read each completed run's validation sampling metadata.
        Expect: Two trajectory samples, initial_history origins, inputs (2,8,8) and targets (2,1,8,8).
        Why: Saved provenance must distinguish recursive trajectory forecasts from all teacher-forced next-frame windows.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                data = run["metadata"]["data"]
                self.assertEqual(data["sample_counts"]["val"], 2)
                sampling = data["sampling"]["val"]
                self.assertEqual(sampling["mode"], "rollout")
                self.assertEqual(sampling["sample_unit"], "trajectory")
                self.assertEqual(sampling["origins"], "initial_history")
                self.assertEqual(sampling["input_shape"], [2, 8, 8])
                self.assertEqual(sampling["target_shape"], [2, 1, 8, 8])

    def test_validation_manifest_uses_its_own_forecast_horizon(self):
        """This test aims to verify that validation targets follow their independent configured horizon.

        Test ID: RVI01b
        Given: Joint training horizon three and validation horizon two on five-frame trajectories.
        When: Read the completed run's sample manifests.
        Expect: Training targets are frames [2,3,4], while validation inputs are [0,1] and targets are [2,3].
        Why: Reusing the training horizon or sliding origins would change the validation criterion silently.
        """
        for run in self.runs.values():
            samples = run["metadata"]["data"]["samples"]
            self.assertTrue(all(sample["target_frames"] == [2, 3, 4] for sample in samples["train"]))
            for sample in samples["val"]:
                self.assertEqual(sample["input_frames"], [0, 1])
                self.assertEqual(sample["target_frames"], [2, 3])

    def test_validation_manifest_contains_only_saved_validation_identities(self):
        """This test aims to verify that recursive validation uses only its saved fold memberships.

        Test ID: RVI01c
        Given: Generated preparations with distinct train, validation and test trajectories.
        When: Compare the actual validation sample identities with the saved fold.
        Expect: Record/group pairs exactly cover validation and are disjoint from train and test; no test sample manifest exists.
        Why: A validation rollout must not be assembled from another role's trajectories or fragments.
        """
        for run in self.runs.values():
            _, plan = load_prepared(run["output"])
            fold = plan.folds[0]
            samples = run["metadata"]["data"]["samples"]
            actual = {(sample["record_id"], sample["group_id"]) for sample in samples["val"]}
            expected = {(ref.record_id, ref.group_id) for ref in fold.val}
            other = {(ref.record_id, ref.group_id) for ref in (*fold.train, *fold.test)}
            self.assertEqual(actual, expected)
            self.assertTrue(actual.isdisjoint(other))
            self.assertNotIn("test", samples)

    def test_fit_does_not_access_test_fields_for_pair_or_rollout_construction(self):
        """This test aims to verify that complete training and validation fits never slice test fields.

        Test ID: RVI01d
        Given: Every unselected record's fields raise at the dataset-construction boundary after saved-array verification.
        When: Complete real FNO and LFNO fits, including LFNO pretraining.
        Expect: Successful completion with every test record guarded during every dataset selection.
        Why: Verifying saved artifacts is permitted, but held-out test observations must not become fitting or selection samples.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                _, plan = load_prepared(run["output"])
                test_ids = {ref.record_id for ref in plan.folds[0].test}
                self.assertEqual(run["result"]["status"], "completed")
                self.assertTrue(run["selections"])
                for selection in run["selections"]:
                    self.assertTrue(test_ids <= selection["guarded_ids"])

    def test_best_checkpoint_matches_an_independent_recursive_validation_mean(self):
        """This test aims to verify that checkpoint selection uses the configured recursive validation mean.

        Test ID: RVI02a
        Given: Real FNO and LFNO best checkpoints selected with two-step validation.
        When: Independently feed predictions back from each initial history and average relative-L2 plus enabled transport terms across steps and trajectories.
        Expect: The independently computed mean equals best_validation_loss within 3e-6 float32 reduction tolerance.
        Why: A successful fit could otherwise still select weights using teacher forcing, a temporal sum or the wrong horizon.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                expected = self.expected_components(run)["loss"]
                self.assertAlmostEqual(run["result"]["best_validation_loss"], expected, delta=3e-6)

    def test_saved_validation_components_equal_independent_temporal_means(self):
        """This test aims to verify that CSV validation component metrics are forecast-step means.

        Test ID: RVI02b
        Given: Completed two-step validation for FNO and LFNO with separate task, alignment and velocity logs.
        When: Compare CSV values with independently computed recursive component means.
        Expect: Each raw component agrees within 3e-6 float32 tolerance.
        Why: Consistent total loss alone could conceal incorrect component reductions used to diagnose training.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                expected = self.expected_components(run)
                row = next(row for row in run["rows"] if row.get("val_loss"))
                for name in ("task_loss", "alignment_loss", "velocity_penalty"):
                    self.assertAlmostEqual(float(row[f"val_{name}"]), expected[name], delta=3e-6)

    def test_csv_rollout_alias_matches_the_checkpoint_selection_metric(self):
        """This test aims to verify that val_rollout_loss identifies the actual selection metric.

        Test ID: RVI02c
        Given: A completed configured recursive-validation fit.
        When: Read val_loss, val_rollout_loss and the saved best validation score.
        Expect: All three values are exactly equal for the single completed epoch.
        Why: A diagnostic alias must not represent a different reduction from the metric used to choose checkpoints.
        """
        for run in self.runs.values():
            row = next(row for row in run["rows"] if row.get("val_loss"))
            self.assertEqual(float(row["val_rollout_loss"]), float(row["val_loss"]))
            self.assertEqual(float(row["val_loss"]), run["result"]["best_validation_loss"])

    def test_result_declares_the_validation_selection_protocol(self):
        """This test aims to verify that result.json records the meaning of its best validation score.

        Test ID: RVI02d
        Given: Completed experiments with recursive validation horizon two.
        When: Read the result's validation declaration.
        Expect: mode rollout, horizon two, metric val_loss, temporal_reduction mean, an 8x8 grid and spatial stride one.
        Why: A portable result must identify its selection protocol without requiring interpretation of training settings.
        """
        for run in self.runs.values():
            self.assertEqual(run["result"]["validation"], {
                "mode": "rollout", "horizon": 2,
                "metric": "val_loss", "temporal_reduction": "mean",
                "spatial_shape": [8, 8], "spatial_stride": 1,
            })

    def test_saved_checkpoint_retains_the_independent_validation_policy(self):
        """This test aims to verify that checkpoints preserve validation settings separately from training.

        Test ID: RVI02e
        Given: Training horizon three and validation horizon two in completed FNO and LFNO runs.
        When: Inspect each checkpoint's training_configuration.
        Expect: validation_mode rollout and validation_horizon two remain explicit while training horizon remains three.
        Why: Resume must restore the same checkpoint-selection criterion instead of deriving it from the training horizon.
        """
        for run in self.runs.values():
            saved = run["checkpoint"]["training_configuration"]
            self.assertEqual(saved["validation_mode"], "rollout")
            self.assertEqual(saved["validation_horizon"], 2)
            self.assertEqual(saved["horizon"], 3)

    def test_pretraining_still_constructs_only_all_training_windows(self):
        """This test aims to verify that recursive validation does not change transport pretraining's data scope.

        Test ID: RVI03a
        Given: An LFNO run with pretraining before joint training and recursive validation.
        When: Inspect the completed pretraining manifest and guarded selection calls.
        Expect: Only train is selected, six one-step windows cover both training trajectories, and validation/test fields remain guarded.
        Why: A validation rollout option must not expose held-out observations or replace warm-up's one-step objective.
        """
        run = self.runs["lfno"]
        data = read_json(run["output"] / "pretraining" / "run.json")["data"]
        self.assertEqual(data["sample_counts"], {"train": 6})
        self.assertEqual(set(data["samples"]), {"train"})
        self.assertEqual(data["sampling"]["train"]["mode"], "one_step")
        self.assertEqual(data["sampling"]["train"]["origins"], "all_consecutive_windows")
        _, plan = load_prepared(run["output"])
        fold = plan.folds[0]
        held_out = {ref.record_id for ref in (*fold.val, *fold.test)}
        first = run["selections"][0]
        self.assertEqual(first["roles"], ("train",))
        self.assertEqual(first["guarded_ids"], held_out)

    def test_pretraining_metrics_have_no_validation_observations(self):
        """This test aims to verify that enabling recursive validation does not add warm-up validation metrics.

        Test ID: RVI03b
        Given: A completed LFNO transport-pretraining stage followed by recursive joint validation.
        When: Read the pretraining CSV header.
        Expect: Training loss is present and no column begins with val_.
        Why: Warm-up must not score held-out trajectories for checkpoint selection or early stopping.
        """
        path = self.runs["lfno"]["output"] / "pretraining" / "metrics" / "metrics.csv"
        with path.open(newline="") as stream:
            names = csv.DictReader(stream).fieldnames
        self.assertIn("train_loss", names)
        self.assertFalse(any(name.startswith("val_") for name in names))

    def test_selection_callbacks_and_plateau_monitor_val_loss(self):
        """This test aims to verify that all configured selection consumers monitor val_loss.

        Test ID: RVI04a
        Given: Real fits with checkpointing, early stopping and ReduceLROnPlateau enabled.
        When: Inspect the instantiated Trainer callbacks and scheduler declarations.
        Expect: Checkpoint, early stopping and plateau monitor the same val_loss key.
        Why: Introducing a rollout diagnostic alias must not leave different consumers selecting on different metrics.
        """
        for run in self.runs.values():
            trainer = run["trainer"]
            monitored = [
                callback.monitor for callback in trainer.callbacks
                if isinstance(callback, (ModelCheckpoint, EarlyStopping))
            ]
            self.assertEqual(monitored, ["val_loss", "val_loss"])
            self.assertEqual(trainer.lr_scheduler_configs[0].monitor, "val_loss")

    def test_plateau_observes_the_recursive_validation_score(self):
        """This test aims to verify that plateau scheduling receives the completed recursive validation mean.

        Test ID: RVI04b
        Given: One completed epoch with recursive validation and ReduceLROnPlateau.
        When: Inspect the live scheduler's best observed value.
        Expect: It equals result.json's best_validation_loss exactly.
        Why: Correct monitor configuration alone does not prove that the new validation score reached the scheduling step.
        """
        for run in self.runs.values():
            scheduler = run["trainer"].lr_scheduler_configs[0].scheduler
            self.assertEqual(scheduler.best, run["result"]["best_validation_loss"])


class DistributedRolloutValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-rollout-validation-ddp-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        config = validation_config(cls.root, "fno")
        config["data"]["generate"]["source"]["n_records"] = 12
        config["loader"]["batch_size"] = 1
        config["trainer"]["devices"] = 2
        process = invoke_distributed_cli(cls.root, config, torchrun=True)
        if process.returncode:
            raise AssertionError(process.stdout + process.stderr)
        cls.output = cls.root / "run"
        cls.config = load_experiment_config(cls.output / "config.json")
        cls.result = read_json(cls.output / "result.json")
        cls.metadata = read_json(cls.output / "run.json")

    def test_distributed_score_matches_the_unique_trajectory_recursive_mean(self):
        """This test aims to verify that two-rank validation reduces unique recursive trajectory losses correctly.

        Test ID: RVI05a
        Given: Four validation trajectories divided evenly across two CPU ranks, history two and a two-step forecast.
        When: Reload the selected FNO checkpoint and independently forecast every unique validation trajectory.
        Expect: The global saved validation score equals the independent recursive mean within 3e-6 float32 tolerance.
        Why: Distributed validation must synchronize trajectory-weighted means without omitting or duplicating examples when the split divides evenly.
        """
        module = OperatorModule.load_from_checkpoint(
            self.output / self.result["best_checkpoint"],
            model=public_model(self.config), weights_only=False,
        ).eval()
        records, plan = load_prepared(self.output)
        datasets, _ = trajectory_rollout(
            records, plan.folds[0], field="state", history=2, horizon=2, roles=("val",),
        )
        self.assertEqual(len(datasets["val"]), 4)
        with torch.no_grad():
            expected = independent_validation_components(module, datasets["val"])["loss"]
        self.assertAlmostEqual(self.result["best_validation_loss"], expected, delta=3e-6)

    def test_distributed_fit_preserves_selected_trajectory_counts_and_roles(self):
        """This test aims to verify that distributed rollout sampling preserves the saved role memberships.

        Test ID: RVI05b
        Given: Twelve generated trajectories split into four train, four validation and four test records.
        When: Complete the real two-process CLI fit and inspect its sample manifest.
        Expect: world_size two, four train and four validation trajectory samples, exact saved identities per selected role and no test samples.
        Why: Distributed sampling may partition selected datasets but must not alter scientific roles or expose the held-out test set.
        """
        self.assertEqual(self.metadata["world_size"], 2)
        self.assertEqual(self.result["status"], "completed")
        data = self.metadata["data"]
        self.assertEqual(data["sample_counts"], {"train": 4, "val": 4})
        self.assertEqual(set(data["samples"]), {"train", "val"})
        _, plan = load_prepared(self.output)
        fold = plan.folds[0]
        for role in ("train", "val"):
            actual = {(item["record_id"], item["group_id"]) for item in data["samples"][role]}
            expected = {(ref.record_id, ref.group_id) for ref in getattr(fold, role)}
            self.assertEqual(actual, expected)
            self.assertEqual(data["sampling"][role]["sample_unit"], "trajectory")
        selected = {item["record_id"] for role in ("train", "val") for item in data["samples"][role]}
        self.assertTrue(selected.isdisjoint(ref.record_id for ref in fold.test))


if __name__ == "__main__":
    unittest.main()
