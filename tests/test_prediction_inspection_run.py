"""Real fits publish prediction inspections from the selected checkpoint and roles."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Subset

from datum.preparation import load_prepared
from spectralop.training import benchmark, runner, trajectory_data
from spectralop.training.configuration import load_experiment_config
from spectralop.training.module import OperatorModule
from spectralop.visualization.rollouts import plot_rollouts
import test_experiment_distributed as distributed_tests
from test_benchmark_run import save_benchmark, tiny_benchmark
from test_experiment_run import public_model, run_config, write_config
from test_trajectory_pairs import UnreadableRecord


def read_json(path):
    return json.loads(path.read_text())


def wave_inspection_config(root):
    """Use two wave channels, two observed frames and distinct role horizons."""
    config = run_config(root, history=2)
    source = config["data"]["generate"]["source"]
    source["problem"] = "controlled_wave"
    source["parameters"]["T"] = 5
    config["model"]["parameters"].update(in_channels=4, out_channels=2)
    config["training"].update(mode="rollout", horizon=3,
                              validation_mode="rollout", validation_horizon=2)
    return config


class PredictionInspectionRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-prediction-inspection-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        config = wave_inspection_config(cls.root)
        cls.rendered = {}
        cls.guarded_ids = set()
        original_selection = trajectory_data._selected_datasets
        original_save = runner._save_result

        def guard_test_records(records, fold, data, training, roles):
            held_out = {reference.record_id for reference in fold.test}
            cls.guarded_ids.update(held_out)
            guarded = [UnreadableRecord(record) if record.record_id in held_out else record
                       for record in records]
            return original_selection(guarded, fold, data, training, roles)

        def capture_render(stem, reference, predictions, **kwargs):
            key = (Path(stem).parent.name, Path(stem).name)
            cls.rendered[key] = {
                "reference": np.array(reference, copy=True),
                "prediction": np.array(next(iter(predictions.values())), copy=True),
                "options": kwargs,
            }
            return plot_rollouts(stem, reference, predictions, **kwargs)

        def distinguish_checkpoint_sources(output, trainer, checkpoint, loss, pretraining):
            # Reverse scientific ordering after fitting so inspection cannot
            # obtain its promised record simply by taking dataset index zero.
            data = trainer.datamodule
            for role in ("train", "val"):
                samples = data.summary["samples"][role]
                order = sorted(range(len(samples)), reverse=True,
                               key=lambda index: (samples[index]["record_id"], samples[index]["input_frames"][0]))
                data.datasets[role] = Subset(data.datasets[role], order)
                data.summary["samples"][role] = [samples[index] for index in order]
            # A late model and last checkpoint must not substitute for best.
            with torch.no_grad():
                trainer.lightning_module.model.projection.fcs[-1].weight.zero_()
                trainer.lightning_module.model.projection.fcs[-1].bias.fill_(123)
            last_path = Path(checkpoint.last_model_path)
            if last_path == Path(checkpoint.best_model_path):
                raise AssertionError("fixture requires distinct best and last checkpoint files")
            last = torch.load(last_path, map_location="cpu", weights_only=True)
            original_bytes = last_path.read_bytes()
            last["state_dict"]["model.projection.fcs.1.weight"].zero_()
            last["state_dict"]["model.projection.fcs.1.bias"].fill_(456)
            torch.save(last, last_path)
            try:
                return original_save(output, trainer, checkpoint, loss, pretraining)
            finally:
                last_path.write_bytes(original_bytes)

        with (
            patch.object(trajectory_data, "_selected_datasets", side_effect=guard_test_records),
            patch.object(runner, "plot_rollouts", side_effect=capture_render),
            patch.object(runner, "_save_result", side_effect=distinguish_checkpoint_sources),
        ):
            cls.output = runner.run_training(write_config(cls.root, config))
        cls.config = load_experiment_config(cls.output / "config.json")
        cls.result = read_json(cls.output / "result.json")
        cls.inspection = cls.result["prediction_plots"]
        cls.records, cls.plan = load_prepared(cls.output)
        cls.catalog = {record.record_id: record for record in cls.records}

    def test_completed_run_records_independent_training_and_validation_horizons(self):
        """This test aims to verify that run_training records each inspection's configured forecast horizon.

        Test ID: PI02a
        Given: A real two-channel wave fit with history two, train rollout horizon three and validation rollout horizon two.
        When: Read prediction_plots from the completed result.
        Expect: Training targets frames 2,3,4; validation targets 2,3; both retain input frames 0,1 and their physical times.
        Why: Reusing one role's horizon would mislabel the other role's prediction inspection.
        """
        self.assertEqual(self.inspection["field"], "state")
        for role, horizon in (("train", 3), ("val", 2)):
            with self.subTest(role=role):
                info = self.inspection[role]
                field = self.catalog[info["record_id"]].fields["state"]
                self.assertEqual((info["mode"], info["horizon"]), ("rollout", horizon))
                self.assertEqual(info["input_frames"], [0, 1])
                self.assertEqual(info["target_frames"], list(range(2, 2 + horizon)))
                self.assertEqual(info["input_times"], field.times[:2].tolist())
                self.assertEqual(info["target_times"], field.times[2:2 + horizon].tolist())

    def test_selection_uses_the_smallest_record_in_each_saved_role(self):
        """This test aims to verify that prediction inspection selects the smallest saved record ID independently of dataset order.

        Test ID: PI02b
        Given: Post-fit datasets reordered by descending record ID, with distinct saved train, validation and test memberships.
        When: Read the two selected inspection identities.
        Expect: Each record/group pair is the smallest record ID in its own role and neither selected record belongs to test.
        Why: An arbitrary first batch or catalog record could choose a different trajectory or cross a scientific role boundary.
        """
        fold = self.plan.folds[0]
        self.assertEqual(self.inspection["selection"], "first_window_of_smallest_record_id")
        test_ids = {reference.record_id for reference in fold.test}
        for role in ("train", "val"):
            with self.subTest(role=role):
                expected = min(getattr(fold, role), key=lambda reference: reference.record_id)
                actual = self.inspection[role]
                self.assertEqual((actual["record_id"], actual["group_id"]),
                                 (expected.record_id, expected.group_id))
                self.assertNotIn(actual["record_id"], test_ids)

    def test_each_wave_channel_has_a_readable_png_and_complete_gif(self):
        """This test aims to verify that real prediction rendering publishes both image formats for every field channel.

        Test ID: PI02c
        Given: Completed train and validation inspections of a two-channel wave trajectory.
        When: Open each channel's manifest paths with Pillow.
        Expect: Each role has two named channels, readable PNG files and GIFs containing exactly its forecast-frame count.
        Why: A completed result must link to actual multichannel inspection artifacts, not only promise filenames.
        """
        for role in ("train", "val"):
            info = self.inspection[role]
            expected_names = self.catalog[info["record_id"]].fields["state"].channel_names
            self.assertEqual([channel["name"] for channel in info["channels"]], list(expected_names))
            self.assertEqual(len(info["channels"]), 2)
            for index, channel in enumerate(info["channels"]):
                with self.subTest(role=role, channel=index):
                    for extension in ("png", "gif"):
                        self.assertEqual(channel[extension], f"plots/predictions/{role}/channel-{index}.{extension}")
                        with Image.open(self.output / channel[extension]) as image:
                            self.assertEqual(image.format, extension.upper())
                            self.assertGreater(min(image.size), 0)
                            if extension == "gif":
                                self.assertEqual(image.n_frames, info["horizon"])
                            image.verify()

    def test_rendered_predictions_match_an_independent_best_checkpoint_forecast(self):
        """This test aims to verify that inspection predictions come from the selected best checkpoint.

        Test ID: PI02d
        Given: A completed wave fit whose live model and last checkpoint were deliberately changed to constant outputs 123 and 456 before inspection.
        When: Independently load the untouched best checkpoint and recursively forecast each selected history.
        Expect: Every rendered prediction channel exactly matches that independent CPU forecast and the manifest points to best_checkpoint.
        Why: Plotting the final in-memory model or last checkpoint could misrepresent the model selected by validation.
        """
        self.assertEqual(self.inspection["checkpoint"], self.result["best_checkpoint"])
        module = OperatorModule.load_from_checkpoint(
            self.output / self.result["best_checkpoint"],
            model=public_model(self.config), map_location="cpu", weights_only=True,
        ).eval()
        for role in ("train", "val"):
            info = self.inspection[role]
            values = self.catalog[info["record_id"]].fields["state"].values.astype(np.float32)
            history = torch.from_numpy(values[info["input_frames"]].copy()).reshape(1, 4, 8, 8)
            forecasts = []
            with torch.no_grad():
                for _ in range(info["horizon"]):
                    prediction = module.model(history)
                    forecasts.append(prediction[0].numpy())
                    history = torch.cat((history[:, 2:], prediction), dim=1)
            expected = np.stack(forecasts)
            for channel in range(2):
                with self.subTest(role=role, channel=channel):
                    np.testing.assert_array_equal(
                        self.rendered[(role, f"channel-{channel}")]["prediction"], expected[:, channel],
                    )

    def test_rendered_reference_uses_the_selected_saved_target_observations(self):
        """This test aims to verify that prediction inspection renders the selected trajectory's actual saved target values.

        Test ID: PI02e
        Given: Saved two-channel wave trajectories and the completed inspection manifest.
        When: Compare each renderer reference array to the independently loaded record at the manifest's target frames.
        Expect: Values exactly equal the saved observations after the explicit float32 training cast.
        Why: A correct prediction paired with another trajectory or offset target would make the visual error misleading.
        """
        for role in ("train", "val"):
            info = self.inspection[role]
            field = self.catalog[info["record_id"]].fields["state"]
            expected = field.values[info["target_frames"]].astype(np.float32)
            for channel in range(2):
                with self.subTest(role=role, channel=channel):
                    np.testing.assert_array_equal(
                        self.rendered[(role, f"channel-{channel}")]["reference"], expected[:, channel],
                    )

    def test_inspection_completes_without_reading_test_fields(self):
        """This test aims to verify that training and post-fit inspection never slice held-out test fields.

        Test ID: PI02f
        Given: All test records raise on field access at the selected-dataset boundary after saved-artifact verification.
        When: Complete the real fit and render its prediction artifacts.
        Expect: Successful completion, every saved test record guarded, and no test inspection entry or directory.
        Why: Automatic inspection must remain within the selected train and validation data.
        """
        self.assertEqual(self.result["status"], "completed")
        self.assertEqual(self.guarded_ids, {reference.record_id for reference in self.plan.folds[0].test})
        self.assertNotIn("test", self.inspection)
        self.assertFalse((self.output / "plots" / "predictions" / "test").exists())


class PredictionInspectionPublicationTests(unittest.TestCase):
    def test_benchmark_worker_publishes_one_step_inspections(self):
        """This test aims to verify that a shared-data benchmark worker publishes one-step prediction inspections through the common result hook.

        Test ID: PI02g
        Given: One small FNO benchmark run with scalar diffusion data and one-frame histories.
        When: Prepare shared data and complete its real worker fit.
        Expect: The completed result contains train and validation inspections targeting frame one, with readable one-frame GIFs.
        Why: The benchmark replaces run-metadata callbacks but must retain automatic prediction artifacts.
        """
        with tempfile.TemporaryDirectory(prefix="spectralop-prediction-benchmark-") as directory:
            root = Path(directory)
            config = tiny_benchmark(root)
            config["models"] = {"fno": config["models"]["fno"]}
            config["histories"] = [1]
            runs = benchmark.expand_benchmark(save_benchmark(root, config))
            benchmark.prepare_benchmark(runs)
            output = benchmark.train_benchmark_run(Path(runs[0]["output_dir"]) / "config.json")
            manifest = read_json(output / "result.json")["prediction_plots"]
            for role in ("train", "val"):
                with self.subTest(role=role):
                    self.assertEqual((manifest[role]["mode"], manifest[role]["horizon"]), ("one_step", 1))
                    self.assertEqual(manifest[role]["input_frames"], [0])
                    self.assertEqual(manifest[role]["target_frames"], [1])
                    with Image.open(output / manifest[role]["channels"][0]["gif"]) as image:
                        self.assertEqual(image.n_frames, 1)

    def test_nonzero_rank_does_not_enter_prediction_or_result_publication(self):
        """This test aims to verify that _save_result performs no publication on nonzero ranks.

        Test ID: PI02h
        Given: A nonzero-rank trainer with no logger or model, and a prediction writer that deliberately raises if called.
        When: Request result publication.
        Expect: The call returns without entering the writer or creating the output directory.
        Why: Distributed workers must not race to render and publish the same result artifacts.
        """
        with tempfile.TemporaryDirectory(prefix="spectralop-prediction-rank-") as directory:
            output = Path(directory) / "unused"
            with patch.object(runner, "_save_prediction_plots", side_effect=AssertionError("wrong rank rendered")):
                runner._save_result(output, SimpleNamespace(is_global_zero=False), None, "mse", {"epochs": 0})
            self.assertFalse(output.exists())

    def test_prediction_failure_prevents_a_completed_result(self):
        """This test aims to verify that _save_result does not declare completion after prediction inspection fails.

        Test ID: PI02i
        Given: A rank-zero trainer, a successful loss-plot stub and a prediction writer that raises an intentional rendering failure.
        When: Publish the result.
        Expect: The failure propagates and result.json is absent.
        Why: A completed run must not advertise missing required prediction artifacts.
        """
        with tempfile.TemporaryDirectory(prefix="spectralop-prediction-failure-") as directory:
            output = Path(directory)
            trainer = SimpleNamespace(is_global_zero=True, logger=Mock(),
                                      lightning_module=SimpleNamespace(hparams=SimpleNamespace(
                                          mode="one_step", validation_mode="one_step")))
            with (
                patch.object(runner, "_save_loss_plot"),
                patch.object(runner, "_save_prediction_plots", side_effect=RuntimeError("intentional rendering failure")),
                self.assertRaisesRegex(RuntimeError, "intentional rendering failure"),
            ):
                runner._save_result(output, trainer, None, "mse", {"epochs": 0})
            self.assertFalse((output / "result.json").exists())


_PREDICTION_RANK_PROBE = """
import sys
import lightning.pytorch as pl
import spectralop.training.callbacks as training_callbacks

class PredictionProbe(pl.Callback):
    def on_fit_end(self, trainer, module):
        entry = sys.modules['__main__']
        original = entry._save_prediction_plots
        def observed(output, active_trainer, checkpoint):
            with Path(os.environ['SPECTRALOP_PREDICTION_CALLS']).open('a') as stream:
                stream.write(json.dumps({'rank': active_trainer.global_rank}) + '\\n')
            return original(output, active_trainer, checkpoint)
        entry._save_prediction_plots = observed

original_callbacks = training_callbacks.training_callbacks
def prediction_callbacks(config):
    callbacks, checkpoint = original_callbacks(config)
    return [*callbacks, PredictionProbe()], checkpoint
training_callbacks.training_callbacks = prediction_callbacks
"""


class DistributedPredictionInspectionTests(unittest.TestCase):
    def test_two_rank_fit_renders_and_publishes_once_after_training(self):
        """This test aims to verify that a real two-rank CPU fit renders prediction inspections once on global rank zero.

        Test ID: PI03a
        Given: A two-process FNO experiment with one-step train/validation data and a worker probe around the actual prediction writer.
        When: Launch the full CLI through torchrun and finish post-fit rendering after distributed training.
        Expect: Exactly one writer call reports rank zero; one completed result links to readable train and validation PNG/GIF pairs.
        Why: Rank checks and device handling must still work after Lightning finishes and tears down the distributed fit.
        """
        with tempfile.TemporaryDirectory(prefix="spectralop-prediction-ddp-") as directory:
            root = Path(directory)
            config = distributed_tests.distributed_config(root)
            marker = root / "prediction-calls.jsonl"
            probe = distributed_tests._EXECUTION_PROBE + _PREDICTION_RANK_PROBE
            with patch.object(distributed_tests, "_EXECUTION_PROBE", probe):
                process = distributed_tests.invoke_distributed_cli(
                    root, config, torchrun=True,
                    extra_environment={"SPECTRALOP_PREDICTION_CALLS": str(marker)},
                )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertEqual([json.loads(line) for line in marker.read_text().splitlines()], [{"rank": 0}])
            output = root / "run"
            result = read_json(output / "result.json")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(read_json(output / "run.json")["world_size"], 2)
            for role in ("train", "val"):
                for extension in ("png", "gif"):
                    with self.subTest(role=role, extension=extension):
                        path = result["prediction_plots"][role]["channels"][0][extension]
                        with Image.open(output / path) as image:
                            self.assertEqual(image.format, extension.upper())
                            image.verify()


if __name__ == "__main__":
    unittest.main()
