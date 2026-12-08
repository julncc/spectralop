"""Verify self-contained experiment data, settings and portable saved results."""

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from datum.config import GeneratedSourceConfig
from datum.preparation import load_prepared, prepare_generated

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training import runner, trajectory_data
from spectralop.training.configuration import load_experiment_config, split_config
from spectralop.training.module import OperatorModule
from test_experiment_run import public_model, run_config, write_config


def artifact_bytes(root):
    """Read only the canonical files that define a Datum preparation."""
    paths = [root / name for name in ("preparation.json", "split.csv", "folds.csv")]
    paths.extend(path for path in (root / "data").rglob("*") if path.is_file())
    return {str(path.relative_to(root)): path.read_bytes() for path in paths}


class ExperimentStorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-storage-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.request = run_config(self.root)
        self.source = self.root / "source"
        self.request["data"]["path"] = str(self.source)
        self.output = Path(self.request["output_dir"])
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def data_module(self):
        path = write_config(self.root, self.request)
        return trajectory_data.TrajectoryData(load_experiment_config(path))

    def prepare_source(self):
        generation = self.request["data"]["generate"]
        prepare_generated(
            GeneratedSourceConfig(**generation["source"]), self.source,
            split=split_config(generation["split"]),
        )

    def test_missing_source_is_generated_inside_experiment(self):
        """This test aims to verify that TrajectoryData generates missing scientific data in the experiment folder.

        Test ID: ES01a
        Given: An absent external source path and an explicit six-trajectory diffusion recipe.
        When: Prepare a new experiment.
        Expect: Six records and three folds load from the experiment root, with no external source folder created.
        Why: A completed experiment must own its scientific arrays instead of depending on another generated location.
        """
        self.data_module().prepare_data()
        records, plan = load_prepared(self.output)
        self.assertEqual(len(records), 6)
        self.assertEqual(len(plan.folds), 3)
        self.assertTrue((self.output / "data").is_dir())
        self.assertFalse(self.source.exists())

    def test_omitted_source_path_generates_at_experiment_root(self):
        """This test aims to verify that TrajectoryData supports generation without a separate data path.

        Test ID: ES01b
        Given: A generation recipe with data.path omitted.
        When: Resolve settings and prepare the experiment.
        Expect: A complete Datum preparation at output_dir.
        Why: The ordinary generated-data workflow should require only one output location.
        """
        del self.request["data"]["path"]
        self.data_module().prepare_data()
        self.assertEqual(len(load_prepared(self.output)[0]), 6)

    def test_import_preserves_scientific_artifact_bytes(self):
        """This test aims to verify that TrajectoryData imports existing scientific artifacts without rewriting them.

        Test ID: ES01c
        Given: A verified preparation containing arrays, scientific metadata and saved fold CSVs.
        When: Prepare a new experiment using that source.
        Expect: Every canonical destination file has exactly the source bytes.
        Why: Reuse must preserve the data identity and authoritative split rather than regenerating either.
        """
        self.prepare_source()
        expected = artifact_bytes(self.source)
        self.data_module().prepare_data()
        self.assertEqual(artifact_bytes(self.output), expected)

    def test_import_excludes_previous_training_artifacts(self):
        """This test aims to verify that TrajectoryData imports only scientific preparation artifacts.

        Test ID: ES01d
        Given: A source preparation also containing an old config, run result, checkpoint and metrics folder.
        When: Prepare a new experiment from that source.
        Expect: Scientific data is copied but old training artifacts are absent and config.json describes the new run.
        Why: A reused experiment's trained weights and completion markers must not be mistaken for this run's results.
        """
        self.prepare_source()
        (self.source / "config.json").write_text('{"old": true}', encoding="utf-8")
        (self.source / "result.json").write_text('{"status": "completed"}', encoding="utf-8")
        for name in ("checkpoints", "metrics"):
            (self.source / name).mkdir()
            (self.source / name / "old.txt").write_text("old result", encoding="utf-8")
        self.data_module().prepare_data()
        self.assertFalse((self.output / "result.json").exists())
        self.assertFalse((self.output / "checkpoints").exists())
        self.assertFalse((self.output / "metrics").exists())
        saved = json.loads((self.output / "config.json").read_text())
        self.assertEqual(saved["seed"], self.request["seed"])
        self.assertNotIn("old", saved)

    def test_copy_is_independent_of_later_source_edits(self):
        """This test aims to verify that TrajectoryData creates independent files rather than links to source data.

        Test ID: ES01e
        Given: An experiment imported from a valid preparation.
        When: Overwrite a source array after the import.
        Expect: Destination artifact bytes remain unchanged and its records still load successfully.
        Why: Modifying a shared source must not silently alter an experiment that has already recorded its data identity.
        """
        self.prepare_source()
        self.data_module().prepare_data()
        expected = artifact_bytes(self.output)
        array = next((self.source / "data").rglob("*.npy"))
        array.write_bytes(b"changed source")
        self.assertEqual(artifact_bytes(self.output), expected)
        self.assertEqual(len(load_prepared(self.output)[0]), 6)

    def test_setup_reads_owned_data_after_source_removal(self):
        """This test aims to verify that TrajectoryData.setup reads only the experiment's preparation.

        Test ID: ES01f
        Given: Imported data followed by deletion of the original source directory.
        When: Set up a data module using the unchanged original configuration.
        Expect: Four training and four validation pairs load from the owned experiment data.
        Why: Every distributed rank must derive its data location from output_dir rather than a source path or rank-zero mutation.
        """
        self.prepare_source()
        data = self.data_module()
        data.prepare_data()
        shutil.rmtree(self.source)
        data.trainer = SimpleNamespace(world_size=1)
        data.setup("fit")
        self.assertEqual(len(data.datasets["train"]), 4)
        self.assertEqual(len(data.datasets["val"]), 4)

    def test_saved_configuration_uses_relative_experiment_paths(self):
        """This test aims to verify that TrajectoryData saves portable operational paths.

        Test ID: ES01g
        Given: Absolute requested source and experiment paths.
        When: Prepare the experiment and read config.json.
        Expect: output_dir and data.path both equal '.', while model and scientific settings are retained.
        Why: Moving the experiment folder must not leave its operational settings pointing to an earlier location.
        """
        data = self.data_module()
        data.prepare_data()
        saved = json.loads((self.output / "config.json").read_text())
        self.assertEqual(saved["output_dir"], ".")
        self.assertEqual(saved["data"]["path"], ".")
        self.assertEqual(saved["model"], data.config["model"])
        self.assertEqual(saved["data"]["generate"], data.config["data"]["generate"])

    def test_request_snapshot_preserves_original_source_location(self):
        """This test aims to verify that TrajectoryData records the original resolved request separately.

        Test ID: ES01h
        Given: A resolved request naming a source outside output_dir.
        When: Prepare the experiment and read request.json.
        Expect: The complete original resolved configuration, including its absolute source and output paths.
        Why: Portable settings must not erase the provenance of an imported or originally requested data location.
        """
        data = self.data_module()
        expected = copy.deepcopy(data.config)
        data.prepare_data()
        self.assertEqual(json.loads((self.output / "request.json").read_text()), expected)

    def test_preparation_does_not_mutate_caller_configuration(self):
        """This test aims to verify that TrajectoryData leaves its caller's resolved configuration unchanged.

        Test ID: ES01i
        Given: A resolved request retained by the caller before preparation.
        When: Generate the experiment and save portable settings.
        Expect: The original dictionary remains exactly equal to its independent snapshot.
        Why: Mutating only rank zero's configuration would make distributed ranks derive different inputs or metadata.
        """
        data = self.data_module()
        expected = copy.deepcopy(data.config)
        data.prepare_data()
        self.assertEqual(data.config, expected)

    def test_existing_destination_is_refused_before_any_data_operation(self):
        """This test aims to verify that TrajectoryData refuses an existing experiment before copying or generating.

        Test ID: ES01j
        Given: An output directory containing a sentinel and both data operations patched to fail if called.
        When: Prepare the experiment.
        Expect: FileExistsError naming the existing output and unchanged sentinel contents.
        Why: Starting a fresh run must not overwrite or extend an existing experiment.
        """
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("existing experiment", encoding="utf-8")
        with (
            patch.object(trajectory_data, "prepare_generated", side_effect=AssertionError("generation called")),
            patch.object(trajectory_data.shutil, "copytree", side_effect=AssertionError("copy called")),
            self.assertRaisesRegex(FileExistsError, "output directory already exists"),
        ):
            self.data_module().prepare_data()
        self.assertEqual(sentinel.read_text(), "existing experiment")

    def test_corrupted_source_is_refused_without_modification(self):
        """This test aims to verify that TrajectoryData preserves a corrupted existing source and refuses its import.

        Test ID: ES01k
        Given: A source array's bytes no longer match its saved checksum.
        When: Prepare an experiment with generation patched to fail if attempted.
        Expect: A checksum error, unchanged corrupted source bytes and no destination preparation.
        Why: Existing scientific data must never be repaired or regenerated silently during import.
        """
        self.prepare_source()
        array = next((self.source / "data").rglob("*.npy"))
        array.write_bytes(b"invalid scientific array")
        expected = artifact_bytes(self.source)
        with (
            patch.object(trajectory_data, "prepare_generated", side_effect=AssertionError("generation called")),
            self.assertRaisesRegex(ValueError, "array checksum mismatch"),
        ):
            self.data_module().prepare_data()
        self.assertEqual(artifact_bytes(self.source), expected)
        self.assertFalse(self.output.exists())

    def test_import_checks_requested_source_before_copying(self):
        """This test aims to verify that TrajectoryData rejects scientific source mismatches before import.

        Test ID: ES01l
        Given: A verified source but a requested generation seed different from its saved seed.
        When: Prepare the experiment with copying patched to fail if attempted.
        Expect: ValueError naming data.generate.source and no output folder.
        Why: An experiment must not claim that copied arrays were generated from a different scientific request.
        """
        self.prepare_source()
        self.request["data"]["generate"]["source"]["generation_seed"] += 1
        with (
            patch.object(trajectory_data.shutil, "copytree", side_effect=AssertionError("copy called")),
            self.assertRaisesRegex(ValueError, "data.generate.source"),
        ):
            self.data_module().prepare_data()
        self.assertFalse(self.output.exists())

    def test_copy_manifest_must_match_verified_source_identity(self):
        """This test aims to verify that TrajectoryData detects a changed preparation manifest during import.

        Test ID: ES01m
        Given: A copy operation appends harmless JSON whitespace only to the destination preparation manifest.
        When: Prepare the experiment from an otherwise valid source.
        Expect: ValueError stating that the copied preparation differs from the verified source.
        Why: A semantically loadable copy must still retain the exact manifest identity recorded for its source.
        """
        self.prepare_source()
        original = shutil.copy2

        def changed_copy(source, destination, **kwargs):
            result = original(source, destination, **kwargs)
            if Path(destination).name == "preparation.json":
                with Path(destination).open("a", encoding="utf-8") as stream:
                    stream.write("\n")
            return result

        with (
            patch.object(trajectory_data.shutil, "copy2", side_effect=changed_copy),
            self.assertRaisesRegex(ValueError, "copied preparation differs"),
        ):
            self.data_module().prepare_data()
        self.assertFalse((self.output / "result.json").exists())

    def test_failed_copy_retains_partial_artifacts_without_completion(self):
        """This test aims to verify that TrajectoryData preserves an interrupted import for diagnosis.

        Test ID: ES01n
        Given: Array copying succeeds but copying a root metadata file raises OSError.
        When: Prepare the experiment.
        Expect: The error propagates, copied arrays remain and no result.json is published.
        Why: A partial import must be distinguishable from a completed experiment without erasing failure evidence.
        """
        self.prepare_source()
        with (
            patch.object(trajectory_data.shutil, "copy2", side_effect=OSError("copy failed")),
            self.assertRaisesRegex(OSError, "copy failed"),
        ):
            self.data_module().prepare_data()
        self.assertTrue((self.output / "data").is_dir())
        self.assertFalse((self.output / "result.json").exists())

    def test_moved_experiment_restores_data_and_trained_predictions(self):
        """This test aims to verify that a moved experiment restores its scientific data and trained model predictions.

        Test ID: ES01o
        Given: A completed imported-data experiment with saved configuration and best checkpoint.
        When: Remove the import source, move the experiment, rebuild from its relocated config and restore its checkpoint.
        Expect: Records still load and CPU predictions equal those obtained before moving the folder exactly.
        Why: The experiment folder must contain the data, architecture and learned state needed for later evaluation.
        """
        self.prepare_source()
        output = runner.run_training(write_config(self.root, self.request))
        config = load_experiment_config(output / "config.json")
        result = json.loads((output / "result.json").read_text())
        inputs = torch.sin(torch.arange(64, dtype=torch.float32)).reshape(1, 1, 8, 8)
        model = OperatorModule.load_from_checkpoint(
            output / result["best_checkpoint"], model=public_model(config),
            map_location="cpu", weights_only=False,
        ).eval()
        with torch.no_grad():
            expected = model(inputs)
        shutil.rmtree(self.source)
        moved = self.root / "moved-experiment"
        output.rename(moved)
        config = load_experiment_config(moved / "config.json")
        self.assertEqual(config["output_dir"], str(moved))
        self.assertEqual(config["data"]["path"], str(moved))
        self.assertEqual(len(load_prepared(moved)[0]), 6)
        restored = OperatorModule.load_from_checkpoint(
            moved / result["best_checkpoint"], model=public_model(config),
            map_location="cpu", weights_only=False,
        ).eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)

    def test_plot_failure_keeps_training_artifacts_without_completed_result(self):
        """This test aims to verify that run_training marks completion only after saving the loss plot.

        Test ID: ES01p
        Given: A real one-epoch experiment whose loss-plot operation is patched to raise OSError.
        When: Run training to the plotting stage.
        Expect: Scientific data, settings, checkpoints and metric CSV remain, but no completed result.json exists.
        Why: A run missing a required inspection artifact must not be published as a complete experiment.
        """
        with (
            patch.object(runner, "plot_training_losses", side_effect=OSError("plot failed")),
            self.assertRaisesRegex(OSError, "plot failed"),
        ):
            runner.run_training(write_config(self.root, self.request))
        self.assertEqual(len(load_prepared(self.output)[0]), 6)
        self.assertTrue((self.output / "config.json").is_file())
        self.assertTrue((self.output / "request.json").is_file())
        self.assertTrue((self.output / "metrics" / "metrics.csv").is_file())
        self.assertTrue(any((self.output / "checkpoints").glob("*.ckpt")))
        self.assertFalse((self.output / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
