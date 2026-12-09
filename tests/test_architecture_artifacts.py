"""Verify architecture reports produced by real standalone and staged benchmark fits."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest

import torch
from datum.preparation import load_prepared

from spectralop.training import benchmark, runner
from spectralop.training.configuration import load_experiment_config
from spectralop.training.evaluate import _load_model, _read_fit
from spectralop.training.trajectory_data import _preparation_checksum
from test_benchmark_run import save_benchmark, tiny_benchmark
from test_experiment_run import public_model, run_config, write_config


def read_json(path):
    return json.loads(path.read_text())


def real_parameter_count(model):
    """Count real scalar degrees of freedom, excluding nonparameter buffers."""
    return sum(parameter.numel() * (2 if parameter.is_complex() else 1)
               for parameter in model.parameters())


def saved_evaluation_model(output):
    """Use the evaluator's actual portable config and checkpoint loading path."""
    _, plan = load_prepared(output)
    fit = _read_fit(output, output, plan, _preparation_checksum(output))
    return _load_model(fit, torch.device("cpu"))


@contextmanager
def relocated_directory(source, destination):
    """Move one fixture temporarily while leaving independent tests its original path."""
    source.rename(destination)
    try:
        yield destination
    finally:
        destination.rename(source)


class ArchitectureArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-architecture-artifacts-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        standalone_root = cls.root / "standalone"
        standalone_root.mkdir()
        standalone_config = run_config(standalone_root)
        cls.standalone = runner.run_training(write_config(standalone_root, standalone_config))
        cls.standalone_result = read_json(cls.standalone / "result.json")

        shared_root = cls.root / "benchmark"
        shared_root.mkdir()
        campaign = tiny_benchmark(shared_root)
        campaign["models"] = {"lsno": campaign["models"]["lsno"]}
        campaign["histories"] = [2]
        campaign["data"]["parameters"]["T"] = 4
        campaign["pretraining"] = {"epochs": 1}
        runs = benchmark.expand_benchmark(save_benchmark(shared_root, campaign))
        benchmark.prepare_benchmark(runs)
        run, = runs
        cls.shared_source = Path(run["data"]["path"])
        cls.shared = benchmark.train_benchmark_run(Path(run["output_dir"]) / "config.json")
        cls.shared_result = read_json(cls.shared / "result.json")
        cls.pretraining = cls.shared / "pretraining"

    def checkpoint(self, path):
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_standalone_fit_publishes_its_resolved_architecture(self):
        """This test aims to verify that run_training writes a model architecture report inside the completed experiment.

        Test ID: ARM02a
        Given: A real one-epoch FNO fit on an 8-by-8 diffusion preparation.
        When: Read architecture.json from the experiment root.
        Expect: Version one identifies family fno, joint_training stage and spatial shape [8,8], with no transport component.
        Why: A saved experiment needs an inspectable description of the actual model used by Lightning.
        """
        report = read_json(self.standalone / "architecture.json")
        self.assertEqual((report["version"], report["family"], report["stage"], report["spatial_shape"]),
                         (1, "fno", "joint_training", [8, 8]))
        self.assertIsNone(report["transport"])

    def test_standalone_checkpoints_embed_the_published_report(self):
        """This test aims to verify that standalone best and last checkpoints retain the same architecture report as their experiment.

        Test ID: ARM02b
        Given: A completed FNO fit with architecture.json and saved best and last checkpoints.
        When: Read resolved_architecture from each checkpoint.
        Expect: Both dictionaries exactly equal the published JSON report.
        Why: Moving a checkpoint separately must not discard its recorded architecture meaning.
        """
        report = read_json(self.standalone / "architecture.json")
        for key in ("best_checkpoint", "last_checkpoint"):
            with self.subTest(checkpoint=key):
                saved = self.checkpoint(self.standalone / self.standalone_result[key])
                self.assertEqual(saved["resolved_architecture"], report)

    def test_standalone_counts_match_independent_model_parameters(self):
        """This test aims to verify that the standalone report counts model parameters with complex values represented by two real scalars.

        Test ID: ARM02c
        Given: A saved FNO constructor and its published architecture report.
        When: Rebuild the public model and independently count its parameter scalars.
        Expect: Total, current-trainable and core counts equal the independent count, with predictor reported as None.
        Why: Complex Fourier weights and nonparameter buffers must not produce misleading model-size comparisons.
        """
        config = load_experiment_config(self.standalone / "config.json")
        expected = real_parameter_count(public_model(config))
        counts = read_json(self.standalone / "architecture.json")["parameter_counts"]
        self.assertEqual(counts["total"], expected)
        self.assertEqual(counts["current_trainable"], expected)
        self.assertEqual(counts["core"], {"total": expected, "current_trainable": expected})
        self.assertIsNone(counts["predictor"])

    def test_benchmark_worker_publishes_architecture_inside_its_run(self):
        """This test aims to verify that benchmark fitting retains architecture publication when it replaces the ordinary metadata callback.

        Test ID: ARM02d
        Given: A real LSNO worker using one preparation shared at its parent case directory.
        When: Read the worker's architecture.json after joint training.
        Expect: The report identifies lsno and joint_training inside the worker run, with no architecture.json written to the shared preparation root.
        Why: A case may contain several architectures, and replacing RunMetadata must not remove the independent architecture callback.
        """
        report = read_json(self.shared / "architecture.json")
        self.assertEqual((report["family"], report["stage"]), ("lsno", "joint_training"))
        self.assertFalse((self.shared_source / "architecture.json").exists())

    def test_benchmark_checkpoints_embed_the_worker_report(self):
        """This test aims to verify that benchmark checkpoints embed the same architecture metadata as the individual worker run.

        Test ID: ARM02e
        Given: An LSNO benchmark worker's architecture.json and best and last checkpoints.
        When: Read each checkpoint's resolved_architecture entry.
        Expect: Both reports exactly equal the worker's published JSON.
        Why: Shared-data execution must preserve the same self-describing checkpoint contract as standalone fitting.
        """
        report = read_json(self.shared / "architecture.json")
        for key in ("best_checkpoint", "last_checkpoint"):
            with self.subTest(checkpoint=key):
                saved = self.checkpoint(self.shared / self.shared_result[key])
                self.assertEqual(saved["resolved_architecture"], report)

    def test_transport_stage_publishes_its_own_architecture_report(self):
        """This test aims to verify that actual transport pretraining publishes a separate architecture report before joint training.

        Test ID: ARM02f
        Given: One transport-only epoch followed by an LSNO joint-training epoch.
        When: Read pretraining/architecture.json after both stages complete.
        Expect: Version one identifies lsno, transport_pretraining and spatial shape [8,8], with a recorded transport component.
        Why: The initial stage must remain distinguishable from later fitting even though it shares the same model instance.
        """
        report = read_json(self.pretraining / "architecture.json")
        self.assertEqual((report["version"], report["family"], report["stage"], report["spatial_shape"]),
                         (1, "lsno", "transport_pretraining", [8, 8]))
        self.assertIsInstance(report["transport"], dict)

    def test_transport_report_counts_the_frozen_correction_core(self):
        """This test aims to verify that pretraining reports the full structural model while marking the correction core untrainable.

        Test ID: ARM02g
        Given: An LSNO transport stage whose caller freezes the correction core before Lightning begins.
        When: Compare its report against independent core and predictor parameter counts.
        Expect: Total counts include both children; current-trainable counts include only the predictor, with core current_trainable zero.
        Why: Excluding frozen parameters from total capacity would confuse architecture size with stage-specific optimization.
        """
        config = read_json(self.shared / "config.json")
        model = public_model(config)
        core = real_parameter_count(model.core)
        predictor = real_parameter_count(model.predictor)
        counts = read_json(self.pretraining / "architecture.json")["parameter_counts"]
        self.assertEqual(counts["total"], core + predictor)
        self.assertEqual(counts["current_trainable"], predictor)
        self.assertEqual(counts["core"], {"total": core, "current_trainable": 0})
        self.assertEqual(counts["predictor"], {"total": predictor, "current_trainable": predictor})

    def test_transport_checkpoint_retains_its_stage_report(self):
        """This test aims to verify that the transport checkpoint embeds its original frozen-stage architecture report.

        Test ID: ARM02h
        Given: A completed transport checkpoint followed by joint training that reenables the correction core.
        When: Read resolved_architecture from pretraining/checkpoints/last.ckpt.
        Expect: It equals pretraining/architecture.json exactly.
        Why: Later stage changes must not mutate or replace the recorded meaning of an earlier checkpoint.
        """
        checkpoint = self.checkpoint(self.pretraining / "checkpoints" / "last.ckpt")
        self.assertEqual(checkpoint["resolved_architecture"], read_json(self.pretraining / "architecture.json"))

    def test_joint_report_observes_restored_core_trainability(self):
        """This test aims to verify that joint architecture reporting observes the correction core after transport pretraining restores its flags.

        Test ID: ARM02i
        Given: A staged LSNO fit with independent public-model core and predictor counts.
        When: Read the joint-training architecture report.
        Expect: The full core and predictor counts are trainable, and their sum equals the reported total.
        Why: Reusing a frozen pretraining report would misdescribe the model optimized during joint fitting.
        """
        model = public_model(read_json(self.shared / "config.json"))
        core = real_parameter_count(model.core)
        predictor = real_parameter_count(model.predictor)
        counts = read_json(self.shared / "architecture.json")["parameter_counts"]
        self.assertEqual(counts["total"], core + predictor)
        self.assertEqual(counts["current_trainable"], core + predictor)
        self.assertEqual(counts["core"], {"total": core, "current_trainable": core})
        self.assertEqual(counts["predictor"], {"total": predictor, "current_trainable": predictor})

    def test_relocation_preserves_published_and_embedded_architecture(self):
        """This test aims to verify that moving a completed experiment preserves its architecture artifacts unchanged.

        Test ID: ARM02j
        Given: A completed FNO experiment with architecture.json and an embedded checkpoint report.
        When: Move the whole directory and inspect both saved representations at the new location.
        Expect: JSON bytes and the checkpoint's resolved_architecture remain exactly unchanged.
        Why: Architecture metadata must travel with an experiment without depending on its original absolute path.
        """
        before = (self.standalone / "architecture.json").read_bytes()
        report = json.loads(before)
        with relocated_directory(self.standalone, self.root / "moved-artifacts") as moved:
            self.assertEqual((moved / "architecture.json").read_bytes(), before)
            checkpoint = self.checkpoint(moved / self.standalone_result["best_checkpoint"])
            self.assertEqual(checkpoint["resolved_architecture"], report)

    def test_relocated_report_does_not_change_checkpoint_prediction_replay(self):
        """This test aims to verify that the existing evaluation loader restores identical predictions after an architecture-reporting experiment moves.

        Test ID: ARM02k
        Given: A trained FNO checkpoint and a fixed 8-by-8 sinusoidal input.
        When: Load through the evaluator before and after moving the complete experiment directory.
        Expect: CPU predictions agree exactly using the relocated config and checkpoint.
        Why: Adding inspection metadata must not break portable reconstruction or alter trained outputs.
        """
        inputs = torch.sin(torch.arange(64, dtype=torch.float32)).reshape(1, 1, 8, 8)
        with torch.inference_mode():
            expected = saved_evaluation_model(self.standalone)(inputs)
        with relocated_directory(self.standalone, self.root / "moved-predictions") as moved:
            with torch.inference_mode():
                actual = saved_evaluation_model(moved)(inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
