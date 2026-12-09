"""Real staged fits verify train-only transport warm-up and joint continuation."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import torch

from datum.preparation import load_prepared, prepare_generated
from spectralop.training import benchmark, runner, trajectory_data
from spectralop.training.configuration import load_experiment_config
from test_benchmark_run import save_benchmark, tiny_benchmark
from test_experiment_distributed import _cli_context, _run_cli_processes
from test_experiment_run import file_bytes, public_model, run_config, write_config


def pretraining_config(root, *, family="lsno", output="run"):
    """Use ten input frames and two next-frame windows per saved trajectory."""
    config = run_config(root, family=family, output=output, history=10)
    config["data"]["generate"]["source"]["parameters"]["T"] = 12
    config["pretraining"] = {"epochs": 2}
    config["training"].update(loss="mse", velocity_weight=0.001)
    return config


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class PretrainingRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-pretraining-run-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.runs = {}
        for family in ("lsno", "lfno"):
            root = cls.root / family
            root.mkdir()
            config = pretraining_config(root, family=family)
            pl.seed_everything(config["seed"], workers=True)
            model = public_model(config)
            initial = {
                "model." + name: value.detach().clone()
                for name, value in model.named_parameters()
            }
            selected_roles = []
            original_pairs = trajectory_data.trajectory_pairs

            def observed_pairs(*args, **kwargs):
                datasets, description = original_pairs(*args, **kwargs)
                selected_roles.append({
                    role: [dataset.sample_info(i) for i in range(len(dataset))]
                    for role, dataset in datasets.items()
                })
                return datasets, description

            with patch.object(
                trajectory_data, "prepare_generated", wraps=prepare_generated
            ) as generate, patch.object(
                trajectory_data, "trajectory_pairs", side_effect=observed_pairs
            ):
                output = runner.run_training(write_config(root, config))
            pretraining = output / "pretraining"
            cls.runs[family] = {
                "config": config,
                "initial": initial,
                "output": output,
                "generation_calls": generate.call_count,
                "selected_roles": selected_roles,
                "pretraining_result": json.loads((pretraining / "result.json").read_text()),
                "pretraining_checkpoint": read_checkpoint(pretraining / "checkpoints" / "last.ckpt"),
                "joint_result": json.loads((output / "result.json").read_text()),
                "joint_checkpoint": read_checkpoint(output / "checkpoints" / "last.ckpt"),
            }

    def test_pretraining_pairs_only_use_saved_training_memberships(self):
        """This test aims to verify that pretraining slices only the selected fold's training trajectories.

        Test ID: PR01a
        Given: Six twelve-frame trajectories split into two train, two validation and two test records.
        When: Run LSNO and LFNO with ten-frame histories and inspect the first stage's actual pair construction.
        Expect: Only the train role exists, all pair identities belong to its saved records, and none belongs to validation or test.
        Why: Transport warm-up must not give the learned predictor access to held-out training windows.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                first = run["selected_roles"][0]
                self.assertEqual(set(first), {"train"})
                _, plan = load_prepared(run["output"])
                fold = plan.folds[0]
                allowed = {record.record_id for record in fold.train}
                held_out = {record.record_id for record in (*fold.val, *fold.test)}
                actual = {sample["record_id"] for sample in first["train"]}
                self.assertEqual(actual, allowed)
                self.assertTrue(actual.isdisjoint(held_out))

    def test_pretraining_visits_every_valid_history_window(self):
        """This test aims to verify that pretraining includes every consecutive ten-frame input and next-frame target.

        Test ID: PR01b
        Given: Two training trajectories each contain twelve saved frames.
        When: Inspect the pretraining dataset's source-frame manifest.
        Expect: Each trajectory supplies inputs zero through nine targeting ten and inputs one through ten targeting eleven.
        Why: A fixed history length must not become one fixed window position or omit later valid observations.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                samples = run["selected_roles"][0]["train"]
                grouped = {}
                for sample in samples:
                    grouped.setdefault(sample["record_id"], []).append(
                        (sample["input_frames"], sample["target_frame"])
                    )
                self.assertEqual(len(grouped), 2)
                for windows in grouped.values():
                    self.assertEqual(windows, [(list(range(10)), 10), (list(range(1, 11)), 11)])

    def test_two_stages_generate_the_scientific_preparation_once(self):
        """This test aims to verify that a two-stage run creates the Datum preparation only once.

        Test ID: PR01c
        Given: Missing source and output directories for an LSNO or LFNO experiment.
        When: Complete two transport epochs followed by one joint epoch.
        Expect: The real prepare_generated function is called exactly once per experiment.
        Why: Starting a second Trainer must not reserve or regenerate an already prepared experiment.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                self.assertEqual(run["generation_calls"], 1)

    def test_pretraining_leaves_all_correction_parameters_unchanged(self):
        """This test aims to verify that transport pretraining leaves the correction core's parameter values untouched.

        Test ID: PR01d
        Given: Independently initialized LSNO and LFNO models with the same configured seed as their runs.
        When: Compare every core parameter to the saved checkpoint after two pretraining epochs.
        Expect: All core parameter tensors are exactly equal to their initial values.
        Why: A transport-only objective must not silently optimize or regularize the correction network.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                actual = run["pretraining_checkpoint"]["state_dict"]
                core = {name: value for name, value in run["initial"].items() if name.startswith("model.core.")}
                self.assertTrue(core)
                for name, value in core.items():
                    torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

    def test_pretraining_updates_the_transport_predictor(self):
        """This test aims to verify that transport pretraining performs a real predictor update.

        Test ID: PR01e
        Given: LSNO and LFNO predictors initialized independently using the run's seed.
        When: Compare predictor parameters with their two-epoch pretraining checkpoints.
        Expect: At least one predictor parameter changes in each family.
        Why: Saved stage artifacts alone would not establish that the alignment objective trains transport.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                actual = run["pretraining_checkpoint"]["state_dict"]
                self.assertTrue(any(
                    not torch.equal(value, actual[name])
                    for name, value in run["initial"].items()
                    if name.startswith("model.predictor.")
                ))

    def test_joint_training_reenables_correction_updates(self):
        """This test aims to verify that the joint stage trains the correction core after transport warm-up.

        Test ID: PR01f
        Given: Completed LSNO and LFNO transport checkpoints with untouched core parameters.
        When: Compare those parameters with the subsequent joint-stage checkpoints.
        Expect: At least one correction parameter changes during joint training.
        Why: A pretraining freeze must not accidentally disable the correction network for the full experiment.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                before = run["pretraining_checkpoint"]["state_dict"]
                after = run["joint_checkpoint"]["state_dict"]
                self.assertTrue(any(
                    not torch.equal(before[name], after[name])
                    for name in run["initial"] if name.startswith("model.core.")
                ))

    def test_joint_optimizer_has_fresh_step_counters(self):
        """This test aims to verify that joint training starts a fresh optimizer after pretraining.

        Test ID: PR01g
        Given: Four training windows, batch size two, two pretraining epochs and one joint epoch.
        When: Read Adam-family step counters from the stage checkpoints.
        Expect: All pretraining states count four updates while all joint states count two updates.
        Why: Reusing transport optimizer moments or counters would change the requested joint-training recipe.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                for stage, expected in (("pretraining", 4), ("joint", 2)):
                    states = run[f"{stage}_checkpoint"]["optimizer_states"][0]["state"]
                    self.assertTrue(states)
                    self.assertEqual({int(value["step"]) for value in states.values()}, {expected})

    def test_pretraining_metrics_contain_no_validation_scores(self):
        """This test aims to verify that transport pretraining records training metrics without validation selection.

        Test ID: PR01h
        Given: A completed two-epoch transport stage with its own CSVLogger output.
        When: Read the stage's actual CSV rows.
        Expect: Two finite training losses and no column whose name begins with val_.
        Why: The warm-up stage must not inspect validation losses to select its checkpoint or stop early.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                rows = read_rows(run["output"] / "pretraining" / "metrics" / "metrics.csv")
                losses = [float(row["train_loss"]) for row in rows if row.get("train_loss")]
                self.assertEqual(len(losses), 2)
                self.assertTrue(torch.isfinite(torch.tensor(losses)).all())
                self.assertFalse(any(name.startswith("val_") for row in rows for name in row))

    def test_joint_setup_adds_validation_without_test_pairs(self):
        """This test aims to verify that joint training loads validation pairs only after transport pretraining finishes.

        Test ID: PR01i
        Given: A two-stage run whose pair-construction calls are recorded.
        When: Inspect the role sets produced by pretraining and joint setup.
        Expect: Pretraining requests train alone; joint setup requests train then val separately, with no test dataset.
        Why: Both stage boundaries and final held-out exclusion must remain explicit in the data pipeline.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                self.assertEqual([set(roles) for roles in run["selected_roles"]],
                                 [{"train"}, {"train"}, {"val"}])

    def test_completed_staged_run_cannot_be_overwritten(self):
        """This test aims to verify that run_training refuses a new launch into a completed two-stage experiment.

        Test ID: PR01j
        Given: A completed LSNO experiment and snapshots of every saved artifact.
        When: Invoke its original input configuration again.
        Expect: FileExistsError and exactly unchanged artifact bytes.
        Why: Reentrant data preparation inside one fit must not permit an unrelated rerun to overwrite prior stages.
        """
        run = self.runs["lsno"]
        before = file_bytes(run["output"])
        path = run["output"].parent / "experiment.json"
        with self.assertRaises(FileExistsError):
            runner.run_training(path)
        self.assertEqual(file_bytes(run["output"]), before)

    def test_zero_pretraining_epochs_skip_stage_artifacts(self):
        """This test aims to verify that epochs zero disables transport pretraining for a Lagrangian model.

        Test ID: PR01k
        Given: An LSNO experiment with pretraining.epochs set explicitly to zero.
        When: Run its one-epoch joint fit.
        Expect: The joint result completes with two updates and no pretraining directory is created.
        Why: The no-pretraining ablation must avoid hidden warm-up work while retaining ordinary joint training.
        """
        config = pretraining_config(self.root, output="disabled")
        config["pretraining"]["epochs"] = 0
        output = runner.run_training(write_config(self.root, config, "disabled.json"))
        result = json.loads((output / "result.json").read_text())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["global_step"], 2)
        self.assertFalse((output / "pretraining").exists())

    def test_completed_result_links_the_separate_pretraining_result(self):
        """This test aims to verify that the final experiment result identifies its completed transport stage.

        Test ID: PR01l
        Given: LSNO and LFNO runs with two pretraining epochs followed by joint training.
        When: Resolve the pretraining result named by each final result.json.
        Expect: The relative path is pretraining/result.json and its result records completed status, two epochs and four updates.
        Why: Evaluation consumers must be able to distinguish a warm-started model from a joint-only experiment.
        """
        for family, run in self.runs.items():
            with self.subTest(family=family):
                link = run["joint_result"]["pretraining"]
                self.assertEqual(link, {"epochs": 2, "result": "pretraining/result.json"})
                result = json.loads((run["output"] / link["result"]).read_text())
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["epochs"], 2)
                self.assertEqual(result["global_step"], 4)


class SharedPretrainingRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-pretraining-benchmark-")
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        config = tiny_benchmark(root)
        config["histories"] = [10]
        config["models"] = {"lfno": config["models"]["lfno"]}
        config["data"]["parameters"]["T"] = 12
        config["pretraining"] = {"epochs": 2}
        runs = benchmark.expand_benchmark(save_benchmark(root, config))
        benchmark.prepare_benchmark(runs)
        cls.source = Path(runs[0]["data"]["path"])
        paths = [cls.source / name for name in ("preparation.json", "split.csv", "folds.csv")]
        cls.scientific_paths = [*paths, *cls.source.glob("data/**/*.npy")]
        cls.before = {path: path.read_bytes() for path in cls.scientific_paths}
        cls.output = Path(runs[0]["output_dir"])
        benchmark.train_benchmark_run(cls.output / "config.json")

    def test_benchmark_pretraining_uses_the_shared_saved_train_role(self):
        """This test aims to verify that a benchmark worker pretrains from its shared preparation's training role.

        Test ID: PR02a
        Given: One LFNO benchmark run with ten-frame histories, twelve-frame trajectories and two pretraining epochs.
        When: Prepare the case once and fit its published worker configuration.
        Expect: Pretraining lineage contains only saved training records from the shared preparation.
        Why: The benchmark's separate reservation path must preserve the same training-only boundary as standalone experiments.
        """
        metadata = json.loads((self.output / "pretraining" / "run.json").read_text())
        self.assertEqual(set(metadata["data"]["samples"]), {"train"})
        _, plan = load_prepared(self.source)
        expected = {reference.record_id for reference in plan.folds[0].train}
        actual = {sample["record_id"] for sample in metadata["data"]["samples"]["train"]}
        self.assertEqual(actual, expected)

    def test_benchmark_stages_preserve_shared_scientific_files(self):
        """This test aims to verify that benchmark pretraining and joint fitting do not modify shared scientific artifacts.

        Test ID: PR02b
        Given: Saved NumPy trajectories, split memberships and preparation metadata before a two-stage worker fit.
        When: Compare the scientific artifacts' bytes after fitting completes.
        Expect: Every recorded scientific file has exactly its original bytes.
        Why: Model stages sharing one problem must not rewrite data or generate different memberships.
        """
        after = {path: path.read_bytes() for path in self.scientific_paths}
        self.assertEqual(self.before, after)

    def test_benchmark_worker_completes_both_stages(self):
        """This test aims to verify that a published benchmark worker completes transport and joint stages.

        Test ID: PR02c
        Given: One LFNO worker with four training windows, two warm-up epochs and one joint epoch.
        When: Read its separately published stage results.
        Expect: Both results have completed status, with four pretraining updates and two joint updates.
        Why: Benchmark execution must run the configured warm-up rather than merely preserve its settings.
        """
        for directory, steps in ((self.output / "pretraining", 4), (self.output, 2)):
            result = json.loads((directory / "result.json").read_text())
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["global_step"], steps)


class PretrainingFailureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-pretraining-failure-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.config = load_experiment_config(write_config(root, pretraining_config(root)))
        self.model = public_model(self.config)
        self.data = trajectory_data.TrajectoryData(self.config)

    def test_failed_pretraining_restores_each_core_trainability_flag(self):
        """This test aims to verify that a failed transport fit restores every correction parameter's original trainability.

        Test ID: PR04a
        Given: A core with alternating frozen and trainable parameters and a Trainer deliberately failing in fit.
        When: Call _fit_pretraining and allow the intentional RuntimeError to propagate.
        Expect: All original requires_grad flags are restored exactly.
        Why: Failed warm-up must not leave the caller's model silently frozen or unfreeze parameters it had deliberately disabled.
        """
        for index, parameter in enumerate(self.model.core.parameters()):
            parameter.requires_grad_(index % 2 == 0)
        expected = [parameter.requires_grad for parameter in self.model.core.parameters()]
        with patch.object(runner, "_pretraining_trainer") as factory:
            factory.return_value.fit.side_effect = RuntimeError("intentional fit failure")
            with self.assertRaisesRegex(RuntimeError, "intentional fit failure"):
                runner._fit_pretraining(self.model, self.data, self.config)
        self.assertEqual([parameter.requires_grad for parameter in self.model.core.parameters()], expected)

    def test_failed_pretraining_restores_requested_data_roles(self):
        """This test aims to verify that a failed transport fit restores the data module's original role selection.

        Test ID: PR04b
        Given: A data module configured for train and validation roles and a Trainer deliberately failing in fit.
        When: Call _fit_pretraining and allow the intentional RuntimeError to propagate.
        Expect: The data roles return to train and val.
        Why: A temporary train-only stage must not leave later use of the data module missing validation.
        """
        with patch.object(runner, "_pretraining_trainer") as factory:
            factory.return_value.fit.side_effect = RuntimeError("intentional fit failure")
            with self.assertRaisesRegex(RuntimeError, "intentional fit failure"):
                runner._fit_pretraining(self.model, self.data, self.config)
        self.assertEqual(self.data.roles, ("train", "val"))


_JOINT_PROBE = """
import hashlib
import lightning.pytorch as pl
import spectralop.training.callbacks as training_callbacks

class JointProbe(pl.Callback):
    def on_train_end(self, trainer, module):
        digest = hashlib.sha256()
        for name, parameter in module.model.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        path = Path(os.environ["SPECTRALOP_PRETRAINING_RANK_REPORTS"])
        (path / f"joint-rank-{trainer.global_rank}.json").write_text(json.dumps({
            "rank": trainer.global_rank,
            "world_size": trainer.world_size,
            "global_step": trainer.global_step,
            "parameters": digest.hexdigest(),
        }))

original_callbacks = training_callbacks.training_callbacks

def callbacks_with_probe(config):
    callbacks, checkpoint = original_callbacks(config)
    return [*callbacks, JointProbe()], checkpoint

training_callbacks.training_callbacks = callbacks_with_probe
"""


class DistributedPretrainingRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-pretraining-ddp-")
        cls.addClassCleanup(temporary.cleanup)
        cls.runs = {}
        for launcher in ("lightning", "torchrun"):
            root = Path(temporary.name) / launcher
            root.mkdir()
            config = pretraining_config(root, family="lfno")
            config["trainer"].update(devices=2, lightning_launcher=launcher == "lightning")
            path, environment = _cli_context(root, config)
            probe = root / "probe" / "sitecustomize.py"
            with probe.open("a", encoding="utf-8") as stream:
                stream.write(_JOINT_PROBE)
            environment["SPECTRALOP_PRETRAINING_RANK_REPORTS"] = str(root)
            command = [sys.executable, "-B", "-m"]
            if launcher == "torchrun":
                command.extend([
                    "torch.distributed.run", "--standalone", "--nnodes=1",
                    "--nproc-per-node=2", "--max-restarts=0", "-m",
                ])
            command.extend(["spectralop.training.runner", str(path)])
            result = _run_cli_processes(root, [command], [environment])[0]
            if result.returncode:
                raise AssertionError(f"{launcher}:\n{result.stdout}")
            output = root / "run"
            cls.runs[launcher] = {
                "calls": [json.loads(line) for line in (root / "preparation-calls.jsonl").read_text().splitlines()],
                "pretraining": json.loads((output / "pretraining" / "run.json").read_text()),
                "pretraining_result": json.loads((output / "pretraining" / "result.json").read_text()),
                "joint_result": json.loads((output / "result.json").read_text()),
                "ranks": [json.loads((root / f"joint-rank-{rank}.json").read_text()) for rank in range(2)],
            }

    def test_distributed_stages_prepare_data_once_on_global_rank_zero(self):
        """This test aims to verify that both distributed stages share one rank-zero preparation.

        Test ID: PR03a
        Given: Two CPU ranks started either by Lightning's explicit launcher or by torchrun.
        When: Complete LFNO transport pretraining and joint training through the actual experiment CLI.
        Expect: Each launch records exactly one preparation call from distributed global rank zero.
        Why: Reentering the CLI for workers or starting a second Trainer must not regenerate shared data.
        """
        for launcher, run in self.runs.items():
            with self.subTest(launcher=launcher):
                self.assertEqual(len(run["calls"]), 1)
                self.assertEqual(run["calls"][0]["rank"], 0)

    def test_distributed_pretraining_and_joint_stages_complete_separately(self):
        """This test aims to verify that both launcher paths finish two independent distributed training stages.

        Test ID: PR03b
        Given: Four global training pairs, batch size two per rank, two pretraining epochs and one joint epoch.
        When: Read both stage results after the CLI exits.
        Expect: Both stages complete, pretraining uses world size two and two updates, and joint training uses one fresh update.
        Why: A second Trainer must retain distributed execution without repeating warm-up or inheriting its step count.
        """
        for launcher, run in self.runs.items():
            with self.subTest(launcher=launcher):
                self.assertEqual(run["pretraining"]["world_size"], 2)
                self.assertEqual(run["pretraining_result"]["status"], "completed")
                self.assertEqual(run["pretraining_result"]["global_step"], 2)
                self.assertEqual(run["joint_result"]["status"], "completed")
                self.assertEqual(run["joint_result"]["global_step"], 1)

    def test_distributed_joint_updates_keep_model_replicas_equal(self):
        """This test aims to verify that model replicas remain synchronized after pretraining and joint optimization.

        Test ID: PR03c
        Given: Two CPU ranks process different training shards under either supported launcher.
        When: Compare digests of every final model parameter recorded by actual joint-training callbacks.
        Expect: Rank zero and rank one report equal parameter digests and world size two.
        Why: A successful second-stage launch would not alone establish that all predictor and core updates remain synchronized.
        """
        for launcher, run in self.runs.items():
            with self.subTest(launcher=launcher):
                left, right = run["ranks"]
                self.assertEqual([left["world_size"], right["world_size"]], [2, 2])
                self.assertEqual(left["parameters"], right["parameters"])


if __name__ == "__main__":
    unittest.main()
