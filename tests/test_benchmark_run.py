"""Small real fits exercise shared experiments and the benchmark launch paths."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import torch
from datum.preparation import load_prepared

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectralop.training import benchmark
from spectralop.training.module import OperatorModule
from spectralop.training.trajectory_pairs import trajectory_pairs
from test_experiment_distributed import _cli_context, _run_cli_processes
from test_experiment_run import file_bytes, public_model


def tiny_benchmark(root, *, wave=False):
    """Keep every model/history combination but shrink scientific work for tests."""
    example = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"
    config = json.loads(example.read_text())
    config["output_dir"] = str(root / "experiments")
    config["histories"] = [1, 5]
    config["pretraining"] = {"epochs": 0}
    config["training"].update(
        mode="one_step", horizon=None,
        validation_mode="one_step", validation_horizon=None,
    )
    config["data"].update(n_records=6, workers=1)
    config["data"]["spatial_stride"] = {"train": 1, "val": 1, "test": 1}
    config["data"]["parameters"].update(N=8, T=6)
    config["data"]["split"] = {
        "policy": "repeated_holdout", "n_repeats": 1, "n_val_groups": 2,
        "n_test_groups": 2, "test_policy": "fixed", "seed": 43,
    }
    by_name = {case["name"]: case for case in config["cases"]}
    config["cases"] = [by_name["diffusion_isotropic"]]
    if wave:
        config["cases"].append(by_name["wave_isotropic"])
    for case in config["cases"]:
        case["parameters"]["ic_max_mode"] = 2
    config["trainer"].update(max_epochs=1, accelerator="cpu", devices=1, lightning_launcher=False)
    config["loader"]["batch_size"] = 2
    config["early_stopping"] = None
    for name, parameters in config["models"].items():
        parameters.update(hidden_channels=4, n_layers=1)
        if "n_modes" in parameters:
            parameters["n_modes"] = [4, 4]
        if "shears" in parameters:
            parameters["shears"] = [1]
        if name in ("lsno", "lfno"):
            parameters.update(
                predictor_hidden_channels=4, predictor_n_modes=[4, 4],
                predictor_n_layers=1, n_streams=1, sigma=0.0, steps=1,
            )
    return config


def save_benchmark(root, config):
    path = root / "benchmark.json"
    path.write_text(json.dumps(config))
    return path


class SharedBenchmarkFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-benchmark-fits-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.runs = benchmark.expand_benchmark(save_benchmark(cls.root, tiny_benchmark(cls.root, wave=True)))
        with patch.object(benchmark, "_generate_preparation", wraps=benchmark._generate_preparation) as generate:
            benchmark.prepare_benchmark(cls.runs)
        cls.generation_calls = generate.call_count
        cls.changed = []
        for config in cls.runs:
            pl.seed_everything(config["seed"], workers=True)
            initial = public_model(config)
            weights = {"model." + name: value.detach().clone() for name, value in initial.named_parameters()}
            output = benchmark.train_benchmark_run(Path(config["output_dir"]) / "config.json")
            checkpoint = torch.load(output / "checkpoints" / "last.ckpt", weights_only=False)
            cls.changed.append(any(not torch.equal(value, checkpoint["state_dict"][name]) for name, value in weights.items()))
        cls.metadata = [json.loads((Path(run["output_dir"]) / "run.json").read_text()) for run in cls.runs]

    def test_every_model_and_history_completes_for_scalar_and_wave_fields(self):
        """This test aims to verify that train_benchmark_run fits all four models with one and five input frames.

        Test ID: BM03a
        Given: Six 8-by-8 diffusion records and six two-channel wave records, each containing six frames.
        When: Train FNO, SNO, LFNO and LSNO for one epoch with histories one and five.
        Expect: All sixteen run folders contain a completed result and existing best and last checkpoints.
        Why: Constructor compatibility alone cannot establish that each packed field reaches a real training step.
        """
        self.assertEqual(len(self.runs), 16)
        for config in self.runs:
            with self.subTest(output=config["output_dir"]):
                output = Path(config["output_dir"])
                result = json.loads((output / "result.json").read_text())
                self.assertEqual(result["status"], "completed")
                self.assertTrue((output / result["best_checkpoint"]).is_file())
                self.assertTrue((output / result["last_checkpoint"]).is_file())

    def test_each_fit_updates_learned_parameters(self):
        """This test aims to verify that train_benchmark_run changes a learned parameter in every model/history fit.

        Test ID: BM03b
        Given: Independently initialized models with the same seed as each of the sixteen runs.
        When: Compare their trainable tensors with the last checkpoints after one epoch.
        Expect: Every run has at least one changed trainable tensor.
        Why: A successfully written checkpoint could otherwise contain an entirely untrained model.
        """
        self.assertEqual(self.changed, [True] * 16)

    def test_generation_occurs_once_per_problem(self):
        """This test aims to verify that prepare_benchmark generates each problem only once for its eight fits.

        Test ID: BM03c
        Given: Two missing problem preparations and sixteen requested model/history runs.
        When: Prepare both experiments with a counting wrapper around real Datum generation.
        Expect: Exactly two calls generate scientific preparations.
        Why: Repeated generation would waste simulation work and jeopardize a shared comparison population.
        """
        self.assertEqual(self.generation_calls, 2)

    def test_run_folders_do_not_duplicate_scientific_arrays(self):
        """This test aims to verify that prepare_benchmark stores each problem's arrays outside the model run folders.

        Test ID: BM03d
        Given: Six saved trajectories per problem shared by eight trained runs.
        When: Inspect the saved preparation and all model run directories.
        Expect: Each preparation loads six records and no run contains its own data directory or NumPy file.
        Why: Sharing trajectory files should save disk space across model and history comparisons.
        """
        for root in {run["data"]["path"] for run in self.runs}:
            self.assertEqual(len(load_prepared(root)[0]), 6)
        for config in self.runs:
            output = Path(config["output_dir"])
            self.assertFalse((output / "data").exists())
            self.assertEqual(list(output.rglob("*.npy")), [])

    def test_all_models_record_the_same_authoritative_fold(self):
        """This test aims to verify that train_benchmark_run records Datum's saved roles unchanged for every comparison.

        Test ID: BM03e
        Given: One saved holdout for each of the two problem experiments.
        When: Compare each trained model's recorded memberships with load_prepared.
        Expect: Train, validation and test record/group identities equal the saved fold exactly.
        Why: Different model or history choices must not trigger different scientific partitions.
        """
        for config, metadata in zip(self.runs, self.metadata):
            fold = load_prepared(config["data"]["path"])[1].folds[0]
            expected = {role: [{"record_id": ref.record_id, "group_id": ref.group_id} for ref in getattr(fold, role)] for role in ("train", "val", "test")}
            self.assertEqual(metadata["data"]["memberships"], expected)

    def test_sliced_training_and_validation_samples_keep_their_roles(self):
        """This test aims to verify that shared benchmark fits slice windows only from their own saved roles.

        Test ID: BM03f
        Given: Whole-trajectory train, validation and test groups and histories one and five.
        When: Inspect every recorded training and validation sample's scientific group.
        Expect: Sample groups equal their saved role groups and never intersect the other roles.
        Why: Overlapping windows are safe only when all windows from each scientific trajectory stay together.
        """
        for metadata in self.metadata:
            data = metadata["data"]
            groups = {role: {item["group_id"] for item in members} for role, members in data["memberships"].items()}
            for role in ("train", "val"):
                sampled = {sample["group_id"] for sample in data["samples"][role]}
                self.assertEqual(sampled, groups[role])
                for other in groups:
                    if other != role:
                        self.assertTrue(sampled.isdisjoint(groups[other]))

    def test_saved_pair_counts_follow_the_history_length(self):
        """This test aims to verify that train_benchmark_run uses every admissible next-frame window in a saved role.

        Test ID: BM03g
        Given: Two training and two validation trajectories with six frames each.
        When: Fit with history one and with history five.
        Expect: Each role supplies ten pairs for history one and two pairs for history five.
        Why: An off-by-one window boundary changes the intended training population.
        """
        for config, metadata in zip(self.runs, self.metadata):
            expected = 10 if config["data"]["history"] == 1 else 2
            self.assertEqual(metadata["data"]["sample_counts"], {"train": expected, "val": expected})

    def test_each_fit_saves_its_observed_losses(self):
        """This test aims to verify that train_benchmark_run saves separate finite train and validation losses for every fit.

        Test ID: BM03h
        Given: Sixteen completed one-epoch fits sharing two preparations.
        When: Read each run's metrics CSV and completion score.
        Expect: A finite training loss and a validation loss equal to that run's best-checkpoint score.
        Why: Comparisons require metrics attributable to the individual model and history.
        """
        for config in self.runs:
            output = Path(config["output_dir"])
            result = json.loads((output / "result.json").read_text())
            with (output / result["metrics_csv"]).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            training = [float(row["train_loss"]) for row in rows if row.get("train_loss")]
            validation = [float(row["val_loss"]) for row in rows if row.get("val_loss")]
            self.assertEqual(len(training), 1)
            self.assertTrue(torch.isfinite(torch.tensor(training)).all())
            self.assertEqual(validation, [result["best_validation_loss"]])

    def test_each_fit_saves_a_loss_plot(self):
        """This test aims to verify that train_benchmark_run renders the loss plot named by each completed result.

        Test ID: BM03i
        Given: Sixteen completed fits with saved metric observations.
        When: Read the loss_plot artifact named by each result.json.
        Expect: Every file has a PNG signature and nonempty image content.
        Why: The requested experiment folders must contain immediately inspectable training curves.
        """
        for config in self.runs:
            output = Path(config["output_dir"])
            result = json.loads((output / "result.json").read_text())
            content = (output / result["loss_plot"]).read_bytes()
            self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(content), 1000)

    def test_moving_a_problem_preserves_checkpoint_predictions(self):
        """This test aims to verify that a shared benchmark model and its data remain usable after moving the problem folder.

        Test ID: BM03j
        Given: A trained five-frame LSNO on two-channel wave data.
        When: Copy its whole problem directory, resolve the portable run settings and reload the best checkpoint in both locations.
        Expect: Both models predict exactly equal tensors on the corresponding saved validation window.
        Why: Shared-data paths must refer to the containing experiment rather than the original machine location.
        """
        config = next(run for run in self.runs if run["model"]["name"] == "lsno" and run["model"]["parameters"]["out_channels"] == 2 and run["data"]["history"] == 5)
        source = Path(config["data"]["path"])
        with tempfile.TemporaryDirectory() as temporary:
            moved = Path(temporary) / "wave"
            shutil.copytree(source, moved)
            predictions = []
            for root in (source, moved):
                output = root / "runs" / Path(config["output_dir"]).name
                resolved = benchmark._resolve_run(json.loads((output / "config.json").read_text()), output)
                records, plan = load_prepared(resolved["data"]["path"])
                datasets, _ = trajectory_pairs(records, plan.folds[0], field="state", history=5)
                result = json.loads((output / "result.json").read_text())
                module = OperatorModule.load_from_checkpoint(output / result["best_checkpoint"], model=public_model(resolved), weights_only=False)
                module.eval()
                with torch.no_grad():
                    predictions.append(module(datasets["val"][0][0].unsqueeze(0)))
            torch.testing.assert_close(*predictions, rtol=0, atol=0)

    def test_completed_fit_cannot_be_overwritten(self):
        """This test aims to verify that train_benchmark_run refuses a second fit in an already used run directory.

        Test ID: BM03k
        Given: A completed FNO fit and byte snapshots of every saved artifact.
        When: Invoke the same published run configuration again.
        Expect: FileExistsError and unchanged saved bytes.
        Why: Repeating a launch must not silently replace a model or mix training histories.
        """
        output = Path(self.runs[0]["output_dir"])
        before = file_bytes(output)
        with self.assertRaises(FileExistsError):
            benchmark.train_benchmark_run(output / "config.json")
        self.assertEqual(file_bytes(output), before)


class BenchmarkLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-benchmark-launch-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = tiny_benchmark(self.root)
        self.config["models"] = {"fno": self.config["models"]["fno"]}

    def test_coordinator_launches_only_explicit_worker_commands(self):
        """This test aims to verify that run_benchmark launches each fit with an explicit worker configuration.

        Test ID: BM04a
        Given: One tiny problem, one FNO and two histories, with child execution replaced by a command recorder.
        When: Run the coordinator through real shared-data preparation.
        Expect: Two sequential checked subprocess calls, each naming its own config.json and --worker.
        Why: Lightning's child re-execution must enter one fit instead of recursively launching the complete benchmark.
        """
        with patch.object(benchmark.subprocess, "run") as child:
            runs = benchmark.run_benchmark(save_benchmark(self.root, self.config))
        expected = [[sys.executable, "-m", "spectralop.training.benchmark", str(Path(run["output_dir"]) / "config.json"), "--worker"] for run in runs]
        self.assertEqual([call.args[0] for call in child.call_args_list], expected)
        self.assertTrue(all(call.kwargs == {"check": True} for call in child.call_args_list))

    def test_child_failure_stops_further_fits(self):
        """This test aims to verify that run_benchmark stops launching fits after a child fails.

        Test ID: BM04b
        Given: Two requested histories and a child process that raises CalledProcessError on the first fit.
        When: Run the benchmark coordinator.
        Expect: The error propagates and only one child launch is attempted.
        Why: A failed experiment must not be silently treated as a completed comparison.
        """
        with patch.object(benchmark.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "worker")) as child:
            with self.assertRaises(subprocess.CalledProcessError):
                benchmark.run_benchmark(save_benchmark(self.root, self.config))
        self.assertEqual(child.call_count, 1)

    def test_prepare_only_publishes_configs_without_fitting(self):
        """This test aims to verify that run_benchmark prepare_only creates reusable data and run settings without starting training.

        Test ID: BM04c
        Given: A tiny two-history benchmark and child execution configured to fail if called.
        When: Invoke run_benchmark with prepare_only=True.
        Expect: Both config files and the shared preparation exist, but no request or result files exist.
        Why: External schedulers need a separate preparation step before launching distributed model jobs.
        """
        with patch.object(benchmark.subprocess, "run", side_effect=AssertionError("unexpected fit")):
            runs = benchmark.run_benchmark(save_benchmark(self.root, self.config), prepare_only=True)
        for run in runs:
            output = Path(run["output_dir"])
            self.assertTrue((output / "config.json").is_file())
            self.assertFalse((output / "request.json").exists())
            self.assertFalse((output / "result.json").exists())
        self.assertEqual(len(load_prepared(runs[0]["data"]["path"])[0]), 6)

    def test_rank_environment_cannot_launch_the_coordinator(self):
        """This test aims to verify that run_benchmark refuses to run the coordinator inside an external worker.

        Test ID: BM04d
        Given: RANK=0 in the environment and a new benchmark destination.
        When: Invoke run_benchmark rather than the single-run worker.
        Expect: A clear worker-launch error and no output directory.
        Why: Several external ranks must not race to generate data or launch the same comparison matrix.
        """
        path = save_benchmark(self.root, self.config)
        with patch.dict(os.environ, {"RANK": "0"}):
            with self.assertRaisesRegex(ValueError, "use --worker"):
                benchmark.run_benchmark(path)
        self.assertFalse(Path(self.config["output_dir"]).exists())

    def test_multi_node_coordinator_requires_separate_preparation(self):
        """This test aims to verify that run_benchmark refuses to invent remote workers for a multi-node fit.

        Test ID: BM04e
        Given: num_nodes=2 and no external launch environment.
        When: Request ordinary coordinator training.
        Expect: An error instructing prepare-only followed by an external worker launch, before data creation.
        Why: A local subprocess cannot allocate or start processes on a second machine.
        """
        self.config["trainer"]["num_nodes"] = 2
        with self.assertRaisesRegex(ValueError, "multi-node"):
            benchmark.run_benchmark(save_benchmark(self.root, self.config))
        self.assertFalse(Path(self.config["output_dir"]).exists())

    def test_cli_dry_run_has_no_generation_side_effect(self):
        """This test aims to verify that the benchmark CLI dry-run prints its matrix without creating experiments.

        Test ID: BM04f
        Given: A new two-case, two-history CPU benchmark configuration and a shared output root.
        When: Run the actual module with --dry-run for case index one in a child process.
        Expect: JSON contains both wave runs beneath the shared root without creating any experiment directory.
        Why: Users need to inspect a large launch safely before paying simulation or training costs.
        """
        self.config["cases"] = tiny_benchmark(self.root, wave=True)["cases"]
        shared = Path(self.config["output_dir"])
        path, environment = _cli_context(self.root, self.config)
        command = [sys.executable, "-B", "-m", "spectralop.training.benchmark", str(path),
                   "--case-index", "1", "--dry-run"]
        result = _run_cli_processes(self.root, [command], [environment])[0]
        self.assertEqual(result.returncode, 0, result.stdout)
        runs = json.loads(result.stdout)
        self.assertEqual(len(runs), 2)
        self.assertEqual({Path(run["data"]["path"]) for run in runs}, {shared.resolve() / "wave_isotropic"})
        self.assertFalse(shared.exists())

    def test_array_tasks_publish_and_launch_only_their_selected_case(self):
        """This test aims to verify that the coordinator isolates array tasks beneath a shared output root.

        Test ID: BM04i
        Given: A diffusion case and a wave case with two histories per case.
        When: Use the CLI to prepare index zero, then launch index one with a recording worker.
        Expect: Each task publishes its own named case, and the two worker commands point to the wave fits.
        Why: Array tasks sharing a filesystem must not launch another task's fits or replace its data.
        """
        self.config["cases"] = tiny_benchmark(self.root, wave=True)["cases"]
        config = save_benchmark(self.root, self.config)
        shared = Path(self.config["output_dir"])
        argv = ["benchmark", str(config), "--case-index"]
        with patch.object(benchmark.subprocess, "run") as worker:
            with patch.object(sys, "argv", [*argv, "0", "--prepare-only"]):
                benchmark.main()
            worker.assert_not_called()
            self.assertEqual({case.name for case in shared.iterdir()}, {"diffusion_isotropic"})
            with patch.object(sys, "argv", [*argv, "1"]):
                benchmark.main()
        self.assertEqual({case.name for case in shared.iterdir()}, {"diffusion_isotropic", "wave_isotropic"})
        wave_runs = shared.resolve() / "wave_isotropic" / "runs"
        self.assertCountEqual(
            [Path(call.args[0][-2]) for call in worker.call_args_list],
            [wave_runs / f"fno-history-{history}" / "config.json" for history in (1, 5)],
        )

    def test_local_ddp_coordinator_finishes_both_histories_once(self):
        """This test aims to verify that the benchmark coordinator trains both histories with two real CPU ranks.

        Test ID: BM04g
        Given: Six diffusion trajectories, histories one and five, and two Lightning CPU workers per fit.
        When: Run the actual coordinator CLI with counted preparation and plotting operations.
        Expect: One preparation, two completed distributed fits and one rank-zero plot per fit.
        Why: DDP child re-execution must neither regenerate data nor recursively rerun the matrix.
        """
        self.config["trainer"]["devices"] = 2
        path, environment = _cli_context(self.root, self.config)
        command = [sys.executable, "-B", "-m", "spectralop.training.benchmark", str(path)]
        result = _run_cli_processes(self.root, [command], [environment])[0]
        self.assertEqual(result.returncode, 0, result.stdout)
        calls = (self.root / "preparation-calls.jsonl").read_text().splitlines()
        self.assertEqual(len(calls), 1)
        plots = [json.loads(line) for line in (self.root / "loss-plot-calls.jsonl").read_text().splitlines()]
        self.assertEqual([plot["rank"] for plot in plots], [0, 0])
        for config in benchmark.expand_benchmark(path):
            output = Path(config["output_dir"])
            self.assertEqual(json.loads((output / "result.json").read_text())["status"], "completed")
            self.assertEqual(json.loads((output / "run.json").read_text())["world_size"], 2)

    def test_torchrun_worker_uses_prepared_data_without_regeneration(self):
        """This test aims to verify that a published benchmark run can train under an external torchrun launcher.

        Test ID: BM04h
        Given: A prepared three-fold diffusion experiment with five-frame FNO inputs and two CPU devices.
        When: Launch the fold-two configuration with torchrun and benchmark --worker.
        Expect: The two-rank fit records the saved fold-two memberships and uses the existing preparation.
        Why: Cluster scheduling requires the fit entry point to consume published shared data independently of the coordinator.
        """
        self.config["histories"] = [5]
        self.config["trainer"]["devices"] = 2
        self.config["data"]["split"] = {"policy": "group_kfold", "n_splits": 3, "seed": 43}
        path, environment = _cli_context(self.root, self.config)
        if sys.platform == "darwin":
            environment["GLOO_SOCKET_IFNAME"] = "lo0"
        runs = benchmark.expand_benchmark(path)
        benchmark.prepare_benchmark(runs)
        selected = next(run for run in runs if run["data"]["fold"] == 2)
        output = Path(selected["output_dir"])
        command = [
            sys.executable, "-B", "-m", "torch.distributed.run", "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1", "--nnodes=1",
            "--nproc-per-node=2", "--max-restarts=0", "-m", "spectralop.training.benchmark",
            str(output / "config.json"), "--worker",
        ]
        result = _run_cli_processes(self.root, [command], [environment])[0]
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertFalse((self.root / "preparation-calls.jsonl").exists())
        self.assertEqual(json.loads((output / "result.json").read_text())["status"], "completed")
        metadata = json.loads((output / "run.json").read_text())
        self.assertEqual(metadata["world_size"], 2)
        self.assertEqual(metadata["data"]["fold"], 2)
        fold = load_prepared(selected["data"]["path"])[1].folds[2]
        for role in ("train", "val", "test"):
            expected = [ref.group_id for ref in getattr(fold, role)]
            actual = [ref["group_id"] for ref in metadata["data"]["memberships"][role]]
            self.assertCountEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
