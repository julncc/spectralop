"""The experiment CLI coordinates CPU ranks under local and external launchers."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


_EXECUTION_PROBE = """
import json
import os
from pathlib import Path

import datum.preparation
import torch.distributed
import spectralop.visualization.loss_curves

original_prepare = datum.preparation.prepare_generated

def observed_prepare(*args, **kwargs):
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
    path = Path(os.environ["SPECTRALOP_PREPARATION_CALLS"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"rank": rank, "pid": os.getpid(), "destination": str(args[1])}) + "\\n")
    return original_prepare(*args, **kwargs)

datum.preparation.prepare_generated = observed_prepare

original_plot = spectralop.visualization.loss_curves.plot_training_losses

def observed_plot(*args, **kwargs):
    if torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    else:
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    path = Path(os.environ["SPECTRALOP_LOSS_PLOT_CALLS"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"rank": rank, "pid": os.getpid()}) + "\\n")
    return original_plot(*args, **kwargs)

spectralop.visualization.loss_curves.plot_training_losses = observed_plot
"""


def distributed_config(root, *, records=6, frames=3):
    """Declare full adjacent pairing for a controllable record/frame population."""
    return {
        "version": 1,
        "seed": 47,
        "output_dir": str(root / "run"),
        "data": {
            "path": str(root / "prepared"),
            "fold": 0,
            "field": "state",
            "history": 1,
            "generate": {
                "source": {
                    "source_id": "distributed-diffusion",
                    "provider": "datum",
                    "problem": "controlled_diffusion",
                    "n_records": records,
                    "generation_seed": 29,
                    "parameters": {
                        "N": 8,
                        "T": frames,
                        "dt": 0.1,
                        "ic_max_mode": 2,
                        "dtype": "float64",
                    },
                },
                "split": {"policy": "group_kfold", "n_splits": 3, "seed": 17},
            },
        },
        "model": {
            "name": "fno",
            "parameters": {
                "in_channels": 1,
                "out_channels": 1,
                "hidden_channels": 4,
                "n_layers": 1,
                "n_modes": [4, 4],
            },
        },
        "loader": {"batch_size": 1, "num_workers": 0},
        "trainer": {"max_epochs": 1, "accelerator": "cpu", "devices": 2},
    }


def _cli_context(root, config):
    """Write the configuration and isolate launcher variables in child processes."""
    path = root / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    probe = root / "probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(_EXECUTION_PROBE, encoding="utf-8")
    package_source = Path(__file__).resolve().parents[1] / "src"
    datum_source = Path(__file__).resolve().parents[2] / "datum" / "src"
    environment = dict(os.environ)
    rank_variables = (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "NODE_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "ROLE_NAME",
    )
    for key in tuple(environment):
        if key in rank_variables or key.startswith(("SLURM_", "TORCHELASTIC_")):
            environment.pop(key)
    environment.update(
        SPECTRALOP_PREPARATION_CALLS=str(root / "preparation-calls.jsonl"),
        SPECTRALOP_LOSS_PLOT_CALLS=str(root / "loss-plot-calls.jsonl"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        GLOO_SOCKET_IFNAME="lo",
        MPLCONFIGDIR=str(root / "matplotlib"),
        PYTHONPATH=os.pathsep.join((str(probe), str(package_source), str(datum_source))),
    )
    return path, environment


def _run_cli_processes(root, commands, environments):
    """Bound the complete launch and stop process groups after a timeout or failure."""
    processes = []
    logs = []
    deadline = time.monotonic() + 120
    with ExitStack() as stack:
        try:
            for index, (command, environment) in enumerate(zip(commands, environments)):
                log = root / f"process-{index}.log"
                logs.append(log)
                stream = stack.enter_context(log.open("w", encoding="utf-8"))
                processes.append(subprocess.Popen(
                    command,
                    env=environment,
                    cwd=root,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                ))
            for process in processes:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except BaseException:
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            for process in processes:
                process.wait(timeout=10)
            raise
    return [
        subprocess.CompletedProcess(command, process.returncode, log.read_text(), "")
        for command, process, log in zip(commands, processes, logs)
    ]


def invoke_distributed_cli(root, config, *, torchrun=False, extra_environment=None):
    """Launch the actual module directly or through the torchrun command line."""
    path, environment = _cli_context(root, config)
    environment.update(extra_environment or {})
    command = [sys.executable, "-B", "-m"]
    if torchrun:
        command += [
            "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc-per-node=2", "--max-restarts=0", "-m",
        ]
    command += ["spectralop.training.runner", str(path)]
    return _run_cli_processes(root, [command], [environment])[0]


def invoke_two_node_cli(root, config):
    """Simulate two externally launched nodes, each owning one CPU worker, on one host."""
    path, environment = _cli_context(root, config)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [sys.executable, "-B", "-m", "spectralop.training.runner", str(path)]
    environments = []
    for rank in range(2):
        worker_environment = dict(environment)
        worker_environment.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            LOCAL_RANK="0",
            WORLD_SIZE="2",
            LOCAL_WORLD_SIZE="1",
            GROUP_RANK=str(rank),
            GROUP_WORLD_SIZE="2",
            ROLE_RANK=str(rank),
            ROLE_WORLD_SIZE="2",
            ROLE_NAME="default",
            TORCHELASTIC_RUN_ID="two-node-local-simulation",
        )
        environments.append(worker_environment)
    return _run_cli_processes(root, [command, command], environments)


class DistributedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-experiment-ddp-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.config = distributed_config(cls.root)
        result = invoke_distributed_cli(cls.root, cls.config)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        cls.output = cls.root / "run"
        cls.metadata = json.loads((cls.output / "run.json").read_text())
        cls.result = json.loads((cls.output / "result.json").read_text())

    def test_cli_generates_shared_preparation_once_on_global_rank_zero(self):
        """This test aims to verify that the experiment CLI generates missing data only on global rank zero.

        Test ID: ED01a
        Given: Two CPU ranks, an absent shared preparation and a wrapper recording real preparation calls.
        When: Run the actual experiment module CLI using Lightning's own two-device launcher.
        Expect: Exactly one preparation call into output_dir with initialized distributed rank zero.
        Why: Concurrent generation would race on shared artifacts or produce inconsistent rank inputs.
        """
        calls = [
            json.loads(line)
            for line in (self.root / "preparation-calls.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["rank"], 0)
        self.assertEqual(calls[0]["destination"], str(self.output))

    def test_cli_completes_a_two_rank_fit_with_checkpoints(self):
        """This test aims to verify that the configured CLI runs training across two CPU ranks.

        Test ID: ED01b
        Given: Two three-frame training records supply four adjacent pairs, two per rank, for one epoch.
        When: Read the completed run metadata and checkpoint artifacts.
        Expect: world_size two, two optimizer steps, completed status, and existing best/last checkpoints.
        Why: Successful preparation alone does not establish that all ranks entered distributed optimization.
        """
        self.assertEqual(self.metadata["world_size"], 2)
        self.assertEqual(self.result["status"], "completed")
        self.assertEqual(self.result["global_step"], 2)
        for name in ("best_checkpoint", "last_checkpoint"):
            self.assertTrue((self.output / self.result[name]).is_file())

    def test_distributed_validation_matches_unique_pair_mean(self):
        """This test aims to verify that the distributed experiment selects on the unique validation-pair mean.

        Test ID: ED01c
        Given: Two three-frame validation records provide four adjacent pairs divided evenly across two CPU ranks.
        When: Rebuild the checkpoint model and independently evaluate every adjacent pair from both validation trajectories.
        Expect: The direct MSE matches result.json within 3e-6 relative and absolute tolerance.
        Why: Distributed bookkeeping must not omit later frames, duplicate pairs or weight local means incorrectly.
        """
        import math
        import numpy as np
        from datum.preparation import load_prepared
        from spectralop.models import build_fno

        model = build_fno(**self.config["model"]["parameters"])
        checkpoint = torch.load(
            self.output / self.result["best_checkpoint"],
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(
            {
                name.removeprefix("model."): value
                for name, value in checkpoint["state_dict"].items()
            }
        )
        model.eval()
        records, plan = load_prepared(self.output)
        catalog = {record.record_id: record for record in records}
        fields = [
            catalog[ref.record_id].fields["state"].values for ref in plan.folds[0].val
        ]
        inputs = torch.from_numpy(
            np.stack([field[index] for field in fields for index in range(len(field) - 1)]).astype(np.float32)
        )
        targets = torch.from_numpy(
            np.stack([field[index + 1] for field in fields for index in range(len(field) - 1)]).astype(np.float32)
        )
        with torch.no_grad():
            expected = (model(inputs) - targets).square().mean().item()
        self.assertTrue(
            math.isclose(
                expected,
                self.result["best_validation_loss"],
                rel_tol=3e-6,
                abs_tol=3e-6,
            ),
            (expected, self.result),
        )

    def test_nondivisible_validation_mean_includes_sampler_padding(self):
        """This test aims to verify that the distributed CLI includes padded validation visits in its mean.

        Test ID: ED01d
        Given: Nine four-frame records split into three folds leave nine adjacent validation pairs for two ranks.
        When: Run the actual two-rank experiment CLI.
        Expect: Training completes and the saved score matches the ten visits: nine distinct pairs plus the first pair repeated, within 3e-6 tolerance.
        Why: Permitted sampler padding must be documented and measured as repeated visits rather than an exact unique-pair mean.
        """
        import numpy as np
        from datum.preparation import load_prepared
        from spectralop.models import build_fno
        from spectralop.training import OperatorModule

        with tempfile.TemporaryDirectory(
            prefix="spectralop-experiment-ddp-uneven-"
        ) as temporary:
            root = Path(temporary)
            config = distributed_config(root, records=9, frames=4)
            result = invoke_distributed_cli(root, config)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = root / "run"
            saved = json.loads((output / "result.json").read_text())
            module = OperatorModule.load_from_checkpoint(
                output / saved["best_checkpoint"],
                model=build_fno(**config["model"]["parameters"]), weights_only=False,
            ).eval()
            records, plan = load_prepared(output)
            catalog = {record.record_id: record for record in records}
            fields = [catalog[ref.record_id].fields["state"].values for ref in plan.folds[0].val]
            inputs = torch.from_numpy(np.stack([field[index] for field in fields for index in range(3)]).astype(np.float32))
            targets = torch.from_numpy(np.stack([field[index + 1] for field in fields for index in range(3)]).astype(np.float32))
            with torch.no_grad():
                losses = (module(inputs) - targets).square().flatten(1).mean(dim=1)
            # Two equal shards require ten visits; the nonshuffled sampler repeats index zero.
            expected = (losses.sum() + losses[0]) / 10
            self.assertAlmostEqual(
                saved["best_validation_loss"], expected.item(), delta=3e-6,
            )

    def test_odd_record_count_with_even_pair_count_is_accepted(self):
        """This test aims to verify that the distributed CLI checks validation pair counts rather than record counts.

        Test ID: ED01e
        Given: Nine three-frame records split into three folds leave three validation records and six adjacent validation pairs for two ranks.
        When: Run the actual two-rank experiment CLI for one epoch.
        Expect: Training completes three local optimizer steps and records six validation samples.
        Why: An odd trajectory count needs no sampler padding when its expanded pair count divides evenly across workers.
        """
        with tempfile.TemporaryDirectory(
            prefix="spectralop-experiment-ddp-even-pairs-"
        ) as temporary:
            root = Path(temporary)
            result = invoke_distributed_cli(root, distributed_config(root, records=9))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            saved = json.loads((root / "run" / "result.json").read_text())
            metadata = json.loads((root / "run" / "run.json").read_text())
            self.assertEqual(saved["status"], "completed")
            self.assertEqual(saved["global_step"], 3)
            self.assertEqual(metadata["data"]["sample_counts"]["val"], 6)

    def test_loss_plot_is_created_once_on_global_rank_zero(self):
        """This test aims to verify that the distributed CLI renders its training-loss plot only on global rank zero.

        Test ID: ED01f
        Given: A completed two-rank CPU fit with a wrapper observing the real plotting function.
        When: Inspect the plot-call log and the result's image path.
        Expect: One plot call from rank zero and one saved plots/loss.png artifact.
        Why: Every worker must not render or overwrite the same shared experiment image.
        """
        calls = [
            json.loads(line)
            for line in (self.root / "loss-plot-calls.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["rank"], 0)
        self.assertEqual(self.result["loss_plot"], "plots/loss.png")
        self.assertTrue((self.output / self.result["loss_plot"]).is_file())

    def test_distributed_run_contains_its_own_preparation(self):
        """This test aims to verify that the distributed CLI stores generated scientific data inside its output bundle.

        Test ID: ED01g
        Given: Two CPU ranks configured with a missing sibling data.path and a generated diffusion source.
        When: Inspect the completed output directory and saved active configuration.
        Expect: Canonical Datum artifacts live in output_dir, the sibling remains absent, and saved data.path is '.'.
        Why: All ranks must train the bundled preparation instead of depending on a separate generated directory.
        """
        for name in ("preparation.json", "split.csv", "folds.csv", "data/manifest.json"):
            self.assertTrue((self.output / name).is_file(), name)
        self.assertFalse(Path(self.config["data"]["path"]).exists())
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual(config["data"]["path"], ".")


class EnvironmentDistributedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-environment-ddp-")
        cls.addClassCleanup(temporary.cleanup)
        cls.runs = {}
        for name in ("lightning", "torchrun", "two_node"):
            root = Path(temporary.name) / name
            root.mkdir()
            config = distributed_config(root)
            if name == "lightning":
                config["trainer"]["lightning_launcher"] = True
                results = [invoke_distributed_cli(root, config, extra_environment={
                    "SLURM_JOB_ID": "12345",
                    "SLURM_JOB_NAME": "spectralop-environment-test",
                    "SLURM_NTASKS": "2",
                    "SLURM_NTASKS_PER_NODE": "2",
                    "SLURM_JOB_NUM_NODES": "1",
                    "SLURM_NODEID": "0",
                    "SLURM_LOCALID": "0",
                    "SLURM_PROCID": "0",
                    "SLURM_NODELIST": "unreachable-slurm-test-node",
                })]
            elif name == "torchrun":
                results = [invoke_distributed_cli(root, config, torchrun=True)]
            else:
                config["trainer"].update(devices=1, num_nodes=2)
                results = invoke_two_node_cli(root, config)
            for result in results:
                if result.returncode:
                    raise AssertionError(f"{name}:\n{result.stdout}{result.stderr}")
            cls.runs[name] = {
                "metadata": json.loads((root / "run" / "run.json").read_text()),
                "calls": [
                    json.loads(line)
                    for line in (root / "preparation-calls.jsonl").read_text().splitlines()
                ],
                "plot_calls": [
                    json.loads(line)
                    for line in (root / "loss-plot-calls.jsonl").read_text().splitlines()
                ],
            }

    def test_explicit_lightning_launcher_ignores_inherited_slurm_detection(self):
        """This test aims to verify that the experiment CLI explicitly selects Lightning's launcher inside a SLURM allocation.

        Test ID: ED02a
        Given: Two configured CPU devices, lightning_launcher true and SLURM variables naming an unreachable scheduler host.
        When: Run the actual module directly and inspect its completed run metadata.
        Expect: DDPStrategy uses LightningEnvironment and Gloo with one node, two devices and world size two.
        Why: An explicit local launch must not accidentally interpret the allocation as an already launched SLURM job.
        """
        actual = self.runs["lightning"]["metadata"]["execution"]
        expected = {
            "strategy": "DDPStrategy",
            "cluster_environment": "LightningEnvironment",
            "backend": "gloo",
            "num_nodes": 1,
            "devices_per_node": 2,
            "world_size": 2,
        }
        self.assertEqual({key: actual[key] for key in expected}, expected)

    def test_explicit_lightning_launcher_generates_once(self):
        """This test aims to verify that the experiment CLI generates shared data once when the explicit launcher overrides SLURM detection.

        Test ID: ED02b
        Given: Two CPU ranks launched by Lightning, inherited SLURM variables and missing generated data.
        When: Inspect the real Datum preparation calls recorded during the completed fit.
        Expect: Exactly one preparation call on initialized global rank zero.
        Why: Scheduler detection must not cause multiple processes to publish the same shared preparation.
        """
        calls = self.runs["lightning"]["calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["rank"], 0)

    def test_torchrun_workers_use_the_external_environment(self):
        """This test aims to verify that the experiment CLI recognizes actual torchrun workers without launching extra ranks.

        Test ID: ED02c
        Given: A torchrun command launching two CPU workers with the default automatic environment selection.
        When: Train one epoch and inspect the completed execution metadata.
        Expect: DDPStrategy uses TorchElasticEnvironment and Gloo with one node, two devices and world size two.
        Why: Externally launched workers must retain their assigned ranks instead of spawning another worker group.
        """
        actual = self.runs["torchrun"]["metadata"]["execution"]
        expected = {
            "strategy": "DDPStrategy",
            "cluster_environment": "TorchElasticEnvironment",
            "backend": "gloo",
            "num_nodes": 1,
            "devices_per_node": 2,
            "world_size": 2,
        }
        self.assertEqual({key: actual[key] for key in expected}, expected)
        self.assertEqual(actual["launch_environment"]["RANK"], "0")
        self.assertEqual(actual["launch_environment"]["WORLD_SIZE"], "2")
        self.assertEqual(actual["launch_environment"]["LOCAL_WORLD_SIZE"], "2")

    def test_torchrun_generates_once(self):
        """This test aims to verify that the experiment CLI generates missing data once under torchrun.

        Test ID: ED02d
        Given: Two actual torchrun workers and one missing shared Datum preparation.
        When: Inspect the preparation calls made during a completed one-epoch fit.
        Expect: Exactly one preparation call on initialized global rank zero.
        Why: Each external worker starts the Python entry point but only one may create the shared data.
        """
        calls = self.runs["torchrun"]["calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["rank"], 0)

    def test_two_node_layout_uses_global_world_size(self):
        """This test aims to verify that the experiment CLI supports one device per node across two externally assigned nodes.

        Test ID: ED02e
        Given: Two processes on the same host simulate node ranks zero and one, each with LOCAL_RANK zero and LOCAL_WORLD_SIZE one.
        When: Train with num_nodes two and devices one using their shared rendezvous address.
        Expect: DDPStrategy uses TorchElasticEnvironment and Gloo with two nodes, one device per node and world size two.
        Why: A single local device still requires distributed training when multiple nodes participate; this checks rank layout, not physical networking.
        """
        actual = self.runs["two_node"]["metadata"]["execution"]
        expected = {
            "strategy": "DDPStrategy",
            "cluster_environment": "TorchElasticEnvironment",
            "backend": "gloo",
            "num_nodes": 2,
            "devices_per_node": 1,
            "world_size": 2,
        }
        self.assertEqual({key: actual[key] for key in expected}, expected)
        self.assertEqual(actual["launch_environment"]["RANK"], "0")
        self.assertEqual(actual["launch_environment"]["WORLD_SIZE"], "2")
        self.assertEqual(actual["launch_environment"]["LOCAL_WORLD_SIZE"], "1")

    def test_two_node_layout_generates_on_global_rank_zero_only(self):
        """This test aims to verify that the experiment CLI generates data once across two simulated nodes rather than once per local rank zero.

        Test ID: ED02f
        Given: Two externally launched processes both have LOCAL_RANK zero but distinct global ranks and node ranks.
        When: Complete a fit with num_nodes two and inspect the shared preparation call log.
        Expect: One preparation call on global rank zero and no call from global rank one.
        Why: A shared filesystem preparation must be published once even when every node has its own local rank zero.
        """
        calls = self.runs["two_node"]["calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["rank"], 0)

    def test_torchrun_rejects_configured_world_size_mismatch_before_generation(self):
        """This test aims to verify that the experiment CLI rejects a torchrun worker count that disagrees with the configured world size.

        Test ID: ED02g
        Given: Torchrun starts two workers while the configuration requests one node with one device.
        When: Run the actual experiment CLI with missing generated data and output directories.
        Expect: A nonzero exit naming WORLD_SIZE, with neither the preparation nor the output directory created.
        Why: Incorrect launcher geometry must fail before workers enter inconsistent training or create experiment artifacts.
        """
        with tempfile.TemporaryDirectory(
            prefix="spectralop-environment-mismatch-"
        ) as temporary:
            root = Path(temporary)
            config = distributed_config(root)
            config["trainer"]["devices"] = 1
            result = invoke_distributed_cli(root, config, torchrun=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("WORLD_SIZE", result.stdout + result.stderr)
            self.assertFalse((root / "prepared").exists())
            self.assertFalse((root / "run").exists())

    def test_launch_environments_plot_once_on_global_rank_zero(self):
        """This test aims to verify that every supported launch environment renders the shared loss image once.

        Test ID: ED02h
        Given: Completed two-worker runs under explicit Lightning, torchrun and two simulated node ranks.
        When: Read each wrapper's real plotting-call log.
        Expect: Each environment records exactly one call from global rank zero.
        Why: Local rank zero on multiple nodes must not cause concurrent writes to the same plot.
        """
        for name, run in self.runs.items():
            with self.subTest(environment=name):
                self.assertEqual(len(run["plot_calls"]), 1)
                self.assertEqual(run["plot_calls"][0]["rank"], 0)


if __name__ == "__main__":
    unittest.main()
