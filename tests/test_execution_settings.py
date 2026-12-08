"""Check device requests and cluster-environment selection without a GPU cluster."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
from lightning.fabric.plugins.environments import (
    LightningEnvironment,
    SLURMEnvironment,
    TorchElasticEnvironment,
)
from lightning.pytorch.strategies import DDPStrategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training import devices, trajectory_data
from spectralop.training.configuration import load_experiment_config
from spectralop.training.devices import trainer_options
from spectralop.training.runner import run_training
from test_experiment import configuration, generation_request


def trainer_settings(**changes):
    """Specify a complete CPU execution request, with deliberate test changes."""
    return {
        "max_epochs": 2,
        "accelerator": "cpu",
        "devices": 1,
        "num_nodes": 1,
        "lightning_launcher": False,
        "deterministic": False,
        "accumulate_grad_batches": 1,
        "gradient_clip_val": 0.0,
        **changes,
    }


def make_trainer(settings):
    """Resolve the request and construct Lightning without launching workers."""
    return pl.Trainer(
        **trainer_options(settings),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


SLURM_ENVIRONMENT = {
    "SLURM_NTASKS": "2",
    "SLURM_NTASKS_PER_NODE": "2",
    "SLURM_NNODES": "1",
    "SLURM_PROCID": "0",
    "SLURM_LOCALID": "0",
    "SLURM_NODEID": "0",
    "SLURM_JOB_NAME": "spectralop-test",
    "SLURM_JOB_ID": "12345",
    "SLURM_NODELIST": "localhost",
}


class ExecutionSettingsTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        directory = tempfile.TemporaryDirectory(prefix="spectralop-execution-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "request.json"

    def load(self, **trainer):
        config = configuration()
        config["trainer"].update(trainer)
        self.path.write_text(json.dumps(config), encoding="utf-8")
        return load_experiment_config(self.path)["trainer"]

    def test_defaults_keep_one_node_and_automatic_environment(self):
        """This test aims to verify that load_experiment_config defaults to one node and automatic environment selection.

        Test ID: EX04a
        Given: A JSON request specifying only max_epochs in its trainer section.
        When: Resolve the request.
        Expect: num_nodes is one and lightning_launcher is False.
        Why: Ordinary local runs should require no scheduler-specific configuration.
        """
        settings = self.load()
        self.assertEqual(settings["num_nodes"], 1)
        self.assertIs(settings["lightning_launcher"], False)

    def test_node_count_requires_positive_integer(self):
        """This test aims to verify that load_experiment_config rejects nonpositive or noninteger node counts.

        Test ID: EX04b
        Given: num_nodes is zero, negative, Boolean, fractional or a string.
        When: Resolve each otherwise valid request.
        Expect: A TypeError or ValueError identifying num_nodes.
        Why: The requested number of distributed workers must be unambiguous.
        """
        for value in (0, -1, True, 1.5, "2"):
            with self.subTest(value=value), self.assertRaisesRegex(
                (TypeError, ValueError), "num_nodes"
            ):
                self.load(num_nodes=value)

    def test_launcher_override_requires_boolean(self):
        """This test aims to verify that load_experiment_config accepts only a Boolean launcher override.

        Test ID: EX04c
        Given: lightning_launcher is zero, one, null, a string or a list.
        When: Resolve each request.
        Expect: A TypeError identifying lightning_launcher.
        Why: Truthy strings must not unexpectedly disable scheduler detection.
        """
        for value in (0, 1, None, "false", []):
            with self.subTest(value=value), self.assertRaisesRegex(
                TypeError, "lightning_launcher"
            ):
                self.load(lightning_launcher=value)

    def test_accepts_all_visible_gpu_request_without_probing_hardware(self):
        """This test aims to verify that load_experiment_config preserves GPU devices=-1 without consulting CUDA.

        Test ID: EX04d
        Given: A GPU request selecting all devices and CUDA probes that deliberately fail.
        When: Parse the JSON configuration.
        Expect: The request succeeds and retains devices=-1.
        Why: A configuration should be inspectable on a machine without its target GPUs.
        """
        with patch.object(devices.torch.cuda, "is_available", side_effect=AssertionError), patch.object(
            devices.torch.cuda, "device_count", side_effect=AssertionError
        ):
            settings = self.load(accelerator="gpu", devices=-1)
        self.assertEqual(settings["devices"], -1)

    def test_accepts_ordered_gpu_indices(self):
        """This test aims to verify that load_experiment_config preserves the requested GPU index order.

        Test ID: EX04e
        Given: A GPU request with devices=[3, 1].
        When: Resolve the configuration.
        Expect: devices remains [3, 1].
        Why: The first selected device determines the root GPU and must not be silently sorted.
        """
        self.assertEqual(self.load(accelerator="gpu", devices=[3, 1])["devices"], [3, 1])

    def test_cpu_rejects_gpu_style_device_selection(self):
        """This test aims to verify that load_experiment_config rejects GPU selection syntax for CPU workers.

        Test ID: EX04f
        Given: CPU devices is -1 or a list of indices.
        When: Resolve each request.
        Expect: A TypeError or ValueError identifying devices.
        Why: CPU process counts have no meaning as visible CUDA indices.
        """
        for value in (-1, [0], [0, 1]):
            with self.subTest(value=value), self.assertRaisesRegex(
                (TypeError, ValueError), "devices"
            ):
                self.load(accelerator="cpu", devices=value)

    def test_gpu_selection_cannot_be_empty(self):
        """This test aims to verify that load_experiment_config rejects an empty GPU selection.

        Test ID: EX04g
        Given: A GPU request with devices=[].
        When: Resolve the configuration.
        Expect: A ValueError identifying devices.
        Why: A training process needs at least one selected device.
        """
        with self.assertRaisesRegex(ValueError, "devices"):
            self.load(accelerator="gpu", devices=[])

    def test_gpu_indices_cannot_repeat(self):
        """This test aims to verify that load_experiment_config rejects repeated GPU indices.

        Test ID: EX04h
        Given: A GPU request with devices=[1, 1].
        When: Resolve the configuration.
        Expect: A ValueError identifying devices.
        Why: Two distributed ranks must not accidentally claim the same selected GPU.
        """
        with self.assertRaisesRegex(ValueError, "devices"):
            self.load(accelerator="gpu", devices=[1, 1])

    def test_gpu_indices_require_nonnegative_integers(self):
        """This test aims to verify that load_experiment_config rejects invalid individual GPU indices.

        Test ID: EX04i
        Given: A GPU list containing -1, True, 0.5, "0" or null.
        When: Resolve each request.
        Expect: A TypeError or ValueError identifying devices.
        Why: CUDA index selection must not coerce unrelated values into device numbers.
        """
        for value in (-1, True, 0.5, "0", None):
            with self.subTest(value=value), self.assertRaisesRegex(
                (TypeError, ValueError), "devices"
            ):
                self.load(accelerator="gpu", devices=[value])

    def test_gpu_counts_reject_zero_and_other_negative_values(self):
        """This test aims to verify that load_experiment_config reserves only -1 as the all-GPU sentinel.

        Test ID: EX04j
        Given: A GPU request with devices equal to zero or -2.
        When: Resolve each request.
        Expect: A ValueError identifying devices.
        Why: Unsupported sentinels must not silently select a different number of workers.
        """
        for value in (0, -2):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "devices"):
                self.load(accelerator="gpu", devices=value)

    def test_node_count_selects_ddp_with_one_worker_per_node(self):
        """This test aims to verify that trainer_options selects DDP for two nodes with one worker each.

        Test ID: EX04k
        Given: CPU devices=1 and num_nodes=2.
        When: Resolve runtime Trainer options.
        Expect: num_nodes remains two and strategy is ddp.
        Why: Distributed work can span nodes even when each node has only one device.
        """
        options = trainer_options(trainer_settings(num_nodes=2))
        self.assertEqual(options["num_nodes"], 2)
        self.assertEqual(options["strategy"], "ddp")

    def test_single_worker_keeps_automatic_strategy(self):
        """This test aims to verify that trainer_options leaves one CPU worker on the automatic strategy.

        Test ID: EX04l
        Given: One CPU device on one node without a launcher override.
        When: Resolve runtime Trainer options.
        Expect: strategy is auto.
        Why: A local training run should not initialize an unnecessary process group.
        """
        options = trainer_options(trainer_settings())
        self.assertEqual(options["strategy"], "auto")

    def test_runtime_options_preserve_caller_configuration(self):
        """This test aims to verify that trainer_options leaves the caller's request unchanged.

        Test ID: EX04m
        Given: Two CPU devices and an enabled Lightning launcher override.
        When: Resolve runtime Trainer options.
        Expect: The original request still equals an independent deep copy.
        Why: Saved configuration must retain user intent after runtime options are resolved.
        """
        settings = trainer_settings(devices=2, lightning_launcher=True)
        expected = copy.deepcopy(settings)
        trainer_options(settings)
        self.assertEqual(settings, expected)

    def test_runtime_options_retain_ordinary_training_controls(self):
        """This test aims to verify that trainer_options forwards epochs, accumulation and clipping unchanged.

        Test ID: EX04n
        Given: Seven epochs, accumulation of three batches and clipping at 0.25.
        When: Resolve runtime Trainer options.
        Expect: Those controls retain their exact values and lightning_launcher is absent.
        Why: Resolving the launcher must not discard ordinary Trainer configuration.
        """
        options = trainer_options(
            trainer_settings(max_epochs=7, accumulate_grad_batches=3, gradient_clip_val=0.25)
        )
        self.assertEqual(options["max_epochs"], 7)
        self.assertEqual(options["accumulate_grad_batches"], 3)
        self.assertEqual(options["gradient_clip_val"], 0.25)
        self.assertNotIn("lightning_launcher", options)

    def test_all_gpu_sentinel_resolves_to_visible_count(self):
        """This test aims to verify that trainer_options resolves devices=-1 to the number of visible CUDA devices.

        Test ID: EX04o
        Given: A GPU request selecting all devices and CUDA reporting three visible GPUs.
        When: Resolve runtime Trainer options.
        Expect: devices is three and strategy is ddp.
        Why: World-size decisions must use a real worker count rather than the negative sentinel.
        """
        with patch.object(devices.torch.cuda, "is_available", return_value=True), patch.object(
            devices.torch.cuda, "device_count", return_value=3
        ):
            options = trainer_options(trainer_settings(accelerator="gpu", devices=-1))
        self.assertEqual(options["devices"], 3)
        self.assertEqual(options["strategy"], "ddp")

    def test_runtime_gpu_indices_retain_requested_order(self):
        """This test aims to verify that trainer_options forwards selected visible CUDA indices without reordering.

        Test ID: EX04p
        Given: Four visible GPUs and a request for devices=[3, 1].
        When: Resolve runtime Trainer options.
        Expect: devices remains [3, 1] and two workers select ddp.
        Why: Explicit GPU placement must survive hardware validation.
        """
        with patch.object(devices.torch.cuda, "is_available", return_value=True), patch.object(
            devices.torch.cuda, "device_count", return_value=4
        ):
            options = trainer_options(trainer_settings(accelerator="gpu", devices=[3, 1]))
        self.assertEqual(options["devices"], [3, 1])
        self.assertEqual(options["strategy"], "ddp")

    def test_unavailable_cuda_rejects_gpu_request(self):
        """This test aims to verify that trainer_options rejects a GPU request when CUDA is unavailable.

        Test ID: EX04q
        Given: accelerator=gpu and a CUDA availability probe returning False.
        When: Resolve runtime Trainer options.
        Expect: A ValueError or RuntimeError identifying CUDA or GPU availability.
        Why: An impossible GPU request should fail before preparing scientific data.
        """
        with patch.object(devices.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex((ValueError, RuntimeError), "CUDA|GPU|gpu"):
                trainer_options(trainer_settings(accelerator="gpu"))

    def test_gpu_count_cannot_exceed_visible_devices(self):
        """This test aims to verify that trainer_options rejects a count larger than the visible GPU count.

        Test ID: EX04r
        Given: A request for three GPUs while CUDA reports two visible devices.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying devices or visible GPUs.
        Why: Device counts are interpreted within CUDA visibility, not the host's physical inventory.
        """
        with patch.object(devices.torch.cuda, "is_available", return_value=True), patch.object(
            devices.torch.cuda, "device_count", return_value=2
        ):
            with self.assertRaisesRegex(ValueError, "devices|visible|GPU"):
                trainer_options(trainer_settings(accelerator="gpu", devices=3))

    def test_gpu_index_cannot_exceed_visible_range(self):
        """This test aims to verify that trainer_options rejects indices outside the visible CUDA range.

        Test ID: EX04s
        Given: devices=[2] while only indices zero and one are visible.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying devices or visible GPUs.
        Why: A masked physical GPU number must not be mistaken for a visible logical index.
        """
        with patch.object(devices.torch.cuda, "is_available", return_value=True), patch.object(
            devices.torch.cuda, "device_count", return_value=2
        ):
            with self.assertRaisesRegex(ValueError, "devices|visible|GPU"):
                trainer_options(trainer_settings(accelerator="gpu", devices=[2]))

    def test_cpu_runtime_does_not_probe_cuda(self):
        """This test aims to verify that trainer_options does not consult CUDA for CPU execution.

        Test ID: EX04t
        Given: Two CPU workers and deliberately failing CUDA probes.
        When: Resolve runtime Trainer options.
        Expect: Resolution succeeds with devices=2 and strategy=ddp.
        Why: CPU-only environments should not depend on GPU runtime initialization.
        """
        with patch.object(devices.torch.cuda, "is_available", side_effect=AssertionError), patch.object(
            devices.torch.cuda, "device_count", side_effect=AssertionError
        ):
            options = trainer_options(trainer_settings(devices=2))
        self.assertEqual(options["devices"], 2)
        self.assertEqual(options["strategy"], "ddp")

    def test_launcher_override_requires_distributed_world(self):
        """This test aims to verify that trainer_options rejects a launcher override for a one-worker run.

        Test ID: EX04u
        Given: One CPU worker on one node with lightning_launcher=True.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying the launcher or distributed worker requirement.
        Why: An inactive distributed setting should not appear to change a local run.
        """
        with self.assertRaisesRegex(ValueError, "lightning_launcher|distributed|worker|device"):
            trainer_options(trainer_settings(lightning_launcher=True))

    def test_launcher_override_disables_unused_parameter_search(self):
        """This test aims to verify that trainer_options creates the explicit DDP launcher without unused-parameter discovery.

        Test ID: EX04v
        Given: Two CPU workers with lightning_launcher=True.
        When: Resolve runtime Trainer options.
        Expect: A DDPStrategy with find_unused_parameters=False.
        Why: The explicit launcher should retain the training model's ordinary DDP gradient contract.
        """
        strategy = trainer_options(
            trainer_settings(devices=2, lightning_launcher=True)
        )["strategy"]
        self.assertIsInstance(strategy, DDPStrategy)
        self.assertIs(strategy._ddp_kwargs["find_unused_parameters"], False)

    def test_automatic_environment_honors_slurm_launch(self):
        """This test aims to verify that Trainer selects SLURMEnvironment when scheduler variables describe an srun launch.

        Test ID: EX04w
        Given: Two CPU tasks and a complete mocked SLURM process environment.
        When: Construct Trainer with the default automatic environment policy, without fitting.
        Expect: Its DDP strategy uses SLURMEnvironment and externally created processes.
        Why: Scheduler-owned ranks must remain under the scheduler's control by default.
        """
        with patch.dict(os.environ, SLURM_ENVIRONMENT, clear=True):
            trainer = make_trainer(trainer_settings(devices=2))
            environment = trainer.strategy.cluster_environment
            self.assertIsInstance(environment, SLURMEnvironment)
            self.assertTrue(environment.creates_processes_externally)

    def test_explicit_launcher_overrides_slurm_detection(self):
        """This test aims to verify that Trainer uses LightningEnvironment under SLURM when explicitly requested.

        Test ID: EX04x
        Given: A four-node SLURM allocation, a one-node/two-CPU request and lightning_launcher=True.
        When: Construct Trainer without fitting or opening a process group.
        Expect: Its DDP strategy uses LightningEnvironment and internally created processes.
        Why: A manually launched job inside an allocation needs an explicit way to bypass scheduler rank detection.
        """
        slurm = {**SLURM_ENVIRONMENT, "SLURM_NNODES": "4", "SLURM_NTASKS": "8"}
        with patch.dict(os.environ, slurm, clear=True):
            trainer = make_trainer(trainer_settings(devices=2, lightning_launcher=True))
            environment = trainer.strategy.cluster_environment
            self.assertIsInstance(environment, LightningEnvironment)
            self.assertFalse(environment.creates_processes_externally)

    def test_automatic_environment_honors_torchrun_launch(self):
        """This test aims to verify that Trainer selects TorchElasticEnvironment for a torchrun process.

        Test ID: EX04y
        Given: WORLD_SIZE=2, rank zero and a TORCHELASTIC_RUN_ID in a mocked environment.
        When: Construct a two-CPU-worker Trainer without fitting.
        Expect: Its DDP strategy uses TorchElasticEnvironment and externally created processes.
        Why: The default launcher must honor ranks supplied by torchrun instead of spawning duplicates.
        """
        environment = {
            "WORLD_SIZE": "2",
            "RANK": "0",
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "2",
            "GROUP_RANK": "0",
            "TORCHELASTIC_RUN_ID": "spectralop-test",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29501",
        }
        with patch.dict(os.environ, environment, clear=True):
            trainer = make_trainer(trainer_settings(devices=2))
            cluster = trainer.strategy.cluster_environment
            self.assertIsInstance(cluster, TorchElasticEnvironment)
            self.assertTrue(cluster.creates_processes_externally)

    def test_runtime_device_failure_precedes_generation(self):
        """This test aims to verify that run_training refuses unavailable GPUs before creating generated data.

        Test ID: EX04z
        Given: A missing generated dataset, a GPU request and unavailable CUDA.
        When: Run the JSON experiment with generation patched to fail if called.
        Expect: A CUDA/GPU error, no generator call and no data/output directories.
        Why: A configuration that cannot train must not begin an expensive simulation first.
        """
        config = configuration()
        config["data"]["generate"] = generation_request()
        config["trainer"]["accelerator"] = "gpu"
        self.path.write_text(json.dumps(config), encoding="utf-8")
        with patch.object(devices.torch.cuda, "is_available", return_value=False), patch.object(
            trajectory_data, "prepare_generated", side_effect=AssertionError("generation must not start")
        ) as generate:
            with self.assertRaisesRegex((ValueError, RuntimeError), "CUDA|GPU|gpu"):
                run_training(self.path)
        generate.assert_not_called()
        self.assertFalse((self.directory / "prepared").exists())
        self.assertFalse((self.directory / "runs").exists())

    def test_external_world_size_must_match_requested_workers(self):
        """This test aims to verify that trainer_options rejects a launched world size different from the requested worker total.

        Test ID: EX04aa
        Given: An external process with WORLD_SIZE=2 and a request for one CPU worker.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying WORLD_SIZE or world size.
        Why: Selecting a local strategy inside a distributed launch could let every rank write the same output.
        """
        environment = {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "2"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "WORLD_SIZE|world.size"):
                trainer_options(trainer_settings())

    def test_external_local_world_size_must_match_devices(self):
        """This test aims to verify that trainer_options rejects an external local worker count different from devices.

        Test ID: EX04ab
        Given: WORLD_SIZE=2 and LOCAL_WORLD_SIZE=1 for a one-node request with two CPU workers.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying LOCAL_WORLD_SIZE or the local worker count.
        Why: Matching total ranks alone does not establish the requested per-node placement.
        """
        environment = {
            "LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1"
        }
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "LOCAL_WORLD_SIZE|local"):
                trainer_options(trainer_settings(devices=2))

    def test_external_global_rank_must_be_within_world(self):
        """This test aims to verify that trainer_options rejects an external rank outside its declared world.

        Test ID: EX04ac
        Given: WORLD_SIZE=2 with RANK=-1 or RANK=2 and an otherwise matching request.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying RANK or rank.
        Why: Every launched process must own a valid global worker identity.
        """
        for rank in ("-1", "2"):
            environment = {"LOCAL_RANK": "0", "RANK": rank, "WORLD_SIZE": "2"}
            with self.subTest(rank=rank), patch.dict(os.environ, environment, clear=True):
                with self.assertRaisesRegex(ValueError, "RANK|rank"):
                    trainer_options(trainer_settings(devices=2))

    def test_external_local_rank_must_be_within_device_count(self):
        """This test aims to verify that trainer_options rejects an external local rank without a requested device.

        Test ID: EX04ad
        Given: Two requested CPU workers with LOCAL_RANK=-1 or LOCAL_RANK=2.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying LOCAL_RANK or rank.
        Why: A local process must map to one of the configured devices on its node.
        """
        for rank in ("-1", "2"):
            environment = {"LOCAL_RANK": rank, "RANK": "0", "WORLD_SIZE": "2"}
            with self.subTest(rank=rank), patch.dict(os.environ, environment, clear=True):
                with self.assertRaisesRegex(ValueError, "LOCAL_RANK|rank"):
                    trainer_options(trainer_settings(devices=2))

    def test_external_node_rank_must_be_within_node_count(self):
        """This test aims to verify that trainer_options rejects an external node rank outside the configured cluster.

        Test ID: EX04ae
        Given: Two nodes with one CPU worker each and GROUP_RANK=-1 or GROUP_RANK=2.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying GROUP_RANK or node rank.
        Why: Multi-node execution must not accept a process assigned to an unconfigured node.
        """
        for rank in ("-1", "2"):
            environment = {
                "LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "2", "GROUP_RANK": rank
            }
            with self.subTest(rank=rank), patch.dict(os.environ, environment, clear=True):
                with self.assertRaisesRegex(ValueError, "GROUP_RANK|node.*rank"):
                    trainer_options(trainer_settings(num_nodes=2))

    def test_external_world_mismatch_precedes_generation(self):
        """This test aims to verify that run_training refuses a mismatched distributed launch before generating data.

        Test ID: EX04af
        Given: A missing generated dataset and WORLD_SIZE=2 for a one-worker CPU configuration.
        When: Run the experiment with generation patched to fail if called.
        Expect: A world-size error, no generator call and no created data/output directories.
        Why: Invalid rank configuration must not trigger duplicate dataset writes from separate processes.
        """
        config = configuration()
        config["data"]["generate"] = generation_request()
        self.path.write_text(json.dumps(config), encoding="utf-8")
        environment = {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "2"}
        with patch.dict(os.environ, environment, clear=True), patch.object(
            trajectory_data, "prepare_generated", side_effect=AssertionError("generation must not start")
        ) as generate:
            with self.assertRaisesRegex(ValueError, "WORLD_SIZE|world.size"):
                run_training(self.path)
        generate.assert_not_called()
        self.assertFalse((self.directory / "prepared").exists())
        self.assertFalse((self.directory / "runs").exists())

    def test_valid_nonzero_rank_can_resolve_a_multi_node_request(self):
        """This test aims to verify that trainer_options accepts a consistent nonzero rank in a multi-node world.

        Test ID: EX04ag
        Given: Two workers on each of two nodes, with global rank three, node rank one and local rank one.
        When: Resolve runtime options inside a mocked TorchElastic process.
        Expect: Resolution succeeds with devices=2, num_nodes=2 and strategy=ddp.
        Why: Rank validation must permit ordinary workers beyond rank zero and the first node.
        """
        environment = {
            "TORCHELASTIC_RUN_ID": "spectralop-test",
            "LOCAL_RANK": "1",
            "LOCAL_WORLD_SIZE": "2",
            "RANK": "3",
            "GROUP_RANK": "1",
            "WORLD_SIZE": "4",
        }
        with patch.dict(os.environ, environment, clear=True):
            options = trainer_options(trainer_settings(devices=2, num_nodes=2))
        self.assertEqual(options["devices"], 2)
        self.assertEqual(options["num_nodes"], 2)
        self.assertEqual(options["strategy"], "ddp")

    def test_global_rank_must_agree_with_node_and_local_rank(self):
        """This test aims to verify that trainer_options rejects a global rank inconsistent with its node and local ranks.

        Test ID: EX04ah
        Given: Two workers on one node with global rank one but local rank zero.
        When: Resolve runtime Trainer options.
        Expect: A ValueError identifying the inconsistent global rank.
        Why: Individually bounded rank numbers must also describe the same worker.
        """
        environment = {"LOCAL_RANK": "0", "RANK": "1", "WORLD_SIZE": "2"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "global rank"):
                trainer_options(trainer_settings(devices=2))

    def test_launcher_override_does_not_rewrite_process_environment(self):
        """This test aims to verify that trainer_options leaves scheduler environment variables unchanged when overriding detection.

        Test ID: EX04ai
        Given: SLURM variables and an explicit two-worker Lightning launcher request.
        When: Resolve runtime options and compare the process environment to a saved copy.
        Expect: Every environment name and value remains unchanged.
        Why: Choosing a Lightning environment must not corrupt scheduler information needed by other components.
        """
        with patch.dict(os.environ, SLURM_ENVIRONMENT, clear=True):
            before = dict(os.environ)
            trainer_options(trainer_settings(devices=2, lightning_launcher=True))
            self.assertEqual(dict(os.environ), before)

    def test_slurm_task_total_must_match_requested_workers(self):
        """This test aims to verify that trainer_options rejects a SLURM task total different from the configured world size.

        Test ID: EX04aj
        Given: SLURM_NTASKS=4 while both the request and per-node scheduler settings describe two workers on one node.
        When: Resolve runtime options with automatic environment selection.
        Expect: A ValueError identifying SLURM_NTASKS.
        Why: Contradictory scheduler totals could leave ranks waiting for workers that are never launched.
        """
        environment = {**SLURM_ENVIRONMENT, "SLURM_NTASKS": "4"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "SLURM_NTASKS"):
                trainer_options(trainer_settings(devices=2))

    def test_slurm_ranks_take_precedence_over_leftover_local_rank(self):
        """This test aims to verify that trainer_options uses SLURM ranks when a stale LOCAL_RANK remains in the environment.

        Test ID: EX04ak
        Given: A valid two-task SLURM environment with LOCAL_RANK=99 but no TorchElastic marker or launcher override.
        When: Resolve options and construct Trainer without fitting.
        Expect: Resolution succeeds and the strategy selects SLURMEnvironment.
        Why: Rank validation must follow the same environment precedence as Lightning's native selection.
        """
        environment = {**SLURM_ENVIRONMENT, "LOCAL_RANK": "99"}
        with patch.dict(os.environ, environment, clear=True):
            trainer = make_trainer(trainer_settings(devices=2))
            self.assertIsInstance(trainer.strategy.cluster_environment, SLURMEnvironment)

    def test_parent_node_rank_is_bounded_before_local_workers_launch(self):
        """This test aims to verify that trainer_options bounds NODE_RANK before a manual launch has assigned LOCAL_RANK.

        Test ID: EX04al
        Given: A two-node Lightning launcher request with only NODE_RANK=-1 or NODE_RANK=2 in the environment.
        When: Resolve runtime Trainer options before starting local workers.
        Expect: A ValueError identifying node rank.
        Why: An invalid parent-node identity must fail before workers and their output writes are launched.
        """
        for rank in ("-1", "2"):
            with self.subTest(rank=rank), patch.dict(os.environ, {"NODE_RANK": rank}, clear=True):
                with self.assertRaisesRegex(ValueError, "node rank"):
                    trainer_options(
                        trainer_settings(num_nodes=2, lightning_launcher=True)
                    )

    def test_slurm_accepts_cyclic_global_rank_placement(self):
        """This test aims to verify that trainer_options accepts a valid cyclic SLURM task placement.

        Test ID: EX04am
        Given: Two nodes with two workers each, where node zero's local rank one has global rank two.
        When: Resolve runtime options with automatic SLURM detection.
        Expect: Resolution succeeds with two devices, two nodes and strategy=ddp.
        Why: SLURM may distribute global ranks cyclically rather than in contiguous blocks per node.
        """
        environment = {
            **SLURM_ENVIRONMENT,
            "SLURM_NNODES": "2",
            "SLURM_NTASKS": "4",
            "SLURM_LOCALID": "1",
            "SLURM_PROCID": "2",
        }
        with patch.dict(os.environ, environment, clear=True):
            options = trainer_options(trainer_settings(devices=2, num_nodes=2))
        self.assertEqual(options["devices"], 2)
        self.assertEqual(options["num_nodes"], 2)
        self.assertEqual(options["strategy"], "ddp")

    def test_slurm_global_rank_must_be_within_world(self):
        """This test aims to verify that trainer_options rejects SLURM global ranks outside the declared worker count.

        Test ID: EX04an
        Given: A four-task SLURM world with SLURM_PROCID=-1 or SLURM_PROCID=4.
        When: Resolve a matching two-node request with two devices per node.
        Expect: A ValueError identifying global rank.
        Why: Allowing cyclic task placement must not permit a nonexistent worker identity.
        """
        for rank in ("-1", "4"):
            environment = {
                **SLURM_ENVIRONMENT,
                "SLURM_NNODES": "2",
                "SLURM_NTASKS": "4",
                "SLURM_PROCID": rank,
            }
            with self.subTest(rank=rank), patch.dict(os.environ, environment, clear=True):
                with self.assertRaisesRegex(ValueError, "global rank"):
                    trainer_options(trainer_settings(devices=2, num_nodes=2))

    def test_determinism_defaults_to_false(self):
        """This test aims to verify that load_experiment_config leaves deterministic algorithms disabled by default.

        Test ID: EX04ao
        Given: A trainer request with no deterministic setting.
        When: Resolve the JSON configuration.
        Expect: deterministic is False.
        Why: Model operations without deterministic accelerator kernels must remain available unless explicitly restricted.
        """
        self.assertIs(self.load()["deterministic"], False)

    def test_determinism_requires_boolean(self):
        """This test aims to verify that load_experiment_config accepts only a Boolean deterministic setting.

        Test ID: EX04ap
        Given: deterministic is zero, one, null, a string or a list.
        When: Resolve each request.
        Expect: A TypeError identifying deterministic.
        Why: Truthy strings must not unexpectedly enable or disable deterministic kernels.
        """
        for value in (0, 1, None, "false", []):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "deterministic"):
                self.load(deterministic=value)

    def test_runtime_options_forward_explicit_determinism(self):
        """This test aims to verify that trainer_options retains an explicit request for deterministic algorithms.

        Test ID: EX04aq
        Given: An otherwise ordinary single-worker request with deterministic=True.
        When: Resolve runtime Trainer options.
        Expect: deterministic remains True.
        Why: Launcher selection must not discard the user's reproducibility constraint.
        """
        options = trainer_options(trainer_settings(deterministic=True))
        self.assertIs(options["deterministic"], True)


if __name__ == "__main__":
    unittest.main()
