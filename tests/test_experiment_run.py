"""Real tiny experiments verify preparation ownership and saved training results."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import torch

from datum.config import GeneratedSourceConfig
from datum.preparation import GroupKFoldConfig, load_prepared, prepare_generated

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.models import build_fno, build_sno, build_lsno, build_lfno, with_unet
from spectralop.training import runner, trajectory_data
from spectralop.training.configuration import load_experiment_config


def run_config(root, *, family="fno", output="run", unet=None, history=1):
    """Describe one small public-builder experiment on six diffusion records."""
    parameters = dict(in_channels=history, out_channels=1, hidden_channels=4, n_layers=1)
    if family in ("fno", "lfno"):
        parameters["n_modes"] = [4, 4]
    if family != "fno":
        parameters["size"] = [8, 8]
    if family in ("sno", "lsno"):
        parameters["shears"] = [1]
    if family in ("lsno", "lfno"):
        parameters.update(
            residual_channels=[history - 1],
            predictor_hidden_channels=4,
            predictor_n_modes=[4, 4],
            predictor_n_layers=1,
            n_streams=1,
            steps=1,
            sigma=0.0,
        )
    return {
        "version": 1,
        "seed": 47,
        "output_dir": str(root / output),
        "data": {
            "path": str(root / "prepared"),
            "fold": 0,
            "field": "state",
            "history": history,
            "generate": {
                "source": {
                    "source_id": "experiment-diffusion",
                    "provider": "datum",
                    "problem": "controlled_diffusion",
                    "n_records": 6,
                    "generation_seed": 29,
                    "parameters": {
                        "N": 8,
                        "T": 3,
                        "dt": 0.1,
                        "ic_max_mode": 2,
                        "dtype": "float64",
                    },
                },
                "split": {"policy": "group_kfold", "n_splits": 3, "seed": 17},
                "workers": 1,
            },
        },
        "model": {"name": family, "parameters": parameters, "unet": unet},
        "training": {"optimizer": {"lr": 0.005}},
        "loader": {"batch_size": 2, "num_workers": 0},
        "trainer": {"max_epochs": 1, "accelerator": "cpu", "devices": 1},
    }


def write_config(root, config, name="experiment.json"):
    path = root / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def prepare_configured_data(config):
    """Create an existing fixture through Datum's public preparation API."""
    generation = config["data"]["generate"]
    source = GeneratedSourceConfig(**generation["source"])
    split = dict(generation["split"])
    split.pop("policy")
    return prepare_generated(
        source, config["data"]["path"], split=GroupKFoldConfig(**split)
    )


def file_bytes(root):
    """Snapshot artifacts so refusal tests can detect any overwritten bytes."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def public_model(config):
    """Independently compose the documented public builders for an expected state."""
    factories = {
        "fno": build_fno,
        "sno": build_sno,
        "lsno": build_lsno,
        "lfno": build_lfno,
    }
    model = factories[config["model"]["name"]](**config["model"]["parameters"])
    if config["model"]["unet"] is not None:
        model = with_unet(model, **config["model"]["unet"])
    return model


class ExperimentRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-experiment-run-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.config = run_config(cls.root)
        pl.seed_everything(cls.config["seed"], workers=True)
        initial = public_model(cls.config)
        cls.initial_parameters = {
            "model." + name: value.detach().clone()
            for name, value in initial.named_parameters()
        }
        with patch.object(
            trajectory_data, "prepare_generated", wraps=prepare_generated
        ) as generate:
            cls.output = runner.run_training(write_config(cls.root, cls.config))
        cls.generation_calls = generate.call_count
        cls.result = json.loads((cls.output / "result.json").read_text())
        cls.metadata = json.loads((cls.output / "run.json").read_text())
        cls.checkpoint = torch.load(
            cls.output / cls.result["best_checkpoint"],
            map_location="cpu",
            weights_only=False,
        )

    def test_missing_preparation_is_generated_once(self):
        """This test aims to verify that run_training generates one missing Datum preparation.

        Test ID: EX03a
        Given: Both the requested source directory and output directory are absent, with six diffusion records and a grouped split.
        When: Run the one-epoch CPU experiment with a counting wrapper around real preparation.
        Expect: One preparation call, six loadable records and three saved folds inside output_dir, with no sibling source created.
        Why: Repeated generation would waste work or change the scientific population used by training.
        """
        records, plan = load_prepared(self.output)
        self.assertEqual(self.generation_calls, 1)
        self.assertEqual(len(records), 6)
        self.assertEqual(len(plan.folds), 3)
        self.assertFalse(Path(self.config["data"]["path"]).exists())

    def test_training_changes_model_parameters(self):
        """This test aims to verify that run_training performs an actual optimizer update.

        Test ID: EX03b
        Given: An independently constructed FNO initialized with the configured seed 47.
        When: Compare its parameters with the real one-epoch experiment checkpoint.
        Expect: At least one trainable parameter differs and global_step is two, covering all four adjacent training pairs.
        Why: Producing output files alone would not show that scientific data reached optimization.
        """
        saved = self.checkpoint["state_dict"]
        self.assertEqual(self.result["global_step"], 2)
        self.assertTrue(
            any(
                not torch.equal(initial, saved[name])
                for name, initial in self.initial_parameters.items()
            )
        )

    def test_completed_run_identifies_best_and_last_checkpoints(self):
        """This test aims to verify that run_training publishes usable best and last checkpoint paths.

        Test ID: EX03c
        Given: One completed CPU training epoch with two validation records.
        When: Read result.json and the paths it names relative to the output directory.
        Expect: Status completed, distinct best/last files and a finite validation score.
        Why: Consumers need explicit completed-run artifacts rather than guessing from filenames.
        """
        self.assertEqual(self.result["status"], "completed")
        best = self.output / self.result["best_checkpoint"]
        last = self.output / self.result["last_checkpoint"]
        self.assertTrue(best.is_file())
        self.assertTrue(last.is_file())
        self.assertNotEqual(best, last)
        self.assertTrue(
            torch.isfinite(torch.tensor(self.result["best_validation_loss"]))
        )

    def test_csv_records_the_validation_loss_used_for_selection(self):
        """This test aims to verify that run_training saves the same validation objective it selects on.

        Test ID: EX03d
        Given: A completed one-epoch run and its best-checkpoint validation score.
        When: Read the actual CSVLogger metrics rows.
        Expect: A finite train_loss and one val_loss equal to the saved best score.
        Why: Experiment comparisons require inspectable training metrics consistent with checkpoint selection.
        """
        with (self.output / "metrics" / "metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        losses = [float(row["val_loss"]) for row in rows if row.get("val_loss")]
        training = [float(row["train_loss"]) for row in rows if row.get("train_loss")]
        self.assertEqual(losses, [self.result["best_validation_loss"]])
        self.assertEqual(len(training), 1)
        self.assertTrue(torch.isfinite(torch.tensor(training[0])))

    def test_metadata_preserves_authoritative_saved_memberships(self):
        """This test aims to verify that run_training records exactly the selected saved fold roles.

        Test ID: EX03e
        Given: Datum's three saved folds and configured fold zero.
        When: Compare run.json memberships to the public load_prepared result.
        Expect: Ordered train, val and test record/group identities match fold zero exactly.
        Why: New split draws or omitted identities would prevent auditing scientific leakage and reuse.
        """
        _, plan = load_prepared(self.output)
        expected = {
            role: [
                {"record_id": ref.record_id, "group_id": ref.group_id}
                for ref in getattr(plan.folds[0], role)
            ]
            for role in ("train", "val", "test")
        }
        self.assertEqual(self.metadata["data"]["memberships"], expected)

    def test_metadata_identifies_preparation_and_tensor_contract(self):
        """This test aims to verify that run_training records the exact source manifest and frame contract.

        Test ID: EX03f
        Given: Every adjacent frame pair of field state is used on an 8-by-8 diffusion grid.
        When: Read run.json data identity, pairing policy and tensor-description fields.
        Expect: The manifest SHA-256 matches its bytes, and one-frame history with stride one, next-frame targets, axes and shape is explicit.
        Why: A model checkpoint alone cannot recover the scientific meaning of its input and output channels.
        """
        preparation = self.output / "preparation.json"
        data = self.metadata["data"]
        self.assertEqual(
            data["preparation_sha256"],
            hashlib.sha256(preparation.read_bytes()).hexdigest(),
        )
        self.assertEqual(data["field"], "state")
        self.assertEqual(data["pairing"], {
            "history": 1, "stride": 1, "target_offset": 1,
            "input_order": "time_then_channel",
        })
        self.assertEqual(data["input_tensor_axes"], ["batch", "channel", "x", "y"])
        self.assertEqual(data["field_description"]["shape"], [1, 8, 8])

    def test_existing_preparation_reuses_bytes_without_generation(self):
        """This test aims to verify that run_training reuses a verified preparation without regeneration.

        Test ID: EX03g
        Given: Existing diffusion arrays prepared with one worker and a generator patched to raise if called.
        When: Run matching source/split settings with two requested generation workers in a new output directory.
        Expect: Training completes from a copied preparation and every existing source file retains identical bytes.
        Why: Reusing scientific arrays must remain independent of current generation execution.
        """
        prepared = self.output
        before = file_bytes(prepared)
        config = run_config(self.root, output="reuse")
        config["data"]["path"] = str(prepared)
        config["data"]["generate"]["workers"] = 2
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("existing data must not regenerate"),
        ):
            output = runner.run_training(
                write_config(self.root, config, "reuse.json")
            )
        self.assertTrue((output / "result.json").is_file())
        self.assertEqual(file_bytes(prepared), before)
        self.assertEqual(
            (output / "preparation.json").read_bytes(),
            (prepared / "preparation.json").read_bytes(),
        )

    def test_existing_preparation_needs_no_generation_request(self):
        """This test aims to verify that run_training accepts existing data without a generation recipe.

        Test ID: EX03h
        Given: The saved preparation and no data.generate key in a new run configuration.
        When: Train with preparation patched to raise if called.
        Expect: A completed result using the existing data.
        Why: Consuming validated artifacts should not require reconstructing the original generation request.
        """
        config = run_config(self.root, output="consume")
        config["data"]["path"] = str(self.output)
        config["data"].pop("generate")
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("recipe-free consumption must not generate"),
        ):
            output = runner.run_training(
                write_config(self.root, config, "consume.json")
            )
        self.assertEqual(
            json.loads((output / "result.json").read_text())["status"], "completed"
        )

    def test_all_model_families_complete_real_training(self):
        """This test aims to verify that run_training dispatches all four supported public model families.

        Test ID: EX03i
        Given: The same saved diffusion fold and small FNO, SNO, LSNO and LFNO configurations.
        When: Fit each family for one CPU epoch through run_training.
        Expect: Each model produces a completed run with two optimizer updates over four adjacent pairs.
        Why: Valid configuration names do not alone prove builder arguments and actual training are compatible.
        """
        self.assertEqual(self.result["global_step"], 2)
        for family in ("sno", "lsno", "lfno"):
            with self.subTest(family=family):
                config = run_config(self.root, family=family, output=family)
                output = runner.run_training(
                    write_config(self.root, config, f"{family}.json")
                )
                result = json.loads((output / "result.json").read_text())
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["global_step"], 2)

    def test_unet_enhancements_complete_real_training(self):
        """This test aims to verify that run_training applies configured U and IU enhancements before fitting.

        Test ID: EX03j
        Given: U-FNO and IU-LSNO with two hidden U-Net channels and one level.
        When: Fit each configured enhancement for one CPU epoch.
        Expect: A completed checkpoint contains U-Net block parameters for each variant.
        Why: Recording enhancement settings without composing the actual model would silently train the base model.
        """
        for variant, family in (("u", "fno"), ("iu", "lsno")):
            with self.subTest(variant=variant):
                options = {"variant": variant, "unet_channels": 2, "unet_levels": 1}
                if variant == "iu":
                    options.update(iterations=2, delta=0.5)
                config = run_config(
                    self.root, family=family, output=variant, unet=options
                )
                output = runner.run_training(
                    write_config(self.root, config, f"{variant}.json")
                )
                result = json.loads((output / "result.json").read_text())
                checkpoint = torch.load(
                    output / result["last_checkpoint"],
                    map_location="cpu",
                    weights_only=False,
                )
                self.assertEqual(result["status"], "completed")
                self.assertTrue(
                    any("unets." in name for name in checkpoint["state_dict"])
                )

    def test_configured_gradient_accumulation_controls_optimizer_steps(self):
        """This test aims to verify that run_training passes accumulation settings into actual optimization.

        Test ID: EX03u
        Given: Two three-frame training records provide four adjacent pairs, with batch size one and accumulation equal to two.
        When: Fit one CPU epoch from the JSON configuration.
        Expect: Exactly two optimizer updates are saved in result.json.
        Why: Ignoring accumulation would apply four updates and change the effective training batch size.
        """
        config = run_config(self.root, output="accumulation")
        config["loader"]["batch_size"] = 1
        config["trainer"]["accumulate_grad_batches"] = 2
        output = runner.run_training(
            write_config(self.root, config, "accumulation.json")
        )
        result = json.loads((output / "result.json").read_text())
        self.assertEqual(result["global_step"], 2)

    def test_configured_gradient_clipping_limits_actual_gradient_norm(self):
        """This test aims to verify that run_training applies the configured gradient norm limit.

        Test ID: EX03v
        Given: Two FNO updates covering every adjacent training pair and gradient_clip_val equal to 0.0001.
        When: A wrapper observes the real norm-clipping operation and its resulting gradients.
        Expect: The initial norm exceeds 0.0001, the requested limit reaches clipping, and the final norm is at most 0.000101.
        Why: Merely storing a clipping value would leave optimization exposed to the unchanged large gradient.
        """
        config = run_config(self.root, output="clipping")
        config["trainer"]["gradient_clip_val"] = 0.0001
        original_clip = torch.nn.utils.clip_grad_norm_
        observations = []

        def observed_clip(parameters, max_norm, *args, **kwargs):
            parameters = list(parameters)
            before = original_clip(parameters, max_norm, *args, **kwargs)
            norms = [
                parameter.grad.norm()
                for parameter in parameters
                if parameter.grad is not None
            ]
            after = torch.stack(norms).norm()
            observations.append((float(max_norm), float(before), float(after)))
            return before

        with patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=observed_clip):
            runner.run_training(write_config(self.root, config, "clipping.json"))
        self.assertEqual(len(observations), 2)
        for limit, before, after in observations:
            self.assertEqual(limit, 0.0001)
            self.assertGreater(before, limit)
            self.assertLessEqual(after, 0.000101)

    def test_configured_early_stopping_ends_fit_before_epoch_limit(self):
        """This test aims to verify that run_training activates early stopping from its JSON section.

        Test ID: EX03w
        Given: Five maximum epochs, patience zero and min_delta one million on the small finite-loss fixture.
        When: Fit the configured experiment.
        Expect: The first non-improving validation stops training after four updates at checkpoint epoch one.
        Why: Ignoring the callback would continue all five epochs despite the explicit stopping policy.
        """
        config = run_config(self.root, output="stopping")
        config["trainer"]["max_epochs"] = 5
        config["early_stopping"] = {"patience": 0, "min_delta": 1_000_000.0}
        output = runner.run_training(
            write_config(self.root, config, "stopping.json")
        )
        result = json.loads((output / "result.json").read_text())
        checkpoint = torch.load(
            output / result["last_checkpoint"], map_location="cpu", weights_only=False
        )
        self.assertEqual(result["global_step"], 4)
        self.assertEqual(checkpoint["epoch"], 1)


    def test_configured_plateau_scheduler_reaches_checkpoint(self):
        """This test aims to verify that run_training installs the configured validation-loss scheduler.

        Test ID: EX03x
        Given: Two FNO epochs with an Adam optimizer and a plateau scheduler using factor 0.3 and patience zero.
        When: Train from JSON and load the last checkpoint.
        Expect: One saved scheduler has factor 0.3, patience zero and a finite observed validation loss.
        Why: Parsing scheduler settings alone would not establish that the actual Trainer observes validation with them.
        """
        config = run_config(self.root, output="plateau")
        config["trainer"]["max_epochs"] = 2
        config["training"]["optimizer"] = {
            "name": "adam", "lr": 0.005,
            "scheduler": {"name": "plateau", "factor": 0.3, "patience": 0},
        }
        output = runner.run_training(write_config(self.root, config, "plateau.json"))
        result = json.loads((output / "result.json").read_text())
        checkpoint = torch.load(
            output / result["last_checkpoint"], map_location="cpu", weights_only=False,
        )
        self.assertEqual(len(checkpoint["lr_schedulers"]), 1)
        scheduler = checkpoint["lr_schedulers"][0]
        self.assertEqual(scheduler["factor"], 0.3)
        self.assertEqual(scheduler["patience"], 0)
        self.assertTrue(torch.isfinite(torch.tensor(scheduler["best"])))

    def test_all_model_families_train_with_two_frame_history(self):
        """This test aims to verify that run_training fits every model family using two-frame inputs and a next-frame target.

        Test ID: EX03y
        Given: Two three-frame training trajectories, history two, two model input channels and one output channel.
        When: Fit FNO, SNO, LSNO and LFNO for one CPU epoch; Lagrangian residuals select channel one, the latest input frame.
        Expect: Every run completes one optimizer update using its two available trajectory windows.
        Why: Multi-frame channel packing must work through the actual model interfaces, including explicit Lagrangian residual selection.
        """
        for family in ("fno", "sno", "lsno", "lfno"):
            with self.subTest(family=family):
                config = run_config(
                    self.root, family=family, history=2, output=f"history-{family}"
                )
                output = runner.run_training(
                    write_config(self.root, config, f"history-{family}.json")
                )
                result = json.loads((output / "result.json").read_text())
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["global_step"], 1)

    def test_metadata_counts_all_adjacent_pairs(self):
        """This test aims to verify that run_training records the number of generated training and validation samples.

        Test ID: EX03z
        Given: Two three-frame trajectories in each selected train and validation role with history one.
        When: Read the completed run's sample_counts provenance.
        Expect: Four training pairs and four validation pairs are recorded.
        Why: Record counts alone do not disclose how many temporal examples actually contribute to optimization and model selection.
        """
        self.assertEqual(self.metadata["data"]["sample_counts"], {"train": 4, "val": 4})

    def test_metadata_identifies_every_pair_without_test_samples(self):
        """This test aims to verify that run_training records each used pair's scientific identity, frames and times.

        Test ID: EX03aa
        Given: The authoritative saved fold and two adjacent pairs from each three-frame train or validation trajectory.
        When: Compare run.json samples to identities and observation times read independently from Datum records.
        Expect: Every train and validation pair appears exactly once in order, and no test sample list is included.
        Why: Pair provenance must allow auditing the data used for learning without moving held-out trajectories into development roles.
        """
        records, plan = load_prepared(self.output)
        catalog = {record.record_id: record for record in records}
        expected = {}
        for role in ("train", "val"):
            samples = []
            for ref in getattr(plan.folds[0], role):
                times = catalog[ref.record_id].fields["state"].coordinates["time"]
                for frame in range(len(times) - 1):
                    samples.append({
                        "record_id": ref.record_id,
                        "group_id": ref.group_id,
                        "input_frames": [frame],
                        "target_frame": frame + 1,
                        "input_times": [float(times[frame])],
                        "target_time": float(times[frame + 1]),
                    })
            expected[role] = samples
        self.assertEqual(self.metadata["data"]["samples"], expected)

    def test_saved_configuration_uses_bundle_relative_paths(self):
        """This test aims to verify that run_training saves configuration paths relative to its experiment bundle.

        Test ID: EX03ac
        Given: A completed run requested with absolute output and source paths.
        When: Read config.json and run.json's configuration section.
        Expect: Both declare output_dir and data.path as '.', resolving to the bundle itself.
        Why: Moving the bundle must not leave its recorded training configuration pointing to the old location.
        """
        saved = json.loads((self.output / "config.json").read_text())
        self.assertEqual(saved["output_dir"], ".")
        self.assertEqual(saved["data"]["path"], ".")
        self.assertEqual(self.metadata["configuration"], saved)
        resolved = load_experiment_config(self.output / "config.json")
        self.assertEqual(resolved["output_dir"], str(self.output))
        self.assertEqual(resolved["data"]["path"], str(self.output))

    def test_request_preserves_original_resolved_locations(self):
        """This test aims to verify that run_training retains the originally requested locations separately.

        Test ID: EX03ad
        Given: The requested source is a missing sibling named prepared and the output is a directory named run.
        When: Read request.json after the completed experiment.
        Expect: It retains the absolute requested source and output paths.
        Why: Portable active settings must not erase where the user originally asked to read or save the experiment.
        """
        requested = json.loads((self.output / "request.json").read_text())
        self.assertEqual(requested["output_dir"], str(self.output))
        self.assertEqual(requested["data"]["path"], self.config["data"]["path"])

    def test_completed_result_identifies_saved_loss_plot(self):
        """This test aims to verify that run_training publishes the generated loss plot with its metrics source.

        Test ID: EX03ae
        Given: A completed one-epoch fit with CSV training and validation losses.
        When: Resolve the metrics_csv and loss_plot entries in result.json.
        Expect: They name metrics/metrics.csv and plots/loss.png, with an existing CSV and PNG image.
        Why: A completed bundle must expose the loss visualization and the numeric values from which it was rendered.
        """
        self.assertEqual(self.result["metrics_csv"], "metrics/metrics.csv")
        self.assertEqual(self.result["loss_plot"], "plots/loss.png")
        self.assertTrue((self.output / self.result["metrics_csv"]).is_file())
        image = (self.output / self.result["loss_plot"]).read_bytes()
        self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_generation_without_data_path_builds_the_output_bundle(self):
        """This test aims to verify that run_training defaults its generated preparation to output_dir.

        Test ID: EX03af
        Given: A generation request with data.path omitted and a new output directory.
        When: Train one CPU epoch through the JSON runner.
        Expect: The output itself contains a loadable six-record preparation and a completed result.
        Why: A standalone generated experiment must not require an unrelated source-directory declaration.
        """
        config = run_config(self.root, output="implicit-source")
        config["data"].pop("path")
        output = runner.run_training(write_config(self.root, config, "implicit-source.json"))
        records, _ = load_prepared(output)
        self.assertEqual(len(records), 6)
        self.assertEqual(json.loads((output / "result.json").read_text())["status"], "completed")


class ExperimentRefusalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-experiment-refusal-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = run_config(self.root)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_missing_preparation_without_recipe_fails(self):
        """This test aims to verify that run_training refuses absent data without an explicit generation recipe.

        Test ID: EX03k
        Given: A missing data directory and no data.generate key.
        When: Run training with the generator patched to fail if invoked.
        Expect: FileNotFoundError naming data.path and no generated directory.
        Why: Training must not invent scientific data or select implicit generator defaults.
        """
        self.config["data"].pop("generate")
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("missing recipe must not generate"),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "data.path"):
                runner.run_training(write_config(self.root, self.config))
        self.assertFalse(Path(self.config["data"]["path"]).exists())

    def test_incomplete_preparation_is_not_replaced(self):
        """This test aims to verify that run_training preserves an incomplete existing data directory.

        Test ID: EX03l
        Given: An existing prepared directory containing only an unrelated sentinel file.
        When: Request training with a generation recipe and a generator that raises if called.
        Expect: Missing preparation.json raises FileNotFoundError and the sentinel remains unchanged.
        Why: Existing paths must never be treated as permission to destroy or silently regenerate data.
        """
        prepared = Path(self.config["data"]["path"])
        prepared.mkdir()
        (prepared / "sentinel.txt").write_text(
            "unfinished scientific work", encoding="utf-8"
        )
        before = file_bytes(prepared)
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("incomplete artifacts must not regenerate"),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "preparation.json"):
                runner.run_training(write_config(self.root, self.config))
        self.assertEqual(file_bytes(prepared), before)

    def test_source_mismatch_is_rejected_without_overwrite(self):
        """This test aims to verify that run_training rejects a generation source differing from saved data.

        Test ID: EX03m
        Given: A saved diffusion source with generation seed 29 and a request for seed 30.
        When: Run training against the existing preparation.
        Expect: A source mismatch error and byte-identical preparation artifacts.
        Why: A path match does not establish that existing data represents the requested scientific experiment.
        """
        prepared = prepare_configured_data(self.config)
        before = file_bytes(prepared)
        self.config["data"]["generate"]["source"]["generation_seed"] = 30
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("mismatched data must not regenerate"),
        ):
            with self.assertRaisesRegex(ValueError, "source.*does not match"):
                runner.run_training(write_config(self.root, self.config))
        self.assertEqual(file_bytes(prepared), before)

    def test_split_mismatch_is_rejected_without_overwrite(self):
        """This test aims to verify that run_training rejects split settings differing from saved memberships.

        Test ID: EX03n
        Given: A saved grouped split with seed 17 and a request for seed 18.
        When: Run training against the existing preparation.
        Expect: A split mismatch error and byte-identical preparation artifacts.
        Why: Resampling or relabeling saved folds would compromise authoritative scientific membership.
        """
        prepared = prepare_configured_data(self.config)
        before = file_bytes(prepared)
        self.config["data"]["generate"]["split"]["seed"] = 18
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("split mismatch must not regenerate"),
        ):
            with self.assertRaisesRegex(ValueError, "split.*does not match"):
                runner.run_training(write_config(self.root, self.config))
        self.assertEqual(file_bytes(prepared), before)

    def test_existing_output_is_refused_before_generation(self):
        """This test aims to verify that run_training refuses an existing output directory before generation.

        Test ID: EX03o
        Given: A run directory containing a sentinel and an absent preparation directory.
        When: Request training with a generator patched to fail if called.
        Expect: FileExistsError, no preparation, and unchanged output files.
        Why: A new run must not overwrite earlier results or generate unused data after output refusal.
        """
        output = Path(self.config["output_dir"])
        output.mkdir()
        (output / "sentinel.txt").write_text("keep this result", encoding="utf-8")
        before = file_bytes(output)
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("output conflict must precede generation"),
        ):
            with self.assertRaisesRegex(
                FileExistsError, "output directory already exists"
            ):
                runner.run_training(write_config(self.root, self.config))
        self.assertEqual(file_bytes(output), before)
        self.assertFalse(Path(self.config["data"]["path"]).exists())

    def test_source_json_scalar_types_must_match_saved_recipe(self):
        """This test aims to verify that run_training compares saved generation values without Python coercion.

        Test ID: EX03p
        Given: A saved source with dt equal to JSON 1.0 and requests using true or integer 1.
        When: Reuse that preparation with generation patched to raise if called.
        Expect: A source mismatch for each JSON type and unchanged preparation files.
        Why: Python equality treats True, 1 and 1.0 alike although the requested JSON recipe is different.
        """
        self.config["data"]["generate"]["source"]["parameters"]["dt"] = 1.0
        prepared = prepare_configured_data(self.config)
        before = file_bytes(prepared)
        for index, value in enumerate((True, 1)):
            with self.subTest(value=value):
                self.config["data"]["generate"]["source"]["parameters"]["dt"] = value
                self.config["output_dir"] = str(self.root / f"scalar-type-{index}")
                with patch.object(
                    trajectory_data,
                    "prepare_generated",
                    side_effect=AssertionError(
                        "JSON type mismatch must not regenerate"
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "source.*does not match"):
                        runner.run_training(write_config(self.root, self.config))
                self.assertEqual(file_bytes(prepared), before)

    def test_saved_fold_index_must_exist(self):
        """This test aims to verify that run_training rejects a fold absent from the saved preparation.

        Test ID: EX03q
        Given: Three saved folds numbered zero through two and a request for fold three.
        When: Run the configured experiment.
        Expect: ValueError naming data.fold before any completed result is written.
        Why: Training must not silently wrap an index or choose another scientific membership.
        """
        prepare_configured_data(self.config)
        self.config["data"]["fold"] = 3
        with self.assertRaisesRegex(ValueError, "data.fold exceeds"):
            runner.run_training(write_config(self.root, self.config))
        self.assertFalse((Path(self.config["output_dir"]) / "result.json").exists())

    def test_model_input_channels_must_match_history(self):
        """This test aims to verify that run_training rejects input channels incompatible with the history window.

        Test ID: EX03r
        Given: A one-channel diffusion field, history one and an FNO requesting two input channels.
        When: Run the configured experiment.
        Expect: ValueError naming model in_channels before optimization.
        Why: The runner must not duplicate scientific channels or infer a different history length.
        """
        prepare_configured_data(self.config)
        self.config["model"]["parameters"]["in_channels"] = 2
        with self.assertRaisesRegex(ValueError, "model in_channels must equal"):
            runner.run_training(write_config(self.root, self.config))

    def test_model_output_channels_must_match_next_frame(self):
        """This test aims to verify that run_training rejects output channels incompatible with the next-frame target.

        Test ID: EX03ab
        Given: A one-channel diffusion trajectory and an FNO with one input channel but two output channels.
        When: Run the configured experiment.
        Expect: ValueError naming model out_channels before optimization.
        Why: Each next-frame prediction must contain exactly the scientific channels in its target.
        """
        prepare_configured_data(self.config)
        self.config["model"]["parameters"]["out_channels"] = 2
        with self.assertRaisesRegex(ValueError, "model out_channels must match"):
            runner.run_training(write_config(self.root, self.config))

    def test_fixed_model_grid_must_match_selected_field(self):
        """This test aims to verify that run_training rejects a fixed model grid differing from prepared data.

        Test ID: EX03s
        Given: An 8-by-8 diffusion field and an SNO configured for an 8-by-10 grid.
        When: Run the configured experiment.
        Expect: ValueError naming the model size mismatch before optimization.
        Why: Silent resampling would change the physical grid and the requested spectral operator.
        """
        self.config = run_config(self.root, family="sno")
        prepare_configured_data(self.config)
        self.config["model"]["parameters"]["size"] = [8, 10]
        with self.assertRaisesRegex(ValueError, "model size must match"):
            runner.run_training(write_config(self.root, self.config))

    def test_corrupt_preparation_array_is_never_regenerated(self):
        """This test aims to verify that run_training rejects a corrupted saved array without repairing data.

        Test ID: EX03t
        Given: A valid preparation whose first NumPy file has one changed byte and a failing generation mock.
        When: Run training against that existing preparation.
        Expect: An array checksum error and unchanged corrupted preparation bytes.
        Why: Treating integrity failure as a cache miss would conceal changes to the scientific experiment.
        """
        prepared = prepare_configured_data(self.config)
        array = next(prepared.rglob("*.npy"))
        damaged = bytearray(array.read_bytes())
        damaged[-1] ^= 1
        array.write_bytes(damaged)
        before = file_bytes(prepared)
        with patch.object(
            trajectory_data,
            "prepare_generated",
            side_effect=AssertionError("corrupted arrays must not regenerate"),
        ):
            with self.assertRaisesRegex(ValueError, "array checksum mismatch"):
                runner.run_training(write_config(self.root, self.config))
        self.assertEqual(file_bytes(prepared), before)


if __name__ == "__main__":
    unittest.main()
