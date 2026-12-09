"""Exercise native fine-grid validation, checkpoint replay and test forecasts."""

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from datum.records import Field, Record
from datum.preparation import load_prepared

from spectralop.training import benchmark, runner
from spectralop.training.callbacks import _resolved_architecture
from spectralop.training.evaluate import (
    _COLUMNS, _checked_forecast_field, _figures, _forecast, _load_model, _read_fit, _select_winners, evaluate,
)
from spectralop.training.trajectory_data import _preparation_checksum
from spectralop.training.trajectory_pairs import trajectory_rollout
from test_benchmark_run import save_benchmark, tiny_benchmark
from test_experiment_distributed import distributed_config, invoke_distributed_cli
from test_rollout_evaluation import recorded_fit
from test_rollout_validation_run import independent_validation_components


def read_json(path):
    return json.loads(path.read_text())


class ResolutionWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-resolution-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        request = tiny_benchmark(cls.root)
        request["histories"] = [2]
        request["data"].update(
            n_records=8, spatial_stride={"train": 4, "val": 2, "test": 2},
            split={"policy": "group_kfold", "n_splits": 4, "seed": 43},
        )
        request["data"]["parameters"].update(N=32, T=5)
        request["training"].update(
            mode="rollout", horizon=2, validation_mode="rollout", validation_horizon=2,
        )
        runs = benchmark.expand_benchmark(save_benchmark(cls.root, request))
        cls.runs = [run for run in runs if run["data"]["fold"] == 0]
        for run in cls.runs:
            if run["model"]["name"] in ("lsno", "lfno"):
                run["pretraining"]["epochs"] = 1
        benchmark.prepare_benchmark(cls.runs)
        cls.inspections = {}

        def capture_plot(stem, reference, predictions, **kwargs):
            path = Path(stem)
            fit = path.parents[3].name
            cls.inspections[(fit, path.parent.name)] = reference.shape[-2:]
            return path.with_suffix(".png"), path.with_suffix(".gif")

        with patch.object(runner, "plot_rollouts", side_effect=capture_plot):
            for run in cls.runs:
                benchmark.train_benchmark_run(Path(run["output_dir"]) / "config.json")
        cls.case = Path(cls.runs[0]["data"]["path"])
        cls.records, cls.plan = load_prepared(cls.case)
        cls.catalog = {record.record_id: record for record in cls.records}
        cls.fits = [_read_fit(Path(run["output_dir"]), cls.case, cls.plan,
                             _preparation_checksum(cls.case)) for run in cls.runs]
        cls.rendered_test_shapes = []

        def capture_test(directory, record, field, predictions, *args):
            cls.rendered_test_shapes.extend(value.shape[-2:] for value in predictions.values())

        with patch("spectralop.training.evaluate._figures", side_effect=capture_test):
            evaluate(cls.case, output=cls.root / "evaluation", device="cpu",
                     first_forecast_frame=2, horizon=2)

    def test_all_families_finish_with_distinct_role_grids(self):
        """This test aims to verify that every campaign model trains and validates on its assigned grid.

        Test ID: RW01a
        Given: FNO, SNO, LFNO and LSNO with 8x8 training and 16x16 evaluation views of disjoint 32x32 source trajectories.
        When: Complete one rollout-training epoch and read each saved run.
        Expect: Completed runs report train 8x8 and validation/test 16x16.
        Why: A successful constructor does not show that Lightning can switch grids within a fit.
        """
        self.assertEqual({fit.family for fit in self.fits}, {"fno", "sno", "lfno", "lsno"})
        for fit in self.fits:
            with self.subTest(family=fit.family):
                self.assertEqual(read_json(fit.path / "result.json")["status"], "completed")
                data = read_json(fit.path / "run.json")["data"]
                self.assertEqual({role: value["shape"][-2:] for role, value in
                                  data["field_descriptions"].items()},
                                 {"train": [8, 8], "val": [16, 16], "test": [16, 16]})

    def test_saved_validation_loss_replays_on_the_fine_grid(self):
        """This test aims to verify that checkpoint selection measured actual fine-grid predictions.

        Test ID: RW01b
        Given: Four saved best checkpoints and 16x16 validation views sampled with stride two from untouched 32x32 trajectories.
        When: Independently replay two self-fed forecasts and compute task and transport terms.
        Expect: Mean total losses match saved best_validation_loss within float32 reduction tolerance.
        Why: Validating interpolated coarse predictions or reading the training role would select another objective.
        """
        from spectralop.training.module import OperatorModule
        from spectralop.training.runner import _build_model

        for fit in self.fits:
            with self.subTest(family=fit.family):
                module = OperatorModule.load_from_checkpoint(
                    fit.checkpoint, model=_build_model(fit.model_config),
                    map_location="cpu", weights_only=True,
                ).eval()
                datasets, _ = trajectory_rollout(
                    self.records, self.plan.folds[0], field="state", history=2,
                    horizon=2, roles=("val",), spatial_stride=2,
                )
                with torch.inference_mode():
                    expected = independent_validation_components(module, datasets["val"])["loss"]
                np.testing.assert_allclose(fit.validation_loss, expected, rtol=2e-5, atol=1e-7)

    def test_prediction_inspections_keep_each_roles_grid(self):
        """This test aims to verify that final prediction plots use each role's native sampled resolution.

        Test ID: RW01c
        Given: Finished fits with coarse training and fine validation trajectories.
        When: Capture arrays sent to the prediction renderer and read its manifest.
        Expect: Training images use 8x8 and validation images use 16x16 for every family.
        Why: A shared training description must not downsample validation inspections silently.
        """
        for fit in self.fits:
            manifest = read_json(fit.path / "result.json")["prediction_plots"]
            for role, shape in (("train", (8, 8)), ("val", (16, 16))):
                with self.subTest(family=fit.family, role=role):
                    self.assertEqual(self.inspections[(fit.path.name, role)], shape)
                    self.assertEqual(manifest[role]["spatial_shape"], list(shape))

    def test_test_forecasts_are_computed_at_fine_resolution(self):
        """This test aims to verify that held-out evaluation returns full fine-grid forecasts.

        Test ID: RW01d
        Given: Four checkpoints trained at 8x8 and unseen 32x32 test records sampled at stride two.
        When: Evaluate and capture individual and family-comparison predictions.
        Expect: Every predicted field is 16x16 and summary.csv records [16,16].
        Why: Upscaling stored coarse predictions would not exercise the transferred spectral layers.
        """
        self.assertEqual(self.rendered_test_shapes, [(16, 16)] * 8)
        path = self.root / "evaluation" / self.case.name / "summary.csv"
        with path.open(newline="") as stream:
            self.assertEqual({row["spatial_shape"] for row in csv.DictReader(stream)}, {"[16, 16]"})

    def test_test_errors_match_direct_fine_grid_checkpoint_predictions(self):
        """This test aims to verify that held-out metrics compare checkpoint predictions against native test pixels.

        Test ID: RW01e
        Given: A saved transferred SNO and a 16x16 view of a 32x32 test trajectory.
        When: Forecast two steps directly and through the evaluation writer.
        Expect: Recorded L2 values match independent full-field Euclidean errors.
        Why: Correct output shapes alone cannot detect coarse-grid or wrong-target metric computation.
        """
        fit = next(fit for fit in self.fits if fit.family == "sno")
        record = self.catalog[self.plan.folds[0].test[0].record_id]
        model = _load_model(fit, torch.device("cpu"))
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(_COLUMNS)
        _forecast(fit, model, record, 2, 2, writer, device="cpu", keep=False)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        values = record.fields["state"].values[..., ::2, ::2]
        window = torch.from_numpy(values[:2].copy()).reshape(1, 2, 16, 16)
        with torch.inference_mode():
            for row in rows:
                prediction = model(window)
                error = prediction[0].numpy().astype(np.float64) - values[int(row["frame"])]
                np.testing.assert_allclose(float(row["l2"]), np.linalg.norm(error), rtol=1e-6)
                window = torch.cat((window[:, 1:], prediction), dim=1)

    def test_pretraining_records_only_coarse_training_members(self):
        """This test aims to verify that transport pretraining retains the coarse training role.

        Test ID: RW01f
        Given: LFNO and LSNO transport stages before joint fitting on a four-fold preparation.
        When: Inspect their saved one-step sample lineage.
        Expect: All samples belong to train and the pretraining field is 8x8.
        Why: Changing validation resolution must not feed fine held-out fields to the transport optimizer.
        """
        expected = {ref.record_id for ref in self.plan.folds[0].train}
        for fit in self.fits:
            if fit.family not in ("lfno", "lsno"):
                continue
            data = read_json(fit.path / "pretraining" / "run.json")["data"]
            self.assertEqual(set(data["samples"]), {"train"})
            self.assertEqual({sample["record_id"] for sample in data["samples"]["train"]}, expected)
            self.assertEqual(data["field_description"]["shape"][-2:], [8, 8])

    def test_architecture_artifact_records_source_and_role_grids(self):
        """This test aims to verify that saved architecture reports distinguish reference and observation grids.

        Test ID: RW01g
        Given: A completed SNO with an 8x8 reference bank and 32x32 source data.
        When: Read architecture.json and the selected checkpoint's embedded report.
        Expect: Both identify source32, train8, val16, test16 and strides4/2/2.
        Why: A single unlabeled size would make later reconstruction and interpretation ambiguous.
        """
        fit = next(fit for fit in self.fits if fit.family == "sno")
        report = read_json(fit.path / "architecture.json")
        checkpoint = torch.load(fit.checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["resolved_architecture"], report)
        self.assertEqual(report["data_grids"]["source"], [32, 32])
        self.assertEqual(report["data_grids"]["roles"],
                         {"train": [8, 8], "val": [16, 16], "test": [16, 16]})
        self.assertEqual(report["data_grids"]["spatial_stride"], {"train": 4, "val": 2, "test": 2})

    def test_resolution_transfer_report_excludes_reference_nyquist(self):
        """This test aims to verify that a fine-grid architecture description reports the strict reference cutoff.

        Test ID: RW01h
        Given: An 8x8 SNO checkpoint described at its 16x16 evaluation grid.
        When: Resolve its runtime architecture metadata.
        Expect: The spectral branch keeps seven signed vertical bins and four nonnegative horizontal bins.
        Why: Reporting all fine-grid bins would claim spectral parameters that were never trained.
        """
        fit = next(fit for fit in self.fits if fit.family == "sno")
        model = _load_model(fit, torch.device("cpu"))
        layer = _resolved_architecture(model, (16, 16), stage="evaluation")["core"]["spectral_layers"][0]
        self.assertEqual(layer["effective_rfft_bins"], [7, 4])
        self.assertTrue(layer["resolution_transfer"]["active"])

    def test_evaluation_figures_use_the_same_sampled_reference_grid(self):
        """This test aims to verify that evaluation plots sample the numerical reference at the test stride.

        Test ID: RW01i
        Given: A 32x32 source trajectory and two 16x16 test predictions with stride two.
        When: Pass them through the evaluation figure adapter with the renderer mocked.
        Expect: The reference pixels equal source frames two and three sliced at every second point.
        Why: Comparing fine-grid predictions to an unsampled source would misalign values or fail rendering.
        """
        record = self.catalog[self.plan.folds[0].test[0].record_id]
        predictions = {"model": np.zeros((2, 1, 16, 16), dtype=np.float32)}
        with patch("spectralop.training.evaluate.plot_rollouts") as render:
            _figures(self.root, record, "state", predictions, 2, [1, 2], "test", 8, 2)
        expected = record.fields["state"].values[2:4, 0, ::2, ::2]
        np.testing.assert_array_equal(render.call_args.args[1], expected)

    def test_evaluation_checks_coordinates_discarded_by_sampling(self):
        """This test aims to verify that test evaluation validates the entire source geometry before sampling.

        Test ID: RW01j
        Given: A stride-two test record whose source x coordinate at discarded index one was changed.
        When: Check its compatibility with the saved fit.
        Expect: A grid mismatch error although all retained coordinates remain unchanged.
        Why: Spatial sampling must not hide an incompatible scientific source grid.
        """
        fit = self.fits[0]
        record = self.catalog[self.plan.folds[0].test[0].record_id]
        original = record.fields["state"]
        x = original.coordinates["x"].copy()
        x[1] += 0.001
        field = Field(
            original.values, original.axes, channel_axis="channel", channel_names=original.channel_names,
            evolution_axis="time", coordinates={**original.coordinates, "x": x},
            unit=original.unit, channel_units=original.channel_units,
            coordinate_units=original.coordinate_units,
        )
        changed = Record(record.record_id, record.group_id, record.source_id, {"state": field})
        with self.assertRaisesRegex(ValueError, "different channels, grid or units"):
            _checked_forecast_field(fit, changed, 2, 2)


class ResolutionCriterionTests(unittest.TestCase):
    def test_selection_rejects_different_validation_grids(self):
        """This test aims to verify that family ranking rejects scores obtained at different resolutions.

        Test ID: RW02a
        Given: Two otherwise identical FNO fits validated at 64x64 and 128x128.
        When: Select the family winner by saved validation loss.
        Expect: A ValueError identifies incompatible validation criteria.
        Why: A lower coarse-grid error must not silently compete with a fine-grid validation score.
        """
        fits = [recorded_fit(spatial_shape=[64, 64], spatial_stride=2),
                recorded_fit("fine", spatial_shape=[128, 128], spatial_stride=1)]
        with self.assertRaisesRegex(ValueError, "validation criteria.*differ"):
            _select_winners(fits, Path("case"))


class DistributedResolutionTests(unittest.TestCase):
    def test_two_rank_sno_fit_validates_on_the_finer_grid(self):
        """This test aims to verify that distributed SNO fitting switches to a finer validation grid without replacing its reference buffers.

        Test ID: RW03a
        Given: Two CPU ranks, four 8x8 training views and two disjoint 16x16 validation trajectories.
        When: Run one rollout epoch through the real torchrun CLI and independently replay its selected checkpoint.
        Expect: The fit completes with world_size two and its saved validation loss matches native 16x16 predictions.
        Why: Single-process grid transfer does not exercise DDP buffer broadcasts or distributed validation aggregation.
        """
        from spectralop.training.module import OperatorModule
        from spectralop.training.runner import _build_model

        with tempfile.TemporaryDirectory(prefix="spectralop-resolution-ddp-") as temporary:
            root = Path(temporary)
            config = distributed_config(root, records=8, frames=4)
            config["data"]["spatial_stride"] = {"train": 2, "val": 1, "test": 1}
            config["data"]["generate"]["source"]["parameters"]["N"] = 16
            config["data"]["generate"]["split"]["n_splits"] = 4
            config["model"] = {
                "name": "sno", "parameters": {
                    "in_channels": 1, "out_channels": 1, "hidden_channels": 4,
                    "n_layers": 1, "size": [8, 8], "shears": [1],
                },
            }
            config["training"] = {
                "mode": "rollout", "horizon": 2, "loss": "relative_l2",
                "validation_mode": "rollout", "validation_horizon": 2,
            }
            process = invoke_distributed_cli(root, config, torchrun=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            output = root / "run"
            records, plan = load_prepared(output)
            fit = _read_fit(output, output, plan, _preparation_checksum(output))
            self.assertEqual(read_json(output / "run.json")["world_size"], 2)
            module = OperatorModule.load_from_checkpoint(
                fit.checkpoint, model=_build_model(fit.model_config),
                map_location="cpu", weights_only=True,
            ).eval()
            datasets, _ = trajectory_rollout(
                records, plan.folds[0], field="state", history=1, horizon=2, roles=("val",),
            )
            with torch.inference_mode():
                expected = independent_validation_components(module, datasets["val"])["loss"]
            np.testing.assert_allclose(fit.validation_loss, expected, rtol=2e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
