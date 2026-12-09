"""Exercise finished-checkpoint rollout evaluation with real folded simulations."""

import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from datum.records import Field, Record
from datum.preparation import load_prepared

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectralop.training import benchmark
from spectralop.training.evaluate import _COLUMNS, _Fit, _forecast, evaluate, main
from spectralop.training.module import OperatorModule
from spectralop.training.trajectory_pairs import _field_description
from test_benchmark_run import save_benchmark, tiny_benchmark
from test_experiment_run import public_model


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class RolloutEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-evaluation-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        request = tiny_benchmark(cls.root)
        request["data"]["split"] = {"policy": "group_kfold", "n_splits": 3, "seed": 43}
        request["histories"] = [1, 2]
        request["models"] = {name: request["models"][name] for name in ("fno", "sno")}
        cls.case_name = request["cases"][0]["name"]
        runs = benchmark.expand_benchmark(save_benchmark(cls.root, request))
        benchmark.prepare_benchmark(runs)
        # Control ranking independently of one epoch's numerical training differences.
        scores = {
            ("fno", 1, 0): 0.1, ("fno", 2, 1): 0.4,
            ("sno", 1, 0): 0.3, ("sno", 2, 1): 0.2,
        }
        cls.finished = {}
        for run in runs:
            key = (run["model"]["name"], run["data"]["history"], run["data"]["fold"])
            if key not in scores:
                continue
            directory = Path(run["output_dir"])
            benchmark.train_benchmark_run(directory / "config.json")
            result_path = directory / "result.json"
            result = json.loads(result_path.read_text())
            result["best_validation_loss"] = scores[key]
            result_path.write_text(json.dumps(result), encoding="utf-8")
            cls.finished[key] = run
        cls.case = Path(runs[0]["data"]["path"])
        cls.records, cls.plan = load_prepared(cls.case)
        evaluate(cls.case.parent, output=cls.root / "evaluation", device="cpu",
                 first_forecast_frame=2, horizon=3, fps=4)
        cls.output = cls.root / "evaluation" / cls.case_name

    def test_scores_saved_test_records_at_aligned_forecast_times(self):
        """This test aims to verify that evaluate scores every held-out trajectory on the same forecast frames.

        Test ID: EV01a
        Given: Four completed fits and eight untrained requests with histories one and two.
        When: Evaluate a three-step rollout for each completed fit.
        Expect: Each finished run scores just its saved test records at frames two through four with all four metrics.
        Why: Including train records or shifting forecast origins would confound comparisons.
        """
        published = {path.name for path in (self.output / "runs").iterdir() if path.is_dir()}
        self.assertEqual(published, {Path(run["output_dir"]).name for run in self.finished.values()})
        self.assertEqual(len(csv_rows(self.output / "summary.csv")), len(self.finished))
        for (_, _, fold), run in self.finished.items():
            directory = self.output / "runs" / Path(run["output_dir"]).name
            rows = csv_rows(directory / "metrics.csv")
            expected = {(ref.record_id, ref.group_id, step, step + 1)
                        for ref in self.plan.folds[fold].test for step in (1, 2, 3)}
            actual = [(row["record_id"], row["group_id"], int(row["step"]), int(row["frame"])) for row in rows]
            self.assertCountEqual(actual, expected)
            for row in rows:
                self.assertAlmostEqual(float(row["time"]), int(row["frame"]) * 0.01)
                self.assertTrue(all(np.isfinite(float(row[name])) for name in ("l2", "relative_l2", "mae", "ssim")))

    def test_saved_errors_match_recursive_checkpoint_predictions(self):
        """This test aims to verify that evaluate measures the self-fed predictions of the selected saved checkpoint.

        Test ID: EV01b
        Given: A trained one-history FNO and an original held-out diffusion trajectory.
        When: Independently step the saved model forward three times from the aligned initial frame.
        Expect: The recorded L2 errors match direct Euclidean norms at each forecast step.
        Why: Reading future ground truth or restoring the wrong parameters changes the measured rollout.
        """
        run = self.finished[("fno", 1, 0)]
        directory = Path(run["output_dir"])
        result = json.loads((directory / "result.json").read_text())
        module = OperatorModule.load_from_checkpoint(
            directory / result["best_checkpoint"], model=public_model(run), map_location="cpu", weights_only=False,
        ).eval()
        record_id = self.plan.folds[0].test[0].record_id
        field = next(record for record in self.records if record.record_id == record_id).fields["state"].values
        rows = [row for row in csv_rows(self.output / "runs" / directory.name / "metrics.csv")
                if row["record_id"] == record_id]
        prediction = torch.from_numpy(field[1].copy()).float().unsqueeze(0)
        with torch.inference_mode():
            for row in sorted(rows, key=lambda value: int(value["step"])):
                prediction = module(prediction)
                error = prediction[0].numpy().astype(np.float64) - field[int(row["frame"])]
                # Allow roundoff from different float32 CPU convolution algorithms.
                np.testing.assert_allclose(float(row["l2"]), np.linalg.norm(error), rtol=1e-5, atol=1e-7)

    def test_comparison_selects_by_validation_and_shares_an_independent_reference(self):
        """This test aims to verify that evaluate compares the best family checkpoints against one unseen solution.

        Test ID: EV01c
        Given: The lowest validation scores belong to FNO on fold zero and SNO on fold one.
        When: Render the general comparison across the completed folds and histories.
        Expect: Both winning checkpoints are scored on one freshly seeded trajectory outside every original group.
        Why: Different folds' test populations are disjoint and can be training data for another winner.
        """
        directory = self.output / "comparison"
        selection = json.loads((directory / "selection.json").read_text())
        for name, history, fold, score in (("fno", 1, 0, 0.1), ("sno", 2, 1, 0.2)):
            entry = selection["models"][name]
            self.assertEqual((entry["history"], entry["fold"], entry["best_validation_loss"]), (history, fold, score))
        reference = selection["reference"]
        self.assertEqual(reference["kind"], "independent_simulation")
        self.assertEqual(reference["generation_seed"], 32)
        self.assertNotIn(reference["group_id"], {record.group_id for record in self.records})
        self.assertNotIn(reference["record_id"], {record.record_id for record in self.records})
        rows = csv_rows(directory / "metrics.csv")
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["record_id"] for row in rows}, {reference["record_id"]})

    def test_common_fold_winners_reuse_a_saved_test_solution(self):
        """This test aims to verify that evaluate uses a saved common test trajectory when both families share a fold.

        Test ID: EV01d
        Given: A copied preparation with only the fold-zero FNO and SNO fits completed.
        When: Request a general comparison from that campaign.
        Expect: The common reference belongs to the saved fold-zero test records and groups.
        Why: The plot should use an existing held-out numerical solution whenever both winners share one.
        """
        case = self.root / "common-fold" / self.case_name
        shutil.copytree(self.case, case, ignore=shutil.ignore_patterns("*-fold-1", "*-fold-2"))
        destination = self.root / "common-evaluation"
        evaluate(case.parent, output=destination, device="cpu", first_forecast_frame=2, horizon=2, fps=4)
        reference = json.loads((destination / self.case_name / "comparison" / "selection.json").read_text())["reference"]
        self.assertEqual(reference["kind"], "saved_test")
        self.assertIn((reference["record_id"], reference["group_id"]),
                      {(ref.record_id, ref.group_id) for ref in self.plan.folds[0].test})

    def test_all_finished_fits_and_comparison_publish_png_and_gif(self):
        """This test aims to verify that evaluate publishes readable static and animated images for every fit and comparison.

        Test ID: EV01e
        Given: Four finished fits of a scalar diffusion field and a three-step forecast.
        When: Open each individual and comparison artifact with Pillow.
        Expect: Each directory contains a readable PNG and a three-frame animated GIF.
        Why: An evaluation only written as metrics would omit the requested field and error comparisons.
        """
        directories = [self.output / "runs" / Path(run["output_dir"]).name for run in self.finished.values()]
        for directory in directories + [self.output / "comparison"]:
            with Image.open(directory / "channel-0.png") as static:
                self.assertEqual(static.format, "PNG")
                static.verify()
            with Image.open(directory / "channel-0.gif") as animation:
                self.assertEqual(animation.n_frames, 3)
                animation.seek(2)
                animation.load()

    def test_other_completed_histories_do_not_change_a_fixed_forecast(self):
        """This test aims to verify that evaluating a fit alone or alongside other histories gives identical predictions.

        Test ID: EV01i
        Given: A saved history-one FNO and a campaign also containing history-two fits.
        When: Evaluate the FNO alone and the full campaign from frame two for three predictions.
        Expect: The FNO's predicted arrays and every held-out metrics row are identical.
        Why: Completion of another training run must not change an existing model's measured forecast.
        """
        fit = Path(self.finished[("fno", 1, 0)]["output_dir"])
        captures = []

        def capture(directory, record, field, predictions, *args):
            if directory.parent.name == "runs" and directory.name == fit.name:
                captures.append(next(iter(predictions.values())).copy())

        alone = self.root / "invariance-alone"
        together = self.root / "invariance-together"
        with patch("spectralop.training.evaluate._figures", side_effect=capture):
            evaluate(fit, output=alone, device="cpu", first_forecast_frame=2, horizon=3)
            evaluate(self.case, output=together, device="cpu", first_forecast_frame=2, horizon=3)
        self.assertEqual(len(captures), 2)
        np.testing.assert_array_equal(captures[0], captures[1])
        relative = Path(self.case_name) / "runs" / fit.name / "metrics.csv"
        self.assertEqual(csv_rows(alone / relative), csv_rows(together / relative))

    def test_forecast_origin_before_history_fails_before_loading_models(self):
        """This test aims to verify that evaluation rejects an origin that cannot supply every fit's history.

        Test ID: EV01j
        Given: Completed history-one and history-two fits and first forecast frame one.
        When: Request a two-step evaluation with model loading mocked.
        Expect: An insufficient-history error and no model loading.
        Why: Negative history slicing would silently read the wrong observations.
        """
        with patch("spectralop.training.evaluate._load_model") as loader:
            with self.assertRaisesRegex(ValueError, "must be at least history 2"):
                evaluate(self.case, output=self.root / "short-history", device="cpu",
                         first_forecast_frame=1, horizon=2)
            loader.assert_not_called()

    def test_forecast_beyond_test_record_fails_before_loading_models(self):
        """This test aims to verify that evaluation rejects a forecast ending beyond a held-out trajectory.

        Test ID: EV01k
        Given: Six-frame test records and a forecast beginning at frame two for five steps.
        When: Request evaluation with model loading mocked.
        Expect: An out-of-bounds error and no model loading.
        Why: Missing future observations must not shorten the measured horizon silently.
        """
        with patch("spectralop.training.evaluate._load_model") as loader:
            with self.assertRaisesRegex(ValueError, "plus horizon 5 exceeds 6"):
                evaluate(self.case, output=self.root / "long-forecast", device="cpu",
                         first_forecast_frame=2, horizon=5)
            loader.assert_not_called()

    def test_forecast_beyond_comparison_record_fails_before_loading_models(self):
        """This test aims to verify that evaluation checks the independent comparison interval before loading models.

        Test ID: EV01l
        Given: Six-frame test records and a supplied comparison reference containing only three frames.
        When: Request two predictions beginning at frame two.
        Expect: An error naming the short comparison record and no model loading.
        Why: A valid test population does not guarantee that a separately generated comparison covers the same interval.
        """
        field = self.records[0].fields["state"]
        short = Field(field.values[:3], field.axes, channel_axis="channel", channel_names=field.channel_names,
                      evolution_axis="time", coordinates={**field.coordinates, "time": field.times[:3]})
        record = Record("short-comparison", "short-comparison", "comparison", {"state": short})
        with (
            patch("spectralop.training.evaluate._comparison_reference", return_value=(record, {})),
            patch("spectralop.training.evaluate._load_model") as loader,
        ):
            with self.assertRaisesRegex(ValueError, "short-comparison.*plus horizon 2 exceeds 3"):
                evaluate(self.case, output=self.root / "short-comparison", device="cpu",
                         first_forecast_frame=2, horizon=2)
            loader.assert_not_called()


class EvaluationTimeTests(unittest.TestCase):
    def test_forecast_metrics_preserve_physical_observation_times(self):
        """This test aims to verify that evaluation writes saved physical times rather than frame indices multiplied by dt.

        Test ID: EV02a
        Given: A constant four-frame field observed at times 5.0, 5.25, 5.5 and 5.75.
        When: Forecast frames two and three with an identity model.
        Expect: The metrics rows identify physical times 5.5 and 5.75.
        Why: Scientific trajectories may begin at a nonzero physical time.
        """
        field = Field(np.ones((4, 1, 4, 4), dtype=np.float32), ("time", "channel", "x", "y"),
                      channel_axis="channel", channel_names=("u",), evolution_axis="time",
                      coordinates={"time": np.array([5.0, 5.25, 5.5, 5.75]),
                                   "x": np.arange(4, dtype=np.float64), "y": np.arange(4, dtype=np.float64)})
        record = Record("shifted-time", "shifted-time", "constant", {"state": field})
        fit = _Fit(Path("identity"), "identity", {}, 0, 1, "state", _field_description(field, 1, 0.25),
                   _field_description(field, 1, 0.25), Path("unused.ckpt"), {}, 0.0)
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(_COLUMNS)
        _forecast(fit, torch.nn.Identity(), record, 2, 2, writer, device="cpu", keep=False)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([(int(row["frame"]), float(row["time"])) for row in rows], [(2, 5.5), (3, 5.75)])


class EvaluationDeviceTests(unittest.TestCase):
    def test_api_and_cli_select_the_rollout_device(self):
        """This test aims to verify that the evaluation API and CLI pass the selected device to each case.

        Test ID: EV01f
        Given: Simulated CUDA availability and automatic or explicit device requests.
        When: Invoke both entry points with a case worker that records its arguments.
        Expect: Automatic selection uses cuda:0 when available and cpu otherwise, and explicit requests take precedence.
        Why: A CPU default or an ignored override would put every rollout on the wrong device.
        """
        scenarios = (
            (True, None, "cuda:0"),
            (False, None, "cpu"),
            (True, "auto", "cuda:0"),
            (True, "cpu", "cpu"),
            (True, "cuda:2", "cuda:2"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "preparation.json").touch()
            for available, requested, expected in scenarios:
                kwargs = {} if requested is None else {"device": requested}
                argv = ["evaluate", str(case)]
                if requested is not None:
                    argv.extend(["--device", requested])
                with (
                    self.subTest(available=available, requested=requested),
                    patch.object(torch.cuda, "is_available", return_value=available),
                    patch("spectralop.training.evaluate._evaluate_case", return_value=True) as worker,
                ):
                    evaluate(case, **kwargs)
                    with patch.object(sys, "argv", argv):
                        main()
                    devices = [call.args[3] for call in worker.call_args_list]
                    self.assertEqual(devices, [torch.device(expected)] * 2)


class EvaluationCaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        request = tiny_benchmark(self.root)
        request["output_dir"] = "campaign"
        template = request["cases"][0]
        request["cases"] = [{**template, "name": name} for name in ("zeta", "missing", "alpha")]
        self.benchmark = save_benchmark(self.root, request)
        self.campaign = self.root / "campaign"
        for name in ("alpha", "zeta"):
            case = self.campaign / name
            case.mkdir(parents=True)
            (case / "preparation.json").touch()

    def test_api_and_cli_evaluate_the_declared_case_index(self):
        """This test aims to verify that rollout array indices follow the training recipe's case order.

        Test ID: EV01g
        Given: Three cases declared out of alphabetical order with the middle case absent on disk.
        When: Evaluate index zero through the API and index two through the CLI.
        Expect: Each invocation dispatches its declared case to its own directory under the chosen output parent.
        Why: Directory discovery can change the mapping as array jobs finish.
        """
        explicit = self.root / "reports"
        default = self.campaign / "evaluation"
        argv = ["evaluate", str(self.benchmark), "--case-index", "2", "--output", str(explicit), "--device", "cpu"]
        with patch("spectralop.training.evaluate._evaluate_case", return_value=True) as worker:
            self.assertEqual(evaluate(self.benchmark, case_index=0, device="cpu"), [default / "zeta"])
            with patch.object(sys, "argv", argv):
                main()
            self.assertEqual(
                [(call.args[0], call.args[2]) for call in worker.call_args_list],
                [(self.campaign / "zeta", default / "zeta"), (self.campaign / "alpha", explicit / "alpha")],
            )

    def test_index_requires_a_declared_and_available_case(self):
        """This test aims to verify that invalid rollout selectors fail before scoring another case.

        Test ID: EV01h
        Given: A partial campaign and its three-case benchmark recipe.
        When: Request an invalid index, combine selectors, use a directory index, or select the missing case.
        Expect: Evaluation raises a selection or missing-data error before dispatching any case.
        Why: Silently falling back could score the wrong problem in an array job.
        """
        with patch("spectralop.training.evaluate._evaluate_case", return_value=True) as worker:
            for index, error in ((-1, ValueError), (3, ValueError), (True, TypeError), (1.5, TypeError)):
                with self.subTest(index=index), self.assertRaises(error):
                    evaluate(self.benchmark, case_index=index)
            with self.assertRaises(ValueError):
                evaluate(self.benchmark, cases=["zeta"], case_index=0)
            with self.assertRaises(ValueError):
                evaluate(self.campaign, case_index=0)
            with self.assertRaises((FileNotFoundError, ValueError)):
                evaluate(self.benchmark, case_index=1)
            worker.assert_not_called()
