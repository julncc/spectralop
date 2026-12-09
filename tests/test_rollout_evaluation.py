"""Check fixed held-out forecast protocols and comparable validation scores."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectralop.training import benchmark
from spectralop.training.evaluate import _Fit, _select_winners, evaluate, main
from test_benchmark_run import save_benchmark, tiny_benchmark
from test_evaluate import csv_rows


def recorded_fit(name="first", *, family="fno", score=0.1, history=2, **criterion):
    """Supply a saved-score description without constructing a neural model."""
    settings = {
        "metric": "val_loss", "mode": "rollout", "horizon": 2, "loss": "relative_l2",
        "alignment_weight": 0.0, "velocity_weight": 0.0, "temporal_reduction": "mean",
    }
    settings.update(criterion)
    settings["first_forecast_frame"] = history if settings["mode"] == "rollout" else None
    return _Fit(Path(name), family, {}, 0, history, "state", {}, {}, Path(name) / "best.ckpt", settings, score)


class EvaluationCriterionTests(unittest.TestCase):
    def test_api_and_cli_default_to_frame_ten_and_thirty_predictions(self):
        """This test aims to verify that evaluation has the same fixed default interval through the API and CLI.

        Test ID: RE01a
        Given: An existing case and a worker that records the forecast interval without loading models.
        When: Invoke the API and CLI without forecast settings.
        Expect: Both dispatch first forecast frame ten and horizon thirty.
        Why: A test protocol must not depend on which model histories have finished training.
        """
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "preparation.json").touch()
            with patch("spectralop.training.evaluate._evaluate_case", return_value=True) as worker:
                evaluate(case, device="cpu")
                with patch.object(sys, "argv", ["evaluate", str(case), "--device", "cpu"]):
                    main()
            self.assertEqual([call.args[4:6] for call in worker.call_args_list], [(10, 30)] * 2)

    def test_api_and_cli_dispatch_an_explicit_forecast_interval(self):
        """This test aims to verify that explicit forecast settings reach the case worker unchanged.

        Test ID: RE01b
        Given: An existing case and an explicit first forecast frame two with horizon three.
        When: Invoke the API and CLI with that interval.
        Expect: Both dispatch the interval two through four.
        Why: Configurable test intervals must use the same zero-based frame convention in both entry points.
        """
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "preparation.json").touch()
            with patch("spectralop.training.evaluate._evaluate_case", return_value=True) as worker:
                evaluate(case, device="cpu", first_forecast_frame=2, horizon=3)
                argv = ["evaluate", str(case), "--device", "cpu", "--first-forecast-frame", "2", "--horizon", "3"]
                with patch.object(sys, "argv", argv):
                    main()
            self.assertEqual([call.args[4:6] for call in worker.call_args_list], [(2, 3)] * 2)

    def test_first_forecast_frame_requires_a_nonnegative_integer(self):
        """This test aims to verify that evaluation rejects an absent, fractional, boolean or negative forecast index.

        Test ID: RE01c
        Given: An existing case and None, 1.5, True or -1 as the first forecast frame.
        When: Evaluate each invalid index.
        Expect: A type or value error before the case worker runs.
        Why: Implicit conversion or inference would change the requested observation interval.
        """
        with tempfile.TemporaryDirectory() as temporary:
            with patch("spectralop.training.evaluate._evaluate_case") as worker:
                for value in (None, 1.5, True, -1):
                    with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                        evaluate(temporary, first_forecast_frame=value)
                worker.assert_not_called()

    def test_forecast_horizon_requires_a_positive_integer(self):
        """This test aims to verify that evaluation rejects an absent, fractional, boolean or nonpositive horizon.

        Test ID: RE01d
        Given: An existing case and None, 1.5, True, zero or -1 as the horizon.
        When: Evaluate each invalid count.
        Expect: A type or value error before the case worker runs.
        Why: Evaluation must predict an explicit positive number of frames and never infer the remaining tail.
        """
        with tempfile.TemporaryDirectory() as temporary:
            with patch("spectralop.training.evaluate._evaluate_case") as worker:
                for value in (None, 1.5, True, 0, -1):
                    with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                        evaluate(temporary, horizon=value)
                worker.assert_not_called()

    def test_selection_rejects_different_validation_modes(self):
        """This test aims to verify that family selection refuses one-step and rollout scores in the same ranking.

        Test ID: RE01e
        Given: Two FNO fits scored with different validation modes.
        When: Select the family checkpoint.
        Expect: A ValueError identifies differing validation criteria.
        Why: Errors from teacher-forced windows and recursive forecasts measure different behavior.
        """
        fits = [recorded_fit(), recorded_fit("second", mode="one_step", horizon=None)]
        with self.assertRaisesRegex(ValueError, "validation criteria for fno differ"):
            _select_winners(fits, Path("case"))

    def test_selection_rejects_different_validation_horizons(self):
        """This test aims to verify that family selection refuses scores measured at different rollout lengths.

        Test ID: RE01f
        Given: Two FNO fits scored over two and three predicted steps.
        When: Select the family checkpoint.
        Expect: A ValueError identifies differing validation criteria.
        Why: A short forecast can have a lower error merely because less prediction drift accumulated.
        """
        fits = [recorded_fit(), recorded_fit("second", horizon=3)]
        with self.assertRaisesRegex(ValueError, "validation criteria for fno differ"):
            _select_winners(fits, Path("case"))

    def test_selection_rejects_different_task_losses(self):
        """This test aims to verify that family selection refuses MSE and relative-L2 scores in the same ranking.

        Test ID: RE01g
        Given: Two FNO fits whose task losses have different units and reductions.
        When: Select the family checkpoint.
        Expect: A ValueError identifies differing validation criteria.
        Why: Numerically smaller values from another objective do not identify a better model.
        """
        fits = [recorded_fit(), recorded_fit("second", loss="mse")]
        with self.assertRaisesRegex(ValueError, "validation criteria for fno differ"):
            _select_winners(fits, Path("case"))

    def test_selection_rejects_different_alignment_weights(self):
        """This test aims to verify that family selection refuses totals with different alignment coefficients.

        Test ID: RE01h
        Given: Two LSNO fits with alignment coefficients 0.2 and 0.4.
        When: Select the family checkpoint.
        Expect: A ValueError identifies differing validation criteria.
        Why: Weighting the same auxiliary error differently changes the selected score.
        """
        fits = [recorded_fit(family="lsno", alignment_weight=0.2),
                recorded_fit("second", family="lsno", alignment_weight=0.4)]
        with self.assertRaisesRegex(ValueError, "validation criteria for lsno differ"):
            _select_winners(fits, Path("case"))

    def test_selection_rejects_different_velocity_weights(self):
        """This test aims to verify that family selection refuses totals with different velocity coefficients.

        Test ID: RE01i
        Given: Two LFNO fits with velocity coefficients 0.001 and 0.01.
        When: Select the family checkpoint.
        Expect: A ValueError identifies differing validation criteria.
        Why: Different regularization weights make the recorded total losses incomparable.
        """
        fits = [recorded_fit(family="lfno", velocity_weight=0.001),
                recorded_fit("second", family="lfno", velocity_weight=0.01)]
        with self.assertRaisesRegex(ValueError, "validation criteria for lfno differ"):
            _select_winners(fits, Path("case"))

    def test_matching_criteria_select_the_lowest_saved_validation_score(self):
        """This test aims to verify that matching validation criteria rank fits by their saved validation score.

        Test ID: RE01j
        Given: Two FNO fits with the same criterion and scores 0.3 and 0.1.
        When: Select the family checkpoint without any test predictions.
        Expect: The fit with score 0.1 is selected.
        Why: Test errors must not influence checkpoint or family selection.
        """
        fits = [recorded_fit(score=0.3), recorded_fit("second", score=0.1)]
        self.assertIs(_select_winners(fits, Path("case"))["fno"], fits[1])

    def test_selection_rejects_different_rollout_origins(self):
        """This test aims to verify that family selection refuses rollout scores beginning at different trajectory frames.

        Test ID: RE01k
        Given: Two FNO fits with histories one and ten and the same two-step validation horizon.
        When: Select the family checkpoint.
        Expect: A ValueError identifies differing validation origins.
        Why: Forecasting frames one and two measures different targets from forecasting frames ten and eleven.
        """
        fits = [recorded_fit(history=1), recorded_fit("second", history=10)]
        with self.assertRaisesRegex(ValueError, "mode, origin, horizon"):
            _select_winners(fits, Path("case"))


class SavedRolloutEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-validation-evaluation-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        request = tiny_benchmark(cls.root)
        request["histories"] = [2]
        request["models"] = {"fno": request["models"]["fno"]}
        request["training"].update(loss="relative_l2", mode="rollout", horizon=2,
                                   validation_mode="rollout", validation_horizon=2)
        runs = benchmark.expand_benchmark(save_benchmark(cls.root, request))
        benchmark.prepare_benchmark(runs)
        for run in runs:
            benchmark.train_benchmark_run(Path(run["output_dir"]) / "config.json")
        cls.runs = runs
        cls.case = Path(runs[0]["data"]["path"])
        with patch("spectralop.training.evaluate._figures"):
            evaluate(cls.case, output=cls.root / "two-steps", device="cpu", first_forecast_frame=2, horizon=2)
            evaluate(cls.case, output=cls.root / "three-steps", device="cpu", first_forecast_frame=2, horizon=3)

    def test_explicit_interval_limits_test_forecasts(self):
        """This test aims to verify that the requested interval bounds actual test predictions.

        Test ID: RE02a
        Given: A finished fit with history two, six-frame trajectories and validation horizon two.
        When: Evaluate first forecast frame two with horizon two.
        Expect: Every test record forecasts frames two and three only.
        Why: The evaluator must honor the explicit interval rather than continue to the trajectory end.
        """
        for run in self.runs:
            rows = csv_rows(self.root / "two-steps" / self.case.name / "runs" /
                            Path(run["output_dir"]).name / "metrics.csv")
            self.assertEqual({(int(row["frame"]), int(row["forecast_horizon"])) for row in rows},
                             {(2, 2), (3, 2)})

    def test_summary_records_validation_criterion_and_actual_forecast(self):
        """This test aims to verify that evaluation summaries identify the validation criterion and forecast interval.

        Test ID: RE02b
        Given: Finished FNO fits validated by mean relative L2 over two rollout steps.
        When: Read the two-step evaluation summary.
        Expect: It records val_loss, rollout, horizon two, zero transport weights and both forecast origins two.
        Why: Saved test scores must be interpretable without guessing the checkpoint-selection protocol.
        """
        rows = csv_rows(self.root / "two-steps" / self.case.name / "summary.csv")
        for row in rows:
            self.assertEqual(
                {key: row[key] for key in ("validation_metric", "validation_mode", "validation_horizon",
                                           "validation_loss", "validation_temporal_reduction")},
                {"validation_metric": "val_loss", "validation_mode": "rollout", "validation_horizon": "2",
                 "validation_loss": "relative_l2", "validation_temporal_reduction": "mean"},
            )
            self.assertEqual((row["first_forecast_frame"], row["forecast_horizon"]), ("2", "2"))
            self.assertEqual(row["validation_first_forecast_frame"], "2")
            self.assertEqual(float(row["validation_alignment_weight"]), 0.0)
            self.assertEqual(float(row["validation_velocity_weight"]), 0.0)

    def test_test_horizon_is_independent_of_validation_horizon(self):
        """This test aims to verify that an explicit test horizon is recorded beside the independent validation criterion.

        Test ID: RE02c
        Given: Fits selected with two-step rollout validation and a requested three-step test forecast.
        When: Read the comparison selection and test metrics.
        Expect: The output records forecast horizon three, validation horizon two, and three prediction leads.
        Why: A longer evaluation must remain distinguishable from the criterion that selected the checkpoint.
        """
        directory = self.root / "three-steps" / self.case.name / "comparison"
        selection = json.loads((directory / "selection.json").read_text())
        self.assertEqual((selection["first_forecast_frame"], selection["forecast_horizon"]), (2, 3))
        self.assertEqual(selection["models"]["fno"]["validation_criterion"]["horizon"], 2)
        self.assertEqual(selection["models"]["fno"]["validation_criterion"]["first_forecast_frame"], 2)
        self.assertEqual({int(row["step"]) for row in csv_rows(directory / "metrics.csv")}, {1, 2, 3})

    def test_forecast_can_end_at_the_last_saved_frame(self):
        """This test aims to verify that evaluation accepts an interval ending exactly at the trajectory boundary.

        Test ID: RE02d
        Given: Six-frame trajectories and a completed history-two fit.
        When: Forecast four frames beginning at frame two.
        Expect: Metrics include frames two, three, four and five without an out-of-bounds error.
        Why: The interval's exclusive endpoint may equal the saved frame count.
        """
        output = self.root / "exact-endpoint"
        with patch("spectralop.training.evaluate._figures"):
            evaluate(self.case, output=output, device="cpu", first_forecast_frame=2, horizon=4)
        fit = Path(self.runs[0]["output_dir"]).name
        rows = csv_rows(output / self.case.name / "runs" / fit / "metrics.csv")
        self.assertEqual({int(row["frame"]) for row in rows}, {2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()
