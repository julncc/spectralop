"""Exercise finished-checkpoint rollout evaluation with real folded simulations."""

import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from datum.preparation import load_prepared

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectralop.training import benchmark
from spectralop.training.evaluate import evaluate
from spectralop.training.module import OperatorModule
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
        evaluate(cls.case.parent, output=cls.root / "evaluation", device="cpu", horizon=3, fps=4)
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
        evaluate(case.parent, output=destination, device="cpu", horizon=2, fps=4)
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
