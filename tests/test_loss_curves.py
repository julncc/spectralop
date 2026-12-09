"""Verify raw CSV loss observations, validation and headless rendering."""

import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.visualization.loss_curves import plot_training_losses


class LossCurveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-loss-curves-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "metrics.csv"

    def write(self, rows):
        self.path.write_text(rows, encoding="utf-8")

    def plot(self, *, loss="mse", validation=True):
        figure, axes = plot_training_losses(self.path, loss=loss, validation=validation)
        self.addCleanup(figure.clear)
        return figure, axes

    def test_plot_preserves_losses_and_sorts_epochs(self):
        """This test aims to verify that plot_training_losses plots the exact observed values in increasing epoch order.

        Test ID: LC01a
        Given: CSV rows for epochs two, zero and one with train losses 0.25, 4 and 1 and validation losses 0.5, 5 and 2.
        When: Read the plotted line coordinates.
        Expect: Epochs are [0,1,2], train values are [4,1,0.25] and validation values are [5,2,0.5] exactly.
        Why: Sorting must preserve logged values without smoothing or recomputing the training objective.
        """
        self.write("epoch,train_loss,val_loss\n2,0.25,0.5\n0,4,5\n1,1,2\n")
        _, axes = self.plot()
        for line, values in zip(axes.lines, ([4, 1, 0.25], [5, 2, 0.5])):
            np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2])
            np.testing.assert_array_equal(line.get_ydata(), values)

    def test_sparse_metric_rows_form_separate_series(self):
        """This test aims to verify that plot_training_losses combines separate train and validation rows by their own epochs.

        Test ID: LC01b
        Given: Epoch zero and one losses are saved in separate train-only and validation-only CSV rows.
        When: Plot the CSV.
        Expect: Train values [3,1] and validation values [4,2] each appear at epochs [0,1].
        Why: Lightning may flush validation and training epoch metrics in distinct sparse rows.
        """
        self.write("epoch,train_loss,val_loss\n0,,4\n0,3,\n1,,2\n1,1,\n")
        _, axes = self.plot()
        for line, values in zip(axes.lines, ([3, 1], [4, 2])):
            np.testing.assert_array_equal(line.get_xdata(), [0, 1])
            np.testing.assert_array_equal(line.get_ydata(), values)

    def test_missing_metric_epochs_remain_missing(self):
        """This test aims to verify that plot_training_losses does not invent loss observations for missing epochs.

        Test ID: LC01c
        Given: Train observations at epochs zero and two and one validation observation at epoch one.
        When: Inspect both plotted series.
        Expect: Train x coordinates remain [0,2] and validation x coordinates remain [1].
        Why: Filling gaps would misrepresent unobserved validation or training losses as measured data.
        """
        self.write("epoch,train_loss,val_loss\n0,3,\n1,,2\n2,1,\n")
        _, axes = self.plot()
        np.testing.assert_array_equal(axes.lines[0].get_xdata(), [0, 2])
        np.testing.assert_array_equal(axes.lines[1].get_xdata(), [1])

    def test_single_epoch_and_zero_losses_are_visible(self):
        """This test aims to verify that plot_training_losses retains zero-valued losses from a single completed epoch.

        Test ID: LC01d
        Given: Both losses are zero at epoch zero.
        When: Plot the one-row CSV.
        Expect: Each series has one point at (0,0) and a visible point marker.
        Why: A one-epoch experiment or exact zero error must not disappear from the inspection artifact.
        """
        self.write("epoch,train_loss,val_loss\n0,0,0\n")
        _, axes = self.plot()
        for line in axes.lines:
            np.testing.assert_array_equal(line.get_xydata(), [[0, 0]])
            self.assertNotIn(line.get_marker(), (None, "", "None", " "))

    def test_loss_setting_labels_the_observed_objective(self):
        """This test aims to verify that plot_training_losses labels MSE and MAE correctly without changing values.

        Test ID: LC01e
        Given: Train loss three and validation loss four at epoch zero.
        When: Plot separately with loss mse and mae.
        Expect: The y label names mean squared or mean absolute error, the x label is Epoch, and line names distinguish Train and Validation.
        Why: Readers must know the objective and role represented by each saved curve.
        """
        self.write("epoch,train_loss,val_loss\n0,3,4\n")
        for loss, label in (("mse", "Mean squared error"), ("mae", "Mean absolute error")):
            with self.subTest(loss=loss):
                _, axes = self.plot(loss=loss)
                self.assertEqual(axes.get_ylabel(), label)
                self.assertEqual(axes.get_xlabel(), "Epoch")
                self.assertEqual([line.get_label() for line in axes.lines], ["Train", "Validation"])

    def test_png_can_be_rendered_without_pyplot(self):
        """This test aims to verify that plot_training_losses returns a figure that can render a valid PNG headlessly.

        Test ID: LC01f
        Given: Two epochs with finite train and validation losses and pyplot.show patched to fail if called.
        When: Plot, save the returned figure to an in-memory PNG and decode the image.
        Expect: A PNG with positive dimensions is decoded without opening a display.
        Why: Experiment artifacts must render on headless training workers.
        """
        self.write("epoch,train_loss,val_loss\n0,3,4\n1,1,2\n")
        with patch.object(plt, "show", side_effect=AssertionError("no display")):
            figure, _ = self.plot()
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png")
        buffer.seek(0)
        with Image.open(buffer) as image:
            image.load()
            self.assertEqual(image.format, "PNG")
            self.assertGreater(image.width, 0)
            self.assertGreater(image.height, 0)

    def test_plot_does_not_change_backend_or_register_figures(self):
        """This test aims to verify that plot_training_losses leaves global Matplotlib display state unchanged.

        Test ID: LC01g
        Given: An existing backend and pyplot figure registry before plotting a valid one-epoch CSV.
        When: Create the loss figure.
        Expect: Both backend name and registered pyplot figure numbers remain unchanged.
        Why: A training artifact helper must not interfere with a notebook's display configuration.
        """
        self.write("epoch,train_loss,val_loss\n0,1,2\n")
        before = (matplotlib.get_backend(), plt.get_fignums())
        self.plot()
        self.assertEqual((matplotlib.get_backend(), plt.get_fignums()), before)

    def test_plot_does_not_write_artifacts_implicitly(self):
        """This test aims to verify that plot_training_losses neither edits its CSV nor creates files automatically.

        Test ID: LC01h
        Given: A directory containing only one valid metrics.csv file.
        When: Create a loss plot without calling savefig.
        Expect: The directory still contains only the unchanged CSV bytes.
        Why: The caller must own artifact publication and destination selection.
        """
        self.write("epoch,train_loss,val_loss\n0,1,2\n")
        before = self.path.read_bytes()
        self.plot()
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), before)

    def test_unrelated_columns_and_empty_metric_rows_are_ignored(self):
        """This test aims to verify that plot_training_losses ignores logger rows that contain no loss observation.

        Test ID: LC01i
        Given: Extra step and learning-rate columns, one row with no epoch or losses, and one valid loss row.
        When: Plot the CSV.
        Expect: Only the losses three and four at epoch zero appear.
        Why: Auxiliary logger metrics must not be mistaken for missing loss observations.
        """
        self.write("epoch,train_loss,val_loss,step,lr\n,,,0,0.001\n0,3,4,1,\n")
        _, axes = self.plot()
        for line, value in zip(axes.lines, (3, 4)):
            np.testing.assert_array_equal(line.get_xydata(), [[0, value]])

    def test_missing_required_columns_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects CSV headers lacking epoch, train_loss or val_loss.

        Test ID: LC01j
        Given: An empty CSV or a header missing one required column.
        When: Attempt to plot each file.
        Expect: ValueError names all three required columns.
        Why: Guessing column meanings could present unrelated metrics as training losses.
        """
        for header in ("", "train_loss,val_loss", "epoch,val_loss", "epoch,train_loss"):
            with self.subTest(header=header):
                self.write(header)
                with self.assertRaisesRegex(ValueError, "epoch, train_loss and val_loss"):
                    self.plot()

    def test_duplicate_column_names_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects repeated CSV column names.

        Test ID: LC01k
        Given: A header containing train_loss twice with different values in the same row.
        When: Attempt to plot the file.
        Expect: ValueError identifies nonunique column names.
        Why: Dictionary parsing would otherwise silently discard one conflicting value.
        """
        self.write("epoch,train_loss,val_loss,train_loss\n0,1,2,3\n")
        with self.assertRaisesRegex(ValueError, "column names must be unique"):
            self.plot()

    def test_nonfinite_losses_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects nonfinite observed losses.

        Test ID: LC01l
        Given: A train or validation loss encoded as nan, inf, -inf or an overflowing exponent.
        When: Attempt to plot each file.
        Expect: ValueError identifies the affected metric and its finite-value requirement.
        Why: Invalid numerical observations must remain explicit errors instead of disappearing from a plot.
        """
        for metric in ("train_loss", "val_loss"):
            for value in ("nan", "inf", "-inf", "1e999"):
                with self.subTest(metric=metric, value=value):
                    row = ["1", "2"]
                    row[0 if metric == "train_loss" else 1] = value
                    self.write("epoch,train_loss,val_loss\n0," + ",".join(row) + "\n")
                    with self.assertRaisesRegex(ValueError, metric + ".*finite"):
                        self.plot()

    def test_negative_losses_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects negative losses.

        Test ID: LC01m
        Given: Either MSE or MAE log series contains loss -0.01.
        When: Attempt to plot it.
        Expect: ValueError requires a nonnegative loss.
        Why: Both supported objectives are nonnegative, so a negative observation indicates invalid data.
        """
        for row in ("0,-0.01,1", "0,1,-0.01"):
            with self.subTest(row=row):
                self.write("epoch,train_loss,val_loss\n" + row + "\n")
                with self.assertRaisesRegex(ValueError, "nonnegative"):
                    self.plot()

    def test_nonnumeric_losses_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects text in an observed loss cell.

        Test ID: LC01n
        Given: A train or validation loss cell contains the text failed.
        When: Attempt to plot the file.
        Expect: ValueError identifies the affected metric as nonnumeric.
        Why: A failed measurement must not be silently treated as an absent observation.
        """
        for row in ("0,failed,1", "0,1,failed"):
            with self.subTest(row=row):
                self.write("epoch,train_loss,val_loss\n" + row + "\n")
                with self.assertRaisesRegex(ValueError, "loss must be numeric"):
                    self.plot()

    def test_noninteger_epochs_are_rejected(self):
        """This test aims to verify that plot_training_losses requires an integer epoch for every observed loss row.

        Test ID: LC01o
        Given: A loss row has an empty, fractional, infinite or text epoch cell.
        When: Attempt to plot each file.
        Expect: ValueError states that epoch must be an integer.
        Why: Loss observations need an unambiguous completed-epoch coordinate.
        """
        for epoch in ("", "0.5", "inf", "zero"):
            with self.subTest(epoch=epoch):
                self.write(f"epoch,train_loss,val_loss\n{epoch},1,2\n")
                with self.assertRaisesRegex(ValueError, "epoch must be an integer"):
                    self.plot()

    def test_negative_epochs_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects negative epoch indices.

        Test ID: LC01p
        Given: Finite losses are recorded at epoch minus one.
        When: Attempt to plot the CSV.
        Expect: ValueError states that epoch must be nonnegative.
        Why: Training epochs use zero-based nonnegative indices.
        """
        self.write("epoch,train_loss,val_loss\n-1,1,2\n")
        with self.assertRaisesRegex(ValueError, "epoch must be nonnegative"):
            self.plot()

    def test_duplicate_metric_epoch_observations_are_rejected(self):
        """This test aims to verify that plot_training_losses rejects two observations of the same metric at one epoch.

        Test ID: LC01q
        Given: Train or validation loss is recorded twice at epoch zero, with identical or different values.
        When: Attempt to plot each CSV.
        Expect: ValueError names the duplicate metric and epoch zero.
        Why: Choosing or averaging duplicate rows would invent an undocumented aggregation policy.
        """
        for metric in ("train_loss", "val_loss"):
            for value in ("1", "3"):
                with self.subTest(metric=metric, value=value):
                    duplicate = f"0,{value}," if metric == "train_loss" else f"0,,{value}"
                    self.write("epoch,train_loss,val_loss\n0,1,1\n" + duplicate + "\n")
                    with self.assertRaisesRegex(ValueError, f"duplicate {metric}.*epoch 0"):
                        self.plot()

    def test_both_metrics_need_at_least_one_observation(self):
        """This test aims to verify that plot_training_losses rejects a completely absent train or validation series.

        Test ID: LC01r
        Given: A header-only CSV or a CSV containing observations of only one metric.
        When: Attempt to plot the file.
        Expect: ValueError names a metric needing at least one observation.
        Why: A train-versus-validation plot must not imply that an entirely missing series was recorded.
        """
        for rows in ("", "0,1,\n", "0,,1\n"):
            with self.subTest(rows=rows):
                self.write("epoch,train_loss,val_loss\n" + rows)
                with self.assertRaisesRegex(ValueError, "at least one .*loss observation"):
                    self.plot()

    def test_row_width_must_match_header(self):
        """This test aims to verify that plot_training_losses rejects rows with missing or extra CSV cells.

        Test ID: LC01s
        Given: A three-column header followed by a two-cell or four-cell loss row.
        When: Attempt to plot the file.
        Expect: ValueError states that the row does not match its header.
        Why: A truncated or shifted CSV row must not be interpreted as a valid loss observation.
        """
        for row in ("0,1", "0,1,2,3"):
            with self.subTest(row=row):
                self.write("epoch,train_loss,val_loss\n" + row + "\n")
                with self.assertRaisesRegex(ValueError, "does not match its header"):
                    self.plot()

    def test_unsupported_objective_label_is_rejected(self):
        """This test aims to verify that plot_training_losses rejects unsupported objective names.

        Test ID: LC01t
        Given: A valid CSV and loss set to rmse, null or an integer.
        When: Request the plot.
        Expect: ValueError identifies mse, mae and relative_l2 as the supported labels.
        Why: An incorrect objective label would misstate the saved values' meaning.
        """
        self.write("epoch,train_loss,val_loss\n0,1,2\n")
        for loss in ("rmse", None, 1):
            with self.subTest(loss=loss), self.assertRaisesRegex(ValueError, "mse, mae or relative_l2"):
                self.plot(loss=loss)

    def test_module_import_does_not_import_matplotlib(self):
        """This test aims to verify that importing loss_curves does not import Matplotlib before plotting.

        Test ID: LC01u
        Given: A fresh Python process importing the visualization implementation from the package source.
        When: Inspect its imported module names without constructing a plot.
        Expect: No matplotlib module is loaded.
        Why: Optional plotting must not initialize a rendering backend during ordinary package imports.
        """
        source = Path(__file__).resolve().parents[1] / "src"
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(source)!r})\n"
            "import spectralop.visualization.loss_curves\n"
            "assert not any(name == 'matplotlib' or name.startswith('matplotlib.') "
            "for name in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_train_only_plot_preserves_observations_without_validation(self):
        """This test aims to verify that plot_training_losses renders the observed training curve without requiring validation data.

        Test ID: LC02a
        Given: A CSV contains only epoch and train_loss with observations (2,0.5) and (0,4).
        When: Plot with validation=False.
        Expect: One line named Train has points (0,4) and (2,0.5), and the title names only training loss.
        Why: A training-only warmup must produce an inspection artifact without fabricated held-out measurements.
        """
        self.write("epoch,train_loss\n2,0.5\n0,4\n")
        _, axes = self.plot(validation=False)
        self.assertEqual(len(axes.lines), 1)
        self.assertEqual(axes.lines[0].get_label(), "Train")
        np.testing.assert_array_equal(axes.lines[0].get_xydata(), [[0, 4], [2, 0.5]])
        self.assertEqual(axes.get_title(), "Training loss")

    def test_validation_setting_requires_a_boolean(self):
        """This test aims to verify that plot_training_losses rejects nonboolean validation selectors.

        Test ID: LC02b
        Given: A valid CSV and validation equal to zero, one, null, a string or a list.
        When: Request each plot.
        Expect: TypeError names validation and requires a boolean.
        Why: A mistyped setting must not silently hide or demand held-out metrics.
        """
        self.write("epoch,train_loss,val_loss\n0,1,2\n")
        for value in (0, 1, None, "false", []):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "validation must be a boolean"):
                self.plot(validation=value)

    def test_train_only_plot_still_requires_training_column(self):
        """This test aims to verify that plot_training_losses requires a named train_loss column in training-only mode.

        Test ID: LC02c
        Given: A CSV has epoch and val_loss but no train_loss column.
        When: Plot with validation=False.
        Expect: ValueError requires epoch and train_loss columns.
        Why: A held-out curve must not be relabeled as a training observation.
        """
        self.write("epoch,val_loss\n0,1\n")
        with self.assertRaisesRegex(ValueError, "epoch and train_loss columns"):
            self.plot(validation=False)

    def test_train_only_plot_still_requires_a_training_observation(self):
        """This test aims to verify that plot_training_losses rejects an absent training series in training-only mode.

        Test ID: LC02d
        Given: A CSV contains the required epoch and train_loss columns but no recorded loss.
        When: Plot with validation=False.
        Expect: ValueError requires at least one train_loss observation.
        Why: An empty warmup log must not be presented as a completed training curve.
        """
        self.write("epoch,train_loss\n0,\n")
        with self.assertRaisesRegex(ValueError, "at least one train_loss observation"):
            self.plot(validation=False)

    def test_train_only_plot_rejects_duplicate_columns(self):
        """This test aims to verify that plot_training_losses retains unique-column validation in training-only mode.

        Test ID: LC02e
        Given: A CSV repeats train_loss in its header with conflicting values.
        When: Plot with validation=False.
        Expect: ValueError requires unique column names.
        Why: Dropping validation must not permit the CSV parser to discard a conflicting training value.
        """
        self.write("epoch,train_loss,train_loss\n0,1,2\n")
        with self.assertRaisesRegex(ValueError, "column names must be unique"):
            self.plot(validation=False)

    def test_train_only_plot_rejects_duplicate_epoch_observations(self):
        """This test aims to verify that plot_training_losses rejects repeated training observations in training-only mode.

        Test ID: LC02f
        Given: A CSV records training losses one and two at the same epoch zero.
        When: Plot with validation=False.
        Expect: ValueError identifies duplicate train_loss at epoch zero.
        Why: A plotting helper must not invent an averaging or selection policy for repeated warmup rows.
        """
        self.write("epoch,train_loss\n0,1\n0,2\n")
        with self.assertRaisesRegex(ValueError, "duplicate train_loss observation at epoch 0"):
            self.plot(validation=False)


if __name__ == "__main__":
    unittest.main()
