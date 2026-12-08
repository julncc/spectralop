"""Check field orientation, error scaling, and synchronized rollout exports."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectralop.visualization.rollouts import _grid, _limits, plot_rollouts


class RolloutPlotTests(unittest.TestCase):
    def test_snapshot_fields_and_signed_errors_share_scales(self):
        """This test aims to verify that the snapshot displays aligned fields and signed errors.

        Test ID: RP01a
        Given: A rectangular field, two models with opposite errors, and two displayed frame numbers.
        When: Inspect the numerical and model image arrays, labels and color limits.
        Expect: Horizontal x, vertical y, zero reference error, signed differences and one scale per quantity.
        Why: Misaligned axes or independently rescaled errors could reverse the visual comparison.
        """
        reference = np.arange(24).reshape(2, 3, 4)
        models = {"A": reference - 2, "B": reference + 4}
        figure, images, headers = _grid(reference, models, [0, 1], [8, 9], "Case",
                                       "Pressure [Pa]", _limits(reference, models))
        self.addCleanup(figure.clear)
        self.assertEqual(images[0][0][0].axes.get_ylabel(), "Numerical solution")
        self.assertEqual(headers[1][0].get_text(), "Field · step 2\nframe 9")
        for row, (values, error) in enumerate(((reference, 0), (models["A"], -2), (models["B"], 4))):
            for step in range(2):
                field_image, error_image = images[row][step]
                np.testing.assert_array_equal(field_image.get_array(), values[step].T)
                np.testing.assert_array_equal(error_image.get_array(), np.full((4, 3), error))
                self.assertEqual(field_image.get_clim(), (-27, 27))
                self.assertEqual(error_image.get_clim(), (-4, 4))

    def test_exports_snapshots_and_all_gif_frames(self):
        """This test aims to verify that plot_rollouts exports the full synchronized animation.

        Test ID: RP01b
        Given: Three evolving frames of a non-square numerical solution and a model prediction.
        When: Write a PNG for the first and last frames and a GIF at five frames per second.
        Expect: A wider two-step PNG and three distinct GIF frames, each displayed for 200 ms.
        Why: An animation of only the selected snapshots would hide the rollout between them.
        """
        reference = np.array([[[0, i], [1, 2], [3, 4]] for i in (1, 2, 4)])
        with tempfile.TemporaryDirectory() as root:
            png, gif = plot_rollouts(Path(root) / "state", reference, {"FNO": reference + 1},
                                     steps=[0, 2], frame_numbers=[5, 6, 7],
                                     title="Diffusion", channel_label="Temperature [K]", fps=5)
            with Image.open(png) as snapshot, Image.open(gif) as animation:
                self.assertEqual(snapshot.format, "PNG")
                self.assertGreater(snapshot.width, animation.width)
                self.assertEqual(animation.n_frames, 3)
                frames = []
                for index in range(3):
                    animation.seek(index)
                    self.assertEqual(animation.info["duration"], 200)
                    frames.append(np.asarray(animation.convert("RGB")))
                self.assertFalse(np.array_equal(frames[0], frames[1]))
                self.assertFalse(np.array_equal(frames[1], frames[2]))

    def test_mismatched_shape_is_rejected_before_export(self):
        """This test aims to verify that plot_rollouts rejects misaligned prediction grids.

        Test ID: RP01c
        Given: Three-by-four numerical fields and transposed predictions.
        When: Request a comparison on the same trajectory.
        Expect: A model-specific shape error and an empty output directory.
        Why: A transposed model grid would display its error at different spatial positions.
        """
        reference = np.zeros((2, 3, 4))
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "FNO.*reference shape"):
                plot_rollouts(Path(root) / "state", reference, {"FNO": reference.transpose(0, 2, 1)},
                              steps=[1], frame_numbers=[4, 5], title="Case", channel_label="u")
            self.assertEqual(list(Path(root).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
