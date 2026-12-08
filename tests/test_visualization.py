"""Check raw shearlet-window displays without changing their frequency data."""

import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.layers.shearlet_bank import ShearletBank, build_shearlet_bank
from spectralop.visualization import plot_shearlet_bank


def bank(windows=None, identifiers=(4, 19)):
    """Construct explicit stored windows with candidate IDs distinct from positions."""
    if windows is None:
        windows = torch.ones(2, 2, 2, dtype=torch.float32)
    basis = torch.zeros((len(windows), 4, *windows.shape[1:]), dtype=torch.complex64)
    return ShearletBank(windows, basis, torch.tensor(identifiers, dtype=torch.int64))


def displayed(axis):
    """Read the numerical pixels supplied to the one displayed image."""
    return axis.images[0].get_array()


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.original_figures = set(plt.get_fignums())
        self.original_torch_rng = torch.get_rng_state()
        self.original_numpy_rng = np.random.get_state()

    def tearDown(self):
        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)
        torch.set_rng_state(self.original_torch_rng)
        np.random.set_state(self.original_numpy_rng)


class FrequencyDisplayTests(PlotTests):
    def test_odd_width_mirrors_missing_columns_with_the_opposite_row(self):
        """This test aims to verify that plot_shearlet_bank completes odd-width frequency planes using simultaneous row and column reversal.

        Test ID: D01a
        Given: One stored 3 by 3 window containing rows (1,2,3), (4,5,6), (7,8,9), with original spatial size (3,5).
        When: Plot that candidate's squared window on the centered full grid.
        Expect: The displayed rows are (6,5,7,8,9), (3,2,1,2,3), (9,8,4,5,6), squared elementwise.
        Why: Mirroring columns without reversing ky would display the wrong directional frequencies; this explicit pixel oracle also fixes the odd-grid shift.
        """
        windows = torch.arange(1, 10, dtype=torch.float32).reshape(1, 3, 3)
        _, axes = plot_shearlet_bank(bank(windows, (7,)), size=(3, 5), bands=(7,))
        expected = (
            np.array(
                [[6, 5, 7, 8, 9], [3, 2, 1, 2, 3], [9, 8, 4, 5, 6]], dtype=np.float64
            )
            ** 2
        )
        np.testing.assert_array_equal(displayed(axes[2]), expected)

    def test_even_width_keeps_the_stored_zero_and_nyquist_columns_verbatim(self):
        """This test aims to verify that plot_shearlet_bank preserves asymmetric stored boundary columns on even grids.

        Test ID: D01b
        Given: One stored 3 by 3 window containing rows (1,2,3), (4,5,6), (7,8,9), with original spatial size (3,4).
        When: Plot its centered squared window.
        Expect: The displayed rows are (9,5,7,8), (3,2,1,2), (6,8,4,5), squared elementwise.
        Why: The stored zero and Nyquist columns must not be averaged with their opposite rows or duplicated as missing frequencies.
        """
        windows = torch.arange(1, 10, dtype=torch.float32).reshape(1, 3, 3)
        _, axes = plot_shearlet_bank(bank(windows, (7,)), size=(3, 4), bands=(7,))
        expected = (
            np.array([[9, 5, 7, 8], [3, 2, 1, 2], [6, 8, 4, 5]], dtype=np.float64) ** 2
        )
        np.testing.assert_array_equal(displayed(axes[2]), expected)

    def test_sampled_directional_nyquist_asymmetry_is_not_projected_away(self):
        """This test aims to verify that plot_shearlet_bank displays the actual directional window at the even-grid Nyquist boundary.

        Test ID: D01c
        Given: The 8 by 8 bank with shears=(1,), whose candidate 3 has stored powers approximately 0.5 and zero at (ky,kx)=(2,4) and (-2,4).
        When: Display candidate 3 on the centered full grid.
        Expect: Its displayed kx=-4 column retains power 0.5 at ky=2 and zero at ky=-2 within 1e-7 absolute tolerance.
        Why: An inverse-FFT real projection would symmetrize these values and conceal the raw bank's boundary behavior.
        """
        actual = build_shearlet_bank((8, 8), shears=(1,))
        _, axes = plot_shearlet_bank(actual, size=(8, 8), bands=(3,))
        self.assertAlmostEqual(float(displayed(axes[2])[6, 0]), 0.5, delta=1e-7)
        self.assertEqual(float(displayed(axes[2])[2, 0]), 0.0)

    def test_dominant_colors_store_retained_positions_and_label_original_ids(self):
        """This test aims to verify that the dominant-band display distinguishes color positions from original candidate IDs.

        Test ID: D01d
        Given: Retained candidates 4 and 19 with alternating larger powers on a stored 2 by 2 half-grid.
        When: Inspect the dominant image and its categorical colorbar.
        Expect: Centered image values are retained positions (0 or 1), while the colorbar tick labels are 4 and 19.
        Why: Pruned or nonconsecutive candidate IDs must not create empty color categories or be mistaken for tensor positions.
        """
        windows = torch.tensor([[[1.0, 3.0], [4.0, 1.0]], [[2.0, 1.0], [1.0, 5.0]]])
        _, axes = plot_shearlet_bank(bank(windows), size=(2, 3))
        np.testing.assert_array_equal(
            displayed(axes[0]), np.array([[1, 0, 1], [0, 1, 0]])
        )
        colorbar = axes[0].images[0].colorbar
        labels = (
            colorbar.ax.get_yticklabels()
            if colorbar.orientation == "vertical"
            else colorbar.ax.get_xticklabels()
        )
        self.assertEqual([label.get_text() for label in labels], ["4", "19"])

    def test_coverage_keeps_raw_float64_squared_sums_without_normalizing_or_clipping(
        self,
    ):
        """This test aims to verify that the coverage display preserves the supplied windows' actual squared sum.

        Test ID: D01e
        Given: Two constant float32 windows with amplitudes (0.3,0.4) or (2,3).
        When: Inspect the total-coverage image and its color limits.
        Expect: Every pixel is the float64 sum of the supplied amplitudes squared, and the upper color limit includes that value even when it exceeds one.
        Why: Renormalization, float32 accumulation or clipped excess coverage would hide defects in the supplied bank.
        """
        for amplitudes in ((0.3, 0.4), (2.0, 3.0)):
            with self.subTest(amplitudes=amplitudes):
                windows = torch.tensor(amplitudes, dtype=torch.float32)[
                    :, None, None
                ].repeat(1, 2, 2)
                expected = sum(float(windows[index, 0, 0]) ** 2 for index in range(2))
                _, axes = plot_shearlet_bank(bank(windows), size=(2, 3))
                actual = displayed(axes[1])
                self.assertEqual(actual.dtype, np.float64)
                np.testing.assert_array_equal(
                    actual, np.full((2, 3), expected, dtype=np.float64)
                )
                self.assertEqual(axes[1].images[0].get_clim(), (0, max(1, expected)))

    def test_uncovered_frequencies_are_masked_white_in_the_dominant_display(self):
        """This test aims to verify that the dominant-band plot distinguishes an uncovered frequency from a winning band.

        Test ID: D01f
        Given: Two zero windows except for unit power at the first band's DC pixel.
        When: Plot a 2 by 3 frequency grid.
        Expect: Only centered DC is unmasked in the dominant image, all other pixels are masked white, and coverage remains zero at those pixels.
        Why: Argmax alone would label every uncovered frequency as the first band and conceal a gap in the bank.
        """
        windows = torch.zeros(2, 2, 2)
        windows[0, 0, 0] = 1
        _, axes = plot_shearlet_bank(bank(windows), size=(2, 3))
        mask = np.ones((2, 3), dtype=bool)
        mask[1, 1] = False
        np.testing.assert_array_equal(np.ma.getmaskarray(displayed(axes[0])), mask)
        np.testing.assert_array_equal(
            axes[0].images[0].cmap.get_bad(), np.array([1.0, 1.0, 1.0, 1.0])
        )
        np.testing.assert_array_equal(displayed(axes[1])[mask], np.zeros(mask.sum()))

    def test_selected_panels_use_candidate_ids_in_the_requested_order(self):
        """This test aims to verify that selected-band plots resolve original candidate IDs rather than retained positions.

        Test ID: D01g
        Given: Candidate IDs (4,19), constant window amplitudes (1,3), and requested bands [19,4].
        When: Construct the figure and inspect its returned axes.
        Expect: A flat list contains dominant, coverage, candidate 19 power nine, and candidate 4 power one in that order.
        Why: Selection must remain meaningful after pruning and must preserve the caller's comparison order.
        """
        windows = torch.tensor([1.0, 3.0])[:, None, None].repeat(1, 2, 2)
        _, axes = plot_shearlet_bank(bank(windows), size=(2, 3), bands=[19, 4])
        self.assertIsInstance(axes, list)
        self.assertEqual(len(axes), 4)
        np.testing.assert_array_equal(displayed(axes[2]), np.full((2, 3), 9.0))
        np.testing.assert_array_equal(displayed(axes[3]), np.ones((2, 3)))
        self.assertIn("19", axes[2].get_title())
        self.assertIn("4", axes[3].get_title())

    def test_singleton_axes_preserve_the_fullband_display(self):
        """This test aims to verify that plot_shearlet_bank handles grids with a single stored spatial row or column.

        Test ID: D01h
        Given: One fullband window on spatial sizes (1,1), (1,5) and (4,1).
        When: Plot coverage and the selected candidate zero.
        Expect: Dominant positions are zero and both power images are exactly one with the declared full-grid shape.
        Why: Empty missing-frequency slices and singleton axes must remain valid rather than dropping dimensions or duplicating frequencies.
        """
        for size in ((1, 1), (1, 5), (4, 1)):
            with self.subTest(size=size):
                _, axes = plot_shearlet_bank(
                    build_shearlet_bank(size, shears=()), size=size, bands=(0,)
                )
                np.testing.assert_array_equal(
                    displayed(axes[0]), np.zeros(size, dtype=np.int64)
                )
                np.testing.assert_array_equal(
                    displayed(axes[1]), np.ones(size, dtype=np.float64)
                )
                np.testing.assert_array_equal(
                    displayed(axes[2]), np.ones(size, dtype=np.float64)
                )


class RenderingAndOwnershipTests(PlotTests):
    def test_plotting_uses_windows_without_reading_basis_terms(self):
        """This test aims to verify that plot_shearlet_bank reads stored windows independently of the enriched spectral basis.

        Test ID: D02a
        Given: Identical windows and IDs in two banks, with the second bank's basis deliberately replaced by None.
        When: Plot both banks with the same candidate selection.
        Expect: Corresponding displayed arrays are exactly equal.
        Why: Frequency-window inspection must not depend on unused learned-multiplier basis terms or recompute windows from them.
        """
        original = bank()
        _, expected = plot_shearlet_bank(original, size=(2, 3), bands=(19,))
        _, actual = plot_shearlet_bank(
            original._replace(basis=None), size=(2, 3), bands=(19,)
        )
        for left, right in zip(actual, expected):
            np.testing.assert_array_equal(displayed(left), displayed(right))

    def test_plot_extents_place_centered_integer_frequencies_at_pixel_centers(self):
        """This test aims to verify that plot_shearlet_bank uses frequency coordinates rather than array-index coordinates.

        Test ID: D02b
        Given: Original sizes (3,5) and (4,6) with one fullband window.
        When: Inspect every image's extent, origin and axis labels.
        Expect: Extents are (-2.5,2.5,-1.5,1.5) and (-3.5,2.5,-2.5,1.5), origin is lower, kx labels the horizontal axis and ky the vertical axis.
        Why: Odd and even FFT grids have different centered endpoints, and reversing the vertical axis would mislabel directions.
        """
        cases = (((3, 5), (-2.5, 2.5, -1.5, 1.5)), ((4, 6), (-3.5, 2.5, -2.5, 1.5)))
        for size, extent in cases:
            with self.subTest(size=size):
                actual = build_shearlet_bank(size, shears=())
                _, axes = plot_shearlet_bank(actual, size=size, bands=(0,))
                for axis in axes:
                    self.assertEqual(tuple(axis.images[0].get_extent()), extent)
                    self.assertEqual(axis.images[0].origin, "lower")
                    self.assertIn("x", axis.get_xlabel())
                    self.assertIn("y", axis.get_ylabel())

    def test_returned_figure_can_render_to_a_notebook_png_buffer(self):
        """This test aims to verify that the returned shearlet figure can be rendered without a desktop display.

        Test ID: D02c
        Given: An Agg figure returned for a real 8 by 8 bank with one selected directional candidate.
        When: Explicitly render its canvas to an in-memory PNG buffer.
        Expect: The buffer begins with the PNG signature and contains rendered image bytes.
        Why: Notebook and headless workflows need a usable figure object rather than only unrendered numerical arrays.
        """
        figure, _ = plot_shearlet_bank(
            build_shearlet_bank((8, 8), (1,)), size=(8, 8), bands=(3,)
        )
        buffer = io.BytesIO()
        figure.canvas.print_png(buffer)
        data = buffer.getvalue()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertGreater(len(data), 1000)

    def test_plotting_preserves_input_tensors_and_their_gradient_flags(self):
        """This test aims to verify that plot_shearlet_bank leaves caller-owned bank state unchanged.

        Test ID: D02d
        Given: Windows requiring gradients with preexisting gradient values, their basis tensor, their candidate IDs and saved copies of all values.
        When: Plot the bank.
        Expect: Every input tensor and the preexisting gradient remain exactly unchanged, and windows still require gradients.
        Why: A diagnostic must detach a display copy without mutating model data or its training graph.
        """
        actual = bank()
        actual.windows.requires_grad_()
        actual.windows.grad = torch.full_like(actual.windows, 0.25)
        gradient = actual.windows.grad.clone()
        snapshots = [tensor.detach().clone() for tensor in actual]
        plot_shearlet_bank(actual, size=(2, 3), bands=(4,))
        for tensor, snapshot in zip(actual, snapshots):
            torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)
        self.assertTrue(actual.windows.requires_grad)
        torch.testing.assert_close(actual.windows.grad, gradient, rtol=0, atol=0)

    def test_plotting_preserves_torch_and_numpy_random_streams(self):
        """This test aims to verify that plot_shearlet_bank consumes no random values.

        Test ID: D02e
        Given: Saved PyTorch and NumPy RNG states before plotting a fixed bank.
        When: Construct its coverage figure.
        Expect: Both RNG states remain exactly unchanged.
        Why: Viewing diagnostics must not alter subsequent model initialization or experiment sampling.
        """
        torch_state = torch.get_rng_state()
        numpy_state = np.random.get_state()
        plot_shearlet_bank(bank(), size=(2, 3))
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)
        actual = np.random.get_state()
        self.assertEqual(actual[0], numpy_state[0])
        np.testing.assert_array_equal(actual[1], numpy_state[1])
        self.assertEqual(actual[2:], numpy_state[2:])

    def test_plotting_does_not_show_save_or_change_the_backend_implicitly(self):
        """This test aims to verify that plot_shearlet_bank only constructs a figure until its caller chooses a display or save action.

        Test ID: D02f
        Given: Deliberately failing pyplot.show, pyplot.savefig, Figure.savefig and matplotlib.use functions.
        When: Request a shearlet figure.
        Expect: Construction succeeds without calling any of those side-effect functions.
        Why: A reusable notebook diagnostic must not open windows, write files or replace the caller's rendering backend unexpectedly.
        """
        with patch.object(
            plt, "show", side_effect=AssertionError("unexpected show")
        ), patch.object(
            plt, "savefig", side_effect=AssertionError("unexpected save")
        ), patch.object(
            Figure, "savefig", side_effect=AssertionError("unexpected figure save")
        ), patch.object(
            matplotlib, "use", side_effect=AssertionError("unexpected backend change")
        ):
            figure, axes = plot_shearlet_bank(bank(), size=(2, 3))
        self.assertIsInstance(figure, Figure)
        self.assertEqual(len(axes), 2)

    def test_importing_visualization_does_not_load_matplotlib(self):
        """This test aims to verify that importing spectralop.visualization leaves its optional plotting dependency unloaded.

        Test ID: D02g
        Given: A fresh isolated Python process with the package source directory on its import path.
        When: Import spectralop.visualization without requesting a plot.
        Expect: No matplotlib module has been imported.
        Why: Model and window utilities must remain importable without activating an optional plotting stack.
        """
        source_path = str(Path(__file__).resolve().parents[1] / "src")
        script = (
            "import sys\n"
            f"sys.path.insert(0, {source_path!r})\n"
            "import spectralop.visualization\n"
            "assert not any(name == 'matplotlib' or name.startswith('matplotlib.') for name in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class PlotContractTests(PlotTests):
    def test_bank_requires_the_explicit_shearlet_bank_container(self):
        """This test aims to verify that plot_shearlet_bank rejects objects without the declared bank interface.

        Test ID: D03a
        Given: None, a tensor or a mapping instead of a ShearletBank.
        When: Request a plot.
        Expect: TypeError identifies bank.
        Why: Plotting must not guess which unrelated object fields contain windows and candidate identities.
        """
        for value in (None, torch.ones(1, 2, 2), {}):
            with self.subTest(value=type(value).__name__):
                with self.assertRaisesRegex(TypeError, "bank"):
                    plot_shearlet_bank(value, size=(2, 3))

    def test_windows_require_float32_or_float64_tensors(self):
        """This test aims to verify that plot_shearlet_bank rejects window values outside its floating tensor contract.

        Test ID: D03b
        Given: Windows replaced by a list or by int64, float16 or complex64 tensors.
        When: Plot the bank.
        Expect: TypeError identifies windows.
        Why: Implicit conversions could discard phase, lose precision or reinterpret malformed scientific data.
        """
        for windows in (
            [[[1.0]]],
            torch.ones(2, 2, 2, dtype=torch.int64),
            torch.ones(2, 2, 2, dtype=torch.float16),
            torch.ones(2, 2, 2, dtype=torch.complex64),
        ):
            with self.subTest(dtype=getattr(windows, "dtype", None)):
                with self.assertRaisesRegex(TypeError, "windows"):
                    plot_shearlet_bank(bank()._replace(windows=windows), size=(2, 3))

    def test_windows_shape_must_match_the_nonempty_stored_half_grid(self):
        """This test aims to verify that plot_shearlet_bank requires a nonempty band axis and the declared rFFT spatial shape.

        Test ID: D03c
        Given: A 2 by 3 spatial size and windows with missing rank, zero bands, the wrong height or the wrong stored width.
        When: Plot each malformed bank.
        Expect: ValueError identifies the windows shape.
        Why: The original spatial size determines exactly which columns are stored and which frequencies must be mirrored.
        """
        for shape in ((2, 2), (0, 2, 2), (2, 3, 2), (2, 2, 3)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "windows|shape"):
                    plot_shearlet_bank(
                        bank()._replace(windows=torch.ones(shape)), size=(2, 3)
                    )

    def test_nonfinite_windows_are_rejected(self):
        """This test aims to verify that plot_shearlet_bank refuses nonfinite stored window amplitudes.

        Test ID: D03d
        Given: One window entry changed to NaN, positive infinity or negative infinity.
        When: Plot the bank.
        Expect: ValueError identifies finite windows as required.
        Why: A plot must not hide nonfinite numerical failures behind a color mapping.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                actual = bank()
                actual.windows[0, 0, 0] = value
                with self.assertRaisesRegex(ValueError, "finite"):
                    plot_shearlet_bank(actual, size=(2, 3))

    def test_negative_window_amplitudes_are_rejected(self):
        """This test aims to verify that plot_shearlet_bank enforces nonnegative window amplitudes before squaring.

        Test ID: D03e
        Given: One stored window amplitude changed to minus one.
        When: Plot the bank.
        Expect: ValueError identifies nonnegative windows as required.
        Why: Squaring would otherwise conceal a sign error in the declared shearlet windows.
        """
        actual = bank()
        actual.windows[0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            plot_shearlet_bank(actual, size=(2, 3))

    def test_squared_coverage_overflow_is_rejected_before_creating_a_figure(self):
        """This test aims to verify that plot_shearlet_bank rejects float64 overflow in squared coverage.

        Test ID: D03f
        Given: Finite float64 window amplitudes of 1e200 and a saved list of open figures.
        When: Request a plot.
        Expect: ValueError identifies nonfinite squared coverage and no new figure is created.
        Why: Finite amplitudes can still overflow when squared, so validation must precede rendering.
        """
        actual = bank(torch.full((2, 2, 2), 1e200, dtype=torch.float64))
        figures = plt.get_fignums()
        with self.assertRaisesRegex(ValueError, "coverage.*finite|finite.*coverage"):
            plot_shearlet_bank(actual, size=(2, 3))
        self.assertEqual(plt.get_fignums(), figures)

    def test_candidate_ids_require_an_int64_tensor(self):
        """This test aims to verify that plot_shearlet_bank requires explicit int64 candidate identities.

        Test ID: D03g
        Given: band_indices replaced by a list, int32 tensor or float32 tensor.
        When: Plot the bank.
        Expect: TypeError identifies band_indices.
        Why: Candidate identities must not be rounded or inferred from a loosely typed container.
        """
        for identifiers in (
            [4, 19],
            torch.tensor([4, 19], dtype=torch.int32),
            torch.tensor([4.0, 19.0]),
        ):
            with self.subTest(
                type=type(identifiers).__name__,
                dtype=getattr(identifiers, "dtype", None),
            ):
                with self.assertRaisesRegex(TypeError, "band_indices"):
                    plot_shearlet_bank(
                        bank()._replace(band_indices=identifiers), size=(2, 3)
                    )

    def test_candidate_ids_align_one_to_one_with_windows(self):
        """This test aims to verify that plot_shearlet_bank requires one one-dimensional candidate ID per stored window.

        Test ID: D03h
        Given: Two windows with zero, one, three or two-dimensional candidate IDs.
        When: Plot the bank.
        Expect: ValueError identifies band_indices.
        Why: A missing, surplus or misranked ID list would attach misleading names to displayed bands.
        """
        for identifiers in (
            torch.tensor([], dtype=torch.int64),
            torch.tensor([4]),
            torch.tensor([4, 19, 25]),
            torch.tensor([[4, 19]]),
        ):
            with self.subTest(shape=tuple(identifiers.shape)):
                with self.assertRaisesRegex(ValueError, "band_indices"):
                    plot_shearlet_bank(
                        bank()._replace(band_indices=identifiers), size=(2, 3)
                    )

    def test_duplicate_candidate_ids_are_rejected(self):
        """This test aims to verify that plot_shearlet_bank refuses ambiguous repeated candidate identities.

        Test ID: D03i
        Given: Two stored windows both labeled candidate 4.
        When: Plot the bank.
        Expect: ValueError identifies the uniqueness requirement.
        Why: Selecting candidate 4 must resolve to exactly one retained window.
        """
        with self.assertRaisesRegex(ValueError, "unique"):
            plot_shearlet_bank(bank(identifiers=(4, 4)), size=(2, 3))

    def test_negative_candidate_ids_are_rejected(self):
        """This test aims to verify that plot_shearlet_bank refuses negative stored candidate identities.

        Test ID: D03j
        Given: A bank whose first retained candidate ID is minus one.
        When: Plot the bank.
        Expect: ValueError identifies the nonnegative ID requirement.
        Why: Candidate IDs refer to original nonnegative construction positions, not Python reverse indexing.
        """
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            plot_shearlet_bank(bank(identifiers=(-1, 19)), size=(2, 3))

    def test_selected_bands_require_an_ordered_tuple_or_list(self):
        """This test aims to verify that plot_shearlet_bank rejects ambiguous selected-band containers.

        Test ID: D03k
        Given: bands supplied as a scalar, string, set or iterator.
        When: Request selected panels.
        Expect: TypeError identifies bands.
        Why: The order of comparison panels must be explicit and reproducible.
        """
        for selected in (4, "4", {4, 19}, iter((4, 19))):
            with self.subTest(bands=repr(selected)):
                with self.assertRaisesRegex(TypeError, "bands"):
                    plot_shearlet_bank(bank(), size=(2, 3), bands=selected)

    def test_selected_band_ids_require_python_integers(self):
        """This test aims to verify that plot_shearlet_bank rejects noninteger selected candidate IDs.

        Test ID: D03l
        Given: A requested band ID equal to True, 4.0, a string or None.
        When: Request its panel.
        Expect: TypeError identifies bands.
        Why: Implicit conversion could select an unintended retained candidate.
        """
        for selected in (True, 4.0, "4", None):
            with self.subTest(band=selected):
                with self.assertRaisesRegex(TypeError, "bands"):
                    plot_shearlet_bank(bank(), size=(2, 3), bands=(selected,))

    def test_selected_ids_must_exist_in_the_retained_candidate_catalog(self):
        """This test aims to verify that plot_shearlet_bank rejects requested IDs absent from the retained bank.

        Test ID: D03m
        Given: Retained IDs (4,19) and a requested ID of minus one, zero or 25.
        When: Request the selected panel.
        Expect: ValueError identifies the missing band.
        Why: Neither negative indexing nor retained position zero may stand in for a missing original candidate ID.
        """
        for selected in (-1, 0, 25):
            with self.subTest(band=selected):
                with self.assertRaisesRegex(ValueError, "band"):
                    plot_shearlet_bank(bank(), size=(2, 3), bands=(selected,))

    def test_original_spatial_size_is_required_explicitly(self):
        """This test aims to verify that plot_shearlet_bank never infers the original spatial width from an rFFT half-grid.

        Test ID: D03n
        Given: A valid bank but no size keyword.
        When: Request a figure.
        Expect: TypeError identifies the missing size argument.
        Why: The same stored width can represent an odd or even original grid with different Nyquist behavior.
        """
        with self.assertRaisesRegex(TypeError, "size"):
            plot_shearlet_bank(bank())


if __name__ == "__main__":
    unittest.main()
