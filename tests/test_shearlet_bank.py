"""Check log-radius SNO windows and each fixed basis term independently."""

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.layers.shearlet_bank import build_shearlet_bank


def candidate_window(bank, index):
    """Select an original band identity without assuming retained positions."""
    positions = (bank.band_indices == index).nonzero(as_tuple=False).flatten()
    if len(positions) != 1:
        raise AssertionError(f"Expected exactly one retained candidate {index}")
    return bank.windows[positions.item()]


class ShearletBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_size_requires_a_tuple_or_list(self):
        """This test aims to verify that build_shearlet_bank rejects implicit grid containers.

        Test ID: Q01a
        Given: A scalar, None, string, tensor or iterator instead of size.
        When: Build a bank for each value separately.
        Expect: TypeError names size.
        Why: The two spatial axes must be explicit and reusable.
        """
        for size in (8, None, "8,8", torch.tensor([8, 8]), iter([8, 8])):
            with self.subTest(size=size):
                with self.assertRaisesRegex(TypeError, "size"):
                    build_shearlet_bank(size)

    def test_size_requires_exactly_two_dimensions(self):
        """This test aims to verify that build_shearlet_bank accepts exactly two spatial axes.

        Test ID: Q01b
        Given: Empty, one-item and three-item size tuples.
        When: Build each bank.
        Expect: ValueError names size.
        Why: A two-dimensional spectral bank cannot invent or discard dimensions.
        """
        for size in ((), (8,), (8, 8, 8)):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "size"):
                    build_shearlet_bank(size)

    def test_dimensions_require_python_integers(self):
        """This test aims to verify that build_shearlet_bank rejects noninteger dimensions.

        Test ID: Q01c
        Given: A boolean, float, string or scalar tensor in either size position.
        When: Build each malformed grid.
        Expect: TypeError names the size entry.
        Why: Implicit coercion could change the intended Fourier grid.
        """
        for value in (True, 8.0, "8", torch.tensor(8)):
            for size in ((value, 8), (8, value)):
                with self.subTest(size=size):
                    with self.assertRaisesRegex(TypeError, r"size\["):
                        build_shearlet_bank(size)

    def test_dimensions_must_be_positive(self):
        """This test aims to verify that build_shearlet_bank rejects empty or negative axes.

        Test ID: Q01d
        Given: Zero or minus one in either size position.
        When: Build each bank.
        Expect: ValueError names the size entry.
        Why: Every axis needs at least its zero-frequency sample.
        """
        for size in ((0, 8), (-1, 8), (8, 0), (8, -1)):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, r"size\["):
                    build_shearlet_bank(size)

    def test_shears_requires_a_tuple_list_or_none(self):
        """This test aims to verify that build_shearlet_bank rejects ambiguous shear schedules.

        Test ID: Q01e
        Given: A scalar, string, tensor or iterator for shears.
        When: Build an 8 by 8 bank with each value.
        Expect: TypeError names shears.
        Why: A schedule must explicitly list the directional count at every level.
        """
        for shears in (1, "1,2", torch.tensor([1, 2]), iter([1, 2])):
            with self.subTest(shears=shears):
                with self.assertRaisesRegex(TypeError, "shears"):
                    build_shearlet_bank((8, 8), shears)

    def test_shear_counts_require_python_integers(self):
        """This test aims to verify that build_shearlet_bank rejects noninteger shear counts.

        Test ID: Q01f
        Given: A boolean, float, string, None or scalar tensor inside shears.
        When: Build each bank.
        Expect: TypeError names the shear entry.
        Why: Each directional count determines a discrete set of bands.
        """
        for value in (True, 2.0, "2", None, torch.tensor(2)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, r"shears\["):
                    build_shearlet_bank((8, 8), (1, value))

    def test_shear_counts_must_be_positive(self):
        """This test aims to verify that build_shearlet_bank rejects nonpositive shear counts.

        Test ID: Q01g
        Given: Zero or minus one inside a directional schedule.
        When: Build an 8 by 8 bank.
        Expect: ValueError names the shear entry.
        Why: A populated level requires a positive directional subdivision.
        """
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, r"shears\["):
                    build_shearlet_bank((8, 8), (1, value))

    def test_allocation_budget_is_checked_before_grid_creation(self):
        """This test aims to verify that build_shearlet_bank rejects excessive allocations early.

        Test ID: Q01h
        Given: Huge dimensions or shear counts and fftfreq mocked to fail if called.
        When: Request banks whose windows and basis exceed 128 million float32 elements.
        Expect: ValueError names the budget before fftfreq is called.
        Why: Invalid requests must not allocate large frequency grids or enter long loops.
        """
        cases = (((10**100, 2), (1,)), ((2, 2), (10**100,)), ((1024, 1024), None))
        with patch(
            "spectralop.layers.shearlet_bank.torch.fft.fftfreq",
            side_effect=AssertionError("allocated"),
        ):
            for size, shears in cases:
                with self.subTest(size=size, shears=shears):
                    with self.assertRaisesRegex(ValueError, "budget"):
                        build_shearlet_bank(size, shears)

    def test_zero_frequency_coverage_is_rejected(self):
        """This test aims to verify that build_shearlet_bank reports an uncovered frequency.

        Test ID: Q01i
        Given: A deliberately broken raw-window helper returning only zeros.
        When: Build a 2 by 2 bank.
        Expect: RuntimeError names frequency coverage.
        Why: Normalizing an uncovered frequency must not silently produce a zero filter.
        """
        with patch(
            "spectralop.layers.shearlet_bank._raw_windows",
            return_value=torch.zeros(1, 2, 2),
        ):
            with self.assertRaisesRegex(RuntimeError, "coverage"):
                build_shearlet_bank((2, 2), (1,))

    def test_nonfinite_frequency_coverage_is_rejected(self):
        """This test aims to verify that build_shearlet_bank reports nonfinite window coverage.

        Test ID: Q01j
        Given: Raw-window helpers containing NaN or infinity at one frequency.
        When: Build a 2 by 2 bank with each deliberately broken helper.
        Expect: RuntimeError names frequency coverage.
        Why: NaN and infinity must not be repaired into apparently usable windows.
        """
        for value in (float("nan"), float("inf")):
            raw = torch.ones(1, 2, 2)
            raw[0, 0, 0] = value
            with self.subTest(value=value):
                with patch(
                    "spectralop.layers.shearlet_bank._raw_windows", return_value=raw
                ):
                    with self.assertRaisesRegex(RuntimeError, "coverage"):
                        build_shearlet_bank((2, 2), (1,))

    def test_nonfinite_basis_is_rejected(self):
        """This test aims to verify that build_shearlet_bank reports nonfinite basis terms.

        Test ID: Q01k
        Given: A deliberately broken basis helper returning NaN or infinity.
        When: Build a 2 by 2 bank with each helper.
        Expect: RuntimeError names basis terms.
        Why: Numerical failures in band statistics must remain visible to callers.
        """
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with patch(
                    "spectralop.layers.shearlet_bank._band_basis",
                    return_value=torch.tensor([value]),
                ):
                    with self.assertRaisesRegex(RuntimeError, "basis"):
                        build_shearlet_bank((2, 2), (1,))

    def test_shapes_follow_the_explicit_spatial_grid(self):
        """This test aims to verify that build_shearlet_bank preserves rectangular rFFT shapes.

        Test ID: Q02a
        Given: Odd, even, rectangular and singleton grids.
        When: Build each bank with shears=(1,2).
        Expect: Windows end in (H,W//2+1), basis adds four terms, and IDs align with bands.
        Why: An rFFT width does not uniquely identify its original spatial width.
        """
        for size in ((5, 7), (6, 8), (7, 8), (8, 7), (1, 9), (9, 1), (1, 1)):
            with self.subTest(size=size):
                bank = build_shearlet_bank(size, (1, 2))
                count = len(bank.band_indices)
                self.assertEqual(bank.windows.shape, (count, size[0], size[1] // 2 + 1))
                self.assertEqual(
                    bank.basis.shape, (count, 4, size[0], size[1] // 2 + 1)
                )

    def test_windows_have_a_unit_squared_partition(self):
        """This test aims to verify that build_shearlet_bank covers every frequency with unit energy.

        Test ID: Q02b
        Given: Singleton, odd, even and rectangular grids with several shear schedules.
        When: Sum the squared windows at every frequency.
        Expect: One within 3e-7 absolute error, allowing float32 accumulation.
        Why: Constant per-band mixing should not inherit gaps or extra gain from the bank.
        """
        for size in ((1, 1), (1, 7), (7, 1), (5, 7), (8, 8), (16, 12)):
            for shears in ((), (1,), (1, 2), (2, 1, 3)):
                with self.subTest(size=size, shears=shears):
                    windows = build_shearlet_bank(size, shears).windows
                    torch.testing.assert_close(
                        windows.square().sum(0),
                        torch.ones(windows.shape[1:]),
                        rtol=0,
                        atol=3e-7,
                    )

    def test_windows_are_finite(self):
        """This test aims to verify that build_shearlet_bank returns finite sampled windows.

        Test ID: Q02c
        Given: A 9 by 12 grid with shears=(1,2,4).
        When: Build the bank and inspect every window value.
        Expect: No NaN or infinity.
        Why: Frequency normalization must be defined at axes, DC and cone seams.
        """
        self.assertTrue(
            torch.isfinite(build_shearlet_bank((9, 12), (1, 2, 4)).windows).all()
        )

    def test_windows_are_nonnegative(self):
        """This test aims to verify that build_shearlet_bank returns nonnegative windows.

        Test ID: Q02d
        Given: A 9 by 12 grid with shears=(1,2,4).
        When: Inspect every constructed window.
        Expect: All values are at least zero.
        Why: Cosine bumps on their stated support must not introduce sign flips.
        """
        self.assertTrue((build_shearlet_bank((9, 12), (1, 2, 4)).windows >= 0).all())

    def test_empty_shears_produces_one_fullband_window(self):
        """This test aims to verify that build_shearlet_bank gives an explicit fullband construction.

        Test ID: Q02e
        Given: Empty tuple and list shear schedules on a 5 by 7 grid.
        When: Build each bank.
        Expect: Exactly one all-ones window with candidate ID zero.
        Why: Zero directional levels should have a simple, defined mathematical meaning.
        """
        for shears in ((), []):
            with self.subTest(shears=shears):
                bank = build_shearlet_bank((5, 7), shears)
                torch.testing.assert_close(
                    bank.windows, torch.ones(1, 5, 4), rtol=0, atol=0
                )
                self.assertEqual(bank.band_indices.tolist(), [0])

    def test_only_the_lowpass_contains_dc(self):
        """This test aims to verify that build_shearlet_bank assigns DC only to the lowpass.

        Test ID: Q02f
        Given: A 16 by 16 grid with shears=(1,2).
        When: Inspect all windows at frequency (0,0).
        Expect: Candidate zero equals one and every other window equals zero.
        Why: Directional bands must not independently duplicate the spatial mean.
        """
        bank = build_shearlet_bank((16, 16), (1, 2))
        expected = torch.zeros(len(bank.windows))
        expected[0] = 1
        torch.testing.assert_close(bank.windows[:, 0, 0], expected, rtol=0, atol=0)

    def test_lowpass_contains_the_unit_axis_modes(self):
        """This test aims to verify that build_shearlet_bank uses the unit-radius lowpass plateau.

        Test ID: Q02g
        Given: An 8 by 8 bank with shears=(1,).
        When: Inspect frequencies (ky,kx)=(0,1),(1,0),(-1,0).
        Expect: Only the lowpass has value one at each location.
        Why: The radial coordinate is integer frequency, not radius normalized by grid size.
        """
        bank = build_shearlet_bank((8, 8), (1,))
        expected = torch.zeros(len(bank.windows))
        expected[0] = 1
        for row, col in ((0, 1), (1, 0), (7, 0)):
            with self.subTest(row=row, col=col):
                torch.testing.assert_close(
                    bank.windows[:, row, col], expected, rtol=0, atol=0
                )

    def test_radial_levels_follow_powers_of_two(self):
        """This test aims to verify that build_shearlet_bank places radial centers at powers of two.

        Test ID: Q02h
        Given: A 32 by 32 grid with shears=(1,2).
        When: Inspect positive horizontal modes two and four.
        Expect: Only candidate two is one at mode two; only candidate seven is one at mode four.
        Why: This distinguishes log-radius bands from linearly spaced or grid-normalized bands.
        """
        bank = build_shearlet_bank((32, 32), (1, 2))
        for mode, candidate in ((2, 2), (4, 7)):
            with self.subTest(mode=mode):
                expected = torch.zeros(len(bank.windows))
                expected[bank.band_indices == candidate] = 1
                torch.testing.assert_close(
                    bank.windows[:, 0, mode], expected, rtol=0, atol=0
                )

    def test_outer_level_covers_frequencies_beyond_its_center(self):
        """This test aims to verify that build_shearlet_bank keeps its final radial plateau.

        Test ID: Q02i
        Given: A 32 by 32 grid with shears=(1,2).
        When: Inspect horizontal modes eight and sixteen, beyond the outer center four.
        Expect: The outer horizontal-center candidate seven has value one.
        Why: High frequencies must remain covered without adding another radial level.
        """
        window = candidate_window(build_shearlet_bank((32, 32), (1, 2)), 7)
        torch.testing.assert_close(window[0, [8, 16]], torch.ones(2), rtol=0, atol=0)

    def test_diagonal_radial_overlap_has_equal_weights(self):
        """This test aims to verify that build_shearlet_bank shares the first diagonal across two levels.

        Test ID: Q02j
        Given: An 8 by 8 bank with shears=(1,).
        When: Inspect frequency (ky,kx)=(1,1), whose log-radius is one half.
        Expect: Lowpass and positive seam windows equal 1/sqrt(2); all others are zero.
        Why: Radial overlap and exclusive diagonal cone ownership must preserve unit energy.
        """
        bank = build_shearlet_bank((8, 8), (1,))
        expected = torch.tensor([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2), 0])
        torch.testing.assert_close(bank.windows[:, 1, 1], expected, rtol=0, atol=2e-7)

    def test_horizontal_slope_is_split_between_adjacent_directions(self):
        """This test aims to verify that build_shearlet_bank interpolates between horizontal directions.

        Test ID: Q02k
        Given: An 8 by 8 bank with shears=(1,).
        When: Inspect frequency (ky,kx)=(1,2), with slope one half.
        Expect: Horizontal center and positive seam windows each equal 1/sqrt(2).
        Why: Angular overlap must follow the cosine bump rather than nearest-direction assignment.
        """
        bank = build_shearlet_bank((8, 8), (1,))
        expected = torch.tensor([0, 0, 1 / math.sqrt(2), 1 / math.sqrt(2), 0])
        torch.testing.assert_close(bank.windows[:, 1, 2], expected, rtol=0, atol=2e-7)

    def test_vertical_slope_uses_its_own_interior_window(self):
        """This test aims to verify that build_shearlet_bank separates vertical cone interiors.

        Test ID: Q02l
        Given: An 8 by 8 bank with shears=(1,).
        When: Inspect frequency (ky,kx)=(2,1), with vertical slope one half.
        Expect: Vertical center and positive seam windows each equal 1/sqrt(2).
        Why: Transposed frequencies share seam windows but use distinct interior bands.
        """
        bank = build_shearlet_bank((8, 8), (1,))
        expected = torch.tensor([0, 0, 0, 1 / math.sqrt(2), 1 / math.sqrt(2)])
        torch.testing.assert_close(bank.windows[:, 2, 1], expected, rtol=0, atol=2e-7)

    def test_seam_windows_join_both_cones(self):
        """This test aims to verify that build_shearlet_bank joins each signed seam across cones.

        Test ID: Q02m
        Given: A 16 by 16 bank with shears=(1,).
        When: Compare each seam window at (ky,kx)=(+-2,3) and (+-3,2).
        Expect: Equal nonzero values on either side of the corresponding diagonal.
        Why: The endpoint directional atom must be one shared band across the cone boundary.
        """
        bank = build_shearlet_bank((16, 16), (1,))
        for sign, candidate in ((-1, 1), (1, 3)):
            with self.subTest(sign=sign):
                seam = candidate_window(bank, candidate)
                self.assertGreater(seam[(sign * 2) % 16, 3].item(), 0)
                torch.testing.assert_close(
                    seam[(sign * 2) % 16, 3],
                    seam[(sign * 3) % 16, 2],
                    rtol=0,
                    atol=1e-7,
                )

    def test_pruning_keeps_original_candidate_indices(self):
        """This test aims to verify that build_shearlet_bank removes empty windows without relabeling.

        Test ID: Q02n
        Given: A 2 by 2 grid with shears=(1,2), where only lowpass and negative seam are sampled.
        When: Build the bank.
        Expect: Two nonempty windows with original candidate indices zero and one.
        Why: Band identity must remain explicit when a coarse grid misses directional windows.
        """
        bank = build_shearlet_bank((2, 2), (1, 2))
        self.assertEqual(bank.band_indices.tolist(), [0, 1])
        self.assertTrue(bank.windows.flatten(1).ne(0).any(1).all())

    def test_nyquist_windows_are_not_silently_symmetrized(self):
        """This test aims to verify that build_shearlet_bank preserves its signed Nyquist directions.

        Test ID: Q02o
        Given: An 8 by 8 bank with shears=(1,).
        When: Inspect the positive seam at paired rows ky=2 and ky=-2 on kx=4.
        Expect: Values 1/sqrt(2) and zero respectively.
        Why: Adding a Hermitian boundary repair would change the specified spectral multiplier.
        """
        seam = candidate_window(build_shearlet_bank((8, 8), (1,)), 3)
        torch.testing.assert_close(
            seam[[2, 6], 4], torch.tensor([1 / math.sqrt(2), 0]), rtol=0, atol=2e-7
        )

    def test_pruning_retains_tiny_nonzero_windows(self):
        """This test aims to verify that build_shearlet_bank prunes exact zeros without a magnitude threshold.

        Test ID: Q02p
        Given: Raw windows containing ones, exact zeros and constant 1e-20 values.
        When: Build a 2 by 2 bank using this deliberately controlled raw-window helper.
        Expect: Candidate indices zero and two remain, including the tiny nonzero window.
        Why: A numerical pruning threshold would silently change the represented frequency basis.
        """
        raw = torch.stack(
            (torch.ones(2, 2), torch.zeros(2, 2), torch.full((2, 2), 1e-20))
        )
        with patch("spectralop.layers.shearlet_bank._raw_windows", return_value=raw):
            bank = build_shearlet_bank((2, 2), (1,))
        self.assertEqual(bank.band_indices.tolist(), [0, 2])
        torch.testing.assert_close(
            bank.windows[1], torch.full((2, 2), 1e-20), rtol=0, atol=0
        )

    def test_rectangular_grid_uses_integer_domain_frequencies(self):
        """This test aims to verify that build_shearlet_bank uses the same physical frequency units on both axes.

        Test ID: Q02q
        Given: A 12 by 8 grid with shears=(1,) on the unit periodic domain.
        When: Inspect frequency (ky,kx)=(1,2).
        Expect: Horizontal center and positive seam windows equal 1/sqrt(2), as for slope one half.
        Why: Frequencies measured per array sample would give the wrong slope on rectangular grids.
        """
        bank = build_shearlet_bank((12, 8), (1,))
        expected = torch.tensor([0, 0, 1 / math.sqrt(2), 1 / math.sqrt(2), 0])
        torch.testing.assert_close(bank.windows[:, 1, 2], expected, rtol=0, atol=2e-7)

    def test_constant_basis_is_the_squared_window(self):
        """This test aims to verify that build_shearlet_bank uses squared windows in its constant term.

        Test ID: Q03a
        Given: A 9 by 12 bank with shears=(1,2).
        When: Compare basis term zero with every squared window.
        Expect: Exact equality, including zero imaginary components.
        Why: Using each window once defines a different learned spectral layer.
        """
        bank = build_shearlet_bank((9, 12), (1, 2))
        torch.testing.assert_close(
            bank.basis[:, 0], bank.windows.square().to(torch.complex64), rtol=0, atol=0
        )

    def test_basis_terms_are_finite_after_empty_band_pruning(self):
        """This test aims to verify that build_shearlet_bank avoids division by empty-band mass.

        Test ID: Q03b
        Given: Very small grids with the long default shear schedule.
        When: Construct all retained basis terms.
        Expect: Every complex value is finite.
        Why: Empty high-frequency bands must be removed before weighted statistics are computed.
        """
        for size in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3)):
            with self.subTest(size=size):
                self.assertTrue(torch.isfinite(build_shearlet_bank(size).basis).all())

    def test_singleton_grid_has_only_the_constant_basis_term(self):
        """This test aims to verify that build_shearlet_bank handles a grid containing only DC.

        Test ID: Q03c
        Given: A 1 by 1 grid with the default schedule.
        When: Construct its basis.
        Expect: One band with terms (1,0,0,0).
        Why: Zero radial and angular variance must have a finite explicit result.
        """
        basis = build_shearlet_bank((1, 1)).basis[:, :, 0, 0]
        torch.testing.assert_close(
            basis, torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64), rtol=0, atol=0
        )

    def test_radial_statistics_weight_stored_half_plane_points_equally(self):
        """This test aims to verify that build_shearlet_bank uses half-plane radial statistics.

        Test ID: Q03d
        Given: A fullband 3 by 3 grid with stored log-radii -1,0,0,1/2,0,1/2.
        When: Inspect its radial basis at DC.
        Expect: -1/(1/2+1e-6) within 5e-7; their mean is zero and standard deviation is one half.
        Why: Full-spectrum multiplicity weights would change the learned basis normalization.
        """
        radial_dc = build_shearlet_bank((3, 3), ()).basis[0, 1, 0, 0]
        expected = torch.tensor(complex(-1 / (0.5 + 1e-6), 0), dtype=torch.complex64)
        torch.testing.assert_close(radial_dc, expected, rtol=0, atol=5e-7)

    def test_radial_basis_matches_independent_two_by_two_statistics(self):
        """This test aims to verify that build_shearlet_bank centers and scales the lowpass radial term.

        Test ID: Q03e
        Given: A 2 by 2 bank whose lowpass powers are (1,1,1,1/2) and log-radii (-1,0,0,1/2).
        When: Compute the four radial basis values.
        Expect: The independent weighted-mean and variance calculation within 6e-7.
        Why: This checks centering, standard-deviation scaling and multiplication by window power.
        """
        powers = (1, 1, 1, 0.5)
        radii = (-1, 0, 0, 0.5)
        mean = -3 / 14
        variance = sum(p * (r - mean) ** 2 for p, r in zip(powers, radii)) / 3.5
        expected = torch.tensor(
            [
                p * (r - mean) / (math.sqrt(variance) + 1e-6)
                for p, r in zip(powers, radii)
            ]
        )
        actual = build_shearlet_bank((2, 2), (1,)).basis[0, 1].real.flatten()
        torch.testing.assert_close(actual, expected, rtol=0, atol=6e-7)

    def test_angular_basis_matches_independent_two_by_two_statistics(self):
        """This test aims to verify that build_shearlet_bank uses wrapped directional angular offsets.

        Test ID: Q03f
        Given: A 2 by 2 lowpass with powers (1,1,1,1/2) and doubled-angle mean (2/7,-1/7).
        When: Inspect its angular basis.
        Expect: Independent offsets around -atan(1/2)/2, scaled by their weighted RMS, within 6e-7.
        Why: A circular direction and wrapped offsets must replace an ordinary average of angles.
        """
        powers = (1, 1, 1, 0.5)
        angles = (0, 0, -math.pi / 2, -math.pi / 4)
        direction = -math.atan(0.5) / 2
        offsets = [angle - direction for angle in angles]
        rms = math.sqrt(sum(p * a * a for p, a in zip(powers, offsets)) / 3.5)
        expected = torch.tensor([p * a / (rms + 1e-6) for p, a in zip(powers, offsets)])
        actual = build_shearlet_bank((2, 2), (1,)).basis[0, 2].real.flatten()
        torch.testing.assert_close(actual, expected, rtol=0, atol=6e-7)

    def test_isotropic_band_has_no_angular_basis_term(self):
        """This test aims to verify that build_shearlet_bank disables the angular term for isotropic bands.

        Test ID: Q03g
        Given: One fullband window on a 4 by 4 grid, whose doubled-angle mean magnitude is below 0.3.
        When: Inspect its angular basis term.
        Expect: Exact zeros at every frequency.
        Why: A band without a preferred orientation must not acquire an unstable angular coordinate.
        """
        angular = build_shearlet_bank((4, 4), ()).basis[0, 2]
        torch.testing.assert_close(angular, torch.zeros_like(angular), rtol=0, atol=0)

    def test_isotropic_odd_term_uses_the_horizontal_direction(self):
        """This test aims to verify that build_shearlet_bank gives isotropic bands an explicit odd direction.

        Test ID: Q03h
        Given: A fullband 4 by 4 bank and frequency (ky,kx)=(1,1).
        When: Inspect its imaginary directional term.
        Expect: i/(sqrt(2)+1) within 1e-7.
        Why: The isotropic direction fallback must be reproducible rather than depend on numerical angles.
        """
        actual = build_shearlet_bank((4, 4), ()).basis[0, 3, 1, 1]
        expected = torch.tensor(1j / (math.sqrt(2) + 1), dtype=torch.complex64)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    def test_directional_odd_term_matches_a_single_frequency_band(self):
        """This test aims to verify that build_shearlet_bank aligns its odd term with the band direction.

        Test ID: Q03i
        Given: The negative seam on a 2 by 2 grid, containing only (ky,kx)=(-1,1) with power 1/2.
        When: Inspect its imaginary directional term at that frequency.
        Expect: i*sqrt(2)/(2*(sqrt(2)+1)) within 1e-7.
        Why: The directional sign, radius damping and squared-window factor all affect transport-like kernels.
        """
        actual = build_shearlet_bank((2, 2), (1,)).basis[1, 3, 1, 1]
        expected = torch.tensor(
            1j * math.sqrt(2) / (2 * (math.sqrt(2) + 1)), dtype=torch.complex64
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    def test_single_frequency_band_has_zero_radial_slope(self):
        """This test aims to verify that build_shearlet_bank handles zero radial variance.

        Test ID: Q03j
        Given: The negative seam on a 2 by 2 grid with only one nonzero sampled frequency.
        When: Inspect its radial basis term.
        Expect: Zeros at every frequency.
        Why: The 1e-6 denominator regularizer must prevent division by zero without inventing variation.
        """
        term = build_shearlet_bank((2, 2), (1,)).basis[1, 1]
        torch.testing.assert_close(term, torch.zeros_like(term), rtol=0, atol=0)

    def test_single_frequency_band_has_zero_angular_slope(self):
        """This test aims to verify that build_shearlet_bank handles zero angular variance.

        Test ID: Q03k
        Given: The negative seam on a 2 by 2 grid with only one sampled direction.
        When: Inspect its angular basis term.
        Expect: Zeros at every frequency.
        Why: A single direction has no angular offset from its own center.
        """
        term = build_shearlet_bank((2, 2), (1,)).basis[1, 2]
        torch.testing.assert_close(term, torch.zeros_like(term), rtol=0, atol=0)

    def test_first_three_basis_terms_are_real(self):
        """This test aims to verify that build_shearlet_bank keeps its first three basis terms real.

        Test ID: Q03l
        Given: A 9 by 12 bank with shears=(1,2).
        When: Inspect imaginary parts of the constant, radial and angular terms.
        Expect: Exact zeros.
        Why: Their learned real matrices must contribute only to the real multiplier component.
        """
        imaginary = build_shearlet_bank((9, 12), (1, 2)).basis[:, :3].imag
        torch.testing.assert_close(
            imaginary, torch.zeros_like(imaginary), rtol=0, atol=0
        )

    def test_fourth_basis_term_is_imaginary(self):
        """This test aims to verify that build_shearlet_bank keeps its fourth basis term imaginary.

        Test ID: Q03m
        Given: A 9 by 12 bank with shears=(1,2).
        When: Inspect the real part of its directional term.
        Expect: Exact zeros.
        Why: This term supplies the imaginary, directional contribution rather than another real slope.
        """
        real = build_shearlet_bank((9, 12), (1, 2)).basis[:, 3].real
        torch.testing.assert_close(real, torch.zeros_like(real), rtol=0, atol=0)

    def test_angular_offsets_wrap_opposite_directions_together(self):
        """This test aims to verify that build_shearlet_bank treats opposite vertical frequencies as one orientation.

        Test ID: Q03n
        Given: A fullband 8 by 1 grid with positive and negative vertical modes.
        When: Inspect the angular basis at every nonzero frequency.
        Expect: Zero offsets within 5e-7, although their ordinary angles differ by pi.
        Why: Shearlet orientation is defined modulo pi; unwrapped offsets would create a false angular slope.
        """
        angular = build_shearlet_bank((8, 1), ()).basis[0, 2, 1:, 0]
        torch.testing.assert_close(
            angular, torch.zeros_like(angular), rtol=0, atol=5e-7
        )

    def test_small_grid_default_schedule_is_explicit(self):
        """This test aims to verify that build_shearlet_bank selects the documented small-grid schedule.

        Test ID: Q04a
        Given: A rectangular 3 by 128 grid and shears=None.
        When: Compare the result with explicit shears=(1,1,2,2,4,4).
        Expect: Exact windows, basis and candidate IDs.
        Why: Default experiments must have a reproducible directional schedule at the threshold.
        """
        automatic = build_shearlet_bank((3, 128))
        explicit = build_shearlet_bank((3, 128), (1, 1, 2, 2, 4, 4))
        for actual, expected in zip(automatic, explicit):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_large_grid_default_uses_the_largest_axis(self):
        """This test aims to verify that build_shearlet_bank selects the extra level above 128 samples.

        Test ID: Q04b
        Given: Rectangular grids (3,129) and (129,3).
        When: Compare default banks with explicit shears=(1,1,2,2,4,4,8).
        Expect: Exact windows, basis and candidate IDs for both orientations.
        Why: A rectangular grid must not pick a schedule using only one arbitrarily chosen axis.
        """
        for size in ((3, 129), (129, 3)):
            with self.subTest(size=size):
                automatic = build_shearlet_bank(size)
                explicit = build_shearlet_bank(size, (1, 1, 2, 2, 4, 4, 8))
                for actual, expected in zip(automatic, explicit):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cpu_dtype_is_independent_of_torch_defaults(self):
        """This test aims to verify that build_shearlet_bank chooses explicit CPU storage and precision.

        Test ID: Q04c
        Given: Global float64 default dtype and a meta default-device context.
        When: Build an 8 by 8 bank.
        Expect: CPU float32 windows, complex64 basis and int64 indices.
        Why: Global model settings must not silently alter fixed scientific construction.
        """
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with torch.device("meta"):
                bank = build_shearlet_bank((8, 8), (1,))
        finally:
            torch.set_default_dtype(previous)
        for tensor, dtype in zip(bank, (torch.float32, torch.complex64, torch.int64)):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, dtype)

    def test_bank_does_not_require_gradients(self):
        """This test aims to verify that build_shearlet_bank returns parameter-free tensors.

        Test ID: Q04d
        Given: Gradient recording enabled during construction.
        When: Build a 5 by 7 bank.
        Expect: No returned tensor requires gradients or has a grad_fn.
        Why: Learning belongs to the channel-mixing matrices, not to these fixed basis values.
        """
        with torch.enable_grad():
            bank = build_shearlet_bank((5, 7), (1, 2))
        for tensor in bank:
            self.assertFalse(tensor.requires_grad)
            self.assertIsNone(tensor.grad_fn)

    def test_bank_does_not_consume_random_state(self):
        """This test aims to verify that build_shearlet_bank leaves the global Torch RNG untouched.

        Test ID: Q04e
        Given: A snapshot of the CPU Torch RNG state.
        When: Build a 5 by 7 bank.
        Expect: The RNG state is byte-for-byte unchanged.
        Why: Adding fixed windows must not shift later model parameter initialization.
        """
        before = torch.random.get_rng_state()
        build_shearlet_bank((5, 7), (1, 2))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_repeated_construction_is_exactly_deterministic(self):
        """This test aims to verify that build_shearlet_bank repeats the same numerical construction.

        Test ID: Q04f
        Given: The same size (5,7) and shear schedule (1,2).
        When: Construct the bank twice in the same environment.
        Expect: Exact equality of windows, basis and original candidate IDs.
        Why: Parameter initialization should receive a reproducible fixed basis.
        """
        first = build_shearlet_bank((5, 7), (1, 2))
        second = build_shearlet_bank((5, 7), (1, 2))
        for actual, expected in zip(first, second):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_calls_return_independent_writable_storage(self):
        """This test aims to verify that build_shearlet_bank gives each caller its own tensor storage.

        Test ID: Q04g
        Given: Two banks built with the same size and schedule.
        When: Fill all tensors in the first result with minus one.
        Expect: Every tensor in the second result retains its saved values.
        Why: A caller modifying a bank must not corrupt another model through a shared cache.
        """
        first = build_shearlet_bank((5, 7), (1, 2))
        second = build_shearlet_bank((5, 7), (1, 2))
        expected = [tensor.clone() for tensor in second]
        for tensor in first:
            tensor.fill_(-1)
        for actual, saved in zip(second, expected):
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)

    def test_input_lists_are_not_modified(self):
        """This test aims to verify that build_shearlet_bank preserves caller configuration lists.

        Test ID: Q04h
        Given: Mutable size=[5,7] and shears=[1,2].
        When: Build a bank.
        Expect: Both input lists retain their original contents.
        Why: Numerical construction must not rewrite a configuration used by other code.
        """
        size = [5, 7]
        shears = [1, 2]
        build_shearlet_bank(size, shears)
        self.assertEqual(size, [5, 7])
        self.assertEqual(shears, [1, 2])

    def test_later_input_edits_do_not_change_the_bank(self):
        """This test aims to verify that build_shearlet_bank does not retain mutable configuration state.

        Test ID: Q04i
        Given: A bank built from size=[5,7] and shears=[1,2].
        When: Replace both input lists with different values after construction.
        Expect: The bank's windows, basis and candidate IDs retain their saved values.
        Why: A caller's later configuration edits must not alter an existing model basis.
        """
        size = [5, 7]
        shears = [1, 2]
        bank = build_shearlet_bank(size, shears)
        expected = [tensor.clone() for tensor in bank]
        size[:] = [9, 11]
        shears[:] = [4]
        for actual, saved in zip(bank, expected):
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
