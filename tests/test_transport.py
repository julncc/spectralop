"""Verify periodic interpolation and displacement composition independently."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.layers.transport import (
    compose_displacements,
    exp_velocity,
    identity_grid,
    periodic_sample,
)


def field(shape=(2, 3, 5, 6), dtype=torch.float64):
    """Create bounded, distinct values for every batch, channel and grid point."""
    return torch.sin(torch.arange(math.prod(shape), dtype=dtype) / 7).reshape(shape)


def pixel_grid(size=(5, 6), *, batch=2, dx=0.0, dy=0.0, dtype=torch.float64):
    """Independently convert shifted pixel indices into coordinates on [-1,1)^2."""
    height, width = size
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=dtype),
        torch.arange(width, dtype=dtype),
        indexing="ij",
    )
    grid = torch.stack(
        (2 * (columns + dx) / width - 1, 2 * (rows + dy) / height - 1), -1
    )
    return grid[None].repeat(batch, 1, 1, 1)


def constant_query(size, *, x, y, batch=1, dtype=torch.float64):
    """Ask for one pixel location at every output point."""
    height, width = size
    query = torch.empty(batch, height, width, 2, dtype=dtype)
    query[..., 0] = 2 * x / width - 1
    query[..., 1] = 2 * y / height - 1
    return query


def invalid_field_calls(value):
    """Exercise the common field contract through each public entry point."""
    displacement = torch.zeros(2, 2, 5, 6, dtype=torch.float64)
    grid = pixel_grid()
    return (
        ("identity_grid", lambda: identity_grid(value)),
        ("periodic_sample", lambda: periodic_sample(value, grid)),
        ("compose outer", lambda: compose_displacements(value, displacement)),
        ("compose inner", lambda: compose_displacements(displacement, value)),
        ("exp_velocity", lambda: exp_velocity(value)),
    )


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)


class SamplingTests(TransportTests):
    def test_identity_grid_orders_normalized_coordinates_as_x_then_y(self):
        """This test aims to verify that identity_grid maps array columns to x and rows to y.

        Test ID: T01a
        Given: A two-batch, three-channel field with height four and width six.
        When: Construct its identity grid.
        Expect: Shape (2,4,6,2), x values (-1,-2/3,-1/3,0,1/3,2/3) and y values (-1,-1/2,0,1/2).
        Why: Each axis samples the fixed period [-1,1) once, without storing its duplicate endpoint.
        """
        values = field((2, 3, 4, 6))
        actual = identity_grid(values)
        self.assertEqual(tuple(actual.shape), (2, 4, 6, 2))
        x = torch.tensor([-1.0, -2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3], dtype=torch.float64)
        y = torch.tensor([-1.0, -0.5, 0.0, 0.5], dtype=torch.float64)
        torch.testing.assert_close(
            actual[..., 0], x.expand(2, 4, 6), rtol=0, atol=3e-16
        )
        torch.testing.assert_close(
            actual[..., 1], y[None, :, None].expand(2, 4, 6), rtol=0, atol=3e-16
        )

    def test_identity_grid_preserves_input_precision_and_device(self):
        """This test aims to verify that identity_grid uses its field's dtype and device.

        Test ID: T01b
        Given: CPU fields supplied separately in float32 and float64.
        When: Construct the identity grid for each field.
        Expect: Its dtype and device equal those of the corresponding field.
        Why: Coordinate construction must not silently reduce precision or move data.
        """
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                values = field(dtype=dtype)
                grid = identity_grid(values)
                self.assertEqual(grid.dtype, dtype)
                self.assertEqual(grid.device, values.device)

    def test_sampling_identity_reconstructs_every_batch_and_channel(self):
        """This test aims to verify that periodic_sample preserves a field at its original pixel coordinates.

        Test ID: T01c
        Given: Distinct values across two batches and three channels on grids (5,6), (2,2), (2,3) and (3,2).
        When: Sample an independently constructed identity grid with each interpolation mode and precision.
        Expect: The original field is recovered within 2e-5 for float32 or 3e-14 for float64.
        Why: Identity transport must preserve all channels and handle the minimum supported padding sizes.
        """
        for dtype in (torch.float32, torch.float64):
            for mode in ("bilinear", "bicubic"):
                for size in ((5, 6), (2, 2), (2, 3), (3, 2)):
                    with self.subTest(dtype=dtype, mode=mode, size=size):
                        values = field((2, 3, *size), dtype=dtype)
                        grid = pixel_grid(size, dtype=dtype)
                        tolerance = 2e-5 if dtype == torch.float32 else 3e-14
                        torch.testing.assert_close(
                            periodic_sample(values, grid, mode=mode),
                            values,
                            rtol=0,
                            atol=tolerance,
                        )

    def test_integer_queries_have_the_correct_shift_sign_and_wrap(self):
        """This test aims to verify that periodic_sample performs signed periodic integer gathers.

        Test ID: T01d
        Given: A 5 by 6 field queried at offsets (dx=2,dy=-1) and (dx=-9,dy=11).
        When: Sample with bilinear and bicubic interpolation.
        Expect: The answer equals a tensor roll by (-dy,-dx), including shifts beyond a full period.
        Why: A positive sampling displacement moves visible data in the opposite direction and must wrap at seams.
        """
        values = field()
        for dx, dy in ((2, -1), (-9, 11)):
            for mode in ("bilinear", "bicubic"):
                with self.subTest(dx=dx, dy=dy, mode=mode):
                    grid = pixel_grid(dx=dx, dy=dy)
                    expected = torch.roll(values, shifts=(-dy, -dx), dims=(-2, -1))
                    torch.testing.assert_close(
                        periodic_sample(values, grid, mode=mode),
                        expected,
                        rtol=0,
                        atol=5e-14,
                    )

    def test_bilinear_corner_query_uses_four_periodic_neighbors(self):
        """This test aims to verify that periodic_sample interpolates across both periodic seams bilinearly.

        Test ID: T01e
        Given: A 4 by 5 field and a query at pixel coordinates x=-0.25, y=-0.5.
        When: Sample every output point at that location with bilinear interpolation.
        Expect: The value is (f[-1,-1]+3*f[-1,0]+f[0,-1]+3*f[0,0])/8 everywhere.
        Why: Correct interpolation requires opposite-edge values and the correct fractional corner weights.
        """
        values = field((1, 1, 4, 5))
        grid = constant_query((4, 5), x=-0.25, y=-0.5)
        expected = (
            values[0, 0, -1, -1]
            + 3 * values[0, 0, -1, 0]
            + values[0, 0, 0, -1]
            + 3 * values[0, 0, 0, 0]
        ) / 8
        torch.testing.assert_close(
            periodic_sample(values, grid),
            expected.expand_as(values),
            rtol=0,
            atol=2e-14,
        )

    def test_bicubic_corner_query_matches_the_independent_cubic_stencil(self):
        """This test aims to verify that periodic_sample uses the declared bicubic kernel across both seams.

        Test ID: T01f
        Given: A 5 by 6 field queried halfway between its last and first pixels on both axes.
        When: Sample with bicubic interpolation.
        Expect: The tensor-product stencil uses weights (-3,19,19,-3)/32 on indices (-2,-1,0,1).
        Why: These analytical half-cell weights distinguish the cubic kernel from bilinear interpolation or broken padding.
        """
        values = field((1, 1, 5, 6))
        weights = torch.tensor([-3.0, 19.0, 19.0, -3.0], dtype=torch.float64) / 32
        expected = torch.zeros((), dtype=torch.float64)
        for row, wy in zip((-2, -1, 0, 1), weights):
            for column, wx in zip((-2, -1, 0, 1), weights):
                expected = expected + wy * wx * values[0, 0, row, column]
        grid = constant_query((5, 6), x=-0.5, y=-0.5)
        torch.testing.assert_close(
            periodic_sample(values, grid, mode="bicubic"),
            expected.expand_as(values),
            rtol=0,
            atol=3e-14,
        )

    def test_adding_whole_coordinate_periods_does_not_change_the_sample(self):
        """This test aims to verify that periodic_sample has coordinate period two at every grid resolution.

        Test ID: T01g
        Given: Fractional queries on 5 by 6 and 8 by 10 grids, shifted by +2 or -2 along either coordinate axis.
        When: Compare the shifted and original queries with each interpolation mode.
        Expect: Predictions agree within 4e-14 for every sign, axis and resolution.
        Why: Refining the grid must not change the physical period represented by a coordinate displacement.
        """
        for size in ((5, 6), (8, 10)):
            values = field((2, 3, *size))
            grid = pixel_grid(size, dx=0.31, dy=0.27)
            for axis in (0, 1):
                for period in (-2.0, 2.0):
                    shifted = grid.clone()
                    shifted[..., axis] += period
                    for mode in ("bilinear", "bicubic"):
                        with self.subTest(
                            size=size, axis=axis, period=period, mode=mode
                        ):
                            torch.testing.assert_close(
                                periodic_sample(values, shifted, mode=mode),
                                periodic_sample(values, grid, mode=mode),
                                rtol=0,
                                atol=4e-14,
                            )

    def check_sinusoid_refinement(self, mode):
        """Check one fixed quarter-domain translation on two independently sampled grids."""
        errors = []
        for size in (10, 30):
            x = -1 + 2 * torch.arange(size, dtype=torch.float64) / size
            values = torch.sin(math.pi * x)[None, None, None].expand(1, 1, size, size)
            expected = torch.cos(math.pi * x)[None, None, None].expand_as(values)
            grid = pixel_grid((size, size), batch=1, dx=size / 4)
            errors.append(
                float((periodic_sample(values, grid, mode=mode) - expected).abs().max())
            )
        self.assertGreater(errors[0], 1e-5)
        self.assertLess(errors[1], errors[0])

    def test_bilinear_sampling_approaches_the_analytic_translation_under_refinement(
        self,
    ):
        """This test aims to verify that bilinear periodic_sample approaches an analytic translated sinusoid under refinement.

        Test ID: T01h
        Given: sin(pi*x) on [-1,1) grids with widths 10 and 30.
        When: Sample 0.5 coordinate units to the right, at shifts of 2.5 and 7.5 pixels.
        Expect: Maximum error against cos(pi*x) is smaller on the finer grid.
        Why: Correct seam values alone do not establish useful interpolation accuracy between grid points.
        """
        self.check_sinusoid_refinement("bilinear")

    def test_omitted_sampling_mode_means_bilinear(self):
        """This test aims to verify that periodic_sample defaults to bilinear interpolation.

        Test ID: T01i
        Given: A fixed field and fractional query grid.
        When: Compare sampling with no mode argument and with mode="bilinear".
        Expect: Both results are exactly equal.
        Why: Map composition relies on the documented default interpolation policy.
        """
        values, grid = field(), pixel_grid(dx=0.3, dy=0.2)
        torch.testing.assert_close(
            periodic_sample(values, grid),
            periodic_sample(values, grid, mode="bilinear"),
            rtol=0,
            atol=0,
        )

    def test_bicubic_sampling_approaches_the_analytic_translation_under_refinement(
        self,
    ):
        """This test aims to verify that bicubic periodic_sample approaches an analytic translated sinusoid under refinement.

        Test ID: T01j
        Given: sin(pi*x) on [-1,1) grids with widths 10 and 30.
        When: Sample 0.5 coordinate units to the right, at shifts of 2.5 and 7.5 pixels.
        Expect: Maximum error against cos(pi*x) is smaller on the finer grid.
        Why: The declared cubic kernel needs an accuracy check without assuming it exactly reproduces every cubic polynomial.
        """
        self.check_sinusoid_refinement("bicubic")

    def test_positive_and_negative_endpoints_sample_the_same_first_pixel(self):
        """This test aims to verify that periodic_sample identifies coordinates +1 and -1 on the fixed torus.

        Test ID: T01k
        Given: 5 by 6 and 8 by 10 fields queried with either x or y fixed at +1 or -1.
        When: Sample with bilinear and bicubic interpolation.
        Expect: Both endpoints return the first column for x or the first row for y.
        Why: The right endpoint is the periodic copy of the first pixel, rather than the last stored pixel.
        """
        for size in ((5, 6), (8, 10)):
            values = field((2, 3, *size))
            for axis in (0, 1):
                expected = values[..., :1] if axis == 0 else values[..., :1, :]
                expected = expected.expand_as(values)
                for endpoint in (-1.0, 1.0):
                    grid = pixel_grid(size)
                    grid[..., axis] = endpoint
                    for mode in ("bilinear", "bicubic"):
                        with self.subTest(
                            size=size, axis=axis, endpoint=endpoint, mode=mode
                        ):
                            torch.testing.assert_close(
                                periodic_sample(values, grid, mode=mode),
                                expected,
                                rtol=0,
                                atol=3e-14,
                            )


class CompositionTests(TransportTests):
    def test_noncommuting_maps_apply_the_outer_map_after_the_inner_map(self):
        """This test aims to verify that compose_displacements applies its maps in the declared order.

        Test ID: T02a
        Given: An outer x displacement that varies by row and an inner translation of one row in y.
        When: Compose outer after inner on a 6 by 8 grid.
        Expect: The x profile shifts by one sampled row and the y displacement remains one row.
        Why: These maps do not commute, so simple addition or reversing the composition produces a different answer.
        """
        height, width = 6, 8
        rows = torch.arange(height, dtype=torch.float64)
        profile = 0.2 * torch.sin(2 * math.pi * rows / height)
        outer = torch.zeros(1, 2, height, width, dtype=torch.float64)
        outer[:, 0] = profile[:, None]
        inner = torch.zeros_like(outer)
        inner[:, 1] = 2 / height
        expected = inner.clone()
        expected[:, 0] = torch.roll(profile, -1)[:, None]
        self.assertGreater(float((expected - (outer + inner)).abs().max()), 0.1)
        torch.testing.assert_close(
            compose_displacements(outer, inner), expected, rtol=0, atol=2e-14
        )

    def test_zero_displacement_is_the_composition_identity(self):
        """This test aims to verify that compose_displacements treats a zero map as the identity on either side.

        Test ID: T02b
        Given: A nonconstant two-component displacement and a zero displacement with the same shape.
        When: Compose them in either order.
        Expect: Both results equal the nonconstant displacement within floating-point interpolation tolerance.
        Why: Displacements encode identity as zero, rather than as the coordinate grid itself.
        """
        displacement = 0.2 * field((2, 2, 5, 6))
        zero = torch.zeros_like(displacement)
        torch.testing.assert_close(
            compose_displacements(displacement, zero), displacement, rtol=0, atol=2e-14
        )
        torch.testing.assert_close(
            compose_displacements(zero, displacement), displacement, rtol=0, atol=2e-14
        )

    def test_zero_velocity_has_zero_time_one_displacement(self):
        """This test aims to verify that exp_velocity maps a zero velocity to the identity displacement.

        Test ID: T02c
        Given: Zero velocities in float32 and float64 and squaring counts zero, one and seven.
        When: Exponentiate each velocity.
        Expect: Every displacement element is exactly zero with the original dtype.
        Why: An initialized zero warp must not move the field.
        """
        for dtype in (torch.float32, torch.float64):
            for steps in (0, 1, 7):
                with self.subTest(dtype=dtype, steps=steps):
                    velocity = torch.zeros(2, 2, 5, 6, dtype=dtype)
                    torch.testing.assert_close(
                        exp_velocity(velocity, steps=steps), velocity, rtol=0, atol=0
                    )

    def test_constant_velocity_integrates_to_its_exact_translation(self):
        """This test aims to verify that exp_velocity integrates a constant velocity for one unit of time.

        Test ID: T02d
        Given: The constant normalized velocity (0.3,-0.4) in float32 and float64.
        When: Exponentiate it with zero, one, four or seven squaring steps.
        Expect: The displacement equals the original velocity within dtype roundoff.
        Why: Scaling by 2**steps must be exactly undone by the repeated time-doubling compositions.
        """
        for dtype in (torch.float32, torch.float64):
            for steps in (0, 1, 4, 7):
                with self.subTest(dtype=dtype, steps=steps):
                    velocity = torch.tensor([0.3, -0.4], dtype=dtype)[
                        None, :, None, None
                    ].expand(2, 2, 5, 6)
                    tolerance = 2e-6 if dtype == torch.float32 else 2e-14
                    torch.testing.assert_close(
                        exp_velocity(velocity, steps=steps),
                        velocity,
                        rtol=0,
                        atol=tolerance,
                    )

    def test_stationary_shear_has_its_exact_time_one_displacement(self):
        """This test aims to verify that exp_velocity preserves an analytically solvable nonconstant shear flow.

        Test ID: T02e
        Given: Row r has velocity v_x=0.2*sin(2*pi*r/6), v_y=0 on a 6 by 8 grid.
        When: Exponentiate it with five squaring steps.
        Expect: Its displacement equals the supplied velocity within 3e-14 absolute tolerance.
        Why: Each trajectory keeps its y coordinate, so its x velocity stays constant throughout the unit interval.
        """
        velocity = torch.zeros(1, 2, 6, 8, dtype=torch.float64)
        rows = torch.arange(6, dtype=torch.float64)
        velocity[:, 0] = (0.2 * torch.sin(2 * math.pi * rows / 6))[:, None]
        torch.testing.assert_close(
            exp_velocity(velocity, steps=5), velocity, rtol=0, atol=3e-14
        )

    def test_zero_squaring_steps_returns_the_initial_euler_displacement(self):
        """This test aims to verify that exp_velocity with steps=0 returns its initial unit-time Euler displacement.

        Test ID: T02f
        Given: A nonconstant two-component velocity and steps=0.
        When: Exponentiate the velocity.
        Expect: The result equals the input values exactly.
        Why: Zero squaring steps must not secretly apply interpolation or another integration rule.
        """
        velocity = 0.1 * field((2, 2, 5, 6))
        torch.testing.assert_close(
            exp_velocity(velocity, steps=0), velocity, rtol=0, atol=0
        )

    def test_exponentiated_translation_has_the_same_physical_meaning_at_two_resolutions(
        self,
    ):
        """This test aims to verify that exp_velocity and periodic_sample share a fixed coordinate domain across resolutions.

        Test ID: T02g
        Given: The field sin(pi*x)+0.3*cos(pi*y) on [-1,1)^2, sampled at 8 by 12 and 16 by 24 points.
        When: Exponentiate velocity (0.5,-0.5) for unit time and sample the resulting map.
        Expect: Both sampled fields equal cos(pi*x)+0.3*sin(pi*y) within 1e-13 absolute tolerance.
        Why: A learned coordinate velocity must represent the same physical displacement when the grid is refined.
        """
        for height, width in ((8, 12), (16, 24)):
            x = -1 + 2 * torch.arange(width, dtype=torch.float64) / width
            y = -1 + 2 * torch.arange(height, dtype=torch.float64) / height
            values = (
                torch.sin(math.pi * x)[None, :] + 0.3 * torch.cos(math.pi * y)[:, None]
            )[None, None]
            expected = (
                torch.cos(math.pi * x)[None, :] + 0.3 * torch.sin(math.pi * y)[:, None]
            )[None, None]
            velocity = torch.empty(1, 2, height, width, dtype=torch.float64)
            velocity[:, 0], velocity[:, 1] = 0.5, -0.5
            displacement = exp_velocity(velocity, steps=4)
            grid = identity_grid(values) + displacement.permute(0, 2, 3, 1)
            for mode in ("bilinear", "bicubic"):
                with self.subTest(size=(height, width), mode=mode):
                    torch.testing.assert_close(
                        periodic_sample(values, grid, mode=mode),
                        expected,
                        rtol=0,
                        atol=1e-13,
                    )


class ValidationTests(TransportTests):
    def test_field_arguments_must_be_tensors(self):
        """This test aims to verify that all transport entry points reject non-tensor fields.

        Test ID: T03a
        Given: A Python list supplied as a field or displacement argument.
        When: Call identity_grid, periodic_sample, compose_displacements or exp_velocity.
        Expect: TypeError reports that the field argument must be a tensor.
        Why: The helpers must not silently choose a tensor dtype or device for callers.
        """
        for name, call in invalid_field_calls([[1.0]]):
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, "tensor"):
                    call()

    def test_fields_must_have_four_axes(self):
        """This test aims to verify that all transport entry points require BCHW fields.

        Test ID: T03b
        Given: A two-dimensional matrix or a tensor with five dimensions.
        When: Supply it as a field argument to each transport helper.
        Expect: ValueError identifies the required four-axis shape.
        Why: Batch, channel and spatial axes must not be guessed from an ambiguous input.
        """
        for shape in ((5, 6), (1, 2, 2, 5, 6)):
            for name, call in invalid_field_calls(
                torch.zeros(shape, dtype=torch.float64)
            ):
                with self.subTest(shape=shape, function=name):
                    with self.assertRaisesRegex(ValueError, "shape|BCHW|four"):
                        call()

    def test_fields_must_have_nonempty_dimensions(self):
        """This test aims to verify that transport helpers reject empty field dimensions.

        Test ID: T03c
        Given: A BCHW tensor with each of its four dimensions separately replaced by zero.
        When: Supply it to each transport entry point.
        Expect: ValueError identifies an empty dimension or the minimum spatial size.
        Why: Empty tensors cannot define a sampled periodic field or a valid transport batch.
        """
        for axis in range(4):
            shape = [2, 2, 5, 6]
            shape[axis] = 0
            for name, call in invalid_field_calls(
                torch.zeros(shape, dtype=torch.float64)
            ):
                with self.subTest(axis=axis, function=name):
                    with self.assertRaises(ValueError):
                        call()

    def test_spatial_dimensions_must_be_at_least_two(self):
        """This test aims to verify that transport helpers reject singleton spatial axes.

        Test ID: T03d
        Given: A field with height one or width one.
        When: Call each transport entry point.
        Expect: ValueError reports the minimum spatial size.
        Why: The supported circular bicubic padding needs two samples on each spatial axis.
        """
        for shape in ((2, 2, 1, 6), (2, 2, 5, 1)):
            for name, call in invalid_field_calls(
                torch.zeros(shape, dtype=torch.float64)
            ):
                with self.subTest(shape=shape, function=name):
                    with self.assertRaisesRegex(ValueError, "two|2|least|spatial"):
                        call()

    def test_fields_require_float32_or_float64(self):
        """This test aims to verify that transport helpers reject unverified field dtypes.

        Test ID: T03e
        Given: Integer, float16, bfloat16 and complex64 fields.
        When: Supply them to each transport entry point.
        Expect: TypeError identifies the allowed float32 or float64 dtypes.
        Why: Interpolation and coordinate arithmetic require an explicitly supported real precision.
        """
        for dtype in (torch.int64, torch.float16, torch.bfloat16, torch.complex64):
            for name, call in invalid_field_calls(torch.zeros(2, 2, 5, 6, dtype=dtype)):
                with self.subTest(dtype=dtype, function=name):
                    with self.assertRaisesRegex(TypeError, "float32|float64"):
                        call()

    def test_fields_must_be_finite(self):
        """This test aims to verify that transport helpers reject nonfinite field values.

        Test ID: T03f
        Given: A field containing NaN, positive infinity or negative infinity at one point.
        When: Supply it to each transport entry point.
        Expect: ValueError identifies nonfinite values.
        Why: Invalid values must not silently contaminate composed maps or sampled fields.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            values = torch.zeros(2, 2, 5, 6, dtype=torch.float64)
            values[0, 0, 0, 0] = value
            for name, call in invalid_field_calls(values):
                with self.subTest(value=value, function=name):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        call()

    def test_displacements_require_exactly_two_components(self):
        """This test aims to verify that displacement operations require x and y channels only.

        Test ID: T03g
        Given: A displacement or velocity with one or three channels.
        When: Compose it on either side or call exp_velocity.
        Expect: ValueError identifies the two-component channel requirement.
        Why: A transport vector must have one x component and one y component.
        """
        valid = torch.zeros(2, 2, 5, 6, dtype=torch.float64)
        for channels in (1, 3):
            invalid = torch.zeros(2, channels, 5, 6, dtype=torch.float64)
            calls = (
                lambda: compose_displacements(invalid, valid),
                lambda: compose_displacements(valid, invalid),
                lambda: exp_velocity(invalid),
            )
            for index, call in enumerate(calls):
                with self.subTest(channels=channels, operation=index):
                    with self.assertRaisesRegex(ValueError, "channel|component|two|2"):
                        call()

    def test_sampling_grid_must_be_a_tensor(self):
        """This test aims to verify that periodic_sample rejects non-tensor query grids.

        Test ID: T03h
        Given: A valid field and a nested Python list in place of its query grid.
        When: Sample the field.
        Expect: TypeError identifies the grid tensor requirement.
        Why: Grid conversion must not silently select coordinate precision or device placement.
        """
        with self.assertRaisesRegex(TypeError, "grid|tensor"):
            periodic_sample(field(), [[0.0, 0.0]])

    def test_sampling_grid_shape_must_match_the_field(self):
        """This test aims to verify that periodic_sample requires one x,y query per field output location.

        Test ID: T03i
        Given: Query grids with a wrong batch count, height, width, component count or rank.
        When: Sample a two-batch 5 by 6 field.
        Expect: ValueError identifies the grid shape mismatch.
        Why: This fixed-grid API must not silently broadcast batches or change spatial resolution.
        """
        for shape in (
            (1, 5, 6, 2),
            (2, 4, 6, 2),
            (2, 5, 7, 2),
            (2, 5, 6, 3),
            (5, 6, 2),
        ):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "grid|shape"):
                    periodic_sample(field(), torch.zeros(shape, dtype=torch.float64))

    def test_sampling_grid_dtype_must_match_the_field(self):
        """This test aims to verify that periodic_sample rejects mixed coordinate and field precisions.

        Test ID: T03j
        Given: A float64 field and a float32 grid of the correct shape.
        When: Sample the field.
        Expect: TypeError identifies the dtype mismatch.
        Why: Silent coordinate casting can change interpolation locations and gradients.
        """
        with self.assertRaisesRegex(TypeError, "dtype|precision"):
            periodic_sample(field(), pixel_grid(dtype=torch.float32))

    def test_sampling_grid_must_be_finite(self):
        """This test aims to verify that periodic_sample refuses nonfinite query coordinates.

        Test ID: T03k
        Given: A grid containing NaN or either infinity in one coordinate.
        When: Sample a finite field.
        Expect: ValueError identifies nonfinite grid values.
        Why: Invalid coordinates must not be interpreted as an ordinary pixel or boundary value.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            grid = pixel_grid()
            grid[0, 0, 0, 0] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    periodic_sample(field(), grid)

    def test_sampling_mode_must_be_a_string(self):
        """This test aims to verify that periodic_sample rejects non-string interpolation modes.

        Test ID: T03l
        Given: mode supplied as None, True or an integer.
        When: Sample a valid field and grid.
        Expect: TypeError identifies mode.
        Why: The interpolation policy must be an explicit supported name.
        """
        for mode in (None, True, 1):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(TypeError, "mode"):
                    periodic_sample(field(), pixel_grid(), mode=mode)

    def test_sampling_mode_must_be_bilinear_or_bicubic(self):
        """This test aims to verify that periodic_sample rejects interpolation modes outside its contract.

        Test ID: T03m
        Given: mode="nearest", "linear" or "BICUBIC".
        When: Sample a valid field and grid.
        Expect: ValueError identifies mode.
        Why: Unsupported names must not fall back silently to another numerical method.
        """
        for mode in ("nearest", "linear", "BICUBIC"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "mode"):
                    periodic_sample(field(), pixel_grid(), mode=mode)

    def test_composed_displacements_must_have_matching_shapes(self):
        """This test aims to verify that compose_displacements rejects different batch or grid dimensions.

        Test ID: T03n
        Given: An outer displacement shaped (2,2,5,6) and an inner displacement with a different batch, height or width.
        When: Compose them.
        Expect: ValueError identifies the shape mismatch.
        Why: Map composition requires both displacement fields on the same sampled domain.
        """
        outer = field((2, 2, 5, 6))
        for shape in ((1, 2, 5, 6), (2, 2, 4, 6), (2, 2, 5, 7)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "shape|match"):
                    compose_displacements(outer, field(shape))

    def test_composed_displacements_must_have_matching_dtypes(self):
        """This test aims to verify that compose_displacements refuses mixed displacement precisions.

        Test ID: T03o
        Given: Matching float32 and float64 displacement arrays.
        When: Compose them.
        Expect: TypeError identifies the dtype mismatch.
        Why: Implicit promotion would hide a precision change in the learned map.
        """
        with self.assertRaisesRegex(TypeError, "dtype|precision"):
            compose_displacements(
                field((2, 2, 5, 6), torch.float32), field((2, 2, 5, 6))
            )

    def test_squaring_count_requires_a_python_integer(self):
        """This test aims to verify that exp_velocity rejects noninteger squaring counts.

        Test ID: T03p
        Given: steps supplied as True, 2.0, "2" or None.
        When: Exponentiate a valid velocity.
        Expect: TypeError identifies steps.
        Why: An integration-work count must not depend on implicit conversion.
        """
        for steps in (True, 2.0, "2", None):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(TypeError, "steps"):
                    exp_velocity(field((2, 2, 5, 6)), steps=steps)

    def test_squaring_count_cannot_be_negative(self):
        """This test aims to verify that exp_velocity refuses negative squaring counts.

        Test ID: T03q
        Given: steps=-1 or steps=-5.
        When: Exponentiate a valid velocity.
        Expect: ValueError identifies steps.
        Why: A negative count has no meaning in the scaling-and-squaring algorithm.
        """
        for steps in (-1, -5):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(ValueError, "steps"):
                    exp_velocity(field((2, 2, 5, 6)), steps=steps)

    def test_squaring_count_respects_the_dtype_representability_limit(self):
        """This test aims to verify that exp_velocity rejects a scaling factor below the dtype's normal range.

        Test ID: T03r
        Given: A float32 velocity with steps=127 or a float64 velocity with steps=1023.
        When: Request exponentiation.
        Expect: ValueError identifies the allowed squaring count before interpolation begins.
        Why: Excessive scaling can erase velocity values through underflow and needlessly extend the loop.
        """
        for dtype, steps in ((torch.float32, 127), (torch.float64, 1023)):
            with self.subTest(dtype=dtype, steps=steps):
                with self.assertRaisesRegex(ValueError, "steps"):
                    exp_velocity(field((1, 2, 2, 2), dtype), steps=steps)

    def test_sampling_grid_and_field_must_share_a_device(self):
        """This test aims to verify that periodic_sample rejects a grid on a different device before reading its values.

        Test ID: T03s
        Given: A CPU field and a matching float64 grid on the shape-only meta device.
        When: Sample the field.
        Expect: ValueError identifies the device mismatch.
        Why: A learned map and its field must move together; this check does not require a physical accelerator.
        """
        grid = torch.empty(2, 5, 6, 2, dtype=torch.float64, device="meta")
        with self.assertRaisesRegex(ValueError, "device"):
            periodic_sample(field(), grid)

    def test_composed_displacements_must_share_a_device(self):
        """This test aims to verify that compose_displacements rejects maps on different devices before inspecting their values.

        Test ID: T03t
        Given: Matching float64 outer and inner arrays on CPU and the shape-only meta device.
        When: Compose the maps.
        Expect: ValueError identifies the device mismatch.
        Why: Cross-device composition is not part of this numerical API.
        """
        inner = torch.empty(2, 2, 5, 6, dtype=torch.float64, device="meta")
        with self.assertRaisesRegex(ValueError, "device"):
            compose_displacements(field((2, 2, 5, 6)), inner)

    def test_finite_coordinates_that_overflow_pixel_conversion_are_rejected(self):
        """This test aims to verify that periodic_sample catches overflow while converting finite coordinates to pixels.

        Test ID: T03u
        Given: A finite float32 grid filled with the dtype's largest value on a 5 by 6 field.
        When: Convert its normalized coordinates into pixel indices during sampling.
        Expect: ValueError identifies nonfinite sampling coordinates.
        Why: Finite user input alone does not guarantee finite intermediate arithmetic.
        """
        values = field(dtype=torch.float32)
        grid = torch.full(
            (2, 5, 6, 2), torch.finfo(torch.float32).max, dtype=torch.float32
        )
        with self.assertRaisesRegex(ValueError, "sampling coordinates|finite"):
            periodic_sample(values, grid)

    def test_bicubic_output_overflow_is_rejected(self):
        """This test aims to verify that periodic_sample rejects overflow caused by bicubic overshoot.

        Test ID: T03v
        Given: Finite float32 seam values whose negative outer stencil weights make the interpolated result exceed the dtype maximum.
        When: Sample halfway across the x seam with bicubic interpolation.
        Expect: ValueError identifies the nonfinite sampled field.
        Why: Bicubic interpolation can exceed the input range even when every supplied field value is finite.
        """
        maximum = torch.finfo(torch.float32).max
        values = torch.zeros(1, 1, 5, 6, dtype=torch.float32)
        values[..., -2], values[..., -1] = -maximum, maximum
        values[..., 0], values[..., 1] = maximum, -maximum
        grid = constant_query((5, 6), x=-0.5, y=2, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "sampled field|finite"):
            periodic_sample(values, grid, mode="bicubic")

    def test_composition_result_overflow_is_rejected(self):
        """This test aims to verify that compose_displacements rejects an overflowing displacement sum.

        Test ID: T03w
        Given: Two finite constant float32 maps, each equal to three quarters of the dtype maximum on a 2 by 2 grid.
        When: Compose the maps, which adds their constant displacements.
        Expect: ValueError identifies the nonfinite composed displacement.
        Why: Input validation does not guarantee that adding two valid maps remains representable.
        """
        value = 0.75 * torch.finfo(torch.float32).max
        outer = torch.full((1, 2, 2, 2), value, dtype=torch.float32)
        inner = outer.clone()
        with self.assertRaisesRegex(ValueError, "composed displacement|finite"):
            compose_displacements(outer, inner)


class GradientAndOwnershipTests(TransportTests):
    def test_identity_grid_leaves_the_field_unchanged(self):
        """This test aims to verify that identity_grid does not overwrite its reference field.

        Test ID: T04a
        Given: A deterministic field and an exact copy of its values.
        When: Construct its identity grid.
        Expect: The field still equals the copy exactly.
        Why: Constructing coordinates must not alter data shared by model branches.
        """
        values = field()
        before = values.clone()
        identity_grid(values)
        torch.testing.assert_close(values, before, rtol=0, atol=0)

    def test_sampling_leaves_the_field_and_grid_unchanged(self):
        """This test aims to verify that periodic_sample does not overwrite caller-owned field or grid tensors.

        Test ID: T04b
        Given: A field, a fractional query grid and exact copies of both.
        When: Sample using each interpolation mode.
        Expect: Both input tensors retain their exact values.
        Why: The same field and coordinates may be reused by other model computations.
        """
        values, grid = field(), pixel_grid(dx=0.3, dy=0.2)
        before_values, before_grid = values.clone(), grid.clone()
        for mode in ("bilinear", "bicubic"):
            periodic_sample(values, grid, mode=mode)
        torch.testing.assert_close(values, before_values, rtol=0, atol=0)
        torch.testing.assert_close(grid, before_grid, rtol=0, atol=0)

    def test_composition_leaves_both_displacements_unchanged(self):
        """This test aims to verify that compose_displacements does not modify either supplied displacement.

        Test ID: T04c
        Given: Two nonconstant displacement tensors and exact copies of their values.
        When: Compose the maps.
        Expect: Both original arrays remain exactly unchanged.
        Why: In-place map updates would corrupt inputs needed by later compositions or autograd.
        """
        outer = 0.1 * field((2, 2, 5, 6))
        inner = 0.2 * torch.cos(outer)
        before_outer, before_inner = outer.clone(), inner.clone()
        compose_displacements(outer, inner)
        torch.testing.assert_close(outer, before_outer, rtol=0, atol=0)
        torch.testing.assert_close(inner, before_inner, rtol=0, atol=0)

    def test_exponentiation_leaves_the_velocity_unchanged(self):
        """This test aims to verify that exp_velocity does not overwrite its velocity field.

        Test ID: T04d
        Given: A nonconstant velocity and an exact copy of its values.
        When: Exponentiate it with four squaring steps.
        Expect: The velocity remains exactly unchanged.
        Why: The velocity remains available for diagnostics, regularization and other uses.
        """
        velocity = 0.1 * field((2, 2, 5, 6))
        before = velocity.clone()
        exp_velocity(velocity, steps=4)
        torch.testing.assert_close(velocity, before, rtol=0, atol=0)

    def test_sampling_gradient_with_respect_to_field_matches_finite_differences(self):
        """This test aims to verify that periodic_sample differentiates its sampled field correctly.

        Test ID: T04e
        Given: A float64 3 by 4 field requiring gradients and fixed fractional queries away from interpolation knots.
        When: Run centered-difference gradcheck with step 1e-6 for each interpolation mode.
        Expect: Field derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
        Why: Training must differentiate the field values through periodic padding and interpolation.
        """
        grid = pixel_grid((3, 4), batch=1, dx=0.31, dy=0.27)
        for mode in ("bilinear", "bicubic"):
            with self.subTest(mode=mode):
                values = field((1, 1, 3, 4)).requires_grad_()
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda sampled: periodic_sample(sampled, grid, mode=mode),
                        (values,),
                        eps=1e-6,
                        atol=1e-7,
                        rtol=1e-5,
                        fast_mode=True,
                    )
                )

    def test_sampling_gradient_with_respect_to_coordinates_matches_finite_differences(
        self,
    ):
        """This test aims to verify that periodic_sample differentiates its query coordinates correctly.

        Test ID: T04f
        Given: A float64 3 by 4 field and fractional grid coordinates requiring gradients.
        When: Run centered-difference gradcheck with step 1e-6 for each interpolation mode.
        Expect: Coordinate derivatives agree within 1e-5 relative and 1e-7 absolute tolerance away from knots.
        Why: A learned warp needs gradients with respect to sampling locations, including wrapped queries.
        """
        values = field((1, 1, 3, 4))
        for mode in ("bilinear", "bicubic"):
            with self.subTest(mode=mode):
                grid = pixel_grid((3, 4), batch=1, dx=0.31, dy=0.27).requires_grad_()
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda query: periodic_sample(values, query, mode=mode),
                        (grid,),
                        eps=1e-6,
                        atol=1e-7,
                        rtol=1e-5,
                        fast_mode=True,
                    )
                )

    def test_outer_composition_gradient_matches_finite_differences(self):
        """This test aims to verify that compose_displacements differentiates the outer displacement.

        Test ID: T04g
        Given: A float64 outer map requiring gradients and a fixed inner fractional translation.
        When: Run centered-difference gradcheck with step 1e-6 on the outer argument.
        Expect: Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
        Why: Learning a sequence of maps requires gradients to earlier sampled displacement values.
        """
        outer = (0.1 * field((1, 2, 3, 4))).requires_grad_()
        inner = torch.empty_like(outer)
        inner[:, 0], inner[:, 1] = 0.21, 0.27
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda value: compose_displacements(value, inner),
                (outer,),
                eps=1e-6,
                atol=1e-7,
                rtol=1e-5,
                fast_mode=True,
            )
        )

    def test_inner_composition_gradient_matches_finite_differences(self):
        """This test aims to verify that compose_displacements differentiates the inner displacement.

        Test ID: T04h
        Given: A fixed float64 outer map and an inner fractional translation requiring gradients.
        When: Run centered-difference gradcheck with step 1e-6 on the inner argument.
        Expect: Derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
        Why: Inner-map gradients include both direct displacement addition and changed outer sampling locations.
        """
        outer = 0.1 * field((1, 2, 3, 4))
        inner = torch.empty_like(outer)
        inner[:, 0], inner[:, 1] = 0.21, 0.27
        inner.requires_grad_()
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda value: compose_displacements(outer, value),
                (inner,),
                eps=1e-6,
                atol=1e-7,
                rtol=1e-5,
                fast_mode=True,
            )
        )

    def test_velocity_gradient_matches_finite_differences_through_squaring(self):
        """This test aims to verify that exp_velocity differentiates its repeated map compositions.

        Test ID: T04i
        Given: A nonconstant positive float64 velocity on a 3 by 4 grid requiring gradients.
        When: Run centered-difference gradcheck with step 1e-6 through two squaring steps.
        Expect: Velocity derivatives agree within 1e-5 relative and 1e-7 absolute tolerance.
        Why: Scaling-and-squaring must retain the computation graph across every composition.
        """
        velocity = (0.2 + 0.02 * field((1, 2, 3, 4))).requires_grad_()
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda value: exp_velocity(value, steps=2),
                (velocity,),
                eps=1e-6,
                atol=1e-7,
                rtol=1e-5,
                fast_mode=True,
            )
        )

    def test_transport_helpers_do_not_consume_random_values(self):
        """This test aims to verify that the transport helpers leave the CPU RNG stream unchanged.

        Test ID: T04j
        Given: Deterministic fields, maps and the current CPU RNG state.
        When: Build a grid, sample a field, compose maps and exponentiate a velocity.
        Expect: The RNG state remains exactly unchanged.
        Why: These numerical helpers must not introduce stochastic behavior into model evaluation.
        """
        before = torch.get_rng_state()
        values = field()
        grid = identity_grid(values)
        periodic_sample(values, grid)
        displacement = 0.1 * field((2, 2, 5, 6))
        compose_displacements(displacement, displacement)
        exp_velocity(displacement, steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_identity_grid_batch_items_have_independent_storage(self):
        """This test aims to verify that identity_grid returns independently writable batch grids.

        Test ID: T04k
        Given: An identity grid created for two batches.
        When: Overwrite every coordinate in the first batch.
        Expect: The second batch retains its original coordinates exactly.
        Why: An expanded shared view would let one sample's map edit corrupt another sample's map.
        """
        grid = identity_grid(field())
        second = grid[1].clone()
        grid[0].fill_(0)
        torch.testing.assert_close(grid[1], second, rtol=0, atol=0)

    def test_zero_step_exponential_owns_its_returned_storage(self):
        """This test aims to verify that exp_velocity with steps=0 returns an owned displacement array.

        Test ID: T04l
        Given: A nonconstant velocity and an exact copy of its values.
        When: Exponentiate with zero squaring steps and clear the returned tensor.
        Expect: The original velocity remains exactly unchanged.
        Why: The no-squaring case must not expose caller storage through an alias.
        """
        velocity = 0.1 * field((2, 2, 5, 6))
        before = velocity.clone()
        result = exp_velocity(velocity, steps=0)
        result.zero_()
        torch.testing.assert_close(velocity, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
