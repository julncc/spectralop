"""Verify point-sampled trajectory views, original geometry and saved role metadata."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datum import FoldMembership
from datum.records import Field, Record
from spectralop.training import trajectory_data
from spectralop.training.trajectory_pairs import (
    _field_description, _spatial_description, trajectory_pairs, trajectory_rollout,
)
from test_trajectory_pairs import UnreadableRecord


def spatial_record(name, *, shape=(4, 6), coordinates=None):
    """Encode time, channel and position independently on a periodic rectangular grid."""
    height, width = shape
    time, channel, x, y = np.indices((6, 2, height, width))
    values = (1000 * time + 100 * channel + 10 * x + y).astype(np.float32)
    coordinates = coordinates or {
        "time": 0.01 * np.arange(6, dtype=np.float64),
        "x": np.arange(height, dtype=np.float64) / height,
        "y": np.arange(width, dtype=np.float64) / width,
    }
    field = Field(
        values, axes=("time", "channel", "x", "y"), channel_axis="channel",
        channel_names=("u", "v"), evolution_axis="time", coordinates=coordinates,
        unit="1", coordinate_units={"time": "s", "x": "m", "y": "m"},
    )
    return Record(name, f"group-{name}", "fixture", {"state": field})


class SpatialSamplingTests(unittest.TestCase):
    def setUp(self):
        self.records = tuple(spatial_record(name) for name in ("a", "b", "c"))
        self.fold = FoldMembership(
            0, (self.records[0].ref,), (self.records[1].ref,), (self.records[2].ref,),
        )

    def select(self, kind="pairs", **options):
        arguments = {"field": "state", "history": 2, "roles": ("train",), **options}
        if kind == "rollout":
            return trajectory_rollout(self.records, self.fold, horizon=3, **arguments)
        return trajectory_pairs(self.records, self.fold, **arguments)

    def test_pairs_take_point_samples_in_every_history_channel(self):
        """This test aims to verify that trajectory_pairs samples the same spatial points in every input and target channel.

        Test ID: SS01a
        Given: Values 1000*time + 100*channel + 10*x + y on a 4-by-6 grid and history two.
        When: Read the first pair with spatial_stride two.
        Expect: Each frame contains points [[0,2,4],[20,22,24]] plus its time and channel offsets.
        Why: Averaging pixels, swapping axes or applying different views to targets would train a different operator.
        """
        datasets, _ = self.select(spatial_stride=2)
        inputs, target = datasets["train"][0]
        base = torch.tensor([[0, 2, 4], [20, 22, 24]], dtype=torch.float32)
        torch.testing.assert_close(inputs, torch.stack([base + n for n in (0, 100, 1000, 1100)]), rtol=0, atol=0)
        torch.testing.assert_close(target, torch.stack([base + 2000, base + 2100]), rtol=0, atol=0)

    def test_rollout_samples_each_consecutive_target_frame(self):
        """This test aims to verify that trajectory_rollout retains all forecast frames while sampling their spatial grid.

        Test ID: SS01b
        Given: A six-frame trajectory, history two, horizon three and spatial_stride two.
        When: Read the first training rollout.
        Expect: Targets have shape (3,2,2,3) and contain frames two, three and four at the declared coarse points.
        Why: A spatial stride must never skip temporal observations or shorten the forecast.
        """
        datasets, _ = self.select("rollout", spatial_stride=2)
        _, targets = datasets["train"][0]
        base = torch.tensor([[0, 2, 4], [20, 22, 24]], dtype=torch.float32)
        expected = torch.stack([torch.stack([base + t * 1000, base + t * 1000 + 100]) for t in (2, 3, 4)])
        torch.testing.assert_close(targets, expected, rtol=0, atol=0)

    def test_view_description_retains_exact_source_point_coordinates(self):
        """This test aims to verify that trajectory_pairs reports coordinates of the actual sampled points.

        Test ID: SS01c
        Given: Source coordinates x=[0,1/4,1/2,3/4] and y=j/6 on a 4-by-6 grid.
        When: Request spatial_stride two.
        Expect: View shape (2,2,3), packed input shape (4,2,3), x=[0,1/2] and y=[0,1/3,2/3], while the dataset retains source shape (2,4,6).
        Why: Regenerating endpoint-inclusive coordinates would change the physical locations of training values.
        """
        datasets, description = self.select(spatial_stride=2)
        self.assertEqual(description["shape"], [2, 2, 3])
        self.assertEqual(description["input_shape"], [4, 2, 3])
        self.assertEqual(description["x"], [0, 0.5])
        self.assertEqual(description["y"], [0, 1 / 3, 2 / 3])
        self.assertEqual(datasets["train"].source_field_description["shape"], [2, 4, 6])

    def test_spatial_sampling_preserves_temporal_lineage(self):
        """This test aims to verify that trajectory_rollout keeps record identities and physical times unchanged by spatial sampling.

        Test ID: SS01d
        Given: The same six-frame record selected with spatial strides one and two.
        When: Compare its rollout sample_info dictionaries.
        Expect: Both report record a, group-a, input frames [0,1] and target frames [2,3,4] with identical physical times.
        Why: Coarse views must remain attached to their original scientific group and forecast interval.
        """
        native, _ = self.select("rollout")
        coarse, _ = self.select("rollout", spatial_stride=2)
        self.assertEqual(native["train"].sample_info(0), coarse["train"].sample_info(0))
        info = coarse["train"].sample_info(0)
        self.assertEqual((info["record_id"], info["group_id"]), ("a", "group-a"))
        self.assertEqual(info["target_times"], [0.02, 0.03, 0.04])

    def test_stride_one_preserves_native_values(self):
        """This test aims to verify that an explicit spatial_stride one preserves native pair and rollout tensors.

        Test ID: SS01e
        Given: Identical records with spatial_stride omitted or explicitly one.
        When: Read the first sample from both public slicing functions.
        Expect: Input and target tensors are exactly equal in both cases.
        Why: Introducing coarse views must not alter the default native-grid training path.
        """
        for kind in ("pairs", "rollout"):
            with self.subTest(kind=kind):
                default, _ = self.select(kind)
                explicit, _ = self.select(kind, spatial_stride=1)
                for actual, expected in zip(explicit["train"][0], default["train"][0]):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_stride_requires_an_integer(self):
        """This test aims to verify that both trajectory slicers reject noninteger spatial strides.

        Test ID: SS01f
        Given: spatial_stride values True, 2.0, '2' and None.
        When: Construct pairs and rollouts for each value.
        Expect: TypeError names spatial_stride.
        Why: Implicit coercion could silently change the sampling grid.
        """
        for kind in ("pairs", "rollout"):
            for stride in (True, 2.0, "2", None):
                with self.subTest(kind=kind, stride=stride), self.assertRaisesRegex(TypeError, "spatial_stride"):
                    self.select(kind, spatial_stride=stride)

    def test_stride_must_be_positive(self):
        """This test aims to verify that both trajectory slicers reject zero and negative spatial strides.

        Test ID: SS01g
        Given: spatial_stride zero or minus one.
        When: Construct pairs and rollouts.
        Expect: ValueError names spatial_stride.
        Why: Empty or reversed spatial selections do not describe the configured forward grid.
        """
        for kind in ("pairs", "rollout"):
            for stride in (0, -1):
                with self.subTest(kind=kind, stride=stride), self.assertRaisesRegex(ValueError, "spatial_stride"):
                    self.select(kind, spatial_stride=stride)

    def test_stride_must_divide_both_spatial_dimensions(self):
        """This test aims to verify that trajectory sampling rejects a stride that does not divide both source dimensions.

        Test ID: SS01h
        Given: A 4-by-6 source grid and strides three, four or eight.
        When: Construct pairs and rollouts.
        Expect: ValueError states that spatial_stride must divide both source grid dimensions.
        Why: Uneven endpoint coverage must not be presented as an exact integer grid reduction.
        """
        for kind in ("pairs", "rollout"):
            for stride in (3, 4, 8):
                with self.subTest(kind=kind, stride=stride), self.assertRaisesRegex(ValueError, "divide both"):
                    self.select(kind, spatial_stride=stride)

    def test_unselected_roles_are_not_read_when_sampling(self):
        """This test aims to verify that spatial sampling reads only the explicitly selected scientific role.

        Test ID: SS01i
        Given: Readable validation record b and train/test records that raise on any field access.
        When: Construct validation pairs with spatial_stride two.
        Expect: Four validation pairs are returned without accessing either unselected record's fields.
        Why: Spatial transformation must happen after identity-based role selection.
        """
        records = (UnreadableRecord(self.records[0]), self.records[1], UnreadableRecord(self.records[2]))
        datasets, _ = trajectory_pairs(records, self.fold, field="state", history=2, roles=("val",), spatial_stride=2)
        self.assertEqual(len(datasets["val"]), 4)

    def test_discarded_source_coordinates_still_must_agree(self):
        """This test aims to verify that trajectory sampling compares source coordinates before discarding spatial points.

        Test ID: SS01j
        Given: Two training records differ only at source x coordinate one, which spatial_stride two would omit.
        When: Construct their coarse training pairs.
        Expect: ValueError reports different grid coordinates.
        Why: Equal retained points do not establish that trajectories share the same complete source geometry.
        """
        field = self.records[1].fields["state"]
        coordinates = {axis: values.copy() for axis, values in field.coordinates.items()}
        coordinates["x"][1] += 0.05
        changed = spatial_record("b", coordinates=coordinates)
        test = spatial_record("d")
        fold = FoldMembership(0, (self.records[0].ref, changed.ref), (self.records[2].ref,), (test.ref,))
        with self.assertRaisesRegex(ValueError, "grid"):
            trajectory_pairs((self.records[0], changed, self.records[2], test), fold, field="state", history=2, roles=("train",), spatial_stride=2)

    def test_returned_samples_do_not_mutate_source_or_later_samples(self):
        """This test aims to verify that coarse trajectory samples own writable tensors independently of their source.

        Test ID: SS01k
        Given: A coarse training pair and an unchanged copy of its canonical source values.
        When: Overwrite the returned input and target tensors.
        Expect: The source remains identical and a fresh sample retains its original values.
        Why: A strided NumPy view must not expose shared scientific storage to a training transform.
        """
        datasets, _ = self.select(spatial_stride=2)
        source = self.records[0].fields["state"].values
        before = source.copy()
        inputs, target = datasets["train"][0]
        inputs.fill_(-1)
        target.fill_(-2)
        np.testing.assert_array_equal(source, before)
        fresh = datasets["train"][0]
        self.assertEqual(fresh[0][0, 0, 0].item(), 0)
        self.assertEqual(fresh[1][0, 0, 0].item(), 2000)

    def test_description_helper_returns_owned_metadata(self):
        """This test aims to verify that _spatial_description does not share mutable metadata with its source description.

        Test ID: SS01l
        Given: A canonical description and its stride-two view.
        When: Change the view's first x coordinate and first channel name.
        Expect: The canonical coordinate remains zero and its first channel remains u.
        Why: Saving or annotating a view must not change the original scientific metadata.
        """
        source = _field_description(self.records[0].fields["state"], 2, 0.01)
        view = _spatial_description(source, 2)
        view["x"][0] = 9
        view["channel_names"][0] = "changed"
        self.assertEqual(source["x"][0], 0)
        self.assertEqual(source["channel_names"][0], "u")


class SpatialRoleDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-spatial-data-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "preparation.json").write_text("{}")
        self.records = tuple(spatial_record(name, shape=(128, 128)) for name in ("a", "b", "c"))
        self.fold = FoldMembership(0, (self.records[0].ref,), (self.records[1].ref,), (self.records[2].ref,))
        self.config = {
            "output_dir": str(self.root), "seed": 17,
            "data": {"fold": 0, "field": "state", "history": 2, "generate": None,
                     "spatial_stride": {"train": 2, "val": 1, "test": 1}},
            "model": {"parameters": {"in_channels": 4, "out_channels": 2, "size": [64, 64]}},
            "training": {"mode": "rollout", "horizon": 3, "validation_mode": "rollout", "validation_horizon": 2},
            "loader": {"batch_size": 2, "num_workers": 0}, "trainer": {"accelerator": "cpu"},
        }

    def setup_data(self, *, records=None, pretraining=False):
        data = trajectory_data.TrajectoryData(self.config)
        if pretraining:
            data.roles = ("train",)
            data.training_mode = "one_step"
        with patch.object(trajectory_data, "load_prepared", return_value=(self.records if records is None else records, SimpleNamespace(folds=(self.fold,)))):
            data.setup("fit")
        return data

    def test_runtime_train_and_validation_batches_use_declared_grids(self):
        """This test aims to verify that TrajectoryData loads coarse training and native validation tensors in one fit.

        Test ID: SS02a
        Given: Canonical 128-by-128 fields, train stride two, validation stride one, history two and horizons three/two.
        When: Read one batch from each loader after setup.
        Expect: Training shapes (1,4,64,64)/(1,3,2,64,64); validation shapes (1,4,128,128)/(1,2,2,128,128).
        Why: A shared description or transform must not force validation onto the training grid.
        """
        data = self.setup_data()
        train = next(iter(data.train_dataloader()))
        validation = next(iter(data.val_dataloader()))
        self.assertEqual([tuple(value.shape) for value in train], [(1, 4, 64, 64), (1, 3, 2, 64, 64)])
        self.assertEqual([tuple(value.shape) for value in validation], [(1, 4, 128, 128), (1, 2, 2, 128, 128)])

    def test_summary_distinguishes_source_and_each_role_grid(self):
        """This test aims to verify that TrajectoryData records the canonical geometry and all declared role views.

        Test ID: SS02b
        Given: Canonical 128-by-128 fields with train stride two and native validation/test views.
        When: Inspect setup's data summary.
        Expect: Source shape (2,128,128), train shape (2,64,64), validation/test shapes (2,128,128), exact strides and no rollout-only keys in field descriptions.
        Why: Evaluation and checkpoint reconstruction need explicit grids rather than treating the training view as the source.
        """
        summary = self.setup_data().summary
        self.assertEqual(summary["source_field_description"]["shape"], [2, 128, 128])
        self.assertEqual(summary["field_description"], summary["field_descriptions"]["train"])
        self.assertEqual(summary["spatial_stride"], {"train": 2, "val": 1, "test": 1})
        for role, size in (("train", 64), ("val", 128), ("test", 128)):
            with self.subTest(role=role):
                description = summary["field_descriptions"][role]
                self.assertEqual(description["shape"], [2, size, size])
                self.assertNotIn("horizon", description)
                self.assertNotIn("target_shape", description)

    def test_sampling_metadata_uses_each_roles_actual_tensor_shapes(self):
        """This test aims to verify that TrajectoryData names tensor shapes from the selected role's spatial view.

        Test ID: SS02c
        Given: Training stride two with horizon three and validation stride one with horizon two.
        When: Inspect sampling metadata after setup.
        Expect: Train target_shape is [3,2,64,64] and validation target_shape is [2,2,128,128].
        Why: Reusing training metadata would misdescribe native-grid validation batches.
        """
        sampling = self.setup_data().summary["sampling"]
        self.assertEqual(sampling["train"]["target_shape"], [3, 2, 64, 64])
        self.assertEqual(sampling["val"]["target_shape"], [2, 2, 128, 128])

    def test_pretraining_derives_heldout_metadata_without_field_access(self):
        """This test aims to verify that train-only setup derives role grids without reading held-out scientific fields.

        Test ID: SS02d
        Given: Readable canonical training data and validation/test records that raise on field access.
        When: Set up transport pretraining with train stride two.
        Expect: Four coarse train windows, no other dataset, and declared native 128-by-128 validation/test descriptions.
        Why: Recording evaluation settings must not make held-out data part of transport pretraining.
        """
        records = (self.records[0], UnreadableRecord(self.records[1]), UnreadableRecord(self.records[2]))
        data = self.setup_data(records=records, pretraining=True)
        self.assertEqual(set(data.datasets), {"train"})
        self.assertEqual(len(data.datasets["train"]), 4)
        self.assertEqual(tuple(data.datasets["train"][0][0].shape), (4, 64, 64))
        for role in ("val", "test"):
            self.assertEqual(data.summary["field_descriptions"][role]["shape"], [2, 128, 128])

    def test_different_role_strides_do_not_hide_source_coordinate_mismatch(self):
        """This test aims to verify that role-specific views still require the same original physical grid.

        Test ID: SS02e
        Given: Train and validation fields differ at a source x coordinate omitted by the coarse train stride.
        When: Set up both role datasets with different spatial strides.
        Expect: ValueError reports different grid coordinates before fitting.
        Why: Allowing different view resolutions must not allow unrelated source domains or grids.
        """
        field = self.records[1].fields["state"]
        coordinates = {axis: values.copy() for axis, values in field.coordinates.items()}
        coordinates["x"][1] += 0.001
        changed = spatial_record("b", shape=(128, 128), coordinates=coordinates)
        with self.assertRaisesRegex(ValueError, "grid"):
            self.setup_data(records=(self.records[0], changed, self.records[2]))

    def test_different_source_resolutions_are_not_treated_as_role_views(self):
        """This test aims to verify that TrajectoryData rejects independently sized source grids in one preparation.

        Test ID: SS02f
        Given: A canonical 128-by-128 training record and a 64-by-64 validation record.
        When: Set up declared train/validation views.
        Expect: ValueError reports different source grids.
        Why: Spatial stride defines views of a common source geometry, not independent simulations at arbitrary resolutions.
        """
        changed = spatial_record("b", shape=(64, 64))
        with self.assertRaisesRegex(ValueError, "grid"):
            self.setup_data(records=(self.records[0], changed, self.records[2]))

    def test_spatial_views_preserve_saved_role_memberships(self):
        """This test aims to verify that spatial views preserve the original saved record and group membership.

        Test ID: SS02g
        Given: Train record a/group-a, validation b/group-b and test c/group-c with differing role strides.
        When: Inspect the data summary and selected sample identities.
        Expect: Memberships remain unchanged and only a and b contribute fitting/validation samples.
        Why: Changing grid resolution must never reshuffle trajectories or admit a related held-out view into training.
        """
        summary = self.setup_data().summary
        for role, name in (("train", "a"), ("val", "b"), ("test", "c")):
            self.assertEqual(summary["memberships"][role], [{"record_id": name, "group_id": f"group-{name}"}])
        self.assertEqual({role: items[0]["record_id"] for role, items in summary["samples"].items()}, {"train": "a", "val": "b"})

    def test_coarser_validation_grid_is_rejected_before_pretraining(self):
        """This test aims to verify that TrajectoryData rejects a validation view smaller than the model's reference grid before training.

        Test ID: SS02h
        Given: A 64-by-64 reference model, validation stride four on a 128-by-128 source, and unreadable held-out fields.
        When: Set up only the training windows for transport pretraining.
        Expect: ValueError identifies the val view (32,32) as coarser than the reference, without accessing held-out fields.
        Why: An unsupported later validation grid must fail before any optimizer updates occur.
        """
        self.config["data"]["spatial_stride"]["val"] = 4
        records = (self.records[0], UnreadableRecord(self.records[1]), UnreadableRecord(self.records[2]))
        with self.assertRaisesRegex(ValueError, r"val spatial view \(32, 32\).*coarser"):
            self.setup_data(records=records, pretraining=True)

    def test_coarser_test_grid_is_rejected_before_pretraining(self):
        """This test aims to verify that TrajectoryData rejects an unsupported test grid even though test data is never used for fitting.

        Test ID: SS02i
        Given: A 64-by-64 reference model, test stride four on a 128-by-128 source, and unreadable held-out fields.
        When: Set up only the training windows for transport pretraining.
        Expect: ValueError identifies the test view (32,32) as coarser than the reference, without accessing held-out fields.
        Why: Completing training must not leave a configured evaluation grid that the saved model cannot accept.
        """
        self.config["data"]["spatial_stride"]["test"] = 4
        records = (self.records[0], UnreadableRecord(self.records[1]), UnreadableRecord(self.records[2]))
        with self.assertRaisesRegex(ValueError, r"test spatial view \(32, 32\).*coarser"):
            self.setup_data(records=records, pretraining=True)


if __name__ == "__main__":
    unittest.main()
