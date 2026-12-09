"""Verify trajectory rollout sequences, ownership and saved-role isolation."""

import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datum import FoldMembership, RecordRef
from spectralop.training.trajectory_pairs import trajectory_pairs, trajectory_rollout
from test_trajectory_pairs import UnreadableRecord, scientific_record


class RolloutFixture(unittest.TestCase):
    def setUp(self):
        self.a = scientific_record("a")
        self.b = scientific_record("b", 100)
        self.c = scientific_record("c", 200)
        self.d = scientific_record("d", 300)
        self.records = (self.c, self.a, self.d, self.b)
        self.fold = FoldMembership(0, (self.b.ref, self.a.ref), (self.c.ref,), (self.d.ref,))

    def replace(self, record):
        return tuple(record if old.record_id == record.record_id else old for old in self.records)

    def rollout(self, *, records=None, fold=None, **options):
        options.setdefault("history", 2)
        options.setdefault("horizon", 2)
        options.setdefault("field", "state")
        return trajectory_rollout(
            self.records if records is None else records,
            self.fold if fold is None else fold,
            **options,
        )


class TrajectoryRolloutTests(RolloutFixture):
    def test_default_history_contains_ten_observed_frames(self):
        """This test aims to verify that trajectory_rollout defaults to ten input frames.

        Test ID: TQ01a
        Given: Twelve-frame trajectories, two channels and a two-frame horizon.
        When: Construct rollout datasets without supplying history.
        Expect: The first input packs frames zero through nine and the targets are frames ten and eleven.
        Why: The default context must mean ten observations, independently of the forecast horizon.
        """
        records = tuple(scientific_record(record.record_id, frames=12) for record in self.records)
        datasets, description = trajectory_rollout(records, self.fold, field="state", horizon=2)
        inputs, targets = datasets["train"][0]
        self.assertEqual(inputs.shape, (20, 2, 3))
        self.assertEqual(description["history"], 10)
        self.assertEqual(datasets["train"].sample_info(0)["input_frames"], list(range(10)))
        torch.testing.assert_close(targets[:, 0, 0, 0], torch.tensor([120.0, 132.0]), rtol=0, atol=0)

    def test_each_selected_record_produces_one_prefix_sample(self):
        """This test aims to verify that trajectory_rollout creates exactly one sample per selected record.

        Test ID: TQ01b
        Given: Training b has six frames and training a has four, with history two and horizon two.
        When: Construct the training dataset.
        Expect: Two samples whose targets are frames two and three, with no later sliding windows.
        Why: A trajectory sample must not silently become several overlapping training examples.
        """
        datasets, _ = self.rollout(records=self.replace(scientific_record("b", 100, frames=6)))
        self.assertEqual(len(datasets["train"]), 2)
        for index in range(2):
            self.assertEqual(datasets["train"].sample_info(index)["target_frames"], [2, 3])

    def test_saved_record_order_controls_sequence_order(self):
        """This test aims to verify that trajectory_rollout follows saved role order rather than catalog order.

        Test ID: TQ01c
        Given: Saved training order b,a and a reversed single-use catalog iterator.
        When: Construct and read both training sequences.
        Expect: Sequence identities b,a and first values 100,0 in that order.
        Why: Filesystem enumeration must not change which trajectory occupies a dataset index.
        """
        datasets, _ = self.rollout(records=reversed(self.records))
        dataset = datasets["train"]
        self.assertEqual([dataset.sample_info(index)["record_id"] for index in range(2)], ["b", "a"])
        self.assertEqual([dataset[index][0][0, 0, 0].item() for index in range(2)], [100, 0])

    def test_input_packing_preserves_time_then_channel_order(self):
        """This test aims to verify that trajectory_rollout packs observed frames in oldest-first channel order.

        Test ID: TQ01d
        Given: A two-frame history with two named channels on a rectangular 2-by-3 grid.
        When: Read the first training input.
        Expect: Channels b.frame0.u, b.frame0.v, b.frame1.u and b.frame1.v without spatial transposition.
        Why: History packing must preserve the physical meaning of each model input channel.
        """
        datasets, _ = self.rollout()
        expected = torch.tensor([
            [[100, 101, 102], [103, 104, 105]],
            [[106, 107, 108], [109, 110, 111]],
            [[112, 113, 114], [115, 116, 117]],
            [[118, 119, 120], [121, 122, 123]],
        ], dtype=torch.float32)
        torch.testing.assert_close(datasets["train"][0][0], expected, rtol=0, atol=0)

    def test_targets_keep_time_and_channels_as_separate_axes(self):
        """This test aims to verify that trajectory_rollout retains an explicit future-time axis in targets.

        Test ID: TQ01e
        Given: History two and horizon two for training b's two-channel trajectory.
        When: Read its target sequence.
        Expect: Shape (2,2,2,3), with frame two before frame three and physical channel order unchanged.
        Why: A rollout loss needs to distinguish forecast steps from physical channels.
        """
        datasets, _ = self.rollout()
        expected = torch.tensor([
            [[[124, 125, 126], [127, 128, 129]], [[130, 131, 132], [133, 134, 135]]],
            [[[136, 137, 138], [139, 140, 141]], [[142, 143, 144], [145, 146, 147]]],
        ], dtype=torch.float32)
        torch.testing.assert_close(datasets["train"][0][1], expected, rtol=0, atol=0)

    def test_horizon_one_matches_each_records_first_next_frame_pair(self):
        """This test aims to verify that a one-step trajectory_rollout agrees with the corresponding first trajectory pair.

        Test ID: TQ01f
        Given: Four-frame training trajectories, history two and rollout horizon one.
        When: Compare each rollout with its record's first next-frame pair.
        Expect: Equal packed inputs and equal targets after removing the rollout's length-one time axis.
        Why: Switching sequence APIs must not change the scientific sample when only one frame is predicted.
        """
        rollouts, _ = self.rollout(horizon=1)
        pairs, _ = trajectory_pairs(self.records, self.fold, field="state", history=2, roles=("train",))
        for rollout_index, pair_index in ((0, 0), (1, 2)):
            inputs, targets = rollouts["train"][rollout_index]
            pair_inputs, pair_target = pairs["train"][pair_index]
            torch.testing.assert_close(inputs, pair_inputs, rtol=0, atol=0)
            torch.testing.assert_close(targets[0], pair_target, rtol=0, atol=0)

    def test_exact_history_plus_horizon_length_keeps_the_final_frame(self):
        """This test aims to verify that trajectory_rollout accepts exactly enough observations for its requested sequence.

        Test ID: TQ01g
        Given: Four frames with history one and horizon three.
        When: Read the first complete rollout.
        Expect: Target indices [1,2,3] and the final target's first value 136.
        Why: An off-by-one boundary must not discard the final available forecast target.
        """
        datasets, _ = self.rollout(history=1, horizon=3)
        self.assertEqual(datasets["train"].sample_info(0)["target_frames"], [1, 2, 3])
        self.assertEqual(datasets["train"][0][1][-1, 0, 0, 0].item(), 136)

    def test_default_train_selection_never_reads_held_out_fields(self):
        """This test aims to verify that trajectory_rollout reads training payloads only by default.

        Test ID: TQ01h
        Given: Validation c and test d expose their identities but raise on any field access.
        When: Construct default rollout datasets.
        Expect: Only the training dataset is returned, containing b and a, without accessing held-out fields.
        Why: Held-out values must not enter training sequence construction or preprocessing.
        """
        records = tuple(UnreadableRecord(record) if record.record_id in ("c", "d") else record for record in self.records)
        datasets, _ = self.rollout(records=records)
        self.assertEqual(set(datasets), {"train"})
        self.assertEqual(len(datasets["train"]), 2)

    def test_explicit_test_selection_does_not_read_development_fields(self):
        """This test aims to verify that trajectory_rollout reads test payloads only when test is explicitly selected.

        Test ID: TQ01i
        Given: Training and validation fields raise on access while test d is readable.
        When: Request roles containing only test.
        Expect: One test sequence from d with first input value 300 and no development datasets.
        Why: Test evaluation must select saved membership without consulting training values.
        """
        records = tuple(record if record.record_id == "d" else UnreadableRecord(record) for record in self.records)
        datasets, _ = self.rollout(records=records, roles=("test",))
        self.assertEqual(set(datasets), {"test"})
        self.assertEqual(datasets["test"][0][0][0, 0, 0].item(), 300)

    def test_roles_keep_saved_record_and_group_membership(self):
        """This test aims to verify that every rollout remains in its record's saved role.

        Test ID: TQ01j
        Given: Training b,a, validation c and test d have disjoint scientific groups.
        When: Explicitly request all three roles.
        Expect: Every sequence reports its saved record, group and role with no cross-role identity overlap.
        Why: Sequence splitting must preserve whole-trajectory separation rather than splitting future frames.
        """
        datasets, _ = self.rollout(roles=("train", "val", "test"))
        for role, ids in (("train", ["b", "a"]), ("val", ["c"]), ("test", ["d"])):
            dataset = datasets[role]
            infos = [dataset.sample_info(index) for index in range(len(dataset))]
            self.assertEqual(dataset.role, role)
            self.assertEqual([info["record_id"] for info in infos], ids)
            self.assertEqual([info["group_id"] for info in infos], [f"group-{record_id}" for record_id in ids])

    def test_related_fragments_are_not_joined_into_one_sequence(self):
        """This test aims to verify that trajectory_rollout keeps related same-role records as separate sequences.

        Test ID: TQ01k
        Given: Training a and b share group related but contain constant values -100 and 100.
        When: Build rollouts from their shared training role.
        Expect: Separate b and a samples, each containing only its own sentinel and retaining the related group.
        Why: Group membership prevents fold leakage but does not authorize joining fragments into invented trajectories.
        """
        a = scientific_record("a", values=np.full((4, 2, 2, 3), -100.0), group_id="related")
        b = scientific_record("b", values=np.full((4, 2, 2, 3), 100.0), group_id="related")
        fold = FoldMembership(0, (b.ref, a.ref), (self.c.ref,), (self.d.ref,))
        datasets, _ = self.rollout(records=(a, b, self.c, self.d), fold=fold)
        self.assertEqual(len(datasets["train"]), 2)
        for index, (record_id, sentinel) in enumerate((("b", 100), ("a", -100))):
            self.assertEqual(datasets["train"].sample_info(index)["record_id"], record_id)
            self.assertEqual(datasets["train"].sample_info(index)["group_id"], "related")
            for values in datasets["train"][index]:
                self.assertTrue(torch.all(values == sentinel))

    def test_future_target_changes_cannot_change_initial_history(self):
        """This test aims to verify that trajectory_rollout excludes all future targets from the initial input.

        Test ID: TQ01l
        Given: Training b's frames two and three change to -700 while its first two frames remain unchanged.
        When: Compare its rollout before and after the future-value change.
        Expect: Exactly equal input histories and changed targets containing only -700.
        Why: The answer sequence must never be included in the model's observed context.
        """
        expected, _ = self.rollout()
        values = self.b.fields["state"].values.copy()
        values[2:] = -700
        actual, _ = self.rollout(records=self.replace(scientific_record("b", values=values)))
        torch.testing.assert_close(actual["train"][0][0], expected["train"][0][0], rtol=0, atol=0)
        self.assertTrue(torch.all(actual["train"][0][1] == -700))

    def test_held_out_value_changes_do_not_change_training_sequences(self):
        """This test aims to verify that validation and test values do not influence training rollouts.

        Test ID: TQ01m
        Given: Validation c or test d is replaced by a trajectory containing 1e10 everywhere.
        When: Construct all three roles before and after each replacement.
        Expect: Every training input and target remains exactly equal to its original value.
        Why: Cross-role fitting or concatenation could leak held-out content despite disjoint saved IDs.
        """
        expected, _ = self.rollout(roles=("train", "val", "test"))
        for record_id in ("c", "d"):
            with self.subTest(record_id=record_id):
                changed = scientific_record(record_id, values=np.full((4, 2, 2, 3), 1e10))
                actual, _ = self.rollout(records=self.replace(changed), roles=("train", "val", "test"))
                for index in range(2):
                    for result, reference in zip(actual["train"][index], expected["train"][index]):
                        torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_returned_input_mutation_cannot_change_another_read(self):
        """This test aims to verify that trajectory_rollout returns independently writable input tensors.

        Test ID: TQ01n
        Given: The first packed input from training b.
        When: Replace the returned tensor's values with -999.
        Expect: A repeated input read and the original scientific field retain first value 100.
        Why: In-place augmentation must not mutate the dataset or source trajectory.
        """
        datasets, _ = self.rollout()
        inputs, _ = datasets["train"][0]
        inputs[:] = -999
        self.assertEqual(datasets["train"][0][0][0, 0, 0].item(), 100)
        self.assertEqual(self.b.fields["state"].values[0, 0, 0, 0], 100)

    def test_returned_target_mutation_cannot_change_another_read(self):
        """This test aims to verify that trajectory_rollout returns independently writable future targets.

        Test ID: TQ01o
        Given: The two-frame target tensor from training b.
        When: Replace its values with -999.
        Expect: A repeated target read and the original field retain first target value 124.
        Why: Target transforms must not corrupt the future observations used by later training epochs.
        """
        datasets, _ = self.rollout()
        _, targets = datasets["train"][0]
        targets[:] = -999
        self.assertEqual(datasets["train"][0][1][0, 0, 0, 0].item(), 124)
        self.assertEqual(self.b.fields["state"].values[2, 0, 0, 0], 124)

    def test_sample_info_reports_all_input_and_target_observations(self):
        """This test aims to verify that rollout sample_info records exact identities, indices and physical times.

        Test ID: TQ01p
        Given: Training b has four quarter-second observations with history two and horizon two.
        When: Read metadata for its rollout.
        Expect: Inputs [0,1] at [0,.25] and targets [2,3] at [.5,.75], with record b and group-b.
        Why: Multi-frame training examples need a complete audit trail for every observed and predicted frame.
        """
        datasets, _ = self.rollout()
        self.assertEqual(datasets["train"].sample_info(0), {
            "record_id": "b", "group_id": "group-b",
            "input_frames": [0, 1], "target_frames": [2, 3],
            "input_times": [0.0, 0.25], "target_times": [0.5, 0.75],
        })

    def test_sample_info_lists_are_independent_of_later_reads(self):
        """This test aims to verify that rollout sample_info returns fresh index and time lists.

        Test ID: TQ01q
        Given: A metadata result for training b's rollout.
        When: Overwrite each returned input/target index and time list.
        Expect: A second call still returns the original frame indices and physical times.
        Why: Editing bookkeeping must not change the dataset's authoritative sample lineage.
        """
        datasets, _ = self.rollout()
        dataset = datasets["train"]
        expected = dataset.sample_info(0)
        changed = dataset.sample_info(0)
        for key in ("input_frames", "target_frames", "input_times", "target_times"):
            changed[key][:] = [99]
        self.assertEqual(dataset.sample_info(0), expected)

    def test_description_distinguishes_physical_channels_and_forecast_time(self):
        """This test aims to verify that trajectory_rollout describes input packing and target-time shape explicitly.

        Test ID: TQ01r
        Given: Two physical channels, a 2-by-3 grid, history two and horizon two.
        When: Inspect the returned description and dataset history/horizon attributes.
        Expect: Physical shape [2,2,3], packed shape [4,2,3], target shape [2,2,2,3] and preserved units/grid metadata.
        Why: Model setup must not confuse forecast steps with either physical or history-packed channels.
        """
        datasets, description = self.rollout()
        self.assertEqual(description, {
            "shape": [2, 2, 3], "input_shape": [4, 2, 3], "target_shape": [2, 2, 2, 3],
            "history": 2, "horizon": 2, "time_step": 0.25,
            "channel_names": ["u", "v"], "unit": "1", "channel_units": None,
            "coordinate_units": {"time": "s", "x": "m", "y": "m"},
            "x": [0.0, 0.5], "y": [0.0, 0.25, 0.5],
        })
        self.assertEqual(datasets["train"].history, 2)
        self.assertEqual(datasets["train"].horizon, 2)

    def test_dataloader_collates_float32_sequences_with_a_forecast_axis(self):
        """This test aims to verify that ordinary DataLoader collation preserves the rollout batch contract.

        Test ID: TQ01s
        Given: Two float64 training trajectories with history two, horizon two and two physical channels.
        When: Read a batch of both rollout samples.
        Expect: Float32 input shape (2,4,2,3) and target shape (2,2,2,2,3).
        Why: Sequence batches must expose a separate future-time dimension without leaking float64 source precision.
        """
        datasets, _ = self.rollout()
        inputs, targets = next(iter(DataLoader(datasets["train"], batch_size=2)))
        self.assertEqual(inputs.shape, (2, 4, 2, 3))
        self.assertEqual(targets.shape, (2, 2, 2, 2, 3))
        self.assertEqual(inputs.dtype, torch.float32)
        self.assertEqual(targets.dtype, torch.float32)

    def test_different_absolute_time_origins_preserve_each_sequences_times(self):
        """This test aims to verify that trajectory_rollout allows equal observation intervals with different time origins.

        Test ID: TQ01t
        Given: Validation c begins at time ten while training begins at zero, both with quarter-second intervals.
        When: Construct training and validation rollouts together.
        Expect: Shared interval .25 and validation input times [10,10.25], target times [10.5,10.75].
        Why: Autonomous dynamics share a prediction interval without requiring matching absolute start times.
        """
        coordinates = dict(self.c.fields["state"].coordinates)
        coordinates["time"] = np.array([10.0, 10.25, 10.5, 10.75])
        changed = scientific_record("c", 200, field_options={"coordinates": coordinates})
        datasets, description = self.rollout(records=self.replace(changed), roles=("train", "val"))
        self.assertEqual(description["time_step"], 0.25)
        self.assertEqual(datasets["val"].sample_info(0)["input_times"], [10.0, 10.25])
        self.assertEqual(datasets["val"].sample_info(0)["target_times"], [10.5, 10.75])

    def test_negative_index_selects_the_same_sequence_and_metadata(self):
        """This test aims to verify that rollout tensor and metadata access share Python negative indexing.

        Test ID: TQ01u
        Given: Two training sequences ordered b,a.
        When: Read index minus one and index one.
        Expect: Exactly equal tensors and metadata for record a.
        Why: A lineage audit must identify the same sequence as the tensor retrieval operation.
        """
        datasets, _ = self.rollout()
        dataset = datasets["train"]
        for actual, expected in zip(dataset[-1], dataset[1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(dataset.sample_info(-1), dataset.sample_info(1))


class TrajectoryRolloutValidationTests(RolloutFixture):
    def test_horizon_requires_an_explicit_argument(self):
        """This test aims to verify that trajectory_rollout does not guess a forecast horizon.

        Test ID: TQ02a
        Given: Valid records and a saved fold, but no horizon argument.
        When: Call trajectory_rollout with only a field and history.
        Expect: TypeError identifying the missing horizon argument.
        Why: Changing record durations must not silently change the number of forecast steps being trained.
        """
        with self.assertRaisesRegex(TypeError, "horizon"):
            trajectory_rollout(self.records, self.fold, field="state", history=2)

    def test_horizon_requires_an_exact_python_integer(self):
        """This test aims to verify that trajectory_rollout rejects non-integer horizon values.

        Test ID: TQ02b
        Given: Horizon True, 2.0, '2', None or NumPy integer two.
        When: Construct rollout datasets.
        Expect: TypeError naming horizon.
        Why: A forecast-frame count must not depend on implicit coercion or boolean interpretation.
        """
        for horizon in (True, 2.0, "2", None, np.int64(2)):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(TypeError, "horizon"):
                self.rollout(horizon=horizon)

    def test_horizon_must_be_positive(self):
        """This test aims to verify that trajectory_rollout rejects empty or negative forecasts.

        Test ID: TQ02c
        Given: Horizon zero or minus one.
        When: Construct rollout datasets.
        Expect: ValueError naming horizon.
        Why: Every training sequence needs at least one future target.
        """
        for horizon in (0, -1):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "horizon"):
                self.rollout(horizon=horizon)

    def test_history_requires_an_exact_python_integer(self):
        """This test aims to verify that trajectory_rollout rejects non-integer history lengths.

        Test ID: TQ02d
        Given: History True, 2.0, '2', None or NumPy integer two.
        When: Construct rollout datasets.
        Expect: TypeError naming history.
        Why: Input-frame count must be explicit before time is packed into channels.
        """
        for history in (True, 2.0, "2", None, np.int64(2)):
            with self.subTest(history=history), self.assertRaisesRegex(TypeError, "history"):
                self.rollout(history=history)

    def test_history_must_be_positive(self):
        """This test aims to verify that trajectory_rollout rejects empty or negative observed histories.

        Test ID: TQ02e
        Given: History zero or minus one.
        When: Construct rollout datasets.
        Expect: ValueError naming history.
        Why: Forecasting must start from at least one observed frame.
        """
        for history in (0, -1):
            with self.subTest(history=history), self.assertRaisesRegex(ValueError, "history"):
                self.rollout(history=history)

    def test_field_name_must_be_nonblank(self):
        """This test aims to verify that trajectory_rollout requires an explicit field name.

        Test ID: TQ02f
        Given: A blank, whitespace, None or integer field name.
        When: Construct rollout datasets.
        Expect: ValueError naming field.
        Why: Selecting an arbitrary field could confuse evolving state with coefficients.
        """
        for field in ("", " ", None, 1):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "field"):
                self.rollout(field=field)

    def test_role_selection_must_not_be_empty(self):
        """This test aims to verify that trajectory_rollout rejects an empty role selection.

        Test ID: TQ02g
        Given: An empty tuple of requested roles.
        When: Construct rollout datasets.
        Expect: ValueError explaining that roles must not be empty.
        Why: An empty selection cannot supply the scientific description required for training.
        """
        with self.assertRaisesRegex(ValueError, "roles must not be empty"):
            self.rollout(roles=())

    def test_role_names_must_be_known(self):
        """This test aims to verify that trajectory_rollout rejects unknown role names.

        Test ID: TQ02h
        Given: A requested role validation, tst, None or integer one.
        When: Construct rollout datasets.
        Expect: ValueError listing train, val and test.
        Why: A misspelled role must not silently change which scientific records are selected.
        """
        for role in ("validation", "tst", None, 1):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "train, val or test"):
                self.rollout(roles=(role,))

    def test_roles_cannot_be_a_bare_string(self):
        """This test aims to verify that trajectory_rollout rejects a string in place of role names.

        Test ID: TQ02i
        Given: roles='train'.
        When: Construct rollout datasets.
        Expect: TypeError naming roles.
        Why: Iterating over characters must not be accepted as scientific role selection.
        """
        with self.assertRaisesRegex(TypeError, "roles"):
            self.rollout(roles="train")

    def test_requested_roles_must_be_unique(self):
        """This test aims to verify that trajectory_rollout rejects duplicate requested roles.

        Test ID: TQ02j
        Given: Requested roles train,train.
        When: Construct rollout datasets.
        Expect: ValueError naming duplicates.
        Why: A later dictionary assignment must not silently overwrite a previously built role.
        """
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.rollout(roles=("train", "train"))

    def test_short_record_is_rejected_without_cross_record_padding(self):
        """This test aims to verify that trajectory_rollout rejects records shorter than history plus horizon.

        Test ID: TQ02k
        Given: Training b has three frames, a has four, and history two plus horizon two requires four.
        When: Construct rollout datasets.
        Expect: ValueError naming b and the required frame count.
        Why: The missing target must not be padded, silently dropped or borrowed from another trajectory.
        """
        changed = scientific_record("b", 100, frames=3)
        with self.assertRaisesRegex(ValueError, "record 'b'.*4.*frames"):
            self.rollout(records=self.replace(changed))

    def test_fold_requires_membership_type(self):
        """This test aims to verify that trajectory_rollout requires an explicit FoldMembership object.

        Test ID: TQ02l
        Given: A plain dictionary in place of the saved fold.
        When: Construct rollout datasets.
        Expect: TypeError naming FoldMembership.
        Why: Ambiguous containers must not bypass authoritative role separation.
        """
        with self.assertRaisesRegex(TypeError, "FoldMembership"):
            self.rollout(fold={})

    def test_duplicate_catalog_ids_fail_before_field_access(self):
        """This test aims to verify that trajectory_rollout rejects duplicate catalog identities before reading fields.

        Test ID: TQ02m
        Given: Catalog b appears twice and every record raises on field access.
        When: Construct default training rollouts.
        Expect: ValueError identifying duplicate record b before any payload access.
        Why: Dictionary replacement must not hide ambiguous trajectories or alter sample weighting.
        """
        records = tuple(UnreadableRecord(record) for record in (*self.records, self.b))
        with self.assertRaisesRegex(ValueError, "duplicate record ID 'b'"):
            self.rollout(records=records)

    def test_missing_held_out_reference_fails_before_field_access(self):
        """This test aims to verify that trajectory_rollout checks held-out membership references even for train-only selection.

        Test ID: TQ02n
        Given: Test d is absent and all remaining records raise on field access.
        When: Construct default training rollouts.
        Expect: ValueError naming missing test record d before reading any fields.
        Why: Selecting training alone must not conceal a broken saved partition catalog.
        """
        records = tuple(UnreadableRecord(record) for record in self.records if record.record_id != "d")
        with self.assertRaisesRegex(ValueError, "test record 'd'.*missing"):
            self.rollout(records=records)

    def test_changed_held_out_group_fails_before_field_access(self):
        """This test aims to verify that trajectory_rollout checks catalog group identities before field access.

        Test ID: TQ02o
        Given: Validation c now declares group-b instead of saved group-c and all payloads are unreadable.
        When: Construct default training rollouts.
        Expect: ValueError naming c's changed group_id before reading a field.
        Why: Changing lineage must not make related validation data appear independent of training.
        """
        changed = scientific_record("c", group_id="group-b")
        records = tuple(UnreadableRecord(record) for record in self.replace(changed))
        with self.assertRaisesRegex(ValueError, "record 'c'.*group_id"):
            self.rollout(records=records)

    def test_record_overlap_between_any_roles_fails_before_field_access(self):
        """This test aims to verify that trajectory_rollout rejects repeated record identities across every role pair.

        Test ID: TQ02p
        Given: A forged fold shares one record across train/val, train/test or val/test; every payload is unreadable.
        When: Construct train-only rollouts.
        Expect: ValueError reporting the shared record before reading any field, including for val/test overlap.
        Why: Cross-role leakage must be rejected globally even when only one role supplies the current sequences.
        """
        records = tuple(UnreadableRecord(record) for record in self.records)
        for source, destination in (("train", "val"), ("train", "test"), ("val", "test")):
            fold = copy.copy(self.fold)
            reference = getattr(fold, source)[0]
            object.__setattr__(fold, destination, (reference,))
            with self.subTest(roles=(source, destination)), self.assertRaisesRegex(ValueError, f"record '{reference.record_id}'.*both"):
                self.rollout(records=records, fold=fold)

    def test_group_overlap_between_any_roles_fails_before_field_access(self):
        """This test aims to verify that trajectory_rollout rejects related groups across every role pair.

        Test ID: TQ02q
        Given: A forged fold assigns distinct records in train/val, train/test or val/test to one group; fields are unreadable.
        When: Construct train-only rollouts.
        Expect: ValueError identifying a crossing scientific group before any payload access.
        Why: Distinct record IDs do not make related trajectory fragments independent evaluation examples.
        """
        records = tuple(UnreadableRecord(record) for record in self.records)
        for source, destination in (("train", "val"), ("train", "test"), ("val", "test")):
            fold = copy.copy(self.fold)
            source_ref = getattr(fold, source)[0]
            destination_ref = getattr(fold, destination)[0]
            object.__setattr__(fold, destination, (RecordRef(destination_ref.record_id, source_ref.group_id),))
            with self.subTest(roles=(source, destination)), self.assertRaisesRegex(ValueError, f"group '{source_ref.group_id}'.*crosses"):
                self.rollout(records=records, fold=fold)

    def test_repeated_references_in_any_role_fail_before_field_access(self):
        """This test aims to verify that trajectory_rollout rechecks duplicate references inside every saved role.

        Test ID: TQ02r
        Given: A forged fold repeats its first train, val or test reference and every payload is unreadable.
        When: Construct train-only rollouts.
        Expect: ValueError naming the record occurring twice before any field access.
        Why: Duplicates must not change trajectory weighting or hide errors in held-out memberships.
        """
        records = tuple(UnreadableRecord(record) for record in self.records)
        for role in ("train", "val", "test"):
            fold = copy.copy(self.fold)
            reference = getattr(fold, role)[0]
            object.__setattr__(fold, role, (reference, reference))
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, f"record '{reference.record_id}'.*2 times"):
                self.rollout(records=records, fold=fold)

    def test_missing_selected_field_names_the_record(self):
        """This test aims to verify that trajectory_rollout reports a missing selected field explicitly.

        Test ID: TQ02s
        Given: Training b contains coefficient but no state field.
        When: Request state rollouts.
        Expect: ValueError naming record b and field state.
        Why: Automatic field substitution could train on a different scientific quantity.
        """
        changed = scientific_record("b", field_name="coefficient")
        with self.assertRaisesRegex(ValueError, "record 'b'.*state"):
            self.rollout(records=self.replace(changed))

    def test_axis_order_must_declare_time_channel_x_y(self):
        """This test aims to verify that trajectory_rollout rejects a spatial-axis permutation.

        Test ID: TQ02t
        Given: Training b declares time,channel,y,x with matching coordinate-vector lengths.
        When: Construct rollout datasets.
        Expect: ValueError naming b and the required time/channel/x/y declaration.
        Why: Silently reinterpreting the final dimensions would rotate the model's physical input geometry.
        """
        coordinates = dict(self.b.fields["state"].coordinates)
        coordinates["x"], coordinates["y"] = coordinates["y"], coordinates["x"]
        changed = scientific_record("b", field_options={"axes": ("time", "channel", "y", "x"), "coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'b'.*time/channel/x/y"):
            self.rollout(records=self.replace(changed))

    def test_observation_intervals_must_be_uniform_within_a_sequence(self):
        """This test aims to verify that trajectory_rollout rejects unequal physical steps within a selected trajectory.

        Test ID: TQ02u
        Given: Training b has increasing times [0,.25,.5,1.0].
        When: Construct a two-step rollout.
        Expect: ValueError naming b's nonuniform time step.
        Why: Every recursive prediction must represent the same physical interval when time is not an input feature.
        """
        coordinates = dict(self.b.fields["state"].coordinates)
        coordinates["time"] = np.array([0.0, 0.25, 0.5, 1.0])
        changed = scientific_record("b", field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'b'.*uniform time step"):
            self.rollout(records=self.replace(changed))

    def test_observation_intervals_must_agree_across_selected_roles(self):
        """This test aims to verify that trajectory_rollout rejects different prediction intervals in selected roles.

        Test ID: TQ02v
        Given: Validation c has half-second observations while training has quarter-second observations.
        When: Construct training and validation rollout datasets.
        Expect: ValueError naming c's different time step.
        Why: Evaluation targets must represent the same physical advance as the training targets.
        """
        coordinates = dict(self.c.fields["state"].coordinates)
        coordinates["time"] = np.array([0.0, 0.5, 1.0, 1.5])
        changed = scientific_record("c", field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'c'.*different time step"):
            self.rollout(records=self.replace(changed), roles=("train", "val"))

    def test_channel_names_must_agree_between_selected_records(self):
        """This test aims to verify that trajectory_rollout rejects different physical channel ordering.

        Test ID: TQ02w
        Given: Training a names channels v,u while training b uses u,v.
        When: Construct training rollouts.
        Expect: ValueError naming a's channel disagreement.
        Why: Equal array shapes must not hide that one record stores different component meanings.
        """
        changed = scientific_record("a", field_options={"channel_names": ("v", "u")})
        with self.assertRaisesRegex(ValueError, "record 'a'.*channels"):
            self.rollout(records=self.replace(changed))

    def test_float32_overflow_is_rejected_in_inputs_or_future_targets(self):
        """This test aims to verify that trajectory_rollout rejects observations outside float32 range.

        Test ID: TQ02x
        Given: Training b contains finite float64 value 1e100 in either an input frame or the final target frame.
        When: Construct rollout datasets.
        Expect: ValueError naming b and float32 representability.
        Why: Precision conversion must not silently create infinite model inputs or future targets.
        """
        for frame in (0, 3):
            values = self.b.fields["state"].values.copy()
            values[frame, 0, 0, 0] = 1e100
            changed = scientific_record("b", values=values)
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "record 'b'.*float32"):
                self.rollout(records=self.replace(changed))

    def test_out_of_range_indices_do_not_wrap_to_another_record(self):
        """This test aims to verify that rollout tensor and metadata access reject unavailable sample indices.

        Test ID: TQ02y
        Given: Two training rollout samples.
        When: Request index two or minus three through tensor and metadata access.
        Expect: IndexError for each unavailable index.
        Why: An invalid sample index must not silently select another scientific trajectory.
        """
        datasets, _ = self.rollout()
        dataset = datasets["train"]
        for index in (2, -3):
            for operation in (dataset.__getitem__, dataset.sample_info):
                with self.subTest(index=index, operation=operation.__name__), self.assertRaises(IndexError):
                    operation(index)


if __name__ == "__main__":
    unittest.main()
