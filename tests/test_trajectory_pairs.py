"""Verify next-frame slicing, scientific metadata and saved-role separation."""

import copy
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datum import FoldMembership, RecordRef
from datum.records import Field, Record
from spectralop.training.trajectory_pairs import trajectory_pairs


def scientific_record(
    record_id, offset=0, *, values=None, field_options=None, field_name="state",
    group_id=None, frames=4,
):
    """Build finite rectangular two-channel trajectories with explicit identities."""
    if values is None:
        values = np.arange(frames * 12, dtype=np.float64).reshape(frames, 2, 2, 3) + offset
    options = {
        "axes": ("time", "channel", "x", "y"),
        "channel_axis": "channel", "channel_names": ("u", "v"),
        "evolution_axis": "time", "unit": "1",
        "coordinates": {
            "time": np.arange(len(values), dtype=np.float64) * 0.25,
            "x": np.array([0.0, 0.5]), "y": np.array([0.0, 0.25, 0.5]),
        },
        "coordinate_units": {"time": "s", "x": "m", "y": "m"},
    }
    options.update(field_options or {})
    return Record(
        record_id, group_id or f"group-{record_id}", "fixture",
        {field_name: Field(values, **options)},
    )


class UnreadableRecord:
    """Expose identity while making any field access fail the test."""

    def __init__(self, record):
        self.record_id = record.record_id
        self.group_id = record.group_id

    @property
    def fields(self):
        raise AssertionError("unselected fields were accessed")


class PairFixture(unittest.TestCase):
    def setUp(self):
        self.a = scientific_record("a")
        self.b = scientific_record("b", 100)
        self.c = scientific_record("c", 200)
        self.d = scientific_record("d", 300)
        self.records = (self.c, self.a, self.d, self.b)
        self.fold = FoldMembership(0, (self.b.ref, self.a.ref), (self.c.ref,), (self.d.ref,))

    def replace(self, record):
        return tuple(record if old.record_id == record.record_id else old for old in self.records)

    def pairs(self, *, records=None, fold=None, **options):
        options.setdefault("history", 1)
        return trajectory_pairs(
            self.records if records is None else records,
            self.fold if fold is None else fold,
            field="state", **options,
        )


class TrajectoryPairTests(PairFixture):
    def test_default_history_uses_ten_input_frames(self):
        """This test aims to verify that trajectory_pairs defaults to ten-frame input histories.

        Test ID: TP01ad
        Given: Four twelve-frame trajectories with two physical channels per frame.
        When: Construct datasets without supplying history and inspect the first training pair.
        Expect: Four training pairs; the first packs frames zero through nine into twenty channels and targets frame ten.
        Why: The public slicer and experiment configuration must use the same default temporal context.
        """
        records = tuple(scientific_record(record.record_id, frames=12) for record in self.records)
        datasets, description = trajectory_pairs(records, self.fold, field="state")
        self.assertEqual(description["history"], 10)
        self.assertEqual(len(datasets["train"]), 4)
        inputs, target = datasets["train"][0]
        self.assertEqual(inputs.shape, (20, 2, 3))
        self.assertEqual(target[0, 0, 0].item(), 120)
        self.assertEqual(datasets["train"].sample_info(0)["input_frames"], list(range(10)))

    def test_single_frame_values_follow_saved_record_and_time_order(self):
        """This test aims to verify that trajectory_pairs returns every adjacent frame in saved role order.

        Test ID: TP01a
        Given: Four-frame trajectories in catalog order c,a,d,b and training order b,a.
        When: Explicitly build history-one datasets.
        Expect: Six training pairs, with b's 0-to-1, 1-to-2 and 2-to-3 pairs before a's pairs.
        Why: Sorting catalog entries or skipping an endpoint would change the training examples.
        """
        datasets, _ = self.pairs()
        first = torch.tensor(
            [[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]], dtype=torch.float32,
        )
        self.assertEqual(len(datasets["train"]), 6)
        for index, offset in enumerate((100, 112, 124, 0, 12, 24)):
            inputs, target = datasets["train"][index]
            torch.testing.assert_close(inputs, first + offset, rtol=0, atol=0)
            torch.testing.assert_close(target, first + offset + 12, rtol=0, atol=0)

    def test_history_packs_oldest_time_then_physical_channels(self):
        """This test aims to verify that trajectory_pairs packs history channels in chronological order.

        Test ID: TP01b
        Given: Four-frame trajectories with two channels on a rectangular 2-by-3 grid.
        When: Read the first training sample with history two.
        Expect: Input channels contain b.frame0.u, b.frame0.v, b.frame1.u, b.frame1.v; target is frame two.
        Why: Reversing time, interleaving channels or transposing space would train a different operator.
        """
        datasets, _ = self.pairs(history=2)
        inputs, target = datasets["train"][0]
        expected = torch.tensor([
            [[100, 101, 102], [103, 104, 105]],
            [[106, 107, 108], [109, 110, 111]],
            [[112, 113, 114], [115, 116, 117]],
            [[118, 119, 120], [121, 122, 123]],
        ], dtype=torch.float32)
        torch.testing.assert_close(inputs, expected, rtol=0, atol=0)
        torch.testing.assert_close(target, expected[:2] + 24, rtol=0, atol=0)

    def test_history_count_is_number_of_input_frames(self):
        """This test aims to verify that trajectory_pairs creates T-minus-history samples per trajectory.

        Test ID: TP01c
        Given: Two training trajectories with four frames each.
        When: Request history lengths one, two and three.
        Expect: Training sample counts six, four and two respectively.
        Why: Counting prior frames instead of all input frames creates an off-by-one window.
        """
        for history, count in ((1, 6), (2, 4), (3, 2)):
            with self.subTest(history=history):
                datasets, _ = self.pairs(history=history)
                self.assertEqual(len(datasets["train"]), count)

    def test_final_complete_history_predicts_last_frame(self):
        """This test aims to verify that trajectory_pairs retains the final complete history window.

        Test ID: TP01d
        Given: A four-frame validation trajectory and history three.
        When: Read its sole sample.
        Expect: Input frames zero, one and two predict target frame three.
        Why: Requiring a frame after the target would wrongly discard the last observation.
        """
        datasets, _ = self.pairs(history=3)
        self.assertEqual(datasets["val"].sample_info(0)["input_frames"], [0, 1, 2])
        self.assertEqual(datasets["val"].sample_info(0)["target_frame"], 3)
        self.assertEqual(datasets["val"][0][1][0, 0, 0].item(), 236)

    def test_windows_never_cross_record_boundaries(self):
        """This test aims to verify that trajectory_pairs never joins neighboring trajectory records.

        Test ID: TP01e
        Given: Training record b contains only 100 and record a contains only -100.
        When: Build history-three windows for saved order b,a.
        Expect: Exactly two samples, each with one identical sentinel in every input and target value.
        Why: Concatenating trajectories before slicing would fabricate histories across independent solutions.
        """
        records = tuple(
            scientific_record(record.record_id, values=np.full((4, 2, 2, 3), sentinel))
            for record, sentinel in ((self.a, -100), (self.b, 100), (self.c, 200), (self.d, 300))
        )
        datasets, _ = self.pairs(records=records, history=3)
        self.assertEqual(len(datasets["train"]), 2)
        for sample, sentinel in zip(datasets["train"], (100, -100)):
            for values in sample:
                self.assertTrue(torch.all(values == sentinel))

    def test_variable_trajectory_lengths_keep_all_complete_samples(self):
        """This test aims to verify that trajectory_pairs allows different trajectory lengths.

        Test ID: TP01f
        Given: Training b has five frames while training a and validation c have four.
        When: Build history-two windows.
        Expect: Five training samples and two validation samples, ending b's samples at target four.
        Why: Duration differences need not discard observations or cause cross-record padding.
        """
        datasets, _ = self.pairs(records=self.replace(scientific_record("b", 100, frames=5)), history=2)
        self.assertEqual(len(datasets["train"]), 5)
        self.assertEqual(len(datasets["val"]), 2)
        self.assertEqual(datasets["train"].sample_info(2)["target_frame"], 4)

    def test_roles_retain_saved_record_and_group_membership(self):
        """This test aims to verify that trajectory_pairs assigns samples exclusively to their saved role.

        Test ID: TP01g
        Given: Training b,a, validation c and test d are disjoint saved memberships.
        When: Explicitly construct all three roles.
        Expect: Every sample's record and group match its role, with disjoint identities between roles.
        Why: Splitting overlapping windows instead of whole trajectories would leak information across evaluation roles.
        """
        datasets, _ = self.pairs(roles=("train", "val", "test"))
        for role, ids in (("train", {"a", "b"}), ("val", {"c"}), ("test", {"d"})):
            dataset = datasets[role]
            infos = [dataset.sample_info(index) for index in range(len(dataset))]
            self.assertEqual(dataset.role, role)
            self.assertEqual({info["record_id"] for info in infos}, ids)
            self.assertEqual({info["group_id"] for info in infos}, {f"group-{value}" for value in ids})

    def test_related_records_remain_separate_windows_in_one_role(self):
        """This test aims to verify that trajectory_pairs accepts related records within one saved role.

        Test ID: TP01h
        Given: Training a and b share group 'related', while validation and test use other groups.
        When: Build history-two samples from the valid fold.
        Expect: Four training samples retaining their separate a/b record identities and common group.
        Why: Related fragments must stay together without being joined into an artificial trajectory.
        """
        a = scientific_record("a", group_id="related")
        b = scientific_record("b", 100, group_id="related")
        fold = FoldMembership(0, (b.ref, a.ref), (self.c.ref,), (self.d.ref,))
        datasets, _ = self.pairs(records=(a, b, self.c, self.d), fold=fold, history=2)
        infos = [datasets["train"].sample_info(index) for index in range(4)]
        self.assertEqual([info["record_id"] for info in infos], ["b", "b", "a", "a"])
        self.assertEqual({info["group_id"] for info in infos}, {"related"})

    def test_default_roles_do_not_read_test_fields(self):
        """This test aims to verify that trajectory_pairs leaves test payloads untouched by default.

        Test ID: TP01i
        Given: Test record d exposes valid identities but raises if its fields are read.
        When: Construct default training and validation datasets.
        Expect: Both datasets succeed and no test dataset is returned.
        Why: Test values must not contribute to fitting, validation selection or training preprocessing.
        """
        datasets, _ = self.pairs(records=self.replace(UnreadableRecord(self.d)))
        self.assertEqual(set(datasets), {"train", "val"})
        self.assertEqual(len(datasets["train"]), 6)
        self.assertEqual(len(datasets["val"]), 3)

    def test_explicit_test_role_does_not_read_development_fields(self):
        """This test aims to verify that trajectory_pairs constructs test samples only when requested.

        Test ID: TP01j
        Given: Train/validation records raise on field access and test d is readable.
        When: Request roles containing only test.
        Expect: Three test samples from d and no development datasets.
        Why: Evaluation selection must use its saved role without requiring training payloads.
        """
        records = tuple(record if record.record_id == "d" else UnreadableRecord(record) for record in self.records)
        datasets, _ = self.pairs(records=records, roles=("test",))
        self.assertEqual(set(datasets), {"test"})
        self.assertEqual(len(datasets["test"]), 3)
        self.assertEqual(datasets["test"][0][0][0, 0, 0].item(), 300)

    def test_validation_value_changes_do_not_change_training_samples(self):
        """This test aims to verify that trajectory_pairs isolates training values from validation values.

        Test ID: TP01k
        Given: Every value of validation c is changed to 1e10 with its metadata unchanged.
        When: Build history-two pairs before and after that replacement.
        Expect: Exactly equal training samples and validation samples containing the new sentinel.
        Why: Held-out values must never influence training inputs or fitted preprocessing.
        """
        expected, _ = self.pairs(history=2)
        changed = scientific_record("c", values=np.full((4, 2, 2, 3), 1e10))
        actual, _ = self.pairs(records=self.replace(changed), history=2)
        for index in range(len(expected["train"])):
            for result, reference in zip(actual["train"][index], expected["train"][index]):
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
        for values in actual["val"][0]:
            self.assertTrue(torch.all(values == 1e10))

    def test_sample_target_does_not_enter_its_input_history(self):
        """This test aims to verify that trajectory_pairs excludes each sample's target from its own inputs.

        Test ID: TP01l
        Given: Frame two of training b changes to -700 while its earlier frames stay fixed.
        When: Compare the first history-two sample before and after the change.
        Expect: Identical input history and a target containing -700.
        Why: Using the target to construct the same sample's inputs would leak the answer.
        """
        expected, _ = self.pairs(history=2)
        values = self.b.fields["state"].values.copy()
        values[2] = -700
        actual, _ = self.pairs(records=self.replace(scientific_record("b", values=values)), history=2)
        torch.testing.assert_close(actual["train"][0][0], expected["train"][0][0], rtol=0, atol=0)
        self.assertTrue(torch.all(actual["train"][0][1] == -700))

    def test_later_same_role_history_can_use_an_earlier_target(self):
        """This test aims to verify that trajectory_pairs retains valid overlap between consecutive samples.

        Test ID: TP01m
        Given: A four-frame training trajectory with history two.
        When: Compare the first target and the last two channels of the second input.
        Expect: Equal frame-two values, still belonging to the same trajectory and role.
        Why: Same-role temporal overlap is valid and must not be mistaken for cross-role leakage.
        """
        datasets, _ = self.pairs(history=2)
        torch.testing.assert_close(datasets["train"][0][1], datasets["train"][1][0][-2:], rtol=0, atol=0)

    def test_input_mutation_cannot_change_overlapping_or_repeated_reads(self):
        """This test aims to verify that trajectory_pairs returns independent writable input tensors.

        Test ID: TP01n
        Given: Two overlapping history-two samples from immutable training b.
        When: Change frame one's first value in the first returned input to -999.
        Expect: Raw b, a repeated first read and the overlapping second read retain value 112.
        Why: Augmentation must not contaminate another training sample through shared storage.
        """
        datasets, _ = self.pairs(history=2)
        inputs, _ = datasets["train"][0]
        inputs[2, 0, 0] = -999
        self.assertEqual(self.b.fields["state"].values[1, 0, 0, 0], 112)
        self.assertEqual(datasets["train"][0][0][2, 0, 0].item(), 112)
        self.assertEqual(datasets["train"][1][0][0, 0, 0].item(), 112)

    def test_target_mutation_cannot_change_later_inputs(self):
        """This test aims to verify that trajectory_pairs returns targets without shared writable storage.

        Test ID: TP01o
        Given: First target frame two also appears in the next sample's input history.
        When: Replace the returned first target with -999.
        Expect: Repeated target access and later input channels retain their original frame-two values.
        Why: Target-side transforms must not alter future inputs through temporal overlap.
        """
        datasets, _ = self.pairs(history=2)
        _, target = datasets["train"][0]
        target[:] = -999
        self.assertEqual(datasets["train"][0][1][0, 0, 0].item(), 124)
        self.assertEqual(datasets["train"][1][0][2, 0, 0].item(), 124)

    def test_lineage_reports_exact_indices_and_physical_times(self):
        """This test aims to verify that sample_info identifies every observation used by a sample.

        Test ID: TP01p
        Given: Training b has quarter-second observations and history two.
        When: Read metadata for its second sample.
        Expect: Record b, group-b, input frames [1,2] at [.25,.5] and target frame 3 at .75.
        Why: Tensor shapes alone cannot reconstruct the scientific origin of training examples.
        """
        datasets, _ = self.pairs(history=2)
        self.assertEqual(datasets["train"].sample_info(1), {
            "record_id": "b", "group_id": "group-b", "input_frames": [1, 2],
            "target_frame": 3, "input_times": [0.25, 0.5], "target_time": 0.75,
        })

    def test_lineage_lists_are_owned_by_each_result(self):
        """This test aims to verify that sample_info returns independently owned index and time lists.

        Test ID: TP01q
        Given: A metadata result for the first history-two sample.
        When: Mutate its input frame and physical-time lists.
        Expect: A repeated metadata call still reports [0,1] and [0,.25].
        Why: Experiment bookkeeping must not mutate the dataset's authoritative sample lineage.
        """
        datasets, _ = self.pairs(history=2)
        info = datasets["train"].sample_info(0)
        info["input_frames"][0] = 99
        info["input_times"][0] = 99
        repeated = datasets["train"].sample_info(0)
        self.assertEqual(repeated["input_frames"], [0, 1])
        self.assertEqual(repeated["input_times"], [0.0, 0.25])

    def test_description_reports_packed_and_physical_shapes(self):
        """This test aims to verify that trajectory_pairs describes packed inputs and scientific target channels.

        Test ID: TP01r
        Given: Two channels on a 2-by-3 grid, quarter-second observations and history two.
        When: Build datasets and inspect their shared description.
        Expect: Input shape [4,2,3], target shape [2,2,3], history two and unchanged channel/grid/unit metadata.
        Why: Model dimensions and reproducibility records must distinguish history channels from physical channels.
        """
        _, description = self.pairs(history=2)
        self.assertEqual(description, {
            "shape": [2, 2, 3], "input_shape": [4, 2, 3], "history": 2,
            "time_step": 0.25, "channel_names": ["u", "v"], "unit": "1",
            "channel_units": None, "coordinate_units": {"time": "s", "x": "m", "y": "m"},
            "x": [0.0, 0.5], "y": [0.0, 0.25, 0.5],
        })

    def test_absolute_time_origins_may_differ(self):
        """This test aims to verify that trajectory_pairs permits different absolute time origins.

        Test ID: TP01s
        Given: Validation c begins at time 10 with the same quarter-second intervals as training.
        When: Build history-two samples.
        Expect: Shared time_step .25 and validation metadata preserving input times [10,10.25] and target 10.5.
        Why: Equal autonomous prediction intervals do not require every trajectory to start at the same time.
        """
        coordinates = dict(self.c.fields["state"].coordinates)
        coordinates["time"] = np.array([10.0, 10.25, 10.5, 10.75])
        changed = scientific_record("c", 200, field_options={"coordinates": coordinates})
        datasets, description = self.pairs(records=self.replace(changed), history=2)
        self.assertEqual(description["time_step"], 0.25)
        self.assertEqual(datasets["val"].sample_info(0)["input_times"], [10.0, 10.25])
        self.assertEqual(datasets["val"].sample_info(0)["target_time"], 10.5)

    def test_float64_coordinate_rounding_does_not_reject_uniform_steps(self):
        """This test aims to verify that trajectory_pairs tolerates rounding in regularly sampled physical times.

        Test ID: TP01t
        Given: Time vectors arange(4)*.1 and 10+arange(4)*.1 differ slightly in their float64 intervals.
        When: Construct history-two samples together.
        Expect: Successful selection with a time step equal to .1 within relative tolerance 1e-10.
        Why: Exact subtraction equality would reject a common uniform grid because of representation error.
        """
        records = []
        for record in self.records:
            coordinates = dict(record.fields["state"].coordinates)
            coordinates["time"] = np.arange(4, dtype=np.float64) * 0.1 + (10 if record.record_id == "c" else 0)
            records.append(scientific_record(record.record_id, field_options={"coordinates": coordinates}))
        datasets, description = self.pairs(records=records, history=2)
        self.assertEqual(len(datasets["val"]), 2)
        self.assertAlmostEqual(description["time_step"], 0.1, places=12)

    def test_record_iterators_preserve_saved_order(self):
        """This test aims to verify that trajectory_pairs uses saved memberships rather than catalog iteration order.

        Test ID: TP01u
        Given: The same catalog supplied as a reversed single-use iterator.
        When: Build history-two datasets.
        Expect: Training lineage remains b,b,a,a.
        Why: Filesystem or iterator order must not change the identity of generated training samples.
        """
        datasets, _ = self.pairs(records=reversed(self.records), history=2)
        self.assertEqual([datasets["train"].sample_info(index)["record_id"] for index in range(4)], ["b", "b", "a", "a"])

    def test_dataloader_collates_packed_inputs_and_single_targets(self):
        """This test aims to verify that trajectory_pairs works with ordinary PyTorch batch collation.

        Test ID: TP01v
        Given: History-two samples with two channels and a 2-by-3 grid.
        When: Read an unshuffled batch of three samples from DataLoader.
        Expect: Float32 input shape (3,4,2,3) and target shape (3,2,2,3).
        Why: The reusable slicer must deliver the batch contract expected by spectral training models.
        """
        datasets, _ = self.pairs(history=2)
        inputs, targets = next(iter(DataLoader(datasets["train"], batch_size=3)))
        self.assertEqual(inputs.shape, (3, 4, 2, 3))
        self.assertEqual(targets.shape, (3, 2, 2, 3))
        self.assertEqual(inputs.dtype, torch.float32)
        self.assertEqual(targets.dtype, torch.float32)

    def test_out_of_range_indices_are_rejected(self):
        """This test aims to verify that trajectory datasets reject indices outside their sample count.

        Test ID: TP01w
        Given: A history-two validation dataset containing two samples.
        When: Request tensor or metadata index two.
        Expect: IndexError instead of padding, wrapping or inventing a sample.
        Why: An out-of-range observation must not silently select a different trajectory.
        """
        datasets, _ = self.pairs(history=2)
        for operation in (datasets["val"].__getitem__, datasets["val"].sample_info):
            with self.subTest(operation=operation.__name__), self.assertRaises(IndexError):
                operation(2)

    def test_negative_indices_select_the_same_sample_and_lineage(self):
        """This test aims to verify that trajectory dataset indices follow normal Python negative indexing.

        Test ID: TP01x
        Given: A history-two validation dataset containing two samples.
        When: Read tensors and lineage at indices minus one and one.
        Expect: Exactly equal tensors and metadata for the final sample.
        Why: Tensor and lineage access must identify the same observation under standard sequence indexing.
        """
        datasets, _ = self.pairs(history=2)
        dataset = datasets["val"]
        for actual, expected in zip(dataset[-1], dataset[1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(dataset.sample_info(-1), dataset.sample_info(1))

    def test_slicing_does_not_change_global_random_streams(self):
        """This test aims to verify that trajectory_pairs leaves global random streams unchanged.

        Test ID: TP01y
        Given: Saved Python, NumPy and PyTorch CPU RNG states before dataset construction.
        When: Build history-two datasets and read every sample and its lineage.
        Expect: Every global RNG state remains exactly equal to its saved state.
        Why: Deterministic slicing must not perturb model initialization or a training sampler's random stream.
        """
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        datasets, _ = self.pairs(history=2)
        for dataset in datasets.values():
            for index in range(len(dataset)):
                dataset[index]
                dataset.sample_info(index)
        self.assertEqual(random.getstate(), python_state)
        current_numpy = np.random.get_state()
        self.assertEqual(current_numpy[0], numpy_state[0])
        np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
        self.assertEqual(current_numpy[2:], numpy_state[2:])
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)

    def test_description_preserves_channel_specific_units(self):
        """This test aims to verify that trajectory_pairs preserves distinct physical units per channel.

        Test ID: TP01z
        Given: All selected trajectories declare channel units metres and metres/second with no shared unit.
        When: Build history-two datasets and inspect their description.
        Expect: unit remains None and channel_units remains ['m','m/s'].
        Why: Packing temporal histories must not replace physical component units with invented shared units.
        """
        records = tuple(
            scientific_record(record.record_id, field_options={"unit": None, "channel_units": ("m", "m/s")})
            for record in self.records
        )
        _, description = self.pairs(records=records, history=2)
        self.assertIsNone(description["unit"])
        self.assertEqual(description["channel_units"], ["m", "m/s"])


class TrajectoryPairValidationTests(PairFixture):
    def test_history_requires_an_exact_python_integer(self):
        """This test aims to verify that trajectory_pairs rejects non-integer history lengths.

        Test ID: TP02a
        Given: History True, 1.0, '1', None or NumPy integer one.
        When: Construct next-frame datasets.
        Expect: TypeError naming history.
        Why: A frame count must be explicitly specified without coercion or boolean ambiguity.
        """
        for history in (True, 1.0, "1", None, np.int64(1)):
            with self.subTest(history=history), self.assertRaisesRegex(TypeError, "history"):
                self.pairs(history=history)

    def test_history_must_be_positive(self):
        """This test aims to verify that trajectory_pairs rejects empty or negative input histories.

        Test ID: TP02b
        Given: History zero or minus one.
        When: Construct next-frame datasets.
        Expect: ValueError naming history.
        Why: Every supervised sample needs at least one earlier input frame.
        """
        for history in (0, -1):
            with self.subTest(history=history), self.assertRaisesRegex(ValueError, "history"):
                self.pairs(history=history)

    def test_field_name_must_be_nonblank(self):
        """This test aims to verify that trajectory_pairs requires an explicit scientific field name.

        Test ID: TP02c
        Given: Field names '', whitespace, None or an integer.
        When: Construct next-frame datasets.
        Expect: ValueError naming field.
        Why: Automatically choosing a record field could mix state and coefficient arrays.
        """
        for field in ("", " ", None, 1):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "field"):
                trajectory_pairs(self.records, self.fold, field=field)

    def test_roles_must_not_be_empty(self):
        """This test aims to verify that trajectory_pairs rejects an empty role selection.

        Test ID: TP02d
        Given: No requested roles.
        When: Construct datasets.
        Expect: ValueError explaining that roles must not be empty.
        Why: An empty result cannot define a shared scientific sample description.
        """
        with self.assertRaisesRegex(ValueError, "roles must not be empty"):
            self.pairs(roles=())

    def test_roles_must_be_known_names(self):
        """This test aims to verify that trajectory_pairs rejects unrecognized role names.

        Test ID: TP02e
        Given: A requested role 'validation', 'tst', None or an integer.
        When: Construct datasets.
        Expect: ValueError listing the accepted train, val and test names.
        Why: Misspelled evaluation roles must not silently select or omit records.
        """
        for role in ("validation", "tst", None, 1):
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "train, val or test"):
                self.pairs(roles=(role,))

    def test_roles_must_be_unique(self):
        """This test aims to verify that trajectory_pairs rejects duplicate requested roles.

        Test ID: TP02f
        Given: The requested role sequence train, train.
        When: Construct datasets.
        Expect: ValueError naming duplicate roles.
        Why: A dictionary must not silently overwrite a previously assembled role.
        """
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.pairs(roles=("train", "train"))

    def test_roles_cannot_be_one_string(self):
        """This test aims to verify that trajectory_pairs rejects a bare string instead of a role sequence.

        Test ID: TP02g
        Given: roles='train' rather than ('train',).
        When: Construct datasets.
        Expect: TypeError explaining that a role-name iterable is required.
        Why: Iterating over characters must not produce confusing role errors.
        """
        with self.assertRaisesRegex(TypeError, "roles"):
            self.pairs(roles="train")

    def test_fold_requires_validated_membership_type(self):
        """This test aims to verify that trajectory_pairs requires a FoldMembership object.

        Test ID: TP02h
        Given: A plain dictionary pretending to describe fold roles.
        When: Construct datasets.
        Expect: TypeError naming FoldMembership.
        Why: Saved role validation must not be bypassed through an ambiguous container.
        """
        with self.assertRaisesRegex(TypeError, "FoldMembership"):
            self.pairs(fold={})

    def test_duplicate_catalog_record_ids_are_rejected(self):
        """This test aims to verify that trajectory_pairs rejects repeated catalog record IDs.

        Test ID: TP02i
        Given: Catalog record b appears twice, even with identical content.
        When: Construct datasets.
        Expect: ValueError identifying duplicate record b.
        Why: Building a dictionary must not silently replace an ambiguous scientific identity.
        """
        with self.assertRaisesRegex(ValueError, "duplicate record ID 'b'"):
            self.pairs(records=(*self.records, self.b))

    def test_missing_fold_reference_is_rejected_before_slicing(self):
        """This test aims to verify that trajectory_pairs checks every saved record reference before field access.

        Test ID: TP02j
        Given: Test d is absent from the catalog and all remaining fields raise if accessed.
        When: Construct the default development datasets.
        Expect: ValueError naming missing test record d before any field access.
        Why: An incomplete catalog must not be accepted merely because its missing role is held out.
        """
        records = tuple(UnreadableRecord(record) for record in self.records if record.record_id != "d")
        with self.assertRaisesRegex(ValueError, "test record 'd'.*missing"):
            self.pairs(records=records)

    def test_catalog_groups_must_match_saved_references(self):
        """This test aims to verify that trajectory_pairs rejects changed scientific group identities.

        Test ID: TP02k
        Given: Catalog record c declares group-b while its saved reference declares group-c.
        When: Construct datasets with the original saved fold.
        Expect: ValueError naming c and its different group_id.
        Why: Changed ancestry must not bypass saved cross-role group separation.
        """
        changed = scientific_record("c", 200, group_id="group-b")
        with self.assertRaisesRegex(ValueError, "record 'c'.*group_id"):
            self.pairs(records=self.replace(changed))

    def test_fold_record_overlap_is_rechecked(self):
        """This test aims to verify that trajectory_pairs rechecks disjoint record membership before slicing.

        Test ID: TP02l
        Given: A FoldMembership is deliberately corrupted so training b also appears in validation.
        When: Construct datasets.
        Expect: ValueError reporting that record b occurs in both roles.
        Why: Shared train/evaluation trajectories must fail even when an object was altered after construction.
        """
        fold = copy.copy(self.fold)
        object.__setattr__(fold, "val", (self.b.ref,))
        with self.assertRaisesRegex(ValueError, "record 'b'.*both"):
            self.pairs(fold=fold)

    def test_fold_group_overlap_is_rechecked(self):
        """This test aims to verify that trajectory_pairs rechecks scientific-group separation across roles.

        Test ID: TP02m
        Given: A corrupted fold assigns distinct validation record c to training record b's group.
        When: Construct datasets.
        Expect: ValueError naming group-b crossing train and val.
        Why: Distinct IDs do not make related trajectory fragments independent evaluation data.
        """
        fold = copy.copy(self.fold)
        object.__setattr__(fold, "val", (RecordRef("c", "group-b"),))
        with self.assertRaisesRegex(ValueError, "group 'group-b'.*crosses"):
            self.pairs(fold=fold)

    def test_duplicate_references_inside_role_are_rechecked(self):
        """This test aims to verify that trajectory_pairs rechecks uniqueness within each saved role.

        Test ID: TP02n
        Given: A corrupted fold lists training b twice.
        When: Construct datasets.
        Expect: ValueError stating that b occurs twice in training.
        Why: Repeated references must not silently overweight one trajectory's windows.
        """
        fold = copy.copy(self.fold)
        object.__setattr__(fold, "train", (self.b.ref, self.b.ref))
        with self.assertRaisesRegex(ValueError, "record 'b'.*2 times"):
            self.pairs(fold=fold)

    def test_missing_selected_field_identifies_record(self):
        """This test aims to verify that trajectory_pairs identifies a record lacking the selected field.

        Test ID: TP02o
        Given: Training b has a field named coefficient and no state field.
        When: Request state histories.
        Expect: ValueError naming record b and field state.
        Why: A different field must not be selected implicitly when assembling samples.
        """
        changed = scientific_record("b", field_name="coefficient")
        with self.assertRaisesRegex(ValueError, "record 'b'.*state"):
            self.pairs(records=self.replace(changed))

    def test_axes_must_declare_time_channel_x_y_order(self):
        """This test aims to verify that trajectory_pairs rejects undeclared spatial-axis permutations.

        Test ID: TP02p
        Given: Training b declares axes time,channel,y,x with matching coordinate lengths.
        When: Construct trajectory samples.
        Expect: ValueError naming b and the required time/channel/x/y order.
        Why: Reinterpreting axis positions would silently transpose the physical grid.
        """
        coordinates = dict(self.b.fields["state"].coordinates)
        coordinates["x"], coordinates["y"] = coordinates["y"], coordinates["x"]
        changed = scientific_record("b", field_options={"axes": ("time", "channel", "y", "x"), "coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'b'.*time/channel/x/y"):
            self.pairs(records=self.replace(changed))

    def test_evolution_axis_must_be_declared(self):
        """This test aims to verify that trajectory_pairs requires an explicit time evolution axis.

        Test ID: TP02q
        Given: Training b names a time dimension but declares no evolution axis.
        When: Construct trajectory samples.
        Expect: ValueError naming b and the trajectory declaration.
        Why: A dimension name alone does not establish ordered physical observations.
        """
        changed = scientific_record("b", field_options={"evolution_axis": None})
        with self.assertRaisesRegex(ValueError, "record 'b'.*trajectory"):
            self.pairs(records=self.replace(changed))

    def test_channel_axis_must_be_declared(self):
        """This test aims to verify that trajectory_pairs requires explicit channel semantics.

        Test ID: TP02r
        Given: Training b names a channel dimension but declares neither channel axis nor names.
        When: Construct trajectory samples.
        Expect: ValueError naming b and the required trajectory declaration.
        Why: A model channel must have a known physical component order before history packing.
        """
        changed = scientific_record("b", field_options={"channel_axis": None, "channel_names": None})
        with self.assertRaisesRegex(ValueError, "record 'b'.*trajectory"):
            self.pairs(records=self.replace(changed))

    def test_insufficient_frames_are_rejected_without_dropping_records(self):
        """This test aims to verify that trajectory_pairs rejects trajectories too short for the requested history.

        Test ID: TP02s
        Given: Training b contains two frames while history is two.
        When: Construct trajectory samples.
        Expect: ValueError naming b and the need for more than two frames.
        Why: Silently skipping short records would change the authoritative training population.
        """
        changed = scientific_record("b", frames=2)
        with self.assertRaisesRegex(ValueError, "record 'b'.*more than 2 frames"):
            self.pairs(records=self.replace(changed), history=2)

    def test_physical_coordinates_cannot_be_invented(self):
        """This test aims to verify that trajectory_pairs requires time and spatial coordinate vectors.

        Test ID: TP02t
        Given: Training b is missing one of its time, x or y coordinate vectors.
        When: Construct trajectory samples.
        Expect: ValueError naming b and the required coordinates.
        Why: Index positions cannot substitute for physical times or grid geometry.
        """
        for axis in ("time", "x", "y"):
            coordinates = dict(self.b.fields["state"].coordinates)
            del coordinates[axis]
            changed = scientific_record("b", field_options={"coordinates": coordinates})
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, "record 'b'.*coordinates"):
                self.pairs(records=self.replace(changed))

    def test_each_trajectory_requires_uniform_observation_intervals(self):
        """This test aims to verify that trajectory_pairs rejects unequal physical steps within a trajectory.

        Test ID: TP02u
        Given: Training b has increasing times [0,.25,.5,1.0].
        When: Construct next-frame samples.
        Expect: ValueError naming b and its nonuniform time step.
        Why: The input contains no time-step feature to distinguish .25-second from .5-second predictions.
        """
        coordinates = dict(self.b.fields["state"].coordinates)
        coordinates["time"] = np.array([0.0, 0.25, 0.5, 1.0])
        changed = scientific_record("b", field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'b'.*uniform time step"):
            self.pairs(records=self.replace(changed))

    def test_observation_interval_must_agree_across_roles(self):
        """This test aims to verify that trajectory_pairs rejects different prediction intervals across roles.

        Test ID: TP02v
        Given: Validation c has uniform half-second steps while training uses quarter-second steps.
        When: Construct the development datasets.
        Expect: ValueError naming c and its different time step.
        Why: Validation must evaluate the same unconditioned next-frame operator as training.
        """
        coordinates = dict(self.c.fields["state"].coordinates)
        coordinates["time"] = np.array([0.0, 0.5, 1.0, 1.5])
        changed = scientific_record("c", field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'c'.*different time step"):
            self.pairs(records=self.replace(changed))

    def test_finite_times_must_produce_finite_intervals(self):
        """This test aims to verify that trajectory_pairs rejects time subtraction overflow.

        Test ID: TP02w
        Given: Training b has finite increasing times [-1e308,1e308,1.1e308,1.2e308].
        When: Derive the first next-frame interval.
        Expect: ValueError naming b and a nonfinite time step.
        Why: Finite observation coordinates do not guarantee a representable physical prediction interval.
        """
        coordinates = dict(self.b.fields["state"].coordinates)
        coordinates["time"] = np.array([-1e308, 1e308, 1.1e308, 1.2e308])
        changed = scientific_record("b", field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'b'.*time step.*finite"):
            self.pairs(records=self.replace(changed))

    def test_channel_names_must_agree(self):
        """This test aims to verify that trajectory_pairs rejects different physical channel ordering.

        Test ID: TP02x
        Given: Validation c names its channels v,u while training uses u,v.
        When: Construct trajectory samples.
        Expect: ValueError naming c and its channel disagreement.
        Why: Equal shapes do not make reordered physical components interchangeable.
        """
        changed = scientific_record("c", field_options={"channel_names": ("v", "u")})
        with self.assertRaisesRegex(ValueError, "record 'c'.*channels"):
            self.pairs(records=self.replace(changed))

    def test_spatial_coordinates_must_agree(self):
        """This test aims to verify that trajectory_pairs rejects different physical grids.

        Test ID: TP02y
        Given: Validation c changes its second x coordinate from .5 to .6.
        When: Construct trajectory samples.
        Expect: ValueError naming c and its grid disagreement.
        Why: Equal array dimensions can still represent different spatial discretizations.
        """
        coordinates = dict(self.c.fields["state"].coordinates)
        coordinates["x"] = np.array([0.0, 0.6])
        changed = scientific_record("c", field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'c'.*grid"):
            self.pairs(records=self.replace(changed))

    def test_value_units_must_agree(self):
        """This test aims to verify that trajectory_pairs rejects inconsistent field units.

        Test ID: TP02z
        Given: Validation c declares kelvin while training fields are dimensionless.
        When: Construct trajectory samples.
        Expect: ValueError naming c and its unit disagreement.
        Why: The slicer does not convert physical units before fitting.
        """
        changed = scientific_record("c", field_options={"unit": "kelvin"})
        with self.assertRaisesRegex(ValueError, "record 'c'.*units"):
            self.pairs(records=self.replace(changed))

    def test_coordinate_units_must_agree(self):
        """This test aims to verify that trajectory_pairs rejects inconsistent coordinate units.

        Test ID: TP02aa
        Given: Validation c labels its numerical times in minutes while training uses seconds.
        When: Construct trajectory samples.
        Expect: ValueError naming c and its unit disagreement.
        Why: Equal coordinate numbers in different units do not define equal physical prediction intervals.
        """
        changed = scientific_record("c", field_options={"coordinate_units": {"time": "min", "x": "m", "y": "m"}})
        with self.assertRaisesRegex(ValueError, "record 'c'.*units"):
            self.pairs(records=self.replace(changed))

    def test_channel_units_must_agree(self):
        """This test aims to verify that trajectory_pairs rejects different per-channel units.

        Test ID: TP02ab
        Given: Channels use metres and metres/second, except validation uses centimetres/second.
        When: Construct trajectory samples.
        Expect: ValueError naming c and its unit disagreement.
        Why: An unknown shared field unit must not conceal a component-specific unit mismatch.
        """
        records = []
        for record in self.records:
            units = ("m", "cm/s") if record.record_id == "c" else ("m", "m/s")
            records.append(scientific_record(record.record_id, field_options={"unit": None, "channel_units": units}))
        with self.assertRaisesRegex(ValueError, "record 'c'.*units"):
            self.pairs(records=records)

    def test_spatial_shape_must_agree(self):
        """This test aims to verify that trajectory_pairs rejects different spatial array shapes.

        Test ID: TP02ac
        Given: Validation c has a 2-by-4 grid while training uses a 2-by-3 grid.
        When: Construct trajectory samples.
        Expect: ValueError identifying c's scientific grid disagreement.
        Why: Shape disagreement must be reported before a less informative batch-stacking failure.
        """
        coordinates = dict(self.c.fields["state"].coordinates)
        coordinates["y"] = np.array([0.0, 0.25, 0.5, 0.75])
        changed = scientific_record("c", values=np.arange(64, dtype=np.float64).reshape(4, 2, 2, 4), field_options={"coordinates": coordinates})
        with self.assertRaisesRegex(ValueError, "record 'c'.*grid"):
            self.pairs(records=self.replace(changed))

    def test_float32_overflow_is_rejected_before_training(self):
        """This test aims to verify that trajectory_pairs rejects trajectory values outside float32 range.

        Test ID: TP02ad
        Given: Training b contains finite float64 value 1e100 in its first input or final target frame.
        When: Construct the datasets.
        Expect: ValueError naming b and float32 representability.
        Why: An explicit precision conversion must never create infinite model inputs or targets.
        """
        for frame in (0, 3):
            values = self.b.fields["state"].values.copy()
            values[frame, 0, 0, 0] = 1e100
            changed = scientific_record("b", values=values)
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "record 'b'.*float32"):
                self.pairs(records=self.replace(changed))

    def test_small_time_steps_do_not_receive_absolute_tolerance(self):
        """This test aims to verify that trajectory_pairs compares tiny prediction intervals relatively.

        Test ID: TP02ae
        Given: Training intervals are 1e-12 seconds and validation intervals are 2e-12 seconds.
        When: Construct datasets.
        Expect: ValueError naming c's different time step despite both intervals being tiny.
        Why: An absolute comparison tolerance could accept a factor-two error at small physical time scales.
        """
        records = []
        for record in self.records:
            coordinates = dict(record.fields["state"].coordinates)
            step = 2e-12 if record.record_id == "c" else 1e-12
            coordinates["time"] = np.arange(4, dtype=np.float64) * step
            records.append(scientific_record(record.record_id, field_options={"coordinates": coordinates}))
        with self.assertRaisesRegex(ValueError, "record 'c'.*different time step"):
            self.pairs(records=records)


if __name__ == "__main__":
    unittest.main()
