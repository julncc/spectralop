"""Verify independent validation forecasts and their saved scientific lineage."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler

from datum import FoldMembership, RecordRef, make_split_plan
from spectralop.training.benchmark import expand_benchmark
from spectralop.training.configuration import load_experiment_config, saved_experiment_config
from spectralop.training import trajectory_data
from test_experiment import configuration, generation_request
from test_trajectory_pairs import UnreadableRecord, scientific_record


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_problems.json"


class RolloutValidationConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spectralop-validation-config-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def load(self, training, *, frames=None):
        request = configuration()
        request["training"] = training
        if frames is not None:
            request["data"]["generate"] = generation_request()
            request["data"]["generate"]["source"]["parameters"] = {"T": frames}
        path = self.root / "config.json"
        path.write_text(json.dumps(request))
        return load_experiment_config(path)

    def test_validation_defaults_to_one_step(self):
        """This test aims to verify that configuration declares one-step validation by default.

        Test ID: RVD01a
        Given: Joint rollout training with horizon three and no validation settings.
        When: Resolve the experiment JSON.
        Expect: validation_mode is one_step and validation_horizon is None.
        Why: A training policy must not silently choose the checkpoint-selection task.
        """
        training = self.load({"mode": "rollout", "horizon": 3})["training"]
        self.assertEqual((training["validation_mode"], training["validation_horizon"]), ("one_step", None))

    def test_rollout_validation_can_accompany_one_step_training(self):
        """This test aims to verify that configuration accepts recursive validation with one-step training.

        Test ID: RVD01b
        Given: validation_mode rollout and validation_horizon three, with training mode omitted.
        When: Resolve the experiment JSON.
        Expect: Training remains one_step while validation retains rollout horizon three.
        Why: Forecast checkpoint selection must be available without changing the training objective.
        """
        training = self.load({"validation_mode": "rollout", "validation_horizon": 3})["training"]
        self.assertEqual((training["mode"], training["horizon"]), ("one_step", None))
        self.assertEqual((training["validation_mode"], training["validation_horizon"]), ("rollout", 3))

    def test_validation_mode_rejects_unknown_values(self):
        """This test aims to verify that configuration rejects unrecognized validation policies.

        Test ID: RVD01c
        Given: validation_mode is None, True, teacher, Rollout or an empty list.
        When: Resolve each experiment JSON.
        Expect: ValueError identifies training.validation_mode.
        Why: A misspelled policy must not select a different validation task.
        """
        for value in (None, True, "teacher", "Rollout", []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "training.validation_mode"):
                self.load({"validation_mode": value})

    def test_validation_horizon_requires_an_explicit_integer(self):
        """This test aims to verify that recursive validation requires an integer forecast count.

        Test ID: RVD01d
        Given: validation_mode rollout with horizon None, True, 3.0 or '3'.
        When: Resolve each experiment JSON.
        Expect: TypeError identifies training.validation_horizon.
        Why: A forecast count must not be guessed or silently coerced.
        """
        for value in (None, True, 3.0, "3"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "training.validation_horizon"):
                self.load({"validation_mode": "rollout", "validation_horizon": value})

    def test_validation_horizon_must_be_positive(self):
        """This test aims to verify that recursive validation includes at least one prediction.

        Test ID: RVD01e
        Given: Recursive validation horizons zero and minus one.
        When: Resolve each experiment JSON.
        Expect: ValueError identifies training.validation_horizon.
        Why: An empty forecast cannot supply a meaningful checkpoint score.
        """
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "training.validation_horizon"):
                self.load({"validation_mode": "rollout", "validation_horizon": value})

    def test_one_step_validation_rejects_unused_horizon(self):
        """This test aims to verify that one-step validation rejects an unused recursive horizon.

        Test ID: RVD01f
        Given: validation_mode one_step and validation_horizon three.
        When: Resolve the experiment JSON.
        Expect: ValueError explains that validation_horizon requires validation_mode rollout.
        Why: Ignoring a requested forecast length would score a different task.
        """
        with self.assertRaisesRegex(ValueError, "validation_horizon requires training.validation_mode"):
            self.load({"validation_mode": "one_step", "validation_horizon": 3})

    def test_validation_length_fails_before_generation(self):
        """This test aims to verify that configuration rejects a validation future longer than the saved trajectory.

        Test ID: RVD01g
        Given: One observed frame, validation horizon four and a declared four-frame generation.
        When: Resolve the request while generation raises if called.
        Expect: ValueError requests at least five frames and names validation_horizon; generation is untouched.
        Why: A costly simulation must not start when its validation targets cannot exist.
        """
        with patch.object(trajectory_data, "_generate_preparation", side_effect=AssertionError("generation ran")) as generate:
            with self.assertRaisesRegex(ValueError, "at least 5 frames.*validation_horizon"):
                self.load({"validation_mode": "rollout", "validation_horizon": 4}, frames=4)
        generate.assert_not_called()

    def test_validation_length_accepts_exact_frame_budget(self):
        """This test aims to verify that configuration accepts a forecast ending at the final saved frame.

        Test ID: RVD01h
        Given: One observed frame, validation horizon three and four saved frames.
        When: Resolve the experiment JSON.
        Expect: The validation horizon remains three.
        Why: The final available frame must not be excluded by an off-by-one bound.
        """
        training = self.load({"validation_mode": "rollout", "validation_horizon": 3}, frames=4)["training"]
        self.assertEqual(training["validation_horizon"], 3)

    def test_longer_training_horizon_is_still_checked(self):
        """This test aims to verify that a shorter validation horizon cannot hide an impossible training forecast.

        Test ID: RVD01i
        Given: One observed frame, training horizon four, validation horizon two and four saved frames.
        When: Resolve the experiment JSON.
        Expect: ValueError requests at least five frames for training.horizon.
        Why: Both independent forecast policies must fit the scientific data.
        """
        with self.assertRaisesRegex(ValueError, "at least 5 frames.*training.horizon"):
            self.load({"mode": "rollout", "horizon": 4,
                       "validation_mode": "rollout", "validation_horizon": 2}, frames=4)

    def test_portable_config_preserves_validation_policy(self):
        """This test aims to verify that saved_experiment_config retains recursive validation settings.

        Test ID: RVD01j
        Given: A resolved one-step training experiment with validation horizon three.
        When: Save portable JSON and resolve it again.
        Expect: Its training dictionary exactly matches the original, including validation settings.
        Why: Relocating an experiment must not change which forecasts select the checkpoint.
        """
        config = self.load({"validation_mode": "rollout", "validation_horizon": 3})
        path = self.root / "portable.json"
        path.write_text(json.dumps(saved_experiment_config(config)))
        self.assertEqual(load_experiment_config(path)["training"], config["training"])

    def test_campaign_uses_thirty_step_validation_for_every_fit(self):
        """This test aims to verify that expand_benchmark gives every campaign fit the same recursive validation task.

        Test ID: RVD01k
        Given: The checked-in campaign of fifteen problems and four models.
        When: Expand all fit configurations.
        Expect: Every fit uses history ten, validation_mode rollout and validation_horizon thirty.
        Why: Model checkpoints must be compared with the same observed prefix and forecast duration.
        """
        runs = expand_benchmark(EXAMPLE)
        self.assertEqual({(run["data"]["history"], run["training"]["validation_mode"],
                           run["training"]["validation_horizon"]) for run in runs}, {(10, "rollout", 30)})

    def test_campaign_validation_divides_across_eight_ranks_without_repetition(self):
        """This test aims to verify that the campaign's validation count yields unique distributed samples.

        Test ID: RVD01l
        Given: The checked-in four-fold campaign with 1024 independent trajectory groups and eight sampler ranks.
        When: Construct the seeded partition and gather each rank's deterministic validation sampler indices in every fold.
        Expect: Each fold has 256 indices appearing exactly once, with 32 samples on every rank.
        Why: Repeated validation trajectories would change the checkpoint score's sample weighting.
        """
        run = expand_benchmark(EXAMPLE)[0]
        generation = run["data"]["generate"]
        records = [RecordRef(f"record-{index}", f"group-{index}")
                   for index in range(generation["source"]["n_records"])]
        split = generation["split"]
        plan = make_split_plan(records, n_splits=split["n_splits"], seed=split["seed"])
        for fold in plan.folds:
            with self.subTest(fold=fold.index):
                shards = [list(DistributedSampler(fold.val, num_replicas=8, rank=rank, shuffle=False))
                          for rank in range(8)]
                self.assertEqual([len(shard) for shard in shards], [32] * 8)
                self.assertEqual(sorted(index for shard in shards for index in shard), list(range(256)))

    def test_campaign_forecasts_frames_ten_through_thirty_nine(self):
        """This test aims to verify that the campaign slices the same thirty forecast frames for training and validation.

        Test ID: RVD01m
        Given: The campaign's history ten, both horizons thirty and 50 saved frames at dt=0.01, represented on a tiny spatial grid.
        When: Construct the configured training and validation sequences.
        Expect: Both samples observe frames zero through nine and target frames ten through thirty-nine, at times 0.10 through 0.39.
        Why: The forecast budget must count thirty predicted frames after the complete history, without consuming the remaining ten observations.
        """
        run = expand_benchmark(EXAMPLE)[0]
        parameters = run["data"]["generate"]["source"]["parameters"]
        coordinates = {
            "time": np.arange(parameters["T"], dtype=np.float64) * parameters["dt"],
            "x": np.array([0.0, 0.5]), "y": np.array([0.0, 0.25, 0.5, 0.75]),
        }
        values = np.arange(parameters["T"] * 2 * 2 * 4, dtype=np.float64).reshape(
            parameters["T"], 2, 2, 4,
        )
        records = [scientific_record(name, values=values,
                                     field_options={"coordinates": coordinates})
                   for name in ("a", "b", "c")]
        fold = FoldMembership(0, (records[0].ref,), (records[1].ref,), (records[2].ref,))
        datasets, _ = trajectory_data._selected_datasets(
            records, fold, run["data"], run["training"], ("train", "val"),
        )
        for role in ("train", "val"):
            with self.subTest(role=role):
                info = datasets[role].sample_info(0)
                self.assertEqual(info["input_frames"], list(range(10)))
                self.assertEqual(info["target_frames"], list(range(10, 40)))
                self.assertAlmostEqual(info["target_times"][0], 0.10)
                self.assertAlmostEqual(info["target_times"][-1], 0.39)


class RolloutValidationDataTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = [scientific_record(name) for name in ("a", "b", "c")]
        self.records = [self.a, self.b, self.c]
        self.fold = FoldMembership(0, (self.a.ref,), (self.b.ref,), (self.c.ref,))
        self.data = {"field": "state", "history": 2,
                     "spatial_stride": {"train": 1, "val": 1, "test": 1}}
        self.training = {
            "mode": "one_step", "horizon": None,
            "validation_mode": "rollout", "validation_horizon": 2,
        }

    def select(self, *, records=None, roles=("train", "val")):
        return trajectory_data._selected_datasets(
            self.records if records is None else records, self.fold,
            self.data, self.training, roles,
        )

    def test_validation_selects_one_initial_history_per_trajectory(self):
        """This test aims to verify that validation slicing creates one fixed-origin recursive sample.

        Test ID: RVD02a
        Given: One four-frame validation trajectory, history two and validation horizon two.
        When: Select validation data independently of one-step training.
        Expect: One sample contains input frames zero and one and targets frames two and three.
        Why: Restarting from future observed windows would measure teacher-forced error.
        """
        datasets, _ = self.select()
        self.assertEqual(len(datasets["val"]), 1)
        info = datasets["val"].sample_info(0)
        self.assertEqual(info["input_frames"], [0, 1])
        self.assertEqual(info["target_frames"], [2, 3])
        expected = torch.tensor(self.b.fields["state"].values[2:], dtype=torch.float32)
        torch.testing.assert_close(datasets["val"][0][1], expected, rtol=0, atol=0)

    def test_recursive_validation_does_not_change_training_windows(self):
        """This test aims to verify that recursive validation preserves all configured one-step training windows.

        Test ID: RVD02b
        Given: A four-frame training trajectory, history two and independent recursive validation.
        When: Build both role datasets.
        Expect: Training still has two windows targeting frames two and three separately.
        Why: Selecting a validation experiment must not change the optimizer's samples.
        """
        datasets, _ = self.select()
        self.assertEqual(len(datasets["train"]), 2)
        self.assertEqual([datasets["train"].sample_info(i)["target_frame"] for i in range(2)], [2, 3])

    def test_training_and_validation_can_use_different_horizons(self):
        """This test aims to verify that each recursive role uses its own configured horizon.

        Test ID: RVD02c
        Given: Training horizon one and validation horizon two with the same two-frame history.
        When: Select both recursive datasets.
        Expect: Training targets have one frame and validation targets have two frames.
        Why: The validation protocol must not accidentally inherit the optimization horizon.
        """
        self.training.update(mode="rollout", horizon=1)
        datasets, _ = self.select()
        self.assertEqual(datasets["train"][0][1].shape, (1, 2, 2, 3))
        self.assertEqual(datasets["val"][0][1].shape, (2, 2, 2, 3))

    def test_joint_selection_does_not_read_test_fields(self):
        """This test aims to verify that recursive validation selection never reads test observations.

        Test ID: RVD02d
        Given: A test record whose fields raise immediately if read.
        When: Construct one-step training and recursive validation datasets.
        Expect: Both requested datasets are created without touching the test sentinel.
        Why: Held-out test values must not enter fitting or checkpoint selection.
        """
        datasets, _ = self.select(records=[self.a, self.b, UnreadableRecord(self.c)])
        self.assertEqual(set(datasets), {"train", "val"})

    def test_train_only_pretraining_does_not_read_heldout_fields(self):
        """This test aims to verify that train-only slicing ignores validation and test fields despite recursive validation settings.

        Test ID: RVD02e
        Given: One-step training mode and unreadable validation and test records.
        When: Select only the train role used by transport pretraining.
        Expect: Two training windows are returned without held-out field access.
        Why: Warm-up must remain train-only regardless of the later validation policy.
        """
        records = [self.a, UnreadableRecord(self.b), UnreadableRecord(self.c)]
        datasets, _ = self.select(records=records, roles=("train",))
        self.assertEqual(len(datasets["train"]), 2)

    def test_validation_only_selection_does_not_read_other_roles(self):
        """This test aims to verify that validation-only slicing reads only saved validation observations.

        Test ID: RVD02f
        Given: Unreadable training and test fields and one readable validation record.
        When: Select only recursive validation.
        Expect: One validation sample is created without touching either sentinel.
        Why: Validation predictions must not require fields belonging to another scientific role.
        """
        records = [UnreadableRecord(self.a), self.b, UnreadableRecord(self.c)]
        datasets, _ = self.select(records=records, roles=("val",))
        self.assertEqual(len(datasets["val"]), 1)

    def test_group_overlap_fails_before_field_access(self):
        """This test aims to verify that recursive validation checks scientific group separation before slicing.

        Test ID: RVD02g
        Given: A deliberately corrupted fold assigns training group-a to validation record b; every field is unreadable.
        When: Construct the configured role datasets.
        Expect: ValueError occurs without triggering a field-access assertion.
        Why: Related trajectory fragments must not cross fitting and checkpoint-selection roles.
        """
        object.__setattr__(self.fold, "val", (RecordRef("b", self.a.group_id),))
        with self.assertRaises(ValueError):
            self.select(records=[UnreadableRecord(record) for record in self.records])

    def test_validation_changes_cannot_alter_training_windows(self):
        """This test aims to verify that changing validation values cannot alter selected training tensors.

        Test ID: RVD02h
        Given: Two catalogs differ only by adding 10000 to validation record b.
        When: Construct both joint datasets with recursive validation.
        Expect: Every training input and target remains exactly equal.
        Why: Role slicing must keep held-out scientific observations independent of training samples.
        """
        original, _ = self.select()
        changed, _ = self.select(records=[self.a, scientific_record("b", 10000), self.c])
        for index in range(len(original["train"])):
            for before, after in zip(original["train"][index], changed["train"][index]):
                torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_repeated_validation_selection_keeps_the_same_origin(self):
        """This test aims to verify that repeated validation slicing preserves identities, origin and horizon.

        Test ID: RVD02i
        Given: The same saved fold and validation forecast policy.
        When: Select recursive validation twice.
        Expect: Both sample manifests are identical, including record, group, frame indices and times.
        Why: Checkpoint scores across epochs must evaluate the same scientific forecast task.
        """
        first, _ = self.select()
        second, _ = self.select()
        self.assertEqual(first["val"].sample_info(0), second["val"].sample_info(0))

    def test_validation_horizon_is_checked_against_loaded_records(self):
        """This test aims to verify that recursive validation rejects insufficient externally prepared observations.

        Test ID: RVD02j
        Given: Four loaded frames, history two and validation horizon three.
        When: Select the saved role datasets.
        Expect: ValueError names record b and requests at least five frames.
        Why: Data without a generation recipe must still enforce the validation forecast length.
        """
        self.training["validation_horizon"] = 3
        with self.assertRaisesRegex(ValueError, "record 'b' needs at least 5 frames"):
            self.select()

    def test_validation_units_must_match_training(self):
        """This test aims to verify that recursive validation retains cross-role physical-unit checks.

        Test ID: RVD02k
        Given: Training state unit 1 and validation state unit m.
        When: Construct the separately sliced role datasets.
        Expect: ValueError identifies differing units.
        Why: Independent sampling policies must not bypass scientific field consistency.
        """
        changed = scientific_record("b", field_options={"unit": "m"})
        with self.assertRaisesRegex(ValueError, "units"):
            self.select(records=[self.a, changed, self.c])

    def test_summary_records_recursive_validation_tensor_meaning(self):
        """This test aims to verify that sampling metadata describes validation sequences independently of training windows.

        Test ID: RVD02l
        Given: Two-channel 2-by-3 fields, history two and validation horizon two.
        When: Build the selected datasets and their sampling summary.
        Expect: Validation records trajectory samples, initial_history origin and target axes time/channel/x/y with shape (2,2,2,3).
        Why: Saved metadata must explain how each validation sample produces a recursive checkpoint score.
        """
        datasets, description = self.select()
        summary = trajectory_data._sampling_summary(self.data, self.training, description, datasets)
        self.assertEqual(summary["val"], {
            "mode": "rollout", "sample_unit": "trajectory", "origins": "initial_history",
            "history": 2, "horizon": 2, "input_shape": [4, 2, 3],
            "target_shape": [2, 2, 2, 3], "input_axes": ["channel", "x", "y"],
            "target_axes": ["time", "channel", "x", "y"],
        })


if __name__ == "__main__":
    unittest.main()
