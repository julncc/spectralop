"""Prediction inspection preserves saved identities, physical labels and recursive forecasts."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training import runner
from spectralop.training.module import OperatorModule


class RecordingDataset:
    """Return supplied tensor pairs and record exactly which indices were read."""

    def __init__(self, items):
        self.items = items
        self.reads = []

    def __getitem__(self, index):
        self.reads.append(index)
        return self.items[index]


class ForbiddenDataset:
    """Fail if inspection requests any held-out scientific values."""

    def __getitem__(self, index):
        raise AssertionError("inspection must not read the test dataset")


class LastFramePlusOne(nn.Module):
    """Expose every input while producing a simple exact recursive forecast."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append(inputs.detach().clone())
        return inputs[:, -1:] + 1


class LearnedShift(nn.Module):
    """Provide one saved parameter with an independently known prediction."""

    def __init__(self, shift=0.0):
        super().__init__()
        self.shift = nn.Parameter(torch.tensor(float(shift)))

    def forward(self, inputs):
        return inputs[:, -1:] + self.shift


def sample_metadata(record_id, start, *, mode, horizon):
    """Describe a two-frame history on a time axis whose origin is not zero."""
    info = {
        "record_id": record_id, "group_id": f"group-{record_id}",
        "input_frames": [start, start + 1],
        "input_times": [42.5 + start * 0.125, 42.5 + (start + 1) * 0.125],
    }
    frames = list(range(start + 2, start + 2 + horizon))
    times = [42.5 + frame * 0.125 for frame in frames]
    if mode == "one_step":
        info.update(target_frame=frames[0], target_time=times[0])
    else:
        info.update(target_frames=frames, target_times=times)
    return info


def selection_data(specifications, *, mode="rollout", horizon=3):
    """Create distinguishable two-channel histories with the supplied catalog order."""
    items, samples = [], []
    for record_id, start in specifications:
        inputs = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3) + start * 100
        target = torch.arange(horizon * 12, dtype=torch.float32).reshape(horizon, 2, 2, 3)
        items.append((inputs, target[0] if mode == "one_step" else target))
        samples.append(sample_metadata(record_id, start, mode=mode, horizon=horizon))
    return SimpleNamespace(
        datasets={"train": RecordingDataset(items)},
        summary={"samples": {"train": samples}, "sampling": {"train": {"mode": mode}}},
    )


def forecast_data():
    """Supply train and validation targets that are deliberately unlike predicted values."""
    data = SimpleNamespace(
        config={"model": {"name": "fixture-model"}},
        datasets={"test": ForbiddenDataset()},
        summary={
            "field": "state", "samples": {}, "sampling": {},
            "field_descriptions": {
                role: {"channel_names": ["u"], "channel_units": None, "unit": "m"}
                for role in ("train", "val", "test")
            },
            "spatial_stride": {role: 1 for role in ("train", "val", "test")},
        },
    )
    for role, newest in (("train", 3.0), ("val", 13.0)):
        inputs = torch.stack((torch.full((2, 2), newest - 2), torch.full((2, 2), newest)))
        target = torch.stack([torch.full((1, 2, 2), value) for value in (100.0, 200.0, 300.0)])
        data.datasets[role] = RecordingDataset([(inputs, target)])
        data.summary["samples"][role] = [sample_metadata(f"{role}-a", 0, mode="rollout", horizon=3)]
        data.summary["sampling"][role] = {"mode": "rollout"}
    return data


def checkpoint_file(path, shift):
    """Write a real Lightning state dictionary with a known scalar prediction offset."""
    module = OperatorModule(LearnedShift(shift))
    checkpoint = {
        "state_dict": module.state_dict(),
        "hyper_parameters": dict(module.hparams),
        "pytorch-lightning_version": pl.__version__,
    }
    module.on_save_checkpoint(checkpoint)
    torch.save(checkpoint, path)


class PredictionSampleTests(unittest.TestCase):
    def test_selection_is_independent_of_catalog_order(self):
        """This test aims to verify that _prediction_sample chooses the smallest record ID and its earliest window regardless of catalog order.

        Test ID: PI01a
        Given: Windows from record-z at frame zero and record-a at frames two and zero, supplied in opposite orders.
        When: Select a training sample from each catalog.
        Expect: Both selections identify record-a with input frames zero and one.
        Why: Filesystem or dataset ordering must not select different inspection trajectories.
        """
        specifications = [("record-z", 0), ("record-a", 2), ("record-a", 0)]
        for order in (specifications, list(reversed(specifications))):
            with self.subTest(order=order):
                _, _, info = runner._prediction_sample(selection_data(order), "train")
                self.assertEqual((info["record_id"], info["input_frames"]), ("record-a", [0, 1]))

    def test_only_the_selected_sample_is_read(self):
        """This test aims to verify that _prediction_sample reads one selected tensor pair without scanning scientific values.

        Test ID: PI01b
        Given: Three training windows whose smallest record and earliest start occur at dataset index two.
        When: Select the inspection sample using the saved sample metadata.
        Expect: The dataset records exactly one access, at index two.
        Why: Selection must not load every window or inspect predictions before choosing an example.
        """
        data = selection_data([("record-z", 0), ("record-a", 2), ("record-a", 0)])
        runner._prediction_sample(data, "train")
        self.assertEqual(data.datasets["train"].reads, [2])

    def test_history_unpacking_keeps_time_then_channel_order(self):
        """This test aims to verify that _prediction_sample restores separate time and channel axes without reordering values.

        Test ID: PI01c
        Given: Two history frames with two channels, packed as four 2-by-3 planes containing values zero through twenty-three.
        When: Unpack the selected model input for recursive forecasting.
        Expect: Frame zero contains planes zero and one, and frame one contains planes two and three.
        Why: Swapping temporal and physical channel axes would feed the wrong state back to the model.
        """
        history, _, _ = runner._prediction_sample(selection_data([("a", 0)]), "train")
        expected = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3)
        np.testing.assert_array_equal(history, expected)

    def test_one_step_reference_gets_one_time_axis(self):
        """This test aims to verify that _prediction_sample presents a one-step target as a one-frame reference trajectory.

        Test ID: PI01d
        Given: One target with two 2-by-3 channels and no time axis in a one-step dataset.
        When: Read it for prediction inspection.
        Expect: The reference has shape 1-by-2-by-2-by-3 and preserves all target values.
        Why: One-step and rollout inspection must share the same time/channel/spatial contract.
        """
        data = selection_data([("a", 0)], mode="one_step", horizon=1)
        _, reference, _ = runner._prediction_sample(data, "train")
        np.testing.assert_array_equal(reference, np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3))

    def test_one_step_metadata_uses_plural_target_fields(self):
        """This test aims to verify that _prediction_sample normalizes one-step target metadata without losing its original time.

        Test ID: PI01e
        Given: A one-step window starting at frame four with target frame six at physical time 43.25.
        When: Prepare its inspection metadata.
        Expect: target_frames is [6], target_times is [43.25], mode is one_step and horizon is one.
        Why: Plot labels must describe the saved observations rather than inventing a new zero-based time axis.
        """
        _, _, info = runner._prediction_sample(selection_data([("a", 4)], mode="one_step", horizon=1), "train")
        expected = sample_metadata("a", 4, mode="rollout", horizon=1)
        expected.update(mode="one_step", horizon=1)
        self.assertEqual(info, expected)

    def test_rollout_metadata_keeps_original_frames_and_times(self):
        """This test aims to verify that _prediction_sample retains every saved target identity in a rollout.

        Test ID: PI01f
        Given: A three-frame forecast following input frames four and five, with observation times beginning at 42.5.
        When: Prepare its inspection metadata.
        Expect: The original record, group, input metadata and target frames six through eight remain, with mode rollout and horizon three.
        Why: Forecast leads and physical observation coordinates describe different quantities and must not be confused.
        """
        _, _, info = runner._prediction_sample(selection_data([("a", 4)]), "train")
        expected = sample_metadata("a", 4, mode="rollout", horizon=3)
        expected.update(mode="rollout", horizon=3)
        self.assertEqual(info, expected)

    def test_preparing_sample_does_not_change_saved_metadata(self):
        """This test aims to verify that _prediction_sample leaves the authoritative saved sample summary unchanged.

        Test ID: PI01g
        Given: A one-step summary containing singular target_frame and target_time keys.
        When: Normalize the selected sample into plotting metadata.
        Expect: The original complete summary still equals its saved copy.
        Why: A derived inspection description must not rewrite the dataset provenance used elsewhere.
        """
        data = selection_data([("a", 0)], mode="one_step", horizon=1)
        original = deepcopy(data.summary)
        runner._prediction_sample(data, "train")
        self.assertEqual(data.summary, original)


class PredictionChannelTests(unittest.TestCase):
    def setUp(self):
        self.output = Path("/tmp/prediction-inspection-output")
        self.reference = np.arange(60, dtype=np.float32).reshape(5, 2, 2, 3)
        self.prediction = self.reference + 7
        self.info = {
            "record_id": "record-a", "target_frames": [6, 7, 8, 9, 10],
            "target_times": [43.25, 43.375, 43.5, 43.625, 43.75],
        }
        self.description = {"channel_names": ["u", "v"], "channel_units": ["m", "m/s"], "unit": None}
        self.render = self.enterContext(patch.object(
            runner, "plot_rollouts", side_effect=lambda stem, *args, **kwargs: (Path(f"{stem}.png"), Path(f"{stem}.gif")),
        ))

    def plot(self):
        return runner._plot_prediction_channels(
            self.output, "val", self.reference, self.prediction, self.info, self.description,
        )

    def test_renderer_receives_each_channels_exact_values(self):
        """This test aims to verify that _plot_prediction_channels passes the corresponding numerical and predicted channel to each renderer.

        Test ID: PI01h
        Given: Five two-channel reference frames and predictions equal to reference plus seven.
        When: Render a separate comparison for each physical channel.
        Expect: Renderer zero receives only channel u and renderer one receives only channel v, without value changes.
        Why: Channel mixing could produce plausible pictures of the wrong physical quantity.
        """
        self.plot()
        self.assertEqual(self.render.call_count, 2)
        for channel, call in enumerate(self.render.call_args_list):
            with self.subTest(channel=channel):
                np.testing.assert_array_equal(call.args[1], self.reference[:, channel])
                np.testing.assert_array_equal(call.args[2]["Best checkpoint"], self.prediction[:, channel])

    def test_renderer_labels_original_frames_and_physical_times(self):
        """This test aims to verify that _plot_prediction_channels labels every forecast using its original frame and physical time.

        Test ID: PI01i
        Given: Target frames six through ten at times 43.25 through 43.75 in increments of 0.125.
        When: Prepare the labels shared by the PNG and GIF renderers.
        Expect: The labels are '6 · t=43.25', '7 · t=43.375', '8 · t=43.5', '9 · t=43.625' and '10 · t=43.75'.
        Why: Relabeling a forecast from time zero would misrepresent which part of the saved trajectory was predicted.
        """
        self.plot()
        self.assertEqual(self.render.call_args.kwargs["frame_numbers"], [
            "6 · t=43.25", "7 · t=43.375", "8 · t=43.5", "9 · t=43.625", "10 · t=43.75",
        ])

    def test_renderer_labels_channel_units_with_shared_unit_fallback(self):
        """This test aims to verify that _plot_prediction_channels selects each channel's declared unit or the shared field unit.

        Test ID: PI01j
        Given: Two channels with separate m and m/s units, a shared K unit, or no unit.
        When: Prepare their colorbar labels under each unit declaration.
        Expect: Labels are u (m)/v (m/s), u (K)/v (K), or bare u/v respectively.
        Why: Physical units must remain explicit without inventing missing metadata.
        """
        for units, shared, expected in ((["m", "m/s"], None, ["u (m)", "v (m/s)"]),
                                        (None, "K", ["u (K)", "v (K)"]),
                                        (None, None, ["u", "v"])):
            with self.subTest(units=units, shared=shared):
                self.render.reset_mock()
                self.description.update(channel_units=units, unit=shared)
                self.plot()
                self.assertEqual([call.kwargs["channel_label"] for call in self.render.call_args_list], expected)

    def test_snapshot_indices_cover_first_middle_and_last_without_duplicates(self):
        """This test aims to verify that _plot_prediction_channels selects valid first, middle and last snapshots for short or long horizons.

        Test ID: PI01k
        Given: Forecast horizons of one, two and five frames.
        When: Select the snapshots sent to the PNG renderer.
        Expect: The index lists are [0], [0,1] and [0,2,4] respectively.
        Why: Short forecasts must not repeat the same snapshot or request a frame beyond the available prediction.
        """
        reference, prediction = self.reference, self.prediction
        frames, times = self.info["target_frames"], self.info["target_times"]
        for count, expected in ((1, [0]), (2, [0, 1]), (5, [0, 2, 4])):
            with self.subTest(count=count):
                self.reference, self.prediction = reference[:count], prediction[:count]
                self.info.update(target_frames=frames[:count], target_times=times[:count])
                self.plot()
                self.assertEqual(self.render.call_args.kwargs["steps"], expected)

    def test_channel_paths_are_relative_to_the_experiment(self):
        """This test aims to verify that _plot_prediction_channels reports portable PNG and GIF paths for every channel.

        Test ID: PI01l
        Given: Two validation channels rendered under an experiment's plots/predictions directory.
        When: Collect their output metadata.
        Expect: Each channel name accompanies relative plots/predictions/val/channel-i.png and .gif paths.
        Why: Moving the experiment directory must not break the saved inspection links.
        """
        self.assertEqual(self.plot(), [
            {"name": name, "png": f"plots/predictions/val/channel-{index}.png",
             "gif": f"plots/predictions/val/channel-{index}.gif"}
            for index, name in enumerate(("u", "v"))
        ])


class PredictionForecastTests(unittest.TestCase):
    def setUp(self):
        self.output = Path("/tmp/prediction-inspection-output")
        self.data = forecast_data()
        self.model = LastFramePlusOne()
        self.trainer = SimpleNamespace(datamodule=self.data, strategy=SimpleNamespace(root_device=torch.device("cpu")))
        self.checkpoint = SimpleNamespace(best_model_path=str(self.output / "checkpoints" / "best.ckpt"))
        self.load = self.enterContext(patch.object(runner, "_load_prediction_model", return_value=self.model))
        self.render = self.enterContext(patch.object(runner, "_plot_prediction_channels", return_value=[]))

    def save(self):
        return runner._save_prediction_plots(self.output, self.trainer, self.checkpoint)

    def test_rollout_uses_predictions_without_future_truth_feedback(self):
        """This test aims to verify that _save_prediction_plots forecasts recursively from each role's initial history without feeding future reference frames to the model.

        Test ID: PI01m
        Given: Histories ending at three and thirteen, references 100/200/300, and a model that adds one to its newest input.
        When: Inspect three forecast steps for train and validation.
        Expect: Predictions are 4/5/6 and 14/15/16; successive inputs are [1,3], [3,4], [4,5] and the corresponding validation windows.
        Why: Teacher forcing would hide accumulated forecast error and overstate rollout quality.
        """
        self.save()
        for call, expected in zip(self.render.call_args_list, ((4, 5, 6), (14, 15, 16))):
            np.testing.assert_array_equal(call.args[3][:, 0, 0, 0], expected)
        windows = [inputs[0, :, 0, 0].tolist() for inputs in self.model.inputs]
        self.assertEqual(windows, [[1, 3], [3, 4], [4, 5], [11, 13], [13, 14], [14, 15]])

    def test_inspection_reads_train_and_validation_only(self):
        """This test aims to verify that _save_prediction_plots never reads held-out test samples.

        Test ID: PI01n
        Given: One training and validation sample plus a test dataset that raises on every access.
        When: Save the post-training inspection comparisons.
        Expect: Only train and val are rendered, with one sample read from each selected role.
        Why: Training diagnostics must not consume test data before held-out evaluation.
        """
        self.save()
        self.assertEqual([call.args[1] for call in self.render.call_args_list], ["train", "val"])
        self.assertEqual(self.data.datasets["train"].reads, [0])
        self.assertEqual(self.data.datasets["val"].reads, [0])

    def test_saved_inspection_identifies_best_checkpoint_and_sample_policy(self):
        """This test aims to verify that _save_prediction_plots records the exact checkpoint and deterministic sample policy used for inspection.

        Test ID: PI01o
        Given: A best checkpoint at checkpoints/best.ckpt and train/validation state-field samples.
        When: Collect the completed inspection description.
        Expect: The relative best checkpoint, state field, first_window_of_smallest_record_id policy and both source records are recorded.
        Why: A picture needs its source model and trajectory identity to be scientifically interpretable.
        """
        manifest = self.save()
        self.load.assert_called_once_with(self.data.config["model"], self.checkpoint.best_model_path)
        self.assertEqual({key: manifest[key] for key in ("checkpoint", "field", "selection")}, {
            "checkpoint": "checkpoints/best.ckpt", "field": "state",
            "selection": "first_window_of_smallest_record_id",
        })
        self.assertEqual([manifest[role]["record_id"] for role in ("train", "val")], ["train-a", "val-a"])

    def test_forecasts_use_the_trainers_root_device(self):
        """This test aims to verify that _save_prediction_plots sends both inspection forecasts to the trainer's selected root device.

        Test ID: PI01p
        Given: A trainer whose root device is explicitly CPU and a working analytical forecast model.
        When: Save training and validation predictions while observing rollout calls.
        Expect: Both calls receive exactly the trainer's CPU device.
        Why: Inspection must use the selected execution device instead of assuming CUDA device zero.
        """
        with patch.object(runner, "autoregressive_rollout", wraps=runner.autoregressive_rollout) as rollout:
            self.save()
        self.assertEqual([call.kwargs["device"] for call in rollout.call_args_list], [self.trainer.strategy.root_device] * 2)


class PredictionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.best = self.root / "best.ckpt"
        self.last = self.root / "last.ckpt"
        checkpoint_file(self.best, 2.0)
        checkpoint_file(self.last, 9.0)
        self.config = {"name": "fixture-model"}

    def test_loader_restores_selected_checkpoint_weights(self):
        """This test aims to verify that _load_prediction_model restores the explicitly selected checkpoint rather than last-epoch or newly initialized weights.

        Test ID: PI01q
        Given: A best checkpoint adding two, a last checkpoint adding nine and a fresh model adding minus five.
        When: Load the best checkpoint through the real OperatorModule checkpoint loader and predict from an input of three.
        Expect: The restored model predicts five exactly and resides on CPU.
        Why: Post-training figures must show the model selected by validation, even when final-epoch weights differ.
        """
        with patch.object(runner, "_build_model", return_value=LearnedShift(-5)) as build:
            restored = runner._load_prediction_model(self.config, self.best)
        build.assert_called_once_with(self.config)
        self.assertEqual(restored(torch.full((1, 1, 2, 2), 3.0)).detach().tolist(), [[[[5, 5], [5, 5]]]])
        self.assertEqual(restored.shift.device, torch.device("cpu"))

    def test_loading_preserves_cpu_rng_state(self):
        """This test aims to verify that _load_prediction_model restores the caller's CPU random state after constructing a checkpoint model.

        Test ID: PI01r
        Given: A replacement model factory that deliberately consumes seven Torch random numbers during construction.
        When: Load the best checkpoint while comparing CPU RNG state before and after.
        Expect: The complete RNG state is unchanged.
        Why: Producing inspection artifacts must not perturb later random operations or reproducibility.
        """
        def random_model(config):
            torch.rand(7)
            return LearnedShift(-5)

        before = torch.random.get_rng_state().clone()
        with patch.object(runner, "_build_model", side_effect=random_model):
            runner._load_prediction_model(self.config, self.best)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))


if __name__ == "__main__":
    unittest.main()
