"""Analytic recurrence and numerical field metric checks."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectralop.training.rollout import autoregressive_rollout, frame_metrics


class RolloutTests(unittest.TestCase):
    def test_history_and_predictions_feed_the_multichannel_recurrence(self):
        """This test aims to verify that autoregressive_rollout packs chronological channels at every step.

        Test ID: RO01a
        Given: Two frames containing channel values (1,10) and (2,3), with update newest + 2*oldest.
        When: Forecast three states, modifying each returned array after reading it.
        Expect: The successive channel pairs are (4,23), (8,29) and (16,75).
        Why: Reordered channels, teacher forcing or shared output buffers change the physical recurrence.
        """
        class Recurrence(nn.Module):
            def forward(self, values):
                return values[:, 2:] + 2 * values[:, :2]

        history = np.array([[1, 10], [2, 3]], dtype=np.float32).reshape(2, 2, 1, 1)
        frames = autoregressive_rollout(Recurrence(), history, 3, device="cpu")
        for expected in ([4, 23], [8, 29], [16, 75]):
            predicted = next(frames)
            np.testing.assert_array_equal(predicted[:, 0, 0], expected)
            predicted.fill(-99)
        self.assertEqual(list(frames), [])

    def test_inference_is_limited_to_forward_execution(self):
        """This test aims to verify that autoregressive_rollout runs the model in evaluation and inference modes.

        Test ID: RO01b
        Given: A training-mode model recording its mode and the gradient context on every call.
        When: Consume one predicted frame on CPU.
        Expect: The model observes evaluation and inference modes and the caller resumes outside inference mode.
        Why: Rollout scores must exclude training-time behavior without changing subsequent tensor operations.
        """
        class Probe(nn.Module):
            def forward(self, values):
                self.observed = self.training, torch.is_inference_mode_enabled()
                return values

        model = Probe()
        frames = autoregressive_rollout(model, np.ones((1, 1, 2, 2)), 1, device="cpu")
        next(frames)
        self.assertEqual(model.observed, (False, True))
        self.assertFalse(torch.is_inference_mode_enabled())

    def test_nonfinite_prediction_identifies_failing_forecast_step(self):
        """This test aims to verify that autoregressive_rollout rejects a diverged forecast.

        Test ID: RO01c
        Given: A model returning a finite first forecast and an infinite second forecast.
        When: Consume both steps from a one-frame initial history.
        Expect: The second step raises a ValueError identifying its forecast index.
        Why: Nonfinite predictions would invalidate all subsequent errors and plots.
        """
        class Diverges(nn.Module):
            def forward(self, values):
                return 1 / (1 - values)

        frames = autoregressive_rollout(Diverges(), np.zeros((1, 1, 2, 2)), 2, device="cpu")
        next(frames)
        with self.assertRaisesRegex(ValueError, "step 2"):
            next(frames)


class FrameMetricTests(unittest.TestCase):
    def test_l2_relative_l2_and_mae_use_all_grid_entries(self):
        """This test aims to verify that frame_metrics measures the joint discrete field error.

        Test ID: RO02a
        Given: A two-channel reference of norm 5 and four forecast errors equal to 0, 3, -4 and 0.
        When: Score the forecast against that reference.
        Expect: L2 is 5, relative L2 is 1, and MAE is 7/4.
        Why: RMS, per-channel normalization and squared error describe different quantities.
        """
        reference = np.array([[[3, 0]], [[0, 4]]])
        error = np.array([[[0, 3]], [[-4, 0]]])
        metrics = frame_metrics(reference + error, reference, data_ranges=[3, 4])
        self.assertEqual(metrics["l2"], 5)
        self.assertEqual(metrics["relative_l2"], 1)
        self.assertEqual(metrics["mae"], 1.75)

    def test_zero_reference_relative_l2_is_defined_only_for_exact_agreement(self):
        """This test aims to verify that frame_metrics handles an identically zero reference norm.

        Test ID: RO02b
        Given: A zero reference with either zero prediction or unit error.
        When: Evaluate relative L2.
        Expect: Exact agreement returns zero and nonzero error returns None.
        Why: A fabricated denominator would make the score depend on an arbitrary epsilon.
        """
        reference = np.zeros((1, 2, 2))
        for value, expected in ((0, 0.0), (1, None)):
            with self.subTest(value=value):
                result = frame_metrics(reference + value, reference, data_ranges=[0])
                self.assertEqual(result["relative_l2"], expected)

    def test_ssim_averages_local_valid_windows_and_channel_scores(self):
        """This test aims to verify that frame_metrics computes local SSIM with per-channel dynamic ranges.

        Test ID: RO02c
        Given: Two 9x8 ramp fields and forecasts related by p=2*r+3.
        When: Compute SSIM and independently enumerate the six 7x7 windows of each channel.
        Expect: The score matches their average using cov(p,r)=2*var(r) and var(p)=4*var(r).
        Why: A single global-moment score or a shared scale would hide local or channel-specific error.
        """
        ramp = np.arange(72, dtype=np.float64).reshape(9, 8)
        reference = np.stack((ramp, ramp * 0.01 - 0.2))
        ranges = np.ptp(reference, axis=(1, 2))
        prediction = 2 * reference + 3
        expected = []
        for channel, span in zip(reference, ranges):
            for i in range(3):
                for j in range(2):
                    window = channel[i:i+7, j:j+7]
                    mean, variance = window.mean(), window.var(ddof=1)
                    predicted_mean = 2 * mean + 3
                    luminance = (2 * mean * predicted_mean + (0.01 * span)**2) / (
                        mean**2 + predicted_mean**2 + (0.01 * span)**2
                    )
                    structure = (4 * variance + (0.03 * span)**2) / (5 * variance + (0.03 * span)**2)
                    expected.append(luminance * structure)
        result = frame_metrics(prediction, reference, data_ranges=ranges)
        self.assertAlmostEqual(result["ssim"], np.mean(expected), places=12)

    def test_ssim_constant_channels_and_small_grids(self):
        """This test aims to verify that frame_metrics uses the zero-range SSIM limit on constant channels.

        Test ID: RO02d
        Given: Three constant 2x4 channels with (forecast,reference) equal to (0,0), (2,0) and (6,3).
        When: Request per-channel SSIM with all three numerical ranges zero.
        Expect: The mean of 1, 0 and 0.8 equals 0.6.
        Why: Perfectly uniform physical solutions need a reproducible score at small spatial resolutions.
        """
        p = np.broadcast_to(np.array([0, 2, 6])[:, None, None], (3, 2, 4))
        r = np.broadcast_to(np.array([0, 0, 3])[:, None, None], (3, 2, 4))
        self.assertAlmostEqual(frame_metrics(p, r, data_ranges=[0, 0, 0])["ssim"], 0.6)


if __name__ == "__main__":
    unittest.main()
