"""Independent relative-L2 values, gradients and numerical boundary checks."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training.objective import Objective


class RelativeL2Tests(unittest.TestCase):
    def setUp(self):
        self.targets = torch.tensor([3, 0, 0, 4, 0, 0, 0, 12], dtype=torch.float32).reshape(2, 2, 1, 2)
        self.prediction = torch.tensor([6, 0, 0, 8, 0, 0, 0, 36], dtype=torch.float32).reshape(2, 2, 1, 2)
        self.objective = Objective("relative_l2")

    def test_per_example_ratios_are_averaged(self):
        """This test aims to verify that Objective averages unsquared relative norms per example.

        Test ID: OB01a
        Given: Two two-channel fields with target norms 5 and 12 and error norms 5 and 24.
        When: Evaluate relative_l2 over the two examples.
        Expect: A scalar float32 value (5/5 + 24/12)/2 = 1.5 exactly.
        Why: A batch-global ratio, squared ratio or per-channel normalization gives a different objective.
        """
        loss = self.objective(self.prediction, self.targets)
        self.assertEqual(loss.shape, torch.Size([]))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(loss.item(), 1.5)

    def test_prediction_gradient_matches_manual_derivative(self):
        """This test aims to verify that Objective differentiates each relative norm with its batch weight.

        Test ID: OB01b
        Given: Target vectors (3,0,0,4) and (0,0,0,12), with errors (3,0,0,4) and (0,0,0,24).
        When: Backpropagate relative_l2 to predictions.
        Expect: Gradients (3/50,0,0,4/50) and (0,0,0,1/24), within float32 rounding.
        Why: The loss must retain its analytical derivative through norm reduction and precision conversion.
        """
        prediction = self.prediction.clone().requires_grad_()
        self.objective(prediction, self.targets).backward()
        expected = torch.tensor([3 / 50, 0, 0, 4 / 50, 0, 0, 0, 1 / 24]).reshape_as(prediction)
        torch.testing.assert_close(prediction.grad, expected, rtol=1e-6, atol=0)

    def test_joint_rescaling_preserves_relative_error(self):
        """This test aims to verify that Objective does not impose an amplitude floor on nonzero targets.

        Test ID: OB01c
        Given: The same two-example problem scaled jointly by 1e-30, 1e-10, -2 or 1e30.
        When: Compute relative_l2 for each scaled prediction and target.
        Expect: Loss 1.5 within 2e-6 relative tolerance for input float32 rounding.
        Why: Implicit epsilon floors, underflowed norms or overflowed norms would change relative weighting.
        """
        for scale in (1e-30, 1e-10, -2, 1e30):
            with self.subTest(scale=scale):
                loss = self.objective(self.prediction * scale, self.targets * scale)
                torch.testing.assert_close(loss, torch.tensor(1.5), rtol=2e-6, atol=0)

    def test_exact_nonzero_prediction_has_zero_loss(self):
        """This test aims to verify that Objective returns zero at exact agreement with nonzero fields.

        Test ID: OB01d
        Given: Two nonzero target fields and identical predictions.
        When: Calculate relative_l2.
        Expect: Exactly zero loss.
        Why: A stabilizer must not introduce an error floor at a correct prediction.
        """
        self.assertEqual(self.objective(self.targets.clone(), self.targets).item(), 0)

    def test_exact_nonzero_prediction_has_zero_subgradient(self):
        """This test aims to verify that Objective uses a finite zero subgradient at exact agreement.

        Test ID: OB01e
        Given: Trainable predictions exactly equal to nonzero targets.
        When: Backpropagate relative_l2.
        Expect: Every prediction gradient is exactly zero.
        Why: Differentiating a manual square-root-of-squares can produce NaN at zero residual.
        """
        prediction = self.targets.clone().requires_grad_()
        self.objective(prediction, self.targets).backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction), rtol=0, atol=0)

    def test_one_zero_target_rejects_the_batch(self):
        """This test aims to verify that Objective refuses an undefined ratio in any batch example.

        Test ID: OB01f
        Given: One valid target field and one zero target with a nonzero prediction.
        When: Calculate relative_l2 over both examples.
        Expect: ValueError identifies the nonzero target norm requirement.
        Why: Skipping the example or inventing a denominator would silently change the optimization problem.
        """
        targets = self.targets.clone()
        targets[1] = 0
        with self.assertRaisesRegex(ValueError, "nonzero target norm for every example"):
            self.objective(self.prediction, targets)

    def test_matching_zero_target_is_still_rejected(self):
        """This test aims to verify that Objective rejects zero-over-zero even at exact agreement.

        Test ID: OB01g
        Given: A zero prediction and zero target of shape (1,1,2,2).
        When: Calculate relative_l2.
        Expect: ValueError identifies the nonzero target norm requirement.
        Why: The training objective must not acquire a discontinuous special definition for zero targets.
        """
        zeros = torch.zeros(1, 1, 2, 2)
        with self.assertRaisesRegex(ValueError, "nonzero target norm"):
            self.objective(zeros, zeros)

    def test_large_opposite_fields_do_not_overflow_before_the_ratio(self):
        """This test aims to verify that Objective subtracts large finite fields in sufficient precision.

        Test ID: OB01h
        Given: A target filled with 3e38 and a prediction filled with -3e38.
        When: Calculate relative_l2.
        Expect: Exactly 2 rather than an intermediate overflow.
        Why: Float32 subtraction can overflow even though the dimensionless relative error is small.
        """
        targets = torch.full((1, 1, 2, 2), 3e38)
        self.assertEqual(self.objective(-targets, targets).item(), 2)

    def test_small_nonzero_target_preserves_the_finite_gradient(self):
        """This test aims to verify that Objective retains the analytical gradient for small nonzero fields.

        Test ID: OB01i
        Given: A one-element target of 1e-30 and prediction twice that target.
        When: Backpropagate relative_l2 to the prediction.
        Expect: Gradient approximately 1e30, within 2e-6 relative float32 tolerance.
        Why: Squaring in float32 would erase the target norm and invalidate this representable gradient.
        """
        targets = torch.full((1, 1, 1, 1), 1e-30)
        prediction = (2 * targets).requires_grad_()
        self.objective(prediction, targets).backward()
        torch.testing.assert_close(prediction.grad, torch.full_like(targets, 1e30), rtol=2e-6, atol=0)

    def test_ratio_not_representable_in_float32_is_rejected(self):
        """This test aims to verify that Objective rejects a relative loss beyond its output precision.

        Test ID: OB01j
        Given: A prediction of 3e38 and a nonzero target of 1e-10.
        When: Calculate relative_l2.
        Expect: ValueError states that loss must be finite in float32.
        Why: Finite double-precision intermediate values must not return an infinite training scalar.
        """
        prediction = torch.full((1, 1, 1, 1), 3e38)
        targets = torch.full_like(prediction, 1e-10)
        with self.assertRaisesRegex(ValueError, "loss must be finite in float32"):
            self.objective(prediction, targets)

    def test_noncontiguous_fields_have_the_same_loss(self):
        """This test aims to verify that Objective accepts valid fields without requiring contiguous storage.

        Test ID: OB01k
        Given: The two-example fields with channel and width dimensions transposed.
        When: Compute relative_l2 on the noncontiguous views.
        Expect: Exactly 1.5, as for the original fields.
        Why: Tensor layout must not alter which physical entries participate in the norm.
        """
        prediction = self.prediction.transpose(1, 3)
        targets = self.targets.transpose(1, 3)
        self.assertFalse(prediction.is_contiguous())
        self.assertEqual(self.objective(prediction, targets).item(), 1.5)

    def test_relative_loss_does_not_modify_supplied_fields(self):
        """This test aims to verify that Objective leaves caller-owned field values unchanged.

        Test ID: OB01l
        Given: Prediction and target fields with saved copies of their values.
        When: Compute relative_l2 and backpropagate to predictions.
        Expect: Both supplied fields retain their original values exactly.
        Why: Loss normalization must not modify data reused by another objective or iteration.
        """
        prediction = self.prediction.clone().requires_grad_()
        before = prediction.detach().clone(), self.targets.clone()
        self.objective(prediction, self.targets).backward()
        torch.testing.assert_close(prediction, before[0], rtol=0, atol=0)
        torch.testing.assert_close(self.targets, before[1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
