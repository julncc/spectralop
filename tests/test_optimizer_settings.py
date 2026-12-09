"""Check optimizer ownership, selective decay and plateau scheduling."""

import copy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectralop.training.optimizers import configure_optimizer, optimizer_config


class OptimizerConfigurationTests(unittest.TestCase):
    def test_default_optimizer_settings(self):
        """This test aims to verify that optimizer_config selects AdamW with explicit numerical defaults.

        Test ID: OP01a
        Given: No optimizer settings.
        When: Resolve the configuration.
        Expect: name='adamw', lr=0.001, weight_decay=0.0 and decay_policy='selective', without a scheduler.
        Why: Omitted settings must have a documented and reproducible meaning.
        """
        self.assertEqual(
            optimizer_config(), {
                "name": "adamw", "lr": 1e-3, "weight_decay": 0.0,
                "decay_policy": "selective",
            }
        )

    def test_adam_defaults_disable_decay_with_all_parameter_policy(self):
        """This test aims to verify that optimizer_config resolves Adam without introducing weight decay.

        Test ID: OP01b
        Given: name='adam' and no other settings.
        When: Resolve the configuration.
        Expect: name='adam', lr=0.001, weight_decay=0.0 and decay_policy='all'.
        Why: Omitted decay must remain zero while recording which parameters a positive value would affect.
        """
        self.assertEqual(
            optimizer_config({"name": "adam"}), {
                "name": "adam", "lr": 1e-3, "weight_decay": 0.0,
                "decay_policy": "all",
            }
        )

    def test_optimizer_options_require_dictionary(self):
        """This test aims to verify that optimizer_config rejects non-dictionary options.

        Test ID: OP01c
        Given: A list, a string or a boolean instead of an options dictionary.
        When: Resolve each optimizer configuration.
        Expect: TypeError naming optimizer.
        Why: Unstructured values cannot explicitly name optimizer settings.
        """
        for options in ([], "adamw", True):
            with self.subTest(options=options), self.assertRaisesRegex(
                TypeError, "optimizer"
            ):
                optimizer_config(options)

    def test_unknown_optimizer_options_are_rejected(self):
        """This test aims to verify that optimizer_config rejects unrecognized setting names.

        Test ID: OP01d
        Given: An optimizer dictionary containing 'learning_rate' instead of 'lr'.
        When: Resolve the configuration.
        Expect: ValueError naming the unknown key.
        Why: A misspelled setting must not silently leave the learning rate at its default.
        """
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            optimizer_config({"learning_rate": 0.1})

    def test_unknown_optimizer_name_is_rejected(self):
        """This test aims to verify that optimizer_config accepts only Adam and AdamW names.

        Test ID: OP01e
        Given: Names 'sgd', 'Adam', None or a list.
        When: Resolve each optimizer configuration.
        Expect: ValueError naming optimizer.name.
        Why: A different optimization rule must never be selected implicitly.
        """
        for name in ("sgd", "Adam", None, []):
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "optimizer.name"
            ):
                optimizer_config({"name": name})

    def test_adam_accepts_weight_decay(self):
        """This test aims to verify that optimizer_config retains explicitly requested Adam weight decay.

        Test ID: OP01f
        Given: name='adam' with weight_decay=0 or 0.2.
        When: Resolve the configuration.
        Expect: The resolved Adam settings retain that weight_decay value.
        Why: A coupled L2 training recipe needs its requested regularization strength preserved.
        """
        for value in (0, 0.2):
            with self.subTest(value=value):
                actual = optimizer_config({"name": "adam", "weight_decay": value})
                self.assertEqual(actual["weight_decay"], value)

    def test_plateau_defaults_are_explicit(self):
        """This test aims to verify that optimizer_config fills the declared plateau scheduler defaults.

        Test ID: OP01g
        Given: scheduler={'name': 'plateau'}.
        When: Resolve the optimizer configuration.
        Expect: Scheduler factor=0.5, patience=20 and min_lr=1e-6.
        Why: Scheduling behavior must be saved even when the caller omits numerical options.
        """
        actual = optimizer_config({"scheduler": {"name": "plateau"}})
        self.assertEqual(
            actual["scheduler"],
            {"name": "plateau", "factor": 0.5, "patience": 20, "min_lr": 1e-6},
        )

    def test_scheduler_requires_dictionary(self):
        """This test aims to verify that optimizer_config rejects non-dictionary scheduler settings.

        Test ID: OP01h
        Given: scheduler is None, a list or the string 'plateau'.
        When: Resolve the optimizer configuration.
        Expect: TypeError naming scheduler.
        Why: Omit the scheduler key to disable scheduling; malformed values must not be treated as absence.
        """
        for scheduler in (None, [], "plateau"):
            with self.subTest(scheduler=scheduler), self.assertRaisesRegex(
                TypeError, "scheduler"
            ):
                optimizer_config({"scheduler": scheduler})

    def test_scheduler_rejects_unknown_options(self):
        """This test aims to verify that optimizer_config rejects unknown scheduler keys.

        Test ID: OP01i
        Given: A plateau scheduler with an unsupported 'period' setting.
        When: Resolve the optimizer configuration.
        Expect: ValueError naming period.
        Why: Ignoring a scheduling option would change the requested learning-rate sequence.
        """
        with self.assertRaisesRegex(ValueError, "period"):
            optimizer_config({"scheduler": {"name": "plateau", "period": 3}})

    def test_scheduler_requires_known_name(self):
        """This test aims to verify that optimizer_config requires an explicit supported scheduler name.

        Test ID: OP01j
        Given: An empty scheduler dictionary or name='cosine'.
        When: Resolve the optimizer configuration.
        Expect: ValueError naming scheduler.name.
        Why: Scheduler selection must not be inferred from an incomplete dictionary.
        """
        for options in ({}, {"name": "cosine"}):
            with self.subTest(options=options), self.assertRaisesRegex(
                ValueError, "scheduler.name"
            ):
                optimizer_config({"scheduler": options})

    def test_scheduler_factor_requires_real_number(self):
        """This test aims to verify that optimizer_config rejects ambiguous scheduler-factor types.

        Test ID: OP01k
        Given: factor=True, a string, None or a complex number.
        When: Resolve a plateau scheduler.
        Expect: TypeError naming factor.
        Why: A reduction factor must not be obtained by implicit conversion.
        """
        for value in (True, "0.5", None, 0.5 + 0j):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "factor"):
                optimizer_config({"scheduler": {"name": "plateau", "factor": value}})

    def test_scheduler_factor_is_between_zero_and_one(self):
        """This test aims to verify that optimizer_config requires a finite reduction factor strictly between zero and one.

        Test ID: OP01l
        Given: factor=0, -0.1, 1, 2, NaN or infinity.
        When: Resolve a plateau scheduler.
        Expect: ValueError naming factor.
        Why: Plateau updates must reduce the learning rate without zeroing it in one step.
        """
        for value in (0, -0.1, 1, 2, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "factor"
            ):
                optimizer_config({"scheduler": {"name": "plateau", "factor": value}})

    def test_scheduler_patience_requires_integer(self):
        """This test aims to verify that optimizer_config requires an integer scheduler patience.

        Test ID: OP01m
        Given: patience=True, 1.5 or '2'.
        When: Resolve a plateau scheduler.
        Expect: TypeError naming patience.
        Why: Counting validation observations requires an explicit integer count.
        """
        for value in (True, 1.5, "2"):
            with self.subTest(value=value), self.assertRaisesRegex(
                TypeError, "patience"
            ):
                optimizer_config({"scheduler": {"name": "plateau", "patience": value}})

    def test_scheduler_patience_cannot_be_negative(self):
        """This test aims to verify that optimizer_config rejects negative scheduler patience.

        Test ID: OP01n
        Given: patience=-1.
        When: Resolve a plateau scheduler.
        Expect: ValueError naming patience.
        Why: A negative number of tolerated observations has no supported scheduling meaning.
        """
        with self.assertRaisesRegex(ValueError, "patience"):
            optimizer_config({"scheduler": {"name": "plateau", "patience": -1}})

    def test_scheduler_minimum_requires_real_number(self):
        """This test aims to verify that optimizer_config rejects ambiguous minimum-learning-rate types.

        Test ID: OP01o
        Given: min_lr=True, a string, None or a complex number.
        When: Resolve a plateau scheduler.
        Expect: TypeError naming min_lr.
        Why: A numerical floor must not depend on implicit conversion.
        """
        for value in (True, "0.001", None, 0j):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "min_lr"):
                optimizer_config({"scheduler": {"name": "plateau", "min_lr": value}})

    def test_scheduler_minimum_is_finite_and_nonnegative(self):
        """This test aims to verify that optimizer_config rejects a negative or nonfinite minimum learning rate.

        Test ID: OP01p
        Given: min_lr=-0.1, NaN or either infinity.
        When: Resolve a plateau scheduler.
        Expect: ValueError naming min_lr.
        Why: The optimizer must retain a usable finite nonnegative lower bound.
        """
        for value in (-0.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "min_lr"
            ):
                optimizer_config({"scheduler": {"name": "plateau", "min_lr": value}})

    def test_scheduler_minimum_cannot_exceed_initial_rate(self):
        """This test aims to verify that optimizer_config rejects a scheduler floor above the initial learning rate.

        Test ID: OP01q
        Given: lr=0.001 and min_lr=0.01.
        When: Resolve a plateau scheduler.
        Expect: ValueError identifying the inconsistent minimum.
        Why: A learning-rate reduction cannot meaningfully honor a higher floor.
        """
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            optimizer_config(
                {"lr": 0.001, "scheduler": {"name": "plateau", "min_lr": 0.01}}
            )

    def test_optimizer_config_owns_nested_scheduler_settings(self):
        """This test aims to verify that optimizer_config returns an independent nested configuration.

        Test ID: OP01r
        Given: A caller dictionary with plateau patience=3 and a saved copy.
        When: Resolve settings, then change the caller's nested patience to 9.
        Expect: Resolving adds no keys to the caller, and resolved patience stays 3.
        Why: Mutating reusable input dictionaries must not change an already configured run.
        """
        requested = {"scheduler": {"name": "plateau", "patience": 3}}
        before = copy.deepcopy(requested)
        resolved = optimizer_config(requested)
        self.assertEqual(requested, before)
        requested["scheduler"]["patience"] = 9
        self.assertEqual(resolved["scheduler"]["patience"], 3)


class OptimizerConstructionTests(unittest.TestCase):
    def test_adam_uses_requested_learning_rate(self):
        """This test aims to verify that configure_optimizer constructs the requested Adam optimizer.

        Test ID: OP02a
        Given: A trainable matrix and name='adam', lr=0.03.
        When: Construct the optimizer.
        Expect: The exact Adam class with lr=0.03 and weight_decay=0.
        Why: Accepting a name is insufficient if construction still always selects AdamW.
        """
        optimizer = configure_optimizer(
            nn.Linear(2, 2, bias=False), {"name": "adam", "lr": 0.03}
        )
        self.assertIs(type(optimizer), torch.optim.Adam)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.03)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0)

    def test_adamw_decays_matrix_weights(self):
        """This test aims to verify that configure_optimizer applies decoupled AdamW decay to a matrix weight.

        Test ID: OP02b
        Given: A matrix of ones with zero gradient, lr=0.1 and weight_decay=0.2.
        When: Perform one AdamW step.
        Expect: Every value becomes 1*(1-0.1*0.2)=0.98 within float32 rounding.
        Why: Inspecting group dictionaries alone does not prove that the declared decay changes weights.
        """
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        optimizer = configure_optimizer(model, {"lr": 0.1, "weight_decay": 0.2})
        model.weight.grad = torch.zeros_like(model.weight)
        optimizer.step()
        torch.testing.assert_close(
            model.weight, torch.full_like(model.weight, 0.98), rtol=0, atol=1e-7
        )

    def test_adamw_exempts_scalar_and_vector_parameters(self):
        """This test aims to verify that configure_optimizer exempts scalar and vector parameters from decay.

        Test ID: OP02c
        Given: Trainable scalar and vector gates of ones with zero gradients and requested decay 0.2.
        When: Perform one AdamW step.
        Expect: Both gates remain exactly one.
        Why: Small modulation gates use the explicitly documented no-decay policy.
        """
        model = nn.ParameterList(
            [nn.Parameter(torch.ones(())), nn.Parameter(torch.ones(3))]
        )
        optimizer = configure_optimizer(model, {"lr": 0.1, "weight_decay": 0.2})
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        for parameter in model.parameters():
            torch.testing.assert_close(
                parameter, torch.ones_like(parameter), rtol=0, atol=0
            )

    def test_adamw_exempts_broadcast_bias_parameters(self):
        """This test aims to verify that configure_optimizer exempts bias-named parameters regardless of rank.

        Test ID: OP02d
        Given: A trainable spectral_bias of shape (1,2,1,1) and relative_bias of shape (2,2).
        When: Construct AdamW with weight_decay=0.2.
        Expect: Both parameters belong to a zero-decay group.
        Why: Spectral and relative biases need not be one-dimensional.
        """
        model = nn.ParameterDict(
            {
                "spectral_bias": nn.Parameter(torch.ones(1, 2, 1, 1)),
                "relative_bias": nn.Parameter(torch.ones(2, 2)),
            }
        )
        optimizer = configure_optimizer(model, {"weight_decay": 0.2})
        self.assertEqual(
            [group["weight_decay"] for group in optimizer.param_groups], [0.0]
        )

    def test_adamw_exempts_normalization_matrices(self):
        """This test aims to verify that configure_optimizer exempts normalization parameters even when they are matrices.

        Test ID: OP02e
        Given: LayerNorm over shape (2,3), whose affine weight has rank two.
        When: Construct AdamW with weight_decay=0.2.
        Expect: Every normalization parameter belongs to a zero-decay group.
        Why: Tensor rank alone cannot distinguish normalized affine scales from regular matrix weights.
        """
        optimizer = configure_optimizer(nn.LayerNorm((2, 3)), {"weight_decay": 0.2})
        self.assertEqual(
            [group["weight_decay"] for group in optimizer.param_groups], [0.0]
        )

    def test_adamw_decays_complex_fourier_weights(self):
        """This test aims to verify that configure_optimizer retains AdamW decay for complex matrix weights.

        Test ID: OP02f
        Given: A complex64 matrix equal to 1+2j, zero gradients, lr=0.1 and decay=0.2.
        When: Perform one AdamW step.
        Expect: Both real and imaginary parts are multiplied by 0.98 within float32 rounding.
        Why: Native Fourier parameters must participate in regularization without casting to real tensors.
        """
        parameter = nn.Parameter(torch.full((2, 2), 1 + 2j, dtype=torch.complex64))
        model = nn.ParameterList([parameter])
        optimizer = configure_optimizer(model, {"lr": 0.1, "weight_decay": 0.2})
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        torch.testing.assert_close(
            parameter, torch.full_like(parameter, 0.98 + 1.96j), rtol=0, atol=3e-7
        )

    def test_configure_optimizer_requires_model(self):
        """This test aims to verify that configure_optimizer rejects objects without a PyTorch model contract.

        Test ID: OP02g
        Given: None, a dictionary or a list in place of model.
        When: Construct an optimizer directly.
        Expect: TypeError naming model.
        Why: The reusable builder must report its own contract before accessing model parameters.
        """
        for model in (None, {}, []):
            with self.subTest(model=model), self.assertRaisesRegex(TypeError, "model"):
                configure_optimizer(model)

    def test_optimizer_requires_trainable_parameters(self):
        """This test aims to verify that configure_optimizer rejects models with no trainable parameters.

        Test ID: OP02h
        Given: A frozen linear layer requested with Adam or AdamW.
        When: Construct either optimizer directly.
        Expect: ValueError naming the trainable-parameter requirement.
        Why: A standalone optimizer builder must not create an unusable empty optimizer.
        """
        model = nn.Linear(2, 2).requires_grad_(False)
        for name in ("adam", "adamw"):
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "trainable"
            ):
                configure_optimizer(model, {"name": name})

    def test_plateau_scheduler_follows_validation_observations(self):
        """This test aims to verify that configure_optimizer reduces the learning rate after the specified plateau patience.

        Test ID: OP02i
        Given: lr=0.1, factor=0.5, patience=1, min_lr=0.04 and validation losses [1,1,1,1,1].
        When: Step the returned scheduler once per loss observation.
        Expect: Learning rates [0.1,0.1,0.05,0.05,0.04].
        Why: The numerical scheduling policy must honor both its tolerated observations and its lower bound.
        """
        result = configure_optimizer(
            nn.Linear(2, 2),
            {
                "lr": 0.1,
                "scheduler": {
                    "name": "plateau",
                    "factor": 0.5,
                    "patience": 1,
                    "min_lr": 0.04,
                },
            },
        )
        scheduler = result["lr_scheduler"]["scheduler"]
        rates = []
        for value in (1, 1, 1, 1, 1):
            scheduler.step(value)
            rates.append(result["optimizer"].param_groups[0]["lr"])
        self.assertEqual(rates, [0.1, 0.1, 0.05, 0.05, 0.04])

    def test_plateau_scheduler_monitors_validation_loss(self):
        """This test aims to verify that configure_optimizer tells Lightning to monitor val_loss.

        Test ID: OP02j
        Given: An optimizer with the plateau scheduler enabled.
        When: Inspect its Lightning scheduler declaration.
        Expect: monitor='val_loss'.
        Why: Scheduling on training loss would use a different decision signal than validation.
        """
        result = configure_optimizer(
            nn.Linear(2, 2), {"scheduler": {"name": "plateau"}}
        )
        self.assertEqual(result["lr_scheduler"]["monitor"], "val_loss")


if __name__ == "__main__":
    unittest.main()
